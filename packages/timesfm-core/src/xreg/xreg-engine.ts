/**
 * XReg (Exogenous Regression) engine for TimesFM covariate forecasting.
 *
 * Mirrors the Python `forecast_with_covariates()` flow in
 * `timesfm_2p5_base.py` and `BatchedInContextXRegLinear` in
 * `utils/xreg_lib.py`.
 *
 * Supports two modes:
 *   - "xreg + timesfm": Fit covariates on context → forecast residuals with
 *     TimesFM → add covariate forecast.
 *   - "timesfm + xreg": Forecast with TimesFM → fit covariates on
 *     (target − backcast) residuals → add covariate forecast.
 */

import { Matrix, pseudoInverse } from 'ml-matrix';
import { OneHotEncoder } from './one-hot-encoder.js';
import { CovariateError, ModelNotCompiledError, ConfigValidationError } from '../errors.js';
import type {
  Category,
  CovariateForecastOutput,
  CovariateForecastParams,
  ForecastOutput,
  XRegMode,
} from '../types.js';
import type { TimesFMModel } from '../model.js';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const TOL = 1e-6;

/** Wrap `Matrix.columnVector` to accept `Float32Array`. */
function columnVector(arr: Float32Array): Matrix {
  return Matrix.columnVector(Array.from(arr));
}

/** Deterministic PRNG (mulberry32) for reproducible row subsampling. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Populate a column of z-scored values using the training column statistics. */
function standardizeColumns(
  trainCol: number[],
  testCol: number[],
): {
  train: number[];
  test: number[];
} {
  const n = trainCol.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += trainCol[i]!;
  const mean = sum / Math.max(n, 1);
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = trainCol[i]! - mean;
    varSum += d * d;
  }
  const std = Math.sqrt(varSum / Math.max(n, 1));
  const safeStd = std > TOL ? std : 1.0;
  return {
    train: trainCol.map((v) => (v - mean) / safeStd),
    test: testCol.map((v) => (v - mean) / safeStd),
  };
}

// ---------------------------------------------------------------------------
// Covariate matrix builder
// ---------------------------------------------------------------------------

interface DesignMatrices {
  /** Design matrix for training (context), with leading intercept column. */
  xTrain: Matrix;
  /** Design matrix for test (horizon), with leading intercept column. */
  xTest: Matrix;
}

function buildDesignMatrices(
  params: CovariateForecastParams,
  trainLens: number[],
  testLens: number[],
  inputLens: number[],
  ridge: number,
): DesignMatrices {
  const numSeries = params.inputs.length;
  const totalTrain = trainLens.reduce((a, b) => a + b, 0);
  const totalTest = testLens.reduce((a, b) => a + b, 0);

  const trainBlocks: number[][] = [];
  const testBlocks: number[][] = [];

  // ---- Dynamic numerical covariates (sorted keys, matching Python) ----
  if (params.dynamicNumericalCovariates) {
    for (const name of Object.keys(params.dynamicNumericalCovariates).sort()) {
      const covs = params.dynamicNumericalCovariates[name]!;
      const trainCol: number[] = [];
      const testCol: number[] = [];
      for (let s = 0; s < numSeries; s++) {
        const cov = covs[s]!;
        const start = inputLens[s]! - trainLens[s]!;
        for (let t = start; t < inputLens[s]!; t++) trainCol.push(cov[t]!);
        for (let t = 0; t < testLens[s]!; t++) testCol.push(cov[inputLens[s]! + t]!);
      }
      const scaled = standardizeColumns(trainCol, testCol);
      trainBlocks.push(scaled.train);
      testBlocks.push(scaled.test);
    }
  }

  // ---- Static numerical covariates (insertion order, matching Python) ----
  if (params.staticNumericalCovariates) {
    for (const name of Object.keys(params.staticNumericalCovariates)) {
      const covs = params.staticNumericalCovariates[name]!;
      const trainCol: number[] = [];
      const testCol: number[] = [];
      for (let s = 0; s < numSeries; s++) {
        const value = covs[s]!;
        for (let t = 0; t < trainLens[s]!; t++) trainCol.push(value);
        for (let t = 0; t < testLens[s]!; t++) testCol.push(value);
      }
      // Static columns are z-scored jointly with dynamic numerical columns in
      // the Python reference (per-column statistics are independent).
      const scaled = standardizeColumns(trainCol, testCol);
      trainBlocks.push(scaled.train);
      testBlocks.push(scaled.test);
    }
  }

  // OneHotEncoder drop policy: Python drops the first category only for OLS
  // (ridge == 0); ridge regression keeps all indicator columns.
  const drop: 'first' | null = ridge > 0 ? null : 'first';

  // ---- Dynamic categorical covariates (sorted keys) ----
  if (params.dynamicCategoricalCovariates) {
    for (const name of Object.keys(params.dynamicCategoricalCovariates).sort()) {
      const covs = params.dynamicCategoricalCovariates[name]!;
      const trainValues: Category[] = [];
      const testValues: Category[] = [];
      for (let s = 0; s < numSeries; s++) {
        const cov = covs[s]!;
        const start = inputLens[s]! - trainLens[s]!;
        for (let t = start; t < inputLens[s]!; t++) trainValues.push(cov[t]!);
        for (let t = 0; t < testLens[s]!; t++) testValues.push(cov[inputLens[s]! + t]!);
      }

      const encoder = new OneHotEncoder({ drop, handleUnknown: 'ignore' });
      // Fit on training categories only — fitting on train+test would leak
      // future category levels into the design matrix.
      encoder.fit(trainValues);
      const trainRows = encoder.transform(trainValues);
      const testRows = encoder.transform(testValues);

      for (let c = 0; c < encoder.numColumns; c++) {
        trainBlocks.push(trainRows.map((r) => r[c]!));
        testBlocks.push(testRows.map((r) => r[c]!));
      }
    }
  }

  // ---- Static categorical covariates (insertion order) ----
  if (params.staticCategoricalCovariates) {
    for (const name of Object.keys(params.staticCategoricalCovariates)) {
      const covs = params.staticCategoricalCovariates[name]!;
      const encoder = new OneHotEncoder({ drop, handleUnknown: 'ignore' });
      encoder.fit(covs);

      const trainRows: number[][] = [];
      const testRows: number[][] = [];
      for (let s = 0; s < numSeries; s++) {
        const encoded = encoder.transform([covs[s]!])[0]!;
        for (let t = 0; t < trainLens[s]!; t++) trainRows.push(encoded);
        for (let t = 0; t < testLens[s]!; t++) testRows.push(encoded);
      }
      for (let c = 0; c < encoder.numColumns; c++) {
        trainBlocks.push(trainRows.map((r) => r[c]!));
        testBlocks.push(testRows.map((r) => r[c]!));
      }
    }
  }

  // Build dense matrices: rows are stacked train/test rows, column 0 is the
  // intercept followed by feature columns.
  const numCols = trainBlocks.length + 1;
  const xTrainMat = new Matrix(totalTrain, numCols);
  const xTestMat = new Matrix(totalTest, numCols);

  for (let r = 0; r < totalTrain; r++) {
    xTrainMat.set(r, 0, 1.0);
    for (let c = 0; c < trainBlocks.length; c++) xTrainMat.set(r, c + 1, trainBlocks[c]![r]!);
  }
  for (let r = 0; r < totalTest; r++) {
    xTestMat.set(r, 0, 1.0);
    for (let c = 0; c < testBlocks.length; c++) xTestMat.set(r, c + 1, testBlocks[c]![r]!);
  }

  return { xTrain: xTrainMat, xTest: xTestMat };
}

// ---------------------------------------------------------------------------
// Linear regression via pseudo-inverse normal equations
// ---------------------------------------------------------------------------

/**
 * Solve β = pinv(XᵀX + λI) Xᵀy, matching
 * `jnp.linalg.pinv(x_train.T @ x_train + ridge * I) @ x_train.T @ y`.
 *
 * Uses the Moore–Penrose pseudo-inverse so rank-deficient / collinear
 * designs (e.g. OLS with duplicate covariates) are handled without needing
 * an arbitrary ridge fallback.  `maxRowsPerCol > 0` subsamples rows with a
 * deterministic seeded shuffle (seed 42, matching the Python default seed).
 */
function fitLinear(
  x: Matrix,
  y: Float32Array,
  ridge: number,
  maxRowsPerCol: number = 0,
): Float32Array {
  let xMat = x;
  let yVec = y;

  if (maxRowsPerCol > 0) {
    const nrows = x.rows;
    const ncols = x.columns;
    const maxRows = ncols * maxRowsPerCol;
    if (nrows > maxRows && maxRows > 0) {
      const indices = new Uint32Array(nrows);
      for (let i = 0; i < nrows; i++) indices[i] = i;
      const rng = mulberry32(42);
      for (let i = 0; i < maxRows; i++) {
        const j = i + Math.floor(rng() * (nrows - i));
        const tmp = indices[i]!;
        indices[i] = indices[j]!;
        indices[j] = tmp;
      }
      const subX = new Matrix(maxRows, ncols);
      const subY = new Float32Array(maxRows);
      for (let i = 0; i < maxRows; i++) {
        const src = indices[i]!;
        for (let c = 0; c < ncols; c++) subX.set(i, c, xMat.get(src, c));
        subY[i] = yVec[src]!;
      }
      xMat = subX;
      yVec = subY;
    }
  }

  const p = xMat.columns;
  const xtx = xMat.transpose().mmul(xMat);
  if (ridge > 0) {
    for (let i = 0; i < p; i++) xtx.set(i, i, xtx.get(i, i) + ridge);
  }
  const n = xMat.rows;
  const flatY = new Float32Array(n);
  for (let i = 0; i < n; i++) flatY[i] = yVec[i]!;
  const xty = xMat.transpose().mmul(columnVector(flatY));

  const beta = pseudoInverse(xtx).mmul(xty);
  const result = new Float32Array(p);
  for (let i = 0; i < p; i++) result[i] = beta.get(i, 0);
  return result;
}

// ---------------------------------------------------------------------------
// Per-series target normalization
// ---------------------------------------------------------------------------

/** Per-series normalization: (x - μ) / σ (population std, matching np.std). */
function normalizeXregTargets(batch: Float32Array[]): {
  normalized: Float32Array[];
  stats: { mu: number; sigma: number }[];
} {
  const stats = batch.map((x) => {
    if (x.length === 0) return { mu: 0, sigma: 1 };
    let sum = 0;
    for (let i = 0; i < x.length; i++) sum += x[i]!;
    const mu = sum / x.length;
    let varSum = 0;
    for (let i = 0; i < x.length; i++) {
      const d = x[i]! - mu;
      varSum += d * d;
    }
    const sigma = Math.sqrt(Math.max(0, varSum / x.length));
    return { mu, sigma: sigma > TOL ? sigma : 1.0 };
  });
  const normalized = batch.map((x, i) => {
    const r = new Float32Array(x.length);
    for (let j = 0; j < x.length; j++) r[j] = (x[j]! - stats[i]!.mu) / stats[i]!.sigma;
    return r;
  });
  return { normalized, stats };
}

/** Per-series denormalization: x * σ + μ */
function renormalizeXregOutputs(
  batch: Float32Array[],
  stats: { mu: number; sigma: number }[],
): Float32Array[] {
  return batch.map((x, i) => {
    const r = new Float32Array(x.length);
    for (let j = 0; j < x.length; j++) r[j] = x[j]! * stats[i]!.sigma + stats[i]!.mu;
    return r;
  });
}

/**
 * Forecast residual series through TimesFM while tolerating zero-length
 * residual histories.
 *
 * `xreg + timesfm` can be used with covariates only (empty target inputs) or
 * with a mix of empty and non-empty targets. Public `model.forecast()`
 * rejects empty series with `InvalidContextError`, so empty residual slots are
 * filled with zero forecasts and only non-empty residuals are sent to TimesFM.
 */
async function forecastResiduals(
  model: TimesFMModel,
  residuals: Float32Array[],
  horizon: number,
): Promise<ForecastOutput> {
  const nonEmpty: number[] = [];
  for (let i = 0; i < residuals.length; i++) {
    if (residuals[i]!.length > 0) nonEmpty.push(i);
  }
  if (nonEmpty.length === residuals.length) {
    return model.forecast(horizon, residuals);
  }

  const numQuantiles = model.modelConfig.numQuantiles;
  const pointForecast: Float32Array[] = residuals.map(() => new Float32Array(horizon));
  const quantileForecast: Float32Array[][] = residuals.map(() =>
    Array.from({ length: numQuantiles }, () => new Float32Array(horizon)),
  );
  if (nonEmpty.length === 0) {
    return { pointForecast, quantileForecast };
  }

  const partial = await model.forecast(
    horizon,
    nonEmpty.map((index) => residuals[index]!),
  );
  for (let k = 0; k < nonEmpty.length; k++) {
    const index = nonEmpty[k]!;
    pointForecast[index] = partial.pointForecast[k]!;
    quantileForecast[index] = partial.quantileForecast[k]!;
  }
  return { pointForecast, quantileForecast };
}

// ---------------------------------------------------------------------------
// Main XReg forecast function
// ---------------------------------------------------------------------------

/**
 * Run TimesFM forecast with exogenous covariates.
 *
 * @param model  A compiled TimesFMModel instance.
 * @param params Covariate forecast parameters.
 */
export async function forecastWithCovariates(
  model: TimesFMModel,
  params: CovariateForecastParams,
): Promise<CovariateForecastOutput> {
  const fc = model.forecastConfig;
  if (!fc) throw new ModelNotCompiledError('Model not compiled. Call compile() first.');

  const xregMode: XRegMode = params.xregMode ?? 'xreg + timesfm';
  const ridge = params.ridge ?? 0;
  const numSeries = params.inputs.length;
  const p = model.modelConfig.inputPatchLen;

  if (numSeries === 0) {
    throw new CovariateError('At least one input series is required.');
  }
  const requestedHorizon = params.horizon;
  if (
    requestedHorizon !== undefined &&
    (!Number.isInteger(requestedHorizon) || requestedHorizon < 1)
  ) {
    throw new CovariateError(`horizon must be a positive integer, got ${requestedHorizon}.`);
  }
  if (requestedHorizon !== undefined && requestedHorizon > fc.maxHorizon) {
    throw new CovariateError(
      `Requested horizon ${requestedHorizon} exceeds maxHorizon in the forecast config: ${fc.maxHorizon}.`,
    );
  }

  // ---- Validate covariate outer lengths ----
  const covSets: Array<{
    name: string;
    label: string;
    count: number;
  }> = [];
  if (params.dynamicNumericalCovariates) {
    for (const [name, covs] of Object.entries(params.dynamicNumericalCovariates)) {
      covSets.push({
        name,
        label: 'Dynamic numerical covariate',
        count: covs.length,
      });
    }
  }
  if (params.dynamicCategoricalCovariates) {
    for (const [name, covs] of Object.entries(params.dynamicCategoricalCovariates)) {
      covSets.push({
        name,
        label: 'Dynamic categorical covariate',
        count: covs.length,
      });
    }
  }
  if (params.staticNumericalCovariates) {
    for (const [name, covs] of Object.entries(params.staticNumericalCovariates)) {
      covSets.push({
        name,
        label: 'Static numerical covariate',
        count: covs.length,
      });
    }
  }
  if (params.staticCategoricalCovariates) {
    for (const [name, covs] of Object.entries(params.staticCategoricalCovariates)) {
      covSets.push({
        name,
        label: 'Static categorical covariate',
        count: covs.length,
      });
    }
  }
  for (const { name, label, count } of covSets) {
    if (count !== numSeries) {
      throw new CovariateError(
        `${label} "${name}" has ${count} entries but ${numSeries} input series were provided.`,
      );
    }
  }

  // ---- Validate covariate values are finite ----
  if (params.dynamicNumericalCovariates) {
    for (const [name, covs] of Object.entries(params.dynamicNumericalCovariates)) {
      for (let s = 0; s < covs.length; s++) {
        const series = covs[s]!;
        for (let i = 0; i < series.length; i++) {
          if (!Number.isFinite(series[i]!)) {
            throw new CovariateError(
              `Dynamic numerical covariate "${name}" series[${s}][${i}] = ${series[i]!} (must be finite). ` +
                `Clean data before calling forecastXReg().`,
            );
          }
        }
      }
    }
  }
  if (params.staticNumericalCovariates) {
    for (const [name, covs] of Object.entries(params.staticNumericalCovariates)) {
      for (let s = 0; s < covs.length; s++) {
        if (!Number.isFinite(covs[s])) {
          throw new CovariateError(
            `Static numerical covariate "${name}"[${s}] = ${covs[s]} (must be finite). ` +
              `Clean data before calling forecastXReg().`,
          );
        }
      }
    }
  }

  // ---- Track lengths ----
  const inputLens = params.inputs.map((s) => s.length);
  const trainLens: number[] = [];
  const testLens: number[] = [];

  for (let s = 0; s < numSeries; s++) {
    if (xregMode === 'timesfm + xreg') {
      // The backcast only covers the last `maxContext` points and the first
      // patch has no reconstruction, matching the Python reference.
      const contextLen = Math.min(inputLens[s]!, fc.maxContext);
      trainLens.push(Math.max(0, contextLen - p));
    } else {
      trainLens.push(inputLens[s]!);
    }
  }

  if (xregMode === 'timesfm + xreg' && !trainLens.some((l) => l > 0)) {
    throw new CovariateError(
      `For xregMode='timesfm + xreg', at least one input must be longer than ` +
        `the input patch length (${p}) to fit the covariates on.`,
    );
  }

  const dynamicDict =
    params.dynamicNumericalCovariates ?? params.dynamicCategoricalCovariates ?? null;

  for (let s = 0; s < numSeries; s++) {
    let testLen: number;
    if (dynamicDict) {
      const firstCovs = dynamicDict[Object.keys(dynamicDict)[0]!]!;
      const firstLen = firstCovs[s]!.length;
      // Every dynamic covariate must match input + horizon length per series.
      for (const [name, covs] of Object.entries(dynamicDict)) {
        if (covs[s]!.length !== firstLen) {
          throw new CovariateError(
            `Covariate "${name}" has length ${covs[s]!.length} for series ${s}, ` +
              `expected ${firstLen} (matching "${Object.keys(dynamicDict)[0]!}")`,
          );
        }
      }
      if (firstLen < inputLens[s]!) {
        throw new CovariateError(
          `Dynamic covariates for series ${s} have length ${firstLen}, shorter than ` +
            `the input series length ${inputLens[s]}.`,
        );
      }
      if (requestedHorizon !== undefined) {
        const expectedLen = inputLens[s]! + requestedHorizon;
        for (const [name, covs] of Object.entries(dynamicDict)) {
          if (covs[s]!.length !== expectedLen) {
            throw new CovariateError(
              `Dynamic covariate "${name}" for series ${s} has length ${covs[s]!.length}, ` +
                `expected input length ${inputLens[s]} + horizon ${requestedHorizon} = ${expectedLen}.`,
            );
          }
        }
        testLen = requestedHorizon;
      } else {
        testLen = firstLen - inputLens[s]!;
        if (testLen > fc.maxHorizon) {
          throw new CovariateError(
            `Forecast horizon length inferred from the dynamic covariates is longer than ` +
              `maxHorizon in the forecast config: ${testLen} > ${fc.maxHorizon}.`,
          );
        }
        // Explicit horizon requests validate the horizon limit up front.
      }
    } else {
      testLen = requestedHorizon ?? fc.maxHorizon;
    }
    testLens.push(testLen);
  }

  // Ensure all dynamic covariates (numerical + categorical) agree on horizon.
  if (params.dynamicNumericalCovariates && params.dynamicCategoricalCovariates) {
    for (const [name, covs] of Object.entries(params.dynamicCategoricalCovariates)) {
      for (let s = 0; s < numSeries; s++) {
        const expected = inputLens[s]! + testLens[s]!;
        if (covs[s]!.length !== expected) {
          throw new CovariateError(
            `Dynamic categorical covariate "${name}" has length ${covs[s]!.length} ` +
              `for series ${s}, expected ${expected} (input + horizon).`,
          );
        }
      }
    }
  }

  // ---- Build design matrices ----
  const { xTrain, xTest } = buildDesignMatrices(params, trainLens, testLens, inputLens, ridge);

  const doNormalize = params.normalizeXregTargetPerInput ?? true;

  const combineWithXreg = (
    tsResult: ForecastOutput,
    xregOutputs: Float32Array[],
  ): CovariateForecastOutput => {
    const pointForecast: Float32Array[] = [];
    const quantileForecast: Float32Array[][] = [];
    for (let s = 0; s < numSeries; s++) {
      const testLen = testLens[s]!;
      const xreg = xregOutputs[s]!;
      const point = new Float32Array(testLen);
      const quant = tsResult.quantileForecast[s]!.map(() => new Float32Array(testLen));

      for (let t = 0; t < testLen; t++) {
        const delta = xreg[t]!;
        point[t] = tsResult.pointForecast[s]![t]! + delta;
        for (let q = 0; q < quant.length; q++) {
          quant[q]![t] = tsResult.quantileForecast[s]![q]![t]! + delta;
        }
      }
      pointForecast.push(point);
      quantileForecast.push(quant);
    }
    return { pointForecast, quantileForecast, xregOutputs };
  };

  if (xregMode === 'xreg + timesfm') {
    // Step 1: Fit linear model on targets
    let targets: Float32Array[] = params.inputs.map((s, i) => {
      const start = inputLens[i]! - trainLens[i]!;
      return new Float32Array(s.slice(start, inputLens[i]!));
    });

    let stats: { mu: number; sigma: number }[] | null = null;
    if (doNormalize) {
      const normalized = normalizeXregTargets(targets);
      targets = normalized.normalized;
      stats = normalized.stats;
    }

    const flatY = new Float32Array(targets.reduce((sum, t) => sum + t.length, 0));
    let offset = 0;
    for (const t of targets) {
      flatY.set(t, offset);
      offset += t.length;
    }

    const beta = fitLinear(xTrain, flatY, ridge, params.maxRowsPerCol ?? 0);
    const yHatContext = xTrain.mmul(columnVector(beta));
    const yHatTest = xTest.mmul(columnVector(beta));

    // Step 2: Compute residual targets for TimesFM
    const residuals: Float32Array[] = [];
    let trainOffset = 0;
    for (let s = 0; s < numSeries; s++) {
      const residual = new Float32Array(trainLens[s]!);
      for (let t = 0; t < trainLens[s]!; t++) {
        residual[t] = targets[s]![t]! - yHatContext.get(trainOffset + t, 0);
      }
      residuals.push(residual);
      trainOffset += trainLens[s]!;
    }

    // Step 3: Forecast residuals with TimesFM (zero-residual slots tolerated)
    const tsResult = await forecastResiduals(model, residuals, fc.maxHorizon);

    // Step 4: Extract per-series xreg forecast and (optionally) renormalize
    // the combined forecast back to the original target scale.
    const xregNormalized: Float32Array[] = [];
    let testOffset = 0;
    for (let s = 0; s < numSeries; s++) {
      const arr = new Float32Array(testLens[s]!);
      for (let t = 0; t < testLens[s]!; t++) arr[t] = yHatTest.get(testOffset + t, 0);
      xregNormalized.push(arr);
      testOffset += testLens[s]!;
    }
    const xregOutputs = stats ? renormalizeXregOutputs(xregNormalized, stats) : xregNormalized;
    if (!stats) {
      // Without normalization, combine directly; with normalization the
      // helper renormalizes the sum using per-series target stats.
      return combineWithXreg(tsResult, xregOutputs);
    }
    // When normalized: targets, residual forecasts and xreg predictions are
    // all in normalized space; compute (forecast + xreg) then denormalize.
    const normalizedCombined: CovariateForecastOutput = {
      pointForecast: [],
      quantileForecast: [],
      xregOutputs: xregNormalized,
    };
    for (let s = 0; s < numSeries; s++) {
      const testLen = testLens[s]!;
      const point = new Float32Array(testLen);
      const quant = tsResult.quantileForecast[s]!.map(() => new Float32Array(testLen));
      for (let t = 0; t < testLen; t++) {
        const delta = xregNormalized[s]![t]!;
        point[t] = tsResult.pointForecast[s]![t]! + delta;
        for (let q = 0; q < quant.length; q++) {
          quant[q]![t] = tsResult.quantileForecast[s]![q]![t]! + delta;
        }
      }
      normalizedCombined.pointForecast.push(point);
      normalizedCombined.quantileForecast.push(quant);
    }
    const finalPoint = renormalizeXregOutputs(normalizedCombined.pointForecast, stats);
    const finalQuant = normalizedCombined.quantileForecast.map((qs, s) =>
      renormalizeXregOutputs(
        qs,
        qs.map(() => stats[s]!),
      ),
    );
    return { pointForecast: finalPoint, quantileForecast: finalQuant, xregOutputs };
  }

  // ---- "timesfm + xreg" mode ----
  // 1. Forecast raw inputs with TimesFM and request the backcast.
  const tsResult = await model.forecast(fc.maxHorizon, params.inputs, {
    configOverrides: { returnBackcast: true },
  });

  // 2. Compute residuals = target - backcast over the training window.
  const backcasts = tsResult.backcast;
  if (!backcasts) {
    throw new ConfigValidationError(
      'timesfm + xreg mode requires backcast. Ensure returnBackcast is available.',
    );
  }

  const residuals: Float32Array[] = [];
  for (let s = 0; s < numSeries; s++) {
    const trainLen = trainLens[s]!;
    const residual = new Float32Array(trainLen);
    const targetStart = inputLens[s]! - trainLen;
    const contextLen = backcasts[s]!.length;
    const backcastOffset = contextLen - trainLen;
    if (backcastOffset < 0) {
      throw new ConfigValidationError(
        `Series ${s}: backcast length (${contextLen}) is shorter than training length ` +
          `(${trainLen}). Ensure model maxContext >= longest input series.`,
      );
    }
    for (let t = 0; t < trainLen; t++) {
      residual[t] = params.inputs[s]![targetStart + t]! - backcasts[s]![backcastOffset + t]!;
    }
    residuals.push(residual);
  }

  // 3. Optionally normalize residual targets per series before fitting.
  let fitTargets = residuals;
  let stats: { mu: number; sigma: number }[] | null = null;
  if (doNormalize) {
    const normalized = normalizeXregTargets(residuals);
    fitTargets = normalized.normalized;
    stats = normalized.stats;
  }

  const flatY = new Float32Array(fitTargets.reduce((sum, r) => sum + r.length, 0));
  let offset = 0;
  for (const r of fitTargets) {
    flatY.set(r, offset);
    offset += r.length;
  }

  const beta = fitLinear(xTrain, flatY, ridge, params.maxRowsPerCol ?? 0);
  const yHatTest = xTest.mmul(columnVector(beta));

  // 4. Extract per-series xreg forecasts and denormalize if needed.
  const xregWarm: Float32Array[] = [];
  let testOffset = 0;
  for (let s = 0; s < numSeries; s++) {
    const arr = new Float32Array(testLens[s]!);
    for (let t = 0; t < testLens[s]!; t++) arr[t] = yHatTest.get(testOffset + t, 0);
    xregWarm.push(arr);
    testOffset += testLens[s]!;
  }
  const xregOutputs = stats ? renormalizeXregOutputs(xregWarm, stats) : xregWarm;

  // timesfm + xreg combines in raw target scale (TimesFM forecast is already
  // on the original input scale; xreg contribution is denormalized).
  return combineWithXreg(tsResult, xregOutputs);
}
