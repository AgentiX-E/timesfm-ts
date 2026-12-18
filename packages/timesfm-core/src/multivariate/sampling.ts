/**
 * Joint sample generation from marginal forecast distributions and a fitted
 * dependence model.
 *
 * Two dependence mechanisms are supported:
 *   - `copula` mode: Gaussian or Student-t copula with separable correlation
 *     Σ = T(horizonRho) ⊗ R across forecast horizons and variates.
 *   - `var` mode: Ridge VAR(p) recursion on residual normal scores with
 *     correlated Gaussian innovations.
 */

import { ConfigValidationError } from '../errors.js';
import type { ForecastOutput } from '../types.js';
import { correlationCholesky } from './copula.js';
import { ar1CorrelationMatrix, cholesky } from './linalg.js';
import { inverseMarginalQuantile, validateMarginalOutput } from './marginal.js';
import { SeededRandom } from './random.js';
import { normCdf, sampleQuantile, tCdf } from './stats.js';
import type { AggregateQuantileOutput, JointSampleResult, SampleOptions } from './types.js';
import { validateDependenceModel } from './validate.js';

/** Default number of joint samples. */
export const DEFAULT_SAMPLES = 200;
/** Default PRNG seed. */
export const DEFAULT_SEED = 42;

function validateSampleCount(value: number): number {
  if (!Number.isInteger(value) || value < 1 || value > 100000) {
    throw new ConfigValidationError(
      `samples must be an integer between 1 and 100000, got ${value}.`,
    );
  }
  return value;
}

/**
 * Generate deterministic joint sample paths for the given marginal forecast.
 */
export function generateJointSamples(
  output: ForecastOutput,
  rawModel: unknown,
  options: SampleOptions = {},
): JointSampleResult {
  const model = validateDependenceModel(rawModel);
  const nVariates = model.nVariates;
  const horizon = options.horizon ?? output.pointForecast?.[0]?.length ?? 0;
  if (!Number.isInteger(horizon) || horizon < 1) {
    throw new ConfigValidationError(`horizon must be a positive integer, got ${horizon}.`);
  }
  validateMarginalOutput(output, nVariates, horizon);
  const sampleCount = validateSampleCount(options.samples ?? DEFAULT_SAMPLES);
  const seed = options.seed ?? DEFAULT_SEED;
  const rng = new SeededRandom(seed);
  const samples: Float32Array[][] = [];
  const correlationFactor = correlationCholesky(model.correlation);

  if (model.mode === 'copula') {
    const horizonCorrelation =
      horizon === 1 ? [[1]] : ar1CorrelationMatrix(horizon, model.horizonRho);
    const horizonFactor = cholesky(horizonCorrelation);
    const isStudentT = model.copula === 't';
    const df = model.df ?? 0;
    for (let s = 0; s < sampleCount; s++) {
      const draw: Float32Array[] = [];
      for (let i = 0; i < nVariates; i++) draw.push(new Float32Array(horizon));
      // Generate iid normal matrix e[h][i] and apply cross-variate factor.
      const cross: number[][] = [];
      for (let h = 0; h < horizon; h++) {
        const row = new Array<number>(nVariates);
        const independent = new Array<number>(nVariates);
        for (let j = 0; j < nVariates; j++) independent[j] = rng.normal();
        for (let i = 0; i < nVariates; i++) {
          let sum = 0;
          for (let j = 0; j <= i; j++) sum += correlationFactor[i]![j]! * independent[j]!;
          row[i] = sum;
        }
        cross.push(row);
      }
      // Apply horizon AR(1) factor for each variate, then map through marginals.
      const scale = isStudentT ? Math.sqrt(df / rng.chiSquare(df)) : 1;
      for (let h = 0; h < horizon; h++) {
        for (let i = 0; i < nVariates; i++) {
          let latent = 0;
          for (let h2 = 0; h2 <= h; h2++) {
            latent += horizonFactor[h]![h2]! * cross[h2]![i]!;
          }
          const u = isStudentT ? tCdf(latent * scale, df) : normCdf(latent);
          draw[i]![h] = inverseMarginalQuantile(
            output.quantileForecast[i]!,
            h,
            u,
            output.pointForecast[i]![h]!,
          );
        }
      }
      samples.push(draw);
    }
    return {
      samples,
      copula: model.copula,
      df: model.df,
      seed,
      sampleCount,
    };
  }

  // VAR mode.
  const lags = model.coefficients.length;
  const initial = options.initialState ?? new Array<number>(lags * nVariates).fill(0);
  if (initial.length !== lags * nVariates) {
    throw new ConfigValidationError(
      `initialState must have length ${lags * nVariates}, got ${initial.length}.`,
    );
  }
  for (const value of initial) {
    if (!Number.isFinite(value)) {
      throw new ConfigValidationError('initialState must contain only finite numbers.');
    }
  }
  for (let s = 0; s < sampleCount; s++) {
    const draw: Float32Array[] = [];
    for (let i = 0; i < nVariates; i++) draw.push(new Float32Array(horizon));
    // History blocks ordered oldest -> newest, each block is a variate vector.
    const history: number[][] = [];
    for (let k = 0; k < lags; k++) {
      history.push(initial.slice(k * nVariates, (k + 1) * nVariates));
    }
    for (let h = 0; h < horizon; h++) {
      const eta = new Array<number>(nVariates);
      for (let i = 0; i < nVariates; i++) eta[i] = rng.normal();
      const innovation = new Array<number>(nVariates);
      for (let i = 0; i < nVariates; i++) {
        let sum = 0;
        for (let j = 0; j <= i; j++) sum += correlationFactor[i]![j]! * eta[j]!;
        innovation[i] = model.innovationStd[i]! * sum;
      }
      const z = new Array<number>(nVariates);
      for (let i = 0; i < nVariates; i++) {
        let value = innovation[i]!;
        for (let l = 0; l < lags; l++) {
          const past = history[lags - 1 - l]!;
          for (let j = 0; j < nVariates; j++) {
            value += model.coefficients[l]![i]![j]! * past[j]!;
          }
        }
        z[i] = value;
        const u = normCdf(value);
        draw[i]![h] = inverseMarginalQuantile(
          output.quantileForecast[i]!,
          h,
          u,
          output.pointForecast[i]![h]!,
        );
      }
      history.shift();
      history.push(z);
    }
    samples.push(draw);
  }
  return {
    samples,
    copula: model.copula,
    df: model.df,
    seed,
    sampleCount,
  };
}

/**
 * Compute per-horizon quantiles of a weighted aggregate of joint samples.
 *
 * The aggregate for sample s at horizon h is Σ_i weights[i] · sample[s][i][h].
 */
export function aggregateSampleQuantiles(
  samples: readonly (readonly Float32Array[])[],
  weights: readonly number[],
  levels: readonly number[] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
): AggregateQuantileOutput {
  if (!Array.isArray(samples) || samples.length === 0) {
    throw new ConfigValidationError('samples must be a non-empty array.');
  }
  if (!Array.isArray(weights) || weights.length !== samples[0]!.length) {
    throw new ConfigValidationError(
      `weights must have length ${samples[0]!.length}, got ${weights.length}.`,
    );
  }
  for (const w of weights) {
    if (!Number.isFinite(w)) {
      throw new ConfigValidationError('weights must be finite numbers.');
    }
  }
  if (!Array.isArray(levels) || levels.length === 0) {
    throw new ConfigValidationError('levels must be a non-empty array.');
  }
  for (const level of levels) {
    if (!Number.isFinite(level) || !(level > 0 && level < 1)) {
      throw new ConfigValidationError(`Quantile levels must lie in (0, 1), got ${level}.`);
    }
  }
  const nVariates = weights.length;
  const horizon = samples[0]![0]?.length ?? 0;
  if (horizon < 1) {
    throw new ConfigValidationError('samples must contain at least one horizon step.');
  }
  for (const sample of samples) {
    if (sample.length !== nVariates) {
      throw new ConfigValidationError('All samples must share the same number of variates.');
    }
    for (const series of sample) {
      if (series.length !== horizon) {
        throw new ConfigValidationError('All sample series must share the same horizon length.');
      }
      for (let h = 0; h < horizon; h++) {
        if (!Number.isFinite(series[h]!)) {
          throw new ConfigValidationError('samples contain a non-finite value.');
        }
      }
    }
  }
  const pointForecast = new Float32Array(horizon);
  const quantileForecast: Float32Array[] = levels.map(() => new Float32Array(horizon));
  for (let h = 0; h < horizon; h++) {
    const aggregate = new Array<number>(samples.length);
    for (let s = 0; s < samples.length; s++) {
      let sum = 0;
      for (let i = 0; i < nVariates; i++) sum += weights[i]! * samples[s]![i]![h]!;
      aggregate[s] = sum;
    }
    pointForecast[h] = sampleQuantile(aggregate, 0.5);
    for (let k = 0; k < levels.length; k++) {
      quantileForecast[k]![h] = sampleQuantile(aggregate, levels[k]!);
    }
  }
  return { pointForecast, quantileForecast, levels: [...levels] };
}

/**
 * Estimate the probability of an event defined by a predicate over a joint
 * sample (all variates at all horizons).
 */
export function eventProbability(
  samples: readonly (readonly Float32Array[])[],
  predicate: (sample: readonly Float32Array[]) => boolean,
): number {
  if (!Array.isArray(samples) || samples.length === 0) {
    throw new ConfigValidationError('samples must be a non-empty array.');
  }
  let hits = 0;
  for (const sample of samples) {
    if (predicate(sample)) hits++;
  }
  return hits / samples.length;
}
