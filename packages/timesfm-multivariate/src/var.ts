/**
 * Ridge VAR(p) model for cross-variate lead-lag and feedback in residual
 * normal scores.
 *
 * The lag order is selected by BIC over 0..maxLag. Coefficient matrices are
 * stabilized so the companion-matrix spectral radius stays below
 * `varianceRetention` (default 0.98).
 */

import { ConfigValidationError } from '@agentix-e/timesfm-core';
import { EigenvalueDecomposition, Matrix } from 'ml-matrix';
import { matMul, solveLinear, zeros } from './linalg';

/** Options for VAR fitting. */
export interface VarFitOptions {
  /** Maximum lag order considered. */
  maxLag: number;
  /** Ridge penalty (scaled by the number of rows). */
  ridge: number;
  /** Upper bound on the companion-matrix spectral radius. */
  varianceRetention: number;
}

/** Result of fitting a Ridge VAR model. */
export interface VarFitResult {
  /** Selected lag order; 0 means an intercept-only (white-noise) model won BIC. */
  lag: number;
  /** coefficients[lagIndex][outputVariate][inputVariate]. */
  coefficients: number[][][];
  /** Per-variate innovation standard deviations under the final coefficients. */
  innovationStd: number[];
  /** Companion-matrix spectral radius after stabilization. */
  spectralRadius: number;
  /** Whether coefficients were rescaled to enforce stationarity. */
  stabilized: boolean;
  /** BIC per candidate lag (index 0 is the white-noise model). */
  bicByLag: number[];
  /** Innovation rows used to estimate the innovation correlation matrix. */
  innovations: number[][];
  /** Number of rows entering the selected VAR regression. */
  rowsUsed: number;
}

function spectralRadiusOfCompanion(coefficients: readonly number[][][], d: number): number {
  const p = coefficients.length;
  const size = p * d;
  const companion = zeros(size, size);
  for (let i = 0; i < d; i++) {
    for (let l = 0; l < p; l++) {
      for (let j = 0; j < d; j++) {
        companion[i]![l * d + j] = coefficients[l]![i]![j]!;
      }
    }
  }
  for (let r = d; r < size; r++) companion[r]![r - d] = 1;
  const decomposition = new EigenvalueDecomposition(new Matrix(companion));
  const real = decomposition.realEigenvalues;
  const imaginary = decomposition.imaginaryEigenvalues;
  let radius = 0;
  for (let i = 0; i < real.length; i++) {
    const magnitude = Math.hypot(real[i]!, imaginary[i]!);
    if (magnitude > radius) radius = magnitude;
  }
  return radius;
}

/**
 * Fit a Ridge VAR(p) to a contiguous multivariate normal-score sequence.
 *
 * `series` is shaped [time][variate]. Columns are centered before fitting.
 */
export function fitVarModel(
  series: readonly (readonly number[])[],
  options: VarFitOptions,
): VarFitResult {
  if (series.length < 2) {
    throw new ConfigValidationError('VAR fitting requires at least two observations.');
  }
  const d = series[0]!.length;
  if (d === 0) {
    throw new ConfigValidationError('VAR fitting requires at least one variate.');
  }
  for (let t = 0; t < series.length; t++) {
    if (series[t]!.length !== d) {
      throw new ConfigValidationError('VAR series rows must all have the same length.');
    }
    for (let i = 0; i < d; i++) {
      if (!Number.isFinite(series[t]![i]!)) {
        throw new ConfigValidationError(`VAR series contains a non-finite value at [${t}, ${i}].`);
      }
    }
  }
  if (!Number.isInteger(options.maxLag) || options.maxLag < 0) {
    throw new ConfigValidationError(
      `maxLag must be a non-negative integer, got ${options.maxLag}.`,
    );
  }
  if (!Number.isFinite(options.ridge) || options.ridge < 0) {
    throw new ConfigValidationError(
      `ridge must be a non-negative finite number, got ${options.ridge}.`,
    );
  }
  if (!(options.varianceRetention > 0 && options.varianceRetention <= 1)) {
    throw new ConfigValidationError(
      `varianceRetention must be in (0, 1], got ${options.varianceRetention}.`,
    );
  }
  const n = series.length;
  // Center each column globally.
  const means = new Array<number>(d).fill(0);
  for (let t = 0; t < n; t++) {
    for (let i = 0; i < d; i++) means[i] = means[i]! + series[t]![i]!;
  }
  for (let i = 0; i < d; i++) means[i] = means[i]! / n;
  const z: number[][] = [];
  for (let t = 0; t < n; t++) {
    const row = new Array<number>(d);
    for (let i = 0; i < d; i++) row[i] = series[t]![i]! - means[i]!;
    z.push(row);
  }

  const maxLag = Math.min(options.maxLag, n - 1);
  const bicByLag: number[] = [];
  // p = 0: centered white-noise model evaluated over all rows.
  let baseSum = 0;
  for (let i = 0; i < d; i++) {
    let v = 0;
    for (let t = 0; t < n; t++) v += z[t]![i]! * z[t]![i]!;
    const sigma2 = v / n;
    baseSum += Math.log(sigma2 + 1e-12);
  }
  bicByLag.push(n * baseSum);

  let bestLag = 0;
  let bestBic = bicByLag[0]!;
  let bestCoefficients: number[][][] = [];

  for (let p = 1; p <= maxLag; p++) {
    const m = n - p;
    const featureDim = p * d;
    if (m < featureDim + 2) {
      bicByLag.push(Infinity);
      continue;
    }
    const xtx = zeros(featureDim, featureDim);
    // Build the design matrix and compute XᵀX and XᵀY explicitly.
    const xMatrix: number[][] = [];
    const yMatrix: number[][] = [];
    for (let r = 0; r < m; r++) {
      const t = p + r;
      const xRow = new Array<number>(featureDim);
      for (let lag = 1; lag <= p; lag++) {
        for (let j = 0; j < d; j++) xRow[(lag - 1) * d + j] = z[t - lag]![j]!;
      }
      xMatrix.push(xRow);
      yMatrix.push(z[t]!);
    }
    for (let a = 0; a < featureDim; a++) {
      for (let b = 0; b < featureDim; b++) {
        let sum = 0;
        for (let r = 0; r < m; r++) sum += xMatrix[r]![a]! * xMatrix[r]![b]!;
        xtx[a]![b] = sum;
      }
    }
    for (let a = 0; a < featureDim; a++) xtx[a]![a] = xtx[a]![a]! + options.ridge * m + 1e-10;
    const xty = zeros(featureDim, d);
    for (let a = 0; a < featureDim; a++) {
      for (let r = 0; r < m; r++) {
        const factor = xMatrix[r]![a]!;
        for (let i = 0; i < d; i++) xty[a]![i] = xty[a]![i]! + factor * yMatrix[r]![i]!;
      }
    }
    const beta = solveLinear(xtx, xty);
    const yHat = matMul(xMatrix, beta);
    let sumLog = 0;
    for (let i = 0; i < d; i++) {
      let v = 0;
      for (let r = 0; r < m; r++) {
        const residual = yMatrix[r]![i]! - yHat[r]![i]!;
        v += residual * residual;
      }
      sumLog += Math.log(v / m + 1e-12);
    }
    const bic = m * sumLog + p * d * d * Math.log(m);
    bicByLag.push(bic);
    if (bic < bestBic) {
      bestBic = bic;
      bestLag = p;
      const coefficients: number[][][] = [];
      for (let l = 0; l < p; l++) {
        const matrices: number[][] = [];
        for (let i = 0; i < d; i++) matrices.push(new Array<number>(d).fill(0));
        for (let j = 0; j < d; j++) {
          for (let i = 0; i < d; i++) {
            matrices[i]![j] = beta[l * d + j]![i]!;
          }
        }
        coefficients.push(matrices);
      }
      bestCoefficients = coefficients;
    }
  }

  if (bestLag === 0) {
    const innovationStd: number[] = [];
    for (let i = 0; i < d; i++) {
      let v = 0;
      for (let t = 0; t < n; t++) v += z[t]![i]! * z[t]![i]!;
      innovationStd.push(Math.sqrt(v / n));
    }
    return {
      lag: 0,
      coefficients: [],
      innovationStd,
      spectralRadius: 0,
      stabilized: false,
      bicByLag,
      innovations: z.map((row) => [...row]),
      rowsUsed: n,
    };
  }

  const rowsUsed = n - bestLag;
  let spectralRadius = spectralRadiusOfCompanion(bestCoefficients, d);
  let stabilized = false;
  if (spectralRadius >= options.varianceRetention) {
    const factor = options.varianceRetention / spectralRadius;
    for (const matrix of bestCoefficients) {
      for (const row of matrix) {
        for (let j = 0; j < row.length; j++) row[j] = row[j]! * factor;
      }
    }
    stabilized = true;
    spectralRadius = spectralRadiusOfCompanion(bestCoefficients, d);
  }

  // Recompute innovations and their marginal standard deviations.
  const innovations: number[][] = [];
  for (let t = bestLag; t < n; t++) {
    const prediction = new Array<number>(d).fill(0);
    for (let l = 0; l < bestLag; l++) {
      const lagRow = z[t - 1 - l]!;
      for (let i = 0; i < d; i++) {
        let sum = 0;
        for (let j = 0; j < d; j++) sum += bestCoefficients[l]![i]![j]! * lagRow[j]!;
        prediction[i] = prediction[i]! + sum;
      }
    }
    const residual = new Array<number>(d);
    for (let i = 0; i < d; i++) residual[i] = z[t]![i]! - prediction[i]!;
    innovations.push(residual);
  }
  const innovationStd: number[] = [];
  for (let i = 0; i < d; i++) {
    let v = 0;
    for (const row of innovations) v += row[i]! * row[i]!;
    innovationStd.push(Math.sqrt(v / Math.max(innovations.length, 1)));
  }
  return {
    lag: bestLag,
    coefficients: bestCoefficients,
    innovationStd,
    spectralRadius,
    stabilized,
    bicByLag,
    innovations,
    rowsUsed,
  };
}
