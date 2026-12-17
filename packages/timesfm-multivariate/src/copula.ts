/**
 * Copula estimation: OAS-shrunk correlation matrices, Student-t df profile
 * likelihood, and Gaussian/Student-t copula log-likelihoods.
 *
 * References:
 *   - Chen, Wiesel, Eldar & Hero (2010), "Shrinkage algorithms for MMSE
 *     covariance estimation", IEEE Trans. Signal Processing 58(10).
 *   - Demarta & McNeil (2005), "The t copula and related copulas",
 *     International Statistical Review 73(1).
 */

import { ConfigValidationError } from '@agentix-e/timesfm-core';
import { cholesky, ensurePSDCorrelation, invertMatrix, logDetPSD } from './linalg';
import { clamp, logGamma, normInv, tInv } from './stats';

/** Result of fitting a correlation matrix with OAS shrinkage. */
export interface CorrelationFit {
  correlation: number[][];
  shrinkage: number;
  sampleSize: number;
}

/**
 * Estimate a correlation matrix from observations with Oracle Approximating
 * Shrinkage (OAS) toward a scaled identity, then repair it to be positive
 * definite. Constant columns are treated as independent of the others.
 */
export function fitCorrelation(rows: readonly (readonly number[])[]): CorrelationFit {
  if (rows.length === 0) {
    throw new ConfigValidationError('Cannot estimate a correlation matrix from zero rows.');
  }
  const n = rows.length;
  const d = rows[0]!.length;
  if (d === 0) {
    throw new ConfigValidationError('Correlation matrix requires at least one variate.');
  }
  for (let r = 0; r < n; r++) {
    const row = rows[r]!;
    if (row.length !== d) {
      throw new ConfigValidationError('Correlation input rows must have equal length.');
    }
    for (let c = 0; c < d; c++) {
      if (!Number.isFinite(row[c]!)) {
        throw new ConfigValidationError(
          `Correlation input contains a non-finite value at [${r}, ${c}].`,
        );
      }
    }
  }
  if (d === 1) {
    return { correlation: [[1]], shrinkage: 1, sampleSize: n };
  }
  // Center and standardize each column.
  const means = new Array<number>(d).fill(0);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < d; c++) means[c] = means[c]! + rows[r]![c]!;
  }
  for (let c = 0; c < d; c++) means[c] = means[c]! / n;
  const stds = new Array<number>(d).fill(0);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < d; c++) {
      const diff = rows[r]![c]! - means[c]!;
      stds[c] = stds[c]! + diff * diff;
    }
  }
  for (let c = 0; c < d; c++) stds[c] = Math.sqrt(stds[c]! / n);
  const z: number[][] = [];
  for (let r = 0; r < n; r++) {
    const row = new Array<number>(d);
    for (let c = 0; c < d; c++) {
      const std = stds[c]!;
      row[c] = std > 1e-12 ? (rows[r]![c]! - means[c]!) / std : 0;
    }
    z.push(row);
  }
  // Sample correlation matrix S = ZᵀZ / n.
  const s: number[][] = [];
  for (let i = 0; i < d; i++) {
    const row = new Array<number>(d).fill(0);
    for (let j = 0; j < d; j++) {
      let sum = 0;
      for (let r = 0; r < n; r++) sum += z[r]![i]! * z[r]![j]!;
      row[j] = sum / n;
    }
    s.push(row);
  }
  let traceS = 0;
  let traceS2 = 0;
  for (let i = 0; i < d; i++) {
    traceS += s[i]![i]!;
    for (let j = 0; j < d; j++) traceS2 += s[i]![j]! * s[i]![j]!;
  }
  const mu = traceS / d;
  const numerator = (1 - 2 / d) * traceS2 + traceS * traceS;
  const denominator = (n + 1 - 2 / d) * (traceS2 - (traceS * traceS) / d);
  let shrinkage: number;
  if (denominator > 1e-15) {
    shrinkage = clamp(numerator / denominator, 0, 1);
  } else {
    shrinkage = 1;
  }
  // Shrunk covariance toward mu * I, then convert back to a correlation matrix.
  const sigma: number[][] = [];
  for (let i = 0; i < d; i++) {
    const row = new Array<number>(d).fill(0);
    for (let j = 0; j < d; j++) {
      row[j] = (1 - shrinkage) * s[i]![j]! + (i === j ? shrinkage * mu : 0);
    }
    sigma.push(row);
  }
  const corr = new Array<number[]>(d);
  for (let i = 0; i < d; i++) corr[i] = new Array<number>(d).fill(0);
  for (let i = 0; i < d; i++) {
    const di = sigma[i]![i]!;
    for (let j = 0; j < d; j++) {
      if (i === j) {
        corr[i]![j] = 1;
      } else if (di > 1e-12 && sigma[j]![j]! > 1e-12) {
        corr[i]![j] = sigma[i]![j]! / Math.sqrt(di * sigma[j]![j]!);
      } else {
        corr[i]![j] = 0;
      }
    }
  }
  return { correlation: ensurePSDCorrelation(corr), shrinkage, sampleSize: n };
}

/** Result of selecting between Gaussian and Student-t copulas. */
export interface CopulaSelection {
  copula: 'gaussian' | 't';
  df: number | null;
  logLikGaussian: number;
  logLikBest: number;
  bestDf: number | null;
}

/** Default grid of degrees of freedom for profile likelihood. */
export const DEFAULT_DF_GRID: readonly number[] = Object.freeze([
  2.5, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100,
]);

/** Options for copula family selection. */
export interface CopulaSelectionOptions {
  copula?: 'auto' | 'gaussian' | 't';
  df?: number;
  dfGrid?: readonly number[];
  maxLikelihoodRows?: number;
}

/** Log-likelihood of the Gaussian copula at pseudo-observations. */
export function gaussianCopulaLogLikelihood(
  pseudoRows: readonly (readonly number[])[],
  correlation: readonly (readonly number[])[],
): number {
  const rInv = invertMatrix(correlation);
  const logDet = logDetPSD(correlation);
  let total = 0;
  for (const row of pseudoRows) {
    const q = row.map((u) => normInv(clamp(u, 1e-12, 1 - 1e-12)));
    let quad = 0;
    for (let i = 0; i < q.length; i++) {
      let riq = 0;
      for (let j = 0; j < q.length; j++) riq += rInv[i]![j]! * q[j]!;
      quad += q[i]! * riq;
    }
    let sumSq = 0;
    for (const value of q) sumSq += value * value;
    total += -0.5 * logDet - 0.5 * quad + 0.5 * sumSq;
  }
  return total;
}

/** Log-likelihood of the Student-t copula at pseudo-observations for a fixed df. */
export function studentTCopulaLogLikelihood(
  pseudoRows: readonly (readonly number[])[],
  correlation: readonly (readonly number[])[],
  df: number,
): number {
  if (!(df > 0) || !Number.isFinite(df)) {
    throw new ConfigValidationError(`Student-t copula df must be positive, got ${df}.`);
  }
  const d = correlation.length;
  const rInv = invertMatrix(correlation);
  const logDet = logDetPSD(correlation);
  let total = 0;
  const jointConst = logGamma((df + d) / 2) - logGamma(df / 2) - 0.5 * logDet;
  const marginConst = d * (logGamma((df + 1) / 2) - logGamma(df / 2));
  for (const row of pseudoRows) {
    const t = row.map((u) => tInv(clamp(u, 1e-12, 1 - 1e-12), df));
    let quad = 0;
    for (let i = 0; i < d; i++) {
      let riq = 0;
      for (let j = 0; j < d; j++) riq += rInv[i]![j]! * t[j]!;
      quad += t[i]! * riq;
    }
    let marginLog = 0;
    for (let i = 0; i < d; i++) marginLog += Math.log(1 + (t[i]! * t[i]!) / df);
    total +=
      jointConst -
      marginConst -
      ((df + d) / 2) * Math.log(1 + quad / df) +
      ((df + 1) / 2) * marginLog;
  }
  return total;
}

/**
 * Select between Gaussian and Student-t copulas using profile likelihood on
 * pseudo-observations. At most `maxLikelihoodRows` evenly spaced rows are
 * used for the Student-t search to keep calibration fast.
 */
export function selectCopula(
  pseudoRows: readonly (readonly number[])[],
  correlation: readonly (readonly number[])[],
  options: CopulaSelectionOptions = {},
): CopulaSelection {
  if (pseudoRows.length === 0) {
    throw new ConfigValidationError('Cannot select a copula from zero observations.');
  }
  const d = pseudoRows[0]!.length;
  if (correlation.length !== d || correlation.some((row) => row.length !== d)) {
    throw new ConfigValidationError(
      'Copula correlation matrix dimension does not match observations.',
    );
  }
  const requested = options.copula ?? 'auto';
  if (requested !== 'auto' && requested !== 'gaussian' && requested !== 't') {
    throw new ConfigValidationError(
      `Unknown copula "${String(requested)}". Use gaussian, t or auto.`,
    );
  }
  if (options.df !== undefined && (!Number.isFinite(options.df) || !(options.df > 0))) {
    throw new ConfigValidationError(`Student-t df must be positive, got ${options.df}.`);
  }
  const maxRows = options.maxLikelihoodRows ?? 512;
  if (!Number.isInteger(maxRows) || maxRows < 1) {
    throw new ConfigValidationError(
      `maxLikelihoodRows must be a positive integer, got ${maxRows}.`,
    );
  }
  let rows: readonly (readonly number[])[] = pseudoRows;
  if (pseudoRows.length > maxRows) {
    const sampled: (readonly number[])[] = [];
    for (let i = 0; i < maxRows; i++) {
      const index = Math.floor((i * pseudoRows.length) / maxRows);
      sampled.push(pseudoRows[index]!);
    }
    rows = sampled;
  }
  const logLikGaussian = gaussianCopulaLogLikelihood(rows, correlation);
  if (requested === 'gaussian') {
    return {
      copula: 'gaussian',
      df: null,
      logLikGaussian,
      logLikBest: logLikGaussian,
      bestDf: null,
    };
  }
  const explicitDf = options.df;
  if (explicitDf !== undefined) {
    const logLik = studentTCopulaLogLikelihood(rows, correlation, explicitDf);
    return {
      copula: 't',
      df: explicitDf,
      logLikGaussian,
      logLikBest: logLik,
      bestDf: explicitDf,
    };
  }
  const grid = options.dfGrid ?? DEFAULT_DF_GRID;
  if (grid.length === 0) {
    throw new ConfigValidationError('Student-t df grid must not be empty.');
  }
  let bestDf = grid[0]!;
  let bestLogLik = -Infinity;
  for (const df of grid) {
    if (!Number.isFinite(df) || !(df > 0)) {
      throw new ConfigValidationError(`df grid entries must be positive, got ${df}.`);
    }
    const logLik = studentTCopulaLogLikelihood(rows, correlation, df);
    if (logLik > bestLogLik) {
      bestLogLik = logLik;
      bestDf = df;
    }
  }
  if (requested === 't' || bestLogLik > logLikGaussian) {
    return {
      copula: 't',
      df: bestDf,
      logLikGaussian,
      logLikBest: bestLogLik,
      bestDf,
    };
  }
  return {
    copula: 'gaussian',
    df: null,
    logLikGaussian,
    logLikBest: logLikGaussian,
    bestDf: null,
  };
}

/** Factorize a correlation matrix into its lower Cholesky factor. */
export function correlationCholesky(correlation: readonly (readonly number[])[]): number[][] {
  return cholesky(correlation);
}
