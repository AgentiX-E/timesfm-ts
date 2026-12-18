/**
 * Marginal quantile interpolation in normal-score space.
 *
 * TimesFM produces quantiles q10..q90 for each variate and horizon. A joint
 * sample provides a uniform draw u per (variate, horizon); this module maps u
 * to the corresponding marginal forecast value by interpolating the quantile
 * function in z = Φ⁻¹(u) space, with linear extrapolation capped at a
 * configurable normal score.
 */

import { ConfigValidationError } from '../errors.js';
import type { ForecastOutput } from '../types.js';
import { clamp, normInv } from './stats.js';

/** Probability levels of TimesFM quantiles q10..q90 (indices 1..9). */
export const MARGINAL_QUANTILE_LEVELS: readonly number[] = Object.freeze([
  0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
]);

/** Normal scores of {@link MARGINAL_QUANTILE_LEVELS}. */
const NORMAL_QUANTILE_LEVELS: readonly number[] = Object.freeze(
  MARGINAL_QUANTILE_LEVELS.map((p) => normInv(p)),
);

/** Maximum |z| used during extrapolation to keep tails bounded. */
export const MAX_NORMAL_SCORE = 6;

/**
 * Evaluate the inverse marginal CDF at uniform probability `u` for a single
 * (variate, horizon) pair.
 *
 * @param quantiles  Per-variate quantile arrays [mean, q10, ..., q90][h].
 * @param h          Horizon index.
 * @param u          Uniform probability in (0, 1); clamped defensively.
 * @param fallback   Point forecast used if interpolation is invalid.
 */
export function inverseMarginalQuantile(
  quantiles: readonly Float32Array[],
  h: number,
  u: number,
  fallback: number,
): number {
  if (!Number.isFinite(u) || !Number.isFinite(fallback)) return fallback;
  if (quantiles.length < 10) return fallback;
  const clippedU = clamp(u, 1e-12, 1 - 1e-12);
  let z = normInv(clippedU);
  if (z > MAX_NORMAL_SCORE) z = MAX_NORMAL_SCORE;
  else if (z < -MAX_NORMAL_SCORE) z = -MAX_NORMAL_SCORE;

  const values: number[] = [];
  for (let k = 0; k < MARGINAL_QUANTILE_LEVELS.length; k++) {
    const array = quantiles[k + 1]!;
    const value = array[h];
    if (value === undefined || !Number.isFinite(value)) return fallback;
    values.push(value);
  }
  // Enforce a non-decreasing quantile function defensively.
  for (let k = 1; k < values.length; k++) {
    if (values[k]! < values[k - 1]!) values[k] = values[k - 1]!;
  }

  let result: number;
  const firstZ = NORMAL_QUANTILE_LEVELS[0]!;
  const lastZ = NORMAL_QUANTILE_LEVELS[NORMAL_QUANTILE_LEVELS.length - 1]!;
  if (z <= firstZ) {
    const slope = (values[1]! - values[0]!) / (NORMAL_QUANTILE_LEVELS[1]! - firstZ);
    result = values[0]! + slope * (z - firstZ);
  } else if (z >= lastZ) {
    const slope = (values[8]! - values[7]!) / (lastZ - NORMAL_QUANTILE_LEVELS[7]!);
    result = values[8]! + slope * (z - lastZ);
  } else {
    let upper = 1;
    while (upper < NORMAL_QUANTILE_LEVELS.length - 1 && z > NORMAL_QUANTILE_LEVELS[upper]!) {
      upper++;
    }
    const zLo = NORMAL_QUANTILE_LEVELS[upper - 1]!;
    const zHi = NORMAL_QUANTILE_LEVELS[upper]!;
    const frac = (z - zLo) / (zHi - zLo);
    result = values[upper - 1]! + frac * (values[upper]! - values[upper - 1]!);
  }
  return result;
}

/**
 * Validate that a marginal forecast matches the expected shapes and has
 * finite point forecasts for the requested horizon.
 */
export function validateMarginalOutput(
  output: ForecastOutput,
  nVariates: number,
  horizon: number,
): void {
  if (!output || !Array.isArray(output.pointForecast) || !Array.isArray(output.quantileForecast)) {
    throw new ConfigValidationError('Marginal forecast output is missing point or quantile data.');
  }
  if (output.pointForecast.length !== nVariates) {
    throw new ConfigValidationError(
      `Marginal forecast has ${output.pointForecast.length} series, expected ${nVariates}.`,
    );
  }
  if (output.quantileForecast.length !== nVariates) {
    throw new ConfigValidationError(
      `Marginal quantile forecast has ${output.quantileForecast.length} series, expected ${nVariates}.`,
    );
  }
  for (let i = 0; i < nVariates; i++) {
    const point = output.pointForecast[i]!;
    const quantiles = output.quantileForecast[i]!;
    if (point.length < horizon) {
      throw new ConfigValidationError(
        `Point forecast for variate ${i} has length ${point.length}, expected at least ${horizon}.`,
      );
    }
    if (!Array.isArray(quantiles) || quantiles.length !== 10) {
      throw new ConfigValidationError(
        `Quantile forecast for variate ${i} must have 10 quantile arrays (mean + q10..q90).`,
      );
    }
    for (let q = 0; q < 10; q++) {
      if (!(quantiles[q] instanceof Float32Array) || quantiles[q]!.length < horizon) {
        throw new ConfigValidationError(
          `Quantile forecast for variate ${i}, level index ${q} is shorter than horizon ${horizon}.`,
        );
      }
    }
    for (let h = 0; h < horizon; h++) {
      if (!Number.isFinite(point[h]!)) {
        throw new ConfigValidationError(
          `Point forecast for variate ${i} contains a non-finite value at horizon ${h}.`,
        );
      }
    }
  }
}
