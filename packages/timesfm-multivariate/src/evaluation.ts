/**
 * Proper scoring rules and calibration diagnostics for joint forecasts.
 *
 * Implements the multivariate Energy Score (Gneiting & Raftery, 2007) and
 * Variogram Score (Scheuerer & Hamill, 2015), plus marginal interval coverage.
 */

import { ConfigValidationError } from '@agentix-e/timesfm-core';
import { sampleQuantile } from './stats';
import type { JointEvaluation } from './types';

function validateSamplesAndObservations(
  samples: readonly (readonly Float32Array[])[],
  observations: readonly Float32Array[],
): { sampleCount: number; nVariates: number; horizon: number } {
  if (!Array.isArray(samples) || samples.length === 0) {
    throw new ConfigValidationError('samples must be a non-empty array.');
  }
  if (!Array.isArray(observations) || observations.length === 0) {
    throw new ConfigValidationError('observations must contain at least one variate.');
  }
  const nVariates = observations.length;
  const horizon = observations[0]!.length;
  if (horizon < 1) {
    throw new ConfigValidationError('observations must contain at least one horizon step.');
  }
  for (let i = 0; i < nVariates; i++) {
    if (observations[i]!.length !== horizon) {
      throw new ConfigValidationError('observations must share the same horizon length.');
    }
    for (let h = 0; h < horizon; h++) {
      if (!Number.isFinite(observations[i]![h]!)) {
        throw new ConfigValidationError('observations contain a non-finite value.');
      }
    }
  }
  for (const sample of samples) {
    if (sample.length !== nVariates) {
      throw new ConfigValidationError('Each sample must have the same number of variates.');
    }
    for (const series of sample) {
      if (series.length !== horizon) {
        throw new ConfigValidationError('Each sample series must match the observation horizon.');
      }
      for (let h = 0; h < horizon; h++) {
        if (!Number.isFinite(series[h]!)) {
          throw new ConfigValidationError('samples contain a non-finite value.');
        }
      }
    }
  }
  return { sampleCount: samples.length, nVariates, horizon };
}

function flattenSamples(samples: readonly (readonly Float32Array[])[]): Float64Array[] {
  return samples.map((sample) => {
    const series = sample[0]!;
    const horizon = series.length;
    const d = sample.length;
    const flat = new Float64Array(d * horizon);
    for (let i = 0; i < d; i++) {
      for (let h = 0; h < horizon; h++) flat[i * horizon + h] = sample[i]![h]!;
    }
    return flat;
  });
}

function flattenObservations(observations: readonly Float32Array[]): Float64Array {
  const d = observations.length;
  const horizon = observations[0]!.length;
  const flat = new Float64Array(d * horizon);
  for (let i = 0; i < d; i++) {
    for (let h = 0; h < horizon; h++) flat[i * horizon + h] = observations[i]![h]!;
  }
  return flat;
}

/** Multivariate Energy Score (lower is better; strictly proper). */
export function energyScore(
  samples: readonly (readonly Float32Array[])[],
  observations: readonly Float32Array[],
): number {
  validateSamplesAndObservations(samples, observations);
  const vectors = flattenSamples(samples);
  const truth = flattenObservations(observations);
  const dim = truth.length;
  const sCount = vectors.length;
  let sumToTruth = 0;
  for (const vector of vectors) {
    let squared = 0;
    for (let k = 0; k < dim; k++) {
      const diff = vector[k]! - truth[k]!;
      squared += diff * diff;
    }
    sumToTruth += Math.sqrt(squared);
  }
  let pairwise = 0;
  for (let s = 0; s < sCount; s++) {
    const a = vectors[s]!;
    for (let t = 0; t < sCount; t++) {
      const b = vectors[t]!;
      let squared = 0;
      for (let k = 0; k < dim; k++) {
        const diff = a[k]! - b[k]!;
        squared += diff * diff;
      }
      pairwise += Math.sqrt(squared);
    }
  }
  return sumToTruth / sCount - 0.5 * (pairwise / (sCount * sCount));
}

/** Variogram Score with exponent p (default 0.5; lower is better). */
export function variogramScore(
  samples: readonly (readonly Float32Array[])[],
  observations: readonly Float32Array[],
  p = 0.5,
): number {
  validateSamplesAndObservations(samples, observations);
  if (!Number.isFinite(p) || !(p > 0)) {
    throw new ConfigValidationError(`variogram exponent p must be positive, got ${p}.`);
  }
  const vectors = flattenSamples(samples);
  const truth = flattenObservations(observations);
  const dim = truth.length;
  const sCount = vectors.length;
  let total = 0;
  for (let i = 0; i < dim; i++) {
    for (let j = i + 1; j < dim; j++) {
      const truthDiff = Math.pow(Math.abs(truth[i]! - truth[j]!), p);
      let expectedDiff = 0;
      for (const vector of vectors) {
        expectedDiff += Math.pow(Math.abs(vector[i]! - vector[j]!), p);
      }
      expectedDiff /= sCount;
      const delta = truthDiff - expectedDiff;
      total += delta * delta;
    }
  }
  return total;
}

/** Mean absolute error between point forecasts and observations. */
export function maeForecast(
  pointForecast: readonly Float32Array[],
  observations: readonly Float32Array[],
): number {
  if (!Array.isArray(pointForecast) || pointForecast.length === 0) {
    throw new ConfigValidationError('pointForecast must contain at least one variate.');
  }
  if (pointForecast.length !== observations.length) {
    throw new ConfigValidationError('pointForecast and observations must have the same variates.');
  }
  let total = 0;
  let count = 0;
  for (let i = 0; i < pointForecast.length; i++) {
    const forecast = pointForecast[i]!;
    const truth = observations[i]!;
    if (forecast.length !== truth.length) {
      throw new ConfigValidationError('pointForecast and observations must have the same horizon.');
    }
    for (let h = 0; h < forecast.length; h++) {
      const diff = forecast[h]! - truth[h]!;
      if (!Number.isFinite(diff)) {
        throw new ConfigValidationError('pointForecast or observations contain non-finite values.');
      }
      total += Math.abs(diff);
      count++;
    }
  }
  if (count === 0) {
    throw new ConfigValidationError('Cannot compute MAE for empty series.');
  }
  return total / count;
}

/** Marginal central-interval empirical coverage across all variates/horizons. */
export function intervalCoverage(
  samples: readonly (readonly Float32Array[])[],
  observations: readonly Float32Array[],
  level = 0.8,
): number {
  const { sampleCount, nVariates, horizon } = validateSamplesAndObservations(samples, observations);
  if (!Number.isFinite(level) || !(level > 0 && level < 1)) {
    throw new ConfigValidationError(`coverage level must lie in (0, 1), got ${level}.`);
  }
  const alpha = (1 - level) / 2;
  let covered = 0;
  let total = 0;
  for (let i = 0; i < nVariates; i++) {
    for (let h = 0; h < horizon; h++) {
      const values = new Array<number>(sampleCount);
      for (let s = 0; s < sampleCount; s++) values[s] = samples[s]![i]![h]!;
      const lower = sampleQuantile(values, alpha);
      const upper = sampleQuantile(values, 1 - alpha);
      const observation = observations[i]![h]!;
      if (observation >= lower && observation <= upper) covered++;
      total++;
    }
  }
  return covered / total;
}

/** Compute the complete joint evaluation bundle. */
export function evaluateJointForecast(
  samples: readonly (readonly Float32Array[])[],
  pointForecast: readonly Float32Array[],
  observations: readonly Float32Array[],
  options: { variogramExponent?: number } = {},
): JointEvaluation {
  return {
    energyScore: energyScore(samples, observations),
    variogramScore: variogramScore(samples, observations, options.variogramExponent ?? 0.5),
    mae: maeForecast(pointForecast, observations),
    coverage80: intervalCoverage(samples, observations, 0.8),
    coverage90: intervalCoverage(samples, observations, 0.9),
  };
}
