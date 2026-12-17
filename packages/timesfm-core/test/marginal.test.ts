import { describe, it, expect } from 'vitest';
import type { ForecastOutput } from '@agentix-e/timesfm-core';
import {
  inverseMarginalQuantile,
  MAX_NORMAL_SCORE,
  validateMarginalOutput,
} from '../src/multivariate/marginal';

function makeQuantiles(valuesAtLevel: number[], horizon = 1): Float32Array[] {
  // index 0 = mean, indices 1..9 = q10..q90
  return [
    new Float32Array(horizon).fill(valuesAtLevel[4]!),
    ...valuesAtLevel.map((v) => new Float32Array(horizon).fill(v)),
  ];
}

function makeOutput(nVariates = 1, horizon = 2): ForecastOutput {
  const pointForecast: Float32Array[] = [];
  const quantileForecast: Float32Array[][] = [];
  for (let i = 0; i < nVariates; i++) {
    pointForecast.push(new Float32Array(horizon).fill(0));
    const quantiles: Float32Array[] = [];
    for (let q = 0; q < 10; q++) quantiles.push(new Float32Array(horizon).fill(q));
    quantileForecast.push(quantiles);
  }
  return { pointForecast, quantileForecast };
}

describe('inverseMarginalQuantile', () => {
  const levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
  const values = levels.map((p) => p * 10); // 1..9
  const quantiles = makeQuantiles(values);

  it('returns the forecast value at exact quantile levels', () => {
    expect(inverseMarginalQuantile(quantiles, 0, 0.1, 0)).toBeCloseTo(1, 4);
    expect(inverseMarginalQuantile(quantiles, 0, 0.5, 0)).toBeCloseTo(5, 4);
    expect(inverseMarginalQuantile(quantiles, 0, 0.9, 0)).toBeCloseTo(9, 4);
  });

  it('interpolates between levels and extrapolates tails with clamping', () => {
    const lowHalf = inverseMarginalQuantile(quantiles, 0, 0.05, 0);
    expect(lowHalf).toBeLessThan(1);
    const highHalf = inverseMarginalQuantile(quantiles, 0, 0.95, 0);
    expect(highHalf).toBeGreaterThan(9);
    const atZero = inverseMarginalQuantile(quantiles, 0, 0, 0);
    const capped = inverseMarginalQuantile(quantiles, 0, 0.01, 999);
    expect(Number.isFinite(atZero)).toBe(true);
    expect(capped).toBeLessThan(1);
    expect(capped).toBeGreaterThan(-20);
    const upperCapped = inverseMarginalQuantile(quantiles, 0, 0.9999, -999);
    expect(upperCapped).toBeLessThan(MAX_NORMAL_SCORE * 20);
    expect(Number.isFinite(upperCapped)).toBe(true);
    // Probabilities at the clipping bounds hit both normal-score clamps.
    const extremeUpper = inverseMarginalQuantile(quantiles, 0, 1, 0);
    const extremeLower = inverseMarginalQuantile(quantiles, 0, 0, 0);
    expect(Number.isFinite(extremeUpper)).toBe(true);
    expect(Number.isFinite(extremeLower)).toBe(true);
    expect(extremeUpper).toBeGreaterThan(upperCapped);
    expect(extremeLower).toBeCloseTo(atZero, 6);
  });

  it('falls back on invalid inputs and non-monotone quantiles are repaired', () => {
    expect(inverseMarginalQuantile(quantiles, 0, NaN, 42)).toBe(42);
    expect(inverseMarginalQuantile(quantiles, 0, 0.5, Infinity)).toBe(Infinity);
    expect(inverseMarginalQuantile(quantiles.slice(0, 5), 0, 0.5, 7)).toBe(7);
    const crossed = [
      new Float32Array([0]),
      ...[5, 4, 3, 2, 1, 0, -1, -2, -3].map((v) => new Float32Array([v])),
    ];
    // Running maximum turns all values into 5.
    expect(inverseMarginalQuantile(crossed, 0, 0.5, 0)).toBeCloseTo(5, 6);
    const withNaN = makeQuantiles(values);
    withNaN[3] = new Float32Array([NaN]);
    expect(inverseMarginalQuantile(withNaN, 0, 0.5, 11)).toBe(11);
    const short = makeQuantiles(values);
    short[1] = new Float32Array(0);
    expect(inverseMarginalQuantile(short, 0, 0.5, 12)).toBe(12);
  });

  it('handles horizon index beyond array length', () => {
    const q = makeQuantiles(values, 1);
    expect(inverseMarginalQuantile(q, 5, 0.5, 13)).toBe(13);
  });
});

describe('validateMarginalOutput', () => {
  it('accepts valid outputs with extra horizon steps', () => {
    expect(() => validateMarginalOutput(makeOutput(2, 4), 2, 2)).not.toThrow();
  });

  it('rejects malformed outputs', () => {
    expect(() => validateMarginalOutput(null as unknown as ForecastOutput, 1, 1)).toThrow(
      /missing point/,
    );
    const noQuantiles = makeOutput();
    noQuantiles.quantileForecast = [];
    expect(() => validateMarginalOutput(noQuantiles, 1, 1)).toThrow(/quantile forecast has 0/);
    const wrongSeries = makeOutput(2);
    expect(() => validateMarginalOutput(wrongSeries, 1, 1)).toThrow(/has 2 series/);
    const shortPoint = makeOutput();
    shortPoint.pointForecast[0] = new Float32Array(1);
    expect(() => validateMarginalOutput(shortPoint, 1, 2)).toThrow(/Point forecast/);
    const wrongQCount = makeOutput();
    wrongQCount.quantileForecast[0] = wrongQCount.quantileForecast[0]!.slice(0, 4);
    expect(() => validateMarginalOutput(wrongQCount, 1, 1)).toThrow(/10 quantile/);
    const nonArrayQ = makeOutput();
    nonArrayQ.quantileForecast[0] = 'bad' as unknown as Float32Array[];
    expect(() => validateMarginalOutput(nonArrayQ, 1, 1)).toThrow(/10 quantile/);
    const badQElement = makeOutput();
    badQElement.quantileForecast[0]![2] = 'bad' as unknown as Float32Array;
    expect(() => validateMarginalOutput(badQElement, 1, 1)).toThrow(/level index 2/);
    const shortQ = makeOutput(1, 1);
    shortQ.quantileForecast[0]![1] = new Float32Array(0);
    expect(() => validateMarginalOutput(shortQ, 1, 1)).toThrow(/level index 1/);
    const nanPoint = makeOutput();
    nanPoint.pointForecast[0]![1] = NaN;
    expect(() => validateMarginalOutput(nanPoint, 1, 2)).toThrow(/non-finite/);
  });
});
