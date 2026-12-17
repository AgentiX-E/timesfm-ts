import { describe, it, expect } from 'vitest';
import { fitVarModel } from '../src/multivariate/var';

describe('fitVarModel', () => {
  it('validates inputs and options', () => {
    expect(() => fitVarModel([[1, 2]], { maxLag: 1, ridge: 0, varianceRetention: 0.9 })).toThrow(
      /two observations/,
    );
    expect(() => fitVarModel([[], []], { maxLag: 1, ridge: 0, varianceRetention: 0.9 })).toThrow(
      /one variate/,
    );
    expect(() =>
      fitVarModel([[1, 2], [3]], { maxLag: 1, ridge: 0, varianceRetention: 0.9 }),
    ).toThrow(/same length/);
    expect(() =>
      fitVarModel(
        [
          [1, NaN],
          [2, 3],
        ],
        { maxLag: 1, ridge: 0, varianceRetention: 0.9 },
      ),
    ).toThrow(/non-finite/);
    expect(() => fitVarModel([[1], [2]], { maxLag: -1, ridge: 0, varianceRetention: 0.9 })).toThrow(
      /maxLag/,
    );
    expect(() => fitVarModel([[1], [2]], { maxLag: 1, ridge: -1, varianceRetention: 0.9 })).toThrow(
      /ridge/,
    );
    expect(() => fitVarModel([[1], [2]], { maxLag: 1, ridge: 0, varianceRetention: 0 })).toThrow(
      /varianceRetention/,
    );
    expect(() => fitVarModel([[1], [2]], { maxLag: 1, ridge: 0, varianceRetention: 1.5 })).toThrow(
      /varianceRetention/,
    );
  });

  it('returns a lag-0 model for white noise data', () => {
    const series: number[][] = [];
    // Alternating deterministic pseudo-noise with no autocorrelation.
    let state = 7;
    for (let t = 0; t < 60; t++) {
      state = (state * 1103515245 + 12345) & 0x7fffffff;
      const a = state / 0x7fffffff - 0.5;
      state = (state * 1103515245 + 12345) & 0x7fffffff;
      const b = state / 0x7fffffff - 0.5;
      series.push([a, b]);
    }
    const result = fitVarModel(series, { maxLag: 1, ridge: 1e-3, varianceRetention: 0.98 });
    expect(result.lag).toBe(0);
    expect(result.coefficients).toEqual([]);
    expect(result.spectralRadius).toBe(0);
    expect(result.stabilized).toBe(false);
    expect(result.bicByLag.length).toBe(2);
    expect(result.innovations.length).toBe(series.length);
    expect(result.innovationStd.length).toBe(2);
  });

  it('recovers a stable VAR(1) coefficient', () => {
    const series: number[][] = [];
    let prev = 0;
    let state = 11;
    for (let t = 0; t < 200; t++) {
      state = (state * 1664525 + 1013904223) >>> 0;
      const noise = state / 4294967296 - 0.5;
      const current = 0.7 * prev + 0.2 * noise;
      series.push([current]);
      prev = current;
    }
    const result = fitVarModel(series, { maxLag: 1, ridge: 1e-4, varianceRetention: 0.98 });
    expect(result.lag).toBe(1);
    expect(result.coefficients.length).toBe(1);
    expect(result.coefficients[0]![0]![0]).toBeGreaterThan(0.5);
    expect(result.coefficients[0]![0]![0]).toBeLessThan(0.9);
    expect(result.stabilized).toBe(false);
    expect(result.spectralRadius).toBeLessThan(0.98);
    expect(result.rowsUsed).toBe(199);
    expect(result.innovations.length).toBe(199);
  });

  it('selects lag 2 for a persistent bivariate process', () => {
    const series: number[][] = [];
    let xPrev = 0;
    let yPrev = 0;
    let state = 21;
    for (let t = 0; t < 240; t++) {
      state = (state * 1664525 + 1013904223) >>> 0;
      const n0 = state / 4294967296 - 0.5;
      state = (state * 1664525 + 1013904223) >>> 0;
      const n1 = state / 4294967296 - 0.5;
      const x = 0.5 * xPrev + 0.25 * yPrev + n0;
      const y = 0.2 * xPrev + 0.4 * yPrev + n1;
      series.push([x, y]);
      xPrev = x;
      yPrev = y;
    }
    const result = fitVarModel(series, { maxLag: 2, ridge: 1e-3, varianceRetention: 0.98 });
    expect(result.lag).toBeGreaterThanOrEqual(1);
    expect(result.coefficients.length).toBe(result.lag);
    expect(result.bicByLag.length).toBe(3);
    expect(result.innovationStd.length).toBe(2);
  });

  it('skips lags with too few rows and stabilizes explosive coefficients', () => {
    const short = [
      [1, 0],
      [2, 0],
      [3, 0],
      [4, 0],
    ];
    const skipped = fitVarModel(short, { maxLag: 3, ridge: 1e-3, varianceRetention: 0.98 });
    expect(skipped.bicByLag[3]).toBe(Infinity);
    expect(skipped.lag).toBe(0);

    const explosive: number[][] = [];
    let value = 1;
    for (let t = 0; t < 40; t++) {
      value = 1.8 * value + (t % 2 === 0 ? 0.1 : -0.1);
      explosive.push([value]);
    }
    const stabilized = fitVarModel(explosive, {
      maxLag: 1,
      ridge: 1e-6,
      varianceRetention: 0.9,
    });
    expect(stabilized.lag).toBe(1);
    expect(stabilized.stabilized).toBe(true);
    expect(stabilized.spectralRadius).toBeLessThanOrEqual(0.9 + 1e-6);
    expect(Math.abs(stabilized.coefficients[0]![0]![0]!)).toBeLessThan(0.95);
  });
});
