import { describe, it, expect } from 'vitest';
import {
  ACCURACY_BASELINES,
  baselineForecast,
  buildAccuracyEpisodes,
  evaluateAccuracySuite,
  scoreAccuracyForecast,
  toAccuracyForecastValues,
  type AccuracyForecaster,
  type AccuracySeries,
} from '../src/benchmarks/accuracy';
import type { CanonicalEpisode, QuantileForecastValues } from '../src/benchmarks/types';

function linearSeries(length: number): number[] {
  return Array.from({ length }, (_, i) => 10 + i);
}

function makeEpisode(history: number[], future: number[], seasonality = 1): CanonicalEpisode {
  return {
    id: 's@cutoff',
    benchmark: 'rolling-origin',
    frequency: 'D',
    seasonality,
    horizon: future.length,
    variates: ['s'],
    history: [history],
    future: [future],
  };
}

function constantForecast(
  horizon: number,
  point: number,
  quantiles: number[] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].map((l) => point + l),
): QuantileForecastValues {
  return {
    pointForecast: [new Array<number>(horizon).fill(point)],
    quantileForecast: [
      [
        new Array<number>(horizon).fill(point),
        ...quantiles.map((q) => new Array<number>(horizon).fill(q)),
      ],
    ],
  };
}

describe('buildAccuracyEpisodes', () => {
  it('generates strictly causal rolling-origin windows', () => {
    const episodes = buildAccuracyEpisodes([{ id: 's', series: linearSeries(20) }], {
      horizon: 4,
      max_context_length: 8,
    });
    expect(episodes.length).toBeGreaterThanOrEqual(2);
    const first = episodes[0]!;
    expect(first.benchmark).toBe('rolling-origin');
    expect(first.frequency).toBe('D');
    expect(first.seasonality).toBe(1);
    expect(first.variates).toEqual(['s']);
    // context is capped at max_context_length
    expect(first.history[0]!.length).toBeLessThanOrEqual(8);
    expect(first.future[0]!.length).toBe(4);
    const last = episodes[episodes.length - 1]!;
    expect(last.id).toBe('s@16');
    expect(last.future[0]).toEqual([26, 27, 28, 29]);
    expect(last.metadata).toEqual({ cutoff: 16, series_id: 's' });
  });

  it('respects frequency, seasonality and maxWindows', () => {
    const episodes = buildAccuracyEpisodes([{ id: 'h', series: linearSeries(30) }], {
      horizon: 3,
      window_step_size: 3,
      frequency: 'H',
      seasonality: 24,
      maxWindows: 2,
    });
    expect(episodes).toHaveLength(2);
    expect(episodes.every((e) => e.seasonality === 24)).toBe(true);
    expect(episodes.every((e) => e.frequency === 'H')).toBe(true);
    expect(episodes[0]!.id).toBe('h@24');
    expect(episodes[1]!.id).toBe('h@27');
  });

  it('validates inputs', () => {
    const valid: AccuracySeries[] = [{ id: 's', series: linearSeries(16) }];
    expect(() => buildAccuracyEpisodes([], { horizon: 4 })).toThrow(/at least one series/);
    expect(() => buildAccuracyEpisodes(valid, { horizon: 0 })).toThrow(/horizon/);
    expect(() => buildAccuracyEpisodes(valid, { horizon: 4, seasonality: 0 })).toThrow(
      /seasonality/,
    );
    expect(() => buildAccuracyEpisodes(valid, { horizon: 4, maxWindows: 0 })).toThrow(/maxWindows/);
    expect(() =>
      buildAccuracyEpisodes([{ id: '', series: linearSeries(16) }], { horizon: 4 }),
    ).toThrow(/non-empty string id/);
    expect(() => buildAccuracyEpisodes([{ id: 's', series: [] }], { horizon: 4 })).toThrow(
      /non-empty array/,
    );
    expect(() =>
      buildAccuracyEpisodes([{ id: 's', series: [1, Number.NaN, 3, 4, 5, 6] }], { horizon: 2 }),
    ).toThrow(/non-finite value at index 1/);
  });
});

describe('baselineForecast', () => {
  it('builds naive, seasonal-naive and mean quantile paths', () => {
    const history = [1, 2, 3, 4, 5];
    const naive = baselineForecast(history, 3, 'naive');
    expect(naive.pointForecast[0]).toEqual([5, 5, 5]);
    // residuals [1,1,1,1] → quantiles all +1
    expect(naive.quantileForecast[0]![0]![0]).toBeCloseTo(6, 10);
    expect(naive.quantileForecast[0]![9]![2]).toBeCloseTo(6, 10);

    const seasonal = baselineForecast([1, 2, 3, 1, 2, 3], 2, 'seasonal-naive', 3);
    expect(seasonal.pointForecast[0]).toEqual([1, 1]);
    expect(seasonal.quantileForecast[0]![0]![0]).toBeCloseTo(1, 10);

    const mean = baselineForecast(history, 2, 'mean');
    expect(mean.pointForecast[0]).toEqual([3, 3]);
    // residual mean is 0 → mean forecast offset 0, q50 = 3
    expect(mean.quantileForecast[0]![0]![0]).toBeCloseTo(3, 10);
    expect(mean.quantileForecast[0]![5]![0]).toBeCloseTo(3, 10);
  });

  it('handles degenerate histories with no residuals', () => {
    const naive = baselineForecast([42], 2, 'naive');
    expect(naive.pointForecast[0]).toEqual([42, 42]);
    expect(naive.quantileForecast[0]![1]![0]).toBe(42);
    expect(naive.quantileForecast[0]![9]![1]).toBe(42);
    const seasonal = baselineForecast([7], 1, 'seasonal-naive', 5);
    expect(seasonal.pointForecast[0]).toEqual([7]);
    // Single residual exercises the one-sample quantile branch.
    const single = baselineForecast([1, 2], 1, 'naive');
    expect(single.quantileForecast[0]![1]![0]).toBeCloseTo(3, 10);
  });

  it('validates inputs', () => {
    expect(() => baselineForecast([1, 2], 0, 'naive')).toThrow(/horizon/);
    expect(() => baselineForecast([1, 2], 1, 'naive', 0)).toThrow(/seasonality/);
    expect(() => baselineForecast([], 1, 'naive')).toThrow(/non-empty array/);
    expect(() => baselineForecast([1, Number.POSITIVE_INFINITY], 1, 'naive')).toThrow(
      /non-finite value/,
    );
    expect(() => baselineForecast([1, 2], 1, 'bogus' as never)).toThrow(/Unknown baseline/);
  });

  it('interpolates quantiles for multi-residual pools', () => {
    const forecast = baselineForecast([0, 2, 1, 3], 1, 'naive');
    // residuals [2, -1, 2] → sorted [-1, 2, 2]; q10 interpolates to -0.4
    const q10 = forecast.quantileForecast[0]![1]![0]!;
    expect(q10).toBeCloseTo(2.6, 10);
  });
});

describe('scoreAccuracyForecast', () => {
  it('scores point, probabilistic and interval coverage', () => {
    const episode = makeEpisode([1, 2, 3], [4, 5]);
    const values = constantForecast(2, 4.5, [3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7]);
    const scores = scoreAccuracyForecast(episode, values);
    expect(scores.mae).toBeCloseTo(0.5, 10);
    expect(scores.rmse).toBeGreaterThan(0);
    expect(scores.mase).toBeGreaterThan(0);
    expect(scores.wql).toBeGreaterThanOrEqual(0);
    // q10 = 3 and q90 = 7 cover both observations
    expect(scores.coverage80).toBe(1);
  });

  it('reports fractional coverage and throws on missing quantile paths', () => {
    const episode = makeEpisode([1, 2, 3], [4, 50]);
    const inside = constantForecast(2, 4, [4, 4, 4, 4, 4, 4, 4, 4, 4]);
    const low = scoreAccuracyForecast(episode, inside);
    expect(low.coverage80).toBe(0.5);

    const missing: QuantileForecastValues = {
      pointForecast: [[4, 4]],
      quantileForecast: [
        [
          [4, 4],
          [4, 4],
          [4, 4],
          [4, 4],
          [4, 4],
          [4, 4],
          [4, 4],
          [4, 4],
        ],
      ],
    };
    expect(() => scoreAccuracyForecast(episode, missing)).toThrow(/q10\.\.q90/);
  });
});

describe('toAccuracyForecastValues', () => {
  it('converts typed arrays to plain numeric arrays', () => {
    const values = toAccuracyForecastValues({
      pointForecast: [new Float32Array([1.5, 2.5])],
      quantileForecast: [[new Float32Array([9.5, 9.5])]],
    });
    expect(values.pointForecast).toEqual([[1.5, 2.5]]);
    expect(values.quantileForecast).toEqual([[[9.5, 9.5]]]);
  });
});

describe('evaluateAccuracySuite', () => {
  it('evaluates the model and all baselines on shared episodes', async () => {
    const series = linearSeries(24);
    const forecaster: AccuracyForecaster = {
      forecast: async (horizon, inputs) => {
        const last = inputs[0]![inputs[0]!.length - 1]!;
        const point = Array.from({ length: horizon }, (_, h) => last + h + 1);
        const levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
        return {
          pointForecast: [Float32Array.from(point)],
          quantileForecast: [
            [
              Float32Array.from(point),
              ...levels.map((l) => Float32Array.from(point.map((p) => p + l * 10))),
            ],
          ],
        };
      },
    };
    const summary = await evaluateAccuracySuite([{ id: 'lin', series }], forecaster, {
      horizon: 4,
      maxWindows: 2,
      seasonality: 7,
    });
    expect(summary.episodes).toBe(2);
    expect(summary.horizon).toBe(4);
    expect(summary.seasonality).toBe(7);
    expect(summary.rows).toHaveLength(2 * (1 + ACCURACY_BASELINES.length));
    expect(summary.rows[0]!.seriesId).toBe('lin');
    expect(summary.rows[0]!.cutoff).toBe(16);
    expect(summary.rows[0]!.method).toBe('model');
    expect(summary.methods.model.episodes).toBe(2);
    expect(summary.methods.naive?.episodes).toBe(2);
    expect(summary.methods['seasonal-naive']?.episodes).toBe(2);
    expect(summary.methods.mean?.episodes).toBe(2);
    // A perfectly linear continuation beats the naive baseline.
    expect(summary.ratios.mae_vs_naive).toBeLessThan(1);
    expect(Number.isFinite(summary.ratios.wql_vs_naive)).toBe(true);
    expect(Number.isFinite(summary.ratios.wql_vs_seasonal_naive)).toBe(true);
    expect(Number.isFinite(summary.ratios.wql_vs_mean)).toBe(true);
  });

  it('supports a subset of baselines and produces finite ratios', async () => {
    const series = Array.from({ length: 20 }, () => 5);
    const forecaster: AccuracyForecaster = {
      forecast: async (horizon) => {
        const levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
        return {
          pointForecast: [new Float32Array(horizon).fill(5)],
          quantileForecast: [
            [
              new Float32Array(horizon).fill(5),
              ...levels.map((l) => new Float32Array(horizon).fill(5 + l)),
            ],
          ],
        };
      },
    };
    const summary = await evaluateAccuracySuite([{ id: 'flat', series }], forecaster, {
      horizon: 2,
      maxWindows: 1,
      baselines: ['naive'],
    });
    expect(summary.methods['seasonal-naive']).toBeUndefined();
    expect(summary.methods.mean).toBeUndefined();
    // Zero-error baselines give zero denominators, reported as NaN ratios.
    expect(Number.isNaN(summary.ratios.mae_vs_naive)).toBe(true);
    expect(Number.isNaN(summary.ratios.mae_vs_seasonal_naive)).toBe(true);
    expect(Number.isNaN(summary.ratios.wql_vs_seasonal_naive)).toBe(true);

    const meanOnly = await evaluateAccuracySuite([{ id: 'flat', series }], forecaster, {
      horizon: 2,
      maxWindows: 1,
      baselines: ['mean'],
    });
    expect(meanOnly.methods.naive).toBeUndefined();
    expect(meanOnly.methods['seasonal-naive']).toBeUndefined();
    expect(Number.isNaN(meanOnly.ratios.mae_vs_naive)).toBe(true);
    expect(Number.isNaN(meanOnly.ratios.wql_vs_naive)).toBe(true);
    expect(Number.isNaN(meanOnly.ratios.mae_vs_mean)).toBe(true);
    expect(Number.isNaN(meanOnly.ratios.wql_vs_mean)).toBe(true);
  });

  it('rejects empty or unknown baseline lists', async () => {
    const series = linearSeries(16);
    const forecaster: AccuracyForecaster = {
      forecast: async (horizon) => ({
        pointForecast: [new Float32Array(horizon).fill(1)],
        quantileForecast: [[new Float32Array(horizon).fill(1), new Float32Array(horizon).fill(1)]],
      }),
    };
    await expect(
      evaluateAccuracySuite([{ id: 's', series }], forecaster, { horizon: 2, baselines: [] }),
    ).rejects.toThrow(/at least one baseline/);
    await expect(
      evaluateAccuracySuite([{ id: 's', series }], forecaster, {
        horizon: 2,
        baselines: ['nope' as never],
      }),
    ).rejects.toThrow(/Unknown baseline/);
  });

  it('handles non-positive denominators and NaN metrics in summaries', async () => {
    // Zero-variance series gives zero MASE/WQL denominators for some baselines.
    const series = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const forecaster: AccuracyForecaster = {
      forecast: async (horizon) => {
        const levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
        return {
          pointForecast: [new Float32Array(horizon).fill(0)],
          quantileForecast: [
            [
              new Float32Array(horizon).fill(0),
              ...levels.map(() => new Float32Array(horizon).fill(0)),
            ],
          ],
        };
      },
    };
    const summary = await evaluateAccuracySuite([{ id: 'zero', series }], forecaster, {
      horizon: 2,
      maxWindows: 1,
      seasonality: 4,
    });
    expect(summary.methods.model.mae).toBe(0);
    // Zero seasonal scale yields NaN MASE; zero-error baselines yield NaN ratios.
    expect(Number.isNaN(summary.methods.model.mase)).toBe(true);
    expect(Number.isNaN(summary.ratios.mae_vs_mean)).toBe(true);
    expect(Number.isNaN(summary.ratios.wql_vs_mean)).toBe(true);
  });
});
