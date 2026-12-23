import { describe, it, expect } from 'vitest';
import {
  averageGiftEvalSummaries,
  compareGiftEvalScores,
  geometricMean,
  giftEvalBaselineForecast,
  scoreGiftEvalWindow,
  summarizeGiftEval,
  truncateGiftEvalContext,
  type GiftEvalForecast,
  type GiftEvalWindow,
  type GiftEvalWindowScores,
} from '../src/benchmarks/gift-eval.js';

function forecastFrom(point: number[], constantQuantiles: number[]): GiftEvalForecast {
  return {
    point,
    quantiles: constantQuantiles.map((q) => new Array<number>(point.length).fill(q)),
  };
}

const baseWindow: GiftEvalWindow = {
  config: 'toy_M_short',
  itemId: 'item_0',
  frequency: 'M',
  history: [1, 2, 3, 4],
  future: [10, 20],
  seasonality: 1,
};

describe('scoreGiftEvalWindow', () => {
  it('computes MAE, RMSE, MASE, WQL and 80% coverage', () => {
    const forecast = forecastFrom([11, 18], [11, 11, 11, 11, 11, 11, 11, 11, 11]);
    const scores = scoreGiftEvalWindow(baseWindow, forecast);
    expect(scores.evaluated).toBe(2);
    expect(scores.mae).toBeCloseTo(1.5, 12);
    expect(scores.rmse).toBeCloseTo(Math.sqrt(2.5), 12);
    expect(scores.mase).toBeCloseTo(1.5, 12);
    // All nine quantile paths are constant 11:
    //   y=10: 2*|(10-11)*(1-l)| = 2(1-l)
    //   y=20: 2*|(20-11)*(0-l)| = 18l
    // Sum over the horizon per level = 2 + 16l; averaged over q10..q90 the
    // mean is 10; normalization uses sum|y| = 30 => WQL = 10/30.
    expect(scores.wql).toBeCloseTo(1 / 3, 12);
    expect(scores.absTargetSum).toBe(30);
    expect(scores.coverage80).toBe(0);
  });

  it('computes coverage 1 when future lies inside q10..q90', () => {
    const window: GiftEvalWindow = { ...baseWindow, future: [10, 12] };
    const forecast = forecastFrom([11, 11], [8, 8.5, 9, 9.5, 10, 10.5, 11, 12, 13]);
    const scores = scoreGiftEvalWindow(window, forecast);
    expect(scores.coverage80).toBe(1);
    expect(scores.mae).toBeCloseTo(1, 12);
  });

  it('masks non-finite future labels while still validating forecast finiteness', () => {
    const window: GiftEvalWindow = { ...baseWindow, future: [10, Number.NaN] };
    const forecast = forecastFrom([11, 11], [11, 11, 11, 11, 11, 11, 11, 11, 11]);
    const scores = scoreGiftEvalWindow(window, forecast);
    expect(scores.evaluated).toBe(1);
    expect(scores.mae).toBeCloseTo(1, 12);
    expect(scores.rmse).toBeCloseTo(1, 12);
    expect(scores.coverage80).toBe(0);
  });

  it('returns NaN metrics for an all-NaN future window', () => {
    const window: GiftEvalWindow = { ...baseWindow, future: [Number.NaN, Number.NaN] };
    const forecast = forecastFrom([11, 11], [11, 11, 11, 11, 11, 11, 11, 11, 11]);
    const scores = scoreGiftEvalWindow(window, forecast);
    expect(scores.evaluated).toBe(0);
    expect(Number.isNaN(scores.mae)).toBe(true);
    expect(Number.isNaN(scores.rmse)).toBe(true);
    expect(Number.isNaN(scores.mase)).toBe(true);
    expect(Number.isNaN(scores.wql)).toBe(true);
    expect(Number.isNaN(scores.coverage80)).toBe(true);
    expect(scores.absTargetSum).toBe(0);
  });

  it('derives the MASE seasonality from the window frequency when not overridden', () => {
    const window: GiftEvalWindow = {
      config: 'toy_Q_short',
      frequency: 'Q',
      history: [0, 1, 0, 1, 2, 3, 2, 3],
      future: [2, 3],
    };
    // Period 4 seasonality scale is the mean |x_t - x_{t-4}| = 2.
    const forecast = forecastFrom([3, 4], [3, 3, 3, 3, 3, 3, 3, 3, 3]);
    const scores = scoreGiftEvalWindow(window, forecast);
    expect(scores.mase).toBeCloseTo(0.5, 12);
    // An explicit override takes precedence over the frequency.
    const override = scoreGiftEvalWindow({ ...window, seasonality: 1 }, forecast);
    expect(override.mase).toBeCloseTo(1, 12);
  });

  it('returns NaN MASE when the seasonal scale is undefined or zero', () => {
    const forecast = forecastFrom([11, 18], [11, 11, 11, 11, 11, 11, 11, 11, 11]);
    const shortHistory: GiftEvalWindow = { ...baseWindow, history: [1], seasonality: 1 };
    expect(Number.isNaN(scoreGiftEvalWindow(shortHistory, forecast).mase)).toBe(true);
    const flatHistory: GiftEvalWindow = { ...baseWindow, history: [2, 2, 2, 2], seasonality: 1 };
    expect(Number.isNaN(scoreGiftEvalWindow(flatHistory, forecast).mase)).toBe(true);
    // Missing history falls back to an empty array (scale undefined).
    const noHistory: GiftEvalWindow = {
      config: 'x',
      frequency: 'D',
      history: undefined as unknown as number[],
      future: [10, 20],
      seasonality: 1,
    };
    expect(Number.isNaN(scoreGiftEvalWindow(noHistory, forecast).mase)).toBe(true);
  });

  it('returns NaN WQL when all future values are zero', () => {
    const window: GiftEvalWindow = { ...baseWindow, future: [0, 0] };
    const forecast = forecastFrom([0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0]);
    const scores = scoreGiftEvalWindow(window, forecast);
    expect(Number.isNaN(scores.wql)).toBe(true);
    expect(scores.mae).toBe(0);
  });

  it('throws on malformed windows and forecasts', () => {
    const forecast = forecastFrom([11, 18], [11, 11, 11, 11, 11, 11, 11, 11, 11]);
    expect(() => scoreGiftEvalWindow({ ...baseWindow, future: [] }, forecast)).toThrow(
      /non-empty future/,
    );
    expect(() =>
      scoreGiftEvalWindow(baseWindow, { point: undefined as unknown as number[], quantiles: [] }),
    ).toThrow(/point array/);
    expect(() => scoreGiftEvalWindow(baseWindow, { point: [1, 2], quantiles: [] })).toThrow(
      /9 quantile paths/,
    );
    expect(() =>
      scoreGiftEvalWindow(baseWindow, {
        point: [1, 2],
        quantiles: Array.from({ length: 9 }, () => [1]),
      }),
    ).toThrow(/must have length 2/);
    expect(() =>
      scoreGiftEvalWindow(baseWindow, {
        point: [Number.NaN, 2],
        quantiles: Array.from({ length: 9 }, () => [1, 1]),
      }),
    ).toThrow(/point\[0\] is not finite/);
    expect(() =>
      scoreGiftEvalWindow(baseWindow, {
        point: [1, 2],
        quantiles: Array.from({ length: 9 }, (_, i) =>
          i === 4 ? [1, Number.POSITIVE_INFINITY] : [1, 1],
        ),
      }),
    ).toThrow(/quantiles\[4\]\[1\] is not finite/);
  });
});

describe('summarizeGiftEval', () => {
  it('aggregates window scores with abs-target-weighted WQL', () => {
    const rows: GiftEvalWindowScores[] = [
      {
        mae: 1,
        rmse: 2,
        mase: 0.5,
        wql: 0.2,
        coverage80: 0.8,
        evaluated: 2,
        absTargetSum: 1,
      },
      {
        mae: 3,
        rmse: Number.NaN,
        mase: Number.NaN,
        wql: 0.4,
        coverage80: 1,
        evaluated: 2,
        absTargetSum: 3,
      },
      {
        mae: Number.NaN,
        rmse: Number.NaN,
        mase: Number.NaN,
        wql: Number.NaN,
        coverage80: Number.NaN,
        evaluated: 0,
        absTargetSum: 0,
      },
    ];
    const summary = summarizeGiftEval(rows);
    expect(summary.windows).toBe(2);
    expect(summary.mae).toBe(2);
    expect(summary.rmse).toBe(2);
    expect(summary.mase).toBe(0.5);
    // GluonTS MeanWeightedSumQuantileLoss: total loss / total |y|.
    expect(summary.wql).toBeCloseTo((0.2 * 1 + 0.4 * 3) / 4, 12);
    expect(summary.coverage80).toBeCloseTo(0.9, 12);
  });

  it('returns NaN WQL when no window has a positive target scale', () => {
    const summary = summarizeGiftEval([
      {
        mae: 1,
        rmse: 1,
        mase: 1,
        wql: Number.NaN,
        coverage80: 0,
        evaluated: 2,
        absTargetSum: 0,
      },
    ]);
    expect(Number.isNaN(summary.wql)).toBe(true);
    const withNonFiniteScale = summarizeGiftEval([
      {
        mae: 1,
        rmse: 1,
        mase: 1,
        wql: 0.5,
        coverage80: 0,
        evaluated: 2,
        absTargetSum: Number.NaN,
      },
    ]);
    expect(Number.isNaN(withNonFiniteScale.wql)).toBe(true);
  });

  it('returns NaN metrics when no scores are available', () => {
    const summary = summarizeGiftEval([]);
    expect(summary.windows).toBe(0);
    expect(Number.isNaN(summary.mae)).toBe(true);
  });

  it('rejects non-array input', () => {
    expect(() => summarizeGiftEval(undefined as unknown as GiftEvalWindowScores[])).toThrow(
      /must be an array/,
    );
  });
});

describe('averageGiftEvalSummaries', () => {
  it('macro-averages per-config summaries with equal config weight', () => {
    const summary = averageGiftEvalSummaries([
      { windows: 50, mae: 10, rmse: 20, mase: 2, wql: 0.2, coverage80: 0.9 },
      { windows: 2, mae: 30, rmse: 40, mase: 4, wql: 0.5, coverage80: 0.7 },
      {
        windows: 0,
        mae: Number.NaN,
        rmse: Number.NaN,
        mase: Number.NaN,
        wql: Number.NaN,
        coverage80: Number.NaN,
      },
    ]);
    expect(summary.windows).toBe(52);
    expect(summary.mae).toBe(20);
    expect(summary.rmse).toBe(30);
    expect(summary.mase).toBe(3);
    expect(summary.wql).toBeCloseTo(0.35, 12);
    expect(summary.coverage80).toBeCloseTo(0.8, 12);
    const withNonFiniteWindowCount = averageGiftEvalSummaries([
      { windows: Number.NaN, mae: 1, rmse: 1, mase: 1, wql: 1, coverage80: 1 },
      { windows: 3, mae: 3, rmse: 3, mase: 3, wql: 3, coverage80: 1 },
    ]);
    expect(withNonFiniteWindowCount.windows).toBe(3);
    expect(withNonFiniteWindowCount.mae).toBe(2);
  });

  it('returns NaN metrics for an empty list and rejects non-arrays', () => {
    const empty = averageGiftEvalSummaries([]);
    expect(empty.windows).toBe(0);
    expect(Number.isNaN(empty.mae)).toBe(true);
    expect(Number.isNaN(empty.wql)).toBe(true);
    expect(() =>
      averageGiftEvalSummaries(
        undefined as unknown as Parameters<typeof averageGiftEvalSummaries>[0],
      ),
    ).toThrow(/must be an array/);
  });
});

describe('geometricMean', () => {
  it('computes the geometric mean over positive finite values', () => {
    expect(geometricMean([1, 4, 16])).toBeCloseTo(4, 12);
    expect(geometricMean([2, Number.NaN, 0, -1, 8])).toBeCloseTo(4, 12);
    expect(Number.isNaN(geometricMean([]))).toBe(true);
    expect(Number.isNaN(geometricMean([0, -2]))).toBe(true);
  });
});

describe('compareGiftEvalScores', () => {
  const score = (mae: number, wql: number, mase: number): GiftEvalWindowScores => ({
    mae,
    rmse: mae,
    mase,
    wql,
    coverage80: 0.5,
    evaluated: 1,
    absTargetSum: 1,
  });

  it('computes pairwise ratios, win rates and tie/loss counts', () => {
    const candidate = [score(1, 0.1, 0.5), score(2, 0.4, 0.6), score(3, 0.6, 0.9)];
    const baseline = [score(2, 0.2, 1), score(2, 0.4, 0.3), score(2, 0.5, 1)];
    const comparison = compareGiftEvalScores(candidate, baseline);
    expect(comparison.windows).toBe(3);
    expect(comparison.maeRatio).toBeCloseTo(Math.cbrt((1 / 2) * (2 / 2) * (3 / 2)), 12);
    expect(comparison.wqlRatio).toBeCloseTo(Math.cbrt((0.1 / 0.2) * (0.4 / 0.4) * (0.6 / 0.5)), 12);
    expect(comparison.wqlWins).toBe(1);
    expect(comparison.wqlTies).toBe(1);
    expect(comparison.wqlLosses).toBe(1);
    expect(comparison.maeWins).toBe(1);
    expect(comparison.maeTies).toBe(1);
    expect(comparison.maeLosses).toBe(1);
    expect(comparison.wqlWinRate).toBeCloseTo(1 / 3, 12);
    expect(comparison.maeWinRate).toBeCloseTo(1 / 3, 12);
  });

  it('ignores non-finite pairs and degenerate baseline scales', () => {
    const candidate = [score(1, 0.1, 0.5), score(Number.NaN, Number.NaN, Number.NaN)];
    const baseline = [score(0, 0.2, 0), score(1, 1, 1)];
    const comparison = compareGiftEvalScores(candidate, baseline);
    expect(comparison.windows).toBe(1);
    expect(Number.isNaN(comparison.maeRatio)).toBe(true);
    expect(comparison.wqlRatio).toBeCloseTo(0.5, 12);
    expect(comparison.maseRatio).toBe(Number.NaN);
    expect(comparison.maeWins).toBe(0);
    expect(comparison.maeLosses).toBe(1);
    expect(comparison.wqlWins).toBe(1);
  });

  it('returns NaN rates when no finite pairs exist', () => {
    const comparison = compareGiftEvalScores([], []);
    expect(comparison.windows).toBe(0);
    expect(Number.isNaN(comparison.wqlWinRate)).toBe(true);
    expect(Number.isNaN(comparison.wqlRatio)).toBe(true);
  });

  it('validates inputs', () => {
    expect(() => compareGiftEvalScores(undefined as unknown as GiftEvalWindowScores[], [])).toThrow(
      /must be arrays/,
    );
    expect(() => compareGiftEvalScores([score(1, 0.1, 0.5)], [])).toThrow(/same length/);
  });
});

describe('giftEvalBaselineForecast', () => {
  it('produces naive and seasonal-naive forecasts with collapsed quantiles', () => {
    const window: GiftEvalWindow = {
      config: 'toy',
      frequency: 'M',
      history: [1, 2, 3, 4, 5, 6],
      future: [10, 20, 30, 40],
      seasonality: 3,
    };
    const naive = giftEvalBaselineForecast(window, 'naive');
    expect(naive.point).toEqual([6, 6, 6, 6]);
    expect(naive.quantiles).toHaveLength(9);
    expect(naive.quantiles[8]).toEqual([6, 6, 6, 6]);
    const seasonal = giftEvalBaselineForecast(window, 'seasonal-naive');
    expect(seasonal.point).toEqual([4, 5, 6, 4]);
  });

  it('derives the seasonal-naive period from the window frequency by default', () => {
    const window: GiftEvalWindow = {
      config: 'toy_Q_short',
      frequency: 'Q',
      history: [10, 20, 30, 40, 11, 21, 31, 41],
      future: [1, 2, 3, 4, 5, 6],
    };
    expect(giftEvalBaselineForecast(window, 'seasonal-naive').point).toEqual([
      11, 21, 31, 41, 11, 21,
    ]);
    expect(giftEvalBaselineForecast({ ...window, seasonality: 2 }, 'seasonal-naive').point).toEqual(
      [31, 41, 31, 41, 31, 41],
    );
  });

  it('substitutes missing values with the nearest finite observation', () => {
    const window: GiftEvalWindow = {
      config: 'toy',
      frequency: 'D',
      history: [1, Number.NaN, 3, 4],
      future: [5, 6, 7, 8],
      seasonality: 4,
    };
    expect(giftEvalBaselineForecast(window, 'seasonal-naive').point).toEqual([1, 1, 3, 4]);
    expect(giftEvalBaselineForecast(window, 'naive').point).toEqual([4, 4, 4, 4]);
  });

  it('falls back to zero when history has no finite values', () => {
    const window: GiftEvalWindow = {
      config: 'toy',
      frequency: 'D',
      history: [Number.NaN, Number.NaN],
      future: [1, 2],
      seasonality: 3,
    };
    expect(giftEvalBaselineForecast(window, 'naive').point).toEqual([0, 0]);
    expect(giftEvalBaselineForecast(window, 'seasonal-naive').point).toEqual([0, 0]);
  });

  it('handles a missing history array and period larger than history', () => {
    const window: GiftEvalWindow = {
      config: 'toy',
      frequency: 'D',
      history: undefined as unknown as number[],
      future: [1],
      seasonality: 2,
    };
    expect(giftEvalBaselineForecast(window, 'seasonal-naive').point).toEqual([0]);
    const short = giftEvalBaselineForecast(
      { ...window, history: [5], future: [1, 2, 3], seasonality: 2 },
      'seasonal-naive',
    );
    expect(short.point).toEqual([5, 5, 5]);
  });

  it('rejects malformed inputs and unknown methods', () => {
    expect(() =>
      giftEvalBaselineForecast(
        { config: 'toy', frequency: 'D', history: [1], future: [] },
        'naive',
      ),
    ).toThrow(/non-empty future/);
    expect(() =>
      giftEvalBaselineForecast(
        { config: 'toy', frequency: 'D', history: [1], future: [1] },
        'mean' as unknown as 'naive',
      ),
    ).toThrow(/Unknown GIFT-Eval baseline/);
    expect(() => giftEvalBaselineForecast(null as unknown as GiftEvalWindow, 'naive')).toThrow(
      /non-empty future/,
    );
  });
});

describe('truncateGiftEvalContext', () => {
  it('keeps the most recent observations as Float32Array', () => {
    const out = truncateGiftEvalContext([1, 2, 3, Number.NaN, 5], 3);
    expect(out).toBeInstanceOf(Float32Array);
    expect(Array.from(out)).toEqual([3, Number.NaN, 5]);
    expect(Array.from(truncateGiftEvalContext([1, 2], 10))).toEqual([1, 2]);
    const withMissing = [1, null, 3] as unknown as number[];
    expect(Array.from(truncateGiftEvalContext(withMissing, 3))).toEqual([1, Number.NaN, 3]);
    expect(truncateGiftEvalContext([], 4)).toHaveLength(0);
  });

  it('rejects invalid context limits', () => {
    expect(() => truncateGiftEvalContext([1], 0)).toThrow(/positive integer/);
    expect(() => truncateGiftEvalContext([1], 1.5)).toThrow(/positive integer/);
  });
});
