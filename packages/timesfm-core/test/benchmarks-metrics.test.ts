import { describe, it, expect } from 'vitest';
import {
  GIFT_EVAL_RESULT_COLUMNS,
  STANDARD_QUANTILE_LEVELS,
  absSeasonalError,
  bootstrapCI,
  fevMetrics,
  formatGiftEvalCsv,
  giftEvalMetrics,
  giftEvalResultRow,
  masePerVariate,
  probtsCombinedMetrics,
  quantileLoss,
  safeMean,
  seasonalityFromFreq,
} from '../src/benchmarks/metrics';
import type { CanonicalEpisode, QuantileForecastValues } from '../src/benchmarks/types';
import { ConfigValidationError } from '../src/errors';

const episode: CanonicalEpisode = {
  id: 'ep-1',
  benchmark: 'fev-bench',
  frequency: 'D',
  seasonality: 1,
  horizon: 2,
  variates: ['a', 'b'],
  history: [
    [1, 2, 3, 4],
    [10, 12, 14, 16],
  ],
  future: [
    [5, 6],
    [17, 19],
  ],
};

function makeQuantileForecast(): QuantileForecastValues {
  const quantilesA: number[][] = [[5, 6]];
  const quantilesB: number[][] = [[17.5, 19]];
  for (let q = 0; q < STANDARD_QUANTILE_LEVELS.length; q++) {
    quantilesA.push([5, 6]);
    // Over-predict variate b by +0.5 so quantile loss = 2 * 0.5 * (1 - level).
    quantilesB.push([17.5, 19.5]);
  }
  return {
    pointForecast: [
      [5, 7],
      [18, 20],
    ],
    quantileForecast: [quantilesA, quantilesB],
  };
}

const forecast = makeQuantileForecast();

function makeSamples(): Float32Array[][] {
  return [
    [Float32Array.from([4, 6]), Float32Array.from([17, 19])],
    [Float32Array.from([6, 6]), Float32Array.from([19, 19])],
  ];
}

describe('benchmark metric primitives', () => {
  it('maps frequency aliases to GluonTS/GIFT-Eval seasonal periods', () => {
    expect(seasonalityFromFreq(undefined)).toBe(1);
    expect(seasonalityFromFreq('')).toBe(1);
    expect(seasonalityFromFreq('15T')).toBe(96);
    expect(seasonalityFromFreq('10T')).toBe(144);
    expect(seasonalityFromFreq('5T')).toBe(288);
    expect(seasonalityFromFreq('min')).toBe(1440);
    expect(seasonalityFromFreq('S')).toBe(3600);
    expect(seasonalityFromFreq('10S')).toBe(360);
    expect(seasonalityFromFreq('h')).toBe(24);
    expect(seasonalityFromFreq('2H')).toBe(12);
    expect(seasonalityFromFreq('D')).toBe(1);
    expect(seasonalityFromFreq('W-WED')).toBe(1);
    expect(seasonalityFromFreq('M')).toBe(12);
    expect(seasonalityFromFreq('ME')).toBe(12);
    expect(seasonalityFromFreq('MS')).toBe(12);
    expect(seasonalityFromFreq('Q-DEC')).toBe(4);
    expect(seasonalityFromFreq('Y')).toBe(1);
    expect(seasonalityFromFreq('A-DEC')).toBe(1);
    expect(seasonalityFromFreq('YE')).toBe(1);
    expect(seasonalityFromFreq('B')).toBe(5);
    expect(seasonalityFromFreq('unknown')).toBe(1);
    // Non-divisible multipliers and malformed tokens fall back to 1.
    expect(seasonalityFromFreq('7T')).toBe(1);
    expect(seasonalityFromFreq('0T')).toBe(1);
    expect(seasonalityFromFreq('!')).toBe(1);
  });

  it('computes safe means ignoring non-finite values', () => {
    expect(safeMean([1, 2, Number.NaN, 3, Number.POSITIVE_INFINITY])).toBe(2);
    expect(Number.isNaN(safeMean([]))).toBe(true);
    expect(Number.isNaN(safeMean([Number.NaN]))).toBe(true);
  });

  it('computes absolute seasonal error', () => {
    expect(absSeasonalError([1, 2, 3, 4], 1)).toBe(1);
    expect(absSeasonalError([1, 4, 3, 6], 2)).toBe(2);
    expect(Number.isNaN(absSeasonalError([1, 2], 2))).toBe(true);
    // Only finite pairs contribute; a NaN breaks both of its differences.
    expect(Number.isNaN(absSeasonalError([1, Number.NaN, 4], 1))).toBe(true);
    expect(absSeasonalError([1, 2, Number.NaN, 4], 1)).toBe(1);
    expect(absSeasonalError([1, 2, Number.NaN, 4], 2)).toBe(2);
    expect(Number.isNaN(absSeasonalError([1, Number.NaN], 0))).toBe(true);
  });

  it('computes pinball loss with factor two', () => {
    expect(quantileLoss(10, 12, 0.9)).toBeCloseTo(0.4, 12);
    expect(quantileLoss(10, 8, 0.1)).toBeCloseTo(0.4, 12);
  });

  it('computes MASE per variate and validates shapes', () => {
    expect(masePerVariate([5, 6], [5, 7], [1, 2, 3, 4], 1)).toBeCloseTo(0.5, 12);
    expect(Number.isNaN(masePerVariate([5, 6], [5, 6], [2, 2, 2], 1))).toBe(true);
    expect(Number.isNaN(masePerVariate([5, 6], [5, 6], [1, 2], 2))).toBe(true);
    expect(masePerVariate([5, 6], [5, 6], [2, 2, 2], 1, 1)).toBe(0);
    expect(masePerVariate([5, 6], [5, 6], [1, 2, 3, 4], 2, 0.5)).toBe(0);
    expect(masePerVariate([5, Number.NaN], [5, 6], [1, 2, 3, 4], 1)).toBe(0);
    expect(() => masePerVariate([1], [1, 2], [1, 2, 3], 1)).toThrow(ConfigValidationError);
  });

  it('computes fev metrics for a hand-checked example', () => {
    const metrics = fevMetrics(episode, forecast);
    expect(metrics.MASE).toBeCloseTo(0.5, 12);
    expect(metrics.SQL).toBeCloseTo(0.125, 12);
    expect(metrics.MQL).toBeCloseTo(0.25, 12);
  });

  it('returns NaN fev scores when seasonal scale is undefined', () => {
    const shortHistory: CanonicalEpisode = {
      ...episode,
      history: [[1], [10]],
      seasonality: 1,
    };
    const metrics = fevMetrics(shortHistory, forecast);
    expect(Number.isNaN(metrics.MASE)).toBe(true);
    expect(Number.isNaN(metrics.SQL)).toBe(true);
    expect(metrics.MQL).toBeCloseTo(0.25, 12);
  });

  it('rejects episodes without variates', () => {
    const emptyEpisode: CanonicalEpisode = {
      ...episode,
      variates: [],
      history: [],
      future: [],
    };
    expect(() => fevMetrics(emptyEpisode, { pointForecast: [], quantileForecast: [] })).toThrow(
      /at least one variate/,
    );
    expect(() =>
      giftEvalMetrics(emptyEpisode, { pointForecast: [], quantileForecast: [] }),
    ).toThrow(/at least one variate/);
  });

  it('validates fev forecast shapes', () => {
    expect(() => fevMetrics(episode, { pointForecast: [[5, 6]], quantileForecast: [] })).toThrow(
      /pointForecast must contain 2/,
    );
    expect(() =>
      fevMetrics(episode, {
        pointForecast: [[5], [18, 20]],
        quantileForecast: forecast.quantileForecast,
      }),
    ).toThrow(/length must equal horizon/);
    expect(() =>
      fevMetrics(episode, {
        pointForecast: forecast.pointForecast,
        quantileForecast: [forecast.quantileForecast[0]!],
      }),
    ).toThrow(/quantileForecast must contain 2/);
    expect(() =>
      fevMetrics(episode, {
        pointForecast: forecast.pointForecast,
        quantileForecast: [
          forecast.quantileForecast[0]!.slice(0, 9),
          forecast.quantileForecast[1]!,
        ],
      }),
    ).toThrow(/10 quantile paths/);
    expect(() =>
      fevMetrics(episode, {
        pointForecast: forecast.pointForecast,
        quantileForecast: [
          forecast.quantileForecast[0]!.map((path, i) => (i === 2 ? [5] : path)),
          forecast.quantileForecast[1]!,
        ],
      }),
    ).toThrow(/quantile 2 length must equal horizon/);
  });

  it('computes GIFT-Eval metrics including MSIS when samples are provided', () => {
    const samples = makeSamples();
    // Both sample paths enclose the truth for variate a? Use deterministic
    // point-like samples so MSIS is exactly zero.
    const exactSamples: Float32Array[][] = [
      [Float32Array.from([5, 6]), Float32Array.from([17, 19])],
      [Float32Array.from([5, 6]), Float32Array.from([17, 19])],
    ];
    const metrics = giftEvalMetrics(episode, forecast, exactSamples);
    expect(metrics['MSE[mean]']).toBeCloseTo(0.0625, 12);
    expect(metrics['MSE[0.5]']).toBeCloseTo(0.75, 12);
    expect(metrics['MAE[0.5]']).toBeCloseTo(0.75, 12);
    expect(metrics['MASE[0.5]']).toBeCloseTo(0.5, 12);
    expect(metrics['MAPE[0.5]']).toBeCloseTo((1 / 12 + (1 / 17 + 1 / 19) / 2) / 2, 12);
    expect(metrics['sMAPE[0.5]']).toBeCloseTo((1 / 13 + (1 / 35 + 1 / 39)) / 2, 12);
    expect(metrics.MSIS).toBeCloseTo(0, 12);
    expect(metrics['RMSE[mean]']).toBeCloseTo(0.25, 12);
    expect(metrics['NRMSE[mean]']).toBeCloseTo(1 / 47, 12);
    expect(metrics['ND[0.5]']).toBeCloseTo(3 / 47, 12);
    expect(metrics.mean_weighted_sum_quantile_loss).toBeCloseTo(1 / 72, 12);

    // Without samples MSIS is undefined.
    const noSamples = giftEvalMetrics(episode, forecast);
    expect(Number.isNaN(noSamples.MSIS)).toBe(true);
    expect(Number.isNaN(giftEvalMetrics(episode, forecast, samples).MSIS)).toBe(false);
  });

  it('handles zero targets and degenerate intervals in GIFT-Eval metrics', () => {
    const zeroEpisode: CanonicalEpisode = {
      id: 'zero',
      benchmark: 'gift-eval',
      frequency: 'D',
      seasonality: 1,
      horizon: 1,
      variates: ['z'],
      history: [[2, 2, 2]],
      future: [[0]],
    };
    const flat: number[][] = [[0]];
    for (let i = 0; i < 9; i++) flat.push([0]);
    const zeroForecast: QuantileForecastValues = {
      pointForecast: [[0]],
      quantileForecast: [flat],
    };
    const metrics = giftEvalMetrics(zeroEpisode, zeroForecast, [[Float32Array.from([0])]]);
    expect(metrics['MSE[mean]']).toBe(0);
    expect(Number.isNaN(metrics['MAPE[0.5]'])).toBe(true);
    expect(metrics['sMAPE[0.5]']).toBe(0);
    expect(Number.isNaN(metrics['NRMSE[mean]'])).toBe(true);
    expect(Number.isNaN(metrics['ND[0.5]'])).toBe(true);
    expect(Number.isNaN(metrics.mean_weighted_sum_quantile_loss)).toBe(true);
    expect(Number.isNaN(metrics.MSIS)).toBe(true);
  });

  it('builds GIFT-Eval result rows and CSV with official columns', () => {
    const metrics = giftEvalMetrics(episode, forecast, makeSamples());
    const row = giftEvalResultRow('ett1/W/short, "quoted"', 'm1', 'Energy', 7, metrics);
    expect(row.dataset).toBe('ett1/W/short, "quoted"');
    expect(row.num_variates).toBe(7);
    expect(Object.keys(row).sort()).toEqual([...GIFT_EVAL_RESULT_COLUMNS].sort());
    expect(GIFT_EVAL_RESULT_COLUMNS).toHaveLength(15);
    const csv = formatGiftEvalCsv([row, { dataset: 'x' }]);
    const lines = csv.trim().split('\n');
    expect(lines[0]).toBe(GIFT_EVAL_RESULT_COLUMNS.join(','));
    expect(lines[1]).toContain('"ett1/W/short, ""quoted"""');
    const unknownMetrics = giftEvalMetrics(episode, forecast);
    const row2 = giftEvalResultRow('d', 'm', 'dom', 1, unknownMetrics);
    expect(row2['eval_metrics/MSIS']).toBe(unknownMetrics.MSIS);
  });

  it('computes ProbTS metrics with weighted and sum variants', () => {
    const samples = makeSamples();
    const metrics = probtsCombinedMetrics(episode, samples);
    expect(metrics.MSE).toBeCloseTo(0.25, 12);
    expect(metrics.NRMSE).toBeCloseTo(2 / 47, 12);
    expect(metrics.ND).toBeCloseTo(1 / 47, 12);
    expect(metrics.weighted_ND).toBeCloseTo(1 / 47, 12);
    expect(metrics.MASE).toBeCloseTo(0.125, 12);
    expect(metrics.CRPS).toBeCloseTo(8.2 / 9 / 47, 12);
    expect(metrics['ND-Sum']).toBeCloseTo(1 / 47, 12);
    expect(metrics['weighted_ND-Sum']).toBeCloseTo(1 / 47, 12);
    expect(metrics['MSE-Sum']).toBeCloseTo(0.5, 12);
    expect(metrics['NRMSE-Sum']).toBeCloseTo(Math.sqrt(0.5) / 23.5, 12);
    expect(metrics['CRPS-Sum']).toBeCloseTo(5.8 / 9 / 47, 12);

    const weighted = probtsCombinedMetrics(episode, samples, { lossWeights: [1, 2] });
    expect(weighted.weighted_ND).toBeCloseTo(2 / 47, 12);
    expect(weighted['weighted_ND-Sum']).toBeCloseTo(1 / 47, 12);
  });

  it('handles ProbTS degenerate targets and seasonal fallbacks', () => {
    const zeroEpisode: CanonicalEpisode = {
      id: 'z',
      benchmark: 'probts',
      frequency: 'D',
      seasonality: 10,
      horizon: 1,
      variates: ['v'],
      history: [[0, 0]],
      future: [[0]],
    };
    const metrics = probtsCombinedMetrics(zeroEpisode, [[Float32Array.from([0])]]);
    expect(Number.isNaN(metrics.ND)).toBe(true);
    expect(Number.isNaN(metrics.weighted_ND)).toBe(true);
    expect(Number.isNaN(metrics.CRPS)).toBe(true);
    expect(Number.isNaN(metrics.NRMSE)).toBe(true);
    expect(metrics.MASE).toBe(0);
    const weightedZero = probtsCombinedMetrics(zeroEpisode, [[Float32Array.from([0])]], {
      lossWeights: [2],
    });
    expect(Number.isNaN(weightedZero.weighted_ND)).toBe(true);

    const zeroSeasonalEpisode: CanonicalEpisode = {
      ...zeroEpisode,
      history: [[2, 2, 2]],
      future: [[2]],
    };
    const m2 = probtsCombinedMetrics(zeroSeasonalEpisode, [[Float32Array.from([2])]]);
    expect(m2.MASE).toBe(0);
  });

  it('validates ProbTS sample shapes and weights', () => {
    expect(() => probtsCombinedMetrics(episode, [])).toThrow(/at least one sample/);
    expect(() => probtsCombinedMetrics(episode, [[Float32Array.from([1, 2])]])).toThrow(
      /must contain 2 variates/,
    );
    expect(() =>
      probtsCombinedMetrics(episode, [[Float32Array.from([1]), Float32Array.from([1])]]),
    ).toThrow(/match horizon 2/);
    expect(() => probtsCombinedMetrics(episode, makeSamples(), { lossWeights: [1] })).toThrow(
      /lossWeights must have length 2/,
    );
  });

  it('computes deterministic bootstrap intervals', () => {
    const values = [1, 2, 3, 4, 5];
    const a = bootstrapCI(values, { resamples: 200, confidence: 0.9, seed: 7 });
    const b = bootstrapCI(values, { resamples: 200, confidence: 0.9, seed: 7 });
    expect(a).toEqual(b);
    expect(a!.mean).toBe(3);
    expect(a!.confidence).toBe(0.9);
    expect(a!.resamples).toBe(200);
    expect(a!.lower).toBeLessThanOrEqual(a!.mean);
    expect(a!.upper).toBeGreaterThanOrEqual(a!.mean);

    expect(bootstrapCI([])).toBeNull();
    expect(bootstrapCI([Number.NaN])).toBeNull();
    expect(bootstrapCI([4, Number.NaN], { resamples: 1 })).toEqual({
      mean: 4,
      lower: 4,
      upper: 4,
      confidence: 0.95,
      resamples: 1,
    });
    expect(() => bootstrapCI([1], { resamples: 0 })).toThrow(ConfigValidationError);
    expect(() => bootstrapCI([1], { resamples: 1.5 })).toThrow(ConfigValidationError);
    expect(() => bootstrapCI([1], { confidence: 1 })).toThrow(ConfigValidationError);
    expect(() => bootstrapCI([1], { confidence: 0 })).toThrow(ConfigValidationError);
  });
});
