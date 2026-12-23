import { describe, it, expect } from 'vitest';
import {
  CROSS_LEARNING_PATCH_BUDGET,
  DEFAULT_CONTEXT_CAP,
  DEFAULT_MAX_BATCH_SIZE,
  FeatureGatedCombiner,
  FORECAST_PATCH_SIZE,
  isDailyOrCoarserFrequency,
  memoryAwareBatchSize,
  profileSeries,
  recommendForecastPlan,
  type AdvisorCapabilities,
} from '../src/forecast-advisor.js';
import type { EnsembleForecastLike } from '../src/ensemble.js';
import { ConfigValidationError } from '../src/errors.js';

function component(point: number[], quantiles: number[][]): EnsembleForecastLike {
  return { point, quantiles };
}

describe('forecast-advisor constants', () => {
  it('exposes the documented defaults', () => {
    expect(DEFAULT_CONTEXT_CAP).toBe(2048);
    expect(CROSS_LEARNING_PATCH_BUDGET).toBe(10_000_000);
    expect(FORECAST_PATCH_SIZE).toBe(16);
    expect(DEFAULT_MAX_BATCH_SIZE).toBe(128);
  });
});

describe('isDailyOrCoarserFrequency', () => {
  it('accepts daily and coarser frequencies', () => {
    for (const freq of [
      'D',
      '1D',
      'W',
      'W-WED',
      'M',
      'ME',
      'MS',
      'Q',
      'Q-DEC',
      'A',
      'A-DEC',
      'Y',
      'B',
    ]) {
      expect(isDailyOrCoarserFrequency(freq)).toBe(true);
    }
  });

  it('rejects intraday and second-level frequencies', () => {
    for (const freq of ['H', 'h', '15T', '30MIN', '5S', '1min']) {
      expect(isDailyOrCoarserFrequency(freq)).toBe(false);
    }
  });

  it('returns false for unparseable or empty frequencies', () => {
    expect(isDailyOrCoarserFrequency('')).toBe(false);
    expect(isDailyOrCoarserFrequency('garbage')).toBe(false);
    expect(isDailyOrCoarserFrequency('   ')).toBe(false);
  });
});

describe('profileSeries', () => {
  it('rejects non-positive or non-integer horizons', () => {
    expect(() => profileSeries([1, 2], 'D', 0)).toThrow(ConfigValidationError);
    expect(() => profileSeries([1, 2], 'D', -3)).toThrow(/positive integer/);
    expect(() => profileSeries([1, 2], 'D', 1.5)).toThrow(/positive integer/);
    expect(() => profileSeries([1, 2], 'D', Number.NaN)).toThrow(/positive integer/);
  });

  it('handles an empty history safely', () => {
    const profile = profileSeries([], 'D', 4);
    expect(profile).toEqual({
      historyLength: 0,
      horizon: 4,
      frequency: 'D',
      missingFraction: 0,
      seasonalityPeriod: 1,
      trendR2: 0,
      trendScore: 0,
      volatility: 0,
      seasonalAutocorrelation: 0,
    });
  });

  it('counts missing, non-finite and non-numeric entries in missingFraction', () => {
    const profile = profileSeries(
      [1, null, 2, undefined, 3, Number.NaN, Number.POSITIVE_INFINITY, 4] as Array<
        number | null | undefined
      >,
      'D',
      2,
    );
    expect(profile.historyLength).toBe(8);
    expect(profile.missingFraction).toBeCloseTo(4 / 8, 12);
    // Stats are computed on [1, 2, 3, 4]: mean 2.5, mean |diff| = 1.
    expect(profile.volatility).toBeCloseTo(1 / 2.5, 12);
    expect(profile.trendR2).toBeCloseTo(1, 12);
    expect(profile.trendScore).toBeGreaterThan(0);
  });

  it('returns zero trend/volatility statistics for a single observation', () => {
    const profile = profileSeries([5], 'D', 1);
    expect(profile.missingFraction).toBe(0);
    expect(profile.volatility).toBe(0);
    expect(profile.trendR2).toBe(0);
    expect(profile.trendScore).toBe(0);
  });

  it('computes volatility for two observations without a trend fit', () => {
    const profile = profileSeries([2, 4], 'D', 1);
    expect(profile.volatility).toBeCloseTo(2 / 3, 12);
    expect(profile.trendR2).toBe(0);
    expect(profile.trendScore).toBe(0);
  });

  it('handles zero-level histories without dividing by zero', () => {
    const profile = profileSeries([0, 0, 0, 0], 'D', 1);
    expect(profile.volatility).toBe(0);
    expect(profile.trendR2).toBe(0);
    expect(profile.trendScore).toBe(0);
  });

  it('handles constant non-zero histories without dividing by zero', () => {
    const profile = profileSeries([2, 2, 2, 2], 'D', 1);
    expect(profile.volatility).toBe(0);
    expect(profile.trendR2).toBe(0);
    expect(profile.trendScore).toBe(0);
  });

  it('measures trend strength on a linear ramp', () => {
    const profile = profileSeries([1, 2, 3, 4, 5], 'D', 3);
    expect(profile.trendR2).toBeCloseTo(1, 10);
    expect(profile.trendScore).toBeGreaterThan(1);
    expect(profile.volatility).toBeCloseTo(1 / 3, 12);
  });

  it('measures seasonal autocorrelation for a periodic hourly series', () => {
    const period = 24;
    const history = Array.from({ length: 60 }, (_, i) => 10 + Math.sin((2 * Math.PI * i) / period));
    const profile = profileSeries(history, 'H', 6);
    expect(profile.seasonalityPeriod).toBe(24);
    expect(profile.seasonalAutocorrelation).toBeGreaterThan(0.9);
    expect(profile.seasonalAutocorrelation).toBeLessThanOrEqual(1);
  });

  it('uses the most recent window when the history is longer than the cap', () => {
    const period = 12;
    const history = Array.from(
      { length: 300 },
      (_, i) => 5 + Math.cos((2 * Math.PI * i) / period) + i * 0.001,
    );
    const profile = profileSeries(history, 'M', 3);
    expect(profile.seasonalityPeriod).toBe(12);
    expect(profile.seasonalAutocorrelation).toBeGreaterThan(0.9);
  });

  it('skips seasonal autocorrelation when the history is too short', () => {
    const profile = profileSeries([1, 2, 3, 4, 5], 'H', 1);
    expect(profile.seasonalityPeriod).toBe(24);
    expect(profile.seasonalAutocorrelation).toBe(0);
  });

  it('returns zero seasonal autocorrelation for constant seasonal histories', () => {
    const history = new Array<number>(300).fill(3);
    const profile = profileSeries(history, 'M', 1);
    expect(profile.seasonalityPeriod).toBe(12);
    expect(profile.seasonalAutocorrelation).toBe(0);
  });
});

describe('memoryAwareBatchSize', () => {
  it('applies the default budget and cap at common context lengths', () => {
    expect(memoryAwareBatchSize(2048)).toBe(128);
    expect(memoryAwareBatchSize(32768)).toBe(2);
  });

  it('caps the batch by maxBatchSize', () => {
    expect(memoryAwareBatchSize(512, 4)).toBe(4);
    expect(memoryAwareBatchSize(1024, 10_000, 5_000_000, 32)).toBe(4882);
  });

  it('floors to at least one row when the budget is tiny', () => {
    expect(memoryAwareBatchSize(2048, 128, 100, 16)).toBe(1);
  });

  it('validates every numeric argument', () => {
    expect(() => memoryAwareBatchSize(0)).toThrow(/contextLength/);
    expect(() => memoryAwareBatchSize(1.5)).toThrow(/contextLength/);
    expect(() => memoryAwareBatchSize(2048, 0)).toThrow(/maxBatchSize/);
    expect(() => memoryAwareBatchSize(2048, 1, 0)).toThrow(/patchBudget/);
    expect(() => memoryAwareBatchSize(2048, 1, 100, 0)).toThrow(/patchSize/);
  });
});

describe('recommendForecastPlan', () => {
  const capabilities: AdvisorCapabilities = { nativeContext: 32768, hasCrossLearning: true };

  it('validates capabilities and options', () => {
    const profile = profileSeries(new Array<number>(10).fill(1), 'D', 2);
    expect(() =>
      recommendForecastPlan(profile, { nativeContext: 0, hasCrossLearning: false }),
    ).toThrow(/nativeContext/);
    expect(() => recommendForecastPlan(profile, capabilities, { seriesCount: 0 })).toThrow(
      /seriesCount/,
    );
    expect(() => recommendForecastPlan(profile, capabilities, { sharedContextCap: 0 })).toThrow(
      /sharedContextCap/,
    );
  });

  it('rejects cross-learning when unsupported or with a single series', () => {
    const profile = profileSeries(new Array<number>(10).fill(1), 'D', 2);
    expect(() =>
      recommendForecastPlan(
        profile,
        { nativeContext: 2048, hasCrossLearning: false },
        { crossLearning: 'on', seriesCount: 2 },
      ),
    ).toThrow(/does not expose group_ids/);
    expect(() =>
      recommendForecastPlan(profile, capabilities, { crossLearning: 'on', seriesCount: 1 }),
    ).toThrow(/at least two series/);
  });

  it('uses the shared 2048 cap for cross-learning', () => {
    const profile = profileSeries(new Array<number>(4096).fill(1), 'D', 6);
    const plan = recommendForecastPlan(profile, capabilities, {
      crossLearning: 'on',
      seriesCount: 2,
    });
    expect(plan).toMatchObject({
      contextCap: 2048,
      crossLearning: true,
      trendDifferencing: true,
      batchSize: 128,
    });
    expect(plan.rationale).toHaveLength(3);
    expect(plan.rationale[0]).toMatch(/shared 2048-step cap/);
  });

  it('caps cross-learning context at the observed history length', () => {
    const profile = profileSeries(new Array<number>(512).fill(1), 'D', 6);
    const plan = recommendForecastPlan(profile, capabilities, {
      crossLearning: 'on',
      seriesCount: 2,
      sharedContextCap: 1024,
    });
    expect(plan.contextCap).toBe(512);
    expect(plan.rationale[0]).toMatch(/shared 1024-step cap/);
  });

  it('falls back to the shared cap for empty cross-learning histories', () => {
    const profile = profileSeries([], 'D', 6);
    const plan = recommendForecastPlan(profile, capabilities, {
      crossLearning: 'on',
      seriesCount: 2,
    });
    expect(plan.contextCap).toBe(2048);
  });

  it('uses native context for independent long series', () => {
    const profile = profileSeries(new Array<number>(4096).fill(1), 'D', 6);
    const plan = recommendForecastPlan(profile, capabilities, { crossLearning: 'off' });
    expect(plan).toMatchObject({
      contextCap: 4096,
      crossLearning: false,
      trendDifferencing: true,
      batchSize: 128,
    });
    expect(plan.rationale[0]).toMatch(/native context 4096/);
  });

  it('uses the shared cap for independent short or empty series', () => {
    const short = profileSeries(new Array<number>(1000).fill(1), 'D', 2);
    const shortPlan = recommendForecastPlan(short, capabilities, { crossLearning: 'off' });
    expect(shortPlan.contextCap).toBe(1000);
    expect(shortPlan.rationale[0]).toMatch(/shared 2048-step cap/);

    const empty = profileSeries([], 'D', 2);
    const emptyPlan = recommendForecastPlan(
      empty,
      { nativeContext: 512, hasCrossLearning: false },
      { crossLearning: 'off' },
    );
    expect(emptyPlan.contextCap).toBe(512);
    expect(emptyPlan.rationale[0]).toMatch(/shared 512-step cap/);
  });

  it('auto-enables cross-learning only when supported with multiple series', () => {
    const profile = profileSeries(new Array<number>(10).fill(1), 'D', 2);
    const both = recommendForecastPlan(profile, capabilities, { seriesCount: 4 });
    expect(both.crossLearning).toBe(true);

    const single = recommendForecastPlan(profile, capabilities, { seriesCount: 1 });
    expect(single.crossLearning).toBe(false);

    const unsupported = recommendForecastPlan(
      profile,
      { nativeContext: 2048, hasCrossLearning: false },
      { seriesCount: 4 },
    );
    expect(unsupported.crossLearning).toBe(false);
  });

  it('applies the automatic, on and off trend-differencing rules', () => {
    const hourly = profileSeries(new Array<number>(10).fill(1), 'H', 2);
    expect(recommendForecastPlan(hourly, capabilities).trendDifferencing).toBe(false);
    expect(
      recommendForecastPlan(hourly, capabilities, { trendDifferencing: 'on' }).trendDifferencing,
    ).toBe(true);

    const daily = profileSeries(new Array<number>(10).fill(1), 'D', 2);
    expect(recommendForecastPlan(daily, capabilities).trendDifferencing).toBe(true);
    expect(
      recommendForecastPlan(daily, capabilities, { trendDifferencing: 'off' }).trendDifferencing,
    ).toBe(false);

    const unknown = profileSeries(new Array<number>(10).fill(1), '', 2);
    const unknownPlan = recommendForecastPlan(unknown, capabilities);
    expect(unknownPlan.trendDifferencing).toBe(false);
    expect(unknownPlan.rationale[1]).toMatch(/unknown frequency/);
  });

  it('honours explicit batch limits and memory budget options', () => {
    const profile = profileSeries(new Array<number>(2048).fill(1), 'D', 2);
    const plan = recommendForecastPlan(
      profile,
      { ...capabilities, maxBatchSize: 64 },
      { patchSize: 32, patchBudget: 100_000 },
    );
    // ceil(2048/32)=64 patches; 64^2=4096; floor(100000/4096)=24 rows.
    expect(plan.batchSize).toBe(24);
    expect(plan.rationale[2]).toMatch(
      /batch size 24 from rows × patches² budget 100000 at 2048-step context/,
    );
  });

  it('uses the default max batch size when capabilities omit it', () => {
    const profile = profileSeries(new Array<number>(2048).fill(1), 'D', 2);
    const plan = recommendForecastPlan(profile, capabilities);
    expect(plan.batchSize).toBe(DEFAULT_MAX_BATCH_SIZE);
  });
});

describe('FeatureGatedCombiner', () => {
  it('validates the component and feature counts', () => {
    expect(() => new FeatureGatedCombiner({ componentCount: 0, featureCount: 0 })).toThrow(
      /componentCount/,
    );
    expect(() => new FeatureGatedCombiner({ componentCount: 2, featureCount: -1 })).toThrow(
      /featureCount/,
    );
    expect(() => new FeatureGatedCombiner({ componentCount: 2, featureCount: 1.5 })).toThrow(
      /featureCount/,
    );
  });

  it('validates bias vectors', () => {
    expect(
      () => new FeatureGatedCombiner({ componentCount: 2, featureCount: 0, bias: [0] }),
    ).toThrow(/Expected 2 bias values/);
    expect(
      () =>
        new FeatureGatedCombiner({
          componentCount: 2,
          featureCount: 0,
          bias: [Number.NaN, 0],
        }),
    ).toThrow(/bias values must be finite/);
  });

  it('validates coefficient matrices', () => {
    expect(
      () =>
        new FeatureGatedCombiner({
          componentCount: 2,
          featureCount: 1,
          coefficients: [[1]],
        }),
    ).toThrow(/Expected 2 coefficient rows/);
    expect(
      () =>
        new FeatureGatedCombiner({
          componentCount: 2,
          featureCount: 2,
          coefficients: [[1, 2], [3]],
        }),
    ).toThrow(/row 1 has length 1, expected 2/);
    expect(
      () =>
        new FeatureGatedCombiner({
          componentCount: 1,
          featureCount: 1,
          coefficients: [[Number.POSITIVE_INFINITY]],
        }),
    ).toThrow(/coefficients must be finite/);
  });

  it('exposes the configured dimensions', () => {
    const combiner = new FeatureGatedCombiner({ componentCount: 3, featureCount: 2 });
    expect(combiner.componentCount).toBe(3);
    expect(combiner.featureCount).toBe(2);
  });

  it('returns uniform weights with default parameters and zero features', () => {
    const combiner = new FeatureGatedCombiner({ componentCount: 2, featureCount: 0 });
    expect(combiner.weightsFor()).toEqual([0.5, 0.5]);
    expect(combiner.weightsFor([])).toEqual([0.5, 0.5]);
  });

  it('computes stable softmax weights from bias and features', () => {
    const combiner = new FeatureGatedCombiner({
      componentCount: 2,
      featureCount: 2,
      bias: [0, 0],
      coefficients: [
        [1, 0],
        [-1, 0],
      ],
    });
    const weights = combiner.weightsFor([2, 99]);
    const expected = 1 / (1 + Math.exp(-4));
    expect(weights[0]).toBeCloseTo(expected, 12);
    expect(weights[1]).toBeCloseTo(1 - expected, 12);
    expect(weights[0]! + weights[1]!).toBeCloseTo(1, 12);
  });

  it('is numerically stable for large logits', () => {
    const combiner = new FeatureGatedCombiner({
      componentCount: 2,
      featureCount: 1,
      bias: [1000, 0],
      coefficients: [[0], [0]],
    });
    const weights = combiner.weightsFor([0]);
    expect(Number.isFinite(weights[0]!)).toBe(true);
    expect(weights[0]).toBeCloseTo(1, 12);
    expect(weights[1]).toBeCloseTo(0, 12);
  });

  it('rejects missing, mis-sized or non-finite features', () => {
    const combiner = new FeatureGatedCombiner({ componentCount: 2, featureCount: 2 });
    expect(() => combiner.weightsFor()).toThrow(/Expected 2 gate features, got 0/);
    expect(() => combiner.weightsFor([1])).toThrow(/Expected 2 gate features, got 1/);
    expect(() => combiner.weightsFor([1, Number.NaN])).toThrow(/features must be finite/);
  });

  it('blends components with uniform weights when featureless', () => {
    const combiner = new FeatureGatedCombiner({ componentCount: 2, featureCount: 0 });
    const blended = combiner.combine([
      component([0, 0], [[0, 0]]),
      component([10, 20], [[10, 20]]),
    ]);
    expect(blended.point).toEqual([5, 10]);
    expect(blended.quantiles).toEqual([[5, 10]]);
  });

  it('blends components using feature-dependent weights', () => {
    const combiner = new FeatureGatedCombiner({
      componentCount: 2,
      featureCount: 1,
      bias: [0, 0],
      coefficients: [[2], [0]],
    });
    const weights = combiner.weightsFor([1]);
    const blended = combiner.combine(
      [component([0, 0], [[0, 0]]), component([10, 20], [[10, 20]])],
      [1],
    );
    expect(blended.point[0]).toBeCloseTo(10 * weights[1]!, 12);
    expect(blended.quantiles[0]![1]).toBeCloseTo(20 * weights[1]!, 12);
    expect(weights[0]).toBeGreaterThan(weights[1]!);
  });

  it('rejects a mismatched number of forecast components', () => {
    const combiner = new FeatureGatedCombiner({ componentCount: 2, featureCount: 0 });
    expect(() => combiner.combine([component([0], [[0]])])).toThrow(
      /Expected 2 forecast components, got 1/,
    );
  });
});
