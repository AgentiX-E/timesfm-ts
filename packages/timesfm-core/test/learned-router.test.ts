import { describe, expect, it } from 'vitest';
import {
  applyAdvisorPlan,
  buildAdvisorInput,
  buildAdvisorSeriesEvidence,
  buildLearnedRouterSamples,
  LearnedRouterAdvisor,
  orchestrateForecasts,
  resolveAdvisorDecision,
  runParallelOrchestration,
  type AdvisorGroupEvidence,
  type AdvisorInput,
  type AdvisorPlan,
  type OrchestrationModel,
  type OrchestrationSeries,
} from '../src/orchestration.js';
import {
  extractRouterFeatures,
  fitLearnedRouter,
  LearnedRouterModel,
  routerFeatureCount,
  type LearnedRouterSample,
} from '../src/learned-router.js';
import { ConfigValidationError } from '../src/errors.js';
import type { GiftEvalForecast } from '../src/benchmarks/gift-eval.js';

const HISTORY = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
const FUTURE = [13, 14, 15, 16];

function forecastOf(horizon: number, value: number): GiftEvalForecast {
  return {
    point: Array.from({ length: horizon }, () => value),
    quantiles: Array.from({ length: 9 }, () => Array.from({ length: horizon }, () => value)),
  };
}

function seriesFixture(overrides: Partial<OrchestrationSeries> = {}): OrchestrationSeries {
  return {
    id: 's1',
    group: 'g1',
    frequency: 'D',
    history: HISTORY,
    horizon: FUTURE.length,
    future: FUTURE,
    ...overrides,
  };
}

function modelFixture(
  name: string,
  impl: (series: OrchestrationSeries) => Promise<GiftEvalForecast>,
): OrchestrationModel {
  return {
    name,
    async forecast(series) {
      return impl(series);
    },
  };
}

function metricSummary(value: number) {
  return { windows: 1, mae: value, rmse: value, mase: value, wql: value, coverage80: value };
}

function groupEvidence(id: string, metrics: AdvisorGroupEvidence['metrics']): AdvisorGroupEvidence {
  return {
    id,
    seriesCount: 1,
    profile: {
      historyLength: HISTORY.length,
      horizon: FUTURE.length,
      frequency: 'D',
      missingFraction: 0,
      seasonalityPeriod: 1,
      trendR2: 0.9,
      trendScore: 0.5,
      volatility: 0.1,
      seasonalAutocorrelation: 0.2,
    },
    metrics,
  };
}

function inputWithSeries(
  seriesFeatures: ReadonlyArray<{ id: string; groupId: string; features: number[] }>,
  modelNames: readonly string[] = ['a', 'b'],
): AdvisorInput {
  const metrics: Record<string, ReturnType<typeof metricSummary>> = {};
  modelNames.forEach((name, index) => {
    metrics[name] = metricSummary(0.1 + index * 0.1);
  });
  return {
    metric: 'wql',
    modelNames,
    overall: metrics,
    groups: [groupEvidence('g1', metrics)],
    series: seriesFeatures.map((entry) => ({
      id: entry.id,
      groupId: entry.groupId,
      features: entry.features,
    })),
  };
}

function syntheticSamples(): LearnedRouterSample[] {
  const samples: LearnedRouterSample[] = [];
  for (let i = 0; i < 200; i++) {
    const x = -1 + (2 * i) / 199;
    const noise = ((i * 37) % 11) / 100;
    samples.push({
      features: [x, noise],
      losses: x > 0 ? { a: 1 + noise, b: 3 + noise } : { a: 3 + noise, b: 1 + noise },
    });
  }
  return samples;
}

function learnedFixture(): LearnedRouterModel {
  return fitLearnedRouter(syntheticSamples(), { alpha: 0.1, models: ['a', 'b'] });
}

describe('routerFeatureCount and extractRouterFeatures', () => {
  it('computes a finite, deterministic feature vector with the documented dimension', () => {
    const input = {
      history: HISTORY,
      frequency: 'D',
      horizon: 4,
      modelNames: ['a', 'b'],
      pointForecasts: { a: [13, 13, 13, 13], b: [15, 15, 15, 15] },
      groupMetrics: { a: metricSummary(0.2), b: metricSummary(0.4) },
      metric: 'wql' as const,
    };
    const features = extractRouterFeatures(input);
    expect(features).toHaveLength(routerFeatureCount(2));
    expect(routerFeatureCount(5)).toBe(60);
    expect(features.every((value) => Number.isFinite(value))).toBe(true);
    expect(extractRouterFeatures(input)).toEqual(features);
    expect(() => routerFeatureCount(0)).toThrow(ConfigValidationError);
    expect(() => routerFeatureCount(1.5)).toThrow(ConfigValidationError);
  });

  it('resamples long horizons for the forecast-agreement feature', () => {
    const horizon = 120;
    const longForecast = Array.from({ length: horizon }, (_, index) => index);
    const features = extractRouterFeatures({
      history: HISTORY,
      frequency: 'D',
      horizon,
      modelNames: ['a', 'b'],
      pointForecasts: { a: longForecast, b: longForecast.map((value) => value + 1) },
      groupMetrics: {},
      metric: 'wql',
    });
    expect(features).toHaveLength(routerFeatureCount(2));
    expect(features.every((value) => Number.isFinite(value))).toBe(true);
  });

  it('requires at least one model name', () => {
    expect(() =>
      extractRouterFeatures({
        history: HISTORY,
        frequency: 'D',
        horizon: 4,
        modelNames: [],
        pointForecasts: {},
        groupMetrics: {},
        metric: 'wql',
      }),
    ).toThrow(ConfigValidationError);
  });

  it('encodes group evidence gaps, ranks and winner indicators', () => {
    const features = extractRouterFeatures({
      history: HISTORY,
      frequency: 'D',
      horizon: 4,
      modelNames: ['a', 'b'],
      pointForecasts: { a: [13, 13, 13, 13], b: [15, 15, 15, 15] },
      groupMetrics: { a: metricSummary(0.2), b: metricSummary(0.4) },
      metric: 'wql',
    });
    const group = features.slice(40);
    expect(group).toHaveLength(11);
    expect(group[0]).toBeCloseTo(0.2, 8);
    expect(group[1]).toBeCloseTo(0.4, 8);
    expect(group[2]).toBeCloseTo(0.1, 8);
    expect(group[3]).toBe(2);
    expect(group[4]).toBeCloseTo(0.2, 8);
    expect(group.slice(5, 7)).toEqual([0, 1]);
    expect(group.slice(7, 9)).toEqual([0, 1]);
    expect(group.slice(9, 11)).toEqual([1, 0]);
  });

  it('handles short, missing, constant and empty inputs without non-finite features', () => {
    const cases = [
      { history: [], frequency: 'D', horizon: 1 },
      { history: [null, Number.NaN, undefined, 5], frequency: 'D', horizon: 2 },
      { history: [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], frequency: 'D', horizon: 3 },
      { history: [1, 2, 3], frequency: '15T', horizon: 10 },
    ];
    for (const item of cases) {
      const features = extractRouterFeatures({
        ...item,
        modelNames: ['a', 'b'],
        pointForecasts: { a: null, b: [1, 2] },
        groupMetrics: {},
        metric: 'mase',
      });
      expect(features).toHaveLength(routerFeatureCount(2));
      expect(features.every((value) => Number.isFinite(value))).toBe(true);
    }
  });

  it('ignores non-finite group metrics and marks unavailable models', () => {
    const features = extractRouterFeatures({
      history: HISTORY,
      frequency: 'D',
      horizon: 4,
      modelNames: ['a', 'b', 'c'],
      pointForecasts: { a: [1, 2, 3, 4], b: null, c: [1, Number.NaN, 3, 4] },
      groupMetrics: { a: metricSummary(Number.NaN), b: metricSummary(0.5) },
      metric: 'wql',
    });
    expect(features.every((value) => Number.isFinite(value))).toBe(true);
    const group = features.slice(40);
    expect(group[3]).toBe(1);
    expect(group.slice(5, 8)).toEqual([5, 0, 5]);
    expect(group.slice(11, 14)).toEqual([0, 1, 0]);
  });

  it('returns zero disagreement features when fewer than two forecasts are available', () => {
    const features = extractRouterFeatures({
      history: HISTORY,
      frequency: 'D',
      horizon: 4,
      modelNames: ['a', 'b'],
      pointForecasts: { a: [13, 13, 13, 13], b: null },
      groupMetrics: {},
      metric: 'wql',
    });
    expect(features.slice(34, 40)).toEqual([0, 0, 0, 0, 0, 0]);
  });

  it('produces non-zero disagreement features for diverging forecasts', () => {
    const features = extractRouterFeatures({
      history: HISTORY,
      frequency: 'D',
      horizon: 4,
      modelNames: ['a', 'b'],
      pointForecasts: { a: [1, 1, 1, 1], b: [20, 20, 20, 20] },
      groupMetrics: {},
      metric: 'wql',
    });
    expect(features.slice(34, 40).some((value) => value > 0)).toBe(true);
  });

  it('covers unknown frequencies, short seasonal histories and non-array histories', () => {
    const unknown = extractRouterFeatures({
      history: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
      frequency: 'Z',
      horizon: 4,
      modelNames: ['a'],
      pointForecasts: { a: [13, 13, 13, 13] },
      groupMetrics: { a: metricSummary(1) },
      metric: 'wql',
    });
    expect(unknown.every((value) => Number.isFinite(value))).toBe(true);
    const shortSeasonal = extractRouterFeatures({
      history: [1, 2, 3],
      frequency: 'D',
      horizon: 2,
      modelNames: ['a'],
      pointForecasts: { a: [4, 5] },
      groupMetrics: {},
      metric: 'wql',
    });
    expect(shortSeasonal.every((value) => Number.isFinite(value))).toBe(true);
    const nonArray = extractRouterFeatures({
      history: undefined as never,
      frequency: 'D',
      horizon: 2,
      modelNames: ['a'],
      pointForecasts: {},
      groupMetrics: {},
      metric: 'wql',
    });
    expect(nonArray.every((value) => Number.isFinite(value))).toBe(true);
  });

  it('breaks group-evidence ties by model order', () => {
    const features = extractRouterFeatures({
      history: HISTORY,
      frequency: 'D',
      horizon: 4,
      modelNames: ['a', 'b'],
      pointForecasts: { a: [13, 13, 13, 13], b: [15, 15, 15, 15] },
      groupMetrics: { a: metricSummary(0.5), b: metricSummary(0.5) },
      metric: 'wql',
    });
    const group = features.slice(40);
    expect(group.slice(5, 7)).toEqual([0, 0]);
    expect(group.slice(7, 9)).toEqual([0, 1]);
    expect(group.slice(9, 11)).toEqual([1, 0]);
  });

  it('validates the horizon', () => {
    expect(() =>
      extractRouterFeatures({
        history: HISTORY,
        frequency: 'D',
        horizon: 0,
        modelNames: ['a'],
        pointForecasts: {},
        groupMetrics: {},
        metric: 'wql',
      }),
    ).toThrow(ConfigValidationError);
  });
});

describe('fitLearnedRouter and LearnedRouterModel', () => {
  it('learns a separable routing pattern and exposes deterministic predictions', () => {
    const model = learnedFixture();
    expect(model.modelNames).toEqual(['a', 'b']);
    expect(model.featureCount).toBe(2);
    expect(model.alpha).toBe(0.1);
    const positive = model.predict([1, 0]);
    const negative = model.predict([-1, 0]);
    expect(positive.a!).toBeLessThan(positive.b!);
    expect(negative.b!).toBeLessThan(negative.a!);
    expect(model.choose([1, 0])).toBe('a');
    expect(model.choose([-1, 0])).toBe('b');
  });

  it('produces normalised top-K softmax weights and validates options', () => {
    const model = learnedFixture();
    const weights = model.weights([1, 0], { temperature: 0.1, topK: 2 });
    expect(Object.keys(weights).sort()).toEqual(['a', 'b']);
    expect(Object.values(weights).reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 10);
    expect(weights.a!).toBeGreaterThan(weights.b!);
    const top1 = model.weights([1, 0], { temperature: 0.1, topK: 1 });
    expect(top1).toEqual({ a: 1 });
    expect(() => model.weights([1, 0], { temperature: 0 })).toThrow(ConfigValidationError);
    expect(() => model.weights([1, 0], { temperature: Number.NaN })).toThrow(ConfigValidationError);
    expect(() => model.weights([1, 0], { topK: 0 })).toThrow(ConfigValidationError);
    expect(() => model.weights([1, 0], { topK: 1.5 })).toThrow(ConfigValidationError);
  });

  it('preserves model order for ties', () => {
    const model = fitLearnedRouter(
      [
        { features: [0], losses: { b: 1, a: 1 } },
        { features: [1], losses: { a: 1, b: 1 } },
      ],
      { alpha: 1 },
    );
    expect(model.modelNames).toEqual(['a', 'b']);
    expect(model.choose([0])).toBe('a');
    expect(model.predict([0])).toEqual({ a: 0, b: 0 });
    expect(model.weights([0], { topK: 2 })).toEqual({ a: 0.5, b: 0.5 });
  });

  it('round-trips through JSON and validates malformed model data', () => {
    const model = learnedFixture();
    const clone = LearnedRouterModel.fromJSON(JSON.parse(JSON.stringify(model.toJSON())));
    expect(clone.toJSON()).toEqual(model.toJSON());
    expect(clone.predict([0.5, 0.1])).toEqual(model.predict([0.5, 0.1]));
    expect(() => LearnedRouterModel.fromJSON(null)).toThrow(ConfigValidationError);
    expect(() => LearnedRouterModel.fromJSON({ version: 2 })).toThrow(ConfigValidationError);
    const data = model.toJSON();
    expect(() =>
      LearnedRouterModel.fromJSON({ ...data, featureCount: data.featureCount + 1 }),
    ).toThrow(ConfigValidationError);
    expect(() =>
      LearnedRouterModel.fromJSON({ ...data, models: [...data.models, data.models[0]] }),
    ).toThrow(ConfigValidationError);
    expect(() => LearnedRouterModel.fromJSON({ ...data, means: [Number.NaN, 0] })).toThrow(
      ConfigValidationError,
    );
    expect(() =>
      LearnedRouterModel.fromJSON({
        ...data,
        coefficients: { ...data.coefficients, a: [1] },
      }),
    ).toThrow(ConfigValidationError);
    expect(() =>
      LearnedRouterModel.fromJSON({
        ...data,
        intercepts: { ...data.intercepts, a: Number.POSITIVE_INFINITY },
      }),
    ).toThrow(ConfigValidationError);
    expect(() => LearnedRouterModel.fromJSON({ ...data, featureCount: 0 })).toThrow(
      ConfigValidationError,
    );
    expect(() => LearnedRouterModel.fromJSON({ ...data, alpha: 0 })).toThrow(ConfigValidationError);
    expect(() => LearnedRouterModel.fromJSON({ ...data, means: [0] })).toThrow(
      ConfigValidationError,
    );
    expect(() => LearnedRouterModel.fromJSON({ ...data, scales: [1] })).toThrow(
      ConfigValidationError,
    );
    expect(() => LearnedRouterModel.fromJSON({ ...data, scales: [0, 1] })).toThrow(
      ConfigValidationError,
    );
    expect(() => LearnedRouterModel.fromJSON({ ...data, coefficients: null })).toThrow(
      ConfigValidationError,
    );
    expect(() => LearnedRouterModel.fromJSON({ ...data, intercepts: null })).toThrow(
      ConfigValidationError,
    );
    expect(() => LearnedRouterModel.fromJSON({ ...data, coefficients: { a: [0, 0] } })).toThrow(
      ConfigValidationError,
    );
    expect(() =>
      LearnedRouterModel.fromJSON({
        ...data,
        coefficients: { ...data.coefficients, a: [Number.NaN, 0] },
      }),
    ).toThrow(ConfigValidationError);
  });

  it('validates samples, features and options', () => {
    expect(() => fitLearnedRouter([])).toThrow(ConfigValidationError);
    expect(() => fitLearnedRouter([{ features: [], losses: { a: 1 } }])).toThrow(
      ConfigValidationError,
    );
    expect(() =>
      fitLearnedRouter([
        { features: [1, 2], losses: { a: 1 } },
        { features: [1], losses: { a: 1 } },
      ]),
    ).toThrow(ConfigValidationError);
    expect(() => fitLearnedRouter([{ features: [Number.NaN], losses: { a: 1 } }])).toThrow(
      ConfigValidationError,
    );
    expect(() => fitLearnedRouter([{ features: [1], losses: { a: 1 } }], { alpha: 0 })).toThrow(
      ConfigValidationError,
    );
    expect(() =>
      fitLearnedRouter([{ features: [1], losses: { a: 1 } }], { alpha: Number.NaN }),
    ).toThrow(ConfigValidationError);
    expect(() => fitLearnedRouter([{ features: [1], losses: { a: 1 } }], { models: [] })).toThrow(
      ConfigValidationError,
    );
    expect(() =>
      fitLearnedRouter([{ features: [1], losses: { a: 1 } }], { models: ['a', 'a'] }),
    ).toThrow(ConfigValidationError);
    expect(() => fitLearnedRouter([{ features: [1], losses: { a: 1 } }], { models: [''] })).toThrow(
      ConfigValidationError,
    );
    expect(() =>
      fitLearnedRouter([
        { features: undefined, losses: { a: 1 } } as unknown as {
          features: number[];
          losses: Record<string, number>;
        },
      ]),
    ).toThrow(ConfigValidationError);
  });

  it('requires model losses when models are not explicit', () => {
    expect(() => fitLearnedRouter([{ features: [1], losses: {} }])).toThrow(ConfigValidationError);
    const partial = fitLearnedRouter([
      { features: [1], losses: { a: 2 } },
      { features: [2], losses: undefined as unknown as Record<string, number> },
    ]);
    expect(partial.predict([1]).a).toBeGreaterThan(-1e6);
  });

  it('handles models without finite losses and single-model inputs', () => {
    const model = fitLearnedRouter(
      [
        { features: [1], losses: { a: 2, b: Number.NaN } },
        { features: [2], losses: { a: 4, b: Number.NaN } },
      ],
      { models: ['a', 'b'] },
    );
    expect(model.predict([1]).b).toBe(0);
    const single = fitLearnedRouter([{ features: [1], losses: { only: 3 } }]);
    expect(single.choose([1])).toBe('only');
    expect(single.weights([1])).toEqual({ only: 1 });
    const empty = fitLearnedRouter([{ features: [1], losses: { a: Number.NaN } }], {
      models: ['a', 'b'],
    });
    expect(empty.predict([1])).toEqual({ a: 0, b: 0 });
  });

  it('validates prediction inputs', () => {
    const model = learnedFixture();
    expect(() => model.predict([1])).toThrow(ConfigValidationError);
    expect(() => model.predict([1, Number.NaN])).toThrow(ConfigValidationError);
    expect(() => model.choose([1])).toThrow(ConfigValidationError);
    expect(() => model.predict(null as never)).toThrow(ConfigValidationError);
    expect(() => model.weights(null as never)).toThrow(ConfigValidationError);
  });

  it('handles constant features and zero-variance columns', () => {
    const model = fitLearnedRouter(
      [
        { features: [5, 0], losses: { a: 1, b: 2 } },
        { features: [5, 0], losses: { a: 2, b: 1 } },
      ],
      { alpha: 1 },
    );
    expect(model.predict([5, 0]).a).toBeCloseTo(model.predict([5, 0]).b, 10);
    expect(Number.isFinite(model.predict([5, 0]).a!)).toBe(true);
  });

  it('supports missing and negative losses without non-finite coefficients', () => {
    const model = fitLearnedRouter([
      { features: [0], losses: { a: 0, b: 2 } },
      { features: [1], losses: { a: Number.POSITIVE_INFINITY, b: -1 } },
    ]);
    const prediction = model.predict([0.5]);
    expect(Number.isFinite(prediction.a!)).toBe(true);
    expect(Number.isFinite(prediction.b!)).toBe(true);
  });
});

describe('LearnedRouterAdvisor', () => {
  const features = [
    [1, 0],
    [-1, 0],
  ];

  it('produces per-series selection decisions from series features', async () => {
    const advisor = new LearnedRouterAdvisor(learnedFixture(), { metric: 'mase' });
    expect(advisor.metric).toBe('mase');
    const plan = await advisor.recommend(
      inputWithSeries([
        { id: 's1', groupId: 'g1', features: features[0]! },
        { id: 's2', groupId: 'g1', features: features[1]! },
      ]),
      'wql',
    );
    expect(plan.source).toBe('learned');
    expect(plan.metric).toBe('wql');
    expect(plan.model).toBe('learned-router-v1');
    expect(plan.decisions).toHaveLength(2);
    expect(plan.decisions[0]).toMatchObject({
      seriesId: 's1',
      groupId: 'g1',
      mode: 'select',
      model: 'a',
    });
    expect(plan.decisions[1]).toMatchObject({ seriesId: 's2', model: 'b' });
    expect(plan.rationale).toContain('learned router');
    expect(new LearnedRouterAdvisor(learnedFixture()).metric).toBe('wql');
  });

  it('falls back to the first model for the default model and single-model confidence', async () => {
    const single = fitLearnedRouter([{ features: [1], losses: { only: 2 } }]);
    const advisor = new LearnedRouterAdvisor(single);
    const plan = await advisor.recommend({
      metric: 'wql',
      modelNames: ['only'],
      overall: {},
      groups: [],
      series: [{ id: 's1', groupId: 'g1', features: [1] }],
    });
    expect(plan.defaultModel).toBe('only');
    expect(plan.decisions[0]!.confidence).toBe(1);
    expect(plan.decisions[0]!.model).toBe('only');
  });

  it('clamps confidence when predictions are nearly tied', async () => {
    const model = fitLearnedRouter(
      [
        { features: [0], losses: { a: 1, b: 1 } },
        { features: [1], losses: { a: 1, b: 1 } },
      ],
      { alpha: 1 },
    );
    const advisor = new LearnedRouterAdvisor(model);
    const plan = await advisor.recommend(
      inputWithSeries([{ id: 's1', groupId: 'g1', features: [0] }]),
    );
    expect(plan.decisions[0]!.confidence).toBe(1);
    expect(plan.defaultModel).toBe('a');
  });

  it('supports blend mode with top-K softmax weights', async () => {
    const advisor = new LearnedRouterAdvisor(learnedFixture(), {
      mode: 'blend',
      temperature: 0.1,
      topK: 2,
    });
    const plan = await advisor.recommend(
      inputWithSeries([{ id: 's1', groupId: 'g1', features: features[0]! }]),
    );
    expect(plan.decisions[0]!.mode).toBe('ensemble');
    expect(plan.decisions[0]!.weights).toBeDefined();
    expect(
      Object.values(plan.decisions[0]!.weights!).reduce((sum, value) => sum + value, 0),
    ).toBeCloseTo(1, 10);
    expect(plan.metric).toBe('wql');
  });

  it('validates constructor options', () => {
    const model = learnedFixture();
    expect(() => new LearnedRouterAdvisor(null as never)).toThrow(ConfigValidationError);
    expect(() => new LearnedRouterAdvisor(model, { mode: 'bad' as never })).toThrow(
      ConfigValidationError,
    );
    expect(() => new LearnedRouterAdvisor(model, { temperature: 0 })).toThrow(
      ConfigValidationError,
    );
    expect(() => new LearnedRouterAdvisor(model, { temperature: Number.NaN })).toThrow(
      ConfigValidationError,
    );
    expect(() => new LearnedRouterAdvisor(model, { topK: 0 })).toThrow(ConfigValidationError);
    expect(() => new LearnedRouterAdvisor(model, { topK: 1.2 })).toThrow(ConfigValidationError);
  });

  it('falls back to the heuristic plan when no series evidence is present', async () => {
    const advisor = new LearnedRouterAdvisor(learnedFixture(), {
      metric: 'wql',
      fallback: { policy: 'blend', temperature: 0.2, topK: 2 },
    });
    const evidence: AdvisorInput = {
      metric: 'wql',
      modelNames: ['a', 'b'],
      overall: { a: metricSummary(0.2), b: metricSummary(0.4) },
      groups: [groupEvidence('g1', { a: metricSummary(0.2), b: metricSummary(0.4) })],
    };
    const plan = await advisor.recommend(evidence);
    expect(plan.source).toBe('heuristic');
    expect(plan.rationale).toContain('learned router unavailable');
    expect(plan.decisions[0]!.mode).toBe('ensemble');
  });

  it('throws when fallback is disabled and series evidence is missing', async () => {
    const advisor = new LearnedRouterAdvisor(learnedFixture(), { allowFallback: false });
    await expect(
      advisor.recommend({
        metric: 'wql',
        modelNames: ['a', 'b'],
        overall: {},
        groups: [],
      }),
    ).rejects.toBeInstanceOf(ConfigValidationError);
  });

  it('validates series features through the model', async () => {
    const advisor = new LearnedRouterAdvisor(learnedFixture());
    await expect(
      advisor.recommend(inputWithSeries([{ id: 's1', groupId: 'g1', features: [1, 2, 3] }])),
    ).rejects.toBeInstanceOf(ConfigValidationError);
  });
});

describe('series-scoped decisions and router evidence builders', () => {
  it('prefers series decisions over group and global decisions', () => {
    const plan: AdvisorPlan = {
      source: 'learned',
      metric: 'wql',
      defaultModel: 'a',
      rationale: 'test',
      decisions: [
        { groupId: null, mode: 'select', model: 'a', confidence: 1, rationale: 'global' },
        { groupId: 'g1', mode: 'select', model: 'b', confidence: 1, rationale: 'group' },
        {
          seriesId: 's2',
          groupId: 'g1',
          mode: 'select',
          model: 'c',
          confidence: 1,
          rationale: 'series',
        },
      ],
    };
    expect(resolveAdvisorDecision(plan, 'g1', 's1')?.model).toBe('b');
    expect(resolveAdvisorDecision(plan, 'g1', 's2')?.model).toBe('c');
    expect(resolveAdvisorDecision(plan, 'g2', 's3')?.model).toBe('a');
    expect(resolveAdvisorDecision(plan, 'g2', 's3')?.rationale).toBe('global');
    const seriesOnlyGlobal: AdvisorPlan = {
      source: 'learned',
      metric: 'wql',
      defaultModel: 'a',
      rationale: 'test',
      decisions: [
        {
          seriesId: 's1',
          groupId: null,
          mode: 'select',
          model: 'a',
          confidence: 1,
          rationale: 'series-global',
        },
      ],
    };
    expect(resolveAdvisorDecision(seriesOnlyGlobal, 'g1', 's2')).toBeNull();
    expect(resolveAdvisorDecision(seriesOnlyGlobal, 'g1', 's1')?.model).toBe('a');
  });

  it('applies series decisions in applyAdvisorPlan', () => {
    const series = [seriesFixture({ id: 's1' }), seriesFixture({ id: 's2' })];
    const plan: AdvisorPlan = {
      source: 'learned',
      metric: 'wql',
      defaultModel: 'a',
      rationale: 'test',
      decisions: [
        { groupId: 'g1', mode: 'select', model: 'a', confidence: 1, rationale: 'group' },
        {
          seriesId: 's2',
          groupId: 'g1',
          mode: 'select',
          model: 'b',
          confidence: 1,
          rationale: 's2',
        },
      ],
    };
    const application = applyAdvisorPlan({
      plan,
      series,
      forecastsByModel: {
        a: [forecastOf(4, 13), forecastOf(4, 13)],
        b: [forecastOf(4, 20), forecastOf(4, 20)],
      },
    });
    expect(application.errors).toEqual([]);
    expect(application.choices.map((choice) => choice.model)).toEqual(['a', 'b']);
    expect(application.choices[1]!.decisionGroupId).toBe('g1');
  });

  it('adds series features to buildAdvisorInput without exposing labels', async () => {
    const models = [
      modelFixture('m1', async () => forecastOf(4, 13)),
      modelFixture('m2', async () => forecastOf(4, 20)),
    ];
    const series = [
      seriesFixture({ id: 's1', group: 'g1' }),
      seriesFixture({ id: 's2', group: 'g2' }),
    ];
    const run = await runParallelOrchestration({ models, series });
    const input = buildAdvisorInput(run, series, 'mase');
    expect(input.series).toHaveLength(2);
    expect(input.series![0]!.id).toBe('s1');
    expect(input.series![0]!.groupId).toBe('g1');
    expect(input.series![0]!.features).toHaveLength(routerFeatureCount(2));
    expect(input.series![0]!.features.every((value) => Number.isFinite(value))).toBe(true);
    expect(JSON.stringify(input)).not.toContain('"future"');
  });

  it('builds series evidence against externally supplied group metrics', async () => {
    const models = [modelFixture('m1', async () => forecastOf(4, 13))];
    const series = [seriesFixture({ id: 's1', group: 'g1' })];
    const run = await runParallelOrchestration({ models, series });
    const evidence = buildAdvisorSeriesEvidence(
      run,
      series,
      run.modelNames,
      { g1: { m1: metricSummary(0.123) } },
      'wql',
    );
    expect(evidence[0]!.features).toHaveLength(routerFeatureCount(1));
    expect(evidence[0]!.features[40]).toBeCloseTo(0.123, 8);
    const missingGroup = buildAdvisorSeriesEvidence(run, series, run.modelNames, {}, 'wql');
    expect(missingGroup[0]!.features.slice(40, 45)).toEqual([0, 0, 0, 0, 0]);
    expect(() => buildAdvisorSeriesEvidence(run, null as never, run.modelNames, {}, 'wql')).toThrow(
      ConfigValidationError,
    );
  });

  it('builds leave-one-out training samples and labels', async () => {
    const models = [
      modelFixture('m1', async () => forecastOf(4, 13)),
      modelFixture('m2', async () => forecastOf(4, 20)),
    ];
    const series = [
      seriesFixture({ id: 's1', group: 'g1', future: [14, 14, 14, 14] }),
      seriesFixture({ id: 's2', group: 'g1', future: [21, 21, 21, 21] }),
    ];
    const run = await runParallelOrchestration({ models, series });
    const dataset = buildLearnedRouterSamples(run, series, 'mae');
    expect(dataset.modelNames).toEqual(['m1', 'm2']);
    expect(dataset.metric).toBe('mae');
    expect(dataset.samples).toHaveLength(2);
    expect(dataset.samples[0]!.features).toHaveLength(routerFeatureCount(2));
    // Leave-one-out evidence for s1 only contains s2's scores (m1=8, m2=1).
    expect(dataset.samples[0]!.features[40]).toBeCloseTo(1, 8);
    expect(dataset.samples[0]!.features[41]).toBeCloseTo(8, 8);
    expect(dataset.samples[0]!.features[45]).toBeCloseTo(7, 8);
    expect(dataset.samples[0]!.features[46]).toBeCloseTo(0, 8);
    expect(dataset.samples[0]!.losses).toEqual({ m1: 1, m2: 6 });
    expect(dataset.samples[1]!.losses).toEqual({ m1: 8, m2: 1 });
    // For s2, the LOO evidence contains s1's scores (m1=1, m2=6).
    expect(dataset.samples[1]!.features[40]).toBeCloseTo(1, 8);
    expect(dataset.samples[1]!.features[45]).toBeCloseTo(0, 8);
    expect(dataset.samples[1]!.features[46]).toBeCloseTo(5, 8);
  });

  it('handles missing and malformed forecasts while building training samples', async () => {
    const failing: OrchestrationModel = {
      name: 'm2',
      async forecast() {
        throw new Error('offline');
      },
    };
    const malformed = modelFixture('m3', async () => ({ point: [1], quantiles: [] }));
    const good = modelFixture('m1', async () => forecastOf(4, 13));
    const series = [seriesFixture({ id: 's1', group: 'g1' })];
    const run = await runParallelOrchestration({ models: [good, failing, malformed], series });
    const dataset = buildLearnedRouterSamples(run, series, 'wql');
    expect(dataset.modelNames).toEqual(['m1', 'm2', 'm3']);
    expect(dataset.samples).toHaveLength(1);
    expect(dataset.samples[0]!.losses.m2).toBeNaN();
    expect(Number.isFinite(dataset.samples[0]!.features[0]!)).toBe(true);
  });

  it('defaults the group key in training sample construction', async () => {
    const models = [modelFixture('m1', async () => forecastOf(4, 13))];
    const series = [seriesFixture({ id: 's1', group: undefined })];
    const run = await runParallelOrchestration({ models, series });
    const dataset = buildLearnedRouterSamples(run, series, 'wql');
    expect(dataset.samples).toHaveLength(1);
    expect(dataset.samples[0]!.features).toHaveLength(routerFeatureCount(1));
  });

  it('validates misaligned series in training sample construction', async () => {
    const models = [modelFixture('m1', async () => forecastOf(4, 13))];
    const series = [seriesFixture()];
    const run = await runParallelOrchestration({ models, series });
    expect(() => buildLearnedRouterSamples(run, [], 'wql')).toThrow(ConfigValidationError);
  });
});

describe('orchestrateForecasts with a learned router', () => {
  it('routes the main series using rolling-origin backtest evidence', async () => {
    const models = [
      modelFixture('a', async (series) => forecastOf(series.horizon, 13)),
      modelFixture('b', async (series) => forecastOf(series.horizon, 20)),
    ];
    const series = [
      seriesFixture({
        id: 's1',
        group: 'g1',
        history: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        future: [17, 18, 19, 20],
      }),
      seriesFixture({
        id: 's2',
        group: 'g1',
        history: [16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
        future: [0, -1, -2, -3],
      }),
    ];
    const initial = await runParallelOrchestration({ models, series });
    const dataset = buildLearnedRouterSamples(initial, series, 'wql');
    const model = fitLearnedRouter(dataset.samples, { models: dataset.modelNames, alpha: 10 });
    const advisor = new LearnedRouterAdvisor(model);
    const outcome = await orchestrateForecasts({
      models,
      series,
      metric: 'wql',
      advisor,
      backtest: { folds: 2 },
    });
    expect(outcome.backtest?.windows).toBe(4);
    expect(outcome.plan.source).toBe('learned');
    expect(outcome.plan.decisions.map((decision) => decision.seriesId)).toEqual(['s1', 's2']);
    expect(outcome.application.errors).toEqual([]);
    expect(outcome.application.choices).toHaveLength(2);
    expect(outcome.recommendedMetrics).not.toBeNull();
    expect(outcome.recommendedNormalizedMase).not.toBeNull();
  });

  it('routes main series with evidence computed from the main run', async () => {
    const models = [
      modelFixture('a', async (series) => forecastOf(series.horizon, 13)),
      modelFixture('b', async (series) => forecastOf(series.horizon, 20)),
    ];
    const series = [seriesFixture({ id: 's1', group: 'g1' })];
    const initial = await runParallelOrchestration({ models, series });
    const dataset = buildLearnedRouterSamples(initial, series, 'wql');
    const router = fitLearnedRouter(dataset.samples, { models: dataset.modelNames, alpha: 10 });
    const advisor = new LearnedRouterAdvisor(router);
    const outcome = await orchestrateForecasts({
      models,
      series,
      metric: 'wql',
      advisor,
    });
    expect(outcome.plan.source).toBe('learned');
    expect(outcome.plan.decisions[0]!.seriesId).toBe('s1');
    expect(outcome.application.choices[0]!.seriesId).toBe('s1');
  });
});
