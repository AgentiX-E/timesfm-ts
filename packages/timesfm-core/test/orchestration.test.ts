import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  applyAdvisorPlan,
  buildAdvisorInput,
  buildAdvisorPrompt,
  createForecastAdvisor,
  createOpenAiCompatibleAdvisorClient,
  createRollingOriginSeries,
  heuristicAdvisorPlan,
  LlmForecastAdvisor,
  normalizedMaseForForecasts,
  orchestrateForecasts,
  parseAdvisorPlan,
  resolveAdvisorDecision,
  runParallelOrchestration,
  scoreOrchestrationForecasts,
  type AdvisorChatMessage,
  type AdvisorGroupEvidence,
  type AdvisorInput,
  type AdvisorLlmClient,
  type AdvisorParseContext,
  type AdvisorPlan,
  type FetchLike,
  type ForecastAdvisor,
  type OrchestrationModel,
  type OrchestrationSeries,
} from '../src/orchestration.js';
import { ConfigValidationError, LlmAdvisorError } from '../src/errors.js';
import {
  giftEvalBaselineForecast,
  type GiftEvalForecast,
  type GiftEvalWindow,
} from '../src/benchmarks/gift-eval.js';

const HISTORY = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
const FUTURE = [13, 14, 15, 16];

function forecastOf(horizon: number, value: number): GiftEvalForecast {
  return {
    point: Array.from({ length: horizon }, () => value),
    quantiles: Array.from({ length: 9 }, () => Array.from({ length: horizon }, () => value)),
  };
}

function baselineForecast(series: OrchestrationSeries): GiftEvalForecast {
  const window: GiftEvalWindow = {
    config: series.group ?? 'default',
    itemId: series.id,
    frequency: series.frequency,
    history: series.history,
    future: series.future ?? [],
  };
  return giftEvalBaselineForecast(window, 'seasonal-naive');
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
  calls: string[] = [],
): OrchestrationModel {
  return {
    name,
    async forecast(series) {
      calls.push(`${name}:${series.id}`);
      return impl(series);
    },
  };
}

function metricSummary(value: number) {
  return { windows: 1, mae: value, rmse: value, mase: value, wql: value, coverage80: value };
}

function evidenceFixture(overrides: Partial<AdvisorInput> = {}): AdvisorInput {
  const group: AdvisorGroupEvidence = {
    id: 'g1',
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
    metrics: { m1: metricSummary(0.2), m2: metricSummary(0.4) },
  };
  return {
    metric: 'wql',
    modelNames: ['m1', 'm2'],
    overall: { m1: metricSummary(0.25), m2: metricSummary(0.5) },
    groups: [group],
    ...overrides,
  };
}

afterEach(() => {
  vi.unstubAllEnvs();
});

describe('runParallelOrchestration', () => {
  it('rejects invalid models and series with ConfigValidationError', async () => {
    const model = modelFixture('m1', async (s) => forecastOf(s.horizon, 1));
    const base = { models: [model], series: [seriesFixture()] };
    await expect(runParallelOrchestration({ ...base, models: [] })).rejects.toBeInstanceOf(
      ConfigValidationError,
    );
    await expect(
      runParallelOrchestration({
        ...base,
        models: undefined as unknown as OrchestrationModel[],
      }),
    ).rejects.toBeInstanceOf(ConfigValidationError);
    await expect(
      runParallelOrchestration({ ...base, models: [null as unknown as OrchestrationModel] }),
    ).rejects.toBeInstanceOf(ConfigValidationError);
    await expect(
      runParallelOrchestration({ ...base, models: [{ ...model, name: '' }] }),
    ).rejects.toBeInstanceOf(ConfigValidationError);
    await expect(
      runParallelOrchestration({ ...base, models: [{ ...model, name: 123 as unknown as string }] }),
    ).rejects.toBeInstanceOf(ConfigValidationError);
    await expect(runParallelOrchestration({ ...base, models: [model, model] })).rejects.toThrow(
      /Duplicate orchestration model name/,
    );
    await expect(
      runParallelOrchestration({
        ...base,
        models: [{ name: 'm1', forecast: 'nope' as unknown as OrchestrationModel['forecast'] }],
      }),
    ).rejects.toBeInstanceOf(ConfigValidationError);
  });

  it('validates series shape, ids, horizon, history and frequency', async () => {
    const model = modelFixture('m1', async (s) => forecastOf(s.horizon, 1));
    const invoke = (series: unknown) =>
      runParallelOrchestration({
        models: [model],
        series: series as OrchestrationSeries[],
      });
    await expect(invoke(undefined)).rejects.toBeInstanceOf(ConfigValidationError);
    await expect(invoke([null])).rejects.toBeInstanceOf(ConfigValidationError);
    await expect(invoke([seriesFixture({ id: '' })])).rejects.toBeInstanceOf(ConfigValidationError);
    await expect(invoke([seriesFixture(), seriesFixture()])).rejects.toThrow(/Duplicate series id/);
    await expect(invoke([seriesFixture({ horizon: 0 })])).rejects.toThrow(/positive integer/);
    await expect(invoke([seriesFixture({ horizon: 1.5 })])).rejects.toThrow(/positive integer/);
    await expect(
      invoke([seriesFixture({ history: 'bad' as unknown as readonly number[] })]),
    ).rejects.toThrow(/history must be an array/);
    await expect(invoke([seriesFixture({ frequency: '' })])).rejects.toThrow(/frequency/);
    await expect(invoke([seriesFixture({ frequency: 3 as unknown as string })])).rejects.toThrow(
      /frequency/,
    );
  });

  it('validates concurrency', async () => {
    const model = modelFixture('m1', async (s) => forecastOf(s.horizon, 1));
    for (const concurrency of [0, -1, 1.5, Number.NaN]) {
      await expect(
        runParallelOrchestration({ models: [model], series: [seriesFixture()], concurrency }),
      ).rejects.toThrow(/concurrency must be a positive integer/);
    }
  });

  it('runs every model over every series and aggregates metrics deterministically', async () => {
    const calls: string[] = [];
    const models = [
      modelFixture('m2', async (s) => forecastOf(s.horizon, 14), calls),
      modelFixture('m1', async (s) => forecastOf(s.horizon, 13), calls),
    ];
    const series = [
      seriesFixture({ id: 'b', group: 'g1' }),
      seriesFixture({ id: 'a', group: 'g2' }),
    ];
    const run = await runParallelOrchestration({ models, series, concurrency: 2 });
    expect(run.modelNames).toEqual(['m2', 'm1']);
    expect(run.seriesIds).toEqual(['b', 'a']);
    expect(run.errors).toEqual([]);
    expect(calls.sort()).toEqual(['m1:a', 'm1:b', 'm2:a', 'm2:b']);
    for (const name of ['m1', 'm2']) {
      expect(run.forecasts[name]).toHaveLength(2);
      expect(run.forecasts[name]![0]).toBeDefined();
      expect(run.forecasts[name]![1]).toBeDefined();
    }
    const summaries = Object.fromEntries(run.summaries.map((s) => [s.name, s]));
    expect(summaries.m2!.forecasts).toBe(2);
    expect(summaries.m2!.errors).toBe(0);
    expect(summaries.m2!.metrics!.windows).toBe(2);
    // Closer constant forecast has lower MAE than the distant one.
    expect(summaries.m1!.metrics!.mae).toBeGreaterThan(summaries.m2!.metrics!.mae);
  });

  it('honours the cache and skips repeated inference', async () => {
    const calls: string[] = [];
    const model = modelFixture('m1', async (s) => forecastOf(s.horizon, 13), calls);
    const cache = new Map<string, GiftEvalForecast>();
    const series = [seriesFixture()];
    const first = await runParallelOrchestration({ models: [model], series, cache });
    const second = await runParallelOrchestration({ models: [model], series, cache });
    expect(calls).toEqual(['m1:s1']);
    expect(second.forecasts.m1![0]).toBe(first.forecasts.m1![0]);
    expect(cache.get('m1\u0000s1')).toBeDefined();
  });

  it('limits concurrent work to the configured worker count', async () => {
    let active = 0;
    let peak = 0;
    const model: OrchestrationModel = {
      name: 'slow',
      async forecast(s) {
        active += 1;
        peak = Math.max(peak, active);
        await new Promise((resolve) => setTimeout(resolve, 5));
        active -= 1;
        return forecastOf(s.horizon, 13);
      },
    };
    const series = [
      seriesFixture({ id: 'a' }),
      seriesFixture({ id: 'b' }),
      seriesFixture({ id: 'c' }),
    ];
    await runParallelOrchestration({ models: [model], series, concurrency: 2 });
    expect(peak).toBe(2);
  });

  it('isolates per-job failures and reports deterministic error ordering', async () => {
    const failing: OrchestrationModel = {
      name: 'a-fail',
      async forecast(s) {
        if (s.id === 'b') throw new Error('boom');
        return forecastOf(s.horizon, 13);
      },
    };
    const throwString: OrchestrationModel = {
      name: 'b-string',
      async forecast(s) {
        if (s.id === 'a') throw 'plain failure';
        return forecastOf(s.horizon, 13);
      },
    };
    const series = [seriesFixture({ id: 'b' }), seriesFixture({ id: 'a' })];
    const run = await runParallelOrchestration({ models: [failing, throwString], series });
    expect(run.errors).toEqual([
      { model: 'a-fail', seriesId: 'b', message: 'boom' },
      { model: 'b-string', seriesId: 'a', message: 'plain failure' },
    ]);
    const summaries = Object.fromEntries(run.summaries.map((s) => [s.name, s]));
    expect(summaries['a-fail']!.forecasts).toBe(1);
    expect(summaries['a-fail']!.errors).toBe(1);
    expect(run.forecasts['b-string']![0]).toBeDefined();
    expect(run.forecasts['b-string']![1]).toBeUndefined();
  });

  it('orders errors for the same model by series id', async () => {
    const bad = modelFixture('bad', async () => ({ point: [1], quantiles: [] }));
    const series = [
      seriesFixture({ id: 'b', group: 'g1' }),
      seriesFixture({ id: 'a', group: 'g2' }),
    ];
    const run = await runParallelOrchestration({ models: [bad], series });
    expect(run.errors).toEqual([
      { model: 'bad', seriesId: 'a', message: expect.any(String) },
      { model: 'bad', seriesId: 'b', message: expect.any(String) },
    ]);
  });

  it('records scoring failures separately and handles series without futures', async () => {
    const bad = modelFixture('bad', async () => ({
      point: [1],
      quantiles: [],
    }));
    const good = modelFixture('good', async (s) => forecastOf(s.horizon, 13));
    const series = [
      seriesFixture({ id: 'valid' }),
      seriesFixture({ id: 'no-future', future: undefined }),
    ];
    const run = await runParallelOrchestration({ models: [good, bad], series });
    const summaries = Object.fromEntries(run.summaries.map((s) => [s.name, s]));
    // The good model scored one series (the no-future series contributes no score).
    expect(summaries.good!.forecasts).toBe(2);
    expect(summaries.good!.errors).toBe(0);
    expect(summaries.good!.metrics!.windows).toBe(1);
    // The malformed forecast fails scoring on the valid series.
    expect(summaries.bad!.forecasts).toBe(2);
    expect(summaries.bad!.errors).toBe(1);
    expect(run.errors.some((e) => e.model === 'bad' && e.seriesId === 'valid')).toBe(true);
    expect(summaries.bad!.metrics).toBeNull();
  });

  it('returns null metrics when no series can be scored', async () => {
    const model = modelFixture('m1', async (s) => forecastOf(s.horizon, 13));
    const run = await runParallelOrchestration({
      models: [model],
      series: [seriesFixture({ future: [] })],
    });
    expect(run.summaries[0]!.metrics).toBeNull();
    expect(run.errors).toEqual([]);
  });

  it('handles empty series arrays without spawning work', async () => {
    const calls: string[] = [];
    const model = modelFixture('m1', async (s) => forecastOf(s.horizon, 13), calls);
    const run = await runParallelOrchestration({ models: [model], series: [] });
    expect(run.seriesIds).toEqual([]);
    expect(calls).toEqual([]);
    expect(run.summaries[0]!.forecasts).toBe(0);
    expect(run.summaries[0]!.metrics).toBeNull();
  });

  it('stores model names like __proto__ as own properties without polluting prototypes', async () => {
    const model = modelFixture('__proto__', async (s) => forecastOf(s.horizon, 13));
    const run = await runParallelOrchestration({
      models: [model],
      series: [seriesFixture()],
    });
    expect(Object.prototype.hasOwnProperty.call(run.forecasts, '__proto__')).toBe(true);
    expect(Object.getOwnPropertyDescriptor(run.forecasts, '__proto__')?.value).toHaveLength(1);
    expect(run.forecasts['__proto__']![0]?.point[0]).toBe(13);
    expect(({} as Record<string, unknown>).point).toBeUndefined();
    expect(({} as Record<string, unknown>).forecasts).toBeUndefined();
  });
});

describe('scoreOrchestrationForecasts', () => {
  it('returns null when no forecast can be scored', () => {
    const series = [seriesFixture({ future: undefined }), seriesFixture({ id: 's2' })];
    expect(scoreOrchestrationForecasts(series, [forecastOf(4, 13), undefined])).toBeNull();
  });

  it('scores the provided forecasts', () => {
    const series = [seriesFixture(), seriesFixture({ id: 's2' })];
    const summary = scoreOrchestrationForecasts(series, [forecastOf(4, 13), forecastOf(4, 14)]);
    expect(summary).not.toBeNull();
    expect(summary!.windows).toBe(2);
    expect(summary!.mae).toBeCloseTo(1.25, 10);
  });
});

describe('normalizedMaseForForecasts', () => {
  it('returns null when there are no scored forecasts', () => {
    expect(
      normalizedMaseForForecasts([seriesFixture({ future: undefined })], [undefined]),
    ).toBeNull();
    expect(normalizedMaseForForecasts([], [])).toBeNull();
  });

  it('returns 1 when a model reproduces the seasonal-naive baseline', () => {
    const series = [seriesFixture()];
    const baseline = baselineForecast(series[0]!);
    const ratio = normalizedMaseForForecasts(series, [baseline]);
    expect(ratio).toBeCloseTo(1, 10);
  });

  it('aggregates per group with a geometric mean and skips malformed forecasts', () => {
    const a = seriesFixture({ id: 'a', group: 'g1' });
    const b = seriesFixture({ id: 'b', group: 'g2' });
    const c = seriesFixture({ id: 'c', group: 'g1' });
    const malformed: GiftEvalForecast = { point: [1], quantiles: [] };
    const ratio = normalizedMaseForForecasts(
      [a, b, c],
      [baselineForecast(a), baselineForecast(b), malformed],
    );
    // g1 only retains its valid window; both groups have ratio 1.
    expect(ratio).toBeCloseTo(1, 10);
  });

  it('defaults the group to "default" when omitted', () => {
    const series = [seriesFixture({ group: undefined })];
    const ratio = normalizedMaseForForecasts(series, [baselineForecast(series[0]!)]);
    expect(ratio).toBeCloseTo(1, 10);
  });

  it('returns 0 when a group has a perfect forecast', () => {
    const series = [seriesFixture()];
    const exact: GiftEvalForecast = {
      point: FUTURE,
      quantiles: Array.from({ length: 9 }, () => FUTURE),
    };
    expect(normalizedMaseForForecasts(series, [exact])).toBe(0);
  });

  it('returns null when all windows fail scoring', () => {
    const series = [seriesFixture()];
    const malformed: GiftEvalForecast = { point: [1], quantiles: [] };
    expect(normalizedMaseForForecasts(series, [malformed])).toBeNull();
  });

  it('ignores non-finite MASE contributions inside a group', () => {
    const valid = seriesFixture({ id: 'valid' });
    const allMissing = seriesFixture({
      id: 'missing',
      future: [Number.NaN, Number.NaN, Number.NaN, Number.NaN],
    });
    const ratio = normalizedMaseForForecasts(
      [allMissing, valid],
      [forecastOf(4, 1), baselineForecast(valid)],
    );
    expect(ratio).toBeCloseTo(1, 10);
  });
});

describe('buildAdvisorInput', () => {
  it('rejects misaligned series arrays', async () => {
    const model = modelFixture('m1', async (s) => forecastOf(s.horizon, 13));
    const series = [seriesFixture()];
    const run = await runParallelOrchestration({ models: [model], series });
    expect(() => buildAdvisorInput(run, [])).toThrow(ConfigValidationError);
    expect(() => buildAdvisorInput(run, undefined as unknown as OrchestrationSeries[])).toThrow(
      ConfigValidationError,
    );
  });

  it('condenses per-group profiles and metrics without exposing raw observations', async () => {
    const models = [
      modelFixture('m1', async (s) => forecastOf(s.horizon, 13)),
      modelFixture('m2', async (s) => forecastOf(s.horizon, 20)),
    ];
    const series = [
      seriesFixture({ id: 'a', group: 'g1' }),
      seriesFixture({ id: 'b', group: 'g2', future: undefined }),
      seriesFixture({ id: 'c', group: 'g1' }),
    ];
    const run = await runParallelOrchestration({ models, series });
    const input = buildAdvisorInput(run, series, 'mase');
    expect(input.metric).toBe('mase');
    expect(input.modelNames).toEqual(['m1', 'm2']);
    expect(Object.keys(input.overall).sort()).toEqual(['m1', 'm2']);
    expect(input.groups.map((g) => g.id)).toEqual(['g1', 'g2']);
    const g1 = input.groups[0]!;
    expect(g1.seriesCount).toBe(2);
    expect(g1.metrics.m1!.windows).toBe(2);
    expect(g1.profile.historyLength).toBe(HISTORY.length);
    expect(g1.profile.frequency).toBe('D');
    const g2 = input.groups[1]!;
    expect(g2.seriesCount).toBe(1);
    expect(g2.metrics).toEqual({});
    expect(JSON.stringify(input)).not.toContain('"future"');
  });

  it('defaults metric to wql and handles the default group plus scoring errors', async () => {
    const model = modelFixture('m1', async () => ({ point: [1], quantiles: [] }));
    const series = [seriesFixture({ group: undefined })];
    const run = await runParallelOrchestration({ models: [model], series });
    const input = buildAdvisorInput(run, series);
    expect(input.metric).toBe('wql');
    expect(input.groups[0]!.id).toBe('default');
    expect(input.groups[0]!.metrics).toEqual({});
    expect(input.overall).toEqual({});
  });

  it('skips summaries whose metrics are null', async () => {
    const series = [seriesFixture({ future: undefined })];
    const model = modelFixture('m1', async (s) => forecastOf(s.horizon, 13));
    const run = await runParallelOrchestration({ models: [model], series });
    const input = buildAdvisorInput(run, series);
    expect(input.overall).toEqual({});
    expect(input.groups[0]!.metrics).toEqual({});
  });

  it('handles missing forecasts for a model inside a group', async () => {
    const modelA = modelFixture('m1', async (s) => forecastOf(s.horizon, 13));
    const failing: OrchestrationModel = {
      name: 'm2',
      async forecast() {
        throw new Error('offline');
      },
    };
    const series = [seriesFixture()];
    const run = await runParallelOrchestration({ models: [modelA, failing], series });
    const input = buildAdvisorInput(run, series);
    expect(Object.keys(input.groups[0]!.metrics)).toEqual(['m1']);
    expect(Object.keys(input.overall)).toEqual(['m1']);
  });
});

describe('heuristicAdvisorPlan', () => {
  it('requires at least one model name', () => {
    expect(() => heuristicAdvisorPlan(evidenceFixture({ modelNames: [] }))).toThrow(
      ConfigValidationError,
    );
    expect(() => heuristicAdvisorPlan(evidenceFixture({ modelNames: null as never }))).toThrow(
      ConfigValidationError,
    );
  });

  it('selects the lowest-loss model per group with margin-based confidence', () => {
    const plan = heuristicAdvisorPlan(evidenceFixture());
    expect(plan.source).toBe('heuristic');
    expect(plan.metric).toBe('wql');
    expect(plan.defaultModel).toBe('m1');
    expect(plan.decisions).toHaveLength(1);
    expect(plan.decisions[0]).toMatchObject({
      groupId: 'g1',
      mode: 'select',
      model: 'm1',
    });
    expect(plan.decisions[0]!.confidence).toBeCloseTo(0.5, 10);
    expect(plan.decisions[0]!.rationale).toContain('m1');
  });

  it('assigns confidence 1 for single-model groups and falls back to the first model', () => {
    const input = evidenceFixture({
      modelNames: ['only'],
      overall: {},
      groups: [
        {
          ...evidenceFixture().groups[0]!,
          metrics: { only: metricSummary(0.3) },
        },
      ],
    });
    const plan = heuristicAdvisorPlan(input, 'mae');
    expect(plan.metric).toBe('mae');
    expect(plan.defaultModel).toBe('only');
    expect(plan.decisions[0]!.confidence).toBe(1);
    expect(plan.decisions[0]!.model).toBe('only');
  });

  it('handles ties, extra metric models, non-finite metrics and empty groups', () => {
    const input = evidenceFixture({
      modelNames: ['m1', 'm2'],
      overall: {
        m1: { ...metricSummary(Number.NaN) },
        m2: metricSummary(0.5),
      },
      groups: [
        {
          ...evidenceFixture().groups[0]!,
          id: 'tie',
          metrics: {
            m1: metricSummary(0.4),
            m2: metricSummary(0.4),
            extra: metricSummary(0.1),
          },
        },
        {
          ...evidenceFixture().groups[0]!,
          id: 'no-finite',
          metrics: { m1: metricSummary(Number.POSITIVE_INFINITY) },
        },
      ],
    });
    const plan = heuristicAdvisorPlan(input);
    // m1 has non-finite overall metric, so m2 is the default model.
    expect(plan.defaultModel).toBe('m2');
    // Extra metric keys are ignored; ties keep the first listed model with
    // zero margin confidence.
    expect(plan.decisions).toHaveLength(1);
    expect(plan.decisions[0]!.groupId).toBe('tie');
    expect(plan.decisions[0]!.model).toBe('m1');
    expect(plan.decisions[0]!.confidence).toBe(0);
    expect(plan.rationale).toContain('1/2 groups');
  });

  it('gates low-confidence groups to the default model', () => {
    const gated = heuristicAdvisorPlan(evidenceFixture(), 'wql', { minConfidence: 0.6 });
    expect(gated.decisions[0]).toMatchObject({
      groupId: 'g1',
      mode: 'default',
      confidence: 0.5,
    });
    expect(gated.decisions[0]!.model).toBeUndefined();
    expect(gated.decisions[0]!.rationale).toContain('below gate 0.6');
    expect(gated.rationale).toContain('gate 0.6');
    const boundary = heuristicAdvisorPlan(evidenceFixture(), 'wql', { minConfidence: 0.5 });
    expect(boundary.decisions[0]!.mode).toBe('select');
    const disabled = heuristicAdvisorPlan(evidenceFixture(), 'wql', { minConfidence: 0 });
    expect(disabled.decisions[0]!.mode).toBe('select');
    expect(disabled.rationale).not.toContain('gate');
  });

  it('uses a runner-up from the ordered model list and handles a zero runner-up', () => {
    const plan = heuristicAdvisorPlan(
      evidenceFixture({
        modelNames: ['m1', 'm2', 'm3'],
        overall: { m1: metricSummary(0.2), m2: metricSummary(0.6), m3: metricSummary(0.4) },
        groups: [
          {
            ...evidenceFixture().groups[0]!,
            metrics: {
              m1: metricSummary(0),
              m2: metricSummary(0),
            },
          },
        ],
      }),
    );
    expect(plan.defaultModel).toBe('m1');
    // Zero runner-up takes the single-model confidence branch.
    expect(plan.decisions[0]!.confidence).toBe(1);
    expect(plan.decisions[0]!.rationale).toContain('vs runner-up');
  });

  it('keeps the runner-up when later models are worse', () => {
    const plan = heuristicAdvisorPlan(
      evidenceFixture({
        modelNames: ['m1', 'm2', 'm3'],
        overall: { m1: metricSummary(0.2) },
        groups: [
          {
            ...evidenceFixture().groups[0]!,
            metrics: {
              m1: metricSummary(0.2),
              m2: metricSummary(0.4),
              m3: metricSummary(0.6),
            },
          },
        ],
      }),
    );
    expect(plan.decisions[0]!.model).toBe('m1');
    expect(plan.decisions[0]!.confidence).toBeCloseTo(0.5, 10);
  });

  it('handles a second-best that arrives before the best', () => {
    const plan = heuristicAdvisorPlan(
      evidenceFixture({
        modelNames: ['m1', 'm2', 'm3'],
        overall: { m1: metricSummary(0.2) },
        groups: [
          {
            ...evidenceFixture().groups[0]!,
            metrics: {
              m1: metricSummary(0.5),
              m2: metricSummary(0.3),
              m3: metricSummary(0.1),
            },
          },
        ],
      }),
    );
    expect(plan.decisions[0]!.model).toBe('m3');
    expect(plan.decisions[0]!.confidence).toBeCloseTo((0.3 - 0.1) / 0.3, 10);
  });

  it('handles duplicate metric keys and missing summaries safely', () => {
    const plan = heuristicAdvisorPlan(
      evidenceFixture({
        modelNames: ['m1', 'm1', 'm2'],
        overall: { m1: metricSummary(0.2) },
        groups: [
          {
            ...evidenceFixture().groups[0]!,
            metrics: { m2: metricSummary(0.8) },
          },
        ],
      }),
    );
    expect(plan.decisions[0]!.model).toBe('m2');
    expect(plan.decisions[0]!.confidence).toBe(1);
    expect(plan.decisions[0]!.rationale).not.toContain('runner-up');
  });
});

describe('heuristicAdvisorPlan blend policy', () => {
  function blendEvidence(losses: Record<string, number>, modelNames?: string[]): AdvisorInput {
    const names = modelNames ?? Object.keys(losses);
    return evidenceFixture({
      modelNames: names,
      overall: Object.fromEntries(names.map((name) => [name, metricSummary(losses[name]!)])),
      groups: [
        {
          ...evidenceFixture().groups[0]!,
          metrics: Object.fromEntries(names.map((name) => [name, metricSummary(losses[name]!)])),
        },
      ],
    });
  }

  it('mixes the top-K models with scale-free softmax weights', () => {
    const input = blendEvidence({ m1: 0.2, m2: 0.4, m3: 0.6 });
    const plan = heuristicAdvisorPlan(input, 'mase', {
      policy: 'blend',
      temperature: 0.2,
      topK: 3,
    });
    const decision = plan.decisions[0]!;
    expect(decision.mode).toBe('ensemble');
    expect(decision.model).toBeUndefined();
    const weights = decision.weights!;
    expect(Object.keys(weights).sort()).toEqual(['m1', 'm2', 'm3']);
    const total = Object.values(weights).reduce((sum, value) => sum + value, 0);
    expect(total).toBeCloseTo(1, 12);
    expect(weights.m1).toBeGreaterThan(weights.m2!);
    expect(weights.m2).toBeGreaterThan(weights.m3!);
    // exp(0) / (exp(0) + exp(-5) + exp(-10))
    const denominator = 1 + Math.exp(-5) + Math.exp(-10);
    expect(weights.m1).toBeCloseTo(1 / denominator, 10);
    expect(weights.m2).toBeCloseTo(Math.exp(-5) / denominator, 10);
    expect(decision.confidence).toBeCloseTo(0.5, 10);
    expect(decision.rationale).toContain('softmax blend of 3 models');
    expect(plan.rationale).toContain('heuristic blend by mase');
  });

  it('respects topK and scales the temperature with the best loss', () => {
    const input = blendEvidence({ m1: 0.2, m2: 0.4, m3: 0.6 });
    const plan = heuristicAdvisorPlan(input, 'mase', { policy: 'blend', topK: 2 });
    const weights = plan.decisions[0]!.weights!;
    expect(Object.keys(weights).sort()).toEqual(['m1', 'm2']);
    expect(plan.decisions[0]!.rationale).toContain('K=2');
    // A larger temperature flattens the weights.
    const warm = heuristicAdvisorPlan(input, 'mase', {
      policy: 'blend',
      temperature: 1,
      topK: 3,
    });
    expect(warm.decisions[0]!.weights!.m2!).toBeGreaterThan(weights.m2!);
  });

  it('falls back to selection for a single model, topK=1 or a zero best loss', () => {
    const single = heuristicAdvisorPlan(blendEvidence({ m1: 0.3 }), 'mase', { policy: 'blend' });
    expect(single.decisions[0]!.mode).toBe('select');
    expect(single.decisions[0]!.model).toBe('m1');
    const topOne = heuristicAdvisorPlan(blendEvidence({ m1: 0.2, m2: 0.4 }), 'mase', {
      policy: 'blend',
      topK: 1,
    });
    expect(topOne.decisions[0]!.mode).toBe('select');
    const zero = heuristicAdvisorPlan(blendEvidence({ m1: 0, m2: 0.2 }), 'mase', {
      policy: 'blend',
    });
    expect(zero.decisions[0]!.mode).toBe('select');
    expect(zero.decisions[0]!.confidence).toBe(1);
  });

  it('rankings keep declaration order on ties regardless of metric key order', () => {
    const input = evidenceFixture({
      modelNames: ['m2', 'm1', 'm3'],
      overall: {},
      groups: [
        {
          ...evidenceFixture().groups[0]!,
          metrics: {
            m3: metricSummary(0.1),
            m1: metricSummary(0.1),
            m2: metricSummary(0.5),
          },
        },
      ],
    });
    const plan = heuristicAdvisorPlan(input, 'wql', { policy: 'blend', topK: 3 });
    // m1 and m3 tie at loss 0.1 and m1 is declared before m3.
    expect(Object.keys(plan.decisions[0]!.weights!)).toEqual(['m1', 'm3', 'm2']);
  });

  it('gates low-confidence groups instead of blending them', () => {
    const plan = heuristicAdvisorPlan(blendEvidence({ m1: 0.2, m2: 0.4 }), 'mase', {
      policy: 'blend',
      minConfidence: 0.6,
    });
    expect(plan.decisions[0]).toMatchObject({ mode: 'default', confidence: 0.5 });
    expect(plan.decisions[0]!.weights).toBeUndefined();
    expect(plan.rationale).toContain('gate 0.6');
  });

  it('validates policy, temperature and topK options', () => {
    const input = blendEvidence({ m1: 0.2, m2: 0.4 });
    expect(() => heuristicAdvisorPlan(input, 'wql', { policy: 'hedge' as never })).toThrow(
      ConfigValidationError,
    );
    expect(() => heuristicAdvisorPlan(input, 'wql', { policy: 'blend', temperature: 0 })).toThrow(
      ConfigValidationError,
    );
    expect(() =>
      heuristicAdvisorPlan(input, 'wql', { policy: 'blend', temperature: Number.NaN }),
    ).toThrow(ConfigValidationError);
    expect(() => heuristicAdvisorPlan(input, 'wql', { policy: 'blend', topK: 0 })).toThrow(
      ConfigValidationError,
    );
    expect(() => heuristicAdvisorPlan(input, 'wql', { policy: 'blend', topK: 1.5 })).toThrow(
      ConfigValidationError,
    );
    expect(() => heuristicAdvisorPlan(input, 'wql', { minConfidence: -0.1 })).toThrow(
      ConfigValidationError,
    );
    expect(() => heuristicAdvisorPlan(input, 'wql', { minConfidence: 1.1 })).toThrow(
      ConfigValidationError,
    );
    expect(() => heuristicAdvisorPlan(input, 'wql', { minConfidence: Number.NaN })).toThrow(
      ConfigValidationError,
    );
  });
});

describe('resolveAdvisorDecision', () => {
  const plan: AdvisorPlan = {
    source: 'heuristic',
    metric: 'wql',
    defaultModel: 'm1',
    rationale: 'r',
    decisions: [
      {
        groupId: null,
        mode: 'select',
        model: 'm2',
        confidence: 0.5,
        rationale: 'global',
      },
      {
        groupId: 'g1',
        mode: 'select',
        model: 'm1',
        confidence: 0.9,
        rationale: 'specific',
      },
    ],
  };

  it('prefers an explicit group decision, then a global decision', () => {
    expect(resolveAdvisorDecision(plan, 'g1')?.model).toBe('m1');
    expect(resolveAdvisorDecision(plan, 'g2')?.model).toBe('m2');
    expect(resolveAdvisorDecision(plan, null)?.model).toBe('m2');
  });

  it('returns null when no decision applies', () => {
    expect(resolveAdvisorDecision({ ...plan, decisions: [] }, 'g1')).toBeNull();
  });
});

describe('applyAdvisorPlan', () => {
  const series = [
    seriesFixture({ id: 'a', group: 'g1' }),
    seriesFixture({ id: 'b', group: 'g2' }),
    seriesFixture({ id: 'c', group: undefined }),
  ];
  const forecastsByModel = {
    m1: [forecastOf(4, 1), forecastOf(4, 2), forecastOf(4, 3)],
    m2: [forecastOf(4, 10), forecastOf(4, 20), forecastOf(4, 30)],
  };
  const basePlan: AdvisorPlan = {
    source: 'heuristic',
    metric: 'wql',
    defaultModel: 'm1',
    rationale: 'base',
    decisions: [],
  };

  it('falls back to the default model when no decision applies', () => {
    const app = applyAdvisorPlan({ plan: basePlan, forecastsByModel, series });
    expect(app.errors).toEqual([]);
    expect(app.forecasts).toEqual(forecastsByModel.m1);
    expect(app.choices.every((c) => c.mode === 'default')).toBe(true);
    expect(app.choices[0]).toMatchObject({
      seriesId: 'a',
      groupId: 'g1',
      decisionGroupId: null,
      mode: 'default',
      model: 'm1',
      confidence: 1,
    });
    expect(app.choices[2]!.groupId).toBe('default');
  });

  it('applies group and global select decisions and records metadata', () => {
    const plan: AdvisorPlan = {
      ...basePlan,
      decisions: [
        { groupId: 'g1', mode: 'select', model: 'm2', confidence: 0.8, rationale: 'pick m2' },
        { groupId: null, mode: 'select', model: 'm1', confidence: 0.6, rationale: 'global m1' },
      ],
    };
    const app = applyAdvisorPlan({ plan, forecastsByModel, series });
    expect(app.errors).toEqual([]);
    expect(app.forecasts[0]).toBe(forecastsByModel.m2[0]);
    expect(app.forecasts[1]).toBe(forecastsByModel.m1[1]);
    expect(app.choices[0]).toMatchObject({
      seriesId: 'a',
      groupId: 'g1',
      decisionGroupId: 'g1',
      mode: 'select',
      model: 'm2',
      confidence: 0.8,
      rationale: 'pick m2',
    });
    expect(app.choices[1]!.decisionGroupId).toBeNull();
  });

  it('falls back to the plan default model when a select decision has no model', () => {
    const plan: AdvisorPlan = {
      ...basePlan,
      decisions: [{ groupId: 'g1', mode: 'select', confidence: 0.5, rationale: 'no model' }],
    };
    const app = applyAdvisorPlan({ plan, forecastsByModel, series });
    expect(app.choices[0]!.model).toBe('m1');
    expect(app.forecasts[0]).toBe(forecastsByModel.m1[0]);
  });

  it('combines ensemble members with normalized weights', () => {
    const plan: AdvisorPlan = {
      ...basePlan,
      decisions: [
        {
          groupId: 'g1',
          mode: 'ensemble',
          weights: { m1: 1, m2: 3, unused: 0 },
          confidence: 0.7,
          rationale: 'blend',
        },
      ],
    };
    const app = applyAdvisorPlan({ plan, forecastsByModel, series });
    expect(app.errors).toEqual([]);
    expect(app.choices[0]!.mode).toBe('ensemble');
    expect(app.choices[0]!.weights).toEqual({ m1: 0.25, m2: 0.75 });
    expect(app.choices[0]!.model).toBeUndefined();
    expect(app.forecasts[0]).toEqual({
      point: Array.from({ length: 4 }, () => 0.25 * 1 + 0.75 * 10),
      quantiles: Array.from({ length: 9 }, () =>
        Array.from({ length: 4 }, () => 0.25 * 1 + 0.75 * 10),
      ),
    });
    expect(app.forecasts[1]).toBe(forecastsByModel.m1[1]);
  });

  it('returns the member forecast directly for a single-member ensemble', () => {
    const plan: AdvisorPlan = {
      ...basePlan,
      decisions: [
        {
          groupId: 'g1',
          mode: 'ensemble',
          weights: { m2: 5 },
          confidence: 0.5,
          rationale: 'single',
        },
      ],
    };
    const app = applyAdvisorPlan({ plan, forecastsByModel, series });
    expect(app.errors).toEqual([]);
    expect(app.forecasts[0]).toBe(forecastsByModel.m2[0]);
    expect(app.choices[0]!.weights).toEqual({ m2: 1 });
  });

  it('skips failed ensemble members and renormalizes the remaining weights', () => {
    const partialForecasts = {
      m1: [forecastOf(4, 1), forecastOf(4, 2), forecastOf(4, 3)],
      m2: [forecastOf(4, 10), undefined, forecastOf(4, 30)],
    };
    const plan: AdvisorPlan = {
      ...basePlan,
      decisions: [
        {
          groupId: null,
          mode: 'ensemble',
          weights: { m1: 1, m2: 1 },
          confidence: 0.5,
          rationale: 'blend',
        },
      ],
    };
    const app = applyAdvisorPlan({ plan, forecastsByModel: partialForecasts, series });
    expect(app.errors).toEqual([]);
    expect(app.choices[0]!.weights).toEqual({ m1: 0.5, m2: 0.5 });
    expect(app.choices[1]!.weights).toEqual({ m1: 1 });
    expect(app.forecasts[1]).toBe(partialForecasts.m1[1]);
    expect(app.choices[2]!.weights).toEqual({ m1: 0.5, m2: 0.5 });
    // When every member failed on a series the error names the first one.
    const allFailed = applyAdvisorPlan({
      plan,
      forecastsByModel: {
        m1: [undefined, undefined, undefined],
        m2: [undefined, undefined, undefined],
      },
      series,
    });
    expect(allFailed.errors).toHaveLength(3);
    expect(allFailed.errors[0]!.message).toMatch(/Missing forecast for ensemble member "m1"/);
  });

  it('records errors for invalid weights, missing weights and missing member forecasts', () => {
    const make = (weights?: Record<string, number>) => {
      const app = applyAdvisorPlan({
        plan: {
          ...basePlan,
          decisions: [
            {
              groupId: 'g1',
              mode: 'ensemble',
              ...(weights !== undefined ? { weights } : {}),
              confidence: 0.5,
              rationale: 'bad',
            },
          ],
        },
        forecastsByModel,
        series,
      });
      expect(app.forecasts[0]).toBeUndefined();
      expect(app.errors).toHaveLength(1);
      expect(app.errors[0]!.seriesId).toBe('a');
      return app.errors[0]!.message;
    };
    expect(make(undefined)).toMatch(/must include weights/);
    expect(make({ m1: -1 })).toMatch(/finite and >= 0/);
    expect(make({ m1: Number.NaN })).toMatch(/finite and >= 0/);
    expect(make({ m1: 0, m2: 0 })).toMatch(/positive weight/);
    expect(make({ missing: 1 })).toMatch(/Missing forecast for ensemble member/);
    // Non-group series still resolve through the default selection.
  });

  it('records errors for missing select forecasts', () => {
    const app = applyAdvisorPlan({
      plan: {
        ...basePlan,
        defaultModel: 'gone',
      },
      forecastsByModel,
      series,
    });
    expect(app.forecasts).toEqual([undefined, undefined, undefined]);
    expect(app.choices).toEqual([]);
    expect(app.errors).toHaveLength(3);
    expect(app.errors[0]!.message).toMatch(/Missing forecast for model "gone"/);
  });
});

describe('createOpenAiCompatibleAdvisorClient', () => {
  it('validates base URL, model, fetch, timeout and temperature', () => {
    expect(() => createOpenAiCompatibleAdvisorClient({ model: 'm' })).toThrow(LlmAdvisorError);
    expect(() => createOpenAiCompatibleAdvisorClient({ baseUrl: 'http://x' })).toThrow(
      /model is required/,
    );
    expect(() => createOpenAiCompatibleAdvisorClient({ baseUrl: '  ' })).toThrow(
      /base URL is required/,
    );
    expect(() =>
      createOpenAiCompatibleAdvisorClient({ baseUrl: 'http://x', model: 'm', timeoutMs: 0 }),
    ).toThrow(/timeoutMs/);
    expect(() =>
      createOpenAiCompatibleAdvisorClient({
        baseUrl: 'http://x',
        model: 'm',
        timeoutMs: Number.NaN,
      }),
    ).toThrow(/timeoutMs/);
    expect(() =>
      createOpenAiCompatibleAdvisorClient({
        baseUrl: 'http://x',
        model: 'm',
        temperature: Number.POSITIVE_INFINITY,
      }),
    ).toThrow(/temperature/);
    expect(() =>
      createOpenAiCompatibleAdvisorClient({
        baseUrl: 'http://x',
        model: 'm',
        fetchFn: 'nope' as unknown as FetchLike,
      }),
    ).toThrow(/fetch implementation/);
  });

  it('reads base URL, model and API key from TIMESFM_LLM_* environment variables', async () => {
    vi.stubEnv('TIMESFM_LLM_BASE_URL', 'https://env.example/v1/');
    vi.stubEnv('TIMESFM_LLM_MODEL', 'env-model');
    vi.stubEnv('TIMESFM_LLM_API_KEY', 'env-key');
    let capturedUrl = '';
    let capturedInit: Parameters<FetchLike>[1];
    const fetchFn: FetchLike = async (url, init) => {
      capturedUrl = url;
      capturedInit = init;
      return {
        ok: true,
        status: 200,
        async text() {
          return JSON.stringify({ choices: [{ message: { content: '{"decisions":[]}' } }] });
        },
      };
    };
    const client = createOpenAiCompatibleAdvisorClient({ fetchFn });
    expect(client.model).toBe('env-model');
    const content = await client.complete([{ role: 'user', content: 'hello' }]);
    expect(content).toBe('{"decisions":[]}');
    expect(capturedUrl).toBe('https://env.example/v1/chat/completions');
    expect(capturedInit?.method).toBe('POST');
    expect(capturedInit?.headers?.authorization).toBe('Bearer env-key');
    expect(capturedInit?.headers?.['content-type']).toBe('application/json');
    const body = JSON.parse(capturedInit?.body ?? '{}');
    expect(body).toMatchObject({
      model: 'env-model',
      messages: [{ role: 'user', content: 'hello' }],
      temperature: 0,
      stream: false,
      response_format: { type: 'json_object' },
    });
    expect(body.max_tokens).toBeUndefined();
  });

  it('forwards explicit options, headers, max tokens, timeout and temperature', async () => {
    let capturedInit: Parameters<FetchLike>[1];
    const fetchFn: FetchLike = async (_url, init) => {
      capturedInit = init;
      return {
        ok: true,
        status: 200,
        async text() {
          return JSON.stringify({ choices: [{ message: { content: 'ok' } }] });
        },
      };
    };
    const client = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1///',
      model: 'explicit',
      apiKey: '',
      timeoutMs: 1234,
      temperature: 0.25,
      maxTokens: 64,
      headers: { 'x-trace': '1' },
      fetchFn,
    });
    await client.complete([{ role: 'assistant', content: 'c' }], { timeoutMs: 50 });
    const headers = capturedInit?.headers ?? {};
    expect(headers['x-trace']).toBe('1');
    expect(headers.authorization).toBeUndefined();
    const body = JSON.parse(capturedInit?.body ?? '{}');
    expect(body.model).toBe('explicit');
    expect(body.temperature).toBe(0.25);
    expect(body.max_tokens).toBe(64);
  });

  it('maps HTTP errors without leaking the API key', async () => {
    const fetchFn: FetchLike = async () => ({
      ok: false,
      status: 429,
      async text() {
        return 'rate limited';
      },
    });
    const client = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      apiKey: 'super-secret',
      fetchFn,
    });
    await expect(client.complete([])).rejects.toMatchObject({
      name: 'LlmAdvisorError',
      status: 429,
      message: 'LLM request failed with HTTP 429: rate limited',
    });
  });

  it('includes a bounded, key-redacted HTTP error body in failures', async () => {
    const longBody = `invalid key super-secret ${'x'.repeat(400)}\nsecond line`;
    const client = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      apiKey: 'super-secret',
      fetchFn: async () => ({
        ok: false,
        status: 401,
        async text() {
          return longBody;
        },
      }),
    });
    const error = await client.complete([]).catch((reason: unknown) => reason as Error);
    expect(error).toBeInstanceOf(LlmAdvisorError);
    expect((error as LlmAdvisorError).status).toBe(401);
    expect(error.message).toContain('HTTP 401: invalid key *** ');
    expect(error.message).not.toContain('super-secret');
    expect(error.message).not.toContain('second line');
    expect(error.message.length).toBeLessThan(300);

    const emptyBody = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      fetchFn: async () => ({
        ok: false,
        status: 500,
        async text() {
          return '   ';
        },
      }),
    });
    await expect(emptyBody.complete([])).rejects.toThrow(/HTTP 500\.$/);
  });

  it('retries transient failures and fails fast on non-retryable statuses', async () => {
    let attempts = 0;
    const transient = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      retries: 2,
      retryDelayMs: 1,
      fetchFn: async () => {
        attempts += 1;
        if (attempts < 3) {
          return {
            ok: false,
            status: attempts === 1 ? 429 : 503,
            async text() {
              return 'busy';
            },
          };
        }
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({ choices: [{ message: { content: 'recovered' } }] });
          },
        };
      },
    });
    expect(await transient.complete([])).toBe('recovered');
    expect(attempts).toBe(3);

    let unauthorizedAttempts = 0;
    const unauthorized = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      retries: 2,
      retryDelayMs: 0,
      fetchFn: async () => {
        unauthorizedAttempts += 1;
        return {
          ok: false,
          status: 401,
          async text() {
            return 'bad key';
          },
        };
      },
    });
    await expect(unauthorized.complete([])).rejects.toThrow(/HTTP 401: bad key/);
    expect(unauthorizedAttempts).toBe(1);

    let networkAttempts = 0;
    const network = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      retries: 1,
      retryDelayMs: 0,
      fetchFn: async () => {
        networkAttempts += 1;
        if (networkAttempts === 1) throw new Error('socket hang up');
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({ choices: [{ message: { content: 'ok' } }] });
          },
        };
      },
    });
    expect(await network.complete([])).toBe('ok');
    expect(networkAttempts).toBe(2);

    let exhaustedAttempts = 0;
    const exhausted = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      retries: 1,
      retryDelayMs: 0,
      fetchFn: async () => {
        exhaustedAttempts += 1;
        throw new Error('down');
      },
    });
    await expect(exhausted.complete([])).rejects.toThrow(/LLM request failed: down/);
    expect(exhaustedAttempts).toBe(2);

    let timeoutStatusAttempts = 0;
    const timeoutStatus = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      retries: 1,
      retryDelayMs: 0,
      fetchFn: async () => {
        timeoutStatusAttempts += 1;
        if (timeoutStatusAttempts === 1) {
          return {
            ok: false,
            status: 408,
            async text() {
              return 'request timeout';
            },
          };
        }
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({ choices: [{ message: { content: 'after-408' } }] });
          },
        };
      },
    });
    expect(await timeoutStatus.complete([])).toBe('after-408');
    expect(timeoutStatusAttempts).toBe(2);
  });

  it('validates retry options', () => {
    expect(() =>
      createOpenAiCompatibleAdvisorClient({
        baseUrl: 'https://x.example/v1',
        model: 'm',
        retries: -1,
      }),
    ).toThrow(/retries must be a non-negative integer/);
    expect(() =>
      createOpenAiCompatibleAdvisorClient({
        baseUrl: 'https://x.example/v1',
        model: 'm',
        retries: 1.5,
      }),
    ).toThrow(/retries must be a non-negative integer/);
    expect(() =>
      createOpenAiCompatibleAdvisorClient({
        baseUrl: 'https://x.example/v1',
        model: 'm',
        retryDelayMs: -5,
      }),
    ).toThrow(/retryDelayMs must be a non-negative number/);
    expect(() =>
      createOpenAiCompatibleAdvisorClient({
        baseUrl: 'https://x.example/v1',
        model: 'm',
        retryDelayMs: Number.NaN,
      }),
    ).toThrow(/retryDelayMs must be a non-negative number/);
  });

  it('rejects invalid JSON responses and missing content', async () => {
    const make = (text: string) =>
      createOpenAiCompatibleAdvisorClient({
        baseUrl: 'https://x.example/v1',
        model: 'm',
        fetchFn: async () => ({
          ok: true,
          status: 200,
          async text() {
            return text;
          },
        }),
      });
    await expect(make('not json').complete([])).rejects.toThrow(/not valid JSON/);
    await expect(make('null').complete([])).rejects.toThrow(/did not contain/);
    await expect(make('{}').complete([])).rejects.toThrow(/did not contain/);
    await expect(make('{"choices":[]}').complete([])).rejects.toThrow(/did not contain/);
    await expect(make('{"choices":[{"message":{"content":42}}]}').complete([])).rejects.toThrow(
      /did not contain/,
    );
    const arrayContent = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      fetchFn: async () => ({
        ok: true,
        status: 200,
        async text() {
          return JSON.stringify({
            choices: [
              {
                message: {
                  content: [{ type: 'text', text: 'part-a' }, 42, { text: 'part-b' }],
                },
              },
            ],
          });
        },
      }),
    });
    expect(await arrayContent.complete([])).toBe('part-apart-b');
    const emptyArrayContent = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      fetchFn: async () => ({
        ok: true,
        status: 200,
        async text() {
          return JSON.stringify({ choices: [{ message: { content: [{ type: 'image' }] } }] });
        },
      }),
    });
    await expect(emptyArrayContent.complete([])).rejects.toThrow(/did not contain/);
  });

  it('reports truncated completions and does not retry protocol failures', async () => {
    let truncatedAttempts = 0;
    const truncated = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      retries: 2,
      retryDelayMs: 0,
      fetchFn: async () => {
        truncatedAttempts += 1;
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({
              choices: [
                { finish_reason: 'length', message: { content: '{"decisions":[{"groupId":"a"' } },
              ],
            });
          },
        };
      },
    });
    await expect(truncated.complete([])).rejects.toThrow(/truncated \(finish_reason=length\)/);
    expect(truncatedAttempts).toBe(1);

    let nullContentAttempts = 0;
    const nullContent = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      retries: 1,
      retryDelayMs: 0,
      fetchFn: async () => {
        nullContentAttempts += 1;
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({
              choices: [{ finish_reason: 'length', message: { content: null } }],
            });
          },
        };
      },
    });
    await expect(nullContent.complete([])).rejects.toThrow(/truncated \(finish_reason=length\)/);
    expect(nullContentAttempts).toBe(1);

    let invalidJsonAttempts = 0;
    const invalidJson = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      retries: 2,
      retryDelayMs: 0,
      fetchFn: async () => {
        invalidJsonAttempts += 1;
        return {
          ok: true,
          status: 200,
          async text() {
            return 'not json';
          },
        };
      },
    });
    await expect(invalidJson.complete([])).rejects.toThrow(/not valid JSON/);
    expect(invalidJsonAttempts).toBe(1);

    let missingContentAttempts = 0;
    const missingContent = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      retries: 1,
      retryDelayMs: 0,
      fetchFn: async () => {
        missingContentAttempts += 1;
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({ choices: [{ finish_reason: 'stop', message: {} }] });
          },
        };
      },
    });
    await expect(missingContent.complete([])).rejects.toThrow(/did not contain/);
    expect(missingContentAttempts).toBe(1);

    const stop = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      fetchFn: async () => ({
        ok: true,
        status: 200,
        async text() {
          return JSON.stringify({
            choices: [{ finish_reason: 'stop', message: { content: 'complete' } }],
          });
        },
      }),
    });
    expect(await stop.complete([])).toBe('complete');
  });

  it('wraps transport failures and converts aborts into a timeout error', async () => {
    const failure = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      fetchFn: async () => {
        throw new Error('connection reset');
      },
    });
    await expect(failure.complete([])).rejects.toThrow(/LLM request failed: connection reset/);
    const nonError = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      fetchFn: async () => {
        throw 'raw';
      },
    });
    await expect(nonError.complete([])).rejects.toThrow(/LLM request failed: raw/);

    const aborting = createOpenAiCompatibleAdvisorClient({
      baseUrl: 'https://x.example/v1',
      model: 'm',
      timeoutMs: 5,
      fetchFn: (_url, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            const error = new Error('aborted');
            error.name = 'AbortError';
            reject(error);
          });
        }),
    });
    await expect(aborting.complete([])).rejects.toThrow(/timed out after 5 ms/);
  });

  it('strips long runs of trailing slashes from baseUrl in linear time', async () => {
    let capturedUrl = '';
    const client = createOpenAiCompatibleAdvisorClient({
      baseUrl: `https://x.example/v1${'/'.repeat(100_000)}`,
      model: 'm',
      fetchFn: async (url) => {
        capturedUrl = url;
        return {
          ok: true,
          status: 200,
          async text() {
            return JSON.stringify({ choices: [{ message: { content: 'ok' } }] });
          },
        };
      },
    });
    expect(await client.complete([])).toBe('ok');
    expect(capturedUrl).toBe('https://x.example/v1/chat/completions');
  });
});

describe('buildAdvisorPrompt', () => {
  it('builds deterministic messages with rounded aggregate-only evidence', () => {
    const input = evidenceFixture({
      metric: 'mase',
      overall: {
        m1: { ...metricSummary(0.123456789), wql: Number.NaN },
      },
    });
    const messages = buildAdvisorPrompt(input);
    expect(messages).toHaveLength(2);
    expect(messages[0]!.role).toBe('system');
    expect(messages[0]!.content).toContain('time-series forecasting model router');
    expect(messages[0]!.content).toContain('Groups you omit inherit defaultModel');
    expect(messages[0]!.content).toContain('compact JSON object');
    const payload = JSON.parse(messages[1]!.content);
    expect(payload.metric).toBe('mase');
    expect(payload.models).toEqual(['m1', 'm2']);
    expect(payload.overall.m1.mae).toBe(0.123457);
    expect(payload.overall.m1.wql).toBeNull();
    expect(payload.groups[0].seriesCount).toBe(1);
    expect(payload.groups[0].profile.frequency).toBe('D');
    expect(payload.groups[0].profile).not.toHaveProperty('history');
    expect(payload.groups[0].profile).not.toHaveProperty('future');
    expect(JSON.stringify(payload)).not.toContain('"future"');
  });

  it('supports an explicit metric override and serializes nested structures', () => {
    const input = evidenceFixture();
    const messages = buildAdvisorPrompt(input, 'mae');
    expect(JSON.parse(messages[1]!.content).metric).toBe('mae');
  });
});

describe('parseAdvisorPlan', () => {
  const context = {
    modelNames: ['m1', 'm2'],
    groupIds: ['g1', 'g2'],
    metric: 'wql' as const,
    defaultModel: 'm1',
  };

  it('rejects malformed top-level payloads', () => {
    expect(() => parseAdvisorPlan('not json', context)).toThrow(LlmAdvisorError);
    expect(() => parseAdvisorPlan('null', context)).toThrow(/JSON object/);
    expect(() => parseAdvisorPlan('[]', context)).toThrow(/JSON object/);
    expect(() => parseAdvisorPlan('{"decisions":{}}', context)).toThrow(/must be an array/);
    expect(() => parseAdvisorPlan('{"decisions":[null]}', context)).toThrow(/must be an object/);
    expect(() => parseAdvisorPlan('{"decisions":[[]]}', context)).toThrow(/must be an object/);
  });

  it('accepts fenced JSON and prose-wrapped JSON objects', () => {
    const payload = {
      decisions: [{ groupId: 'g1', mode: 'select', model: 'm2', rationale: 'wins' }],
      defaultModel: 'm1',
      rationale: 'ok',
    };
    const fenced = parseAdvisorPlan(
      `Here is the plan:\n\`\`\`json\n${JSON.stringify(payload)}\n\`\`\`\nThanks.`,
      context,
      'llm-x',
    );
    expect(fenced.decisions).toHaveLength(1);
    expect(fenced.decisions[0]!.model).toBe('m2');
    expect(fenced.model).toBe('llm-x');

    const prose = parseAdvisorPlan(`Plan: ${JSON.stringify(payload)} end`, context);
    expect(prose.decisions[0]!.groupId).toBe('g1');

    const bareFence = parseAdvisorPlan(`\`\`\`\n${JSON.stringify(payload)}\n\`\`\``, context);
    expect(bareFence.decisions).toHaveLength(1);

    expect(() => parseAdvisorPlan('```json\nnot json\n```', context)).toThrow(/not valid JSON/);
    expect(() => parseAdvisorPlan('   ', context)).toThrow(/not valid JSON\.$/);
    expect(() => parseAdvisorPlan(`x ${'y'.repeat(300)}`, context)).toThrow(/not valid JSON: x y/);

    const inlineFence = parseAdvisorPlan(`\`\`\`${JSON.stringify(payload)}\`\`\``, context);
    expect(inlineFence.decisions).toHaveLength(1);
    const unclosedFence = parseAdvisorPlan(`\`\`\`json ${JSON.stringify(payload)}`, context);
    expect(unclosedFence.decisions).toHaveLength(1);
  });

  it('rejects unknown groups, duplicates and non-string group ids', () => {
    expect(() =>
      parseAdvisorPlan('{"decisions":[{"groupId":"nope","mode":"default"}]}', context),
    ).toThrow(/unknown group/);
    expect(() =>
      parseAdvisorPlan('{"decisions":[{"groupId":1,"mode":"default"}]}', context),
    ).toThrow(/groupId must be/);
    expect(() =>
      parseAdvisorPlan(
        '{"decisions":[{"groupId":"g1","mode":"default"},{"groupId":"g1","mode":"default"}]}',
        context,
      ),
    ).toThrow(/Duplicate advisor decision/);
    expect(() =>
      parseAdvisorPlan(
        '{"decisions":[{"groupId":null,"mode":"default"},{"mode":"default"}]}',
        context,
      ),
    ).toThrow(/Duplicate advisor decision for group null/);
  });

  it('validates modes, models, weights and confidence', () => {
    expect(() => parseAdvisorPlan('{"decisions":[{"mode":"other"}]}', context)).toThrow(
      /mode must be/,
    );
    expect(() =>
      parseAdvisorPlan('{"decisions":[{"mode":"select","model":"nope"}]}', context),
    ).toThrow(/known model/);
    expect(() => parseAdvisorPlan('{"decisions":[{"mode":"select"}]}', context)).toThrow(
      /known model/,
    );
    expect(() =>
      parseAdvisorPlan('{"decisions":[{"mode":"ensemble","weights":[]}]}', context),
    ).toThrow(/weights must be an object/);
    expect(() => parseAdvisorPlan('{"decisions":[{"mode":"ensemble"}]}', context)).toThrow(
      /weights must be an object/,
    );
    expect(() =>
      parseAdvisorPlan('{"decisions":[{"mode":"ensemble","weights":{"x":1}}]}', context),
    ).toThrow(/unknown model/);
    expect(() =>
      parseAdvisorPlan('{"decisions":[{"mode":"ensemble","weights":{"m1":-1}}]}', context),
    ).toThrow(/finite number >= 0/);
    expect(() =>
      parseAdvisorPlan('{"decisions":[{"mode":"ensemble","weights":{"m1":"1"}}]}', context),
    ).toThrow(/finite number >= 0/);
    expect(() =>
      parseAdvisorPlan('{"decisions":[{"mode":"ensemble","weights":{"m1":0}}]}', context),
    ).toThrow(/positive value/);
    expect(() =>
      parseAdvisorPlan('{"decisions":[{"mode":"default","confidence":"high"}]}', context),
    ).toThrow(/confidence must be a finite number/);
    expect(() =>
      parseAdvisorPlan('{"decisions":[{"mode":"default","confidence":null}]}', context),
    ).toThrow(/confidence must be a finite number/);
  });

  it('normalizes valid decisions with weights, confidence and rationale', () => {
    const plan = parseAdvisorPlan(
      JSON.stringify({
        defaultModel: 'm2',
        rationale: 'overall best',
        decisions: [
          {
            groupId: 'g1',
            mode: 'select',
            model: 'm2',
            confidence: 2,
            rationale: 'long'.repeat(200),
          },
          { groupId: null, mode: 'ensemble', weights: { m1: 1, m2: 3 } },
          { groupId: 'g2', mode: 'default', confidence: -1 },
        ],
      }),
      { ...context, maxRationaleLength: 100 },
      'llm-model',
    );
    expect(plan.source).toBe('llm');
    expect(plan.metric).toBe('wql');
    expect(plan.defaultModel).toBe('m2');
    expect(plan.model).toBe('llm-model');
    expect(plan.rationale).toBe('overall best');
    expect(plan.decisions).toHaveLength(3);
    expect(plan.decisions[0]).toMatchObject({
      groupId: 'g1',
      mode: 'select',
      model: 'm2',
      confidence: 1,
    });
    expect(plan.decisions[0]!.rationale).toHaveLength(100);
    expect(plan.decisions[1]).toMatchObject({
      groupId: null,
      mode: 'ensemble',
      weights: { m1: 0.25, m2: 0.75 },
      confidence: 0.5,
    });
    expect(plan.decisions[1]!.model).toBeUndefined();
    expect(plan.decisions[2]).toMatchObject({
      groupId: 'g2',
      mode: 'default',
      confidence: 0,
      rationale: '',
    });
    expect(plan.decisions[2]!.model).toBeUndefined();
  });

  it('accepts omitted decisions and default rationale rules', () => {
    const plan = parseAdvisorPlan('{}', context);
    expect(plan.source).toBe('llm');
    expect(plan.defaultModel).toBe('m1');
    expect(plan.decisions).toEqual([]);
    expect(plan.rationale).toBe('');
    expect(plan.model).toBeUndefined();
    const noRationale = parseAdvisorPlan(
      '{"decisions":[{"groupId":"g1","mode":"select","model":"m1","rationale":null}]}',
      context,
    );
    expect(noRationale.decisions[0]!.rationale).toBe('');
  });

  it('rejects invalid defaultModel values', () => {
    expect(() => parseAdvisorPlan('{"defaultModel":"nope"}', context)).toThrow(
      /defaultModel must be one of/,
    );
    expect(() => parseAdvisorPlan('{"defaultModel":3}', context)).toThrow(
      /defaultModel must be one of/,
    );
  });
});

const CUSTOM_PLAN: AdvisorPlan = {
  source: 'custom',
  metric: 'wql',
  defaultModel: 'm1',
  decisions: [{ groupId: 'g1', mode: 'select', model: 'm1', confidence: 0.6, rationale: 'custom' }],
  rationale: 'host router',
  model: 'local-router',
};

describe('createForecastAdvisor', () => {
  it('validates the recommend function', () => {
    expect(() => createForecastAdvisor(null as unknown as ForecastAdvisor['recommend'])).toThrow(
      ConfigValidationError,
    );
    expect(() =>
      createForecastAdvisor('pick m1' as unknown as ForecastAdvisor['recommend']),
    ).toThrow(ConfigValidationError);
  });

  it('adapts a custom recommend function and omits undefined metrics', async () => {
    const input = evidenceFixture();
    const calls: Array<{ input: AdvisorInput; metricOverride?: string }> = [];
    const advisor = createForecastAdvisor(async (received, metricOverride) => {
      calls.push({ input: received, metricOverride });
      return CUSTOM_PLAN;
    }, {});
    expect('metric' in advisor).toBe(false);
    expect(advisor.metric).toBeUndefined();
    await expect(advisor.recommend(input, 'mase')).resolves.toEqual(CUSTOM_PLAN);
    expect(calls).toHaveLength(1);
    expect(calls[0]!.input).toBe(input);
    expect(calls[0]!.metricOverride).toBe('mase');

    const configured = createForecastAdvisor(async () => CUSTOM_PLAN, { metric: 'mae' });
    expect(configured.metric).toBe('mae');
  });
});

describe('LlmForecastAdvisor', () => {
  it('validates the client in the constructor and exposes its metric', () => {
    expect(() => new LlmForecastAdvisor(null as unknown as AdvisorLlmClient)).toThrow(
      ConfigValidationError,
    );
    expect(() => new LlmForecastAdvisor({} as unknown as AdvisorLlmClient)).toThrow(
      ConfigValidationError,
    );
    const client: AdvisorLlmClient = {
      async complete() {
        return '{}';
      },
    };
    expect(new LlmForecastAdvisor(client).metric).toBe('wql');
    expect(new LlmForecastAdvisor(client, { metric: 'mae' }).metric).toBe('mae');
  });

  it('returns a validated LLM plan and forwards timeout options', async () => {
    const calls: Array<{ messages: readonly unknown[]; options?: { timeoutMs?: number } }> = [];
    const client: AdvisorLlmClient = {
      model: 'fake-llm',
      async complete(messages, options) {
        calls.push({ messages, options });
        return JSON.stringify({
          defaultModel: 'm2',
          decisions: [{ groupId: 'g1', mode: 'select', model: 'm2', confidence: 0.75 }],
        });
      },
    };
    const advisor = new LlmForecastAdvisor(client, {
      metric: 'mae',
      timeoutMs: 1500,
      maxRationaleLength: 20,
    });
    const input = evidenceFixture();
    const plan = await advisor.recommend(input);
    expect(plan.source).toBe('llm');
    expect(plan.model).toBe('fake-llm');
    expect(plan.metric).toBe('mae');
    expect(plan.defaultModel).toBe('m2');
    expect(plan.decisions[0]).toMatchObject({ model: 'm2', confidence: 0.75 });
    expect(calls[0]!.options).toEqual({ timeoutMs: 1500 });
  });

  it('falls back to the first model when no overall metrics are finite', async () => {
    const client: AdvisorLlmClient = {
      async complete() {
        return '{}';
      },
    };
    const plan = await new LlmForecastAdvisor(client).recommend(evidenceFixture({ overall: {} }));
    expect(plan.source).toBe('llm');
    expect(plan.defaultModel).toBe('m1');
  });

  it('uses the input metric when no metric is configured and omits timeout options', async () => {
    let received: { timeoutMs?: number } | undefined = { timeoutMs: 1 };
    const client: AdvisorLlmClient = {
      async complete(messages, options) {
        received = options;
        const user = messages.find((m) => m.role === 'user');
        const parsed = JSON.parse(user!.content);
        expect(parsed.metric).toBe('mase');
        return '{"decisions":[]}';
      },
    };
    const advisor = new LlmForecastAdvisor(client);
    const plan = await advisor.recommend(evidenceFixture({ metric: 'mase' }));
    expect(plan.metric).toBe('mase');
    expect(plan.defaultModel).toBe('m1');
    expect(received).toBeUndefined();
  });

  it('falls back to the heuristic when the client fails or returns invalid JSON', async () => {
    const failing: AdvisorLlmClient = {
      async complete() {
        throw new Error('service down');
      },
    };
    const fallbackPlan = await new LlmForecastAdvisor(failing).recommend(evidenceFixture());
    expect(fallbackPlan.source).toBe('heuristic');
    expect(fallbackPlan.rationale).toContain('LLM unavailable: service down');
    expect(fallbackPlan.defaultModel).toBe('m1');

    const invalid: AdvisorLlmClient = {
      async complete() {
        return 'not json';
      },
    };
    const invalidPlan = await new LlmForecastAdvisor(invalid).recommend(evidenceFixture());
    expect(invalidPlan.source).toBe('heuristic');
    expect(invalidPlan.rationale).toContain('LLM unavailable: Advisor response is not valid JSON');
  });

  it('throws when fallback is disabled', async () => {
    const failing: AdvisorLlmClient = {
      async complete() {
        throw new Error('service down');
      },
    };
    await expect(
      new LlmForecastAdvisor(failing, { allowFallback: false }).recommend(evidenceFixture()),
    ).rejects.toThrow(/LLM advisor failed: service down/);

    const invalid: AdvisorLlmClient = {
      async complete() {
        return '{"decisions":{}}';
      },
    };
    await expect(
      new LlmForecastAdvisor(invalid, { allowFallback: false }).recommend(evidenceFixture()),
    ).rejects.toBeInstanceOf(LlmAdvisorError);
  });

  it('supports custom prompt and plan parser hooks', async () => {
    const prompts: Array<readonly AdvisorChatMessage[]> = [];
    const client: AdvisorLlmClient = {
      model: 'hooked-llm',
      async complete(messages) {
        prompts.push(messages);
        return 'RAW-RESPONSE';
      },
    };
    const parserCalls: Array<{ content: string; context: AdvisorParseContext; model?: string }> =
      [];
    const advisor = new LlmForecastAdvisor(client, {
      metric: 'mase',
      buildPrompt: (input, metric) => [
        { role: 'system', content: `custom-system:${metric}` },
        { role: 'user', content: input.modelNames.join('|') },
      ],
      parsePlan: (content, context, model) => {
        parserCalls.push({ content, context, model });
        return { ...CUSTOM_PLAN, metric: context.metric };
      },
    });
    const plan = await advisor.recommend(evidenceFixture());
    expect(prompts).toEqual([
      [
        { role: 'system', content: 'custom-system:mase' },
        { role: 'user', content: 'm1|m2' },
      ],
    ]);
    expect(parserCalls).toHaveLength(1);
    expect(parserCalls[0]!.content).toBe('RAW-RESPONSE');
    expect(parserCalls[0]!.model).toBe('hooked-llm');
    expect(parserCalls[0]!.context).toMatchObject({
      modelNames: ['m1', 'm2'],
      groupIds: ['g1'],
      metric: 'mase',
      defaultModel: 'm1',
    });
    expect(plan).toMatchObject({ source: 'custom', metric: 'mase' });

    const throwingParser = new LlmForecastAdvisor(client, {
      buildPrompt: () => [],
      parsePlan: () => {
        throw new Error('bad custom format');
      },
    });
    const fallback = await throwingParser.recommend(evidenceFixture());
    expect(fallback.source).toBe('heuristic');
    expect(fallback.rationale).toContain('LLM unavailable: bad custom format');
  });
});

describe('createRollingOriginSeries', () => {
  it('cuts sequential non-overlapping folds from the tail of each history', () => {
    const windows = createRollingOriginSeries(
      [seriesFixture({ id: 'a', group: 'g1' }), seriesFixture({ id: 'b', group: undefined })],
      { folds: 2, horizon: 3 },
    );
    expect(windows).toHaveLength(4);
    expect(windows[0]).toMatchObject({
      id: 'a#backtest0',
      group: 'g1',
      frequency: 'D',
      horizon: 3,
      history: HISTORY.slice(0, 9),
      future: HISTORY.slice(9, 12),
    });
    expect(windows[1]).toMatchObject({
      id: 'a#backtest1',
      history: HISTORY.slice(0, 6),
      future: HISTORY.slice(6, 9),
    });
    expect(windows[2]).toMatchObject({ id: 'b#backtest0', horizon: 3 });
    expect('group' in windows[2]!).toBe(false);
  });

  it("defaults the validation horizon to each series' own horizon", () => {
    const windows = createRollingOriginSeries([seriesFixture({ id: 'a' })], {});
    expect(windows).toHaveLength(1);
    expect(windows[0]).toMatchObject({
      id: 'a#backtest0',
      horizon: FUTURE.length,
      history: HISTORY.slice(0, HISTORY.length - FUTURE.length),
      future: HISTORY.slice(HISTORY.length - FUTURE.length),
    });
  });

  it('skips folds that leave no historical prefix', () => {
    const short = seriesFixture({ id: 's', history: [1, 2, 3, 4], horizon: 4 });
    expect(createRollingOriginSeries([short])).toEqual([]);
    const partial = seriesFixture({ id: 'p', history: [1, 2, 3, 4, 5, 6], horizon: 4 });
    const windows = createRollingOriginSeries([partial], { folds: 3 });
    expect(windows).toHaveLength(1);
    expect(windows[0]!.history).toEqual([1, 2]);
    expect(windows[0]!.future).toEqual([3, 4, 5, 6]);
  });

  it('validates inputs and options', () => {
    expect(() => createRollingOriginSeries(null as never)).toThrow(ConfigValidationError);
    expect(() => createRollingOriginSeries([seriesFixture()], { folds: 0 })).toThrow(
      ConfigValidationError,
    );
    expect(() => createRollingOriginSeries([seriesFixture()], { folds: 1.5 })).toThrow(
      ConfigValidationError,
    );
    expect(() => createRollingOriginSeries([seriesFixture()], { horizon: 0 })).toThrow(
      ConfigValidationError,
    );
    expect(() => createRollingOriginSeries([seriesFixture()], { horizon: 2.5 })).toThrow(
      ConfigValidationError,
    );
    expect(() => createRollingOriginSeries([null as never])).toThrow(ConfigValidationError);
  });
});

describe('LlmForecastAdvisor heuristic options', () => {
  it('uses the configured heuristic policy when falling back', async () => {
    const advisor = new LlmForecastAdvisor(
      {
        async complete() {
          throw new Error('offline');
        },
      },
      { heuristic: { policy: 'blend', temperature: 0.2, topK: 2 } },
    );
    const plan = await advisor.recommend(
      evidenceFixture({
        modelNames: ['m1', 'm2'],
        groups: [
          {
            ...evidenceFixture().groups[0]!,
            metrics: { m1: metricSummary(0.2), m2: metricSummary(0.3) },
          },
        ],
      }),
      'wql',
    );
    expect(plan.source).toBe('heuristic');
    expect(plan.decisions[0]!.mode).toBe('ensemble');
    expect(plan.decisions[0]!.weights!.m1).toBeGreaterThan(plan.decisions[0]!.weights!.m2!);
    expect(plan.rationale).toContain('LLM unavailable');
  });
});

describe('orchestrateForecasts', () => {
  function pipelineModels(calls: string[] = []): OrchestrationModel[] {
    return [
      modelFixture('m1', async (s) => forecastOf(s.horizon, 14), calls),
      modelFixture(
        'm2',
        async (s) => {
          const values = s.future ?? [];
          const point = Array.from({ length: s.horizon }, (_, i) => values[i] ?? 13);
          return {
            point,
            quantiles: Array.from({ length: 9 }, (_, q) => point.map((v) => v + (q - 4) * 0.1)),
          };
        },
        calls,
      ),
    ];
  }

  it('runs the deterministic heuristic pipeline by default', async () => {
    const series = [
      seriesFixture({ id: 'a', group: 'g1' }),
      seriesFixture({ id: 'b', group: 'g2' }),
    ];
    const outcome = await orchestrateForecasts({
      models: pipelineModels(),
      series,
      concurrency: 2,
    });
    expect(outcome.run.modelNames).toEqual(['m1', 'm2']);
    expect(outcome.input.metric).toBe('wql');
    expect(outcome.plan.source).toBe('heuristic');
    expect(outcome.application.errors).toEqual([]);
    // m2 is closer to the future values for both groups.
    expect(outcome.application.choices.every((c) => c.model === 'm2')).toBe(true);
    expect(outcome.recommendedMetrics).not.toBeNull();
    expect(outcome.recommendedMetrics!.windows).toBe(2);
    expect(outcome.recommendedNormalizedMase).toBe(0);
  });

  it('uses rolling-origin backtest windows as evidence when requested', async () => {
    // History alternates 10/20; horizon 2; last value is 20 -> m2 (last value)
    // is accurate on the backtest windows, m1 (constant 0) is not.
    const history = [10, 20, 10, 20, 10, 20, 10, 20, 10, 20];
    const series = [seriesFixture({ id: 'a', history, horizon: 2, future: [10, 20] })];
    const models: OrchestrationModel[] = [
      modelFixture('m1', async (s) => forecastOf(s.horizon, 0)),
      modelFixture('m2', async (s) => {
        const last = s.history[s.history.length - 1] ?? 0;
        return forecastOf(s.horizon, last);
      }),
    ];
    const cache = new Map<string, GiftEvalForecast>();
    const outcome = await orchestrateForecasts({
      models,
      series,
      metric: 'mase',
      concurrency: 2,
      cache,
      backtest: { folds: 2 },
    });
    expect(cache.size).toBe(6);
    expect(outcome.backtest).toBeDefined();
    expect(outcome.backtest!.windows).toBe(2);
    expect(outcome.backtest!.seriesCount).toBe(1);
    expect(outcome.backtest!.run.seriesIds).toEqual(['a#backtest0', 'a#backtest1']);
    expect(outcome.backtest!.input.groups.some((group) => group.id === 'g1')).toBe(true);
    // The plan is derived from backtest evidence and applied to the full run.
    expect(outcome.plan.metric).toBe('mase');
    expect(outcome.plan.decisions[0]!.model).toBe('m2');
    expect(outcome.application.choices[0]!.model).toBe('m2');
    expect(outcome.run.seriesIds).toEqual(['a']);
    expect(outcome.recommendedMetrics).not.toBeNull();
  });

  it('forwards backtest evidence to an injected advisor', async () => {
    const series = [seriesFixture({ id: 'a', history: HISTORY, horizon: 2, future: [13, 14] })];
    const recommend = vi.fn<ForecastAdvisor['recommend']>(async (input) => ({
      source: 'custom',
      metric: input.metric,
      defaultModel: 'm1',
      decisions: [],
      rationale: `groups=${input.groups.length}`,
    }));
    const outcome = await orchestrateForecasts({
      models: pipelineModels(),
      series,
      backtest: { folds: 1 },
      advisor: { recommend },
    });
    expect(recommend).toHaveBeenCalledTimes(1);
    expect(outcome.plan.source).toBe('custom');
    expect(outcome.plan.rationale).toBe('groups=1');
    expect(outcome.backtest!.windows).toBe(1);
    expect(outcome.application.errors).toEqual([]);
  });

  it('rejects a backtest that produces no windows before running models', async () => {
    const calls: string[] = [];
    await expect(
      orchestrateForecasts({
        models: pipelineModels(calls),
        series: [seriesFixture({ id: 'tiny', history: [1, 2], horizon: 2 })],
        backtest: {},
      }),
    ).rejects.toBeInstanceOf(ConfigValidationError);
    expect(calls).toEqual([]);
  });

  it('applies the heuristic blend policy when requested', async () => {
    const series = [
      seriesFixture({ id: 'a', group: 'g1' }),
      seriesFixture({ id: 'b', group: 'g1' }),
    ];
    const outcome = await orchestrateForecasts({
      models: pipelineModels(),
      series,
      heuristic: { policy: 'blend', temperature: 0.5, topK: 2 },
    });
    expect(outcome.plan.source).toBe('heuristic');
    expect(outcome.plan.rationale).toContain('heuristic blend');
    expect(outcome.plan.decisions[0]!.mode).toBe('ensemble');
    const weights = outcome.plan.decisions[0]!.weights!;
    expect(weights.m2).toBeGreaterThan(weights.m1!);
    expect(outcome.application.errors).toEqual([]);
    expect(outcome.application.choices.every((choice) => choice.mode === 'ensemble')).toBe(true);
    expect(outcome.application.choices[0]!.weights).toEqual(weights);
  });

  it('uses the advisor metric when no pipeline metric is given', async () => {
    const advisor = new LlmForecastAdvisor(
      {
        async complete(messages) {
          const user = messages.find((m) => m.role === 'user');
          const payload = JSON.parse(user!.content);
          expect(payload.metric).toBe('mae');
          return '{"decisions":[]}';
        },
      },
      { metric: 'mae' },
    );
    const outcome = await orchestrateForecasts({
      models: pipelineModels(),
      series: [seriesFixture()],
      advisor,
    });
    expect(outcome.input.metric).toBe('mae');
    expect(outcome.plan.metric).toBe('mae');
    expect(outcome.plan.source).toBe('llm');
  });

  it('lets an explicit pipeline metric override the advisor metric', async () => {
    const result = await orchestrateForecasts({
      models: pipelineModels(),
      series: [seriesFixture()],
      metric: 'mase',
      advisor: new LlmForecastAdvisor(
        {
          async complete() {
            return '{"decisions":[]}';
          },
        },
        { metric: 'mae' },
      ),
    });
    expect(result.input.metric).toBe('mase');
    expect(result.plan.metric).toBe('mase');
  });

  it('continues when the advisor falls back after a failure', async () => {
    const advisor = new LlmForecastAdvisor({
      async complete() {
        throw new Error('offline');
      },
    });
    const outcome = await orchestrateForecasts({
      models: pipelineModels(),
      series: [seriesFixture()],
      advisor,
    });
    expect(outcome.plan.source).toBe('heuristic');
    expect(outcome.plan.rationale).toContain('LLM unavailable');
    expect(outcome.application.errors).toEqual([]);
  });

  it('handles forecasts without future data and empty model output', async () => {
    const outcome = await orchestrateForecasts({
      models: pipelineModels(),
      series: [seriesFixture({ future: undefined })],
    });
    expect(outcome.recommendedMetrics).toBeNull();
    expect(outcome.recommendedNormalizedMase).toBeNull();
    expect(outcome.plan.decisions).toEqual([]);
  });

  it('applies LLM ensemble plans through the full pipeline', async () => {
    const advisor = new LlmForecastAdvisor({
      async complete() {
        return JSON.stringify({
          defaultModel: 'm1',
          decisions: [
            {
              groupId: 'g1',
              mode: 'ensemble',
              weights: { m1: 0.5, m2: 0.5 },
              confidence: 0.9,
              rationale: 'blend both',
            },
          ],
        });
      },
    });
    const outcome = await orchestrateForecasts({
      models: pipelineModels(),
      series: [seriesFixture()],
      advisor,
    });
    expect(outcome.plan.source).toBe('llm');
    expect(outcome.application.choices[0]).toMatchObject({
      mode: 'ensemble',
      weights: { m1: 0.5, m2: 0.5 },
    });
    expect(outcome.application.errors).toEqual([]);
    expect(outcome.recommendedMetrics).not.toBeNull();
  });

  it('accepts a host-supplied ForecastAdvisor implementation', async () => {
    const received: Array<{ inputMetric: string; metricOverride: string | undefined }> = [];
    const advisor: ForecastAdvisor = {
      metric: 'mae',
      async recommend(input, metricOverride) {
        received.push({ inputMetric: input.metric, metricOverride });
        return {
          source: 'custom',
          metric: input.metric,
          defaultModel: 'm2',
          decisions: [
            {
              groupId: 'g1',
              mode: 'select',
              model: 'm1',
              confidence: 0.9,
              rationale: 'host router picked m1',
            },
          ],
          rationale: 'local-router',
          model: 'local-router',
        };
      },
    };
    const outcome = await orchestrateForecasts({
      models: pipelineModels(),
      series: [seriesFixture()],
      advisor,
    });
    expect(outcome.input.metric).toBe('mae');
    expect(outcome.plan).toMatchObject({ source: 'custom', metric: 'mae', model: 'local-router' });
    expect(received).toEqual([{ inputMetric: 'mae', metricOverride: undefined }]);
    expect(outcome.application.choices[0]).toMatchObject({
      groupId: 'g1',
      decisionGroupId: 'g1',
      mode: 'select',
      model: 'm1',
    });
    expect(outcome.application.errors).toEqual([]);
    expect(outcome.recommendedMetrics).not.toBeNull();

    const overrideOutcome = await orchestrateForecasts({
      models: pipelineModels(),
      series: [seriesFixture()],
      metric: 'mase',
      advisor: createForecastAdvisor(async (input) => ({ ...CUSTOM_PLAN, metric: input.metric })),
    });
    expect(overrideOutcome.plan.metric).toBe('mase');
    expect(overrideOutcome.application.choices[0]).toMatchObject({ model: 'm1' });
  });
});
