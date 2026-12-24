import { describe, expect, it, vi } from 'vitest';

import {
  AgenticAdvisor,
  buildAgentEvidence,
  buildAgentWindowLosses,
  createAgentPlanEvaluator,
  createDeterministicAgentPolicy,
  createLlmAgentPolicy,
  DEFAULT_AGENT_TOOLS,
  type AgentCandidate,
  type AgentCandidateStore,
  type AgentEvidence,
  type AgentObservation,
  type AgentPlanEvaluation,
  type AgentPolicy,
  type AgentPolicyContext,
  type AgentStep,
  type AgentTool,
  type AgentToolContext,
} from '../src/agentic.js';
import { AgenticAdvisorError, ConfigValidationError, LlmAdvisorError } from '../src/errors.js';
import {
  heuristicAdvisorPlan,
  orchestrateForecasts,
  scoreOrchestrationForecasts,
  type AdvisorChatMessage,
  type AdvisorLlmClient,
  type AdvisorPlan,
  type AdvisorRecommendContext,
  type ForecastAdvisor,
  type MetricSummary,
  type OrchestrationModel,
  type OrchestrationRunResult,
  type OrchestrationSeries,
} from '../src/orchestration.js';
import type { SeriesProfile } from '../src/forecast-advisor.js';
import type { GiftEvalForecast } from '../src/benchmarks/gift-eval.js';

const HISTORY = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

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
    horizon: 4,
    future: [13, 14, 15, 16],
    ...overrides,
  };
}

function metricSummary(value: number): MetricSummary {
  return { windows: 1, mae: value, rmse: value, mase: value, wql: value, coverage80: value };
}

const PROFILE: SeriesProfile = {
  historyLength: HISTORY.length,
  horizon: 4,
  frequency: 'D',
  missingFraction: 0,
  seasonalityPeriod: 1,
  trendR2: 0.9,
  trendScore: 0.5,
  volatility: 0.1,
  seasonalAutocorrelation: 0.2,
};

function evidenceFixture(overrides: Partial<AgentEvidence> = {}): AgentEvidence {
  return {
    metric: 'wql',
    modelNames: ['m1', 'm2'],
    overall: { m1: metricSummary(0.2), m2: metricSummary(0.4) },
    groups: [
      {
        id: 'g1',
        seriesCount: 2,
        profile: PROFILE,
        metrics: { m1: metricSummary(0.2), m2: metricSummary(0.4) },
      },
      {
        id: 'g2',
        seriesCount: 2,
        profile: PROFILE,
        metrics: { m1: metricSummary(0.5), m2: metricSummary(0.3) },
      },
    ],
    windows: [
      { seriesId: 'g1#0', groupId: 'g1', losses: { m1: 0.2, m2: 0.4 } },
      { seriesId: 'g1#1', groupId: 'g1', losses: { m1: 0.25, m2: 0.45 } },
      { seriesId: 'g2#0', groupId: 'g2', losses: { m1: 0.5, m2: 0.3 } },
      { seriesId: 'g2#1', groupId: 'g2', losses: { m1: 0.55, m2: 0.35 } },
    ],
    ...overrides,
  };
}

class TestStore implements AgentCandidateStore {
  readonly entries = new Map<string, AgentCandidate>();
  register(
    id: string,
    label: string,
    plan: AdvisorPlan,
    evaluation: AgentPlanEvaluation | null,
  ): AgentCandidate {
    const candidate: AgentCandidate = { id, label, plan, evaluation };
    this.entries.set(id, candidate);
    return candidate;
  }
  get(id: string): AgentCandidate | undefined {
    return this.entries.get(id);
  }
  list(): readonly AgentCandidate[] {
    return [...this.entries.values()];
  }
}

function getTool(name: string): AgentTool {
  const tool = DEFAULT_AGENT_TOOLS.find((entry) => entry.name === name);
  if (!tool) throw new Error(`Missing built-in tool ${name}`);
  return tool;
}

function toolContext(overrides: Partial<AgentToolContext> = {}): AgentToolContext {
  return {
    input: evidenceFixture(),
    metric: 'wql',
    candidates: new TestStore(),
    ...overrides,
  };
}

function makeRun(
  series: readonly OrchestrationSeries[],
  forecasts: Record<string, Array<GiftEvalForecast | undefined>>,
): OrchestrationRunResult {
  const modelNames = Object.keys(forecasts);
  return {
    modelNames,
    seriesIds: series.map((item) => item.id),
    forecasts,
    errors: [],
    summaries: modelNames.map((name) => ({
      name,
      forecasts: forecasts[name]!.filter(Boolean).length,
      errors: forecasts[name]!.filter((forecast) => !forecast).length,
      metrics: scoreOrchestrationForecasts(series, forecasts[name]!),
    })),
  };
}

function observation(
  step: number,
  tool: string,
  args: Readonly<Record<string, unknown>>,
  content = '',
  data?: unknown,
  error?: string,
): AgentObservation {
  return {
    step,
    tool,
    arguments: args,
    content,
    ...(data !== undefined ? { data } : {}),
    ...(error !== undefined ? { error } : {}),
  };
}

function policyContext(overrides: Partial<AgentPolicyContext> = {}): AgentPolicyContext {
  return {
    input: evidenceFixture(),
    metric: 'wql',
    tools: DEFAULT_AGENT_TOOLS.map((tool) => ({
      name: tool.name,
      description: tool.description,
    })),
    observations: [],
    candidates: [],
    step: 0,
    maxSteps: 8,
    ...overrides,
  };
}

function candidateFixture(
  id: string,
  label: string,
  value: number | null,
  input: AgentEvidence = evidenceFixture(),
): AgentCandidate {
  const plan = heuristicAdvisorPlan(input, 'wql');
  return {
    id,
    label,
    plan,
    evaluation:
      value === null
        ? null
        : { metric: 'wql', value, metrics: metricSummary(value), normalizedMase: value },
  };
}

describe('buildAgentWindowLosses', () => {
  it('rejects misaligned series and skips unlabeled, missing or invalid forecasts', () => {
    const series = [
      seriesFixture({ id: 's1', future: [13, 13, 13, 13] }),
      seriesFixture({ id: 's2', future: undefined }),
      seriesFixture({ id: 's3', group: undefined, future: [13, 14, 15, 16] }),
      seriesFixture({ id: 's4', future: [13, 13, 13, 13] }),
      seriesFixture({ id: 's5', future: [13, 13, 13, 13] }),
    ];
    const forecasts = {
      m1: [forecastOf(4, 13), forecastOf(4, 13), forecastOf(4, 13), forecastOf(4, 13), undefined],
      m2: [
        forecastOf(4, 15),
        forecastOf(4, 13),
        undefined,
        { point: [1], quantiles: [] } as unknown as GiftEvalForecast,
        undefined,
      ],
    };
    const run: OrchestrationRunResult = {
      modelNames: ['m1', 'm2'],
      seriesIds: series.map((item) => item.id),
      forecasts,
      errors: [],
      summaries: [],
    };
    expect(() => buildAgentWindowLosses(run, [series[0]!], 'wql')).toThrow(ConfigValidationError);
    const windows = buildAgentWindowLosses(run, series, 'wql');
    expect(windows).toHaveLength(3);
    expect(windows[0]!.seriesId).toBe('s1');
    expect(windows[0]!.losses.m1).toBe(0);
    expect(windows[0]!.losses.m2).toBeGreaterThan(0);
    expect(windows[1]!.seriesId).toBe('s3');
    expect(windows[1]!.groupId).toBe('default');
    expect(windows[1]!.losses.m2).toBeUndefined();
    expect(windows[2]!.seriesId).toBe('s4');
    expect(windows[2]!.losses.m2).toBeUndefined();
  });

  it('builds combined evidence with aggregate metrics and windows', () => {
    const series = [seriesFixture({ id: 's1', future: [13, 13, 13, 13] })];
    const run = makeRun(series, {
      m1: [forecastOf(4, 13)],
      m2: [forecastOf(4, 16)],
    });
    const evidence = buildAgentEvidence(run, series, 'mase');
    expect(evidence.metric).toBe('mase');
    expect(evidence.groups).toHaveLength(1);
    expect(evidence.windows).toHaveLength(1);
    expect(evidence.windows![0]!.losses.m1).toBe(0);
    expect(evidence.overall.m1!.mase).toBe(0);
  });
});

describe('createAgentPlanEvaluator', () => {
  it('scores plans on the validation run and reports unavailable metrics', () => {
    const series = [
      seriesFixture({ id: 's1', group: 'g1', future: [13, 14, 15, 16] }),
      seriesFixture({ id: 's2', group: 'g2', future: [14, 14, 14, 14] }),
    ];
    const run = makeRun(series, {
      m1: [forecastOf(4, 13), forecastOf(4, 13)],
      m2: [forecastOf(4, 15), forecastOf(4, 15)],
    });
    const evaluator = createAgentPlanEvaluator(run, series, 'wql');
    const select: AdvisorPlan = {
      source: 'custom',
      metric: 'wql',
      defaultModel: 'm1',
      decisions: [
        { groupId: 'g1', mode: 'select', model: 'm1', confidence: 1, rationale: '' },
        { groupId: 'g2', mode: 'select', model: 'm2', confidence: 1, rationale: '' },
      ],
      rationale: '',
    };
    const scored = evaluator.evaluate(select);
    expect(scored.value).toBe(scored.metrics!.wql);
    expect(scored.normalizedMase).toBeGreaterThanOrEqual(0);
    const missing = evaluator.evaluate({
      source: 'custom',
      metric: 'wql',
      defaultModel: 'unknown',
      decisions: [],
      rationale: '',
    });
    expect(missing.metrics).toBeNull();
    expect(missing.value).toBeNull();
    expect(missing.normalizedMase).toBeNull();
    const maeEvaluator = createAgentPlanEvaluator(run, series, 'mae');
    expect(maeEvaluator.evaluate(select).metric).toBe('mae');
  });
});

describe('built-in agent tools', () => {
  it('model_overview ranks models and handles empty overall metrics', () => {
    const normal = getTool('model_overview').execute({}, toolContext());
    expect(normal.content).toContain('Overall wql: m1=0.200000, m2=0.400000; default=m1.');
    expect((normal.data as { defaultModel: string }).defaultModel).toBe('m1');

    const empty = getTool('model_overview').execute(
      {},
      toolContext({ input: evidenceFixture({ overall: {} }) }),
    );
    expect(empty.content).toBe('No finite overall wql metrics; candidates: m1, m2.');
    expect((empty.data as { defaultModel: string }).defaultModel).toBe('m1');

    const nonFinite = getTool('model_overview').execute(
      {},
      toolContext({
        input: evidenceFixture({
          overall: { m1: metricSummary(Number.NaN), m2: metricSummary(0.4) },
        }),
      }),
    );
    expect(nonFinite.content).toBe('Overall wql: m2=0.400000; default=m2.');

    const tie = getTool('model_overview').execute(
      {},
      toolContext({
        input: evidenceFixture({
          overall: { m2: metricSummary(0.3), m1: metricSummary(0.3) },
        }),
      }),
    );
    expect((tie.data as { ranking: Array<{ model: string }> }).ranking.map((r) => r.model)).toEqual(
      ['m1', 'm2'],
    );

    const noModels = getTool('model_overview').execute(
      {},
      toolContext({ input: evidenceFixture({ overall: {}, modelNames: [], groups: [] }) }),
    );
    expect(noModels.content).toBe('No finite overall wql metrics; candidates: .');
    expect((noModels.data as { defaultModel: string }).defaultModel).toBe('');
  });

  it('list_groups lists groups and handles an empty evidence set', () => {
    const listed = getTool('list_groups').execute({}, toolContext());
    expect(listed.content).toBe('2 groups: g1(2), g2(2).');
    const empty = getTool('list_groups').execute(
      {},
      toolContext({ input: evidenceFixture({ groups: [] }) }),
    );
    expect(empty.content).toBe('No groups available.');
  });

  it('group_metrics returns ranking and confidence and validates the group id', () => {
    const result = getTool('group_metrics').execute({ groupId: 'g2' }, toolContext());
    expect(result.content).toContain('Group g2 (2 series, wql)');
    expect(result.content).toContain('winner=m2');
    const data = result.data as {
      winner: string;
      confidence: number;
      ranked: Array<{ model: string; value: number }>;
    };
    expect(data.winner).toBe('m2');
    expect(data.confidence).toBeCloseTo((0.5 - 0.3) / 0.5);
    expect(data.ranked.map((entry) => entry.model)).toEqual(['m2', 'm1']);

    const noMetrics = getTool('group_metrics').execute(
      { groupId: 'g1' },
      toolContext({
        input: evidenceFixture({
          groups: [
            { id: 'g1', seriesCount: 1, profile: PROFILE, metrics: {} },
            ...evidenceFixture().groups.slice(1),
          ],
        }),
      }),
    );
    expect(noMetrics.content).toBe('Group g1: no finite metrics.');
    const single = getTool('group_metrics').execute(
      { groupId: 'g1' },
      toolContext({
        input: evidenceFixture({
          groups: [
            { id: 'g1', seriesCount: 1, profile: PROFILE, metrics: { m1: metricSummary(0.2) } },
          ],
        }),
      }),
    );
    expect((single.data as { confidence: number }).confidence).toBe(1);
    const zeroRunnerUp = getTool('group_metrics').execute(
      { groupId: 'g1' },
      toolContext({
        input: evidenceFixture({
          groups: [
            {
              id: 'g1',
              seriesCount: 1,
              profile: PROFILE,
              metrics: { m1: metricSummary(0), m2: metricSummary(0) },
            },
          ],
        }),
      }),
    );
    expect((zeroRunnerUp.data as { confidence: number }).confidence).toBe(1);
    expect(() => getTool('group_metrics').execute({ groupId: 'missing' }, toolContext())).toThrow(
      ConfigValidationError,
    );
    expect(() => getTool('group_metrics').execute({}, toolContext())).toThrow(
      ConfigValidationError,
    );
  });

  it('bootstrap_margins validates arguments and reports unavailable evidence', () => {
    const tool = getTool('bootstrap_margins');
    expect(() => tool.execute({ samples: 0 }, toolContext())).toThrow(ConfigValidationError);
    expect(() => tool.execute({ samples: 1.5 }, toolContext())).toThrow(ConfigValidationError);
    expect(() => tool.execute({ confidence: 0 }, toolContext())).toThrow(ConfigValidationError);
    expect(() => tool.execute({ confidence: 1 }, toolContext())).toThrow(ConfigValidationError);
    expect(() => tool.execute({ seed: -1 }, toolContext())).toThrow(ConfigValidationError);
    expect(() => tool.execute({ seed: 1.5 }, toolContext())).toThrow(ConfigValidationError);
    expect(() => tool.execute({ samples: 'x' }, toolContext())).toThrow(ConfigValidationError);
    expect(() => tool.execute({ samples: Number.NaN }, toolContext())).toThrow(
      ConfigValidationError,
    );
    const unavailable = tool.execute(
      {},
      toolContext({ input: evidenceFixture({ windows: undefined }) }),
    );
    expect(unavailable.content).toContain('No per-window validation losses');
    expect((unavailable.data as { available: boolean }).available).toBe(false);
  });

  it('bootstrap_margins screens winners, handles missing pairs and uses deterministic seeds', () => {
    const input = evidenceFixture({
      groups: [
        {
          id: 'g1',
          seriesCount: 2,
          profile: PROFILE,
          metrics: { m1: metricSummary(0.2), m2: metricSummary(0.4) },
        },
        {
          id: 'g2',
          seriesCount: 2,
          profile: PROFILE,
          metrics: { m1: metricSummary(0.5), m2: metricSummary(0.3) },
        },
        {
          id: 'g3',
          seriesCount: 2,
          profile: PROFILE,
          metrics: { m1: metricSummary(0.5), m2: metricSummary(0.1) },
        },
        {
          id: 'g4',
          seriesCount: 1,
          profile: PROFILE,
          metrics: { m1: metricSummary(0.5), m2: metricSummary(0.1) },
        },
        { id: 'g5', seriesCount: 1, profile: PROFILE, metrics: {} },
      ],
      windows: [
        { seriesId: 'g1#0', groupId: 'g1', losses: { m1: 0.2, m2: 0.4 } },
        { seriesId: 'g2#0', groupId: 'g2', losses: { m1: 0.5, m2: 0.3 } },
        { seriesId: 'g2#1', groupId: 'g2', losses: { m1: 0.55, m2: 0.35 } },
        { seriesId: 'g3#0', groupId: 'g3', losses: { m1: 0.5, m2: 0.6 } },
        { seriesId: 'g4#0', groupId: 'g4', losses: { m1: 0.5 } },
      ],
    });
    const result = getTool('bootstrap_margins').execute(
      { samples: 50, confidence: 0.9, seed: 7 },
      toolContext({ input }),
    );
    const data = result.data as {
      available: boolean;
      defaultModel: string;
      significantGroups: string[];
      groups: Array<{
        groupId: string;
        winner: string;
        windows: number;
        significant: boolean;
        probability: number;
      }>;
    };
    expect(data.available).toBe(true);
    expect(data.defaultModel).toBe('m1');
    expect(data.significantGroups).toEqual(['g2']);
    const byId = new Map(data.groups.map((entry) => [entry.groupId, entry]));
    expect(byId.get('g1')!.significant).toBe(true);
    expect(byId.get('g1')!.windows).toBe(1);
    expect(byId.get('g2')!.significant).toBe(true);
    expect(byId.get('g2')!.probability).toBe(1);
    expect(byId.get('g3')!.significant).toBe(false);
    expect(byId.get('g4')!.windows).toBe(0);
    expect(byId.get('g4')!.significant).toBe(false);
    expect(byId.has('g5')).toBe(false);
    expect(result.content).toContain('significant=[g2]');
    expect(result.content).toContain('default=m1');

    // Fallback default when overall metrics are empty.
    const noOverall = getTool('bootstrap_margins').execute(
      {},
      toolContext({ input: evidenceFixture({ overall: {}, windows: input.windows }) }),
    );
    expect((noOverall.data as { defaultModel: string }).defaultModel).toBe('m1');

    const repeat = getTool('bootstrap_margins').execute(
      { samples: 50, confidence: 0.9, seed: 7 },
      toolContext({ input }),
    );
    expect(repeat.data).toEqual(result.data);

    const noModels = getTool('bootstrap_margins').execute(
      { samples: 10 },
      toolContext({
        input: evidenceFixture({
          modelNames: [],
          overall: {},
          groups: [],
          windows: input.windows,
        }),
      }),
    );
    expect((noModels.data as { defaultModel: string }).defaultModel).toBe('');
    expect(noModels.content).toContain('default=');
  });

  it('evaluate_candidate validates arguments', () => {
    const tool = getTool('evaluate_candidate');
    const context = toolContext();
    expect(() => tool.execute({ policy: 'hedge' }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ gate: -0.1 }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ gate: 1.1 }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ temperature: 0 }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ topK: 0 }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ topK: 1.5 }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ onlyGroups: 'g1' }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ onlyGroups: [1] }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ onlyGroups: ['missing'] }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ defaultModel: 'nope' }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ defaultModel: 1 }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ gate: 'x' }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ temperature: 'x' }, context)).toThrow(ConfigValidationError);
    expect(() => tool.execute({ gate: Number.NaN }, context)).toThrow(ConfigValidationError);
  });

  it('evaluate_candidate builds select, gated, blend and filtered plans', () => {
    const store = new TestStore();
    const evaluator = {
      evaluate: vi.fn((plan: AdvisorPlan) => ({
        metric: 'wql' as const,
        value: plan.decisions.length,
        metrics: metricSummary(0.3),
        normalizedMase: 0.7,
      })),
    };
    const context = toolContext({ candidates: store, evaluator });
    const tool = getTool('evaluate_candidate');

    const baseline = tool.execute({ policy: 'select' }, context);
    expect((baseline.data as { candidateId: string }).candidateId).toBe('select');
    expect(baseline.content).toContain('candidateId=select');
    expect(baseline.content).toContain('validation wql=');
    expect(evaluator.evaluate).toHaveBeenCalledTimes(1);

    const gated = tool.execute({ policy: 'select', gate: 0.45 }, context);
    expect((gated.data as { candidateId: string }).candidateId).toBe('select-gate_0.45');
    expect((gated.data as { defaultDecisions: number }).defaultDecisions).toBe(1);

    const blend = tool.execute({ policy: 'blend', temperature: 0.5, topK: 2 }, context);
    expect((blend.data as { candidateId: string }).candidateId).toBe('blend-T_0.5-K_2');
    const blendPlan = store.get('blend-T_0.5-K_2')!.plan;
    expect(blendPlan.decisions.some((decision) => decision.mode === 'ensemble')).toBe(true);

    const filtered = tool.execute({ policy: 'select', onlyGroups: ['g1'] }, context);
    const filteredId = (filtered.data as { candidateId: string }).candidateId;
    const filteredPlan = store.get(filteredId)!.plan;
    expect(filteredPlan.decisions.find((decision) => decision.groupId === 'g2')!.mode).toBe(
      'default',
    );
    expect(filteredPlan.decisions.find((decision) => decision.groupId === 'g1')!.mode).toBe(
      'select',
    );

    const defaultOverride = tool.execute(
      { policy: 'select', defaultModel: 'm2', onlyGroups: [] },
      context,
    );
    const overridePlan = store.get((defaultOverride.data as { candidateId: string }).candidateId)!;
    expect(overridePlan.plan.defaultModel).toBe('m2');
  });

  it('evaluate_candidate prints n/a when an evaluation has no normalized MASE', () => {
    const store = new TestStore();
    const result = getTool('evaluate_candidate').execute(
      { policy: 'select' },
      toolContext({
        candidates: store,
        evaluator: {
          evaluate: () => ({
            metric: 'wql',
            value: 0.3,
            metrics: metricSummary(0.3),
            normalizedMase: null,
          }),
        },
      }),
    );
    expect(result.content).toContain('normMASE=n/a');
  });

  it('evaluate_candidate reports an unavailable evaluator without throwing', () => {
    const store = new TestStore();
    const result = getTool('evaluate_candidate').execute(
      { policy: 'select' },
      toolContext({ candidates: store }),
    );
    expect(result.content).toContain('no validation evaluator available');
    expect((result.data as { available: boolean }).available).toBe(false);
    expect((result.data as { value: number | null }).value).toBeNull();
    expect(store.get('select')!.evaluation).toBeNull();
  });
});

describe('createDeterministicAgentPolicy', () => {
  it('validates policy options', () => {
    expect(() => createDeterministicAgentPolicy({ gate: -1 })).toThrow(ConfigValidationError);
    expect(() => createDeterministicAgentPolicy({ gate: Number.NaN })).toThrow(
      ConfigValidationError,
    );
    expect(() => createDeterministicAgentPolicy({ blendTemperature: 0 })).toThrow(
      ConfigValidationError,
    );
    expect(() => createDeterministicAgentPolicy({ blendTopK: 0 })).toThrow(ConfigValidationError);
    expect(() => createDeterministicAgentPolicy({ blendTopK: 1.5 })).toThrow(ConfigValidationError);
    expect(() => createDeterministicAgentPolicy({ bootstrapSamples: 0 })).toThrow(
      ConfigValidationError,
    );
    expect(() => createDeterministicAgentPolicy({ bootstrapSamples: 1.5 })).toThrow(
      ConfigValidationError,
    );
    expect(() => createDeterministicAgentPolicy({ bootstrapConfidence: 0 })).toThrow(
      ConfigValidationError,
    );
    expect(() => createDeterministicAgentPolicy({ bootstrapConfidence: 1 })).toThrow(
      ConfigValidationError,
    );
    expect(() => createDeterministicAgentPolicy({ bootstrapSeed: -1 })).toThrow(
      ConfigValidationError,
    );
    expect(() => createDeterministicAgentPolicy({ bootstrapSeed: 1.5 })).toThrow(
      ConfigValidationError,
    );
  });

  it('walks overview, bootstrap, candidate ladder and submits the best validation score', () => {
    const policy = createDeterministicAgentPolicy();
    const overview = observation(0, 'model_overview', {}, 'ok', { defaultModel: 'm1' });
    const bootstrap = observation(1, 'bootstrap_margins', {}, 'ok', {
      available: true,
      significantGroups: ['g2'],
    });
    expect(policy(policyContext())).toEqual({ tool: 'model_overview', arguments: {} });
    expect(policy(policyContext({ observations: [overview] }))).toEqual({
      tool: 'bootstrap_margins',
      arguments: { samples: 200, confidence: 0.95, seed: 1 },
    });

    const attempts: Array<Record<string, unknown>> = [
      { policy: 'select' },
      { policy: 'select', gate: 0.05 },
      { policy: 'select', onlyGroups: ['g2'] },
      { policy: 'blend', temperature: 0.2, topK: 3 },
      { policy: 'blend', gate: 0.05, temperature: 0.2, topK: 3 },
    ];
    const observations: AgentObservation[] = [overview, bootstrap];
    attempts.forEach((args, index) => {
      const step = policy(
        policyContext({
          observations: [...observations],
          step: observations.length,
          candidates: [],
        }),
      );
      expect(step).toEqual({ tool: 'evaluate_candidate', arguments: args });
      observations.push(observation(2 + index, 'evaluate_candidate', args, 'ok'));
    });

    const candidates = [
      candidateFixture('select', 'select', 0.3),
      candidateFixture('select-gate_0.05', 'select gate=0.05', 0.25),
      candidateFixture('select-groups_1', 'select groups=1', 0.26),
      candidateFixture('blend-T_0.2-K_3', 'blend T=0.2 K=3', 0.24),
      candidateFixture('blend-gate_0.05', 'blend gate=0.05 T=0.2 K=3', 0.23),
    ];
    const submitted = policy(
      policyContext({ observations, candidates, step: observations.length }),
    );
    expect(submitted.tool).toBe('submit_plan');
    expect(submitted.arguments!.candidateId).toBe('blend-gate_0.05');
    expect(submitted.arguments!.rationale).toContain('validation wql=0.230000');
    expect(submitted.arguments!.rationale).toContain('5/5 candidates scored');
    expect(submitted.arguments!.rationale).toContain('significant groups=1');
  });

  it('prefers the earliest candidate on ties and ignores non-finite scores', () => {
    const policy = createDeterministicAgentPolicy();
    const overview = observation(0, 'model_overview', {}, 'ok');
    const bootstrap = observation(1, 'bootstrap_margins', {}, 'ok', {
      available: false,
      significantGroups: [],
    });
    const attempts: Array<Record<string, unknown>> = [
      { policy: 'select' },
      { policy: 'select', gate: 0.05 },
      { policy: 'blend', temperature: 0.2, topK: 3 },
      { policy: 'blend', gate: 0.05, temperature: 0.2, topK: 3 },
    ];
    const observations: AgentObservation[] = [overview, bootstrap];
    attempts.forEach((args, index) => {
      observations.push(observation(2 + index, 'evaluate_candidate', args, 'ok'));
    });
    const candidates = [
      candidateFixture('select', 'select', 0.2),
      candidateFixture('select-gate_0.05', 'select gate=0.05', 0.2),
      {
        ...candidateFixture('blend-T_0.2-K_3', 'blend T=0.2 K=3', null),
        evaluation: {
          metric: 'wql' as const,
          value: Number.NaN,
          metrics: metricSummary(0.2),
          normalizedMase: 0.2,
        },
      },
      candidateFixture('blend-gate_0.05', 'blend gate=0.05 T=0.2 K=3', 0.4),
    ];
    const submitted = policy(policyContext({ observations, candidates }));
    expect(submitted.arguments!.candidateId).toBe('select');
    expect(submitted.arguments!.rationale).toContain('normMASE=0.2000');
  });

  it('omits normalized MASE from the rationale when it is unavailable', () => {
    const policy = createDeterministicAgentPolicy();
    const overview = observation(0, 'model_overview', {}, 'ok');
    const bootstrap = observation(1, 'bootstrap_margins', {}, 'ok', {
      available: false,
      significantGroups: [],
    });
    const attempts = [
      { policy: 'select' },
      { policy: 'select', gate: 0.05 },
      { policy: 'blend', temperature: 0.2, topK: 3 },
      { policy: 'blend', gate: 0.05, temperature: 0.2, topK: 3 },
    ];
    const observations: AgentObservation[] = [overview, bootstrap];
    attempts.forEach((args, index) => {
      observations.push(observation(2 + index, 'evaluate_candidate', args, 'ok'));
    });
    const candidates = [
      {
        ...candidateFixture('select', 'select', 0.2),
        evaluation: {
          metric: 'wql' as const,
          value: 0.2,
          metrics: null,
          normalizedMase: null,
        },
      },
    ];
    const submitted = policy(policyContext({ observations, candidates }));
    expect(submitted.arguments!.candidateId).toBe('select');
    expect(submitted.arguments!.rationale).toContain('validation wql=0.200000');
    expect(submitted.arguments!.rationale).not.toContain('normMASE');
  });

  it('skips the significance candidate when bootstrap fails and handles gate=0', () => {
    const policy = createDeterministicAgentPolicy({ gate: 0 });
    const overview = observation(0, 'model_overview', {}, 'ok');
    const failedBootstrap = observation(1, 'bootstrap_margins', {}, 'boom', undefined, 'boom');
    const first = policy(
      policyContext({ observations: [overview, failedBootstrap], candidates: [] }),
    );
    expect(first).toEqual({ tool: 'evaluate_candidate', arguments: { policy: 'select' } });
    const attempts = [{ policy: 'select' }, { policy: 'blend', temperature: 0.2, topK: 3 }];
    const observations: AgentObservation[] = [overview, failedBootstrap];
    attempts.forEach((args, index) => {
      observations.push(observation(2 + index, 'evaluate_candidate', args, 'ok'));
    });
    const candidates = [
      candidateFixture('select', 'select', 0.2),
      candidateFixture('blend-T_0.2-K_3', 'blend T=0.2 K=3', 0.25),
    ];
    const submitted = policy(policyContext({ observations, candidates }));
    expect(submitted.arguments!.candidateId).toBe('select');
  });

  it('submits a heuristic plan when every candidate tool fails', () => {
    const policy = createDeterministicAgentPolicy();
    const overview = observation(0, 'model_overview', {}, 'ok');
    const bootstrap = observation(1, 'bootstrap_margins', {}, 'ok', {
      available: true,
      significantGroups: ['g2'],
    });
    const attempts: Array<Record<string, unknown>> = [
      { policy: 'select' },
      { policy: 'select', gate: 0.05 },
      { policy: 'select', onlyGroups: ['g2'] },
      { policy: 'blend', temperature: 0.2, topK: 3 },
      { policy: 'blend', gate: 0.05, temperature: 0.2, topK: 3 },
    ];
    const observations: AgentObservation[] = [overview, bootstrap];
    attempts.forEach((args, index) => {
      observations.push(
        observation(2 + index, 'evaluate_candidate', args, 'Tool failed: x', undefined, 'x'),
      );
    });
    const submitted = policy(policyContext({ observations, candidates: [] }));
    expect(submitted.tool).toBe('submit_plan');
    const plan = submitted.arguments!.plan as { defaultModel: string; decisions: unknown[] };
    expect(plan.defaultModel).toBe('m1');
    expect(plan.decisions).toHaveLength(2);
  });

  it('prefers significance-gated, then gated, then baseline candidates without scores', () => {
    const policy = createDeterministicAgentPolicy();
    const overview = observation(0, 'model_overview', {}, 'ok');
    const bootstrap = observation(1, 'bootstrap_margins', {}, 'ok', {
      available: true,
      significantGroups: ['g2'],
    });
    const attempts: Array<Record<string, unknown>> = [
      { policy: 'select' },
      { policy: 'select', gate: 0.05 },
      { policy: 'select', onlyGroups: ['g2'] },
      { policy: 'blend', temperature: 0.2, topK: 3 },
      { policy: 'blend', gate: 0.05, temperature: 0.2, topK: 3 },
    ];
    const observations: AgentObservation[] = [overview, bootstrap];
    attempts.forEach((args, index) => {
      observations.push(observation(2 + index, 'evaluate_candidate', args, 'ok'));
    });
    const nullCandidates = [
      candidateFixture('select', 'select', null),
      candidateFixture('select-gate_0.05', 'select gate=0.05', null),
      candidateFixture('select-groups_1', 'select groups=1', null),
      candidateFixture('blend-T_0.2-K_3', 'blend T=0.2 K=3', null),
      candidateFixture('blend-gate_0.05', 'blend gate=0.05 T=0.2 K=3', null),
    ];
    const withGroups = policy(policyContext({ observations, candidates: nullCandidates }));
    expect(withGroups.arguments!.candidateId).toBe('select-groups_1');
    expect(withGroups.arguments!.rationale).toContain('no validation evaluator');

    const withoutGroups = policy(
      policyContext({
        observations,
        candidates: nullCandidates.slice(0, 2).concat(nullCandidates.slice(3)),
      }),
    );
    expect(withoutGroups.arguments!.candidateId).toBe('select-gate_0.05');

    const onlyBaseline = policy(policyContext({ observations, candidates: [nullCandidates[0]!] }));
    expect(onlyBaseline.arguments!.candidateId).toBe('select');
  });
});

describe('createLlmAgentPolicy', () => {
  it('requires a client with complete()', () => {
    expect(() => createLlmAgentPolicy(null as unknown as AdvisorLlmClient)).toThrow(
      ConfigValidationError,
    );
    expect(() => createLlmAgentPolicy({} as unknown as AdvisorLlmClient)).toThrow(
      ConfigValidationError,
    );
  });

  it('parses tool actions, fenced JSON and omitted arguments', async () => {
    const messages: Array<readonly AdvisorChatMessage[]> = [];
    const makeClient = (content: string): AdvisorLlmClient => ({
      async complete(sent) {
        messages.push(sent);
        return content;
      },
    });
    const context = policyContext({
      observations: [observation(0, 'model_overview', {}, 'ok')],
      candidates: [
        {
          ...candidateFixture('select', 'select', null),
          evaluation: null,
        },
        candidateFixture('blend', 'blend T=0.2 K=3', 0.2),
        {
          ...candidateFixture('empty', 'empty', null),
          evaluation: { metric: 'wql', value: null, metrics: null, normalizedMase: null },
        },
      ],
    });
    const plain = await createLlmAgentPolicy(
      makeClient('{"tool":"group_metrics","arguments":{"groupId":"g1"}}'),
    )(context);
    expect(plain).toEqual({ tool: 'group_metrics', arguments: { groupId: 'g1' } });

    const fenced = await createLlmAgentPolicy(
      makeClient('```json\n{"tool":"submit_plan","arguments":{"candidateId":"select"}}\n```'),
    )(context);
    expect(fenced).toEqual({ tool: 'submit_plan', arguments: { candidateId: 'select' } });

    const omitted = await createLlmAgentPolicy(makeClient('{"tool":"list_groups"}'))(context);
    expect(omitted).toEqual({ tool: 'list_groups', arguments: {} });
    const first = messages[0]!;
    expect(first[0]!.role).toBe('system');
    expect(first[0]!.content).toContain('model_overview');
    expect(first[0]!.content).toContain('submit_plan');
    expect(first[0]!.content).toContain('lowest validation objective');
    expect(first[0]!.content).toContain('policy is "select" or "blend"');
    expect(first[1]!.content).toContain('"metric":"wql"');
    expect(first[2]!.role).toBe('assistant');
    expect(first[3]!.content).toBe('Observation (model_overview): ok');
  });

  it('supports a system prompt override and a buildPrompt override', async () => {
    const sent: Array<readonly AdvisorChatMessage[]> = [];
    const client: AdvisorLlmClient = {
      async complete(messages) {
        sent.push(messages);
        return '{"tool":"list_groups"}';
      },
    };
    const context = policyContext({
      observations: [observation(0, 'group_metrics', {}, 'failed', undefined, 'bad group')],
    });
    await createLlmAgentPolicy(client, { systemPrompt: 'CUSTOM {{tools}}' })(context);
    expect(sent[0]![0]!.content).toBe(
      'CUSTOM - model_overview: Return the overall validation metric per candidate model and the default (best) model.\n' +
        '- list_groups: List series groups (configuration ids) with their series counts and profiles.\n' +
        '- group_metrics: Return per-model validation metrics, ranking and selection confidence for one group (argument: groupId).\n' +
        '- bootstrap_margins: Screen each group winner against the default model with a paired bootstrap over validation windows (arguments: samples, confidence, seed).\n' +
        '- evaluate_candidate: Build and register a candidate plan and, when a validation evaluator is available, score it (arguments: policy, gate, temperature, topK, onlyGroups, defaultModel).',
    );
    expect(sent[0]![3]!.content).toBe('Observation (group_metrics) failed: bad group');

    await createLlmAgentPolicy(client, {
      buildPrompt: () => [{ role: 'user', content: 'OVERRIDE' }],
    })(context);
    expect(sent[1]).toEqual([{ role: 'user', content: 'OVERRIDE' }]);
  });

  it('rejects malformed actions with bounded snippets', async () => {
    const makeClient = (content: string): AdvisorLlmClient => ({
      async complete() {
        return content;
      },
    });
    const context = policyContext();
    await expect(createLlmAgentPolicy(makeClient('not json'))(context)).rejects.toBeInstanceOf(
      LlmAdvisorError,
    );
    await expect(createLlmAgentPolicy(makeClient('   '))(context)).rejects.toThrow(
      'Agent action is not valid JSON.',
    );
    await expect(createLlmAgentPolicy(makeClient('[1,2]'))(context)).rejects.toThrow(
      'Agent action must be a JSON object.',
    );
    await expect(createLlmAgentPolicy(makeClient('{"arguments":{}}'))(context)).rejects.toThrow(
      'Agent action requires a non-empty "tool" string.',
    );
    await expect(createLlmAgentPolicy(makeClient('{"tool":""}'))(context)).rejects.toThrow(
      'Agent action requires a non-empty "tool" string.',
    );
    await expect(
      createLlmAgentPolicy(makeClient('{"tool":"list_groups","arguments":[]}'))(context),
    ).rejects.toThrow('Agent action "arguments" must be a JSON object.');
    await expect(
      createLlmAgentPolicy(makeClient(`{"tool":"x","arguments":${'a'.repeat(300)}}`))(context),
    ).rejects.toThrow(LlmAdvisorError);
  });
});

describe('AgenticAdvisor', () => {
  it('validates constructor options', () => {
    expect(() => new AgenticAdvisor({ policy: 'nope' as unknown as AgentPolicy })).toThrow(
      ConfigValidationError,
    );
    expect(() => new AgenticAdvisor({ maxSteps: 0 })).toThrow(ConfigValidationError);
    expect(() => new AgenticAdvisor({ maxSteps: 1.5 })).toThrow(ConfigValidationError);
    expect(() => new AgenticAdvisor({ maxRationaleLength: 0 })).toThrow(ConfigValidationError);
    expect(() => new AgenticAdvisor({ maxObservationLength: 0 })).toThrow(ConfigValidationError);
    expect(() => new AgenticAdvisor({ maxTraceLength: 0 })).toThrow(ConfigValidationError);
    expect(() => new AgenticAdvisor({ tools: 'nope' as unknown as AgentTool[] })).toThrow(
      ConfigValidationError,
    );
    expect(() => new AgenticAdvisor({ tools: [{} as unknown as AgentTool] })).toThrow(
      ConfigValidationError,
    );
    expect(
      () =>
        new AgenticAdvisor({
          tools: [{ name: 'x', description: '', execute: undefined as never }],
        }),
    ).toThrow(ConfigValidationError);
    expect(
      () =>
        new AgenticAdvisor({
          tools: [{ name: 'submit_plan', description: '', execute: () => ({ content: '' }) }],
        }),
    ).toThrow(ConfigValidationError);
    expect(new AgenticAdvisor().metric).toBe('wql');
    expect(new AgenticAdvisor({ metric: 'mase' }).metric).toBe('mase');
  });

  it('runs the deterministic loop end-to-end with validation context', async () => {
    const series = [
      seriesFixture({ id: 's1', group: 'g1', future: [13, 13, 13, 13] }),
      seriesFixture({ id: 's2', group: 'g2', future: [15, 15, 15, 15] }),
    ];
    const validationRun = makeRun(series, {
      m1: [forecastOf(4, 13), forecastOf(4, 13.5)],
      m2: [forecastOf(4, 15), forecastOf(4, 15)],
    });
    const evidence = buildAgentEvidence(validationRun, series, 'wql');
    const advisor = new AgenticAdvisor();
    const plan = await advisor.recommend(evidence, 'wql', {
      validationRun,
      validationSeries: series,
    });
    expect(plan.source).toBe('agentic');
    expect(plan.model).toBe('agentic-v1');
    expect(plan.metric).toBe('wql');
    expect(plan.defaultModel).toBe('m1');
    const decisions = new Map(plan.decisions.map((decision) => [decision.groupId, decision]));
    expect(decisions.get('g1')!.model).toBe('m1');
    expect(decisions.get('g2')!.model).toBe('m2');
    expect(plan.rationale).toContain('agentic deterministic: select');
    expect(plan.rationale).toContain('candidates scored');
    const tools = plan.trace!.map((entry) => entry.tool);
    expect(tools[0]).toBe('model_overview');
    expect(tools[1]).toBe('bootstrap_margins');
    expect(tools.filter((tool) => tool === 'evaluate_candidate').length).toBe(5);
    expect(tools[tools.length - 1]).toBe('submit_plan');
    expect(plan.trace!.every((entry) => entry.error === undefined)).toBe(true);
  });

  it('uses pre-attached windows and the no-evaluator candidate preference', async () => {
    const series = [
      seriesFixture({ id: 's1', group: 'g1', future: [13, 13, 13, 13] }),
      seriesFixture({ id: 's2', group: 'g2', future: [15, 15, 15, 15] }),
    ];
    const validationRun = makeRun(series, {
      m1: [forecastOf(4, 13), forecastOf(4, 13.5)],
      m2: [forecastOf(4, 15), forecastOf(4, 15)],
    });
    const evidence = buildAgentEvidence(validationRun, series, 'wql');
    const withoutContext = await new AgenticAdvisor().recommend(evidence, 'wql');
    expect(withoutContext.source).toBe('agentic');
    expect(withoutContext.rationale).toContain('no validation evaluator');
    expect(withoutContext.rationale).toContain('select groups=1');
    expect(withoutContext.trace!.some((entry) => entry.tool === 'bootstrap_margins')).toBe(true);

    const noWindows = await new AgenticAdvisor().recommend(
      { ...evidence, windows: undefined },
      'wql',
    );
    expect(noWindows.rationale).toContain('select gate=0.05');
  });

  it('uses an explicit evaluator option without a context', async () => {
    const series = [seriesFixture({ id: 's1', group: 'g1', future: [13, 14, 15, 16] })];
    const validationRun = makeRun(series, {
      m1: [forecastOf(4, 13)],
      m2: [forecastOf(4, 16)],
    });
    const input = buildAgentEvidence(validationRun, series, 'wql');
    const plan = await new AgenticAdvisor({
      evaluator: createAgentPlanEvaluator(validationRun, series, 'wql'),
    }).recommend(input, 'wql');
    expect(plan.rationale).toContain('candidates scored');
    expect(plan.decisions).toHaveLength(1);
  });

  it('supports custom tools overriding built-ins and host-added tools', async () => {
    const customOverview: AgentTool = {
      name: 'model_overview',
      description: 'Custom overview',
      execute() {
        return { content: 'custom overview', data: { defaultModel: 'm2' } };
      },
    };
    const hostTool: AgentTool = {
      name: 'host_probe',
      description: 'Host probe',
      execute(args) {
        return { content: `probe ${String(args.value)}`, data: { value: args.value } };
      },
    };
    let calls = 0;
    const policy = (context: AgentPolicyContext): AgentStep => {
      calls += 1;
      if (calls === 1) {
        expect(context.tools.map((tool) => tool.name)).toContain('host_probe');
        expect(context.tools.find((tool) => tool.name === 'model_overview')!.description).toBe(
          'Custom overview',
        );
        return { tool: 'host_probe', arguments: { value: 7 } };
      }
      if (calls === 2) {
        expect(context.observations[0]!.content).toBe('probe 7');
        return { tool: 'model_overview', arguments: {} };
      }
      expect(context.observations[0]!.content).toBe('probe 7');
      expect(context.observations[1]!.content).toBe('custom overview');
      return {
        tool: 'submit_plan',
        arguments: {
          plan: {
            defaultModel: 'm2',
            decisions: [
              { groupId: 'g1', mode: 'select', model: 'm2', confidence: 0.9, rationale: 'x' },
            ],
            rationale: 'custom tools',
          },
        },
      };
    };
    const advisor = new AgenticAdvisor({ tools: [customOverview, hostTool], policy });
    const plan = await advisor.recommend(evidenceFixture(), 'wql');
    expect(plan.source).toBe('agentic');
    expect(plan.defaultModel).toBe('m2');
    expect(plan.rationale).toBe('custom tools');
    expect(plan.decisions[0]!.model).toBe('m2');
    expect(plan.trace!.map((entry) => entry.tool)).toEqual([
      'host_probe',
      'model_overview',
      'submit_plan',
    ]);
  });

  it('resolves the metric from override, options and evidence in order', async () => {
    const series = [seriesFixture({ id: 's1', group: 'g1', future: [13, 13, 13, 13] })];
    const validationRun = makeRun(series, { m1: [forecastOf(4, 13)], m2: [forecastOf(4, 15)] });
    const input = buildAgentEvidence(validationRun, series, 'mase');
    const fromOverride = await new AgenticAdvisor({ metric: 'wql' }).recommend(input, 'mae');
    expect(fromOverride.metric).toBe('mae');
    const fromOptions = await new AgenticAdvisor({ metric: 'mase' }).recommend(input);
    expect(fromOptions.metric).toBe('mase');
    const fromInput = await new AgenticAdvisor().recommend({ ...input, metric: 'wql' });
    expect(fromInput.metric).toBe('wql');
    const emptyContext = await new AgenticAdvisor().recommend(input, 'wql', {});
    expect(emptyContext.source).toBe('agentic');
  });

  it('uses the candidate rationale when submit_plan omits one', async () => {
    let calls = 0;
    const advisor = new AgenticAdvisor({
      policy: () => {
        calls += 1;
        if (calls === 1) return { tool: 'evaluate_candidate', arguments: { policy: 'select' } };
        return { tool: 'submit_plan', arguments: { candidateId: 'select' } };
      },
    });
    const plan = await advisor.recommend(evidenceFixture(), 'wql');
    expect(plan.rationale).toContain('heuristic select by wql');
  });

  it('handles non-Error throws and blank candidate ids', async () => {
    const blankTool: AgentTool = {
      name: 'blank',
      description: 'Register a blank id',
      execute(_args, context) {
        const plan = heuristicAdvisorPlan(context.input, context.metric);
        const candidate = context.candidates.register('', 'blank', plan, null);
        return { content: candidate.id, data: { id: candidate.id } };
      },
    };
    const throwingTool: AgentTool = {
      name: 'string_throw',
      description: 'Throw a string',
      execute() {
        throw 'plain failure';
      },
    };
    let calls = 0;
    const advisor = new AgenticAdvisor({
      tools: [blankTool, throwingTool],
      policy: () => {
        calls += 1;
        if (calls === 1) return { tool: 'blank', arguments: {} };
        if (calls === 2) return { tool: 'string_throw', arguments: {} };
        return { tool: 'submit_plan', arguments: { candidateId: 'candidate' } };
      },
    });
    const plan = await advisor.recommend(evidenceFixture(), 'wql');
    expect(plan.trace![0]!.content).toBe('candidate');
    expect(plan.trace![1]!.error).toBe('plain failure');
    expect(plan.trace![1]!.content).toBe('Tool failed: plain failure');
    expect(plan.rationale).toContain('heuristic select by wql');
  });

  it('lists available candidates when submit_plan references an unknown id', async () => {
    let calls = 0;
    const advisor = new AgenticAdvisor({
      policy: () => {
        calls += 1;
        if (calls === 1) return { tool: 'evaluate_candidate', arguments: { policy: 'select' } };
        if (calls === 2) {
          return { tool: 'submit_plan', arguments: { candidateId: 'nope' } };
        }
        return { tool: 'submit_plan', arguments: { candidateId: 'select' } };
      },
    });
    const plan = await advisor.recommend(evidenceFixture(), 'wql');
    expect(plan.trace![1]!.error).toContain('Available candidates: select.');
  });

  it('handles partial validation context and undefined argument values', async () => {
    const series = [seriesFixture({ id: 's1', group: 'g1', future: [13, 13, 13, 13] })];
    const validationRun = makeRun(series, { m1: [forecastOf(4, 13)], m2: [forecastOf(4, 15)] });
    const input = buildAgentEvidence(validationRun, series, 'wql');
    const partial = await new AgenticAdvisor().recommend({ ...input, windows: undefined }, 'wql', {
      validationRun,
    });
    expect(partial.source).toBe('agentic');
    expect(partial.rationale).toContain('no validation evaluator');

    const derived = await new AgenticAdvisor().recommend({ ...input, windows: undefined }, 'wql', {
      validationRun,
      validationSeries: series,
    });
    expect(derived.source).toBe('agentic');
    expect(derived.rationale).toContain('candidates scored');

    const policy = createDeterministicAgentPolicy();
    const overview = observation(0, 'model_overview', {}, 'ok');
    const bootstrap = observation(1, 'bootstrap_margins', {}, 'ok', {
      available: true,
      significantGroups: [undefined],
    });
    const attempts: Array<Record<string, unknown>> = [
      { policy: 'select' },
      { policy: 'select', gate: 0.05 },
      { policy: 'select', onlyGroups: [undefined] },
      { policy: 'blend', temperature: 0.2, topK: 3 },
      { policy: 'blend', gate: 0.05, temperature: 0.2, topK: 3 },
    ];
    const observations: AgentObservation[] = [overview, bootstrap];
    attempts.forEach((args, index) => {
      observations.push(observation(2 + index, 'evaluate_candidate', args, 'ok'));
    });
    const submitted = policy(policyContext({ observations, candidates: [] }));
    expect(submitted.tool).toBe('submit_plan');
    expect(submitted.arguments!.plan).toBeDefined();
  });

  it('suffixes duplicate candidate ids registered through the loop', async () => {
    let calls = 0;
    const seenIds: string[] = [];
    const advisor = new AgenticAdvisor({
      policy: (context) => {
        calls += 1;
        if (calls === 1) return { tool: 'evaluate_candidate', arguments: { policy: 'select' } };
        if (calls === 2) {
          seenIds.push((context.observations[0]!.data as { candidateId: string }).candidateId);
          return { tool: 'evaluate_candidate', arguments: { policy: 'select' } };
        }
        seenIds.push((context.observations[1]!.data as { candidateId: string }).candidateId);
        return {
          tool: 'submit_plan',
          arguments: { candidateId: 'select-2', rationale: 'second candidate' },
        };
      },
    });
    const plan = await advisor.recommend(evidenceFixture(), 'wql');
    expect(seenIds).toEqual(['select', 'select-2']);
    expect(plan.rationale).toBe('second candidate');
  });

  it('records unknown tools and failing tools and lets the policy recover', async () => {
    const steps: AgentStep[] = [
      { tool: 'missing_tool' },
      { tool: 'boom' },
      { tool: 'submit_plan', arguments: { plan: { decisions: [], rationale: 'ok' } } },
    ];
    let index = 0;
    const boom: AgentTool = {
      name: 'boom',
      description: 'Throws',
      execute() {
        throw new Error('kapow');
      },
    };
    const advisor = new AgenticAdvisor({
      tools: [boom],
      policy: () => steps[index++]!,
    });
    const plan = await advisor.recommend(evidenceFixture(), 'wql');
    expect(plan.source).toBe('agentic');
    expect(plan.defaultModel).toBe('m1');
    expect(plan.trace![0]!.error).toContain('Unknown tool "missing_tool"');
    expect(plan.trace![1]!.error).toBe('kapow');
    expect(plan.trace![1]!.content).toBe('Tool failed: kapow');
    expect(plan.trace![2]!.tool).toBe('submit_plan');
  });

  it('rejects invalid submitted plans and retries until a valid one arrives', async () => {
    const steps: AgentStep[] = [
      { tool: 'submit_plan', arguments: { candidateId: 42 } },
      { tool: 'submit_plan', arguments: { candidateId: 'missing' } },
      { tool: 'submit_plan', arguments: {} },
      { tool: 'submit_plan', arguments: { plan: 'nope' } },
      { tool: 'submit_plan', arguments: { plan: { defaultModel: 'bad' } } },
      {
        tool: 'submit_plan',
        arguments: {
          plan: {
            defaultModel: 'm2',
            decisions: [
              { groupId: 'g1', mode: 'select', model: 'm2', confidence: 0.8, rationale: 'r' },
            ],
            rationale: 'submitted',
          },
          rationale: 'override rationale',
        },
      },
    ];
    let index = 0;
    const advisor = new AgenticAdvisor({ maxSteps: 6, policy: () => steps[index++]! });
    const plan = await advisor.recommend(evidenceFixture(), 'wql');
    expect(plan.rationale).toBe('override rationale');
    expect(plan.defaultModel).toBe('m2');
    expect(plan.trace!.slice(0, 5).every((entry) => entry.error !== undefined)).toBe(true);
    expect(plan.trace![0]!.error).toContain('candidateId');
    expect(plan.trace![1]!.error).toContain('Unknown candidateId "missing"');
    expect(plan.trace![2]!.error).toContain('candidateId');
    expect(plan.trace![3]!.error).toContain('"plan" must be a JSON object');
    expect(plan.trace![4]!.error).toContain('defaultModel');
  });

  it('falls back on invalid policy actions and exhausted step budgets', async () => {
    const invalidAdvisor = new AgenticAdvisor({
      policy: () => null as unknown as AgentStep,
    });
    const invalidPlan = await invalidAdvisor.recommend(evidenceFixture(), 'wql');
    expect(invalidPlan.source).toBe('heuristic');
    expect(invalidPlan.rationale).toContain('agentic advisor unavailable');

    const emptyToolAdvisor = new AgenticAdvisor({
      policy: () => ({ tool: '' }),
    });
    const emptyToolPlan = await emptyToolAdvisor.recommend(evidenceFixture(), 'wql');
    expect(emptyToolPlan.source).toBe('heuristic');

    const exhausted = new AgenticAdvisor({
      maxSteps: 2,
      policy: () => ({ tool: 'model_overview', arguments: {} }),
    });
    const exhaustedPlan = await exhausted.recommend(evidenceFixture(), 'wql');
    expect(exhaustedPlan.rationale).toContain('no plan submitted within 2 steps');

    const throwing = new AgenticAdvisor({
      policy: () => {
        throw new Error('policy exploded');
      },
    });
    const throwingPlan = await throwing.recommend(evidenceFixture(), 'wql');
    expect(throwingPlan.rationale).toContain('policy exploded');

    const strictInvalid = new AgenticAdvisor({
      allowFallback: false,
      policy: () => null as unknown as AgentStep,
    });
    await expect(strictInvalid.recommend(evidenceFixture(), 'wql')).rejects.toBeInstanceOf(
      AgenticAdvisorError,
    );

    const strictExhausted = new AgenticAdvisor({
      allowFallback: false,
      maxSteps: 1,
      policy: () => ({ tool: 'model_overview', arguments: {} }),
    });
    await expect(strictExhausted.recommend(evidenceFixture(), 'wql')).rejects.toThrow(
      'no plan submitted within 1 steps',
    );

    const strictThrowing = new AgenticAdvisor({
      allowFallback: false,
      policy: () => {
        throw new Error('policy exploded');
      },
    });
    await expect(strictThrowing.recommend(evidenceFixture(), 'wql')).rejects.toBeInstanceOf(
      AgenticAdvisorError,
    );

    const ownError = new AgenticAdvisorError('own failure');
    const strictOwn = new AgenticAdvisor({
      allowFallback: false,
      policy: () => {
        throw ownError;
      },
    });
    await expect(strictOwn.recommend(evidenceFixture(), 'wql')).rejects.toBe(ownError);
  });

  it('falls back when every submit attempt is invalid and no step remains', async () => {
    const advisor = new AgenticAdvisor({
      maxSteps: 1,
      policy: () => ({ tool: 'submit_plan', arguments: {} }),
    });
    const plan = await advisor.recommend(evidenceFixture(), 'wql');
    expect(plan.source).toBe('heuristic');
    expect(plan.rationale).toContain('no plan submitted within 1 steps');
  });

  it('truncates observations, trace entries and rationales', async () => {
    const longTool: AgentTool = {
      name: 'verbose',
      description: 'Verbose',
      execute() {
        return { content: 'abcdefghijklmnopqrstuvwxyz' };
      },
    };
    let calls = 0;
    const advisor = new AgenticAdvisor({
      tools: [longTool],
      maxObservationLength: 10,
      maxTraceLength: 4,
      maxRationaleLength: 5,
      policy: (context) => {
        calls += 1;
        if (calls === 1) return { tool: 'verbose', arguments: {} };
        expect(context.observations[0]!.content).toBe('abcdefghij…');
        return {
          tool: 'submit_plan',
          arguments: {
            plan: { decisions: [], rationale: 'long rationale text' },
            rationale: 'long rationale text',
          },
        };
      },
    });
    const plan = await advisor.recommend(evidenceFixture(), 'wql');
    expect(plan.rationale).toBe('long …');
    expect(plan.trace![0]!.content).toBe('abcd…');
  });

  it('reports the context to advisors and passes validation windows through the pipeline', async () => {
    const series = [
      seriesFixture({ id: 'a', group: 'g1', history: HISTORY, horizon: 2, future: [13, 14] }),
    ];
    const models: OrchestrationModel[] = [
      {
        name: 'm1',
        async forecast(item) {
          return forecastOf(item.horizon, 13);
        },
      },
      {
        name: 'm2',
        async forecast(item) {
          return forecastOf(item.horizon, 14);
        },
      },
    ];
    const seen: Array<AdvisorRecommendContext | undefined> = [];
    const advisor: ForecastAdvisor = {
      async recommend(input, metricOverride, context) {
        seen.push(context);
        return heuristicAdvisorPlan(input, metricOverride ?? input.metric);
      },
    };
    const outcome = await orchestrateForecasts({
      models,
      series,
      backtest: { folds: 1 },
      advisor,
    });
    expect(seen[0]!.validationRun).toBeDefined();
    expect(seen[0]!.validationSeries).toHaveLength(1);
    expect(outcome.backtest!.windows).toBe(1);

    await orchestrateForecasts({ models, series, advisor });
    expect(seen[1]).toBeUndefined();
  });
});
