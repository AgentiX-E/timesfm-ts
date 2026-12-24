/**
 * Agentic forecasting advisor: a bounded, tool-using recommendation loop.
 *
 * The advisor generalises the single-shot heuristic and LLM advisors into a
 * ReAct-style loop over label-free evidence:
 *
 *   - {@link AgentTool} is the generic tool contract; every tool receives
 *     only validation/backtest evidence and returns a bounded textual
 *     observation plus optional structured data.
 *   - {@link buildAgentWindowLosses} / {@link buildAgentEvidence} attach
 *     per-window validation losses so an agent can run paired bootstrap tests
 *     instead of trusting a point estimate.
 *   - {@link createAgentPlanEvaluator} lets the agent simulate candidate
 *     plans on the validation run (never on the target horizon) and compare
 *     them on the requested objective.
 *   - {@link AgenticAdvisor} implements the generic {@link ForecastAdvisor}
 *     contract with a bounded step budget, a reserved `submit_plan` action
 *     and an audit trace on the returned plan.  Both the policy and the tool
 *     registry are injectable, so hosts can supply an LLM-driven policy
 *     ({@link createLlmAgentPolicy}), custom tools or a fully custom planner.
 *
 * The default {@link createDeterministicAgentPolicy} runs offline on CPU: it
 * gathers the overall model ranking, screens per-group winners with a paired
 * bootstrap, evaluates a small ladder of candidate policies on the validation
 * run and submits the best-scoring candidate.  The LLM policy reuses the
 * provider-agnostic {@link AdvisorLlmClient} from `orchestration.ts`, so the
 * same loop works with any OpenAI-compatible provider.
 */

import { AgenticAdvisorError, ConfigValidationError, LlmAdvisorError } from './errors.js';
import {
  applyAdvisorPlan,
  buildAdvisorInput,
  heuristicAdvisorPlan,
  normalizedMaseForForecasts,
  parseAdvisorPlan,
  parseJsonObjectCandidate,
  scoreOrchestrationForecasts,
  type AdvisorChatMessage,
  type AdvisorGroupEvidence,
  type AdvisorInput,
  type AdvisorLlmClient,
  type AdvisorMetric,
  type AdvisorPlan,
  type AdvisorRecommendContext,
  type AdvisorTraceEntry,
  type ForecastAdvisor,
  type HeuristicAdvisorOptions,
  type MetricSummary,
  type OrchestrationRunResult,
  type OrchestrationSeries,
} from './orchestration.js';
import { scoreGiftEvalWindow, type GiftEvalWindow } from './benchmarks/gift-eval.js';

// ---------------------------------------------------------------------------
// Extended evidence
// ---------------------------------------------------------------------------

/** Metric losses of one validation/backtest window (label-free evidence). */
export interface AgentWindowLoss {
  readonly seriesId: string;
  readonly groupId: string;
  /** Metric value per model (`NaN`/missing when the model failed on the window). */
  readonly losses: Readonly<Record<string, number>>;
}

/** Advisor evidence with optional per-window validation losses. */
export interface AgentEvidence extends AdvisorInput {
  readonly windows?: readonly AgentWindowLoss[];
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/**
 * Extract per-window metric losses for every model from a validation or
 * backtest run.  Windows without future observations or with invalid
 * forecasts are skipped, matching {@link buildAdvisorInput}.
 *
 * @throws {ConfigValidationError} when `series` does not align with `run`.
 */
export function buildAgentWindowLosses(
  run: OrchestrationRunResult,
  series: readonly OrchestrationSeries[],
  metric: AdvisorMetric,
): AgentWindowLoss[] {
  if (!Array.isArray(series) || series.length !== run.seriesIds.length) {
    throw new ConfigValidationError(
      'series must align with the orchestration run (same length and order).',
    );
  }
  const windows: AgentWindowLoss[] = [];
  for (let index = 0; index < series.length; index++) {
    const item = series[index]!;
    if (!item.future || item.future.length === 0) continue;
    const window: GiftEvalWindow = {
      config: item.group ?? 'default',
      itemId: item.id,
      frequency: item.frequency,
      history: item.history,
      future: item.future,
    };
    const losses: Record<string, number> = {};
    let scored = false;
    for (const name of run.modelNames) {
      const forecast = run.forecasts[name]?.[index];
      if (!forecast) continue;
      try {
        const score = scoreGiftEvalWindow(window, forecast);
        losses[name] = score[metric];
        scored = true;
      } catch {
        // Malformed forecasts are excluded, exactly like buildAdvisorInput.
      }
    }
    if (scored) {
      windows.push({ seriesId: item.id, groupId: item.group ?? 'default', losses });
    }
  }
  return windows;
}

/**
 * Build agent evidence for a validation/backtest run: the aggregate
 * {@link AdvisorInput} plus per-window metric losses.
 */
export function buildAgentEvidence(
  run: OrchestrationRunResult,
  series: readonly OrchestrationSeries[],
  metric: AdvisorMetric = 'wql',
): AgentEvidence {
  // Imported lazily through the orchestration module to avoid duplicating the
  // aggregate evidence builder.
  const base = buildAdvisorInput(run, series, metric);
  return { ...base, windows: buildAgentWindowLosses(run, series, metric) };
}

// ---------------------------------------------------------------------------
// Plan evaluation on validation windows
// ---------------------------------------------------------------------------

/** Result of simulating a plan on validation windows. */
export interface AgentPlanEvaluation {
  readonly metric: AdvisorMetric;
  /** Objective value used to rank candidates (null when unavailable). */
  readonly value: number | null;
  readonly metrics: MetricSummary | null;
  readonly normalizedMase: number | null;
}

/** Evaluates candidate plans on the validation run only. */
export interface AgentPlanEvaluator {
  evaluate(plan: AdvisorPlan): AgentPlanEvaluation;
}

/**
 * Create a plan evaluator backed by a validation/backtest run.  The run and
 * series must be validation windows (not the target series), so scoring the
 * candidate plan stays label-free with respect to the forecast horizon.
 */
export function createAgentPlanEvaluator(
  run: OrchestrationRunResult,
  series: readonly OrchestrationSeries[],
  metric: AdvisorMetric = 'wql',
): AgentPlanEvaluator {
  return {
    evaluate(plan: AdvisorPlan): AgentPlanEvaluation {
      const application = applyAdvisorPlan({
        plan,
        forecastsByModel: run.forecasts,
        series,
      });
      const metrics = scoreOrchestrationForecasts(series, application.forecasts);
      const normalizedMase = normalizedMaseForForecasts(series, application.forecasts);
      const raw = metrics ? metrics[metric] : Number.NaN;
      return {
        metric,
        value: Number.isFinite(raw) ? raw : null,
        metrics,
        normalizedMase,
      };
    },
  };
}

// ---------------------------------------------------------------------------
// Candidate registry
// ---------------------------------------------------------------------------

/** One candidate plan registered by the `evaluate_candidate` tool. */
export interface AgentCandidate {
  readonly id: string;
  readonly label: string;
  readonly plan: AdvisorPlan;
  readonly evaluation: AgentPlanEvaluation | null;
}

/** Per-run candidate registry shared by tools, policy and `submit_plan`. */
export interface AgentCandidateStore {
  register(
    id: string,
    label: string,
    plan: AdvisorPlan,
    evaluation: AgentPlanEvaluation | null,
  ): AgentCandidate;
  get(id: string): AgentCandidate | undefined;
  list(): readonly AgentCandidate[];
}

class CandidateStore implements AgentCandidateStore {
  private readonly entries = new Map<string, AgentCandidate>();
  private suffix = 1;

  register(
    id: string,
    label: string,
    plan: AdvisorPlan,
    evaluation: AgentPlanEvaluation | null,
  ): AgentCandidate {
    const base = id.length > 0 ? id : 'candidate';
    let unique = base;
    while (this.entries.has(unique)) {
      this.suffix += 1;
      unique = `${base}-${this.suffix}`;
    }
    const candidate: AgentCandidate = { id: unique, label, plan, evaluation };
    this.entries.set(unique, candidate);
    return candidate;
  }

  get(id: string): AgentCandidate | undefined {
    return this.entries.get(id);
  }

  list(): readonly AgentCandidate[] {
    return [...this.entries.values()];
  }
}

// ---------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------

/** Tool catalog entry exposed to policies and LLM prompts. */
export interface AgentToolInfo {
  readonly name: string;
  readonly description: string;
}

/** Result returned by an {@link AgentTool}. */
export interface AgentToolResult {
  /** Bounded human/LLM-readable observation. */
  readonly content: string;
  /** Optional structured payload for deterministic policies. */
  readonly data?: unknown;
}

/** Context handed to every tool execution. */
export interface AgentToolContext {
  readonly input: AgentEvidence;
  readonly metric: AdvisorMetric;
  readonly evaluator?: AgentPlanEvaluator;
  readonly candidates: AgentCandidateStore;
}

/** Generic tool contract for the agentic advisor. */
export interface AgentTool {
  readonly name: string;
  readonly description: string;
  execute(
    args: Readonly<Record<string, unknown>>,
    context: AgentToolContext,
  ): Promise<AgentToolResult> | AgentToolResult;
}

function rankModels(
  metrics: Readonly<Record<string, MetricSummary>>,
  modelNames: readonly string[],
  metric: AdvisorMetric,
): Array<{ model: string; value: number }> {
  const ranked: Array<{ model: string; value: number; order: number }> = [];
  let order = 0;
  for (const name of new Set(modelNames)) {
    const summary = metrics[name];
    if (!summary) continue;
    const value = summary[metric];
    if (!Number.isFinite(value)) continue;
    ranked.push({ model: name, value, order });
    order += 1;
  }
  ranked.sort((a, b) => a.value - b.value || a.order - b.order);
  return ranked.map(({ model, value }) => ({ model, value }));
}

function groupConfidence(ranked: readonly { model: string; value: number }[]): number {
  const best = ranked[0];
  if (!best) return 0;
  const runnerUp = ranked[1]?.value ?? null;
  if (runnerUp === null || !(runnerUp > 0)) return 1;
  return Math.max(0, Math.min(1, (runnerUp - best.value) / runnerUp));
}

function defaultModelFor(evidence: AgentEvidence, metric: AdvisorMetric): string {
  const ranked = rankModels(evidence.overall, evidence.modelNames, metric);
  return ranked[0]?.model ?? evidence.modelNames[0] ?? '';
}

function requireString(args: Readonly<Record<string, unknown>>, key: string): string {
  const value = args[key];
  if (typeof value !== 'string' || value.length === 0) {
    throw new ConfigValidationError(`Tool argument "${key}" must be a non-empty string.`);
  }
  return value;
}

function optionalNumber(
  args: Readonly<Record<string, unknown>>,
  key: string,
  fallback: number,
): number {
  const value = args[key];
  if (value === undefined) return fallback;
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new ConfigValidationError(`Tool argument "${key}" must be a finite number.`);
  }
  return value;
}

function optionalInteger(
  args: Readonly<Record<string, unknown>>,
  key: string,
  fallback: number,
): number {
  const value = optionalNumber(args, key, fallback);
  if (!Number.isInteger(value)) {
    throw new ConfigValidationError(`Tool argument "${key}" must be an integer.`);
  }
  return value;
}

function mulberry32(seed: number): () => number {
  let state = seed;
  return () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sanitizeId(value: string): string {
  return value.replace(/[^a-zA-Z0-9_.-]+/g, '_').replace(/^_+|_+$/g, '');
}

interface BootstrapGroupResult {
  readonly groupId: string;
  readonly winner: string;
  readonly margin: number;
  readonly delta: number;
  readonly ciLow: number;
  readonly ciHigh: number;
  readonly probability: number;
  readonly windows: number;
  readonly significant: boolean;
}

const modelOverviewTool: AgentTool = {
  name: 'model_overview',
  description:
    'Return the overall validation metric per candidate model and the default (best) model.',
  execute(_args, context) {
    const ranked = rankModels(context.input.overall, context.input.modelNames, context.metric);
    const defaultModel = ranked[0]?.model ?? context.input.modelNames[0] ?? '';
    const content =
      ranked.length === 0
        ? `No finite overall ${context.metric} metrics; candidates: ${context.input.modelNames.join(', ')}.`
        : `Overall ${context.metric}: ${ranked
            .map((entry) => `${entry.model}=${entry.value.toFixed(6)}`)
            .join(', ')}; default=${defaultModel}.`;
    return {
      content,
      data: { defaultModel, ranking: ranked, overall: context.input.overall },
    };
  },
};

const listGroupsTool: AgentTool = {
  name: 'list_groups',
  description: 'List series groups (configuration ids) with their series counts and profiles.',
  execute(_args, context) {
    const groups = context.input.groups.map((group) => ({
      id: group.id,
      seriesCount: group.seriesCount,
      frequency: group.profile.frequency,
      historyLength: group.profile.historyLength,
      volatility: group.profile.volatility,
    }));
    const content =
      groups.length === 0
        ? 'No groups available.'
        : `${groups.length} groups: ${groups.map((group) => `${group.id}(${group.seriesCount})`).join(', ')}.`;
    return { content, data: { groups } };
  },
};

const groupMetricsTool: AgentTool = {
  name: 'group_metrics',
  description:
    'Return per-model validation metrics, ranking and selection confidence for one group (argument: groupId).',
  execute(args, context) {
    const groupId = requireString(args, 'groupId');
    const group = context.input.groups.find((entry) => entry.id === groupId);
    if (!group) {
      throw new ConfigValidationError(`Unknown group "${groupId}".`);
    }
    const ranked = rankModels(group.metrics, context.input.modelNames, context.metric);
    const confidence = groupConfidence(ranked);
    const best = ranked[0];
    const content = best
      ? `Group ${groupId} (${group.seriesCount} series, ${context.metric}): ${ranked
          .map((entry) => `${entry.model}=${entry.value.toFixed(6)}`)
          .join(', ')}; winner=${best.model}, confidence=${confidence.toFixed(4)}.`
      : `Group ${groupId}: no finite metrics.`;
    return {
      content,
      data: {
        groupId,
        seriesCount: group.seriesCount,
        ranked,
        winner: best?.model ?? null,
        confidence,
        profile: group.profile,
      },
    };
  },
};

const bootstrapMarginsTool: AgentTool = {
  name: 'bootstrap_margins',
  description:
    'Screen each group winner against the default model with a paired bootstrap over validation windows (arguments: samples, confidence, seed).',
  execute(args, context) {
    const samples = optionalInteger(args, 'samples', 200);
    if (samples < 1) {
      throw new ConfigValidationError('Tool argument "samples" must be a positive integer.');
    }
    const confidence = optionalNumber(args, 'confidence', 0.95);
    if (!(confidence > 0 && confidence < 1)) {
      throw new ConfigValidationError('Tool argument "confidence" must lie in (0, 1).');
    }
    const seed = optionalInteger(args, 'seed', 1);
    if (seed < 0) {
      throw new ConfigValidationError('Tool argument "seed" must be a non-negative integer.');
    }
    const windows = context.input.windows ?? [];
    if (windows.length === 0) {
      return {
        content:
          'No per-window validation losses are available; use model_overview and group_metrics instead.',
        data: { available: false, defaultModel: null, groups: [], significantGroups: [] },
      };
    }
    const defaultModel = defaultModelFor(context.input, context.metric);
    const results: BootstrapGroupResult[] = [];
    const tail = (1 - confidence) / 2;
    context.input.groups.forEach((group: AdvisorGroupEvidence, groupIndex: number) => {
      const ranked = rankModels(group.metrics, context.input.modelNames, context.metric);
      const winner = ranked[0]?.model;
      if (!winner) return;
      const margin = groupConfidence(ranked);
      if (winner === defaultModel) {
        results.push({
          groupId: group.id,
          winner,
          margin,
          delta: 0,
          ciLow: 0,
          ciHigh: 0,
          probability: 1,
          windows: windows.filter((entry) => entry.groupId === group.id).length,
          significant: true,
        });
        return;
      }
      const diffs: number[] = [];
      for (const entry of windows) {
        if (entry.groupId !== group.id) continue;
        const winnerLoss = entry.losses[winner];
        const defaultLoss = entry.losses[defaultModel];
        if (
          typeof winnerLoss === 'number' &&
          Number.isFinite(winnerLoss) &&
          typeof defaultLoss === 'number' &&
          Number.isFinite(defaultLoss)
        ) {
          diffs.push(winnerLoss - defaultLoss);
        }
      }
      if (diffs.length === 0) {
        results.push({
          groupId: group.id,
          winner,
          margin,
          delta: Number.NaN,
          ciLow: Number.NaN,
          ciHigh: Number.NaN,
          probability: Number.NaN,
          windows: 0,
          significant: false,
        });
        return;
      }
      const rand = mulberry32((0x9e3779b9 ^ (seed * 131 + groupIndex * 2654435761)) >>> 0);
      const means: number[] = [];
      for (let r = 0; r < samples; r++) {
        let sum = 0;
        for (let i = 0; i < diffs.length; i++) {
          sum += diffs[Math.floor(rand() * diffs.length)]!;
        }
        means.push(sum / diffs.length);
      }
      means.sort((a, b) => a - b);
      const loIndex = Math.max(0, Math.min(means.length - 1, Math.floor(tail * means.length)));
      const hiIndex = Math.max(
        0,
        Math.min(means.length - 1, Math.floor((1 - tail) * means.length)),
      );
      const delta = diffs.reduce((sum, value) => sum + value, 0) / diffs.length;
      results.push({
        groupId: group.id,
        winner,
        margin,
        delta,
        ciLow: means[loIndex]!,
        ciHigh: means[hiIndex]!,
        probability: means.filter((mean) => mean < 0).length / means.length,
        windows: diffs.length,
        significant: means[hiIndex]! < 0,
      });
    });
    const significantGroups = results
      .filter((entry) => entry.significant && entry.winner !== defaultModel)
      .map((entry) => entry.groupId);
    const content =
      `Paired bootstrap (${samples} resamples, ${(confidence * 100).toFixed(0)}%): ` +
      `${significantGroups.length}/${results.length} groups significantly prefer a non-default model ` +
      `(default=${defaultModel}); significant=[${significantGroups.join(', ')}].`;
    return {
      content,
      data: {
        available: true,
        defaultModel,
        samples,
        confidence,
        groups: results,
        significantGroups,
      },
    };
  },
};

interface CandidateToolArgs {
  readonly policy: 'select' | 'blend';
  readonly gate: number;
  readonly temperature: number;
  readonly topK: number;
  readonly onlyGroups?: readonly string[];
  readonly defaultModel?: string;
}

function parseCandidateArgs(
  args: Readonly<Record<string, unknown>>,
  context: AgentToolContext,
): CandidateToolArgs {
  const rawPolicy = args.policy;
  const policy = rawPolicy === undefined ? 'select' : rawPolicy;
  if (policy !== 'select' && policy !== 'blend') {
    throw new ConfigValidationError(
      `Tool argument "policy" must be "select" or "blend", got ${JSON.stringify(rawPolicy)}.`,
    );
  }
  const gate = optionalNumber(args, 'gate', 0);
  if (gate < 0 || gate > 1) {
    throw new ConfigValidationError('Tool argument "gate" must lie in [0, 1].');
  }
  const temperature = optionalNumber(args, 'temperature', 0.2);
  if (!(temperature > 0)) {
    throw new ConfigValidationError('Tool argument "temperature" must be a positive number.');
  }
  const topK = optionalInteger(args, 'topK', 3);
  if (topK < 1) {
    throw new ConfigValidationError('Tool argument "topK" must be a positive integer.');
  }
  let onlyGroups: string[] | undefined;
  if (args.onlyGroups !== undefined) {
    if (
      !Array.isArray(args.onlyGroups) ||
      args.onlyGroups.some((item) => typeof item !== 'string')
    ) {
      throw new ConfigValidationError('Tool argument "onlyGroups" must be an array of group ids.');
    }
    const known = new Set(context.input.groups.map((group) => group.id));
    onlyGroups = [...new Set(args.onlyGroups as string[])];
    for (const groupId of onlyGroups) {
      if (!known.has(groupId)) {
        throw new ConfigValidationError(
          `Tool argument "onlyGroups" references unknown group "${groupId}".`,
        );
      }
    }
  }
  let defaultModel: string | undefined;
  if (args.defaultModel !== undefined) {
    if (
      typeof args.defaultModel !== 'string' ||
      !context.input.modelNames.includes(args.defaultModel)
    ) {
      throw new ConfigValidationError(
        `Tool argument "defaultModel" must be one of the candidate models, got ${JSON.stringify(args.defaultModel)}.`,
      );
    }
    defaultModel = args.defaultModel;
  }
  return {
    policy,
    gate,
    temperature,
    topK,
    ...(onlyGroups !== undefined ? { onlyGroups } : {}),
    ...(defaultModel !== undefined ? { defaultModel } : {}),
  };
}

const evaluateCandidateTool: AgentTool = {
  name: 'evaluate_candidate',
  description:
    'Build and register a candidate plan and, when a validation evaluator is available, score it (arguments: policy, gate, temperature, topK, onlyGroups, defaultModel).',
  execute(args, context) {
    const parsed = parseCandidateArgs(args, context);
    let plan = heuristicAdvisorPlan(context.input, context.metric, {
      ...(parsed.policy === 'blend'
        ? { policy: 'blend', temperature: parsed.temperature, topK: parsed.topK }
        : {}),
      ...(parsed.gate > 0 ? { minConfidence: parsed.gate } : {}),
    });
    if (parsed.onlyGroups !== undefined) {
      const allowed = new Set(parsed.onlyGroups);
      plan = {
        ...plan,
        decisions: plan.decisions.map((decision) =>
          decision.mode !== 'default' && !allowed.has(decision.groupId!)
            ? {
                groupId: decision.groupId,
                mode: 'default' as const,
                confidence: decision.confidence,
                rationale: 'not in onlyGroups; inherit default',
              }
            : decision,
        ),
      };
    }
    if (parsed.defaultModel !== undefined) {
      plan = { ...plan, defaultModel: parsed.defaultModel };
    }
    const parts: string[] = [
      parsed.policy,
      ...(parsed.gate > 0 ? [`gate=${parsed.gate}`] : []),
      ...(parsed.policy === 'blend' ? [`T=${parsed.temperature}`, `K=${parsed.topK}`] : []),
      ...(parsed.onlyGroups !== undefined ? [`groups=${parsed.onlyGroups.length}`] : []),
      ...(parsed.defaultModel !== undefined ? [`default=${parsed.defaultModel}`] : []),
    ];
    const label = parts.join(' ');
    const id = sanitizeId(parts.join('-'));
    const evaluation = context.evaluator ? context.evaluator.evaluate(plan) : null;
    const candidate = context.candidates.register(id, label, plan, evaluation);
    const defaultDecisions = plan.decisions.filter(
      (decision) => decision.mode === 'default',
    ).length;
    let content: string;
    if (evaluation && evaluation.value !== null && evaluation.metrics) {
      content =
        `${label} -> validation ${context.metric}=${evaluation.value.toFixed(6)}, ` +
        `wql=${evaluation.metrics.wql.toFixed(4)}, ` +
        `normMASE=${evaluation.normalizedMase !== null ? evaluation.normalizedMase.toFixed(4) : 'n/a'}, ` +
        `mae=${evaluation.metrics.mae.toFixed(2)}, decisions=${plan.decisions.length} ` +
        `(default ${defaultDecisions}); candidateId=${candidate.id}.`;
    } else {
      content =
        `${label}: ${plan.decisions.length} decisions (default ${defaultDecisions}); ` +
        `no validation evaluator available; candidateId=${candidate.id}.`;
    }
    return {
      content,
      data: {
        candidateId: candidate.id,
        label,
        available: evaluation !== null && evaluation.value !== null,
        value: evaluation?.value ?? null,
        metrics: evaluation?.metrics ?? null,
        normalizedMase: evaluation?.normalizedMase ?? null,
        decisions: plan.decisions.length,
        defaultDecisions,
      },
    };
  },
};

/** Built-in CPU tools registered by {@link AgenticAdvisor} unless overridden. */
export const DEFAULT_AGENT_TOOLS: readonly AgentTool[] = [
  modelOverviewTool,
  listGroupsTool,
  groupMetricsTool,
  bootstrapMarginsTool,
  evaluateCandidateTool,
];

// ---------------------------------------------------------------------------
// Policy contract
// ---------------------------------------------------------------------------

/** One tool execution recorded by the loop. */
export interface AgentObservation {
  readonly step: number;
  readonly tool: string;
  readonly arguments: Readonly<Record<string, unknown>>;
  readonly content: string;
  readonly data?: unknown;
  readonly error?: string;
}

/** Context handed to the policy on every loop iteration. */
export interface AgentPolicyContext {
  readonly input: AgentEvidence;
  readonly metric: AdvisorMetric;
  readonly tools: readonly AgentToolInfo[];
  readonly observations: readonly AgentObservation[];
  readonly candidates: readonly AgentCandidate[];
  readonly step: number;
  readonly maxSteps: number;
}

/** One action chosen by a policy: call a tool or `submit_plan`. */
export interface AgentStep {
  readonly tool: string;
  readonly arguments?: Readonly<Record<string, unknown>>;
}

/** Policy contract for the bounded agentic loop. */
export type AgentPolicy = (context: AgentPolicyContext) => Promise<AgentStep> | AgentStep;

/** Options for {@link createDeterministicAgentPolicy}. */
export interface DeterministicAgentPolicyOptions {
  /** Confidence gate evaluated as a candidate (default 0.05, 0 disables the candidate). */
  readonly gate?: number;
  /** Softmax temperature for the blend candidate (default 0.2). */
  readonly blendTemperature?: number;
  /** Top-K for the blend candidate (default 3). */
  readonly blendTopK?: number;
  /** Bootstrap resamples used to screen group winners (default 200). */
  readonly bootstrapSamples?: number;
  /** Bootstrap confidence level in (0, 1) (default 0.95). */
  readonly bootstrapConfidence?: number;
  /** Bootstrap RNG seed (default 1). */
  readonly bootstrapSeed?: number;
}

function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
  if (value && typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>)
      .filter(([, entry]) => entry !== undefined)
      .sort(([a], [b]) => a.localeCompare(b));
    return `{${entries.map(([key, entry]) => `${JSON.stringify(key)}:${canonicalJson(entry)}`).join(',')}}`;
  }
  return JSON.stringify(value ?? null);
}

function sameArguments(
  actual: Readonly<Record<string, unknown>>,
  expected: Readonly<Record<string, unknown>>,
): boolean {
  return canonicalJson(actual) === canonicalJson(expected);
}

/**
 * Deterministic offline agent policy.
 *
 * The loop is evidence-driven rather than step-indexed: it calls
 * `model_overview`, then `bootstrap_margins`, then evaluates each planned
 * candidate exactly once (baseline selection, gated selection,
 * significance-gated selection, softmax blend, gated blend).  Once every
 * candidate has an observation it submits the candidate with the lowest
 * validation objective, preferring the earliest registered candidate on ties.
 */
export function createDeterministicAgentPolicy(
  options: DeterministicAgentPolicyOptions = {},
): AgentPolicy {
  const gate = options.gate ?? 0.05;
  if (!Number.isFinite(gate) || gate < 0 || gate > 1) {
    throw new ConfigValidationError(
      `Deterministic agent gate must be a number in [0, 1], got ${String(options.gate)}.`,
    );
  }
  const blendTemperature = options.blendTemperature ?? 0.2;
  if (!Number.isFinite(blendTemperature) || blendTemperature <= 0) {
    throw new ConfigValidationError(
      `Deterministic agent blendTemperature must be positive, got ${String(options.blendTemperature)}.`,
    );
  }
  const blendTopK = options.blendTopK ?? 3;
  if (!Number.isInteger(blendTopK) || blendTopK < 1) {
    throw new ConfigValidationError(
      `Deterministic agent blendTopK must be a positive integer, got ${String(options.blendTopK)}.`,
    );
  }
  const bootstrapSamples = options.bootstrapSamples ?? 200;
  if (!Number.isInteger(bootstrapSamples) || bootstrapSamples < 1) {
    throw new ConfigValidationError(
      `Deterministic agent bootstrapSamples must be a positive integer, got ${String(options.bootstrapSamples)}.`,
    );
  }
  const bootstrapConfidence = options.bootstrapConfidence ?? 0.95;
  if (!(bootstrapConfidence > 0 && bootstrapConfidence < 1)) {
    throw new ConfigValidationError(
      `Deterministic agent bootstrapConfidence must lie in (0, 1), got ${String(options.bootstrapConfidence)}.`,
    );
  }
  const bootstrapSeed = options.bootstrapSeed ?? 1;
  if (!Number.isInteger(bootstrapSeed) || bootstrapSeed < 0) {
    throw new ConfigValidationError(
      `Deterministic agent bootstrapSeed must be a non-negative integer, got ${String(options.bootstrapSeed)}.`,
    );
  }

  return (context: AgentPolicyContext): AgentStep => {
    const observations = context.observations;
    const hasObservation = (tool: string): boolean =>
      observations.some((entry) => entry.tool === tool);
    if (!hasObservation('model_overview')) {
      return { tool: 'model_overview', arguments: {} };
    }
    if (!hasObservation('bootstrap_margins')) {
      return {
        tool: 'bootstrap_margins',
        arguments: {
          samples: bootstrapSamples,
          confidence: bootstrapConfidence,
          seed: bootstrapSeed,
        },
      };
    }
    const bootstrapObservation = observations.find(
      (entry) => entry.tool === 'bootstrap_margins' && !entry.error,
    );
    const bootstrapData = bootstrapObservation?.data as
      | { readonly available?: boolean; readonly significantGroups?: readonly string[] }
      | undefined;
    const significantGroups =
      bootstrapData?.available && Array.isArray(bootstrapData.significantGroups)
        ? bootstrapData.significantGroups
        : [];

    const planned: Array<Readonly<Record<string, unknown>>> = [{ policy: 'select' }];
    if (gate > 0) planned.push({ policy: 'select', gate });
    if (significantGroups.length > 0) {
      planned.push({ policy: 'select', onlyGroups: significantGroups });
    }
    planned.push({ policy: 'blend', temperature: blendTemperature, topK: blendTopK });
    if (gate > 0) {
      planned.push({
        policy: 'blend',
        gate,
        temperature: blendTemperature,
        topK: blendTopK,
      });
    }
    for (const args of planned) {
      const attempted = observations.some(
        (entry) => entry.tool === 'evaluate_candidate' && sameArguments(entry.arguments, args),
      );
      if (!attempted) return { tool: 'evaluate_candidate', arguments: args };
    }

    const scored = context.candidates.filter(
      (candidate) =>
        candidate.evaluation !== null &&
        candidate.evaluation.value !== null &&
        Number.isFinite(candidate.evaluation.value),
    );
    if (scored.length > 0) {
      let best = scored[0]!;
      for (const candidate of scored.slice(1)) {
        if (candidate.evaluation!.value! < best.evaluation!.value!) best = candidate;
      }
      const value = best.evaluation!.value!;
      const normalizedMase = best.evaluation!.normalizedMase;
      return {
        tool: 'submit_plan',
        arguments: {
          candidateId: best.id,
          rationale:
            `agentic deterministic: ${best.label} (validation ${context.metric}=${value.toFixed(6)}` +
            `${normalizedMase !== null ? `, normMASE=${normalizedMase.toFixed(4)}` : ''}; ` +
            `${scored.length}/${context.candidates.length} candidates scored, ` +
            `bootstrap significant groups=${significantGroups.length})`,
        },
      };
    }
    // No evaluator scores: prefer the significance-gated candidate, then the
    // gated selection, then the baseline selection.
    const byLabel = (needle: string): AgentCandidate | undefined =>
      context.candidates.find((candidate) => candidate.label.includes(needle));
    const fallbackCandidate = byLabel('groups=') ?? byLabel('gate=') ?? context.candidates[0];
    if (fallbackCandidate) {
      return {
        tool: 'submit_plan',
        arguments: {
          candidateId: fallbackCandidate.id,
          rationale:
            `agentic deterministic (no validation evaluator): ${fallbackCandidate.label}; ` +
            `bootstrap significant groups=${significantGroups.length}`,
        },
      };
    }
    const plan = heuristicAdvisorPlan(context.input, context.metric);
    return {
      tool: 'submit_plan',
      arguments: {
        plan: {
          defaultModel: plan.defaultModel,
          decisions: plan.decisions,
          rationale: `${plan.rationale} (agentic fallback: no candidates evaluated)`,
        },
      },
    };
  };
}

// ---------------------------------------------------------------------------
// LLM policy
// ---------------------------------------------------------------------------

/** Options for {@link createLlmAgentPolicy}. */
export interface LlmAgentPolicyOptions {
  /** Optional system prompt override; `{{tools}}` is replaced by the tool catalog. */
  readonly systemPrompt?: string;
  /** Optional full prompt builder override. */
  readonly buildPrompt?: (context: AgentPolicyContext) => readonly AdvisorChatMessage[];
}

const AGENT_SYSTEM_PROMPT = [
  'You are a time-series forecasting routing agent.',
  'You act in a bounded loop: each turn call exactly one tool and wait for its observation.',
  'Reply with one compact JSON object and nothing else: {"tool":"<tool name>","arguments":{...}}.',
  'Use the tools to gather evidence before deciding. Never invent model names or group ids.',
  'evaluate_candidate arguments: policy is "select" or "blend"; gate is a number in [0, 1] (0 disables gating);',
  'onlyGroups is an array of group ids; temperature must be positive; topK must be a positive integer.',
  'A high gate such as 0.9 gates almost every group back to the default model; only use a gate when',
  'bootstrap_margins or group_metrics justify it.',
  'Before submit_plan, evaluate the baseline candidate {"policy":"select"} and prefer the candidate with the',
  'lowest validation objective reported in the observations.',
  'Finish by calling submit_plan with {"candidateId":"<id>"} or {"plan":{...},"rationale":"..."}.',
  'Available tools:',
  '{{tools}}',
  '- submit_plan: Submit the final routing plan; arguments: {"candidateId": string} or {"plan": object, "rationale": string}.',
].join('\n');

function defaultAgentPrompt(context: AgentPolicyContext): readonly AdvisorChatMessage[] {
  const catalog = context.tools.map((tool) => `- ${tool.name}: ${tool.description}`).join('\n');
  const summary = {
    metric: context.metric,
    models: context.input.modelNames,
    overall: context.input.overall,
    groups: context.input.groups.map((group) => ({
      id: group.id,
      seriesCount: group.seriesCount,
    })),
    candidates: context.candidates.map((candidate) => ({
      id: candidate.id,
      label: candidate.label,
      value: candidate.evaluation?.value ?? null,
      normalizedMase: candidate.evaluation?.normalizedMase ?? null,
    })),
    step: context.step,
    maxSteps: context.maxSteps,
  };
  const messages: AdvisorChatMessage[] = [
    { role: 'system', content: AGENT_SYSTEM_PROMPT.replace('{{tools}}', catalog) },
    { role: 'user', content: JSON.stringify(summary) },
  ];
  for (const observation of context.observations) {
    messages.push({
      role: 'assistant',
      content: JSON.stringify({ tool: observation.tool, arguments: observation.arguments }),
    });
    messages.push({
      role: 'user',
      content: observation.error
        ? `Observation (${observation.tool}) failed: ${observation.error}`
        : `Observation (${observation.tool}): ${observation.content}`,
    });
  }
  return messages;
}

/**
 * LLM-driven ReAct policy: the model chooses one tool call per turn and must
 * finish with `submit_plan`.  It reuses the provider-agnostic
 * {@link AdvisorLlmClient}, so any OpenAI-compatible provider works.
 *
 * @throws {ConfigValidationError} when the client has no `complete()` method.
 */
export function createLlmAgentPolicy(
  client: AdvisorLlmClient,
  options: LlmAgentPolicyOptions = {},
): AgentPolicy {
  if (!client || typeof client.complete !== 'function') {
    throw new ConfigValidationError('createLlmAgentPolicy requires a client with complete().');
  }
  const systemPrompt = options.systemPrompt;
  return async (context: AgentPolicyContext): Promise<AgentStep> => {
    let messages: readonly AdvisorChatMessage[];
    if (options.buildPrompt) {
      messages = options.buildPrompt(context);
    } else if (systemPrompt !== undefined) {
      const catalog = context.tools.map((tool) => `- ${tool.name}: ${tool.description}`).join('\n');
      messages = defaultAgentPrompt(context).map((message) =>
        message.role === 'system'
          ? { ...message, content: systemPrompt.replace('{{tools}}', catalog) }
          : message,
      );
    } else {
      messages = defaultAgentPrompt(context);
    }
    const content = await client.complete(messages);
    const raw = parseJsonObjectCandidate(content);
    if (raw === undefined) {
      const snippet = content.replace(/\s+/g, ' ').trim();
      const bounded = snippet.length > 200 ? `${snippet.slice(0, 200)}…` : snippet;
      throw new LlmAdvisorError(
        bounded.length > 0
          ? `Agent action is not valid JSON: ${bounded}`
          : 'Agent action is not valid JSON.',
      );
    }
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
      throw new LlmAdvisorError('Agent action must be a JSON object.');
    }
    const record = raw as Record<string, unknown>;
    if (typeof record.tool !== 'string' || record.tool.length === 0) {
      throw new LlmAdvisorError('Agent action requires a non-empty "tool" string.');
    }
    let args: Record<string, unknown> = {};
    if (record.arguments !== undefined) {
      if (
        !record.arguments ||
        typeof record.arguments !== 'object' ||
        Array.isArray(record.arguments)
      ) {
        throw new LlmAdvisorError('Agent action "arguments" must be a JSON object.');
      }
      args = record.arguments as Record<string, unknown>;
    }
    return { tool: record.tool, arguments: args };
  };
}

// ---------------------------------------------------------------------------
// Advisor
// ---------------------------------------------------------------------------

/** Options for {@link AgenticAdvisor}. */
export interface AgenticAdvisorOptions {
  /** Metric used when neither the call nor the input specifies one. */
  readonly metric?: AdvisorMetric;
  /** Policy driving the loop (default: deterministic CPU policy). */
  readonly policy?: AgentPolicy;
  /** Additional tools; entries with a built-in name replace the built-in tool. */
  readonly tools?: readonly AgentTool[];
  /** Maximum loop iterations including the final `submit_plan` (default 8). */
  readonly maxSteps?: number;
  /** Optional validation evaluator; otherwise derived from the recommendation context. */
  readonly evaluator?: AgentPlanEvaluator;
  /** Heuristic options used by the fallback plan. */
  readonly fallback?: HeuristicAdvisorOptions;
  /** Fall back to the heuristic on any policy/tool-loop failure (default true). */
  readonly allowFallback?: boolean;
  /** Maximum stored rationale length (default 500). */
  readonly maxRationaleLength?: number;
  /** Maximum observation length passed to the policy (default 4000). */
  readonly maxObservationLength?: number;
  /** Maximum observation length stored in the plan trace (default 300). */
  readonly maxTraceLength?: number;
  /** Advisor identifier stored in the plan (default `agentic-v1`). */
  readonly model?: string;
}

function truncateText(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max)}…` : text;
}

type SubmitResult =
  | { readonly ok: true; readonly plan: AdvisorPlan; readonly rationale: string }
  | { readonly ok: false; readonly error: string };

function resolveSubmittedPlan(
  args: Readonly<Record<string, unknown>>,
  store: AgentCandidateStore,
  evidence: AgentEvidence,
  metric: AdvisorMetric,
  maxRationaleLength: number,
): SubmitResult {
  const rationaleArg =
    typeof args.rationale === 'string' && args.rationale.length > 0 ? args.rationale : undefined;
  if (args.candidateId !== undefined) {
    if (typeof args.candidateId !== 'string' || args.candidateId.length === 0) {
      return { ok: false, error: 'submit_plan "candidateId" must be a non-empty string.' };
    }
    const candidate = store.get(args.candidateId);
    if (!candidate) {
      const available = store
        .list()
        .map((entry) => entry.id)
        .join(', ');
      return {
        ok: false,
        error: `Unknown candidateId "${args.candidateId}". Available candidates: ${available || '(none)'}.`,
      };
    }
    return {
      ok: true,
      plan: candidate.plan,
      rationale: rationaleArg ?? candidate.plan.rationale,
    };
  }
  if (args.plan !== undefined) {
    if (!args.plan || typeof args.plan !== 'object' || Array.isArray(args.plan)) {
      return { ok: false, error: 'submit_plan "plan" must be a JSON object.' };
    }
    try {
      const parsed = parseAdvisorPlan(
        JSON.stringify(args.plan),
        {
          modelNames: evidence.modelNames,
          groupIds: evidence.groups.map((group) => group.id),
          metric,
          defaultModel: defaultModelFor(evidence, metric),
          maxRationaleLength,
        },
        'agentic-submitted',
      );
      const plan: AdvisorPlan = {
        ...parsed,
        source: 'agentic',
        metric,
        rationale: parsed.rationale,
      };
      return {
        ok: true,
        plan,
        rationale: rationaleArg ?? plan.rationale,
      };
    } catch (error) {
      return { ok: false, error: errorMessage(error) };
    }
  }
  return { ok: false, error: 'submit_plan requires "candidateId" or "plan".' };
}

/**
 * Bounded tool-using advisor implementing the generic {@link ForecastAdvisor}
 * contract.  The default policy runs offline on CPU; an LLM policy or custom
 * tools can be injected by hosts.
 */
export class AgenticAdvisor implements ForecastAdvisor {
  private readonly options: AgenticAdvisorOptions;
  private readonly policy: AgentPolicy;
  private readonly tools: ReadonlyMap<string, AgentTool>;
  private readonly maxSteps: number;
  private readonly maxRationaleLength: number;
  private readonly maxObservationLength: number;
  private readonly maxTraceLength: number;

  constructor(options: AgenticAdvisorOptions = {}) {
    const policy = options.policy ?? createDeterministicAgentPolicy();
    if (typeof policy !== 'function') {
      throw new ConfigValidationError('AgenticAdvisor policy must be a function.');
    }
    const maxSteps = options.maxSteps ?? 8;
    if (!Number.isInteger(maxSteps) || maxSteps < 1) {
      throw new ConfigValidationError(
        `AgenticAdvisor maxSteps must be a positive integer, got ${String(options.maxSteps)}.`,
      );
    }
    const maxRationaleLength = options.maxRationaleLength ?? 500;
    if (!Number.isInteger(maxRationaleLength) || maxRationaleLength < 1) {
      throw new ConfigValidationError(
        `AgenticAdvisor maxRationaleLength must be a positive integer, got ${String(options.maxRationaleLength)}.`,
      );
    }
    const maxObservationLength = options.maxObservationLength ?? 4000;
    if (!Number.isInteger(maxObservationLength) || maxObservationLength < 1) {
      throw new ConfigValidationError(
        `AgenticAdvisor maxObservationLength must be a positive integer, got ${String(options.maxObservationLength)}.`,
      );
    }
    const maxTraceLength = options.maxTraceLength ?? 300;
    if (!Number.isInteger(maxTraceLength) || maxTraceLength < 1) {
      throw new ConfigValidationError(
        `AgenticAdvisor maxTraceLength must be a positive integer, got ${String(options.maxTraceLength)}.`,
      );
    }
    const tools = new Map<string, AgentTool>();
    for (const tool of DEFAULT_AGENT_TOOLS) tools.set(tool.name, tool);
    if (options.tools !== undefined) {
      if (!Array.isArray(options.tools)) {
        throw new ConfigValidationError('AgenticAdvisor tools must be an array.');
      }
      for (const tool of options.tools) {
        if (!tool || typeof tool.name !== 'string' || tool.name.length === 0) {
          throw new ConfigValidationError('Each agent tool requires a non-empty name.');
        }
        if (typeof tool.execute !== 'function') {
          throw new ConfigValidationError(
            `Agent tool "${tool.name}" requires an execute() function.`,
          );
        }
        if (tool.name === 'submit_plan') {
          throw new ConfigValidationError('Agent tool name "submit_plan" is reserved.');
        }
        tools.set(tool.name, tool);
      }
    }
    this.options = options;
    this.policy = policy;
    this.tools = tools;
    this.maxSteps = maxSteps;
    this.maxRationaleLength = maxRationaleLength;
    this.maxObservationLength = maxObservationLength;
    this.maxTraceLength = maxTraceLength;
  }

  /** Metric this advisor evaluates recommendations with. */
  get metric(): AdvisorMetric {
    return this.options.metric ?? 'wql';
  }

  /**
   * Run the bounded agent loop and return the submitted plan.
   *
   * @throws {AgenticAdvisorError} when the loop fails or exhausts its step
   *         budget and `allowFallback === false`.
   */
  async recommend(
    input: AdvisorInput,
    metricOverride?: AdvisorMetric,
    context?: AdvisorRecommendContext,
  ): Promise<AdvisorPlan> {
    const metric = metricOverride ?? this.options.metric ?? input.metric;
    const existing = (input as AgentEvidence).windows;
    const derivedWindows =
      existing ??
      (context?.validationRun && context.validationSeries
        ? buildAgentWindowLosses(context.validationRun, context.validationSeries, metric)
        : undefined);
    const evidence: AgentEvidence =
      derivedWindows !== undefined ? { ...input, windows: derivedWindows } : input;
    const evaluator =
      this.options.evaluator ??
      (context?.validationRun && context.validationSeries
        ? createAgentPlanEvaluator(context.validationRun, context.validationSeries, metric)
        : undefined);
    const fallback = (reason: string): AdvisorPlan => {
      const plan = heuristicAdvisorPlan(input, metric, this.options.fallback);
      return {
        ...plan,
        source: 'heuristic',
        rationale: `${plan.rationale} (agentic advisor unavailable: ${reason})`,
      };
    };
    const store = new CandidateStore();
    const toolContext: AgentToolContext = {
      input: evidence,
      metric,
      candidates: store,
      ...(evaluator !== undefined ? { evaluator } : {}),
    };
    const toolInfos: AgentToolInfo[] = [...this.tools.values()].map((tool) => ({
      name: tool.name,
      description: tool.description,
    }));
    const observations: AgentObservation[] = [];
    const trace: AdvisorTraceEntry[] = [];
    const record = (
      step: number,
      tool: string,
      args: Readonly<Record<string, unknown>>,
      content: string,
      error?: string,
      data?: unknown,
    ): void => {
      observations.push({
        step,
        tool,
        arguments: args,
        content,
        ...(data !== undefined ? { data } : {}),
        ...(error !== undefined ? { error } : {}),
      });
      trace.push({
        step,
        tool,
        arguments: args,
        content: truncateText(content, this.maxTraceLength),
        ...(error !== undefined ? { error } : {}),
      });
    };
    try {
      for (let step = 0; step < this.maxSteps; step++) {
        const policyContext: AgentPolicyContext = {
          input: evidence,
          metric,
          tools: toolInfos,
          observations,
          candidates: store.list(),
          step,
          maxSteps: this.maxSteps,
        };
        const action = await this.policy(policyContext);
        if (!action || typeof action.tool !== 'string' || action.tool.length === 0) {
          throw new AgenticAdvisorError('Agent policy must return a step with a tool name.');
        }
        const args =
          action.arguments &&
          typeof action.arguments === 'object' &&
          !Array.isArray(action.arguments)
            ? action.arguments
            : {};
        if (action.tool === 'submit_plan') {
          const submitted = resolveSubmittedPlan(
            args,
            store,
            evidence,
            metric,
            this.maxRationaleLength,
          );
          if (!submitted.ok) {
            record(step, 'submit_plan', args, submitted.error, submitted.error);
            continue;
          }
          record(step, 'submit_plan', args, submitted.rationale);
          return {
            source: 'agentic',
            metric,
            defaultModel: submitted.plan.defaultModel,
            decisions: submitted.plan.decisions,
            rationale: truncateText(submitted.rationale, this.maxRationaleLength),
            model: this.options.model ?? 'agentic-v1',
            trace,
          };
        }
        const tool = this.tools.get(action.tool);
        if (!tool) {
          const message =
            `Unknown tool "${action.tool}". Available tools: ` +
            `${[...this.tools.keys(), 'submit_plan'].join(', ')}.`;
          record(step, action.tool, args, message, message);
          continue;
        }
        try {
          const result = await tool.execute(args, toolContext);
          const content = truncateText(result.content, this.maxObservationLength);
          record(step, action.tool, args, content, undefined, result.data);
        } catch (error) {
          const message = errorMessage(error);
          record(step, action.tool, args, `Tool failed: ${message}`, message);
        }
      }
      const reason = `no plan submitted within ${this.maxSteps} steps`;
      if (this.options.allowFallback === false) {
        throw new AgenticAdvisorError(`Agentic advisor failed: ${reason}.`);
      }
      return fallback(reason);
    } catch (error) {
      if (this.options.allowFallback === false) {
        if (error instanceof AgenticAdvisorError) throw error;
        throw new AgenticAdvisorError(`Agentic advisor failed: ${errorMessage(error)}`);
      }
      return fallback(errorMessage(error));
    }
  }
}
