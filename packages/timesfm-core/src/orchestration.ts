/**
 * Multi-model forecast orchestration with offline adaptive recommendation.
 *
 * This module turns the benchmark findings of the GIFT-Eval study into a
 * reusable orchestration layer:
 *
 *   - {@link runParallelOrchestration} runs any number of named forecast
 *     models over the same series in parallel with a bounded worker pool,
 *     per-job error isolation, deterministic ordering and an optional
 *     forecast cache.
 *   - {@link buildAdvisorInput} condenses the per-window forecasts into
 *     aggregate per-group evidence (series profile + metric summary per
 *     model).  No raw labels are exposed to the advisor.
 *   - {@link heuristicAdvisorPlan} is the deterministic offline
 *     recommendation policy: it selects the lowest-loss model per group with
 *     a confidence derived from the margin to the runner-up.
 *   - {@link ForecastAdvisor} is the generic recommendation contract and
 *     {@link createForecastAdvisor} adapts a plain function into one, so hosts
 *     can inject a custom router, optimizer or remote service.
 *   - {@link createOpenAiCompatibleAdvisorClient} and
 *     {@link LlmForecastAdvisor} add an optional, provider-agnostic LLM
 *     decision layer (OpenAI-compatible `chat/completions`, e.g. DeepSeek or
 *     any local endpoint).  The client, prompt builder and plan parser are all
 *     injectable.  Credentials are read only from options or the
 *     `TIMESFM_LLM_API_KEY` environment variable and are never serialized or
 *     included in errors.  Invalid, timed-out or unreachable responses fall
 *     back to the deterministic heuristic when enabled.
 *   - {@link applyAdvisorPlan} turns an advisor plan into per-series
 *     recommended forecasts (model selection or Vincentized ensemble of the
 *     recommended weights, produced by `combineQuantileForecasts`).
 *
 * Every planning step is deterministic given the same evidence; the LLM layer
 * is optional and never required for offline operation.
 */

import { ConfigValidationError, LlmAdvisorError } from './errors.js';
import { combineQuantileForecasts, type EnsembleForecastLike } from './ensemble.js';
import {
  geometricMean,
  giftEvalBaselineForecast,
  scoreGiftEvalWindow,
  summarizeGiftEval,
  type GiftEvalForecast,
  type GiftEvalWindow,
  type GiftEvalWindowScores,
} from './benchmarks/gift-eval.js';
import { profileSeries, type SeriesProfile } from './forecast-advisor.js';
import {
  extractRouterFeatures,
  type LearnedRouterModel,
  type LearnedRouterSample,
} from './learned-router.js';

// ---------------------------------------------------------------------------
// Parallel multi-model execution
// ---------------------------------------------------------------------------

/** One series submitted to the orchestrator. */
export interface OrchestrationSeries {
  /** Unique series identifier. */
  readonly id: string;
  /** Optional group key (e.g. GIFT-Eval configuration); defaults to `default`. */
  readonly group?: string;
  /** Sampling frequency string used for seasonality-aware scoring. */
  readonly frequency: string;
  /** Observed history in chronological order (NaN marks missing values). */
  readonly history: readonly number[];
  /** Requested forecast horizon (steps). */
  readonly horizon: number;
  /** Optional future observations; when present the orchestrator scores the forecasts. */
  readonly future?: readonly number[];
}

/** One named forecasting model available to the orchestrator. */
export interface OrchestrationModel {
  /** Unique model name (e.g. `chronos-3-small`). */
  readonly name: string;
  /** Produce a point forecast and nine quantile paths (q10..q90). */
  forecast(series: OrchestrationSeries): Promise<GiftEvalForecast>;
}

/** Options for {@link runParallelOrchestration}. */
export interface OrchestrationRunOptions {
  readonly models: readonly OrchestrationModel[];
  readonly series: readonly OrchestrationSeries[];
  /** Maximum concurrently running forecast jobs (default 1). */
  readonly concurrency?: number;
  /** Optional cache keyed by `<model>\\0<seriesId>`; hits skip inference. */
  readonly cache?: Map<string, GiftEvalForecast>;
}

/** One failed forecast request. */
export interface OrchestrationRunError {
  readonly model: string;
  readonly seriesId: string;
  readonly message: string;
}

/** Aggregated GIFT-Eval metric summary. */
export interface MetricSummary {
  windows: number;
  mae: number;
  rmse: number;
  mase: number;
  wql: number;
  coverage80: number;
}

/** Per-model run summary. */
export interface ModelRunSummary {
  readonly name: string;
  /** Number of series with a forecast. */
  readonly forecasts: number;
  /** Number of failed requests (forecast or scoring). */
  readonly errors: number;
  /** Aggregate metrics when scored series are available, otherwise null. */
  readonly metrics: MetricSummary | null;
}

/** Result of a parallel multi-model run. */
export interface OrchestrationRunResult {
  readonly modelNames: readonly string[];
  readonly seriesIds: readonly string[];
  /** `forecasts[modelName][seriesIndex]` (undefined when the job failed). */
  readonly forecasts: Readonly<Record<string, ReadonlyArray<GiftEvalForecast | undefined>>>;
  readonly errors: readonly OrchestrationRunError[];
  readonly summaries: readonly ModelRunSummary[];
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function requireNonEmptyString(value: unknown, name: string): string {
  if (typeof value !== 'string' || value.length === 0) {
    throw new ConfigValidationError(`${name} must be a non-empty string.`);
  }
  return value;
}

/**
 * Remove trailing `/` characters in linear time. A `\/+$` regex backtracks
 * quadratically on strings with many trailing slashes (CodeQL
 * js/polynomial-redos), which matters because base URLs come from host config.
 */
function stripTrailingSlashes(value: string): string {
  let end = value.length;
  while (end > 0 && value.charCodeAt(end - 1) === 47) end -= 1;
  return value.slice(0, end);
}

function validateModels(models: readonly OrchestrationModel[]): void {
  if (!Array.isArray(models) || models.length === 0) {
    throw new ConfigValidationError('At least one orchestration model is required.');
  }
  const seen = new Set<string>();
  for (const model of models) {
    if (!model || typeof model !== 'object') {
      throw new ConfigValidationError('Each orchestration model must be an object.');
    }
    const name = requireNonEmptyString(model.name, 'model name');
    if (seen.has(name)) {
      throw new ConfigValidationError(`Duplicate orchestration model name "${name}".`);
    }
    if (typeof model.forecast !== 'function') {
      throw new ConfigValidationError(`Model "${name}" must provide a forecast(series) function.`);
    }
    seen.add(name);
  }
}

function validateSeries(series: readonly OrchestrationSeries[]): void {
  if (!Array.isArray(series)) {
    throw new ConfigValidationError('series must be an array.');
  }
  const seen = new Set<string>();
  for (const item of series) {
    if (!item || typeof item !== 'object') {
      throw new ConfigValidationError('Each orchestration series must be an object.');
    }
    const id = requireNonEmptyString(item.id, 'series id');
    if (seen.has(id)) {
      throw new ConfigValidationError(`Duplicate series id "${id}".`);
    }
    if (!Number.isInteger(item.horizon) || item.horizon < 1) {
      throw new ConfigValidationError(
        `series "${id}" horizon must be a positive integer, got ${String(item.horizon)}.`,
      );
    }
    if (!Array.isArray(item.history)) {
      throw new ConfigValidationError(`series "${id}" history must be an array.`);
    }
    if (typeof item.frequency !== 'string' || item.frequency.length === 0) {
      throw new ConfigValidationError(`series "${id}" frequency must be a non-empty string.`);
    }
    seen.add(id);
  }
}

/**
 * Score one series forecast when future observations are available.
 * Returns `null` when the series has no future data.
 */
function scoreSeries(
  series: OrchestrationSeries,
  forecast: GiftEvalForecast,
): GiftEvalWindowScores | null {
  if (!series.future || series.future.length === 0) return null;
  const window: GiftEvalWindow = {
    config: series.group ?? 'default',
    itemId: series.id,
    frequency: series.frequency,
    history: series.history,
    future: series.future,
  };
  return scoreGiftEvalWindow(window, forecast);
}

/**
 * Run every model over every series with a bounded worker pool.
 *
 * Jobs are independent; a failure in one model/series pair is recorded in
 * `errors` and never aborts the remaining work.  Results are stored by model
 * name and series index so output order is deterministic regardless of
 * completion order.
 */
export async function runParallelOrchestration(
  options: OrchestrationRunOptions,
): Promise<OrchestrationRunResult> {
  const { models, series, cache } = options;
  validateModels(models);
  validateSeries(series);
  const concurrency = options.concurrency ?? 1;
  if (!Number.isInteger(concurrency) || concurrency < 1) {
    throw new ConfigValidationError(
      `concurrency must be a positive integer, got ${String(concurrency)}.`,
    );
  }
  const modelNames = models.map((model) => model.name);
  const seriesIds = series.map((item) => item.id);
  // A Map keeps arbitrary model names (including `__proto__`) from mutating
  // Object.prototype; the plain record is only materialized via
  // Object.fromEntries, which defines own data properties.
  const forecasts = new Map<string, Array<GiftEvalForecast | undefined>>();
  for (const name of modelNames) {
    forecasts.set(name, new Array<GiftEvalForecast | undefined>(series.length).fill(undefined));
  }
  const errors: OrchestrationRunError[] = [];

  interface Job {
    modelIndex: number;
    seriesIndex: number;
  }
  const jobs: Job[] = [];
  for (let modelIndex = 0; modelIndex < models.length; modelIndex++) {
    for (let seriesIndex = 0; seriesIndex < series.length; seriesIndex++) {
      jobs.push({ modelIndex, seriesIndex });
    }
  }

  let nextJob = 0;
  const worker = async (): Promise<void> => {
    for (;;) {
      const jobIndex = nextJob;
      nextJob += 1;
      const job = jobs[jobIndex];
      if (!job) return;
      const model = models[job.modelIndex]!;
      const item = series[job.seriesIndex]!;
      const cacheKey = `${model.name}\u0000${item.id}`;
      const cached = cache?.get(cacheKey);
      if (cached) {
        forecasts.get(model.name)![job.seriesIndex] = cached;
        continue;
      }
      try {
        const result = await model.forecast(item);
        forecasts.get(model.name)![job.seriesIndex] = result;
        cache?.set(cacheKey, result);
      } catch (error) {
        errors.push({ model: model.name, seriesId: item.id, message: errorMessage(error) });
      }
    }
  };
  const workerCount = Math.min(concurrency, Math.max(1, jobs.length));
  await Promise.all(Array.from({ length: workerCount }, () => worker()));

  const summaries: ModelRunSummary[] = [];
  for (const name of modelNames) {
    const modelForecasts = forecasts.get(name)!;
    const windowScores: GiftEvalWindowScores[] = [];
    let forecastCount = 0;
    let modelErrors = 0;
    for (let index = 0; index < series.length; index++) {
      const forecast = modelForecasts[index];
      if (!forecast) {
        modelErrors += 1;
        continue;
      }
      forecastCount += 1;
      try {
        const score = scoreSeries(series[index]!, forecast);
        if (score) windowScores.push(score);
      } catch (error) {
        modelErrors += 1;
        errors.push({
          model: name,
          seriesId: series[index]!.id,
          message: errorMessage(error),
        });
      }
    }
    summaries.push({
      name,
      forecasts: forecastCount,
      errors: modelErrors,
      metrics: windowScores.length > 0 ? summarizeGiftEval(windowScores) : null,
    });
  }

  errors.sort((a, b) => a.model.localeCompare(b.model) || a.seriesId.localeCompare(b.seriesId));
  return {
    modelNames,
    seriesIds,
    forecasts: Object.fromEntries(forecasts),
    errors,
    summaries,
  };
}

/**
 * Score an array of forecasts (aligned with `series`) using the GIFT-Eval
 * definitions; returns `null` when no series has future observations.
 */
export function scoreOrchestrationForecasts(
  series: readonly OrchestrationSeries[],
  forecasts: readonly (GiftEvalForecast | undefined)[],
): MetricSummary | null {
  const scores: GiftEvalWindowScores[] = [];
  for (let index = 0; index < series.length; index++) {
    const forecast = forecasts[index];
    const item = series[index]!;
    if (!forecast) continue;
    const score = scoreSeries(item, forecast);
    if (score) scores.push(score);
  }
  return scores.length > 0 ? summarizeGiftEval(scores) : null;
}

/**
 * Geometric-mean normalized MASE over groups for a forecast application,
 * using the seasonal-naive baseline on the same series (null when no group
 * has a finite ratio).  Mirrors the GIFT-Eval leaderboard statistic.
 */
export function normalizedMaseForForecasts(
  series: readonly OrchestrationSeries[],
  forecasts: readonly (GiftEvalForecast | undefined)[],
): number | null {
  const ratiosByGroup = new Map<string, { model: number[]; baseline: number[] }>();
  for (let index = 0; index < series.length; index++) {
    const item = series[index]!;
    const forecast = forecasts[index];
    if (!forecast || !item.future || item.future.length === 0) continue;
    const group = item.group ?? 'default';
    if (!ratiosByGroup.has(group)) ratiosByGroup.set(group, { model: [], baseline: [] });
    const bucket = ratiosByGroup.get(group)!;
    try {
      const window: GiftEvalWindow = {
        config: group,
        itemId: item.id,
        frequency: item.frequency,
        history: item.history,
        future: item.future,
      };
      bucket.model.push(scoreGiftEvalWindow(window, forecast).mase);
      const baseline = giftEvalBaselineForecast(window, 'seasonal-naive');
      bucket.baseline.push(scoreGiftEvalWindow(window, baseline).mase);
    } catch {
      // Malformed forecasts are excluded from the normalized ratio.
    }
  }
  const ratios: number[] = [];
  for (const bucket of ratiosByGroup.values()) {
    const modelMase = safeFiniteMean(bucket.model);
    const baselineMase = safeFiniteMean(bucket.baseline);
    if (modelMase !== null && baselineMase !== null && baselineMase > 0 && modelMase >= 0) {
      ratios.push(modelMase / baselineMase);
    }
  }
  if (ratios.length === 0) return null;
  // A perfect forecast has ratio 0, which dominates any geometric mean.
  if (ratios.some((ratio) => ratio === 0)) return 0;
  return geometricMean(ratios);
}

function safeFiniteMean(values: readonly number[]): number | null {
  let sum = 0;
  let count = 0;
  for (const value of values) {
    if (Number.isFinite(value)) {
      sum += value;
      count += 1;
    }
  }
  return count > 0 ? sum / count : null;
}

// ---------------------------------------------------------------------------
// Rolling-origin backtest windows
// ---------------------------------------------------------------------------

/** Options for {@link createRollingOriginSeries}. */
export interface RollingOriginOptions {
  /**
   * Number of sequential validation windows cut from the tail of each
   * history (default 1).  Window `k` ends `k * validationHorizon` steps before
   * the forecast origin, so folds never overlap.
   */
  readonly folds?: number;
  /**
   * Validation horizon in steps (default: each series' own `horizon`).  Must
   * leave at least one historical observation before the oldest fold.
   */
  readonly horizon?: number;
}

/**
 * Cut label-free histories into causal rolling-origin backtest windows.
 *
 * For each series the tail of `history` becomes the validation `future` and
 * the remaining prefix becomes the window `history`, so a model can be scored
 * on data that precedes the forecast origin.  Windows are labelled
 * `<id>#backtest<fold>` and keep the source `group` and `frequency`.  Folds
 * that would leave no historical prefix are skipped; if no window survives
 * the caller receives an empty array.
 *
 * @throws {ConfigValidationError} when `series` is not an array or the fold
 *         count / validation horizon is not a positive integer.
 */
export function createRollingOriginSeries(
  series: readonly OrchestrationSeries[],
  options: RollingOriginOptions = {},
): OrchestrationSeries[] {
  if (!Array.isArray(series)) {
    throw new ConfigValidationError('series must be an array.');
  }
  const folds = options.folds ?? 1;
  if (!Number.isInteger(folds) || folds < 1) {
    throw new ConfigValidationError(
      `Rolling-origin folds must be a positive integer, got ${String(folds)}.`,
    );
  }
  const horizonOption = options.horizon;
  if (horizonOption !== undefined && (!Number.isInteger(horizonOption) || horizonOption < 1)) {
    throw new ConfigValidationError(
      `Rolling-origin horizon must be a positive integer, got ${String(horizonOption)}.`,
    );
  }
  const windows: OrchestrationSeries[] = [];
  for (const item of series) {
    if (!item || typeof item !== 'object') {
      throw new ConfigValidationError('Each orchestration series must be an object.');
    }
    const validationHorizon = horizonOption ?? item.horizon;
    for (let fold = 0; fold < folds; fold++) {
      const end = item.history.length - fold * validationHorizon;
      const start = end - validationHorizon;
      // The window needs at least one observation of history before it.
      if (start < 1) break;
      windows.push({
        id: `${item.id}#backtest${fold}`,
        ...(item.group !== undefined ? { group: item.group } : {}),
        frequency: item.frequency,
        history: item.history.slice(0, start),
        horizon: validationHorizon,
        future: item.history.slice(start, end),
      });
    }
  }
  return windows;
}

// ---------------------------------------------------------------------------
// Advisor evidence
// ---------------------------------------------------------------------------

/** Metric used to compare models during recommendation. */
export type AdvisorMetric = 'wql' | 'mase' | 'mae';

/** Condensed evidence for one series group (e.g. one dataset configuration). */
export interface AdvisorGroupEvidence {
  readonly id: string;
  readonly seriesCount: number;
  /** Mean series profile across the group (history-derived, no labels). */
  readonly profile: SeriesProfile;
  /** Per-model metric summary on the group (models with scores only). */
  readonly metrics: Readonly<Record<string, MetricSummary>>;
}

/** Per-series label-free evidence for series-level routers. */
export interface AdvisorSeriesEvidence {
  /** Series identifier matching the series passed to the pipeline. */
  readonly id: string;
  /** Group key the series belongs to. */
  readonly groupId: string;
  /** Feature vector produced by `extractRouterFeatures`. */
  readonly features: readonly number[];
}

/** Complete aggregate evidence handed to the advisor. */
export interface AdvisorInput {
  readonly metric: AdvisorMetric;
  readonly modelNames: readonly string[];
  readonly overall: Readonly<Record<string, MetricSummary>>;
  readonly groups: readonly AdvisorGroupEvidence[];
  /** Optional per-series features for routers that decide per window. */
  readonly series?: readonly AdvisorSeriesEvidence[];
}

function metricValue(summary: MetricSummary, metric: AdvisorMetric): number {
  return summary[metric];
}

function averageProfile(
  items: readonly OrchestrationSeries[],
  profiles: readonly SeriesProfile[],
): SeriesProfile {
  const first = items[0]!;
  const firstProfile = profiles[0]!;
  const count = profiles.length;
  let missingFraction = 0;
  let trendR2 = 0;
  let trendScore = 0;
  let volatility = 0;
  let seasonalAutocorrelation = 0;
  let historyLength = 0;
  for (const profile of profiles) {
    missingFraction += profile.missingFraction;
    trendR2 += profile.trendR2;
    trendScore += profile.trendScore;
    volatility += profile.volatility;
    seasonalAutocorrelation += profile.seasonalAutocorrelation;
    historyLength += profile.historyLength;
  }
  return {
    historyLength: historyLength / count,
    horizon: first.horizon,
    frequency: first.frequency,
    missingFraction: missingFraction / count,
    seasonalityPeriod: firstProfile.seasonalityPeriod,
    trendR2: trendR2 / count,
    trendScore: trendScore / count,
    volatility: volatility / count,
    seasonalAutocorrelation: seasonalAutocorrelation / count,
  };
}

/**
 * Build label-free per-series router features against an explicit map of
 * group metrics.  Passing validation-evidence metrics while computing
 * features from the production run keeps a learned router label-free on the
 * target windows.
 */
export function buildAdvisorSeriesEvidence(
  run: OrchestrationRunResult,
  series: readonly OrchestrationSeries[],
  modelNames: readonly string[],
  groupMetricsByGroup: Readonly<Record<string, Readonly<Record<string, MetricSummary>>>>,
  metric: AdvisorMetric,
): AdvisorSeriesEvidence[] {
  if (!Array.isArray(series)) {
    throw new ConfigValidationError('series must be an array.');
  }
  const evidence: AdvisorSeriesEvidence[] = [];
  for (let index = 0; index < series.length; index++) {
    const item = series[index]!;
    const groupId = item.group ?? 'default';
    const pointForecasts: Record<string, readonly number[] | null> = {};
    for (const name of modelNames) {
      pointForecasts[name] = run.forecasts[name]?.[index]?.point ?? null;
    }
    evidence.push({
      id: item.id,
      groupId,
      features: extractRouterFeatures({
        history: item.history,
        frequency: item.frequency,
        horizon: item.horizon,
        modelNames,
        pointForecasts,
        groupMetrics: groupMetricsByGroup[groupId] ?? {},
        metric,
      }),
    });
  }
  return evidence;
}

/**
 * Condense a completed orchestration run into advisor evidence: one group
 * entry per `series.group` with the mean profile and per-model metrics, plus
 * overall per-model metrics and per-series label-free router features.  Only
 * aggregate numbers and label-free features are produced; raw futures are
 * never part of the evidence.
 */
export function buildAdvisorInput(
  run: OrchestrationRunResult,
  series: readonly OrchestrationSeries[],
  metric: AdvisorMetric = 'wql',
): AdvisorInput {
  if (!Array.isArray(series) || series.length !== run.seriesIds.length) {
    throw new ConfigValidationError(
      'series must align with the orchestration run (same length and order).',
    );
  }
  const overall: Record<string, MetricSummary> = {};
  for (const summary of run.summaries) {
    if (summary.metrics) overall[summary.name] = summary.metrics;
  }
  const groupOrder: string[] = [];
  const itemsByGroup = new Map<string, Array<{ index: number; item: OrchestrationSeries }>>();
  for (let index = 0; index < series.length; index++) {
    const item = series[index]!;
    const group = item.group ?? 'default';
    if (!itemsByGroup.has(group)) {
      itemsByGroup.set(group, []);
      groupOrder.push(group);
    }
    itemsByGroup.get(group)!.push({ index, item });
  }
  const groups: AdvisorGroupEvidence[] = [];
  for (const group of groupOrder) {
    const entries = itemsByGroup.get(group)!;
    const profiles = entries.map(({ item }) =>
      profileSeries(item.history, item.frequency, item.horizon),
    );
    const metrics: Record<string, MetricSummary> = {};
    for (const name of run.modelNames) {
      const scores: GiftEvalWindowScores[] = [];
      for (const { index, item } of entries) {
        const forecast = run.forecasts[name]?.[index];
        if (!forecast) continue;
        try {
          const score = scoreSeries(item, forecast);
          if (score) scores.push(score);
        } catch {
          // Invalid forecasts do not contribute to the group summary.
        }
      }
      if (scores.length > 0) metrics[name] = summarizeGiftEval(scores);
    }
    groups.push({
      id: group,
      seriesCount: entries.length,
      profile: averageProfile(
        entries.map(({ item }) => item),
        profiles,
      ),
      metrics,
    });
  }
  const groupMetricsByGroup: Record<string, Readonly<Record<string, MetricSummary>>> = {};
  for (const group of groups) groupMetricsByGroup[group.id] = group.metrics;
  const seriesEvidence = buildAdvisorSeriesEvidence(
    run,
    series,
    run.modelNames,
    groupMetricsByGroup,
    metric,
  );
  return {
    metric,
    modelNames: [...run.modelNames],
    overall,
    groups,
    series: seriesEvidence,
  };
}

/** Labelled per-series dataset for fitting a learned router. */
export interface LearnedRouterDataset {
  readonly modelNames: readonly string[];
  readonly metric: AdvisorMetric;
  readonly samples: readonly LearnedRouterSample[];
}

/**
 * Build per-series training samples for a learned router from a completed
 * run.  Each sample carries the label-free features of one series and its
 * per-model losses under `metric`.  Group-evidence features use
 * leave-one-out metrics within each group so a validation window never sees
 * its own score.
 */
export function buildLearnedRouterSamples(
  run: OrchestrationRunResult,
  series: readonly OrchestrationSeries[],
  metric: AdvisorMetric = 'wql',
): LearnedRouterDataset {
  if (!Array.isArray(series) || series.length !== run.seriesIds.length) {
    throw new ConfigValidationError(
      'series must align with the orchestration run (same length and order).',
    );
  }
  const scoreCache: Array<Record<string, GiftEvalWindowScores | null>> = series.map(
    (item, index) => {
      const record: Record<string, GiftEvalWindowScores | null> = {};
      for (const name of run.modelNames) {
        const forecast = run.forecasts[name]?.[index];
        if (!forecast) {
          record[name] = null;
          continue;
        }
        try {
          record[name] = scoreSeries(item, forecast);
        } catch {
          record[name] = null;
        }
      }
      return record;
    },
  );
  const groupOrder: string[] = [];
  const indicesByGroup = new Map<string, number[]>();
  series.forEach((item, index) => {
    const group = item.group ?? 'default';
    if (!indicesByGroup.has(group)) {
      indicesByGroup.set(group, []);
      groupOrder.push(group);
    }
    indicesByGroup.get(group)!.push(index);
  });
  const samples: LearnedRouterSample[] = [];
  for (const group of groupOrder) {
    const indices = indicesByGroup.get(group)!;
    for (const index of indices) {
      const item = series[index]!;
      const looMetrics: Record<string, MetricSummary> = {};
      for (const name of run.modelNames) {
        const others: GiftEvalWindowScores[] = [];
        for (const other of indices) {
          if (other === index) continue;
          const score = scoreCache[other]?.[name];
          if (score) others.push(score);
        }
        if (others.length > 0) looMetrics[name] = summarizeGiftEval(others);
      }
      const pointForecasts: Record<string, readonly number[] | null> = {};
      for (const name of run.modelNames) {
        pointForecasts[name] = run.forecasts[name]?.[index]?.point ?? null;
      }
      const features = extractRouterFeatures({
        history: item.history,
        frequency: item.frequency,
        horizon: item.horizon,
        modelNames: run.modelNames,
        pointForecasts,
        groupMetrics: looMetrics,
        metric,
      });
      const losses: Record<string, number> = {};
      for (const name of run.modelNames) {
        const score = scoreCache[index]?.[name];
        losses[name] = score ? score[metric] : Number.NaN;
      }
      samples.push({ features, losses });
    }
  }
  return { modelNames: [...run.modelNames], metric, samples };
}

// ---------------------------------------------------------------------------
// Recommendation plan
// ---------------------------------------------------------------------------

/** One recommendation decision (per series, per group or global). */
export interface AdvisorDecision {
  readonly groupId: string | null;
  /** When present, the decision overrides group/global decisions for this series. */
  readonly seriesId?: string;
  readonly mode: 'default' | 'select' | 'ensemble';
  readonly model?: string;
  readonly weights?: Readonly<Record<string, number>>;
  readonly confidence: number;
  readonly rationale: string;
}

/** One tool call recorded by the agentic advisor (audit trail). */
export interface AdvisorTraceEntry {
  readonly step: number;
  readonly tool: string;
  readonly arguments: Readonly<Record<string, unknown>>;
  /** Bounded observation text returned by the tool. */
  readonly content: string;
  readonly error?: string;
}

/** A validated recommendation plan produced by an advisor. */
export interface AdvisorPlan {
  /** `learned` is produced by {@link LearnedRouterAdvisor}; `custom` by host advisors. */
  readonly source: 'llm' | 'heuristic' | 'learned' | 'agentic' | 'custom';
  readonly metric: AdvisorMetric;
  readonly defaultModel: string;
  readonly decisions: readonly AdvisorDecision[];
  readonly rationale: string;
  /** Model or advisor identifier for `llm`, `learned` or `custom` plans. */
  readonly model?: string;
  /** Optional bounded tool-call transcript for `agentic` plans. */
  readonly trace?: readonly AdvisorTraceEntry[];
}

/**
 * Optional validation/backtest context passed to advisors that need to
 * simulate candidate plans on the same evidence they recommend from.  The
 * run and series are always validation/backtest windows (never the target
 * series being forecast), so using them keeps the advisor label-free with
 * respect to the forecast horizon.
 */
export interface AdvisorRecommendContext {
  readonly validationRun?: OrchestrationRunResult;
  readonly validationSeries?: readonly OrchestrationSeries[];
}

/**
 * Generic recommendation contract consumed by {@link orchestrateForecasts}.
 *
 * The built-in {@link LlmForecastAdvisor}, a function adapter created with
 * {@link createForecastAdvisor}, or any host-supplied router / optimizer can
 * implement this interface.  Implementations receive only label-free
 * {@link AdvisorInput} evidence and must return a validated {@link AdvisorPlan}.
 */
export interface ForecastAdvisor {
  /** Default metric used when the pipeline does not pass an explicit one. */
  readonly metric?: AdvisorMetric;
  /** Produce a recommendation plan for the given label-free evidence. */
  recommend(
    input: AdvisorInput,
    metricOverride?: AdvisorMetric,
    context?: AdvisorRecommendContext,
  ): Promise<AdvisorPlan>;
}

/** Options for {@link createForecastAdvisor}. */
export interface FunctionAdvisorOptions {
  /** Default metric used when the pipeline does not pass an explicit one. */
  readonly metric?: AdvisorMetric;
}

/**
 * Adapt a plain recommendation function into a {@link ForecastAdvisor}.
 *
 * @throws {ConfigValidationError} when `recommend` is not a function.
 */
export function createForecastAdvisor(
  recommend: ForecastAdvisor['recommend'],
  options: FunctionAdvisorOptions = {},
): ForecastAdvisor {
  if (typeof recommend !== 'function') {
    throw new ConfigValidationError('createForecastAdvisor requires a recommend() function.');
  }
  return {
    ...(options.metric !== undefined ? { metric: options.metric } : {}),
    recommend,
  };
}

function finiteBestModel(
  metrics: Readonly<Record<string, MetricSummary>>,
  modelNames: readonly string[],
  metric: AdvisorMetric,
): { model: string; value: number; runnerUp: number | null } | null {
  let best: { model: string; value: number } | null = null;
  let second: number | null = null;
  for (const name of new Set(modelNames)) {
    const summary = metrics[name];
    if (!summary) continue;
    const value = metricValue(summary, metric);
    if (!Number.isFinite(value)) continue;
    if (!best || value < best.value) {
      if (best) second = best.value;
      best = { model: name, value };
    } else if (second === null || value < second) {
      second = value;
    }
  }
  if (!best) return null;
  return { ...best, runnerUp: second };
}

/**
 * Options for {@link heuristicAdvisorPlan}.
 *
 * The default `select` policy picks the single lowest-loss model per group.
 * The `blend` policy hedges across the `topK` lowest-loss models with
 * scale-free softmax weights, which reduces the variance of selection under a
 * small validation backtest (measured on the 97-configuration GIFT-Eval split:
 * holdout normalized MASE 0.6502 vs 0.6549 for selection alone, with better
 * WQL and MAE across a wide temperature range).
 */
export interface HeuristicAdvisorOptions {
  /** `select` (default) or `blend` (softmax-weighted top-K ensemble). */
  readonly policy?: 'select' | 'blend';
  /**
   * Relative softmax temperature used by the `blend` policy, expressed as a
   * fraction of the best model's loss (default 0.2).  Scale free, so the same
   * value works for WQL, MASE and MAE alike.
   */
  readonly temperature?: number;
  /** Maximum number of models blended per group by the `blend` policy (default 3). */
  readonly topK?: number;
  /**
   * Optional confidence gate in `[0, 1]` (default 0, disabled).  Groups whose
   * relative margin to the runner-up is below this value inherit
   * `defaultModel` (`mode: 'default'`) instead of switching to the group
   * winner.  With noisy per-group evidence (for example 25 validation windows
   * per configuration) a small gate such as `0.05` curbs selection
   * overfitting; see `docs/benchmark/GIFT-EVAL.md`.
   */
  readonly minConfidence?: number;
}

interface ResolvedHeuristicOptions {
  readonly policy: 'select' | 'blend';
  readonly temperature: number;
  readonly topK: number;
  readonly minConfidence: number;
}

function resolveHeuristicOptions(options: HeuristicAdvisorOptions): ResolvedHeuristicOptions {
  const policy = options.policy ?? 'select';
  if (policy !== 'select' && policy !== 'blend') {
    throw new ConfigValidationError(
      `Heuristic advisor policy must be "select" or "blend", got ${JSON.stringify(policy)}.`,
    );
  }
  const temperature = options.temperature ?? 0.2;
  if (!Number.isFinite(temperature) || temperature <= 0) {
    throw new ConfigValidationError(
      `Heuristic advisor temperature must be a positive finite number, got ${String(temperature)}.`,
    );
  }
  const topK = options.topK ?? 3;
  if (!Number.isInteger(topK) || topK < 1) {
    throw new ConfigValidationError(
      `Heuristic advisor topK must be a positive integer, got ${String(topK)}.`,
    );
  }
  const minConfidence = options.minConfidence ?? 0;
  if (!Number.isFinite(minConfidence) || minConfidence < 0 || minConfidence > 1) {
    throw new ConfigValidationError(
      `Heuristic advisor minConfidence must be a finite number in [0, 1], got ${String(options.minConfidence)}.`,
    );
  }
  return { policy, temperature, topK, minConfidence };
}

/**
 * Rank the models with a finite metric value, ascending by loss.  Ties keep
 * the order in which models were declared so the result is deterministic.
 */
function rankedModels(
  metrics: Readonly<Record<string, MetricSummary>>,
  modelNames: readonly string[],
  metric: AdvisorMetric,
): Array<{ model: string; value: number }> {
  const ranked: Array<{ model: string; value: number; order: number }> = [];
  let order = 0;
  for (const name of new Set(modelNames)) {
    order += 1;
    const summary = metrics[name];
    if (!summary) continue;
    const value = metricValue(summary, metric);
    if (Number.isFinite(value)) ranked.push({ model: name, value, order });
  }
  ranked.sort((a, b) => a.value - b.value || a.order - b.order);
  return ranked.map(({ model, value }) => ({ model, value }));
}

function softmaxBlendWeights(
  ranked: readonly { model: string; value: number }[],
  temperature: number,
): Record<string, number> | null {
  const best = ranked[0];
  if (!best || best.value <= 0 || ranked.length < 2) return null;
  const scale = temperature * best.value;
  const raw = ranked.map((entry) => Math.exp(-(entry.value - best.value) / scale));
  const total = raw.reduce((sum, value) => sum + value, 0);
  const weights: Record<string, number> = {};
  for (let index = 0; index < ranked.length; index++) {
    weights[ranked[index]!.model] = raw[index]! / total;
  }
  return weights;
}

/**
 * Deterministic offline recommendation: for every group pick the model with
 * the lowest average loss under `metric`; the confidence is the relative
 * margin to the runner-up (1 when only one model scored).  With
 * `options.policy === 'blend'` the top-K models are combined with a
 * scale-free softmax over their losses (`mode: 'ensemble'`); the confidence
 * still reports the selection margin.
 */
export function heuristicAdvisorPlan(
  input: AdvisorInput,
  metric: AdvisorMetric = input.metric,
  options: HeuristicAdvisorOptions = {},
): AdvisorPlan {
  if (!Array.isArray(input.modelNames) || input.modelNames.length === 0) {
    throw new ConfigValidationError('Advisor input requires at least one model name.');
  }
  const resolved = resolveHeuristicOptions(options);
  const overallBest = finiteBestModel(input.overall, input.modelNames, metric);
  const defaultModel = overallBest ? overallBest.model : input.modelNames[0]!;
  const decisions: AdvisorDecision[] = [];
  for (const group of input.groups) {
    const ranked = rankedModels(group.metrics, input.modelNames, metric);
    const best = ranked[0];
    if (!best) continue;
    const runnerUp = ranked[1]?.value ?? null;
    const confidence =
      runnerUp !== null && runnerUp > 0
        ? Math.max(0, Math.min(1, (runnerUp - best.value) / runnerUp))
        : 1;
    if (confidence < resolved.minConfidence) {
      decisions.push({
        groupId: group.id,
        mode: 'default',
        confidence,
        rationale:
          `confidence ${confidence.toFixed(4)} below gate ${resolved.minConfidence}; ` +
          `inherit default ${defaultModel}`,
      });
      continue;
    }
    const members = ranked.slice(0, Math.min(resolved.topK, ranked.length));
    const weights =
      resolved.policy === 'blend' && members.length > 1
        ? softmaxBlendWeights(members, resolved.temperature)
        : null;
    if (weights) {
      decisions.push({
        groupId: group.id,
        mode: 'ensemble',
        weights,
        confidence,
        rationale:
          `lowest ${metric} on ${group.id}: ${best.model} ${best.value.toFixed(6)}; ` +
          `softmax blend of ${members.length} models (T=${resolved.temperature}, K=${resolved.topK})`,
      });
    } else {
      decisions.push({
        groupId: group.id,
        mode: 'select',
        model: best.model,
        confidence,
        rationale:
          `lowest ${metric} on ${group.id}: ${best.model} ${best.value.toFixed(6)}` +
          (runnerUp !== null ? ` vs runner-up ${runnerUp.toFixed(6)}` : ''),
      });
    }
  }
  return {
    source: 'heuristic',
    metric,
    defaultModel,
    decisions,
    rationale:
      `heuristic ${resolved.policy} by ${metric}: default ${defaultModel}, ` +
      `${decisions.length}/${input.groups.length} groups with finite metrics` +
      (resolved.minConfidence > 0 ? `, gate ${resolved.minConfidence}` : ''),
  };
}

/**
 * Resolve the decision that applies to a series: an explicit series decision,
 * otherwise an explicit group decision, otherwise a global decision
 * (`groupId === null`), otherwise `null`.
 */
export function resolveAdvisorDecision(
  plan: AdvisorPlan,
  groupId: string | null,
  seriesId?: string,
): AdvisorDecision | null {
  if (seriesId !== undefined) {
    const seriesSpecific = plan.decisions.find((decision) => decision.seriesId === seriesId);
    if (seriesSpecific) return seriesSpecific;
  }
  if (groupId !== null) {
    const specific = plan.decisions.find(
      (decision) => decision.groupId === groupId && decision.seriesId === undefined,
    );
    if (specific) return specific;
  }
  return (
    plan.decisions.find(
      (decision) => decision.groupId === null && decision.seriesId === undefined,
    ) ?? null
  );
}

/** Error raised while applying a plan to one series. */
export interface AdvisorApplicationError {
  readonly seriesId: string;
  readonly message: string;
}

/** Recorded choice for one series. */
export interface AdvisorApplicationChoice {
  readonly seriesId: string;
  readonly groupId: string;
  readonly decisionGroupId: string | null;
  readonly mode: 'default' | 'select' | 'ensemble';
  readonly model?: string;
  readonly weights?: Readonly<Record<string, number>>;
  readonly confidence: number;
  readonly rationale: string;
}

/** Result of applying an advisor plan to a run. */
export interface AdvisorApplication {
  readonly forecasts: ReadonlyArray<GiftEvalForecast | undefined>;
  readonly choices: readonly AdvisorApplicationChoice[];
  readonly errors: readonly AdvisorApplicationError[];
}

/** Options for {@link applyAdvisorPlan}. */
export interface ApplyAdvisorOptions {
  readonly plan: AdvisorPlan;
  readonly forecastsByModel: Readonly<Record<string, ReadonlyArray<GiftEvalForecast | undefined>>>;
  readonly series: readonly OrchestrationSeries[];
}

function normalizeWeightsForApply(
  weights: Readonly<Record<string, number>>,
): Array<[string, number]> {
  const entries: Array<[string, number]> = [];
  let sum = 0;
  for (const [name, weight] of Object.entries(weights)) {
    if (!Number.isFinite(weight) || weight < 0) {
      throw new ConfigValidationError(`Advisor weight for "${name}" must be finite and >= 0.`);
    }
    if (weight > 0) {
      entries.push([name, weight]);
      sum += weight;
    }
  }
  if (entries.length === 0 || !(sum > 0)) {
    throw new ConfigValidationError('Advisor ensemble weights must include a positive weight.');
  }
  return entries.map(([name, weight]) => [name, weight / sum]);
}

/**
 * Apply an advisor plan to per-model forecasts, producing one recommended
 * forecast per series.  Malformed weights or a reference to an unknown model
 * are recorded in `errors` and the affected series stays `undefined`; a
 * known member whose forecast failed for one series is skipped and the
 * remaining ensemble weights are renormalized (job isolation).
 */
export function applyAdvisorPlan(options: ApplyAdvisorOptions): AdvisorApplication {
  const { plan, forecastsByModel, series } = options;
  const forecasts = new Array<GiftEvalForecast | undefined>(series.length).fill(undefined);
  const choices: AdvisorApplicationChoice[] = [];
  const errors: AdvisorApplicationError[] = [];
  for (let index = 0; index < series.length; index++) {
    const item = series[index]!;
    const groupId = item.group ?? 'default';
    const decision = resolveAdvisorDecision(plan, groupId, item.id);
    const mode = decision?.mode ?? 'default';
    const decisionGroupId = decision?.groupId ?? null;
    const confidence = decision?.confidence ?? 1;
    const rationale = decision?.rationale ?? 'default model (no group or global decision)';
    let chosenModel: string | undefined;
    let chosenWeights: Record<string, number> | undefined;
    try {
      let forecast: GiftEvalForecast | undefined;
      if (mode === 'ensemble') {
        if (!decision?.weights) {
          throw new ConfigValidationError('Ensemble decision must include weights.');
        }
        const entries = normalizeWeightsForApply(decision.weights);
        const components: GiftEvalForecast[] = [];
        const weights: number[] = [];
        const names: string[] = [];
        let firstMissing: string | null = null;
        for (const [name, weight] of entries) {
          const modelForecasts = forecastsByModel[name];
          if (!modelForecasts) {
            throw new ConfigValidationError(
              `Missing forecast for ensemble member "${name}" on series "${item.id}".`,
            );
          }
          const memberForecast = modelForecasts[index];
          if (!memberForecast) {
            // Job isolation: a member that failed on this series is skipped and
            // the remaining weights are renormalized instead of failing the
            // whole series.
            if (firstMissing === null) firstMissing = name;
            continue;
          }
          components.push(memberForecast);
          weights.push(weight);
          names.push(name);
        }
        if (components.length === 0) {
          throw new ConfigValidationError(
            `Missing forecast for ensemble member "${firstMissing!}" on series "${item.id}".`,
          );
        }
        const availableWeight = weights.reduce((sum, weight) => sum + weight, 0);
        chosenWeights = Object.fromEntries(
          names.map((name, position) => [name, weights[position]! / availableWeight]),
        );
        forecast =
          components.length === 1
            ? components[0]!
            : (combineQuantileForecasts(
                components as readonly EnsembleForecastLike[],
                weights,
              ) as GiftEvalForecast);
      } else {
        chosenModel = mode === 'select' && decision?.model ? decision.model : plan.defaultModel;
        forecast = forecastsByModel[chosenModel]?.[index];
        if (!forecast) {
          throw new ConfigValidationError(
            `Missing forecast for model "${chosenModel}" on series "${item.id}".`,
          );
        }
      }
      forecasts[index] = forecast;
      choices.push({
        seriesId: item.id,
        groupId,
        decisionGroupId,
        mode,
        ...(chosenModel !== undefined ? { model: chosenModel } : {}),
        ...(chosenWeights !== undefined ? { weights: chosenWeights } : {}),
        confidence,
        rationale,
      });
    } catch (error) {
      errors.push({ seriesId: item.id, message: errorMessage(error) });
    }
  }
  return { forecasts, choices, errors };
}

// ---------------------------------------------------------------------------
// Provider-agnostic LLM advisor
// ---------------------------------------------------------------------------

/** One chat message sent to an LLM advisor client. */
export interface AdvisorChatMessage {
  readonly role: 'system' | 'user' | 'assistant';
  readonly content: string;
}

/** Minimal chat client contract (provider agnostic). */
export interface AdvisorLlmClient {
  /** Optional model identifier reported in the plan. */
  readonly model?: string;
  /** Return the assistant message content for the given conversation. */
  complete(
    messages: readonly AdvisorChatMessage[],
    options?: { timeoutMs?: number },
  ): Promise<string>;
}

/** Minimal fetch contract so tests and hosts can inject any HTTP stack. */
export type FetchLike = (
  url: string,
  init?: {
    method?: string;
    headers?: Record<string, string>;
    body?: string;
    signal?: AbortSignal;
  },
) => Promise<{
  ok: boolean;
  status: number;
  text(): Promise<string>;
}>;

/** Options for {@link createOpenAiCompatibleAdvisorClient}. */
export interface OpenAiCompatibleClientOptions {
  /** API base URL (default: `TIMESFM_LLM_BASE_URL`), e.g. `https://host/v1`. */
  readonly baseUrl?: string;
  /** API key (default: `TIMESFM_LLM_API_KEY`); never logged or serialized. */
  readonly apiKey?: string;
  /** Model name (default: `TIMESFM_LLM_MODEL`). */
  readonly model?: string;
  /** Request timeout in milliseconds (default 30000). */
  readonly timeoutMs?: number;
  /** Sampling temperature (default 0 for deterministic planning). */
  readonly temperature?: number;
  /** Optional max completion tokens forwarded to the provider. */
  readonly maxTokens?: number;
  /**
   * Number of retries for transient failures (network errors, timeouts,
   * HTTP 408/429/5xx); default 0.  Non-retryable 4xx responses fail fast.
   */
  readonly retries?: number;
  /** Delay between retries in milliseconds (default 1000). */
  readonly retryDelayMs?: number;
  /** Extra HTTP headers merged into the request. */
  readonly headers?: Readonly<Record<string, string>>;
  /** Fetch implementation (default `globalThis.fetch`). */
  readonly fetchFn?: FetchLike;
}

function readEnv(name: string): string | undefined {
  const proc = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process;
  return proc?.env?.[name];
}

/**
 * Create an OpenAI-compatible chat-completions client.
 *
 * The request targets `${baseUrl}/chat/completions` with
 * `response_format: { type: 'json_object' }`.  The API key is only attached as
 * an `Authorization` header and never appears in error messages.
 *
 * @throws {LlmAdvisorError} when the base URL, model or fetch implementation
 *         cannot be resolved.
 */
export function createOpenAiCompatibleAdvisorClient(
  options: OpenAiCompatibleClientOptions = {},
): AdvisorLlmClient {
  const baseUrl = (options.baseUrl ?? readEnv('TIMESFM_LLM_BASE_URL') ?? '').trim();
  if (baseUrl.length === 0) {
    throw new LlmAdvisorError(
      'LLM advisor base URL is required: pass baseUrl or set TIMESFM_LLM_BASE_URL.',
    );
  }
  const model = (options.model ?? readEnv('TIMESFM_LLM_MODEL') ?? '').trim();
  if (model.length === 0) {
    throw new LlmAdvisorError(
      'LLM advisor model is required: pass model or set TIMESFM_LLM_MODEL.',
    );
  }
  const apiKey = options.apiKey ?? readEnv('TIMESFM_LLM_API_KEY');
  const fetchFn: FetchLike | undefined =
    options.fetchFn ?? (globalThis.fetch as unknown as FetchLike | undefined);
  if (typeof fetchFn !== 'function') {
    throw new LlmAdvisorError('No fetch implementation available for the LLM advisor client.');
  }
  const timeoutMs = options.timeoutMs ?? 30_000;
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    throw new LlmAdvisorError(`timeoutMs must be a positive number, got ${String(timeoutMs)}.`);
  }
  const temperature = options.temperature ?? 0;
  if (!Number.isFinite(temperature)) {
    throw new LlmAdvisorError(`temperature must be finite, got ${String(temperature)}.`);
  }
  const retries = options.retries ?? 0;
  if (!Number.isInteger(retries) || retries < 0) {
    throw new LlmAdvisorError(
      `LLM advisor retries must be a non-negative integer, got ${String(options.retries)}.`,
    );
  }
  const retryDelayMs = options.retryDelayMs ?? 1000;
  if (!Number.isFinite(retryDelayMs) || retryDelayMs < 0) {
    throw new LlmAdvisorError(
      `LLM advisor retryDelayMs must be a non-negative number, got ${String(options.retryDelayMs)}.`,
    );
  }
  const endpoint = `${stripTrailingSlashes(baseUrl)}/chat/completions`;
  const extraHeaders: Record<string, string> = { ...(options.headers ?? {}) };

  return {
    model,
    async complete(messages, callOptions) {
      const effectiveTimeout = callOptions?.timeoutMs ?? timeoutMs;
      const headers: Record<string, string> = {
        'content-type': 'application/json',
        ...extraHeaders,
      };
      if (apiKey && apiKey.length > 0) headers.authorization = `Bearer ${apiKey}`;
      const body: Record<string, unknown> = {
        model,
        messages: messages.map((message) => ({ role: message.role, content: message.content })),
        temperature,
        stream: false,
        response_format: { type: 'json_object' },
      };
      if (options.maxTokens !== undefined) body.max_tokens = options.maxTokens;
      for (let attempt = 0; ; attempt++) {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), effectiveTimeout);
        try {
          const response = await fetchFn(endpoint, {
            method: 'POST',
            headers,
            body: JSON.stringify(body),
            signal: controller.signal,
          });
          const text = await response.text();
          if (!response.ok) {
            const snippet = sanitizeErrorBody(text, apiKey);
            throw new LlmAdvisorError(
              `LLM request failed with HTTP ${response.status}${snippet.length > 0 ? `: ${snippet}` : '.'}`,
              response.status,
            );
          }
          let payload: unknown;
          try {
            payload = JSON.parse(text);
          } catch {
            throw new LlmAdvisorError('LLM response body is not valid JSON.', undefined, false);
          }
          if (extractFinishReason(payload) === 'length') {
            throw new LlmAdvisorError(
              'LLM response was truncated (finish_reason=length); raise maxTokens or reduce the requested output.',
              undefined,
              false,
            );
          }
          const content = extractChatContent(payload);
          if (content === null) {
            throw new LlmAdvisorError(
              'LLM response did not contain choices[0].message.content.',
              undefined,
              false,
            );
          }
          return content;
        } catch (error) {
          let wrapped: LlmAdvisorError;
          if (error instanceof LlmAdvisorError) {
            wrapped = error;
          } else if (error instanceof Error && error.name === 'AbortError') {
            wrapped = new LlmAdvisorError(
              `LLM request timed out after ${effectiveTimeout} ms.`,
              undefined,
              true,
            );
          } else {
            wrapped = new LlmAdvisorError(
              `LLM request failed: ${errorMessage(error)}`,
              undefined,
              true,
            );
          }
          if (attempt >= retries || !isRetryableLlmError(wrapped)) throw wrapped;
          if (retryDelayMs > 0) {
            await new Promise((resolve) => setTimeout(resolve, retryDelayMs));
          }
        } finally {
          clearTimeout(timer);
        }
      }
    },
  };
}

/** Strip whitespace and API keys from an HTTP error body and bound its length. */
function sanitizeErrorBody(text: string, apiKey?: string): string {
  let snippet = text.replace(/\s+/g, ' ').trim();
  if (apiKey && apiKey.length > 0) snippet = snippet.split(apiKey).join('***');
  return snippet.length > 200 ? `${snippet.slice(0, 200)}…` : snippet;
}

/** Transient network/timeout failures and HTTP 408/429/5xx are retryable. */
function isRetryableLlmError(error: LlmAdvisorError): boolean {
  if (error.retryable !== undefined) return error.retryable;
  const status = error.status;
  return status === 408 || status === 429 || (status !== undefined && status >= 500);
}

function extractFinishReason(payload: unknown): string | null {
  if (!payload || typeof payload !== 'object') return null;
  const choices = (payload as { choices?: unknown }).choices;
  if (!Array.isArray(choices) || choices.length === 0) return null;
  const reason = (choices[0] as { finish_reason?: unknown } | undefined)?.finish_reason;
  return typeof reason === 'string' ? reason : null;
}

function extractChatContent(payload: unknown): string | null {
  if (!payload || typeof payload !== 'object') return null;
  const choices = (payload as { choices?: unknown }).choices;
  if (!Array.isArray(choices) || choices.length === 0) return null;
  const first = choices[0] as { message?: { content?: unknown } } | undefined;
  const content = first?.message?.content;
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const part of content) {
      if (part && typeof part === 'object') {
        const text = (part as { text?: unknown }).text;
        if (typeof text === 'string') parts.push(text);
      }
    }
    return parts.length > 0 ? parts.join('') : null;
  }
  return null;
}

/**
 * Return the body of the first fenced code block (```json ... ``` or
 * ``` ... ```) using linear scans, or null when no complete fence exists.
 */
function extractCodeFence(text: string): string | null {
  const start = text.indexOf('```');
  if (start === -1) return null;
  let bodyStart = start + 3;
  const newline = text.indexOf('\n', bodyStart);
  if (newline !== -1) bodyStart = newline + 1;
  const end = text.indexOf('```', bodyStart);
  if (end === -1) return null;
  return text.slice(bodyStart, end).trim();
}

/**
 * Parse a JSON object from model output, tolerating markdown code fences and
 * leading/trailing prose around a single top-level object.  Returns
 * `undefined` when no candidate parses.
 */
export function parseJsonObjectCandidate(content: string): unknown {
  const trimmed = content.trim();
  const candidates: string[] = [trimmed];
  const fence = extractCodeFence(trimmed);
  if (fence !== null) candidates.push(fence);
  const first = trimmed.indexOf('{');
  const last = trimmed.lastIndexOf('}');
  if (first !== -1 && last > first) candidates.push(trimmed.slice(first, last + 1));
  for (const candidate of candidates) {
    try {
      return JSON.parse(candidate);
    } catch {
      // Try the next candidate.
    }
  }
  return undefined;
}

function sanitizeForPrompt(value: unknown): unknown {
  if (typeof value === 'number') {
    return Number.isFinite(value) ? Number(value.toFixed(6)) : null;
  }
  if (Array.isArray(value)) return value.map(sanitizeForPrompt);
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [key, entry] of Object.entries(value as Record<string, unknown>)) {
      out[key] = sanitizeForPrompt(entry);
    }
    return out;
  }
  return value;
}

const ADVISOR_SYSTEM_PROMPT = [
  'You are a time-series forecasting model router.',
  'You receive aggregate per-group validation metrics for several forecasting models',
  'and a few label-free descriptive statistics of each series group.',
  'Choose the model expected to minimize the requested metric for each group, or an',
  'ensemble with non-negative weights summing to 1 over the listed models.',
  'Groups you omit inherit defaultModel, so only list groups that differ from it.',
  'Never invent model names. Keep rationales short (at most 12 words); omit',
  'per-decision rationale and confidence when they add nothing.',
  'Respond with one compact JSON object (no indentation or newlines) and nothing else:',
  '{"decisions":[{"groupId":"<group id>","mode":"select","model":"<model name>"},',
  '{"groupId":"<group id>","mode":"ensemble","weights":{"<model>":<number>}}],',
  '"defaultModel":"<model name>","rationale":"<short summary>"}',
  'Use "mode":"default" for a group that inherits defaultModel. Omit "weights" for',
  'select/default decisions and "model" for ensemble decisions.',
].join('\n');

/**
 * Build the chat messages for an advisor request.  The user message is a
 * compact JSON document containing only aggregate metrics and profiles (no
 * raw observation arrays).
 */
export function buildAdvisorPrompt(
  input: AdvisorInput,
  metric: AdvisorMetric = input.metric,
): readonly AdvisorChatMessage[] {
  const payload = sanitizeForPrompt({
    task: 'select-or-ensemble-forecast-models',
    metric,
    models: [...input.modelNames],
    overall: input.overall,
    groups: input.groups.map((group) => ({
      id: group.id,
      seriesCount: group.seriesCount,
      profile: group.profile,
      metrics: group.metrics,
    })),
  });
  return [
    { role: 'system', content: ADVISOR_SYSTEM_PROMPT },
    { role: 'user', content: JSON.stringify(payload) },
  ];
}

/** Context used to validate an advisor response. */
export interface AdvisorParseContext {
  readonly modelNames: readonly string[];
  readonly groupIds: readonly string[];
  readonly metric: AdvisorMetric;
  readonly defaultModel: string;
  /** Maximum stored rationale length (default 500). */
  readonly maxRationaleLength?: number;
}

function parseMode(value: unknown): 'default' | 'select' | 'ensemble' {
  if (value === 'default' || value === 'select' || value === 'ensemble') return value;
  throw new LlmAdvisorError(
    `Advisor decision mode must be "select", "ensemble" or "default", got ${JSON.stringify(value)}.`,
  );
}

function parseWeights(value: unknown, context: AdvisorParseContext): Record<string, number> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new LlmAdvisorError(
      'Ensemble decision weights must be an object mapping model to weight.',
    );
  }
  const out: Record<string, number> = {};
  let sum = 0;
  for (const [name, raw] of Object.entries(value as Record<string, unknown>)) {
    if (!context.modelNames.includes(name)) {
      throw new LlmAdvisorError(`Advisor weights reference unknown model "${name}".`);
    }
    if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < 0) {
      throw new LlmAdvisorError(`Advisor weight for "${name}" must be a finite number >= 0.`);
    }
    if (raw > 0) {
      out[name] = raw;
      sum += raw;
    }
  }
  if (!(sum > 0)) {
    throw new LlmAdvisorError('Advisor ensemble weights must sum to a positive value.');
  }
  for (const name of Object.keys(out)) out[name] = out[name]! / sum;
  return out;
}

/**
 * Parse and strictly validate an LLM advisor response.
 *
 * @throws {LlmAdvisorError} when the payload is malformed, references unknown
 *         models or groups, has duplicate group decisions or invalid weights.
 */
export function parseAdvisorPlan(
  content: string,
  context: AdvisorParseContext,
  model?: string,
): AdvisorPlan {
  const raw: unknown = parseJsonObjectCandidate(content);
  if (raw === undefined) {
    const snippet = content.replace(/\s+/g, ' ').trim();
    const bounded = snippet.length > 200 ? `${snippet.slice(0, 200)}…` : snippet;
    throw new LlmAdvisorError(
      bounded.length > 0
        ? `Advisor response is not valid JSON: ${bounded}`
        : 'Advisor response is not valid JSON.',
    );
  }
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new LlmAdvisorError('Advisor response must be a JSON object.');
  }
  const record = raw as Record<string, unknown>;
  const maxRationale = context.maxRationaleLength ?? 500;
  const clampRationale = (value: unknown): string => {
    if (typeof value !== 'string') return '';
    return value.length > maxRationale ? value.slice(0, maxRationale) : value;
  };
  const decisionsRaw = record.decisions;
  if (decisionsRaw !== undefined && !Array.isArray(decisionsRaw)) {
    throw new LlmAdvisorError('Advisor response "decisions" must be an array.');
  }
  const decisions: AdvisorDecision[] = [];
  const seenGroups = new Set<string | null>();
  for (const entry of (decisionsRaw as unknown[] | undefined) ?? []) {
    if (!entry || typeof entry !== 'object' || Array.isArray(entry)) {
      throw new LlmAdvisorError('Each advisor decision must be an object.');
    }
    const item = entry as Record<string, unknown>;
    let groupId: string | null;
    if (item.groupId === null || item.groupId === undefined) {
      groupId = null;
    } else if (typeof item.groupId === 'string') {
      if (!context.groupIds.includes(item.groupId)) {
        throw new LlmAdvisorError(`Advisor decision references unknown group "${item.groupId}".`);
      }
      groupId = item.groupId;
    } else {
      throw new LlmAdvisorError('Advisor decision groupId must be a string or null.');
    }
    if (seenGroups.has(groupId)) {
      throw new LlmAdvisorError(
        `Duplicate advisor decision for group ${groupId === null ? 'null' : `"${groupId}"`}.`,
      );
    }
    seenGroups.add(groupId);
    const mode = parseMode(item.mode);
    let modelName: string | undefined;
    let weights: Record<string, number> | undefined;
    if (mode === 'select') {
      if (typeof item.model !== 'string' || !context.modelNames.includes(item.model)) {
        throw new LlmAdvisorError(
          `Select decision must reference a known model, got ${JSON.stringify(item.model)}.`,
        );
      }
      modelName = item.model;
    } else if (mode === 'ensemble') {
      weights = parseWeights(item.weights, context);
    }
    let confidence = 0.5;
    if (item.confidence !== undefined) {
      if (typeof item.confidence !== 'number' || !Number.isFinite(item.confidence)) {
        throw new LlmAdvisorError('Advisor decision confidence must be a finite number.');
      }
      confidence = Math.max(0, Math.min(1, item.confidence));
    }
    decisions.push({
      groupId,
      mode,
      ...(modelName !== undefined ? { model: modelName } : {}),
      ...(weights !== undefined ? { weights } : {}),
      confidence,
      rationale: clampRationale(item.rationale),
    });
  }
  let defaultModel = context.defaultModel;
  if (record.defaultModel !== undefined) {
    if (
      typeof record.defaultModel !== 'string' ||
      !context.modelNames.includes(record.defaultModel)
    ) {
      throw new LlmAdvisorError(
        `Advisor defaultModel must be one of the candidate models, got ${JSON.stringify(record.defaultModel)}.`,
      );
    }
    defaultModel = record.defaultModel;
  }
  return {
    source: 'llm',
    metric: context.metric,
    defaultModel,
    decisions,
    rationale: clampRationale(record.rationale),
    ...(model !== undefined ? { model } : {}),
  };
}

/** Options for {@link LlmForecastAdvisor}. */
export interface LlmForecastAdvisorOptions {
  /** Metric used when the input does not specify one (default: input metric). */
  readonly metric?: AdvisorMetric;
  /** Per-call timeout override forwarded to the client. */
  readonly timeoutMs?: number;
  /** Fall back to the deterministic heuristic on any LLM failure (default true). */
  readonly allowFallback?: boolean;
  /** Policy options forwarded to the fallback {@link heuristicAdvisorPlan} (e.g. `{ policy: 'blend' }`). */
  readonly heuristic?: HeuristicAdvisorOptions;
  /** Maximum rationale length stored in the plan (default 500). */
  readonly maxRationaleLength?: number;
  /** Optional prompt builder override (defaults to {@link buildAdvisorPrompt}). */
  readonly buildPrompt?: (
    input: AdvisorInput,
    metric: AdvisorMetric,
  ) => readonly AdvisorChatMessage[];
  /** Optional response parser override (defaults to {@link parseAdvisorPlan}). */
  readonly parsePlan?: (
    content: string,
    context: AdvisorParseContext,
    model?: string,
  ) => AdvisorPlan;
}

function defaultModelFor(input: AdvisorInput, metric: AdvisorMetric): string {
  const best = finiteBestModel(input.overall, input.modelNames, metric);
  return best ? best.model : input.modelNames[0]!;
}

/**
 * Optional LLM-backed advisor: asks the model for per-group routing or
 * ensemble decisions, validates the response strictly and optionally falls
 * back to {@link heuristicAdvisorPlan} when the LLM is unavailable or returns
 * an invalid plan.
 */
export class LlmForecastAdvisor implements ForecastAdvisor {
  private readonly client: AdvisorLlmClient;
  private readonly options: LlmForecastAdvisorOptions;

  constructor(client: AdvisorLlmClient, options: LlmForecastAdvisorOptions = {}) {
    if (!client || typeof client.complete !== 'function') {
      throw new ConfigValidationError('LlmForecastAdvisor requires a client with complete().');
    }
    this.client = client;
    this.options = options;
  }

  /** Metric this advisor evaluates recommendations with. */
  get metric(): AdvisorMetric {
    return this.options.metric ?? 'wql';
  }

  /**
   * Request a recommendation plan for the given evidence.
   *
   * @throws {LlmAdvisorError} when the LLM fails or returns an invalid plan and
   *         `allowFallback === false`.
   */
  async recommend(input: AdvisorInput, metricOverride?: AdvisorMetric): Promise<AdvisorPlan> {
    const metric = metricOverride ?? this.options.metric ?? input.metric;
    const fallback = (reason: string): AdvisorPlan => {
      const plan = heuristicAdvisorPlan(input, metric, this.options.heuristic);
      return {
        ...plan,
        source: 'heuristic',
        rationale: `${plan.rationale} (LLM unavailable: ${reason})`,
      };
    };
    try {
      const messages = this.options.buildPrompt
        ? this.options.buildPrompt(input, metric)
        : buildAdvisorPrompt(input, metric);
      const content =
        this.options.timeoutMs !== undefined
          ? await this.client.complete(messages, { timeoutMs: this.options.timeoutMs })
          : await this.client.complete(messages);
      const context: AdvisorParseContext = {
        modelNames: input.modelNames,
        groupIds: input.groups.map((group) => group.id),
        metric,
        defaultModel: defaultModelFor(input, metric),
        ...(this.options.maxRationaleLength !== undefined
          ? { maxRationaleLength: this.options.maxRationaleLength }
          : {}),
      };
      const parse = this.options.parsePlan ?? parseAdvisorPlan;
      return parse(content, context, this.client.model);
    } catch (error) {
      if (this.options.allowFallback === false) {
        if (error instanceof LlmAdvisorError) throw error;
        throw new LlmAdvisorError(`LLM advisor failed: ${errorMessage(error)}`);
      }
      return fallback(errorMessage(error));
    }
  }
}

// ---------------------------------------------------------------------------
// Learned router advisor
// ---------------------------------------------------------------------------

/** Options for {@link LearnedRouterAdvisor}. */
export interface LearnedRouterAdvisorOptions {
  /** Metric used when neither the call nor the input specifies one. */
  readonly metric?: AdvisorMetric;
  /** `select` (default) chooses one model per series; `blend` mixes top-K models. */
  readonly mode?: 'select' | 'blend';
  /** Softmax temperature in log-relative-loss units (default 0.1). */
  readonly temperature?: number;
  /** Maximum models mixed by `blend` (default 3). */
  readonly topK?: number;
  /** Heuristic options used when no series evidence is available. */
  readonly fallback?: HeuristicAdvisorOptions;
  /** Fall back to the heuristic when series evidence is absent (default true). */
  readonly allowFallback?: boolean;
}

/**
 * Learned per-series router advisor.  A fitted {@link LearnedRouterModel}
 * predicts relative losses from label-free features and either selects the
 * best model or blends the top-K models per series.  The advisor implements
 * the generic {@link ForecastAdvisor} contract; when the evidence contains no
 * series features it can fall back to {@link heuristicAdvisorPlan}.
 */
export class LearnedRouterAdvisor implements ForecastAdvisor {
  private readonly model: LearnedRouterModel;
  private readonly options: LearnedRouterAdvisorOptions;
  private readonly mode: 'select' | 'blend';
  private readonly temperature: number;
  private readonly topK: number;

  constructor(model: LearnedRouterModel, options: LearnedRouterAdvisorOptions = {}) {
    if (
      !model ||
      typeof model.predict !== 'function' ||
      typeof model.choose !== 'function' ||
      typeof model.weights !== 'function'
    ) {
      throw new ConfigValidationError('LearnedRouterAdvisor requires a fitted LearnedRouterModel.');
    }
    const mode = options.mode ?? 'select';
    if (mode !== 'select' && mode !== 'blend') {
      throw new ConfigValidationError(
        `Learned router mode must be "select" or "blend", got ${JSON.stringify(mode)}.`,
      );
    }
    const temperature = options.temperature ?? 0.1;
    if (!Number.isFinite(temperature) || temperature <= 0) {
      throw new ConfigValidationError(
        `Learned router temperature must be a positive finite number, got ${String(temperature)}.`,
      );
    }
    const topK = options.topK ?? 3;
    if (!Number.isInteger(topK) || topK < 1) {
      throw new ConfigValidationError(
        `Learned router topK must be a positive integer, got ${String(topK)}.`,
      );
    }
    this.model = model;
    this.options = options;
    this.mode = mode;
    this.temperature = temperature;
    this.topK = topK;
  }

  /** Metric this advisor evaluates recommendations with. */
  get metric(): AdvisorMetric {
    return this.options.metric ?? 'wql';
  }

  /**
   * Produce a per-series recommendation plan from label-free series features.
   *
   * @throws {ConfigValidationError} when no series evidence is present and
   *         fallback is disabled.
   */
  async recommend(input: AdvisorInput, metricOverride?: AdvisorMetric): Promise<AdvisorPlan> {
    const metric = metricOverride ?? this.options.metric ?? input.metric;
    const series = input.series;
    if (!series || series.length === 0) {
      if (this.options.allowFallback === false) {
        throw new ConfigValidationError(
          'Learned router requires series evidence; provide input.series or enable fallback.',
        );
      }
      const plan = heuristicAdvisorPlan(input, metric, this.options.fallback);
      return {
        ...plan,
        rationale: `${plan.rationale} (learned router unavailable: no series features)`,
      };
    }
    const overallBest = finiteBestModel(input.overall, this.model.modelNames, metric);
    const defaultModel = overallBest?.model ?? this.model.modelNames[0]!;
    const decisions: AdvisorDecision[] = [];
    for (const entry of series) {
      const predicted = this.model.predict(entry.features);
      const ranked = this.model.modelNames
        .map((name, order) => ({ name, value: predicted[name]!, order }))
        .sort((a, b) => a.value - b.value || a.order - b.order);
      const best = ranked[0]!;
      const runnerUp = ranked[1]?.value ?? null;
      const confidence =
        runnerUp !== null && Math.abs(runnerUp) > 1e-12
          ? Math.max(0, Math.min(1, (runnerUp - best.value) / Math.max(Math.abs(runnerUp), 1e-12)))
          : 1;
      if (this.mode === 'blend') {
        const weights = this.model.weights(entry.features, {
          temperature: this.temperature,
          topK: this.topK,
        });
        decisions.push({
          seriesId: entry.id,
          groupId: entry.groupId,
          mode: 'ensemble',
          weights,
          confidence,
          rationale:
            `learned router blended ${Object.keys(weights).length} models for ${entry.id} ` +
            `(best predicted ${best.name} ${best.value.toFixed(6)})`,
        });
      } else {
        decisions.push({
          seriesId: entry.id,
          groupId: entry.groupId,
          mode: 'select',
          model: best.name,
          confidence,
          rationale:
            `learned router selected ${best.name} for ${entry.id} ` +
            `(predicted log-loss ${best.value.toFixed(6)})`,
        });
      }
    }
    return {
      source: 'learned',
      metric,
      defaultModel,
      decisions,
      rationale:
        `learned router: ${decisions.length}/${series.length} series routed across ` +
        `${this.model.modelNames.length} models (${this.model.featureCount} features, alpha=${this.model.alpha})`,
      model: 'learned-router-v1',
    };
  }
}

// ---------------------------------------------------------------------------
// End-to-end pipeline
// ---------------------------------------------------------------------------

/** Options for {@link orchestrateForecasts}. */
export interface OrchestrationPipelineOptions extends OrchestrationRunOptions {
  /** Metric used to evaluate recommendations (default `wql`). */
  readonly metric?: AdvisorMetric;
  /**
   * Optional advisor; when omitted the deterministic heuristic is used.  Any
   * {@link ForecastAdvisor} implementation can be injected (built-in LLM
   * advisor, a function adapter, a learned router or an optimizer).
   */
  readonly advisor?: ForecastAdvisor;
  /** Options for the built-in heuristic advisor (used only when `advisor` is omitted). */
  readonly heuristic?: HeuristicAdvisorOptions;
  /**
   * Cut causal rolling-origin windows from each series' own history and use
   * the resulting backtest metrics as advisor evidence.  This adapts the plan
   * to unlabeled series without leaking future labels; the main run still
   * forecasts the full history of every series.
   */
  readonly backtest?: RollingOriginOptions;
}

/** Summary of an internal rolling-origin backtest used as advisor evidence. */
export interface OrchestrationBacktest {
  /** Number of validation windows cut from history. */
  readonly windows: number;
  /** Number of input series that produced windows. */
  readonly seriesCount: number;
  readonly run: OrchestrationRunResult;
  readonly input: AdvisorInput;
}

/** Full orchestration outcome (run, evidence, plan and recommended forecasts). */
export interface OrchestrationOutcome {
  readonly run: OrchestrationRunResult;
  readonly input: AdvisorInput;
  readonly plan: AdvisorPlan;
  readonly application: AdvisorApplication;
  readonly recommendedMetrics: MetricSummary | null;
  readonly recommendedNormalizedMase: number | null;
  /** Present when `backtest` options were passed to `orchestrateForecasts`. */
  readonly backtest?: OrchestrationBacktest;
}

/**
 * Run all models in parallel, build the evidence, obtain a recommendation
 * (LLM when an advisor is supplied, deterministic heuristic otherwise) and
 * apply it to produce recommended forecasts plus their scores.
 */
export async function orchestrateForecasts(
  options: OrchestrationPipelineOptions,
): Promise<OrchestrationOutcome> {
  const metric = options.metric ?? options.advisor?.metric ?? 'wql';
  const windows = options.backtest
    ? createRollingOriginSeries(options.series, options.backtest)
    : null;
  if (windows !== null && windows.length === 0) {
    throw new ConfigValidationError(
      'Rolling-origin backtest produced no windows: every history is shorter than the validation horizon plus one observation.',
    );
  }
  const run = await runParallelOrchestration(options);
  let backtest: OrchestrationBacktest | undefined;
  let input: AdvisorInput;
  let validationContext: AdvisorRecommendContext | undefined;
  if (windows !== null) {
    const backtestRun = await runParallelOrchestration({
      models: options.models,
      series: windows,
      ...(options.concurrency !== undefined ? { concurrency: options.concurrency } : {}),
      ...(options.cache !== undefined ? { cache: options.cache } : {}),
    });
    const backtestInput = buildAdvisorInput(backtestRun, windows, metric);
    const groupMetricsByGroup: Record<string, Readonly<Record<string, MetricSummary>>> = {};
    for (const group of backtestInput.groups) groupMetricsByGroup[group.id] = group.metrics;
    // Group evidence comes from the backtest, while per-series router
    // features are computed on the production run so series-scoped decisions
    // align with the series being recommended.
    input = {
      ...backtestInput,
      series: buildAdvisorSeriesEvidence(
        run,
        options.series,
        run.modelNames,
        groupMetricsByGroup,
        metric,
      ),
    };
    backtest = {
      windows: windows.length,
      seriesCount: options.series.length,
      run: backtestRun,
      input: backtestInput,
    };
    validationContext = { validationRun: backtestRun, validationSeries: windows };
  } else {
    input = buildAdvisorInput(run, options.series, metric);
  }
  const plan = options.advisor
    ? await options.advisor.recommend(input, options.metric, validationContext)
    : heuristicAdvisorPlan(input, metric, options.heuristic);
  const application = applyAdvisorPlan({
    plan,
    forecastsByModel: run.forecasts,
    series: options.series,
  });
  return {
    run,
    input,
    plan,
    application,
    recommendedMetrics: scoreOrchestrationForecasts(options.series, application.forecasts),
    recommendedNormalizedMase: normalizedMaseForForecasts(options.series, application.forecasts),
    ...(backtest !== undefined ? { backtest } : {}),
  };
}
