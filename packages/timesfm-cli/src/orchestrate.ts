/**
 * Multi-model orchestration for the TimesFM CLI.
 *
 * Reads a CSV file, runs several forecasting backends over the same series,
 * derives an offline routing plan (deterministic heuristic, a serialized
 * learned router or an OpenAI-compatible LLM advisor) and writes the
 * recommended forecasts as JSON or CSV.
 *
 * @module orchestrate
 */

import * as fs from 'node:fs';
import { stringify } from 'csv-stringify/sync';

import {
  AgenticAdvisor,
  createDeterministicAgentPolicy,
  createForecastConfig,
  createLlmAgentPolicy,
  createOpenAiCompatibleAdvisorClient,
  defaultModelPath,
  heuristicAdvisorPlan,
  LearnedRouterAdvisor,
  LearnedRouterModel,
  LlmForecastAdvisor,
  orchestrateForecasts,
  TimesFMModel,
  type AdvisorLlmClient,
  type AdvisorMetric,
  type FetchLike,
  type ForecastAdvisor,
  type HeuristicAdvisorOptions,
  type OrchestrationModel,
  type OrchestrationOutcome,
  type OrchestrationSeries,
} from '@agentix-e/timesfm-core';
import {
  createChronos2Forecaster,
  createChronos3Forecaster,
  defaultChronos2ModelPath,
  defaultChronos3ModelPath,
  type Chronos3ForecastOutput,
} from '@agentix-e/timesfm-node';

import { parseCSVData, removeTrailingNaN, type CSVForecastLogger } from './csv-forecast.js';

/** Minimal probabilistic forecast shape shared with GIFT-Eval scoring. */
interface QuantileForecast {
  readonly point: readonly number[];
  readonly quantiles: readonly (readonly number[])[];
}

/** Supported model backends for orchestration. */
export type OrchestrateModelKind = 'timesfm' | 'chronos2' | 'chronos3';

/** One model requested by the CLI. */
export interface OrchestrateModelSpec {
  readonly kind: OrchestrateModelKind;
  /** Override the model display name (defaults to the backend name). */
  readonly name?: string;
  /** Path to the ONNX model (defaults to the backend's cached model path). */
  readonly modelPath?: string;
}

/** Loaded orchestration model plus its cleanup hook. */
export interface LoadedOrchestrationModel {
  readonly model: OrchestrationModel;
  dispose(): Promise<void>;
}

/** Context passed to model factories. */
export interface OrchestrateModelContext {
  readonly maxContext: number;
  readonly horizon: number;
  readonly trendDifferencing: boolean;
}

/** Injectable backend factories (tests replace these with in-memory models). */
export interface OrchestrateModelFactories {
  timesfm(
    spec: OrchestrateModelSpec,
    context: OrchestrateModelContext,
  ): Promise<LoadedOrchestrationModel>;
  chronos2(
    spec: OrchestrateModelSpec,
    context: OrchestrateModelContext,
  ): Promise<LoadedOrchestrationModel>;
  chronos3(
    spec: OrchestrateModelSpec,
    context: OrchestrateModelContext,
  ): Promise<LoadedOrchestrationModel>;
}

/** Advisor strategies supported by the CLI. */
export type OrchestrateAdvisorKind = 'heuristic' | 'learned' | 'llm' | 'agentic' | 'agentic-llm';

/** Rolling-origin backtest configuration. */
export interface OrchestrateBacktestOptions {
  readonly folds?: number;
  readonly horizon?: number;
}

/** Options for {@link orchestrateCSV}. */
export interface OrchestrateCSVOptions {
  readonly inputPath: string;
  readonly horizon: number;
  readonly dateCol: string;
  readonly valueCols?: string[];
  /** Frequency string used for MASE scaling and seasonality (default `D`). */
  readonly frequency?: string;
  /** Group id shared by all series in the CSV (default `csv`). */
  readonly group?: string;
  /** Shared context cap in steps (default 2048). */
  readonly maxContext?: number;
  readonly models: readonly OrchestrateModelSpec[];
  readonly metric?: AdvisorMetric;
  readonly advisor?: OrchestrateAdvisorKind;
  /** Path to a serialized {@link LearnedRouterModel} JSON file. */
  readonly routerModelPath?: string;
  readonly learnedMode?: 'select' | 'blend';
  readonly learnedTemperature?: number;
  readonly learnedTopK?: number;
  /** Heuristic options used as fallback and by the heuristic advisor. */
  readonly heuristic?: HeuristicAdvisorOptions;
  readonly llmBaseUrl?: string;
  readonly llmModel?: string;
  readonly llmApiKey?: string;
  readonly llmTimeoutMs?: number;
  readonly llmMaxTokens?: number;
  readonly llmRetries?: number;
  readonly llmRetryDelayMs?: number;
  /** Maximum tool-loop steps for the agentic advisor (default 8). */
  readonly agenticMaxSteps?: number;
  /** Confidence gate evaluated by the deterministic agent policy (default 0.05). */
  readonly agenticGate?: number;
  /** Bootstrap resamples used by the deterministic agent policy (default 200). */
  readonly agenticBootstrapSamples?: number;
  /** Rolling-origin backtest options; `null` disables backtesting. */
  readonly backtest?: OrchestrateBacktestOptions | null;
  readonly concurrency?: number;
  readonly trendDifferencing?: boolean;
  readonly outputPath?: string;
  readonly outputFormat?: 'json' | 'csv';
  readonly logger?: CSVForecastLogger;
  /** Injection points (primarily for tests). */
  readonly modelFactories?: Partial<OrchestrateModelFactories>;
  readonly advisorInstance?: ForecastAdvisor;
  readonly llmClient?: AdvisorLlmClient;
  readonly llmFetchFn?: FetchLike;
}

/** Result returned by {@link orchestrateCSV}. */
export interface OrchestrateCSVResult {
  readonly outcome: OrchestrationOutcome;
  readonly series: readonly OrchestrationSeries[];
  readonly models: readonly string[];
}

const DEFAULT_LOG: CSVForecastLogger = {
  info: (message: string) => console.error(message),
  error: (message: string) => console.error(message),
};

const MODEL_NAMES: Readonly<Record<OrchestrateModelKind, string>> = {
  timesfm: 'timesfm-2.5',
  chronos2: 'chronos-2',
  chronos3: 'chronos-3',
};

const VALID_KINDS: readonly OrchestrateModelKind[] = ['timesfm', 'chronos2', 'chronos3'];
const VALID_ADVISORS: readonly OrchestrateAdvisorKind[] = [
  'heuristic',
  'learned',
  'llm',
  'agentic',
  'agentic-llm',
];
const QUANTILE_KEYS = ['q10', 'q20', 'q30', 'q40', 'q50', 'q60', 'q70', 'q80', 'q90'] as const;

/** Normalize a model display name and validate the spec. */
export function resolveModelName(spec: OrchestrateModelSpec): string {
  if (!spec || !VALID_KINDS.includes(spec.kind)) {
    throw new Error(
      `Unsupported model kind "${String(spec?.kind)}" (expected ${VALID_KINDS.join(', ')}).`,
    );
  }
  const name = (spec.name ?? MODEL_NAMES[spec.kind]).trim();
  if (name.length === 0) {
    throw new Error(`Model name for "${spec.kind}" must be a non-empty string.`);
  }
  return name;
}

function toContext(history: readonly number[], maxContext: number): Float32Array {
  const cleaned = removeTrailingNaN(Float32Array.from(history));
  const keep = Math.min(cleaned.length, maxContext);
  return cleaned.subarray(cleaned.length - keep);
}

function toQuantileForecast(
  pointRow: Float32Array,
  quantileRows: readonly Float32Array[],
  horizon: number,
): QuantileForecast {
  const point = new Array<number>(horizon);
  for (let h = 0; h < horizon; h++) point[h] = pointRow[h]!;
  const quantiles: number[][] = [];
  for (let q = 1; q <= 9; q++) {
    const row = quantileRows[q]!;
    const values = new Array<number>(horizon);
    for (let h = 0; h < horizon; h++) values[h] = row[h]!;
    quantiles.push(values);
  }
  return { point, quantiles };
}

function chronos3Forecast(output: Chronos3ForecastOutput, horizon: number): QuantileForecast {
  return toQuantileForecast(output.pointForecast[0]!, output.quantileForecast[0]!, horizon);
}

/** Default backend factories backed by the Node ONNX runtimes. */
export const defaultOrchestrateModelFactories: OrchestrateModelFactories = {
  async timesfm(spec, context) {
    const modelPath = spec.modelPath ?? defaultModelPath();
    const model = await TimesFMModel.fromPretrained({ modelPath });
    const alignedContext = Math.ceil(context.maxContext / 32) * 32;
    const alignedHorizon = Math.min(1024, Math.ceil(context.horizon / 128) * 128);
    model.compile(
      createForecastConfig(
        { maxContext: alignedContext, maxHorizon: alignedHorizon },
        model.modelConfig,
      ),
    );
    const name = resolveModelName(spec);
    return {
      model: {
        name,
        async forecast(series) {
          const target = toContext(series.history, context.maxContext);
          const out = await model.forecast(context.horizon, [target]);
          const point = new Array<number>(context.horizon);
          const pointRow = out.pointForecast[0]!;
          for (let h = 0; h < context.horizon; h++) point[h] = pointRow[h]!;
          const quantiles: number[][] = [];
          for (let q = 1; q <= 9; q++) {
            const row = out.quantileForecast[0]![q]!;
            const values = new Array<number>(context.horizon);
            for (let h = 0; h < context.horizon; h++) values[h] = row[h]!;
            quantiles.push(values);
          }
          return { point, quantiles };
        },
      },
      async dispose() {
        await model.dispose();
      },
    };
  },
  async chronos2(spec, context) {
    const modelPath = spec.modelPath ?? defaultChronos2ModelPath();
    const forecaster = await createChronos2Forecaster(modelPath, {
      maxContext: context.maxContext,
    });
    const name = resolveModelName(spec);
    return {
      model: {
        name,
        async forecast(series) {
          const target = toContext(series.history, context.maxContext);
          const out = await forecaster.forecast({ targets: [target], horizon: context.horizon });
          const point = new Array<number>(context.horizon);
          const pointRow = out.pointForecast[0]!;
          for (let h = 0; h < context.horizon; h++) point[h] = pointRow[h]!;
          const quantiles: number[][] = [];
          for (let q = 1; q <= 9; q++) {
            const row = out.quantileForecast[0]![q]!;
            const values = new Array<number>(context.horizon);
            for (let h = 0; h < context.horizon; h++) values[h] = row[h]!;
            quantiles.push(values);
          }
          return { point, quantiles };
        },
      },
      async dispose() {
        await forecaster.dispose();
      },
    };
  },
  async chronos3(spec, context) {
    const modelPath = spec.modelPath ?? defaultChronos3ModelPath();
    const forecaster = await createChronos3Forecaster(modelPath, {
      maxContext: context.maxContext,
      trendDifferencing: context.trendDifferencing,
    });
    const name = resolveModelName(spec);
    return {
      model: {
        name,
        async forecast(series) {
          const target = toContext(series.history, context.maxContext);
          const out = await forecaster.forecast({
            targets: [target],
            horizon: context.horizon,
            trendDifferencing: context.trendDifferencing,
          });
          return chronos3Forecast(out, context.horizon);
        },
      },
      async dispose() {
        await forecaster.dispose();
      },
    };
  },
};

function validateHorizon(value: number): number {
  if (!Number.isInteger(value) || value < 1) {
    throw new Error(`horizon must be a positive integer, got ${String(value)}.`);
  }
  return value;
}

function validateMaxContext(value: number): number {
  if (!Number.isInteger(value) || value < 1) {
    throw new Error(`maxContext must be a positive integer, got ${String(value)}.`);
  }
  return value;
}

function validateModels(models: readonly OrchestrateModelSpec[]): void {
  if (!Array.isArray(models) || models.length === 0) {
    throw new Error('At least one model is required (pass --models).');
  }
  const names = new Set<string>();
  for (const spec of models) {
    const name = resolveModelName(spec);
    if (names.has(name)) {
      throw new Error(`Duplicate model name "${name}" in --models.`);
    }
    names.add(name);
  }
}

function resolveAdvisor(
  options: OrchestrateCSVOptions,
  metric: AdvisorMetric,
): ForecastAdvisor | undefined {
  if (options.advisorInstance) return options.advisorInstance;
  const kind = options.advisor ?? 'heuristic';
  if (!VALID_ADVISORS.includes(kind)) {
    throw new Error(
      `Unsupported advisor "${String(kind)}" (expected ${VALID_ADVISORS.join(', ')}).`,
    );
  }
  if (kind === 'heuristic') return undefined;
  if (kind === 'learned') {
    if (!options.routerModelPath) {
      throw new Error('--advisor learned requires --router-model <path>.');
    }
    const raw = JSON.parse(fs.readFileSync(options.routerModelPath, 'utf-8')) as unknown;
    const model = LearnedRouterModel.fromJSON(raw);
    return new LearnedRouterAdvisor(model, {
      metric,
      ...(options.learnedMode !== undefined ? { mode: options.learnedMode } : {}),
      ...(options.learnedTemperature !== undefined
        ? { temperature: options.learnedTemperature }
        : {}),
      ...(options.learnedTopK !== undefined ? { topK: options.learnedTopK } : {}),
      ...(options.heuristic !== undefined ? { fallback: options.heuristic } : {}),
    });
  }
  if (kind === 'agentic' || kind === 'agentic-llm') {
    const maxSteps = options.agenticMaxSteps ?? 8;
    if (!Number.isInteger(maxSteps) || maxSteps < 1) {
      throw new Error(`agenticMaxSteps must be a positive integer, got ${String(maxSteps)}.`);
    }
    if (kind === 'agentic') {
      const gate = options.agenticGate ?? 0.05;
      if (!Number.isFinite(gate) || gate < 0 || gate > 1) {
        throw new Error(`agenticGate must be a number in [0, 1], got ${String(gate)}.`);
      }
      const bootstrapSamples = options.agenticBootstrapSamples ?? 200;
      if (!Number.isInteger(bootstrapSamples) || bootstrapSamples < 1) {
        throw new Error(
          `agenticBootstrapSamples must be a positive integer, got ${String(bootstrapSamples)}.`,
        );
      }
      return new AgenticAdvisor({
        metric,
        maxSteps,
        policy: createDeterministicAgentPolicy({ gate, bootstrapSamples }),
        ...(options.heuristic !== undefined ? { fallback: options.heuristic } : {}),
      });
    }
    const client =
      options.llmClient ??
      createOpenAiCompatibleAdvisorClient({
        ...(options.llmBaseUrl !== undefined ? { baseUrl: options.llmBaseUrl } : {}),
        ...(options.llmModel !== undefined ? { model: options.llmModel } : {}),
        ...(options.llmApiKey !== undefined ? { apiKey: options.llmApiKey } : {}),
        ...(options.llmTimeoutMs !== undefined ? { timeoutMs: options.llmTimeoutMs } : {}),
        ...(options.llmMaxTokens !== undefined ? { maxTokens: options.llmMaxTokens } : {}),
        ...(options.llmRetries !== undefined ? { retries: options.llmRetries } : {}),
        ...(options.llmRetryDelayMs !== undefined ? { retryDelayMs: options.llmRetryDelayMs } : {}),
        ...(options.llmFetchFn !== undefined ? { fetchFn: options.llmFetchFn } : {}),
      });
    return new AgenticAdvisor({
      metric,
      maxSteps,
      policy: createLlmAgentPolicy(client),
      model: client.model ?? options.llmModel ?? 'agentic-llm',
      ...(options.heuristic !== undefined ? { fallback: options.heuristic } : {}),
    });
  }
  const client =
    options.llmClient ??
    createOpenAiCompatibleAdvisorClient({
      ...(options.llmBaseUrl !== undefined ? { baseUrl: options.llmBaseUrl } : {}),
      ...(options.llmModel !== undefined ? { model: options.llmModel } : {}),
      ...(options.llmApiKey !== undefined ? { apiKey: options.llmApiKey } : {}),
      ...(options.llmTimeoutMs !== undefined ? { timeoutMs: options.llmTimeoutMs } : {}),
      ...(options.llmMaxTokens !== undefined ? { maxTokens: options.llmMaxTokens } : {}),
      ...(options.llmRetries !== undefined ? { retries: options.llmRetries } : {}),
      ...(options.llmRetryDelayMs !== undefined ? { retryDelayMs: options.llmRetryDelayMs } : {}),
      ...(options.llmFetchFn !== undefined ? { fetchFn: options.llmFetchFn } : {}),
    });
  return new LlmForecastAdvisor(client, {
    metric,
    ...(options.heuristic !== undefined ? { heuristic: options.heuristic } : {}),
  });
}

function loadSeries(options: OrchestrateCSVOptions, log: CSVForecastLogger): OrchestrationSeries[] {
  const horizon = validateHorizon(options.horizon);
  const { series } = parseCSVData(options.inputPath, options.dateCol, options.valueCols);
  if (series.size === 0) {
    throw new Error(`No numeric series found in ${options.inputPath}.`);
  }
  const frequency = options.frequency ?? 'D';
  const group = options.group ?? 'csv';
  const result: OrchestrationSeries[] = [];
  for (const [name, values] of series) {
    const history = Array.from(removeTrailingNaN(values));
    if (history.length === 0) {
      log.info(`Skipping empty series "${name}".`);
      continue;
    }
    result.push({ id: name, group, frequency, history, horizon });
  }
  if (result.length === 0) {
    throw new Error(`No non-empty series found in ${options.inputPath}.`);
  }
  return result;
}

function buildJsonOutput(
  outcome: OrchestrationOutcome,
  series: readonly OrchestrationSeries[],
  models: readonly string[],
  metric: AdvisorMetric,
): Record<string, unknown> {
  const choicesById = new Map(
    outcome.application.choices.map((choice) => [choice.seriesId, choice]),
  );
  const seriesOut: Record<string, unknown> = {};
  for (let index = 0; index < series.length; index++) {
    const item = series[index]!;
    const forecast = outcome.application.forecasts[index];
    const choice = choicesById.get(item.id);
    const entry: Record<string, unknown> = {
      model: choice?.model ?? null,
      weights: choice?.weights ?? null,
      confidence: choice?.confidence ?? 1,
      rationale: choice?.rationale ?? null,
    };
    if (forecast) {
      entry.point_forecast = [...forecast.point];
      const quantiles: Record<string, number[]> = {};
      for (let q = 0; q < QUANTILE_KEYS.length; q++) {
        quantiles[QUANTILE_KEYS[q]!] = [...forecast.quantiles[q]!];
      }
      entry.quantiles = quantiles;
    }
    seriesOut[item.id] = entry;
  }
  return {
    models: [...models],
    metric,
    horizon: series[0]?.horizon ?? null,
    plan: outcome.plan,
    series: seriesOut,
    models_summary: outcome.run.summaries,
    errors: outcome.run.errors,
    recommended_metrics: outcome.recommendedMetrics,
    recommended_normalized_mase: outcome.recommendedNormalizedMase,
    ...(outcome.backtest
      ? {
          backtest: {
            windows: outcome.backtest.windows,
            seriesCount: outcome.backtest.seriesCount,
            models_summary: outcome.backtest.run.summaries,
          },
        }
      : {}),
  };
}

function buildCsvRows(
  outcome: OrchestrationOutcome,
  series: readonly OrchestrationSeries[],
): Array<Record<string, string | number>> {
  const choicesById = new Map(
    outcome.application.choices.map((choice) => [choice.seriesId, choice]),
  );
  const rows: Array<Record<string, string | number>> = [];
  for (let index = 0; index < series.length; index++) {
    const item = series[index]!;
    const forecast = outcome.application.forecasts[index];
    if (!forecast) continue;
    const choice = choicesById.get(item.id);
    const label = choice?.model ?? (choice?.weights ? JSON.stringify(choice.weights) : 'default');
    for (let h = 0; h < forecast.point.length; h++) {
      rows.push({
        series_id: item.id,
        horizon_step: h + 1,
        model: label,
        point_forecast: forecast.point[h]!,
        q10: forecast.quantiles[0]![h]!,
        q50: forecast.quantiles[4]![h]!,
        q90: forecast.quantiles[8]![h]!,
      });
    }
  }
  return rows;
}

function writeOutput(
  options: OrchestrateCSVOptions,
  outcome: OrchestrationOutcome,
  series: readonly OrchestrationSeries[],
  models: readonly string[],
  metric: AdvisorMetric,
  log: CSVForecastLogger,
): void {
  const format = options.outputFormat ?? 'json';
  if (format !== 'json' && format !== 'csv') {
    throw new Error(`Unsupported output format "${String(format)}" (expected json or csv).`);
  }
  if (format === 'json') {
    const json = JSON.stringify(buildJsonOutput(outcome, series, models, metric), null, 2);
    if (options.outputPath) {
      fs.writeFileSync(options.outputPath, json);
      log.info(`Wrote JSON to ${options.outputPath}`);
    } else {
      process.stdout.write(json);
    }
    return;
  }
  const csv = stringify(buildCsvRows(outcome, series), { header: true });
  if (options.outputPath) {
    fs.writeFileSync(options.outputPath, csv);
    log.info(`Wrote CSV to ${options.outputPath}`);
  } else {
    process.stdout.write(csv);
  }
}

/**
 * Run the multi-model orchestration pipeline over a CSV file.
 *
 * The CSV is parsed once, every configured backend forecasts the same series,
 * an advisor (heuristic, serialized learned router or LLM) derives a routing
 * plan from validation evidence and the recommended forecasts are written as
 * JSON (default) or CSV.
 */
export async function orchestrateCSV(
  options: OrchestrateCSVOptions,
): Promise<OrchestrateCSVResult> {
  const log = options.logger ?? DEFAULT_LOG;
  validateModels(options.models);
  const metric: AdvisorMetric = options.metric ?? 'wql';
  if (!['wql', 'mase', 'mae'].includes(metric)) {
    throw new Error(`Unsupported metric "${String(metric)}" (expected wql, mase or mae).`);
  }
  const maxContext = validateMaxContext(options.maxContext ?? 2048);
  if (
    options.concurrency !== undefined &&
    (!Number.isInteger(options.concurrency) || options.concurrency < 1)
  ) {
    throw new Error(`concurrency must be a positive integer, got ${String(options.concurrency)}.`);
  }
  const series = loadSeries(options, log);
  const advisor = resolveAdvisor(options, metric);
  const factories: OrchestrateModelFactories = {
    ...defaultOrchestrateModelFactories,
    ...(options.modelFactories ?? {}),
  };
  const context: OrchestrateModelContext = {
    maxContext,
    horizon: validateHorizon(options.horizon),
    trendDifferencing: options.trendDifferencing ?? false,
  };
  const loaded: LoadedOrchestrationModel[] = [];
  try {
    for (const spec of options.models) {
      log.info(`Loading ${spec.kind} model...`);
      const factory = factories[spec.kind];
      loaded.push(await factory(spec, context));
    }
    const models = loaded.map((entry) => entry.model);
    const backtest = options.backtest === null ? undefined : (options.backtest ?? { folds: 1 });
    const outcome = await orchestrateForecasts({
      models,
      series,
      ...(options.concurrency !== undefined ? { concurrency: options.concurrency } : {}),
      metric,
      ...(advisor !== undefined ? { advisor } : {}),
      ...(options.heuristic !== undefined ? { heuristic: options.heuristic } : {}),
      ...(backtest !== undefined ? { backtest } : {}),
    });
    writeOutput(
      options,
      outcome,
      series,
      models.map((model) => model.name),
      metric,
      log,
    );
    return { outcome, series, models: models.map((model) => model.name) };
  } catch (error) {
    log.error(error instanceof Error ? error.message : String(error));
    throw error;
  } finally {
    await Promise.allSettled(loaded.map((entry) => entry.dispose()));
  }
}

/** Re-exported for tests and callers that build a heuristic plan directly. */
export { heuristicAdvisorPlan };
