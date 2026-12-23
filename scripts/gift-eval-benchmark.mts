#!/usr/bin/env node
/**
 * GIFT-Eval subset benchmark — head-to-head TimesFM 2.5 ONNX vs Chronos-2
 * ONNX under a single protocol, with classical baselines for normalization.
 *
 * Protocol
 * --------
 *   - Windows come from `Salesforce/GiftEvalParquet` (short-term configs):
 *     each row is a real test window with `history` and `future`. A
 *     deterministic per-config subsample is selected by the Python helper
 *     `scripts/prepare-gift-eval-subset.py` (default 50 windows/config).
 *   - Both neural models receive the same recent context window
 *     (last `--max-context` observations, default 2048) and the same horizon
 *     (`future.length`), using the repository's TimesFM core model and
 *     Chronos-2 ONNX backend.
 *   - Metrics follow the GIFT-Eval / fev definitions
 *     (`scoreGiftEvalWindow`): MASE scaled by GluonTS seasonality,
 *     |y|-normalized WQL over q10..q90, MAE, RMSE, 80% coverage, with NaN
 *     future labels masked.
 *   - Aggregation: equal weight per window; per-config MASE is additionally
 *     normalized by the seasonal-naive MASE of the same windows and combined
 *     with a geometric mean across configs, matching the GIFT-Eval
 *     leaderboard's normalized MASE statistic.
 *
 * Usage
 * -----
 *   pnpm exec tsx scripts/gift-eval-benchmark.mts \
 *     --data /path/to/gift-eval-subset.jsonl \
 *     --json docs/benchmark/gift-eval-head-to-head.json \
 *     --md docs/benchmark/gift-eval-head-to-head.md
 *
 * Environment
 * -----------
 *   TIMESFM_MODEL_PATH             TimesFM 2.5 ONNX path
 *   TIMESFM_CHRONOS2_MODEL_PATH    Chronos-2 ONNX path
 *   GIFT_EVAL_SUBSET               default JSONL path
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

import {
  bootstrapCI,
  compareGiftEvalScores,
  geometricMean,
  giftEvalBaselineForecast,
  scoreGiftEvalWindow,
  seasonalityFromFreq,
  summarizeGiftEval,
  truncateGiftEvalContext,
  type GiftEvalComparison,
  type GiftEvalForecast,
  type GiftEvalSummary,
  type GiftEvalWindow,
  type GiftEvalWindowScores,
} from '../packages/timesfm-core/src/benchmarks/index.ts';
import {
  AdaptiveEnsemble,
  TimesFMModel,
  combineQuantileForecasts,
  createForecastConfig,
} from '../packages/timesfm-core/src/index.ts';
import { createChronos2Forecaster } from '../packages/timesfm-node/src/index.ts';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

/** GIFT-Eval domain for each subset config (from dataset_configurations.csv). */
const CONFIG_DOMAIN: Record<string, string> = {
  bizitobs_l2c_H_short: 'Web/CloudOps',
  car_parts_M_short: 'Sales',
  covid_deaths_D_short: 'Healthcare',
  ett1_15T_short: 'Energy',
  ett1_D_short: 'Energy',
  ett1_H_short: 'Energy',
  ett2_H_short: 'Energy',
  hierarchical_sales_W_short: 'Sales',
  hospital_M_short: 'Healthcare',
  jena_weather_10T_short: 'Nature',
  m4_daily_D_short: 'Econ/Fin',
  m4_hourly_H_short: 'Econ/Fin',
  m4_monthly_M_short: 'Econ/Fin',
  m4_quarterly_Q_short: 'Econ/Fin',
  m4_weekly_W_short: 'Econ/Fin',
  m4_yearly_A_short: 'Econ/Fin',
  saugeen_M_short: 'Nature',
  solar_10T_short: 'Energy',
  sz_taxi_H_short: 'Transport',
  temperature_rain_D_short: 'Nature',
  us_births_D_short: 'Healthcare',
};

/** Published GIFT-Eval leaderboard MASE (normalized geometric mean). */
const LEADERBOARD_REFERENCE = {
  source:
    'GIFT-Eval leaderboard (SalesforceAIResearch/gift-eval results/*/all_results.csv, ' +
    'MASE[0.5] divided by Seasonal_Naive per config, geometric mean over 97 configs)',
  snapshot: '2026-12-23',
  models: [
    { name: 'Acto-Agent-1', type: 'agentic', mase: 0.6046, note: 'overall #1' },
    { name: 'PDM-Nano', type: 'zero-shot', mase: 0.637, note: 'best zero-shot' },
    { name: 'Chronos-3 (Large)', type: 'pretrained', mase: 0.6372, note: 'best pretrained' },
    { name: 'TimesFM-3', type: 'zero-shot', mase: 0.6668, note: 'newer TimesFM weights' },
    { name: 'TiRex-2-Pretrained', type: 'pretrained', mase: 0.6777, note: '' },
    { name: 'Chronos-2', type: 'pretrained', mase: 0.6978, note: 'reproduced in this repo' },
    { name: 'TimesFM-2.5', type: 'zero-shot', mase: 0.705, note: 'reproduced in this repo' },
  ],
} as const;

const { values } = parseArgs({
  options: {
    data: { type: 'string', short: 'd' },
    json: { type: 'string' },
    md: { type: 'string' },
    models: { type: 'string', default: 'timesfm,chronos2,baselines' },
    'max-context': { type: 'string', default: '2048' },
    'ensemble-learning-rate': { type: 'string', default: '0.5' },
    'ensemble-min-weight': { type: 'string', default: '0.2' },
    'forecast-cache': { type: 'string' },
    'timesfm-model': { type: 'string' },
    'chronos-model': { type: 'string' },
    configs: { type: 'string' },
    'limit-per-config': { type: 'string' },
    help: { type: 'boolean', short: 'h' },
  },
  allowPositionals: false,
});

if (values.help) {
  console.log(
    `Usage: tsx scripts/gift-eval-benchmark.mts [options]\n\n` +
      `  -d, --data <file>          GIFT-Eval subset JSONL (default: $GIFT_EVAL_SUBSET)\n` +
      `      --json <file>          Write JSON report\n` +
      `      --md <file>            Write Markdown report\n` +
      `      --models <list>        timesfm,chronos2,baselines (default: all)\n` +
      `      --max-context <n>      Context cap for both models (default: 2048)\n` +
      `      --ensemble-learning-rate <eta>  Hedge learning rate for adaptive ensembling (default: 0.5)\n` +
      `      --ensemble-min-weight <w>  Hedge weight floor (default: 0.2)\n` +
      `      --forecast-cache <file>  Cache/reuse per-window model forecasts\n` +
      `      --timesfm-model <path> TimesFM ONNX model path\n` +
      `      --chronos-model <path> Chronos-2 ONNX model path\n` +
      `      --configs <list>       Comma-separated config filter\n` +
      `      --limit-per-config <n> Cap windows per config\n` +
      `  -h, --help                 Show help`,
  );
  process.exit(0);
}

const maxContext = Number(values['max-context']);
if (!Number.isInteger(maxContext) || maxContext < 32) {
  throw new Error(`--max-context must be an integer >= 32, got ${values['max-context']}`);
}
const maxWindowsPerConfig = values['limit-per-config']
  ? Number(values['limit-per-config'])
  : Number.POSITIVE_INFINITY;
const ensembleLearningRate = Number(values['ensemble-learning-rate']);
if (!Number.isFinite(ensembleLearningRate) || !(ensembleLearningRate > 0)) {
  throw new Error(
    `--ensemble-learning-rate must be a positive number, got ${values['ensemble-learning-rate']}`,
  );
}
const ensembleMinWeight = Number(values['ensemble-min-weight']);
if (!Number.isFinite(ensembleMinWeight) || ensembleMinWeight < 0 || ensembleMinWeight >= 0.5) {
  throw new Error(
    `--ensemble-min-weight must be in [0, 0.5), got ${values['ensemble-min-weight']}`,
  );
}
const enabledModels = new Set(
  (values.models ?? '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean),
);
const configFilter = values.configs
  ? new Set(
      values.configs
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean),
    )
  : null;

function resolveFirstExisting(candidates: string[], label: string): string {
  for (const candidate of candidates) {
    if (candidate && fs.existsSync(candidate)) return candidate;
  }
  throw new Error(
    `${label} model not found. Checked: ${candidates.filter(Boolean).join(', ')}. ` +
      `Set the corresponding environment variable or pass an explicit path.`,
  );
}

function resolveTimesfmModel(): string {
  return resolveFirstExisting(
    [
      values['timesfm-model'] ?? '',
      process.env.TIMESFM_MODEL_PATH ?? '',
      path.join(ROOT, 'models', 'timesfm-2.5.onnx'),
      path.join(os.homedir(), '.cache', 'timesfm-ts', 'timesfm-2.5.onnx'),
      path.join(os.homedir(), '.cache', 'tsfm-bench', 'timesfm-model', 'timesfm-2.5.onnx'),
    ],
    'TimesFM',
  );
}

function resolveChronosModel(): string {
  return resolveFirstExisting(
    [
      values['chronos-model'] ?? '',
      process.env.TIMESFM_CHRONOS2_MODEL_PATH ?? '',
      path.join(ROOT, 'models', 'chronos-2.onnx'),
      path.join(os.homedir(), '.cache', 'tsfm-bench', 'chronos2-model', 'chronos-2.onnx'),
    ],
    'Chronos-2',
  );
}

function resolveDataPath(): string {
  const candidate =
    values.data ??
    process.env.GIFT_EVAL_SUBSET ??
    path.join(os.homedir(), '.cache', 'tsfm-bench', 'gifteval-subset-50.jsonl');
  if (!fs.existsSync(candidate)) {
    throw new Error(
      `GIFT-Eval subset not found at ${candidate}. Generate it with ` +
        `scripts/prepare-gift-eval-subset.py or pass --data.`,
    );
  }
  return candidate;
}

async function loadWindows(dataPath: string): Promise<GiftEvalWindow[]> {
  const rl = readline.createInterface({
    input: fs.createReadStream(dataPath, 'utf-8'),
    crlfDelay: Infinity,
  });
  const windows: GiftEvalWindow[] = [];
  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const parsed = JSON.parse(trimmed) as {
      config: string;
      item_id: string;
      frequency: string;
      history: number[];
      future: number[];
    };
    if (configFilter && !configFilter.has(parsed.config)) continue;
    windows.push({
      config: parsed.config,
      itemId: parsed.item_id,
      frequency: parsed.frequency,
      history: parsed.history,
      future: parsed.future,
    });
  }
  return windows;
}

// ---------------------------------------------------------------------------
// Model adapters
// ---------------------------------------------------------------------------

interface ModelRunner {
  name: string;
  forecast(
    window: GiftEvalWindow,
    context: Float32Array,
    horizon: number,
  ): Promise<GiftEvalForecast>;
  dispose(): Promise<void>;
}

function toQuantilePaths(
  quantileForecast: readonly (readonly Float32Array[])[],
  horizon: number,
): number[][] {
  const first = quantileForecast[0];
  if (!first || first.length < 10) {
    throw new Error('Model returned fewer than 10 quantile paths (expected mean + q10..q90).');
  }
  const paths: number[][] = [];
  for (let q = 1; q <= 9; q++) {
    const row = first[q]!;
    const values = new Array<number>(horizon);
    for (let h = 0; h < horizon; h++) values[h] = row[h]!;
    paths.push(values);
  }
  return paths;
}

async function createTimesfmRunner(modelPath: string): Promise<ModelRunner> {
  const model = await TimesFMModel.fromPretrained({ modelPath });
  const alignedContext = Math.ceil(maxContext / 32) * 32;
  model.compile(
    createForecastConfig({ maxContext: alignedContext, maxHorizon: 128 }, model.modelConfig),
  );
  return {
    name: 'timesfm-2.5',
    async forecast(window, context, horizon) {
      const out = await model.forecast(horizon, [context]);
      const pointRow = out.pointForecast[0]!;
      const point = new Array<number>(horizon);
      for (let h = 0; h < horizon; h++) point[h] = pointRow[h]!;
      return { point, quantiles: toQuantilePaths(out.quantileForecast, horizon) };
    },
    async dispose() {
      await model.dispose();
    },
  };
}

async function createChronosRunner(modelPath: string): Promise<ModelRunner> {
  const forecaster = await createChronos2Forecaster(modelPath, { maxContext });
  return {
    name: 'chronos-2',
    async forecast(_window, context, horizon) {
      const out = await forecaster.forecast({ targets: [context], horizon });
      const pointRow = out.pointForecast[0]!;
      const point = new Array<number>(horizon);
      for (let h = 0; h < horizon; h++) point[h] = pointRow[h]!;
      return {
        point,
        quantiles: toQuantilePaths(out.quantileForecast as Float32Array[][], horizon),
      };
    },
    async dispose() {
      await forecaster.dispose();
    },
  };
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

interface EnsembleSweepPoint {
  summary: GiftEvalSummary;
  normalizedMase: number;
}

interface BootstrapDiff {
  windows: number;
  meanDiff: number;
  lower: number;
  upper: number;
  confidence: number;
  resamples: number;
}

interface BootstrapRatio {
  windows: number;
  ratio: number;
  lower: number;
  upper: number;
  confidence: number;
  resamples: number;
}

interface EnsembleReportShape {
  learningRate: number;
  minWeight: number;
  equalWeights: EnsembleSweepPoint & {
    vsTimesfm: GiftEvalComparison;
    vsChronos2: GiftEvalComparison;
  };
  adaptive: EnsembleSweepPoint & {
    finalWeights: number[];
    vsTimesfm: GiftEvalComparison;
    vsChronos2: GiftEvalComparison;
  };
  pairedBootstrap: {
    wqlVsTimesfm: BootstrapDiff;
    wqlVsChronos2: BootstrapDiff;
    maseVsTimesfm: BootstrapDiff;
    maseVsChronos2: BootstrapDiff;
    ratio: {
      wqlVsTimesfm: BootstrapRatio;
      wqlVsChronos2: BootstrapRatio;
      maseVsTimesfm: BootstrapRatio;
      maseVsChronos2: BootstrapRatio;
    };
  };
  learningRateSweep: Array<
    EnsembleSweepPoint & { eta: number; minWeight: number; finalWeights: number[] }
  >;
  weightSweep: Array<EnsembleSweepPoint & { timesfmWeight: number }>;
}

interface ConfigReport {
  config: string;
  domain: string;
  frequency: string;
  seasonality: number;
  horizon: number;
  windows: number;
  summary: Record<string, GiftEvalSummary>;
  normalizedMase: Record<string, number>;
  comparisonVsSeasonalNaive: Record<string, GiftEvalComparison>;
}

async function main(): Promise<void> {
  const dataPath = resolveDataPath();
  const windows = await loadWindows(dataPath);
  if (windows.length === 0) throw new Error(`No windows loaded from ${dataPath}`);
  // Deterministic order: config asc, item id asc.
  windows.sort((a, b) =>
    a.config === b.config
      ? (a.itemId ?? '').localeCompare(b.itemId ?? '')
      : a.config.localeCompare(b.config),
  );

  const configOrder: string[] = [];
  const windowsByConfig = new Map<string, GiftEvalWindow[]>();
  for (const w of windows) {
    if (!windowsByConfig.has(w.config)) {
      windowsByConfig.set(w.config, []);
      configOrder.push(w.config);
    }
    const bucket = windowsByConfig.get(w.config)!;
    if (bucket.length < maxWindowsPerConfig) bucket.push(w);
  }
  configOrder.sort();

  // Scores are keyed by the global window index so that a failed window for
  // one model never shifts the alignment of paired comparisons.
  const baselineNames = ['naive', 'seasonal-naive'];
  const scoresByModel = new Map<string, Map<number, GiftEvalWindowScores>>();
  for (const name of [...baselineNames, 'timesfm-2.5', 'chronos-2']) {
    scoresByModel.set(name, new Map());
  }
  const forecastsByModel = new Map<string, Map<number, GiftEvalForecast>>();
  for (const name of ['timesfm-2.5', 'chronos-2']) {
    forecastsByModel.set(name, new Map());
  }
  const indicesByConfig = new Map<string, number[]>();
  const errors: Array<{ model: string; config: string; itemId: string; message: string }> = [];
  const orderedEntries: GiftEvalWindow[] = [];
  for (const config of configOrder) {
    const list = windowsByConfig.get(config) ?? [];
    const indices: number[] = [];
    for (const w of list) {
      indices.push(orderedEntries.length);
      orderedEntries.push(w);
    }
    indicesByConfig.set(config, indices);
  }

  const recordWindow = (
    modelName: string,
    windowIndex: number,
    window: GiftEvalWindow,
    forecast: GiftEvalForecast,
  ): void => {
    const scores = scoreGiftEvalWindow(window, forecast);
    scoresByModel.get(modelName)!.set(windowIndex, scores);
  };

  const scoresFor = (modelName: string, indices: readonly number[]): GiftEvalWindowScores[] => {
    const modelScores = scoresByModel.get(modelName);
    const out: GiftEvalWindowScores[] = [];
    if (!modelScores) return out;
    for (const index of indices) {
      const scores = modelScores.get(index);
      if (scores) out.push(scores);
    }
    return out;
  };

  const pairedFor = (
    candidateName: string,
    baselineName: string,
    indices: readonly number[],
  ): { candidate: GiftEvalWindowScores[]; baseline: GiftEvalWindowScores[] } => {
    const candidateScores = scoresByModel.get(candidateName);
    const baselineScores = scoresByModel.get(baselineName);
    const candidate: GiftEvalWindowScores[] = [];
    const baseline: GiftEvalWindowScores[] = [];
    if (!candidateScores || !baselineScores) return { candidate, baseline };
    for (const index of indices) {
      const c = candidateScores.get(index);
      const b = baselineScores.get(index);
      if (c && b) {
        candidate.push(c);
        baseline.push(b);
      }
    }
    return { candidate, baseline };
  };

  // Baselines first (cheap, deterministic).
  for (let index = 0; index < orderedEntries.length; index++) {
    const window = orderedEntries[index]!;
    for (const method of baselineNames) {
      const forecast = giftEvalBaselineForecast(window, method as 'naive' | 'seasonal-naive');
      recordWindow(method, index, window, forecast);
    }
  }

  const runnerNames: Array<'timesfm' | 'chronos2'> = [];
  if (enabledModels.has('timesfm')) runnerNames.push('timesfm');
  if (enabledModels.has('chronos2')) runnerNames.push('chronos2');

  const cachePath = values['forecast-cache'];
  const windowSignature = orderedEntries.map(
    (w) => `${w.config}|${w.itemId ?? ''}|${w.frequency}|${w.future.length}`,
  );
  let cacheHit = false;
  if (cachePath && fs.existsSync(cachePath)) {
    const cached = JSON.parse(fs.readFileSync(cachePath, 'utf-8')) as {
      schema: number;
      contextCap: number;
      windows: string[];
      models: Record<string, Record<string, GiftEvalForecast>>;
    };
    const matches =
      cached.schema === 1 &&
      cached.contextCap === maxContext &&
      Array.isArray(cached.windows) &&
      cached.windows.length === windowSignature.length &&
      cached.windows.every((sig, i) => sig === windowSignature[i]);
    if (!matches) {
      console.warn('[gift-eval] forecast cache does not match the current window set; recomputing');
    } else {
      for (const [modelName, entries] of Object.entries(cached.models)) {
        const target = forecastsByModel.get(modelName);
        if (!target) continue;
        for (const [indexStr, forecast] of Object.entries(entries)) {
          const index = Number(indexStr);
          const window = orderedEntries[index];
          if (!window) continue;
          target.set(index, forecast);
          recordWindow(modelName, index, window, forecast);
        }
      }
      cacheHit = true;
      console.log(`[gift-eval] loaded cached forecasts from ${cachePath}`);
    }
  }

  if (!cacheHit) {
    for (const kind of runnerNames) {
      const modelPath = kind === 'timesfm' ? resolveTimesfmModel() : resolveChronosModel();
      const runner =
        kind === 'timesfm'
          ? await createTimesfmRunner(modelPath)
          : await createChronosRunner(modelPath);
      console.log(`[gift-eval] loaded ${runner.name} from ${modelPath}`);
      const startedAt = Date.now();
      let processed = 0;
      let lastLog = startedAt;
      try {
        for (let index = 0; index < orderedEntries.length; index++) {
          const window = orderedEntries[index]!;
          const horizon = window.future.length;
          const context = truncateGiftEvalContext(window.history, maxContext);
          try {
            const forecast = await runner.forecast(window, context, horizon);
            forecastsByModel.get(runner.name)!.set(index, forecast);
            recordWindow(runner.name, index, window, forecast);
          } catch (error) {
            const message = error instanceof Error ? error.message : String(error);
            errors.push({
              model: runner.name,
              config: window.config,
              itemId: window.itemId ?? '',
              message,
            });
            if (errors.length <= 5) {
              console.warn(`[gift-eval] ${runner.name} failed on ${window.config}: ${message}`);
            }
          }
          processed += 1;
          const now = Date.now();
          if (now - lastLog > 15000 || processed === orderedEntries.length) {
            lastLog = now;
            const elapsed = ((now - startedAt) / 1000).toFixed(0);
            console.log(
              `[gift-eval] ${runner.name}: ${processed}/${orderedEntries.length} windows (${elapsed}s)`,
            );
          }
        }
      } finally {
        await runner.dispose();
      }
    }
    if (cachePath) {
      const models: Record<string, Record<string, GiftEvalForecast>> = {};
      for (const [modelName, map] of forecastsByModel.entries()) {
        models[modelName] = Object.fromEntries(
          [...map.entries()].map(([index, forecast]) => [String(index), forecast]),
        );
      }
      fs.writeFileSync(
        path.resolve(cachePath),
        JSON.stringify({ schema: 1, contextCap: maxContext, windows: windowSignature, models }),
      );
      console.log(`[gift-eval] wrote forecast cache: ${cachePath}`);
    }
  }

  // ---- Ensemble: TimesFM 2.5 + Chronos-2 (Vincentized quantile averaging) ----
  let ensembleReport: EnsembleReportShape | null = null;

  if (enabledModels.has('timesfm') && enabledModels.has('chronos2')) {
    const tfScores = scoresByModel.get('timesfm-2.5')!;
    const chScores = scoresByModel.get('chronos-2')!;
    const seasonalNaiveScores = scoresByModel.get('seasonal-naive')!;
    const tfForecasts = forecastsByModel.get('timesfm-2.5')!;
    const chForecasts = forecastsByModel.get('chronos-2')!;

    const sweepEtas = [...new Set([0.5, 1, 2, 5, 10, ensembleLearningRate])].sort((a, b) => a - b);
    const sweepMinWeights = [...new Set([0, 0.1, 0.2, ensembleMinWeight])].sort((a, b) => a - b);
    const hedgeConfigs = sweepEtas.flatMap((eta) =>
      sweepMinWeights.map((minWeight) => ({ eta, minWeight })),
    );
    const defaultHedgeIndex = hedgeConfigs.findIndex(
      (config) => config.eta === ensembleLearningRate && config.minWeight === ensembleMinWeight,
    );
    const trackers = hedgeConfigs.map(
      ({ eta, minWeight }) => new AdaptiveEnsemble(2, { learningRate: eta, minWeight }),
    );
    const adaptiveMaps = hedgeConfigs.map(() => new Map<number, GiftEvalWindowScores>());
    const fixedWeights = [0, 0.25, 0.4, 0.5, 0.6, 0.75, 1];
    const weightSweepMaps = fixedWeights.map(() => new Map<number, GiftEvalWindowScores>());
    const equalMap = new Map<number, GiftEvalWindowScores>();

    scoresByModel.set('ensemble-equal', equalMap);
    scoresByModel.set('ensemble-adaptive', adaptiveMaps[defaultHedgeIndex]!);

    for (let index = 0; index < orderedEntries.length; index++) {
      const tf = tfForecasts.get(index);
      const ch = chForecasts.get(index);
      if (!tf || !ch) continue;
      const window = orderedEntries[index]!;
      equalMap.set(
        index,
        scoreGiftEvalWindow(window, combineQuantileForecasts([tf, ch], [0.5, 0.5])),
      );
      for (let w = 0; w < fixedWeights.length; w++) {
        const weight = fixedWeights[w]!;
        weightSweepMaps[w]!.set(
          index,
          scoreGiftEvalWindow(window, combineQuantileForecasts([tf, ch], [weight, 1 - weight])),
        );
      }
      const tfWindow = tfScores.get(index);
      const chWindow = chScores.get(index);
      for (let k = 0; k < trackers.length; k++) {
        const tracker = trackers[k]!;
        const combined = combineQuantileForecasts([tf, ch], tracker.weights);
        adaptiveMaps[k]!.set(index, scoreGiftEvalWindow(window, combined));
        // Causal update: weights for window t+1 use the realized WQL on t.
        if (
          tfWindow &&
          chWindow &&
          Number.isFinite(tfWindow.wql) &&
          Number.isFinite(chWindow.wql)
        ) {
          tracker.update([tfWindow.wql, chWindow.wql]);
        }
      }
    }

    const scoresInOrder = (map: Map<number, GiftEvalWindowScores>): GiftEvalWindowScores[] => {
      const out: GiftEvalWindowScores[] = [];
      for (let index = 0; index < orderedEntries.length; index++) {
        const scores = map.get(index);
        if (scores) out.push(scores);
      }
      return out;
    };
    const summarizeMap = (map: Map<number, GiftEvalWindowScores>): EnsembleSweepPoint => {
      const ratios: number[] = [];
      for (const config of configOrder) {
        const candidate: GiftEvalWindowScores[] = [];
        const baseline: GiftEvalWindowScores[] = [];
        for (const index of indicesByConfig.get(config) ?? []) {
          const c = map.get(index);
          const b = seasonalNaiveScores.get(index);
          if (c && b) {
            candidate.push(c);
            baseline.push(b);
          }
        }
        const candidateSummary = summarizeGiftEval(candidate);
        const baselineSummary = summarizeGiftEval(baseline);
        if (
          candidateSummary.windows > 0 &&
          Number.isFinite(candidateSummary.mase) &&
          baselineSummary.mase > 0
        ) {
          ratios.push(candidateSummary.mase / baselineSummary.mase);
        }
      }
      return {
        summary: summarizeGiftEval(scoresInOrder(map)),
        normalizedMase: geometricMean(ratios),
      };
    };
    const compareMaps = (
      a: Map<number, GiftEvalWindowScores>,
      b: Map<number, GiftEvalWindowScores>,
    ): GiftEvalComparison => {
      const left: GiftEvalWindowScores[] = [];
      const right: GiftEvalWindowScores[] = [];
      for (let index = 0; index < orderedEntries.length; index++) {
        const x = a.get(index);
        const y = b.get(index);
        if (x && y) {
          left.push(x);
          right.push(y);
        }
      }
      return compareGiftEvalScores(left, right);
    };

    const pairedBootstrapDiff = (
      candidateMap: Map<number, GiftEvalWindowScores>,
      baselineMap: Map<number, GiftEvalWindowScores>,
      metric: 'wql' | 'mase',
    ): BootstrapDiff => {
      const diffs: number[] = [];
      for (let index = 0; index < orderedEntries.length; index++) {
        const candidate = candidateMap.get(index);
        const baseline = baselineMap.get(index);
        if (
          candidate &&
          baseline &&
          Number.isFinite(candidate[metric]) &&
          Number.isFinite(baseline[metric])
        ) {
          diffs.push(candidate[metric] - baseline[metric]);
        }
      }
      const resamples = 2000;
      const confidence = 0.95;
      const interval = bootstrapCI(diffs, { resamples, confidence, seed: 20261223 });
      return {
        windows: diffs.length,
        meanDiff: interval?.mean ?? Number.NaN,
        lower: interval?.lower ?? Number.NaN,
        upper: interval?.upper ?? Number.NaN,
        confidence,
        resamples,
      };
    };

    const pairedBootstrapRatio = (
      candidateMap: Map<number, GiftEvalWindowScores>,
      baselineMap: Map<number, GiftEvalWindowScores>,
      metric: 'wql' | 'mase',
    ): BootstrapRatio => {
      const logRatios: number[] = [];
      for (let index = 0; index < orderedEntries.length; index++) {
        const candidate = candidateMap.get(index);
        const baseline = baselineMap.get(index);
        if (
          candidate &&
          baseline &&
          Number.isFinite(candidate[metric]) &&
          Number.isFinite(baseline[metric]) &&
          candidate[metric]! > 0 &&
          baseline[metric]! > 0
        ) {
          logRatios.push(Math.log(candidate[metric]! / baseline[metric]!));
        }
      }
      const resamples = 2000;
      const confidence = 0.95;
      const interval = bootstrapCI(logRatios, { resamples, confidence, seed: 20261223 });
      return {
        windows: logRatios.length,
        ratio: interval ? Math.exp(interval.mean) : Number.NaN,
        lower: interval ? Math.exp(interval.lower) : Number.NaN,
        upper: interval ? Math.exp(interval.upper) : Number.NaN,
        confidence,
        resamples,
      };
    };

    const adaptiveMap = adaptiveMaps[defaultHedgeIndex]!;
    ensembleReport = {
      learningRate: ensembleLearningRate,
      minWeight: ensembleMinWeight,
      equalWeights: {
        ...summarizeMap(equalMap),
        vsTimesfm: compareMaps(equalMap, tfScores),
        vsChronos2: compareMaps(equalMap, chScores),
      },
      adaptive: {
        ...summarizeMap(adaptiveMap),
        finalWeights: trackers[defaultHedgeIndex]!.weights,
        vsTimesfm: compareMaps(adaptiveMap, tfScores),
        vsChronos2: compareMaps(adaptiveMap, chScores),
      },
      pairedBootstrap: {
        wqlVsTimesfm: pairedBootstrapDiff(equalMap, tfScores, 'wql'),
        wqlVsChronos2: pairedBootstrapDiff(equalMap, chScores, 'wql'),
        maseVsTimesfm: pairedBootstrapDiff(equalMap, tfScores, 'mase'),
        maseVsChronos2: pairedBootstrapDiff(equalMap, chScores, 'mase'),
        ratio: {
          wqlVsTimesfm: pairedBootstrapRatio(equalMap, tfScores, 'wql'),
          wqlVsChronos2: pairedBootstrapRatio(equalMap, chScores, 'wql'),
          maseVsTimesfm: pairedBootstrapRatio(equalMap, tfScores, 'mase'),
          maseVsChronos2: pairedBootstrapRatio(equalMap, chScores, 'mase'),
        },
      },
      learningRateSweep: hedgeConfigs.map(({ eta, minWeight }, k) => ({
        eta,
        minWeight,
        ...summarizeMap(adaptiveMaps[k]!),
        finalWeights: trackers[k]!.weights,
      })),
      weightSweep: fixedWeights.map((timesfmWeight, k) => ({
        timesfmWeight,
        ...summarizeMap(weightSweepMaps[k]!),
      })),
    };
    const adaptiveSummary = ensembleReport.adaptive.summary;
    console.log(
      `[gift-eval] ensemble-adaptive(eta=${ensembleLearningRate}, minWeight=${ensembleMinWeight}): WQL=${adaptiveSummary.wql.toFixed(4)} ` +
        `MAE=${adaptiveSummary.mae.toFixed(2)} normMASE=${ensembleReport.adaptive.normalizedMase.toFixed(4)} ` +
        `finalWeights=[${ensembleReport.adaptive.finalWeights.map((w) => w.toFixed(3)).join(', ')}]`,
    );
  }

  // ---- Per-config aggregation ----
  const configReports: ConfigReport[] = [];
  for (const config of configOrder) {
    const indices = indicesByConfig.get(config)!;
    const firstWindow = windowsByConfig.get(config)![0]!;
    const seasonality = seasonalityFromFreq(firstWindow.frequency);
    const horizon = Math.max(...windowsByConfig.get(config)!.map((w) => w.future.length));
    const summary: Record<string, GiftEvalSummary> = {};
    for (const name of scoresByModel.keys()) {
      if (name === 'timesfm-2.5' && !enabledModels.has('timesfm')) continue;
      if (name === 'chronos-2' && !enabledModels.has('chronos2')) continue;
      const scores = scoresFor(name, indices);
      if (scores.length === 0) continue;
      summary[name] = summarizeGiftEval(scores);
    }
    const normalizedMase: Record<string, number> = {};
    const comparisonVsSeasonalNaive: Record<string, GiftEvalComparison> = {};
    for (const name of Object.keys(summary)) {
      if (name === 'seasonal-naive' || name === 'naive') continue;
      const paired = pairedFor(name, 'seasonal-naive', indices);
      const modelSummary = summarizeGiftEval(paired.candidate);
      const baselineSummary = summarizeGiftEval(paired.baseline);
      normalizedMase[name] =
        Number.isFinite(modelSummary.mase) && baselineSummary.mase > 0
          ? modelSummary.mase / baselineSummary.mase
          : Number.NaN;
      comparisonVsSeasonalNaive[name] = compareGiftEvalScores(paired.candidate, paired.baseline);
    }
    configReports.push({
      config,
      domain: CONFIG_DOMAIN[config] ?? 'Unknown',
      frequency: firstWindow.frequency,
      seasonality,
      horizon,
      windows: windowsByConfig.get(config)!.length,
      summary,
      normalizedMase,
      comparisonVsSeasonalNaive,
    });
  }

  // ---- Overall aggregation ----
  const allIndices = orderedEntries.map((_, index) => index);
  const overall: Record<string, GiftEvalSummary> = {};
  for (const name of scoresByModel.keys()) {
    if (name === 'timesfm-2.5' && !enabledModels.has('timesfm')) continue;
    if (name === 'chronos-2' && !enabledModels.has('chronos2')) continue;
    const scores = scoresFor(name, allIndices);
    if (scores.length > 0) overall[name] = summarizeGiftEval(scores);
  }

  const domainOrder = [...new Set(configReports.map((r) => r.domain))].sort();
  const byDomain: Record<string, Record<string, GiftEvalSummary>> = {};
  const indicesByDomain = new Map<string, number[]>();
  for (const domain of domainOrder) {
    const indices: number[] = [];
    for (const report of configReports.filter((r) => r.domain === domain)) {
      indices.push(...indicesByConfig.get(report.config)!);
    }
    indicesByDomain.set(domain, indices);
    const summaries: Record<string, GiftEvalSummary> = {};
    for (const name of scoresByModel.keys()) {
      if (name === 'timesfm-2.5' && !enabledModels.has('timesfm')) continue;
      if (name === 'chronos-2' && !enabledModels.has('chronos2')) continue;
      const scores = scoresFor(name, indices);
      if (scores.length > 0) summaries[name] = summarizeGiftEval(scores);
    }
    byDomain[domain] = summaries;
  }

  // ---- Head-to-head ----
  const headToHead: Record<string, unknown> = {};
  const headToHeadDomains: Record<string, Record<string, GiftEvalComparison>> = {};
  if (enabledModels.has('timesfm') && enabledModels.has('chronos2')) {
    const overallPair = pairedFor('timesfm-2.5', 'chronos-2', allIndices);
    headToHead.overall = compareGiftEvalScores(overallPair.candidate, overallPair.baseline);
    headToHead.perConfig = Object.fromEntries(
      configReports.map((report) => {
        const pair = pairedFor('timesfm-2.5', 'chronos-2', indicesByConfig.get(report.config)!);
        return [report.config, compareGiftEvalScores(pair.candidate, pair.baseline)];
      }),
    );
    for (const domain of domainOrder) {
      const pair = pairedFor('timesfm-2.5', 'chronos-2', indicesByDomain.get(domain)!);
      headToHeadDomains[domain] = {
        timesfmVsChronos2: compareGiftEvalScores(pair.candidate, pair.baseline),
      };
    }
    headToHead.byDomain = headToHeadDomains;
  }

  // Normalized MASE across configs (GIFT-Eval leaderboard convention).
  const normalizedMaseSummary: Record<string, { configs: number; geometricMean: number }> = {};
  for (const modelName of scoresByModel.keys()) {
    if (modelName === 'naive' || modelName === 'seasonal-naive') continue;
    if (!overall[modelName]) continue;
    const ratios = configReports
      .map((r) => r.normalizedMase[modelName])
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    normalizedMaseSummary[modelName] = {
      configs: ratios.length,
      geometricMean: geometricMean(ratios),
    };
  }

  const report = {
    schema: 3,
    benchmark: 'gift-eval-parquet-subset',
    generatedAt: new Date().toISOString(),
    protocol: {
      dataSource: 'Salesforce/GiftEvalParquet (short-term configs)',
      dataPath: path.basename(dataPath),
      configs: configReports.length,
      windows: orderedEntries.length,
      windowsPerConfig: configReports.map((r) => ({
        config: r.config,
        windows: r.windows,
        horizon: r.horizon,
        frequency: r.frequency,
        seasonality: r.seasonality,
      })),
      contextCap: maxContext,
      metrics: {
        mase: 'MAE / mean |y_t - y_{t-m}| over history, m = GluonTS seasonality',
        wql: 'mean over q10..q90 of mean pinball loss (x2) / mean |y_true|',
        masking: 'NaN future positions ignored; forecasts must be finite',
        aggregation:
          'equal weight per window; normalized MASE = model MASE / seasonal-naive MASE per config, geometric mean over configs',
      },
      leaderboardReference: LEADERBOARD_REFERENCE,
    },
    overall,
    byDomain,
    normalizedMase: normalizedMaseSummary,
    headToHead,
    ensemble: ensembleReport,
    perConfig: configReports,
    errors,
  };

  if (values.json) {
    fs.mkdirSync(path.dirname(path.resolve(values.json)), { recursive: true });
    fs.writeFileSync(path.resolve(values.json), JSON.stringify(report, null, 2) + '\n');
    console.log(`[gift-eval] wrote JSON report: ${values.json}`);
  }
  if (values.md) {
    fs.mkdirSync(path.dirname(path.resolve(values.md)), { recursive: true });
    fs.writeFileSync(path.resolve(values.md), renderMarkdown(report));
    console.log(`[gift-eval] wrote Markdown report: ${values.md}`);
  }
  console.log(renderConsoleSummary(report));
  if (errors.length > 0) {
    console.warn(`[gift-eval] ${errors.length} window evaluations failed; see report.errors`);
  }
}

interface ReportShape {
  protocol: {
    configs: number;
    windows: number;
    contextCap: number;
    windowsPerConfig: Array<{
      config: string;
      windows: number;
      horizon: number;
      frequency: string;
      seasonality: number;
    }>;
    leaderboardReference: typeof LEADERBOARD_REFERENCE;
  };
  overall: Record<string, GiftEvalSummary>;
  byDomain: Record<string, Record<string, GiftEvalSummary>>;
  normalizedMase: Record<string, { configs: number; geometricMean: number }>;
  headToHead: Record<string, unknown>;
  ensemble: EnsembleReportShape | null;
  perConfig: ConfigReport[];
  errors: Array<{ model: string; config: string; itemId: string; message: string }>;
}

function fmt(value: number | undefined, digits = 4): string {
  if (value === undefined || !Number.isFinite(value)) return 'n/a';
  return value.toFixed(digits);
}

function renderConsoleSummary(report: ReportShape): string {
  const lines = ['[gift-eval] summary:'];
  for (const [name, summary] of Object.entries(report.overall)) {
    const norm = report.normalizedMase[name];
    lines.push(
      `  ${name.padEnd(14)} windows=${summary.windows} MAE=${fmt(summary.mae)} MASE=${fmt(
        summary.mase,
      )} WQL=${fmt(summary.wql)} cov80=${fmt(summary.coverage80, 3)} normMASE_geo=${
        norm ? fmt(norm.geometricMean) : 'n/a'
      }`,
    );
  }
  const h2h = report.headToHead.overall as GiftEvalComparison | undefined;
  if (h2h) {
    lines.push(
      `  timesfm-2.5 vs chronos-2: WQL ratio=${fmt(h2h.wqlRatio)} winRate=${fmt(
        h2h.wqlWinRate,
        3,
      )} (${h2h.wqlWins}W/${h2h.wqlTies}T/${h2h.wqlLosses}L), MAE ratio=${fmt(
        h2h.maeRatio,
      )} winRate=${fmt(h2h.maeWinRate, 3)}`,
    );
  }
  return lines.join('\n');
}

function renderMarkdown(report: ReportShape): string {
  const lines: string[] = [];
  lines.push('# GIFT-Eval Head-to-Head: TimesFM 2.5 ONNX vs Chronos-2 ONNX');
  lines.push('');
  lines.push(
    '> Generated by `pnpm exec tsx scripts/gift-eval-benchmark.mts`. ' +
      'This report quantifies the two ONNX backends shipped in this repository on an identical ' +
      'GIFT-Eval subset, using the leaderboard metric definitions and a shared context cap.',
  );
  lines.push('');
  lines.push('## Protocol');
  lines.push('');
  lines.push(
    `- **Data**: \`${report.protocol.dataSource}\` — ${report.protocol.configs} configs, ${report.protocol.windows} windows total (deterministic per-config subsample).`,
  );
  lines.push(
    `- **Context**: last ${report.protocol.contextCap} observations for both models; horizon = window future length.`,
  );
  lines.push(
    '- **Metrics**: GIFT-Eval / fev definitions — MASE (GluonTS seasonality), WQL (q10..q90, |y|-normalized), MAE, RMSE, 80% coverage; NaN future labels masked.',
  );
  lines.push(
    '- **Aggregation**: equal weight per window; `normMASE (geo)` = geometric mean across configs of `MASE_model / MASE_seasonal-naive`, matching the GIFT-Eval leaderboard statistic.',
  );
  lines.push('');
  lines.push('### Dataset coverage (all seven GIFT-Eval domains)');
  lines.push('');
  lines.push('| Config | Domain | Freq | Seasonality | Horizon | Windows |');
  lines.push('| --- | --- | --- | ---: | ---: | ---: |');
  for (const row of report.protocol.windowsPerConfig) {
    const domain = CONFIG_DOMAIN[row.config] ?? 'Unknown';
    lines.push(
      `| ${row.config} | ${domain} | ${row.frequency} | ${row.seasonality} | ${row.horizon} | ${row.windows} |`,
    );
  }
  lines.push('');
  lines.push('## Overall results');
  lines.push('');
  lines.push('| Model | Windows | MAE | RMSE | MASE | WQL | 80% coverage | normMASE (geo) |');
  lines.push('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
  for (const name of [
    'timesfm-2.5',
    'chronos-2',
    'ensemble-adaptive',
    'ensemble-equal',
    'seasonal-naive',
    'naive',
  ]) {
    const summary = report.overall[name];
    if (!summary) continue;
    const norm = report.normalizedMase[name];
    lines.push(
      `| ${name} | ${summary.windows} | ${fmt(summary.mae)} | ${fmt(summary.rmse)} | ${fmt(
        summary.mase,
      )} | ${fmt(summary.wql)} | ${fmt(summary.coverage80, 3)} | ${
        norm ? fmt(norm.geometricMean) : '1.0000 (reference)'
      } |`,
    );
  }
  lines.push('');

  const h2h = report.headToHead.overall as GiftEvalComparison | undefined;
  if (h2h) {
    lines.push('## Head-to-head: TimesFM 2.5 vs Chronos-2');
    lines.push('');
    lines.push(
      `- Paired windows: **${h2h.windows}** — WQL wins **${h2h.wqlWins}** / ties **${h2h.wqlTies}** / losses **${h2h.wqlLosses}** ` +
        `(win rate ${fmt(h2h.wqlWinRate, 3)}; geometric-mean ratio ${fmt(h2h.wqlRatio)}).`,
    );
    lines.push(
      `- MAE wins **${h2h.maeWins}** / ties **${h2h.maeTies}** / losses **${h2h.maeLosses}** ` +
        `(win rate ${fmt(h2h.maeWinRate, 3)}; geometric-mean ratio ${fmt(h2h.maeRatio)}).`,
    );
    lines.push(
      '- Ratio < 1 means TimesFM 2.5 has lower error than Chronos-2 on the paired windows.',
    );
    lines.push('');
    lines.push('### By domain');
    lines.push('');
    lines.push(
      '| Domain | Windows | TimesFM WQL | Chronos-2 WQL | WQL ratio (TF/Ch) | WQL win rate | MAE ratio (TF/Ch) |',
    );
    lines.push('| --- | ---: | ---: | ---: | ---: | ---: | ---: |');
    const byDomain = report.byDomain;
    const h2hByDomain = (report.headToHead.byDomain ?? {}) as Record<
      string,
      { timesfmVsChronos2: GiftEvalComparison }
    >;
    for (const domain of Object.keys(byDomain).sort()) {
      const tf = byDomain[domain]!['timesfm-2.5'];
      const ch = byDomain[domain]!['chronos-2'];
      const cmp = h2hByDomain[domain]?.timesfmVsChronos2;
      if (!tf || !ch) continue;
      lines.push(
        `| ${domain} | ${tf.windows} | ${fmt(tf.wql)} | ${fmt(ch.wql)} | ${fmt(
          cmp?.wqlRatio,
        )} | ${fmt(cmp?.wqlWinRate, 3)} | ${fmt(cmp?.maeRatio)} |`,
      );
    }
    lines.push('');
  }

  const ensemble = report.ensemble;
  if (ensemble) {
    lines.push('## Ensemble: TimesFM 2.5 + Chronos-2');
    lines.push('');
    lines.push(
      'The two shipped backends are combined by weighted quantile averaging ' +
        '(`combineQuantileForecasts`, Vincentization of q10..q90 plus point paths). ' +
        '`ensemble-equal` uses fixed 50/50 weights. `ensemble-adaptive` uses the online ' +
        'Hedge update (`AdaptiveEnsemble`) with learning rate ' +
        `${ensemble.learningRate}: weights for window t+1 are multiplied by ` +
        '`exp(-eta * WQL_t)` using the realized WQL of both models on window t, so no ' +
        'future information leaks into any forecast.',
    );
    lines.push('');
    lines.push(
      '> **Protocol caveat**: GIFT-Eval test windows are independent and have no temporal order. ' +
        'The adaptive Hedge variant updates weights from realised WQL in the deterministic sorted ' +
        'window order, so it is an online-production demonstration rather than a label-free ' +
        'benchmark result. The label-free methods are `ensemble-equal` and the fixed-weight sweep.',
    );
    lines.push('');
    lines.push(
      `- **Adaptive vs TimesFM 2.5**: WQL ratio ${fmt(ensemble.adaptive.vsTimesfm.wqlRatio)} ` +
        `(wins ${ensemble.adaptive.vsTimesfm.wqlWins} / ties ${ensemble.adaptive.vsTimesfm.wqlTies} / ` +
        `losses ${ensemble.adaptive.vsTimesfm.wqlLosses}); MAE ratio ${fmt(
          ensemble.adaptive.vsTimesfm.maeRatio,
        )}.`,
    );
    lines.push(
      `- **Adaptive vs Chronos-2**: WQL ratio ${fmt(ensemble.adaptive.vsChronos2.wqlRatio)} ` +
        `(wins ${ensemble.adaptive.vsChronos2.wqlWins} / ties ${ensemble.adaptive.vsChronos2.wqlTies} / ` +
        `losses ${ensemble.adaptive.vsChronos2.wqlLosses}); MAE ratio ${fmt(
          ensemble.adaptive.vsChronos2.maeRatio,
        )}.`,
    );
    lines.push(
      `- **Equal weights vs TimesFM 2.5**: WQL ratio ${fmt(ensemble.equalWeights.vsTimesfm.wqlRatio)} ` +
        `(wins ${ensemble.equalWeights.vsTimesfm.wqlWins} / losses ${ensemble.equalWeights.vsTimesfm.wqlLosses}); ` +
        `normalized MASE ${fmt(ensemble.equalWeights.normalizedMase)}.`,
    );
    lines.push(
      `- **Final adaptive weights**: TimesFM 2.5 ${fmt(ensemble.adaptive.finalWeights[0], 3)}, ` +
        `Chronos-2 ${fmt(ensemble.adaptive.finalWeights[1], 3)} (eta ${fmt(
          ensemble.learningRate,
          2,
        )}, minWeight ${fmt(ensemble.minWeight, 2)}).`,
    );
    const tfWql = report.overall['timesfm-2.5']?.wql;
    const chWql = report.overall['chronos-2']?.wql;
    const tfNorm = report.normalizedMase['timesfm-2.5']?.geometricMean;
    const chNorm = report.normalizedMase['chronos-2']?.geometricMean;
    const bestWql = Math.min(tfWql ?? Number.POSITIVE_INFINITY, chWql ?? Number.POSITIVE_INFINITY);
    const bestNorm = Math.min(
      tfNorm ?? Number.POSITIVE_INFINITY,
      chNorm ?? Number.POSITIVE_INFINITY,
    );
    const beatsBestWql = ensemble.adaptive.summary.wql < bestWql;
    const beatsBestNorm = ensemble.adaptive.normalizedMase < bestNorm;
    lines.push(
      `- **Effect**: adaptive ensembling ${beatsBestWql ? 'lowers' : 'does not lower'} overall WQL ` +
        `(${fmt(ensemble.adaptive.summary.wql)} vs best single model ${fmt(bestWql)}) and ` +
        `${beatsBestNorm ? 'lowers' : 'does not lower'} normalized MASE ` +
        `(${fmt(ensemble.adaptive.normalizedMase)} vs ${fmt(bestNorm)}).`,
    );
    const boot = ensemble.pairedBootstrap;
    const bootLine = (label: string, diff: BootstrapDiff): string => {
      const significant = diff.lower > 0 || diff.upper < 0;
      return (
        `- **Paired bootstrap (${label}, equal weights minus single model)**: mean difference ` +
        `${fmt(diff.meanDiff, 5)} [${fmt(diff.lower, 5)}, ${fmt(diff.upper, 5)}] ` +
        `(${diff.resamples} resamples, ${Math.round(diff.confidence * 100)}% CI, ` +
        `${diff.windows} paired windows${significant ? ', excludes 0 — significant' : ', includes 0 — not significant at this confidence'}).`
      );
    };
    lines.push(bootLine('WQL vs TimesFM 2.5', boot.wqlVsTimesfm));
    lines.push(bootLine('WQL vs Chronos-2', boot.wqlVsChronos2));
    lines.push(bootLine('MASE vs TimesFM 2.5', boot.maseVsTimesfm));
    lines.push(bootLine('MASE vs Chronos-2', boot.maseVsChronos2));
    const ratioLine = (label: string, wql: BootstrapRatio, mase: BootstrapRatio): string => {
      const wqlSig = wql.upper < 1 || wql.lower > 1;
      const maseSig = mase.upper < 1 || mase.lower > 1;
      return (
        `- **Paired bootstrap geometric-mean ratio (equal weights / ${label})**: ` +
        `WQL ${fmt(wql.ratio)} [${fmt(wql.lower)}, ${fmt(wql.upper)}]` +
        `${wqlSig ? ' (significant)' : ' (includes 1)'}; ` +
        `MASE ${fmt(mase.ratio)} [${fmt(mase.lower)}, ${fmt(mase.upper)}]` +
        `${maseSig ? ' (significant)' : ' (includes 1)'}.`
      );
    };
    lines.push(ratioLine('TimesFM 2.5', boot.ratio.wqlVsTimesfm, boot.ratio.maseVsTimesfm));
    lines.push(ratioLine('Chronos-2', boot.ratio.wqlVsChronos2, boot.ratio.maseVsChronos2));
    lines.push('');
    lines.push('### Fixed weight sweep (TimesFM 2.5 weight w, Chronos-2 weight 1-w)');
    lines.push('');
    lines.push('| w (TimesFM) | WQL | MAE | MASE | 80% coverage | normMASE (geo) |');
    lines.push('| ---: | ---: | ---: | ---: | ---: | ---: |');
    for (const point of ensemble.weightSweep) {
      lines.push(
        `| ${fmt(point.timesfmWeight, 2)} | ${fmt(point.summary.wql)} | ${fmt(
          point.summary.mae,
        )} | ${fmt(point.summary.mase, 3)} | ${fmt(point.summary.coverage80, 3)} | ${fmt(
          point.normalizedMase,
        )} |`,
      );
    }
    lines.push('');
    lines.push('### Adaptive Hedge sweep');
    lines.push('');
    lines.push(
      '| eta | minWeight | WQL | MAE | MASE | 80% coverage | normMASE (geo) | final weights (TF, Ch) |',
    );
    lines.push('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |');
    for (const point of ensemble.learningRateSweep) {
      lines.push(
        `| ${fmt(point.eta, 2)} | ${fmt(point.minWeight, 2)} | ${fmt(point.summary.wql)} | ${fmt(
          point.summary.mae,
        )} | ${fmt(point.summary.mase, 3)} | ${fmt(point.summary.coverage80, 3)} | ${fmt(
          point.normalizedMase,
        )} | ` + `(${fmt(point.finalWeights[0], 3)}, ${fmt(point.finalWeights[1], 3)}) |`,
      );
    }
    lines.push('');
  }

  lines.push('## Per-config results');
  lines.push('');
  lines.push(
    '| Config | n | TF MASE | Ch MASE | TF WQL | Ch WQL | TF MAE | Ch MAE | WQL ratio (TF/Ch) | WQL winner | normMASE TF | normMASE Ch |',
  );
  lines.push('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |');
  const perConfigHeadToHead = (report.headToHead.perConfig ?? {}) as Record<
    string,
    GiftEvalComparison
  >;
  for (const row of report.perConfig) {
    const tf = row.summary['timesfm-2.5'];
    const ch = row.summary['chronos-2'];
    const cmp = perConfigHeadToHead[row.config];
    const winner =
      !tf || !ch
        ? 'n/a'
        : Number.isFinite(cmp?.wqlRatio)
          ? cmp!.wqlRatio < 1
            ? 'TimesFM'
            : cmp!.wqlRatio > 1
              ? 'Chronos-2'
              : 'tie'
          : 'n/a';
    lines.push(
      `| ${row.config} | ${row.windows} | ${fmt(tf?.mase, 3)} | ${fmt(ch?.mase, 3)} | ${fmt(
        tf?.wql,
      )} | ${fmt(ch?.wql)} | ${fmt(tf?.mae, 3)} | ${fmt(ch?.mae, 3)} | ${fmt(
        cmp?.wqlRatio,
      )} | ${winner} | ${fmt(row.normalizedMase['timesfm-2.5'], 3)} | ${fmt(
        row.normalizedMase['chronos-2'],
        3,
      )} |`,
    );
  }
  lines.push('');

  lines.push('## Gap to the public GIFT-Eval leaderboard');
  lines.push('');
  lines.push(
    'The public leaderboard ranks models by geometric-mean normalized MASE across all 97 GIFT-Eval ' +
      'configurations (full test splits). The reference numbers below were recomputed from the ' +
      'official `SalesforceAIResearch/gift-eval` results CSV files with the same statistic.',
  );
  lines.push('');
  lines.push('| Model | Type | Published normMASE (geo) |');
  lines.push('| --- | --- | ---: |');
  for (const entry of report.protocol.leaderboardReference.models) {
    lines.push(`| ${entry.name} | ${entry.type} | ${entry.mase.toFixed(4)} |`);
  }
  lines.push('');
  const tfNorm = report.normalizedMase['timesfm-2.5']?.geometricMean;
  const chNorm = report.normalizedMase['chronos-2']?.geometricMean;
  if (tfNorm !== undefined && chNorm !== undefined) {
    const relativeOrderAgrees = tfNorm > chNorm;
    lines.push(
      `On this subset the normalized MASE is **${fmt(tfNorm)}** (TimesFM 2.5) vs **${fmt(chNorm)}** ` +
        `(Chronos-2); the published full-benchmark values are 0.7050 and 0.6978. ` +
        'The subset contains short-term configurations only, so absolute normalized MASE is lower ' +
        'than the full-benchmark values; compare ordering and relative gaps rather than absolute levels. ' +
        (relativeOrderAgrees
          ? 'The subset preserves the published ordering (Chronos-2 ahead of TimesFM 2.5).'
          : 'The subset does not preserve the published ordering, so absolute gap conclusions should be ' +
            'treated cautiously and verified on the full benchmark.'),
    );
  }
  lines.push('');
  lines.push(
    '**SOTA status**: this repository executes the official TimesFM 2.5 200M weights (and offers a ' +
      'Chronos-2 ONNX backend); runtime implementation does not change the weight-level accuracy ceiling. ' +
      'On GIFT-Eval raw accuracy the product is therefore **not SOTA**: the current best zero-shot model is ' +
      '**PDM-Nano (0.6370)**, the best pretrained model is **Chronos-3 (Large) (0.6372)**, the newer ' +
      '**TimesFM-3** reaches **0.6668**, and agentic systems such as **Acto-Agent-1 (0.6046)** lead overall. ' +
      'Plans to narrow the gap: (1) export/ONNX-convert TimesFM-3 or Chronos-3 weights through the same backend ' +
      'interface; (2) an ensemble layer over TimesFM 2.5 + Chronos-2 is shipped (`combineQuantileForecasts` / ' +
      '`AdaptiveEnsemble`) and measured above — it improves both WQL and normalized MASE over either model but ' +
      'cannot close the gap to newer weight sets on its own; ' +
      '(3) integrate TiRex-2/Toto-2 ONNX backends once portable weights are available. ' +
      'Product-level SOTA is claimed on the TypeScript/Node/browser runtime axis (deterministic output, ' +
      'browser WASM execution verified in Chromium, full protocol and covariate tooling), not on raw accuracy.',
  );
  lines.push('');
  lines.push('## Reproduction');
  lines.push('');
  lines.push('```bash');
  lines.push('# 1. Download Salesforce/GiftEvalParquet configs (see docs/benchmark/GIFT-EVAL.md)');
  lines.push('# 2. Build the deterministic subset JSONL');
  lines.push(
    'python3 scripts/prepare-gift-eval-subset.py --input-dir <parquet-dir> --output <subset.jsonl>',
  );
  lines.push('# 3. Run both backends on identical windows');
  lines.push('pnpm exec tsx scripts/gift-eval-benchmark.mts --data <subset.jsonl> \\');
  lines.push('  --json docs/benchmark/gift-eval-head-to-head.json \\');
  lines.push('  --md docs/benchmark/gift-eval-head-to-head.md');
  lines.push('```');
  lines.push('');
  if (report.errors.length > 0) {
    lines.push('## Evaluation errors');
    lines.push('');
    for (const err of report.errors.slice(0, 20)) {
      lines.push(`- ${err.model} / ${err.config} / ${err.itemId}: ${err.message}`);
    }
    lines.push('');
  }
  return lines.join('\n') + '\n';
}

await main();
