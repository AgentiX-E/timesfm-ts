#!/usr/bin/env node
/**
 * GIFT-Eval subset benchmark — head-to-head TimesFM 2.5, Chronos-2 and
 * Chronos-3 (Tiny/Mini/Small) ONNX under a single protocol, with classical baselines for
 * normalization and label-free ensemble combinations.
 *
 * Protocol
 * --------
 *   - Windows come from `Salesforce/GiftEvalParquet` (short-term configs):
 *     each row is a real test window with `history` and `future`. A
 *     deterministic per-config subsample is selected by the Python helper
 *     `scripts/prepare-gift-eval-subset.py` (default 50 windows/config).
 *   - Every neural model receives the same recent context window
 *     (last `--max-context` observations, default 2048; missing JSON `null`
 *     observations remain NaN / masked) and the same horizon (`future.length`),
 *     using the repository's TimesFM core model, Chronos-2 ONNX backend and
 *     Chronos-3 ONNX backend. When the Chronos-3 graph exposes `group_ids`,
 *     cross-learning is enabled (`--chronos3-cross-learning auto`): targets of
 *     one configuration are batched up to 128 by rolling-window index, so
 *     windows of the same series never share a batch (official GIFT-Eval
 *     protocol).
 *   - Metrics follow the GIFT-Eval / fev definitions
 *     (`scoreGiftEvalWindow`): MASE scaled by GluonTS seasonality,
 *     |y|-normalized WQL over q10..q90, MAE, RMSE, 80% coverage, with NaN
 *     future labels masked.
 *   - Aggregation: WQL follows GluonTS `MeanWeightedSumQuantileLoss`
 *     (total weighted quantile loss / total |y| within each config); all
 *     metrics are macro-averaged over configs (equal weight per config).
 *     Per-config MASE is additionally normalized by the seasonal-naive MASE
 *     of the same windows and combined with a geometric mean across configs,
 *     matching the GIFT-Eval leaderboard's normalized MASE statistic.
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
 *   TIMESFM_CHRONOS3_MODEL_PATH    Chronos-3 ONNX path
 *   GIFT_EVAL_SUBSET               default JSONL path
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

import {
  averageGiftEvalSummaries,
  bootstrapCI,
  compareGiftEvalScores,
  geometricMean,
  giftEvalBaselineForecast,
  giftEvalConfigInfo,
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
  isDailyOrCoarserFrequency,
} from '../packages/timesfm-core/src/index.ts';
import {
  createChronos2Forecaster,
  createChronos3Forecaster,
} from '../packages/timesfm-node/src/index.ts';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

/** Domain of a GIFT-Eval configuration (all 97 configs are catalogued). */
function configDomain(config: string): string {
  return giftEvalConfigInfo(config)?.domain ?? 'Unknown';
}

/** Horizon term (`short` | `medium` | `long`) of a configuration. */
function configTerm(config: string): string {
  return giftEvalConfigInfo(config)?.term ?? 'Unknown';
}

/** Published GIFT-Eval leaderboard MASE (normalized geometric mean, 97 configs). */
const LEADERBOARD_REFERENCE = {
  source:
    'GIFT-Eval leaderboard (SalesforceAIResearch/gift-eval results/*/all_results.csv, ' +
    'MASE[0.5] divided by Seasonal_Naive per config, geometric mean over 97 configs)',
  snapshot: '2026-12-24',
  models: [
    { name: 'Acto-Agent-1', type: 'agentic', mase: 0.6046, note: 'overall #1' },
    { name: 'EXAONE-Forecast-Agent', type: 'agentic', mase: 0.6099, note: 'agentic' },
    { name: 'TS-Evolve-v2', type: 'agentic', mase: 0.6179, note: 'agentic' },
    { name: 'TSRouter', type: 'agentic', mase: 0.6469, note: 'model router' },
    { name: 'TIMEHEDGE', type: 'agentic', mase: 0.6497, note: 'online model hedging' },
    { name: 'PDM-Nano', type: 'zero-shot', mase: 0.637, note: 'best zero-shot' },
    { name: 'Chronos-3 (Large)', type: 'pretrained', mase: 0.6372, note: 'best pretrained' },
    { name: 'Chronos-3 (Base)', type: 'pretrained', mase: 0.6445, note: 'Apache-2.0' },
    {
      name: 'Chronos-3 (Small)',
      type: 'pretrained',
      mase: 0.6514,
      note: 'Apache-2.0; best CPU point in this repo',
    },
    { name: 'Chronos-3 (Mini)', type: 'pretrained', mase: 0.6645, note: 'Apache-2.0' },
    { name: 'Chronos-3 (Tiny)', type: 'pretrained', mase: 0.6767, note: 'Apache-2.0' },
    { name: 'TimesFM-3', type: 'zero-shot', mase: 0.6668, note: 'unsupported (licence)' },
    { name: 'TiRex-2-Pretrained', type: 'pretrained', mase: 0.6777, note: 'Apache-2.0' },
    { name: 'Chronos-2', type: 'pretrained', mase: 0.6978, note: 'reproduced in this repo' },
    { name: 'TimesFM-2.5', type: 'zero-shot', mase: 0.705, note: 'reproduced in this repo' },
  ],
} as const;

const { values } = parseArgs({
  options: {
    data: { type: 'string', short: 'd' },
    json: { type: 'string' },
    md: { type: 'string' },
    models: { type: 'string', default: 'timesfm,chronos2,chronos3,baselines' },
    'max-context': { type: 'string', default: '2048' },
    'ensemble-learning-rate': { type: 'string', default: '0.5' },
    'ensemble-min-weight': { type: 'string', default: '0.2' },
    'forecast-cache': { type: 'string' },
    'timesfm-model': { type: 'string' },
    'chronos-model': { type: 'string' },
    'chronos3-model': { type: 'string', multiple: true },
    'chronos3-trend-differencing': { type: 'string', default: 'auto' },
    'chronos3-cross-learning': { type: 'string', default: 'auto' },
    'chronos3-batch-size': { type: 'string', default: '128' },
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
      `      --models <list>        timesfm,chronos2,chronos3,baselines (default: all)\n` +
      `      --max-context <n>      Context cap for both models (default: 2048)\n` +
      `      --ensemble-learning-rate <eta>  Hedge learning rate for adaptive ensembling (default: 0.5)\n` +
      `      --ensemble-min-weight <w>  Hedge weight floor (default: 0.2)\n` +
      `      --forecast-cache <file>  Cache/reuse per-window model forecasts\n` +
      `      --timesfm-model <path> TimesFM ONNX model path\n` +
      `      --chronos-model <path> Chronos-2 ONNX model path\n` +
      `      --chronos3-model <path> Chronos-3 ONNX model path (repeatable, e.g. --chronos3-model tiny.onnx --chronos3-model small.onnx)\n` +
      `      --chronos3-trend-differencing <auto|on|off>  Trend differencing mode (default: auto = daily or coarser)\n` +
      `      --chronos3-cross-learning <auto|on|off>  Cross-learning group attention (default: auto = when the model exposes group_ids)\n` +
      `      --chronos3-batch-size <n>  Max rows per cross-learning batch (default: 128; lower it for large --max-context)\n` +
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
const chronos3TrendMode = values['chronos3-trend-differencing'] as string;
if (!['auto', 'on', 'off'].includes(chronos3TrendMode)) {
  throw new Error(
    `--chronos3-trend-differencing must be auto, on or off, got ${chronos3TrendMode}`,
  );
}
const chronos3CrossMode = values['chronos3-cross-learning'] as string;
if (!['auto', 'on', 'off'].includes(chronos3CrossMode)) {
  throw new Error(`--chronos3-cross-learning must be auto, on or off, got ${chronos3CrossMode}`);
}
const chronos3BatchSize = Number(values['chronos3-batch-size']);
if (!Number.isInteger(chronos3BatchSize) || chronos3BatchSize < 1) {
  throw new Error(
    `--chronos3-batch-size must be a positive integer, got ${values['chronos3-batch-size']}`,
  );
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

/** Whether a model name is enabled by the `--models` selector. */
function modelEnabled(name: string): boolean {
  if (name === 'timesfm-2.5') return enabledModels.has('timesfm');
  if (name === 'chronos-2') return enabledModels.has('chronos2');
  if (chronos3Names.includes(name)) return enabledModels.has('chronos3');
  return true;
}

interface Chronos3Spec {
  /** Report/model key (e.g. `chronos-3-tiny`). */
  name: string;
  /** Resolved ONNX graph path. */
  path: string;
  /** Human-readable label (e.g. `Chronos-3 Tiny`). */
  label: string;
}

function chronos3LabelFor(name: string): string {
  const suffix = name.replace(/^chronos-3-?/, '');
  return `Chronos-3 ${suffix.replace(/^./, (c) => c.toUpperCase()) || 'Tiny'}`;
}

/**
 * Resolve the Chronos-3 checkpoint(s) to evaluate.
 *
 * `--chronos3-model` is repeatable and accepts `<path>` or `<name>=<path>`;
 * when omitted, `TIMESFM_CHRONOS3_MODEL_PATH` or the cached Tiny checkpoint is
 * used.  Every checkpoint shares the same forecaster options (context cap,
 * trend differencing, cross-learning and batch size).
 */
function parseChronos3Specs(): Chronos3Spec[] {
  const raw =
    values['chronos3-model'] && values['chronos3-model'].length > 0
      ? values['chronos3-model']
      : [process.env.TIMESFM_CHRONOS3_MODEL_PATH ?? ''];
  const entries = raw.filter((entry) => entry.length > 0);
  let files: Array<{ name?: string; file: string }>;
  if (entries.length === 0) {
    files = [
      {
        file: resolveFirstExisting(
          [
            path.join(ROOT, 'models', 'chronos-3-tiny.onnx'),
            path.join(os.homedir(), '.cache', 'tsfm-bench', 'chronos-3-tiny.onnx'),
            path.join(os.homedir(), '.cache', 'tsfm-bench', 'chronos-3-small.onnx'),
          ],
          'Chronos-3',
        ),
      },
    ];
  } else {
    files = entries.map((entry) => {
      const eq = entry.indexOf('=');
      const explicitName = eq > 0 ? entry.slice(0, eq) : undefined;
      const file = eq > 0 ? entry.slice(eq + 1) : entry;
      if (!fs.existsSync(file)) {
        throw new Error(`Chronos-3 model not found: ${file}`);
      }
      return { name: explicitName, file };
    });
  }
  const seen = new Set<string>();
  return files.map(({ name, file }) => {
    const derived = name ?? (path.basename(file, path.extname(file)) || 'chronos-3-tiny');
    if (seen.has(derived)) {
      throw new Error(
        `Duplicate Chronos-3 model name "${derived}"; pass <name>=<path> to disambiguate.`,
      );
    }
    seen.add(derived);
    return { name: derived, path: file, label: chronos3LabelFor(derived) };
  });
}

const chronos3Specs = parseChronos3Specs();
const chronos3Names = chronos3Specs.map((spec) => spec.name);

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

interface ModelRunnerEntry {
  index: number;
  window: GiftEvalWindow;
  context: Float32Array;
  horizon: number;
}

interface ModelRunner {
  name: string;
  /** Whether the runner can forecast a whole config group jointly. */
  crossLearning?: boolean;
  forecast(
    window: GiftEvalWindow,
    context: Float32Array,
    horizon: number,
  ): Promise<GiftEvalForecast>;
  /**
   * Optional batch forecast over entries of one config, grouped by rolling
   * window index so windows of the same series never share a cross-learning
   * batch (the official GIFT-Eval Chronos-3 protocol).
   */
  forecastMany?(entries: readonly ModelRunnerEntry[]): Promise<GiftEvalForecast[]>;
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

async function createTimesfmRunner(modelPath: string, maxHorizon: number): Promise<ModelRunner> {
  const model = await TimesFMModel.fromPretrained({ modelPath });
  const alignedContext = Math.ceil(maxContext / 32) * 32;
  // TimesFM's continuous quantile head supports horizons up to 1024 steps
  // (8 output patches of 128); round the requested dataset horizon up to the
  // output patch multiple so long/medium GIFT-Eval terms (up to 900 steps)
  // compile in a single pass.
  const alignedHorizon = Math.min(1024, Math.ceil(maxHorizon / 128) * 128);
  model.compile(
    createForecastConfig(
      { maxContext: alignedContext, maxHorizon: alignedHorizon },
      model.modelConfig,
    ),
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
    async forecast(window, context, horizon) {
      const out = await forecaster.forecast({
        targets: [context],
        horizon,
      });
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

function rowToForecast(
  pointRow: Float32Array,
  quantileRow: readonly Float32Array[],
  horizon: number,
): GiftEvalForecast {
  const point = new Array<number>(horizon);
  for (let h = 0; h < horizon; h++) point[h] = pointRow[h]!;
  const quantiles: number[][] = [];
  for (let q = 1; q <= 9; q++) {
    const row = quantileRow[q]!;
    const values = new Array<number>(horizon);
    for (let h = 0; h < horizon; h++) values[h] = row[h]!;
    quantiles.push(values);
  }
  return { point, quantiles };
}

const CHRONOS3_PATCH_SIZE = 16;
/** Rows * paddedPatches^2 cap for one cross-learning batch (about 2 rows at 32768 context). */
const CHRONOS3_CROSS_LEARNING_PATCH_BUDGET = 10_000_000;

function giftEvalWindowIndex(itemId: string | undefined): number {
  const match = /_window(\d+)\//.exec(itemId ?? '');
  return match ? Number(match[1]) : 0;
}

async function createChronos3Runner(modelPath: string, name: string): Promise<ModelRunner> {
  const forecaster = await createChronos3Forecaster(modelPath, { maxContext });
  const supportsCrossLearning = forecaster.supportsCrossLearning;
  if (chronos3CrossMode === 'on' && !supportsCrossLearning) {
    await forecaster.dispose();
    throw new Error(
      `Chronos-3 model ${modelPath} does not expose the "group_ids" input required for cross-learning; ` +
        're-export it with scripts/export-chronos3-onnx.py or pass --chronos3-cross-learning off.',
    );
  }
  const crossLearning =
    chronos3CrossMode === 'on' || (chronos3CrossMode === 'auto' && supportsCrossLearning);
  const trendFor = (frequency: string): boolean =>
    chronos3TrendMode === 'on'
      ? true
      : chronos3TrendMode === 'off'
        ? false
        : isDailyOrCoarserFrequency(frequency);
  const runner: ModelRunner = {
    name,
    crossLearning,
    async forecast(window, context, horizon) {
      const out = await forecaster.forecast({
        targets: [context],
        horizon,
        trendDifferencing: trendFor(window.frequency),
      });
      return rowToForecast(out.pointForecast[0]!, out.quantileForecast[0]!, horizon);
    },
    async dispose() {
      await forecaster.dispose();
    },
  };
  if (crossLearning) {
    runner.forecastMany = async (entries) => {
      const groups = new Map<string, ModelRunnerEntry[]>();
      for (const entry of entries) {
        const key = `${giftEvalWindowIndex(entry.window.itemId)}|${entry.horizon}`;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key)!.push(entry);
      }
      const results = new Array<GiftEvalForecast>(entries.length);
      const position = new Map<ModelRunnerEntry, number>();
      entries.forEach((entry, index) => position.set(entry, index));
      for (const group of groups.values()) {
        group.sort((a, b) =>
          (a.window.itemId ?? '') < (b.window.itemId ?? '')
            ? -1
            : (a.window.itemId ?? '') > (b.window.itemId ?? '')
              ? 1
              : 0,
        );
        // Attention cost and activation memory grow with rows * (padded patches)^2.
        // Keep the canonical 128-row batches at short contexts while shrinking the
        // batch for long contexts (e.g. --max-context 32768 yields 2 rows) so CPU
        // memory stays bounded.
        let start = 0;
        while (start < group.length) {
          let end = start;
          let paddedPatches = 0;
          while (end < group.length && end - start < chronos3BatchSize) {
            const nextPatches = Math.max(
              paddedPatches,
              Math.ceil(group[end]!.context.length / CHRONOS3_PATCH_SIZE),
            );
            const nextRows = end - start + 1;
            if (
              end > start &&
              nextRows * nextPatches * nextPatches > CHRONOS3_CROSS_LEARNING_PATCH_BUDGET
            ) {
              break;
            }
            paddedPatches = nextPatches;
            end += 1;
          }
          const chunk = group.slice(start, end);
          start = end;
          const horizon = chunk[0]!.horizon;
          const out = await forecaster.forecast({
            targets: chunk.map((entry) => entry.context),
            horizon,
            trendDifferencing: trendFor(chunk[0]!.window.frequency),
            crossLearning: true,
            batchSize: chronos3BatchSize,
          });
          for (let i = 0; i < chunk.length; i++) {
            const entry = chunk[i]!;
            results[position.get(entry)!] = rowToForecast(
              out.pointForecast[i]!,
              out.quantileForecast[i]!,
              entry.horizon,
            );
          }
        }
      }
      return results;
    };
  }
  return runner;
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

interface EqualEnsembleCombo {
  id: string;
  members: string[];
  summary: GiftEvalSummary;
  normalizedMase: number;
  vsSingle: Record<string, GiftEvalComparison>;
  bootstrapRatio: Record<string, { wql: BootstrapRatio; mase: BootstrapRatio }>;
}

interface ConfigReport {
  config: string;
  domain: string;
  term: string;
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
  const maxHorizon = windows.reduce((max, w) => Math.max(max, w.future.length), 0);
  if (maxHorizon > 1024) {
    throw new Error(
      `Dataset contains a ${maxHorizon}-step horizon; this harness supports up to 1024 steps ` +
        '(TimesFM continuous quantile head and Chronos-2/3 default maxHorizon).',
    );
  }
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
  const neuralNames = ['timesfm-2.5', 'chronos-2', ...chronos3Names];
  const scoresByModel = new Map<string, Map<number, GiftEvalWindowScores>>();
  for (const name of [...baselineNames, ...neuralNames]) {
    scoresByModel.set(name, new Map());
  }
  const forecastsByModel = new Map<string, Map<number, GiftEvalForecast>>();
  for (const name of neuralNames) {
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

  const cachePath = values['forecast-cache'];
  const windowSignature = orderedEntries.map(
    (w) => `${w.config}|${w.itemId ?? ''}|${w.frequency}|${w.future.length}`,
  );
  const loadedFromCache = new Set<string>();
  let cachedChronos3Cross = false;
  let cachedSchema = 0;
  if (cachePath && fs.existsSync(cachePath)) {
    const cached = JSON.parse(fs.readFileSync(cachePath, 'utf-8')) as {
      schema: number;
      contextCap: number;
      windows: string[];
      chronos3CrossLearning?: boolean;
      models: Record<string, Record<string, GiftEvalForecast>>;
    };
    cachedSchema = cached.schema;
    cachedChronos3Cross = cached.chronos3CrossLearning === true;
    const matches =
      (cached.schema === 1 || cached.schema === 2 || cached.schema === 3) &&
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
        if (Object.keys(entries).length > 0) loadedFromCache.add(modelName);
      }
      console.log(`[gift-eval] loaded cached forecasts from ${cachePath}`);
    }
  }

  let resolvedChronos3CrossLearning: boolean | null = null;
  const preloadedChronos3 = new Map<string, ModelRunner>();
  if (enabledModels.has('chronos3')) {
    for (const spec of chronos3Specs) {
      if (!loadedFromCache.has(spec.name)) continue;
      resolvedChronos3CrossLearning = cachedChronos3Cross;
      const needCheck =
        chronos3CrossMode === 'auto' ||
        cachedChronos3Cross !== (chronos3CrossMode === 'on') ||
        cachedSchema < 3;
      if (!needCheck) continue;
      const runner = await createChronos3Runner(spec.path, spec.name);
      if (runner.crossLearning !== cachedChronos3Cross) {
        forecastsByModel.get(spec.name)!.clear();
        scoresByModel.get(spec.name)!.clear();
        loadedFromCache.delete(spec.name);
        resolvedChronos3CrossLearning = runner.crossLearning ?? false;
        preloadedChronos3.set(spec.name, runner);
      } else {
        resolvedChronos3CrossLearning = runner.crossLearning ?? false;
        await runner.dispose();
      }
    }
  }

  const writeForecastCache = (): void => {
    if (!cachePath) return;
    const models: Record<string, Record<string, GiftEvalForecast>> = {};
    for (const [modelName, map] of forecastsByModel.entries()) {
      models[modelName] = Object.fromEntries(
        [...map.entries()].map(([index, forecast]) => [String(index), forecast]),
      );
    }
    fs.writeFileSync(
      path.resolve(cachePath),
      JSON.stringify({
        schema: 3,
        contextCap: maxContext,
        chronos3CrossLearning: resolvedChronos3CrossLearning,
        windows: windowSignature,
        models,
      }),
    );
    console.log(`[gift-eval] wrote forecast cache: ${cachePath}`);
  };

  const pushError = (model: string, window: GiftEvalWindow, error: unknown): void => {
    const message = error instanceof Error ? error.message : String(error);
    errors.push({ model, config: window.config, itemId: window.itemId ?? '', message });
    if (errors.length <= 5) {
      console.warn(`[gift-eval] ${model} failed on ${window.config}: ${message}`);
    }
  };

  interface PendingJob {
    kind: 'timesfm' | 'chronos2' | 'chronos3';
    name: string;
    modelPath: string;
  }
  const pendingJobs: PendingJob[] = [];
  if (enabledModels.has('timesfm') && !loadedFromCache.has('timesfm-2.5')) {
    pendingJobs.push({ kind: 'timesfm', name: 'timesfm-2.5', modelPath: resolveTimesfmModel() });
  }
  if (enabledModels.has('chronos2') && !loadedFromCache.has('chronos-2')) {
    pendingJobs.push({ kind: 'chronos2', name: 'chronos-2', modelPath: resolveChronosModel() });
  }
  if (enabledModels.has('chronos3')) {
    for (const spec of chronos3Specs) {
      if (!loadedFromCache.has(spec.name)) {
        pendingJobs.push({ kind: 'chronos3', name: spec.name, modelPath: spec.path });
      }
    }
  }
  if (pendingJobs.length > 0) {
    for (const job of pendingJobs) {
      const { kind, name: jobName, modelPath } = job;
      const runner =
        kind === 'timesfm'
          ? await createTimesfmRunner(modelPath, maxHorizon)
          : kind === 'chronos2'
            ? await createChronosRunner(modelPath)
            : (preloadedChronos3.get(jobName) ?? (await createChronos3Runner(modelPath, jobName)));
      if (kind === 'chronos3') preloadedChronos3.delete(jobName);
      if (kind === 'chronos3') resolvedChronos3CrossLearning = runner.crossLearning ?? false;
      console.log(
        `[gift-eval] loaded ${runner.name} from ${modelPath}` +
          (kind === 'chronos3' ? ` (cross-learning ${runner.crossLearning ? 'on' : 'off'})` : ''),
      );
      const startedAt = Date.now();
      let processed = 0;
      let lastLog = startedAt;
      const logProgress = (): void => {
        const now = Date.now();
        if (now - lastLog > 15000 || processed === orderedEntries.length) {
          lastLog = now;
          const elapsed = ((now - startedAt) / 1000).toFixed(0);
          console.log(
            `[gift-eval] ${runner.name}: ${processed}/${orderedEntries.length} windows (${elapsed}s)`,
          );
        }
      };
      const recordForecast = (
        index: number,
        window: GiftEvalWindow,
        forecast: GiftEvalForecast,
      ): void => {
        forecastsByModel.get(runner.name)!.set(index, forecast);
        recordWindow(runner.name, index, window, forecast);
        processed += 1;
        logProgress();
      };
      try {
        if (runner.forecastMany) {
          for (const config of configOrder) {
            const entries: ModelRunnerEntry[] = (indicesByConfig.get(config) ?? []).map((index) => {
              const window = orderedEntries[index]!;
              return {
                index,
                window,
                context: truncateGiftEvalContext(window.history, maxContext),
                horizon: window.future.length,
              };
            });
            try {
              const forecasts = await runner.forecastMany(entries);
              for (let i = 0; i < entries.length; i++) {
                recordForecast(entries[i]!.index, entries[i]!.window, forecasts[i]!);
              }
            } catch (batchError) {
              console.warn(
                `[gift-eval] ${runner.name} batch failed on ${config}: ${
                  batchError instanceof Error ? batchError.message : String(batchError)
                }; retrying windows individually`,
              );
              for (const entry of entries) {
                try {
                  const forecast = await runner.forecast(
                    entry.window,
                    entry.context,
                    entry.horizon,
                  );
                  recordForecast(entry.index, entry.window, forecast);
                } catch (error) {
                  pushError(runner.name, entry.window, error);
                  processed += 1;
                  logProgress();
                }
              }
            }
          }
        } else {
          for (let index = 0; index < orderedEntries.length; index++) {
            const window = orderedEntries[index]!;
            const horizon = window.future.length;
            const context = truncateGiftEvalContext(window.history, maxContext);
            try {
              const forecast = await runner.forecast(window, context, horizon);
              recordForecast(index, window, forecast);
            } catch (error) {
              pushError(runner.name, window, error);
              processed += 1;
              logProgress();
            }
          }
        }
      } finally {
        await runner.dispose();
      }
      writeForecastCache();
    }
  }

  const seasonalNaiveScores = scoresByModel.get('seasonal-naive')!;

  const summarizeMap = (map: Map<number, GiftEvalWindowScores>): EnsembleSweepPoint => {
    const ratios: number[] = [];
    const configSummaries: GiftEvalSummary[] = [];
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
      if (candidate.length === 0) continue;
      const candidateSummary = summarizeGiftEval(candidate);
      const baselineSummary = summarizeGiftEval(baseline);
      configSummaries.push(candidateSummary);
      if (
        candidateSummary.windows > 0 &&
        Number.isFinite(candidateSummary.mase) &&
        baselineSummary.mase > 0
      ) {
        ratios.push(candidateSummary.mase / baselineSummary.mase);
      }
    }
    return {
      summary: averageGiftEvalSummaries(configSummaries),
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

  // ---- Ensemble: TimesFM 2.5 + Chronos-2 (Vincentized quantile averaging) ----
  let ensembleReport: EnsembleReportShape | null = null;

  if (enabledModels.has('timesfm') && enabledModels.has('chronos2')) {
    const tfScores = scoresByModel.get('timesfm-2.5')!;
    const chScores = scoresByModel.get('chronos-2')!;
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

  // ---- Label-free equal-weight ensembles across all enabled neural backends ----
  const neuralModelNames = ['timesfm-2.5', 'chronos-2', ...chronos3Names].filter((name) => {
    const enabled =
      name === 'timesfm-2.5'
        ? enabledModels.has('timesfm')
        : name === 'chronos-2'
          ? enabledModels.has('chronos2')
          : enabledModels.has('chronos3');
    return enabled && (scoresByModel.get(name)?.size ?? 0) > 0;
  });
  const ensembleCombos: EqualEnsembleCombo[] = [];
  const comboSets: string[][] = [];
  for (let i = 0; i < neuralModelNames.length; i++) {
    for (let j = i + 1; j < neuralModelNames.length; j++) {
      comboSets.push([neuralModelNames[i]!, neuralModelNames[j]!]);
      for (let k = j + 1; k < neuralModelNames.length; k++) {
        comboSets.push([neuralModelNames[i]!, neuralModelNames[j]!, neuralModelNames[k]!]);
      }
    }
  }
  if (neuralModelNames.length > 3) comboSets.push([...neuralModelNames]);
  for (const members of comboSets) {
    const map = new Map<number, GiftEvalWindowScores>();
    const weights = members.map(() => 1 / members.length);
    for (let index = 0; index < orderedEntries.length; index++) {
      const memberForecasts = members.map((m) => forecastsByModel.get(m)?.get(index));
      if (memberForecasts.some((f) => !f)) continue;
      map.set(
        index,
        scoreGiftEvalWindow(
          orderedEntries[index]!,
          combineQuantileForecasts(memberForecasts as GiftEvalForecast[], weights),
        ),
      );
    }
    if (map.size === 0) continue;
    const point = summarizeMap(map);
    const vsSingle: Record<string, GiftEvalComparison> = {};
    const bootstrapRatio: Record<string, { wql: BootstrapRatio; mase: BootstrapRatio }> = {};
    for (const member of members) {
      const baselineMap = scoresByModel.get(member)!;
      vsSingle[member] = compareMaps(map, baselineMap);
      bootstrapRatio[member] = {
        wql: pairedBootstrapRatio(map, baselineMap, 'wql'),
        mase: pairedBootstrapRatio(map, baselineMap, 'mase'),
      };
    }
    const combo: EqualEnsembleCombo = {
      id: members.join('+'),
      members,
      ...point,
      vsSingle,
      bootstrapRatio,
    };
    scoresByModel.set(combo.id, map);
    ensembleCombos.push(combo);
    console.log(
      `[gift-eval] ensemble[${combo.id}] WQL=${point.summary.wql.toFixed(4)} ` +
        `MAE=${point.summary.mae.toFixed(2)} normMASE=${point.normalizedMase.toFixed(4)}`,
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
      if (!modelEnabled(name)) continue;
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
      domain: configDomain(config),
      term: configTerm(config),
      frequency: firstWindow.frequency,
      seasonality,
      horizon,
      windows: windowsByConfig.get(config)!.length,
      summary,
      normalizedMase,
      comparisonVsSeasonalNaive,
    });
  }

  // ---- Overall aggregation (macro average across configurations) ----
  const allIndices = orderedEntries.map((_, index) => index);
  const overall: Record<string, GiftEvalSummary> = {};
  for (const name of scoresByModel.keys()) {
    const summaries = configReports
      .map((report) => report.summary[name])
      .filter((summary): summary is GiftEvalSummary => summary !== undefined);
    if (summaries.length > 0) overall[name] = averageGiftEvalSummaries(summaries);
  }

  const domainOrder = [...new Set(configReports.map((r) => r.domain))].sort();
  const byDomain: Record<string, Record<string, GiftEvalSummary>> = {};
  const indicesByDomain = new Map<string, number[]>();
  for (const domain of domainOrder) {
    const reportsInDomain = configReports.filter((r) => r.domain === domain);
    const indices: number[] = [];
    for (const report of reportsInDomain) {
      indices.push(...indicesByConfig.get(report.config)!);
    }
    indicesByDomain.set(domain, indices);
    const summaries: Record<string, GiftEvalSummary> = {};
    for (const name of scoresByModel.keys()) {
      const domainSummaries = reportsInDomain
        .map((report) => report.summary[name])
        .filter((summary): summary is GiftEvalSummary => summary !== undefined);
      if (domainSummaries.length > 0) {
        summaries[name] = averageGiftEvalSummaries(domainSummaries);
      }
    }
    byDomain[domain] = summaries;
  }

  const termOrder = ['short', 'medium', 'long'].filter((term) =>
    configReports.some((r) => r.term === term),
  );
  const byTerm: Record<string, Record<string, GiftEvalSummary>> = {};
  for (const term of termOrder) {
    const reportsInTerm = configReports.filter((r) => r.term === term);
    const summaries: Record<string, GiftEvalSummary> = {};
    for (const name of scoresByModel.keys()) {
      const termSummaries = reportsInTerm
        .map((report) => report.summary[name])
        .filter((summary): summary is GiftEvalSummary => summary !== undefined);
      if (termSummaries.length > 0) {
        summaries[name] = averageGiftEvalSummaries(termSummaries);
      }
    }
    byTerm[term] = summaries;
  }

  // ---- Head-to-head ----
  const headToHead: Record<string, unknown> = {};
  {
    const has = (name: string): boolean =>
      modelEnabled(name) && (scoresByModel.get(name)?.size ?? 0) > 0;
    const pairDefs: Array<[string, string]> = [];
    const ordered = ['timesfm-2.5', 'chronos-2', ...chronos3Names].filter(has);
    for (let i = 0; i < ordered.length; i++) {
      for (let j = i + 1; j < ordered.length; j++) {
        pairDefs.push([ordered[i]!, ordered[j]!]);
      }
    }
    const pairs: Record<
      string,
      {
        candidate: string;
        baseline: string;
        overall: GiftEvalComparison;
        perConfig: Record<string, GiftEvalComparison>;
        byDomain: Record<string, GiftEvalComparison>;
      }
    > = {};
    for (const [candidate, baseline] of pairDefs) {
      const overallPair = pairedFor(candidate, baseline, allIndices);
      if (overallPair.candidate.length === 0) continue;
      const perConfig: Record<string, GiftEvalComparison> = {};
      for (const report of configReports) {
        const pair = pairedFor(candidate, baseline, indicesByConfig.get(report.config)!);
        perConfig[report.config] = compareGiftEvalScores(pair.candidate, pair.baseline);
      }
      const byDomain: Record<string, GiftEvalComparison> = {};
      for (const domain of domainOrder) {
        const pair = pairedFor(candidate, baseline, indicesByDomain.get(domain)!);
        byDomain[domain] = compareGiftEvalScores(pair.candidate, pair.baseline);
      }
      pairs[`${candidate} vs ${baseline}`] = {
        candidate,
        baseline,
        overall: compareGiftEvalScores(overallPair.candidate, overallPair.baseline),
        perConfig,
        byDomain,
      };
    }
    headToHead.pairs = pairs;
    const legacy = pairs['timesfm-2.5 vs chronos-2'];
    if (legacy) headToHead.overall = legacy.overall;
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
    schema: 6,
    benchmark: 'gift-eval-parquet-subset',
    generatedAt: new Date().toISOString(),
    protocol: {
      dataSource: 'Salesforce/GiftEvalParquet',
      dataPath: path.basename(dataPath),
      configs: configReports.length,
      windows: orderedEntries.length,
      windowsPerConfig: configReports.map((r) => ({
        config: r.config,
        domain: r.domain,
        term: r.term,
        windows: r.windows,
        horizon: r.horizon,
        frequency: r.frequency,
        seasonality: r.seasonality,
      })),
      contextCap: maxContext,
      chronos3Models: chronos3Specs.map((spec) => spec.name),
      chronos3TrendDifferencing: chronos3TrendMode,
      chronos3CrossLearning: resolvedChronos3CrossLearning,
      metrics: {
        mase: 'MAE / mean |y_t - y_{t-m}| over history, m = GluonTS seasonality',
        wql:
          'per config: sum of weighted pinball losses (q10..q90, x2) / sum |y_true| ' +
          '(GluonTS MeanWeightedSumQuantileLoss)',
        masking: 'NaN future positions ignored; forecasts must be finite',
        aggregation:
          'MAE/RMSE/MASE/WQL/coverage macro-averaged across configs (equal weight per config); ' +
          'normalized MASE = model MASE / seasonal-naive MASE per config, geometric mean over configs',
      },
      leaderboardReference: LEADERBOARD_REFERENCE,
    },
    overall,
    byDomain,
    byTerm,
    normalizedMase: normalizedMaseSummary,
    headToHead,
    ensemble: ensembleReport,
    ensembleCombos,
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
    dataSource?: string;
    configs: number;
    windows: number;
    contextCap: number;
    chronos3Models?: string[];
    chronos3TrendDifferencing?: string;
    chronos3CrossLearning?: boolean | null;
    windowsPerConfig: Array<{
      config: string;
      domain?: string;
      term?: string;
      windows: number;
      horizon: number;
      frequency: string;
      seasonality: number;
    }>;
    leaderboardReference: typeof LEADERBOARD_REFERENCE;
  };
  overall: Record<string, GiftEvalSummary>;
  byDomain: Record<string, Record<string, GiftEvalSummary>>;
  byTerm: Record<string, Record<string, GiftEvalSummary>>;
  normalizedMase: Record<string, { configs: number; geometricMean: number }>;
  headToHead: Record<string, unknown>;
  ensemble: EnsembleReportShape | null;
  ensembleCombos: EqualEnsembleCombo[];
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
  const pairs = (report.headToHead.pairs ?? {}) as Record<string, { overall: GiftEvalComparison }>;
  for (const [label, pair] of Object.entries(pairs)) {
    const h2h = pair.overall;
    lines.push(
      `  ${label}: WQL ratio=${fmt(h2h.wqlRatio)} winRate=${fmt(h2h.wqlWinRate, 3)} ` +
        `(${h2h.wqlWins}W/${h2h.wqlTies}T/${h2h.wqlLosses}L), MAE ratio=${fmt(h2h.maeRatio)} ` +
        `winRate=${fmt(h2h.maeWinRate, 3)}`,
    );
  }
  for (const combo of report.ensembleCombos) {
    const norm = combo.normalizedMase;
    lines.push(
      `  ensemble[${combo.members.length}-way ${combo.id}] WQL=${fmt(combo.summary.wql)} ` +
        `MAE=${fmt(combo.summary.mae)} normMASE=${fmt(norm)}`,
    );
  }
  return lines.join('\n');
}

function renderMarkdown(report: ReportShape): string {
  const lines: string[] = [];
  const chronosLabels = chronos3Specs.map((spec) => spec.label);
  const chronosTitle =
    chronosLabels.length <= 1
      ? (chronosLabels[0] ?? 'Chronos-3')
      : `${chronosLabels.slice(0, -1).join(', ')} and ${chronosLabels.at(-1)}`;
  lines.push(`# GIFT-Eval Head-to-Head: TimesFM 2.5, Chronos-2 and ${chronosTitle} ONNX`);
  lines.push('');
  lines.push(
    '> Generated by `pnpm exec tsx scripts/gift-eval-benchmark.mts`. ' +
      'This report quantifies the ONNX backends shipped in this repository on an identical ' +
      'GIFT-Eval window sample, using the leaderboard metric definitions and a shared context cap.',
  );
  lines.push('');
  lines.push('## Protocol');
  lines.push('');
  lines.push(
    `- **Data**: \`${report.protocol.dataSource}\` — ${report.protocol.configs} configs, ${report.protocol.windows} windows total (deterministic per-config subsample).`,
  );
  lines.push(
    `- **Context**: last ${report.protocol.contextCap} observations for every model; horizon = window future length.`,
  );
  lines.push(
    `- **Chronos-3 enhancements**: official pipeline (symmetric averaging, 4× context upsampling, non-negative clipping, integer snapping), trend differencing mode \`${report.protocol.chronos3TrendDifferencing ?? 'auto'}\` (\`auto\` = daily or coarser, matching \`predict_df\`), cross-learning group attention \`${report.protocol.chronos3CrossLearning ? 'on (batch 128, grouped by rolling-window index)' : 'off'}\`.`,
  );
  lines.push(
    '- **Metrics**: GIFT-Eval / fev definitions — MASE (GluonTS seasonality), WQL (q10..q90; per config total pinball loss / total `|y|`, matching GluonTS `MeanWeightedSumQuantileLoss`), MAE, RMSE, 80% coverage; NaN future labels masked.',
  );
  lines.push(
    '- **Aggregation**: MAE/RMSE/MASE/WQL/coverage are macro-averaged over configs (equal weight per config); `normMASE (geo)` = geometric mean across configs of `MASE_model / MASE_seasonal-naive`, matching the GIFT-Eval leaderboard statistic.',
  );
  lines.push('');
  lines.push('### Dataset coverage');
  lines.push('');
  lines.push('| Config | Domain | Term | Freq | Seasonality | Horizon | Windows |');
  lines.push('| --- | --- | --- | --- | ---: | ---: | ---: |');
  for (const row of report.protocol.windowsPerConfig) {
    const domain = row.domain ?? configDomain(row.config);
    const term = row.term ?? configTerm(row.config);
    lines.push(
      `| ${row.config} | ${domain} | ${term} | ${row.frequency} | ${row.seasonality} | ${row.horizon} | ${row.windows} |`,
    );
  }
  lines.push('');
  lines.push('## Overall results');
  lines.push('');
  lines.push('| Model | Windows | MAE | RMSE | MASE | WQL | 80% coverage | normMASE (geo) |');
  lines.push('| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
  const overallNames: string[] = [
    'timesfm-2.5',
    'chronos-2',
    ...chronos3Names,
    ...report.ensembleCombos.map((combo) => combo.id),
    'ensemble-adaptive',
    'ensemble-equal',
    'seasonal-naive',
    'naive',
  ];
  for (const name of [...new Set(overallNames)]) {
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

  const termRows = Object.keys(report.byTerm ?? {}).sort();
  if (termRows.length > 0) {
    lines.push('### By horizon term');
    lines.push('');
    lines.push('| Term | Configs | Model | Windows | MAE | MASE | WQL | normMASE (geo) |');
    lines.push('| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |');
    for (const term of termRows) {
      const summaries = report.byTerm[term] ?? {};
      const configCount = report.perConfig.filter((row) => row.term === term).length;
      for (const name of [...new Set(overallNames)]) {
        const summary = summaries[name];
        if (!summary) continue;
        const ratios = report.perConfig
          .filter((row) => row.term === term)
          .map((row) => row.normalizedMase[name])
          .filter((value): value is number => typeof value === 'number' && Number.isFinite(value));
        lines.push(
          `| ${term} | ${configCount} | ${name} | ${summary.windows} | ${fmt(summary.mae)} | ` +
            `${fmt(summary.mase)} | ${fmt(summary.wql)} | ${fmt(geometricMean(ratios))} |`,
        );
      }
    }
    lines.push('');
  }

  const pairs = (report.headToHead.pairs ?? {}) as Record<
    string,
    {
      candidate: string;
      baseline: string;
      overall: GiftEvalComparison;
      perConfig: Record<string, GiftEvalComparison>;
      byDomain: Record<string, GiftEvalComparison>;
    }
  >;
  if (Object.keys(pairs).length > 0) {
    lines.push('## Paired head-to-head comparisons');
    lines.push('');
    lines.push(
      'Each pair is compared on identical windows. Ratio < 1 means the first model has lower ' +
        'error than the second on the paired windows.',
    );
    lines.push('');
    lines.push(
      '| Pair (A vs B) | Windows | WQL ratio (A/B) | WQL win rate A | MAE ratio (A/B) | MAE win rate A |',
    );
    lines.push('| --- | ---: | ---: | ---: | ---: | ---: |');
    for (const [label, pair] of Object.entries(pairs)) {
      const h2h = pair.overall;
      lines.push(
        `| ${label} | ${h2h.windows} | ${fmt(h2h.wqlRatio)} | ${fmt(h2h.wqlWinRate, 3)} | ` +
          `${fmt(h2h.maeRatio)} | ${fmt(h2h.maeWinRate, 3)} |`,
      );
    }
    lines.push('');
    for (const [label, pair] of Object.entries(pairs)) {
      lines.push(`### ${label} by domain`);
      lines.push('');
      lines.push(
        '| Domain | Windows | A WQL | B WQL | WQL ratio (A/B) | WQL win rate A | MAE ratio (A/B) |',
      );
      lines.push('| --- | ---: | ---: | ---: | ---: | ---: | ---: |');
      const summaryA = report.byDomain;
      for (const domain of Object.keys(summaryA).sort()) {
        const a = report.byDomain[domain]?.[pair.candidate];
        const b = report.byDomain[domain]?.[pair.baseline];
        const cmp = pair.byDomain[domain];
        if (!a || !b) continue;
        lines.push(
          `| ${domain} | ${a.windows} | ${fmt(a.wql)} | ${fmt(b.wql)} | ${fmt(cmp?.wqlRatio)} | ` +
            `${fmt(cmp?.wqlWinRate, 3)} | ${fmt(cmp?.maeRatio)} |`,
        );
      }
      lines.push('');
    }
  }

  const ensemble = report.ensemble;
  if (ensemble) {
    lines.push('## Ensemble: TimesFM 2.5 + Chronos-2');
    lines.push('');
    lines.push(
      'TimesFM 2.5 and Chronos-2 are combined by weighted quantile averaging ' +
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

  if (report.ensembleCombos.length > 0) {
    lines.push('## Label-free ensemble combinations');
    lines.push('');
    lines.push(
      'Equal-weight Vincentized quantile averaging (`combineQuantileForecasts`) across the enabled ' +
        'backends. Weights are fixed and never use labels, so every row is a valid benchmark result.',
    );
    lines.push('');
    lines.push('| Combination | Members | WQL | MAE | MASE | 80% coverage | normMASE (geo) |');
    lines.push('| --- | --- | ---: | ---: | ---: | ---: | ---: |');
    for (const combo of report.ensembleCombos) {
      lines.push(
        `| ${combo.id} | ${combo.members.join(' + ')} | ${fmt(combo.summary.wql)} | ${fmt(combo.summary.mae)} | ` +
          `${fmt(combo.summary.mase, 3)} | ${fmt(combo.summary.coverage80, 3)} | ${fmt(combo.normalizedMase)} |`,
      );
    }
    lines.push('');
    for (const combo of report.ensembleCombos) {
      lines.push(`### ${combo.id}`);
      lines.push('');
      for (const member of combo.members) {
        const cmp = combo.vsSingle[member];
        if (!cmp) continue;
        const boot = combo.bootstrapRatio[member];
        lines.push(
          `- vs ${member}: WQL ratio ${fmt(cmp.wqlRatio)} (wins ${cmp.wqlWins} / ties ${cmp.wqlTies} / ` +
            `losses ${cmp.wqlLosses}), MAE ratio ${fmt(cmp.maeRatio)}` +
            (boot
              ? `; paired bootstrap WQL ratio ${fmt(boot.wql.ratio)} ` +
                `[${fmt(boot.wql.lower)}, ${fmt(boot.wql.upper)}], MASE ratio ${fmt(boot.mase.ratio)} ` +
                `[${fmt(boot.mase.lower)}, ${fmt(boot.mase.upper)}]`
              : '') +
            '.',
        );
      }
      lines.push('');
    }
  }

  lines.push('## Per-config results');
  lines.push('');
  const singleModels = ['timesfm-2.5', 'chronos-2', ...chronos3Names].filter((name) =>
    report.perConfig.some((row) => row.summary[name] !== undefined),
  );
  const shortName: Record<string, string> = {
    'timesfm-2.5': 'TimesFM 2.5',
    'chronos-2': 'Chronos-2',
  };
  for (const spec of chronos3Specs) shortName[spec.name] = spec.label;
  const perHeader = ['Config', 'n'];
  const perAlign = ['---', '---:'];
  for (const model of singleModels) {
    perHeader.push(
      `${shortName[model] ?? model} MASE`,
      `${shortName[model] ?? model} WQL`,
      `${shortName[model] ?? model} normMASE`,
    );
    perAlign.push('---:', '---:', '---:');
  }
  lines.push(`| ${perHeader.join(' | ')} |`);
  lines.push(`| ${perAlign.join(' | ')} |`);
  for (const row of report.perConfig) {
    const cells = [row.config, String(row.windows)];
    for (const model of singleModels) {
      const summary = row.summary[model];
      cells.push(fmt(summary?.mase, 3), fmt(summary?.wql), fmt(row.normalizedMase[model], 3));
    }
    lines.push(`| ${cells.join(' | ')} |`);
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
  const singleNameSet = new Set(['timesfm-2.5', 'chronos-2', ...chronos3Names]);
  const measuredSingle = Object.entries(report.normalizedMase)
    .filter(([name, entry]) => singleNameSet.has(name) && Number.isFinite(entry.geometricMean))
    .sort((a, b) => a[1].geometricMean - b[1].geometricMean);
  const bestMeasured = measuredSingle[0];
  if (bestMeasured) {
    const publishedByModel: Record<string, number> = {
      'timesfm-2.5': 0.705,
      'chronos-2': 0.6978,
      'chronos-3-tiny': 0.6767,
      'chronos-3-mini': 0.6645,
      'chronos-3-small': 0.6514,
      'chronos-3-base': 0.6445,
      'chronos-3-large': 0.6372,
    };
    const published = publishedByModel[bestMeasured[0]];
    lines.push(
      `This sample covers **${report.protocol.configs} of 97** GIFT-Eval configurations ` +
        `(${report.protocol.windows} windows, up to ${maxWindowsPerConfig === Number.POSITIVE_INFINITY ? 'all' : maxWindowsPerConfig} per configuration). The best measured single ` +
        `checkpoint on it is **${shortName[bestMeasured[0]] ?? bestMeasured[0]}** with normalized MASE ` +
        `**${fmt(bestMeasured[1].geometricMean)}**` +
        (published !== undefined
          ? ` (published full-test-split value for the same checkpoint: ${published.toFixed(4)}). `
          : '. ') +
        'The subsample is not the full test split, so absolute values are only comparable within ' +
        'this report; relative ordering and paired ratios are the valid comparisons.',
    );
  }
  lines.push('');
  const bestSingleWql = measuredSingle
    .map(([name]) => report.overall[name]?.wql ?? Number.POSITIVE_INFINITY)
    .reduce((min, value) => Math.min(min, value), Number.POSITIVE_INFINITY);
  const bestCombo = [...report.ensembleCombos]
    .filter((combo) => Number.isFinite(combo.summary.wql))
    .sort((a, b) => a.summary.wql - b.summary.wql)[0];
  lines.push(
    '**SOTA status**: this repository executes the official TimesFM 2.5 200M weights and Apache-2.0 ' +
      'Chronos-2 / Chronos-3 ONNX exports; the runtime does not change the weight-level accuracy ceiling. ' +
      'On raw GIFT-Eval accuracy the product is **not SOTA**: the leaderboard snapshot is led by agentic ' +
      'systems (**Acto-Agent-1 0.6046**, EXAONE-Forecast-Agent 0.6099, TS-Evolve-v2 0.6179), the best ' +
      'zero-shot model is **PDM-Nano (0.6370)**, the best pretrained model is **Chronos-3 Large (0.6372)**, ' +
      'and TimesFM-3 reaches 0.6668 (intentionally unsupported for licence reasons). ' +
      'Among portable Apache-2.0 weights, Chronos-3 Small (published 0.6514, CPU cross-learning) is the ' +
      'strongest checkpoint measured here; on this 97-configuration sample its measured normalized MASE is ' +
      `${bestMeasured && bestMeasured[0].startsWith('chronos-3') ? fmt(bestMeasured[1].geometricMean) : 'reported above'}` +
      `. The closest ensemble on the sample reaches WQL ${fmt(bestCombo?.summary.wql)} ` +
      `(best single model ${fmt(bestSingleWql)}). Reaching the very top additionally requires either the ` +
      'larger/GPU-only checkpoints (Chronos-3 Large, which exceeds CPU memory at fp32) or an agentic ' +
      'orchestration layer that routes/blends models per series; the library ships that orchestration layer ' +
      '(`orchestrateForecasts` / `runParallelOrchestration` / `LlmForecastAdvisor`) for callers with multiple backends. ' +
      'Product-level SOTA is claimed only on the TypeScript/Node/browser runtime axis, not on raw accuracy.',
  );
  lines.push('');
  lines.push('## Reproduction');
  lines.push('');
  lines.push('```bash');
  lines.push('# 1. Download Salesforce/GiftEvalParquet configs (see docs/benchmark/GIFT-EVAL.md)');
  lines.push('# 2. Build the deterministic 97-configuration subset JSONL (<=50 windows/config)');
  lines.push(
    'python3 scripts/prepare-gift-eval-subset.py --input-dir <parquet-dir> --per-config 50 --max-history 32768 --output <subset.jsonl>',
  );
  lines.push('# 3. Run every backend on identical windows');
  lines.push('pnpm exec tsx scripts/gift-eval-benchmark.mts --data <subset.jsonl> \\');
  lines.push('  --chronos3-model models/chronos-3-tiny.onnx \\');
  lines.push('  --chronos3-model models/chronos-3-small.onnx \\');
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
