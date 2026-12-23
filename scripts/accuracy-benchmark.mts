#!/usr/bin/env node
/**
 * Rolling-origin accuracy benchmark (run with tsx).
 *
 * Evaluates TimesFM 2.5 against classical baselines (naive, seasonal naive,
 * constant mean) using the shared GIFT-Eval metric definitions on bundled
 * monthly/daily/hourly series and deterministic real-world-style fixtures.
 *
 * Usage:
 *   pnpm exec tsx scripts/accuracy-benchmark.mts \
 *     [--json accuracy-report.json] [--md accuracy-report.md] [--check]
 *
 * Environment:
 *   TIMESFM_MODEL_PATH  — ONNX model path (default: models/ or ~/.cache)
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  evaluateAccuracySuite,
  type AccuracySeries,
  type AccuracySuiteSummary,
} from '../packages/timesfm-core/src/benchmarks/accuracy.ts';
import { TimesFMModel, createForecastConfig } from '../packages/timesfm-core/src/index.ts';
import {
  businessMetric,
  stockPrice,
  hourlyTemp,
  eCommerce,
  regimeShift,
} from '../packages/timesfm-core/test/test-fixtures.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

const args = process.argv.slice(2);
function getArg(flag: string): string | null {
  const index = args.indexOf(flag);
  return index >= 0 && index + 1 < args.length ? args[index + 1]! : null;
}
const jsonPath = getArg('--json');
const mdPath = getArg('--md');
const check = args.includes('--check');
const maxSeriesArg = Number(getArg('--max-series') ?? '10');
const maxSeries = Number.isInteger(maxSeriesArg) && maxSeriesArg > 0 ? maxSeriesArg : 10;

function resolveModelPath(): string {
  const candidates = [
    process.env.TIMESFM_MODEL_PATH,
    path.join(ROOT, 'models', 'timesfm-2.5.onnx'),
    process.env.HOME
      ? path.join(process.env.HOME, '.cache', 'timesfm-ts', 'timesfm-2.5.onnx')
      : null,
  ].filter((value): value is string => typeof value === 'string');
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  throw new Error(
    `TimesFM ONNX model not found. Set TIMESFM_MODEL_PATH or run "timesfm setup". Looked in: ${candidates.join(', ')}`,
  );
}

function readCsvSeries(filePath: string, limit: number): AccuracySeries[] {
  const lines = fs
    .readFileSync(filePath, 'utf-8')
    .split(/\r?\n/)
    .filter((line) => line.trim().length > 0);
  const header = lines[0]!.split(',');
  const columns = Math.min(header.length, limit);
  const buckets: number[][] = Array.from({ length: columns }, () => []);
  for (let row = 1; row < lines.length; row++) {
    const cells = lines[row]!.split(',');
    for (let col = 0; col < columns; col++) {
      const value = Number(cells[col]);
      if (Number.isFinite(value)) buckets[col]!.push(value);
    }
  }
  return buckets.map((series, index) => ({
    id: `${path.basename(filePath, '.csv')}::${header[index] ?? `series_${index}`}`,
    series,
  }));
}

interface SuiteSpec {
  name: string;
  series: AccuracySeries[];
  horizon: number;
  seasonality: number;
  frequency: string;
  window_step_size?: number;
  maxWindows: number;
  maxContext: number;
}

function buildSuites(): SuiteSpec[] {
  const dataDir = path.join(ROOT, 'benchmarks', 'data');
  return [
    {
      name: 'monthly',
      series: readCsvSeries(path.join(dataDir, 'benchmark_monthly.csv'), maxSeries),
      horizon: 12,
      seasonality: 12,
      frequency: 'M',
      maxWindows: 3,
      maxContext: 512,
    },
    {
      name: 'daily',
      series: readCsvSeries(path.join(dataDir, 'benchmark_daily.csv'), maxSeries),
      horizon: 14,
      seasonality: 7,
      frequency: 'D',
      maxWindows: 3,
      maxContext: 512,
    },
    {
      name: 'hourly',
      series: readCsvSeries(path.join(dataDir, 'benchmark_hourly.csv'), maxSeries),
      horizon: 24,
      seasonality: 24,
      frequency: 'H',
      maxWindows: 2,
      maxContext: 512,
    },
    {
      name: 'fixtures',
      series: [
        { id: 'fixtures::businessMetric', series: Array.from(businessMetric(200)) },
        { id: 'fixtures::stockPrice', series: Array.from(stockPrice(200)) },
        { id: 'fixtures::hourlyTemp', series: Array.from(hourlyTemp(200)) },
        { id: 'fixtures::eCommerce', series: Array.from(eCommerce(200)) },
        { id: 'fixtures::regimeShift', series: Array.from(regimeShift(200)) },
      ],
      horizon: 12,
      seasonality: 7,
      frequency: 'D',
      maxWindows: 2,
      maxContext: 512,
    },
  ];
}

function fmt(value: number, digits = 4): string {
  return Number.isFinite(value) ? value.toFixed(digits) : 'NaN';
}

function renderMarkdown(
  modelPath: string,
  results: { spec: SuiteSpec; summary: AccuracySuiteSummary }[],
): string {
  const lines: string[] = [];
  lines.push('# timesfm-ts Rolling-Origin Accuracy Report');
  lines.push('');
  lines.push(`- Model: \`${path.basename(modelPath)}\``);
  lines.push(`- Protocol: strictly causal rolling origins, GIFT-Eval metric definitions`);
  lines.push(
    '- Methods: model point forecast vs naive (last value), seasonal naive (last season) and constant mean; quantile bands use empirical in-sample residual quantiles',
  );
  lines.push('');
  lines.push(
    '| Dataset | Episodes | Horizon | Model MAE | Naive MAE | Seasonal MAE | Model WQL | Naive WQL | Scaled MAE (naive) | Scaled MAE (seasonal) | WQL ratio (naive) | 80% coverage |',
  );
  lines.push('| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |');
  for (const { spec, summary } of results) {
    const m = summary.methods.model;
    const n = summary.methods.naive;
    const s = summary.methods['seasonal-naive'];
    lines.push(
      `| ${spec.name} | ${summary.episodes} | ${summary.horizon} | ${fmt(m.mae)} | ${fmt(n?.mae ?? NaN)} | ${fmt(s?.mae ?? NaN)} | ${fmt(m.wql)} | ${fmt(n?.wql ?? NaN)} | ${fmt(summary.ratios.mae_vs_naive)} | ${fmt(summary.ratios.mae_vs_seasonal_naive)} | ${fmt(summary.ratios.wql_vs_naive)} | ${fmt(m.coverage80, 3)} |`,
    );
  }
  lines.push('');
  return lines.join('\n');
}

async function main(): Promise<void> {
  const modelPath = resolveModelPath();
  const suites = buildSuites();

  const model = await TimesFMModel.fromPretrained({ modelPath });
  model.compile(
    createForecastConfig({
      maxContext: 512,
      maxHorizon: 128,
      normalizeInputs: true,
      useContinuousQuantileHead: true,
      forceFlipInvariance: true,
      inferIsPositive: false,
      fixQuantileCrossing: true,
    }),
  );

  const results: { spec: SuiteSpec; summary: AccuracySuiteSummary }[] = [];
  try {
    for (const spec of suites) {
      const summary = await evaluateAccuracySuite(spec.series, model, {
        horizon: spec.horizon,
        frequency: spec.frequency,
        seasonality: spec.seasonality,
        window_step_size: spec.window_step_size,
        maxWindows: spec.maxWindows,
        max_context_length: spec.maxContext,
      });
      results.push({ spec, summary });
      const m = summary.methods.model;
      process.stdout.write(
        `[accuracy] ${spec.name}: episodes=${summary.episodes} ` +
          `MAE=${fmt(m.mae)} naive=${fmt(summary.methods.naive?.mae ?? NaN)} ` +
          `WQL=${fmt(m.wql)} scaled_mae_vs_naive=${fmt(summary.ratios.mae_vs_naive)} ` +
          `coverage80=${fmt(m.coverage80, 3)}\n`,
      );
    }
  } finally {
    await model.dispose();
  }

  const report = {
    schema_version: 1,
    generated_at: new Date().toISOString(),
    model: path.basename(modelPath),
    protocol: 'rolling-origin/gift-eval-metrics',
    suites: results.map(({ spec, summary }) => ({
      name: spec.name,
      horizon: spec.horizon,
      seasonality: spec.seasonality,
      episodes: summary.episodes,
      methods: summary.methods,
      ratios: summary.ratios,
    })),
  };

  if (jsonPath) {
    fs.writeFileSync(path.resolve(jsonPath), JSON.stringify(report, null, 2) + '\n');
    process.stdout.write(`[accuracy] wrote ${jsonPath}\n`);
  }
  if (mdPath) {
    fs.writeFileSync(path.resolve(mdPath), renderMarkdown(modelPath, results));
    process.stdout.write(`[accuracy] wrote ${mdPath}\n`);
  }

  if (check) {
    let failed = false;
    for (const { spec, summary } of results) {
      const ratios = summary.ratios;
      const failures: string[] = [];
      if (!(ratios.mae_vs_naive < 1)) {
        failures.push(`mae_vs_naive=${fmt(ratios.mae_vs_naive)} (must be < 1)`);
      }
      if (!(ratios.wql_vs_naive < 1)) {
        failures.push(`wql_vs_naive=${fmt(ratios.wql_vs_naive)} (must be < 1)`);
      }
      const model = summary.methods.model;
      if (!(model.mase < 1)) {
        failures.push(`mase=${fmt(model.mase)} (must be < 1)`);
      }
      if (!(model.coverage80 >= 0.7 && model.coverage80 <= 0.95)) {
        failures.push(`coverage80=${fmt(model.coverage80, 3)} (expected 0.70..0.95)`);
      }
      if (failures.length > 0) {
        failed = true;
        console.error(`[accuracy] FAIL ${spec.name}: ${failures.join('; ')}`);
      } else {
        process.stdout.write(`[accuracy] PASS ${spec.name}\n`);
      }
    }
    if (failed) process.exit(1);
  }
}

main().catch((error) => {
  console.error('[accuracy] error:', error);
  process.exit(1);
});
