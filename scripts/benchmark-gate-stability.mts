#!/usr/bin/env npx tsx
/**
 * Stability study of the heuristic confidence gate across validation splits.
 *
 * The gate threshold documented in `docs/benchmark/GIFT-EVAL.md` was first
 * measured on one alternating 25/25 window split.  This script repeats the
 * experiment on many deterministic splits of the same 97-configuration ×
 * 50-window cache:
 *
 *   - several validation sizes per configuration (default 10, 15, 25, 35, 40),
 *   - several deterministic random stratified splits per size (default 5),
 *   - a sweep of gate thresholds (default 0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2),
 *   - a paired configuration-cluster bootstrap (default 2000 resamples) on
 *     the primary alternating 25/25 split for WQL and normalized MASE.
 *
 * For every split the plan is derived from validation evidence only and
 * scored on the held-out windows, exactly like `benchmark-advisor.mts`.
 * Window scores are precomputed once so the sweep stays CPU-cheap.
 *
 * Usage:
 *   tsx scripts/benchmark-gate-stability.mts --data subset.jsonl --cache cache.json \
 *     --metric wql --json gate-stability.json --md gate-stability.md
 */

import fs from 'node:fs';
import readline from 'node:readline';
import { parseArgs } from 'node:util';

import {
  heuristicAdvisorPlan,
  type AdvisorGroupEvidence,
  type AdvisorInput,
  type AdvisorMetric,
  type MetricSummary,
} from '../packages/timesfm-core/src/orchestration.ts';
import {
  geometricMean,
  giftEvalBaselineForecast,
  scoreGiftEvalWindow,
  summarizeGiftEval,
  type GiftEvalForecast,
  type GiftEvalWindow,
  type GiftEvalWindowScores,
} from '../packages/timesfm-core/src/benchmarks/gift-eval.ts';
import {
  profileSeries,
  type SeriesProfile,
} from '../packages/timesfm-core/src/forecast-advisor.ts';
import { readForecastCache } from './lib/forecast-cache.mts';

const { values } = parseArgs({
  options: {
    data: { type: 'string', short: 'd' },
    cache: { type: 'string' },
    metric: { type: 'string', default: 'wql' },
    gates: { type: 'string', default: '0,0.02,0.05,0.08,0.1,0.15,0.2' },
    seeds: { type: 'string', default: '5' },
    'validation-fractions': { type: 'string', default: '0.2,0.3,0.5,0.7,0.8' },
    'bootstrap-samples': { type: 'string', default: '2000' },
    json: { type: 'string' },
    md: { type: 'string' },
    help: { type: 'boolean', short: 'h' },
  },
  allowPositionals: false,
});

if (values.help) {
  console.log(
    `Usage: tsx scripts/benchmark-gate-stability.mts --data <subset.jsonl> --cache <cache.json> [options]

  -d, --data <file>            GIFT-Eval subset JSONL used by the benchmark run
      --cache <file>           Forecast cache written by gift-eval-benchmark
      --metric <name>          wql, mase or mae (default: wql)
      --gates <list>           Comma-separated gate thresholds (default: 0,0.02,0.05,0.08,0.1,0.15,0.2)
      --seeds <n>              Stratified splits per validation size (default: 5)
      --validation-fractions <l> Validation fractions per configuration (default: 0.2,0.3,0.5,0.7,0.8)
      --bootstrap-samples <n>  Paired config-cluster bootstrap resamples (default: 2000)
      --json <file>            Write JSON report
      --md <file>              Write Markdown report
  -h, --help                   Show help`,
  );
  process.exit(0);
}

interface RawWindow {
  config: string;
  item_id?: string;
  frequency: string;
  history: number[];
  future: number[];
}

interface WindowRecord {
  readonly index: number;
  readonly config: string;
  readonly seriesId: string;
  readonly series: GiftEvalWindow;
  readonly profile: SeriesProfile;
  readonly scores: Readonly<Record<string, GiftEvalWindowScores | undefined>>;
  readonly baseline: GiftEvalWindowScores | undefined;
}

const metric = values.metric as AdvisorMetric;
if (!['wql', 'mase', 'mae'].includes(metric)) {
  throw new Error(`--metric must be wql, mase or mae, got ${values.metric}`);
}
if (!values.data || !values.cache) {
  throw new Error('--data and --cache are required');
}
for (const required of [values.data, values.cache]) {
  if (!fs.existsSync(required)) throw new Error(`File not found: ${required}`);
}

function parseList(raw: string, name: string): number[] {
  const parsed = raw
    .split(',')
    .map((item) => item.trim())
    .filter((item) => item.length > 0)
    .map(Number);
  if (parsed.length === 0 || parsed.some((value) => !Number.isFinite(value))) {
    throw new Error(`--${name} must be a comma-separated list of finite numbers, got ${raw}`);
  }
  return parsed;
}

const gates = parseList(values.gates!, 'gates');
if (gates.some((gate) => gate < 0 || gate > 1)) {
  throw new Error(`--gates entries must lie in [0, 1], got ${values.gates}`);
}
const seeds = Number(values.seeds);
if (!Number.isInteger(seeds) || seeds < 1) {
  throw new Error(`--seeds must be a positive integer, got ${values.seeds}`);
}
const validationFractions = parseList(values['validation-fractions']!, 'validation-fractions');
if (validationFractions.some((fraction) => fraction <= 0 || fraction >= 1)) {
  throw new Error(
    `--validation-fractions entries must lie strictly between 0 and 1, got ${values['validation-fractions']}`,
  );
}
const bootstrapSamples = Number(values['bootstrap-samples']);
if (!Number.isInteger(bootstrapSamples) || bootstrapSamples < 1) {
  throw new Error(
    `--bootstrap-samples must be a positive integer, got ${values['bootstrap-samples']}`,
  );
}

function windowSignature(window: RawWindow): string {
  return `${window.config}|${window.item_id ?? ''}|${window.frequency}|${window.future.length}`;
}

async function loadWindows(dataPath: string, signatures: readonly string[]): Promise<RawWindow[]> {
  const wanted = new Set(signatures);
  const found = new Map<string, RawWindow>();
  const rl = readline.createInterface({
    input: fs.createReadStream(dataPath, 'utf-8'),
    crlfDelay: Infinity,
  });
  for await (const line of rl) {
    if (found.size === wanted.size) break;
    const trimmed = line.trim();
    if (!trimmed) continue;
    const row = JSON.parse(trimmed) as RawWindow;
    const signature = windowSignature(row);
    if (wanted.has(signature) && !found.has(signature)) found.set(signature, row);
  }
  return signatures.map((signature) => {
    const row = found.get(signature);
    if (!row) {
      throw new Error(
        'Forecast cache does not match the current data selection; rerun the benchmark with the same arguments.',
      );
    }
    return row;
  });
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

function safeMean(values: readonly number[]): number {
  let sum = 0;
  let count = 0;
  for (const value of values) {
    if (Number.isFinite(value)) {
      sum += value;
      count += 1;
    }
  }
  return count > 0 ? sum / count : Number.NaN;
}

function averageProfiles(profiles: readonly SeriesProfile[]): SeriesProfile {
  const first = profiles[0]!;
  return {
    historyLength: safeMean(profiles.map((profile) => profile.historyLength)),
    horizon: first.horizon,
    frequency: first.frequency,
    missingFraction: safeMean(profiles.map((profile) => profile.missingFraction)),
    seasonalityPeriod: first.seasonalityPeriod,
    trendR2: safeMean(profiles.map((profile) => profile.trendR2)),
    trendScore: safeMean(profiles.map((profile) => profile.trendScore)),
    volatility: safeMean(profiles.map((profile) => profile.volatility)),
    seasonalAutocorrelation: safeMean(profiles.map((profile) => profile.seasonalAutocorrelation)),
  };
}

async function main(): Promise<void> {
  const cache = await readForecastCache(values.cache!);
  if (![1, 2, 3, 4].includes(cache.schema)) {
    throw new Error(`Unsupported forecast cache schema: ${cache.schema}`);
  }
  const ordered = await loadWindows(values.data!, cache.windows);
  const modelNames = Object.keys(cache.models).sort();
  if (modelNames.length < 2) {
    throw new Error('Gate stability requires at least two cached models.');
  }

  const configOrder: string[] = [];
  const indicesByConfig = new Map<string, number[]>();
  ordered.forEach((window, index) => {
    if (!indicesByConfig.has(window.config)) {
      indicesByConfig.set(window.config, []);
      configOrder.push(window.config);
    }
    indicesByConfig.get(window.config)!.push(index);
  });

  // Precompute per-window scores, baseline MASE and series profiles once.
  const records: WindowRecord[] = ordered.map((window, index) => {
    const series: GiftEvalWindow = {
      config: window.config,
      itemId: `${window.config}#${index}`,
      frequency: window.frequency,
      history: window.history,
      future: window.future,
    };
    const scores: Record<string, GiftEvalWindowScores | undefined> = {};
    for (const name of modelNames) {
      const forecast = cache.models[name]?.[String(index)] as GiftEvalForecast | undefined;
      if (!forecast) {
        scores[name] = undefined;
        continue;
      }
      try {
        scores[name] = scoreGiftEvalWindow(series, forecast);
      } catch {
        scores[name] = undefined;
      }
    }
    let baseline: GiftEvalWindowScores | undefined;
    try {
      baseline = scoreGiftEvalWindow(series, giftEvalBaselineForecast(series, 'seasonal-naive'));
    } catch {
      baseline = undefined;
    }
    return {
      index,
      config: window.config,
      seriesId: series.itemId!,
      series,
      profile: profileSeries(window.history, window.frequency, window.future.length),
      scores,
      baseline,
    };
  });

  const summarizeFor = (indices: readonly number[], model: string): MetricSummary | undefined => {
    const scores: GiftEvalWindowScores[] = [];
    for (const index of indices) {
      const score = records[index]!.scores[model];
      if (score) scores.push(score);
    }
    if (scores.length === 0) return undefined;
    return summarizeGiftEval(scores);
  };

  const buildEvidence = (
    validationByConfig: ReadonlyMap<string, readonly number[]>,
  ): AdvisorInput => {
    const overall: Record<string, MetricSummary> = {};
    for (const name of modelNames) {
      const summary = summarizeFor([...validationByConfig.values()].flat(), name);
      if (summary) overall[name] = summary;
    }
    const groups: AdvisorGroupEvidence[] = [];
    for (const config of configOrder) {
      const indices = validationByConfig.get(config) ?? [];
      if (indices.length === 0) continue;
      const metrics: Record<string, MetricSummary> = {};
      for (const name of modelNames) {
        const summary = summarizeFor(indices, name);
        if (summary) metrics[name] = summary;
      }
      groups.push({
        id: config,
        seriesCount: indices.length,
        profile: averageProfiles(indices.map((index) => records[index]!.profile)),
        metrics,
      });
    }
    return { metric, modelNames, overall, groups };
  };

  interface SplitOutcome {
    readonly wql: number;
    readonly normalizedMase: number;
    readonly mae: number;
    readonly gatedGroups: number;
    readonly perConfig: {
      readonly wql: Record<string, number>;
      readonly ratio: Record<string, number>;
    };
  }

  const evaluatePlan = (
    plan: ReturnType<typeof heuristicAdvisorPlan>,
    holdoutByConfig: ReadonlyMap<string, readonly number[]>,
  ): SplitOutcome => {
    const decisionByGroup = new Map(plan.decisions.map((decision) => [decision.groupId, decision]));
    const chosenScores: GiftEvalWindowScores[] = [];
    const perConfigWql: Record<string, number> = {};
    const perConfigRatio: Record<string, number> = {};
    let gatedGroups = 0;
    for (const decision of plan.decisions) {
      if (decision.mode === 'default') gatedGroups += 1;
    }
    for (const config of configOrder) {
      const indices = holdoutByConfig.get(config) ?? [];
      if (indices.length === 0) continue;
      const decision = decisionByGroup.get(config);
      const chosen =
        decision && decision.mode === 'select' && decision.model
          ? decision.model
          : plan.defaultModel;
      const configScores: GiftEvalWindowScores[] = [];
      const baselineScores: GiftEvalWindowScores[] = [];
      for (const index of indices) {
        const record = records[index]!;
        const score = record.scores[chosen];
        if (!score) continue;
        configScores.push(score);
        chosenScores.push(score);
        if (record.baseline) baselineScores.push(record.baseline);
      }
      const summary = summarizeGiftEval(configScores);
      if (Number.isFinite(summary.wql)) perConfigWql[config] = summary.wql;
      const baselineSummary = summarizeGiftEval(baselineScores);
      if (
        Number.isFinite(summary.mase) &&
        Number.isFinite(baselineSummary.mase) &&
        baselineSummary.mase > 0
      ) {
        perConfigRatio[config] = summary.mase / baselineSummary.mase;
      }
    }
    const pooled = summarizeGiftEval(chosenScores);
    const ratios = Object.values(perConfigRatio);
    return {
      wql: pooled.wql,
      normalizedMase: ratios.length > 0 ? geometricMean(ratios) : Number.NaN,
      mae: pooled.mae,
      gatedGroups,
      perConfig: { wql: perConfigWql, ratio: perConfigRatio },
    };
  };

  interface GateSummary {
    readonly gate: number;
    readonly splits: number;
    readonly meanWql: number;
    readonly meanNormalizedMase: number;
    readonly meanMae: number;
    readonly meanDeltaNormalizedMase: number;
    readonly meanDeltaWql: number;
    readonly winNormalizedMase: number;
    readonly winWql: number;
    readonly meanGatedGroups: number;
  }

  const results: Array<{
    validationFraction: number;
    seeds: number;
    meanValidationWindows: number;
    meanHoldoutWindows: number;
    gates: GateSummary[];
  }> = [];

  const primaryOutcomes = new Map<number, SplitOutcome>();
  let primaryBestFixed: SplitOutcome | null = null;
  let primarySmall: SplitOutcome | null = null;
  let primaryHoldoutByConfig: ReadonlyMap<string, readonly number[]> | null = null;

  for (const validationFraction of validationFractions) {
    let validationWindowCount = 0;
    let holdoutWindowCount = 0;
    const totals = new Map<
      number,
      {
        wql: number[];
        normalizedMase: number[];
        mae: number[];
        deltaMase: number[];
        deltaWql: number[];
        winMase: number;
        winWql: number;
        gated: number[];
      }
    >();
    for (const gate of gates) {
      totals.set(gate, {
        wql: [],
        normalizedMase: [],
        mae: [],
        deltaMase: [],
        deltaWql: [],
        winMase: 0,
        winWql: 0,
        gated: [],
      });
    }
    let completed = 0;
    for (let seed = 0; seed < seeds; seed++) {
      const validationByConfig = new Map<string, number[]>();
      const holdoutByConfig = new Map<string, number[]>();
      configOrder.forEach((config, configIndex) => {
        const indices = [...(indicesByConfig.get(config) ?? [])];
        const rand = mulberry32(0x9e3779b9 ^ (seed * 1000003 + configIndex));
        for (let i = indices.length - 1; i > 0; i--) {
          const j = Math.floor(rand() * (i + 1));
          [indices[i], indices[j]] = [indices[j]!, indices[i]!];
        }
        if (indices.length < 2) {
          throw new Error(
            `Configuration "${config}" has ${indices.length} window(s); at least two are required to split.`,
          );
        }
        const count = Math.max(
          1,
          Math.min(indices.length - 1, Math.round(indices.length * validationFraction)),
        );
        validationByConfig.set(
          config,
          indices.slice(0, count).sort((a, b) => a - b),
        );
        holdoutByConfig.set(
          config,
          indices.slice(count).sort((a, b) => a - b),
        );
        validationWindowCount += count;
        holdoutWindowCount += indices.length - count;
      });
      const evidence = buildEvidence(validationByConfig);

      // Best fixed model on validation evidence, scored on holdout.
      const fixedPlan = heuristicAdvisorPlan(evidence, metric);
      const fixedOutcome = evaluatePlan(fixedPlan, holdoutByConfig);
      // Small reference (the best single model on the full sample).
      const smallPlan = { ...fixedPlan, defaultModel: 'chronos-3-small', decisions: [] };
      const smallOutcome = evaluatePlan(smallPlan, holdoutByConfig);

      for (const gate of gates) {
        const plan = heuristicAdvisorPlan(evidence, metric, { minConfidence: gate });
        const outcome = evaluatePlan(plan, holdoutByConfig);
        const bucket = totals.get(gate)!;
        bucket.wql.push(outcome.wql);
        bucket.normalizedMase.push(outcome.normalizedMase);
        bucket.mae.push(outcome.mae);
        bucket.deltaMase.push(outcome.normalizedMase - smallOutcome.normalizedMase);
        bucket.deltaWql.push(outcome.wql - smallOutcome.wql);
        if (outcome.normalizedMase < smallOutcome.normalizedMase) bucket.winMase += 1;
        if (outcome.wql < smallOutcome.wql) bucket.winWql += 1;
        bucket.gated.push(outcome.gatedGroups);
        if (validationFraction === 0.5 && seed === 0) {
          primaryOutcomes.set(gate, outcome);
        }
      }
      if (validationFraction === 0.5 && seed === 0) {
        primaryBestFixed = fixedOutcome;
        primarySmall = smallOutcome;
        primaryHoldoutByConfig = holdoutByConfig;
      }
      completed += 1;
    }
    results.push({
      validationFraction,
      seeds: completed,
      meanValidationWindows: validationWindowCount / completed,
      meanHoldoutWindows: holdoutWindowCount / completed,
      gates: gates.map((gate) => {
        const bucket = totals.get(gate)!;
        return {
          gate,
          splits: completed,
          meanWql: safeMean(bucket.wql),
          meanNormalizedMase: safeMean(bucket.normalizedMase),
          meanMae: safeMean(bucket.mae),
          meanDeltaNormalizedMase: safeMean(bucket.deltaMase),
          meanDeltaWql: safeMean(bucket.deltaWql),
          winNormalizedMase: bucket.winMase / completed,
          winWql: bucket.winWql / completed,
          meanGatedGroups: safeMean(bucket.gated),
        };
      }),
    });
  }

  interface BootstrapResult {
    readonly deltaMean: number;
    readonly ciLow: number;
    readonly ciHigh: number;
    readonly probabilityBetter: number;
  }

  function clusterBootstrap(
    a: SplitOutcome['perConfig'],
    b: SplitOutcome['perConfig'],
    key: 'wql' | 'ratio',
    samples: number,
  ): BootstrapResult {
    const configs = configOrder.filter(
      (config) =>
        (key === 'wql' ? a.wql[config] : a.ratio[config]) !== undefined &&
        (key === 'wql' ? b.wql[config] : b.ratio[config]) !== undefined,
    );
    if (configs.length === 0) {
      return {
        deltaMean: Number.NaN,
        ciLow: Number.NaN,
        ciHigh: Number.NaN,
        probabilityBetter: Number.NaN,
      };
    }
    const rand = mulberry32(0x5eed1234);
    const deltas: number[] = [];
    for (let r = 0; r < samples; r++) {
      const sample: string[] = [];
      for (let i = 0; i < configs.length; i++) {
        sample.push(configs[Math.floor(rand() * configs.length)]!);
      }
      let valueA: number;
      let valueB: number;
      if (key === 'wql') {
        valueA = safeMean(sample.map((config) => a.wql[config]!));
        valueB = safeMean(sample.map((config) => b.wql[config]!));
      } else {
        valueA = geometricMean(sample.map((config) => a.ratio[config]!));
        valueB = geometricMean(sample.map((config) => b.ratio[config]!));
      }
      deltas.push(valueA - valueB);
    }
    deltas.sort((x, y) => x - y);
    return {
      deltaMean: safeMean(deltas),
      ciLow: deltas[Math.floor(0.025 * deltas.length)]!,
      ciHigh: deltas[Math.floor(0.975 * deltas.length)]!,
      probabilityBetter: deltas.filter((delta) => delta < 0).length / deltas.length,
    };
  }

  const primaryBootstrap: Array<{
    gate: number;
    vsSmallNormalizedMase: BootstrapResult;
    vsSmallWql: BootstrapResult;
    vsBestFixedNormalizedMase: BootstrapResult;
    vsBestFixedWql: BootstrapResult;
  }> = [];
  if (primaryBestFixed && primarySmall) {
    for (const gate of gates) {
      const outcome = primaryOutcomes.get(gate);
      if (!outcome) continue;
      primaryBootstrap.push({
        gate,
        vsSmallNormalizedMase: clusterBootstrap(
          outcome.perConfig,
          primarySmall.perConfig,
          'ratio',
          bootstrapSamples,
        ),
        vsSmallWql: clusterBootstrap(
          outcome.perConfig,
          primarySmall.perConfig,
          'wql',
          bootstrapSamples,
        ),
        vsBestFixedNormalizedMase: clusterBootstrap(
          outcome.perConfig,
          primaryBestFixed.perConfig,
          'ratio',
          bootstrapSamples,
        ),
        vsBestFixedWql: clusterBootstrap(
          outcome.perConfig,
          primaryBestFixed.perConfig,
          'wql',
          bootstrapSamples,
        ),
      });
    }
  }

  const report = {
    schema: 1,
    generatedAt: new Date().toISOString(),
    protocol: {
      configurations: configOrder.length,
      windowsPerConfig: configOrder.length > 0 ? indicesByConfig.get(configOrder[0]!)!.length : 0,
      metric,
      gates,
      seeds,
      validationFractions,
      split: 'deterministic random stratified selection per configuration',
      bootstrapSamples,
      models: modelNames,
    },
    results,
    primarySplit: {
      description: 'validation size 25, seed 0 (paired config-cluster bootstrap)',
      bootstrap: primaryBootstrap,
    },
  };

  if (values.json) fs.writeFileSync(values.json, `${JSON.stringify(report, null, 2)}\n`);
  if (values.md) {
    const lines: string[] = [];
    lines.push('# Confidence Gate Stability Across Validation Splits');
    lines.push('');
    lines.push(
      `Deterministic stratified splits of the ${configOrder.length}-configuration GIFT-Eval sample (up to ${report.protocol.windowsPerConfig} windows per configuration), objective \`${metric}\`. Each row averages ${seeds} seeds per validation fraction; deltas are relative to \`chronos-3-small\`.`,
    );
    lines.push('');
    lines.push(
      '| Validation fraction | Mean val/holdout windows | Gate | Mean WQL | Mean normMASE | Mean MAE | Δ normMASE | Δ WQL | Win normMASE | Win WQL | Gated groups |',
    );
    lines.push('| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |');
    for (const result of results) {
      for (const entry of result.gates) {
        lines.push(
          `| ${result.validationFraction} | ${result.meanValidationWindows.toFixed(0)}/${result.meanHoldoutWindows.toFixed(0)} | ${entry.gate} | ${entry.meanWql.toFixed(4)} | ${entry.meanNormalizedMase.toFixed(4)} | ${entry.meanMae.toFixed(2)} | ${entry.meanDeltaNormalizedMase.toFixed(4)} | ${entry.meanDeltaWql.toFixed(4)} | ${(entry.winNormalizedMase * 100).toFixed(0)}% | ${(entry.winWql * 100).toFixed(0)}% | ${entry.meanGatedGroups.toFixed(1)} |`,
        );
      }
    }
    lines.push('');
    lines.push('## Paired config-cluster bootstrap on the primary 50/50 split');
    lines.push('');
    lines.push(
      '| Gate | Δ normMASE vs Small [95% CI] | P(better) | Δ WQL vs Small [95% CI] | P(better) |',
    );
    lines.push('| ---: | --- | ---: | --- | ---: |');
    for (const entry of primaryBootstrap) {
      const nm = entry.vsSmallNormalizedMase;
      const wql = entry.vsSmallWql;
      lines.push(
        `| ${entry.gate} | ${nm.deltaMean.toFixed(4)} [${nm.ciLow.toFixed(4)}, ${nm.ciHigh.toFixed(4)}] | ${nm.probabilityBetter.toFixed(3)} | ${wql.deltaMean.toFixed(4)} [${wql.ciLow.toFixed(4)}, ${wql.ciHigh.toFixed(4)}] | ${wql.probabilityBetter.toFixed(3)} |`,
      );
    }
    lines.push('');
    fs.writeFileSync(values.md, `${lines.join('\n')}\n`);
  }

  console.log(JSON.stringify(report, null, 2));
}

await main();
