#!/usr/bin/env npx tsx
/**
 * Offline evaluation of the multi-model orchestration advisor on cached
 * GIFT-Eval forecasts.
 *
 * The script reads the JSONL subset and the forecast cache written by
 * `scripts/gift-eval-benchmark.mts` (same `--data`, `--limit-per-config` and
 * context cap; legacy JSON and streaming NDJSON caches are both supported), splits each configuration's windows deterministically into a
 * validation half (even positions) and a held-out half (odd positions), derives
 * routing plans from validation evidence only and scores the resulting
 * recommendations on the held-out windows.
 *
 * Compared plans:
 *   - best-fixed: the single model with the lowest validation metric overall
 *   - heuristic:  deterministic per-config selection on validation evidence
 *   - llm:        optional OpenAI-compatible LLM advisor (--llm) on the same
 *                 evidence, with heuristic fallback when the request fails
 *
 * Usage:
 *   tsx scripts/benchmark-advisor.mts --data subset.jsonl --cache cache.json \
 *     --metric wql --json advisor-report.json --md advisor-report.md [--llm]
 *
 * Environment for --llm (never logged or written):
 *   TIMESFM_LLM_BASE_URL / DEEPSEEK_BASE_URL (default https://api.deepseek.com/v1)
 *   TIMESFM_LLM_MODEL    (default deepseek-chat)
 *   TIMESFM_LLM_API_KEY / DEEPSEEK_API_KEY
 */

import fs from 'node:fs';
import readline from 'node:readline';
import { parseArgs } from 'node:util';

import {
  applyAdvisorPlan,
  buildAdvisorInput,
  buildAdvisorSeriesEvidence,
  buildLearnedRouterSamples,
  createOpenAiCompatibleAdvisorClient,
  heuristicAdvisorPlan,
  LearnedRouterAdvisor,
  LlmForecastAdvisor,
  normalizedMaseForForecasts,
  scoreOrchestrationForecasts,
  type AdvisorMetric,
  type AdvisorPlan,
  type MetricSummary,
  type OrchestrationRunResult,
  type OrchestrationSeries,
} from '../packages/timesfm-core/src/orchestration.ts';
import {
  fitLearnedRouter,
  type LearnedRouterSample,
} from '../packages/timesfm-core/src/learned-router.ts';
import type { GiftEvalForecast } from '../packages/timesfm-core/src/benchmarks/gift-eval.ts';
import { readForecastCache } from './lib/forecast-cache.mts';

const { values } = parseArgs({
  options: {
    data: { type: 'string', short: 'd' },
    cache: { type: 'string' },
    metric: { type: 'string', default: 'wql' },
    'limit-per-config': { type: 'string', default: '10' },
    json: { type: 'string' },
    md: { type: 'string' },
    llm: { type: 'boolean', default: false },
    'llm-base-url': { type: 'string' },
    'llm-model': { type: 'string' },
    'llm-timeout-ms': { type: 'string', default: '60000' },
    'llm-max-tokens': { type: 'string' },
    'llm-retries': { type: 'string', default: '0' },
    'llm-retry-delay-ms': { type: 'string', default: '1000' },
    'blend-temperature': { type: 'string', default: '0.2' },
    'blend-top-k': { type: 'string', default: '3' },
    'heuristic-min-confidence': { type: 'string', default: '0' },
    'learned-router': { type: 'boolean', default: false },
    'learned-alpha': { type: 'string', default: 'auto' },
    'learned-mode': { type: 'string', default: 'select' },
    'learned-temperature': { type: 'string', default: '0.1' },
    'learned-top-k': { type: 'string', default: '3' },
    help: { type: 'boolean', short: 'h' },
  },
  allowPositionals: false,
});

if (values.help) {
  console.log(
    `Usage: tsx scripts/benchmark-advisor.mts --data <subset.jsonl> --cache <cache.json> [options]

  -d, --data <file>          GIFT-Eval subset JSONL used by the benchmark run
      --cache <file>         Forecast cache written by gift-eval-benchmark
      --metric <name>        wql, mase or mae (default: wql)
      --limit-per-config <n> Must match the benchmark run (default: 10)
      --json <file>          Write JSON report
      --md <file>            Write Markdown report
      --llm                  Evaluate an LLM advisor (env credentials required)
      --llm-base-url <url>   OpenAI-compatible base URL
      --llm-model <model>    Model identifier
      --llm-timeout-ms <n>   Per-request timeout in ms (default 60000)
      --llm-max-tokens <n>   Optional completion token cap for the LLM request
      --llm-retries <n>      Retries for transient LLM failures (default 0)
      --llm-retry-delay-ms <n> Delay between retries in ms (default 1000)
      --blend-temperature <n> Softmax temperature for the heuristic blend (default: 0.2)
      --blend-top-k <n>      Models mixed by the heuristic blend (default: 3)
      --heuristic-min-confidence <n> Confidence gate for heuristic groups in [0, 1] (default: 0)
      --learned-router       Evaluate a ridge-regression learned router trained on validation windows
      --learned-alpha <n>    Ridge penalty, or "auto" for grouped CV on validation configs (default: auto)
      --learned-mode <name>  select or blend (default: select)
      --learned-temperature <n> Softmax temperature for learned blend mode (default: 0.1)
      --learned-top-k <n>    Models mixed by learned blend mode (default: 3)
  -h, --help                 Show help`,
  );
  process.exit(0);
}

interface RawWindow {
  config: string;
  item_id: string;
  frequency: string;
  history: number[];
  future: number[];
}

interface PlanEvaluation {
  readonly id: string;
  readonly label: string;
  readonly plan: AdvisorPlan;
  readonly metrics: MetricSummary | null;
  readonly normalizedMase: number | null;
  readonly decisions: number;
  readonly sources: string;
}

interface SingleModelEvaluation {
  readonly name: string;
  readonly metrics: MetricSummary | null;
  readonly normalizedMase: number | null;
}

const metric = values.metric as AdvisorMetric;
if (!['wql', 'mase', 'mae'].includes(metric)) {
  throw new Error(`--metric must be wql, mase or mae, got ${values.metric}`);
}
const limitPerConfig = Number(values['limit-per-config']);
if (!Number.isInteger(limitPerConfig) || limitPerConfig < 1) {
  throw new Error(
    `--limit-per-config must be a positive integer, got ${values['limit-per-config']}`,
  );
}
if (!values.data || !values.cache) {
  throw new Error('--data and --cache are required');
}

for (const required of [values.data, values.cache]) {
  if (!fs.existsSync(required)) throw new Error(`File not found: ${required}`);
}

function windowSignature(window: RawWindow): string {
  return `${window.config}|${window.item_id ?? ''}|${window.frequency}|${window.future.length}`;
}

/**
 * Stream the JSONL subset and retain only the windows referenced by the cache
 * signature list, keeping memory bounded on large 97-configuration subsets.
 */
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

function selectLearnedAlpha(
  samples: readonly LearnedRouterSample[],
  groups: readonly string[],
  modelNames: readonly string[],
  alphas: readonly number[],
): number {
  const uniqueGroups = [...new Set(groups)];
  const folds = Math.min(5, uniqueGroups.length);
  if (folds < 2) return alphas[0] ?? 1;
  const foldOf = new Map(uniqueGroups.map((group, index) => [group, index % folds]));
  let bestAlpha = alphas[0] ?? 1;
  let bestScore = Number.POSITIVE_INFINITY;
  for (const alpha of alphas) {
    let ratioSum = 0;
    let count = 0;
    for (let fold = 0; fold < folds; fold++) {
      const train: LearnedRouterSample[] = [];
      const test: LearnedRouterSample[] = [];
      for (let index = 0; index < samples.length; index++) {
        if (foldOf.get(groups[index]!) === fold) test.push(samples[index]!);
        else train.push(samples[index]!);
      }
      if (train.length === 0 || test.length === 0) continue;
      const model = fitLearnedRouter(train, { alpha, models: modelNames });
      for (const sample of test) {
        const predicted = model.predict(sample.features);
        const finiteModels = modelNames.filter((name) => Number.isFinite(sample.losses[name]));
        if (finiteModels.length === 0) continue;
        const chosen = [...finiteModels].sort((a, b) => predicted[a]! - predicted[b]!)[0]!;
        const chosenLoss = sample.losses[chosen]!;
        const bestLoss = Math.min(...finiteModels.map((name) => sample.losses[name]!));
        ratioSum += chosenLoss / Math.max(bestLoss, 1e-8);
        count += 1;
      }
    }
    const score = count > 0 ? ratioSum / count : Number.POSITIVE_INFINITY;
    if (score < bestScore) {
      bestScore = score;
      bestAlpha = alpha;
    }
  }
  return bestAlpha;
}

async function main(): Promise<void> {
  const cache = await readForecastCache(values.cache!);
  if (![1, 2, 3, 4].includes(cache.schema)) {
    throw new Error(`Unsupported forecast cache schema: ${cache.schema}`);
  }
  // Cache window signatures are ordered exactly like the benchmark selection
  // (configuration, then item id, capped at --limit-per-config).
  const ordered = await loadWindows(values.data!, cache.windows);
  const configOrder: string[] = [];
  const indicesByConfig = new Map<string, number[]>();
  ordered.forEach((window, index) => {
    if (!indicesByConfig.has(window.config)) {
      indicesByConfig.set(window.config, []);
      configOrder.push(window.config);
    }
    indicesByConfig.get(window.config)!.push(index);
  });

  const modelNames = Object.keys(cache.models).sort();
  if (modelNames.length < 2) {
    throw new Error('Advisor evaluation requires at least two cached models.');
  }
  const maxContext = cache.contextCap;
  const toSeries = (window: RawWindow, index: number): OrchestrationSeries => ({
    id: `${window.config}#${index}`,
    group: window.config,
    frequency: window.frequency,
    // Cached forecasts were produced from the context truncated to the cache
    // cap; MASE scaling and the seasonal-naive baseline must still use the
    // full observed history, exactly like the GIFT-Eval scorer.
    history: window.history,
    horizon: window.future.length,
    future: window.future,
  });

  const buildRun = (
    indices: readonly number[],
  ): {
    series: OrchestrationSeries[];
    run: OrchestrationRunResult;
  } => {
    const series = indices.map((index) => toSeries(ordered[index]!, index));
    const forecasts: Record<string, Array<GiftEvalForecast | undefined>> = {};
    for (const name of modelNames) {
      const map = cache.models[name] ?? {};
      forecasts[name] = indices.map((index) => map[String(index)]);
    }
    const summaries = modelNames.map((name) => ({
      name,
      forecasts: forecasts[name]!.filter(Boolean).length,
      errors: forecasts[name]!.filter((f) => !f).length,
      metrics: scoreOrchestrationForecasts(series, forecasts[name]!),
    }));
    return {
      series,
      run: {
        modelNames,
        seriesIds: series.map((s) => s.id),
        forecasts,
        errors: [],
        summaries,
      },
    };
  };

  const validationIndices: number[] = [];
  const holdoutIndices: number[] = [];
  for (const config of configOrder) {
    const indices = indicesByConfig.get(config) ?? [];
    indices.forEach((index, position) => {
      if (position % 2 === 0) validationIndices.push(index);
      else holdoutIndices.push(index);
    });
  }
  if (validationIndices.length === 0 || holdoutIndices.length === 0) {
    throw new Error('Split produced an empty validation or holdout half.');
  }

  const validation = buildRun(validationIndices);
  const holdout = buildRun(holdoutIndices);
  const evidence = buildAdvisorInput(validation.run, validation.series, metric);

  const singleModels: SingleModelEvaluation[] = holdout.run.summaries.map((summary) => ({
    name: summary.name,
    metrics: summary.metrics,
    normalizedMase: normalizedMaseForForecasts(
      holdout.series,
      holdout.run.forecasts[summary.name]!,
    ),
  }));

  const blendTemperature = Number(values['blend-temperature']);
  if (!Number.isFinite(blendTemperature) || blendTemperature <= 0) {
    throw new Error(
      `--blend-temperature must be a positive number, got ${values['blend-temperature']}`,
    );
  }
  const blendTopK = Number(values['blend-top-k']);
  if (!Number.isInteger(blendTopK) || blendTopK < 1) {
    throw new Error(`--blend-top-k must be a positive integer, got ${values['blend-top-k']}`);
  }
  const heuristicMinConfidence = Number(values['heuristic-min-confidence']);
  if (
    !Number.isFinite(heuristicMinConfidence) ||
    heuristicMinConfidence < 0 ||
    heuristicMinConfidence > 1
  ) {
    throw new Error(
      `--heuristic-min-confidence must be a number in [0, 1], got ${values['heuristic-min-confidence']}`,
    );
  }
  const heuristicOptions = {
    ...(heuristicMinConfidence > 0 ? { minConfidence: heuristicMinConfidence } : {}),
  };
  const heuristicPlan = heuristicAdvisorPlan(evidence, metric, heuristicOptions);
  const blendPlan = heuristicAdvisorPlan(evidence, metric, {
    policy: 'blend',
    temperature: blendTemperature,
    topK: blendTopK,
    ...heuristicOptions,
  });
  const fixedPlan: AdvisorPlan = {
    source: 'heuristic',
    metric,
    defaultModel: heuristicPlan.defaultModel,
    decisions: [],
    rationale: `best validation model overall by ${metric}: ${heuristicPlan.defaultModel}`,
  };

  const evaluatePlan = (id: string, label: string, plan: AdvisorPlan): PlanEvaluation => {
    const application = applyAdvisorPlan({
      plan,
      forecastsByModel: holdout.run.forecasts,
      series: holdout.series,
    });
    const metrics = scoreOrchestrationForecasts(holdout.series, application.forecasts);
    const normalizedMase = normalizedMaseForForecasts(holdout.series, application.forecasts);
    const modes = application.choices.reduce<Record<string, number>>((acc, choice) => {
      acc[choice.mode] = (acc[choice.mode] ?? 0) + 1;
      return acc;
    }, {});
    return {
      id,
      label,
      plan,
      metrics,
      normalizedMase,
      decisions: plan.decisions.length,
      sources: plan.source + (Object.keys(modes).length > 0 ? ` (${JSON.stringify(modes)})` : ''),
    };
  };

  const gateLabel = heuristicMinConfidence > 0 ? `, gate=${heuristicMinConfidence}` : '';
  const plans: PlanEvaluation[] = [
    evaluatePlan('best-fixed', 'Best fixed model (validation overall)', fixedPlan),
    evaluatePlan('heuristic', `Heuristic per-config selection${gateLabel}`, heuristicPlan),
    evaluatePlan(
      'heuristic-blend',
      `Heuristic per-config softmax blend (T=${blendTemperature}, K=${blendTopK}${gateLabel})`,
      blendPlan,
    ),
  ];

  if (values['learned-router']) {
    const dataset = buildLearnedRouterSamples(validation.run, validation.series, metric);
    const groups = validation.series.map((item) => item.group ?? 'default');
    let alpha: number;
    if (values['learned-alpha'] === 'auto') {
      alpha = selectLearnedAlpha(
        dataset.samples,
        groups,
        dataset.modelNames,
        [0.1, 1, 10, 100, 1000],
      );
    } else {
      alpha = Number(values['learned-alpha']);
      if (!Number.isFinite(alpha) || alpha <= 0) {
        throw new Error(
          `--learned-alpha must be a positive number, got ${values['learned-alpha']}`,
        );
      }
    }
    const mode = values['learned-mode'];
    if (mode !== 'select' && mode !== 'blend') {
      throw new Error(`--learned-mode must be select or blend, got ${mode}`);
    }
    const learnedTemperature = Number(values['learned-temperature']);
    if (!Number.isFinite(learnedTemperature) || learnedTemperature <= 0) {
      throw new Error(
        `--learned-temperature must be a positive number, got ${values['learned-temperature']}`,
      );
    }
    const learnedTopK = Number(values['learned-top-k']);
    if (!Number.isInteger(learnedTopK) || learnedTopK < 1) {
      throw new Error(`--learned-top-k must be a positive integer, got ${values['learned-top-k']}`);
    }
    const router = fitLearnedRouter(dataset.samples, {
      alpha,
      models: dataset.modelNames,
    });
    const groupMetricsByGroup: Record<string, Record<string, MetricSummary>> = {};
    for (const group of evidence.groups) groupMetricsByGroup[group.id] = { ...group.metrics };
    const holdoutInput = {
      ...evidence,
      series: buildAdvisorSeriesEvidence(
        holdout.run,
        holdout.series,
        modelNames,
        groupMetricsByGroup,
        metric,
      ),
    };
    const advisor = new LearnedRouterAdvisor(router, {
      metric,
      mode,
      temperature: learnedTemperature,
      topK: learnedTopK,
    });
    const learnedPlan = await advisor.recommend(holdoutInput, metric);
    plans.push(
      evaluatePlan('learned-router', `Learned router (${mode}, alpha=${alpha})`, learnedPlan),
    );
  }

  if (values.llm) {
    const baseUrl =
      values['llm-base-url'] ??
      process.env.TIMESFM_LLM_BASE_URL ??
      process.env.DEEPSEEK_BASE_URL ??
      'https://api.deepseek.com/v1';
    const model = values['llm-model'] ?? process.env.TIMESFM_LLM_MODEL ?? 'deepseek-chat';
    const apiKey = process.env.TIMESFM_LLM_API_KEY ?? process.env.DEEPSEEK_API_KEY;
    if (!apiKey) {
      throw new Error(
        'LLM evaluation requires TIMESFM_LLM_API_KEY or DEEPSEEK_API_KEY in the environment.',
      );
    }
    const timeoutMs = Number(values['llm-timeout-ms']);
    if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
      throw new Error(
        `--llm-timeout-ms must be a positive number, got ${values['llm-timeout-ms']}`,
      );
    }
    let maxTokens: number | undefined;
    if (values['llm-max-tokens'] !== undefined) {
      const parsed = Number(values['llm-max-tokens']);
      if (!Number.isInteger(parsed) || parsed <= 0) {
        throw new Error(
          `--llm-max-tokens must be a positive integer, got ${values['llm-max-tokens']}`,
        );
      }
      maxTokens = parsed;
    }
    const retries = Number(values['llm-retries']);
    if (!Number.isInteger(retries) || retries < 0) {
      throw new Error(`--llm-retries must be a non-negative integer, got ${values['llm-retries']}`);
    }
    const retryDelayMs = Number(values['llm-retry-delay-ms']);
    if (!Number.isFinite(retryDelayMs) || retryDelayMs < 0) {
      throw new Error(
        `--llm-retry-delay-ms must be a non-negative number, got ${values['llm-retry-delay-ms']}`,
      );
    }
    const client = createOpenAiCompatibleAdvisorClient({
      baseUrl,
      model,
      apiKey,
      timeoutMs,
      retries,
      retryDelayMs,
      ...(maxTokens !== undefined ? { maxTokens } : {}),
    });
    const advisor = new LlmForecastAdvisor(client, { metric, timeoutMs, allowFallback: true });
    const llmPlan = await advisor.recommend(evidence, metric);
    plans.push(evaluatePlan('llm', `LLM advisor (${model})`, llmPlan));
  }

  const report = {
    schema: 1,
    generatedAt: new Date().toISOString(),
    protocol: {
      source: 'Salesforce/GiftEvalParquet',
      configurations: configOrder.length,
      validationWindows: validationIndices.length,
      holdoutWindows: holdoutIndices.length,
      limitPerConfig,
      contextCap: maxContext,
      metric,
      split: 'alternating windows per configuration (even = validation, odd = holdout)',
      models: modelNames,
    },
    singleModels,
    plans,
  };

  if (values.json) fs.writeFileSync(values.json, `${JSON.stringify(report, null, 2)}\n`);
  if (values.md) {
    const lines: string[] = [];
    lines.push('# Offline Advisor Evaluation');
    lines.push('');
    lines.push(
      `Plans are derived from the validation half (${validationIndices.length} windows) and scored on the held-out half (${holdoutIndices.length} windows) across ${configOrder.length} configurations (metric: \`${metric}\`, context cap ${maxContext}).`,
    );
    lines.push('');
    lines.push('| Model / plan | WQL | normMASE (geo) | MAE | Decisions |');
    lines.push('| --- | ---: | ---: | ---: | ---: |');
    for (const single of singleModels) {
      lines.push(
        `| ${single.name} (single) | ${single.metrics ? single.metrics.wql.toFixed(4) : 'n/a'} | ${single.normalizedMase !== null ? single.normalizedMase.toFixed(4) : 'n/a'} | ${single.metrics ? single.metrics.mae.toFixed(2) : 'n/a'} | — |`,
      );
    }
    for (const plan of plans) {
      lines.push(
        `| ${plan.label} | ${plan.metrics ? plan.metrics.wql.toFixed(4) : 'n/a'} | ${plan.normalizedMase !== null ? plan.normalizedMase.toFixed(4) : 'n/a'} | ${plan.metrics ? plan.metrics.mae.toFixed(2) : 'n/a'} | ${plan.decisions} |`,
      );
    }
    lines.push('');
    lines.push('## Plan rationales');
    lines.push('');
    for (const plan of plans) {
      lines.push(`- **${plan.id}** (${plan.sources}): ${plan.plan.rationale}`);
    }
    lines.push('');
    fs.writeFileSync(values.md, `${lines.join('\n')}\n`);
  }

  console.log(
    JSON.stringify(
      {
        validationWindows: validationIndices.length,
        holdoutWindows: holdoutIndices.length,
        models: singleModels.map((s) => ({
          name: s.name,
          wql: s.metrics?.wql ?? null,
          normalizedMase: s.normalizedMase,
        })),
        plans: plans.map((p) => ({
          id: p.id,
          wql: p.metrics?.wql ?? null,
          normalizedMase: p.normalizedMase,
          decisions: p.decisions,
        })),
      },
      null,
      2,
    ),
  );
}

await main();
