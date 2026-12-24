import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as os from 'node:os';

import {
  extractRouterFeatures,
  fitLearnedRouter,
  type AdvisorInput,
  type AdvisorPlan,
  type ForecastAdvisor,
  type GiftEvalForecast,
  type LearnedRouterSample,
} from '@agentix-e/timesfm-core';

import {
  orchestrateCSV,
  resolveModelName,
  type LoadedOrchestrationModel,
  type OrchestrateModelSpec,
} from '../src/orchestrate';
import type { CSVForecastLogger } from '../src/csv-forecast';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

let tmpDir: string;

beforeEach(() => {
  tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'timesfm-orchestrate-'));
});

afterEach(() => {
  fs.rmSync(tmpDir, { recursive: true, force: true });
  vi.restoreAllMocks();
});

function writeCsv(name: string, lines: string[]): string {
  const file = path.join(tmpDir, name);
  fs.writeFileSync(file, lines.join('\n'));
  return file;
}

function linearCsv(rows = 60): string {
  const lines = ['date,a,b'];
  for (let i = 0; i < rows; i++) {
    lines.push(`2024-01-${String((i % 28) + 1).padStart(2, '0')},${i + 1},${(i + 1) * 2}`);
  }
  return writeCsv('series.csv', lines);
}

function flatForecast(horizon: number, value: number): GiftEvalForecast {
  const point = new Array<number>(horizon).fill(value);
  const quantiles = Array.from({ length: 9 }, () => new Array<number>(horizon).fill(value));
  return { point, quantiles };
}

interface FakeModel extends LoadedOrchestrationModel {
  readonly name: string;
  readonly calls: number;
  readonly disposed: () => boolean;
}

function createFakeModel(
  name: string,
  forecast: (history: readonly number[], horizon: number) => GiftEvalForecast,
): FakeModel {
  let calls = 0;
  let disposed = false;
  return {
    name,
    get calls() {
      return calls;
    },
    disposed: () => disposed,
    model: {
      name,
      async forecast(series) {
        calls += 1;
        return forecast(series.history, series.horizon);
      },
    },
    async dispose() {
      disposed = true;
    },
  };
}

function collectorLogger(): CSVForecastLogger & { messages: string[] } {
  const messages: string[] = [];
  return {
    messages,
    info: (message: string) => messages.push(message),
    error: (message: string) => messages.push(message),
  };
}

function makeSpec(kind: OrchestrateModelSpec['kind'], name?: string): OrchestrateModelSpec {
  return name ? { kind, name } : { kind };
}

/** Build a serialized learned router for two models from synthetic samples. */
function writeLearnedRouter(file: string, modelNames: readonly string[]): void {
  const samples: LearnedRouterSample[] = [];
  for (let i = 0; i < 12; i++) {
    const history = Array.from({ length: 30 }, (_, k) => k + i);
    const features = extractRouterFeatures({
      history,
      frequency: 'D',
      horizon: 4,
      modelNames,
      pointForecasts: {
        [modelNames[0]!]: flatForecast(4, history[history.length - 1]!).point,
        [modelNames[1]!]: flatForecast(4, 0).point,
      },
      groupMetrics: {
        [modelNames[0]!]: {
          windows: 1,
          mae: 1,
          rmse: 1,
          mase: 0.5,
          wql: 0.1,
          coverage80: 0.8,
        },
        [modelNames[1]!]: {
          windows: 1,
          mae: 5,
          rmse: 5,
          mase: 2.5,
          wql: 0.5,
          coverage80: 0.6,
        },
      },
      metric: 'wql',
    });
    samples.push({
      features,
      losses: { [modelNames[0]!]: 0.1 + (i % 3) * 0.01, [modelNames[1]!]: 0.4 + (i % 2) * 0.02 },
    });
  }
  const model = fitLearnedRouter(samples, { alpha: 1, models: [...modelNames] });
  fs.writeFileSync(file, JSON.stringify(model.toJSON()));
}

// ---------------------------------------------------------------------------
// resolveModelName
// ---------------------------------------------------------------------------

describe('resolveModelName', () => {
  it('maps backend kinds to canonical names', () => {
    expect(resolveModelName({ kind: 'timesfm' })).toBe('timesfm-2.5');
    expect(resolveModelName({ kind: 'chronos2' })).toBe('chronos-2');
    expect(resolveModelName({ kind: 'chronos3' })).toBe('chronos-3');
  });

  it('honours a custom name and trims whitespace', () => {
    expect(resolveModelName({ kind: 'timesfm', name: '  custom  ' })).toBe('custom');
  });

  it('rejects unknown kinds and blank names', () => {
    expect(() => resolveModelName({ kind: 'nope' as never })).toThrow(/Unsupported model kind/);
    expect(() => resolveModelName({ kind: 'timesfm', name: '   ' })).toThrow(/non-empty/);
    expect(() => resolveModelName(undefined as never)).toThrow(/Unsupported model kind/);
  });
});

// ---------------------------------------------------------------------------
// orchestrateCSV — heuristic advisor (default)
// ---------------------------------------------------------------------------

describe('orchestrateCSV', () => {
  it('runs multiple models, applies the heuristic plan and writes JSON', async () => {
    const input = linearCsv();
    const output = path.join(tmpDir, 'out.json');
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]! + 1),
    );
    const bad = createFakeModel('model-b', (_history, horizon) => flatForecast(horizon, -1000));
    const logger = collectorLogger();
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 4,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: {
        timesfm: async () => good,
        chronos2: async () => bad,
      },
      outputPath: output,
      outputFormat: 'json',
      logger,
    });

    expect(result.models).toEqual(['model-a', 'model-b']);
    expect(result.series.map((s) => s.id)).toEqual(['a', 'b']);
    expect(result.series[0]!.group).toBe('csv');
    expect(result.series[0]!.frequency).toBe('D');
    expect(result.outcome.plan.source).toBe('heuristic');
    expect(result.outcome.plan.defaultModel).toBe('model-a');
    expect(result.outcome.backtest?.windows).toBe(2);
    expect(good.calls).toBeGreaterThan(0);
    expect(bad.calls).toBeGreaterThan(0);
    expect(good.disposed()).toBe(true);
    expect(bad.disposed()).toBe(true);
    expect(logger.messages.some((m) => m.includes('Loading timesfm model'))).toBe(true);
    expect(logger.messages.some((m) => m.includes('Wrote JSON to'))).toBe(true);

    const parsed = JSON.parse(fs.readFileSync(output, 'utf-8')) as Record<string, unknown>;
    expect(parsed.models).toEqual(['model-a', 'model-b']);
    expect(parsed.metric).toBe('wql');
    expect(parsed.horizon).toBe(4);
    expect(parsed.plan).toMatchObject({ source: 'heuristic', defaultModel: 'model-a' });
    expect(parsed.backtest).toMatchObject({ windows: 2, seriesCount: 2 });
    const backtestSummary = (parsed.backtest as { models_summary: unknown[] }).models_summary;
    expect(backtestSummary).toHaveLength(2);
    const series = parsed.series as Record<string, Record<string, unknown>>;
    expect(series.a!.model).toBe('model-a');
    expect((series.a!.point_forecast as number[]).length).toBe(4);
    const quantiles = series.a!.quantiles as Record<string, number[]>;
    expect(Object.keys(quantiles)).toEqual([
      'q10',
      'q20',
      'q30',
      'q40',
      'q50',
      'q60',
      'q70',
      'q80',
      'q90',
    ]);
    expect(quantiles.q50!.length).toBe(4);
    expect(Array.isArray(parsed.models_summary)).toBe(true);
    expect(parsed.errors).toEqual([]);
  });

  it('applies the heuristic confidence gate and inherits the default model', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]! + 1),
    );
    const bad = createFakeModel('model-b', (_history, horizon) => flatForecast(horizon, -1000));
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 4,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: { timesfm: async () => good, chronos2: async () => bad },
      heuristic: { minConfidence: 1 },
      outputPath: path.join(tmpDir, 'gated.json'),
      logger: collectorLogger(),
    });
    expect(result.outcome.plan.defaultModel).toBe('model-a');
    expect(result.outcome.plan.decisions[0]).toMatchObject({
      groupId: 'csv',
      mode: 'default',
    });
    expect(result.outcome.plan.decisions[0]!.model).toBeUndefined();
    expect(result.outcome.plan.rationale).toContain('gate 1');
    expect(
      result.outcome.application.choices.every(
        (choice) => choice.mode === 'default' && choice.model === 'model-a',
      ),
    ).toBe(true);
  });

  it('writes CSV output and skips empty columns', async () => {
    const input = writeCsv('mixed.csv', [
      'date,keep,empty',
      ...Array.from(
        { length: 30 },
        (_, i) => `2024-02-${String((i % 28) + 1).padStart(2, '0')},${i + 1},`,
      ),
    ]);
    const output = path.join(tmpDir, 'out.csv');
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]!),
    );
    const logger = collectorLogger();
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 3,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => good },
      outputPath: output,
      outputFormat: 'csv',
      logger,
    });

    expect(result.series.map((s) => s.id)).toEqual(['keep']);
    expect(logger.messages.some((m) => m.includes('Skipping empty series "empty"'))).toBe(true);
    expect(logger.messages.some((m) => m.includes('Wrote CSV to'))).toBe(true);
    const csv = fs.readFileSync(output, 'utf-8');
    expect(csv).toContain('series_id,horizon_step,model,point_forecast,q10,q50,q90');
    expect(csv.trim().split('\n')).toHaveLength(4);
    expect(csv).toContain('keep,1,model-a');
  });

  it('writes JSON and CSV to stdout when no output path is given', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]!),
    );
    const writes: string[] = [];
    vi.spyOn(process.stdout, 'write').mockImplementation(((chunk: unknown) => {
      writes.push(String(chunk));
      return true;
    }) as never);

    await orchestrateCSV({
      inputPath: input,
      horizon: 2,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => good },
      logger: collectorLogger(),
    });
    expect(writes.join('')).toContain('"plan"');

    writes.length = 0;
    await orchestrateCSV({
      inputPath: input,
      horizon: 2,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => good },
      outputFormat: 'csv',
      logger: collectorLogger(),
    });
    expect(writes.join('')).toContain('point_forecast');
  });

  it('supports disabling the backtest and custom frequency/group/columns', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]!),
    );
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 2,
      dateCol: 'date',
      valueCols: ['b'],
      frequency: 'H',
      group: 'custom-group',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => good },
      backtest: null,
      outputPath: path.join(tmpDir, 'no-backtest.json'),
      logger: collectorLogger(),
    });

    expect(result.series.map((s) => s.id)).toEqual(['b']);
    expect(result.series[0]!.frequency).toBe('H');
    expect(result.series[0]!.group).toBe('custom-group');
    expect(result.outcome.backtest).toBeUndefined();
    expect(result.outcome.plan.source).toBe('heuristic');
  });

  it('supports the learned router advisor in select and blend modes', async () => {
    const input = linearCsv();
    const routerFile = path.join(tmpDir, 'router.json');
    writeLearnedRouter(routerFile, ['model-a', 'model-b']);
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]! + 1),
    );
    const bad = createFakeModel('model-b', (_history, horizon) => flatForecast(horizon, -1000));
    const factories = {
      timesfm: async () => good,
      chronos2: async () => bad,
    };
    const select = await orchestrateCSV({
      inputPath: input,
      horizon: 4,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: factories,
      advisor: 'learned',
      routerModelPath: routerFile,
      learnedMode: 'select',
      outputPath: path.join(tmpDir, 'learned-select.json'),
      logger: collectorLogger(),
    });
    expect(select.outcome.plan.source).toBe('learned');
    expect(select.outcome.plan.decisions.length).toBe(2);
    expect(select.outcome.plan.decisions.every((decision) => decision.mode === 'select')).toBe(
      true,
    );

    const blend = await orchestrateCSV({
      inputPath: input,
      horizon: 4,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: {
        timesfm: async () =>
          createFakeModel('model-a', (history, horizon) =>
            flatForecast(horizon, history[history.length - 1]! + 1),
          ),
        chronos2: async () =>
          createFakeModel('model-b', (_h, horizon) => flatForecast(horizon, -1000)),
      },
      advisor: 'learned',
      routerModelPath: routerFile,
      learnedMode: 'blend',
      learnedTemperature: 0.2,
      learnedTopK: 2,
      outputPath: path.join(tmpDir, 'learned-blend.json'),
      logger: collectorLogger(),
    });
    expect(blend.outcome.plan.source).toBe('learned');
    expect(blend.outcome.plan.decisions.every((decision) => decision.mode === 'ensemble')).toBe(
      true,
    );
  });

  it('supports the LLM advisor through an injected client', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]! + 1),
    );
    const bad = createFakeModel('model-b', (_history, horizon) => flatForecast(horizon, -1000));
    const plan: AdvisorPlan = {
      source: 'llm',
      metric: 'wql',
      model: 'test-llm',
      defaultModel: 'model-a',
      decisions: [
        {
          groupId: 'csv',
          mode: 'select',
          model: 'model-a',
          confidence: 0.9,
          rationale: 'model-a wins validation',
        },
      ],
      rationale: 'selected model-a',
    };
    const complete = vi.fn(async () => JSON.stringify(plan));
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 4,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: { timesfm: async () => good, chronos2: async () => bad },
      advisor: 'llm',
      llmClient: { model: 'test-llm', complete },
      outputPath: path.join(tmpDir, 'llm.json'),
      logger: collectorLogger(),
    });
    expect(complete).toHaveBeenCalledTimes(1);
    expect(result.outcome.plan.source).toBe('llm');
    expect(result.outcome.plan.model).toBe('test-llm');
  });

  it('builds an OpenAI-compatible LLM client from options and falls back on failure', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]! + 1),
    );
    const fetchCalls: Array<{ url: string; init: unknown }> = [];
    const fetchFn = vi.fn(async (url: string, init?: unknown) => {
      fetchCalls.push({ url, init });
      return {
        ok: false,
        status: 503,
        text: async () => 'unavailable',
      };
    });
    const logger = collectorLogger();
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 4,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => good },
      advisor: 'llm',
      llmBaseUrl: 'http://localhost:9999/v1/',
      llmModel: 'local-model',
      llmApiKey: 'secret-token',
      llmTimeoutMs: 500,
      llmMaxTokens: 64,
      llmFetchFn: fetchFn as never,
      outputPath: path.join(tmpDir, 'llm-fallback.json'),
      logger,
    });
    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(fetchCalls[0]!.url).toBe('http://localhost:9999/v1/chat/completions');
    const body = JSON.parse((fetchCalls[0]!.init as { body: string }).body) as Record<
      string,
      unknown
    >;
    expect(body.model).toBe('local-model');
    expect(body.max_tokens).toBe(64);
    expect(result.outcome.plan.source).toBe('heuristic');
    expect(result.outcome.plan.rationale).toContain('LLM unavailable');
    expect(JSON.stringify(result.outcome.plan)).not.toContain('secret-token');
  });

  it('supports the deterministic agentic advisor end-to-end', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]! + 1),
    );
    const bad = createFakeModel('model-b', (_history, horizon) => flatForecast(horizon, -1000));
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 4,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: { timesfm: async () => good, chronos2: async () => bad },
      advisor: 'agentic',
      outputPath: path.join(tmpDir, 'agentic.json'),
      logger: collectorLogger(),
    });
    expect(result.outcome.plan.source).toBe('agentic');
    expect(result.outcome.plan.model).toBe('agentic-v1');
    expect(result.outcome.plan.trace!.map((entry) => entry.tool)).toContain('model_overview');
    expect(result.outcome.plan.trace!.map((entry) => entry.tool)).toContain('submit_plan');
    expect(result.outcome.plan.rationale).toContain('agentic deterministic');

    const withoutBacktest = await orchestrateCSV({
      inputPath: input,
      horizon: 4,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: { timesfm: async () => good, chronos2: async () => bad },
      advisor: 'agentic',
      agenticGate: 0,
      agenticBootstrapSamples: 25,
      backtest: null,
      outputPath: path.join(tmpDir, 'agentic-no-backtest.json'),
      logger: collectorLogger(),
    });
    expect(withoutBacktest.outcome.plan.source).toBe('agentic');
    expect(withoutBacktest.outcome.plan.rationale).toContain('no validation evaluator');
  });

  it('supports the agentic LLM policy through an injected client', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]! + 1),
    );
    const bad = createFakeModel('model-b', (_history, horizon) => flatForecast(horizon, -1000));
    const replies = [
      '{"tool":"model_overview","arguments":{}}',
      '{"tool":"evaluate_candidate","arguments":{"policy":"select"}}',
      '{"tool":"submit_plan","arguments":{"candidateId":"select"}}',
    ];
    let call = 0;
    const complete = vi.fn(async () => replies[call++]!);
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 4,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: { timesfm: async () => good, chronos2: async () => bad },
      advisor: 'agentic-llm',
      agenticMaxSteps: 5,
      llmClient: { model: 'test-llm', complete },
      outputPath: path.join(tmpDir, 'agentic-llm.json'),
      logger: collectorLogger(),
    });
    expect(complete).toHaveBeenCalledTimes(3);
    expect(result.outcome.plan.source).toBe('agentic');
    expect(result.outcome.plan.model).toBe('test-llm');
  });

  it('honours an injected advisor instance over the advisor option', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]!),
    );
    const seen: AdvisorInput[] = [];
    const advisor: ForecastAdvisor = {
      metric: 'mase',
      async recommend(advisorInput) {
        seen.push(advisorInput);
        return {
          source: 'custom',
          metric: 'mase',
          defaultModel: 'model-a',
          decisions: [],
          rationale: 'custom advisor',
        };
      },
    };
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 2,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => good },
      metric: 'mase',
      advisor: 'llm',
      advisorInstance: advisor,
      outputPath: path.join(tmpDir, 'custom.json'),
      logger: collectorLogger(),
    });
    expect(seen).toHaveLength(1);
    expect(seen[0]!.metric).toBe('mase');
    expect(result.outcome.plan.source).toBe('custom');
  });

  it('isolates per-series model failures and still writes a forecast', async () => {
    const input = writeCsv('partial.csv', [
      'date,a',
      ...Array.from(
        { length: 30 },
        (_, i) => `2024-03-${String((i % 28) + 1).padStart(2, '0')},${i + 1}`,
      ),
    ]);
    const failing = createFakeModel('model-a', () => {
      throw new Error('backend exploded');
    });
    const good = createFakeModel('model-b', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]!),
    );
    const output = path.join(tmpDir, 'partial.json');
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 2,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: { timesfm: async () => failing, chronos2: async () => good },
      outputPath: output,
      logger: collectorLogger(),
    });
    expect(result.outcome.run.errors.length).toBeGreaterThan(0);
    expect(result.outcome.run.errors[0]!.message).toContain('backend exploded');
    const parsed = JSON.parse(fs.readFileSync(output, 'utf-8')) as {
      series: Record<string, { model: string | null }>;
    };
    expect(parsed.series.a!.model).toBe('model-b');
  });

  it('omits forecast fields when every model fails for a series', async () => {
    const input = writeCsv('allfail.csv', [
      'date,a',
      ...Array.from(
        { length: 30 },
        (_, i) => `2024-04-${String((i % 28) + 1).padStart(2, '0')},${i + 1}`,
      ),
    ]);
    const failing = createFakeModel('model-a', () => {
      throw new Error('down');
    });
    const output = path.join(tmpDir, 'allfail.json');
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 2,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => failing },
      backtest: null,
      outputPath: output,
      logger: collectorLogger(),
    });
    expect(result.outcome.run.errors).toHaveLength(1);
    const parsed = JSON.parse(fs.readFileSync(output, 'utf-8')) as {
      series: Record<string, Record<string, unknown>>;
    };
    expect(parsed.series.a!.point_forecast).toBeUndefined();
    expect(parsed.series.a!.model).toBeNull();
  });

  it('writes CSV rows only for series with a forecast', async () => {
    const input = writeCsv('csvpartial.csv', [
      'date,a',
      ...Array.from(
        { length: 30 },
        (_, i) => `2024-05-${String((i % 28) + 1).padStart(2, '0')},${i + 1}`,
      ),
    ]);
    const failing = createFakeModel('model-a', () => {
      throw new Error('down');
    });
    const output = path.join(tmpDir, 'csvpartial.csv.out');
    await orchestrateCSV({
      inputPath: input,
      horizon: 2,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => failing },
      backtest: null,
      outputFormat: 'csv',
      outputPath: output,
      logger: collectorLogger(),
    });
    const lines = fs.readFileSync(output, 'utf-8').trim().split('\n');
    expect(lines).toHaveLength(1);
  });

  it('disposes models when orchestration throws', async () => {
    const input = linearCsv(4);
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]!),
    );
    await expect(
      orchestrateCSV({
        inputPath: input,
        horizon: 4,
        dateCol: 'date',
        models: [makeSpec('timesfm', 'model-a')],
        modelFactories: { timesfm: async () => good },
        logger: collectorLogger(),
      }),
    ).rejects.toThrow(/backtest produced no windows|shorter than the validation horizon/i);
    expect(good.disposed()).toBe(true);
  });

  it('rejects invalid options before loading models', async () => {
    const input = linearCsv();
    const base = {
      inputPath: input,
      horizon: 4,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      logger: collectorLogger(),
    };
    const factory = vi.fn();
    const modelFactories = { timesfm: factory };

    await expect(orchestrateCSV({ ...base, models: [], modelFactories })).rejects.toThrow(
      /At least one model/,
    );
    await expect(
      orchestrateCSV({
        ...base,
        models: [makeSpec('timesfm', 'dup'), makeSpec('chronos2', 'dup')],
        modelFactories,
      }),
    ).rejects.toThrow(/Duplicate model name/);
    await expect(
      orchestrateCSV({
        ...base,
        models: [makeSpec('bogus' as never)],
        modelFactories,
      }),
    ).rejects.toThrow(/Unsupported model kind/);
    await expect(orchestrateCSV({ ...base, horizon: 0, modelFactories })).rejects.toThrow(
      /horizon must be a positive integer/,
    );
    await expect(orchestrateCSV({ ...base, maxContext: 0, modelFactories })).rejects.toThrow(
      /maxContext must be a positive integer/,
    );
    await expect(orchestrateCSV({ ...base, concurrency: 0, modelFactories })).rejects.toThrow(
      /concurrency must be a positive integer/,
    );
    await expect(
      orchestrateCSV({ ...base, metric: 'bogus' as never, modelFactories }),
    ).rejects.toThrow(/Unsupported metric/);
    await expect(
      orchestrateCSV({ ...base, advisor: 'bogus' as never, modelFactories }),
    ).rejects.toThrow(/Unsupported advisor/);
    await expect(orchestrateCSV({ ...base, advisor: 'learned', modelFactories })).rejects.toThrow(
      /requires --router-model/,
    );
    await expect(
      orchestrateCSV({
        ...base,
        advisor: 'learned',
        routerModelPath: path.join(tmpDir, 'missing.json'),
        modelFactories,
      }),
    ).rejects.toThrow();
    await expect(orchestrateCSV({ ...base, advisor: 'llm', modelFactories })).rejects.toThrow(
      /base URL is required/,
    );
    await expect(
      orchestrateCSV({ ...base, advisor: 'agentic', agenticMaxSteps: 0, modelFactories }),
    ).rejects.toThrow(/agenticMaxSteps must be a positive integer/);
    await expect(
      orchestrateCSV({ ...base, advisor: 'agentic', agenticGate: 2, modelFactories }),
    ).rejects.toThrow(/agenticGate must be a number in \[0, 1\]/);
    await expect(
      orchestrateCSV({ ...base, advisor: 'agentic', agenticBootstrapSamples: 0, modelFactories }),
    ).rejects.toThrow(/agenticBootstrapSamples must be a positive integer/);
    expect(factory).not.toHaveBeenCalled();
  });

  it('rejects invalid output formats and missing/empty CSV inputs', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]!),
    );
    const consoleErrors: string[] = [];
    vi.spyOn(console, 'error').mockImplementation((message: unknown) => {
      consoleErrors.push(String(message));
    });
    await expect(
      orchestrateCSV({
        inputPath: input,
        horizon: 2,
        dateCol: 'date',
        models: [makeSpec('timesfm', 'model-a')],
        modelFactories: { timesfm: async () => good },
        outputFormat: 'xml' as never,
      }),
    ).rejects.toThrow(/Unsupported output format/);
    expect(consoleErrors.some((message) => message.includes('Unsupported output format'))).toBe(
      true,
    );
    expect(good.disposed()).toBe(true);

    const missing = path.join(tmpDir, 'missing.csv');
    await expect(
      orchestrateCSV({
        inputPath: missing,
        horizon: 2,
        dateCol: 'date',
        models: [makeSpec('timesfm', 'model-a')],
        modelFactories: { timesfm: async () => good },
        logger: collectorLogger(),
      }),
    ).rejects.toThrow();

    const noNumbers = writeCsv('nonumeric.csv', [
      'date,label',
      '2024-01-01,hello',
      '2024-01-02,world',
    ]);
    await expect(
      orchestrateCSV({
        inputPath: noNumbers,
        horizon: 2,
        dateCol: 'date',
        valueCols: ['label'],
        models: [makeSpec('timesfm', 'model-a')],
        modelFactories: { timesfm: async () => good },
        logger: collectorLogger(),
      }),
    ).rejects.toThrow(/No non-empty series/);

    const emptyFile = writeCsv('empty.csv', []);
    await expect(
      orchestrateCSV({
        inputPath: emptyFile,
        horizon: 2,
        dateCol: 'date',
        models: [makeSpec('timesfm', 'model-a')],
        modelFactories: { timesfm: async () => good },
        logger: collectorLogger(),
      }),
    ).rejects.toThrow();
  });

  it('disposes already loaded models when a later factory fails', async () => {
    const input = linearCsv();
    const first = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]!),
    );
    await expect(
      orchestrateCSV({
        inputPath: input,
        horizon: 2,
        dateCol: 'date',
        models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
        modelFactories: {
          timesfm: async () => first,
          chronos2: async () => {
            throw new Error('load failed');
          },
        },
        logger: collectorLogger(),
      }),
    ).rejects.toThrow(/load failed/);
    expect(first.disposed()).toBe(true);
  });

  it('keeps dispose failures from masking a successful run', async () => {
    const input = linearCsv();
    const good: LoadedOrchestrationModel = {
      model: {
        name: 'model-a',
        async forecast(series) {
          return flatForecast(series.horizon, series.history[series.history.length - 1]!);
        },
      },
      async dispose() {
        throw new Error('dispose failed');
      },
    };
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 2,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => good },
      outputPath: path.join(tmpDir, 'dispose-fail.json'),
      logger: collectorLogger(),
    });
    expect(result.outcome.plan.defaultModel).toBe('model-a');
  });
});

// ---------------------------------------------------------------------------
// Coverage for default logger, option branches and ensemble CSV output
// ---------------------------------------------------------------------------

describe('orchestrateCSV option branches', () => {
  it('uses the default console logger when no logger is provided', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]!),
    );
    const errors: string[] = [];
    vi.spyOn(console, 'error').mockImplementation((message: unknown) => {
      errors.push(String(message));
    });
    await orchestrateCSV({
      inputPath: input,
      horizon: 2,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => good },
      outputPath: path.join(tmpDir, 'default-logger.json'),
    });
    expect(errors.some((message) => message.includes('Loading timesfm model'))).toBe(true);
    expect(errors.some((message) => message.includes('Wrote JSON to'))).toBe(true);
  });

  it('rejects a CSV with only a date column', async () => {
    const input = writeCsv('date-only.csv', ['date', '2024-01-01', '2024-01-02']);
    await expect(
      orchestrateCSV({
        inputPath: input,
        horizon: 2,
        dateCol: 'date',
        models: [makeSpec('timesfm', 'model-a')],
        logger: collectorLogger(),
      }),
    ).rejects.toThrow(/No numeric series found/);
  });

  it('forwards heuristic options, concurrency and trend differencing', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]!),
    );
    const bad = createFakeModel('model-b', (_history, horizon) => flatForecast(horizon, -1000));
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 4,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: { timesfm: async () => good, chronos2: async () => bad },
      heuristic: { policy: 'blend', temperature: 0.2, topK: 2 },
      concurrency: 2,
      trendDifferencing: true,
      advisor: 'learned',
      routerModelPath: (() => {
        const file = path.join(tmpDir, 'router2.json');
        writeLearnedRouter(file, ['model-a', 'model-b']);
        return file;
      })(),
      outputPath: path.join(tmpDir, 'branches.json'),
      logger: collectorLogger(),
    });
    expect(result.outcome.plan.source).toBe('learned');
    expect(result.outcome.plan.decisions[0]!.mode).toBe('select');
  });

  it('serializes ensemble weights in JSON and CSV output', async () => {
    const input = linearCsv();
    const routerFile = path.join(tmpDir, 'router3.json');
    writeLearnedRouter(routerFile, ['model-a', 'model-b']);
    const outputJson = path.join(tmpDir, 'blend.json');
    await orchestrateCSV({
      inputPath: input,
      horizon: 3,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: {
        timesfm: async () =>
          createFakeModel('model-a', (history, horizon) =>
            flatForecast(horizon, history[history.length - 1]! + 1),
          ),
        chronos2: async () =>
          createFakeModel('model-b', (_h, horizon) => flatForecast(horizon, -1000)),
      },
      advisor: 'learned',
      routerModelPath: routerFile,
      learnedMode: 'blend',
      outputPath: outputJson,
      logger: collectorLogger(),
    });
    const parsed = JSON.parse(fs.readFileSync(outputJson, 'utf-8')) as {
      series: Record<string, { model: string | null; weights: Record<string, number> | null }>;
    };
    expect(parsed.series.a!.model).toBeNull();
    expect(Object.keys(parsed.series.a!.weights ?? {}).length).toBeGreaterThan(0);

    const outputCsv = path.join(tmpDir, 'blend.csv');
    await orchestrateCSV({
      inputPath: input,
      horizon: 3,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a'), makeSpec('chronos2', 'model-b')],
      modelFactories: {
        timesfm: async () =>
          createFakeModel('model-a', (history, horizon) =>
            flatForecast(horizon, history[history.length - 1]! + 1),
          ),
        chronos2: async () =>
          createFakeModel('model-b', (_h, horizon) => flatForecast(horizon, -1000)),
      },
      advisor: 'learned',
      routerModelPath: routerFile,
      learnedMode: 'blend',
      outputFormat: 'csv',
      outputPath: outputCsv,
      logger: collectorLogger(),
    });
    const csv = fs.readFileSync(outputCsv, 'utf-8');
    expect(csv).toContain('"model-a"');
  });

  it('forwards LLM retry options and recovers from a transient failure', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]! + 1),
    );
    let calls = 0;
    const fetchFn = vi.fn(async () => {
      calls += 1;
      if (calls === 1) {
        return { ok: false, status: 503, text: async () => 'busy' };
      }
      return {
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    source: 'llm',
                    metric: 'wql',
                    model: 'retry-llm',
                    defaultModel: 'model-a',
                    decisions: [],
                    rationale: 'recovered',
                  }),
                },
              },
            ],
          }),
      };
    });
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 2,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => good },
      advisor: 'llm',
      llmBaseUrl: 'http://localhost:1234/v1',
      llmModel: 'retry-llm',
      llmRetries: 1,
      llmRetryDelayMs: 1,
      llmFetchFn: fetchFn as never,
      outputPath: path.join(tmpDir, 'llm-retry.json'),
      logger: collectorLogger(),
    });
    expect(calls).toBe(2);
    expect(result.outcome.plan.source).toBe('llm');
    expect(result.outcome.plan.model).toBe('retry-llm');
  });

  it('builds an LLM client with only base URL, model and fetch override', async () => {
    const input = linearCsv();
    const good = createFakeModel('model-a', (history, horizon) =>
      flatForecast(horizon, history[history.length - 1]! + 1),
    );
    const fetchFn = vi.fn(async () => ({
      ok: true,
      status: 200,
      text: async () =>
        JSON.stringify({
          choices: [
            {
              message: {
                content: JSON.stringify({
                  source: 'llm',
                  metric: 'wql',
                  model: 'minimal-llm',
                  defaultModel: 'model-a',
                  decisions: [],
                  rationale: 'ok',
                }),
              },
            },
          ],
        }),
    }));
    const result = await orchestrateCSV({
      inputPath: input,
      horizon: 2,
      dateCol: 'date',
      models: [makeSpec('timesfm', 'model-a')],
      modelFactories: { timesfm: async () => good },
      advisor: 'llm',
      llmBaseUrl: 'http://localhost:1234/v1',
      llmModel: 'minimal-llm',
      llmFetchFn: fetchFn as never,
      outputPath: path.join(tmpDir, 'llm-minimal.json'),
      logger: collectorLogger(),
    });
    expect(result.outcome.plan.source).toBe('llm');
    expect(result.outcome.plan.model).toBe('minimal-llm');
  });
});
