#!/usr/bin/env node
/* eslint-disable no-console */
/**
 * TimesFM CLI — command-line time-series forecasting.
 *
 * Usage:
 *   # First time: download model
 *   timesfm setup
 *
 *   # Choose a download source (config or CLI)
 *   TIMESFM_DOWNLOAD_SOURCE=github timesfm setup
 *   timesfm setup --source custom --url https://mirror.internal/timesfm-onnx-2.5.zip
 *
 *   # Optional native Chronos-2 backend model (~478 MB)
 *   timesfm chronos2 setup
 *   timesfm chronos2 setup --source huggingface
 *   timesfm chronos2 setup --source custom --url ./local/chronos-2.onnx
 *
 *   # With proxy (corporate network)
 *   timesfm setup --proxy-url http://proxy.company.com:8080
 *   timesfm setup --proxy-url http://proxy.company.com:8080 --proxy-username user
 *   timesfm setup --proxy-url http://proxy:8080 --proxy-username user --proxy-password pass
 *   # Password via environment variable (recommended for security)
 *   TIMESFM_PROXY_PASSWORD=pass timesfm setup --proxy-url http://proxy:8080 --proxy-username user
 *   # Or via file (Docker/K8s secrets):
 *   TIMESFM_PROXY_PASSWORD_FILE=/run/secrets/proxy-password timesfm setup --proxy-url http://proxy:8080 --proxy-username user
 *
 *   # Forecast
 *   timesfm forecast --horizon 24 input.csv
 *   timesfm forecast --model ./custom.onnx --horizon 52 input.csv
 *
 * @module timesfm-cli
 */

import { Command } from 'commander';
import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';
import { csvForecast, type CSVForecastOptions } from './csv-forecast.js';
import { orchestrateCSV } from './orchestrate.js';
import type { ProxyConfig, DownloadOptions, TimesFMDownloadSource } from '@agentix-e/timesfm-core';
import type {
  Chronos2DownloadSource,
  Chronos3DownloadSource,
  Chronos3ModelSize,
} from '@agentix-e/timesfm-node';

const require = createRequire(import.meta.url);
const { version } = require('../package.json') as { version: string };

const program = new Command();

program
  .name('timesfm')
  .description('Zero-shot time series forecasting with TimesFM (Node.js)')
  .version(version);

// ─── info — model metadata ─────────────────────────────────────────────────

program
  .command('info')
  .description('Show model metadata and system information')
  .option('-m, --model <path>', 'Path to TimesFM ONNX model')
  .action(async (options: Record<string, unknown>) => {
    try {
      const core = await import('@agentix-e/timesfm-core');
      const modelPath =
        (options.model as string) || process.env.TIMESFM_MODEL_PATH || core.defaultModelPath();

      console.log(`TimesFM CLI  —  @agentix-e/timesfm-cli  v${version}`);
      console.log(`Model path:  ${modelPath}`);
      if (existsSync(modelPath)) {
        const { resolveModelConfig } = core;
        const { config, descriptor } = await resolveModelConfig(modelPath);
        console.log(
          `Architecture: TimesFM v${descriptor?.model.version ?? '?'}-${descriptor?.model.variant ?? '?'}`,
        );
        console.log(`HF revision: ${descriptor?.model.hf_revision ?? 'unknown'}`);
        console.log(
          `Parameters:  ${config.numLayers} layers × ${config.numHeads} heads × ${config.modelDims} dims`,
        );
        console.log(`Context limit: ${config.contextLimit}`);
        console.log(
          `Input patch:  ${config.inputPatchLen}  |  Output patch: ${config.outputPatchLen}`,
        );
        console.log(`Quantiles:    ${config.quantiles.join(', ')}`);
        if (descriptor?.onnx.size_bytes) {
          console.log(`ONNX size:    ${(descriptor.onnx.size_bytes / 1024 ** 2).toFixed(0)} MB`);
        }
        const prec = descriptor?.onnx.precision ?? 'fp32';
        console.log(`Precision:    ${prec}`);
        // System info
        const os = await import('node:os');
        console.log(`\nSystem:`);
        console.log(`  Platform: ${os.platform()} / ${os.arch()}`);
        console.log(`  Node.js:  ${process.version}`);
        console.log(`  CPU:      ${os.cpus()[0]?.model ?? 'unknown'} × ${os.cpus().length}`);
        console.log(`  RAM:      ${(os.totalmem() / 1024 ** 3).toFixed(1)} GB total`);
        console.log(`  Free RAM: ${(os.freemem() / 1024 ** 3).toFixed(1)} GB`);
        const bs = core.suggestBatchSize();
        console.log(`  Suggested batch size: ${bs}`);
      } else {
        console.log('Model not found. Run "timesfm setup" to download.');
      }
    } catch (err) {
      console.error('Error:', err instanceof Error ? err.message : String(err));
      process.exit(1);
    }
  });

// ─── setup — download model ────────────────────────────────────────────────
// Tracks the most recent download path for cross-command convenience.
// CLI invocations are single-process, so this is safe.
let _lastSetupPath: string | null = null;

program
  .command('setup')
  .description('Download the TimesFM 2.5 200M ONNX model (~885 MB)')
  .option('-f, --force', 'Force re-download even if already cached')
  .option(
    '-o, --output <path>',
    'Custom output path (default: ~/.cache/timesfm-ts/timesfm-2.5.onnx)',
  )
  .option('--proxy-url <url>', 'Proxy URL for downloading through corporate firewall')
  .option('--proxy-username <user>', 'Proxy authentication username')
  .option('--proxy-password <pass>', 'Proxy authentication password (prefer env variable)')
  .option('--precision <fp32|int8>', 'Model precision variant (default: fp32)')
  .option(
    '--source <github|custom>',
    'Download source (env: TIMESFM_DOWNLOAD_SOURCE; default: github)',
  )
  .option('--url <url>', 'Custom source URL (required for --source custom, or mirror override)')
  .action(async (options: Record<string, unknown>) => {
    try {
      const core = await import('@agentix-e/timesfm-core');

      // Build proxy config from CLI args + environment variables
      // Priority: CLI args → TIMESFM_PROXY_* env vars → standard *_proxy env vars
      const proxyUrl = (options.proxyUrl as string) || process.env.TIMESFM_PROXY_URL || undefined;
      const proxyUsername =
        (options.proxyUsername as string) || process.env.TIMESFM_PROXY_USERNAME || undefined;
      // Password: CLI arg takes precedence, then env var
      const proxyPassword =
        (options.proxyPassword as string) || process.env.TIMESFM_PROXY_PASSWORD || undefined;

      const proxyConfig = proxyUrl
        ? { url: proxyUrl, username: proxyUsername, password: proxyPassword }
        : undefined;

      const prec = (options.precision as string) || process.env.TIMESFM_PRECISION || 'fp32';
      if (prec !== 'fp32' && prec !== 'int8') {
        console.error(`Error: Unknown precision "${prec}". Supported: fp32, int8`);
        process.exit(1);
      }

      const dest = await core.downloadModel({
        force: options.force === true,
        dest: options.output as string | undefined,
        url: options.url as string | undefined,
        source: options.source as TimesFMDownloadSource | undefined,
        proxy: proxyConfig,
        precision: prec,
      });
      _lastSetupPath = dest;
      console.log(`\nModel ready: ${dest}`);
      if (prec !== 'fp32') {
        console.log(`Precision:   ${prec}`);
      }
      console.log(`   Run: timesfm forecast --horizon 24 your-data.csv`);
    } catch (err) {
      console.error('Error:', err instanceof Error ? err.message : String(err));
      process.exit(1);
    }
  });

// ─── chronos2 — optional native multivariate backend ───────────────────────

const chronos2 = program
  .command('chronos2')
  .description('Chronos-2 native multivariate backend utilities');

chronos2
  .command('setup')
  .description('Download the Chronos-2 ONNX model (~478 MB)')
  .option('-f, --force', 'Force re-download even if already cached')
  .option('-o, --output <path>', 'Custom output path (default: ~/.cache/timesfm-ts/chronos-2.onnx)')
  .option(
    '--source <auto|github|huggingface|custom>',
    'Download source (env: TIMESFM_CHRONOS2_DOWNLOAD_SOURCE; default: auto)',
  )
  .option('--url <url>', 'Custom source URL (zip or raw ONNX; required for --source custom)')
  .option('--proxy-url <url>', 'Proxy URL for downloading through corporate firewall')
  .option('--proxy-username <user>', 'Proxy authentication username')
  .option('--proxy-password <pass>', 'Proxy authentication password (prefer env variable)')
  .action(async (options: Record<string, unknown>) => {
    try {
      const node = await import('@agentix-e/timesfm-node');

      const proxyUrl = (options.proxyUrl as string) || process.env.TIMESFM_PROXY_URL || undefined;
      const proxyUsername =
        (options.proxyUsername as string) || process.env.TIMESFM_PROXY_USERNAME || undefined;
      const proxyPassword =
        (options.proxyPassword as string) || process.env.TIMESFM_PROXY_PASSWORD || undefined;
      const proxyConfig = proxyUrl
        ? { url: proxyUrl, username: proxyUsername, password: proxyPassword }
        : undefined;

      const dest = await node.downloadChronos2Model({
        outputPath: options.output as string | undefined,
        force: options.force === true,
        source: options.source as Chronos2DownloadSource | undefined,
        url: options.url as string | undefined,
        proxy: proxyConfig,
        onProgress: (() => {
          let lastBucket = -1;
          return (received: number, total: number | null) => {
            if (total === null || total <= 0) return;
            const percent = Math.min(100, Math.floor((received / total) * 100));
            const bucket = Math.floor(percent / 10);
            if (bucket !== lastBucket) {
              lastBucket = bucket;
              console.log(`  ${percent}% (${received}/${total} bytes)`);
            }
          };
        })(),
      });
      console.log(`\nChronos-2 model ready: ${dest}`);
    } catch (err) {
      console.error('Error:', err instanceof Error ? err.message : String(err));
      process.exit(1);
    }
  });

// ─── chronos3 — optional univariate cross-learning backend ─────────────────

const chronos3 = program
  .command('chronos3')
  .description('Chronos-3 univariate ONNX backend utilities (Apache-2.0 export)');

chronos3
  .command('setup')
  .description('Download a Chronos-3 ONNX model from GitHub Releases (tiny|mini|small|base|large)')
  .option('-f, --force', 'Force re-download even if already cached')
  .option(
    '-o, --output <path>',
    'Custom output path (default: ~/.cache/timesfm-ts/chronos-3-<size>.onnx)',
  )
  .option(
    '--size <tiny|mini|small|base|large>',
    'Model size (default: small; large is int8 quantized)',
    'small',
  )
  .option(
    '--source <auto|github|custom>',
    'Download source (env: TIMESFM_CHRONOS3_DOWNLOAD_SOURCE; default: auto)',
  )
  .option('--url <url>', 'Custom source URL (zip or raw ONNX; required for --source custom)')
  .option('--proxy-url <url>', 'Proxy URL for downloading through corporate firewall')
  .option('--proxy-username <user>', 'Proxy authentication username')
  .option('--proxy-password <pass>', 'Proxy authentication password (prefer env variable)')
  .action(async (options: Record<string, unknown>) => {
    try {
      const node = await import('@agentix-e/timesfm-node');
      const proxyUrl = (options.proxyUrl as string) || process.env.TIMESFM_PROXY_URL || undefined;
      const proxyUsername =
        (options.proxyUsername as string) || process.env.TIMESFM_PROXY_USERNAME || undefined;
      const proxyPassword =
        (options.proxyPassword as string) || process.env.TIMESFM_PROXY_PASSWORD || undefined;
      const proxyConfig = proxyUrl
        ? { url: proxyUrl, username: proxyUsername, password: proxyPassword }
        : undefined;
      const size = ((options.size as string) || 'small') as Chronos3ModelSize;
      const dest = await node.downloadChronos3Model({
        outputPath: options.output as string | undefined,
        force: options.force === true,
        source: options.source as Chronos3DownloadSource | undefined,
        size,
        url: options.url as string | undefined,
        proxy: proxyConfig,
        onProgress: (() => {
          let lastBucket = -1;
          return (received: number, total: number | null) => {
            if (total === null || total <= 0) return;
            const percent = Math.min(100, Math.floor((received / total) * 100));
            const bucket = Math.floor(percent / 10);
            if (bucket !== lastBucket) {
              lastBucket = bucket;
              console.log(`  ${percent}% (${received}/${total} bytes)`);
            }
          };
        })(),
      });
      console.log(`\nChronos-3 ${size} model ready: ${dest}`);
    } catch (err) {
      console.error('Error:', err instanceof Error ? err.message : String(err));
      process.exit(1);
    }
  });

// ─── forecast ──────────────────────────────────────────────────────────────

/**
 * Resolve the model path with this priority:
 *   1. Explicit `--model` flag
 *   2. `TIMESFM_MODEL_PATH` environment variable
 *   3. Path from `timesfm setup -o <path>` in the same process (programmatic use only)
 *   4. Default cache path (~/.cache/timesfm-ts/timesfm-2.5.onnx)
 *   5. Auto-download to default cache path
 *
 * @param explicitPath  Path from `--model` flag.
 * @param proxyConfig   Optional proxy config forwarded to auto-download (step 5).
 *                      When omitted, environment variables are used as fallback.
 */
async function resolveModelPath(
  explicitPath: string | undefined,
  proxyConfig?: ProxyConfig,
): Promise<string> {
  // 1. Explicit --model flag
  if (explicitPath) return explicitPath;

  const core = await import('@agentix-e/timesfm-core');

  // 2. Environment variable
  const envPath = process.env.TIMESFM_MODEL_PATH;
  if (envPath && existsSync(envPath)) return envPath;

  // 3. Last setup path (in-process memory)
  if (_lastSetupPath && existsSync(_lastSetupPath)) return _lastSetupPath;

  // 4. Default cache
  const cached = core.getCachedModelPath();
  if (cached) return cached;

  // 5. Auto-download — proxy is resolved from CLI args first, then env vars
  console.error('No model found. Downloading TimesFM 2.5 200M…');
  const downloadOpts: DownloadOptions = {};
  if (proxyConfig) {
    downloadOpts.proxy = proxyConfig;
  }
  return core.downloadModel(downloadOpts);
}

program
  .command('forecast')
  .description('Forecast time series from a CSV file')
  .argument('<input>', 'Path to input CSV file')
  .requiredOption('-H, --horizon <number>', 'Forecast horizon (number of steps)', (v: string) =>
    parseInt(v, 10),
  )
  .option('-m, --model <path>', 'Path to TimesFM ONNX model (auto-download if omitted)')
  .option('-d, --date-col <name>', 'Date column name', 'date')
  .option('-v, --value-cols <names>', 'Comma-separated value column names (default: all numeric)')
  .option('-o, --output <path>', 'Output file path (default: stdout)')
  .option('--output-format <format>', 'Output format: csv or json', 'csv')
  .option('--context <number>', 'Max context length', (v: string) => parseInt(v, 10), 512)
  .option('--no-normalize', 'Disable input normalization')
  .option('--no-flip-invariance', 'Disable flip invariance')
  .option('--no-positive', 'Disable positive-value inference')
  .option('--no-fix-quantile-crossing', 'Disable quantile crossing fix')
  .option('--no-continuous-quantile-head', 'Disable continuous quantile head')
  .option('--proxy-url <url>', 'Proxy URL for auto-downloading model through corporate firewall')
  .option('--proxy-username <user>', 'Proxy authentication username')
  .option('--proxy-password <pass>', 'Proxy authentication password (prefer env variable)')
  .option('--backend <backend>', 'Forecast backend: timesfm (default) or chronos3', 'timesfm')
  .option('--trend-differencing', 'Enable Chronos-3 trend differencing (default: off)', false)
  .action(async (input: string, options: Record<string, unknown>) => {
    try {
      // Build proxy config from CLI args (only used for auto-download fallback)
      const proxyUrl = (options.proxyUrl as string) || process.env.TIMESFM_PROXY_URL || undefined;
      const proxyUsername =
        (options.proxyUsername as string) || process.env.TIMESFM_PROXY_USERNAME || undefined;
      const proxyPassword =
        (options.proxyPassword as string) || process.env.TIMESFM_PROXY_PASSWORD || undefined;

      const proxyConfig = proxyUrl
        ? { url: proxyUrl, username: proxyUsername, password: proxyPassword }
        : undefined;

      const resolvedPath = await resolveModelPath(options.model as string | undefined, proxyConfig);
      if (!resolvedPath) {
        throw new Error('Failed to resolve model path.');
      }

      const forecastOptions: CSVForecastOptions = {
        inputPath: input,
        horizon: options.horizon as number,
        modelPath: resolvedPath,
        dateCol: options.dateCol as string,
        valueCols: options.valueCols
          ? (options.valueCols as string).split(',').map((s: string) => s.trim())
          : undefined,
        outputPath: options.output as string | undefined,
        outputFormat: ((options.outputFormat as string) || 'csv') as 'csv' | 'json',
        maxContext: (options.context as number) || 512,
        normalizeInputs: options.normalize !== false,
        forceFlipInvariance: options.flipInvariance !== false,
        inferIsPositive: options.positive !== false,
        fixQuantileCrossing: options.fixQuantileCrossing !== false,
        useContinuousQuantileHead: options.continuousQuantileHead !== false,
        backend: ((options.backend as string) || 'timesfm') as 'timesfm' | 'chronos3',
        trendDifferencing: options.trendDifferencing === true,
      };

      await csvForecast(forecastOptions);
    } catch (err) {
      console.error('Error:', err instanceof Error ? err.message : String(err));
      process.exit(1);
    }
  });

// ─── orchestrate — multi-model forecasting with offline routing ────────────

program
  .command('orchestrate')
  .description('Forecast a CSV with multiple models in parallel and route per group/series')
  .argument('<input>', 'Path to input CSV file')
  .requiredOption('-H, --horizon <number>', 'Forecast horizon (number of steps)', (v: string) =>
    parseInt(v, 10),
  )
  .option(
    '--models <list>',
    'Comma-separated backends: timesfm, chronos2, chronos3',
    'timesfm,chronos2',
  )
  .option('--timesfm-model <path>', 'Path to TimesFM ONNX model (default: cached model)')
  .option('--chronos2-model <path>', 'Path to Chronos-2 ONNX model (default: cached model)')
  .option('--chronos3-model <path>', 'Path to Chronos-3 ONNX model (default: cached model)')
  .option('-d, --date-col <name>', 'Date column name', 'date')
  .option('-v, --value-cols <names>', 'Comma-separated value column names (default: all numeric)')
  .option('--frequency <freq>', 'Sampling frequency for MASE scaling', 'D')
  .option('--group <id>', 'Group id shared by all series', 'csv')
  .option('--metric <name>', 'Advisor metric: wql, mase or mae', 'wql')
  .option(
    '--advisor <kind>',
    'Advisor: heuristic, learned, llm, agentic or agentic-llm',
    'heuristic',
  )
  .option('--heuristic-policy <policy>', 'Heuristic policy: select or blend')
  .option('--heuristic-temperature <n>', 'Heuristic blend softmax temperature', (v: string) =>
    parseFloat(v),
  )
  .option('--heuristic-top-k <n>', 'Heuristic blend top-K', (v: string) => parseInt(v, 10))
  .option(
    '--heuristic-min-confidence <n>',
    'Heuristic confidence gate in [0, 1]; low-margin groups inherit the default model',
    (v: string) => parseFloat(v),
  )
  .option(
    '--router-model <path>',
    'Serialized learned router JSON (required for --advisor learned)',
  )
  .option('--learned-mode <mode>', 'Learned router mode: select or blend', 'select')
  .option('--learned-temperature <n>', 'Learned router softmax temperature', (v: string) =>
    parseFloat(v),
  )
  .option('--learned-top-k <n>', 'Learned router blend top-K', (v: string) => parseInt(v, 10))
  .option('--llm-base-url <url>', 'OpenAI-compatible LLM base URL (default: TIMESFM_LLM_BASE_URL)')
  .option('--llm-model <model>', 'LLM model identifier (default: TIMESFM_LLM_MODEL)')
  .option('--llm-timeout-ms <n>', 'Per-request LLM timeout in ms', (v: string) => parseInt(v, 10))
  .option('--llm-max-tokens <n>', 'Optional LLM completion token cap', (v: string) =>
    parseInt(v, 10),
  )
  .option('--llm-retries <n>', 'Retries for transient LLM failures', (v: string) => parseInt(v, 10))
  .option('--llm-retry-delay-ms <n>', 'Delay between LLM retries in ms', (v: string) =>
    parseInt(v, 10),
  )
  .option(
    '--agentic-max-steps <n>',
    'Maximum tool-loop steps for the agentic advisor',
    (v: string) => parseInt(v, 10),
  )
  .option(
    '--agentic-gate <n>',
    'Confidence gate evaluated by the deterministic agent policy',
    (v: string) => parseFloat(v),
  )
  .option(
    '--agentic-bootstrap-samples <n>',
    'Bootstrap resamples used by the deterministic agent policy',
    (v: string) => parseInt(v, 10),
  )
  .option('--context <number>', 'Shared context cap in steps', (v: string) => parseInt(v, 10))
  .option('--concurrency <number>', 'Concurrent forecast jobs', (v: string) => parseInt(v, 10))
  .option('--backtest-folds <number>', 'Rolling-origin backtest folds', (v: string) =>
    parseInt(v, 10),
  )
  .option('--no-backtest', 'Disable rolling-origin backtesting (requires labeled future data)')
  .option('--trend-differencing', 'Enable Chronos-3 trend differencing', false)
  .option('-o, --output <path>', 'Output file path (default: stdout)')
  .option('--output-format <format>', 'Output format: json or csv', 'json')
  .action(async (input: string, options: Record<string, unknown>) => {
    try {
      const kinds = ((options.models as string) || '')
        .split(',')
        .map((entry: string) => entry.trim())
        .filter((entry: string) => entry.length > 0);
      if (kinds.length === 0) {
        throw new Error('--models must list at least one backend.');
      }
      const paths: Record<string, string | undefined> = {
        timesfm: options.timesfmModel as string | undefined,
        chronos2: options.chronos2Model as string | undefined,
        chronos3: options.chronos3Model as string | undefined,
      };
      const models = kinds.map((kind: string) => ({
        kind: kind as 'timesfm' | 'chronos2' | 'chronos3',
        ...(paths[kind] !== undefined ? { modelPath: paths[kind] } : {}),
      }));
      const heuristicOptions: {
        policy?: 'select' | 'blend';
        temperature?: number;
        topK?: number;
        minConfidence?: number;
      } = {};
      if (options.heuristicPolicy !== undefined) {
        heuristicOptions.policy = options.heuristicPolicy as 'select' | 'blend';
      }
      if (options.heuristicTemperature !== undefined) {
        heuristicOptions.temperature = options.heuristicTemperature as number;
      }
      if (options.heuristicTopK !== undefined) {
        heuristicOptions.topK = options.heuristicTopK as number;
      }
      if (options.heuristicMinConfidence !== undefined) {
        heuristicOptions.minConfidence = options.heuristicMinConfidence as number;
      }
      await orchestrateCSV({
        inputPath: input,
        horizon: options.horizon as number,
        dateCol: options.dateCol as string,
        valueCols: options.valueCols
          ? (options.valueCols as string).split(',').map((s: string) => s.trim())
          : undefined,
        frequency: options.frequency as string,
        group: options.group as string,
        maxContext: (options.context as number) ?? 2048,
        models,
        metric: options.metric as 'wql' | 'mase' | 'mae',
        advisor: options.advisor as 'heuristic' | 'learned' | 'llm' | 'agentic' | 'agentic-llm',
        ...(Object.keys(heuristicOptions).length > 0 ? { heuristic: heuristicOptions } : {}),
        routerModelPath: options.routerModel as string | undefined,
        learnedMode: options.learnedMode as 'select' | 'blend',
        ...(options.learnedTemperature !== undefined
          ? { learnedTemperature: options.learnedTemperature as number }
          : {}),
        ...(options.learnedTopK !== undefined
          ? { learnedTopK: options.learnedTopK as number }
          : {}),
        ...(options.llmBaseUrl !== undefined ? { llmBaseUrl: options.llmBaseUrl as string } : {}),
        ...(options.llmModel !== undefined ? { llmModel: options.llmModel as string } : {}),
        ...(options.llmTimeoutMs !== undefined
          ? { llmTimeoutMs: options.llmTimeoutMs as number }
          : {}),
        ...(options.llmMaxTokens !== undefined
          ? { llmMaxTokens: options.llmMaxTokens as number }
          : {}),
        ...(options.llmRetries !== undefined ? { llmRetries: options.llmRetries as number } : {}),
        ...(options.llmRetryDelayMs !== undefined
          ? { llmRetryDelayMs: options.llmRetryDelayMs as number }
          : {}),
        ...(options.agenticMaxSteps !== undefined
          ? { agenticMaxSteps: options.agenticMaxSteps as number }
          : {}),
        ...(options.agenticGate !== undefined
          ? { agenticGate: options.agenticGate as number }
          : {}),
        ...(options.agenticBootstrapSamples !== undefined
          ? { agenticBootstrapSamples: options.agenticBootstrapSamples as number }
          : {}),
        ...(options.backtest === false
          ? { backtest: null }
          : {
              backtest: {
                folds: (options.backtestFolds as number) ?? 1,
              },
            }),
        ...(options.concurrency !== undefined
          ? { concurrency: options.concurrency as number }
          : {}),
        trendDifferencing: options.trendDifferencing === true,
        outputPath: options.output as string | undefined,
        outputFormat: options.outputFormat as 'json' | 'csv',
      });
    } catch (err) {
      console.error('Error:', err instanceof Error ? err.message : String(err));
      process.exit(1);
    }
  });

program.parse();
