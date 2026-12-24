# @agentix-e/timesfm-cli

> Command-line interface for TimesFM, Chronos-2 and Chronos-3 — download models, forecast time series and run multi-model orchestration from CSV files.

[![npm](https://img.shields.io/npm/v/@agentix-e/timesfm-cli?color=blue)](https://www.npmjs.com/package/@agentix-e/timesfm-cli)
[![API Docs](https://img.shields.io/badge/docs-TypeDoc-blue)](https://agentix-e.github.io/timesfm-ts/api/modules/timesfm-cli.html)
[![Benchmark](https://img.shields.io/badge/benchmark-latest-blue)](https://agentix-e.github.io/timesfm-ts/benchmark/)
[![Coverage](https://img.shields.io/badge/coverage-report-blue)](https://agentix-e.github.io/timesfm-ts/coverage/)

## Overview

`@agentix-e/timesfm-cli` provides the `timesfm` command-line tool for zero-shot time series forecasting with TimesFM 2.5, Chronos-2 and Chronos-3. It handles verified model downloads, CSV I/O, single-model forecasting and multi-model orchestration with heuristic, learned-router, LLM and agentic advisors.

## Installation

```bash
npm install -g @agentix-e/timesfm-cli
# or use npx
npx @agentix-e/timesfm-cli setup
```

## Quick Start

```bash
# Download TimesFM 2.5 (first time only: 858.8 MB zip -> 928.5 MB ONNX, FP32 only)
timesfm setup

# Download Chronos-2 (448.3 MB zip -> 478.5 MB ONNX, GitHub Release -> Hugging Face fallback)
timesfm chronos2 setup

# Download a Chronos-3 checkpoint (tiny|mini|small|base|large; default small; large is int8)
timesfm chronos3 setup --size small

# With proxy (corporate network)
timesfm setup --proxy-url http://proxy.company.com:8080
timesfm setup --proxy-url http://proxy:8080 --proxy-username user --proxy-password pass

# Password via environment variable (recommended for security)
TIMESFM_PROXY_PASSWORD=pass timesfm setup --proxy-url http://proxy:8080 --proxy-username user

# Or via file (Docker/Kubernetes secrets)
TIMESFM_PROXY_PASSWORD_FILE=/run/secrets/proxy-password timesfm setup --proxy-url http://proxy:8080 --proxy-username user

# Forecast from CSV
timesfm forecast --horizon 24 data.csv

# Custom model path and options
timesfm forecast --model ./custom.onnx --horizon 52 --context 512 data.csv

# JSON output
timesfm forecast --horizon 24 --output-format json data.csv > forecast.json

# Forecast with the Chronos-3 ONNX backend (local Apache-2.0 export)
timesfm forecast --backend chronos3 --model ./models/chronos-3-tiny.onnx \
  --trend-differencing --horizon 24 data.csv

# Show model info
timesfm info --model ./models/timesfm-2.5.onnx

# Multi-model orchestration with offline routing (heuristic by default)
timesfm orchestrate --horizon 24 \
  --models timesfm,chronos2,chronos3 \
  --timesfm-model ./models/timesfm-2.5.onnx \
  --chronos2-model ./models/chronos-2.onnx \
  --chronos3-model ./models/chronos-3-small.onnx \
  --metric wql --output forecasts.json data.csv

# Heuristic blend with a confidence gate (low-margin groups inherit the default model)
timesfm orchestrate --horizon 24 --models timesfm,chronos2,chronos3 \
  --heuristic-policy blend --heuristic-temperature 0.2 --heuristic-top-k 3 \
  --heuristic-min-confidence 0.05 data.csv

# Learned router (serialized LearnedRouterModel JSON)
timesfm orchestrate --horizon 24 --models timesfm,chronos2 \
  --advisor learned --router-model router.json --learned-mode blend data.csv

# LLM advisor (OpenAI-compatible endpoint; credentials only from the environment)
TIMESFM_LLM_BASE_URL=https://api.deepseek.com/v1 \
TIMESFM_LLM_MODEL=deepseek-chat \
TIMESFM_LLM_API_KEY=... \
timesfm orchestrate --horizon 24 --models timesfm,chronos2 --advisor llm data.csv

# Deterministic tool-using agentic advisor (CPU, auditable trace)
timesfm orchestrate --horizon 24 --models timesfm,chronos2,chronos3 \
  --advisor agentic --agentic-gate 0.05 --agentic-max-steps 8 \
  --agentic-bootstrap-samples 200 data.csv

# Agentic advisor with an LLM policy on the same tool loop
TIMESFM_LLM_BASE_URL=https://api.deepseek.com/v1 \
TIMESFM_LLM_MODEL=deepseek-chat \
TIMESFM_LLM_API_KEY=... \
timesfm orchestrate --horizon 24 --models timesfm,chronos2,chronos3 \
  --advisor agentic-llm --agentic-max-steps 12 data.csv
```

## Multi-Model Orchestration

`timesfm orchestrate <input.csv>` runs every selected backend over the same
series, cuts a causal rolling-origin backtest from each history to score the
candidates without future labels, derives a routing plan and writes the
recommended forecasts.

| Option                               | Description                                                                                |
| ------------------------------------ | ------------------------------------------------------------------------------------------ |
| `-H, --horizon <n>`                  | Forecast horizon (required)                                                                |
| `--models <list>`                    | Comma-separated backends: `timesfm,chronos2,chronos3` (default)                            |
| `--timesfm-model <path>`             | TimesFM ONNX path (default: cached model)                                                  |
| `--chronos2-model <path>`            | Chronos-2 ONNX path (default: cached model)                                                |
| `--chronos3-model <path>`            | Chronos-3 ONNX path (default: cached small model)                                          |
| `--metric <wql\|mase\|mae>`          | Advisor metric (default `wql`)                                                             |
| `--advisor <kind>`                   | `heuristic`, `learned`, `llm`, `agentic` or `agentic-llm` (default `heuristic`)            |
| `--heuristic-policy <select\|blend>` | Heuristic selection or top-K softmax blend (default `select`)                              |
| `--heuristic-temperature <n>`        | Softmax temperature for heuristic blends                                                   |
| `--heuristic-top-k <n>`              | Models mixed by heuristic blends                                                           |
| `--heuristic-min-confidence <n>`     | Confidence gate in `[0, 1]` (default `0`, disabled); low-margin groups inherit the default |
| `--router-model <path>`              | Serialized `LearnedRouterModel` JSON (required for `learned`)                              |
| `--learned-mode <select\|blend>`     | Per-series selection or top-K softmax blend (default `select`)                             |
| `--learned-temperature <n>`          | Softmax temperature for learned blends                                                     |
| `--learned-top-k <n>`                | Models mixed by learned blends                                                             |
| `--llm-base-url <url>`               | OpenAI-compatible base URL (default `TIMESFM_LLM_BASE_URL`)                                |
| `--llm-model <model>`                | LLM model id (default `TIMESFM_LLM_MODEL`)                                                 |
| `--llm-timeout-ms <n>`               | Per-request timeout (default 30000)                                                        |
| `--llm-max-tokens <n>`               | Optional completion token cap                                                              |
| `--llm-retries <n>`                  | Retries for transient LLM failures (network, timeout, HTTP 408/429/5xx)                    |
| `--llm-retry-delay-ms <n>`           | Delay between LLM retries in milliseconds                                                  |
| `--agentic-max-steps <n>`            | Agentic tool-loop step budget (default 8)                                                  |
| `--agentic-gate <n>`                 | Confidence gate evaluated by the deterministic agent (default 0.05)                        |
| `--agentic-bootstrap-samples <n>`    | Bootstrap resamples for agentic group screening (default 200)                              |
| `-d, --date-col <name>`              | Date column (default `date`)                                                               |
| `-v, --value-cols <names>`           | Comma-separated value columns (default: all numeric)                                       |
| `--frequency <freq>`                 | Sampling frequency for MASE scaling (default `D`)                                          |
| `--group <id>`                       | Group id shared by the series (default `csv`)                                              |
| `--context <n>`                      | Shared context cap in steps (default 2048)                                                 |
| `--concurrency <n>`                  | Concurrent forecast jobs (default 1)                                                       |
| `--backtest-folds <n>`               | Rolling-origin backtest folds (default 1)                                                  |
| `--no-backtest`                      | Disable backtesting (only useful with pre-labelled future values)                          |
| `--trend-differencing`               | Enable Chronos-3 trend differencing                                                        |
| `-o, --output <path>`                | Output file (default stdout)                                                               |
| `--output-format <json\|csv>`        | Output format (default `json`)                                                             |

JSON output contains the `plan` (source, metric, decisions, rationale), per
series `model`/`weights`/`confidence`/`rationale`, `point_forecast` and the
nine quantiles (`q10`..`q90`), plus `models_summary`, `errors` and the
`backtest` summary (including per-model backtest metrics in `backtest.models_summary`). CSV output emits `series_id, horizon_step, model,
point_forecast, q10, q50, q90`.

The LLM advisor reads credentials only from `TIMESFM_LLM_API_KEY` (never from
flags or files), sends only aggregate validation metrics and label-free series
profiles, validates the JSON plan strictly and falls back to the deterministic
heuristic on transport or parsing failures. `--advisor agentic` runs the
deterministic tool loop on CPU (model overview, paired bootstrap screening,
candidate evaluation on the backtest and `submit_plan`), while
`--advisor agentic-llm` drives the same tools and audit trace with the LLM
policy; both emit the plan's `trace` in JSON output and fall back to the
heuristic plan when the loop fails. Any host can bypass the CLI plumbing and
inject its own `ForecastAdvisor` through the programmatic API.

## Backends

`--backend timesfm` (default) uses the TimesFM 2.5 model and resolution rules
below. `--backend chronos3` loads a local Chronos-3 ONNX graph with
`createChronos3Forecaster` (same enhancement pipeline as the Node.js API,
`--trend-differencing` toggles official trend differencing); `--model` must
point to the exported graph.

## Model Path Resolution

The `forecast` command resolves the model in this order:

1. `--model` CLI flag
2. `TIMESFM_MODEL_PATH` environment variable
3. Path from `timesfm setup -o <path>` (same process)
4. Default cache (`~/.cache/timesfm-ts/`)
5. Auto-download

## API Documentation

📚 **Full API reference**: [agentix-e.github.io/timesfm-ts/api/modules/timesfm-cli.html](https://agentix-e.github.io/timesfm-ts/api/modules/timesfm-cli.html)

Key exports:

- CLI entry point (Commander-based) — `timesfm setup`, `timesfm chronos2 setup`, `timesfm chronos3 setup --size tiny|mini|small|base|large`, `timesfm forecast --backend timesfm|chronos3`, `timesfm orchestrate`, `timesfm info`
- `csvForecast` — Programmatic CSV forecasting with full config control
- `orchestrateCSV` — Programmatic multi-model orchestration over a CSV (heuristic including confidence-gated select/blend, learned router, LLM, deterministic agentic or LLM agentic advisor, or a host-injected `ForecastAdvisor`), with optional causal rolling-origin backtesting
- `CSVForecastOptions` / `CSVForecastLogger` — TypeScript types for programmatic CSV forecasting
- `OrchestrateCSVOptions` / `OrchestrateCSVResult` / `OrchestrateModelSpec` — Orchestration types

## License

Apache 2.0
