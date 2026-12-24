# timesfm-ts

> Multi-model time-series forecasting in TypeScript/Node.js — Google's TimesFM 2.5 (200M) plus native Chronos-2 (120M) and Chronos-3 (25M–1.5B) backends, verified model downloads, ensembling and agentic orchestration.

[![CI](https://github.com/AgentiX-E/timesfm-ts/actions/workflows/ci.yml/badge.svg)](https://github.com/AgentiX-E/timesfm-ts/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-TypeDoc-blue)](https://agentix-e.github.io/timesfm-ts/api/)
[![Benchmark Report](https://img.shields.io/badge/benchmark-latest-blue)](https://agentix-e.github.io/timesfm-ts/benchmark/)
[![Coverage](https://img.shields.io/badge/coverage-report-blue)](https://agentix-e.github.io/timesfm-ts/coverage/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![TypeScript](https://img.shields.io/badge/TypeScript-6.0-blue)](https://www.typescriptlang.org/)
[![Node.js](https://img.shields.io/badge/Node.js-%3E%3D22-green)](https://nodejs.org/)

## Overview

**timesfm-ts** is a multi-model time-series forecasting runtime for Node.js and the browser. It brings Google's **TimesFM 2.5** (200M-parameter decoder-only transformer) to TypeScript with a line-for-line ONNX Runtime pipeline, and adds native, optional backends for Amazon's **Chronos-2** (120M, multivariate with known-future covariates) and **Chronos-3** (25M Tiny / 46M Mini / 156M Small / 473M Base / 1.5B Large, univariate with cross-learning and official pipeline enhancements). A **Toto-2.0** (4M / 22M / 313M, Apache-2.0) export and benchmark pipeline ships as an evaluated, export-only path (no runtime loader yet). Every backend produces calibrated quantile forecasts without training; on top, an ensembling and orchestration layer selects, blends or routes across models offline, through a trainable ridge router, an LLM advisor or a tool-using agentic advisor.

The monorepo ships **four packages**. `@agentix-e/timesfm-core` contains the model-independent forecasters plus every runtime-agnostic capability: exogenous covariates (XReg), hierarchical reconciliation, a joint multivariate residual dependence layer, forecast ensembling, multi-model orchestration and benchmark protocol adapters for fev-bench, GIFT-Eval and ProbTS. `@agentix-e/timesfm-node` and `@agentix-e/timesfm-web` re-export the complete core API and add their respective inference backends — Node.js bundles the native Chronos-2/Chronos-3 ONNX loaders and the verified model downloaders, while the web package runs the same Chronos forecasters over `onnxruntime-web`. `@agentix-e/timesfm-cli` exposes the command-line tool (`setup`, `chronos2 setup`, `chronos3 setup`, `forecast`, `orchestrate`, `info`).

### Model zoo

| Model family               | Checkpoints                                     | Parameters                     | Runtime support                                                          | Release asset (rolling tag)                                                                           |
| -------------------------- | ----------------------------------------------- | ------------------------------ | ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| **TimesFM 2.5**            | `google/timesfm-2.5-200m-pytorch`               | 200M                           | Native (Node.js, browser, CLI; FP32 only)                                | `timesfm-latest/timesfm-onnx-2.5.zip` (858.8 MB)                                                      |
| **Chronos-2**              | `OpenSTEF/chronos-2-onnx` (Amazon weights)      | 120M                           | Native multivariate forecaster (Node.js, browser)                        | `chronos2-latest/chronos-2-onnx.zip` (448.3 MB)                                                       |
| **Chronos-3**              | `amazon/chronos-3-{tiny,mini,small,base,large}` | 25M / 46M / 156M / 473M / 1.5B | Native univariate forecaster (Node.js, browser); Large as int8 CPU graph | `chronos3-<size>-latest/chronos-3-<size>-onnx.zip` (43.4 MB / 84.4 MB / 309.3 MB / 1.01 GB / 1.26 GB) |
| **Toto-2.0** (export-only) | `Datadog/Toto-2.0-{4m,22m,313m}`                | 4M / 22M / 313M                | Python export + ONNX CPU benchmark only (no TypeScript loader)           | `toto2-<size>-latest/toto-2.0-<size>-onnx.zip` (22.1 MB / 92.5 MB / 1.21 GB)                          |

Model files are never bundled in npm tarballs. Each archive carries the ONNX
graph and a descriptor with SHA-256 and byte sizes; the shared download engine
verifies both before atomically caching the model.

### Architecture

```
Raw Time Series → [Preprocessor] → [ONNX Runtime] → [Postprocessor] → Forecasts
                   (NaN cleaning,      (Trained       (Flip invariance,
                    patch splitting,     TimesFM 2.5     quantile calibration,
                    RevIN normalize)     model)          crossing fix, etc.)
```

### Key Features

- **Zero-shot forecasting** — no training needed
- **Point forecasts + 10 quantile bands** (mean, q10–q90)
- **Variable-length inputs** — different series lengths in one batch
- **Automatic NaN handling** — leading NaN stripped, internal NaN interpolated
- **Covariate support** — dynamic/static numerical & categorical exogenous variables (XReg, Ridge + OneHot)
- **Hierarchical reconciliation** — bottom-up, OLS, WLS and MinT coherent forecasts
- **Joint multivariate forecasting** — residual copula/VAR dependence layer over TimesFM marginals (deterministic joint samples, aggregate quantiles, event probabilities) and a native Chronos-2 ONNX backend with joint attention and known-future covariates (with a verified model downloader and CI cache)
- **Forecast ensembling and advisor** — `combineQuantileForecasts` (weighted quantile averaging / Vincentization), `AdaptiveEnsemble` (online Hedge weights with optional floor) and `FeatureGatedCombiner` (softmax feature gate) for blending probabilistic backends, plus an agentic planning layer (`profileSeries`, `recommendForecastPlan`, `memoryAwareBatchSize`) encoding the measured GIFT-Eval ablations; equal-weight TimesFM 2.5 + Chronos-2 blending reaches 21-configuration GIFT-Eval subset WQL **0.1822** (vs 0.1913 TimesFM / 0.1799 Chronos-2) and improves normalized MASE 0.6765 → **0.6580**, while Chronos-2 + Chronos-3 Tiny (cross-learning) reaches normMASE **0.6484**; Chronos-3 Small with cross-learning is the strongest CPU checkpoint (normMASE **0.6153**, WQL **0.1725**); no pre-fitted learned combiner is shipped because leave-one-config-out gating degraded WQL
- **Multi-model orchestration and offline adaptive recommendation** — `runParallelOrchestration`, `buildAdvisorInput`, `createRollingOriginSeries`, `heuristicAdvisorPlan`, `LlmForecastAdvisor`, `LearnedRouterAdvisor`, `AgenticAdvisor`, `createForecastAdvisor`, `applyAdvisorPlan` and `orchestrateForecasts` run configurable named backends in parallel over the same series with per-job error isolation and caching, derive per-group routing or weighted-ensemble plans (including top-K softmax blends) from aggregate validation evidence or from causal rolling-origin windows cut from each series' own history (`backtest` option; works on unlabeled series), accept any host-supplied `ForecastAdvisor` (or the built-in provider-agnostic OpenAI-compatible LLM advisor with injectable client, prompt builder and parser hooks; DeepSeek / Zhipu / local server; credentials only from `TIMESFM_LLM_*` env vars, strict JSON validation, deterministic heuristic fallback), include a bounded tool-using agentic advisor (`AgentTool` registry, deterministic CPU and LLM policies, reserved `submit_plan`, audit `trace`, validation-run candidate evaluation and paired bootstrap screening), a dependency-free trainable ridge router (`extractRouterFeatures`, `fitLearnedRouter`, `LearnedRouterModel`, `buildLearnedRouterSamples`, `buildAdvisorSeriesEvidence`; label-free 60-feature per-series decisions, portable JSON weights, no pre-fitted weights shipped) and score the recommendation with GIFT-Eval metrics and seasonal-naive-normalized geometric MASE; plans contain only group/model/weight choices and can be applied later to new unlabeled series by group id. See [`docs/ORCHESTRATION.md`](./docs/ORCHESTRATION.md)
- **Verified multi-model downloads** — TimesFM 2.5 (928.5 MB ONNX; FP32 only), Chronos-2 (478.5 MB ONNX, Hugging Face fallback), Chronos-3 (tiny–large, including an int8 CPU graph for Large) and Toto-2.0 export assets; proxy cascade, transient-only retries, streaming SHA-256 + byte verification and integrity sidecars
- **Benchmark protocol adapters** — fev-bench, GIFT-Eval and ProbTS loaders, metrics, joint scoring rules and bootstrap suite evaluation
- **Production-grade** — built on ONNX Runtime's native C++ backend (CPU, CUDA, DirectML)
- **Deterministic mode** — optional single-thread ONNX execution, output rounding, canonical JSON serialization and FNV-1a fingerprints
- **Host integration** — lazy optional runtime loading, explicit forecast validation, ordered batch API, lifecycle-managed forecaster and stable error codes
- **Verified accuracy** — rolling-origin evaluation (GIFT-Eval metrics: MASE, weighted quantile loss, 80% coverage) against naive, seasonal-naive and mean baselines, gated in CI, plus a same-protocol GIFT-Eval head-to-head on real parquet windows vs the Chronos-2 backend; see [latest benchmark](https://agentix-e.github.io/timesfm-ts/benchmark/) and [`docs/benchmark/gift-eval-head-to-head.md`](./docs/benchmark/gift-eval-head-to-head.md)
- **Browser-ready** — browser-safe `@agentix-e/timesfm-core/browser` entry (no Node built-ins), serialized `onnxruntime-web` WASM sessions, Chronos-2/Chronos-3 inference in the browser, and a Playwright/Chromium E2E suite (`pnpm test:e2e`) verifying real WASM inference end to end

## Packages

| Package                   | npm                                                                                                                              | Description                                                                                                                                                                                                |
| ------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `@agentix-e/timesfm-core` | [![npm](https://img.shields.io/npm/v/@agentix-e/timesfm-core?color=blue)](https://www.npmjs.com/package/@agentix-e/timesfm-core) | Pure TypeScript core: model, `IInferenceEngine` abstraction, decode loop, pre/post-processing, XReg covariates, hierarchical reconciliation, multivariate dependence layer, benchmark adapters & protocols |
| `@agentix-e/timesfm-node` | [![npm](https://img.shields.io/npm/v/@agentix-e/timesfm-node?color=blue)](https://www.npmjs.com/package/@agentix-e/timesfm-node) | **Node.js** ONNX Runtime engine (`onnxruntime-node`) + Chronos-2/Chronos-3 ONNX backends & verified model downloaders; re-exports the full core API                                                        |
| `@agentix-e/timesfm-web`  | [![npm](https://img.shields.io/npm/v/@agentix-e/timesfm-web?color=orange)](https://www.npmjs.com/package/@agentix-e/timesfm-web) | **Browser** engine (`onnxruntime-web`: WASM / WebGPU / WebGL) + Chronos-2/Chronos-3 browser forecasters; re-exports the full core API                                                                      |
| `@agentix-e/timesfm-cli`  | [![npm](https://img.shields.io/npm/v/@agentix-e/timesfm-cli?color=blue)](https://www.npmjs.com/package/@agentix-e/timesfm-cli)   | CLI tool (`timesfm setup` / `chronos2 setup` / `chronos3 setup` / `forecast` / `orchestrate` / `info`, CSV I/O, multi-model routing)                                                                       |

Core capabilities are also exposed as subpath exports: `@agentix-e/timesfm-core/browser` (browser-safe entry without Node built-ins), `/xreg`, `/hierarchical`, `/multivariate` and `/benchmarks` (Node.js and Web packages expose `/benchmarks` as well).

> **Layered strategy**: npm packages contain only code (~150 KB); model weights are hosted as verified GitHub Release assets (TimesFM: `timesfm-latest/timesfm-onnx-2.5.zip`; Chronos-2: `chronos2-latest/chronos-2-onnx.zip`, with a Hugging Face fallback; Chronos-3: `chronos3-<size>-latest/chronos-3-<size>-onnx.zip`; Toto-2.0 export-only assets: `toto2-<size>-latest/toto-2.0-<size>-onnx.zip`) and downloaded on demand through one shared download engine.

## Quick Start

### Option 1 — npm install (recommended, code only)

```bash
npm install @agentix-e/timesfm-cli

# Auto download TimesFM 2.5 (858.8 MB zip → 928.5 MB ONNX, first time only)
npx timesfm setup

# Optional models
npx timesfm chronos2 setup          # 448.3 MB zip → 478.5 MB ONNX
npx timesfm chronos3 setup --size small   # or tiny | mini | base | large (int8 CPU graph)

# Forecast
npx timesfm forecast --horizon 24 data.csv
```

### Option 2 — Programmatic usage

```typescript
import { TimesFMModel, downloadModel } from '@agentix-e/timesfm-core';

// Auto download model (first time only, cached thereafter)
const modelPath = await downloadModel();

const model = await TimesFMModel.fromPretrained({ modelPath });
// Validate against the loaded descriptor (works for 16-patch and dynamic models)
model.compile(model.createForecastConfig({ maxContext: 512, maxHorizon: 256 }));

const { pointForecast, quantileForecast } = await model.forecast(24, [
  new Float32Array([1, 2, 3 /* ... */]),
]);
```

### Option 3 — Build from source + HuggingFace export

```bash
git clone https://github.com/AgentiX-E/timesfm-ts.git
cd timesfm-ts && pnpm install && pnpm build

# One-click pipeline
pnpm run pipeline
```

> Detailed docs: [docs/GETTING-STARTED.md](docs/GETTING-STARTED.md) | [docs/MODEL-UPDATE.md](docs/MODEL-UPDATE.md)

## Multivariate Joint Forecasting

TimesFM 2.5 forecasts each series independently. Two opt-in packages provide
joint multivariate forecasts without training:

### 1. Residual dependence layer (works with any TimesFM model)

```typescript
import {
  calibrateDependence,
  forecastJoint,
  aggregateSampleQuantiles,
  evaluateJointForecast,
} from '@agentix-e/timesfm-node'; // or '@agentix-e/timesfm-core'

// Calibrate residual dependence on rolling origins.
const dependence = await calibrateDependence((inputs, horizon) => model.forecast(horizon, inputs), {
  inputs: [salesDE, salesFR],
  horizon: 24,
  origins: 8,
  minContext: 64,
  fit: { temporalModel: 'auto', copula: 'auto', maxLag: 2 },
});

// Joint forecast with deterministic sample paths.
const joint = await forecastJoint(
  {
    forecast: (h, inputs) => model.forecast(h, inputs),
    forecastWithCovariates: (params) => model.forecastWithCovariates(params),
  },
  {
    inputs: [salesDE, salesFR],
    horizon: 24,
    dependence,
    samples: 200,
    seed: 42,
  },
);

const sumQuantiles = aggregateSampleQuantiles(joint.samples, [0.5, 0.5]);
const metrics = evaluateJointForecast(joint.samples, joint.pointForecast, observations);
```

The layer fits either a Gaussian / Student-t copula (OAS-shrunk correlation +
AR(1) horizon factor) or a BIC-selected Ridge VAR(p) with spectral-radius
stabilisation, serialises to validated JSON (`version: 1`), and maps joint
samples through each marginal's quantile function.

### 2. Native Chronos-2 backend (optional external ONNX model)

```typescript
import { createChronos2Forecaster } from '@agentix-e/timesfm-node';

const forecaster = await createChronos2Forecaster('./models/chronos-2.onnx');
const result = await forecaster.forecast({
  targets: [salesDE, salesFR],
  horizon: 24,
  covariates: [{ name: 'price', history: priceHistory, future: knownFuturePrice }],
});
// result.pointForecast, result.quantileForecast, result.nativeQuantiles (21 levels)
await forecaster.dispose();
```

The Chronos-2 graph is distributed like TimesFM — as a verified GitHub Release
asset (`chronos2-latest/chronos-2-onnx.zip`, containing `chronos-2.onnx` plus
`chronos-2-descriptor.json`) — with the upstream Hugging Face ONNX export
available as an alternative source. Both downloaders share the same engine
(`@agentix-e/timesfm-core`): streaming downloads, proxy support (undici
CONNECT tunneling), transient-only retries, progress, SHA-256 + byte
verification, atomic writes and an integrity sidecar cache.

Choose the source via option, environment variable or CLI flag:

| Source        | TimesFM 2.5 (`source` / `TIMESFM_DOWNLOAD_SOURCE`) | Chronos-2 (`source` / `TIMESFM_CHRONOS2_DOWNLOAD_SOURCE`) |
| ------------- | -------------------------------------------------- | --------------------------------------------------------- |
| `github`      | GitHub Release zip (default)                       | GitHub Release zip (`auto` primary)                       |
| `huggingface` | not published — use `github` or `custom`           | raw ONNX from `OpenSTEF/chronos-2-onnx` (pinned rev)      |
| `custom`      | explicit `url` mirror (required)                   | explicit `url` (zip or raw ONNX, required)                |
| `auto`        | alias for `github`                                 | GitHub Release with Hugging Face fallback (default)       |

```bash
npx timesfm chronos2 setup                                  # default: auto (GitHub → HF fallback)
npx timesfm chronos2 setup --source huggingface             # upstream ONNX file
npx timesfm chronos2 setup --source custom --url https://mirror.internal/chronos-2-onnx.zip
pnpm download:chronos2-model --source auto --output ./models/chronos-2.onnx
pnpm download:chronos2-model --force                        # re-download and verify again
```

```typescript
import { downloadChronos2Model, defaultChronos2ModelPath } from '@agentix-e/timesfm-node';
const modelPath = await downloadChronos2Model({
  outputPath: defaultChronos2ModelPath(), // ~/.cache/timesfm-ts/chronos-2.onnx
  source: 'auto', // 'github' | 'huggingface' | 'custom'
  onProgress: (received, total) => console.log(`${received}/${total}`),
});
```

The TimesFM downloader exposes the same selector:

```bash
npx timesfm setup                                          # GitHub Release (default)
TIMESFM_DOWNLOAD_SOURCE=custom npx timesfm setup --url https://mirror.internal/timesfm-onnx-2.5.zip
```

See [docs/adr/0001-multivariate-forecasting.md](docs/adr/0001-multivariate-forecasting.md),
[packages/timesfm-core/README.md](packages/timesfm-core/README.md) and
[packages/timesfm-node/README.md](packages/timesfm-node/README.md).

### 3. Native Chronos-3 backend (Apache-2.0 local ONNX export)

```typescript
import { createChronos3Forecaster } from '@agentix-e/timesfm-node';

const forecaster = await createChronos3Forecaster('./models/chronos-3-tiny.onnx');
const result = await forecaster.forecast({ targets: [salesDE], horizon: 24 });
// result.pointForecast, result.quantileForecast, result.nativeQuantiles (103 levels)
await forecaster.dispose();
```

Chronos-3 (`amazon/chronos-3-{tiny,mini,small,base,large}`, 25M / 46M / 156M /
473M / 1.5B, Apache-2.0) is exported locally to a fp32 dynamic ONNX graph
(univariate path, dynamic batch) with:

```bash
pnpm export:chronos3
# = python3 scripts/export-chronos3-onnx.py --output models/chronos-3-tiny.onnx
```

The exporter requires `pip install "chronos-forecasting==3.0.0" torch numpy`
and patches only export-hostile constructs (nanmean/arcsinh/unfold/boolean
where/decoding cummax). The graph takes `context [B,T]`, `future_covariates
[B,H]` and `group_ids [B]` and returns `quantile_preds [B,103,H]`: distinct
group ids reproduce independent forecasts, identical ids enable cross-learning
group attention across series. `Chronos3Forecaster` applies the official
pipeline's inference-time enhancements on top of the graph: negation-symmetric
averaging, 4× context upsampling for histories ≤1024 steps, optional trend
differencing (auto-enabled for daily or coarser data in the benchmark, matching
official `predict_df`), non-negativity clipping and integer snapping; each can
be disabled via `Chronos3Options`. Pass `crossLearning: true` with
`targets` grouped by rolling-window index (batch size 128) to reproduce the
official GIFT-Eval protocol. Text steering, aggregation heads and future
covariates are outside the exported graph's contract. The graph is not bundled
with npm packages; the same exporter accepts other Apache-2.0 Chronos-3
checkpoint sizes.

Chronos-3 Large (1.5B) uses a two-step CPU path because a float32 export
exceeds 8 GB RAM (the checkpoint alone is ~6 GB in fp32 and the export is
killed); export with `--dtype float16` (~1.0 GB load, 31 MiB graph + 2.90 GB
fp16 data), then run

```bash
python3 scripts/quantize-chronos3-onnx.py \
  --input models/chronos-3-large-fp16.onnx \
  --output models/chronos-3-large-int8.onnx
```

which streams fp16 → fp32 and replaces MatMul/Gemm weights with per-channel
int8 (`DynamicQuantizeLinear` + `MatMulInteger`), producing a 31 MiB graph +
1.52 GB external data that runs on CPU (0.34 s per 2048-step row; int8 weight
error 0.45% relative) with cross-learning normMASE **0.6237** / WQL 0.1749 /
MAE 145.89 (8-row batches, 949 s, ~3.3 GB RSS). `--fp32-only` gives an exact
fp32 promotion (Tiny max abs diff 0.0). Small cross-learning remains the best
CPU point; a matched 8-row-batch control on Small reaches 0.6197.

Exported checkpoints are standardized like TimesFM 2.5: the
`Chronos-3 Model Release` workflow (`workflow_dispatch`, input `size`) exports
or quantizes the selected checkpoint on a GitHub-hosted runner, writes a
descriptor (`chronos-3-<size>-descriptor.json`), packages
`chronos-3-<size>-onnx.zip` (< 2 GiB), validates the zip through the
downloader on the same runner, and publishes `chronos3-<size>-<sha>` plus the
rolling `chronos3-<size>-latest` release. Download a published package with
`downloadChronos3Model()` or `timesfm chronos3 setup --size <size>`; the
downloader verifies the packaged descriptor and an optional caller checksum,
then caches under `$XDG_CACHE_HOME/timesfm-ts/chronos-3-<size>.onnx`.
`--source custom --url` accepts mirror zips or raw ONNX files (raw files need
`--sha256`).

Toto-2.0 (`Datadog/Toto-2.0-*`, Apache-2.0) is exported by
`scripts/export-toto2-onnx.py` to a dynamic univariate ONNX graph (`target`,
`target_mask`, `series_ids`, `future_placeholder` → `quantiles [9,B,1,H]`,
patch size 32, levels 0.1–0.9). The exporter verifies PyTorch vs ONNX Runtime
parity on CPU and casts `GatherND` indices to int64 for the CPU provider.
`Toto-2 Model Release` publishes `toto2-<size>-<commit>` and
`toto2-<size>-latest` assets for 4m/22m/313m; 1B/2.5B exceed the 2 GiB
release-asset limit on GitHub-hosted runners.

```bash
# Export (Python ≥ 3.12, pip install toto-2 torch onnx onnxruntime onnxscript numpy)
pnpm export:toto2 -- --size 313m --output models/toto-2.0-313m.onnx

# Score the exported graph on the 940-window GIFT-Eval subset (ONNX Runtime CPU + numpy)
pnpm benchmark:toto2 -- --model models/toto-2.0-313m.onnx \
  --data ~/.cache/tsfm-bench/gifteval-subset-50.jsonl --context 4096 --batch-size 4
```

On the 940-window GIFT-Eval subset, Toto-2 313m at its native 4096 context
scores normMASE 0.6415 / WQL 0.1803 / MAE 150.96 (vs Chronos-3 Small
cross-learning 0.6153 / 0.1725 / 142.70), so it remains an evaluated export
rather than a runtime backend (no TypeScript loader is shipped).

The same forecasters run in the browser through `@agentix-e/timesfm-web`,
which wires the engine-agnostic core implementations to `onnxruntime-web`:

```typescript
import { createChronos2Forecaster, createChronos3Forecaster } from '@agentix-e/timesfm-web';

const forecaster = await createChronos3Forecaster(
  '/models/chronos-3-tiny.onnx',
  { trendDifferencing: true },
  { wasmPath: '/vendor/ort/', executionProviders: ['wasm'] },
);
const result = await forecaster.forecast({ targets: [history], horizon: 24 });

const chronos2 = await createChronos2Forecaster(
  '/models/chronos-2.onnx',
  {},
  { wasmPath: '/vendor/ort/' },
);
```

On the
940-window GIFT-Eval subset with the official `predict_df` pipeline,
cross-learning group attention and official config-level WQL /
macro-over-config aggregation, Tiny (25M, cross-learning) reaches WQL
**0.1798** / normMASE **0.6520** / MAE 146.70; scaling gives Mini (46M)
independent WQL 0.1774 / normMASE 0.6448 / MAE 149.59 (cross-learning 0.1756 /
0.6398 / 145.13), Small (156M) independent WQL 0.1747 / MASE 3.051 / normMASE
0.6422 and cross-learning **0.1725** / **2.933** / **0.6153** / 142.70, and
Base (473M) cross-learning WQL 0.1756 / normMASE 0.6492; Small at native
context is 0.6407 independent and 0.6164 with cross-learning (cross-learning
at 2048 remains best); see
[`docs/benchmark/GIFT-EVAL.md`](./docs/benchmark/GIFT-EVAL.md).

## Additional Capabilities (in `@agentix-e/timesfm-core`)

### XReg covariates

```typescript
import { forecastWithCovariates } from '@agentix-e/timesfm-core';

const result = await forecastWithCovariates(model, {
  inputs: [sales],
  horizon: 24,
  dynamicNumericalCovariates: { temperature: [temperatureSeries] },
  staticCategoricalCovariates: { storeType: ['flagship'] },
  xregMode: 'xreg + timesfm', // or 'timesfm + xreg'
  ridge: 0.1,
});
// result.pointForecast, result.quantileForecast, result.xregOutputs
```

`TimesFMModel.forecastWithCovariates(params)` is also available directly and executes the same built-in engine.

### Hierarchical reconciliation

```typescript
import { reconcileForecast } from '@agentix-e/timesfm-core';

const reconciled = await reconcileForecast(model, {
  hierarchy: {
    nodes: [
      { id: 'total', parentId: null },
      { id: 'west', parentId: 'total' },
      { id: 'east', parentId: 'total' },
      { id: 's1', parentId: 'west' },
      { id: 's2', parentId: 'east' },
    ],
  },
  inputs: { total: totalData, west: westData, east: eastData, s1: s1Data, s2: s2Data },
  horizon: 12,
  reconcile: { strategy: 'mint' }, // 'bu' | 'ols' | 'wls' | 'mint'
});
```

Lower-level helpers `buildSummingMatrix`, `computeProjectionMatrix` and `reconcileBaseForecasts` are exported for custom pipelines.

### Benchmark adapters and protocol runner

```typescript
import { loadFevEpisodes, evaluateEpisode, evaluateSuite } from '@agentix-e/timesfm-core'; // or '@agentix-e/timesfm-node' / '@agentix-e/timesfm-core/benchmarks'

const episodes = loadFevEpisodes(records, { horizon: 12, frequency: 'H' });
const result = await evaluateEpisode(episodes[0]!, {
  forecast: (inputs, h) => model.forecast(h, inputs),
  forecastWithCovariates: (params) => model.forecastWithCovariates(params),
});
const suite = await evaluateSuite(episodes, forecaster, {
  samples: 200,
  seed: 42,
  bootstrap: { resamples: 1000, confidence: 0.95 },
});
```

Loaders for GIFT-Eval (`loadGiftEvalEpisodes`) and ProbTS (`loadProbtsEpisodes`) share the same `CanonicalEpisode` contract. Metrics follow the upstream definitions (`fevMetrics`, `giftEvalMetrics` with official 15-column CSV rows, `probtsCombinedMetrics` with `-Sum` variants), alongside joint Energy/Variogram scores and 80/90% coverage.

### Rolling-origin accuracy suite

```typescript
import { evaluateAccuracySuite } from '@agentix-e/timesfm-core'; // or '@agentix-e/timesfm-core/benchmarks'

const summary = await evaluateAccuracySuite([{ id: 'sales', series: history }], model, {
  horizon: 14,
  frequency: 'D',
  seasonality: 7,
  maxWindows: 3,
  max_context_length: 512,
});
console.log(
  summary.methods.model.mase,
  summary.ratios.mae_vs_naive,
  summary.methods.model.coverage80,
);
```

`buildAccuracyEpisodes()` turns raw series into strictly causal rolling-origin episodes (same cutoff semantics as the protocol loaders). `evaluateAccuracySuite()` scores the model and each baseline (`naive`, `seasonal-naive`, `mean`) on identical episodes using `giftEvalMetrics`, plus empirical 80% interval coverage. Baseline quantile bands are built from in-sample one-step residual quantiles, so probabilistic comparisons are calibrated without future leakage.

#### Measured results (TimesFM 2.5 200M, CI benchmark job)

| Dataset                            | Episodes | Model MAE | Naive MAE | Scaled MAE vs naive | Scaled MAE vs seasonal-naive | MASE  | Weighted quantile loss | WQL ratio vs naive | 80% coverage |
| ---------------------------------- | -------- | --------- | --------- | ------------------- | ---------------------------- | ----- | ---------------------- | ------------------ | ------------ |
| Monthly (10 series × 3 windows)    | 30       | 1.511     | 4.835     | 0.313               | 0.218                        | 0.635 | 0.0099                 | 0.305              | 0.869        |
| Daily (10 series × 3 windows)      | 30       | 1.321     | 5.624     | 0.235               | 0.301                        | 0.661 | 0.0070                 | 0.225              | 0.805        |
| Hourly (10 series × 2 windows)     | 20       | 1.496     | 5.920     | 0.253               | 0.249                        | 0.203 | 0.0058                 | 0.246              | 0.779        |
| Reference fixtures (5 × 2 windows) | 10       | 6.886     | 71.700    | 0.096               | 0.094                        | 0.503 | 0.0189                 | 0.187              | 0.892        |

Episodes count the evaluated windows for the `--max-series 10` default (10 series per bundled dataset × windows); pass `--max-series N` to widen coverage. The model beats naive, seasonal-naive and mean baselines on both point (MAE) and probabilistic (WQL) scores in every suite, with 80% interval coverage between 0.78 and 0.89.

`pnpm benchmark:accuracy` runs the bundled monthly/daily/hourly suites and deterministic fixtures and fails (`--check`) when a suite has `mae_vs_naive >= 1`, `wql_vs_naive >= 1`, `mase >= 1`, or 80% coverage outside `0.70..0.95`.

#### GIFT-Eval head-to-head (all 97 configurations, 50 windows each)

`pnpm benchmark:gift-eval` runs TimesFM 2.5, Chronos-2 and Chronos-3
(Tiny/Mini/Small) on identical real `Salesforce/GiftEvalParquet` windows with
the leaderboard metric definitions (GluonTS seasonality, MASE, per-config
GluonTS `MeanWeightedSumQuantileLoss` WQL macro-averaged over configs, 80%
coverage) and paired comparisons. The primary study scores **all 97
configurations** (short 55 / medium 21 / long 21) across **all 4145
deterministic windows** (50 per configuration; 4128–4129 scored after masking
all-NaN futures) with context capped at 2048.

| Model                                   | Windows |        MAE |  MASE |        WQL | 80% coverage | normMASE (geo) |
| --------------------------------------- | ------: | ---------: | ----: | ---------: | -----------: | -------------: |
| Chronos-3 Small (cross)                 |    4129 |     560.98 | 1.397 |     0.2002 |        0.814 |     **0.6855** |
| Ensemble equal (Ch3 Tiny + Small)       |    4129 |     551.23 | 1.414 | **0.1997** |        0.814 |         0.6897 |
| Ensemble equal (Ch2 + Ch3 Mini + Small) |    4128 |     556.28 | 1.421 |     0.2000 |        0.792 |         0.6900 |
| Ensemble equal (all five)               |    4128 |     553.06 | 1.427 |     0.2012 |        0.795 |         0.6903 |
| Ensemble adaptive (Hedge, TF + Ch2)     |    4128 |     578.81 | 1.486 |     0.2103 |        0.781 |         0.7106 |
| Chronos-3 Mini (cross)                  |    4129 | **542.20** | 1.440 |     0.2013 |        0.816 |         0.6990 |
| Chronos-3 Tiny (cross)                  |    4129 |     559.52 | 1.447 |     0.2016 |        0.817 |         0.7029 |
| Chronos-2                               |    4128 |     604.78 | 1.475 |     0.2056 |        0.758 |         0.7091 |
| TimesFM 2.5                             |    4129 |     578.76 | 1.496 |     0.2162 |        0.798 |         0.7135 |
| Seasonal naive                          |    4129 |     752.11 | 2.001 |     0.3716 |        0.107 |          1.000 |

Full methodology and tables:
[`docs/benchmark/GIFT-EVAL.md`](./docs/benchmark/GIFT-EVAL.md) and
[`docs/benchmark/gift-eval-head-to-head.md`](./docs/benchmark/gift-eval-head-to-head.md).
Chronos-3 Small is the best single checkpoint on normalized MASE and macro-WQL;
excluding the `bitbrains_fast_storage_5T_short` scale-shift outlier (96
configurations) the ordering matches the public leaderboard: Small 0.6744,
Mini 0.6861, Tiny 0.6951, Chronos-2 0.7017, TimesFM 2.5 0.7133, while absolute
values stay 0.004–0.023 above the published full test split under the shared
2048-step context cap and deterministic 50-window subsample (per-config ratios
recomputed from the official results CSV correlate at 0.76–0.89 in log space,
50–51/97 configs within 5%). The earlier 10-window pass (939 windows) reported
Small 0.6838, TimesFM 2.5 0.6984, Mini 0.6996, Tiny 0.7042, Chronos-2 0.7079
and is superseded by the 4145-window report. No equal-weight ensemble beats
Small on normalized MASE (best 0.6897–0.6900; best WQL 0.1997 vs 0.2002) and
causal Hedge does not improve WQL. The offline advisor
(`benchmark-advisor.mts`, 25/25 validation/holdout split: 2077/2068 windows)
keeps best-fixed Small as the best plan on holdout normalized MASE/MAE
(0.6815 / 764.63); per-config selection reaches 0.6819, and the softmax blend
trades 0.0014 normalized MASE / 27 MAE for a 0.0005 WQL reduction (0.0678).
Held-out per-config and per-window oracles are 0.6634 and 0.6206; on the
earlier 10-window split the blend reached 0.6537 vs 0.6560 for Small, showing
how much selection noise per-config routing carries at 5 validation windows.
The built-in ridge learned router (60 label-free features, per-series
decisions) reaches 0.6811 / 0.0707 / 851.52 on the WQL objective and 0.6843 /
0.0736 / 933.61 on the MASE objective, so no pre-fitted router weights are
shipped; the trainable, serializable router is injected by hosts via
`LearnedRouterAdvisor` / `ForecastAdvisor`. The deterministic agentic advisor
reproduces the heuristic selection on both objectives (WQL 0.0685 / 0.6885 /
767.34; MASE 0.0691 / 0.6819 / 767.34) with an 8-step trace, and a five-split
gate stability study keeps `minConfidence: 0` as the default.

On the 21-configuration short-term ablation subset (940 windows) Chronos-3
cross-learning group attention (dynamic-batch `group_ids`, verified against
the official PyTorch pipeline) improves independent Tiny from normMASE 0.6603
/ WQL 0.1825 / MAE 151.26 to **0.6520** / **0.1798** / **146.70** and
independent Small from 0.6422 / 0.1747 / 151.51 to **0.6153** / **0.1725** /
**142.70**; the best equal-weight subset ensemble is Ch2+Ch3 (0.6484 /
0.1776), Small cross-learning remains the best CPU point (0.6153 / 0.1725),
native-context Small reaches 0.6407 independent and 0.6164 cross-learning,
Base cross-learning reaches 0.6492, and Chronos-3 Large (1.5B) via float16
export + int8 quantization reaches 0.6237 / 0.1749 / 145.89 with 8-row
batches. The third-party survey (TiRex-2 Apache-2.0 ONNX 0.6672 raw / 0.6623
with its official post-processor) confirms that no portable Apache-2.0
checkpoint beats Small cross-learning. On the public leaderboard no shipped
weight set is SOTA; the report lists the leaders, roadmap, and notes that
TimesFM-3 is intentionally unsupported for license reasons.

## ForecastConfig Reference

| Parameter                   | Type    | Default | Description                                                                  |
| --------------------------- | ------- | ------- | ---------------------------------------------------------------------------- |
| `maxContext`                | number  | 512     | Maximum context window (rounded to 32x; bounded by descriptor capacity)      |
| `maxHorizon`                | number  | 256     | Maximum forecast horizon (rounded to 128x)                                   |
| `normalizeInputs`           | boolean | true    | Z-score normalize inputs                                                     |
| `useContinuousQuantileHead` | boolean | true    | Better prediction intervals                                                  |
| `forceFlipInvariance`       | boolean | true    | Ensure f(-x) = -f(x)                                                         |
| `inferIsPositive`           | boolean | true    | Clamp forecasts ≥ 0 for positive inputs                                      |
| `fixQuantileCrossing`       | boolean | true    | Ensure monotonic quantiles                                                   |
| `returnBackcast`            | boolean | false   | Return input reconstruction                                                  |
| `perCoreBatchSize`          | number  | 1       | Number of series processed per batch (higher = more throughput, more memory) |

`model.createForecastConfig(overrides)` builds the same configuration validated
against the descriptor loaded with that model — use it when the model was
exported with a non-default layout (for example dynamic-sequence models with a
larger patch capacity than the canonical 16-patch graph).

`createForecastConfig` / `validateAndNormalizeConfig` accept an optional
`ModelConfig` second argument; the default is the canonical TimesFM 2.5
descriptor.

## Output Shape Reference

| Output                   | Shape        | Description                                  |
| ------------------------ | ------------ | -------------------------------------------- |
| `pointForecast`          | `(B, H)`     | Median forecast                              |
| `quantileForecast`       | `(B, 10, H)` | Per-series quantile paths (`[series][q][h]`) |
| `quantileForecast[b][0]` | `(H)`        | Mean                                         |
| `quantileForecast[b][1]` | `(H)`        | 10th percentile                              |
| `quantileForecast[b][5]` | `(H)`        | 50th percentile (= `pointForecast[b]`)       |
| `quantileForecast[b][9]` | `(H)`        | 90th percentile                              |

## Deterministic Forecasting, Lifecycle & Host Integration

### Lazy-loading contract

`@agentix-e/timesfm-core` has **no hard dependency** on `@agentix-e/timesfm-node`, `onnxruntime-node` or `@agentix-e/timesfm-web`. The optional runtime is imported dynamically **only** when `TimesFMModel.fromPretrained({ modelPath })` is called without `options.engine`. If the optional package is absent, that call rejects with `RuntimeUnavailableError` (`code: 'ERR_RUNTIME_UNAVAILABLE'`) instead of a cryptic module-resolution error; every other core export (validation, deterministic helpers, preprocessing, metrics, XReg, reconciliation, multivariate layer, benchmark adapters) stays usable.

Hosts that opt in at runtime can either call `TimesFMModel.fromPretrained(...)` lazily inside a `try`/`catch` keyed on `error.code === 'ERR_RUNTIME_UNAVAILABLE'`, or `await import('@agentix-e/timesfm-node')` themselves before creating the model. Passing `options.engine` (for example `TimesFMWebInferenceEngine` in a browser) bypasses the Node import entirely.

```typescript
import { TimesFMModel, isTimesFMError } from '@agentix-e/timesfm-core';

let forecasterReady = false;
try {
  const model = await TimesFMModel.fromPretrained({ modelPath });
  forecasterReady = true;
  // model.compile(...), reuse for the process lifetime
} catch (error) {
  if (!(isTimesFMError(error) && error.code === 'ERR_RUNTIME_UNAVAILABLE')) throw error;
  // Optional @agentix-e/timesfm-node is not installed: disable the feature and
  // keep the rest of the host application running.
}
console.log({ forecasterReady });
```

### Deterministic inference mode

```typescript
import {
  TimesFMModel,
  createForecastConfig,
  createTimesfmForecaster,
  serializeForecast,
  forecastFingerprint,
} from '@agentix-e/timesfm-core';

const model = await TimesFMModel.fromPretrained({
  modelPath,
  deterministic: true, // Node engine defaults intraOpNumThreads to 1
});
model.compile(createForecastConfig({ maxContext: 512, maxHorizon: 256 }));

const forecaster = createTimesfmForecaster({
  model,
  seed: 42, // used when forecastJoint() has no per-call seed
  roundDigits: 6, // default 6; null disables rounding; range 0..12
});
const output = await forecaster.forecast(24, [series]);
const json = forecaster.serialize(output); // canonical JSON, wall-clock fields dropped
const fingerprint = forecastFingerprint(output, { roundDigits: 6 }); // 8-char hex
await forecaster.dispose();
```

- **Execution determinism**: `deterministic: true` sets `intraOpNumThreads: 1` on the default Node engine unless `intraOpNumThreads` is given explicitly. Univariate inference itself is deterministic for identical inputs and session settings (no seed is consumed); `seed` applies to stochastic workflows such as `forecastJoint()`.
- **Rounding**: `roundDigits` (default `6` in the forecaster) rounds `pointForecast`, `quantileForecast`, `backcast` and `xregOutputs`; `-0` is normalised to `0`; `null` disables rounding.
- **Stable across processes**: `pointForecast`, `quantileForecast` and `backcast` are pure numeric outputs. `serializeForecast()` emits canonical JSON with sorted keys, typed arrays converted to plain arrays and wall-clock metadata fields (`predictedAt`, `generatedAt`, `createdAt`, `updatedAt`, `timestamp`, `serverTime`) excluded by default (`excludeWallClock: false` keeps them; `wallClockFields`/`extraExcludedFields` customise the set).

### Context and horizon requirements

Validate requests before inference with `assertForecastable` / `validateForecastRequest` (or rely on the built-in checks in `model.forecast`, `model.forecastBatch` and `TimesFMForecaster`):

| Check                 | Rule                                                                                | Error code             |
| --------------------- | ----------------------------------------------------------------------------------- | ---------------------- |
| Inputs                | Non-empty array of array-like series                                                | `ERR_CONTEXT_INVALID`  |
| Minimum context       | `series.length >= minContextLength` (default `1`)                                   | `ERR_CONTEXT_INVALID`  |
| Recommended context   | `32` observations (one full input patch)                                            | —                      |
| Context/horizon ratio | optional `minContextPerHorizon` (e.g. `4` enforces `horizon <= context.length / 4`) | `ERR_CONTEXT_INVALID`  |
| Horizon               | Positive finite integer                                                             | `ERR_HORIZON_INVALID`  |
| Compiled ceiling      | `horizon <= forecastConfig.maxHorizon`                                              | `ERR_HORIZON_EXCEEDED` |

Short series are **not** rejected by default: the pipeline left-pads them with a validity mask and forecasts them normally. Set `minContextLength` / `minContextPerHorizon` on `createTimesfmForecaster()` (or pass them to the validators) when a host wants stricter quality gates. `compile()` rounds `maxHorizon` up to the next multiple of the 128-step output patch size.

### Model lifecycle and caching

- **Load once, share**: construct one `TimesFMModel` per process, compile once at startup, and reuse it. A loaded model holds ~1.5 GB of RAM (928.5 MB ONNX weights plus activations) — never build one per request.
- **Process and thread safety**: ONNX Runtime sessions are process-local. Hosts with multiple replicas or worker processes must create one model per process; there is no cross-process session sharing. Inside one process, concurrent `forecast()` calls are safe, while `compile()` mutates shared configuration and should only run during startup.
- **`createTimesfmForecaster({ model, seed })`**: thin lifecycle wrapper. `dispose()` is idempotent and releases only wrapper state by default; set `ownsModel: true` to dispose the underlying model as well. Using a disposed forecaster throws `ForecasterDisposedError`.
- **Fail fast on paths**: `TimesFMModel.fromPretrained` with an empty/missing path raises `ModelNotFoundError`, and `TimesFMNodeEngine.load()` validates the file existence before creating an ONNX session.

### Batch API

```typescript
import { createTimesfmForecaster } from '@agentix-e/timesfm-core';

const forecaster = createTimesfmForecaster({ model });

// Model-level: heterogeneous horizons/options, all requests validated up front.
const outputs = await model.forecastBatch([
  { horizon: 12, inputs: [seriesA] },
  { horizon: 24, inputs: [seriesB], options: { configOverrides: { forceFlipInvariance: false } } },
]);

// Forecaster-level: one series per element, results index-aligned with input order.
const perSeries = await forecaster.forecastBatch([seriesA, seriesB], 24);
```

Both return results in deterministic input order, return `[]` for empty inputs, and fail before any inference runs if a request violates validation rules. Divide series across concurrent `forecast()` calls instead when maximum throughput matters.

### Error taxonomy

All errors extend `TimesFMError` and expose `name`, `message` and a stable `code`; use `isTimesFMError(error)` for cross-realm checks.

| Error class                        | Code                                     | Raised when                                                    |
| ---------------------------------- | ---------------------------------------- | -------------------------------------------------------------- |
| `ModelNotFoundError`               | `ERR_MODEL_NOT_FOUND`                    | Missing model path or model file                               |
| `RuntimeUnavailableError`          | `ERR_RUNTIME_UNAVAILABLE`                | Optional engine package not installed and no `engine` supplied |
| `ModelNotCompiledError`            | `ERR_MODEL_NOT_COMPILED`                 | `forecast()` before `compile()`                                |
| `ConfigValidationError`            | `ERR_CONFIG_INVALID`                     | Invalid configuration or validation options                    |
| `InvalidHorizonError`              | `ERR_HORIZON_INVALID`                    | Horizon is not a positive finite integer                       |
| `HorizonExceededError`             | `ERR_HORIZON_EXCEEDED`                   | Horizon exceeds compiled `maxHorizon`                          |
| `InvalidContextError`              | `ERR_CONTEXT_INVALID`                    | Empty, malformed or too-short input context                    |
| `DownloadError` / `ProxyAuthError` | `ERR_DOWNLOAD_FAILED` / `ERR_PROXY_AUTH` | Model download failure / HTTP 407                              |
| `ChecksumMismatchError`            | `ERR_CHECKSUM_MISMATCH`                  | Integrity verification failure                                 |
| `InferenceError`                   | `ERR_INFERENCE_FAILED`                   | ONNX Runtime execution failure                                 |
| `HierarchyValidationError`         | `ERR_HIERARCHY_INVALID`                  | Invalid hierarchy definition                                   |
| `CovariateError`                   | `ERR_COVARIATE`                          | XReg covariate engine failure                                  |
| `ForecasterDisposedError`          | `ERR_FORECASTER_DISPOSED`                | Forecaster used after `dispose()`                              |

## Project Structure

```
timesfm-ts/
├── packages/
│   ├── timesfm-core/               # Core engine + all runtime-agnostic capabilities
│   │   ├── src/
│   │   │   ├── index.ts            # Public API (re-exports every capability)
│   │   │   ├── browser.ts          # Browser-safe entry (subpath ./browser)
│   │   │   ├── model.ts            # TimesFMModel class
│   │   │   ├── model-descriptor.ts # Descriptor schema, validation, precision default
│   │   │   ├── config.ts           # Configuration management
│   │   │   ├── validation.ts       # Request validation (context/horizon gates)
│   │   │   ├── deterministic.ts    # Rounding, canonical JSON, fingerprints
│   │   │   ├── forecaster.ts       # Lifecycle-managed deterministic forecaster
│   │   │   ├── errors.ts           # Typed error hierarchy + stable codes
│   │   │   ├── onnx-session.ts     # Engine-agnostic ONNX session abstraction
│   │   │   ├── chronos2.ts         # Engine-agnostic Chronos-2 forecaster
│   │   │   ├── chronos3.ts         # Engine-agnostic Chronos-3 forecaster
│   │   │   ├── ensemble.ts         # Quantile averaging, Hedge, feature-gated combiner
│   │   │   ├── forecast-advisor.ts # Series profiling, plan recommendation, feature-gated combiner
│   │   │   ├── orchestration.ts    # Multi-model parallel run, LLM/heuristic routing, ensembles, learned-router training
│   │   │   ├── agentic.ts          # Bounded tool-using agentic advisor (deterministic + LLM policies)
│   │   │   ├── learned-router.ts   # Label-free feature extraction, ridge router, portable JSON
│   │   │   ├── preprocessor.ts     # Data preprocessing
│   │   │   ├── postprocessor.ts    # Output postprocessing
│   │   │   ├── downloader.ts       # Shared download engine (proxy, retries, hashing, zip)
│   │   │   ├── model-downloader.ts # TimesFM 2.5 downloader + source selection + cache
│   │   │   ├── inference/decode-loop.ts
│   │   │   ├── utils/              # NaN handling, RevIN, stats, tensor ops
│   │   │   ├── xreg/               # XReg engine + OneHotEncoder (subpath ./xreg)
│   │   │   ├── hierarchical/       # Summing matrix, reconciliation, orchestration (subpath ./hierarchical)
│   │   │   ├── multivariate/       # Copula/VAR dependence layer, joint sampling, scoring (subpath ./multivariate)
│   │   │   ├── benchmarks/         # fev-bench / GIFT-Eval (97-config catalogue) / ProbTS adapters, metrics, runner (subpath ./benchmarks)
│   │   │   └── types/              # Ambient type declarations
│   │   └── test/                   # Unit + integration test suites
│   ├── timesfm-node/               # Node.js engine + Chronos-2/Chronos-3 backends
│   │   ├── src/
│   │   │   ├── index.ts            # Re-exports core + node engine + Chronos-2/Chronos-3
│   │   │   ├── node-engine.ts      # TimesFMNodeEngine (onnxruntime-node)
│   │   │   ├── chronos2.ts         # Chronos-2 Node loader + re-exports
│   │   │   ├── chronos3.ts         # Chronos-3 Node loader + re-exports
│   │   │   ├── chronos2-downloader.ts # Verified Chronos-2 downloader + cache helpers
│   │   │   ├── chronos3-downloader.ts # Verified Chronos-3 downloader (tiny..large) + cache helpers
│   │   │   └── benchmarks.ts       # ./benchmarks subpath re-export
│   │   └── test/
│   ├── timesfm-web/                # Browser engine
│   │   ├── src/
│   │   │   ├── index.ts            # Re-exports core + web engine
│   │   │   ├── web-engine.ts       # onnxruntime-web engine (WASM/WebGPU/WebGL)
│   │   │   ├── web-onnx.ts         # Shared onnxruntime-web session loader
│   │   │   ├── chronos.ts          # Browser Chronos-2/Chronos-3 entry points
│   │   │   ├── model-loader.ts     # fetch() model loader
│   │   │   └── benchmarks.ts       # ./benchmarks subpath re-export
│   │   ├── test/
│   │   └── test-e2e/               # Playwright/Chromium browser E2E suite
│   └── timesfm-cli/                # CLI tool
│       ├── src/{cli.ts,csv-forecast.ts}
│       └── test/
├── benchmarks/multivariate/        # Evaluation protocols (fev-bench, GIFT-Eval, ProbTS)
├── docs/                           # Guides, architecture, ADRs, benchmark reports
├── scripts/                        # Pipeline, export/quantization (TimesFM/Chronos-3/Toto-2),
│                                   #   benchmark (accuracy/GIFT-Eval/advisor/gate stability/Toto-2),
│                                   #   download and publish scripts
├── .github/workflows/              # CI/CD + four model-release workflows
└── models/                         # Model descriptors (tracked) + local ONNX models (gitignored)
```

## Development

```bash
# Install
pnpm install && pnpm build

# One-click full pipeline (model export + tests + benchmarks)
pnpm run pipeline

# Run tests only
pnpm test
pnpm run test:watch

# Lint + benchmarks
pnpm run lint
pnpm run benchmark
pnpm run benchmark:multivariate
pnpm run benchmark:gift-eval

# Real-browser E2E (Playwright/Chromium + onnxruntime-web WASM)
pnpm run test:e2e

# Download & verify the optional Chronos-2 ONNX graph
# (source selector: auto | github | huggingface | custom)
pnpm run download:chronos2-model -- --source auto

# Download & verify a published Chronos-3 release package (tiny..large)
pnpm run download:chronos3-model -- --size small

# Export a Toto-2.0 checkpoint (Python >= 3.12, pip install toto-2 torch onnx onnxruntime onnxscript numpy)
pnpm run export:toto2 -- --size 313m --output models/toto-2.0-313m.onnx

# Score the exported Toto-2 graph on the GIFT-Eval subset (ONNX Runtime CPU)
pnpm run benchmark:toto2 -- --model models/toto-2.0-313m.onnx \
  --data ~/.cache/tsfm-bench/gifteval-subset-50.jsonl --context 4096

# Advisor ablations and confidence-gate stability study
pnpm run benchmark:advisor
pnpm run benchmark:gate-stability

# Export the optional Chronos-3 ONNX graph (Apache-2.0 weights; needs Python deps)
# Defaults to Tiny; pass --model amazon/chronos-3-mini|small|base|large --output models/chronos-3-<size>.onnx
# Large needs a two-step CPU path (see Known Limitations):
pnpm run export:chronos3
python3 scripts/export-chronos3-onnx.py --model amazon/chronos-3-large \
  --dtype float16 --output models/chronos-3-large-fp16.onnx --skip-verify
python3 scripts/quantize-chronos3-onnx.py \
  --input models/chronos-3-large-fp16.onnx \
  --output models/chronos-3-large-int8.onnx

# Check HF latest version
pnpm run check:latest
```

## References

- **Paper**: [A Decoder-Only Foundation Model for Time-Series Forecasting](https://arxiv.org/abs/2310.10688) (ICML 2024)
- **Original Project**: [google-research/timesfm](https://github.com/google-research/timesfm)
- **ONNX Runtime**: [onnxruntime.ai](https://onnxruntime.ai/)
- **HuggingFace Models**: [google/timesfm-2.5-200m-pytorch](https://huggingface.co/google/timesfm-2.5-200m-pytorch)
- **Chronos-2**: [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) (120M, Apache-2.0) / [OpenSTEF/chronos-2-onnx](https://huggingface.co/OpenSTEF/chronos-2-onnx) / [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)
- **Chronos-3**: [amazon/chronos-3-tiny](https://huggingface.co/amazon/chronos-3-tiny) (family: tiny 25M / mini 46M / small 156M / base 473M / large 1.5B; Apache-2.0; local ONNX export or download via `timesfm chronos3 setup`)
- **Toto-2.0**: [Datadog/Toto-2.0-313m](https://huggingface.co/Datadog/Toto-2.0-313m) (Apache-2.0; export-only ONNX pipeline, measured 0.6415 normMASE on the 940-window subset)
- **Third-party survey**: TiRex-2 (Apache-2.0 ONNX, measured 0.6672 raw / 0.6623 post-processed on the subset); ChakraTS (non-commercial), PDM-Nano (API only), Acto-Agent-1 (agentic) and TimesFM-3 (restricted) are not usable; details in `docs/benchmark/GIFT-EVAL.md`
- **Multivariate evaluation**: [fev-bench](https://github.com/autogluon/fev), [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval), [ProbTS](https://github.com/microsoft/ProbTS)
- **Scoring rules**: Gneiting & Raftery (2007, JASA); Scheuerer & Hamill (2015, MWR)

## Known Limitations

- **Joint multivariate forecasting is a layer/backend, not part of TimesFM 2.5**: the base model forecasts each series independently. Use `forecastJoint` / `calibrateDependence` from `@agentix-e/timesfm-core` (also re-exported by `timesfm-node` and `timesfm-web`) for a residual dependence layer (no extra model download; couples marginals via copula/VAR) or supply an external Chronos-2 ONNX graph to `Chronos2Forecaster` in `@agentix-e/timesfm-node` for native cross-series attention and known-future covariates.
- **Chronos-2 model weights are not bundled**: `downloadChronos2Model` / `timesfm chronos2 setup` / `pnpm download:chronos2-model` fetch the external graph from the verified GitHub Release asset (`chronos2-latest/chronos-2-onnx.zip`) or the upstream Hugging Face export (`source: 'huggingface'`) with shared streaming SHA-256 + byte verification and sidecar-backed cache reuse.
- **Chronos-3 model weights are not bundled**: `pnpm export:chronos3` exports the Apache-2.0 weights locally to `models/chronos-3-tiny.onnx`; the exporter also supports `-mini` (46M), `-small` (156M), `-base` (473M, via a low-memory dynamo + external-data path) and `-large` (1.5B, exported in float16 and converted with `scripts/quantize-chronos3-onnx.py` to fp32 or per-channel int8 because a float32 export exceeds 8 GB RAM and ONNX Runtime CPU has no fp16 MatMul kernel; the Large fp16 graph needs the conversion step). Published sizes are also downloadable through `timesfm chronos3 setup --size <size>` (default `small`). The exported graph covers the univariate path with optional cross-learning groups (`group_ids`), but not text steering, aggregation heads or future covariates.
- **Toto-2.0 is export-only**: `pnpm export:toto2` and `pnpm benchmark:toto2` reproduce the ONNX parity checks and GIFT-Eval subset scores, and release assets are published under `toto2-<size>-latest`; no TypeScript runtime loader is shipped because Toto-2 313m trails Chronos-3 Small cross-learning on every accuracy-per-cost metric (see `docs/benchmark/GIFT-EVAL.md`).
- **Model families**: TimesFM 2.5 200M (FP32), Chronos-2 120M, Chronos-3 25M–1.5B and Toto-2.0 4M–313M (export-only). TimesFM 1.0 / 2.0 checkpoints and TimesFM-3 are not supported; TimesFM-3 is intentionally unsupported because its license restricts redistribution and use in this project.
- **No fine-tuning API**: All backends run in zero-shot mode. On-device fine-tuning or adapter-based adaptation is planned but not yet implemented.
- **Browser memory**: The 928.5 MB TimesFM 2.5 ONNX model (and the Chronos-2/Chronos-3 graphs, up to the 1.5B Large int8 graph) must fit in browser WASM memory (~4 GB limit). WebGPU improves throughput but requires Chrome 113+ / Edge 113+.

## Documentation & Reports

| Resource             | Description                                                                       | URL                                                                                                |
| -------------------- | --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| 📚 **API Docs**      | Full TypeDoc reference for all packages                                           | [agentix-e.github.io/timesfm-ts/api/](https://agentix-e.github.io/timesfm-ts/api/)                 |
| 📊 **Benchmark**     | Inference latency, throughput & accuracy reports (Node.js + WASM)                 | [agentix-e.github.io/timesfm-ts/benchmark/](https://agentix-e.github.io/timesfm-ts/benchmark/)     |
| 📈 **Coverage**      | Line, branch, function & statement coverage (≥95% on all covered source modules)  | [agentix-e.github.io/timesfm-ts/coverage/](https://agentix-e.github.io/timesfm-ts/coverage/)       |
| 📦 **npm (core)**    | `@agentix-e/timesfm-core`                                                         | [npmjs.com/package/@agentix-e/timesfm-core](https://www.npmjs.com/package/@agentix-e/timesfm-core) |
| 📦 **npm (node)**    | `@agentix-e/timesfm-node`                                                         | [npmjs.com/package/@agentix-e/timesfm-node](https://www.npmjs.com/package/@agentix-e/timesfm-node) |
| 📦 **npm (web)**     | `@agentix-e/timesfm-web`                                                          | [npmjs.com/package/@agentix-e/timesfm-web](https://www.npmjs.com/package/@agentix-e/timesfm-web)   |
| 📦 **npm (cli)**     | `@agentix-e/timesfm-cli`                                                          | [npmjs.com/package/@agentix-e/timesfm-cli](https://www.npmjs.com/package/@agentix-e/timesfm-cli)   |
| 🧭 **Orchestration** | Multi-model parallel runs, offline/LLM routing, ensembles, GIFT-Eval advisor flow | [`docs/ORCHESTRATION.md`](./docs/ORCHESTRATION.md)                                                 |

## System Requirements

| Component             | Minimum                 | Recommended                                  |
| --------------------- | ----------------------- | -------------------------------------------- |
| **OS**                | Linux / macOS / Windows | Linux (production)                           |
| **Node.js**           | ≥ 22.x                  | ≥ 22.x                                       |
| **RAM**               | 4 GB                    | 8 GB+                                        |
| **Disk (code)**       | 10 MB                   | —                                            |
| **Disk (model)**      | 2 GB                    | SSD                                          |
| **GPU** (optional)    | 2 GB VRAM               | 4 GB+ VRAM (CUDA)                            |
| **Python** (optional) | ≥ 3.10                  | Export only; Toto-2.0 requires Python ≥ 3.12 |

### Pre-install dependencies

| Usage method                           | Requires pre-install                                                                                                            |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| **npm install + auto model download**  | Node.js ≥ 22 only                                                                                                               |
| **Export TimesFM / Chronos-3 locally** | Python ≥ 3.10 + `pip install "timesfm[torch]" onnx onnxruntime torch` or `pip install "chronos-forecasting==3.0.0" torch numpy` |
| **Export Toto-2.0 locally**            | Python ≥ 3.12 + `pip install toto-2 torch onnx onnxruntime onnxscript numpy`                                                    |
| **Build from source**                  | Node.js ≥ 22 + pnpm ≥ 12                                                                                                        |

> `onnxruntime-node` includes prebuilt C++ native modules, supports Linux x64 / arm64, macOS x64 / arm64 (Apple Silicon), Windows x64. **No additional system packages required**.

## CLI Quick Reference

```bash
# Download model
timesfm setup                              # TimesFM 2.5 FP32 (858.8 MB zip → 928.5 MB ONNX); cache: ~/.cache/timesfm-ts/
timesfm setup -o ./models/my-model.onnx    # Custom path
timesfm setup -f                           # Force re-download
timesfm setup --source github              # GitHub Release asset (default)
timesfm setup --source custom --url https://mirror.internal/timesfm-onnx-2.5.zip

# Optional Chronos-2 backend model (448.3 MB zip → 478.5 MB ONNX)
timesfm chronos2 setup                     # auto: GitHub Release → Hugging Face fallback
timesfm chronos2 setup --source huggingface
timesfm chronos2 setup --source custom --url ./local/chronos-2.onnx
timesfm chronos2 setup -o ./models/chronos-2.onnx -f

# Optional Chronos-3 backend model (tiny | mini | small | base | large; default small)
timesfm chronos3 setup --size small        # 309.3 MB release zip
timesfm chronos3 setup --size large        # 1.26 GB zip → int8 CPU graph
timesfm chronos3 setup --source custom --url https://mirror.internal/chronos-3-large-onnx.zip

# Model info
timesfm info                               # Show model metadata + system info
timesfm info -m ./custom.onnx              # Custom model path

# Download with proxy (corporate / restricted networks)
# Option A: Standard environment variables (auto-detected)
export HTTPS_PROXY=http://proxy.company.com:8080
timesfm setup

# Option B: Explicit proxy with authentication
timesfm setup --proxy-url http://proxy.company.com:8080
timesfm setup --proxy-url http://proxy.company.com:8080 --proxy-username user
timesfm setup --proxy-url http://proxy:8080 --proxy-username user --proxy-password pass
# Password is also available from environment variable (more secure):
TIMESFM_PROXY_PASSWORD=pass timesfm setup --proxy-url http://proxy:8080 --proxy-username user
# Or via file for Docker/Kubernetes secrets:
TIMESFM_PROXY_PASSWORD_FILE=/run/secrets/proxy-password timesfm setup --proxy-url http://proxy:8080 --proxy-username user

# Option C: TIMESFM-specific environment variables
TIMESFM_PROXY_URL=http://proxy:8080 TIMESFM_PROXY_USERNAME=user TIMESFM_PROXY_PASSWORD=pass timesfm setup

# Forecast (model path priority)
timesfm forecast --horizon 24 data.csv                     # Auto: cache → download
timesfm forecast -m ./custom.onnx --horizon 24 data.csv    # Explicit path
TIMESFM_MODEL_PATH=./prod.onnx timesfm forecast --horizon 24 data.csv  # Environment variable

# Multi-model orchestration with offline routing
timesfm orchestrate --horizon 24 --models timesfm,chronos2,chronos3 \
  --metric wql --output forecasts.json data.csv
timesfm orchestrate --horizon 24 --models timesfm,chronos2 \
  --advisor learned --router-model router.json --learned-mode blend data.csv
timesfm orchestrate --horizon 24 --models timesfm,chronos2,chronos3 \
  --advisor agentic --agentic-gate 0.05 --agentic-max-steps 8 data.csv

# Model path resolution priority: ① --model ② $TIMESFM_MODEL_PATH ③ default cache ④ auto download
```

## License

This project is open source under [Apache 2.0](LICENSE).

### Relationship with Google TimesFM

- Google TimesFM ([google-research/timesfm](https://github.com/google-research/timesfm)) is licensed under **Apache 2.0**
- The TypeScript/Node.js code in this project is an **original implementation**, also released under Apache 2.0
- TimesFM pretrained model weights (downloaded from HuggingFace) follow Google's model license terms
- This project's `scripts/export-onnx.py` is used to help users export models, does not directly distribute model weights
- ONNX files in GitHub Releases are derivative works exported by users from HuggingFace

### License compatibility

| Component                            | License              | Description                                                                              |
| ------------------------------------ | -------------------- | ---------------------------------------------------------------------------------------- |
| timesfm-ts code                      | Apache 2.0           | Fully original                                                                           |
| TimesFM model weights                | Apache 2.0 (Google)  | HuggingFace hosted                                                                       |
| Chronos-2 model weights (optional)   | Apache 2.0 (Amazon)  | External ONNX export (release asset or Hugging Face); not bundled with npm packages      |
| Chronos-3 model weights (optional)   | Apache 2.0 (Amazon)  | Release assets (`chronos3-<size>-latest`) or local export; not bundled with npm packages |
| Toto-2.0 model weights (export-only) | Apache 2.0 (Datadog) | Release assets (`toto2-<size>-latest`) or local export; no TypeScript runtime loader     |
| GIFT-Eval / fev-bench / ProbTS       | See upstream repos   | External evaluation protocols only; no data bundled                                      |
| TiRex-2 (surveyed)                   | Apache 2.0 (NX-AI)   | Not bundled; only surveyed for ONNX portability (see `docs/benchmark/GIFT-EVAL.md`)      |
| ONNX Runtime                         | MIT (Microsoft)      | npm dependency                                                                           |
| ml-matrix                            | MIT                  | npm dependency                                                                           |
