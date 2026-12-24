# Architecture

> `timesfm-ts` — A multi-model TypeScript/Node.js time-series forecasting runtime: Google's TimesFM 2.5 (200M) plus native Chronos-2 (120M) and Chronos-3 (25M–1.5B) ONNX backends, ensembling, model orchestration and an evaluated Toto-2.0 export.

---

## High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    @agentix-e/timesfm-cli                         │
│  Commander-based CLI: setup / chronos2 / chronos3 / forecast /    │
│  orchestrate / info                                               │
└───────────────────────────────┬──────────────────────────────────┘
                                │ uses
┌───────────────────────────────▼──────────────────────────────────┐
│                    @agentix-e/timesfm-core                        │
│                                                                   │
│  ┌──────────┐  ┌──────────┐  ┌────────────┐  ┌────────────┐      │
│  │  Model   │  │  Config  │  │ Preprocess │  │Postprocess │      │
│  └────┬─────┘  └──────────┘  └─────┬──────┘  └─────┬──────┘      │
│       │                            │               │             │
│       ▼                            ▼               │             │
│  ┌────────────────────────────────────────┐        │             │
│  │  Decode Loop (prefill + AR decode)     │        │             │
│  │  uses IInferenceEngine (abstraction)   │        │             │
│  └────────────────────────────────────────┘        │             │
│                                                                   │
│  Runtime-agnostic capabilities (subpath exports):                 │
│  ┌──────────────┐ ┌───────────────┐ ┌────────────────┐            │
│  │ xreg/        │ │ hierarchical/ │ │ benchmarks/    │            │
│  │ Ridge + OHE  │ │ BU/OLS/WLS/   │ │ fev/GIFT/      │            │
│  │ covariates   │ │ MinT reconcile│ │ ProbTS runner  │            │
│  └──────────────┘ └───────────────┘ └────────────────┘            │
│  ┌──────────────────────────────┐                                 │
│  │ multivariate/                │                                 │
│  │ copula + Ridge VAR + joint   │                                 │
│  │ sampling + proper scoring    │                                 │
│  └──────────────────────────────┘                                 │
└───────────────┬────────────────────────────────┬─────────────────┘
                │ implements IInferenceEngine     │
┌───────────────▼──────────────────┐ ┌───────────▼─────────────────┐
│      @agentix-e/timesfm-node      │ │     @agentix-e/timesfm-web   │
│  TimesFMNodeEngine (onnxruntime-  │ │  TimesFMWebInferenceEngine   │
│  node; CPU/CUDA/DirectML)         │ │  (onnxruntime-web; WASM/     │
│  Chronos-2/Chronos-3 forecasters  │ │  WebGPU/WebGL)               │
│  + verified model downloaders     │ │  + Chronos-2/Chronos-3       │
│  + full core re-export            │ │  forecasters + full core     │
└──────────────────────────────────┘ └──────────────────────────────┘
```

The four-package layout keeps every backend-agnostic capability in
`@agentix-e/timesfm-core`; `@agentix-e/timesfm-node` and
`@agentix-e/timesfm-web` re-export the complete core API from their root
entries so users only need one runtime package.

---

## Component Design

### 1. TimesFMModel (Public API)

**File**: `packages/timesfm-core/src/model.ts`

The main entry point. Implements `ITimesFMModel` for testability and DI.

```typescript
// Lifecycle
model = TimesFMModel.fromPretrained({ modelPath, executionProvider });
model.compile(model.createForecastConfig({ maxContext: 512, maxHorizon: 256 })); // returns this
result = model.forecast(horizon, inputs);
result = model.forecastWithCovariates(params);
model.dispose();
```

**Design decisions**:

- **Private constructor + static factory**: Ensures async initialization is enforced
- **`compile()` returns `this`**: Enables method chaining
- **`createForecastConfig()` instance method**: Builds and validates a `ForecastConfig` against the descriptor loaded with that model (`this.modelConfig`) instead of the canonical TimesFM 2.5 defaults, so dynamic-sequence exports with non-default patch capacity are validated against their real capacity
- **`ITimesFMModel` interface**: Enables testable separation of concerns
- **`forecastWithCovariates()`**: Delegates statically to the built-in XReg engine in `packages/timesfm-core/src/xreg/`
- **`fromPretrained()`**: Dynamically imports `@agentix-e/timesfm-node` when no custom engine is supplied, keeping the native runtime optional for browser/custom-engine users

### 2. Preprocessor Pipeline

**File**: `packages/timesfm-core/src/preprocessor.ts`

Transforms raw time series into model-ready tensors:

```
Raw Series → [cleanSeries] → [pad/truncate] → [patch split] → [RevIN normalize] → [mask]
    │              │                │                  │                │
    │         NaN→interp     to maxContext      inputPatchLen     (x-μ)/σ per patch
    │         Inf→NaN
```

### 3. Decode Loop

**File**: `packages/timesfm-core/src/inference/decode-loop.ts`

Two-phase autoregressive decoding:

1. **Prefill**: Single forward pass on full context → extract last output patch
2. **AR Decode**: Autoregressively generate future patches, each feeding the last median prediction as the next input seed

Each AR sub-patch (128 outputs → 4 sub-patches of 32 values) is normalized with
the updated running statistics and appended to the full normalized token history.
Every decode step feeds the full history to `engine.forward()` — mirroring the
Python reference's KV-cache attention — so the ONNX graph stays stateless.
Dynamic-sequence exports accept the exact patch count up to their capacity;
fixed-shape exports use the trailing `exportedPatches` window.

### 4. Postprocessor Pipeline

**File**: `packages/timesfm-core/src/postprocessor.ts`

Applies `ForecastConfig` flags in order:

```
Step 1: Assemble forecast (last patch + AR outputs) → truncate to horizon
Step 2: Flip invariance → (f(x) - f(-x)) / 2 (forecast, spreads, and prefill/backcast)
Step 3: Continuous quantile head calibration
Step 4: Backcast extraction — first inputPatchLen steps of every non-final prefill patch, median (decodeIndex) in 1-D per series
Step 5: Combine [backcast | forecast] and fix quantile crossing → monotonic constraint
Step 6: Input normalization reversal → x·σ + μ
Step 7: Positive clamping → clamp ≥ 0 (only for all-non-negative inputs)
Step 8: Split into point, quantile, and backcast arrays
```

Output layout: `pointForecast[series][h]`, `quantileForecast[series][q][h]`
with `q = 0` mean and `q = 1..9` q10..q90 (`q = 5` is the median).

### 5. Node.js Inference Engine

**File**: `packages/timesfm-node/src/node-engine.ts`

Implements `IInferenceEngine` via `onnxruntime-node`:

- **Pluggable execution providers**: CPU / CUDA / DirectML
- **Concurrent batch inference**: `Promise.all` for parallel ONNX session calls
- **Dynamic & fixed-shape handling**: Dynamic-sequence exports (`dynamic_sequence: true`) receive the exact patch count up to capacity (`[1, P, 64]`, 512 patches in the current export); fixed-shape exports pad variable inputs to `exportedPatches` (16) with trailing zero-filled patches
- **Proper resource cleanup**: Calls `session.release()` on dispose

The `IInferenceEngine` interface in `@agentix-e/timesfm-core` keeps the core
ONNX-free, enabling:

- `@agentix-e/timesfm-node` — Node.js engine (onnxruntime-node)
- `@agentix-e/timesfm-web` — Browser engine (onnxruntime-web via WASM/WebGPU)

For implementing custom inference backends (React Native, Deno Deploy, etc.),
see the [Custom Engine Guide](CUSTOM-ENGINE.md).

### 6. Model Downloader (shared engine + TimesFM adapter)

**Files**: `packages/timesfm-core/src/downloader.ts` (shared engine),
`packages/timesfm-core/src/model-downloader.ts` (TimesFM 2.5 adapter),
`packages/timesfm-node/src/chronos2-downloader.ts` (Chronos-2 adapter),
`packages/timesfm-node/src/chronos3-downloader.ts` (Chronos-3 adapter for `tiny..large`).
Toto-2.0 is exported by `scripts/export-toto2-onnx.py` and benchmarked by
`scripts/benchmark-toto2-onnx.py`; it has no TypeScript downloader or runtime loader.

All three TypeScript downloaders use one transport engine:

- **Streaming download**: Node.js `fetch` reader → file `writeStream` (no full-model heap buffer) with backpressure handling, response-reader cancellation on failure, `Accept-Encoding: identity` and `Content-Length` verification only for identity bodies; supports pluggable model-specific error builders, retry budgets (transient network/5xx/408/429 only; 4xx and integrity mismatches fail fast) and progress throttling
- **Proxy support**: 3-tier cascade (`proxy` option → `TIMESFM_PROXY_*` including `PASSWORD_FILE` → `HTTPS_PROXY`/`HTTP_PROXY` with `NO_PROXY` exclusions supporting wildcards, leading dots, suffix hosts and bracketed IPv6). Uses the bundled `undici` `ProxyAgent` for real CONNECT tunneling, with an env-var fallback (all four proxy variables restored afterwards) when the agent cannot be constructed
- **Integrity**: SHA-256 (streamed during download or over the extracted ONNX) + optional exact byte length; integrity sidecar (`*.integrity.json`) caches verified checksum + size + mtime so 478–928 MB models are not re-hashed on every invocation
- **Cache management**: Platform-aware cache directory (`XDG_CACHE_HOME` → `~/.cache/timesfm-ts`), unique `.partial` staging files, private extraction directories and `replaceFile` atomic replacement (removes the destination first on Windows)
- **Cross-platform extraction**: Tries `unzip`, `7z`, and PowerShell `Expand-Archive` backends for release zips
- **Source selection**: `github` / `huggingface` / `custom` / `auto` via option, CLI flag or environment variable (`TIMESFM_DOWNLOAD_SOURCE`, `TIMESFM_CHRONOS2_DOWNLOAD_SOURCE`, `TIMESFM_CHRONOS3_DOWNLOAD_SOURCE`, `TIMESFM_CHRONOS3_MODEL_SIZE`)
- **Error hierarchy**: `ProxyAuthError` (HTTP 407), `DownloadError`, `ChecksumMismatchError`

### 7. XReg Engine

**Files**: `packages/timesfm-core/src/xreg/{xreg-engine.ts,one-hot-encoder.ts}` (`@agentix-e/timesfm-core/xreg`)

Exogenous covariate support with Ridge regression:

- **"xreg + timesfm"**: Fit covariates → forecast residuals with TimesFM → combine
- **"timesfm + xreg"**: Forecast with TimesFM → fit covariates on residuals (using backcast) → combine
- **Per-series target normalization**: Enabled by default (`normalizeXregTargetPerInput: true`)
- **Explicit horizon**: `CovariateForecastParams.horizon` validates dynamic covariate lengths (`context + horizon`) and bounds; when omitted, legacy inference semantics apply
- **OneHotEncoder**: Pure-TypeScript scikit-learn compatible encoder
- **Classical extrapolation**: Linear regression on static features plus Ridge/L2 penalties via `ml-matrix`

### 8. Web Inference Engine

**Files**: `packages/timesfm-web/src/{web-engine.ts,web-onnx.ts,chronos.ts}`, `packages/timesfm-core/src/{browser.ts,onnx-session.ts,chronos2.ts,chronos3.ts}`

Browser-compatible inference via onnxruntime-web:

- **Browser-safe core entry**: `@agentix-e/timesfm-core/browser` re-exports the full core API without Node-only modules (`node:fs`, `node:os`, `node:path`, downloaders) so `platform: browser` bundles never pull in Node built-ins. `@agentix-e/timesfm-web` re-exports this entry; descriptor/config helpers fall back gracefully (free memory via `navigator.deviceMemory` or `undefined`; descriptor reads throw an `ENOENT`-compatible error when no filesystem exists).
- **Pluggable backends**: WebGPU (fastest), WASM (universal), WebGL (legacy)
- **Automatic fallback**: Tries providers in order until one succeeds
- **Model loading**: Accepts URL strings (fetched) or pre-loaded ArrayBuffers
- **Implements `IInferenceEngine`**: Can be injected into `TimesFMModel.fromPretrained()` for browser use
- **Serialized session runs**: `forward()` and warm-up calls are chained through a per-engine promise queue because onnxruntime-web's WASM backend rejects concurrent `session.run()` calls on one session; this matters when `forceFlipInvariance` runs the main and mirrored decodes together.
- **CDN WASM**: Falls back to jsdelivr CDN using the runtime's own `ort.env.version` (overridable via the constructor's `cdnVersion`) so JS and WASM artifacts stay version-matched
- **Chronos-2/Chronos-3 in the browser**: the forecasters are engine-agnostic and live in `@agentix-e/timesfm-core/browser`; `web-onnx.ts` loads graphs with onnxruntime-web (same provider fallback and WASM configuration as the TimesFM engine, serialized `session.run()`), and `createChronos2Forecaster` / `createChronos3Forecaster` in `chronos.ts` return the same forecaster classes used by Node.js.
- **Real-browser E2E**: `packages/timesfm-web/test-e2e/browser-e2e.test.ts` (config `vitest.e2e.config.ts`, `pnpm test:e2e`) bundles the built packages with esbuild for `platform: browser`, serves them with COOP/COEP headers, and drives headless Chromium. A deterministic tiny ONNX fixture verifies the full preprocessing → tokenization → ONNX → postprocessing pipeline with exact numeric assertions, cross-patch autoregressive decoding, determinism, buffer preloading with progress events, provider fallback and structured `InferenceError`s; deterministic Chronos-2/Chronos-3 fixtures verify browser joint inference, the Chronos-3 enhancement pipeline (symmetric averaging, upsampling, quantile spread) and trend differencing; a synthetic multi-model test trains a `LearnedRouterModel`, round-trips it through JSON and runs `orchestrateForecasts` with rolling-origin backtest evidence to verify the orchestration and learned-router surface inside the browser bundle; `TIMESFM_WEB_E2E_MODEL` enables the full 928.5 MB model test.

### 9. Hierarchical Reconciliation Engine

**Files**: `packages/timesfm-core/src/hierarchical/*` (`@agentix-e/timesfm-core/hierarchical`)

Hierarchical time series reconciliation with multiple strategies:

| File                | Description                                                      |
| ------------------- | ---------------------------------------------------------------- |
| `reconciliation.ts` | Optimal reconciliation (bottom-up, OLS, WLS, MinT)               |
| `summing-matrix.ts` | Summing matrix S construction for hierarchy definition           |
| `hierarchical.ts`   | Orchestration engine (`reconcileForecast`) managing the pipeline |
| `types.ts`          | Type definitions for hierarchical structures                     |

### 10. Multivariate Dependence Layer

**Files**: `packages/timesfm-core/src/multivariate/*` (`@agentix-e/timesfm-core/multivariate`)

TimesFM 2.5 is univariate. This module keeps TimesFM as the marginal
forecaster and models the dependence of its residuals:

1. `calibrateDependence()` runs a single batched forecast call over rolling
   origins and builds a residual tensor `[origin][horizon][variate]`.
2. `fitDependenceModel()` converts residuals to per-variate mid-rank uniform
   pseudo-observations and normal scores, then fits either a Gaussian /
   Student-t copula (OAS-shrunk correlation, profile-likelihood df) with an
   AR(1) horizon factor, or a BIC-selected Ridge VAR(p) with companion-matrix
   spectral-radius stabilisation.
3. `serializeDependenceModel()` / `deserializeDependenceModel()` round-trip the
   validated JSON model (`version: 1`).
4. `forecastJoint()` runs marginal forecasts (optionally through XReg with an
   explicit horizon), draws deterministic joint paths (`SeededRandom`,
   Box-Muller, Marsaglia-Tsang) and maps them through
   `inverseMarginalQuantile` over q10..q90.
5. `aggregateSampleQuantiles()`, `eventProbability()` and
   `evaluateJointForecast()` provide downstream aggregate/event outputs and
   proper scoring rules (Energy Score, Variogram Score, interval coverage).

### 11. Benchmark Protocol Adapters and Runner

**Files**: `packages/timesfm-core/src/benchmarks/*` (`@agentix-e/timesfm-core/benchmarks`)

| File           | Responsibility                                                                                                                                                                                                 |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `types.ts`     | `CanonicalEpisode`, task/window configs, protocol metric result types                                                                                                                                          |
| `loaders.ts`   | `loadFevEpisodes`, `loadGiftEvalEpisodes`, `loadProbtsEpisodes`, `parseExportRecords`, `resolveCutoffs`, `validateEpisode`                                                                                     |
| `metrics.ts`   | `fevMetrics`, `giftEvalMetrics`, `probtsCombinedMetrics`, `bootstrapCI`, GIFT CSV formatting                                                                                                                   |
| `runner.ts`    | `evaluateEpisode`, `evaluateSuite`, `SUMMARY_EXTRACTORS`                                                                                                                                                       |
| `accuracy.ts`  | `buildAccuracyEpisodes`, `baselineForecast`, `scoreAccuracyForecast`, `evaluateAccuracySuite` — rolling-origin accuracy suite with naive/seasonal-naive/mean baselines                                         |
| `gift-eval.ts` | `scoreGiftEvalWindow`, `summarizeGiftEval`, `compareGiftEvalScores`, `geometricMean`, `giftEvalBaselineForecast`, `truncateGiftEvalContext` — GIFT-Eval/fev metric definitions and paired head-to-head helpers |

Episode windows are strictly causal: `history` precedes each cutoff and
`future` holds held-out observations. The runner calibrates the dependence
layer for each episode using rolling origins inside `history` only, generates
joint samples over the full history, scores them with joint proper scoring
rules and the benchmark-specific marginal metrics, and optionally aggregates
variates with custom weights. Suite results include deterministic bootstrap
confidence intervals per metric.

`accuracy.ts` adds a univariate rolling-origin suite for accuracy regression gating. It builds episodes from raw series with the same cutoff rules (`resolveCutoffs`), scores the model and classical baselines (`naive`, `seasonal-naive`, `mean`) with `giftEvalMetrics` on identical windows, and reports per-method means plus model/baseline ratios (`mae_vs_naive`, `wql_vs_naive`, …) and empirical 80% interval coverage. Baseline quantile paths are the baseline point forecast plus empirical quantiles of its in-sample one-step residuals; no future values are used. `scripts/accuracy-benchmark.mts` runs the bundled monthly/daily/hourly suites and deterministic fixtures in CI with a `--check` gate (`mae_vs_naive < 1`, `wql_vs_naive < 1`, `mase < 1`, coverage `0.70..0.95`).

`gift-eval.ts` implements the leaderboard metric surface on raw parquet windows: seasonality is resolved from the frequency via GluonTS rules when not overridden, MASE/WQL/MAE/RMSE/80%-coverage are computed per window with NaN labels masked, forecasts must be finite, and `compareGiftEvalScores` computes paired geometric-mean ratios and win/tie/loss counts. `scripts/prepare-gift-eval-subset.py` builds a deterministic SHA-1-ranked subset of `Salesforce/GiftEvalParquet` windows, and `scripts/gift-eval-benchmark.mts` (`pnpm benchmark:gift-eval`) runs TimesFM 2.5, Chronos-2 and Chronos-3 (Tiny canonical; Mini/Small selectable and repeatable with `--chronos3-model`) on identical windows across all 97 official configurations (horizons up to 900 steps) with per-window error isolation, incremental forecast caching per model, per-domain/per-term aggregation, paired head-to-head blocks and label-free ensemble combinations, writing the JSON/Markdown head-to-head report (`docs/benchmark/gift-eval-head-to-head.*`, methodology in `docs/benchmark/GIFT-EVAL.md`). `benchmarks/gift-eval-configs.ts` provides the frozen 97-configuration catalogue (domain, frequency, term, variates) and lookup helpers; `prepare-gift-eval-subset.py` supports local directory layouts and streamed remote extraction (`--remote-base-url`) so 13 GB of parquet files never need to fit on disk.

### 12. Chronos-2 and Chronos-3 Backends and Model Downloader

**Files**: `packages/timesfm-core/src/{onnx-session.ts,chronos2.ts,chronos3.ts}`, `packages/timesfm-node/src/{chronos2.ts,chronos2-downloader.ts,chronos3.ts,chronos3-downloader.ts}`, `packages/timesfm-web/src/{web-onnx.ts,chronos.ts}`, `scripts/{export-chronos3-onnx.py,quantize-chronos3-onnx.py,export-toto2-onnx.py,benchmark-toto2-onnx.py}`

An optional native multivariate backend wrapping a dynamic Chronos-2 ONNX
graph (`quantile_preds [B,21,H]`). Targets and covariates are rows of one
batch; rows with equal `group_ids` share group attention. Missing context and
unknown future values are encoded as `NaN` with mask `0`. Horizons are padded
to the 16-step output patch size, and the context window is rounded up to a
multiple of the patch size with NaN left-padding (mask `0`) so the graph's
reshape nodes receive a valid patch-aligned tensor while the latest
observation stays right-aligned. The forecaster validates the graph contract,
interpolates standard q10..q90 from the 21 native quantiles, integrates the
mean, enforces monotone quantiles and wraps session errors in `InferenceError`.

`chronos2-downloader.ts` builds on the shared engine in
`packages/timesfm-core/src/downloader.ts`. The default `auto` source fetches the
verified GitHub Release asset `chronos2-latest/chronos-2-onnx.zip` and falls back
to the pinned upstream `OpenSTEF/chronos-2-onnx` revision
(`aaef5a553dbbf6e94c3427c2c6bdd7280ede495c`) on transport errors; `github`,
`huggingface` and `custom` (explicit URL) are also selectable via option, CLI flag
or `TIMESFM_CHRONOS2_DOWNLOAD_SOURCE`. Each attempt downloads to a unique
`.partial` file and extracts into a private `mkdtemp` staging directory; the
extracted graph is verified against the packaged descriptor and the pinned
SHA-256 + byte count (checksum/size mismatches fail fast), then atomically moved
into place with `replaceFile` before the descriptor is copied. Verified caches
are tracked with an integrity sidecar and re-downloaded when tampered with. `scripts/download-chronos2-model.mts`
(`pnpm download:chronos2-model`) and `timesfm chronos2 setup` expose the same flow
on the command line; `.github/workflows/chronos2-model-release.yml` packages and
publishes the release asset, and CI caches the verified file.

**Chronos-3** (`chronos3.ts`) wraps a dynamic-batch fp32 export of the
Apache-2.0 `amazon/chronos-3-*` univariate path (`context [B,T]`,
`future_covariates [B,H]`, `group_ids [B]` → `quantile_preds [B,103,H]`, with
`T`/`H` multiples of 16). Distinct row group ids reproduce independent
forecasts; identical ids enable cross-learning group attention across series
(`crossLearning: true`, batches up to 128, grouped by rolling-window index).
The legacy two-input graph remains supported (cross-learning disabled). The
exporter (`scripts/export-chronos3-onnx.py`) patches only export-hostile
constructs (masked sums instead of nanmean, log-form arcsinh, reshape instead
of unfold, bitwise boolean masks, runtime quantile cummax) and derives
`num_output_patches` from the future-covariate length. The forecaster left-pads
context with NaN to a patch multiple, applies the official pipeline's
inference-time enhancements on top of the graph (negation-symmetric averaging
with symmetric-level flip, trend differencing with linear-R²/running-total
detection and cumulative-spread reconstruction; for cross-learning the
differenced pass runs on the trending rows only, matching the official
pipeline, 4× context upsampling for histories ≤1024 averaged back to the
original horizon, non-negativity clipping, half-to-even integer snapping,
all-NaN zero fallback), enforces monotone native quantiles, maps the
standard q10..q90 levels and integrates the mean across all 103 native levels.
Each enhancement is independently configurable via `Chronos3Options`. The
forecasters are engine-agnostic: `packages/timesfm-node/src/chronos*.ts` add
`onnxruntime-node` loaders while `packages/timesfm-web/src/chronos.ts` adds
`onnxruntime-web` equivalents for browser execution.
The exporter and loader are size-agnostic; Tiny (25M), Mini (46M), Small
(156M), Base (473M, low-memory dynamo export) and Large (1.5B) all run on CPU
with the same code path. A float32 export of Large exceeds 8 GB RAM (the
checkpoint is ~6 GB in fp32), so `scripts/export-chronos3-onnx.py --dtype float16` writes a 31 MiB
fp16 graph + 2.90 GB external data and `scripts/quantize-chronos3-onnx.py`
streams it to fp32 or per-output-channel int8 (`DynamicQuantizeLinear` +
`MatMulInteger`; 31 MiB + 1.52 GB, 0.34 s per 2048-step CPU row, 0.45% weight
error); `--fp32-only` is exact (Tiny max abs diff 0.0). Large int8
cross-learning reaches normMASE 0.6237 / WQL 0.1749 / MAE 145.89 with 8-row
batches; Small cross-learning (0.6153) remains the best CPU point and Small
with matched 8-row batches scores 0.6197. `docs/benchmark/GIFT-EVAL.md`
tabulates the measured size scaling.
Chronos-3 packages are published as `chronos3-<size>-<commit>` plus the rolling
`chronos3-<size>-latest` release (`chronos-3-<size>-onnx.zip`); the downloader
verifies the packaged descriptor, optional external-data file and caller
checksum before atomically caching the graph.
Toto-2.0 (4M/22M/313M, Apache-2.0) is exported to a dynamic univariate ONNX
graph (`target`, `target_mask`, `series_ids`, `future_placeholder` →
`quantiles [9,B,1,H]`, patch size 32), verified against PyTorch on CPU and
scored on the GIFT-Eval subset (313m at 4096 context: normMASE 0.6415 / WQL
0.1803 / MAE 150.96, behind Chronos-3 Small cross-learning 0.6153 / 0.1725 /
142.70); release assets are published as `toto2-<size>-<commit>` /
`toto2-<size>-latest`, but no TypeScript runtime loader is shipped.
TimesFM-3 is intentionally not integrated due to license restrictions.

### 13. Validation, Deterministic Output, Forecaster Lifecycle and Error Taxonomy

**Files**: `packages/timesfm-core/src/{validation.ts,deterministic.ts,forecaster.ts,errors.ts}`

| File               | Responsibility                                                                                                  |
| ------------------ | --------------------------------------------------------------------------------------------------------------- |
| `validation.ts`    | `validateForecastRequest` / `assertForecastable` / `forecastValidationError` — input, context and horizon gates |
| `deterministic.ts` | `roundDeterministic`, `roundForecastOutput`, `canonicalizeValue`, `serializeForecast`, `forecastFingerprint`    |
| `forecaster.ts`    | `TimesFMForecaster` / `createTimesfmForecaster` — lifecycle, seed defaults, rounded outputs, ordered batches    |
| `errors.ts`        | `ERROR_CODES`, `TimesFMError` subclasses, `isTimesFMError`                                                      |

**Validation**: `TimesFMModel.forecast()`, `forecastBatch()` and the forecaster call `assertForecastable({ horizon, inputs }, { maxHorizon })` before inference. `validateForecastRequest()` returns every issue with a stable code and optional `seriesIndex`; `assertForecastable()` throws the first issue as `InvalidHorizonError`, `HorizonExceededError` or `InvalidContextError`. Options add `minContextLength` (default 1) and `minContextPerHorizon` (default 0; recommended 4) without changing short-series padding semantics.

**Determinism**: univariate inference is deterministic for identical inputs and session settings. `ModelLoadOptions.deterministic` defaults the Node engine's `intraOpNumThreads` to 1 unless explicitly overridden. `roundForecastOutput()` rounds point/quantile/backcast/xreg arrays and normalises `-0`; `canonicalizeValue()` recursively sorts keys, converts typed arrays, drops `undefined` properties and excludes wall-clock metadata (`DEFAULT_WALL_CLOCK_FIELDS`) unless disabled; `serializeForecast()` returns canonical JSON; `forecastFingerprint()` hashes it with 32-bit FNV-1a (8 hex chars). The JSON contains only output fields, so identical inputs/settings yield byte-identical output across processes.

**Forecaster lifecycle**: `createTimesfmForecaster({ model, seed, deterministic, roundDigits, minContextLength, minContextPerHorizon, ownsModel, defaultForecastOptions })` wraps a loaded model without owning its ONNX session by default. `forecast()` merges default/per-call options, validates, calls the model and applies deterministic rounding; `forecastBatch()` validates all series up front and executes sequentially in input order; `forecastWithCovariates()` validates against the explicit horizon or only the minimum context gate; `forecastJoint()` injects the forecaster seed when omitted; `serialize()` applies forecaster rounding defaults with wall-clock exclusion; `dispose()` marks the wrapper disposed (subsequent calls throw `ForecasterDisposedError`) and disposes the model only when `ownsModel` is true.

**Lazy-load contract**: `TimesFMModel.fromPretrained()` dynamically imports `@agentix-e/timesfm-node` only when no `options.engine` is supplied. A missing optional package is reported as `RuntimeUnavailableError` (`ERR_RUNTIME_UNAVAILABLE`), while engine construction/load errors propagate unchanged. `TimesFMNodeEngine.load()` rejects empty/missing files with `ModelNotFoundError` before creating an ONNX session. `ERROR_CODES` and the typed hierarchy (`ModelNotCompiledError`, `ModelNotFoundError`, `RuntimeUnavailableError`, `ConfigValidationError`, `InvalidHorizonError`, `HorizonExceededError`, `InvalidContextError`, `ForecasterDisposedError`, `DownloadError`, `ProxyAuthError`, `ChecksumMismatchError`, `InferenceError`, `HierarchyValidationError`, `CovariateError`, `LlmAdvisorError`) are exported from the package root; `isTimesFMError()` also recognises cross-realm errors carrying an `ERR_*` code.

### 14. Forecast Ensembling and Agentic Forecast Advisor

**Files**: `packages/timesfm-core/src/{ensemble.ts,forecast-advisor.ts,orchestration.ts,learned-router.ts}`

Statistical layer for combining probabilistic forecasts from multiple backends
(e.g. the shipped TimesFM 2.5 and Chronos-2 ONNX models):

- `normalizeEnsembleWeights()` validates finite non-negative weights with positive sum and normalizes them to 1.
- `combineQuantileForecasts()` performs weighted quantile averaging (Vincentization) over the point path and every quantile path (q10..q90). Inputs must share horizon and quantile-path count; non-finite contributions are skipped position-by-position and finite weights renormalized, returning `NaN` only when no contributor is finite.
- `AdaptiveEnsemble` implements the online Hedge update `w_i <- w_i * exp(-eta * loss_i)` (log-domain, max-shift stabilized) with an optional `minWeight` floor (must satisfy `0 <= minWeight < 1/count`), custom initial weights and `reset()`.

`scripts/gift-eval-benchmark.mts` scores `ensemble-equal`, `ensemble-adaptive`
and sweeps fixed weights and `(eta, minWeight)` grids over the paired GIFT-Eval
windows (with `--forecast-cache` to persist per-window forecasts), and reports
paired bootstrap confidence intervals. On the 940-window subset (official
config-level WQL, macro over configs) equal-weight TimesFM 2.5 + Chronos-2
blending reaches WQL **0.1822** and normalized MASE **0.6580** versus 0.1913 /
0.6765 (TimesFM 2.5) and 0.1799 / 0.6621 (Chronos-2); the paired bootstrap
geometric-mean WQL ratio versus TimesFM 2.5 is 0.9715 [0.9605, 0.9837].
Chronos-3 cross-learning group attention (`crossLearning: true`, dynamic-batch
`group_ids` export) lifts Tiny to 0.6520 / 0.1798, Mini to 0.6398 / 0.1756
and Small to **0.6153** / **0.1725**, the best CPU result (Base 0.6492;
native-context cross-learning Small is 0.6164, so 2048 with cross-learning
remains canonical; Large int8 with 8-row batches reaches 0.6237 / 0.1749 and
Small with the same 8-row batches 0.6197).

`forecast-advisor.ts` turns the measured ablations into reusable, data-driven
planning helpers: `profileSeries(history, frequency, horizon)` computes length,
missing fraction, GluonTS seasonality, OLS trend R²/score, volatility and
seasonal autocorrelation from the observed history only;
`memoryAwareBatchSize(contextLength, maxBatchSize, patchBudget, patchSize)`
computes the rows that fit the rows × padded-patches² budget;
`recommendForecastPlan(profile, capabilities, options)` maps a profile and
model capabilities (`nativeContext`, `hasCrossLearning`, `maxBatchSize`) onto
`{contextCap, crossLearning, trendDifferencing, batchSize, rationale}` using
the measured rules (shared 2048 cap with cross-learning, native context for
independent long histories, automatic daily-or-coarser trend differencing,
memory-aware batches) and throws `ConfigValidationError` for unsupported
requests; `isDailyOrCoarserFrequency` mirrors the official frequency rule.
`FeatureGatedCombiner` implements a numerically stable softmax feature gate
`w_k(x) = softmax(bias_k + Σ_f coefficients[k][f] · x_f)` over
`combineQuantileForecasts` with strict shape/finiteness validation; the
library ships no pre-fitted weights because leave-one-config-out validation on
the subset degraded macro WQL from 0.1725 (Small) to 0.1746 (in-sample
0.1706). The same study found that causal Hedge (best WQL 0.1737), per-config
weight oracles (0.1705–0.1721) and the 0.1-step global grid oracle (0.1725,
optimum at the Small vertex) do not beat Small cross-learning; see
`docs/benchmark/GIFT-EVAL.md`.

`orchestration.ts` turns that study into a configurable multi-model workflow
(also exported from the browser-safe entry): `runParallelOrchestration` runs
any named `OrchestrationModel` adapters over the same series with a bounded
worker pool, per-job error isolation, deterministic ordering, forecast cache
keyed by `model\0seriesId`, and per-model GIFT-Eval metric summaries;
`buildAdvisorInput` condenses a run into aggregate per-group evidence (mean
`SeriesProfile` plus per-model metric summaries, no raw observations);
`heuristicAdvisorPlan` selects the lowest-loss model per group with a
runner-up-margin confidence or emits top-K scale-free softmax ensemble weights
when `policy: 'blend'` is requested (on the 97-configuration 50-window
validation/holdout split the best fixed model holds out at 0.6815 normMASE /
0.0683 WQL / 764.63 MAE, selection reaches 0.6819, and the softmax blend
0.6821 with lower WQL 0.0678 at higher MAE 791.33; the earlier 10-window split
had 0.6537 vs 0.6560 for Small); `createRollingOriginSeries`
cuts causal rolling-origin windows from each history tail and
`orchestrateForecasts({ backtest })` uses them as evidence for unlabeled
series; `orchestrateForecasts` accepts any
`ForecastAdvisor` implementation (`createForecastAdvisor` adapts a plain
function, and `AdvisorPlan.source` records `'custom'` for host-supplied plans);
`LlmForecastAdvisor` implements that contract over a provider-agnostic
`AdvisorLlmClient` with optional `buildPrompt` and `parsePlan` hooks (and an
OpenAI-compatible `createOpenAiCompatibleAdvisorClient`
that sends `{model, messages, temperature: 0, stream: false,
response_format: {type: 'json_object'}}` to `${baseUrl}/chat/completions`,
reads `TIMESFM_LLM_BASE_URL`/`TIMESFM_LLM_MODEL`/`TIMESFM_LLM_API_KEY`, keeps
the API key in the `Authorization` header only and never in errors);
`parseAdvisorPlan` strictly validates modes, group/model names, duplicate
decisions, non-negative normalized weights and bounded confidence/rationale;
`applyAdvisorPlan` selects models or blends weighted quantiles via
`combineQuantileForecasts`, skipping failed known members and renormalizing
the remaining weights while recording per-series choices and errors; and
`scoreOrchestrationForecasts` / `normalizedMaseForForecasts` evaluate the
recommended forecasts against the seasonal-naive baseline with the GIFT-Eval
geometric normMASE. `orchestrateForecasts` chains run → evidence → plan →
application. Every failure falls back to the deterministic heuristic unless
`allowFallback: false`; `LlmAdvisorError` (`ERR_LLM_ADVISOR`) covers missing
configuration, transport errors, timeouts, invalid JSON and schema
violations. `docs/ORCHESTRATION.md` documents semantics, security and
deployment (plans store only models/weights and can be applied to new series
by group id); `scripts/benchmark-advisor.mts` evaluates best-fixed,
heuristic selection, heuristic softmax blend, the learned router and optional
LLM plans on a validation/holdout window split using cached benchmark
forecasts.

`agentic.ts` adds a bounded tool-using advisor: `AgenticAdvisor` implements
`ForecastAdvisor` over an injectable `AgentTool` registry
(`model_overview`, `list_groups`, `group_metrics`, `bootstrap_margins`,
`evaluate_candidate`), a reserved `submit_plan` action and a per-step audit
`trace`; `createAgentPlanEvaluator` simulates candidate plans on the
validation/backtest run only (never the target horizon),
`buildAgentWindowLosses` / `buildAgentEvidence` attach per-window losses and
`AdvisorRecommendContext` carries the validation run from
`orchestrateForecasts({ backtest })`. `createDeterministicAgentPolicy` runs
the loop offline on CPU, while `createLlmAgentPolicy` reuses any
`AdvisorLlmClient` for a ReAct policy returning one JSON
`{"tool","arguments"}` action per turn. Failures fall back to the heuristic
plan or raise `AgenticAdvisorError` (`ERR_AGENTIC_ADVISOR`) with
`allowFallback: false`. On the 97-configuration 50-window split the
deterministic agent reproduces the heuristic selection on both objectives
(WQL 0.0685 / 0.6885 / 767.34; MASE 0.0691 / 0.6819 / 767.34) with an 8-step
trace; `scripts/benchmark-gate-stability.mts` complements it with a
multi-split confidence-gate stability study (default `minConfidence: 0`).

`learned-router.ts` adds the dependency-free learned router:
`extractRouterFeatures` builds a `48 + 3K`-length label-free vector (18 series
statistics, 8 regime-shift statistics, 5 context features, 3 profile features,
6 forecast-agreement features and `5 + 3K` group-evidence features);
`fitLearnedRouter` fits one ridge regression per model by closed-form Cholesky
solve on log losses relative to the per-window median;
`LearnedRouterModel` exposes `predict`, `choose`, `weights` (top-K softmax) and
validated `toJSON`/`fromJSON`; `buildLearnedRouterSamples` (in
`orchestration.ts`) builds leave-one-out training samples from a labeled run
and `buildAdvisorSeriesEvidence` builds per-series evidence from external group
metrics; `LearnedRouterAdvisor` implements `ForecastAdvisor` with per-series
`select`/`blend` decisions (`source: 'learned'`), heuristic fallback and
series → group → global decision precedence in `resolveAdvisorDecision`. No
pre-fitted weights are shipped: on the 97-configuration 50-window holdout the
built-in ridge router reaches 0.6811 / 0.0707 / 851.52 (WQL objective) and
0.6843 / 0.0736 / 933.61 (MASE objective), behind the best fixed Small model
(0.6815 / 0.0683 / 764.63).

---

## Data Flow

```
User Data (Float32Array[])
    │
    ▼
[Model.forecast()]
    │
    ├─→ [preprocess()]
    │       ├─ cleanSeries (NaN handling)
    │       ├─ leftPad / truncate → maxContext
    │       ├─ patch split → [B, P, inputPatchLen]
    │       ├─ running stats → μ, σ per patch
    │       └─ RevIN normalize → (x-μ)/σ
    │
    ├─→ [decode()]
    │       ├─ Prefill: engine.forward() → outputTimeSeries
    │       ├─ RevIN denormalize
    │       └─ AR loop: self-feed median → engine.forward()
    │
    ├─→ [flip decode] (if forceFlipInvariance)
    │       └─ Same as above on negated inputs
    │
    └─→ [postProcess()]
            ├─ Assemble full forecast
            ├─ Flip invariance: (f(x)-f(-x))/2
            ├─ Continuous quantile head
            ├─ Quantile crossing fix
            ├─ Reverse normalization
            ├─ Positive clamping (conditional)
            └─ Split → { pointForecast, quantileForecast }
```

---

## Type System

```
ForecastConfig   — mutable config (validated by compile())
ModelConfig      — frozen, read-only (TIMESFM_25_CONFIG singleton)
ForecastOutput   — { pointForecast, quantileForecast, backcast? }
CanonicalEpisode — strictly causal benchmark episode used by all adapters
ITimesFMModel    — public interface for dependency injection
IInferenceEngine — pluggable backend (ONNX)
TimesFMForecaster — lifecycle-managed deterministic wrapper
TimesFMError     — typed error base with stable machine-readable code
```

---

## Key Design Principles

1. **Functional core, imperative shell**: All utility functions are pure; only `TimesFMModel` manages state
2. **Interface-based abstraction**: `IInferenceEngine` decouples the model from ONNX Runtime
3. **Self-describing models**: `model-descriptor.json` is the single source of truth for architecture constants — `fromPretrained()` resolves `ModelConfig` via `resolveModelConfig()` from the descriptor, falling back to `TIMESFM_25_CONFIG` only when no descriptor is present
4. **Minimal dependencies**: `@agentix-e/timesfm-core` has a single runtime dependency (`ml-matrix` for regression/reconciliation math); ONNX Runtime is confined to the runtime packages
5. **Python parity**: Every source file cites the corresponding Python source for cross-verification
6. **Progressive disclosure**: Public API exports both high-level (`TimesFMModel`) and advanced (`decode`, `preprocess`, `revin`, protocol adapters) APIs
7. **Four packages, one API surface**: Node.js and Web packages re-export core; capabilities are reachable via root entries and explicit subpaths
8. **Deterministic, documented contracts**: validation gates, output rounding/canonicalization, lifecycle disposal and stable error codes are explicit public APIs rather than implicit host assumptions

---

## Package Sizes

| Package                   | Code Size | Dependencies                                                                                    |
| ------------------------- | --------- | ----------------------------------------------------------------------------------------------- |
| `@agentix-e/timesfm-core` | ~150 KB   | `ml-matrix` (only runtime dependency)                                                           |
| `@agentix-e/timesfm-node` | ~30 KB    | `@agentix-e/timesfm-core`, `onnxruntime-node`                                                   |
| `@agentix-e/timesfm-web`  | ~10 KB    | `@agentix-e/timesfm-core`, `onnxruntime-web` (peer)                                             |
| `@agentix-e/timesfm-cli`  | ~15 KB    | `@agentix-e/timesfm-core`, `@agentix-e/timesfm-node`, `commander`, `csv-parse`, `csv-stringify` |

Model weights are downloaded separately from GitHub Releases and verified by
SHA-256: TimesFM 2.5 ONNX (928.5 MB; 858.8 MB zip, FP32 only), Chronos-2 ONNX
(478.5 MB; 448.3 MB zip, Hugging Face fallback) and Chronos-3 ONNX packages
(43.4 MB–1.26 GB zips for tiny..large; Large is an int8 CPU graph). Toto-2.0
export packages (22.1 MB–1.21 GB zips) are published for offline evaluation.
