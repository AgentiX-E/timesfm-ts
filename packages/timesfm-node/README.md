# @agentix-e/timesfm-node

Node.js ONNX Runtime inference engine for TimesFM, Chronos-2 and Chronos-3 — complete Node.js toolkit re-exporting all core capabilities.

[![npm](https://img.shields.io/npm/v/@agentix-e/timesfm-node?color=blue)](https://www.npmjs.com/package/@agentix-e/timesfm-node)
[![API Docs](https://img.shields.io/badge/docs-TypeDoc-blue)](https://agentix-e.github.io/timesfm-ts/api/classes/timesfm_node.TimesFMNodeEngine.html)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](../../LICENSE)

📚 [API Documentation](https://agentix-e.github.io/timesfm-ts/api/classes/timesfm_node.TimesFMNodeEngine.html) · 📊 [Benchmark](https://agentix-e.github.io/timesfm-ts/benchmark/) · 📈 [Coverage](https://agentix-e.github.io/timesfm-ts/coverage/) · 💻 [Source](https://github.com/AgentiX-E/timesfm-ts)

## Overview

`@agentix-e/timesfm-node` provides the default Node.js inference engine for TimesFM
and the native Chronos-2 and Chronos-3 ONNX backends (Chronos-3 sizes `tiny`,
`mini`, `small`, `base` and `large`; model weights are not bundled with the npm
package). It implements the `IInferenceEngine`
interface from `@agentix-e/timesfm-core` using
[onnxruntime-node](https://www.npmjs.com/package/onnxruntime-node), and re-exports
the **entire** core API from its root entry (`export * from '@agentix-e/timesfm-core'`),
so Node.js applications only need a single dependency for forecasting, XReg
covariates, hierarchical reconciliation, multivariate dependence forecasting and
benchmark protocol adapters.

This package is **lazily** loaded by `TimesFMModel.fromPretrained()` only when no
custom engine is provided; `@agentix-e/timesfm-core` has no hard dependency on it.
If the package is absent, core stays fully usable and the dynamic call rejects
with `RuntimeUnavailableError` (`code: 'ERR_RUNTIME_UNAVAILABLE'`). Browser users
who inject `TimesFMWebInferenceEngine` (from `@agentix-e/timesfm-web`) never
install this package or the native ONNX Runtime addon. `TimesFMNodeEngine.load()`
rejects empty or missing model paths with `ModelNotFoundError` before creating a
session. Pass `deterministic: true` to `fromPretrained()` (or
`intraOpNumThreads: 1` directly) to pin single-thread deterministic execution.

```bash
npm install @agentix-e/timesfm-node
```

## Usage

```typescript
import { TimesFMModel, createForecastConfig } from '@agentix-e/timesfm-core';
// The model automatically loads timesfm-node when no engine is provided
const model = await TimesFMModel.fromPretrained({
  modelPath: './timesfm-2.5.onnx',
});
```

**Explicit engine creation:**

```typescript
import { TimesFMNodeEngine, createDefaultEngine } from '@agentix-e/timesfm-node';

// Option A: Direct construction
const engine = new TimesFMNodeEngine(TIMESFM_25_CONFIG, {
  executionProvider: 'cpu', // 'cpu' | 'cuda' | 'dml'
  intraOpNumThreads: 4,
});

// Option B: Factory (used internally by TimesFMModel)
const engine = createDefaultEngine(config, { executionProvider: 'cpu' });

const model = await TimesFMModel.fromPretrained({
  modelPath: './timesfm-2.5.onnx',
  engine,
});
```

## Exports

| Export                                                                                                                                                                                                                                     | Description                                                                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------- | ---- | ----- | ---- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `TimesFMNodeEngine`, `createDefaultEngine`                                                                                                                                                                                                 | `IInferenceEngine` implementation backed by `onnxruntime-node`                                                                          |
| `Chronos2Forecaster`, `createChronos2Forecaster`, `loadChronos2Session`, `wrapOrtSession`                                                                                                                                                  | Native multivariate Chronos-2 ONNX backend                                                                                              |
| `Chronos3Forecaster`, `createChronos3Forecaster`, `loadChronos3Session`                                                                                                                                                                    | Native univariate Chronos-3 ONNX backend with the official pipeline enhancements and cross-learning group attention (sizes tiny..large) |
| `downloadChronos3Model`, `defaultChronos3ModelPath`, `CHRONOS3_MODEL_SIZES`, `CHRONOS3_DEFAULT_MODEL_SIZE`, `chronos3ReleaseTag`, `chronos3ReleaseAsset`, `chronos3OnnxFilename`, `chronos3DescriptorFilename`, `chronos3GithubReleaseUrl` | Verified Chronos-3 downloader for sizes `tiny                                                                                           | mini | small | base | large`(default`small`; `large` is the int8 CPU graph), shared-engine streaming, descriptor/checksum/size verification and sidecar cache |
| `downloadChronos2Model`, `defaultChronos2ModelPath`, `CHRONOS2_DEFAULT_MODEL_URL`, `CHRONOS2_GITHUB_RELEASE_URL`, `CHRONOS2_HUGGINGFACE_URL`, `CHRONOS2_DEFAULT_MODEL_SHA256/BYTES`                                                        | Shared-engine verified downloader with source selection, release-zip extraction, proxy support, retry classification and sidecar cache  |
| `*` from `@agentix-e/timesfm-core`                                                                                                                                                                                                         | Full core API (model, XReg, hierarchical, multivariate, benchmarks)                                                                     |

The `@agentix-e/timesfm-node/benchmarks` subpath re-exports the benchmark protocol
adapters and runner.

## Chronos-2 Backend and Model Download

```typescript
import {
  Chronos2Forecaster,
  createChronos2Forecaster,
  downloadChronos2Model,
  defaultChronos2ModelPath,
} from '@agentix-e/timesfm-node';

const modelPath = await downloadChronos2Model({
  outputPath: defaultChronos2ModelPath(), // ~/.cache/timesfm-ts/chronos-2.onnx
  onProgress: (received, total) => console.log(`${received}/${total}`),
});
const forecaster = await createChronos2Forecaster(modelPath);
const result = await forecaster.forecast({
  targets: [seriesA, seriesB],
  horizon: 24,
  covariates: [{ name: 'price', history: priceHistory, future: knownFuturePrice }],
});
await forecaster.dispose();
```

Or from the CLI:

```bash
pnpm download:chronos2-model                      # verify cached file or download
pnpm download:chronos2-model --output ./models/chronos-2.onnx --force
```

The downloader uses the shared engine from `@agentix-e/timesfm-core` and supports
explicit source selection:

| Source        | Behaviour                                                                                                             |
| ------------- | --------------------------------------------------------------------------------------------------------------------- |
| `auto`        | GitHub Release asset `chronos2-latest/chronos-2-onnx.zip`, falling back to Hugging Face on transport errors (default) |
| `github`      | GitHub Release zip only                                                                                               |
| `huggingface` | Raw ONNX from `OpenSTEF/chronos-2-onnx` pinned to revision `aaef5a553dbb`                                             |
| `custom`      | Explicit `url` (zip or raw ONNX; required)                                                                            |

Select the source with `source`, `--source`, or `TIMESFM_CHRONOS2_DOWNLOAD_SOURCE`.
Release zips contain `chronos-2.onnx` and `chronos-2-descriptor.json`; the
extracted graph is verified against the descriptor and the pinned SHA-256
(`753116fbb02e99278650fa685bd419529cda0e446961f836014f1ac9588b9627`) plus byte length
(`478,545,310`). Downloads stream to a unique `.partial` file, extract into a
private staging directory, and atomically replace the target on success
(including Windows); transient HTTP/network errors (5xx, 408, 429) retry while
4xx responses, checksum and size mismatches fail fast. Cached files are verified
via an integrity sidecar (`chronos-2.onnx.integrity.json`) to avoid re-hashing
478.5 MB on every call, and corrupted caches are re-downloaded. Corporate proxies
use the shared cascade (`proxy` option → `TIMESFM_PROXY_*` → `HTTPS_PROXY` with
`NO_PROXY`) through an undici `ProxyAgent` CONNECT tunnel. CI caches the verified
model across runs.

From the main CLI:

```bash
npx timesfm chronos2 setup                         # auto (GitHub Release → HF fallback)
npx timesfm chronos2 setup --source huggingface
npx timesfm chronos2 setup --source custom --url https://mirror.internal/chronos-2-onnx.zip
npx timesfm chronos2 setup --proxy-url http://proxy.company.com:8080
```

## Chronos-3 Backend and Local ONNX Export

Chronos-3 (`amazon/chronos-3-{tiny,mini,small,base,large}`, 25M / 46M / 156M /
473M / 1.5B parameters, Apache-2.0) is supported through a local fp32 ONNX
export of the univariate path; Tiny is the default `pnpm export:chronos3`
target. Large (1.5B) does not fit the 8 GB CPU sandbox as fp32, so release
extraction uses `--dtype float16` followed by `scripts/quantize-chronos3-onnx.py`
to produce an int8 CPU graph:

```bash
pip install "chronos-forecasting==3.0.0" torch numpy
pnpm export:chronos3
# equivalent: python3 scripts/export-chronos3-onnx.py --model amazon/chronos-3-tiny --output models/chronos-3-tiny.onnx
```

The exporter derives `num_output_patches` from the future-covariate length, so
one dynamic graph serves every horizon up to 64 patches (1024 steps) and any
batch size (`context [B,T]`, `future_covariates [B,H]`, `group_ids [B]` →
`quantile_preds [B,103,H]`). It patches only export-hostile constructs
(nanmean, arcsinh, unfold, boolean `where`, final decoding `cummax`); text
steering, aggregation heads and future covariates are not exported, while the
`group_ids` input enables the official cross-learning group attention.

```typescript
import { createChronos3Forecaster } from '@agentix-e/timesfm-node';

const forecaster = await createChronos3Forecaster('./models/chronos-3-tiny.onnx', {
  maxContext: 2048, // default
  symmetricAveraging: true, // default: average f(x) with -f(-x)
  contextUpsampling: true, // default: 4x upsampling for histories <= 1024
  trendDifferencing: false, // default false (match predict()); enable for daily or coarser data
  clipNonnegative: true, // default: clamp at 0 for non-negative contexts
  snapIntegers: true, // default: round for integer-valued contexts
});
const result = await forecaster.forecast({ targets: [salesDE], horizon: 24 });
// result.pointForecast[0], result.quantileForecast[0] (mean + q10..q90),
// result.nativeQuantiles[0] (103 levels), result.horizon
// Cross-learning over series in the same rolling-window group (official protocol):
// await forecaster.forecast({ targets: groupOfSeries, horizon: 24, crossLearning: true });
await forecaster.dispose();
```

The graph is not bundled with the npm package; export it from the public
Apache-2.0 weights (`amazon/chronos-3-tiny`, `-mini`, `-small`, `-base`,
`-large`). The
benchmark enables cross-learning automatically when the graph exposes
`group_ids`. On the 940-window GIFT-Eval subset (official `predict_df` pipeline
with trend differencing for daily or coarser data, cross-learning group
attention, official per-config WQL and macro-over-config aggregation)
Chronos-3 Tiny (cross-learning) reaches MAE **146.70**, WQL **0.1798** (vs
0.1799 Chronos-2, 0.1913 TimesFM 2.5), MASE **3.135** (vs 3.260 / 3.355) and
normMASE **0.6520**; independent Tiny is 151.26 / 0.1825 / 3.143 / 0.6603.
Mini reaches independent WQL 0.1774 / MASE 3.100 / normMASE 0.6448 / MAE
149.59 (cross-learning 0.1756 / 3.048 / 0.6398 / 145.13), Small (independent)
**0.1747** / **3.051** / **0.6422** / 151.51 and with cross-learning
**0.1725** / **2.933** / **0.6153** / 142.70, Base cross-learning 0.1756 /
3.411 / 0.6492 / 164.80 (batch 16), and Large (1.5B) as a float16 export +
int8 quantization with 8-row batches 0.6237 / 0.1749 / 3.213 / 145.89
(Small with matched 8-row batches 0.6197); native-context Small is normMASE
**0.6407** / MAE 149.38 independent and 0.6164 / 142.07 with cross-learning
(see the size-scaling and native-context tables in
[`docs/benchmark/GIFT-EVAL.md`](../../docs/benchmark/GIFT-EVAL.md)). TimesFM-3 is
intentionally not supported because its license restricts redistribution.

Published Chronos-3 packages (`chronos3-<size>-latest/chronos-3-<size>-onnx.zip`,
containing `chronos-3-<size>.onnx` + `chronos-3-<size>-descriptor.json`) are
fetched by `downloadChronos3Model()`:

```bash
pnpm download:chronos3-model -- --size small
npx timesfm chronos3 setup --size small
npx timesfm chronos3 setup --size large --source custom --url https://mirror.internal/chronos-3-large-onnx.zip
```

Sizes are `tiny`, `mini`, `small` (default) and `base`; `large` uses the
int8-quantized graph published by the release workflow. `source` selects
`auto`/`github` (release zip) or `custom` (explicit `url`; raw ONNX requires
`--sha256`), and `TIMESFM_CHRONOS3_DOWNLOAD_SOURCE` / `TIMESFM_CHRONOS3_MODEL_SIZE`
provide the same defaults. The downloader verifies the zip's packaged
descriptor (size label, SHA-256, byte size), optional external data file
(`chronos-3-<size>.onnx.data` for Base/Large) and optional caller
checksum/size, streams to a `.partial` file, extracts in private staging,
atomically replaces the target, and reuses a sidecar-verified cache across
calls.

Toto-2.0 (`Datadog/Toto-2.0-{4m,22m,313m}`, Apache-2.0) is **export-only**:
`scripts/export-toto2-onnx.py` (Python ≥ 3.12, `pip install toto-2 torch onnx
onnxruntime onnxscript numpy`) and `scripts/benchmark-toto2-onnx.py` reproduce
the ONNX parity checks and GIFT-Eval subset score (313m at 4096 context:
normMASE 0.6415 / WQL 0.1803 / MAE 150.96, behind Chronos-3 Small
0.6153 / 0.1725 / 142.70). Release assets are published under
`toto2-<size>-latest`; no TypeScript runtime loader ships because it trails
Chronos-3 Small on every accuracy-per-cost metric.

## Execution Providers

| Provider | Description                                                |
| -------- | ---------------------------------------------------------- |
| `cpu`    | CPUExecutionProvider (default)                             |
| `cuda`   | CUDAExecutionProvider (requires NVIDIA GPU + CUDA drivers) |
| `dml`    | DmlExecutionProvider (requires DirectML on Windows)        |

## System Requirements

- Node.js ≥ 22
- 4+ GB RAM
- 2 GB disk space for the TimesFM 2.5 ONNX model (858.8 MB release zip, 928.5 MB extracted); Chronos-2 is 478.5 MB (448.3 MB zip) and Chronos-3 ranges from 43.4 MB (Tiny) to 1.26 GB (Large) zipped
- Chronos-3 Base cross-learning peaks around 4.5 GB RSS; Large int8 peaks around 3.3 GB RSS with 8-row batches
- Python ≥ 3.12 only for local Toto-2.0 export/benchmark (`toto-2 torch onnx onnxruntime onnxscript numpy`)
- CUDA 12+ (optional, for GPU inference)
