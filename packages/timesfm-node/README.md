# @agentix-e/timesfm-node

Node.js ONNX Runtime inference engine for TimesFM and Chronos-2 — complete Node.js toolkit re-exporting all core capabilities.

[![npm](https://img.shields.io/npm/v/@agentix-e/timesfm-node?color=blue)](https://www.npmjs.com/package/@agentix-e/timesfm-node)
[![API Docs](https://img.shields.io/badge/docs-TypeDoc-blue)](https://agentix-e.github.io/timesfm-ts/api/classes/timesfm_node.TimesFMNodeEngine.html)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](../../LICENSE)

📚 [API Documentation](https://agentix-e.github.io/timesfm-ts/api/classes/timesfm_node.TimesFMNodeEngine.html) · 📊 [Benchmark](https://agentix-e.github.io/timesfm-ts/benchmark/) · 📈 [Coverage](https://agentix-e.github.io/timesfm-ts/coverage/) · 💻 [Source](https://github.com/AgentiX-E/timesfm-ts)

## Overview

`@agentix-e/timesfm-node` provides the default Node.js inference engine for TimesFM
and the optional native Chronos-2 ONNX backend. It implements the `IInferenceEngine`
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

| Export                                                                                                                                                                              | Description                                                                                                                            |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `TimesFMNodeEngine`, `createDefaultEngine`                                                                                                                                          | `IInferenceEngine` implementation backed by `onnxruntime-node`                                                                         |
| `Chronos2Forecaster`, `createChronos2Forecaster`, `loadChronos2Session`, `wrapOrtSession`                                                                                           | Native multivariate Chronos-2 ONNX backend                                                                                             |
| `downloadChronos2Model`, `defaultChronos2ModelPath`, `CHRONOS2_DEFAULT_MODEL_URL`, `CHRONOS2_GITHUB_RELEASE_URL`, `CHRONOS2_HUGGINGFACE_URL`, `CHRONOS2_DEFAULT_MODEL_SHA256/BYTES` | Shared-engine verified downloader with source selection, release-zip extraction, proxy support, retry classification and sidecar cache |
| `*` from `@agentix-e/timesfm-core`                                                                                                                                                  | Full core API (model, XReg, hierarchical, multivariate, benchmarks)                                                                    |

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
478 MB on every call, and corrupted caches are re-downloaded. Corporate proxies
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

## Execution Providers

| Provider | Description                                                |
| -------- | ---------------------------------------------------------- |
| `cpu`    | CPUExecutionProvider (default)                             |
| `cuda`   | CUDAExecutionProvider (requires NVIDIA GPU + CUDA drivers) |
| `dml`    | DmlExecutionProvider (requires DirectML on Windows)        |

## System Requirements

- Node.js ≥ 22
- 4+ GB RAM
- 2 GB disk space for the ONNX model (~885 MB zipped, ~928 MB extracted)
- CUDA 12+ (optional, for GPU inference)
