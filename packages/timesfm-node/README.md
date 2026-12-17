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

This package is automatically loaded by `TimesFMModel.fromPretrained()` when no
custom engine is provided. Browser users who inject `TimesFMWebInferenceEngine`
(from `@agentix-e/timesfm-web`) never install this package or the native ONNX
Runtime addon.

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

| Export                                                                                         | Description                                                              |
| ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| `TimesFMNodeEngine`, `createDefaultEngine`                                                     | `IInferenceEngine` implementation backed by `onnxruntime-node`           |
| `Chronos2Forecaster`, `createChronos2Forecaster`, `loadChronos2Session`, `wrapOrtSession`      | Native multivariate Chronos-2 ONNX backend                               |
| `downloadChronos2Model`, `defaultChronos2ModelPath`, `CHRONOS2_DEFAULT_MODEL_URL/SHA256/BYTES` | Streaming verified downloader, SHA-256 + byte checks, atomic cache reuse |
| `*` from `@agentix-e/timesfm-core`                                                             | Full core API (model, XReg, hierarchical, multivariate, benchmarks)      |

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

The downloader streams to a `.partial` file, verifies SHA-256
(`753116fbb02e99278650fa685bd419529cda0e446961f836014f1ac9588b9627`) and byte length
(`478,545,310`), atomically renames on success, retries transient HTTP/network errors,
and re-downloads corrupted caches. CI caches the verified model across runs.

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
