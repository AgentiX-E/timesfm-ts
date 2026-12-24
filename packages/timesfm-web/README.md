# @agentix-e/timesfm-web

> Browser inference engine for TimesFM, Chronos-2 and Chronos-3 — forecasting via WebAssembly, WebGPU, or WebGL, with the complete backend-agnostic API surface.

[![npm](https://img.shields.io/npm/v/@agentix-e/timesfm-web?color=orange)](https://www.npmjs.com/package/@agentix-e/timesfm-web)
[![API Docs](https://img.shields.io/badge/docs-TypeDoc-blue)](https://agentix-e.github.io/timesfm-ts/api/modules/timesfm-web.html)
[![Benchmark](https://img.shields.io/badge/benchmark-latest-blue)](https://agentix-e.github.io/timesfm-ts/benchmark/)
[![Coverage](https://img.shields.io/badge/coverage-report-blue)](https://agentix-e.github.io/timesfm-ts/coverage/)

## Overview

`@agentix-e/timesfm-web` enables TimesFM 2.5, Chronos-2 and Chronos-3 inference directly in the browser using `onnxruntime-web`. It supports multiple backends (WASM, WebGPU, WebGL) and loads the 928.5 MB TimesFM ONNX model via `fetch()` with streaming. The package re-exports the browser-safe `@agentix-e/timesfm-core/browser` entry (model, Chronos-2/Chronos-3 forecasters, XReg covariates, hierarchical reconciliation, multivariate dependence layer and benchmark adapters) with **no Node-only imports**, so bundlers such as esbuild, Vite and webpack never pull in `fs`, `os`, `path` or the downloader's HTTP stack. The `@agentix-e/timesfm-web/benchmarks` subpath exposes the benchmark protocol tools. Toto-2.0 is export-only (Python/Node export and ONNX benchmark scripts) and has no browser runtime loader.

### Backend Support

| Backend | Browser Support        | Performance |
| ------- | ---------------------- | ----------- |
| WebGPU  | Chrome 113+, Edge 113+ | 🚀 Fastest  |
| WASM    | All modern browsers    | ✅ Default  |
| WebGL   | Fallback               | ⚠️ Slow     |

> **Memory note**: The 928.5 MB TimesFM 2.5 model must fit in browser WASM memory (~4 GB limit). Chronos-2 (478.5 MB) and Chronos-3 checkpoints (tiny 25M, mini 46M, small 156M, base 473M; large 1.5B is a local int8 CPU graph) are loaded the same way.

WASM inference uses the single-threaded provider by default; threaded WASM
(`ort-wasm-simd-threaded`) requires cross-origin isolation (`Cross-Origin-Opener-Policy:
same-origin` and `Cross-Origin-Embedder-Policy: require-corp`). The engine serializes
`session.run()` calls because onnxruntime-web's WASM backend rejects concurrent runs
on the same session (the model runs a mirrored flip-invariance pass alongside the
main decode when `forceFlipInvariance` is enabled).

## Installation

```bash
npm install @agentix-e/timesfm-web onnxruntime-web
```

`onnxruntime-web` is a peer dependency — install it alongside.

## Quick Start

```typescript
import {
  TimesFMModel,
  createForecastConfig,
  TIMESFM_25_CONFIG,
} from '@agentix-e/timesfm-core/browser';
import { TimesFMWebInferenceEngine, loadModelFromUrl } from '@agentix-e/timesfm-web';

// 1. Download the model via fetch() with progress tracking
const { buffer } = await loadModelFromUrl('https://cdn.example.com/timesfm-2.5.onnx', {
  onProgress: (received, total) => console.log(`${received}/${total}`),
});

// 2. Create web engine and load model
const engine = new TimesFMWebInferenceEngine(TIMESFM_25_CONFIG);
await engine.load(buffer);

// 3. Create model with injected web engine (DI pattern)
const model = await TimesFMModel.fromPretrained({
  modelPath: '/models/timesfm-2.5.onnx',
  engine,
});

// 4. Compile and forecast
model.compile(createForecastConfig({ maxContext: 512, maxHorizon: 256 }, model.modelConfig));
const result = await model.forecast(24, [
  new Float32Array([
    /* historical values */
  ]),
]);

console.log(result.pointForecast); // Shape: [1, 24]
console.log(result.quantileForecast); // Shape: [1, 10, 24] -> [series][quantile][horizon]

await model.dispose();
```

> Always import core symbols from `@agentix-e/timesfm-core/browser` (or from
> `@agentix-e/timesfm-web`, which re-exports it) in browser bundles. The Node root
> entry `@agentix-e/timesfm-core` re-exports downloaders that depend on `node:fs`,
> `node:os` and the proxy-aware HTTP client.

## Chronos-2 and Chronos-3 in the Browser

The engine-agnostic `Chronos2Forecaster` and `Chronos3Forecaster` live in
`@agentix-e/timesfm-core/browser`. This package adds onnxruntime-web loaders
(`createChronos2Forecaster`, `createChronos3Forecaster`) that configure the
WASM backend, fall back across execution providers (`webgpu → wasm`) and
serialize `session.run()` calls exactly like `TimesFMWebInferenceEngine`.

```typescript
import { createChronos3Forecaster } from '@agentix-e/timesfm-web';

const forecaster = await createChronos3Forecaster(
  '/models/chronos-3-tiny.onnx', // URL, ArrayBuffer or Uint8Array
  { trendDifferencing: true }, // all Chronos3Options are supported
  { wasmPath: '/vendor/ort/', executionProviders: ['wasm'] },
);
const result = await forecaster.forecast({ targets: [history], horizon: 24 });
// result.pointForecast, result.quantileForecast, result.nativeQuantiles (103 levels)

const chronos2 = await createChronos2Forecaster(
  '/models/chronos-2.onnx',
  { maxHorizon: 128 },
  { wasmPath: '/vendor/ort/' },
);
const joint = await chronos2.forecast({
  targets: [salesDE, salesFR],
  horizon: 24,
  covariates: [{ name: 'price', history: priceHistory, future: knownFuturePrice }],
});
```

`loadWebOnnxSession(source, options)` exposes the same loader for custom
graphs; `configureOrtWebWasm(ort, config)` is the shared WASM path helper.
Both forecasters use the same options and pipeline enhancements as their
Node.js counterparts (`@agentix-e/timesfm-node`).

## Browser Integration Notes

- **onnxruntime-web assets**: Serve `ort.min.mjs` plus the matching
  `ort-wasm-simd-threaded.*` files from your origin and map `onnxruntime-web` to
  `ort.min.mjs` (for example with an import map or your bundler). When
  `wasmPaths` is not configured, the engine derives the jsdelivr CDN path from
  the runtime's own `ort.env.version`, so JS and WASM stay version-matched.
- **Provider fallback**: Construction accepts an ordered `providers` list (default
  `webgpu → wasm → webgl`); a failed provider logs through the injected logger and
  the next provider is attempted.
- **Model loading**: Pass a URL string, a pre-fetched `ArrayBuffer`, or use
  `loadModelFromUrl()` for streaming progress events; `load()` reports load/forecast
  timing and supports `engine.isLoaded()`.
- **Errors**: Invalid model bytes and runtime failures surface as `InferenceError`
  (`code: 'ERR_INFERENCE_FAILED'`, `isTimesFMError(error) === true`).

## Testing

```bash
pnpm build
pnpm test:e2e
```

The E2E suite (`vitest.e2e.config.ts`) bundles this package with esbuild for
`platform: browser`, serves it with COOP/COEP headers, and drives headless
Chromium through Playwright. It verifies the complete pipeline against a tiny
deterministic ONNX fixture (exact numeric equality with the fixture's known
output, cross-patch autoregressive decoding, determinism across runs, context
dependence, buffer preloading with progress events, `webgpu → wasm` fallback and
malformed-model errors). A synthetic multi-model test also trains and
JSON-round-trips a `LearnedRouterModel` and runs `orchestrateForecasts` with
rolling-origin backtest evidence entirely inside Chromium, proving the
orchestration and learned-router surface ships browser-safe. Set
`TIMESFM_WEB_E2E_MODEL=/path/to/timesfm-2.5.onnx`
to also load and forecast with the full 928.5 MB model inside Chromium.

## API Documentation

📚 **Full API reference**: [agentix-e.github.io/timesfm-ts/api/modules/timesfm-web.html](https://agentix-e.github.io/timesfm-ts/api/modules/timesfm-web.html)

Key exports:

- `TimesFMWebInferenceEngine` — Browser inference engine implementing `IInferenceEngine` (WebGPU / WASM / WebGL)
- `createChronos2Forecaster` / `createChronos3Forecaster` — Browser Chronos-2 and Chronos-3 ONNX forecasters
- `loadWebOnnxSession` / `configureOrtWebWasm` — Shared onnxruntime-web session loader and WASM configuration
- `loadModelFromUrl` — Fetch-based model loader with streaming progress callback
- `checkModelAvailability` — HEAD request check for model availability
- `WebEngineLogger` — Custom logger interface for browser engine diagnostics
- All `@agentix-e/timesfm-core` exports (including `forecastWithCovariates`, `reconcileForecast`, `forecastJoint`, `evaluateSuite`)

## License

Apache 2.0
