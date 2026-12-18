# @agentix-e/timesfm-core

> Core inference engine and runtime-agnostic capabilities for TimesFM — zero-shot forecasting, XReg covariates, hierarchical reconciliation, joint multivariate dependence forecasting, and benchmark protocol adapters.

[![npm](https://img.shields.io/npm/v/@agentix-e/timesfm-core?color=blue)](https://www.npmjs.com/package/@agentix-e/timesfm-core)
[![API Docs](https://img.shields.io/badge/docs-TypeDoc-blue)](https://agentix-e.github.io/timesfm-ts/api/modules/timesfm-core.html)
[![Benchmark](https://img.shields.io/badge/benchmark-latest-blue)](https://agentix-e.github.io/timesfm-ts/benchmark/)
[![Coverage](https://img.shields.io/badge/coverage-report-blue)](https://agentix-e.github.io/timesfm-ts/coverage/)

## Overview

`@agentix-e/timesfm-core` is the heart of timesfm-ts — a production-grade Node.js/TypeScript implementation of Google Research's TimesFM 2.5 (200M parameter decoder-only transformer). It provides zero-shot univariate time-series forecasting with calibrated prediction intervals, no training required, and hosts every runtime-agnostic capability shared by the Node.js and browser packages:

| Capability       | Import path                              | Key exports                                                                                                  |
| ---------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Core forecasting | `@agentix-e/timesfm-core`                | `TimesFMModel`, `downloadModel`, `createForecastConfig`                                                      |
| XReg covariates  | `@agentix-e/timesfm-core/xreg` (or root) | `forecastWithCovariates`, `OneHotEncoder`                                                                    |
| Hierarchical     | `@agentix-e/timesfm-core/hierarchical`   | `reconcileForecast`, `buildSummingMatrix`, `computeProjectionMatrix`                                         |
| Multivariate     | `@agentix-e/timesfm-core/multivariate`   | `calibrateDependence`, `forecastJoint`, `generateJointSamples`, scoring                                      |
| Benchmarks       | `@agentix-e/timesfm-core/benchmarks`     | `loadFevEpisodes`, `loadGiftEvalEpisodes`, `loadProbtsEpisodes`, `evaluateEpisode`, `evaluateSuite`, metrics |
| Root re-export   | `@agentix-e/timesfm-core`                | All of the above                                                                                             |

### Architecture

```
Raw Series → [NaN Handler] → [Pad/Truncate] → [Patch Split] → [RevIN Norm]
→ [ONNX Runtime] → [RevIN Denorm] → [Flip Invariance] → [Quantile Calibration]
→ Forecasts
```

## Installation

```bash
npm install @agentix-e/timesfm-core
```

Requires Node.js ≥ 22.

## Quick Start

```typescript
import { TimesFMModel, downloadModel, createForecastConfig } from '@agentix-e/timesfm-core';

// Auto-download model (~885 MB, first time only, cached thereafter)
const modelPath = await downloadModel();

const model = await TimesFMModel.fromPretrained({ modelPath });
model.compile(createForecastConfig({ maxContext: 512, maxHorizon: 256 }));

const { pointForecast, quantileForecast } = await model.forecast(24, [
  new Float32Array([1, 2, 3 /* ... */]),
]);

console.log(pointForecast); // Shape: [1, 24]
console.log(quantileForecast); // Shape: [1, 10, 24] -> [series][quantile][horizon]

await model.dispose();
```

## API Documentation

📚 **Full API reference**: [agentix-e.github.io/timesfm-ts/api/modules/timesfm-core.html](https://agentix-e.github.io/timesfm-ts/api/modules/timesfm-core.html)

Key exports:

- `TimesFMModel` — Main model class (`fromPretrained`, `compile`, `forecast`, `forecastWithCovariates`)
- `IInferenceEngine`, `RawModelOutput` — Engine abstraction (implementations: `@agentix-e/timesfm-node`, `@agentix-e/timesfm-web`)
- `downloadModel` / `defaultModelPath` / `isModelCached` — Model download & cache management
- `createForecastConfig` / `validateAndNormalizeConfig` — Configuration builder
- `preprocess` / `postProcess` — Preprocessing & postprocessing pipelines
- `decode` — Autoregressive decode loop
- `mae`, `rmse`, `mape`, `smape`, `mase`, `r2Score` — Evaluation metrics
- Utility exports: `cleanSeries`, `stripLeadingNaNs`, `linearInterpolateNaNs`, `computeStats`, `revin`, `revinBatch`
- XReg: `forecastWithCovariates`, `OneHotEncoder` (or call `model.forecastWithCovariates(params)`)
- Hierarchical: `reconcileForecast`, `reconcileBaseForecasts`, `computeProjectionMatrix`, `buildSummingMatrix`
- Multivariate: `calibrateDependence`, `forecastJoint`, `generateJointSamples`, `aggregateSampleQuantiles`, `eventProbability`, `evaluateJointForecast`, `energyScore`, `variogramScore`, `serializeDependenceModel`, `deserializeDependenceModel`
- Benchmarks: `loadFevEpisodes`, `loadGiftEvalEpisodes`, `loadProbtsEpisodes`, `evaluateEpisode`, `evaluateSuite`, `fevMetrics`, `giftEvalMetrics`, `probtsCombinedMetrics`, `bootstrapCI`, `formatGiftEvalCsv`

## XReg Covariates

```typescript
import { TimesFMModel, forecastWithCovariates } from '@agentix-e/timesfm-core';

const result = await forecastWithCovariates(model, {
  inputs: [sales],
  horizon: 24,
  dynamicNumericalCovariates: { temperature: [temperature] },
  staticCategoricalCovariates: { storeType: ['flagship'] },
  xregMode: 'xreg + timesfm', // or 'timesfm + xreg'
  ridge: 0.1,
});
```

`forecastWithCovariates` is executed by the built-in Ridge + OneHot engine (no optional peer package). Providing `horizon` explicitly validates that dynamic covariates have length `context + horizon`.

## Hierarchical Reconciliation

```typescript
import { reconcileForecast } from '@agentix-e/timesfm-core';

const result = await reconcileForecast(model, {
  hierarchy: {
    nodes: [
      { id: 'total', parentId: null },
      { id: 'west', parentId: 'total' },
      { id: 'east', parentId: 'total' },
      { id: 's1', parentId: 'west' },
      { id: 's2', parentId: 'east' },
    ],
  },
  inputs: { total, west, east, s1, s2 },
  horizon: 12,
  reconcile: { strategy: 'mint' }, // 'bu' | 'ols' | 'wls' | 'mint'
});
```

## Multivariate Joint Forecasting

```typescript
import {
  calibrateDependence,
  forecastJoint,
  aggregateSampleQuantiles,
  evaluateJointForecast,
} from '@agentix-e/timesfm-core';

const dependence = await calibrateDependence((inputs, horizon) => model.forecast(horizon, inputs), {
  inputs: [salesDE, salesFR],
  horizon: 24,
  origins: 8,
  minContext: 64,
});
const joint = await forecastJoint(
  {
    forecast: (h, inputs) => model.forecast(h, inputs),
    forecastWithCovariates: (params) => model.forecastWithCovariates(params),
  },
  { inputs: [salesDE, salesFR], horizon: 24, dependence, samples: 200, seed: 42 },
);
const sumQuantiles = aggregateSampleQuantiles(joint.samples, [0.5, 0.5]);
const scores = evaluateJointForecast(joint.samples, joint.pointForecast, observations);
```

## Benchmark Protocol Adapters

```typescript
import {
  loadFevEpisodes,
  loadGiftEvalEpisodes,
  loadProbtsEpisodes,
  evaluateEpisode,
  evaluateSuite,
  fevMetrics,
  giftEvalMetrics,
  probtsCombinedMetrics,
  formatGiftEvalCsv,
} from '@agentix-e/timesfm-core';

const episodes = loadGiftEvalEpisodes(records, { horizon: 12, frequency: 'H' });
const result = await evaluateEpisode(episodes[0]!, {
  forecast: (inputs, h) => model.forecast(h, inputs),
});
const suite = await evaluateSuite(episodes, forecaster, {
  samples: 200,
  seed: 42,
  bootstrap: { resamples: 1000, confidence: 0.95 },
});
```

All adapters emit strictly causal `CanonicalEpisode` windows; protocol metrics follow the upstream fev-bench, GIFT-Eval (official 15-column CSV) and ProbTS (`-Sum` variants) definitions.

## Model Download

`@agentix-e/timesfm-core` ships the shared download engine used by both the
TimesFM 2.5 downloader (`downloadModel`) and the Chronos-2 downloader in
`@agentix-e/timesfm-node` (`downloadChronos2Model`). It provides proxy
resolution (undici `ProxyAgent` tunneling through a real CONNECT proxy),
streaming with backpressure, retries that only repeat transient failures
(network errors, 5xx, 408, 429) while failing fast on 4xx and integrity
mismatches, identity-encoded transfers, SHA-256 + byte verification, cross-platform
zip extraction, `replaceFile` for safe overwrites on Windows, and an integrity
sidecar that avoids re-hashing large cached models on every run.

Both downloaders accept `maxAttempts` (default `3`) and `retryDelayMs`
(default `1000`) to tune retry behaviour.

```typescript
import { downloadModel } from '@agentix-e/timesfm-core';

// Default: GitHub Release asset → ~/.cache/timesfm-ts/timesfm-2.5.onnx
const path = await downloadModel();

// Explicit download source (also configurable via TIMESFM_DOWNLOAD_SOURCE)
const mirrored = await downloadModel({
  source: 'custom',
  url: 'https://mirror.internal/timesfm-onnx-2.5.zip',
});

// With proxy (corporate network)
const proxied = await downloadModel({
  proxy: { url: 'http://proxy.company.com:8080', username: 'user', password: 'pass' },
  onProgress: (received, total, speed) => console.log(`${received}/${total} MB @ ${speed} MB/s`),
});
```

### Download sources

| Source        | Behaviour                                                               |
| ------------- | ----------------------------------------------------------------------- |
| `github`      | GitHub Release zip (`timesfm-latest` / `timesfm-latest-int8`) — default |
| `custom`      | Explicit `url` mirror; requires `url`                                   |
| `auto`        | Alias for `github`                                                      |
| `huggingface` | Rejected: TimesFM ONNX graphs are published as GitHub Releases          |

Pass `source` programmatically, via `--source` on the CLI, or with the
`TIMESFM_DOWNLOAD_SOURCE` environment variable (option wins over environment).
The Chronos-2 downloader supports `auto` (GitHub Release with Hugging Face
fallback), `github`, `huggingface` and `custom`, with the matching
`TIMESFM_CHRONOS2_DOWNLOAD_SOURCE` environment variable.

Proxy can also be configured via environment variables (shared by both models):

- `TIMESFM_PROXY_URL` / `TIMESFM_PROXY_USERNAME` / `TIMESFM_PROXY_PASSWORD`
- `TIMESFM_PROXY_PASSWORD_FILE` — read password from a file (Docker/K8s secrets)
- Standard `HTTPS_PROXY` / `HTTP_PROXY` (with `NO_PROXY` exclusions; wildcards, leading dots, domain suffixes, exact hosts and bracketed IPv6 literals are supported)

## License

Apache 2.0
