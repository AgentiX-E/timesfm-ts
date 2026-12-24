# @agentix-e/timesfm-core

> Core inference engine and runtime-agnostic capabilities for TimesFM 2.5, Chronos-2 and Chronos-3 — zero-shot forecasting, forecast ensembling, multi-model orchestration and advisors, XReg covariates, hierarchical reconciliation, joint multivariate dependence forecasting, and benchmark protocol adapters.

[![npm](https://img.shields.io/npm/v/@agentix-e/timesfm-core?color=blue)](https://www.npmjs.com/package/@agentix-e/timesfm-core)
[![API Docs](https://img.shields.io/badge/docs-TypeDoc-blue)](https://agentix-e.github.io/timesfm-ts/api/modules/timesfm-core.html)
[![Benchmark](https://img.shields.io/badge/benchmark-latest-blue)](https://agentix-e.github.io/timesfm-ts/benchmark/)
[![Coverage](https://img.shields.io/badge/coverage-report-blue)](https://agentix-e.github.io/timesfm-ts/coverage/)

## Overview

`@agentix-e/timesfm-core` is the heart of timesfm-ts — a production-grade multi-model Node.js/TypeScript time-series forecasting runtime. It contains the ground-up implementation of Google Research's TimesFM 2.5 (200M-parameter decoder-only transformer) and the engine-agnostic `Chronos2Forecaster` / `Chronos3Forecaster` pipelines, providing zero-shot forecasting with calibrated prediction intervals and no training required, and hosts every runtime-agnostic capability shared by the Node.js and browser packages (model weights for Chronos-2, Chronos-3 and Toto-2.0 are not bundled):

| Capability                | Import path                              | Key exports                                                                                                                                                                                                |
| ------------------------- | ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Core forecasting          | `@agentix-e/timesfm-core`                | `TimesFMModel`, `downloadModel`, `createForecastConfig`                                                                                                                                                    |
| Determinism & lifecycle   | `@agentix-e/timesfm-core`                | `createTimesfmForecaster`, `assertForecastable`, `serializeForecast`, `forecastFingerprint`, `ERROR_CODES`                                                                                                 |
| XReg covariates           | `@agentix-e/timesfm-core/xreg` (or root) | `forecastWithCovariates`, `OneHotEncoder`                                                                                                                                                                  |
| Hierarchical              | `@agentix-e/timesfm-core/hierarchical`   | `reconcileForecast`, `buildSummingMatrix`, `computeProjectionMatrix`                                                                                                                                       |
| Multivariate              | `@agentix-e/timesfm-core/multivariate`   | `calibrateDependence`, `forecastJoint`, `generateJointSamples`, scoring                                                                                                                                    |
| Benchmarks                | `@agentix-e/timesfm-core/benchmarks`     | `loadFevEpisodes`, `loadGiftEvalEpisodes`, `loadProbtsEpisodes`, `evaluateEpisode`, `evaluateSuite`, metrics                                                                                               |
| Ensembling & policy       | `@agentix-e/timesfm-core`                | `combineQuantileForecasts`, `normalizeEnsembleWeights`, `AdaptiveEnsemble`, `FeatureGatedCombiner`, `profileSeries`, `recommendForecastPlan`, `memoryAwareBatchSize`                                       |
| Multi-model orchestration | `@agentix-e/timesfm-core`                | `runParallelOrchestration`, `heuristicAdvisorPlan`, `LlmForecastAdvisor`, `LearnedRouterAdvisor`, `AgenticAdvisor`, `ForecastAdvisor`, `createForecastAdvisor`, `applyAdvisorPlan`, `orchestrateForecasts` |
| Root re-export            | `@agentix-e/timesfm-core`                | All of the above                                                                                                                                                                                           |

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

// Auto-download TimesFM 2.5 (858.8 MB zip -> 928.5 MB ONNX, FP32 only; first time only, cached thereafter)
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

- `TimesFMModel` — Main model class (`fromPretrained`, `compile`, `forecast`, `forecastBatch`, `forecastWithCovariates`); dynamically imports `@agentix-e/timesfm-node` only when no `engine` is supplied, rejecting with `RuntimeUnavailableError` when absent
- `createTimesfmForecaster`, `TimesFMForecaster` — Lifecycle wrapper with seed defaults, deterministic rounding, ordered `forecastBatch`, covariate/joint delegation and idempotent `dispose()` (`ownsModel`)
- `validateForecastRequest`, `assertForecastable` — Context/horizon gates (`minContextLength`, `minContextPerHorizon`, `maxHorizon`) with typed errors
- `roundForecastOutput`, `serializeForecast`, `canonicalizeValue`, `forecastFingerprint` — Deterministic rounding, canonical JSON (wall-clock fields excluded) and FNV-1a fingerprints
- `TimesFMError` hierarchy + `ERROR_CODES`, `isTimesFMError` — Stable machine-readable error codes for host integrations
- `IInferenceEngine`, `RawModelOutput` — Engine abstraction (implementations: `@agentix-e/timesfm-node`, `@agentix-e/timesfm-web`)
- Chronos native backends (engine-agnostic, shared by Node.js and browser): `Chronos2Forecaster` (joint attention, covariates), `Chronos3Forecaster` (official pipeline enhancements) and the `OnnxSessionLike` / `wrapOrtSession` abstraction; runtime loaders live in `timesfm-node` (`onnxruntime-node`) and `timesfm-web` (`onnxruntime-web`)
- `downloadModel` / `defaultModelPath` / `isModelCached` — TimesFM 2.5 model download & cache management (FP32 only, 928.5 MB ONNX from the 858.8 MB release zip; no int8 TimesFM asset exists)
- `createForecastConfig` / `validateAndNormalizeConfig` — Configuration builder
- `preprocess` / `postProcess` — Preprocessing & postprocessing pipelines
- `decode` — Autoregressive decode loop
- `mae`, `rmse`, `mape`, `smape`, `mase`, `r2Score` — Evaluation metrics
- Utility exports: `cleanSeries`, `stripLeadingNaNs`, `linearInterpolateNaNs`, `computeStats`, `revin`, `revinBatch`
- XReg: `forecastWithCovariates`, `OneHotEncoder` (or call `model.forecastWithCovariates(params)`)
- Hierarchical: `reconcileForecast`, `reconcileBaseForecasts`, `computeProjectionMatrix`, `buildSummingMatrix`
- Multivariate: `calibrateDependence`, `forecastJoint`, `generateJointSamples`, `aggregateSampleQuantiles`, `eventProbability`, `evaluateJointForecast`, `energyScore`, `variogramScore`, `serializeDependenceModel`, `deserializeDependenceModel`
- Ensembling: `combineQuantileForecasts`, `normalizeEnsembleWeights`, `AdaptiveEnsemble`, `FeatureGatedCombiner` — weighted quantile averaging (Vincentization), online Hedge weights and softmax feature gates for blending probabilistic backends such as TimesFM 2.5 + Chronos-2
- Forecasting advisor: `profileSeries`, `recommendForecastPlan`, `memoryAwareBatchSize`, `isDailyOrCoarserFrequency` — history profiling and memory-aware planning (context cap, cross-learning, trend differencing, batch size) encoding the measured GIFT-Eval ablations
- Multi-model orchestration: `runParallelOrchestration`, `buildAdvisorInput`, `buildAdvisorSeriesEvidence`, `createRollingOriginSeries` (causal backtest windows), `heuristicAdvisorPlan` (`policy: 'select' | 'blend'`, `temperature`, `topK`; on the 97-config × 50-window holdout the best fixed Small leads at 0.6815 normMASE / 0.0683 WQL / 764.63 MAE, selection reaches 0.6819 and the blend 0.6821 with WQL 0.0678), `ForecastAdvisor`, `createForecastAdvisor`, `LlmForecastAdvisor`, `LearnedRouterAdvisor`, `createOpenAiCompatibleAdvisorClient`, `parseAdvisorPlan`, `applyAdvisorPlan`, `orchestrateForecasts` (`heuristic` options), `normalizedMaseForForecasts`, `LlmAdvisorError` — parallel runs, aggregate evidence, injectable custom/LLM/learned routing or ensembles with fallback, custom prompt/parser hooks and provider-agnostic clients; see [`docs/ORCHESTRATION.md`](../../docs/ORCHESTRATION.md)
- Learned router: `extractRouterFeatures`, `routerFeatureCount`, `fitLearnedRouter`, `LearnedRouterModel` (`predict`, `choose`, `weights`, `toJSON`/`fromJSON`), `buildLearnedRouterSamples` — dependency-free deterministic ridge routing over 48 + 3K label-free features, per-series `select`/`blend` decisions and portable JSON weights (no pre-fitted weights shipped; 50-window holdout WQL objective 0.6811 normMASE / 0.0707 WQL / 851.52 MAE, MASE objective 0.6843 / 0.0736 / 933.61)
- Benchmarks: `loadFevEpisodes`, `loadGiftEvalEpisodes`, `loadProbtsEpisodes`, `evaluateEpisode`, `evaluateSuite`, `fevMetrics`, `giftEvalMetrics`, `probtsCombinedMetrics`, `bootstrapCI`, `formatGiftEvalCsv`

## Deterministic Forecasting & Host Integration

```typescript
import {
  TimesFMModel,
  createForecastConfig,
  createTimesfmForecaster,
  serializeForecast,
  forecastFingerprint,
} from '@agentix-e/timesfm-core';

// Missing @agentix-e/timesfm-node rejects with RuntimeUnavailableError
// (code: 'ERR_RUNTIME_UNAVAILABLE') only when no `engine` is supplied.
const model = await TimesFMModel.fromPretrained({
  modelPath,
  deterministic: true, // Node engine defaults intraOpNumThreads to 1
});
model.compile(createForecastConfig({ maxContext: 512, maxHorizon: 256 }));

const forecaster = createTimesfmForecaster({
  model,
  seed: 42,
  roundDigits: 6, // default 6; null disables; range 0..12
});
const output = await forecaster.forecast(24, [series]);
const json = forecaster.serialize(output); // canonical JSON, wall-clock fields excluded
const id = forecastFingerprint(output, { roundDigits: 6 }); // 8-char hex

// Ordered batch API, pre-validated before inference:
await model.forecastBatch([{ horizon: 12, inputs: [series] }]);
await forecaster.forecastBatch([series], 12);
await forecaster.dispose();
```

Validation: `assertForecastable({ horizon, inputs }, { maxHorizon, minContextLength, minContextPerHorizon })` throws `InvalidHorizonError`, `HorizonExceededError` or `InvalidContextError`; `validateForecastRequest` returns all issues with stable codes (`ERR_*`). Short series are left-padded by default (recommended context: 32; recommended `minContextPerHorizon: 4`). `serializeForecast` excludes wall-clock fields (`predictedAt`, `generatedAt`, `createdAt`, `updatedAt`, `timestamp`, `serverTime`) unless `excludeWallClock: false`; stable fields across processes are `pointForecast`, `quantileForecast` and `backcast`.

Lifecycle: load and compile one model per process (~1.5 GB RAM: 928.5 MB ONNX + activations), share it across requests/forecasters, and dispose at shutdown. `forecaster.dispose()` is idempotent and leaves the shared model usable unless `ownsModel: true`. All errors extend `TimesFMError` and expose a stable `code` (`ERROR_CODES`); `isTimesFMError` works across realms.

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

## Forecast Ensembling

`combineQuantileForecasts()` averages probabilistic forecasts by weighted
quantile averaging (Vincentization): point paths and each quantile path
(q10..q90) are blended with the same normalized weights, and missing values are
renormalized position-by-position over the finite contributors.
`AdaptiveEnsemble` implements the online Hedge update (`w_i <- w_i * exp(-eta *
loss_i)`, optional `minWeight` floor) for settings where realised losses become
available sequentially.

```typescript
import { combineQuantileForecasts, AdaptiveEnsemble } from '@agentix-e/timesfm-core';

// Blend two backends that share the same horizon, e.g. TimesFM 2.5 + Chronos-2
const timesfm = await model.forecast(24, [history]);
const chronos = await chronosForecaster.forecast({ targets: [history], horizon: 24 });
const blended = combineQuantileForecasts(
  [
    { point: timesfm.pointForecast[0]!, quantiles: timesfm.quantileForecast[0]!.slice(1) },
    { point: chronos.pointForecast[0]!, quantiles: chronos.quantileForecast[0]!.slice(1) },
  ],
  [0.5, 0.5],
);
// blended.point -> number[24], blended.quantiles -> 9 x number[24] (q10..q90)

// Online weight adaptation from realised losses (causal feedback)
const weights = new AdaptiveEnsemble(2, { learningRate: 0.5, minWeight: 0.2 });
const next = combineQuantileForecasts([componentA, componentB], weights.weights);
weights.update([wqlA, wqlB]); // uses only past observations
```

On the 97-configuration GIFT-Eval sample (all 50 windows per configuration,
4145 windows; official config-level WQL and macro-over-config aggregation)
Chronos-3 Small with cross-learning is the best single model (normMASE
**0.6855** / WQL 0.2002), ahead of Chronos-3 Mini (0.6990; lowest MAE 542.20),
Tiny (0.7029), Chronos-2 (0.7091) and TimesFM 2.5 (0.7135 / WQL 0.2162); no
equal-weight ensemble beats Small on normalized MASE (best 0.6897–0.6900) and
the best ensemble WQL is 0.1997. Excluding the one scale-shift configuration
(`bitbrains_fast_storage_5T_short`), the ordering matches the public
leaderboard (Small 0.6744, Mini 0.6861, Tiny 0.6951, Chronos-2 0.7017, TimesFM
0.7133) with WQL 0.1955–0.2131 for all five. On the 21-configuration short-term ablation subset (940 windows)
equal-weight TimesFM 2.5 + Chronos-2 blending reaches macro WQL **0.1822** (vs
0.1913 TimesFM, 0.1799 Chronos-2) and normalized MASE **0.6580** (vs 0.6765 /
0.6621); Chronos-2 + Chronos-3 Tiny (cross-learning) reaches **0.6484** and
Chronos-3 Small with cross-learning alone reaches **0.6153** (WQL **0.1725**;
Mini 0.6398, Base 0.6492, Large int8 (1.5B) 0.6237 with 8-row batches, Small
with the same 8-row batches 0.6197); the export-only Toto-2.0 313m benchmark at
its native 4096 context reaches normMASE 0.6415 / WQL 0.1803 / MAE 150.96 and
is not shipped as a runtime backend. Causal Hedge, per-config oracles and
leave-one-config-out feature gating do not beat Small alone, so
`FeatureGatedCombiner` ships no fitted weights; see
[`docs/benchmark/GIFT-EVAL.md`](../../docs/benchmark/GIFT-EVAL.md).

## Forecast Advisor

```typescript
import {
  profileSeries,
  recommendForecastPlan,
  FeatureGatedCombiner,
} from '@agentix-e/timesfm-core';

const profile = profileSeries(history, 'D', 24);
const plan = recommendForecastPlan(
  profile,
  { nativeContext: 32768, hasCrossLearning: true },
  { seriesCount: 32 },
);
// plan.contextCap, plan.crossLearning, plan.trendDifferencing,
// plan.batchSize, plan.rationale

const combiner = new FeatureGatedCombiner({
  componentCount: 2,
  featureCount: 1,
  coefficients: [[0.5], [-0.5]], // fit on your own validation data
});
const blended = combiner.combine([componentA, componentB], [featureValue]);
```

`profileSeries` derives history-only statistics (length, missing fraction,
GluonTS seasonality, OLS trend R²/score, volatility, seasonal autocorrelation).
`recommendForecastPlan` applies the measured rules: shared 2048-step cap with
cross-learning, native context for independent long histories, automatic
trend differencing for daily-or-coarser frequencies and memory-aware batches
(rows × padded-patches² ≤ 10M by default). `FeatureGatedCombiner` validates
all shapes/finiteness and uses a max-shifted softmax for numerical stability;
no pre-fitted weights are shipped because leave-one-config-out validation on
the GIFT-Eval subset degraded macro WQL from 0.1725 to 0.1746.

## Multi-Model Orchestration

```typescript
import {
  orchestrateForecasts,
  createOpenAiCompatibleAdvisorClient,
  LlmForecastAdvisor,
  type OrchestrationModel,
} from '@agentix-e/timesfm-core';

const models: OrchestrationModel[] = [
  { name: 'timesfm-2.5', forecast: (series) => runTimesfm(series) },
  { name: 'chronos-3-small', forecast: (series) => runChronos3(series) },
];

const outcome = await orchestrateForecasts({
  models,
  series, // { id, group, frequency, history, horizon, future? }
  concurrency: 2,
  metric: 'wql',
});
// outcome.plan, outcome.application.forecasts,
// outcome.recommendedMetrics, outcome.recommendedNormalizedMase

// Optional OpenAI-compatible LLM advisor with deterministic fallback
const advisor = new LlmForecastAdvisor(
  createOpenAiCompatibleAdvisorClient({
    baseUrl: process.env.TIMESFM_LLM_BASE_URL,
    model: process.env.TIMESFM_LLM_MODEL,
    // apiKey defaults to TIMESFM_LLM_API_KEY; never logged
  }),
  { metric: 'wql', allowFallback: true },
);
const advised = await orchestrateForecasts({ models, series, advisor });

// Optional learned router: train on a labeled backtest, then route per series
import {
  LearnedRouterAdvisor,
  buildLearnedRouterSamples,
  fitLearnedRouter,
} from '@agentix-e/timesfm-core';

const dataset = buildLearnedRouterSamples(backtestRun, backtestSeries, 'wql');
const router = fitLearnedRouter(dataset.samples, {
  alpha: 100,
  models: dataset.modelNames,
});
const learned = await orchestrateForecasts({
  models,
  series,
  advisor: new LearnedRouterAdvisor(router, { metric: 'wql', mode: 'select' }),
});
```

The `ForecastAdvisor` contract is open to host implementations:
`createForecastAdvisor(fn, { metric? })` wraps any custom function and
`AgenticAdvisor` runs a bounded, auditable ReAct tool loop (deterministic CPU
policy or LLM policy) over label-free evidence. `orchestrateForecasts` runs
every model over every series with bounded
concurrency and per-job error isolation, derives per-group evidence from
aggregate metrics and label-free series profiles (either labeled validation
windows or causal rolling-origin windows cut from each history with
`createRollingOriginSeries` / the `backtest` option, which needs no labels),
obtains a plan from the deterministic heuristic (select or top-K softmax
blend, configurable via `heuristic`), the optional LLM advisor or the
trainable ridge `LearnedRouterAdvisor` (label-free per-series features,
portable JSON model, series decisions take precedence over group decisions),
applies it (select or weighted ensemble via `combineQuantileForecasts`,
skipping failed members and renormalizing weights) and scores the
recommendation with GIFT-Eval metrics and seasonal-naive-normalized geometric
MASE. The plan
itself stores only group/model/weight choices and can be saved and applied to
new unlabeled series by group id. See
[`docs/ORCHESTRATION.md`](../../docs/ORCHESTRATION.md) for semantics, prompt
safety, strict response validation and fallback behaviour.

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

`@agentix-e/timesfm-core` ships the shared download engine used by the
TimesFM 2.5 downloader (`downloadModel`) and the Chronos-2 / Chronos-3
downloaders in `@agentix-e/timesfm-node` (`downloadChronos2Model`,
`downloadChronos3Model`). It provides proxy
resolution (undici `ProxyAgent` tunneling through a real CONNECT proxy),
streaming with backpressure, retries that only repeat transient failures
(network errors, 5xx, 408, 429) while failing fast on 4xx and integrity
mismatches, identity-encoded transfers, SHA-256 + byte verification, cross-platform
zip extraction, `replaceFile` for safe overwrites on Windows, and an integrity
sidecar that avoids re-hashing large cached models on every run.

All downloaders accept `maxAttempts` (default `3`) and `retryDelayMs`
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

| Source        | Behaviour                                                                       |
| ------------- | ------------------------------------------------------------------------------- |
| `github`      | GitHub Release zip (`timesfm-latest/timesfm-onnx-2.5.zip`) — default; FP32 only |
| `custom`      | Explicit `url` mirror; requires `url`                                           |
| `auto`        | Alias for `github`                                                              |
| `huggingface` | Rejected: TimesFM ONNX graphs are published as GitHub Releases                  |

Pass `source` programmatically, via `--source` on the CLI, or with the
`TIMESFM_DOWNLOAD_SOURCE` environment variable (option wins over environment).
The Chronos-2 downloader supports `auto` (GitHub Release with Hugging Face
fallback), `github`, `huggingface` and `custom`, with the matching
`TIMESFM_CHRONOS2_DOWNLOAD_SOURCE` environment variable. The Chronos-3
downloader supports `auto`/`github` (release zips for sizes `tiny|mini|small|base|large`,
default `small`) and `custom` (URL), with `TIMESFM_CHRONOS3_DOWNLOAD_SOURCE` and
`TIMESFM_CHRONOS3_MODEL_SIZE`; `large` is the published int8 CPU graph.

Proxy can also be configured via environment variables (shared by all models):

- `TIMESFM_PROXY_URL` / `TIMESFM_PROXY_USERNAME` / `TIMESFM_PROXY_PASSWORD`
- `TIMESFM_PROXY_PASSWORD_FILE` — read password from a file (Docker/K8s secrets)
- Standard `HTTPS_PROXY` / `HTTP_PROXY` (with `NO_PROXY` exclusions; wildcards, leading dots, domain suffixes, exact hosts and bracketed IPv6 literals are supported)

## License

Apache 2.0
