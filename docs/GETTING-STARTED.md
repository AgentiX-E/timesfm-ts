# timesfm-ts Usage Documentation

> Multi-model zero-shot time-series forecasting in TypeScript/Node.js — TimesFM 2.5, Chronos-2, Chronos-3 (and exporter-graded Toto-2.0)

---

## Table of Contents

1. [Quick Start](#1-quick-start)
2. [Getting the Model](#2-getting-the-model)
3. [API Usage](#3-api-usage)
4. [CLI Tools](#4-cli-tools)
5. [Configuration Reference](#5-configuration-reference)
6. [Output Description](#6-output-description)
7. [Model Update](#7-model-update)
8. [Troubleshooting](#8-troubleshooting)
9. [Performance Guide](#9-performance-guide)

---

## 1. Quick Start

### Installation

```bash
git clone https://github.com/AgentiX-E/timesfm-ts.git
cd timesfm-ts
pnpm install
pnpm build
```

### Minimal Example (requires ONNX model file, see Section 2)

```typescript
import { TimesFMModel, createForecastConfig } from '@agentix-e/timesfm-core';

// 1. Load model
const model = await TimesFMModel.fromPretrained({
  modelPath: './models/timesfm-2.5.onnx', // Required
});

// 2. Compile (set forecast parameters)
model.compile(
  createForecastConfig({
    maxContext: 512,
    maxHorizon: 256,
  }),
);

// 3. Forecast
const { pointForecast, quantileForecast } = await model.forecast(
  24, // Forecast next 24 steps
  [new Float32Array([1, 2, 3 /* ... your data */])],
);

// 4. Use results
console.log('Point forecast:', Array.from(pointForecast[0]));
console.log('80% CI lower bound:', Array.from(quantileForecast[0][1]));
console.log('80% CI upper bound:', Array.from(quantileForecast[0][9]));

// 5. Release resources
await model.dispose();
```

> **For full API, configuration, CLI usage** → see subsequent sections of this document.
> **For model export and automation pipeline** → see [MODEL-UPDATE.md](MODEL-UPDATE.md).

---

## 2. Getting the Model

### 2.1 One-Click Full Pipeline (Recommended)

```bash
# Node.js — One-click: Download → Export → Validate → Test → Benchmark
pnpm run pipeline

# Or pure Node.js
node scripts/pipeline.js
```

> See [MODEL-UPDATE.md](MODEL-UPDATE.md) for details.

> **Prebuilt downloads (no Python required)**: `npx timesfm setup` downloads the
> verified TimesFM 2.5 zip (858.8 MB → 928.5 MB ONNX, FP32 only) from GitHub
> Releases; `npx timesfm chronos2 setup` downloads the verified Chronos-2
> release zip (448.3 MB → 478.5 MB ONNX, with Hugging Face fallback);
> `npx timesfm chronos3 setup --size <tiny|mini|small|base|large>` downloads a
> Chronos-3 release package (default `small`; `large` is the int8 CPU graph).
> All accept `--source` (`github` / `huggingface` / `custom` / `auto` as
> applicable) and `--url` for mirrors, or the `TIMESFM_DOWNLOAD_SOURCE` /
> `TIMESFM_CHRONOS2_DOWNLOAD_SOURCE` / `TIMESFM_CHRONOS3_DOWNLOAD_SOURCE`
> environment variables.

### 2.2 Manual Export

```bash
pip install "timesfm[torch]" onnx onnxruntime torch
```

**Step 2: Run the export script**

```bash
# Basic usage — auto-download TimesFM 2.5 200M and export
python scripts/export-onnx.py --output models/timesfm-2.5.onnx

# Specify a version
python scripts/export-onnx.py \
  --model google/timesfm-2.5-200m-pytorch \
  --output models/timesfm-2.5.onnx

# Skip validation (faster)
python scripts/export-onnx.py \
  --output models/timesfm-2.5.onnx \
  --skip-validation
```

**Export flow**:

```
HuggingFace Hub              Local Disk
┌──────────────────┐        ┌──────────────────┐
│ google/           │ pip    │ models/           │
│ timesfm-2.5-      │──────→│ timesfm-2.5.onnx  │
│ 200m-pytorch      │ export │ (~928.5 MB)        │
│ (safetensors)     │        │                   │
└──────────────────┘        └──────────────────┘
      ~800 MB                   ~928.5 MB
```

**Step 3: Validate the model**

```bash
# Use Node.js model checker
node packages/timesfm-core/scripts/check-model.js \
  --model models/timesfm-2.5.onnx \
  --bench
```

Expected output:

```
============================================================
  timesfm-ts — ONNX Model Checker
============================================================
Model file:
  Size:   928.5 MB
  Status: ✅ Size matches TimesFM 2.5 200M (~928.5 MB)

ONNX Runtime:
  Load time: ~5000 ms
  Status:    ✅ Loaded successfully
============================================================
  ✅ Model ready for use with timesfm-ts
============================================================
```

### 2.3 Model File Specifications

| Property | Value                                                                                                              |
| -------- | ------------------------------------------------------------------------------------------------------------------ |
| Filename | `timesfm-2.5.onnx`                                                                                                 |
| Size     | 928.5 MB (928,507,482 bytes; 858.8 MB release zip)                                                                 |
| Format   | ONNX (opset 18)                                                                                                    |
| Input    | `inputs: [1, P, 64]` (float32; dynamic P ≤ 512 patches)                                                            |
| Output 1 | `input_emb: [1, P, 1280]`                                                                                          |
| Output 2 | `output_emb: [1, P, 1280]`                                                                                         |
| Output 3 | `output_ts: [1, P, 1280]` (128 steps×10 quantiles)                                                                 |
| Output 4 | `output_qs: [1, P, 10240]` (1024 steps×10 quantiles)                                                               |
| Backend  | ONNX Runtime: CPU / CUDA / DirectML                                                                                |
| Shape    | Dynamic sequence dimension (`dynamic_sequence: true`, capacity 512 patches); fixed 16-patch exports also supported |

Other model families (all verified by SHA-256 and byte size):

| Model     | Checkpoint sizes               | ONNX size (fp32 export)                | Release zip size            | Runtime support                     |
| --------- | ------------------------------ | -------------------------------------- | --------------------------- | ----------------------------------- |
| Chronos-2 | 120M (fp32)                    | 478.5 MB                               | 448.3 MB                    | Node.js + browser native backend    |
| Chronos-3 | tiny 25M, mini 46M, small 156M | 67.6 / 130.1 / 459.7 MiB               | 43.4 / 84.4 / 309.3 MB      | Node.js + browser native backend    |
| Chronos-3 | base 473M                      | 1463.1 MiB (+ external data)           | 1.01 GB                     | Node.js + browser (external data)   |
| Chronos-3 | large 1.5B                     | int8 CPU graph (31 MiB + 1.52 GB data) | 1.26 GB                     | Node.js + browser (int8 graph)      |
| Toto-2.0  | 4m / 22m / 313m                | 8.3 MiB / — / 17 MiB + 1.3 GB data     | 22.1 MB / 92.5 MB / 1.21 GB | Export-only (Python ONNX benchmark) |

### 2.4 Hardware Requirements

| Component      | Minimum      | Recommended       | Notes                                                                                                   |
| -------------- | ------------ | ----------------- | ------------------------------------------------------------------------------------------------------- |
| RAM            | 4 GB         | 8 GB+             | TimesFM 2.5 loads ~1.5 GB; Chronos-3 Base cross-learning peaks ~4.5 GB, Large int8 ~3.3 GB              |
| Disk           | 2 GB free    | SSD               | Per model: TimesFM 928.5 MB ONNX + temp zip; Chronos-3 Large 1.26 GB zip + extracted external data      |
| GPU (Optional) | 2 GB VRAM    | 4 GB+ VRAM        | TimesFM 2.5 supports CUDA/DirectML; Chronos-3 Large is published as a CPU int8 graph                    |
| CPU Mode       | ✅ Available | Slower but viable | Chronos-3 fp32 export of Large needs > 8 GB RAM; use float16 export + quantization (or the release zip) |
| Python         | ≥ 3.10       | ≥ 3.12 for Toto-2 | Only needed for local export / benchmark scripts; npm + `setup` commands need only Node.js              |

---

## 3. API Usage

### 3.1 TimesFMModel

Core class through which all operations are performed.

```typescript
import { TimesFMModel } from '@agentix-e/timesfm-core';
```

#### `fromPretrained(options)`

Load a pretrained model.

```typescript
const model = await TimesFMModel.fromPretrained({
  modelPath: './models/timesfm-2.5.onnx', // Required
  executionProvider: 'cpu', // Optional: 'cpu' | 'cuda' | 'dml'
  intraOpNumThreads: 0, // Optional: 0 = auto, 1 = deterministic default
  deterministic: false, // Optional: true defaults intraOpNumThreads to 1
  engine: undefined, // Optional: inject a custom IInferenceEngine (skips dynamic import)
});
```

**Lazy runtime loading**: `@agentix-e/timesfm-core` never statically depends on ONNX Runtime. The dynamic `import('@agentix-e/timesfm-node')` happens only when `fromPretrained()` is called without `engine`. If the optional package is absent, the call rejects with `RuntimeUnavailableError` (`code: 'ERR_RUNTIME_UNAVAILABLE'`). Hosts that integrate optionally can catch that code or `await import('@agentix-e/timesfm-node')` themselves before calling; tests and browsers can inject `engine` and never install the Node addon.

```typescript
import { TimesFMModel, isTimesFMError } from '@agentix-e/timesfm-core';

let model: TimesFMModel | null = null;
try {
  model = await TimesFMModel.fromPretrained({ modelPath: './models/timesfm-2.5.onnx' });
} catch (error) {
  if (!(isTimesFMError(error) && error.code === 'ERR_RUNTIME_UNAVAILABLE')) throw error;
  console.warn('TimesFM runtime unavailable — forecasting disabled');
}
```

**`forecastBatch(requests, sharedOptions?)`**: forecasts an ordered list of independent `{ horizon, inputs, options? }` requests. Every request is validated before any inference runs; results are index-aligned with `requests`; an empty list returns `[]`.

#### Browser runtime (`@agentix-e/timesfm-web`)

Browsers should import the core API from `@agentix-e/timesfm-core/browser`
(also re-exported by `@agentix-e/timesfm-web`). This entry excludes Node-only
modules (`node:fs`, `node:os`, `node:path`, downloaders), so bundlers targeting
`platform: browser` do not fail on Node built-ins. Supply a
`TimesFMWebInferenceEngine` directly to skip the dynamic Node runtime import:

```typescript
import {
  TimesFMModel,
  TIMESFM_25_CONFIG,
  createForecastConfig,
} from '@agentix-e/timesfm-core/browser';
import { TimesFMWebInferenceEngine, loadModelFromUrl } from '@agentix-e/timesfm-web';

const engine = new TimesFMWebInferenceEngine(TIMESFM_25_CONFIG, ['webgpu', 'wasm']);
const { buffer } = await loadModelFromUrl('/models/timesfm-2.5.onnx', {
  onProgress: (received, total) => console.log(`${received}/${total}`),
});
await engine.load(buffer);
const model = await TimesFMModel.fromPretrained({
  modelPath: '/models/timesfm-2.5.onnx',
  engine,
});
model.compile(createForecastConfig({ maxContext: 512, maxHorizon: 128 }, model.modelConfig));
const result = await model.forecast(24, [history]);
```

- Serve `onnxruntime-web`'s `ort.min.mjs` and matching `ort-wasm-simd-threaded.*`
  files from your origin (import map or bundler). Without an explicit
  `wasmPaths`, the engine builds the jsdelivr URL from the runtime's own
  `ort.env.version`.
- Threaded WASM requires cross-origin isolation (`COOP: same-origin`,
  `COEP: require-corp`); the fit is typically WASM single-threaded for the
  928.5 MB model.
- onnxruntime-web forbids concurrent `session.run()` calls on one session, so
  the engine serializes forward/warm-up calls; this is transparent to callers
  but explains the sequential execution of the flip-invariance pass.
- Chronos-2 and Chronos-3 run in the browser too: `createChronos2Forecaster`
  and `createChronos3Forecaster` from `@agentix-e/timesfm-web` accept the same
  options as their Node.js counterparts plus session options (`wasmPath`,
  `executionProviders`); the loaders reuse the engine's provider fallback and
  serialize `session.run()` calls:

```typescript
import { createChronos3Forecaster } from '@agentix-e/timesfm-web';

const forecaster = await createChronos3Forecaster(
  '/models/chronos-3-tiny.onnx',
  { trendDifferencing: true },
  { wasmPath: '/vendor/ort/', executionProviders: ['wasm'] },
);
const result = await forecaster.forecast({ targets: [history], horizon: 24 });
```

- `pnpm test:e2e` builds the packages, bundles them for the browser with
  esbuild and runs Playwright/Chromium against deterministic ONNX fixtures
  (TimesFM exact numeric assertions, autoregressive decoding, determinism,
  buffer loading, provider fallback, invalid-model error mapping; Chronos-3
  enhancements and trend differencing; Chronos-2 joint inference). Set
  `TIMESFM_WEB_E2E_MODEL` to include the full 928.5 MB model test.

#### `compile(config)`

Compile forecast configuration. Must be called before `forecast()`.

```typescript
import { createForecastConfig } from '@agentix-e/timesfm-core';

// Recommended: validate against the descriptor loaded with this model
model.compile(model.createForecastConfig({ maxContext: 512, maxHorizon: 256 }));

// Equivalent when the model uses the canonical descriptor
model.compile(createForecastConfig({ maxContext: 512, maxHorizon: 256 }, model.modelConfig));
```

#### `forecast(horizon, inputs)`

Execute forecast.

```typescript
const result = await model.forecast(
  24, // Forecast steps (must be ≤ maxHorizon)
  [
    new Float32Array([1.0, 2.0, 3.0 /* ... */]), // Series 1
    new Float32Array([10.0, 20.0 /* ... */]), // Series 2
  ],
);

// result.pointForecast[0] → Float32Array(24) — Series 1 median forecast
// result.pointForecast[1] → Float32Array(24) — Series 2 median forecast
// result.quantileForecast[0][1] → Float32Array(24) — Series 1 q10
// result.quantileForecast[0][9] → Float32Array(24) — Series 1 q90
```

#### `dispose()`

Release ONNX Runtime resources and GPU memory.

```typescript
await model.dispose();
```

### 3.2 Full Example: Single Series Forecast

```typescript
import { TimesFMModel, createForecastConfig } from '@agentix-e/timesfm-core';

async function main() {
  // Load
  const model = await TimesFMModel.fromPretrained({
    modelPath: './models/timesfm-2.5.onnx',
  });

  // Compile
  model.compile(
    createForecastConfig({
      maxContext: 512,
      maxHorizon: 256,
      normalizeInputs: true,
      useContinuousQuantileHead: true,
      forceFlipInvariance: true,
      inferIsPositive: true,
      fixQuantileCrossing: true,
    }),
  );

  // Prepare data — arbitrary length, may contain NaN
  const data = new Float32Array([100, 102, 105, NaN, 110, 108, 112 /* ... */]);

  // Forecast
  const { pointForecast, quantileForecast } = await model.forecast(24, [data]);

  // Use
  console.log('Forecast (median):', Array.from(pointForecast[0]));
  console.log('80% CI Lower:  ', Array.from(quantileForecast[0][1]));
  console.log('80% CI Upper:  ', Array.from(quantileForecast[0][9]));

  // Cleanup
  await model.dispose();
}

main();
```

### 3.3 Batch Forecasting

```typescript
// Forecast multiple series at once
const salesData = new Float32Array(/* ... */);
const revenueData = new Float32Array(/* ... */);
const usersData = new Float32Array(/* ... */);

const { pointForecast, quantileForecast } = await model.forecast(30, [
  salesData,
  revenueData,
  usersData,
]);

// pointForecast[0] → Sales forecast (30 steps)
// pointForecast[1] → Revenue forecast (30 steps)
// pointForecast[2] → Users forecast (30 steps)

// Ordered batch API (pre-validated; per-request horizons/options):
const outputs = await model.forecastBatch([
  { horizon: 12, inputs: [salesData] },
  {
    horizon: 30,
    inputs: [revenueData],
    options: { configOverrides: { forceFlipInvariance: false } },
  },
]);
// outputs[0].pointForecast[0].length === 12, outputs[1].pointForecast[0].length === 30

// Forecaster batch API (one series per element, input order preserved):
const perSeries = await forecaster.forecastBatch([salesData, revenueData, usersData], 30);
```

### 3.4 Evaluating Forecast Accuracy

```typescript
// Hold out the last H actual values as test set
const H = 24;
const train = actualData.slice(0, -H);
const test = actualData.slice(-H);

const { pointForecast, quantileForecast } = await model.forecast(H, [train]);
const pred = pointForecast[0];

// Compute metrics
let mae = 0,
  rmse = 0,
  withinCI = 0;
for (let i = 0; i < H; i++) {
  mae += Math.abs(test[i] - pred[i]);
  rmse += (test[i] - pred[i]) ** 2;
  if (test[i] >= quantileForecast[0][1][i] && test[i] <= quantileForecast[0][9][i]) {
    withinCI++;
  }
}
mae /= H;
rmse = Math.sqrt(rmse / H);

console.log(`MAE: ${mae.toFixed(2)}`);
console.log(`RMSE: ${rmse.toFixed(2)}`);
console.log(`80% CI Coverage: ${((withinCI / H) * 100).toFixed(1)}%`);
```

### 3.5 Covariate Forecasting (XReg)

XReg is built into `@agentix-e/timesfm-core` (also re-exported from
`@agentix-e/timesfm-node` and `@agentix-e/timesfm-web`). Import from the root
entry or the `@agentix-e/timesfm-core/xreg` subpath:

```typescript
import { TimesFMModel, createForecastConfig } from '@agentix-e/timesfm-core';
import { forecastWithCovariates } from '@agentix-e/timesfm-core'; // or from '@agentix-e/timesfm-node'

const model = await TimesFMModel.fromPretrained({
  modelPath: './models/timesfm-2.5.onnx',
});
model.compile(
  createForecastConfig({
    maxContext: 512,
    maxHorizon: 128,
  }),
);

const result = await forecastWithCovariates(model, {
  inputs: [salesData],
  // Dynamic numerical covariates — length = context + horizon
  dynamicNumericalCovariates: {
    temperature: [new Float32Array(/* length = context+H */)],
    price: [new Float32Array(/* length = context+H */)],
  },
  // Dynamic categorical covariates
  dynamicCategoricalCovariates: {
    dayOfWeek: [
      [
        /* length = context+H */
      ],
    ],
  },
  // Static covariates — one value per series
  staticCategoricalCovariates: {
    storeType: ['flagship'],
  },
  xregMode: 'xreg + timesfm', // Or 'timesfm + xreg'
  ridge: 0.1, // Ridge regularization
  normalizeXregTargetPerInput: true, // Default: per-series target z-scoring
  horizon: 24, // Optional explicit horizon (must match dynamic covariate lengths)
});
```

### 3.6 Multivariate Joint Forecasting

TimesFM 2.5 forecasts series independently. Joint multivariate forecasting is
provided by the residual dependence layer built into `@agentix-e/timesfm-core`
(also re-exported by `timesfm-node` / `timesfm-web`) and by the Chronos-2
backend in `@agentix-e/timesfm-node`.

#### Residual dependence layer (`@agentix-e/timesfm-core/multivariate`)

```typescript
import {
  calibrateDependence,
  forecastJoint,
  aggregateSampleQuantiles,
  eventProbability,
} from '@agentix-e/timesfm-core'; // or '@agentix-e/timesfm-node'

const dependence = await calibrateDependence((inputs, horizon) => model.forecast(horizon, inputs), {
  inputs: [seriesA, seriesB],
  horizon: 12,
  origins: 8,
  stride: 1,
  minContext: 64,
  fit: { temporalModel: 'auto', copula: 'auto', maxLag: 2 },
});

const joint = await forecastJoint(
  {
    forecast: (horizon, inputs) => model.forecast(horizon, inputs),
    forecastWithCovariates: (params) => model.forecastWithCovariates(params),
  },
  {
    inputs: [seriesA, seriesB],
    horizon: 12,
    dependence,
    samples: 200,
    seed: 42,
  },
);

const aggregate = aggregateSampleQuantiles(joint.samples, [0.5, 0.5]);
const pIncrease = eventProbability(
  joint.samples,
  (paths) => paths[0]![0]! > paths[0]![11]! && paths[1]![0]! > paths[1]![11]!,
);
```

Covariates can be passed via `covariates` (forwarded to
`forecastWithCovariates`) with the top-level `horizon` always applied.

#### Native Chronos-2 backend (`@agentix-e/timesfm-node`)

Requires an external Chronos-2 ONNX export (Apache-2.0 weights). Download and
verify it with the built-in downloader:

```bash
npx timesfm chronos2 setup                                       # auto: GitHub Release → HF fallback
npx timesfm chronos2 setup --source huggingface                  # upstream Hugging Face ONNX
npx timesfm chronos2 setup --source custom --url ./local/chronos-2.onnx
pnpm download:chronos2-model --output ./models/chronos-2.onnx
# or programmatically:
# downloadChronos2Model({ outputPath: './models/chronos-2.onnx', source: 'auto' })
```

```typescript
import { createChronos2Forecaster } from '@agentix-e/timesfm-node';

const forecaster = await createChronos2Forecaster('./models/chronos-2.onnx');
const result = await forecaster.forecast({
  targets: [seriesA, seriesB],
  horizon: 24,
  covariates: [{ name: 'driver', history: driverHistory, future: driverFuture }],
});
console.log(result.pointForecast, result.quantileForecast, result.nativeQuantiles);
await forecaster.dispose();
```

#### Native Chronos-3 backend (`@agentix-e/timesfm-node`)

Chronos-3 (`amazon/chronos-3-{tiny,mini,small,base,large}`, 25M / 46M / 156M /
473M / 1.5B, Apache-2.0) runs through the Node.js and browser runtimes. The
published release packages can be downloaded and verified in one step:

```bash
npx timesfm chronos3 setup --size small        # tiny | mini | small (default) | base | large
pnpm download:chronos3-model -- --size base
```

They can also be exported locally from the public weights (univariate path):

```bash
pip install "chronos-forecasting==3.0.0" torch numpy
pnpm export:chronos3    # writes models/chronos-3-tiny.onnx
python3 scripts/export-chronos3-onnx.py --model amazon/chronos-3-mini \
  --output models/chronos-3-mini.onnx
```

Chronos-3 Large (1.5B) needs a two-step CPU path: a float32 export exceeds
8 GB RAM (the checkpoint is ~6 GB in fp32), so export in float16
(`--dtype float16`, ~1.0 GB load), then convert with
`scripts/quantize-chronos3-onnx.py` (streams fp16 → fp32, per-channel int8
MatMul weights; `--fp32-only` for exact fp32 promotion). The int8 graph runs
on CPU at 0.34 s per 2048-step row (0.45% weight error) and scores normMASE
0.6237 / WQL 0.1749 with cross-learning; Small cross-learning remains best
(0.6153). The `large` release package already contains this int8 graph.

```typescript
import { createChronos3Forecaster } from '@agentix-e/timesfm-node';

const forecaster = await createChronos3Forecaster('./models/chronos-3-tiny.onnx');
const result = await forecaster.forecast({ targets: [history], horizon: 24 });
console.log(result.pointForecast, result.quantileForecast, result.nativeQuantiles);
await forecaster.dispose();
```

Symmetric negation averaging, 4× context upsampling for histories ≤1024 steps,
non-negativity clipping and integer snapping are on by default (matching the
official pipeline) and can be disabled through `Chronos3Options`; trend
differencing is available via `trendDifferencing` (default `false`, matching
official `predict()`; enable per call for daily or coarser data). The exported
graph takes dynamic batches and a `group_ids` input; pass `crossLearning: true`
to forecast a rolling-window group jointly (the official GIFT-Eval protocol).
Text steering, aggregation heads and future covariates are not exported.
TimesFM-3 is intentionally unsupported for license reasons.

The CLI exposes the same backend for CSV forecasting:

```bash
timesfm forecast --backend chronos3 --model ./models/chronos-3-tiny.onnx \
  --trend-differencing --horizon 24 data.csv
```

#### Export-only Toto-2.0 benchmark (`scripts/export-toto2-onnx.py`)

Toto-2.0 (4M / 22M / 313M, Apache-2.0) has no TypeScript runtime loader; its
ONNX export is used to reproduce the GIFT-Eval subset scores with ONNX Runtime
CPU. It requires Python ≥ 3.12.

```bash
pip install toto-2 torch onnx onnxruntime onnxscript numpy
pnpm export:toto2 -- --size 313m --output models/toto-2.0-313m.onnx
python3 scripts/benchmark-toto2-onnx.py \
  --model models/toto-2.0-313m.onnx \
  --data ~/.cache/tsfm-bench/gifteval-subset-50.jsonl \
  --context 4096 --batch-size 4 --output-json toto2-313m.json
```

The 313m graph at native 4096 context scores normMASE 0.6415 / WQL 0.1803 /
MAE 150.96 on the 940-window subset, behind Chronos-3 Small cross-learning
(0.6153 / 0.1725 / 142.70).

### 3.7 Hierarchical Reconciliation

```typescript
import { TimesFMModel, reconcileForecast } from '@agentix-e/timesfm-core';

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
console.log(result.reconciled.total.pointForecast);
```

### 3.8 Benchmark Protocol Evaluation

The `@agentix-e/timesfm-core/benchmarks` subpath (also re-exported from root
entries and `/benchmarks` on node/web) converts fev-bench, GIFT-Eval and ProbTS
exports into canonical causal episodes and scores them:

```typescript
import { loadFevEpisodes, evaluateEpisode, evaluateSuite } from '@agentix-e/timesfm-core';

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

---

### 3.9 Deterministic Forecasting, Validation & Lifecycle

#### Deterministic mode

```typescript
import {
  createTimesfmForecaster,
  serializeForecast,
  forecastFingerprint,
} from '@agentix-e/timesfm-core';

const model = await TimesFMModel.fromPretrained({ modelPath, deterministic: true });
model.compile(createForecastConfig({ maxContext: 512, maxHorizon: 256 }));

const forecaster = createTimesfmForecaster({
  model,
  seed: 42,
  roundDigits: 6, // default 6; null disables; integer in [0, 12]
});
const result = await forecaster.forecast(24, [data]);
const json = forecaster.serialize(result); // canonical JSON
const hash = forecastFingerprint(result, { roundDigits: 6 }); // 8-char hex
await forecaster.dispose();
```

- `deterministic: true` on `fromPretrained()` sets `intraOpNumThreads: 1` on the default Node engine unless `intraOpNumThreads` is passed explicitly. Univariate forecasting is already deterministic for identical inputs and session settings; `seed` is consumed by stochastic workflows (`forecastJoint()`), and a per-call `seed` overrides the forecaster seed.
- `roundForecastOutput(output, digits)` rounds `pointForecast`, `quantileForecast`, `backcast` and `xregOutputs`; `-0` becomes `0`; non-finite values pass through untouched.
- `serializeForecast(output, options)` / `forecaster.serialize(output)` sorts keys, converts typed arrays to arrays, and excludes wall-clock fields (`predictedAt`, `generatedAt`, `createdAt`, `updatedAt`, `timestamp`, `serverTime`) by default. Pass `{ excludeWallClock: false }` to keep them, or customise with `wallClockFields` / `extraExcludedFields`.
- Stable fields across processes: `pointForecast`, `quantileForecast`, `backcast`. Canonical JSON for identical inputs and rounding settings is byte-identical across runs/processes.

#### Input validation and context requirements

```typescript
import {
  assertForecastable,
  validateForecastRequest,
  RECOMMENDED_MIN_CONTEXT_PER_HORIZON,
} from '@agentix-e/timesfm-core';

const issues = validateForecastRequest(
  { horizon: 24, inputs: [data] },
  {
    maxHorizon: 256,
    minContextLength: 32,
    minContextPerHorizon: RECOMMENDED_MIN_CONTEXT_PER_HORIZON, // 4 → context >= 96
  },
);
assertForecastable({ horizon: 24, inputs: [data] }, { maxHorizon: 256 });
```

| Rule                                              | Default                                        | Error code             |
| ------------------------------------------------- | ---------------------------------------------- | ---------------------- |
| Inputs array non-empty, series array-like         | enforced                                       | `ERR_CONTEXT_INVALID`  |
| `series.length >= minContextLength`               | `1`                                            | `ERR_CONTEXT_INVALID`  |
| Recommended context length                        | `32` (one input patch)                         | —                      |
| `series.length >= horizon * minContextPerHorizon` | `0` (disabled; recommended `4`)                | `ERR_CONTEXT_INVALID`  |
| Horizon is a positive finite integer              | enforced                                       | `ERR_HORIZON_INVALID`  |
| `horizon <= maxHorizon`                           | compiled ceiling (rounded up to 128 multiples) | `ERR_HORIZON_EXCEEDED` |

Short series are not rejected by default — the pipeline left-pads them with a validity mask. Choose stricter gates via `createTimesfmForecaster({ minContextLength, minContextPerHorizon })` when a host needs them. `validateForecastRequest` returns all issues at once; `assertForecastable` throws the first as a typed error.

#### Lifecycle and caching

```typescript
const sharedModel = await TimesFMModel.fromPretrained({ modelPath });
sharedModel.compile(createForecastConfig({ maxContext: 512, maxHorizon: 256 }));

// One wrapper per model; ownsModel defaults to false.
const forecaster = createTimesfmForecaster({ model: sharedModel, seed: 7 });
const output = await forecaster.forecast(24, [data]);
await forecaster.dispose(); // idempotent; does not dispose sharedModel

// Later use throws ForecasterDisposedError:
// await forecaster.forecast(24, [data]);

await sharedModel.dispose(); // release ONNX session when shutting down
```

- Load and compile **once per process**; the model holds ~1.5 GB RAM (928.5 MB ONNX + activations). Reuse the session across requests and multiple forecasters.
- Sessions are process-local: multiple replicas or worker processes each need their own model instance. Within a process, concurrent `forecast()` calls are safe; `compile()` mutates shared config, so call it at startup.
- With `ownsModel: true`, `forecaster.dispose()` also disposes the model.
- `model.forecastBatch` / `forecaster.forecastBatch` validate every request before executing inference and preserve input order; empty inputs return `[]`.

#### Error taxonomy

All errors extend `TimesFMError` and expose a stable `code`; `isTimesFMError(err)` performs a cross-realm check.

| Error class                        | Code                                     |
| ---------------------------------- | ---------------------------------------- |
| `ModelNotFoundError`               | `ERR_MODEL_NOT_FOUND`                    |
| `RuntimeUnavailableError`          | `ERR_RUNTIME_UNAVAILABLE`                |
| `ModelNotCompiledError`            | `ERR_MODEL_NOT_COMPILED`                 |
| `ConfigValidationError`            | `ERR_CONFIG_INVALID`                     |
| `InvalidHorizonError`              | `ERR_HORIZON_INVALID`                    |
| `HorizonExceededError`             | `ERR_HORIZON_EXCEEDED`                   |
| `InvalidContextError`              | `ERR_CONTEXT_INVALID`                    |
| `DownloadError` / `ProxyAuthError` | `ERR_DOWNLOAD_FAILED` / `ERR_PROXY_AUTH` |
| `ChecksumMismatchError`            | `ERR_CHECKSUM_MISMATCH`                  |
| `InferenceError`                   | `ERR_INFERENCE_FAILED`                   |
| `HierarchyValidationError`         | `ERR_HIERARCHY_INVALID`                  |
| `CovariateError`                   | `ERR_COVARIATE`                          |
| `ForecasterDisposedError`          | `ERR_FORECASTER_DISPOSED`                |

### 3.10 Rolling-Origin Accuracy Suite

`evaluateAccuracySuite()` (also available from `@agentix-e/timesfm-core/benchmarks`) scores a model and classical baselines on shared strictly-causal rolling-origin episodes using the GIFT-Eval metric definitions.

```typescript
import { evaluateAccuracySuite } from '@agentix-e/timesfm-core';

const summary = await evaluateAccuracySuite([{ id: 'sales', series: history }], model, {
  horizon: 14,
  frequency: 'D',
  seasonality: 7,
  maxWindows: 3,
  max_context_length: 512,
});
console.log(summary.methods.model.mase); // seasonal-naive scaled MAE
console.log(summary.ratios.mae_vs_naive); // < 1 means better than naive
console.log(summary.methods.model.coverage80); // empirical 80% interval coverage
```

- `buildAccuracyEpisodes()` generates cutoffs with the same semantics as the protocol loaders (`window_step_size`, `min_context_length`, `max_context_length`, optional `maxWindows`).
- Baselines: `naive` (last value), `seasonal-naive` (last season's value) and `mean` (in-sample mean). Quantile paths for baselines are the baseline point plus empirical quantiles of one-step in-sample residuals, so MASE/WQL/coverage are evaluated without future leakage.
- `scoreAccuracyForecast()` returns `mae`, `rmse`, `mase`, `wql` and `coverage80` for one episode; `evaluateAccuracySuite()` aggregates means per method and computes model/baseline ratios.
- CLI benchmark: `pnpm benchmark:accuracy` (or `tsx scripts/accuracy-benchmark.mts --json accuracy-report.json --md accuracy-report.md --check`) evaluates bundled monthly/daily/hourly datasets and deterministic fixtures. The `--check` gate requires `mae_vs_naive < 1`, `wql_vs_naive < 1`, `mase < 1` and 80% coverage within `0.70..0.95` for every suite.

### 3.11 GIFT-Eval Head-to-Head Benchmark

`packages/timesfm-core/src/benchmarks/gift-eval.ts` implements the GIFT-Eval /
fev metric surface on raw parquet windows so TimesFM 2.5 and the Chronos-2
backend can be compared under one protocol:

```typescript
import {
  scoreGiftEvalWindow,
  summarizeGiftEval,
  compareGiftEvalScores,
  giftEvalBaselineForecast,
  seasonalityFromFreq,
  truncateGiftEvalContext,
} from '@agentix-e/timesfm-core/benchmarks';

const window = {
  config: 'ett1_H_short',
  frequency: 'H',
  history,
  future,
};
const context = truncateGiftEvalContext(window.history, 2048);
const modelForecast = await runModel(context, window.future.length); // { point, quantiles: [q10..q90] }
const modelScores = scoreGiftEvalWindow(window, modelForecast);
const baselineScores = scoreGiftEvalWindow(
  window,
  giftEvalBaselineForecast(window, 'seasonal-naive'),
);
const summary = summarizeGiftEval([modelScores]);
const comparison = compareGiftEvalScores([modelScores], [baselineScores]);
console.log(summary.wql, comparison.wqlRatio, seasonalityFromFreq(window.frequency));
```

- **Metric definitions**: MASE uses GluonTS seasonality derived from the raw
  frequency when `window.seasonality` is omitted (`15T → 96`, `10T → 144`,
  `H → 24`, `D → 1`, `W → 1`, `M → 12`, `Q → 4`, `A → 1`, `B → 5`, with
  multipliers required to divide the base period); WQL averages pinball loss
  (×2) over q10..q90 normalized by `mean|y|`; NaN future values are masked and
  forecasts must be finite.
- **Paired comparison**: `compareGiftEvalScores` pairs windows by position and
  reports geometric-mean ratios plus win/tie/loss counts for WQL and MAE.
- **Benchmark CLI**: `pnpm benchmark:gift-eval --data <subset.jsonl> --timesfm-model <onnx> --chronos-model <onnx>` runs the deterministic subset created by `python3 scripts/prepare-gift-eval-subset.py --input-dir <parquet-dir> --output <subset.jsonl>` (97 configs × 50 windows, 4145 windows) and writes `docs/benchmark/gift-eval-head-to-head.{json,md}`; the cache is streamed as schema 4 NDJSON and is resumable per model. On the full 50-window report Chronos-3 Small cross-learning is the best single model (normMASE **0.6855** / WQL **0.2002**), ahead of Mini (0.6990), Tiny (0.7029), Chronos-2 (0.7091) and TimesFM 2.5 (0.7135); excluding `bitbrains_fast_storage_5T_short` the ordering matches the leaderboard (Small 0.6744, Mini 0.6861, Tiny 0.6951, Chronos-2 0.7017, TimesFM 0.7133). See `docs/benchmark/GIFT-EVAL.md` for the protocol, measured results and the gap to the public leaderboard.

### 3.12 Forecast Ensembling

Combine probabilistic forecasts from multiple backends (for example the shipped
TimesFM 2.5 and Chronos-2 ONNX models) on the same horizon:

```typescript
import {
  combineQuantileForecasts,
  AdaptiveEnsemble,
  type EnsembleForecastLike,
} from '@agentix-e/timesfm-core';

const timesfm = await model.forecast(24, [history]);
const chronos = await chronosForecaster.forecast({ targets: [history], horizon: 24 });

const components: EnsembleForecastLike[] = [
  { point: timesfm.pointForecast[0]!, quantiles: timesfm.quantileForecast[0]!.slice(1) },
  { point: chronos.pointForecast[0]!, quantiles: chronos.quantileForecast[0]!.slice(1) },
];

// Label-free weighted quantile averaging (Vincentization)
const blended = combineQuantileForecasts(components, [0.5, 0.5]);

// Optional online weights from realised per-window losses (causal feedback)
const adaptive = new AdaptiveEnsemble(2, { learningRate: 0.5, minWeight: 0.2 });
const nextForecast = combineQuantileForecasts(components, adaptive.weights);
adaptive.update([wqlTimesfm, wqlChronos]); // labels only from past windows
```

- `combineQuantileForecasts` blends the point path and all nine quantile paths with normalized weights; non-finite values are handled position-by-position with finite-weight renormalization.
- `AdaptiveEnsemble` implements the Hedge update `w_i <- w_i * exp(-eta * loss_i)` with an optional `minWeight` floor (`0 <= minWeight < 1/count`), initial weights and `reset()`.
- `FeatureGatedCombiner` blends components with softmax feature-gate weights; it validates shapes and finiteness and ships no pre-fitted weights (leave-one-config-out validation degraded WQL 0.1725 → 0.1746).
- Planning helpers in the same module encode the measured ablations: `profileSeries(history, frequency, horizon)`, `recommendForecastPlan(profile, capabilities, options)`, `memoryAwareBatchSize(contextLength, maxBatchSize, patchBudget, patchSize)` and `isDailyOrCoarserFrequency(freq)`; see `packages/timesfm-core/README.md`.
- On the 940-window GIFT-Eval subset with Chronos-3's official `predict_df` pipeline (including trend differencing for daily or coarser data and cross-learning group attention) and the official per-config WQL / macro-over-config aggregation, Chronos-3 Tiny reaches MAE **146.70**, WQL **0.1798** and normalized MASE **0.6520** versus 0.1913 / 0.6765 (TimesFM 2.5) and 0.1799 / 0.6621 (Chronos-2); independent Tiny scores 151.26 / 0.1825 / 0.6603. Larger Apache-2.0 checkpoints improve the independent protocol to WQL 0.1774 / normMASE 0.6448 / MAE 149.59 (Mini) and 0.1747 / 0.6422 / 151.51 (Small, MASE 3.051); with cross-learning Mini reaches 0.1756 / 0.6398 / 145.13 and Small **0.1725** / **0.6153** / **142.70** (MASE 2.933), the best CPU result, while Base (batch 16) reaches 0.1756 / 0.6492 / 164.80. Small with its native 32768 context reaches normMASE **0.6407** / MAE 149.38 independent and 0.6164 / 142.07 with cross-learning (2048 cross-learning remains canonical). Equal-weight blending of TimesFM 2.5 + Chronos-2 reaches WQL 0.1822 / normMASE 0.6580; Chronos-2 + Chronos-3 Tiny (cross) reaches normMASE **0.6484** (WQL 0.1776); Small + Mini (independent) reaches 0.6413 / WQL 0.1758; TimesFM 2.5 + Chronos-3 Mini gives the best independent macro MAE **147.42**. Chronos-3 Large (1.5B, float16 export + int8 CPU conversion) reaches normMASE **0.6237** / WQL 0.1749 / MAE 145.89 with 8-row cross-learning batches (Small with the same 8-row batches scores 0.6197); third-party TiRex-2 (Apache-2.0 ONNX) reaches 0.6672 raw and 0.6623 with its official post-processor, behind both Tiny and Small cross-learning. Causal Hedge (WQL 0.1737), per-config weight oracles (0.1705–0.1721) and leave-one-config-out feature gating (0.1746) do not beat Small cross-learning. Full sweeps, trend/cross-learning/native-context ablations, size scaling, quantization and paired bootstrap intervals are in `docs/benchmark/GIFT-EVAL.md` and `docs/benchmark/gift-eval-head-to-head.md`.

### 3.13 Multi-Model Orchestration and Offline Adaptive Recommendation

`@agentix-e/timesfm-core` (and the node/web/browser entries) exports an
orchestration layer that runs several named backends over the same series,
builds group-level evidence, chooses a routing or ensemble plan (deterministic
heuristic, learned router or optional LLM) and applies it to produce one
recommended forecast per series. Full design and security notes:
`docs/ORCHESTRATION.md`.

```typescript
import {
  orchestrateForecasts,
  createOpenAiCompatibleAdvisorClient,
  LlmForecastAdvisor,
  type OrchestrationModel,
  type OrchestrationSeries,
} from '@agentix-e/timesfm-core';

const models: OrchestrationModel[] = [
  { name: 'timesfm-2.5', forecast: (s) => runTimesfm(s) },
  { name: 'chronos-2', forecast: (s) => runChronos2(s) },
  { name: 'chronos-3-small', forecast: (s) => runChronos3(s) },
];
const series: OrchestrationSeries[] = [
  { id: 's1', group: 'retail_daily', frequency: 'D', history, horizon: 28, future },
];

// Offline heuristic policy (no network, deterministic)
const outcome = await orchestrateForecasts({ models, series, concurrency: 2, metric: 'wql' });
console.log(outcome.plan, outcome.recommendedMetrics, outcome.recommendedNormalizedMase);

// Optional OpenAI-compatible LLM advisor (DeepSeek / Zhipu / local server)
const advisor = new LlmForecastAdvisor(
  createOpenAiCompatibleAdvisorClient({
    baseUrl: process.env.TIMESFM_LLM_BASE_URL, // e.g. https://api.deepseek.com/v1
    model: process.env.TIMESFM_LLM_MODEL, // e.g. deepseek-chat
    // apiKey defaults to TIMESFM_LLM_API_KEY; never logged or serialized
  }),
  { metric: 'wql', allowFallback: true },
);
const advised = await orchestrateForecasts({ models, series, advisor });
```

- `runParallelOrchestration` runs all `(model, series)` jobs with a bounded worker pool, isolates failures per job, memoizes forecasts in a caller-supplied cache and reports per-model GIFT-Eval summaries.
- `buildAdvisorInput` exposes aggregate per-group metrics and `SeriesProfile` statistics only; raw observations are never included in prompts.
- `heuristicAdvisorPlan` selects the lowest-loss model per group with a runner-up-margin confidence, or with `{ policy: 'blend', temperature: 0.2, topK: 3 }` blends the top-K models with scale-free softmax weights; on the 97-config × 50-window holdout split best-fixed Small leads (0.6815 normMASE / 0.0683 WQL / 764.63 MAE), selection reaches 0.6819, and the blend reaches 0.6821 with a slight WQL gain (0.0678 vs 0.0683) at higher MAE (791.33); `orchestrateForecasts({ heuristic })` forwards those options. `applyAdvisorPlan` also applies advisor-supplied weighted ensembles (`combineQuantileForecasts`), skipping failed members and renormalizing the remaining weights.
- `createRollingOriginSeries` cuts causal, sequential, non-overlapping validation windows from each history tail, and `orchestrateForecasts({ backtest })` uses those windows as evidence so the plan adapts to unlabeled series; the outcome reports the backtest summary.
- `orchestrateForecasts({ advisor })` accepts any `ForecastAdvisor`; `createForecastAdvisor` adapts a host function (optimizer, remote service) and plans it returns use `source: 'custom'`. `LlmForecastAdvisor` implements the same contract and additionally supports custom `buildPrompt` / `parsePlan` hooks plus any `AdvisorLlmClient` transport.
- `LearnedRouterAdvisor` is the built-in learned router: `extractRouterFeatures` builds a 48 + 3K label-free feature vector per series, `fitLearnedRouter` trains one ridge regression per model from `buildLearnedRouterSamples` (leave-one-out group evidence), `LearnedRouterModel` predicts/chooses/weights models and round-trips through validated JSON, and the advisor emits per-series `select` or `blend` decisions (`source: 'learned'`). Series decisions take precedence over group and global decisions (`resolveAdvisorDecision`), and `orchestrateForecasts({ backtest })` combines backtest group evidence with production-run series features. No pre-fitted weights are shipped; on the 97-config × 50-window holdout the built-in ridge router reaches 0.6811 / 0.0707 / 851.52 (WQL objective) and 0.6843 / 0.0736 / 933.61 (MASE objective), behind best-fixed Small (0.6815 / 0.0683 / 764.63).
- `LlmForecastAdvisor` validates responses strictly (`parseAdvisorPlan` rejects unknown groups/models, duplicate decisions, invalid modes and weights) and falls back to the heuristic (selection by default, or `heuristic: { policy: 'blend' }`) when the endpoint fails unless `allowFallback: false`; failures raise `LlmAdvisorError` (`ERR_LLM_ADVISOR`).
- `AgenticAdvisor` runs a bounded tool-using loop over label-free evidence: `AgentTool` tools (`model_overview`, `list_groups`, `group_metrics`, `bootstrap_margins`, `evaluate_candidate`) feed a deterministic CPU policy (`createDeterministicAgentPolicy`) or an LLM ReAct policy (`createLlmAgentPolicy` over any `AdvisorLlmClient`), and the reserved `submit_plan` action records an audit `trace` on the plan. `orchestrateForecasts({ backtest })` passes the validation run/series as `AdvisorRecommendContext`; failures fall back to the heuristic unless `allowFallback: false` (`AgenticAdvisorError`, `ERR_AGENTIC_ADVISOR`). On the 97-config × 50-window holdout the deterministic agent reproduces the heuristic selection on both objectives (WQL 0.0685 / normMASE 0.6885 / MAE 767.34; MASE 0.0691 / 0.6819 / 767.34) with an 8-step trace. `scripts/benchmark-gate-stability.mts` sweeps the confidence gate across validation fractions and seeds; the default stays `minConfidence: 0`.
- Plans contain only group ids, model names and weights, so a plan built from a labeled rolling-origin backtest (or built-in `backtest` windows) can be saved and applied later to new unlabeled series in the same group; groups without a decision use `plan.defaultModel`. The recommended blend configuration uses MASE evidence (`metric: 'mase'`) with `policy: 'blend'`.

---

## 4. CLI Tools

### Downloading Models

```bash
# TimesFM 2.5 (default source: GitHub Release zip)
npx @agentix-e/timesfm-cli setup
npx @agentix-e/timesfm-cli setup --source custom --url https://mirror.internal/timesfm-onnx-2.5.zip

# Chronos-2 (default source: auto = GitHub Release zip → Hugging Face fallback)
npx @agentix-e/timesfm-cli chronos2 setup
npx @agentix-e/timesfm-cli chronos2 setup --source huggingface
npx @agentix-e/timesfm-cli chronos2 setup --source custom --url ./local/chronos-2.onnx

# Chronos-3 (tiny | mini | small | base | large; default small)
npx @agentix-e/timesfm-cli chronos3 setup
npx @agentix-e/timesfm-cli chronos3 setup --size large
npx @agentix-e/timesfm-cli chronos3 setup --size base --source custom --url https://mirror.internal/chronos-3-base-onnx.zip
```

All three commands honour the shared proxy flags (`--proxy-url`,
`--proxy-username`, `--proxy-password`) and env vars, and the
`TIMESFM_DOWNLOAD_SOURCE` / `TIMESFM_CHRONOS2_DOWNLOAD_SOURCE` /
`TIMESFM_CHRONOS3_DOWNLOAD_SOURCE` / `TIMESFM_CHRONOS3_MODEL_SIZE` environment
variables. There is no quantized TimesFM asset: TimesFM 2.5 is FP32 only.

### Basic Usage

```bash
# Forecast from CSV
npx @agentix-e/timesfm-cli forecast \
  --model ./models/timesfm-2.5.onnx \
  --horizon 24 \
  input.csv

# Specify output file
npx @agentix-e/timesfm-cli forecast \
  --model ./models/timesfm-2.5.onnx \
  --horizon 52 \
  --output forecasts.csv \
  input.csv

# JSON format output
npx @agentix-e/timesfm-cli forecast \
  --model ./models/timesfm-2.5.onnx \
  --horizon 24 \
  --output-format json \
  --output forecasts.json \
  input.csv

# Specify columns to forecast and date column
npx @agentix-e/timesfm-cli forecast \
  --model ./models/timesfm-2.5.onnx \
  --horizon 24 \
  --date-col date \
  --value-cols sales,revenue \
  input.csv
```

### Multi-Model Orchestration

```bash
# Run TimesFM, Chronos-2 and Chronos-3 over the same CSV and route per group
npx @agentix-e/timesfm-cli orchestrate \
  --timesfm-model ./models/timesfm-2.5.onnx \
  --horizon 24 --models timesfm,chronos2,chronos3 \
  --metric wql --output forecasts.json input.csv

# Learned router (serialized LearnedRouterModel JSON)
npx @agentix-e/timesfm-cli orchestrate --horizon 24 \
  --models timesfm,chronos2 --advisor learned \
  --router-model router.json --learned-mode blend input.csv

# LLM advisor (credentials only from the environment)
TIMESFM_LLM_BASE_URL=https://api.deepseek.com/v1 TIMESFM_LLM_MODEL=deepseek-chat \
TIMESFM_LLM_API_KEY=... npx @agentix-e/timesfm-cli orchestrate \
  --horizon 24 --models timesfm,chronos2 --advisor llm input.csv

# Deterministic agentic advisor (CPU tool loop with an audit trace)
npx @agentix-e/timesfm-cli orchestrate --horizon 24 \
  --models timesfm,chronos2,chronos3 --advisor agentic \
  --agentic-gate 0.05 --agentic-max-steps 8 input.csv
```

`orchestrate` cuts a causal rolling-origin backtest from each history
(`--backtest-folds`, disable with `--no-backtest`), derives a routing plan with
the heuristic, a serialized learned router, an OpenAI-compatible LLM advisor or
the deterministic/LLM agentic advisor (`--advisor agentic|agentic-llm`,
`--agentic-gate`, `--agentic-max-steps`, `--agentic-bootstrap-samples`), and
writes JSON (`plan`, per-series `model`/`weights`, `point_forecast`,
`q10`..`q90`, `models_summary`, `backtest`) or CSV. Heuristic selection can be
tuned with `--heuristic-policy`, `--heuristic-temperature`,
`--heuristic-top-k` and the confidence gate `--heuristic-min-confidence`
(low-margin groups inherit the default model). See
`packages/timesfm-cli/README.md` for the complete option table.

### CLI Parameters

| Parameter                       | Required | Description                          |
| ------------------------------- | -------- | ------------------------------------ |
| `-m, --model <path>`            | ✅       | ONNX model file path                 |
| `-H, --horizon <n>`             | ✅       | Number of forecast steps             |
| `-d, --date-col <name>`         | ❌       | Date column name (default: date)     |
| `-v, --value-cols <names>`      | ❌       | Comma-separated value column names   |
| `-o, --output <path>`           | ❌       | Output file path                     |
| `--output-format <fmt>`         | ❌       | Output format: csv or json           |
| `--context <n>`                 | ❌       | Max context length (default: 512)    |
| `--no-normalize`                | ❌       | Disable input normalization          |
| `--no-flip-invariance`          | ❌       | Disable flip invariance              |
| `--no-positive`                 | ❌       | Disable non-negative constraint      |
| `--no-fix-quantile-crossing`    | ❌       | Disable quantile crossing fix        |
| `--no-continuous-quantile-head` | ❌       | Disable continuous quantile head     |
| `--backend <timesfm\|chronos3>` | ❌       | Forecast backend (default `timesfm`) |
| `--trend-differencing`          | ❌       | Enable Chronos-3 trend differencing  |
| `--proxy-url <url>`             | ❌       | Proxy URL for model auto-download    |
| `--proxy-username <user>`       | ❌       | Proxy authentication username        |
| `--proxy-password <pass>`       | ❌       | Proxy authentication password        |

`orchestrate` has its own option table (models, advisors, LLM/agentic settings,
backtest folds, outputs); see [`packages/timesfm-cli/README.md`](../packages/timesfm-cli/README.md)
and Section 4 above.

### CSV Input Format

```csv
date,value
2024-01-01,100
2024-01-02,102
2024-01-03,105
2024-01-04,
2024-01-05,110
```

- Supports missing values (empty or NaN) → automatic linear interpolation
- First column defaults to date column (configurable)
- Remaining numeric columns are forecasted individually

### CSV Output Format

```csv
series_id,horizon_step,point_forecast,q10,q50,q90
value,1,112.3,108.1,112.3,116.5
value,2,114.1,109.3,114.1,118.9
...
```

### JSON Output Format

```json
{
  "model": "timesfm-2.5",
  "horizon": 24,
  "series": {
    "value": {
      "point_forecast": [112.3, 114.1, ...],
      "lower_80": [108.1, 109.3, ...],
      "upper_80": [116.5, 118.9, ...],
      "quantiles": {
        "q10": [...], "q20": [...], /* ... */ "q90": [...]
      }
    }
  }
}
```

---

## 5. Configuration Reference

### ForecastConfig Full Parameters

```typescript
interface ForecastConfig {
  maxContext: number; // Max context length (auto-padded to multiple of 32)
  maxHorizon: number; // Max forecast length (auto-padded to multiple of 128)
  normalizeInputs: boolean; // Input z-score normalization (recommended)
  perCoreBatchSize: number; // Per-core batch size (default 1)
  useContinuousQuantileHead: boolean; // Continuous quantile head (recommended)
  forceFlipInvariance: boolean; // Flip invariance (recommended)
  inferIsPositive: boolean; // Non-negative constraint (default on)
  fixQuantileCrossing: boolean; // Quantile crossing fix (recommended)
  returnBackcast: boolean; // Return backcast (needed for covariates)
}
```

### Recommended Configuration

```typescript
// Production
createForecastConfig({
  maxContext: 512,
  maxHorizon: 256,
  normalizeInputs: true,
  perCoreBatchSize: 1,
  useContinuousQuantileHead: true,
  forceFlipInvariance: true,
  inferIsPositive: true,
  fixQuantileCrossing: true,
  returnBackcast: false,
});
```

### Context Length Recommendations

| Scenario                | maxContext | Notes                    |
| ----------------------- | ---------- | ------------------------ |
| Quick prototyping       | 128        | Second-level forecast    |
| Daily data (~1 year)    | 256-512    | Good balance             |
| Daily data (~2-3 years) | 512-1024   | Standard production      |
| High-frequency data     | 1024-4096  | More accurate but slower |
| Extreme                 | 4096-16384 | TimesFM 2.5 upper limit  |

---

## 6. Output Description

### Output Shapes

```
pointForecast:    [numSeries, horizon]           — Median forecast
quantileForecast: [numSeries, horizon, 10]       — Full quantile distribution
```

### Quantile Indices

| Index | Meaning  | Usage                                   |
| ----- | -------- | --------------------------------------- |
| 0     | **Mean** | Average forecast                        |
| 1     | **Q10**  | 80% prediction interval lower bound     |
| 2     | Q20      | 60% lower                               |
| 3     | Q30      | 40% lower                               |
| 4     | Q40      | 20% lower                               |
| **5** | **Q50**  | **Median = pointForecast**              |
| 6     | Q60      | 20% upper                               |
| 7     | Q70      | 40% upper                               |
| 8     | Q80      | 60% upper                               |
| 9     | **Q90**  | **80% prediction interval upper bound** |

### Useful Constants

```typescript
import { QUANTILE_INDICES } from '@agentix-e/timesfm-core';

// QUANTILE_INDICES.MEAN → 0
// QUANTILE_INDICES.Q10  → 1
// QUANTILE_INDICES.Q50  → 5
// QUANTILE_INDICES.Q90  → 9
```

---

## 7. Model Update

### Check Current TimesFM Latest Version

TimesFM models are published on HuggingFace:
https://huggingface.co/collections/google/timesfm-release-66e4be5fdb56e960c1e482a6

### Update to Latest Model

```bash
# Re-export latest version
python scripts/export-onnx.py \
  --model google/timesfm-2.5-200m-pytorch \
  --output models/timesfm-2.5.onnx \
  --skip-validation

# Verify
node packages/timesfm-core/scripts/check-model.js \
  --model models/timesfm-2.5.onnx \
  --bench
```

### Verify Model Compatibility

```bash
# Run all tests to confirm compatibility
cd packages/timesfm-core
pnpm test
```

If all tests pass (especially model tests), the new model is compatible with current code.

For Chronos-2, Chronos-3 and Toto-2.0 model releases, see
[MODEL-UPDATE.md](MODEL-UPDATE.md): each family has its own `workflow_dispatch`
release workflow (`chronos2-model-release.yml`, `chronos3-model-release.yml`
with input `size`, `toto2-model-release.yml` with input `size`) publishing
permanent and rolling tags (`chronos2-<rev>`/`chronos2-latest`,
`chronos3-<size>-<commit>`/`chronos3-<size>-latest`,
`toto2-<size>-<commit>`/`toto2-<size>-latest`).

---

## 8. Troubleshooting

### Model Load Failure

```
Error: ONNX engine not loaded. Call load() first.
```

**Solution**:

1. Verify model file exists and is 928.5 MB (TimesFM 2.5 ONNX; the cache check accepts ≥ 800 MiB)
2. Run `python scripts/export-onnx.py --validate-only --output <path>`
3. Check that `onnxruntime-node` is installed

### Out of Memory (OOM)

```
JavaScript heap out of memory
```

**Solution**:

```typescript
// Reduce batch size
model.compile(
  createForecastConfig({
    perCoreBatchSize: 1, // Minimum batch
  }),
);

// Or use smaller context
model.compile(
  createForecastConfig({
    maxContext: 256, // Reduce to 256
  }),
);
```

### NaN Forecast Results

**Cause**: Input data may contain abnormal extreme values.

**Solution**:

```typescript
// Preprocess data
function cleanInput(arr: Float32Array): Float32Array {
  // Clip extreme values
  const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
  const std = Math.sqrt(arr.reduce((a, b) => a + (b - mean) ** 2, 0) / arr.length);
  const result = new Float32Array(arr.length);
  for (let i = 0; i < arr.length; i++) {
    result[i] = Math.max(-1e6, Math.min(1e6, arr[i]));
  }
  return result;
}
```

### ONNX Runtime Not Found

```
Cannot find module 'onnxruntime-node'
```

**Solution**:

```bash
cd packages/timesfm-core
pnpm install
```

---

## 9. Performance Guide

### Expected Inference Speed

| Hardware       | Context=256 | Context=1024 | Context=4096 |
| -------------- | ----------- | ------------ | ------------ |
| CPU (32 cores) | 0.5-2s      | 2-8s         | 8-30s        |
| CPU (8 cores)  | 1-4s        | 4-15s        | 15-60s       |
| GPU (8GB)      | 0.1-0.5s    | 0.3-2s       | 1-5s         |
| GPU (24GB)     | 0.05-0.2s   | 0.1-1s       | 0.5-3s       |

### Optimization Suggestions

1. **Reduce context**: `maxContext: 256` instead of 1024, 3-5x speedup
2. **Increase batch**: `perCoreBatchSize: 32` to improve throughput
3. **Disable flip invariance**: `forceFlipInvariance: false` to halve inference load
4. **Disable continuous quantile head**: `useContinuousQuantileHead: false` for slight speedup
5. **Use GPU**: `executionProvider: 'cuda'` for 5-20x speedup

### Memory Optimization

```typescript
// Process large batches in chunks
const CHUNK = 50;
for (let i = 0; i < allInputs.length; i += CHUNK) {
  const chunk = allInputs.slice(i, i + CHUNK);
  const { pointForecast, quantileForecast } = await model.forecast(H, chunk);
  // Save chunk results...
}
```

---

## Architecture Overview

```
┌─────────────────────────────────────────┐
│              timesfm-ts          │
├─────────────────────────────────────────┤
│                                          │
│  User Data (Float32Array[])              │
│      │                                   │
│      ▼                                   │
│  ┌──────────┐    ┌───────────────┐      │
│  │Preprocess│───→│TimesFMInfer.. │      │
│  │          │    │ (ONNX Runtime) │      │
│  │•NaN clnup│    │               │      │
│  │•Patch    │    │ C++ native inf│      │
│  │•RevIN    │    │ CPU/CUDA/DML  │      │
│  │•Welford  │    └───────────────┘      │
│  └──────────┘           │               │
│                         ▼               │
│                    ┌──────────┐         │
│                    │DecodeLoop│         │
│                    │          │         │
│                    │•Prefill  │         │
│                    │•AR Decode│         │
│                    └──────────┘         │
│                         │               │
│                         ▼               │
│                    ┌──────────┐         │
│                    │Postprocess│        │
│                    │          │         │
│                    │•Flip     │         │
│                    │•Quantile │         │
│                    │•Crossing │         │
│                    │•Positive │         │
│                    └──────────┘         │
│                         │               │
│                         ▼               │
│  Forecast Output (pointForecast + quantile)│
│                                          │
└─────────────────────────────────────────┘
```

---

## References

- **Project Repository**: https://github.com/AgentiX-E/timesfm-ts
- **TimesFM Paper**: https://arxiv.org/abs/2310.10688
- **HuggingFace Models**: https://huggingface.co/collections/google/timesfm-release-66e4be5fdb56e960c1e482a6
- **Chronos-2**: https://huggingface.co/amazon/chronos-2 (120M) / https://huggingface.co/OpenSTEF/chronos-2-onnx
- **Chronos-3**: https://huggingface.co/amazon/chronos-3-tiny (25M–1.5B family)
- **Toto-2.0**: https://huggingface.co/Datadog/Toto-2.0-313m (export-only)
- **ONNX Runtime**: https://onnxruntime.ai/
