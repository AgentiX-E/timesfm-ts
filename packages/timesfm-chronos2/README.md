# @agentix-e/timesfm-chronos2

Native multivariate and covariate-informed forecasting through the
[Chronos-2](https://huggingface.co/amazon/chronos-2) ONNX backend (Amazon,
Apache-2.0 weights).

Chronos-2 is an encoder-only model with alternating time attention and group
attention. Rows that share a `group_id` are attended together, so multiple
target series and known-future covariates can be forecast in a single forward
pass. This package wraps the dynamic ONNX export behind an
onnxruntime-node-compatible session abstraction.

## Installation

```bash
npm install @agentix-e/timesfm-chronos2 @agentix-e/timesfm-core
# onnxruntime-node is an optional peer-style runtime dependency for Node.js
npm install onnxruntime-node
```

## Model file

The package does not bundle model weights. Place a Chronos-2 ONNX export at
`models/chronos-2.onnx` or pass its path explicitly:

- `OpenSTEF/chronos-2-onnx` dynamic fp32 export (`chronos-2.onnx`, 457 MB,
  Apache-2.0), or an export produced with Amazon's `amazon/chronos-2`
  ONNX export scripts.
- Set `TIMESFM_CHRONOS2_MODEL=/path/to/chronos-2.onnx` to override the test
  fixture search path.

Graph contract:

| Tensor                   | Direction | Type    | Shape        | Meaning                                   |
| ------------------------ | --------- | ------- | ------------ | ----------------------------------------- |
| `context`                | input     | float32 | `[B, T]`     | Historical target/covariate values        |
| `group_ids`              | input     | int64   | `[B]`        | Rows with equal IDs share joint attention |
| `attention_mask`         | input     | float32 | `[B, T]`     | `1` observed, `0` missing                 |
| `future_covariates`      | input     | float32 | `[B, H]`     | Known future values; `NaN` when unknown   |
| `future_covariates_mask` | input     | float32 | `[B, H]`     | `1` known, `0` unknown                    |
| `num_output_patches`     | input     | int64   | scalar       | Optional (used when exposed by the graph) |
| `quantile_preds`         | output    | float32 | `[B, 21, H]` | Native quantiles `0.01 … 0.99`            |

Missing context and unknown future values **must** be encoded as `NaN` with
mask `0`; zero-filling changes the model output (verified on the fp32 graph).

## Quick start

```ts
import {
  createChronos2Forecaster,
  CHRONOS2_STANDARD_QUANTILE_LEVELS,
} from '@agentix-e/timesfm-chronos2';

const forecaster = await createChronos2Forecaster('./models/chronos-2.onnx');

const result = await forecaster.forecast({
  targets: [salesDE, salesFR],
  horizon: 24,
  covariates: [
    {
      name: 'price',
      history: priceHistory,
      future: knownFuturePrice, // length === horizon, NaN = unknown
    },
  ],
});

result.pointForecast; // Float32Array[] per target
result.quantileForecast; // [mean, q10, q20, …, q90] per target
result.nativeQuantileLevels; // 21 native levels
result.nativeQuantiles; // [variate][nativeQuantileIndex][horizon]
result.joint; // true when all rows share one group
result.horizon; // requested horizon

await forecaster.dispose();
```

### Grouping

- `joint: true` (default): all targets and covariates share group `0`.
- `joint: false`: each row gets its own group (`0 … B-1`), equivalent to
  independent forecasts.
- `groupIds`: explicit integer IDs per row (targets first, then covariates).

`joint` in the output reflects whether every row ended up in the same group.

### Browser / custom runtime

`Chronos2Forecaster` accepts any `OnnxSessionLike`:

```ts
import { Chronos2Forecaster, wrapOrtSession } from '@agentix-e/timesfm-chronos2';

const session = wrapOrtSession(ortRuntime, rawSession);
const forecaster = new Chronos2Forecaster(session, { maxContext: 2048 });
```

## Output semantics

- Native quantiles are enforced monotone across the 21 levels.
- Standard `quantileForecast[0]` is the mean, computed as the trapezoidal
  integral of the native quantile function over `[0.01, 0.99]`;
  `quantileForecast[1..9]` are q10..q90, linearly interpolated from the 21
  native levels.
- `pointForecast` equals the median (q50).
- The graph outputs in 16-step patches (`CHRONOS2_OUTPUT_PATCH_SIZE`), so the
  requested horizon is rounded up to a multiple of `outputPatchSize`,
  validated against `maxHorizon` (raising `HorizonExceededError` when
  exceeded), and truncated back to the requested horizon.

## Options

| Option            | Default          | Description                                    |
| ----------------- | ---------------- | ---------------------------------------------- |
| `maxContext`      | `2048`           | Maximum context; older values are truncated    |
| `outputPatchSize` | `16`             | Output patch size (steps per patch)            |
| `maxHorizon`      | `1024`           | Maximum padded horizon (64 patches × 16 steps) |
| `quantileLevels`  | 21 native levels | Native quantile levels exposed by the graph    |

Constructor validation checks required graph inputs, non-empty outputs,
positive integer options, and that `quantileLevels` are strictly increasing in
`(0, 1)` and cover every standard level q10..q90.

## Errors

- `ConfigValidationError` — invalid constructor options or forecast params
  (empty targets, non-Float32Array series, all-NaN target, covariate history /
  future shape, groupIds length or non-integer IDs).
- `HorizonExceededError` — padded horizon exceeds `maxHorizon`.
- `InferenceError` — session run failure (original error preserved as `cause`),
  missing/mistyped/malformed outputs, non-finite quantiles, or use after
  `dispose()`.

## Limitations

- Requires an external Chronos-2 ONNX export; not bundled with the package.
- Output horizon is padded to `outputPatchSize` (16) internally; padded steps
  are discarded.
- Quantile levels must cover all standard q10..q90 levels; grids that do not
  cover them are rejected.
- The graph contract matches the dynamic export; static/quantized exports may
  have different shape constraints and should be validated separately.

## References

- Ansari et al. (2025), _Chronos-2: From univariate to universal forecasting_, Amazon.
- [amazon/chronos-2](https://github.com/amazon/chronos-2) — model source (Apache-2.0).
- [OpenSTEF/chronos-2-onnx](https://github.com/OpenSTEF/chronos-2-onnx) — dynamic ONNX export (Apache-2.0).

## License

Apache-2.0
