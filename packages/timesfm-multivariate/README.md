# @agentix-e/timesfm-multivariate

Joint multivariate forecasting for TimesFM — a serializable residual dependence
layer (Gaussian / Student-t copula or Ridge VAR) on top of univariate marginal
forecasts.

- Zero training, zero extra model downloads
- Works with any marginal forecaster returning point + q10..q90 (TimesFM and
  XReg covariates out of the box)
- Deterministic joint sample paths, aggregate quantiles and event probabilities
- Proper multivariate scoring rules (Energy Score, Variogram Score) and
  interval coverage

## Installation

```bash
npm install @agentix-e/timesfm-multivariate @agentix-e/timesfm-core @agentix-e/timesfm-node
```

## Quick start

```ts
import { TimesFMModel, createForecastConfig } from '@agentix-e/timesfm-core';
import {
  calibrateDependence,
  forecastJoint,
  evaluateJointForecast,
} from '@agentix-e/timesfm-multivariate';

const model = await TimesFMModel.fromPretrained({ modelPath: './models/timesfm-2.5.onnx' });
model.compile(createForecastConfig({ maxContext: 256, maxHorizon: 64 }));

const series = [
  Float32Array.from({ length: 160 }, (_, t) => 50 + 10 * Math.sin(t * 0.17)),
  Float32Array.from({ length: 160 }, (_, t) => 40 + 8 * Math.cos(t * 0.19)),
];

// 1. Calibrate residual dependence with rolling origins.
const dependence = await calibrateDependence((inputs, horizon) => model.forecast(horizon, inputs), {
  inputs: series,
  horizon: 8,
  origins: 6,
  stride: 1,
  minContext: 64,
  fit: { temporalModel: 'auto', copula: 'auto', maxLag: 2 },
});

// 2. Forecast jointly with reproducible sample paths.
const result = await forecastJoint(
  {
    forecast: (horizon, inputs) => model.forecast(horizon, inputs),
    forecastWithCovariates: (params) => model.forecastWithCovariates(params),
  },
  {
    inputs: series,
    horizon: 8,
    dependence,
    samples: 200,
    seed: 42,
  },
);

// result.samples[sample][variate][horizon]
```

### With XReg covariates

```ts
const result = await forecastJoint(model, {
  inputs: series,
  horizon: 8,
  dependence,
  covariates: {
    dynamicNumericalCovariates: { driver: driverSeries },
    xregMode: 'timesfm + xreg',
  },
});
```

The top-level `horizon` is always forwarded to the covariate engine; passing a
different `covariates.horizon` is rejected. Dynamic covariate series must have
length `inputLength + horizon`.

## Dependence model

`calibrateDependence` collects residuals `actual − point` on a grid of rolling
origins shaped `[origin][horizon][variate]` and fits `fitDependenceModel`:

- **Pseudo-observations**: per-variate mid-rank uniforms → normal scores.
- **Correlation**: OAS shrinkage (Chen et al., 2010), symmetrised, PSD-repaired
  and Cholesky-factorised.
- **Copula**: Gaussian or Student-t selected by profile likelihood over a df
  grid; explicit `copula` / `df` options override selection.
- **Temporal structure**:
  - `copula` mode: cross-variate correlation + equicorrelated AR(1) horizon
    factor `T(horizonRho) ⊗ R`.
  - `var` mode: Ridge VAR(p) with BIC lag selection and companion-matrix
    spectral-radius stabilisation (`varianceRetention`, default 0.98).
  - `auto`: VAR when BIC selects `p ≥ 1`, unless `copula: 't'` is requested.

`DependenceModel` is plain JSON (`version: 1`):

```ts
import {
  serializeDependenceModel,
  deserializeDependenceModel,
} from '@agentix-e/timesfm-multivariate';

const json = serializeDependenceModel(dependence);
const restored = deserializeDependenceModel(json); // validates structure + PD matrix
```

Unvalidated models are rejected before sampling (`ConfigValidationError`),
including non-finite values, asymmetric or non-PD matrices, invalid
mode/copula/df combinations and mismatched dimensions.

## Sampling and post-processing

`generateJointSamples(marginal, model, { horizon, samples, seed, initialState })`
draws deterministic paths:

- Gaussian copula: `Z = L · ε`, `U = Φ(Z)`, mapped through `inverseMarginalQuantile`.
- Student-t copula: `T = √(df / χ²_df) · Z`, `U = t_df(T)`.
- Horizon correlation via the AR(1) factor `T(horizonRho)`.
- VAR mode: recursive `x_t = Σ_l A_l x_{t-l} + L_corr · ε_t` with a validated
  initial state (`nVariates × lag`, oldest block first).

`inverseMarginalQuantile` interpolates linearly in normal-score space across
q10..q90, enforces monotone quantiles, clamps tail extrapolation to
`|z| ≤ 6`, and falls back to the point forecast for malformed inputs.

```ts
import { aggregateSampleQuantiles, eventProbability } from '@agentix-e/timesfm-multivariate';

const sumQuantiles = aggregateSampleQuantiles(result.samples, [0.5, 0.5]);
const pPositive = eventProbability(result.samples, (paths) => paths[0]![0]! > 0);
```

## Evaluation

```ts
import { evaluateJointForecast } from '@agentix-e/timesfm-multivariate';

const metrics = evaluateJointForecast(result.samples, result.pointForecast, observations);
// { energyScore, variogramScore, mae, coverage80, coverage90 }
```

- `energyScore`: multivariate Energy Score (Gneiting & Raftery, 2007), lower is better.
- `variogramScore`: Variogram Score with exponent `p` (default 0.5; Scheuerer & Hamill, 2015), lower is better.
- `maeForecast`, `intervalCoverage`: marginal point accuracy and empirical
  central-interval coverage.

Run the deterministic synthetic DGP acceptance suite:

```bash
pnpm benchmark:multivariate
```

## Options

### `DependenceFitOptions`

| Option              | Default   | Description                                               |
| ------------------- | --------- | --------------------------------------------------------- |
| `copula`            | `'auto'`  | `'gaussian'`, `'t'` or `'auto'` profile-likelihood choice |
| `temporalModel`     | `'auto'`  | `'auto'`, `'var'` or `'copula'`                           |
| `maxLag`            | `2`       | Maximum VAR lag order for BIC selection                   |
| `ridge`             | `1e-3`    | Ridge penalty scaled by rows                              |
| `varianceRetention` | `0.98`    | Spectral-radius cap for VAR stabilisation                 |
| `df`                | —         | Explicit Student-t degrees of freedom                     |
| `dfGrid`            | 12 values | Candidate df grid for profile likelihood                  |
| `maxLikelihoodRows` | `512`     | Maximum rows used for df estimation                       |

### `CalibrationOptions`

| Option       | Default | Description                                   |
| ------------ | ------- | --------------------------------------------- |
| `inputs`     | —       | Equal-length aligned series (one per variate) |
| `horizon`    | —       | Residual horizon                              |
| `origins`    | `8`     | Number of rolling origins                     |
| `stride`     | `1`     | Step between origins                          |
| `minContext` | `32`    | Minimum history length at earliest origin     |
| `fit`        | `{}`    | Dependence fitting options                    |

## Limitations

- Calibration assumes cross-variate and temporal dependence is stable over the
  calibration window; recalibrate after regime shifts.
- VAR mode assumes contiguous calibration origins (`stride: 1`).
- The dependence layer couples the marginal forecast distributions; it cannot
  change marginal point forecasts or add information not present in the
  marginal forecasts/covariates. For native cross-series attention use
  `@agentix-e/timesfm-chronos2`.

## References

- Genest, Ghoudi & Rivest (1995), _A semiparametric estimation procedure of dependence parameters in multivariate families of distributions_, Biometrika.
- Chen, Wiesel, Eldar & Hero (2010), _Shrinkage Algorithms for MMSE Covariance Estimation_, IEEE TSP (OAS).
- Demarta & McNeil (2005), _The t Copula and Related Copulas_, International Statistical Review.
- Gneiting & Raftery (2007), _Strictly Proper Scoring Rules, Prediction, and Estimation_, JASA.
- Scheuerer & Hamill (2015), _Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities_, Monthly Weather Review.
- Wickramasuriya, Athanasopoulos & Hyndman (2019), _Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization_, JASA (MinT; conceptually related to hierarchical reconciliation in `@agentix-e/timesfm-hierarchical`).

## License

Apache-2.0
