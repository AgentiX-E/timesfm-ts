# ADR 0001: Multivariate Joint Forecasting

- **Status**: Accepted
- **Date**: 2026-12-18
- **Authors**: Lambertyan
- **Scope**: `@agentix-e/timesfm-core/multivariate` (and `./xreg`),
  `@agentix-e/timesfm-node` Chronos-2 backend and verified model downloader
  (originally shipped as standalone `timesfm-multivariate`, `timesfm-chronos2`
  and `timesfm-xreg` packages before the 2.0.0 consolidation)

## Context

TimesFM 2.5 is a univariate, decoder-only foundation model. Every series in a
batch is preprocessed, decoded and post-processed independently: there is no
cross-series attention, no shared latent state, and no mechanism for the model
to propagate a shock in one variate to another. For many business and
scientific forecasting problems (hierarchical demand, multi-asset risk, sensor
networks, utility load forecasting, cross-country macro data) this independence
assumption is wrong, and the error shows up precisely in the quantities that
matter: interval coverage, aggregate quantiles and tail/event probabilities.

We considered four ways to close this gap without training:

- **A — residual dependence layer on top of TimesFM marginals.** Keep TimesFM
  as the marginal forecaster and model the joint dependence of its residuals
  with a copula / VAR layer.
- **B — a TimesFM 3.0 backend.** TimesFM 3.0 is not released as an ONNX export
  we can ship, its weights/licensing and graph are unstable, and it would not
  cover existing TimesFM 2.5 users.
- **C — a native multivariate model backend (Chronos-2 ONNX).** Amazon's
  Chronos-2 is an encoder-only model with alternating time/group attention that
  natively accepts multiple targets and future covariates in one joint pass.
  Apache-2.0 weights and community ONNX exports exist.
- **D — a generic adapter interface for third-party models.** Useful long-term,
  but it does not by itself provide joint forecasts or dependence estimates.

The user requested a combination of **A and C** without a TimesFM 3.0 backend
and without any training. We therefore ship two complementary, independently
usable capabilities inside the four-package layout:

1. `@agentix-e/timesfm-core/multivariate` — model-agnostic residual dependence
   layer (works with any marginal forecaster that returns point + q10..q90
   forecasts; integrates with TimesFM and optionally XReg covariates; also
   re-exported from the root entries of core, node and web).
2. `@agentix-e/timesfm-node` (Chronos-2 exports) — optional native joint ONNX
   backend adapter plus a verified model downloader.

The dependence layer (A) is the default path because it preserves all TimesFM
2.5 behaviour, has no extra model download, and is fully deterministic and
serializable. The Chronos-2 backend (C) gives true cross-variate attention and
known-future covariates when a user explicitly opts in and provides the ONNX
graph.

## Decision

### 1. Residual dependence layer (`@agentix-e/timesfm-core/multivariate`)

**Pipeline**

```
historical series X (d variates)
        │  rolling origins, batched
        ▼
TimesFM marginals → point + q10..q90 per variate/horizon
        │
        ▼  actual − point
residual tensor R[origin][horizon][variate]
        │  per variate: mid-rank pseudo-observations → normal scores
        ▼
fitDependenceModel(R, options)
        ├─ Ridge VAR(p) (BIC over 0..maxLag) + innovation copula
        └─ Gaussian / Student-t copula with AR(1) horizon correlation
        │  serialize / validate (JSON)
        ▼
forecastJoint(model, { inputs, horizon, dependence, samples, seed })
        ├─ marginal forecasts (optionally with XReg covariates)
        └─ joint samples mapped back through the marginal quantile function
        │
        ├─ aggregateSampleQuantiles(samples, weights, levels)
        ├─ eventProbability(samples, predicate)
        └─ evaluateJointForecast(samples, point, observations)
```

**Mathematical choices and rationale**

- **Pseudo-observations**: mid-rank uniforms with ties averaged, then
  `Φ⁻¹` normal scores per variate. Ranks are invariant to monotone marginal
  misspecification, which is the standard semi-parametric copula estimator
  (Genest, Ghoudi & Rivest, 1995). Normal scores feed both the copula
  correlation and the VAR regression.
- **OAS shrinkage correlation**: Chen, Wiesel, Eldar & Hero (2010) Oracle
  Approximating Shrinkage applied to the pooled normal-score correlation.
  It is closed-form, deterministic, and stabilises the covariance estimate for
  short calibration windows. The resulting matrix is symmetrised, eigenvalues
  floored and scaled so Cholesky always succeeds (`ensurePSDCorrelation`).
- **Copula selection**: Gaussian vs Student-t chosen by profile likelihood on a
  deterministic subsample (`maxLikelihoodRows`, default 512) over the df grid
  `[2.5, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100]`; explicit `df` skips the
  search. Student-t provides tail dependence (Demarta & McNeil, 2005), which
  Gaussian copulas cannot express.
- **Temporal structure**:
  - `copula` mode couples variates at each horizon with `R` and couples
    horizons with an equicorrelated AR(1) factor `T(horizonRho) ⊗ R`, where
    `horizonRho` is the pooled lag-1 normal-score correlation across horizons
    clamped to `[-0.99, 0.99]`.
  - `var` mode fits a Ridge VAR(p) on contemporaneous one-step normal scores,
    selects `p` by BIC over `0..maxLag`, and stabilises explosive fits by
    rescaling all coefficient matrices so the companion-matrix spectral radius
    is below `varianceRetention` (default 0.98). The innovation covariance is
    converted to a correlation matrix and sampled with Gaussian innovations.
  - `auto` (default) selects VAR when BIC picks `p ≥ 1`, except that an
    explicit `copula: 't'` request switches to copula mode. Forcing
    `temporalModel: 'var'` without a positive BIC lag or combining it with a
    Student-t copula is rejected.
- **Sampling**: deterministic mulberry32 PRNG, Box-Muller normals, and
  Marsaglia-Tsang gamma/chi-square draws. Copula samples are drawn in normal
  space, transformed with `Φ` (Gaussian) or scaled by `√(df/χ²_df)` and `t_df`
  CDF (Student-t), then mapped through each marginal's quantile function.
  `inverseMarginalQuantile` interpolates linearly in normal-score space across
  q10..q90, keeps quantiles monotone, extrapolates tails with a clamped normal
  score `|z| ≤ 6`, and falls back to the point forecast on malformed marginals.
- **Variogram/energy scores**: Energy Score (Gneiting & Raftery, 2007) and
  Variogram Score with exponent `p = 0.5` (Scheuerer & Hamill, 2015) are
  strictly proper multivariate scoring rules and are reported alongside
  marginal MAE and empirical 80/90% coverage.

**Public API guarantees**

- `DependenceModel` is a plain JSON object with `version: 1`. Deserialisation
  validates every dimension, finiteness, symmetry, unit diagonal, positive
  definiteness, mode/copula/df consistency and diagnostics before it reaches
  the sampler.
- `calibrateDependence` issues a single batched forecaster call for all
  `(origin, variate)` pairs, validating window length (`minContext`), aligned
  series lengths and finite forecasts.
- `forecastJoint` validates horizon/variate counts, forwards `horizon`
  explicitly to `forecastWithCovariates` (and rejects conflicting
  `covariates.horizon`), and preserves `backcast`/`xregOutputs`.
- XReg (now built into `@agentix-e/timesfm-core`, subpath `./xreg`) accepts an
  optional `horizon` on `CovariateForecastParams`. When omitted it keeps the legacy inference
  (dynamic covariate length or compiled `maxHorizon`); when supplied it
  validates bounds and requires each dynamic covariate to have length
  `inputLength + horizon`. This closes a real integration hazard where joint
  forecasting could return a marginal forecast longer than the requested
  horizon.

### 2. Native Chronos-2 backend (`@agentix-e/timesfm-node`)

**Contract** (OpenSTEF/chronos-2-onnx dynamic fp32 export of
`amazon/chronos-2`, Apache-2.0):

- Inputs: `context [B,T] f32`, `group_ids [B] i64`, `attention_mask [B,T] f32`,
  `future_covariates [B,H] f32`, `future_covariates_mask [B,H] f32`, optional
  scalar `num_output_patches`.
- Output: `quantile_preds [B,21,H] f32` with native quantile levels
  `0.01, 0.05, 0.1, …, 0.99`.
- Rows sharing a `group_id` form one joint attention group. Targets come first,
  followed by covariates. Missing context or unknown future values **must** be
  encoded as `NaN` with mask `0` (verified against the real graph: zero-filled
  context with mask 0 produces different outputs).
- **Horizon padding**: the exported graph reshapes output patches of 16
  steps, so the requested horizon is rounded up to a multiple of
  `outputPatchSize` (default 16), limited by `maxHorizon` (default 1024) and
  truncated back to the requested length. Violations raise
  `HorizonExceededError`.

**Output mapping**: native quantiles are enforced monotone, standard q10..q90
are linearly interpolated from the native grid, `pointForecast = q50`, and the
mean is the trapezoidal integral of the native quantile function over
`[0.01, 0.99]`. The session abstraction (`OnnxSessionLike`) lets browser or
custom runtimes be injected; `loadChronos2Session` lazily imports
`onnxruntime-node`.

## Validation

- **Unit tier**: every pure module has exhaustive tests (invalid inputs,
  degenerate correlations, constant residuals, single horizon/variate,
  deterministic PRNG, serialization round trips, error paths). Coverage of the
  new modules is ≥95% on every metric (currently ~100% lines/statements).
- **Real-model integration**: `multivariate-integration.test.ts` runs the full
  rolling-origin calibration → serialization → joint forecast → scoring →
  covariate pipeline against TimesFM 2.5 200M and XReg.
  `chronos2-integration.test.ts` verifies monotone native quantiles, joint vs
  independent attention divergence, shared explicit groups, known-future
  covariate effect, and idempotent disposal using the real fp32 Chronos-2 ONNX
  graph.
- **Synthetic DGP benchmark** (`scripts/multivariate-benchmark.mts`,
  `pnpm benchmark:multivariate`): deterministic acceptance suite covering
  Gaussian copula recovery (correlation error ≤ 0.08), Student-t copula
  selection and df recovery, VAR(1) feedback recovery (BIC lag, spectral
  radius, coefficient error ≤ 0.25), and joint-vs-independent scoring on 120
  held-out trajectories (energy/variogram improvement, 80/90% coverage).
- **Authoritative external protocols** are implemented in
  `packages/timesfm-core/src/benchmarks/` (`loadFevEpisodes`,
  `loadGiftEvalEpisodes`, `loadProbtsEpisodes`, `fevMetrics`,
  `giftEvalMetrics`, `probtsCombinedMetrics`, `evaluateEpisode`,
  `evaluateSuite`) and documented in `benchmarks/multivariate/README.md`,
  including upstream formula parity, GIFT-Eval's 15-column CSV, ProbTS
  aggregate-sum variants, strictly causal episodes and bootstrap intervals.
  `benchmarks-integration.test.ts` exercises the adapters and runner against
  the real TimesFM 2.5 model, and `chronos2-downloader.test.ts` verifies the
  streaming/chunked download, checksum, cache and retry behaviour.

## Alternatives considered

- **TimesFM 3.0 backend (B)** — rejected: no stable ONNX graph/weights to
  depend on, no training allowed, and it would fragment the installed base.
- **Training a joint neural model** — rejected by requirement; also increases
  artifact size and defeats zero-shot deployment.
- **Full multivariate Gaussian forecast via joint covariance of raw levels** —
  rejected: raw levels are non-stationary with arbitrary marginals; coupling
  residual copulas on top of calibrated marginals is more robust and matches
  the TimesFM output contract.
- **Chronos-2 only** — rejected as the sole solution: it requires a 478.5 MB
  model download and does not help existing TimesFM users; kept as an opt-in
  native joint backend.

## Consequences

- Users can obtain coherent joint sample paths, aggregate quantiles and event
  probabilities without retraining and without model changes.
- Forecasting in copula mode treats cross-variate dependence as stationary
  across the calibration window; strong regime changes require recalibration.
- VAR mode assumes calibration origins are contiguous in time (stride 1); with
  larger strides temporal dynamics are interpolated and should be validated by
  the user.
- Chronos-2 output horizon is padded to 16-step patches; very short horizons
  compute padded steps that are discarded.
- XReg gains an explicit `horizon` option; existing calls without it preserve
  previous semantics.
- **2.0.0 consolidation**: the capabilities above now live in the four-package
  layout (`core`, `node`, `web`, `cli`); the standalone `timesfm-multivariate`,
  `timesfm-chronos2` and `timesfm-xreg` packages were removed. All behaviour,
  algorithms and guarantees are unchanged; only import paths moved to the
  documented subpaths and root re-exports.
