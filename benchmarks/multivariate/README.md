# Multivariate Evaluation Protocol

This directory documents the evaluation strategy for joint multivariate
forecasting in `timesfm-ts`. It combines a deterministic synthetic
data-generating process (DGP) suite (implemented and gated in
`scripts/multivariate-benchmark.mts`) with protocols for authoritative
external benchmarks.

## 1. Deterministic synthetic DGP suite

Run:

```bash
pnpm benchmark:multivariate
# optional reports:
pnpm exec tsx scripts/multivariate-benchmark.mts \
  --json multivariate-benchmark-report.json \
  --md multivariate-benchmark-report.md
```

The script exits non-zero if any acceptance check fails and is wired into CI.
Scenarios:

| Scenario                       | DGP                                                                                                                      | Acceptance checks                                                                                                                                        |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ----- | ---------- | --- | ------- |
| `gaussian-copula-recovery`     | 3-variate Gaussian copula, known correlation `R` (`0.75, 0.35, 0.25`), 320 origins × 3 horizons                          | copula selects Gaussian (or large-df t), max `                                                                                                           | R̂ − R | ≤ 0.08`, ` | ρ̂_h | ≤ 0.12` |
| `student-t-copula-recovery`    | 2-variate t-copula, true df = 4, 420 origins × 2 horizons                                                                | selects Student-t, estimated df in `[2.5, 12]`, PD correlation                                                                                           |
| `var1-feedback-recovery`       | bivariate VAR(1) with cross-feedback and correlated innovations, 600 origins                                             | VAR selected, lag ≥ 1, spectral radius < 0.98, max coefficient error ≤ 0.25                                                                              |
| `joint-vs-independent-scoring` | Gaussian copula ρ = 0.8, horizon AR(1) ρ = 0.5; 420 calibration origins, 400 forecast samples, 120 held-out trajectories | horizon ρ error ≤ 0.12, Energy Score improvement ≥ 1.5%, Variogram Score improvement ≥ 25%, 80% coverage ∈ `[0.68, 0.92]`, 90% coverage ∈ `[0.80, 0.97]` |

Why both Energy Score and Variogram Score? Energy Score is strictly proper for
the full joint distribution but is relatively insensitive to pure correlation;
Variogram Score directly assesses pairwise difference structure and shows a
much larger separation (≈ 36% improvement for ρ = 0.8). Reporting both avoids
over-claiming based on a single metric.

Why 80/90% coverage? Marginal quantile calibration must not degrade when the
dependence layer maps copula uniforms through the TimesFM marginal quantile
function; coverage outside the stated bands indicates a mapping bug.

## 2. Authoritative external benchmarks

The dependence layer and Chronos-2 backend expose the standard `ForecastOutput`
contract, so they can be evaluated with the following established suites. The
protocols below define how to map their episodes onto our APIs and which
metrics are meaningful.

### fev-bench (AutoGluon-FEV)

- Repository: <https://github.com/autogluon/fev> (`fev-bench`: 35 multivariate
  tasks, 46 covariate tasks, plus univariate tasks).
- Protocol:
  1. Load each multivariate task as equal-length aligned `Float32Array[]`
     series; use the benchmark-provided rolling-origin cutoffs.
  2. Calibrate `DependenceModel` on data strictly before the evaluation window
     using `calibrateDependence` with `horizon` matching the task horizon
     (choose `minContext`/`origins` so calibration cutoffs stay inside the
     training split).
  3. Forecast with `forecastJoint` (optionally via the built-in XReg engine
     `@agentix-e/timesfm-core/xreg` for covariate tasks, passing `horizon`
     explicitly) or with `Chronos2Forecaster` from `@agentix-e/timesfm-node`
     (`Chronos2ForecastParams.covariates`) for the native multivariate backend.
  4. Report the benchmark's primary metrics computed by the FEV harness
     (SQL / MASE / CRPS per target) and bootstrap confidence intervals across
     tasks/windows. Additionally report `energyScore`, `variogramScore`,
     aggregate quantile CRPS (via `aggregateSampleQuantiles`) and event
     probabilities so joint improvements are visible beyond marginal scores.
- Caveat: FEV's per-series metrics do not isolate dependence; use the joint
  scores above to demonstrate the value of the dependence layer.

### GIFT-Eval

- Repository: <https://github.com/SalesforceAIResearch/gift-eval>.
- Protocol: follow the official rolling-origin protocol and report MASE and
  CRPS (mean-window-scaled). For multivariate tasks, GIFT-Eval aggregates
  metrics across variates; treat these as marginal checks only. To evaluate
  joint structure, additionally compute our Energy/Variogram scores on the
  joint sample paths produced by `forecastJoint` or `Chronos2Forecaster`.
- Important: matching GIFT-Eval preprocessing (context length, missing-value
  handling, periodicity) is mandatory for comparable numbers.

### ProbTS

- Repository: <https://github.com/microsoft/ProbTS>.
- Protocol: ProbTS reports NMAE, CRPS and MSE (per-series and aggregate-sum
  variants). The aggregate-sum metrics are sensitive to dependence and map
  directly to `aggregateSampleQuantiles(samples, weights)`; report both
  per-series and sum metrics on the same forecast samples. Use quantile levels
  provided by the dataset configuration; our standard output supports q10..q90
  and Chronos-2 additionally exposes the 21 native quantiles.

### Adapter and runner workflow (implemented)

All three protocols share one strictly causal `CanonicalEpisode` contract,
implemented in `packages/timesfm-core/src/benchmarks/` and exported from
`@agentix-e/timesfm-core/benchmarks` as well as the root entries of `core`,
`node` and `web`:

```typescript
import {
  loadFevEpisodes,
  loadGiftEvalEpisodes,
  loadProbtsEpisodes,
  evaluateEpisode,
  evaluateSuite,
} from '@agentix-e/timesfm-node';

const forecaster = {
  forecast: (inputs, horizon) => model.forecast(horizon, inputs),
  forecastWithCovariates: (params) => model.forecastWithCovariates(params),
};

// fev-bench export (JSON array or JSONL, native or grouped rows)
const fevEpisodes = loadFevEpisodes(records, {
  horizon: 12,
  frequency: 'H',
  known_dynamic_columns: ['promo'],
});
// GIFT-Eval records (single or multivariate targets + variates metadata)
const giftEpisodes = loadGiftEvalEpisodes(records, { horizon: 12 });
// ProbTS records (context/past + future/target aliases, inferred horizon)
const probtsEpisodes = loadProbtsEpisodes(records);

const result = await evaluateEpisode(fevEpisodes[0]!, forecaster);
const suite = await evaluateSuite(fevEpisodes, forecaster, {
  samples: 200,
  seed: 42,
  bootstrap: { resamples: 1000, confidence: 0.95 },
});
```

Metrics follow the upstream implementations:

- **fev-bench**: `fevMetrics` reports MASE (point forecast), SQL
  (seasonal-error-scaled quantile loss, `2·|(y−q)·(1{y≤q}−α)|`) and MQL
  (unscaled mean quantile loss), with NaN-safe aggregation.
- **GIFT-Eval**: `giftEvalMetrics` pools MSE/MAE/MAPE/sMAPE/ND/NRMSE across
  variates and horizon steps (`axis=None`), averages per-variate MASE and MSIS
  (central 95% interval from joint samples), and reports
  `mean_weighted_sum_quantile_loss`; `giftEvalResultRow` and
  `formatGiftEvalCsv` emit the official 15-column `all_results.csv` layout.
- **ProbTS**: `probtsCombinedMetrics` implements the `Evaluator` formulas
  (ND, weighted ND, CRPS averaged over q10..q90, NRMSE, MSE, MASE) and the
  aggregate-sum `-Sum` variants on summed targets/samples.
- **Joint scoring**: every episode result also reports Energy Score, Variogram
  Score, point MAE, 80/90% coverage and weighted aggregate MAE/coverage.

`evaluateEpisode` calibrates the dependence layer strictly on the episode's
history (rolling origins), forecasts with optional covariates, samples joint
paths deterministically for a given seed, and scores them against `future`.
`evaluateSuite` aggregates per-metric deterministic percentile bootstrap
confidence intervals across episodes.

### Protocol invariants for all external runs

- No information leakage: calibration uses only observations before each
  evaluation cutoff.
- Same forecast horizon and sample seed across compared methods.
- Report deterministic sample count and seed; use at least 200 samples for
  scoring rules.
- Report per-task results and bootstrap intervals, not just means.
- Document model hashes, TimesFM/Chronos-2 ONNX descriptor versions and
  package versions alongside results.
- For Chronos-2 runs, fetch the graph with `pnpm download:chronos2-model`
  (streaming SHA-256 + byte verification, atomic cache reuse). CI caches the
  verified graph between runs; integration tests honor
  `TIMESFM_CHRONOS2_MODEL`.

## 3. Regression gates

The synthetic suite is deterministic and fast (<1 s) and runs in CI. Any
change to the dependence layer, sampler, marginal interpolation or calibration
that degrades parameter recovery or proper-scoring-rule performance fails the
build. Real-model integration tests (`multivariate-integration.test.ts`,
`benchmarks-integration.test.ts`, `chronos2-integration.test.ts`) additionally
verify end-to-end behavior with TimesFM 2.5 and Chronos-2 ONNX graphs, and
unit tests for the downloader and protocol adapters (including the real local
HTTP download path) gate the CI caching strategy.
