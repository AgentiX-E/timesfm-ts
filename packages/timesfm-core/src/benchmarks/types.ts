/**
 * Types for benchmark dataset adapters (fev-bench, GIFT-Eval, ProbTS) and
 * joint multivariate evaluation protocols.
 */

import type { DependenceFitOptions } from '../multivariate/types.js';
import type { CovariateForecastOutput, CovariateForecastParams, ForecastOutput } from '../types.js';

/** Benchmark a canonical episode originates from. */
export type BenchmarkFormat = 'fev-bench' | 'gift-eval' | 'probts' | 'rolling-origin';

/** Known-future covariate aligned with an episode's variates. */
export interface EpisodeCovariate {
  name: string;
  /** Historical values per variate: `[variate][time]`. */
  history: number[][];
  /** Known future values per variate: `[variate][horizon]`. */
  future: number[][];
}

/**
 * Canonical evaluation episode shared by all dataset adapters.
 *
 * Episodes are strictly causal: `history` contains only observations before
 * the cutoff and `future` holds the held-out horizon observations.
 */
export interface CanonicalEpisode {
  id: string;
  benchmark: BenchmarkFormat;
  frequency: string;
  seasonality: number;
  horizon: number;
  variates: string[];
  /** Historical observations: `[variate][time]`. */
  history: number[][];
  /** Ground-truth future observations: `[variate][horizon]`. */
  future: number[][];
  covariates?: EpisodeCovariate[];
  metadata?: Record<string, unknown>;
}

/** Common windowing options for exported benchmark datasets. */
export interface WindowConfig {
  /** Forecast horizon in steps (required except for ProbTS where it can be inferred). */
  horizon?: number;
  /** Frequency string (e.g. `H`, `D`, `W`, `M`, `T`, `S`). */
  frequency?: string;
  /** Seasonal period override; defaults to a mapping from `frequency`. */
  seasonality?: number;
  /** Explicit cutoff indices (last history index + 1) overriding window generation. */
  cutoffs?: number[];
  /** Step between rolling cutoffs. Defaults to `horizon`. */
  window_step_size?: number;
  /** Minimum context length allowed at a cutoff. Default `1`. */
  min_context_length?: number;
  /** Maximum context length sliced from history. Defaults to the full series. */
  max_context_length?: number;
}

/** Task configuration for fev-bench JSON / JSONL exports. */
export interface FevTaskConfig extends WindowConfig {
  horizon: number;
  id_column?: string;
  timestamp_column?: string;
  target_column?: string;
  /** Multiple target columns in one row become aligned variates. */
  target_columns?: string[];
  /** Columns known at prediction time (used as future covariates). */
  known_dynamic_columns?: string[];
  /** Group rows sharing this column value into one multivariate episode. */
  group_column?: string;
}

/** Options for GIFT-Eval JSON / JSONL exports. */
export interface GiftEvalConfig extends WindowConfig {
  horizon: number;
}

/** Options for ProbTS JSON / JSONL exports. */
export type ProbtsConfig = WindowConfig;

/** Forecast values required for marginal protocol metrics. */
export interface QuantileForecastValues {
  /** `[variate][horizon]` point (median) forecast. */
  pointForecast: number[][];
  /** `[variate][quantileIndex][horizon]`; index 0 = mean, 1..9 = q10..q90. */
  quantileForecast: number[][][];
}

/** fev-compatible marginal metrics. */
export interface FevMetrics {
  MASE: number;
  SQL: number;
  MQL: number;
}

/** GIFT-Eval metric keys matching the official `all_results.csv` columns. */
export interface GiftEvalMetrics {
  'MSE[mean]': number;
  'MSE[0.5]': number;
  'MAE[0.5]': number;
  'MASE[0.5]': number;
  'MAPE[0.5]': number;
  'sMAPE[0.5]': number;
  MSIS: number;
  'RMSE[mean]': number;
  'NRMSE[mean]': number;
  'ND[0.5]': number;
  mean_weighted_sum_quantile_loss: number;
}

/** ProbTS `Evaluator.selected_metrics` plus aggregate-sum variants. */
export interface ProbtsCombinedMetrics {
  ND: number;
  weighted_ND: number;
  CRPS: number;
  NRMSE: number;
  MSE: number;
  MASE: number;
  'ND-Sum': number;
  'weighted_ND-Sum': number;
  'CRPS-Sum': number;
  'NRMSE-Sum': number;
  'MSE-Sum': number;
}

/** Deterministic bootstrap confidence interval. */
export interface BootstrapInterval {
  mean: number;
  lower: number;
  upper: number;
  confidence: number;
  resamples: number;
}

/** Aggregate metric summary produced by suite evaluation. */
export interface SuiteMetricSummary {
  mean: number;
  lower: number;
  upper: number;
  n: number;
}

/** Marginal forecaster accepted by the protocol runner. */
export interface ProtocolForecaster {
  forecast(inputs: Float32Array[], horizon: number): Promise<ForecastOutput>;
  forecastWithCovariates?(params: CovariateForecastParams): Promise<CovariateForecastOutput>;
}

/** Overrides for rolling-origin calibration in the protocol runner. */
export interface ProtocolCalibrationOptions {
  origins?: number;
  stride?: number;
  minContext?: number;
  fit?: DependenceFitOptions;
}

/** Options for {@link evaluateEpisode} / {@link evaluateSuite}. */
export interface ProtocolRunnerOptions {
  /** Number of joint samples passed to proper scoring rules. Default `200`. */
  samples?: number;
  /** Deterministic sampler seed. Default `42`. */
  seed?: number;
  calibration?: ProtocolCalibrationOptions;
  /** Linear weights for aggregate (`-Sum`) metrics. Defaults to equal weights of 1. */
  aggregateWeights?: number[];
  /** Bootstrap settings for suite summaries. */
  bootstrap?: {
    resamples?: number;
    confidence?: number;
    seed?: number;
  };
}

/** Per-episode protocol evaluation result. */
export interface EpisodeProtocolResult {
  episodeId: string;
  benchmark: BenchmarkFormat;
  horizon: number;
  variates: string[];
  metrics: {
    energyScore: number;
    variogramScore: number;
    mae: number;
    coverage80: number;
    coverage90: number;
    fev: FevMetrics;
    gift: GiftEvalMetrics;
    probts: ProbtsCombinedMetrics;
    aggregate: {
      weights: number[];
      mae: number;
      coverage80: number;
      coverage90: number;
    };
  };
  dependence: {
    mode: 'var' | 'copula';
    copula: 'gaussian' | 't';
    df: number | null;
    selectedLag: number;
    spectralRadius: number;
  };
  provenance: {
    samples: number;
    seed: number;
    calibratedOrigins: number;
  };
}

/** Suite evaluation output. */
export interface SuiteEvaluationResult {
  episodes: EpisodeProtocolResult[];
  summary: Record<string, SuiteMetricSummary>;
}
