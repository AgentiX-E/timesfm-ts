/**
 * Public types for the multivariate joint forecasting layer.
 */

import type { ForecastOutput, ITimesFMModel } from '@agentix-e/timesfm-core';

/** Copula family used to couple marginal forecast distributions. */
export type CopulaType = 'gaussian' | 't';

/** Temporal residual model selected during calibration. */
export type TemporalModel = 'auto' | 'var' | 'copula';

/** Options controlling dependence-model estimation. */
export interface DependenceFitOptions {
  /** Copula family. `'auto'` selects Gaussian or Student-t by profile likelihood. */
  copula?: CopulaType | 'auto';
  /** Temporal structure. `'auto'` selects VAR when BIC favors at least one lag. */
  temporalModel?: TemporalModel;
  /** Maximum VAR lag order considered during BIC selection. Default 2. */
  maxLag?: number;
  /** Ridge penalty for VAR coefficients (scaled by the number of rows). Default 1e-3. */
  ridge?: number;
  /** Stationarity cap on the companion-matrix spectral radius. Default 0.98. */
  varianceRetention?: number;
  /** Explicit Student-t degrees of freedom (skips profile-likelihood estimation). */
  df?: number;
  /** Candidate degrees of freedom for profile-likelihood estimation. */
  dfGrid?: readonly number[];
  /** Maximum pseudo-observations used for Student-t df estimation. Default 512. */
  maxLikelihoodRows?: number;
}

/** Human-readable calibration diagnostics stored alongside the model. */
export interface DependenceDiagnostics {
  /** Number of rolling origins used during calibration. */
  nOrigins: number;
  /** Residual horizon length used during calibration. */
  nHorizon: number;
  /** Number of variates. */
  nVariates: number;
  /** OAS shrinkage intensity applied to the selected correlation matrix. */
  shrinkage: number;
  /** VAR lag selected by BIC (0 when the copula mode is active). */
  selectedLag: number;
  /** Companion-matrix spectral radius (0 in copula mode). */
  spectralRadius: number;
  /** BIC of the selected VAR spec, or null when VAR was not fitted. */
  bicVar: number | null;
  /** Log-likelihood of the selected copula, or null when VAR mode was selected. */
  copulaLogLik: number | null;
  /** Student-t degrees of freedom (null for Gaussian). */
  df: number | null;
}

/**
 * Serializable residual dependence model.
 *
 * `correlation` is an nVariates × nVariates positive-definite correlation
 * matrix. `coefficients[l][i][j]` maps variate j at lag `l + 1` to variate i
 * in VAR mode (`mode === 'var'`). In copula mode `coefficients` is empty and
 * `horizonRho` controls the AR(1) correlation across forecast horizons.
 */
export interface DependenceModel {
  version: 1;
  nVariates: number;
  horizon: number;
  mode: 'var' | 'copula';
  copula: CopulaType;
  df: number | null;
  correlation: number[][];
  coefficients: number[][][];
  innovationStd: number[];
  scales: number[];
  horizonRho: number;
  diagnostics: DependenceDiagnostics;
}

/** Residual trajectories shaped [origin][horizon][variate] (actual − point forecast). */
export type ResidualTensor = number[][][];

/** Options for generating joint samples from a marginal forecast. */
export interface SampleOptions {
  /** Requested forecast horizon (defaults to the marginal forecast length). */
  horizon?: number;
  /** Number of joint sample paths. Default 200. */
  samples?: number;
  /** Seed for deterministic PRNG. Default 42. */
  seed?: number;
  /**
   * Initial VAR state, length nVariates × selectedLag, ordered chronologically
   * (oldest lag block first, most recent lag block last). Defaults to zeros.
   */
  initialState?: readonly number[];
}

/** Result of joint sample generation. */
export interface JointSampleResult {
  /** samples[sampleIndex][variateIndex][horizonStep] */
  samples: Float32Array[][];
  copula: CopulaType;
  /** Student-t degrees of freedom, or null for Gaussian. */
  df: number | null;
  seed: number;
  sampleCount: number;
}

/** Function performing a marginal (per-variate) forecast. */
export type MarginalForecaster = (
  inputs: Float32Array[],
  horizon: number,
) => Promise<ForecastOutput>;

/** Options for rolling-origin residual calibration. */
export interface CalibrationOptions {
  /** Aligned historical series, one per variate. Equal lengths required. */
  inputs: Float32Array[];
  /** Forecast horizon used for calibration residuals. */
  horizon: number;
  /** Number of rolling origins ending at the end of the series. Default 8. */
  origins?: number;
  /** Step between consecutive origins. Default 1. */
  stride?: number;
  /** Minimum history length allowed at the earliest origin. Default 32. */
  minContext?: number;
  /** Dependence-model fitting options. */
  fit?: DependenceFitOptions;
}

/** Options for joint forecasting with a TimesFM model plus dependence layer. */
export interface ForecastJointParams {
  /** Aligned historical series, one per variate. Equal lengths required. */
  inputs: Float32Array[];
  /** Forecast horizon. */
  horizon: number;
  /** Fitted dependence model. */
  dependence: DependenceModel;
  /** Number of joint samples. Default 200. */
  samples?: number;
  /** PRNG seed. Default 42. */
  seed?: number;
  /** Optional VAR initial state (see {@link SampleOptions.initialState}). */
  initialState?: readonly number[];
  /** Optional exogenous covariates forwarded to forecastWithCovariates(). */
  covariates?: {
    /**
     * The joint horizon (`ForecastJointParams.horizon`) is always forwarded to
     * the covariate engine; passing a different value here is rejected.
     */
    horizon?: number;
    dynamicNumericalCovariates?: Record<string, Float32Array[]>;
    dynamicCategoricalCovariates?: Record<string, (number | string)[][]>;
    staticNumericalCovariates?: Record<string, number[]>;
    staticCategoricalCovariates?: Record<string, (number | string)[]>;
    xregMode?: 'xreg + timesfm' | 'timesfm + xreg';
    normalizeXregTargetPerInput?: boolean;
    ridge?: number;
    maxRowsPerCol?: number;
  };
}

/** Joint forecast output: marginal forecast fields plus joint sample paths. */
export interface JointForecastOutput extends ForecastOutput {
  samples: Float32Array[][];
  copula: CopulaType;
  df: number | null;
  seed: number;
  sampleCount: number;
  /** Present when covariates were used (forwarded from the XReg engine). */
  xregOutputs?: Float32Array[];
  /** Backcast may be absent depending on model configuration. */
}

/** Aggregate quantiles computed from joint sample paths. */
export interface AggregateQuantileOutput {
  /** Aggregate median (level 0.5). */
  pointForecast: Float32Array;
  /** Quantiles aligned with the requested levels (default q10..q90). */
  quantileForecast: Float32Array[];
  /** Quantile levels corresponding to `quantileForecast`. */
  levels: number[];
}

/** A model that can produce marginal forecasts for joint calibration. */
export type MarginalForecastModel = Pick<ITimesFMModel, 'forecast' | 'forecastWithCovariates'>;

/** Joint metrics computed from samples against observations. */
export interface JointEvaluation {
  energyScore: number;
  variogramScore: number;
  mae: number;
  coverage80: number;
  coverage90: number;
}
