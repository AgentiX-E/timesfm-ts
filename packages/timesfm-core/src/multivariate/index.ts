/**
 * Joint multivariate forecasting on top of TimesFM's univariate marginals.
 *
 * Provides:
 *   - Rolling-origin residual calibration (`calibrateDependence`)
 *   - Serializable residual dependence models: Gaussian/Student-t copula with
 *     OAS-shrunk correlation, or Ridge VAR(p) with BIC lag selection
 *   - Deterministic joint sample generation (`generateJointSamples`)
 *   - Joint forecasting with TimesFM + optional XReg covariates (`forecastJoint`)
 *   - Aggregate quantiles and event probabilities from joint samples
 *   - Joint proper scoring rules (energy score, variogram score) and coverage
 *
 * Also available as the `@agentix-e/timesfm-core/multivariate` subpath and
 * re-exported from the `@agentix-e/timesfm-node` / `@agentix-e/timesfm-web`
 * entry points.
 *
 * @module timesfm-core/multivariate
 */

export { fitDependenceModel } from './calibration.js';
export { calibrateDependence, forecastJoint } from './forecast.js';
export {
  aggregateSampleQuantiles,
  eventProbability,
  generateJointSamples,
  DEFAULT_SAMPLES,
  DEFAULT_SEED,
} from './sampling.js';
export {
  deserializeDependenceModel,
  serializeDependenceModel,
  validateDependenceModel,
} from './validate.js';
export {
  energyScore,
  evaluateJointForecast,
  intervalCoverage,
  maeForecast,
  variogramScore,
} from './evaluation.js';
export {
  inverseMarginalQuantile,
  MAX_NORMAL_SCORE,
  MARGINAL_QUANTILE_LEVELS,
  validateMarginalOutput,
} from './marginal.js';

export type {
  AggregateQuantileOutput,
  CalibrationOptions,
  CopulaType,
  DependenceDiagnostics,
  DependenceFitOptions,
  DependenceModel,
  ForecastJointParams,
  JointEvaluation,
  JointForecastOutput,
  JointSampleResult,
  MarginalForecastModel,
  MarginalForecaster,
  ResidualTensor,
  SampleOptions,
  TemporalModel,
} from './types.js';
