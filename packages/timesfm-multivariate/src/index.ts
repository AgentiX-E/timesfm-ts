/**
 * @agentix-e/timesfm-multivariate
 *
 * Joint multivariate forecasting on top of TimesFM's univariate marginals.
 *
 * The package provides:
 *   - Rolling-origin residual calibration (`calibrateDependence`)
 *   - Serializable residual dependence models: Gaussian/Student-t copula with
 *     OAS-shrunk correlation, or Ridge VAR(p) with BIC lag selection
 *   - Deterministic joint sample generation (`generateJointSamples`)
 *   - Joint forecasting with TimesFM + optional XReg covariates (`forecastJoint`)
 *   - Aggregate quantiles and event probabilities from joint samples
 *   - Joint proper scoring rules (energy score, variogram score) and coverage
 *
 * @module timesfm-multivariate
 */

export { fitDependenceModel } from './calibration';
export { calibrateDependence, forecastJoint } from './forecast';
export {
  aggregateSampleQuantiles,
  eventProbability,
  generateJointSamples,
  DEFAULT_SAMPLES,
  DEFAULT_SEED,
} from './sampling';
export {
  deserializeDependenceModel,
  serializeDependenceModel,
  validateDependenceModel,
} from './validate';
export {
  energyScore,
  evaluateJointForecast,
  intervalCoverage,
  maeForecast,
  variogramScore,
} from './evaluation';
export {
  inverseMarginalQuantile,
  MAX_NORMAL_SCORE,
  MARGINAL_QUANTILE_LEVELS,
  validateMarginalOutput,
} from './marginal';

export {
  DEFAULT_DF_GRID,
  fitCorrelation,
  gaussianCopulaLogLikelihood,
  selectCopula,
  studentTCopulaLogLikelihood,
} from './copula';
export type { CopulaSelection, CopulaSelectionOptions, CorrelationFit } from './copula';
export { fitVarModel } from './var';
export type { VarFitOptions, VarFitResult } from './var';

export { SeededRandom } from './random';
export {
  clamp,
  logGamma,
  mean,
  midRankUniforms,
  normCdf,
  normInv,
  normPdf,
  normalScores,
  populationStd,
  regularizedBeta,
  sampleQuantile,
  tCdf,
  tInv,
} from './stats';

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
} from './types';
