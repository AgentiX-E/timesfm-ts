/**
 * @agentix-e/timesfm-core/browser
 *
 * Browser-safe entry point for `@agentix-e/timesfm-core`. Exports the full
 * inference, forecasting, covariate, reconciliation, multivariate and
 * benchmark API surfaces without pulling in Node-only modules (model
 * downloaders, filesystem access, child processes). `@agentix-e/timesfm-web`
 * re-exports this entry, so browser bundles only include portable code.
 *
 * @module timesfm-core/browser
 */

export {
  ERROR_CODES,
  isTimesFMError,
  TimesFMError,
  ModelNotCompiledError,
  ModelNotFoundError,
  RuntimeUnavailableError,
  ConfigValidationError,
  InvalidHorizonError,
  HorizonExceededError,
  InvalidContextError,
  ForecasterDisposedError,
  DownloadError,
  ProxyAuthError,
  ChecksumMismatchError,
  InferenceError,
  HierarchyValidationError,
  CovariateError,
} from './errors.js';
export type { TimesFMErrorCode } from './errors.js';

// ---- Public API ----
export { TimesFMModel } from './model.js';

// ---- Deterministic forecaster, validation & serialization ----
export { createTimesfmForecaster, TimesFMForecaster, DEFAULT_ROUND_DIGITS } from './forecaster.js';
export type { TimesFMForecasterModel, TimesFMForecasterOptions } from './forecaster.js';
export {
  assertForecastable,
  forecastValidationError,
  validateForecastRequest,
  MIN_CONTEXT_LENGTH,
  RECOMMENDED_CONTEXT_LENGTH,
  RECOMMENDED_MIN_CONTEXT_PER_HORIZON,
} from './validation.js';
export type {
  ForecastRequestLike,
  ForecastValidationIssue,
  ForecastValidationOptions,
} from './validation.js';
export {
  DEFAULT_WALL_CLOCK_FIELDS,
  MAX_DETERMINISTIC_DIGITS,
  canonicalizeValue,
  forecastFingerprint,
  roundDeterministic,
  roundForecastOutput,
  serializeForecast,
  validateRoundDigits,
} from './deterministic.js';
export type { DeterministicSerializeOptions } from './deterministic.js';

// ---- Configuration ----
export {
  createForecastConfig,
  validateAndNormalizeConfig,
  configsEqual,
  suggestBatchSize,
} from './config.js';
export type { SuggestBatchSizeOptions } from './config.js';

// ---- Model Descriptor ----
export {
  type ModelDescriptor,
  type OnnxDescriptor,
  type ArchitectureDescriptor,
  type ProcessingDescriptor,
  type ModelIdentity,
  ENGINE_SUPPORTED_SCHEMA,
  PRECISION_DEFAULT,
  descriptorToModelConfig,
  loadModelDescriptor,
  resolveModelConfig,
} from './model-descriptor.js';
export type { ModelPrecision } from './model-descriptor.js';

// ---- Types ----
export type {
  ForecastConfig,
  ModelConfig,
  ModelLoadOptions,
  ForecastOutput,
  ForecastCallOptions,
  BatchForecastRequest,
  ProgressEvent,
  ProgressCallback,
  ITimesFMModel,
  CovariateForecastParams,
  CovariateForecastOutput,
  Series,
  BatchSeries,
  Mask,
  BatchMask,
} from './types.js';

export {
  DEFAULT_FORECAST_CONFIG,
  TIMESFM_25_CONFIG,
  QUANTILE_INDICES,
  QUANTILE_NAMES,
  createTimesFM25Config,
} from './types.js';

// ---- Inference Backend (abstraction only — concrete engines in timesfm-node / timesfm-web) ----

export type { IInferenceEngine, RawModelOutput } from './types.js';

// ---- Utilities (for advanced users) ----
export {
  stripLeadingNaNs,
  linearInterpolateNaNs,
  cleanSeries,
  hasNaN,
  countNaN,
  stripTrailingNaNs,
  replaceInfWithNaN,
} from './utils/nan-handler.js';

export { createRunningStats, updateRunningStats, computeStats } from './utils/stats.js';
export type { RunningStats } from './utils/stats.js';

export { revin, revinBatch, revinBatch4D } from './utils/revin.js';

export {
  reshape2D,
  reshape3D,
  leftPad,
  concat,
  concatUint8,
  stack,
  sliceEach,
  takeLast,
  clipMin,
  clipMax,
  elementwiseMean,
  elementwiseDiff,
  negate,
  mean,
  std,
  allNonNegative,
  hasInvalid,
} from './utils/tensor-utils.js';

// ---- Pre/Post processing ----
export { preprocess } from './preprocessor.js';
export type { PreprocessedData } from './preprocessor.js';

export {
  flipQuantileArray,
  fixQuantileCrossing,
  applyContinuousQuantileHead,
  reverseInputNormalization,
  postProcess,
} from './postprocessor.js';

// ---- Decode loop ----
export { decode } from './inference/decode-loop.js';
export type { DecodeResult } from './inference/decode-loop.js';

// ---- Evaluation Metrics ----
export { mae, rmse, mape, smape, mase, r2Score, picCoverage, piWidth } from './helpers/metrics.js';

// ---- Quantile Helpers ----
export { getQuantile, getPredictionInterval } from './helpers/quantile.js';

// ---- Exogenous covariates (XReg) ----
export { forecastWithCovariates, OneHotEncoder } from './xreg/index.js';
export type { Category, OneHotEncoderState, XRegMode } from './xreg/index.js';

// ---- Hierarchical reconciliation ----
export {
  buildSummingMatrix,
  computeProjectionMatrix,
  reconcileBaseForecasts,
  reconcileForecast,
} from './hierarchical/index.js';
export type {
  BaseForecasts,
  HierarchicalForecastOutput,
  HierarchicalForecastParams,
  HierarchyDefinition,
  HierarchyNode,
  ReconciledResult,
  ReconciliationResult,
  ReconciliationStrategy,
  ReconcileOptions,
  SummingMatrixResult,
} from './hierarchical/index.js';

// ---- Multivariate joint forecasting ----
export {
  aggregateSampleQuantiles,
  calibrateDependence,
  deserializeDependenceModel,
  energyScore,
  evaluateJointForecast,
  eventProbability,
  fitDependenceModel,
  forecastJoint,
  generateJointSamples,
  intervalCoverage,
  inverseMarginalQuantile,
  maeForecast,
  serializeDependenceModel,
  validateDependenceModel,
  validateMarginalOutput,
  variogramScore,
  DEFAULT_SAMPLES,
  DEFAULT_SEED,
  MARGINAL_QUANTILE_LEVELS,
  MAX_NORMAL_SCORE,
} from './multivariate/index.js';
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
} from './multivariate/index.js';

// ---- Benchmark adapters and evaluation protocols (fev-bench, GIFT-Eval, ProbTS) ----

// ---- Forecast Ensembling ----
export {
  AdaptiveEnsemble,
  combineQuantileForecasts,
  normalizeEnsembleWeights,
} from './ensemble.js';
export type {
  AdaptiveEnsembleOptions,
  EnsembleForecast,
  EnsembleForecastLike,
} from './ensemble.js';

export * from './benchmarks/index.js';
