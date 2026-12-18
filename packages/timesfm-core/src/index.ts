/**
 * @agentix-e/timesfm-core
 *
 * Node.js/TypeScript reimplementation of Google Research's TimesFM —
 * a decoder-only foundation model for zero-shot time-series forecasting.
 *
 * @module timesfm-core
 */

// ---- Errors (public hierarchy) ----
export {
  TimesFMError,
  ModelNotCompiledError,
  ModelNotFoundError,
  ConfigValidationError,
  HorizonExceededError,
  DownloadError,
  ProxyAuthError,
  ChecksumMismatchError,
  InferenceError,
  HierarchyValidationError,
  CovariateError,
} from './errors';

// ---- Public API ----
export { TimesFMModel } from './model';

// ---- Model Downloader ----
export {
  downloadModel,
  defaultModelPath,
  isModelCached,
  getCachedModelPath,
} from './model-downloader';
export type { DownloadOptions, ProxyConfig, TimesFMDownloadSource } from './model-downloader';

// ---- Shared download engine (TimesFM + Chronos-2) ----
export {
  downloadFile,
  extractZip,
  integritySidecarPath,
  readIntegrityRecordSync,
  recordVerifiedFile,
  replaceFile,
  resolveProxyConfig,
  sha256File,
  verifyFileIntegrity,
} from './downloader';
export type {
  DownloadFileOptions,
  DownloadFileResult,
  DownloadMessageBuilders,
  DownloadSource,
  IntegrityRecord,
} from './downloader';

// ---- Configuration ----
export {
  createForecastConfig,
  validateAndNormalizeConfig,
  configsEqual,
  suggestBatchSize,
} from './config';
export type { SuggestBatchSizeOptions } from './config';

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
} from './model-descriptor';
export type { ModelPrecision } from './model-descriptor';

// ---- Types ----
export type {
  ForecastConfig,
  ModelConfig,
  ModelLoadOptions,
  ForecastOutput,
  ForecastCallOptions,
  ProgressEvent,
  ProgressCallback,
  ITimesFMModel,
  CovariateForecastParams,
  CovariateForecastOutput,
  Series,
  BatchSeries,
  Mask,
  BatchMask,
} from './types';

export {
  DEFAULT_FORECAST_CONFIG,
  TIMESFM_25_CONFIG,
  QUANTILE_INDICES,
  QUANTILE_NAMES,
  createTimesFM25Config,
} from './types';

// ---- Inference Backend (abstraction only — concrete engines in timesfm-node / timesfm-web) ----

export type { IInferenceEngine, RawModelOutput } from './types';

// ---- Utilities (for advanced users) ----
export {
  stripLeadingNaNs,
  linearInterpolateNaNs,
  cleanSeries,
  hasNaN,
  countNaN,
  stripTrailingNaNs,
  replaceInfWithNaN,
} from './utils/nan-handler';

export { createRunningStats, updateRunningStats, computeStats } from './utils/stats';
export type { RunningStats } from './utils/stats';

export { revin, revinBatch, revinBatch4D } from './utils/revin';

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
} from './utils/tensor-utils';

// ---- Pre/Post processing ----
export { preprocess } from './preprocessor';
export type { PreprocessedData } from './preprocessor';

export {
  flipQuantileArray,
  fixQuantileCrossing,
  applyContinuousQuantileHead,
  reverseInputNormalization,
  postProcess,
} from './postprocessor';

// ---- Decode loop ----
export { decode } from './inference/decode-loop';
export type { DecodeResult } from './inference/decode-loop';

// ---- Evaluation Metrics ----
export { mae, rmse, mape, smape, mase, r2Score, picCoverage, piWidth } from './helpers/metrics';

// ---- Quantile Helpers ----
export { getQuantile, getPredictionInterval } from './helpers/quantile';

// ---- Exogenous covariates (XReg) ----
export { forecastWithCovariates, OneHotEncoder } from './xreg';
export type { Category, OneHotEncoderState, XRegMode } from './xreg';

// ---- Hierarchical reconciliation ----
export {
  buildSummingMatrix,
  computeProjectionMatrix,
  reconcileBaseForecasts,
  reconcileForecast,
} from './hierarchical';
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
} from './hierarchical';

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
} from './multivariate';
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
} from './multivariate';

// ---- Benchmark adapters and evaluation protocols (fev-bench, GIFT-Eval, ProbTS) ----

export * from './benchmarks/index';
