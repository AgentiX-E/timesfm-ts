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
  LlmAdvisorError,
  AgenticAdvisorError,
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

// ---- Model Downloader ----
export {
  downloadModel,
  defaultModelPath,
  isModelCached,
  getCachedModelPath,
} from './model-downloader.js';
export type { DownloadOptions, ProxyConfig, TimesFMDownloadSource } from './model-downloader.js';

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
} from './downloader.js';
export type {
  DownloadFileOptions,
  DownloadFileResult,
  DownloadMessageBuilders,
  DownloadSource,
  IntegrityRecord,
} from './downloader.js';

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

// ---- Agentic forecasting advisor and feature-gated combiner ----
export {
  CROSS_LEARNING_PATCH_BUDGET,
  DEFAULT_CONTEXT_CAP,
  DEFAULT_MAX_BATCH_SIZE,
  FeatureGatedCombiner,
  FORECAST_PATCH_SIZE,
  isDailyOrCoarserFrequency,
  memoryAwareBatchSize,
  profileSeries,
  recommendForecastPlan,
} from './forecast-advisor.js';
export type {
  AdvisorCapabilities,
  AdvisorOptions,
  FeatureGateConfig,
  ForecastPlan,
  SeriesProfile,
} from './forecast-advisor.js';

// ---- Multi-model orchestration and offline adaptive recommendation ----
export {
  applyAdvisorPlan,
  buildAdvisorInput,
  buildAdvisorPrompt,
  buildAdvisorSeriesEvidence,
  buildLearnedRouterSamples,
  createForecastAdvisor,
  createOpenAiCompatibleAdvisorClient,
  createRollingOriginSeries,
  heuristicAdvisorPlan,
  LearnedRouterAdvisor,
  LlmForecastAdvisor,
  normalizedMaseForForecasts,
  orchestrateForecasts,
  parseAdvisorPlan,
  resolveAdvisorDecision,
  runParallelOrchestration,
  scoreOrchestrationForecasts,
} from './orchestration.js';
export type {
  AdvisorApplication,
  AdvisorApplicationChoice,
  AdvisorApplicationError,
  AdvisorChatMessage,
  AdvisorDecision,
  AdvisorGroupEvidence,
  AdvisorInput,
  AdvisorLlmClient,
  AdvisorMetric,
  AdvisorParseContext,
  AdvisorPlan,
  AdvisorRecommendContext,
  AdvisorSeriesEvidence,
  AdvisorTraceEntry,
  ApplyAdvisorOptions,
  FetchLike,
  ForecastAdvisor,
  FunctionAdvisorOptions,
  HeuristicAdvisorOptions,
  LearnedRouterAdvisorOptions,
  LearnedRouterDataset,
  LlmForecastAdvisorOptions,
  MetricSummary,
  ModelRunSummary,
  OpenAiCompatibleClientOptions,
  OrchestrationBacktest,
  OrchestrationModel,
  OrchestrationOutcome,
  OrchestrationPipelineOptions,
  OrchestrationRunError,
  OrchestrationRunOptions,
  OrchestrationRunResult,
  OrchestrationSeries,
  RollingOriginOptions,
} from './orchestration.js';
export {
  AgenticAdvisor,
  buildAgentEvidence,
  buildAgentWindowLosses,
  createAgentPlanEvaluator,
  createDeterministicAgentPolicy,
  createLlmAgentPolicy,
  DEFAULT_AGENT_TOOLS,
} from './agentic.js';
export type {
  AgentCandidate,
  AgentCandidateStore,
  AgentEvidence,
  AgenticAdvisorOptions,
  AgentObservation,
  AgentPlanEvaluation,
  AgentPlanEvaluator,
  AgentPolicy,
  AgentPolicyContext,
  AgentStep,
  AgentTool,
  AgentToolContext,
  AgentToolInfo,
  AgentToolResult,
  AgentWindowLoss,
  DeterministicAgentPolicyOptions,
  LlmAgentPolicyOptions,
} from './agentic.js';
export {
  extractRouterFeatures,
  fitLearnedRouter,
  LearnedRouterModel,
  routerFeatureCount,
} from './learned-router.js';
export type {
  LearnedRouterModelData,
  LearnedRouterOptions,
  LearnedRouterSample,
  RouterFeatureInput,
} from './learned-router.js';

export * from './benchmarks/index.js';

// ---- Engine-agnostic ONNX session abstraction ----
export { wrapOrtSession } from './onnx-session.js';
export type {
  OnnxModelSource,
  OnnxSessionLike,
  OnnxTensorData,
  OnnxTensorLike,
  OrtRuntimeLike,
  OrtSessionLike,
  OrtTensorRuntimeLike,
} from './onnx-session.js';

// ---- Chronos-2 native forecasting (engine-agnostic) ----
export {
  CHRONOS2_DEFAULT_MAX_CONTEXT,
  CHRONOS2_DEFAULT_MAX_HORIZON,
  CHRONOS2_NATIVE_QUANTILE_LEVELS,
  CHRONOS2_OUTPUT_PATCH_SIZE,
  CHRONOS2_STANDARD_QUANTILE_LEVELS,
  Chronos2Forecaster,
} from './chronos2.js';
export type {
  Chronos2Covariate,
  Chronos2ForecastOutput,
  Chronos2ForecastParams,
  Chronos2Options,
} from './chronos2.js';

// ---- Chronos-3 native forecasting (engine-agnostic) ----
export {
  CHRONOS3_DEFAULT_MAX_CONTEXT,
  CHRONOS3_DEFAULT_MAX_HORIZON,
  CHRONOS3_DEFAULT_MAX_OUTPUT_PATCHES,
  CHRONOS3_MODEL_CONTEXT_LENGTH,
  CHRONOS3_NATIVE_QUANTILE_LEVELS,
  CHRONOS3_OUTPUT_PATCH_SIZE,
  CHRONOS3_STANDARD_QUANTILE_LEVELS,
  CHRONOS3_TREND_MIN_OBSERVATIONS,
  CHRONOS3_TREND_MIN_R2,
  CHRONOS3_UPSAMPLING_FACTOR,
  CHRONOS3_UPSAMPLING_MAX_HISTORY,
  Chronos3Forecaster,
} from './chronos3.js';
export type {
  Chronos3ForecastOutput,
  Chronos3ForecastParams,
  Chronos3Options,
} from './chronos3.js';
