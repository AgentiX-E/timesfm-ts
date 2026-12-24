/**
 * Benchmark dataset adapters and protocol scoring for fev-bench, GIFT-Eval
 * and ProbTS.  Available both from the root entry point and as the
 * `@agentix-e/timesfm-core/benchmarks` subpath.
 *
 * @module timesfm-core/benchmarks
 */

export {
  formatGiftEvalCsv,
  giftEvalResultRow,
  GIFT_EVAL_METRIC_COLUMNS,
  GIFT_EVAL_RESULT_COLUMNS,
  bootstrapCI,
  absSeasonalError,
  fevMetrics,
  giftEvalMetrics,
  masePerVariate,
  probtsCombinedMetrics,
  quantileLoss,
  safeMean,
  seasonalityFromFreq,
  STANDARD_QUANTILE_LEVELS,
} from './metrics.js';
export {
  loadFevEpisodes,
  loadGiftEvalEpisodes,
  loadProbtsEpisodes,
  parseExportRecords,
  resolveCutoffs,
  validateEpisode,
} from './loaders.js';
export { evaluateEpisode, evaluateSuite, SUMMARY_EXTRACTORS } from './runner.js';
export {
  ACCURACY_BASELINES,
  baselineForecast,
  buildAccuracyEpisodes,
  evaluateAccuracySuite,
  scoreAccuracyForecast,
  toAccuracyForecastValues,
} from './accuracy.js';
export type {
  AccuracyBaseline,
  AccuracyForecaster,
  AccuracyMethodSummary,
  AccuracyRatios,
  AccuracyRow,
  AccuracyScores,
  AccuracySeries,
  AccuracySuiteOptions,
  AccuracySuiteSummary,
} from './accuracy.js';
export type {
  BenchmarkFormat,
  BootstrapInterval,
  CanonicalEpisode,
  EpisodeCovariate,
  EpisodeProtocolResult,
  FevMetrics,
  FevTaskConfig,
  GiftEvalConfig,
  GiftEvalMetrics,
  ProtocolCalibrationOptions,
  ProtocolForecaster,
  ProtocolRunnerOptions,
  ProbtsCombinedMetrics,
  ProbtsConfig,
  QuantileForecastValues,
  SuiteEvaluationResult,
  SuiteMetricSummary,
  WindowConfig,
} from './types.js';
export {
  GIFT_EVAL_CONFIGS,
  GIFT_EVAL_CONFIG_COUNT,
  GIFT_EVAL_DOMAINS,
  GIFT_EVAL_TERMS,
  giftEvalConfigInfo,
  giftEvalVariates,
  normalizeGiftEvalConfigName,
} from './gift-eval-configs.js';
export type { GiftEvalConfigInfo, GiftEvalDomain, GiftEvalTerm } from './gift-eval-configs.js';
export {
  averageGiftEvalSummaries,
  compareGiftEvalScores,
  geometricMean,
  giftEvalBaselineForecast,
  scoreGiftEvalWindow,
  summarizeGiftEval,
  truncateGiftEvalContext,
} from './gift-eval.js';
export type {
  GiftEvalBaselineMethod,
  GiftEvalComparison,
  GiftEvalForecast,
  GiftEvalSummary,
  GiftEvalWindow,
  GiftEvalWindowScores,
} from './gift-eval.js';
