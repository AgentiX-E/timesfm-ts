/**
 * @agentix-e/timesfm-node
 *
 * Complete Node.js forecasting toolkit:
 *   - All engine-agnostic model APIs, metrics, XReg covariates, hierarchical
 *     reconciliation and multivariate dependence forecasting re-exported from
 *     `@agentix-e/timesfm-core`
 *   - `TimesFMNodeEngine` — TimesFM 2.5 inference backed by `onnxruntime-node`
 *   - Chronos-2 ONNX backend — native multivariate and covariate-informed
 *     forecasting (`Chronos2Forecaster`, `createChronos2Forecaster`)
 *   - Chronos-3 ONNX backend — native univariate forecasting with the
 *     official pipeline enhancements (`Chronos3Forecaster`, `createChronos3Forecaster`)
 *
 * Install this single package to run TimesFM and Chronos-2 in Node.js.
 *
 * @module timesfm-node
 */

export * from '@agentix-e/timesfm-core';
export { TimesFMNodeEngine, createDefaultEngine } from './node-engine.js';
export {
  CHRONOS2_DEFAULT_MAX_CONTEXT,
  CHRONOS2_DEFAULT_MAX_HORIZON,
  CHRONOS2_NATIVE_QUANTILE_LEVELS,
  CHRONOS2_OUTPUT_PATCH_SIZE,
  CHRONOS2_STANDARD_QUANTILE_LEVELS,
  Chronos2Forecaster,
  createChronos2Forecaster,
  loadChronos2Session,
  wrapOrtSession,
} from './chronos2.js';
export type {
  Chronos2Covariate,
  Chronos2ForecastOutput,
  Chronos2ForecastParams,
  Chronos2Options,
  OnnxSessionLike,
  OnnxTensorData,
  OnnxTensorLike,
  OrtRuntimeLike,
} from './chronos2.js';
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
  createChronos3Forecaster,
  loadChronos3Session,
} from './chronos3.js';
export type {
  Chronos3ForecastOutput,
  Chronos3ForecastParams,
  Chronos3Options,
} from './chronos3.js';
export {
  CHRONOS2_DEFAULT_MODEL_BYTES,
  CHRONOS2_DEFAULT_MODEL_SHA256,
  CHRONOS2_DEFAULT_MODEL_URL,
  CHRONOS2_DESCRIPTOR_FILENAME,
  CHRONOS2_GITHUB_RELEASE_URL,
  CHRONOS2_HUGGINGFACE_URL,
  CHRONOS2_ONNX_FILENAME,
  CHRONOS2_RELEASE_ASSET,
  CHRONOS2_RELEASE_TAG,
  defaultChronos2ModelPath,
  downloadChronos2Model,
} from './chronos2-downloader.js';
export type { Chronos2DownloadOptions, Chronos2DownloadSource } from './chronos2-downloader.js';
export {
  CHRONOS3_DEFAULT_MODEL_SIZE,
  CHRONOS3_MODEL_SIZES,
  chronos3DescriptorFilename,
  chronos3GithubReleaseUrl,
  chronos3OnnxFilename,
  chronos3ReleaseAsset,
  chronos3ReleaseTag,
  defaultChronos3ModelPath,
  downloadChronos3Model,
} from './chronos3-downloader.js';
export type {
  Chronos3DownloadOptions,
  Chronos3DownloadSource,
  Chronos3ModelSize,
} from './chronos3-downloader.js';
