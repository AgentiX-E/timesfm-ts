/**
 * Chronos-3 Node.js backend: re-exports the engine-agnostic forecaster from
 * `@agentix-e/timesfm-core` and adds the onnxruntime-node session loader.
 *
 * Model contract (local fp32 ONNX export of `amazon/chronos-3-*`,
 * Apache-2.0 weights, produced by `scripts/export-chronos3-onnx.py`):
 *   inputs:  context [B, T] float32 (T a multiple of the input patch size,
 *            NaN where missing), future_covariates [B, H] float32
 *            (H a multiple of the output patch size, NaN = unknown),
 *            group_ids [B] int64 (same ids enable cross-learning group
 *            attention across rows; distinct ids are independent rows)
 *   output:  quantile_preds [B, 103, H] float32
 */

import {
  Chronos3Forecaster,
  ConfigValidationError,
  wrapOrtSession,
  type Chronos3Options,
  type OnnxSessionLike,
  type OrtRuntimeLike,
} from '@agentix-e/timesfm-core';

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
} from '@agentix-e/timesfm-core';
export type {
  Chronos3ForecastOutput,
  Chronos3ForecastParams,
  Chronos3Options,
  OnnxModelSource,
  OnnxSessionLike,
  OnnxTensorData,
  OnnxTensorLike,
  OrtRuntimeLike,
  OrtSessionLike,
  OrtTensorRuntimeLike,
} from '@agentix-e/timesfm-core';

/**
 * Load a Chronos-3 ONNX model through onnxruntime-node.
 *
 * `options.ort` allows injecting an alternative runtime (used by tests).
 */
export async function loadChronos3Session(
  modelPath: string,
  options: { ort?: OrtRuntimeLike } = {},
): Promise<OnnxSessionLike> {
  if (!modelPath) {
    throw new ConfigValidationError('Chronos-3 modelPath must be a non-empty string.');
  }
  const ort = options.ort ?? ((await import('onnxruntime-node')) as unknown as OrtRuntimeLike);
  const session = await ort.InferenceSession.create(modelPath);
  return wrapOrtSession(ort, session);
}

/** Load a Chronos-3 ONNX model from disk and wrap it in a forecaster. */
export async function createChronos3Forecaster(
  modelPath: string,
  options: Chronos3Options = {},
): Promise<Chronos3Forecaster> {
  const session = await loadChronos3Session(modelPath);
  return new Chronos3Forecaster(session, options);
}
