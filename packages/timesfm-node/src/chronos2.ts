/**
 * Chronos-2 Node.js backend: re-exports the engine-agnostic forecaster from
 * `@agentix-e/timesfm-core` and adds the onnxruntime-node session loader.
 *
 * Model contract (OpenSTEF/chronos-2-onnx dynamic fp32 export of
 * amazon/chronos-2, Apache-2.0 weights):
 *   inputs:  context [B, T] float32, group_ids [B] int64,
 *            attention_mask [B, T] float32 (1 observed, 0 missing),
 *            future_covariates [B, H] float32,
 *            future_covariates_mask [B, H] float32 (1 known, 0 unknown)
 *   output:  quantile_preds [B, 21, H] float32
 */

import {
  Chronos2Forecaster,
  ConfigValidationError,
  wrapOrtSession,
  type Chronos2Options,
  type OnnxSessionLike,
  type OrtRuntimeLike,
} from '@agentix-e/timesfm-core';

export {
  CHRONOS2_DEFAULT_MAX_CONTEXT,
  CHRONOS2_DEFAULT_MAX_HORIZON,
  CHRONOS2_NATIVE_QUANTILE_LEVELS,
  CHRONOS2_OUTPUT_PATCH_SIZE,
  CHRONOS2_STANDARD_QUANTILE_LEVELS,
  Chronos2Forecaster,
  wrapOrtSession,
} from '@agentix-e/timesfm-core';
export type {
  Chronos2Covariate,
  Chronos2ForecastOutput,
  Chronos2ForecastParams,
  Chronos2Options,
  OnnxModelSource,
  OnnxSessionLike,
  OnnxTensorData,
  OnnxTensorLike,
  OrtRuntimeLike,
  OrtSessionLike,
  OrtTensorRuntimeLike,
} from '@agentix-e/timesfm-core';

/**
 * Load the Chronos-2 ONNX model through onnxruntime-node.
 *
 * `options.ort` allows injecting an alternative runtime (used by tests).
 */
export async function loadChronos2Session(
  modelPath: string,
  options: { ort?: OrtRuntimeLike } = {},
): Promise<OnnxSessionLike> {
  if (!modelPath) {
    throw new ConfigValidationError('Chronos-2 modelPath must be a non-empty string.');
  }
  const ort = options.ort ?? ((await import('onnxruntime-node')) as unknown as OrtRuntimeLike);
  const session = await ort.InferenceSession.create(modelPath);
  return wrapOrtSession(ort, session);
}

/** Load a Chronos-2 ONNX model from disk and wrap it in a forecaster. */
export async function createChronos2Forecaster(
  modelPath: string,
  options: Chronos2Options = {},
): Promise<Chronos2Forecaster> {
  const session = await loadChronos2Session(modelPath);
  return new Chronos2Forecaster(session, options);
}
