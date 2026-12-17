/**
 * @agentix-e/timesfm-chronos2
 *
 * Optional native multivariate backend powered by Chronos-2 ONNX.
 *
 * Chronos-2 (Amazon, Apache-2.0 weights) is an encoder-only model with
 * alternating time attention and group attention. Rows sharing a `group_id`
 * form one joint task, so multiple targets and known-future covariates can
 * be forecast in a single forward pass.
 *
 * The adapter accepts either a pre-built ONNX session (e.g. from
 * onnxruntime-web or a custom runtime) implementing {@link OnnxSessionLike},
 * or loads a dynamic-shape Chronos-2 ONNX file through onnxruntime-node.
 *
 * @module timesfm-chronos2
 */

export {
  Chronos2Forecaster,
  CHRONOS2_DEFAULT_MAX_CONTEXT,
  CHRONOS2_DEFAULT_MAX_HORIZON,
  CHRONOS2_NATIVE_QUANTILE_LEVELS,
  CHRONOS2_OUTPUT_PATCH_SIZE,
  CHRONOS2_STANDARD_QUANTILE_LEVELS,
  createChronos2Forecaster,
  loadChronos2Session,
  wrapOrtSession,
} from './chronos2';
export type {
  Chronos2Covariate,
  Chronos2ForecastOutput,
  Chronos2ForecastParams,
  Chronos2Options,
  OnnxSessionLike,
  OnnxTensorData,
  OnnxTensorLike,
  OrtRuntimeLike,
} from './chronos2';
