/**
 * Browser entry points for the Chronos-2 and Chronos-3 ONNX forecasters.
 *
 * The forecasters themselves live in `@agentix-e/timesfm-core/browser`; these
 * helpers load the ONNX graph with onnxruntime-web (WASM / WebGPU) and wire
 * it into the engine-agnostic session abstraction.
 *
 * @module chronos
 */

import {
  Chronos2Forecaster,
  Chronos3Forecaster,
  type Chronos2Options,
  type Chronos3Options,
  type OnnxModelSource,
} from '@agentix-e/timesfm-core/browser';
import { loadWebOnnxSession, type WebOnnxSessionOptions } from './web-onnx.js';

/**
 * Load a Chronos-2 ONNX model in the browser and wrap it in a forecaster.
 *
 * @param source  Model URL, ArrayBuffer or Uint8Array.
 * @param options Forecaster options (context, horizon, quantile levels).
 * @param sessionOptions ONNX Runtime Web session options (WASM path, providers).
 */
export async function createChronos2Forecaster(
  source: OnnxModelSource,
  options: Chronos2Options = {},
  sessionOptions: WebOnnxSessionOptions = {},
): Promise<Chronos2Forecaster> {
  const session = await loadWebOnnxSession(source, sessionOptions);
  return new Chronos2Forecaster(session, options);
}

/**
 * Load a Chronos-3 ONNX model in the browser and wrap it in a forecaster.
 *
 * @param source  Model URL, ArrayBuffer or Uint8Array.
 * @param options Forecaster options (enhancements, context, horizon).
 * @param sessionOptions ONNX Runtime Web session options (WASM path, providers).
 */
export async function createChronos3Forecaster(
  source: OnnxModelSource,
  options: Chronos3Options = {},
  sessionOptions: WebOnnxSessionOptions = {},
): Promise<Chronos3Forecaster> {
  const session = await loadWebOnnxSession(source, sessionOptions);
  return new Chronos3Forecaster(session, options);
}
