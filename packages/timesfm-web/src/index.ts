/**
 * @agentix-e/timesfm-web
 *
 * Browser-compatible TimesFM time-series forecasting using onnxruntime-web.
 * All engine-agnostic APIs from `@agentix-e/timesfm-core` (model API, metrics,
 * XReg covariates, hierarchical reconciliation, multivariate dependence
 * forecasting) are re-exported here, so one install covers a browser app.
 *
 * ## Quick Start
 *
 * ```typescript
 * import {
 *   TimesFMModel,
 *   createForecastConfig,
 *   TimesFMWebInferenceEngine,
 *   loadModelFromUrl,
 * } from '@agentix-e/timesfm-web';
 *
 * // 1. Download the model
 * const { buffer } = await loadModelFromUrl('/models/timesfm-2.5.onnx');
 *
 * // 2. Create web engine and load model
 * const engine = new TimesFMWebInferenceEngine(config);
 * await engine.load(buffer);
 *
 * // 3. Create model with injected engine
 * const model = await TimesFMModel.fromPretrained({
 *   modelPath: '/models/timesfm-2.5.onnx',
 *   engine,
 * });
 *
 * // 4. Forecast
 * model.compile(createForecastConfig({ maxContext: 512, maxHorizon: 128 }));
 * const result = await model.forecast(24, [inputData]);
 * ```
 *
 * @module timesfm-web
 */

export * from '@agentix-e/timesfm-core/browser';
export { TimesFMWebInferenceEngine } from './web-engine.js';
export { configureOrtWebWasm } from './web-engine.js';
export type { WebEngineLogger, WebOrtSettings } from './web-engine.js';
export { loadModelFromUrl, checkModelAvailability } from './model-loader.js';
export type { ModelLoaderOptions, ModelLoadResult } from './model-loader.js';
export { loadWebOnnxSession } from './web-onnx.js';
export type { WebOnnxSessionOptions } from './web-onnx.js';
export { createChronos2Forecaster, createChronos3Forecaster } from './chronos.js';
