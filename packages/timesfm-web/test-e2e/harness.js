/**
 * Browser E2E harness — bundled by esbuild and executed inside Chromium.
 *
 * Imports the built `@agentix-e/timesfm-web` entry (which re-exports the
 * browser-safe `@agentix-e/timesfm-core/browser` surface) and exposes two
 * functions on `window.__timesfmE2E` so the Playwright driver can exercise
 * the real WebAssembly inference path end to end.
 */

import {
  TimesFMModel,
  TIMESFM_25_CONFIG,
  createForecastConfig,
  isTimesFMError,
} from '@agentix-e/timesfm-core/browser';
import { TimesFMWebInferenceEngine, loadModelFromUrl } from '@agentix-e/timesfm-web';

function makeLogger(sink) {
  return {
    info: (message) => sink.push(`info:${message}`),
    warn: (message) => sink.push(`warn:${message}`),
    error: (message) => sink.push(`error:${message}`),
  };
}

/**
 * Run a full forecast inside the browser.
 *
 * @param {object} options
 * @param {string} options.modelUrl
 * @param {string} [options.wasmPath]
 * @param {Array<'webgpu' | 'wasm' | 'webgl'>} [options.providers]
 * @param {'url' | 'buffer'} [options.preload]
 * @param {number[]} options.input
 * @param {number} [options.horizon]
 * @param {number} [options.maxContext]
 * @param {number} [options.maxHorizon]
 */
async function run(options) {
  const {
    modelUrl,
    wasmPath,
    providers = ['wasm'],
    preload = 'url',
    input,
    horizon = 24,
    maxContext = 256,
    maxHorizon = 128,
  } = options;
  const logs = [];
  const logger = makeLogger(logs);
  const engine = new TimesFMWebInferenceEngine(TIMESFM_25_CONFIG, providers, undefined, logger);
  if (wasmPath) engine.setWasmPath(wasmPath);

  let bufferInfo = null;
  const startedAt = performance.now();
  if (preload === 'buffer') {
    const progressEvents = [];
    const loaded = await loadModelFromUrl(modelUrl, {
      onProgress: (received, total) => progressEvents.push([received, total]),
    });
    bufferInfo = {
      byteLength: loaded.buffer.byteLength,
      sizeBytes: loaded.sizeBytes,
      contentType: loaded.contentType,
      progressEvents: progressEvents.length,
      lastProgress: progressEvents[progressEvents.length - 1] ?? null,
    };
    await engine.load(loaded.buffer);
  } else {
    await engine.load(modelUrl);
  }
  const loadMs = performance.now() - startedAt;

  const model = await TimesFMModel.fromPretrained({ modelPath: modelUrl, engine });
  model.compile(createForecastConfig({ maxContext, maxHorizon }));
  const forecastStartedAt = performance.now();
  const result = await model.forecast(horizon, [Float32Array.from(input)]);
  const forecastMs = performance.now() - forecastStartedAt;

  const loadedBeforeDispose = engine.isLoaded();
  const point = Array.from(result.pointForecast[0]);
  const quantiles = result.quantileForecast[0].map((path) => Array.from(path));
  await model.dispose();

  return {
    loadedBeforeDispose,
    loadedAfterDispose: engine.isLoaded(),
    loadMs,
    forecastMs,
    point,
    quantiles,
    logs,
    bufferInfo,
    userAgent: navigator.userAgent,
  };
}

/**
 * Attempt to load invalid model bytes and report the structured error.
 */
async function loadInvalidModel(options = {}) {
  const logs = [];
  const engine = new TimesFMWebInferenceEngine(
    TIMESFM_25_CONFIG,
    options.providers ?? ['wasm'],
    undefined,
    makeLogger(logs),
  );
  if (options.wasmPath) engine.setWasmPath(options.wasmPath);
  try {
    await engine.load(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]).buffer);
    return { ok: true, logs };
  } catch (error) {
    return {
      ok: false,
      logs,
      name: error && error.name,
      code: error && error.code,
      message: String(error && error.message ? error.message : error),
      isTimesFMError: isTimesFMError(error),
    };
  }
}

/** Export the browser-safe core surface so the driver can verify exports. */
async function inspectExports() {
  return {
    hasModel: typeof TimesFMModel === 'function',
    hasForecaster: typeof createForecastConfig === 'function',
    isTimesFMError: typeof isTimesFMError === 'function',
    webgpuAvailable: typeof navigator.gpu !== 'undefined',
    sharedMemory: typeof SharedArrayBuffer !== 'undefined',
    crossOriginIsolated: globalThis.crossOriginIsolated === true,
  };
}

window.__timesfmE2E = { run, loadInvalidModel, inspectExports };
window.__e2eReady = true;
