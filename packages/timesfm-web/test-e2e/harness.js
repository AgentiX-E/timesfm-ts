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
  runParallelOrchestration,
  buildLearnedRouterSamples,
  fitLearnedRouter,
  LearnedRouterAdvisor,
  LearnedRouterModel,
  orchestrateForecasts,
  routerFeatureCount,
} from '@agentix-e/timesfm-core/browser';
import {
  TimesFMWebInferenceEngine,
  loadModelFromUrl,
  createChronos2Forecaster,
  createChronos3Forecaster,
} from '@agentix-e/timesfm-web';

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
 * Run a Chronos-3 forecast inside the browser through onnxruntime-web WASM.
 *
 * @param {object} options
 * @param {string} options.modelUrl
 * @param {string} [options.wasmPath]
 * @param {number[]} options.input
 * @param {number} [options.horizon]
 * @param {boolean} [options.trendDifferencing]
 */
async function runChronos3(options) {
  const {
    modelUrl,
    wasmPath,
    input,
    horizon = 8,
    trendDifferencing = false,
    symmetricAveraging = true,
    contextUpsampling = true,
    clipNonnegative = true,
    snapIntegers = false,
  } = options;
  const forecaster = await createChronos3Forecaster(
    modelUrl,
    {
      trendDifferencing,
      symmetricAveraging,
      contextUpsampling,
      clipNonnegative,
      snapIntegers,
    },
    { wasmPath, executionProviders: ['wasm'] },
  );
  const startedAt = performance.now();
  const result = await forecaster.forecast({
    targets: [Float32Array.from(input)],
    horizon,
  });
  const forecastMs = performance.now() - startedAt;
  const point = Array.from(result.pointForecast[0]);
  const quantiles = result.quantileForecast[0].map((path) => Array.from(path));
  const nativeMedian = Array.from(result.nativeQuantiles[0][51]);
  await forecaster.dispose();
  return {
    point,
    quantiles,
    nativeMedian,
    forecastMs,
    nativeLevels: result.nativeQuantileLevels.length,
  };
}

/**
 * Run a Chronos-2 forecast inside the browser through onnxruntime-web WASM.
 */
async function runChronos2(options) {
  const { modelUrl, wasmPath, input, horizon = 4 } = options;
  const forecaster = await createChronos2Forecaster(
    modelUrl,
    { maxHorizon: 64 },
    { wasmPath, executionProviders: ['wasm'] },
  );
  const result = await forecaster.forecast({
    targets: [Float32Array.from(input)],
    horizon,
  });
  const point = Array.from(result.pointForecast[0]);
  const quantiles = result.quantileForecast[0].map((path) => Array.from(path));
  const nativeMedian = Array.from(result.nativeQuantiles[0][10]);
  await forecaster.dispose();
  return { point, quantiles, nativeMedian, nativeLevels: result.nativeQuantileLevels.length };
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

/** Build a deterministic point+quantile forecast object for synthetic models. */
function syntheticForecast(horizon, value) {
  return {
    point: Array.from({ length: horizon }, () => value),
    quantiles: Array.from({ length: 9 }, () => Array.from({ length: horizon }, () => value)),
  };
}

/**
 * Train a learned router from synthetic backtest samples, round-trip it
 * through JSON and run the orchestration pipeline with rolling-origin
 * backtest evidence entirely inside the browser bundle.
 */
async function runOrchestration() {
  const history = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24];
  const training = [
    {
      id: 't1',
      group: 'g1',
      frequency: 'D',
      horizon: 4,
      history: history.slice(0, 12),
      future: [26, 28, 30, 32],
    },
    {
      id: 't2',
      group: 'g1',
      frequency: 'D',
      horizon: 4,
      history: history.map((value) => value * 2).slice(0, 12),
      future: [52, 56, 60, 64],
    },
  ];
  const models = [
    {
      name: 'naive',
      forecast: async (series) =>
        syntheticForecast(series.horizon, series.history[series.history.length - 1]),
    },
    {
      name: 'trend',
      forecast: async (series) => {
        const values = series.history;
        const last = values[values.length - 1];
        const slope = (last - values[0]) / (values.length - 1);
        return syntheticForecast(series.horizon, last + slope);
      },
    },
  ];
  const run = await runParallelOrchestration({ models, series: training, concurrency: 2 });
  const dataset = buildLearnedRouterSamples(run, training, 'wql');
  const fitted = fitLearnedRouter(dataset.samples, { alpha: 10, models: dataset.modelNames });
  const restored = LearnedRouterModel.fromJSON(JSON.parse(JSON.stringify(fitted.toJSON())));
  const advisor = new LearnedRouterAdvisor(restored, { metric: 'wql' });
  const outcome = await orchestrateForecasts({
    models,
    series: training,
    advisor,
    backtest: { folds: 2, horizon: 2 },
  });
  const seriesDecisions = outcome.plan.decisions.filter(
    (decision) => decision.seriesId !== undefined,
  );
  return {
    modelNames: outcome.run.modelNames,
    source: outcome.plan.source,
    decisions: outcome.plan.decisions.length,
    seriesDecisions: seriesDecisions.length,
    selectedModels: seriesDecisions.map((decision) => decision.model ?? null),
    recommendedWindows: outcome.recommendedMetrics ? outcome.recommendedMetrics.windows : 0,
    featureCount: fitted.featureCount,
    expectedFeatureCount: routerFeatureCount(2),
    alpha: restored.alpha,
    roundTripEqual: JSON.stringify(restored.toJSON()) === JSON.stringify(fitted.toJSON()),
  };
}

/** Export the browser-safe core surface so the driver can verify exports. */
async function inspectExports() {
  return {
    hasModel: typeof TimesFMModel === 'function',
    hasForecaster: typeof createForecastConfig === 'function',
    hasChronos2: typeof createChronos2Forecaster === 'function',
    hasChronos3: typeof createChronos3Forecaster === 'function',
    hasOrchestration: typeof orchestrateForecasts === 'function',
    hasLearnedRouter: typeof fitLearnedRouter === 'function',
    isTimesFMError: typeof isTimesFMError === 'function',
    webgpuAvailable: typeof navigator.gpu !== 'undefined',
    sharedMemory: typeof SharedArrayBuffer !== 'undefined',
    crossOriginIsolated: globalThis.crossOriginIsolated === true,
  };
}

window.__timesfmE2E = {
  run,
  runChronos2,
  runChronos3,
  runOrchestration,
  loadInvalidModel,
  inspectExports,
};
window.__e2eReady = true;
