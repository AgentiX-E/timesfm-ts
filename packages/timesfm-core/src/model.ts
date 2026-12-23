/**
 * TimesFM Model — the main public API.
 *
 * Usage:
 *
 * ```typescript
 * import { TimesFMModel } from '@agentix-e/timesfm-core';
 * import { createForecastConfig } from '@agentix-e/timesfm-core';
 *
 * // Always requires a valid ONNX model path
 * const model = await TimesFMModel.fromPretrained({
 *   modelPath: './models/timesfm-2.5.onnx',
 * });
 *
 * model.compile(createForecastConfig({
 *   maxContext: 512,
 *   maxHorizon: 256,
 * }));
 *
 * const { pointForecast, quantileForecast } = await model.forecast(
 *   24,
 *   [new Float32Array([1, 2, 3, ...])],
 * );
 *
 * await model.dispose();
 * ```
 */

import {
  TIMESFM_25_CONFIG,
  type IInferenceEngine,
  type ForecastConfig,
  type ModelConfig,
  type ModelLoadOptions,
  type ForecastOutput,
  type ForecastCallOptions,
  type ITimesFMModel,
  type CovariateForecastParams,
  type CovariateForecastOutput,
  type BatchForecastRequest,
} from './types.js';
import { ModelNotFoundError, ModelNotCompiledError, RuntimeUnavailableError } from './errors.js';
import { createForecastConfig, validateAndNormalizeConfig } from './config.js';
import { assertForecastable } from './validation.js';
import { preprocess } from './preprocessor.js';
import { decode } from './inference/decode-loop.js';
import { postProcess } from './postprocessor.js';
import { resolveModelConfig } from './model-descriptor.js';
import { computeZScoreStats } from './utils/stats.js';
import { allNonNegative } from './utils/tensor-utils.js';
import { cleanSeries } from './utils/nan-handler.js';
import { forecastWithCovariates as forecastWithCovariatesImpl } from './xreg/xreg-engine.js';

// Cached dynamic import for the optional @agentix-e/timesfm-node peer dependency.
//
// Uses a Promise-based singleton pattern so that concurrent first-time calls
// share one import() and failures are retried on subsequent calls.
const defaultImport = (spec: string): Promise<unknown> => import(spec);
let _nodeImportFn: (spec: string) => Promise<unknown> = defaultImport;

/**
 * Override the import function used to load @agentix-e/timesfm-node.
 *
 * **Test-only seam** — NOT part of the public API. Exported only so tests
 * can exercise the dynamic-import failure path without vitest mocking.
 *
 * Reset with `null` to restore default behaviour.
 *
 * @internal
 */
export function __test_setNodeImport(fn: ((spec: string) => Promise<unknown>) | null): void {
  _nodeImportFn = fn ?? defaultImport;
}

// ---------------------------------------------------------------------------
// TimesFMModel
// ---------------------------------------------------------------------------

export class TimesFMModel implements ITimesFMModel {
  private _engine: IInferenceEngine;
  private _config: ModelConfig;
  private _forecastConfig: ForecastConfig | null = null;
  private _globalBatchSize: number = 0;
  private _compiled: boolean = false;

  private constructor(engine: IInferenceEngine, config: ModelConfig) {
    this._engine = engine;
    this._config = config;
  }

  // -----------------------------------------------------------------------
  // Factory
  // -----------------------------------------------------------------------

  /**
   * Create a TimesFM model from a pretrained ONNX checkpoint.
   *
   * The model architecture is resolved from the `model-descriptor.json`
   * co-located with the ONNX file.  When no descriptor is found, the
   * engine falls back to the canonical TimesFM 2.5 200M config.
   *
   * @param options.modelPath  Path to the TimesFM ONNX model file. Required.
   * @param options.executionProvider  'cpu' (default), 'cuda', or 'dml'.
   *
   * @throws {Error} if modelPath is not provided or the file doesn't exist.
   */
  static async fromPretrained(options: ModelLoadOptions): Promise<TimesFMModel> {
    if (!options.modelPath) {
      throw new ModelNotFoundError(
        'modelPath is required. Provide the path to a TimesFM ONNX model file.\n' +
          'To obtain a model:\n' +
          '  1. Run: python scripts/export-onnx.py (if you have the TimesFM PyTorch model)\n' +
          '  2. Or download a pre-converted ONNX model\n' +
          'See docs/GETTING-STARTED.md for details.',
      );
    }

    // Resolve architecture from model-descriptor.json (single source of truth).
    // Falls back to TIMESFM_25_CONFIG when no descriptor is present, maintaining
    // backward compatibility with bare .onnx files.
    const { config: mc, descriptor } = await resolveModelConfig(
      options.modelPath,
      TIMESFM_25_CONFIG,
    );

    if (descriptor) {
      // Log model identity for traceability
      // eslint-disable-next-line no-console
      console.log(
        `[TimesFM] Loaded descriptor: v${descriptor.model.version}-${descriptor.model.variant}` +
          ` (schema ${descriptor.schema}, hf_rev ${descriptor.model.hf_revision}), ` +
          `${descriptor.onnx.size_bytes > 0 ? (descriptor.onnx.size_bytes / 1024 ** 2).toFixed(0) + ' MB' : ''}`,
      );
    }

    // Engine resolution — supports both explicit injection and lazy default:
    //
    //   1. Explicit: options.engine is provided (e.g. TimesFMWebInferenceEngine).
    //      Uses the injected engine directly — zero ONNX dependencies needed.
    //   2. Default: no engine provided.  Dynamically imports @agentix-e/timesfm-node
    //      which bundles onnxruntime-node.  This keeps timesfm-core pure: browser
    //      consumers who always inject their own engine never install onnxruntime-node.
    //
    //   If the dynamic import fails (timesfm-node not installed), we throw a clear
    //   actionable error rather than a cryptic "Cannot find module".
    //
    //   The dynamic import is typed as `any` to avoid introducing a compile-time
    //   dependency edge from timesfm-core → timesfm-node (they're independent
    //   packages; the factory shape is validated at runtime).
    let engine: IInferenceEngine | undefined = options.engine;
    if (!engine) {
      let nodeMod: {
        createDefaultEngine: (
          config: ModelConfig,
          opts: Pick<ModelLoadOptions, 'executionProvider' | 'intraOpNumThreads'>,
        ) => IInferenceEngine;
      };
      try {
        // Dynamic import WITHOUT a type reference to avoid compile-time
        // dependency on @agentix-e/timesfm-node. The module shape is
        // validated at runtime via duck-typing.
        // Non-literal specifier prevents TypeScript from statically resolving
        // the optional workspace package (which would create a circular
        // declaration resolution during incremental `tsc -b` rebuilds).
        const nodeEngineModule = '@agentix-e/timesfm-node';
        nodeMod = (await _nodeImportFn(nodeEngineModule)) as typeof nodeMod;
      } catch (_e) {
        throw new RuntimeUnavailableError(
          'No inference engine provided. Install @agentix-e/timesfm-node for the ' +
            'Node.js default engine, or pass options.engine with a custom IInferenceEngine ' +
            'implementation (e.g. TimesFMWebInferenceEngine for browser/WASM).',
        );
      }
      // Engine construction errors propagate unchanged instead of being
      // misreported as a missing package.
      engine = nodeMod.createDefaultEngine(mc, {
        executionProvider: options.executionProvider,
        intraOpNumThreads: options.intraOpNumThreads ?? (options.deterministic ? 1 : undefined),
      });
    }

    // Narrow to non-undefined for the rest of the method
    const resolvedEngine = engine!;

    // Only load if the engine is not already loaded (external engine injection)
    if (!resolvedEngine.isLoaded()) {
      await resolvedEngine.load(options.modelPath, { skipWarmup: options.skipWarmup });
    }

    return new TimesFMModel(resolvedEngine, mc);
  }

  // -----------------------------------------------------------------------
  // Compile
  // -----------------------------------------------------------------------

  /**
   * Compile the model with the given forecast configuration.
   *
   * This must be called before `forecast()`.  It validates and normalises
   * the config and sets up batch-size calculations.
   *
   * @returns `this` for method chaining.
   * @throws {RangeError} if context + horizon exceeds the model limit.
   */
  compile(fc: ForecastConfig): this {
    const normalized = validateAndNormalizeConfig(fc, this._config);
    this._forecastConfig = normalized;
    this._globalBatchSize = normalized.perCoreBatchSize;
    this._compiled = true;
    return this;
  }

  /**
   * Build a forecast configuration validated against this model's descriptor.
   *
   * Use this instead of the free function `createForecastConfig()` when the
   * model was exported with a non-default layout (for example a dynamic
   * sequence model with 512 patches instead of the canonical 16-patch fixed
   * graph): capacity and horizon bounds are checked against the descriptor
   * actually loaded with this model.
   *
   * @param overrides  Optional partial forecast configuration.
   * @returns Normalized configuration ready for {@link compile}.
   */
  createForecastConfig(overrides: Partial<ForecastConfig> = {}): ForecastConfig {
    return createForecastConfig(overrides, this._config);
  }

  get isCompiled(): boolean {
    return this._compiled;
  }

  get forecastConfig(): ForecastConfig | null {
    return this._forecastConfig;
  }

  // -----------------------------------------------------------------------
  // Forecast
  // -----------------------------------------------------------------------

  /**
   * Forecast a batch of univariate time series.
   *
   * @param horizon  Number of future time points to forecast.
   * @param inputs   List of 1-D time series.  Each can have different length.
   *                 May contain NaN values (leading NaNs are stripped,
   *                 internal NaNs are linearly interpolated).
   * @param options  Optional AbortSignal and progress callback.
   *
   * @returns Point forecasts + quantile forecasts.
   *
   * @throws {Error} if the model has not been compiled.
   * @throws {DOMException} AbortError if the operation was cancelled.
   */
  async forecast(
    horizon: number,
    inputs: Float32Array[],
    options?: ForecastCallOptions,
  ): Promise<ForecastOutput> {
    if (!this._compiled || !this._forecastConfig) {
      throw new ModelNotCompiledError('Model not compiled. Call compile() before forecast().');
    }

    // Per-call config overrides (used internally by XReg covariate workflows
    // for returnBackcast without mutating global state).  The stored config
    // on the model instance is never modified.
    const fc: ForecastConfig = options?.configOverrides
      ? { ...this._forecastConfig, ...options.configOverrides }
      : this._forecastConfig;
    const signal = options?.signal;
    const onProgress = options?.onProgress;

    // Check for early abort
    signal?.throwIfAborted();

    assertForecastable({ horizon, inputs }, { maxHorizon: fc.maxHorizon });

    // Clean raw series before any statistics are computed.  The Python
    // reference cleans (linear interpolation of NaN, leading-NaN strip)
    // inside forecast() before compiled_decode() normalizes inputs; doing
    // normalization first would turn NaN gaps into zeros at the normalized
    // mean and silently bypass interpolation.
    const cleanedInputs = inputs.map((series) => cleanSeries(series));
    const numInputs = cleanedInputs.length;

    // Input z-score normalization
    let normalizedInputs: Float32Array[];
    const inputStats: { mu: number; sigma: number }[] = [];
    /** Per-series flag: true if the cleaned raw input is all ≥ 0. */
    const isPositiveFlags: boolean[] = [];

    if (fc.normalizeInputs) {
      normalizedInputs = cleanedInputs.map((arr) => {
        const { mean: mu, std: sigma } = computeZScoreStats(arr);
        const safeSigma = sigma < 1e-6 ? 1 : sigma;

        inputStats.push({ mu, sigma: safeSigma });
        isPositiveFlags.push(allNonNegative(arr));

        const result = new Float32Array(arr.length);
        for (let i = 0; i < arr.length; i++) {
          result[i] = (arr[i]! - mu) / safeSigma;
        }
        return result;
      });
    } else {
      normalizedInputs = cleanedInputs;
      for (const arr of cleanedInputs) {
        inputStats.push({ mu: 0, sigma: 1 });
        isPositiveFlags.push(allNonNegative(arr));
      }
    }

    const allPointForecasts: Float32Array[] = [];
    const allQuantileForecasts: Float32Array[][] = [];
    const allBackcasts: Float32Array[] = [];

    const batchSize = this._globalBatchSize;
    const numBatches = Math.ceil(numInputs / batchSize);

    for (let bi = 0; bi < numBatches; bi++) {
      // Abort check at batch boundary
      signal?.throwIfAborted();

      const batchStart = bi * batchSize;
      const batchInputs = normalizedInputs.slice(batchStart, batchStart + batchSize);

      onProgress?.({
        phase: 'preprocess',
        step: bi + 1,
        total: numBatches,
        batchIndex: bi,
        totalBatches: numBatches,
      });

      const preprocessed = preprocess(batchInputs, fc, this._config);

      onProgress?.({
        phase: 'prefill',
        step: bi + 1,
        total: numBatches,
        batchIndex: bi,
        totalBatches: numBatches,
      });

      // ── Decode (main path, and optionally flip path in parallel) ──────

      let decodeResult: Awaited<ReturnType<typeof decode>>;
      let flipResult: Awaited<ReturnType<typeof decode>> | null = null;

      if (fc.forceFlipInvariance) {
        // Pre-build the negated flip inputs while the main decode runs.
        // Then launch both decode() calls concurrently via Promise.all
        // so the flip path doesn't add serial latency.  ONNX Runtime
        // sessions are safe for concurrent calls in the Node.js event loop.
        const negInputs = batchInputs.map((arr) => {
          const neg = new Float32Array(arr.length);
          for (let i = 0; i < arr.length; i++) neg[i] = -arr[i]!;
          return neg;
        });
        const flipPre = preprocess(negInputs, fc, this._config);

        signal?.throwIfAborted();

        onProgress?.({
          phase: 'flip',
          step: bi + 1,
          total: numBatches,
          batchIndex: bi,
          totalBatches: numBatches,
        });

        // Parallel: main + flip decode run concurrently
        [decodeResult, flipResult] = await Promise.all([
          decode(
            this._engine,
            preprocessed.patchedInputs,
            preprocessed.patchedMasks,
            preprocessed.contextMu,
            preprocessed.contextSigma,
            preprocessed.lastStats,
            fc.maxHorizon,
            fc,
            this._config,
            signal,
          ),
          decode(
            this._engine,
            flipPre.patchedInputs,
            flipPre.patchedMasks,
            flipPre.contextMu,
            flipPre.contextSigma,
            flipPre.lastStats,
            fc.maxHorizon,
            fc,
            this._config,
            signal,
          ),
        ]);
      } else {
        decodeResult = await decode(
          this._engine,
          preprocessed.patchedInputs,
          preprocessed.patchedMasks,
          preprocessed.contextMu,
          preprocessed.contextSigma,
          preprocessed.lastStats,
          fc.maxHorizon,
          fc,
          this._config,
          signal,
        );
      }

      onProgress?.({
        phase: 'postprocess',
        step: bi + 1,
        total: numBatches,
        batchIndex: bi,
        totalBatches: numBatches,
      });

      const batchInputStats = fc.normalizeInputs
        ? inputStats.slice(batchStart, batchStart + batchSize)
        : null;
      const batchIsPositive = isPositiveFlags.slice(batchStart, batchStart + batchSize);

      const output = postProcess(
        decodeResult,
        horizon,
        fc,
        this._config,
        batchInputStats,
        flipResult,
        batchIsPositive,
      );

      allPointForecasts.push(...output.pointForecast);
      allQuantileForecasts.push(...output.quantileForecast);
      if (output.backcast) {
        allBackcasts.push(...output.backcast);
      }
    }

    return {
      pointForecast: allPointForecasts,
      quantileForecast: allQuantileForecasts,
      backcast: allBackcasts.length > 0 ? allBackcasts : undefined,
    };
  }

  /**
   * Forecast a sequence of independent requests in deterministic input order.
   *
   * All requests are validated up front (before any inference runs) so an
   * invalid item never causes partial work.  The returned array is index-
   * aligned with `requests`; an empty input array returns `[]`.  Errors thrown
   * while executing a request propagate unchanged (for example an
   * `AbortError` when the shared `AbortSignal` fires).
   */
  async forecastBatch(
    requests: readonly BatchForecastRequest[],
    sharedOptions?: ForecastCallOptions,
  ): Promise<ForecastOutput[]> {
    if (!this._compiled || !this._forecastConfig) {
      throw new ModelNotCompiledError('Model not compiled. Call compile() before forecast().');
    }
    if (!Array.isArray(requests)) {
      throw new TypeError('forecastBatch: requests must be an array.');
    }
    if (requests.length === 0) return [];

    // Validate every request before executing any of them.
    for (const request of requests) {
      const options = { ...sharedOptions, ...request.options };
      const fc: ForecastConfig = options.configOverrides
        ? { ...this._forecastConfig, ...options.configOverrides }
        : this._forecastConfig;
      assertForecastable(
        { horizon: request.horizon, inputs: request.inputs },
        { maxHorizon: fc.maxHorizon },
      );
    }

    const results: ForecastOutput[] = [];
    for (const request of requests) {
      const options = { ...sharedOptions, ...request.options };
      if (sharedOptions?.configOverrides || request.options?.configOverrides) {
        options.configOverrides = {
          ...sharedOptions?.configOverrides,
          ...request.options?.configOverrides,
        };
      }
      results.push(await this.forecast(request.horizon, request.inputs, options));
    }
    return results;
  }

  /**
   * Forecast with exogenous covariates via the built-in XReg engine
   * ({@link forecastWithCovariates}).
   */
  async forecastWithCovariates(params: CovariateForecastParams): Promise<CovariateForecastOutput> {
    return forecastWithCovariatesImpl(this, params);
  }

  async dispose(): Promise<void> {
    await this._engine.dispose();
    this._compiled = false;
    this._forecastConfig = null;
  }

  get engine(): IInferenceEngine {
    return this._engine;
  }
  get modelConfig(): ModelConfig {
    return this._config;
  }
  get globalBatchSize(): number {
    return this._globalBatchSize;
  }
}
