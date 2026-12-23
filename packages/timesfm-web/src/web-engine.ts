/**
 * TimesFM Web Inference Engine — browser-compatible ONNX inference via
 * onnxruntime-web (WASM / WebGPU / WebGL).
 *
 * Implements the `IInferenceEngine` interface from @agentix-e/timesfm-core
 * so it can be injected into `TimesFMModel.fromPretrained()`.
 *
 * ## Execution Providers
 *
 * | Provider  | Speed   | Availability        |
 * |-----------|---------|---------------------|
 * | `webgpu`  | Fastest | Chrome 113+, Edge   |
 * | `wasm`    | Good    | All modern browsers |
 * | `webgl`   | Legacy  | Older browsers      |
 *
 * The engine tries providers in order: webgpu → wasm → webgl,
 * falling back to the next available one on failure.
 *
 * ## Model Loading
 *
 * `load()` accepts:
 * - A URL string (fetched via `fetch()`)
 * - An `ArrayBuffer` (pre-loaded model data)
 *
 * ## Usage
 *
 * ```typescript
 * import { TimesFMModel, createForecastConfig } from '@agentix-e/timesfm-core/browser';
 * import { TimesFMWebInferenceEngine } from '@agentix-e/timesfm-web';
 *
 * const engine = new TimesFMWebInferenceEngine(config);
 * await engine.load('/models/timesfm-2.5.onnx');
 *
 * const model = await TimesFMModel.fromPretrained({
 *   modelPath: '/models/timesfm-2.5.onnx',
 *   engine,
 * });
 * model.compile(createForecastConfig({ maxContext: 512, maxHorizon: 128 }));
 * const result = await model.forecast(24, [inputData]);
 * ```
 *
 * @module web-engine
 */

import {
  InferenceError,
  type ModelConfig,
  type IInferenceEngine,
  type RawModelOutput,
} from '@agentix-e/timesfm-core/browser';

// ---------------------------------------------------------------------------
// Logger interface
// ---------------------------------------------------------------------------

/**
 * Structured logger for Web engine diagnostics.
 *
 * Inject a custom implementation to capture provider selection events
 * for observability pipelines (OpenTelemetry, Datadog, etc.).
 */
export interface WebEngineLogger {
  /** Provider load attempt started. */
  info(msg: string, ctx?: Record<string, unknown>): void;
  /** Provider load attempt failed — will try next. */
  warn(msg: string, ctx?: Record<string, unknown>): void;
  /** All providers failed. */
  error(msg: string, ctx?: Record<string, unknown>): void;
}

const defaultLogger: WebEngineLogger = {
  info(msg) {
    // Default logger writes diagnostic messages to console.log
    // (ESLint allows console.error/warn; we use log for informational output).
    // eslint-disable-next-line no-console
    console.log(msg);
  },
  warn(msg) {
    console.warn(msg);
  },
  error(msg) {
    console.error(msg);
  },
};

/**
 * Resolve the onnxruntime-web distribution directory from node_modules.
 *
 * Returns a path with a trailing slash, or `null` when the package cannot be
 * resolved (the browser case, where the CDN fallback is used instead).
 *
 * @internal
 */
export async function detectNodeWasmPath(
  resolveEntry: () => Promise<string> | string = defaultOrtEntryResolver,
): Promise<string | null> {
  try {
    const pkgDir = await resolveEntry();
    const pathModule = 'node:path';
    const { dirname } = (await import(/* @vite-ignore */ pathModule)) as {
      dirname: (input: string) => string;
    };
    let distDir = dirname(pkgDir);
    if (!distDir.endsWith('/')) distDir += '/';
    return distDir;
  } catch {
    return null;
  }
}

/**
 * Version of the loaded onnxruntime-web runtime (`ort.env.version`), used to
 * pin the jsdelivr CDN fallback to a matching WASM binary.
 */
function resolveOrtVersion(ort: unknown): string | null {
  const env = (ort as { env?: { version?: unknown } } | null)?.env;
  return typeof env?.version === 'string' && env.version.length > 0 ? env.version : null;
}

/**
 * Settings that {@link configureOrtWebWasm} touches on an ONNX Runtime module.
 *
 * Structural so it accepts both `onnxruntime-web` and test doubles without
 * importing the runtime statically.
 */
export interface WebOrtSettings {
  env: {
    version?: unknown;
    wasm: {
      wasmPaths?: unknown;
      numThreads?: number;
      simd?: boolean | string;
    };
  };
}

/**
 * Configure the onnxruntime-web WASM backend for browser or Node.js execution.
 *
 * WASM path priority:
 *   1. explicit `wasmPath` (for example a self-hosted `/vendor/ort/` directory)
 *   2. an already configured `env.wasm.wasmPaths` value
 *   3. auto-detected `onnxruntime-web` dist directory (Node.js tests)
 *   4. jsdelivr CDN pinned to the runtime version (browser default)
 *
 * Multi-threading is disabled because SharedArrayBuffer is not available in
 * all browser contexts; SIMD stays enabled.
 */
export async function configureOrtWebWasm(
  ort: WebOrtSettings,
  config: { wasmPath?: string | null; cdnVersion?: string | null } = {},
  detect: () => Promise<string | null> = detectNodeWasmPath,
): Promise<void> {
  if (config.wasmPath) {
    // onnxruntime-web concatenates file names directly, so keep a trailing slash.
    ort.env.wasm.wasmPaths = config.wasmPath.endsWith('/')
      ? config.wasmPath
      : config.wasmPath + '/';
  } else if (!ort.env.wasm.wasmPaths) {
    const detected = await detect();
    const cdnVersion = config.cdnVersion ?? resolveOrtVersion(ort) ?? '1.27.0';
    ort.env.wasm.wasmPaths =
      detected ?? `https://cdn.jsdelivr.net/npm/onnxruntime-web@${cdnVersion}/dist/`;
  }
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
}

async function defaultOrtEntryResolver(): Promise<string> {
  const moduleName = 'node:module';
  const { createRequire } = (await import(/* @vite-ignore */ moduleName)) as {
    createRequire: (url: string) => { resolve: (id: string) => string };
  };
  const req = createRequire(import.meta.url);
  return req.resolve('onnxruntime-web');
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/**
 * Browser-compatible inference engine backed by onnxruntime-web.
 *
 * Supports WASM, WebGPU, and WebGL backends with automatic fallback.
 * Accepts model URLs (fetched) or pre-loaded ArrayBuffers.
 */
export class TimesFMWebInferenceEngine implements IInferenceEngine {
  private _config: ModelConfig;
  // eslint-disable-next-line @typescript-eslint/consistent-type-imports
  private _ortModule: typeof import('onnxruntime-web') | null = null;
  // eslint-disable-next-line @typescript-eslint/consistent-type-imports
  private _session: import('onnxruntime-web').InferenceSession | null = null;
  private _loaded = false;

  /** Preferred execution providers in fallback order. */
  private readonly _providers: Array<'webgpu' | 'wasm' | 'webgl'>;

  /** Custom WASM path for onnxruntime-web (used in Node.js testing). */
  private _wasmPath: string | null = null;

  /** Custom CDN version for the browser WASM fallback (null = match runtime). */
  private _cdnVersion: string | null;

  /** Optional structured logger for diagnostics. When omitted, falls back to `console`. */
  private _logger: WebEngineLogger;

  /**
   * Serialises `session.run()` calls. onnxruntime-web's WASM backend allows
   * only one in-flight run per session and throws `Session already started`
   * when `TimesFMModel` issues the main and flip-invariance decodes via
   * `Promise.all` (a pattern that is safe with onnxruntime-node but not with
   * ort-web WASM).
   */
  private _runChain: Promise<unknown> = Promise.resolve();

  /**
   * @param config          Model architecture configuration.
   * @param executionProviders  Execution providers to try, in order.
   *                            Default: `['webgpu', 'wasm']`
   * @param cdnVersion      onnxruntime-web CDN version for browser WASM fallback.
   *                        Default: the version reported by the loaded
   *                        `onnxruntime-web` runtime (`env.version`), so the
   *                        fetched WASM binary always matches the JS API.
   * @param logger          Optional structured logger for diagnostics.
   *                        When omitted, provider selection messages are silenced
   *                        (only the final loaded provider is logged).
   */
  constructor(
    config: ModelConfig,
    executionProviders: Array<'webgpu' | 'wasm' | 'webgl'> = ['webgpu', 'wasm'],
    cdnVersion?: string,
    logger?: WebEngineLogger,
  ) {
    this._config = config;
    this._providers = executionProviders;
    this._cdnVersion = cdnVersion ?? null;
    this._logger = logger ?? defaultLogger;
  }

  /**
   * Set a custom WASM binary path for onnxruntime-web.
   *
   * Required when running in Node.js (not a browser) since the default
   * CDN URL won't work. Point this to the `dist/` directory of the
   * onnxruntime-web package.
   *
   * @example
   * ```typescript
   * // In Node.js testing:
   * import { createRequire } from 'node:module';
   * const require = createRequire(import.meta.url);
   * const wasmDir = require.resolve('onnxruntime-web').replace('/lib/index.js', '/dist/');
   * engine.setWasmPath(wasmDir);
   * ```
   */
  setWasmPath(wasmPath: string): void {
    this._wasmPath = wasmPath;
  }

  // -----------------------------------------------------------------------
  // IInferenceEngine — load
  // -----------------------------------------------------------------------

  /**
   * Load the ONNX model.
   *
   * @param modelPath  URL to the ONNX model file, **or** an ArrayBuffer.
   */
  async load(modelPath: string | ArrayBuffer, options?: { skipWarmup?: boolean }): Promise<void> {
    const ort = await import('onnxruntime-web');
    this._ortModule = ort;

    await configureOrtWebWasm(ort, {
      wasmPath: this._wasmPath,
      cdnVersion: this._cdnVersion,
    });

    // Try each provider in order until one succeeds
    let lastError: Error | null = null;

    for (const provider of this._providers) {
      try {
        // eslint-disable-next-line @typescript-eslint/consistent-type-imports
        const sessionOptions: import('onnxruntime-web').InferenceSession.SessionOptions = {
          executionProviders: [provider],
          graphOptimizationLevel: 'all',
          enableCpuMemArena: true,
          enableMemPattern: true,
        };

        // Accept both URL string and ArrayBuffer / Uint8Array
        this._session = await ort.InferenceSession.create(modelPath as string, sessionOptions);

        this._logger.info(`[TimesFM Web] Loaded model with ${provider} provider`, { provider });
        this._loaded = true;

        // Run warmup inference unless explicitly skipped.
        // The WASM backend JIT-compiles graph ops lazily; a warmup run
        // ensures consistent latency for the first real forecast call.
        if (!options?.skipWarmup) {
          try {
            await this._warmup();
          } catch (warmupErr) {
            this._logger.warn('[TimesFM Web] Warmup inference failed (non-fatal)', {
              error: (warmupErr as Error).message,
            });
          }
        }
        return;
      } catch (err) {
        this._logger.warn(`[TimesFM Web] ${provider} provider failed — trying next`, {
          provider,
          error: (err as Error).message,
        });
        lastError = err as Error;
        // Continue to next provider
      }
    }

    const errorMsg = `[TimesFM Web] All execution providers failed. Last error: ${lastError?.message}`;
    this._logger.error(errorMsg, {
      providers: this._providers,
      lastError: lastError?.message,
    });
    throw new InferenceError(errorMsg);
  }

  /** Queue a session run behind any in-flight run and return its result. */
  private _serializeRun<T>(task: () => Promise<T>): Promise<T> {
    const next = this._runChain.then(task, task);
    this._runChain = next.then(
      () => undefined,
      () => undefined,
    );
    return next;
  }

  // -----------------------------------------------------------------------
  // IInferenceEngine — forward
  // -----------------------------------------------------------------------

  /**
   * Run inference for a batch of patched time series.
   *
   * Aligned with {@link TimesFMNodeEngine.forward}: each batch
   * element is processed sequentially via the ONNX session and results
   * are returned as per-element arrays in the {@link RawModelOutput}.
   *
   * Builds the tokenizer input identically to the Node.js engine:
   * each 64-dim patch is [patch_values(32), patch_mask(32)] where
   * mask=0 means "visible" and mask=1 means "padding/ignored".
   */
  async forward(inputs: Float32Array[], masks: Uint8Array[]): Promise<RawModelOutput> {
    if (!this._session || !this._ortModule) {
      throw new InferenceError('[TimesFM Web] Engine not loaded. Call load() first.');
    }

    const ort = this._ortModule;
    const session = this._session;
    const batchSize = inputs.length;
    const inputPatchLen = this._config.inputPatchLen;
    const tokenizerLen = this._config.tokenizerInputDims; // 64 = 32 values + 32 mask

    // Build output name mapping: preferred canonical name → actual name.
    // This matches the ONNX engine's dynamic output name resolution,
    // supporting models exported with non-standard naming conventions.
    const resolveOutputName = (preferred: string): string => {
      if (session.outputNames.includes(preferred)) return preferred;
      const canonicalOrder = ['input_emb', 'output_emb', 'output_ts', 'output_qs'];
      const idx = canonicalOrder.indexOf(preferred);
      if (idx >= 0 && idx < session.outputNames.length) return session.outputNames[idx]!;
      return preferred;
    };

    const inputName = session.inputNames[0] || 'inputs';

    // Run each batch element sequentially through the ONNX session.
    // onnxruntime-web's WASM backend is single-threaded, so Promise.all
    // wouldn't provide parallelism — sequential is both correct and optimal.
    const inputEmbs: Float32Array[] = [];
    const outputEmbs: Float32Array[] = [];
    const outputTSs: Float32Array[] = [];
    const outputQSs: Float32Array[] = [];

    for (let b = 0; b < batchSize; b++) {
      const input = inputs[b];
      const mask = masks[b];
      const numInputPatches = Math.floor(input!.length / inputPatchLen);
      const dynamic = this._config.dynamicSequence === true;
      if (dynamic && numInputPatches > this._config.exportedPatches) {
        throw new InferenceError(
          `[TimesFM Web] Input has ${numInputPatches} patches, exceeding the dynamic ONNX ` +
            `model sequence capacity (${this._config.exportedPatches} patches).`,
        );
      }
      if (dynamic && numInputPatches < 1) {
        throw new InferenceError('[TimesFM Web] Input must contain at least one patch.');
      }

      // Dynamic graphs receive the exact patch count; fixed-shape graphs are
      // padded to `exportedPatches`. Values and masks are interleaved per
      // patch (identical to the Node.js ONNX engine).
      const copyPatches = Math.min(numInputPatches, this._config.exportedPatches);
      const runtimePatches = dynamic ? copyPatches : this._config.exportedPatches;
      const flatInputs = new Float32Array(runtimePatches * tokenizerLen);

      for (let p = 0; p < runtimePatches; p++) {
        const basePatch = p * tokenizerLen;
        if (p < copyPatches) {
          for (let i = 0; i < inputPatchLen; i++) {
            flatInputs[basePatch + i] = input![p * inputPatchLen + i]!;
            flatInputs[basePatch + inputPatchLen + i] = mask![p * inputPatchLen + i]!;
          }
        } else {
          // Unused sequence positions: values=0, mask=0 (valid). Causal
          // attention guarantees these trailing patches cannot influence the
          // earlier real patches; mask=1 would be counted as leading padding
          // and mask the real patches out.
          for (let i = 0; i < inputPatchLen; i++) {
            flatInputs[basePatch + i] = 0;
            flatInputs[basePatch + inputPatchLen + i] = 0;
          }
        }
      }

      // eslint-disable-next-line @typescript-eslint/consistent-type-imports
      const feeds: Record<string, import('onnxruntime-web').Tensor> = {
        [inputName]: new ort.Tensor('float32', flatInputs, [1, runtimePatches, tokenizerLen]),
      };

      const results = await this._serializeRun(() => session.run(feeds));

      // eslint-disable-next-line @typescript-eslint/consistent-type-imports
      const extract = (t: import('onnxruntime-web').Tensor | undefined): Float32Array => {
        if (!t || !t.data) return new Float32Array(0);
        if (t.type !== 'float32') {
          throw new InferenceError(`[TimesFM Web] Expected float32 tensor, got ${t.type}`);
        }
        return new Float32Array(t.data as Float32Array);
      };

      inputEmbs.push(extract(results[resolveOutputName('input_emb')]));
      outputEmbs.push(extract(results[resolveOutputName('output_emb')]));
      outputTSs.push(extract(results[resolveOutputName('output_ts')]));
      outputQSs.push(extract(results[resolveOutputName('output_qs')]));
    }

    return {
      inputEmbeddings: inputEmbs,
      outputEmbeddings: outputEmbs,
      outputTimeSeries: outputTSs,
      outputQuantileSpread: outputQSs,
    };
  }

  // -----------------------------------------------------------------------
  // IInferenceEngine — dispose
  // -----------------------------------------------------------------------

  // -----------------------------------------------------------------------
  // Warmup
  // -----------------------------------------------------------------------

  /**
   * Run a single dummy inference to JIT-compile the ONNX graph.
   *
   * Without warmup, the first real `forward()` call pays the full graph
   * compilation cost, which can be several seconds for the 200M model.
   */
  private async _warmup(): Promise<void> {
    if (!this._session || !this._ortModule) return;

    // Dynamic-sequence graphs accept any patch count up to the capacity;
    // warm up with a single patch to keep startup latency minimal.
    const warmupPatches = this._config.dynamicSequence === true ? 1 : this._config.exportedPatches;
    const tokenizerInputDims = this._config.inputPatchLen * 2; // values + mask

    const dummyInput = new Float32Array(1 * warmupPatches * tokenizerInputDims);
    const inputTensor = new this._ortModule.Tensor('float32', dummyInput, [
      1,
      warmupPatches,
      tokenizerInputDims,
    ]);

    // Resolve input name by trying the known canonical names and the first
    // actual session input as fallback.
    const sessionInputNames = this._session.inputNames as string[];
    const inputName =
      sessionInputNames.find((n) => ['input_emb', 'inputs', 'input'].includes(n)) ??
      sessionInputNames[0];
    if (!inputName) return;

    // eslint-disable-next-line @typescript-eslint/consistent-type-imports
    const feeds: Record<string, import('onnxruntime-web').Tensor> = {};
    feeds[inputName] = inputTensor;

    const session = this._session;
    await this._serializeRun(() => session.run(feeds));
  }

  async dispose(): Promise<void> {
    if (this._session) {
      try {
        // onnxruntime-web's release() is available but may throw in some contexts
        if (typeof this._session.release === 'function') {
          this._session.release();
        }
      } catch {
        // GC will handle WASM cleanup eventually
      }
      this._session = null;
    }
    this._ortModule = null;
    this._loaded = false;
  }

  // -----------------------------------------------------------------------
  // IInferenceEngine — status
  // -----------------------------------------------------------------------

  isLoaded(): boolean {
    return this._loaded;
  }
}
