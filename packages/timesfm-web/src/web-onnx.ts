/**
 * ONNX Runtime Web session loading for the engine-agnostic Chronos
 * forecasters in `@agentix-e/timesfm-core/browser`.
 *
 * Mirrors the execution-provider fallback and WASM configuration of
 * {@link TimesFMWebInferenceEngine} while returning the minimal
 * {@link OnnxSessionLike} abstraction consumed by `Chronos2Forecaster` and
 * `Chronos3Forecaster`. Session runs are serialized because onnxruntime-web's
 * WASM backend allows only one in-flight `session.run()` per session.
 *
 * @module web-onnx
 */

import {
  InferenceError,
  wrapOrtSession,
  type OnnxModelSource,
  type OnnxSessionLike,
  type OnnxTensorLike,
  type OrtRuntimeLike,
  type OrtSessionLike,
} from '@agentix-e/timesfm-core/browser';
import { configureOrtWebWasm, type WebEngineLogger, type WebOrtSettings } from './web-engine.js';

/** Options for creating an ONNX Runtime Web session. */
export interface WebOnnxSessionOptions {
  /**
   * Custom directory serving the onnxruntime-web WASM binaries. Required in
   * browsers that cannot reach the jsdelivr CDN or in Node.js tests.
   */
  wasmPath?: string;
  /** Version used for the jsdelivr CDN fallback; defaults to `env.version`. */
  cdnVersion?: string;
  /** Execution providers to try in order. Default `['webgpu', 'wasm']`. */
  executionProviders?: Array<'webgpu' | 'wasm' | 'webgl'>;
  /** Optional structured logger for provider selection diagnostics. */
  logger?: WebEngineLogger;
  /**
   * Inject a pre-loaded ONNX Runtime module (tests or custom builds). When
   * omitted, `onnxruntime-web` is imported dynamically.
   */
  ort?: OrtRuntimeLike;
  /** Extra session options merged into every `InferenceSession.create` call. */
  sessionOptions?: Record<string, unknown>;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** Serialize runs on an existing session abstraction. */
function serialized(session: OnnxSessionLike): OnnxSessionLike {
  let chain: Promise<unknown> = Promise.resolve();
  return {
    get inputNames(): readonly string[] {
      return session.inputNames;
    },
    get outputNames(): readonly string[] {
      return session.outputNames;
    },
    run(feeds: Record<string, OnnxTensorLike>): Promise<Record<string, OnnxTensorLike>> {
      const task = () => session.run(feeds);
      const next = chain.then(task, task);
      chain = next.then(
        () => undefined,
        () => undefined,
      );
      return next;
    },
    async release(): Promise<void> {
      // wrapOrtSession always provides release(); forward it unconditionally.
      await session.release!();
    },
  };
}

/**
 * Load an ONNX model with onnxruntime-web and return a serialized session.
 *
 * Tries each configured execution provider in order and throws an
 * {@link InferenceError} when every provider fails.
 */
export async function loadWebOnnxSession(
  source: OnnxModelSource,
  options: WebOnnxSessionOptions = {},
): Promise<OnnxSessionLike> {
  if (!source || (typeof source === 'string' && source.length === 0)) {
    throw new InferenceError('ONNX model source must be a non-empty string, URL or byte buffer.');
  }
  const ort =
    options.ort ??
    ((await import('onnxruntime-web')) as unknown as OrtRuntimeLike & WebOrtSettings);
  await configureOrtWebWasm(ort as unknown as WebOrtSettings, {
    wasmPath: options.wasmPath,
    cdnVersion: options.cdnVersion,
  });
  const providers = options.executionProviders ?? ['webgpu', 'wasm'];
  let lastError: unknown;
  for (const provider of providers) {
    try {
      const session: OrtSessionLike = await ort.InferenceSession.create(source, {
        executionProviders: [provider],
        graphOptimizationLevel: 'all',
        enableCpuMemArena: true,
        enableMemPattern: true,
        ...options.sessionOptions,
      });
      options.logger?.info?.(`[Chronos Web] Loaded model with ${provider} provider`, { provider });
      return serialized(wrapOrtSession(ort, session));
    } catch (error) {
      options.logger?.warn?.(`[Chronos Web] ${provider} provider failed — trying next`, {
        provider,
        error: errorMessage(error),
      });
      lastError = error;
    }
  }
  const message = `[Chronos Web] All execution providers failed. Last error: ${errorMessage(lastError)}`;
  options.logger?.error?.(message, {
    providers,
    lastError: errorMessage(lastError),
  });
  throw new InferenceError(message);
}
