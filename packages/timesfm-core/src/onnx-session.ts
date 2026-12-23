/**
 * Engine-agnostic ONNX session abstraction shared by the Node.js and browser
 * Chronos backends, and by their test doubles.
 *
 * The portable `Chronos2Forecaster` and `Chronos3Forecaster` implementations
 * only depend on this minimal surface, so the same forecasting logic runs
 * unchanged on `onnxruntime-node` and `onnxruntime-web`.
 *
 * @module onnx-session
 */

import { InferenceError } from './errors.js';

/** Model sources accepted by ONNX Runtime session creation (path, URL or bytes). */
export type OnnxModelSource = string | ArrayBuffer | Uint8Array;

/** Tensor payload types accepted by the session abstraction. */
export type OnnxTensorData = Float32Array | BigInt64Array;

/** Minimal tensor descriptor passed to {@link OnnxSessionLike.run}. */
export interface OnnxTensorLike {
  type: 'float32' | 'int64';
  data: OnnxTensorData;
  dims: number[];
}

/** Minimal inference-session interface (Node, Web, or test doubles). */
export interface OnnxSessionLike {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(feeds: Record<string, OnnxTensorLike>): Promise<Record<string, OnnxTensorLike>>;
  release?(): Promise<void>;
}

/**
 * Lazily-loaded ONNX Runtime module shape required by the loaders.
 *
 * Compatible with both `onnxruntime-node` and `onnxruntime-web`: both expose
 * a `Tensor` constructor and `InferenceSession.create()` (the web runtime
 * additionally accepts session options such as `executionProviders`).
 */
export interface OrtRuntimeLike {
  Tensor: new (type: string, data: OnnxTensorData, dims?: readonly number[]) => unknown;
  InferenceSession: {
    create(
      model: OnnxModelSource,
      options?: Record<string, unknown>,
    ): Promise<{
      inputNames: readonly string[];
      outputNames: readonly string[];
      run(
        feeds: Record<string, unknown>,
      ): Promise<Record<string, { data?: unknown; dims?: readonly number[] }>>;
      release?: () => Promise<void>;
    }>;
  };
}

/** Raw session returned by {@link OrtRuntimeLike.InferenceSession.create}. */
export type OrtSessionLike = Awaited<ReturnType<OrtRuntimeLike['InferenceSession']['create']>>;

/** Minimal runtime accepted by {@link wrapOrtSession}; test doubles may omit `Tensor`. */
export interface OrtTensorRuntimeLike {
  Tensor?: new (type: string, data: OnnxTensorData, dims?: readonly number[]) => unknown;
}

class WrappedOrtSession implements OnnxSessionLike {
  private readonly ort: OrtTensorRuntimeLike;
  private readonly session: OrtSessionLike;

  constructor(ort: OrtTensorRuntimeLike, session: OrtSessionLike) {
    this.ort = ort;
    this.session = session;
  }

  get inputNames(): readonly string[] {
    return this.session.inputNames;
  }

  get outputNames(): readonly string[] {
    return this.session.outputNames;
  }

  async run(feeds: Record<string, OnnxTensorLike>): Promise<Record<string, OnnxTensorLike>> {
    const ortFeeds: Record<string, unknown> = {};
    for (const name of Object.keys(feeds)) {
      const feed = feeds[name]!;
      if (typeof this.ort.Tensor !== 'function') {
        throw new InferenceError('ONNX runtime does not expose a Tensor constructor.');
      }
      ortFeeds[name] = new this.ort.Tensor(feed.type, feed.data, feed.dims);
    }
    const raw = await this.session.run(ortFeeds);
    const outputs: Record<string, OnnxTensorLike> = {};
    for (const name of Object.keys(raw)) {
      const tensor = raw[name]!;
      const data = tensor.data;
      const dims = tensor.dims ? Array.from(tensor.dims) : [];
      if (data instanceof Float32Array) {
        outputs[name] = { type: 'float32', data, dims };
      } else if (data instanceof BigInt64Array) {
        outputs[name] = { type: 'int64', data, dims };
      } else {
        throw new InferenceError(`ONNX output "${name}" has unsupported tensor data type.`);
      }
    }
    return outputs;
  }

  async release(): Promise<void> {
    if (this.session.release) {
      await this.session.release();
    }
  }
}

/** Wrap a raw ONNX Runtime session with the tensor abstraction. */
export function wrapOrtSession(
  ort: OrtTensorRuntimeLike,
  session: OrtSessionLike,
): OnnxSessionLike {
  return new WrappedOrtSession(ort, session);
}
