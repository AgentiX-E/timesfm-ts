/**
 * Chronos-2 ONNX backend for native multivariate and covariate-informed
 * forecasting.
 *
 * Model contract (OpenSTEF/chronos-2-onnx dynamic fp32 export of
 * amazon/chronos-2, Apache-2.0 weights):
 *   inputs:  context [B, T] float32, group_ids [B] int64,
 *            attention_mask [B, T] float32 (1 observed, 0 missing),
 *            future_covariates [B, H] float32,
 *            future_covariates_mask [B, H] float32 (1 known, 0 unknown)
 *   output:  quantile_preds [B, 21, H] float32
 *
 * Rows sharing a `group_id` form one joint attention group, mixing
 * information across target and covariate variates. Missing context or
 * future values must be encoded as NaN with mask 0.
 */

import {
  ConfigValidationError,
  HorizonExceededError,
  InferenceError,
  type ForecastOutput,
} from '@agentix-e/timesfm-core';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/** Native quantile levels of amazon/chronos-2 (21 levels including 0.01/0.99). */
export const CHRONOS2_NATIVE_QUANTILE_LEVELS: readonly number[] = Object.freeze([
  0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8,
  0.85, 0.9, 0.95, 0.99,
]);

/** Standard quantile levels aligned with TimesFM (q10..q90). */
export const CHRONOS2_STANDARD_QUANTILE_LEVELS: readonly number[] = Object.freeze([
  0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
]);

/** Default maximum context length fed to Chronos-2 (model supports 8192). */
export const CHRONOS2_DEFAULT_MAX_CONTEXT = 2048;

/** Default output patch size of Chronos-2. */
export const CHRONOS2_OUTPUT_PATCH_SIZE = 16;

/** Default maximum direct horizon (64 patches × 16 steps). */
export const CHRONOS2_DEFAULT_MAX_HORIZON = 1024;

/** Required ONNX input names for the dynamic Chronos-2 graph. */
const REQUIRED_INPUTS = [
  'context',
  'group_ids',
  'attention_mask',
  'future_covariates',
  'future_covariates_mask',
] as const;

// ---------------------------------------------------------------------------
// ONNX session abstraction
// ---------------------------------------------------------------------------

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

/** Lazily-loaded onnxruntime-node module shape required by the loader. */
export interface OrtRuntimeLike {
  Tensor: new (type: string, data: OnnxTensorData, dims?: readonly number[]) => unknown;
  InferenceSession: {
    create(modelPath: string): Promise<{
      inputNames: readonly string[];
      outputNames: readonly string[];
      run(
        feeds: Record<string, unknown>,
      ): Promise<Record<string, { data?: unknown; dims?: readonly number[] }>>;
      release?: () => Promise<void>;
    }>;
  };
}

class WrappedOrtSession implements OnnxSessionLike {
  private readonly ort: OrtRuntimeLike;
  private readonly session: Awaited<ReturnType<OrtRuntimeLike['InferenceSession']['create']>>;

  constructor(
    ort: OrtRuntimeLike,
    session: Awaited<ReturnType<OrtRuntimeLike['InferenceSession']['create']>>,
  ) {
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

/** Wrap a raw onnxruntime-node session with the tensor abstraction. */
export function wrapOrtSession(
  ort: OrtRuntimeLike,
  session: Awaited<ReturnType<OrtRuntimeLike['InferenceSession']['create']>>,
): OnnxSessionLike {
  return new WrappedOrtSession(ort, session);
}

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

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/** Options controlling the Chronos-2 forecaster. */
export interface Chronos2Options {
  /** Maximum context length; older observations are truncated. Default 2048. */
  maxContext?: number;
  /** Output patch size (steps per patch). Default 16. */
  outputPatchSize?: number;
  /** Maximum horizon supported directly. Default 1024. */
  maxHorizon?: number;
  /** Native quantile levels of the exported graph. Default 21 levels of Chronos-2. */
  quantileLevels?: readonly number[];
}

/** Past/future covariate series aligned by right edge with the targets. */
export interface Chronos2Covariate {
  /** Human-readable name (optional, for diagnostics). */
  name?: string;
  /** Historical values ending at the forecast origin. */
  history: Float32Array;
  /** Known future values of length `horizon`; omitted or NaN = unknown. */
  future?: Float32Array;
}

/** Parameters for a Chronos-2 joint forecast. */
export interface Chronos2ForecastParams {
  /** Target series to forecast (right-aligned at the forecast origin). */
  targets: readonly Float32Array[];
  /** Forecast horizon (positive integer, up to maxHorizon). */
  horizon: number;
  /** Optional past/future covariates. */
  covariates?: readonly Chronos2Covariate[];
  /** When true (default), all rows share one group for joint attention. */
  joint?: boolean;
  /** Explicit per-row group IDs (targets first, then covariates). */
  groupIds?: readonly number[];
}

/** Chronos-2 forecast output, compatible with TimesFM ForecastOutput. */
export interface Chronos2ForecastOutput extends ForecastOutput {
  /** Native quantile levels of the model (sorted ascending). */
  nativeQuantileLevels: number[];
  /** nativeQuantiles[variate][nativeQuantileIndex][horizon]. */
  nativeQuantiles: Float32Array[][];
  /** Forecast horizon. */
  horizon: number;
  /** Whether all rows shared one attention group. */
  joint: boolean;
}

interface InterpolationEntry {
  lower: number;
  upper: number;
  weight: number;
}

function validatePositiveIntegerOption(value: number, name: string): void {
  if (!Number.isInteger(value) || value < 1) {
    throw new ConfigValidationError(`${name} must be a positive integer, got ${value}.`);
  }
}

function buildStandardInterpolationPlan(levels: readonly number[]): InterpolationEntry[] {
  const standard: InterpolationEntry[] = [];
  for (const target of CHRONOS2_STANDARD_QUANTILE_LEVELS) {
    if (target < levels[0]! || target > levels[levels.length - 1]!) {
      throw new ConfigValidationError(
        `Model quantile levels do not cover required standard level ${target}.`,
      );
    }
    let upper = 1;
    while (upper < levels.length - 1 && levels[upper]! < target) upper++;
    if (levels[upper] === target) {
      standard.push({ lower: upper, upper, weight: 0 });
      continue;
    }
    const lo = upper - 1;
    const weight = (target - levels[lo]!) / (levels[upper]! - levels[lo]!);
    standard.push({ lower: lo, upper, weight });
  }
  return standard;
}

// ---------------------------------------------------------------------------
// Forecaster
// ---------------------------------------------------------------------------

/** Chronos-2 ONNX forecaster with joint attention and covariates. */
export class Chronos2Forecaster {
  private readonly session: OnnxSessionLike;
  private readonly maxContext: number;
  private readonly outputPatchSize: number;
  private readonly maxHorizon: number;
  private readonly nativeLevels: number[];
  private readonly standardPlan: InterpolationEntry[];
  private disposed = false;

  constructor(session: OnnxSessionLike, options: Chronos2Options = {}) {
    if (!session || !Array.isArray(session.inputNames) || !Array.isArray(session.outputNames)) {
      throw new ConfigValidationError('Chronos2Forecaster requires an ONNX session-like object.');
    }
    for (const required of REQUIRED_INPUTS) {
      if (!session.inputNames.includes(required)) {
        throw new ConfigValidationError(
          `Chronos-2 ONNX session is missing required input "${required}".`,
        );
      }
    }
    if (session.outputNames.length === 0) {
      throw new ConfigValidationError('Chronos-2 ONNX session exposes no outputs.');
    }
    this.maxContext = options.maxContext ?? CHRONOS2_DEFAULT_MAX_CONTEXT;
    this.outputPatchSize = options.outputPatchSize ?? CHRONOS2_OUTPUT_PATCH_SIZE;
    this.maxHorizon = options.maxHorizon ?? CHRONOS2_DEFAULT_MAX_HORIZON;
    validatePositiveIntegerOption(this.maxContext, 'maxContext');
    validatePositiveIntegerOption(this.outputPatchSize, 'outputPatchSize');
    validatePositiveIntegerOption(this.maxHorizon, 'maxHorizon');
    const levels = options.quantileLevels ?? CHRONOS2_NATIVE_QUANTILE_LEVELS;
    if (!Array.isArray(levels) || levels.length < 2) {
      throw new ConfigValidationError('quantileLevels must contain at least two levels.');
    }
    for (let i = 0; i < levels.length; i++) {
      const level = levels[i]!;
      if (!Number.isFinite(level) || !(level > 0 && level < 1)) {
        throw new ConfigValidationError(`Quantile level must lie in (0, 1), got ${level}.`);
      }
      if (i > 0 && !(level > levels[i - 1]!)) {
        throw new ConfigValidationError('quantileLevels must be strictly increasing.');
      }
    }
    this.nativeLevels = [...levels];
    this.standardPlan = buildStandardInterpolationPlan(this.nativeLevels);
    this.session = session;
  }

  /**
   * Forecast targets jointly (default) or independently, with optional known
   * future and past covariates.
   */
  async forecast(params: Chronos2ForecastParams): Promise<Chronos2ForecastOutput> {
    if (this.disposed) {
      throw new InferenceError('Chronos2Forecaster has been disposed.');
    }
    if (!params || !Array.isArray(params.targets) || params.targets.length === 0) {
      throw new ConfigValidationError('targets must contain at least one series.');
    }
    if (!Number.isInteger(params.horizon) || params.horizon < 1) {
      throw new ConfigValidationError(`horizon must be a positive integer, got ${params.horizon}.`);
    }
    const horizon = params.horizon;
    const paddedHorizon = Math.ceil(horizon / this.outputPatchSize) * this.outputPatchSize;
    if (paddedHorizon > this.maxHorizon) {
      throw new HorizonExceededError(
        `Chronos-2 horizon ${horizon} requires ${paddedHorizon} padded steps, above maxHorizon ${this.maxHorizon}.`,
      );
    }
    const targets = params.targets;
    for (let t = 0; t < targets.length; t++) {
      if (!(targets[t] instanceof Float32Array) || targets[t]!.length === 0) {
        throw new ConfigValidationError(`target ${t} must be a non-empty Float32Array.`);
      }
      let finiteCount = 0;
      for (let k = 0; k < targets[t]!.length; k++) {
        if (Number.isFinite(targets[t]![k]!)) finiteCount++;
      }
      if (finiteCount === 0) {
        throw new ConfigValidationError(`target ${t} contains no finite observations.`);
      }
    }
    const covariates = params.covariates ?? [];
    for (let c = 0; c < covariates.length; c++) {
      const covariate = covariates[c]!;
      if (!(covariate.history instanceof Float32Array) || covariate.history.length === 0) {
        throw new ConfigValidationError(`covariate ${c} history must be a non-empty Float32Array.`);
      }
      if (covariate.future !== undefined) {
        if (!(covariate.future instanceof Float32Array) || covariate.future.length !== horizon) {
          throw new ConfigValidationError(
            `covariate ${c} future must be a Float32Array of length horizon ${horizon}.`,
          );
        }
      }
    }
    let maxLength = 0;
    for (const target of targets) maxLength = Math.max(maxLength, target.length);
    for (const covariate of covariates) {
      maxLength = Math.max(maxLength, covariate.history.length);
    }
    // Chronos-2 patchifies the context into chunks of `outputPatchSize`, so the
    // graph requires a context length divisible by the patch size. Left-pad the
    // window with NaN (mask 0) so the most recent observation stays right-aligned.
    const observedLength = Math.min(maxLength, this.maxContext);
    const contextLength = Math.ceil(observedLength / this.outputPatchSize) * this.outputPatchSize;
    const nTargets = targets.length;
    const batch = nTargets + covariates.length;
    const contextData = new Float32Array(batch * contextLength);
    contextData.fill(Number.NaN);
    const maskData = new Float32Array(batch * contextLength);
    for (let r = 0; r < batch; r++) {
      const source = r < nTargets ? targets[r]! : covariates[r - nTargets]!.history;
      const keep = Math.min(source.length, this.maxContext);
      const offset = contextLength - keep;
      const start = source.length - keep;
      for (let k = 0; k < keep; k++) {
        const value = source[start + k]!;
        const index = r * contextLength + offset + k;
        if (Number.isFinite(value)) {
          contextData[index] = value;
          maskData[index] = 1;
        } else {
          contextData[index] = Number.NaN;
          maskData[index] = 0;
        }
      }
    }
    const futureData = new Float32Array(batch * paddedHorizon);
    futureData.fill(Number.NaN);
    const futureMaskData = new Float32Array(batch * paddedHorizon);
    for (let c = 0; c < covariates.length; c++) {
      const future = covariates[c]!.future;
      if (!future) continue;
      const row = nTargets + c;
      for (let h = 0; h < horizon; h++) {
        const value = future[h]!;
        if (Number.isFinite(value)) {
          futureData[row * paddedHorizon + h] = value;
          futureMaskData[row * paddedHorizon + h] = 1;
        }
      }
    }
    let groupIds: number[];
    if (params.groupIds) {
      if (!Array.isArray(params.groupIds) || params.groupIds.length !== batch) {
        throw new ConfigValidationError(
          `groupIds must have length ${batch} (targets followed by covariates).`,
        );
      }
      groupIds = [];
      for (let i = 0; i < batch; i++) {
        const id = params.groupIds[i]!;
        if (!Number.isInteger(id)) {
          throw new ConfigValidationError(`groupIds[${i}] must be an integer, got ${id}.`);
        }
        groupIds.push(id);
      }
    } else if (params.joint === false) {
      groupIds = Array.from({ length: batch }, (_, i) => i);
    } else {
      groupIds = new Array<number>(batch).fill(0);
    }
    const feeds: Record<string, OnnxTensorLike> = {
      context: { type: 'float32', data: contextData, dims: [batch, contextLength] },
      group_ids: {
        type: 'int64',
        data: BigInt64Array.from(groupIds.map((id) => BigInt(id))),
        dims: [batch],
      },
      attention_mask: { type: 'float32', data: maskData, dims: [batch, contextLength] },
      future_covariates: {
        type: 'float32',
        data: futureData,
        dims: [batch, paddedHorizon],
      },
      future_covariates_mask: {
        type: 'float32',
        data: futureMaskData,
        dims: [batch, paddedHorizon],
      },
    };
    if (this.session.inputNames.includes('num_output_patches')) {
      feeds['num_output_patches'] = {
        type: 'int64',
        data: BigInt64Array.from([BigInt(paddedHorizon / this.outputPatchSize)]),
        dims: [],
      };
    }
    let outputs: Record<string, OnnxTensorLike>;
    try {
      outputs = await this.session.run(feeds);
    } catch (error) {
      if (error instanceof Error) {
        throw new InferenceError(`Chronos-2 inference failed: ${error.message}`, error);
      }
      throw new InferenceError(`Chronos-2 inference failed: ${String(error)}`);
    }
    const outputKey = this.session.outputNames.includes('quantile_preds')
      ? 'quantile_preds'
      : this.session.outputNames[0]!;
    const output = outputs[outputKey];
    if (!output) {
      throw new InferenceError(`Chronos-2 session did not return output "${outputKey}".`);
    }
    if (!(output.data instanceof Float32Array)) {
      throw new InferenceError(`Chronos-2 output "${outputKey}" is not a float32 tensor.`);
    }
    const nativeCount = this.nativeLevels.length;
    const dims = output.dims;
    if (
      dims.length !== 3 ||
      dims[0] !== batch ||
      dims[1] !== nativeCount ||
      dims[2] !== paddedHorizon
    ) {
      throw new InferenceError(
        `Chronos-2 output shape [${dims.join(', ')}] does not match expected [${batch}, ${nativeCount}, ${paddedHorizon}].`,
      );
    }
    const data = output.data;
    if (data.length !== batch * nativeCount * paddedHorizon) {
      throw new InferenceError('Chronos-2 output tensor length is inconsistent with its shape.');
    }
    const pointForecast: Float32Array[] = [];
    const quantileForecast: Float32Array[][] = [];
    const nativeQuantiles: Float32Array[][] = [];
    for (let t = 0; t < nTargets; t++) {
      const rowNative: Float32Array[] = [];
      for (let q = 0; q < nativeCount; q++) {
        const arr = new Float32Array(horizon);
        const base = (t * nativeCount + q) * paddedHorizon;
        for (let h = 0; h < horizon; h++) {
          const value = data[base + h]!;
          if (!Number.isFinite(value)) {
            throw new InferenceError(
              `Chronos-2 produced a non-finite quantile for variate ${t}, step ${h}.`,
            );
          }
          arr[h] = value;
        }
        rowNative.push(arr);
      }
      // Enforce monotone quantiles across native levels.
      for (let q = 1; q < nativeCount; q++) {
        const current = rowNative[q]!;
        const previous = rowNative[q - 1]!;
        for (let h = 0; h < horizon; h++) {
          if (current[h]! < previous[h]!) current[h] = previous[h]!;
        }
      }
      nativeQuantiles.push(rowNative);
      const standard: Float32Array[] = [];
      for (
        let levelIndex = 0;
        levelIndex < CHRONOS2_STANDARD_QUANTILE_LEVELS.length;
        levelIndex++
      ) {
        const plan = this.standardPlan[levelIndex]!;
        const arr = new Float32Array(horizon);
        const lower = rowNative[plan.lower]!;
        const upper = rowNative[plan.upper]!;
        for (let h = 0; h < horizon; h++) {
          arr[h] = lower[h]! + plan.weight * (upper[h]! - lower[h]!);
        }
        standard.push(arr);
      }
      const point = standard[4]!; // q50
      const mean = new Float32Array(horizon);
      const firstLevel = this.nativeLevels[0]!;
      const lastLevel = this.nativeLevels[nativeCount - 1]!;
      const totalWidth = lastLevel - firstLevel;
      for (let h = 0; h < horizon; h++) {
        let integral = 0;
        for (let q = 0; q < nativeCount - 1; q++) {
          const width = this.nativeLevels[q + 1]! - this.nativeLevels[q]!;
          integral += width * 0.5 * (rowNative[q]![h]! + rowNative[q + 1]![h]!);
        }
        mean[h] = integral / totalWidth;
      }
      pointForecast.push(point);
      quantileForecast.push([mean, ...standard]);
    }
    const allSameGroup = groupIds.every((id) => id === groupIds[0]);
    return {
      pointForecast,
      quantileForecast,
      nativeQuantileLevels: [...this.nativeLevels],
      nativeQuantiles,
      horizon,
      joint: allSameGroup,
    };
  }

  /** Release the underlying ONNX session. */
  async dispose(): Promise<void> {
    if (this.disposed) return;
    this.disposed = true;
    if (this.session.release) {
      await this.session.release();
    }
  }
}

/** Load a Chronos-2 ONNX model from disk and wrap it in a forecaster. */
export async function createChronos2Forecaster(
  modelPath: string,
  options: Chronos2Options = {},
): Promise<Chronos2Forecaster> {
  const session = await loadChronos2Session(modelPath);
  return new Chronos2Forecaster(session, options);
}
