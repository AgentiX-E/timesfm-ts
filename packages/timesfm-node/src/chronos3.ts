/**
 * Chronos-3 ONNX backend for native univariate forecasting.
 *
 * Model contract (local fp32 ONNX export of `amazon/chronos-3-*`,
 * Apache-2.0 weights, produced by `scripts/export-chronos3-onnx.py`):
 *   inputs:  context [1, T] float32 (T a multiple of the input patch size,
 *            NaN where missing), future_covariates [1, H] float32
 *            (H a multiple of the output patch size, NaN = unknown)
 *   output:  quantile_preds [1, 103, H] float32
 *
 * The exported graph carries the encoder and the monotone quantile head. The
 * inference-time enhancements of the official pipeline are applied here on top
 * of the graph and can be toggled through {@link Chronos3Options}:
 * negation-symmetric averaging, trend differencing, context upsampling,
 * non-negativity clipping, integer snapping and the all-NaN fallback.
 */

import {
  ConfigValidationError,
  HorizonExceededError,
  InferenceError,
  type ForecastOutput,
} from '@agentix-e/timesfm-core';
import {
  wrapOrtSession,
  type OnnxSessionLike,
  type OnnxTensorLike,
  type OrtRuntimeLike,
} from './chronos2.js';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/** Native quantile levels of `amazon/chronos-3` (103 levels, 0.001 to 0.999). */
export const CHRONOS3_NATIVE_QUANTILE_LEVELS: readonly number[] = Object.freeze(
  buildNativeQuantileLevels(),
);

/** Standard quantile levels aligned with TimesFM (q10..q90). */
export const CHRONOS3_STANDARD_QUANTILE_LEVELS: readonly number[] = Object.freeze([
  0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
]);

/** Steps per input and output patch of Chronos-3. */
export const CHRONOS3_OUTPUT_PATCH_SIZE = 16;

/** Maximum context length read by the Chronos-3 encoder. */
export const CHRONOS3_MODEL_CONTEXT_LENGTH = 32768;

/** Default maximum context length fed to Chronos-3 (matches Chronos-2). */
export const CHRONOS3_DEFAULT_MAX_CONTEXT = 2048;

/** Default maximum direct horizon (64 patches × 16 steps). */
export const CHRONOS3_DEFAULT_MAX_HORIZON = 1024;

/** Default number of output patches per forward pass. */
export const CHRONOS3_DEFAULT_MAX_OUTPUT_PATCHES = 64;

/** Default context upsampling factor of the official pipeline. */
export const CHRONOS3_UPSAMPLING_FACTOR = 4;

/** Default maximum observed history (steps) eligible for context upsampling. */
export const CHRONOS3_UPSAMPLING_MAX_HISTORY = 1024;

/** Default minimum R² for a context to be treated as linearly trending. */
export const CHRONOS3_TREND_MIN_R2 = 0.7;

/** Default minimum number of consecutive finite differences for trend detection. */
export const CHRONOS3_TREND_MIN_OBSERVATIONS = 8;

/** Required ONNX input names of the exported Chronos-3 graph. */
const REQUIRED_INPUTS = ['context', 'future_covariates'] as const;

function buildNativeQuantileLevels(): number[] {
  const levels: number[] = [0.001, 0.005];
  for (let step = 1; step <= 99; step++) levels.push(step / 100);
  levels.push(0.995, 0.999);
  return levels;
}

// ---------------------------------------------------------------------------
// Session loading
// ---------------------------------------------------------------------------

/**
 * Load a Chronos-3 ONNX model through onnxruntime-node.
 *
 * `options.ort` allows injecting an alternative runtime (used by tests).
 */
export async function loadChronos3Session(
  modelPath: string,
  options: { ort?: OrtRuntimeLike } = {},
): Promise<OnnxSessionLike> {
  if (!modelPath) {
    throw new ConfigValidationError('Chronos-3 modelPath must be a non-empty string.');
  }
  const ort = options.ort ?? ((await import('onnxruntime-node')) as unknown as OrtRuntimeLike);
  const session = await ort.InferenceSession.create(modelPath);
  return wrapOrtSession(ort, session);
}

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/** Options controlling the Chronos-3 forecaster. */
export interface Chronos3Options {
  /** Maximum context length; older observations are truncated. Default 2048. */
  maxContext?: number;
  /** Steps per patch (input and output). Default 16. */
  outputPatchSize?: number;
  /** Maximum horizon supported directly. Default 1024. */
  maxHorizon?: number;
  /** Number of output patches per forward pass. Default 64. */
  maxOutputPatches?: number;
  /** Context upsampling factor. Default 4. */
  upsamplingFactor?: number;
  /** Maximum observed history eligible for upsampling. Default 1024. */
  upsamplingMaxHistory?: number;
  /** Average the forecast with the negated forecast of the negated series. Default true. */
  symmetricAveraging?: boolean;
  /** Forecast short histories from their upsampled context. Default true. */
  contextUpsampling?: boolean;
  /**
   * Also forecast trending contexts from their first differences and average
   * both forecasts (official `predict_df` default for daily or coarser data).
   * Default false, matching the official `predict` default.
   */
  trendDifferencing?: boolean;
  /** Minimum least-squares R² for linear trend detection. Default 0.7. */
  trendMinR2?: number;
  /** Minimum finite first differences required for trend detection. Default 8. */
  trendMinObservations?: number;
  /** Clamp forecasts at 0 for non-negative contexts. Default true. */
  clipNonnegative?: boolean;
  /** Round forecasts for integer-valued contexts. Default true. */
  snapIntegers?: boolean;
}

/** Parameters for a Chronos-3 univariate forecast. */
export interface Chronos3ForecastParams {
  /** Target series; each entry is forecast independently and right-aligned. */
  targets: readonly Float32Array[];
  /** Forecast horizon (positive integer, up to `maxHorizon`). */
  horizon: number;
  /**
   * Per-call override of the forecaster's `trendDifferencing` option. Useful
   * when a single forecaster serves series of mixed frequencies.
   */
  trendDifferencing?: boolean;
}

/** Chronos-3 forecast output, compatible with TimesFM `ForecastOutput`. */
export interface Chronos3ForecastOutput extends ForecastOutput {
  /** Native quantile levels of the model (sorted ascending). */
  nativeQuantileLevels: number[];
  /** `nativeQuantiles[variate][nativeQuantileIndex][horizon]`. */
  nativeQuantiles: Float32Array[][];
  /** Forecast horizon. */
  horizon: number;
}

function validatePositiveIntegerOption(value: number, name: string): void {
  if (!Number.isInteger(value) || value < 1) {
    throw new ConfigValidationError(`${name} must be a positive integer, got ${value}.`);
  }
}

/** Indices of the standard q10..q90 levels in the native Chronos-3 quantile grid. */
const CHRONOS3_STANDARD_INDICES: readonly number[] = CHRONOS3_STANDARD_QUANTILE_LEVELS.map(
  (level) => CHRONOS3_NATIVE_QUANTILE_LEVELS.indexOf(level),
);

/** Index of the median (q50) in the native Chronos-3 quantile grid. */
const CHRONOS3_MEDIAN_INDEX = CHRONOS3_NATIVE_QUANTILE_LEVELS.indexOf(0.5);

/** Round half to even, matching `torch.round` used by the official pipeline. */
function roundHalfToEven(value: number): number {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

/** Left-pad a series with NaN up to a multiple of `patchSize`. */
function padLeftToMultiple(series: Float32Array, patchSize: number): Float32Array {
  const remainder = series.length % patchSize;
  if (remainder === 0) return series;
  const padded = new Float32Array(series.length + patchSize - remainder);
  padded.fill(Number.NaN, 0, patchSize - remainder);
  padded.set(series, patchSize - remainder);
  return padded;
}

/**
 * Repeat every step `factor` times (the context upsampling of the official
 * pipeline: `repeat_interleave(factor, dim=-1)`).
 */
function repeatInterleave(series: Float32Array, factor: number): Float32Array {
  const out = new Float32Array(series.length * factor);
  for (let i = 0; i < series.length; i++) {
    const value = series[i]!;
    const base = i * factor;
    for (let r = 0; r < factor; r++) out[base + r] = value;
  }
  return out;
}

function hasObservedValues(series: Float32Array): boolean {
  for (let i = 0; i < series.length; i++) {
    if (Number.isFinite(series[i]!)) return true;
  }
  return false;
}

function allObservedNonNegative(series: Float32Array): boolean {
  for (let i = 0; i < series.length; i++) {
    const value = series[i]!;
    if (Number.isFinite(value) && value < 0) return false;
  }
  return true;
}

function allObservedIntegers(series: Float32Array): boolean {
  for (let i = 0; i < series.length; i++) {
    const value = series[i]!;
    if (Number.isFinite(value) && value !== Math.round(value)) return false;
  }
  return true;
}

function flooredAtZero(series: Float32Array): boolean {
  let minimum = Number.POSITIVE_INFINITY;
  for (let i = 0; i < series.length; i++) {
    const value = series[i]!;
    if (Number.isFinite(value) && value < minimum) minimum = value;
  }
  return minimum === 0;
}

/**
 * Whether a context is linearly trending: the finite values explain at least
 * `minR2` of their variance under a least-squares line. Mirrors the official
 * `trend._linear` implementation (float64 weighted regression, NaN-masked).
 */
function isLinearTrending(series: Float32Array, minR2: number): boolean {
  const length = series.length;
  let count = 0;
  let sumT = 0;
  let sumY = 0;
  const weights = new Float64Array(length);
  for (let i = 0; i < length; i++) {
    const value = series[i]!;
    const observed = Number.isFinite(value) ? 1 : 0;
    weights[i] = observed;
    if (observed) {
      count++;
      sumT += i;
      sumY += value;
    }
  }
  const denominator = Math.max(count, 1);
  const meanT = sumT / denominator;
  const meanY = sumY / denominator;
  let total = 0;
  let dtSq = 0;
  let dtDy = 0;
  for (let i = 0; i < length; i++) {
    const weight = weights[i]!;
    const dt = (i - meanT) * weight;
    const y = Number.isFinite(series[i]!) ? series[i]! : 0;
    const dy = (y - meanY) * weight;
    total += dy * dy;
    dtSq += dt * dt;
    dtDy += dt * dy;
  }
  const explained = (dtDy * dtDy) / Math.max(dtSq, 1e-12);
  return total > 0 && explained >= minR2 * total;
}

/**
 * Whether a context looks like a running total: after forward-filling missing
 * values, every observed step goes the same direction and at least half of the
 * steps are non-zero. Mirrors the official `trend._running_total`.
 */
function isRunningTotal(series: Float32Array): boolean {
  const length = series.length;
  let lastObserved = -1;
  let validSteps = 0;
  let nonZeroSteps = 0;
  let nonDecreasing = true;
  let nonIncreasing = true;
  for (let i = 0; i < length; i++) {
    const value = series[i]!;
    const observed = Number.isFinite(value);
    const previous = lastObserved >= 0 ? series[lastObserved]! : Number.NaN;
    if (observed) lastObserved = i;
    if (i === 0 || !observed) continue;
    const step = value - previous;
    if (!Number.isFinite(step)) continue;
    validSteps++;
    if (step !== 0) nonZeroSteps++;
    if (step < 0) nonDecreasing = false;
    if (step > 0) nonIncreasing = false;
  }
  return (nonDecreasing || nonIncreasing) && nonZeroSteps * 2 >= validSteps;
}

/** First differences of a context (NaN at the first step). */
function difference(series: Float32Array): Float32Array {
  const out = new Float32Array(series.length);
  out[0] = Number.NaN;
  for (let i = 1; i < series.length; i++) {
    out[i] = series[i]! - series[i - 1]!;
  }
  return out;
}

/**
 * Turn quantile forecasts of first differences back into level forecasts:
 * the median path cumulates from the last observed value while each other
 * quantile's spread is the root of the cumulated squared offsets from it.
 * Mirrors the official `trend.cumulate`.
 */
function cumulate(
  prediction: readonly Float32Array[],
  start: number,
  horizon: number,
): Float32Array[] {
  const median = prediction[CHRONOS3_MEDIAN_INDEX]!;
  const out: Float32Array[] = [];
  for (const row of prediction) {
    let offsetSum = 0;
    for (let h = 0; h < horizon; h++) offsetSum += row[h]! - median[h]!;
    const sign = offsetSum > 0 ? 1 : offsetSum < 0 ? -1 : 0;
    const result = new Float32Array(horizon);
    let cumulativeMedian = 0;
    let squaredOffsets = 0;
    for (let h = 0; h < horizon; h++) {
      const offset = row[h]! - median[h]!;
      squaredOffsets += offset * offset;
      cumulativeMedian += median[h]!;
      result[h] = start + cumulativeMedian + sign * Math.sqrt(squaredOffsets);
    }
    out.push(result);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Forecaster
// ---------------------------------------------------------------------------

/** Chronos-3 ONNX forecaster with the official pipeline enhancements. */
export class Chronos3Forecaster {
  private readonly session: OnnxSessionLike;
  private readonly maxContext: number;
  private readonly outputPatchSize: number;
  private readonly maxHorizon: number;
  private readonly maxOutputPatches: number;
  private readonly upsamplingFactor: number;
  private readonly upsamplingMaxHistory: number;
  private readonly symmetricAveraging: boolean;
  private readonly contextUpsampling: boolean;
  private readonly trendDifferencing: boolean;
  private readonly trendMinR2: number;
  private readonly trendMinObservations: number;
  private readonly clipNonnegative: boolean;
  private readonly snapIntegers: boolean;
  private readonly nativeLevels: number[];
  private disposed = false;

  constructor(session: OnnxSessionLike, options: Chronos3Options = {}) {
    if (!session || !Array.isArray(session.inputNames) || !Array.isArray(session.outputNames)) {
      throw new ConfigValidationError('Chronos3Forecaster requires an ONNX session-like object.');
    }
    for (const required of REQUIRED_INPUTS) {
      if (!session.inputNames.includes(required)) {
        throw new ConfigValidationError(
          `Chronos-3 ONNX session is missing required input "${required}".`,
        );
      }
    }
    if (session.outputNames.length === 0) {
      throw new ConfigValidationError('Chronos-3 ONNX session exposes no outputs.');
    }
    this.maxContext = options.maxContext ?? CHRONOS3_DEFAULT_MAX_CONTEXT;
    this.outputPatchSize = options.outputPatchSize ?? CHRONOS3_OUTPUT_PATCH_SIZE;
    this.maxHorizon = options.maxHorizon ?? CHRONOS3_DEFAULT_MAX_HORIZON;
    this.maxOutputPatches = options.maxOutputPatches ?? CHRONOS3_DEFAULT_MAX_OUTPUT_PATCHES;
    this.upsamplingFactor = options.upsamplingFactor ?? CHRONOS3_UPSAMPLING_FACTOR;
    this.upsamplingMaxHistory = options.upsamplingMaxHistory ?? CHRONOS3_UPSAMPLING_MAX_HISTORY;
    this.trendMinR2 = options.trendMinR2 ?? CHRONOS3_TREND_MIN_R2;
    this.trendMinObservations = options.trendMinObservations ?? CHRONOS3_TREND_MIN_OBSERVATIONS;
    validatePositiveIntegerOption(this.maxContext, 'maxContext');
    validatePositiveIntegerOption(this.outputPatchSize, 'outputPatchSize');
    validatePositiveIntegerOption(this.maxHorizon, 'maxHorizon');
    validatePositiveIntegerOption(this.maxOutputPatches, 'maxOutputPatches');
    validatePositiveIntegerOption(this.upsamplingFactor, 'upsamplingFactor');
    validatePositiveIntegerOption(this.upsamplingMaxHistory, 'upsamplingMaxHistory');
    validatePositiveIntegerOption(this.trendMinObservations, 'trendMinObservations');
    if (!Number.isFinite(this.trendMinR2) || this.trendMinR2 < 0 || this.trendMinR2 > 1) {
      throw new ConfigValidationError(
        `trendMinR2 must be between 0 and 1, got ${this.trendMinR2}.`,
      );
    }
    this.symmetricAveraging = options.symmetricAveraging ?? true;
    this.contextUpsampling = options.contextUpsampling ?? true;
    this.trendDifferencing = options.trendDifferencing ?? false;
    this.clipNonnegative = options.clipNonnegative ?? true;
    this.snapIntegers = options.snapIntegers ?? true;
    this.nativeLevels = [...CHRONOS3_NATIVE_QUANTILE_LEVELS];
    this.session = session;
  }

  /** Forecast each target series independently. */
  async forecast(params: Chronos3ForecastParams): Promise<Chronos3ForecastOutput> {
    if (this.disposed) {
      throw new InferenceError('Chronos3Forecaster has been disposed.');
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
        `Chronos-3 horizon ${horizon} requires ${paddedHorizon} padded steps, above maxHorizon ${this.maxHorizon}.`,
      );
    }
    for (let t = 0; t < params.targets.length; t++) {
      const target = params.targets[t]!;
      if (!(target instanceof Float32Array) || target.length === 0) {
        throw new ConfigValidationError(`target ${t} must be a non-empty Float32Array.`);
      }
    }
    const trendDifferencing = params.trendDifferencing ?? this.trendDifferencing;
    const nativeQuantiles: Float32Array[][] = [];
    const pointForecast: Float32Array[] = [];
    const quantileForecast: Float32Array[][] = [];
    for (const target of params.targets) {
      const native = await this.forecastTarget(target, horizon, trendDifferencing);
      // Exact monotonicity across native levels (the graph already builds
      // non-crossing quantiles; this removes float rounding crossings).
      for (let q = 1; q < native.length; q++) {
        const current = native[q]!;
        const previous = native[q - 1]!;
        for (let h = 0; h < horizon; h++) {
          if (current[h]! < previous[h]!) current[h] = previous[h]!;
        }
      }
      nativeQuantiles.push(native);
      const standard: Float32Array[] = [];
      for (const index of CHRONOS3_STANDARD_INDICES) {
        standard.push(native[index]!);
      }
      pointForecast.push(standard[4]!);
      const mean = new Float32Array(horizon);
      const firstLevel = this.nativeLevels[0]!;
      const lastLevel = this.nativeLevels[this.nativeLevels.length - 1]!;
      const totalWidth = lastLevel - firstLevel;
      for (let h = 0; h < horizon; h++) {
        let integral = 0;
        for (let q = 0; q < this.nativeLevels.length - 1; q++) {
          const width = this.nativeLevels[q + 1]! - this.nativeLevels[q]!;
          integral += width * 0.5 * (native[q]![h]! + native[q + 1]![h]!);
        }
        mean[h] = integral / totalWidth;
      }
      quantileForecast.push([mean, ...standard]);
    }
    return {
      pointForecast,
      quantileForecast,
      nativeQuantileLevels: [...this.nativeLevels],
      nativeQuantiles,
      horizon,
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

  private async forecastTarget(
    raw: Float32Array,
    horizon: number,
    trendDifferencing: boolean,
  ): Promise<Float32Array[]> {
    const keep = Math.min(raw.length, this.maxContext);
    const history = raw.subarray(raw.length - keep);
    if (!hasObservedValues(history)) {
      return this.zeroQuantiles(horizon);
    }
    const prediction = await this.predictAugmented(history, horizon);
    const start = history[history.length - 1]!;
    if (trendDifferencing && Number.isFinite(start) && this.isTrending(history)) {
      const differenced = await this.predictAugmented(difference(history), horizon);
      const cumulated = cumulate(differenced, start, horizon);
      for (let q = 0; q < prediction.length; q++) {
        for (let h = 0; h < horizon; h++) {
          prediction[q]![h] = (prediction[q]![h]! + cumulated[q]![h]!) / 2;
        }
      }
    }
    if (this.clipNonnegative && allObservedNonNegative(history)) {
      for (const row of prediction) {
        for (let h = 0; h < horizon; h++) {
          if (row[h]! < 0) row[h] = 0;
        }
      }
    }
    if (this.snapIntegers && allObservedIntegers(history)) {
      for (const row of prediction) {
        for (let h = 0; h < horizon; h++) {
          row[h] = roundHalfToEven(row[h]!);
        }
      }
    }
    return prediction;
  }

  private zeroQuantiles(horizon: number): Float32Array[] {
    return this.nativeLevels.map(() => new Float32Array(horizon));
  }

  private isTrending(history: Float32Array): boolean {
    let transitions = 0;
    for (let i = 1; i < history.length; i++) {
      if (Number.isFinite(history[i]!) && Number.isFinite(history[i - 1]!)) transitions++;
    }
    if (transitions < this.trendMinObservations) return false;
    return isLinearTrending(history, this.trendMinR2) || isRunningTotal(history);
  }

  private async predictAugmented(history: Float32Array, horizon: number): Promise<Float32Array[]> {
    const base = await this.predictUpsampled(history, horizon);
    if (!this.symmetricAveraging || flooredAtZero(history)) return base;
    const negated = new Float32Array(history.length);
    for (let i = 0; i < history.length; i++) negated[i] = -history[i]!;
    const mirrored = await this.predictUpsampled(negated, horizon);
    const count = base.length;
    const averaged: Float32Array[] = [];
    for (let q = 0; q < count; q++) {
      const current = base[q]!;
      const flipped = mirrored[count - 1 - q]!;
      for (let h = 0; h < horizon; h++) {
        current[h] = (current[h]! - flipped[h]!) / 2;
      }
      averaged.push(current);
    }
    return averaged;
  }

  private async predictUpsampled(history: Float32Array, horizon: number): Promise<Float32Array[]> {
    const factor = this.upsamplingFactor;
    const maxHorizonDirect =
      Math.min(this.maxOutputPatches, CHRONOS3_DEFAULT_MAX_OUTPUT_PATCHES) * this.outputPatchSize;
    let firstObserved = 0;
    while (!Number.isFinite(history[firstObserved]!)) firstObserved++;
    const span = history.length - firstObserved;
    const eligible =
      this.contextUpsampling &&
      factor * horizon <= maxHorizonDirect &&
      span <=
        Math.min(this.upsamplingMaxHistory, Math.floor(CHRONOS3_MODEL_CONTEXT_LENGTH / factor));
    if (!eligible) {
      return this.predictPadded(history, horizon);
    }
    const keep = Math.min(
      history.length,
      this.upsamplingMaxHistory,
      Math.floor(CHRONOS3_MODEL_CONTEXT_LENGTH / factor),
    );
    const slice = history.subarray(history.length - keep);
    const upsampled = repeatInterleave(slice, factor);
    const upsampledHorizon = horizon * factor;
    const upsampledPrediction = await this.predictPadded(upsampled, upsampledHorizon);
    const output: Float32Array[] = [];
    for (const row of upsampledPrediction) {
      const averaged = new Float32Array(horizon);
      for (let h = 0; h < horizon; h++) {
        let sum = 0;
        for (let r = 0; r < factor; r++) sum += row[h * factor + r]!;
        averaged[h] = sum / factor;
      }
      output.push(averaged);
    }
    return output;
  }

  private async predictPadded(history: Float32Array, horizon: number): Promise<Float32Array[]> {
    const patch = this.outputPatchSize;
    const paddedContext = padLeftToMultiple(history, patch);
    const paddedHorizon = Math.ceil(horizon / patch) * patch;
    const future = new Float32Array(paddedHorizon);
    future.fill(Number.NaN);
    const feeds: Record<string, OnnxTensorLike> = {
      context: {
        type: 'float32',
        data: paddedContext,
        dims: [1, paddedContext.length],
      },
      future_covariates: {
        type: 'float32',
        data: future,
        dims: [1, paddedHorizon],
      },
    };
    let outputs: Record<string, OnnxTensorLike>;
    try {
      outputs = await this.session.run(feeds);
    } catch (error) {
      if (error instanceof Error) {
        throw new InferenceError(`Chronos-3 inference failed: ${error.message}`, error);
      }
      throw new InferenceError(`Chronos-3 inference failed: ${String(error)}`);
    }
    const outputKey = this.session.outputNames.includes('quantile_preds')
      ? 'quantile_preds'
      : this.session.outputNames[0]!;
    const output = outputs[outputKey];
    if (!output) {
      throw new InferenceError(`Chronos-3 session did not return output "${outputKey}".`);
    }
    if (!(output.data instanceof Float32Array)) {
      throw new InferenceError(`Chronos-3 output "${outputKey}" is not a float32 tensor.`);
    }
    const nativeCount = this.nativeLevels.length;
    const dims = output.dims;
    if (dims.length !== 3 || dims[0] !== 1 || dims[1] !== nativeCount || dims[2]! < horizon) {
      throw new InferenceError(
        `Chronos-3 output shape [${dims.join(', ')}] does not match expected [1, ${nativeCount}, >= ${horizon}].`,
      );
    }
    const data = output.data;
    const results: Float32Array[] = [];
    for (let q = 0; q < nativeCount; q++) {
      const row = new Float32Array(horizon);
      const base = q * dims[2]!;
      for (let h = 0; h < horizon; h++) {
        const value = data[base + h]!;
        if (!Number.isFinite(value)) {
          throw new InferenceError(
            `Chronos-3 produced a non-finite quantile at level ${this.nativeLevels[q]}, step ${h}.`,
          );
        }
        row[h] = value;
      }
      results.push(row);
    }
    return results;
  }
}

/** Load a Chronos-3 ONNX model from disk and wrap it in a forecaster. */
export async function createChronos3Forecaster(
  modelPath: string,
  options: Chronos3Options = {},
): Promise<Chronos3Forecaster> {
  const session = await loadChronos3Session(modelPath);
  return new Chronos3Forecaster(session, options);
}
