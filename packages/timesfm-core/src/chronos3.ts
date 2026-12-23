/**
 * Chronos-3 ONNX backend for native univariate forecasting.
 *
 * Model contract (local fp32 ONNX export of `amazon/chronos-3-*`,
 * Apache-2.0 weights, produced by `scripts/export-chronos3-onnx.py`):
 *   inputs:  context [B, T] float32 (T a multiple of the input patch size,
 *            NaN where missing), future_covariates [B, H] float32
 *            (H a multiple of the output patch size, NaN = unknown),
 *            group_ids [B] int64 (rows with the same id attend across the
 *            batch in the group-attention layers; distinct ids reproduce
 *            independent per-row forecasts)
 *   output:  quantile_preds [B, 103, H] float32
 *
 * Legacy two-input exports without `group_ids` remain supported for batch 1
 * with cross-learning disabled (`Chronos3Forecaster.supportsCrossLearning`
 * reports whether the loaded graph accepts `group_ids`).
 *
 * The exported graph carries the encoder and the monotone quantile head. The
 * inference-time enhancements of the official pipeline are applied here on top
 * of the graph and can be toggled through {@link Chronos3Options}:
 * negation-symmetric averaging, trend differencing, context upsampling,
 * non-negativity clipping, integer snapping and the all-NaN fallback.
 * Cross-learning group forecasts (`forecast({ crossLearning: true })`) follow
 * the official `cross_learning=True` pipeline: rows are left NaN-padded to a
 * common length, the batch is split into `batchSize` chunks, upsampling is
 * decided per group, and trend differencing runs only on the trending subset
 * as an independent group.
 */

import { ConfigValidationError, HorizonExceededError, InferenceError } from './errors.js';
import type { ForecastOutput } from './types.js';
import type { OnnxSessionLike, OnnxTensorLike } from './onnx-session.js';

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
  /**
   * Forecast all targets jointly with cross-learning group attention: rows
   * with the same group id attend to each other's series in every encoder
   * block (the official GIFT-Eval protocol). Requires a model exported with
   * the `group_ids` input. `false` (default) forecasts each target on its own.
   * Callers must keep rolling windows of the same series out of one batch;
   * the GIFT-Eval benchmark groups targets by rolling-window index.
   */
  crossLearning?: boolean;
  /**
   * Maximum number of targets per cross-learning batch. Default 128, matching
   * the official GIFT-Eval evaluation batch size.
   */
  batchSize?: number;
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

/** Steps from the first observed value to the end (0 for all-NaN series). */
function observedSpan(series: Float32Array): number {
  for (let i = 0; i < series.length; i++) {
    if (Number.isFinite(series[i]!)) return series.length - i;
  }
  return 0;
}

/** Left-pad every row with NaN to a common length, right-aligned. */
function leftPadRows(rows: readonly Float32Array[], length: number): Float32Array {
  const out = new Float32Array(rows.length * length);
  out.fill(Number.NaN);
  for (let r = 0; r < rows.length; r++) {
    const row = rows[r]!;
    out.set(row, r * length + (length - row.length));
  }
  return out;
}

/** Negate a series, preserving NaN. */
function negateSeries(series: Float32Array): Float32Array {
  const out = new Float32Array(series.length);
  for (let i = 0; i < series.length; i++) out[i] = -series[i]!;
  return out;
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
  private readonly supportsGroups: boolean;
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
    this.supportsGroups = session.inputNames.includes('group_ids');
    this.session = session;
  }

  /** Whether the loaded ONNX graph accepts `group_ids` and supports cross-learning. */
  get supportsCrossLearning(): boolean {
    return this.supportsGroups;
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
    const crossLearning = params.crossLearning ?? false;
    const batchSize = params.batchSize ?? 128;
    if (crossLearning) {
      if (!this.supportsGroups) {
        throw new ConfigValidationError(
          'crossLearning requires a Chronos-3 ONNX model exported with the "group_ids" input.',
        );
      }
      if (!Number.isInteger(batchSize) || batchSize < 1) {
        throw new ConfigValidationError(`batchSize must be a positive integer, got ${batchSize}.`);
      }
    }
    const nativeQuantiles: Float32Array[][] = [];
    const pointForecast: Float32Array[] = [];
    const quantileForecast: Float32Array[][] = [];
    const record = (native: Float32Array[]): void => {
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
    };
    if (crossLearning) {
      for (let start = 0; start < params.targets.length; start += batchSize) {
        const chunk = params.targets.slice(start, start + batchSize);
        const batch = await this.forecastGroup(chunk, horizon, trendDifferencing);
        for (const native of batch) record(native);
      }
    } else {
      for (const target of params.targets) {
        const native = await this.forecastTarget(target, horizon, trendDifferencing);
        record(native);
      }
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

  /** Cross-learning forecast of a batch: all rows form one group. */
  private async forecastGroup(
    rawTargets: readonly Float32Array[],
    horizon: number,
    trendDifferencing: boolean,
  ): Promise<Float32Array[][]> {
    const histories = rawTargets.map((raw) => {
      const keep = Math.min(raw.length, this.maxContext);
      return raw.subarray(raw.length - keep);
    });
    const hasObserved = histories.map(hasObservedValues);
    if (!hasObserved.some(Boolean)) {
      return histories.map(() => this.zeroQuantiles(horizon));
    }
    const plan = this.groupUpsamplingPlan(histories, horizon);
    const prediction = await this.predictGroupCore(histories, horizon, plan);
    if (trendDifferencing) {
      const trendingIndices: number[] = [];
      for (let r = 0; r < histories.length; r++) {
        const history = histories[r]!;
        const last = history[history.length - 1]!;
        if (Number.isFinite(last) && this.isTrending(history)) trendingIndices.push(r);
      }
      if (trendingIndices.length > 0) {
        // The official pipeline runs the differenced pass on the trending rows
        // only, as their own cross-learning group, with the upsampling flags
        // decided on the original batch.
        const differenced = trendingIndices.map((r) => difference(histories[r]!));
        const differencedPrediction = await this.predictGroupCore(differenced, horizon, plan);
        for (let j = 0; j < trendingIndices.length; j++) {
          const r = trendingIndices[j]!;
          const history = histories[r]!;
          const start = history[history.length - 1]!;
          const cumulated = cumulate(differencedPrediction[j]!, start, horizon);
          const base = prediction[r]!;
          for (let q = 0; q < base.length; q++) {
            for (let h = 0; h < horizon; h++) {
              base[q]![h] = (base[q]![h]! + cumulated[q]![h]!) / 2;
            }
          }
        }
      }
    }
    for (let r = 0; r < histories.length; r++) {
      if (!hasObserved[r]) {
        prediction[r] = this.zeroQuantiles(horizon);
        continue;
      }
      const history = histories[r]!;
      if (this.clipNonnegative && allObservedNonNegative(history)) {
        for (const row of prediction[r]!) {
          for (let h = 0; h < horizon; h++) {
            if (row[h]! < 0) row[h] = 0;
          }
        }
      }
      if (this.snapIntegers && allObservedIntegers(history)) {
        for (const row of prediction[r]!) {
          for (let h = 0; h < horizon; h++) {
            row[h] = roundHalfToEven(row[h]!);
          }
        }
      }
    }
    return prediction;
  }

  /**
   * Upsampling plan of a cross-learning group: the official pipeline decides
   * upsampling per group from the longest observed history in the group.
   */
  private groupUpsamplingPlan(
    histories: readonly Float32Array[],
    horizon: number,
  ): { factor: number; keep: number } {
    const factor = this.upsamplingFactor;
    const maxHorizonDirect =
      Math.min(this.maxOutputPatches, CHRONOS3_DEFAULT_MAX_OUTPUT_PATCHES) * this.outputPatchSize;
    let maxSpan = 0;
    for (const history of histories) maxSpan = Math.max(maxSpan, observedSpan(history));
    const keep = Math.min(
      this.upsamplingMaxHistory,
      Math.floor(CHRONOS3_MODEL_CONTEXT_LENGTH / factor),
    );
    const eligible =
      this.contextUpsampling && factor * horizon <= maxHorizonDirect && maxSpan <= keep;
    return eligible ? { factor, keep } : { factor: 1, keep: 0 };
  }

  /** One cross-learning pass with negation-symmetric averaging. */
  private async predictGroupCore(
    histories: readonly Float32Array[],
    horizon: number,
    plan: { factor: number; keep: number },
  ): Promise<Float32Array[][]> {
    const base = await this.runGroupPass(histories, horizon, plan);
    const floored = histories.map(flooredAtZero);
    if (!this.symmetricAveraging || floored.every(Boolean)) return base;
    const negated = histories.map(negateSeries);
    const mirrored = await this.runGroupPass(negated, horizon, plan);
    const count = base[0]!.length;
    for (let r = 0; r < base.length; r++) {
      if (floored[r]) continue;
      const current = base[r]!;
      const mirror = mirrored[r]!;
      for (let q = 0; q < count; q++) {
        const flipped = mirror[count - 1 - q]!;
        for (let h = 0; h < horizon; h++) {
          current[q]![h] = (current[q]![h]! - flipped[h]!) / 2;
        }
      }
    }
    return base;
  }

  /** Run the graph on the group, upsampling the whole group when eligible. */
  private async runGroupPass(
    histories: readonly Float32Array[],
    horizon: number,
    plan: { factor: number; keep: number },
  ): Promise<Float32Array[][]> {
    const factor = plan.factor;
    let prepared: Float32Array[];
    let batchHorizon = horizon;
    if (factor > 1) {
      prepared = histories.map((history) => {
        const slice =
          history.length > plan.keep ? history.subarray(history.length - plan.keep) : history;
        return repeatInterleave(slice, factor);
      });
      batchHorizon = horizon * factor;
    } else {
      prepared = histories.map((history) => history);
    }
    const groupIds = new BigInt64Array(histories.length);
    const predictions = await this.predictBatchPadded(prepared, batchHorizon, groupIds);
    if (factor === 1) return predictions;
    return predictions.map((rows) => {
      const averaged: Float32Array[] = [];
      for (const row of rows) {
        const out = new Float32Array(horizon);
        for (let h = 0; h < horizon; h++) {
          let sum = 0;
          for (let r = 0; r < factor; r++) sum += row[h * factor + r]!;
          out[h] = sum / factor;
        }
        averaged.push(out);
      }
      return averaged;
    });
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
      context: { type: 'float32', data: paddedContext, dims: [1, paddedContext.length] },
      future_covariates: { type: 'float32', data: future, dims: [1, paddedHorizon] },
    };
    if (this.supportsGroups) {
      feeds['group_ids'] = { type: 'int64', data: new BigInt64Array(1), dims: [1] };
    }
    const rows = await this.parseQuantileOutput(await this.runSession(feeds), 1, horizon);
    return rows[0]!;
  }

  /**
   * One batched graph call: rows are left-padded with NaN to the longest
   * history and share the horizon; `groupIds` selects cross-learning groups.
   */
  private async predictBatchPadded(
    histories: readonly Float32Array[],
    horizon: number,
    groupIds: BigInt64Array,
  ): Promise<Float32Array[][]> {
    const patch = this.outputPatchSize;
    let maxLength = 0;
    for (const history of histories) maxLength = Math.max(maxLength, history.length);
    const paddedLength = Math.ceil(maxLength / patch) * patch;
    const paddedHorizon = Math.ceil(horizon / patch) * patch;
    const contextData = leftPadRows(histories, paddedLength);
    const futureData = new Float32Array(histories.length * paddedHorizon);
    futureData.fill(Number.NaN);
    const feeds: Record<string, OnnxTensorLike> = {
      context: {
        type: 'float32',
        data: contextData,
        dims: [histories.length, paddedLength],
      },
      future_covariates: {
        type: 'float32',
        data: futureData,
        dims: [histories.length, paddedHorizon],
      },
      group_ids: { type: 'int64', data: groupIds, dims: [histories.length] },
    };
    return this.parseQuantileOutput(await this.runSession(feeds), histories.length, horizon);
  }

  private async runSession(
    feeds: Record<string, OnnxTensorLike>,
  ): Promise<Record<string, OnnxTensorLike>> {
    try {
      return await this.session.run(feeds);
    } catch (error) {
      if (error instanceof Error) {
        throw new InferenceError(`Chronos-3 inference failed: ${error.message}`, error);
      }
      throw new InferenceError(`Chronos-3 inference failed: ${String(error)}`);
    }
  }

  /** Decode `[batch, 103, >= horizon]` predictions into per-row native quantiles. */
  private parseQuantileOutput(
    outputs: Record<string, OnnxTensorLike>,
    batchSize: number,
    horizon: number,
  ): Float32Array[][] {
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
    if (
      dims.length !== 3 ||
      dims[0] !== batchSize ||
      dims[1] !== nativeCount ||
      dims[2]! < horizon
    ) {
      throw new InferenceError(
        `Chronos-3 output shape [${dims.join(', ')}] does not match expected [${batchSize}, ${nativeCount}, >= ${horizon}].`,
      );
    }
    const data = output.data;
    const stepsPerRow = dims[1]! * dims[2]!;
    const results: Float32Array[][] = [];
    for (let r = 0; r < batchSize; r++) {
      const rowResults: Float32Array[] = [];
      for (let q = 0; q < nativeCount; q++) {
        const row = new Float32Array(horizon);
        const base = r * stepsPerRow + q * dims[2]!;
        for (let h = 0; h < horizon; h++) {
          const value = data[base + h]!;
          if (!Number.isFinite(value)) {
            throw new InferenceError(
              `Chronos-3 produced a non-finite quantile at level ${this.nativeLevels[q]}, step ${h}.`,
            );
          }
          row[h] = value;
        }
        rowResults.push(row);
      }
      results.push(rowResults);
    }
    return results;
  }
}
