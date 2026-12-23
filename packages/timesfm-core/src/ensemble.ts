/**
 * Forecast ensembling utilities for combining multiple probabilistic models.
 *
 * TimesFM 2.5 and Chronos-2 are both shipped by this repository and produce
 * nine quantile paths (q10..q90) plus a point forecast on the same horizon.
 * Averaging their quantile functions ("Vincentization") reduces variance and
 * consistently lowers weighted quantile loss on GIFT-Eval windows.
 *
 * This module contains:
 *
 *   - {@link normalizeEnsembleWeights} — validate and normalize blend weights.
 *   - {@link combineQuantileForecasts} — weighted quantile averaging with
 *     per-position finite-value fallback.
 *   - {@link AdaptiveEnsemble} — online Hedge (multiplicative-weights)
 *     weight updates driven by observed per-window losses.  Weights are
 *     updated causally after each window, so no future information leaks.
 */

import { ConfigValidationError } from './errors.js';

/** A forecast with a point path and equal-length quantile paths. */
export interface EnsembleForecastLike {
  /** Point (mean/median) forecast of length `horizon`. */
  readonly point: ArrayLike<number>;
  /** Quantile paths (e.g. q10..q90), each of length `horizon`. */
  readonly quantiles: ReadonlyArray<ArrayLike<number>>;
}

/** Concrete combined forecast returned by {@link combineQuantileForecasts}. */
export interface EnsembleForecast {
  /** Weighted point forecast, length `horizon`. */
  point: number[];
  /** Weighted quantile paths `[quantilePath][horizon]`. */
  quantiles: number[][];
}

/** Options for {@link AdaptiveEnsemble}. */
export interface AdaptiveEnsembleOptions {
  /**
   * Hedge learning rate `eta` (must be finite and > 0).  Larger values react
   * faster to per-window loss differences but are noisier.  Default: `1`.
   */
  learningRate?: number;
  /**
   * Lower bound applied to every component weight after each update, as a
   * fraction of total weight (must satisfy `0 <= minWeight < 1 / components`).
   * Prevents permanent collapse onto a single model.  Default: `0`.
   */
  minWeight?: number;
  /**
   * Initial component weights (normalized internally).  Defaults to uniform.
   */
  initialWeights?: readonly number[];
}

/**
 * Validate and normalize blend weights so that they are non-negative, finite
 * and sum to 1.
 *
 * @param weights  Raw component weights.
 * @returns Normalized weights (new array).
 * @throws {ConfigValidationError} when the list is empty, contains a
 *         non-finite or negative value, or sums to zero.
 */
export function normalizeEnsembleWeights(weights: readonly number[]): number[] {
  if (weights.length === 0) {
    throw new ConfigValidationError('At least one ensemble weight is required.');
  }
  let sum = 0;
  for (const weight of weights) {
    if (!Number.isFinite(weight) || weight < 0) {
      throw new ConfigValidationError(
        `Ensemble weights must be finite and non-negative, got ${String(weight)}.`,
      );
    }
    sum += weight;
  }
  if (!(sum > 0)) {
    throw new ConfigValidationError('Ensemble weights must sum to a positive value.');
  }
  return weights.map((weight) => weight / sum);
}

function resolveWeights(count: number, weights: readonly number[] | undefined): number[] {
  if (count === 0) {
    throw new ConfigValidationError('At least one forecast component is required.');
  }
  if (weights === undefined) {
    return new Array<number>(count).fill(1 / count);
  }
  if (weights.length !== count) {
    throw new ConfigValidationError(`Expected ${count} ensemble weights, got ${weights.length}.`);
  }
  return normalizeEnsembleWeights(weights);
}

function validateComponents(components: readonly EnsembleForecastLike[]): {
  horizon: number;
  quantileCount: number;
} {
  if (components.length === 0) {
    throw new ConfigValidationError('At least one forecast component is required.');
  }
  const first = components[0]!;
  const horizon = first.point.length;
  if (horizon === 0) {
    throw new ConfigValidationError('Forecast components must have a positive horizon.');
  }
  const quantileCount = first.quantiles.length;
  for (let i = 0; i < components.length; i++) {
    const component = components[i]!;
    if (component.point.length !== horizon) {
      throw new ConfigValidationError(
        `Component ${i} point forecast length ${component.point.length} does not match horizon ${horizon}.`,
      );
    }
    if (component.quantiles.length !== quantileCount) {
      throw new ConfigValidationError(
        `Component ${i} has ${component.quantiles.length} quantile paths, expected ${quantileCount}.`,
      );
    }
    for (let q = 0; q < quantileCount; q++) {
      const path = component.quantiles[q]!;
      if (path.length !== horizon) {
        throw new ConfigValidationError(
          `Component ${i} quantile path ${q} length ${path.length} does not match horizon ${horizon}.`,
        );
      }
    }
  }
  return { horizon, quantileCount };
}

/**
 * Weighted average at a single horizon position.  Non-finite values from a
 * component are skipped and their weight is redistributed over the finite
 * contributors; when no contributor is finite the result is `NaN`.
 */
function blendPosition(
  components: readonly EnsembleForecastLike[],
  weights: readonly number[],
  selector: (component: EnsembleForecastLike) => ArrayLike<number>,
  position: number,
): number {
  let total = 0;
  let weightSum = 0;
  for (let i = 0; i < components.length; i++) {
    const weight = weights[i]!;
    if (weight === 0) continue;
    const value = selector(components[i]!)[position]!;
    if (!Number.isFinite(value)) continue;
    total += weight * value;
    weightSum += weight;
  }
  return weightSum > 0 ? total / weightSum : Number.NaN;
}

/**
 * Combine probabilistic forecasts by weighted quantile averaging
 * (Vincentization).
 *
 * Point forecasts are blended with the same weights as the quantile paths.
 * All components must share the same horizon and quantile-path count.
 * Missing (`NaN`) values are handled position-by-position: only finite
 * contributions count and their weights are renormalized.
 *
 * @param components  Forecasts to blend (non-empty, equal shapes).
 * @param weights     Optional component weights (normalized internally);
 *                    defaults to equal weights.
 * @returns Blended point forecast and quantile paths.
 * @throws {ConfigValidationError} on empty input, mismatched shapes, or
 *         invalid weights.
 */
export function combineQuantileForecasts(
  components: readonly EnsembleForecastLike[],
  weights?: readonly number[],
): EnsembleForecast {
  const { horizon, quantileCount } = validateComponents(components);
  const resolved = resolveWeights(components.length, weights);
  const point = new Array<number>(horizon);
  for (let h = 0; h < horizon; h++) {
    point[h] = blendPosition(components, resolved, (c) => c.point, h);
  }
  const quantiles: number[][] = [];
  for (let q = 0; q < quantileCount; q++) {
    const path = new Array<number>(horizon);
    for (let h = 0; h < horizon; h++) {
      path[h] = blendPosition(components, resolved, (c) => c.quantiles[q]!, h);
    }
    quantiles.push(path);
  }
  return { point, quantiles };
}

/**
 * Online adaptive ensemble weights using the Hedge algorithm.
 *
 * After each evaluation window, call {@link update} with the loss of every
 * component (e.g. its weighted quantile loss on that window).  The weights
 * for the next window become
 *
 * ```
 * w_i <- w_i * exp(-learningRate * loss_i)   (renormalized, floored)
 * ```
 *
 * which is the multiplicatively-weighted-experts update with provable
 * regret bounds against the best fixed component in hindsight.
 */
export class AdaptiveEnsemble {
  private readonly _count: number;
  private readonly _learningRate: number;
  private readonly _minWeight: number;
  private readonly _initialWeights: number[];
  private _logWeights: number[];
  private _weights: number[];

  /**
   * @param count    Number of participating forecast components (>= 1).
   * @param options  Learning rate, weight floor and initial weights.
   * @throws {ConfigValidationError} on invalid arguments.
   */
  constructor(count: number, options: AdaptiveEnsembleOptions = {}) {
    if (!Number.isInteger(count) || count < 1) {
      throw new ConfigValidationError(
        `AdaptiveEnsemble requires a positive integer component count, got ${String(count)}.`,
      );
    }
    const learningRate = options.learningRate ?? 1;
    if (!Number.isFinite(learningRate) || !(learningRate > 0)) {
      throw new ConfigValidationError(
        `AdaptiveEnsemble learningRate must be finite and > 0, got ${String(learningRate)}.`,
      );
    }
    const minWeight = options.minWeight ?? 0;
    if (!Number.isFinite(minWeight) || minWeight < 0 || minWeight * count >= 1) {
      throw new ConfigValidationError(
        `AdaptiveEnsemble minWeight must satisfy 0 <= minWeight < 1/${count}, got ${String(minWeight)}.`,
      );
    }
    if (options.initialWeights !== undefined && options.initialWeights.length !== count) {
      throw new ConfigValidationError(
        `Expected ${count} initial weights, got ${options.initialWeights.length}.`,
      );
    }
    this._count = count;
    this._learningRate = learningRate;
    this._minWeight = minWeight;
    this._initialWeights =
      options.initialWeights === undefined
        ? new Array<number>(count).fill(1 / count)
        : normalizeEnsembleWeights(options.initialWeights);
    this._logWeights = this._initialWeights.map((weight) =>
      weight === 0 ? Number.NEGATIVE_INFINITY : Math.log(weight),
    );
    this._weights = [...this._initialWeights];
  }

  /** Number of components. */
  get size(): number {
    return this._count;
  }

  /** Current normalized weights (copy). */
  get weights(): number[] {
    return [...this._weights];
  }

  /**
   * Update the weights from observed component losses and return the new
   * normalized weights.
   *
   * @param losses  Per-component loss (finite, non-negative), same order as
   *                the components passed to {@link combineQuantileForecasts}.
   * @throws {ConfigValidationError} on length mismatch or invalid losses.
   */
  update(losses: readonly number[]): number[] {
    if (losses.length !== this._count) {
      throw new ConfigValidationError(`Expected ${this._count} losses, got ${losses.length}.`);
    }
    for (const loss of losses) {
      if (!Number.isFinite(loss) || loss < 0) {
        throw new ConfigValidationError(
          `AdaptiveEnsemble losses must be finite and non-negative, got ${String(loss)}.`,
        );
      }
    }
    let maxLog = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < this._count; i++) {
      this._logWeights[i] = this._logWeights[i]! - this._learningRate * losses[i]!;
      if (this._logWeights[i]! > maxLog) maxLog = this._logWeights[i]!;
    }
    const next = new Array<number>(this._count);
    let sum = 0;
    for (let i = 0; i < this._count; i++) {
      const raw = Math.exp(this._logWeights[i]! - maxLog);
      const floored = Math.max(raw, this._minWeight);
      next[i] = floored;
      sum += floored;
    }
    this._weights = next.map((weight) => weight / sum);
    return [...this._weights];
  }

  /** Reset weights to the initial distribution and accumulated log-weights. */
  reset(): void {
    this._logWeights = this._initialWeights.map((weight) =>
      weight === 0 ? Number.NEGATIVE_INFINITY : Math.log(weight),
    );
    this._weights = [...this._initialWeights];
  }
}
