/**
 * Agentic forecasting advisor and feature-gated ensemble combiner.
 *
 * This module turns the empirical findings of the GIFT-Eval study into a
 * reusable, data-driven planning layer:
 *
 *   - {@link profileSeries} extracts descriptive statistics (length, missing
 *     fraction, trend strength, volatility and seasonal autocorrelation) from
 *     a history without touching the forecast target.
 *   - {@link recommendForecastPlan} maps a series profile and runtime
 *     capabilities onto a concrete plan (context cap, cross-learning, trend
 *     differencing and memory-aware batch size).  Every rule corresponds to a
 *     measured ablation in `docs/benchmark/GIFT-EVAL.md`; the memory budget
 *     mirrors the dynamic batcher used by the benchmark runner.
 *   - {@link FeatureGatedCombiner} is a generic softmax-gated quantile
 *     combiner for callers that fit gate weights on their own validation
 *     data.  No pre-fitted gate weights are shipped: leave-one-config-out
 *     cross-validation on the 21-config GIFT-Eval subset degraded macro WQL
 *     from 0.1725 (Chronos-3 Small, cross-learning) to 0.1746, so a fixed gate
 *     does not generalize across datasets.
 */

import { ConfigValidationError } from './errors.js';
import {
  combineQuantileForecasts,
  type EnsembleForecast,
  type EnsembleForecastLike,
} from './ensemble.js';
import { seasonalityFromFreq } from './benchmarks/metrics.js';

/** Canonical context cap shared by the benchmark backends. */
export const DEFAULT_CONTEXT_CAP = 2048;
/** Default rows × padded-patches² attention budget for one cross-learning batch. */
export const CROSS_LEARNING_PATCH_BUDGET = 10_000_000;
/** Chronos-3 input/output patch size used by the memory-aware batcher. */
export const FORECAST_PATCH_SIZE = 16;
/** Default maximum rows per cross-learning batch. */
export const DEFAULT_MAX_BATCH_SIZE = 128;

/** Summary statistics computed from the observed history of one series. */
export interface SeriesProfile {
  /** Number of observations in the history, including missing positions. */
  readonly historyLength: number;
  /** Requested forecast horizon (steps). */
  readonly horizon: number;
  /** Sampling frequency string (ISO-style, e.g. `H`, `15T`, `D`, `M`). */
  readonly frequency: string;
  /** Fraction of history positions that are null/undefined/NaN/infinite. */
  readonly missingFraction: number;
  /** Seasonal period derived from {@link frequency} with GluonTS semantics. */
  readonly seasonalityPeriod: number;
  /** Coefficient of determination R² of an OLS trend fit on observed values. */
  readonly trendR2: number;
  /** Normalised OLS slope score `|slope / std| * n` (trend detectability). */
  readonly trendScore: number;
  /** Mean absolute first difference divided by mean absolute level. */
  readonly volatility: number;
  /** Lag-`seasonalityPeriod` autocorrelation on the most recent window. */
  readonly seasonalAutocorrelation: number;
}

/** Model/runtime capabilities that constrain a forecast plan. */
export interface AdvisorCapabilities {
  /** Maximum context length the model was trained on (e.g. 32768). */
  readonly nativeContext: number;
  /** Whether the loaded graph exposes cross-learning (`group_ids`). */
  readonly hasCrossLearning: boolean;
  /** Upper bound for one batch (default {@link DEFAULT_MAX_BATCH_SIZE}). */
  readonly maxBatchSize?: number;
}

/** User-controlled overrides for {@link recommendForecastPlan}. */
export interface AdvisorOptions {
  /** Trend differencing mode (default `auto`: daily or coarser frequencies). */
  readonly trendDifferencing?: 'auto' | 'on' | 'off';
  /** Cross-learning mode (default `auto`: whenever supported and useful). */
  readonly crossLearning?: 'auto' | 'on' | 'off';
  /** Number of series that will be forecast together (default 1). */
  readonly seriesCount?: number;
  /** Shared context cap when cross-learning is active (default 2048). */
  readonly sharedContextCap?: number;
  /** Rows × padded-patches² memory budget (default 10,000,000). */
  readonly patchBudget?: number;
  /** Patch size used for the memory budget (default 16). */
  readonly patchSize?: number;
}

/** Resulting forecast plan with human-readable rationale lines. */
export interface ForecastPlan {
  readonly contextCap: number;
  readonly crossLearning: boolean;
  readonly trendDifferencing: boolean;
  readonly batchSize: number;
  readonly rationale: readonly string[];
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

/**
 * True for frequencies of one day or coarser (daily, weekly, monthly,
 * quarterly, yearly, business-day); false for intraday and second-level
 * frequencies.  Matches the official Chronos-3 trend-differencing rule.
 */
export function isDailyOrCoarserFrequency(freq: string): boolean {
  const unit = /^\d*\s*(MIN|T|H|D|W|M|Q|A|Y|B|S)/i.exec(freq.trim())?.[1]?.toUpperCase();
  return unit !== undefined && !['MIN', 'T', 'H', 'S'].includes(unit);
}

/**
 * Profile a history series for the forecast advisor.
 *
 * Missing entries (`null`, `undefined`, `NaN`, `±Infinity`) are ignored when
 * computing statistics but counted in {@link SeriesProfile.missingFraction}.
 *
 * @throws {ConfigValidationError} when the horizon is not a positive integer.
 */
export function profileSeries(
  history: readonly (number | null | undefined)[],
  frequency: string,
  horizon: number,
): SeriesProfile {
  if (!Number.isInteger(horizon) || horizon < 1) {
    throw new ConfigValidationError(
      `Forecast horizon must be a positive integer, got ${String(horizon)}.`,
    );
  }
  const historyLength = history.length;
  const observations: number[] = [];
  for (const value of history) {
    if (isFiniteNumber(value)) observations.push(value);
  }
  const missingFraction =
    historyLength === 0 ? 0 : (historyLength - observations.length) / historyLength;
  const seasonalityPeriod = seasonalityFromFreq(frequency);
  const count = observations.length;

  let trendR2 = 0;
  let trendScore = 0;
  let volatility = 0;
  let seasonalAutocorrelation = 0;

  if (count >= 2) {
    let meanLevel = 0;
    for (const value of observations) meanLevel += value;
    meanLevel /= count;

    let meanDiff = 0;
    for (let i = 1; i < count; i++) {
      meanDiff += Math.abs(observations[i]! - observations[i - 1]!);
    }
    meanDiff /= count - 1;
    let absLevel = 0;
    for (const value of observations) absLevel += Math.abs(value);
    absLevel /= count;
    volatility = absLevel > 0 ? meanDiff / absLevel : 0;

    if (count >= 3) {
      const meanPosition = (count - 1) / 2;
      let sxx = 0;
      let sxv = 0;
      let svv = 0;
      for (let i = 0; i < count; i++) {
        const dx = i - meanPosition;
        const dv = observations[i]! - meanLevel;
        sxx += dx * dx;
        sxv += dx * dv;
        svv += dv * dv;
      }
      // For count >= 3 the position variance sxx is strictly positive.
      if (svv > 0) {
        trendR2 = (sxv * sxv) / (sxx * svv);
        const std = Math.sqrt(svv / (count - 1));
        trendScore = Math.abs(sxv / sxx / std) * count;
      }
    }
  }

  if (seasonalityPeriod > 1 && count > 2 * seasonalityPeriod) {
    const maxWindow = Math.max(4 * seasonalityPeriod, 256);
    const window = observations.slice(Math.max(0, count - maxWindow));
    const n = window.length;
    const pairs: Array<[number, number]> = [];
    for (let i = 0; i < n - seasonalityPeriod; i++) {
      pairs.push([window[i]!, window[i + seasonalityPeriod]!]);
    }
    let meanA = 0;
    let meanB = 0;
    for (const [a, b] of pairs) {
      meanA += a;
      meanB += b;
    }
    meanA /= pairs.length;
    meanB /= pairs.length;
    let covariance = 0;
    let varianceA = 0;
    let varianceB = 0;
    for (const [a, b] of pairs) {
      const da = a - meanA;
      const db = b - meanB;
      covariance += da * db;
      varianceA += da * da;
      varianceB += db * db;
    }
    const denominator = Math.sqrt(varianceA * varianceB);
    seasonalAutocorrelation = denominator > 0 ? covariance / denominator : 0;
  }

  return {
    historyLength,
    horizon,
    frequency,
    missingFraction,
    seasonalityPeriod,
    trendR2,
    trendScore,
    volatility,
    seasonalAutocorrelation,
  };
}

function requirePositiveInteger(value: number, name: string): void {
  if (!Number.isInteger(value) || value < 1) {
    throw new ConfigValidationError(`${name} must be a positive integer, got ${String(value)}.`);
  }
}

/**
 * Compute the rows that fit into one cross-learning batch under the
 * rows × padded-patches² attention memory budget.
 */
export function memoryAwareBatchSize(
  contextLength: number,
  maxBatchSize = DEFAULT_MAX_BATCH_SIZE,
  patchBudget = CROSS_LEARNING_PATCH_BUDGET,
  patchSize = FORECAST_PATCH_SIZE,
): number {
  requirePositiveInteger(contextLength, 'contextLength');
  requirePositiveInteger(maxBatchSize, 'maxBatchSize');
  requirePositiveInteger(patchBudget, 'patchBudget');
  requirePositiveInteger(patchSize, 'patchSize');
  const patches = Math.ceil(contextLength / patchSize);
  const rows = Math.max(1, Math.floor(patchBudget / (patches * patches)));
  return Math.min(maxBatchSize, rows);
}

/**
 * Build a concrete forecast plan from a series profile and runtime
 * capabilities.
 *
 * Policy (each rule backed by the GIFT-Eval ablations):
 *   - Cross-learning is enabled when the graph supports it and at least two
 *     series are batched; grouped forecasts improve MASE/WQL for every size.
 *   - Cross-learning uses the shared 2048-step cap: native 32768-step context
 *     does not stack with cross-learning (0.6164 vs 0.6153 normMASE).
 *   - Without cross-learning, histories longer than the shared cap use the
 *     model's native context when available (independent Small native context
 *     improves normMASE 0.6422 → 0.6407 and Base 0.6608 → 0.6542).
 *   - Trend differencing is applied automatically on daily-or-coarser
 *     frequencies (official Chronos-3 pipeline rule).
 *   - Batch size follows the memory-aware patch budget (128 rows at 2048
 *     steps, 2 rows at 32768 steps).
 */
export function recommendForecastPlan(
  profile: SeriesProfile,
  capabilities: AdvisorCapabilities,
  options: AdvisorOptions = {},
): ForecastPlan {
  requirePositiveInteger(capabilities.nativeContext, 'nativeContext');
  const seriesCount = options.seriesCount ?? 1;
  requirePositiveInteger(seriesCount, 'seriesCount');
  const sharedContextCap = options.sharedContextCap ?? DEFAULT_CONTEXT_CAP;
  requirePositiveInteger(sharedContextCap, 'sharedContextCap');
  const crossMode = options.crossLearning ?? 'auto';

  let crossLearning: boolean;
  if (crossMode === 'on') {
    if (!capabilities.hasCrossLearning) {
      throw new ConfigValidationError(
        'Cross-learning was requested but the model does not expose group_ids; ' +
          're-export it with scripts/export-chronos3-onnx.py or use crossLearning="auto".',
      );
    }
    if (seriesCount < 2) {
      throw new ConfigValidationError(
        'Cross-learning requires at least two series in the batch (seriesCount >= 2).',
      );
    }
    crossLearning = true;
  } else if (crossMode === 'off') {
    crossLearning = false;
  } else {
    crossLearning = capabilities.hasCrossLearning && seriesCount >= 2;
  }

  const rationale: string[] = [];
  let contextCap: number;
  if (crossLearning) {
    contextCap = Math.min(
      profile.historyLength > 0 ? profile.historyLength : sharedContextCap,
      sharedContextCap,
    );
    rationale.push(
      `cross-learning uses the shared ${sharedContextCap}-step cap ` +
        '(native 32768 context does not improve the cross-learning result)',
    );
  } else {
    const target = Math.min(
      capabilities.nativeContext,
      Math.max(sharedContextCap, profile.historyLength),
    );
    contextCap = profile.historyLength > 0 ? Math.min(profile.historyLength, target) : target;
    rationale.push(
      target > sharedContextCap
        ? `independent forecast uses native context ${target} for ${profile.historyLength} observed steps ` +
            '(independent native context improves normMASE)'
        : `independent forecast uses the shared ${target}-step cap`,
    );
  }

  const trendMode = options.trendDifferencing ?? 'auto';
  const trendDifferencing =
    trendMode === 'auto' ? isDailyOrCoarserFrequency(profile.frequency) : trendMode === 'on';
  rationale.push(
    trendMode === 'auto'
      ? `trend differencing ${trendDifferencing ? 'enabled' : 'disabled'} for ${profile.frequency || 'unknown'} frequency (official auto rule)`
      : `trend differencing ${trendDifferencing ? 'enabled' : 'disabled'} by explicit override`,
  );

  const patchBudget = options.patchBudget ?? CROSS_LEARNING_PATCH_BUDGET;
  const patchSize = options.patchSize ?? FORECAST_PATCH_SIZE;
  const maxBatchSize = capabilities.maxBatchSize ?? DEFAULT_MAX_BATCH_SIZE;
  const batchSize = memoryAwareBatchSize(
    Math.max(1, contextCap),
    maxBatchSize,
    patchBudget,
    patchSize,
  );
  rationale.push(
    `batch size ${batchSize} from rows × patches² budget ${patchBudget} at ${contextCap}-step context`,
  );

  return { contextCap, crossLearning, trendDifferencing, batchSize, rationale };
}

/** Configuration for {@link FeatureGatedCombiner}. */
export interface FeatureGateConfig {
  /** Number of forecast components (>= 1). */
  readonly componentCount: number;
  /** Number of gate features (>= 0). */
  readonly featureCount: number;
  /** Per-component bias logits (length `componentCount`, default zeros). */
  readonly bias?: readonly number[];
  /** Per-component linear gate coefficients `[component][feature]`. */
  readonly coefficients?: readonly (readonly number[])[];
}

/**
 * Softmax feature-gated quantile combiner.
 *
 * Component weights are
 *
 * ```
 * w_k(x) = softmax_k(bias_k + sum_f coefficients[k][f] * x_f)
 * ```
 *
 * and the resulting forecast is the Vincentized blend produced by
 * {@link combineQuantileForecasts}.  Without gate parameters the combiner
 * falls back to uniform weights.  Callers that fit gate weights are
 * responsible for validating them on held-out data; the GIFT-Eval
 * leave-one-config-out experiment in `docs/benchmark/GIFT-EVAL.md` shows that
 * a gate fitted on one set of configurations does not transfer to unseen
 * configurations.
 */
export class FeatureGatedCombiner {
  private readonly _componentCount: number;
  private readonly _featureCount: number;
  private readonly _bias: number[];
  private readonly _coefficients: number[][];

  constructor(config: FeatureGateConfig) {
    requirePositiveInteger(config.componentCount, 'componentCount');
    if (!Number.isInteger(config.featureCount) || config.featureCount < 0) {
      throw new ConfigValidationError(
        `featureCount must be a non-negative integer, got ${String(config.featureCount)}.`,
      );
    }
    const bias = config.bias ? [...config.bias] : new Array<number>(config.componentCount).fill(0);
    if (bias.length !== config.componentCount) {
      throw new ConfigValidationError(
        `Expected ${config.componentCount} bias values, got ${bias.length}.`,
      );
    }
    for (const value of bias) {
      if (!Number.isFinite(value)) {
        throw new ConfigValidationError(`Gate bias values must be finite, got ${String(value)}.`);
      }
    }
    let coefficients: number[][];
    if (config.coefficients) {
      if (config.coefficients.length !== config.componentCount) {
        throw new ConfigValidationError(
          `Expected ${config.componentCount} coefficient rows, got ${config.coefficients.length}.`,
        );
      }
      coefficients = config.coefficients.map((row, index) => {
        if (row.length !== config.featureCount) {
          throw new ConfigValidationError(
            `Coefficient row ${index} has length ${row.length}, expected ${config.featureCount}.`,
          );
        }
        for (const value of row) {
          if (!Number.isFinite(value)) {
            throw new ConfigValidationError(
              `Gate coefficients must be finite, got ${String(value)}.`,
            );
          }
        }
        return [...row];
      });
    } else {
      coefficients = Array.from({ length: config.componentCount }, () =>
        new Array<number>(config.featureCount).fill(0),
      );
    }
    this._componentCount = config.componentCount;
    this._featureCount = config.featureCount;
    this._bias = bias;
    this._coefficients = coefficients;
  }

  /** Number of components this combiner expects. */
  get componentCount(): number {
    return this._componentCount;
  }

  /** Number of gate features this combiner expects. */
  get featureCount(): number {
    return this._featureCount;
  }

  /**
   * Compute normalised softmax weights for a feature vector.
   *
   * @throws {ConfigValidationError} when `featureCount > 0` and the vector is
   *         missing or has the wrong length, or contains non-finite values.
   */
  weightsFor(features?: readonly number[]): number[] {
    if (this._featureCount > 0) {
      if (!features || features.length !== this._featureCount) {
        throw new ConfigValidationError(
          `Expected ${this._featureCount} gate features, got ${features ? features.length : 0}.`,
        );
      }
      for (const value of features) {
        if (!Number.isFinite(value)) {
          throw new ConfigValidationError(`Gate features must be finite, got ${String(value)}.`);
        }
      }
    }
    const logits = new Array<number>(this._componentCount);
    let maxLogit = Number.NEGATIVE_INFINITY;
    for (let k = 0; k < this._componentCount; k++) {
      let logit = this._bias[k]!;
      for (let f = 0; f < this._featureCount; f++) {
        logit += this._coefficients[k]![f]! * features![f]!;
      }
      logits[k] = logit;
      if (logit > maxLogit) maxLogit = logit;
    }
    let sum = 0;
    for (let k = 0; k < this._componentCount; k++) {
      logits[k] = Math.exp(logits[k]! - maxLogit);
      sum += logits[k]!;
    }
    return logits.map((value) => value / sum);
  }

  /**
   * Blend component forecasts using gate weights derived from `features`.
   *
   * @throws {ConfigValidationError} when the number of components does not
   *         match the configured `componentCount`.
   */
  combine(
    components: readonly EnsembleForecastLike[],
    features?: readonly number[],
  ): EnsembleForecast {
    if (components.length !== this._componentCount) {
      throw new ConfigValidationError(
        `Expected ${this._componentCount} forecast components, got ${components.length}.`,
      );
    }
    return combineQuantileForecasts(components, this.weightsFor(features));
  }
}
