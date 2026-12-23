/**
 * GIFT-Eval window scoring and head-to-head comparison helpers.
 *
 * The functions in this module implement the metric definitions used by the
 * GIFT-Eval leaderboard (`gluonts.model.evaluate_model` conventions):
 *
 *   - `MASE`: mean absolute error of the median/point forecast scaled by the
 *     mean absolute in-sample seasonal difference (seasonality taken from the
 *     dataset frequency via {@link seasonalityFromFreq}).
 *   - `WQL`: mean weighted quantile loss over q10..q90, normalized by the
 *     mean absolute future value (fev-bench `WQL` definition).
 *   - `MAE` / `RMSE`: point-forecast errors on finite future observations.
 *   - `coverage80`: empirical coverage of the q10..q90 interval.
 *
 * GIFT-Eval masks invalid labels (`mask_invalid_label=True`): positions
 * where the future value is NaN are skipped.  Forecasts must be finite at all
 * valid positions (`allow_nan_forecast=False`).
 */

import { ConfigValidationError } from '../errors.js';
import {
  absSeasonalError,
  quantileLoss,
  safeMean,
  seasonalityFromFreq,
  STANDARD_QUANTILE_LEVELS,
} from './metrics.js';

/**
 * Resolve the seasonal period used for MASE scaling and seasonal-naive
 * baselines: an explicit window override wins, otherwise derive it from the
 * raw frequency with the GluonTS mapping used by the GIFT-Eval leaderboard.
 */
function resolveSeasonality(window: GiftEvalWindow): number {
  if (window.seasonality !== undefined) return window.seasonality;
  return seasonalityFromFreq(window.frequency);
}

/** Baseline forecasters available for GIFT-Eval normalization. */
export type GiftEvalBaselineMethod = 'naive' | 'seasonal-naive';

/** One evaluation window in the GIFT-Eval Parquet layout. */
export interface GiftEvalWindow {
  /** Dataset configuration identifier, e.g. `m4_monthly_M_short`. */
  config: string;
  /** Optional item / series identifier. */
  itemId?: string;
  /** Raw frequency string (`15T`, `H`, `D`, `W`, `M`, `Q`, `A`, ...). */
  frequency: string;
  /** Past observations in chronological order (may contain NaN). */
  history: readonly number[];
  /** Ground-truth future observations (may contain NaN; masked in scoring). */
  future: readonly number[];
  /** Explicit seasonality override; defaults to `seasonalityFromFreq(frequency)`. */
  seasonality?: number;
}

/** Forecast produced for one window. */
export interface GiftEvalForecast {
  /** Point (median) forecast, length equal to the future horizon. */
  point: readonly number[];
  /** Nine quantile paths q10..q90 (ascending), each length equal to the horizon. */
  quantiles: readonly (readonly number[])[];
}

/** Scores for one window. */
export interface GiftEvalWindowScores {
  mae: number;
  rmse: number;
  mase: number;
  wql: number;
  coverage80: number;
  /** Number of finite future observations the scores were computed on. */
  evaluated: number;
  /**
   * Sum of |y| over the evaluated future positions. Config-level WQL is the
   * abs-target-weighted average of window WQL values, matching GluonTS
   * `MeanWeightedSumQuantileLoss` (total loss / total |y|).
   */
  absTargetSum: number;
}

/** Aggregated scores across a set of windows (equal weight per window). */
export interface GiftEvalSummary {
  /** Number of windows contributing to at least one metric. */
  windows: number;
  mae: number;
  rmse: number;
  mase: number;
  wql: number;
  coverage80: number;
}

/** Per-window paired comparison of a candidate against a baseline method. */
export interface GiftEvalComparison {
  /** Number of windows with finite scores for both methods. */
  windows: number;
  /** Geometric mean of per-window candidate/baseline MAE ratios (lower is better). */
  maeRatio: number;
  /** Geometric mean of per-window candidate/baseline MASE ratios (lower is better). */
  maseRatio: number;
  /** Geometric mean of per-window candidate/baseline WQL ratios (lower is better). */
  wqlRatio: number;
  /** Fraction of paired windows where the candidate has lower WQL. */
  wqlWinRate: number;
  /** Fraction of paired windows where the candidate has lower MAE. */
  maeWinRate: number;
  /** Counts of WQL wins / ties / losses. */
  wqlWins: number;
  wqlTies: number;
  wqlLosses: number;
  /** Counts of MAE wins / ties / losses. */
  maeWins: number;
  maeTies: number;
  maeLosses: number;
}

const HORIZON_QUANTILES = STANDARD_QUANTILE_LEVELS.length;

function assertFiniteForecast(values: readonly number[], horizon: number, label: string): void {
  if (!Array.isArray(values) || values.length !== horizon) {
    throw new ConfigValidationError(
      `${label} must have length ${horizon} matching the future horizon.`,
    );
  }
  for (let h = 0; h < horizon; h++) {
    if (!Number.isFinite(values[h])) {
      throw new ConfigValidationError(
        `${label}[${h}] is not finite; GIFT-Eval requires finite forecasts (allow_nan_forecast=False).`,
      );
    }
  }
}

/**
 * Score one GIFT-Eval window.
 *
 * Positions with non-finite ground truth are masked out.  When the seasonal
 * scale is undefined or zero (`MASE` denominator) the MASE score is NaN and
 * excluded from aggregation, matching fev / GluonTS behaviour.
 */
export function scoreGiftEvalWindow(
  window: GiftEvalWindow,
  forecast: GiftEvalForecast,
): GiftEvalWindowScores {
  if (!window || !Array.isArray(window.future) || window.future.length === 0) {
    throw new ConfigValidationError('GIFT-Eval window must include a non-empty future array.');
  }
  const horizon = window.future.length;
  const point = forecast?.point;
  const quantiles = forecast?.quantiles;
  if (!Array.isArray(point)) {
    throw new ConfigValidationError('GIFT-Eval forecast must include a point array.');
  }
  if (!Array.isArray(quantiles) || quantiles.length !== HORIZON_QUANTILES) {
    throw new ConfigValidationError(
      `GIFT-Eval forecast must include ${HORIZON_QUANTILES} quantile paths (q10..q90).`,
    );
  }

  const validPositions: number[] = [];
  for (let h = 0; h < horizon; h++) {
    if (Number.isFinite(window.future[h])) validPositions.push(h);
  }
  assertFiniteForecast(point, horizon, 'point');
  for (let q = 0; q < HORIZON_QUANTILES; q++) {
    assertFiniteForecast(quantiles[q] as readonly number[], horizon, `quantiles[${q}]`);
  }

  if (validPositions.length === 0) {
    return {
      mae: Number.NaN,
      rmse: Number.NaN,
      mase: Number.NaN,
      wql: Number.NaN,
      coverage80: Number.NaN,
      evaluated: 0,
      absTargetSum: 0,
    };
  }

  let absErrorSum = 0;
  let squaredErrorSum = 0;
  let absTargetSum = 0;
  let covered = 0;
  for (const h of validPositions) {
    const y = window.future[h]!;
    const yHat = point[h]!;
    const diff = y - yHat;
    absErrorSum += Math.abs(diff);
    squaredErrorSum += diff * diff;
    absTargetSum += Math.abs(y);
    const lower = quantiles[0]![h]!;
    const upper = quantiles[HORIZON_QUANTILES - 1]![h]!;
    if (y >= lower && y <= upper) covered += 1;
  }
  const count = validPositions.length;
  const mae = absErrorSum / count;
  const rmse = Math.sqrt(squaredErrorSum / count);
  const coverage80 = covered / count;

  const history = Array.isArray(window.history) ? window.history : [];
  const seasonality = resolveSeasonality(window);
  const seasonalScale = absSeasonalError(history, seasonality);
  const mase =
    Number.isFinite(seasonalScale) && seasonalScale > 0
      ? absErrorSum / count / seasonalScale
      : Number.NaN;

  let wql: number;
  if (absTargetSum === 0) {
    wql = Number.NaN;
  } else {
    const perLevel: number[] = [];
    for (let q = 0; q < HORIZON_QUANTILES; q++) {
      const level = STANDARD_QUANTILE_LEVELS[q]!;
      const predicted = quantiles[q]!;
      let lossSum = 0;
      for (const h of validPositions) {
        lossSum += quantileLoss(window.future[h]!, predicted[h]!, level);
      }
      perLevel.push(lossSum / absTargetSum);
    }
    wql = safeMean(perLevel);
  }

  return { mae, rmse, mase, wql, coverage80, evaluated: count, absTargetSum };
}

/**
 * Aggregate window scores of one dataset configuration.
 *
 * MAE, RMSE, MASE and coverage are means over windows; WQL is the ratio of
 * total weighted quantile loss to total |y| (i.e. an `absTargetSum`-weighted
 * average of window WQL), which reproduces the GluonTS
 * `MeanWeightedSumQuantileLoss` statistic used by the GIFT-Eval leaderboard.
 */
export function summarizeGiftEval(scores: readonly GiftEvalWindowScores[]): GiftEvalSummary {
  if (!Array.isArray(scores)) {
    throw new ConfigValidationError('scores must be an array of window score objects.');
  }
  const contributing = scores.filter((s) => s.evaluated > 0);
  let wqlNumerator = 0;
  let wqlDenominator = 0;
  for (const score of scores) {
    if (
      Number.isFinite(score.wql) &&
      Number.isFinite(score.absTargetSum) &&
      score.absTargetSum > 0
    ) {
      wqlNumerator += score.wql * score.absTargetSum;
      wqlDenominator += score.absTargetSum;
    }
  }
  return {
    windows: contributing.length,
    mae: safeMean(scores.map((s) => s.mae)),
    rmse: safeMean(scores.map((s) => s.rmse)),
    mase: safeMean(scores.map((s) => s.mase)),
    wql: wqlDenominator > 0 ? wqlNumerator / wqlDenominator : Number.NaN,
    coverage80: safeMean(scores.map((s) => s.coverage80)),
  };
}

/**
 * Macro-average per-configuration summaries with equal weight per
 * configuration, matching the GIFT-Eval leaderboard aggregation across
 * dataset configurations (windows are summed for reporting only).
 */
export function averageGiftEvalSummaries(summaries: readonly GiftEvalSummary[]): GiftEvalSummary {
  if (!Array.isArray(summaries)) {
    throw new ConfigValidationError('summaries must be an array of summary objects.');
  }
  let windows = 0;
  for (const summary of summaries) {
    if (Number.isFinite(summary.windows)) windows += summary.windows;
  }
  return {
    windows,
    mae: safeMean(summaries.map((s) => s.mae)),
    rmse: safeMean(summaries.map((s) => s.rmse)),
    mase: safeMean(summaries.map((s) => s.mase)),
    wql: safeMean(summaries.map((s) => s.wql)),
    coverage80: safeMean(summaries.map((s) => s.coverage80)),
  };
}

/**
 * Geometric mean of strictly positive finite values; NaN when none qualify.
 */
export function geometricMean(values: readonly number[]): number {
  let logSum = 0;
  let count = 0;
  for (const value of values) {
    if (Number.isFinite(value) && value > 0) {
      logSum += Math.log(value);
      count += 1;
    }
  }
  if (count === 0) return Number.NaN;
  return Math.exp(logSum / count);
}

function pairedMetricComparison(
  candidate: readonly GiftEvalWindowScores[],
  baseline: readonly GiftEvalWindowScores[],
  key: 'mae' | 'mase' | 'wql',
): { ratio: number; winRate: number; wins: number; ties: number; losses: number } {
  const ratios: number[] = [];
  let wins = 0;
  let ties = 0;
  let losses = 0;
  for (let i = 0; i < candidate.length; i++) {
    const a = candidate[i]![key];
    const b = baseline[i]![key];
    if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
    if (a < b) wins += 1;
    else if (a > b) losses += 1;
    else ties += 1;
    if (b > 0 && a >= 0) ratios.push(a / b);
  }
  const paired = wins + ties + losses;
  return {
    ratio: geometricMean(ratios),
    winRate: paired === 0 ? Number.NaN : wins / paired,
    wins,
    ties,
    losses,
  };
}

/**
 * Paired comparison of candidate vs baseline window scores (same window
 * order).  Ratios are geometric means of per-window ratios; wins count
 * strictly lower metric values.
 */
export function compareGiftEvalScores(
  candidate: readonly GiftEvalWindowScores[],
  baseline: readonly GiftEvalWindowScores[],
): GiftEvalComparison {
  if (!Array.isArray(candidate) || !Array.isArray(baseline)) {
    throw new ConfigValidationError('candidate and baseline scores must be arrays.');
  }
  if (candidate.length !== baseline.length) {
    throw new ConfigValidationError(
      `candidate (${candidate.length}) and baseline (${baseline.length}) must have the same length.`,
    );
  }
  const mae = pairedMetricComparison(candidate, baseline, 'mae');
  const mase = pairedMetricComparison(candidate, baseline, 'mase');
  const wql = pairedMetricComparison(candidate, baseline, 'wql');
  let pairs = 0;
  for (let i = 0; i < candidate.length; i++) {
    if (Number.isFinite(candidate[i]!.mae) && Number.isFinite(baseline[i]!.mae)) pairs += 1;
  }
  return {
    windows: pairs,
    maeRatio: mae.ratio,
    maseRatio: mase.ratio,
    wqlRatio: wql.ratio,
    wqlWinRate: wql.winRate,
    maeWinRate: mae.winRate,
    wqlWins: wql.wins,
    wqlTies: wql.ties,
    wqlLosses: wql.losses,
    maeWins: mae.wins,
    maeTies: mae.ties,
    maeLosses: mae.losses,
  };
}

function lastFinite(history: readonly number[], fromIndex: number): number | null {
  for (let i = fromIndex; i >= 0; i--) {
    const value = history[i];
    if (Number.isFinite(value)) return value!;
  }
  return null;
}

/**
 * Classical baseline forecast for a GIFT-Eval window.
 *
 * `naive` repeats the last finite observation; `seasonal-naive` repeats the
 * last seasonal cycle, substituting the nearest finite observation when a
 * cycle entry is NaN.  Quantile paths collapse to the point forecast so the
 * result satisfies the {@link GiftEvalForecast} contract.
 */
export function giftEvalBaselineForecast(
  window: GiftEvalWindow,
  method: GiftEvalBaselineMethod,
): GiftEvalForecast {
  if (!window || !Array.isArray(window.future) || window.future.length === 0) {
    throw new ConfigValidationError('GIFT-Eval window must include a non-empty future array.');
  }
  if (method !== 'naive' && method !== 'seasonal-naive') {
    throw new ConfigValidationError(`Unknown GIFT-Eval baseline "${String(method)}".`);
  }
  const history = Array.isArray(window.history) ? window.history : [];
  const horizon = window.future.length;
  const fallback = lastFinite(history, history.length - 1) ?? 0;
  const point = new Array<number>(horizon);
  if (method === 'naive') {
    point.fill(fallback);
  } else {
    const period = Math.max(1, Math.floor(resolveSeasonality(window)));
    const cycle: number[] = new Array(period);
    for (let k = 0; k < period; k++) {
      const index = history.length - period + k;
      const value = index >= 0 ? lastFinite(history, index) : null;
      cycle[k] = value ?? fallback;
    }
    for (let h = 0; h < horizon; h++) {
      point[h] = cycle[h % period]!;
    }
  }
  const quantiles = Array.from({ length: HORIZON_QUANTILES }, () => point.slice());
  return { point, quantiles };
}

/**
 * Return the most recent `maxContext` observations as a Float32Array.
 */
export function truncateGiftEvalContext(
  history: readonly number[],
  maxContext: number,
): Float32Array {
  if (!Number.isInteger(maxContext) || maxContext < 1) {
    throw new ConfigValidationError(`maxContext must be a positive integer, got ${maxContext}.`);
  }
  if (!Array.isArray(history) || history.length === 0) return new Float32Array(0);
  const start = Math.max(0, history.length - maxContext);
  const out = new Float32Array(history.length - start);
  for (let i = start; i < history.length; i++) {
    // JSON rows use null for missing observations; keep them missing (NaN),
    // never zero, so the model sees the same gaps as GIFT-Eval.
    const value = history[i];
    out[i - start] = typeof value === 'number' ? value : Number.NaN;
  }
  return out;
}
