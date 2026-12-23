/**
 * Rolling-origin accuracy suite for univariate forecasting.
 *
 * Wraps the GIFT-Eval metric definitions in a reusable evaluation harness that
 * scores a forecaster against classical baselines (naive, seasonal naive and
 * constant mean) on strictly causal windows generated from raw series.  Every
 * method is evaluated on the exact same episodes and metric code path, so the
 * resulting ratios (scaled MAE, weighted quantile loss ratio) are directly
 * comparable across backends and runs.
 */

import { ConfigValidationError } from '../errors.js';
import { resolveCutoffs } from './loaders.js';
import { giftEvalMetrics, safeMean, STANDARD_QUANTILE_LEVELS } from './metrics.js';
import type {
  CanonicalEpisode,
  GiftEvalMetrics,
  QuantileForecastValues,
  WindowConfig,
} from './types.js';

/** Baseline methods evaluated alongside the model. */
export type AccuracyBaseline = 'naive' | 'seasonal-naive' | 'mean';

/** Default baselines, ordered from least to most informed. */
export const ACCURACY_BASELINES: readonly AccuracyBaseline[] = Object.freeze([
  'naive',
  'seasonal-naive',
  'mean',
]);

/** A named univariate series to evaluate. */
export interface AccuracySeries {
  /** Stable identifier used in episode ids and reports. */
  id: string;
  /** Observations in chronological order; must be finite. */
  series: readonly number[];
}

/** Options for {@link buildAccuracyEpisodes} and {@link evaluateAccuracySuite}. */
export interface AccuracySuiteOptions extends Omit<WindowConfig, 'horizon'> {
  /** Forecast horizon in steps (required). */
  horizon: number;
  /** Frequency alias used to derive seasonality when `seasonality` is omitted. */
  frequency?: string;
  /** Seasonal period for seasonal-naive residuals and MASE scaling. Default `1`. */
  seasonality?: number;
  /** Keep only the most recent N cutoffs per series. */
  maxWindows?: number;
  /** Baselines to score. Defaults to {@link ACCURACY_BASELINES}. */
  baselines?: readonly AccuracyBaseline[];
}

/** Minimal forecaster interface needed by the accuracy suite. */
export interface AccuracyForecaster {
  forecast(
    horizon: number,
    inputs: Float32Array[],
  ): Promise<{
    pointForecast: Float32Array[];
    quantileForecast: Float32Array[][];
  }>;
}

/** Point and probabilistic scores for one episode. */
export interface AccuracyScores {
  mae: number;
  rmse: number;
  mase: number;
  wql: number;
  coverage80: number;
}

/** One scored row (episode × method). */
export interface AccuracyRow {
  episodeId: string;
  seriesId: string;
  cutoff: number;
  method: 'model' | AccuracyBaseline;
  scores: AccuracyScores;
}

/** Aggregated scores for one method across evaluated episodes. */
export interface AccuracyMethodSummary {
  episodes: number;
  mae: number;
  rmse: number;
  mase: number;
  wql: number;
  coverage80: number;
}

/** Method ratios: model score divided by baseline score (lower is better). */
export interface AccuracyRatios {
  mae_vs_naive: number;
  mae_vs_seasonal_naive: number;
  mae_vs_mean: number;
  wql_vs_naive: number;
  wql_vs_seasonal_naive: number;
  wql_vs_mean: number;
}

/** Full accuracy suite result. */
export interface AccuracySuiteSummary {
  episodes: number;
  horizon: number;
  seasonality: number;
  methods: {
    model: AccuracyMethodSummary;
    naive?: AccuracyMethodSummary;
    'seasonal-naive'?: AccuracyMethodSummary;
    mean?: AccuracyMethodSummary;
  };
  ratios: AccuracyRatios;
  rows: AccuracyRow[];
}

function assertPositiveInteger(value: unknown, name: string): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
    throw new ConfigValidationError(`${name} must be a positive integer, got ${String(value)}.`);
  }
  return value;
}

function meanOf(values: readonly number[]): number {
  let sum = 0;
  for (const value of values) sum += value;
  return sum / values.length;
}

/** Linear-interpolation empirical quantile on an ascending sorted array. */
function sortedQuantile(sorted: readonly number[], level: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0]!;
  const position = (sorted.length - 1) * level;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const weight = position - lower;
  return sorted[lower]! * (1 - weight) + sorted[upper]! * weight;
}

/**
 * Build strictly causal rolling-origin episodes from raw series.
 *
 * Uses {@link resolveCutoffs} for cutoff generation so windowing semantics are
 * identical to the dataset protocol loaders.
 */
export function buildAccuracyEpisodes(
  seriesList: readonly AccuracySeries[],
  options: AccuracySuiteOptions,
): CanonicalEpisode[] {
  if (!Array.isArray(seriesList) || seriesList.length === 0) {
    throw new ConfigValidationError('seriesList must contain at least one series.');
  }
  const horizon = assertPositiveInteger(options.horizon, 'horizon');
  const seasonality =
    options.seasonality === undefined
      ? 1
      : assertPositiveInteger(options.seasonality, 'seasonality');
  if (options.maxWindows !== undefined) {
    assertPositiveInteger(options.maxWindows, 'maxWindows');
  }
  const frequency = options.frequency ?? 'D';

  const episodes: CanonicalEpisode[] = [];
  for (const input of seriesList) {
    if (!input || typeof input.id !== 'string' || input.id.length === 0) {
      throw new ConfigValidationError('Each series must have a non-empty string id.');
    }
    if (!Array.isArray(input.series) || input.series.length === 0) {
      throw new ConfigValidationError(`Series "${input.id}" must be a non-empty array.`);
    }
    for (let t = 0; t < input.series.length; t++) {
      if (!Number.isFinite(input.series[t])) {
        throw new ConfigValidationError(
          `Series "${input.id}" contains a non-finite value at index ${t}.`,
        );
      }
    }
    const { cutoffs } = resolveCutoffs(input.series.length, { ...options, horizon });
    const selected =
      options.maxWindows === undefined ? cutoffs : cutoffs.slice(-options.maxWindows);
    for (const cutoff of selected) {
      const maxContext = options.max_context_length;
      const contextStart = maxContext === undefined ? 0 : Math.max(0, cutoff - maxContext);
      episodes.push({
        id: `${input.id}@${cutoff}`,
        benchmark: 'rolling-origin',
        frequency,
        seasonality,
        horizon,
        variates: [input.id],
        history: [input.series.slice(contextStart, cutoff)],
        future: [input.series.slice(cutoff, cutoff + horizon)],
        metadata: { cutoff, series_id: input.id },
      });
    }
  }
  return episodes;
}

/**
 * Build classical baseline forecasts as quantile paths.
 *
 * Point forecasts follow the baseline definition (last value, seasonal value
 * or in-sample mean).  Quantile bands are the empirical quantiles of the
 * baseline's one-step in-sample residuals added to the point forecast, which
 * gives every baseline a calibrated spread without leakage from the future.
 */
export function baselineForecast(
  history: readonly number[],
  horizon: number,
  baseline: AccuracyBaseline,
  seasonality = 1,
): QuantileForecastValues {
  const h = assertPositiveInteger(horizon, 'horizon');
  const period = assertPositiveInteger(seasonality, 'seasonality');
  if (!Array.isArray(history) || history.length === 0) {
    throw new ConfigValidationError('history must be a non-empty array.');
  }
  for (let t = 0; t < history.length; t++) {
    if (!Number.isFinite(history[t])) {
      throw new ConfigValidationError(`history contains a non-finite value at index ${t}.`);
    }
  }
  const n = history.length;
  let point: number;
  const residuals: number[] = [];
  switch (baseline) {
    case 'naive':
      point = history[n - 1]!;
      for (let t = 1; t < n; t++) residuals.push(history[t]! - history[t - 1]!);
      break;
    case 'seasonal-naive': {
      const lag = Math.min(period, n);
      point = history[n - lag]!;
      for (let t = lag; t < n; t++) residuals.push(history[t]! - history[t - lag]!);
      break;
    }
    case 'mean': {
      point = meanOf(history);
      for (let t = 0; t < n; t++) residuals.push(history[t]! - point);
      break;
    }
    default:
      throw new ConfigValidationError(`Unknown baseline "${String(baseline)}".`);
  }
  residuals.sort((a, b) => a - b);
  const offset = residuals.length === 0 ? 0 : meanOf(residuals);
  const pointForecast = [new Array<number>(h).fill(point)];
  const quantileForecast: number[][][] = [[new Array<number>(h).fill(point + offset)]];
  for (const level of STANDARD_QUANTILE_LEVELS) {
    const q = point + sortedQuantile(residuals, level);
    quantileForecast[0]!.push(new Array<number>(h).fill(q));
  }
  return { pointForecast, quantileForecast };
}

/**
 * Score a quantile forecast against an episode using GIFT-Eval metrics plus
 * the empirical coverage of the 80% interval (q10..q90).
 */
export function scoreAccuracyForecast(
  episode: CanonicalEpisode,
  values: QuantileForecastValues,
): AccuracyScores {
  let covered = 0;
  let total = 0;
  for (let v = 0; v < episode.variates.length; v++) {
    const lower = values.quantileForecast[v]?.[1];
    const upper = values.quantileForecast[v]?.[9];
    if (!lower || !upper) {
      throw new ConfigValidationError('quantileForecast must contain q10..q90 paths.');
    }
    const actual = episode.future[v]!;
    for (let step = 0; step < episode.horizon; step++) {
      const y = actual[step]!;
      total += 1;
      if (y >= lower[step]! && y <= upper[step]!) covered += 1;
    }
  }
  const gift: GiftEvalMetrics = giftEvalMetrics(episode, values);
  return {
    mae: gift['MAE[0.5]'],
    rmse: gift['RMSE[mean]'],
    mase: gift['MASE[0.5]'],
    wql: gift.mean_weighted_sum_quantile_loss,
    coverage80: covered / total,
  };
}

/** Convert a model forecast output into protocol forecast values. */
export function toAccuracyForecastValues(output: {
  pointForecast: Float32Array[];
  quantileForecast: Float32Array[][];
}): QuantileForecastValues {
  const pointForecast = output.pointForecast.map((series) => Array.from(series));
  const quantileForecast = output.quantileForecast.map((variates) =>
    variates.map((path) => Array.from(path)),
  );
  return { pointForecast, quantileForecast };
}

function summarizeRows(rows: readonly AccuracyRow[], method: string): AccuracyMethodSummary {
  const selected = rows.filter((row) => row.method === method);
  return {
    episodes: selected.length,
    mae: safeMean(selected.map((row) => row.scores.mae)),
    rmse: safeMean(selected.map((row) => row.scores.rmse)),
    mase: safeMean(selected.map((row) => row.scores.mase)),
    wql: safeMean(selected.map((row) => row.scores.wql)),
    coverage80: safeMean(selected.map((row) => row.scores.coverage80)),
  };
}

function safeRatio(numerator: number, denominator: number): number {
  if (!Number.isFinite(numerator) || !Number.isFinite(denominator) || denominator <= 0) {
    return Number.NaN;
  }
  return numerator / denominator;
}

/**
 * Evaluate a forecaster and the requested baselines on shared rolling-origin
 * episodes.  Model forecasts are computed per episode; every method is scored
 * with {@link scoreAccuracyForecast}.
 */
export async function evaluateAccuracySuite(
  seriesList: readonly AccuracySeries[],
  forecaster: AccuracyForecaster,
  options: AccuracySuiteOptions,
): Promise<AccuracySuiteSummary> {
  const baselines = options.baselines ?? ACCURACY_BASELINES;
  if (baselines.length === 0) {
    throw new ConfigValidationError('baselines must contain at least one baseline name.');
  }
  for (const baseline of baselines) {
    if (!ACCURACY_BASELINES.includes(baseline)) {
      throw new ConfigValidationError(`Unknown baseline "${String(baseline)}".`);
    }
  }
  const episodes = buildAccuracyEpisodes(seriesList, options);
  const rows: AccuracyRow[] = [];

  for (const episode of episodes) {
    const history = episode.history[0]!;
    const output = await forecaster.forecast(episode.horizon, [Float32Array.from(history)]);
    const modelValues = toAccuracyForecastValues(output);
    // buildAccuracyEpisodes always populates both metadata fields.
    const meta = episode.metadata as { cutoff: number; series_id: string };
    const base = {
      episodeId: episode.id,
      seriesId: meta.series_id,
      cutoff: meta.cutoff,
    };
    rows.push({
      ...base,
      method: 'model',
      scores: scoreAccuracyForecast(episode, modelValues),
    });
    for (const baseline of baselines) {
      const values = baselineForecast(history, episode.horizon, baseline, episode.seasonality);
      rows.push({
        ...base,
        method: baseline,
        scores: scoreAccuracyForecast(episode, values),
      });
    }
  }

  const model = summarizeRows(rows, 'model');
  const methods: AccuracySuiteSummary['methods'] = { model };
  for (const baseline of baselines) {
    methods[baseline] = summarizeRows(rows, baseline);
  }
  const naive = methods.naive;
  const seasonalNaive = methods['seasonal-naive'];
  const mean = methods.mean;
  const ratios: AccuracyRatios = {
    mae_vs_naive: safeRatio(model.mae, naive?.mae ?? Number.NaN),
    mae_vs_seasonal_naive: safeRatio(model.mae, seasonalNaive?.mae ?? Number.NaN),
    mae_vs_mean: safeRatio(model.mae, mean?.mae ?? Number.NaN),
    wql_vs_naive: safeRatio(model.wql, naive?.wql ?? Number.NaN),
    wql_vs_seasonal_naive: safeRatio(model.wql, seasonalNaive?.wql ?? Number.NaN),
    wql_vs_mean: safeRatio(model.wql, mean?.wql ?? Number.NaN),
  };

  return {
    episodes: episodes.length,
    horizon: options.horizon,
    seasonality:
      options.seasonality === undefined
        ? 1
        : assertPositiveInteger(options.seasonality, 'seasonality'),
    methods,
    ratios,
    rows,
  };
}
