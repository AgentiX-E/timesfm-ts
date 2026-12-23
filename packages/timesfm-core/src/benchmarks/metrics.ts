/**
 * Metric implementations for the multivariate evaluation protocol.
 *
 * Formulas follow the upstream benchmark implementations:
 *   - fev-bench (`autogluon/fev` `src/fev/metrics.py`): scaled quantile loss
 *     (SQL), mean quantile loss (MQL) and MASE.
 *   - GIFT-Eval (`SalesforceAIResearch/gift-eval` / GluonTS `evaluate_model`
 *     conventions): MSE/MAE/MAPE/sMAPE/MASE/MSIS/NRMSE/ND and mean weighted
 *     sum quantile loss.
 *   - ProbTS (`microsoft/ProbTS` `probts/utils/evaluator.py`): ND, weighted
 *     ND, CRPS, NRMSE, MSE, MASE and their aggregate-sum variants.
 */

import { ConfigValidationError } from '../errors.js';
import { sampleQuantile } from '../multivariate/stats.js';
import type {
  BootstrapInterval,
  CanonicalEpisode,
  FevMetrics,
  GiftEvalMetrics,
  ProbtsCombinedMetrics,
  QuantileForecastValues,
} from './types.js';

/** Standard TimesFM quantile levels (indices 1..9 of `quantileForecast`). */
export const STANDARD_QUANTILE_LEVELS: readonly number[] = Object.freeze([
  0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
]);

/** Ordered GIFT-Eval metric column names. */
export const GIFT_EVAL_METRIC_COLUMNS: readonly string[] = Object.freeze([
  'eval_metrics/MSE[mean]',
  'eval_metrics/MSE[0.5]',
  'eval_metrics/MAE[0.5]',
  'eval_metrics/MASE[0.5]',
  'eval_metrics/MAPE[0.5]',
  'eval_metrics/sMAPE[0.5]',
  'eval_metrics/MSIS',
  'eval_metrics/RMSE[mean]',
  'eval_metrics/NRMSE[mean]',
  'eval_metrics/ND[0.5]',
  'eval_metrics/mean_weighted_sum_quantile_loss',
]);

/** Ordered GIFT-Eval CSV columns. */
export const GIFT_EVAL_RESULT_COLUMNS: readonly string[] = Object.freeze([
  'dataset',
  'model',
  ...GIFT_EVAL_METRIC_COLUMNS,
  'domain',
  'num_variates',
]);

/**
 * Seasonal period used by the GIFT-Eval leaderboard protocol.
 *
 * Mirrors `gluonts.time_feature.get_seasonality` (GluonTS 0.15.1), which the
 * official GIFT-Eval evaluation notebooks call for every dataset frequency:
 *
 * | Frequency           | Base period | Example                      |
 * | ------------------- | ----------- | ---------------------------- |
 * | `S` (seconds)       | 3600        | `10S` → 360                  |
 * | `T` / `min`         | 1440        | `15T` → 96, `10T` → 144      |
 * | `H` / `h` (hours)   | 24          | `H` → 24                     |
 * | `D` (days)          | 1           | `D` → 1 (leaderboard quirk)  |
 * | `W` (weeks)         | 1           | `W-WED` → 1                  |
 * | `M` / `ME` / `MS`   | 12          | `M` → 12                     |
 * | `Q` / `QE`          | 4           | `Q-DEC` → 4                  |
 * | `A` / `Y` / `YE`    | 1           | `A-DEC` → 1                  |
 * | `B` (business days) | 5           | `B` → 5                      |
 *
 * A leading multiplier divides the base period when it divides evenly
 * (e.g. `15T` → 1440 / 15 = 96); otherwise the function falls back to 1,
 * exactly like GluonTS. Note that the GIFT-Eval protocol uses 1 for daily
 * frequencies — this intentionally differs from a weekly (7) convention so
 * that MASE values are comparable with the published leaderboard.
 */
export function seasonalityFromFreq(freq: string | undefined): number {
  if (!freq) return 1;
  // Strip anchors such as "W-WED", "Q-DEC" or "A-DEC"; GluonTS only uses the
  // leading frequency token.
  const head = freq.trim().toUpperCase().split('-')[0]!;
  const match = /^(\d*)\s*([A-Z]+)$/.exec(head);
  if (!match) return 1;
  const multiple = match[1] ? Number(match[1]) : 1;
  const unit = match[2]!;
  const base: Record<string, number> = {
    S: 3600,
    T: 1440,
    MIN: 1440,
    H: 24,
    D: 1,
    W: 1,
    M: 12,
    ME: 12,
    MS: 12,
    Q: 4,
    QE: 4,
    A: 1,
    AS: 1,
    Y: 1,
    YE: 1,
    B: 5,
  };
  const basePeriod = base[unit] ?? 1;
  if (!Number.isInteger(multiple) || multiple < 1) return 1;
  if (basePeriod % multiple !== 0) return 1;
  return basePeriod / multiple;
}

/** Mean of finite values, ignoring NaN / Infinity (fev `_safemean`). */
export function safeMean(values: readonly number[]): number {
  let sum = 0;
  let count = 0;
  for (const value of values) {
    if (Number.isFinite(value)) {
      sum += value;
      count += 1;
    }
  }
  return count === 0 ? Number.NaN : sum / count;
}

/** Mean absolute historical seasonal difference; NaN when history is too short. */
export function absSeasonalError(series: readonly number[], seasonality: number): number {
  const period = Math.max(1, Math.floor(seasonality));
  if (series.length <= period) return Number.NaN;
  let total = 0;
  let count = 0;
  for (let t = period; t < series.length; t++) {
    const current = series[t]!;
    const previous = series[t - period]!;
    if (Number.isFinite(current) && Number.isFinite(previous)) {
      total += Math.abs(current - previous);
      count += 1;
    }
  }
  return count === 0 ? Number.NaN : total / count;
}

/** Pinball loss with factor 2 (fev `_quantile_loss`). */
export function quantileLoss(actual: number, forecast: number, level: number): number {
  const indicator = actual <= forecast ? 1 : 0;
  return 2 * Math.abs((actual - forecast) * (indicator - level));
}

/** MASE for a single variate (returns NaN when seasonal scale is undefined). */
export function masePerVariate(
  actual: readonly number[],
  forecast: readonly number[],
  past: readonly number[],
  seasonality: number,
  epsilon = 0,
): number {
  if (actual.length !== forecast.length) {
    throw new ConfigValidationError('actual and forecast must have the same length.');
  }
  const seasonal = absSeasonalError(past, seasonality);
  if (!Number.isFinite(seasonal)) return Number.NaN;
  const scale = Math.max(seasonal, epsilon);
  if (scale === 0) return Number.NaN;
  const scaled: number[] = [];
  for (let h = 0; h < actual.length; h++) {
    const diff = Math.abs(actual[h]! - forecast[h]!);
    scaled.push(Number.isFinite(diff) ? diff / scale : Number.NaN);
  }
  return safeMean(scaled);
}

function validateForecastShapes(episode: CanonicalEpisode, forecast: QuantileForecastValues): void {
  const d = episode.variates.length;
  if (d === 0) {
    throw new ConfigValidationError('Episode must contain at least one variate.');
  }
  if (!Array.isArray(forecast.pointForecast) || forecast.pointForecast.length !== d) {
    throw new ConfigValidationError(
      `pointForecast must contain ${d} variates matching the episode.`,
    );
  }
  for (let v = 0; v < d; v++) {
    if (forecast.pointForecast[v]!.length !== episode.horizon) {
      throw new ConfigValidationError(
        `pointForecast variate ${v} length must equal horizon ${episode.horizon}.`,
      );
    }
  }
  if (!Array.isArray(forecast.quantileForecast) || forecast.quantileForecast.length !== d) {
    throw new ConfigValidationError(
      `quantileForecast must contain ${d} variates matching the episode.`,
    );
  }
  for (let v = 0; v < d; v++) {
    const quantiles = forecast.quantileForecast[v]!;
    if (!Array.isArray(quantiles) || quantiles.length < 10) {
      throw new ConfigValidationError(
        `quantileForecast variate ${v} must contain 10 quantile paths (mean + q10..q90).`,
      );
    }
    for (let q = 0; q < 10; q++) {
      if (quantiles[q]!.length !== episode.horizon) {
        throw new ConfigValidationError(
          `quantileForecast variate ${v} quantile ${q} length must equal horizon ${episode.horizon}.`,
        );
      }
    }
  }
}

/**
 * fev-bench protocol metrics for one canonical episode.
 *
 * `SQL` is the seasonal-error-scaled mean quantile loss over q10..q90,
 * `MQL` the unscaled mean quantile loss, and `MASE` the seasonal-naive scaled
 * MAE of the point (median) forecast.
 */
export function fevMetrics(
  episode: CanonicalEpisode,
  forecast: QuantileForecastValues,
): FevMetrics {
  validateForecastShapes(episode, forecast);
  const d = episode.variates.length;
  const maseValues: number[] = [];
  const sqlValues: number[] = [];
  const mqlValues: number[] = [];

  for (let v = 0; v < d; v++) {
    const actual = episode.future[v]!;
    const median = forecast.pointForecast[v]!;
    const past = episode.history[v]!;
    maseValues.push(masePerVariate(actual, median, past, episode.seasonality, 0));

    const seasonal = absSeasonalError(past, episode.seasonality);
    const scaledByLevel: number[] = [];
    const unscaled: number[] = [];
    for (let qi = 0; qi < STANDARD_QUANTILE_LEVELS.length; qi++) {
      const level = STANDARD_QUANTILE_LEVELS[qi]!;
      const predicted = forecast.quantileForecast[v]![qi + 1]!;
      const losses: number[] = [];
      for (let h = 0; h < episode.horizon; h++) {
        const loss = quantileLoss(actual[h]!, predicted[h]!, level);
        losses.push(loss);
        unscaled.push(loss);
        if (Number.isFinite(seasonal) && seasonal > 0) {
          scaledByLevel.push(loss / seasonal);
        }
      }
    }
    sqlValues.push(safeMean(scaledByLevel));
    mqlValues.push(safeMean(unscaled));
  }

  return {
    MASE: safeMean(maseValues),
    SQL: safeMean(sqlValues),
    MQL: safeMean(mqlValues),
  };
}

function sampleQuantilesFromJoint(
  samples: readonly (readonly Float32Array[])[],
  variate: number,
  horizon: number,
  level: number,
): number[] {
  const values: number[] = [];
  for (let h = 0; h < horizon; h++) {
    const column = new Array<number>(samples.length);
    for (let s = 0; s < samples.length; s++) column[s] = samples[s]![variate]![h]!;
    values.push(sampleQuantile(column, level));
  }
  return values;
}

/**
 * GIFT-Eval protocol metrics for one canonical episode.
 *
 * Aggregation follows `axis=None`: MSE/MAE/MAPE/sMAPE/ND/NRMSE are pooled
 * across all variates and horizon steps; scale-dependent metrics (MASE, MSIS)
 * are computed per variate and averaged. `MSIS` uses the central 95% interval
 * (`alpha = 0.05`) and requires joint samples (NaN when omitted). For
 * leaderboard submission the official `gluonts.evaluate_model` harness
 * remains authoritative.
 */
export function giftEvalMetrics(
  episode: CanonicalEpisode,
  forecast: QuantileForecastValues,
  samples?: readonly (readonly Float32Array[])[],
): GiftEvalMetrics {
  validateForecastShapes(episode, forecast);
  const d = episode.variates.length;
  let sumSquaredMean = 0;
  let sumSquaredMedian = 0;
  let sumAbsMedian = 0;
  let totalAbsTarget = 0;
  let count = 0;
  const ratios: number[] = [];
  const symmetric: number[] = [];
  const maseMedian: number[] = [];
  const msisValues: number[] = [];
  const mwql: number[] = [];

  for (let v = 0; v < d; v++) {
    const actual = episode.future[v]!;
    const median = forecast.pointForecast[v]!;
    const mean = forecast.quantileForecast[v]![0]!;
    const past = episode.history[v]!;

    let variateAbsTarget = 0;
    for (let h = 0; h < episode.horizon; h++) {
      const y = actual[h]!;
      const m = median[h]!;
      const meanPred = mean[h]!;
      sumSquaredMean += (y - meanPred) ** 2;
      sumSquaredMedian += (y - m) ** 2;
      sumAbsMedian += Math.abs(y - m);
      totalAbsTarget += Math.abs(y);
      variateAbsTarget += Math.abs(y);
      count += 1;
      if (y !== 0) ratios.push(Math.abs(y - m) / Math.abs(y));
      const denom = Math.abs(y) + Math.abs(m);
      symmetric.push(denom === 0 ? 0 : (2 * Math.abs(y - m)) / denom);
    }
    maseMedian.push(masePerVariate(actual, median, past, episode.seasonality, 0));

    const weightedLevels: number[] = [];
    for (let qi = 0; qi < STANDARD_QUANTILE_LEVELS.length; qi++) {
      const level = STANDARD_QUANTILE_LEVELS[qi]!;
      const predicted = forecast.quantileForecast[v]![qi + 1]!;
      let lossSum = 0;
      for (let h = 0; h < episode.horizon; h++) {
        lossSum += quantileLoss(actual[h]!, predicted[h]!, level);
      }
      weightedLevels.push(variateAbsTarget > 0 ? lossSum / variateAbsTarget : Number.NaN);
    }
    mwql.push(safeMean(weightedLevels));

    if (samples && samples.length > 0) {
      const seasonal = absSeasonalError(past, episode.seasonality);
      const alpha = 0.05;
      const lower = sampleQuantilesFromJoint(samples, v, episode.horizon, alpha / 2);
      const upper = sampleQuantilesFromJoint(samples, v, episode.horizon, 1 - alpha / 2);
      const intervalScores: number[] = [];
      for (let h = 0; h < episode.horizon; h++) {
        const y = actual[h]!;
        const lo = lower[h]!;
        const hi = upper[h]!;
        let score = hi - lo;
        if (y < lo) score += (2 / alpha) * (lo - y);
        else if (y > hi) score += (2 / alpha) * (y - hi);
        intervalScores.push(score);
      }
      const meanScore = safeMean(intervalScores);
      msisValues.push(
        Number.isFinite(seasonal) && seasonal > 0 ? meanScore / seasonal : Number.NaN,
      );
    } else {
      msisValues.push(Number.NaN);
    }
  }

  const mseMean = sumSquaredMean / count;
  const mseMedian = sumSquaredMedian / count;
  const mae = sumAbsMedian / count;
  const rmse = Math.sqrt(mseMean);
  const meanAbsTarget = totalAbsTarget / count;

  return {
    'MSE[mean]': mseMean,
    'MSE[0.5]': mseMedian,
    'MAE[0.5]': mae,
    'MASE[0.5]': safeMean(maseMedian),
    'MAPE[0.5]': safeMean(ratios),
    'sMAPE[0.5]': safeMean(symmetric),
    MSIS: safeMean(msisValues),
    'RMSE[mean]': rmse,
    'NRMSE[mean]': meanAbsTarget > 0 ? rmse / meanAbsTarget : Number.NaN,
    'ND[0.5]': totalAbsTarget > 0 ? sumAbsMedian / totalAbsTarget : Number.NaN,
    mean_weighted_sum_quantile_loss: safeMean(mwql),
  };
}

/** Build one GIFT-Eval `all_results.csv` row with official column ordering. */
export function giftEvalResultRow(
  dataset: string,
  model: string,
  domain: string,
  numVariates: number,
  metrics: GiftEvalMetrics,
): Record<string, string | number> {
  const row: Record<string, string | number> = { dataset, model };
  const entries: Array<[string, number]> = [
    ['MSE[mean]', metrics['MSE[mean]']],
    ['MSE[0.5]', metrics['MSE[0.5]']],
    ['MAE[0.5]', metrics['MAE[0.5]']],
    ['MASE[0.5]', metrics['MASE[0.5]']],
    ['MAPE[0.5]', metrics['MAPE[0.5]']],
    ['sMAPE[0.5]', metrics['sMAPE[0.5]']],
    ['MSIS', metrics.MSIS],
    ['RMSE[mean]', metrics['RMSE[mean]']],
    ['NRMSE[mean]', metrics['NRMSE[mean]']],
    ['ND[0.5]', metrics['ND[0.5]']],
    ['mean_weighted_sum_quantile_loss', metrics.mean_weighted_sum_quantile_loss],
  ];
  for (const [name, value] of entries) {
    row[`eval_metrics/${name}`] = value;
  }
  row.domain = domain;
  row.num_variates = numVariates;
  return row;
}

function csvEscape(value: string | number): string {
  const text = String(value);
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

/** Serialize GIFT-Eval result rows into CSV with exact official header order. */
export function formatGiftEvalCsv(rows: readonly Record<string, string | number>[]): string {
  const lines = [GIFT_EVAL_RESULT_COLUMNS.join(',')];
  for (const row of rows) {
    lines.push(GIFT_EVAL_RESULT_COLUMNS.map((column) => csvEscape(row[column] ?? '')).join(','));
  }
  return `${lines.join('\n')}\n`;
}

interface ProbtsSequenceInput {
  truth: number[][];
  samples: readonly (readonly Float32Array[])[];
  history: number[][];
  seasonality: number;
  lossWeights?: readonly number[];
}

interface ProbtsSequenceOutput {
  ND: number;
  weighted_ND: number;
  CRPS: number;
  NRMSE: number;
  MSE: number;
  MASE: number;
}

function probtsSequenceMetrics(input: ProbtsSequenceInput): ProbtsSequenceOutput {
  const { truth, samples, history, seasonality, lossWeights } = input;
  const d = truth.length;
  const horizon = truth[0]!.length;

  const meanForecast: number[][] = [];
  const medianForecast: number[][] = [];
  for (let v = 0; v < d; v++) {
    const meanRow = new Array<number>(horizon);
    const medianRow = new Array<number>(horizon);
    for (let h = 0; h < horizon; h++) {
      const column = new Array<number>(samples.length);
      let sum = 0;
      for (let s = 0; s < samples.length; s++) {
        const value = samples[s]![v]![h]!;
        column[s] = value;
        sum += value;
      }
      meanRow[h] = sum / samples.length;
      medianRow[h] = sampleQuantile(column, 0.5);
    }
    meanForecast.push(meanRow);
    medianForecast.push(medianRow);
  }

  let squaredError = 0;
  let absError = 0;
  let targetAbsSum = 0;
  let targetAbsMean = 0;
  let weightedError = 0;
  let count = 0;
  for (let v = 0; v < d; v++) {
    const weight = lossWeights?.[v] ?? 1;
    for (let h = 0; h < horizon; h++) {
      const y = truth[v]![h]!;
      const mean = meanForecast[v]![h]!;
      const median = medianForecast[v]![h]!;
      squaredError += (y - mean) ** 2;
      absError += Math.abs(y - median);
      targetAbsSum += Math.abs(y);
      targetAbsMean += Math.abs(y);
      weightedError += weight * Math.abs(y - mean);
      count += 1;
    }
  }
  const mse = squaredError / count;
  const rmse = Math.sqrt(mse);
  const meanAbsTarget = targetAbsMean / count;
  const nd = targetAbsSum > 0 ? absError / targetAbsSum : Number.NaN;
  const weightedNd =
    lossWeights !== undefined ? (targetAbsSum > 0 ? weightedError / targetAbsSum : Number.NaN) : nd;

  // Quantile-based CRPS: mean over q10..q90 of sum QL / sum |y|.
  let crpsTotal = 0;
  for (const level of STANDARD_QUANTILE_LEVELS) {
    let levelLoss = 0;
    for (let v = 0; v < d; v++) {
      for (let h = 0; h < horizon; h++) {
        const column = new Array<number>(samples.length);
        for (let s = 0; s < samples.length; s++) column[s] = samples[s]![v]![h]!;
        const predicted = sampleQuantile(column, level);
        levelLoss += quantileLoss(truth[v]![h]!, predicted, level);
      }
    }
    crpsTotal += targetAbsSum > 0 ? levelLoss / targetAbsSum : Number.NaN;
  }
  const crps = crpsTotal / STANDARD_QUANTILE_LEVELS.length;

  const maseByVariate: number[] = [];
  for (let v = 0; v < d; v++) {
    const past = history[v]!;
    const period = seasonality < past.length ? Math.max(1, Math.floor(seasonality)) : 1;
    const seasonalError = absSeasonalError(past, period);
    const diff = safeMean(
      Array.from({ length: horizon }, (_, h) => Math.abs(truth[v]![h]! - medianForecast[v]![h]!)),
    );
    maseByVariate.push(
      Number.isFinite(seasonalError) && seasonalError > 0 ? diff / seasonalError : 0,
    );
  }

  return {
    ND: nd,
    weighted_ND: weightedNd,
    CRPS: crps,
    NRMSE: meanAbsTarget > 0 ? rmse / meanAbsTarget : Number.NaN,
    MSE: mse,
    MASE: safeMean(maseByVariate),
  };
}

/**
 * ProbTS protocol metrics with per-series and aggregate-sum (`-Sum`) columns.
 *
 * `samples[sample][variate][horizon]` matches the joint sampler output.
 */
export function probtsCombinedMetrics(
  episode: CanonicalEpisode,
  samples: readonly (readonly Float32Array[])[],
  options: { lossWeights?: readonly number[] } = {},
): ProbtsCombinedMetrics {
  const d = episode.variates.length;
  if (samples.length === 0) {
    throw new ConfigValidationError('samples must contain at least one sample path.');
  }
  for (const sample of samples) {
    if (sample.length !== d) {
      throw new ConfigValidationError(
        `Each sample must contain ${d} variates matching the episode.`,
      );
    }
    for (let v = 0; v < d; v++) {
      if (sample[v]!.length !== episode.horizon) {
        throw new ConfigValidationError(
          `Each sample series must match horizon ${episode.horizon}.`,
        );
      }
    }
  }
  if (options.lossWeights && options.lossWeights.length !== d) {
    throw new ConfigValidationError(
      `lossWeights must have length ${d}, got ${options.lossWeights.length}.`,
    );
  }

  const base = probtsSequenceMetrics({
    truth: episode.future,
    samples,
    history: episode.history,
    seasonality: episode.seasonality,
    lossWeights: options.lossWeights,
  });

  const horizon = episode.horizon;
  const summedTruth: number[][] = [
    Array.from({ length: horizon }, (_, h) => {
      let total = 0;
      for (let v = 0; v < d; v++) total += episode.future[v]![h]!;
      return total;
    }),
  ];
  const summedSamples = samples.map((sample) => {
    const series = new Float32Array(horizon);
    for (let h = 0; h < horizon; h++) {
      let total = 0;
      for (let v = 0; v < d; v++) total += sample[v]![h]!;
      series[h] = total;
    }
    return [series];
  });
  const summedHistory: number[][] = [
    Array.from({ length: episode.history[0]!.length }, (_, t) => {
      let total = 0;
      for (let v = 0; v < d; v++) total += episode.history[v]![t]!;
      return total;
    }),
  ];
  const summed = probtsSequenceMetrics({
    truth: summedTruth,
    samples: summedSamples,
    history: summedHistory,
    seasonality: episode.seasonality,
  });

  return {
    ND: base.ND,
    weighted_ND: base.weighted_ND,
    CRPS: base.CRPS,
    NRMSE: base.NRMSE,
    MSE: base.MSE,
    MASE: base.MASE,
    'ND-Sum': summed.ND,
    'weighted_ND-Sum': summed.weighted_ND,
    'CRPS-Sum': summed.CRPS,
    'NRMSE-Sum': summed.NRMSE,
    'MSE-Sum': summed.MSE,
  };
}

/**
 * Deterministic percentile bootstrap confidence interval for the mean.
 *
 * Returns `null` for an empty sample. Uses a mulberry32 PRNG seeded by
 * `seed` so repeated runs produce identical intervals.
 */
export function bootstrapCI(
  values: readonly number[],
  options: { resamples?: number; confidence?: number; seed?: number } = {},
): BootstrapInterval | null {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return null;
  const resamples = options.resamples ?? 1000;
  const confidence = options.confidence ?? 0.95;
  const seed = options.seed ?? 12345;
  if (!Number.isInteger(resamples) || resamples < 1) {
    throw new ConfigValidationError(`resamples must be a positive integer, got ${resamples}.`);
  }
  if (!Number.isFinite(confidence) || !(confidence > 0 && confidence < 1)) {
    throw new ConfigValidationError(`confidence must lie in (0, 1), got ${confidence}.`);
  }
  let state = seed >>> 0;
  const next = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const means = new Array<number>(resamples);
  for (let b = 0; b < resamples; b++) {
    let sum = 0;
    for (let i = 0; i < finite.length; i++) {
      const index = Math.floor(next() * finite.length);
      sum += finite[index]!;
    }
    means[b] = sum / finite.length;
  }
  means.sort((a, b) => a - b);
  const alpha = (1 - confidence) / 2;
  const percentile = (p: number): number => {
    const pos = p * (means.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    const weight = pos - lo;
    return means[lo]! + weight * (means[hi]! - means[lo]!);
  };
  const originalMean = finite.reduce((sum, value) => sum + value, 0) / finite.length;
  return {
    mean: originalMean,
    lower: percentile(alpha),
    upper: percentile(1 - alpha),
    confidence,
    resamples,
  };
}
