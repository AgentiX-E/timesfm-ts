/**
 * Label-free learned routing for multi-model forecast orchestration.
 *
 * The module provides a dependency-free, deterministic linear router:
 *
 *   - {@link extractRouterFeatures} turns a series history and the point
 *     forecasts of the candidate models into a fixed-length feature vector
 *     (series/regime statistics, forecast agreement and validation-evidence
 *     summaries).  The features never touch the forecast target.
 *   - {@link fitLearnedRouter} fits one ridge regression per candidate model
 *     on log losses relative to the per-window median loss, then predicts a
 *     relative loss for each model.  The closed-form solve keeps training
 *     deterministic and fast on CPU.
 *   - {@link LearnedRouterModel} exposes `predict`, `choose`, `weights` and
 *     JSON serialization so a fitted router can be stored and re-used.
 *
 * Hosts can train the router on their own rolling-origin backtests via
 * `buildLearnedRouterSamples` (in `orchestration.ts`) and inject the
 * {@link LearnedRouterAdvisor} through the generic `ForecastAdvisor`
 * contract.
 */

import { ConfigValidationError } from './errors.js';
import { seasonalityFromFreq } from './benchmarks/metrics.js';
import type { AdvisorMetric, MetricSummary } from './orchestration.js';

/** Number of non-group features emitted by {@link extractRouterFeatures}. */
const BASE_FEATURE_COUNT = 40;
/** Number of fixed group-evidence features plus three per candidate model. */
const GROUP_HEADER_FEATURES = 5;

/** Inputs required to build one router feature vector. */
export interface RouterFeatureInput {
  /** Observed history (may contain `null`/`NaN` gaps). */
  readonly history: readonly (number | null | undefined)[];
  /** Sampling frequency string (e.g. `D`, `15T`, `H`). */
  readonly frequency: string;
  /** Forecast horizon in steps. */
  readonly horizon: number;
  /** Candidate model names in deterministic order. */
  readonly modelNames: readonly string[];
  /** Point forecast per model (missing/failed models may be `null`). */
  readonly pointForecasts: Readonly<Record<string, readonly number[] | null | undefined>>;
  /** Aggregate validation metrics per model (label-free evidence). */
  readonly groupMetrics: Readonly<Record<string, MetricSummary>>;
  /** Metric used to rank the validation evidence. */
  readonly metric: AdvisorMetric;
}

const FREQ_SECONDS: Readonly<Record<string, number>> = {
  S: 1,
  '10S': 10,
  T: 60,
  '5T': 300,
  '10T': 600,
  '15T': 900,
  '30T': 1800,
  H: 3600,
  '6H': 21600,
  D: 86400,
  W: 604800,
  M: 2592000,
  MS: 2592000,
  Q: 7776000,
  QS: 7776000,
  Y: 31536000,
  YS: 31536000,
  A: 31536000,
};

/**
 * Feature-vector length for `modelCount` candidate models:
 * 40 series/regime/forecast-agreement features plus 5 group-evidence header
 * features and 3 group features per model (gap, rank, winner indicator).
 */
export function routerFeatureCount(modelCount: number): number {
  if (!Number.isInteger(modelCount) || modelCount < 1) {
    throw new ConfigValidationError(
      `modelCount must be a positive integer, got ${String(modelCount)}.`,
    );
  }
  return BASE_FEATURE_COUNT + GROUP_HEADER_FEATURES + 3 * modelCount;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function mean(values: readonly number[]): number {
  let sum = 0;
  for (const value of values) sum += value;
  return sum / values.length;
}

function populationStd(values: readonly number[]): number {
  const m = mean(values);
  let sum = 0;
  for (const value of values) {
    const delta = value - m;
    sum += delta * delta;
  }
  return Math.sqrt(sum / values.length);
}

function sampleStd(values: readonly number[]): number {
  const m = mean(values);
  let sum = 0;
  for (const value of values) {
    const delta = value - m;
    sum += delta * delta;
  }
  return Math.sqrt(sum / (values.length - 1));
}

function quantile(sorted: readonly number[], p: number): number {
  const position = (sorted.length - 1) * p;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const weight = position - lower;
  return sorted[lower]! * (1 - weight) + sorted[upper]! * weight;
}

function olsSlope(values: readonly number[]): number {
  const n = values.length;
  const xMean = (n - 1) / 2;
  const yMean = mean(values);
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - xMean;
    sxx += dx * dx;
    sxy += dx * (values[i]! - yMean);
  }
  return sxy / sxx;
}

function acf1(values: readonly number[]): number {
  const m = mean(values);
  const variance = mean(values.map((value) => (value - m) * (value - m)));
  if (!(variance > 1e-12)) return 0;
  let covariance = 0;
  for (let i = 1; i < values.length; i++) {
    covariance += (values[i]! - m) * (values[i - 1]! - m);
  }
  covariance /= values.length - 1;
  return Math.max(-1, Math.min(1, covariance / variance));
}

function maxDrawdown(values: readonly number[]): number {
  let peak = values[0]!;
  let drawdown = 0;
  for (const value of values) {
    if (value > peak) peak = value;
    const drop = peak - value;
    if (drop > drawdown) drawdown = drop;
  }
  return drawdown;
}

/** Two-sample Kolmogorov-Smirnov statistic between two finite samples. */
function ksStatistic(a: readonly number[], b: readonly number[]): number {
  const merged = [...a, ...b].sort((x, y) => x - y);
  const unique: number[] = [];
  for (const value of merged) {
    if (unique.length === 0 || unique[unique.length - 1] !== value) unique.push(value);
  }
  const countLE = (sorted: readonly number[], threshold: number): number => {
    let low = 0;
    let high = sorted.length;
    while (low < high) {
      const mid = (low + high) >> 1;
      if (sorted[mid]! <= threshold) low = mid + 1;
      else high = mid;
    }
    return low;
  };
  const sa = [...a].sort((x, y) => x - y);
  const sb = [...b].sort((x, y) => x - y);
  let best = 0;
  for (const value of unique) {
    const diff = Math.abs(countLE(sa, value) / sa.length - countLE(sb, value) / sb.length);
    if (diff > best) best = diff;
  }
  return best;
}

function tsStats(
  history: readonly (number | null | undefined)[],
  valid: readonly number[],
): number[] {
  const out = new Array<number>(18).fill(0);
  if (valid.length < 3) {
    out[17] = Math.log1p(history.length);
    return out;
  }
  const n = valid.length;
  const m = mean(valid);
  const std = sampleStd(valid);
  const sn = Math.max(std, 1e-8);
  out[0] = m;
  out[1] = std;
  out[2] = std / Math.max(Math.abs(m), 1e-8);
  const sorted = [...valid].sort((x, y) => x - y);
  out[3] = sorted[0]!;
  out[4] = sorted[n - 1]!;
  out[5] = out[4]! - out[3]!;
  out[6] = quantile(sorted, 0.75) - quantile(sorted, 0.25);
  let skew = 0;
  let kurtosis = 0;
  const centered = valid.map((value) => value - m);
  const variance = mean(centered.map((value) => value * value));
  for (const value of centered) {
    const z = value / sn;
    skew += z * z * z;
    kurtosis += z * z * z * z;
  }
  out[7] = skew / n;
  out[8] = kurtosis / n - 3;
  for (let index = 0; index < 3; index++) {
    const lag = [1, 5, 10][index]!;
    if (lag < n && variance > 1e-12) {
      let sum = 0;
      for (let i = lag; i < n; i++) sum += centered[i]! * centered[i - lag]!;
      sum /= n - lag;
      out[9 + index] = Math.max(-1, Math.min(1, sum / variance));
    }
  }
  out[12] = olsSlope(valid) / sn;
  const diffs: number[] = [];
  for (let i = 1; i < n; i++) diffs.push(valid[i]! - valid[i - 1]!);
  out[13] = populationStd(diffs);
  out[14] = mean(diffs.map((value) => Math.abs(value)));
  let signChanges = 0;
  const signs = centered.map((value) => Math.sign(value));
  for (let i = 1; i < signs.length; i++) {
    if (signs[i] !== signs[i - 1]) signChanges += 1;
  }
  out[15] = signChanges / Math.max(n - 1, 1);
  let turns = 0;
  for (let i = 1; i < diffs.length; i++) {
    if (diffs[i]! * diffs[i - 1]! < 0) turns += 1;
  }
  out[16] = turns / Math.max(n - 2, 1);
  out[17] = Math.log1p(history.length);
  return out;
}

function regimeShift(valid: readonly number[]): number[] {
  const out = new Array<number>(8).fill(0);
  const n = valid.length;
  if (n < 10) return out;
  const mid = Math.floor(n / 2);
  const h1 = valid.slice(0, mid);
  const h2 = valid.slice(mid);
  const gstd = Math.max(populationStd(valid), 1e-8);
  out[0] = Math.abs(mean(h2) - mean(h1)) / gstd;
  const s1 = Math.max(populationStd(h1), 1e-8);
  const s2 = Math.max(populationStd(h2), 1e-8);
  out[1] = s2 / s1;
  out[2] = Math.abs(olsSlope(h2) - olsSlope(h1)) / gstd;
  out[3] = Math.abs(acf1(h2) - acf1(h1));
  const segments = Math.min(8, Math.floor(n / 4));
  const size = Math.floor(n / segments);
  const means: number[] = [];
  for (let i = 0; i < segments; i++) {
    means.push(mean(valid.slice(i * size, (i + 1) * size)));
  }
  let jump = 0;
  for (let i = 1; i < means.length; i++) {
    const delta = Math.abs(means[i]! - means[i - 1]!);
    if (delta > jump) jump = delta;
  }
  out[4] = jump / gstd;
  out[5] = ksStatistic(h1, h2);
  out[6] = maxDrawdown(h2) / Math.max(maxDrawdown(h1), 1e-8);
  const energy = (values: readonly number[]): number => {
    let sum = 0;
    for (let i = 1; i < values.length; i++) {
      const delta = values[i]! - values[i - 1]!;
      sum += delta * delta;
    }
    return sum / (values.length - 1);
  };
  out[7] = energy(h2) / Math.max(energy(h1), 1e-8);
  return out;
}

function frequencySeconds(frequency: string): number {
  return FREQ_SECONDS[frequency.trim().toUpperCase()] ?? 86400;
}

function finiteForecast(forecast: readonly number[] | null | undefined): readonly number[] | null {
  if (!Array.isArray(forecast) || forecast.length === 0) return null;
  for (const value of forecast) {
    if (!isFiniteNumber(value)) return null;
  }
  return forecast;
}

function forecastAgreement(
  modelNames: readonly string[],
  pointForecasts: Readonly<Record<string, readonly number[] | null | undefined>>,
  historyMean: number,
  historyStd: number,
): number[] {
  const out = new Array<number>(6).fill(0);
  const normalized: number[][] = [];
  for (const name of modelNames) {
    const forecast = finiteForecast(pointForecasts[name]);
    if (!forecast) continue;
    normalized.push(forecast.map((value) => (value - historyMean) / historyStd));
  }
  if (normalized.length < 2) return out;
  const minLength = Math.min(...normalized.map((values) => values.length));
  const columns = Math.min(minLength, 4096);
  const matrix: number[][] = normalized.map((values) => values.slice(0, columns));
  const columnStd = (matrix_: number[][], column: number): number => {
    const values = matrix_.map((row) => row[column]!);
    return populationStd(values);
  };
  const fullDivergence = (matrix_: number[][]): number => {
    const length = matrix_[0]!.length;
    let sum = 0;
    for (let column = 0; column < length; column++) sum += columnStd(matrix_, column);
    return sum / Math.max(length, 1);
  };
  let resampled = matrix;
  if (columns > 40) {
    const step = Math.floor(columns / 40);
    resampled = matrix.map((row) => row.filter((_, index) => index % step === 0));
  }
  out[0] = fullDivergence(resampled);
  out[1] = fullDivergence(matrix);
  const ensembleMean: number[] = [];
  for (let column = 0; column < columns; column++) {
    let sum = 0;
    for (const row of matrix) sum += row[column]!;
    ensembleMean.push(sum / matrix.length);
  }
  out[2] = populationStd(ensembleMean);
  out[3] = populationStd(matrix.map((row) => mean(row)));
  out[4] = populationStd(matrix.map((row) => row[row.length - 1]!));
  out[5] = mean(matrix.map((row) => populationStd(row)));
  return out;
}

function groupFeatures(
  modelNames: readonly string[],
  groupMetrics: Readonly<Record<string, MetricSummary>>,
  metric: AdvisorMetric,
): number[] {
  const count = modelNames.length;
  const out = new Array<number>(GROUP_HEADER_FEATURES + 3 * count).fill(0);
  const scores = modelNames.map((name) => {
    const summary = groupMetrics[name];
    const value = summary ? summary[metric] : Number.NaN;
    return isFiniteNumber(value) ? value : Number.NaN;
  });
  const finiteIndices: number[] = [];
  for (let index = 0; index < count; index++) {
    if (Number.isFinite(scores[index])) finiteIndices.push(index);
  }
  if (finiteIndices.length === 0) return out;
  const finiteScores = finiteIndices.map((index) => scores[index]!);
  const best = Math.min(...finiteScores);
  let bestIndex = -1;
  for (const index of finiteIndices) {
    if (scores[index] === best) {
      bestIndex = index;
      break;
    }
  }
  const sortedScores = [...finiteScores].sort((a, b) => a - b);
  const secondGap = sortedScores.length > 1 ? sortedScores[1]! - sortedScores[0]! : 0;
  out[0] = best;
  out[1] = Math.max(...finiteScores);
  out[2] = populationStd(finiteScores);
  out[3] = finiteScores.length;
  out[4] = secondGap;
  const ranked = [...finiteIndices].sort((a, b) => scores[a]! - scores[b]! || a - b);
  const ranks = new Array<number>(count).fill(count);
  ranked.forEach((modelIndex, rank) => {
    ranks[modelIndex] = rank;
  });
  for (let index = 0; index < count; index++) {
    const value = scores[index]!;
    out[5 + index] = Number.isFinite(value) ? (value - best) / Math.max(Math.abs(best), 1e-8) : 5;
    out[5 + count + index] = ranks[index]!;
    out[5 + 2 * count + index] = index === bestIndex ? 1 : 0;
  }
  return out;
}

/**
 * Extract the fixed router feature vector for one series.
 *
 * The vector is label-free: it combines 18 history statistics, 8 regime-shift
 * statistics, 5 context descriptors, 3 profile descriptors, 6 cross-model
 * forecast-agreement statistics and `5 + 3 * modelNames.length` validation
 * evidence features (best/max/std/count/second-gap, then per-model relative
 * gap, rank and winner indicator).
 */
export function extractRouterFeatures(input: RouterFeatureInput): number[] {
  if (!Number.isInteger(input.horizon) || input.horizon < 1) {
    throw new ConfigValidationError(
      `Forecast horizon must be a positive integer, got ${String(input.horizon)}.`,
    );
  }
  if (!Array.isArray(input.modelNames) || input.modelNames.length === 0) {
    throw new ConfigValidationError('Router features require at least one model name.');
  }
  const history = Array.isArray(input.history) ? input.history : [];
  const valid: number[] = [];
  for (const value of history) {
    if (isFiniteNumber(value)) valid.push(value);
  }
  const features: number[] = [];
  features.push(...tsStats(history, valid));
  features.push(...regimeShift(valid));
  const availableCount = input.modelNames.reduce(
    (sum, name) => sum + (finiteForecast(input.pointForecasts[name]) ? 1 : 0),
    0,
  );
  features.push(
    input.horizon,
    history.length,
    input.horizon / Math.max(history.length, 1),
    Math.log1p(frequencySeconds(input.frequency)),
    availableCount,
  );
  const historyMean = valid.length > 0 ? mean(valid) : 0;
  const historyStd = valid.length > 0 ? Math.max(populationStd(valid), 1e-8) : 1;
  const missingFraction = 1 - valid.length / Math.max(history.length, 1);
  const recentShift =
    valid.length > 0
      ? (mean(valid.slice(Math.max(0, valid.length - 32))) - historyMean) / historyStd
      : 0;
  const period = Math.max(1, Math.floor(seasonalityFromFreq(input.frequency)));
  let seasonalAutocorrelation = 0;
  if (valid.length > period) {
    const a = valid.slice(period);
    const b = valid.slice(0, valid.length - period);
    if (a.length > 2) {
      const meanA = mean(a);
      const meanB = mean(b);
      let covariance = 0;
      let varianceA = 0;
      let varianceB = 0;
      for (let i = 0; i < a.length; i++) {
        const da = a[i]! - meanA;
        const db = b[i]! - meanB;
        covariance += da * db;
        varianceA += da * da;
        varianceB += db * db;
      }
      const denominator = Math.sqrt(varianceA * varianceB);
      seasonalAutocorrelation = denominator > 0 ? covariance / denominator : 0;
    }
  }
  features.push(missingFraction, recentShift, seasonalAutocorrelation);
  features.push(
    ...forecastAgreement(input.modelNames, input.pointForecasts, historyMean, historyStd),
  );
  features.push(...groupFeatures(input.modelNames, input.groupMetrics, input.metric));
  return features;
}

// ---------------------------------------------------------------------------
// Ridge-regression router
// ---------------------------------------------------------------------------

/** One labelled training example: features and per-model losses. */
export interface LearnedRouterSample {
  /** Feature vector produced by {@link extractRouterFeatures}. */
  readonly features: readonly number[];
  /** Per-model scalar loss on the same window (non-finite values are ignored). */
  readonly losses: Readonly<Record<string, number>>;
}

/** Options for {@link fitLearnedRouter}. */
export interface LearnedRouterOptions {
  /** Ridge penalty (default 1); must be a positive finite number. */
  readonly alpha?: number;
  /** Explicit model order (default: sorted union of sample loss keys). */
  readonly models?: readonly string[];
}

/** Serializable representation of a fitted router. */
export interface LearnedRouterModelData {
  readonly version: 1;
  readonly models: readonly string[];
  readonly featureCount: number;
  readonly alpha: number;
  readonly means: readonly number[];
  readonly scales: readonly number[];
  readonly coefficients: Readonly<Record<string, readonly number[]>>;
  readonly intercepts: Readonly<Record<string, number>>;
}

function median(values: readonly number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 0) return (sorted[mid - 1]! + sorted[mid]!) / 2;
  return sorted[mid]!;
}

function solveLinearSystem(matrix: number[][], rhs: readonly number[]): number[] {
  const size = matrix.length;
  const lower = Array.from({ length: size }, () => new Array<number>(size).fill(0));
  for (let row = 0; row < size; row++) {
    for (let col = 0; col <= row; col++) {
      let sum = matrix[row]![col]!;
      for (let k = 0; k < col; k++) {
        sum -= lower[row]![k]! * lower[col]![k]!;
      }
      if (row === col) {
        lower[row]![col] = Math.sqrt(sum);
      } else {
        lower[row]![col] = sum / lower[col]![col]!;
      }
    }
  }
  const forward = new Array<number>(size).fill(0);
  for (let row = 0; row < size; row++) {
    let sum = rhs[row]!;
    for (let col = 0; col < row; col++) sum -= lower[row]![col]! * forward[col]!;
    forward[row] = sum / lower[row]![row]!;
  }
  const solution = new Array<number>(size).fill(0);
  for (let row = size - 1; row >= 0; row--) {
    let sum = forward[row]!;
    for (let col = row + 1; col < size; col++) sum -= lower[col]![row]! * solution[col]!;
    solution[row] = sum / lower[row]![row]!;
  }
  return solution;
}

function validateModelNames(models: readonly string[], label: string): string[] {
  if (!Array.isArray(models) || models.length === 0) {
    throw new ConfigValidationError(`${label} requires at least one model name.`);
  }
  const seen = new Set<string>();
  const out: string[] = [];
  for (const name of models) {
    if (typeof name !== 'string' || name.length === 0) {
      throw new ConfigValidationError(`${label} model names must be non-empty strings.`);
    }
    if (seen.has(name)) {
      throw new ConfigValidationError(`Duplicate ${label} model name "${name}".`);
    }
    seen.add(name);
    out.push(name);
  }
  return out;
}

/**
 * Fitted linear router over candidate forecast models.
 *
 * Each model gets a ridge regression predicting its log loss relative to the
 * per-window median loss; lower predicted values are better.  The model is
 * immutable, deterministic and serializable through {@link toJSON}.
 */
export class LearnedRouterModel {
  private readonly _models: readonly string[];
  private readonly _featureCount: number;
  private readonly _alpha: number;
  private readonly _means: readonly number[];
  private readonly _scales: readonly number[];
  private readonly _coefficients: Readonly<Record<string, readonly number[]>>;
  private readonly _intercepts: Readonly<Record<string, number>>;

  constructor(data: LearnedRouterModelData) {
    if (!data || typeof data !== 'object') {
      throw new ConfigValidationError('Learned router model data must be an object.');
    }
    if (data.version !== 1) {
      throw new ConfigValidationError(
        `Unsupported learned router model version: ${String(data.version)}.`,
      );
    }
    const models = validateModelNames(data.models, 'Learned router');
    if (!Number.isInteger(data.featureCount) || data.featureCount < 1) {
      throw new ConfigValidationError(
        `Learned router featureCount must be a positive integer, got ${String(data.featureCount)}.`,
      );
    }
    if (!isFiniteNumber(data.alpha) || data.alpha <= 0) {
      throw new ConfigValidationError(
        `Learned router alpha must be a positive finite number, got ${String(data.alpha)}.`,
      );
    }
    if (!Array.isArray(data.means) || data.means.length !== data.featureCount) {
      throw new ConfigValidationError(
        `Learned router means must have length ${data.featureCount}.`,
      );
    }
    if (!Array.isArray(data.scales) || data.scales.length !== data.featureCount) {
      throw new ConfigValidationError(
        `Learned router scales must have length ${data.featureCount}.`,
      );
    }
    for (let index = 0; index < data.featureCount; index++) {
      if (!isFiniteNumber(data.means[index]) || !isFiniteNumber(data.scales[index])) {
        throw new ConfigValidationError('Learned router means and scales must be finite.');
      }
      if (!(data.scales[index]! > 0)) {
        throw new ConfigValidationError('Learned router scales must be strictly positive.');
      }
    }
    if (!data.coefficients || typeof data.coefficients !== 'object') {
      throw new ConfigValidationError('Learned router coefficients must be an object.');
    }
    if (!data.intercepts || typeof data.intercepts !== 'object') {
      throw new ConfigValidationError('Learned router intercepts must be an object.');
    }
    const coefficientKeys = Object.keys(data.coefficients);
    const interceptKeys = Object.keys(data.intercepts);
    if (coefficientKeys.length !== models.length || interceptKeys.length !== models.length) {
      throw new ConfigValidationError(
        'Learned router coefficients and intercepts must match the model list.',
      );
    }
    const coefficients: Record<string, readonly number[]> = {};
    const intercepts: Record<string, number> = {};
    for (const name of models) {
      const row = data.coefficients[name];
      if (!Array.isArray(row) || row.length !== data.featureCount) {
        throw new ConfigValidationError(
          `Learned router coefficients for "${name}" must have length ${data.featureCount}.`,
        );
      }
      for (const value of row) {
        if (!isFiniteNumber(value)) {
          throw new ConfigValidationError('Learned router coefficients must be finite.');
        }
      }
      const intercept = data.intercepts[name];
      if (!isFiniteNumber(intercept)) {
        throw new ConfigValidationError('Learned router intercepts must be finite.');
      }
      coefficients[name] = [...row];
      intercepts[name] = intercept;
    }
    this._models = models;
    this._featureCount = data.featureCount;
    this._alpha = data.alpha;
    this._means = [...data.means];
    this._scales = [...data.scales];
    this._coefficients = coefficients;
    this._intercepts = intercepts;
  }

  /** Candidate model names in deterministic order. */
  get modelNames(): readonly string[] {
    return this._models;
  }

  /** Expected feature-vector length. */
  get featureCount(): number {
    return this._featureCount;
  }

  /** Ridge penalty used during fitting. */
  get alpha(): number {
    return this._alpha;
  }

  private validateFeatures(features: readonly number[]): void {
    if (!Array.isArray(features) || features.length !== this._featureCount) {
      throw new ConfigValidationError(
        `Learned router expects ${this._featureCount} features, got ${
          Array.isArray(features) ? features.length : 0
        }.`,
      );
    }
    for (const value of features) {
      if (!isFiniteNumber(value)) {
        throw new ConfigValidationError(
          `Learned router features must be finite, got ${String(value)}.`,
        );
      }
    }
  }

  /**
   * Predict the log loss of every model relative to the per-window median.
   * Lower values indicate a better predicted model.
   */
  predict(features: readonly number[]): Record<string, number> {
    this.validateFeatures(features);
    const output: Record<string, number> = {};
    for (const name of this._models) {
      const coefficients = this._coefficients[name]!;
      let value = this._intercepts[name]!;
      for (let index = 0; index < this._featureCount; index++) {
        const standardized = (features[index]! - this._means[index]!) / this._scales[index]!;
        value += coefficients[index]! * standardized;
      }
      output[name] = value;
    }
    return output;
  }

  /** Select the model with the lowest predicted relative loss. */
  choose(features: readonly number[]): string {
    const predicted = this.predict(features);
    let bestName = this._models[0]!;
    let bestValue = predicted[bestName]!;
    for (const name of this._models) {
      const value = predicted[name]!;
      if (value < bestValue) {
        bestValue = value;
        bestName = name;
      }
    }
    return bestName;
  }

  /**
   * Compute normalised softmax weights over the `topK` best predicted models.
   *
   * Weights are `softmax(-predicted / temperature)`; the temperature is in
   * log-relative-loss units.  The result sums to one and preserves model order
   * on ties.
   */
  weights(
    features: readonly number[],
    options: { readonly temperature?: number; readonly topK?: number } = {},
  ): Record<string, number> {
    const temperature = options.temperature ?? 0.1;
    if (!isFiniteNumber(temperature) || temperature <= 0) {
      throw new ConfigValidationError(
        `Learned router temperature must be a positive finite number, got ${String(temperature)}.`,
      );
    }
    const topK = options.topK ?? 3;
    if (!Number.isInteger(topK) || topK < 1) {
      throw new ConfigValidationError(
        `Learned router topK must be a positive integer, got ${String(topK)}.`,
      );
    }
    const predicted = this.predict(features);
    const ranked = this._models
      .map((name, order) => ({ name, value: predicted[name]!, order }))
      .sort((a, b) => a.value - b.value || a.order - b.order)
      .slice(0, Math.min(topK, this._models.length));
    if (ranked.length === 1) return { [ranked[0]!.name]: 1 };
    const best = ranked[0]!.value;
    const raw = ranked.map((entry) => Math.exp(-(entry.value - best) / temperature));
    const total = raw.reduce((sum, value) => sum + value, 0);
    const output: Record<string, number> = {};
    ranked.forEach((entry, index) => {
      output[entry.name] = raw[index]! / total;
    });
    return output;
  }

  /** Serialize the fitted router to a plain JSON-compatible object. */
  toJSON(): LearnedRouterModelData {
    const coefficients: Record<string, number[]> = {};
    const intercepts: Record<string, number> = {};
    for (const name of this._models) {
      coefficients[name] = [...this._coefficients[name]!];
      intercepts[name] = this._intercepts[name]!;
    }
    return {
      version: 1,
      models: [...this._models],
      featureCount: this._featureCount,
      alpha: this._alpha,
      means: [...this._means],
      scales: [...this._scales],
      coefficients,
      intercepts,
    };
  }

  /** Rebuild a router from serialized data. */
  static fromJSON(data: unknown): LearnedRouterModel {
    return new LearnedRouterModel(data as LearnedRouterModelData);
  }
}

/**
 * Fit one ridge regression per model on log losses relative to the per-window
 * median loss.  Missing/non-finite losses are skipped; negative losses are
 * clamped to zero.  The closed-form solve makes training deterministic.
 */
export function fitLearnedRouter(
  samples: readonly LearnedRouterSample[],
  options: LearnedRouterOptions = {},
): LearnedRouterModel {
  if (!Array.isArray(samples) || samples.length === 0) {
    throw new ConfigValidationError('fitLearnedRouter requires at least one sample.');
  }
  const alpha = options.alpha ?? 1;
  if (!isFiniteNumber(alpha) || alpha <= 0) {
    throw new ConfigValidationError(
      `Learned router alpha must be a positive finite number, got ${String(alpha)}.`,
    );
  }
  const featureCount = samples[0]!.features?.length ?? 0;
  if (!Number.isInteger(featureCount) || featureCount < 1) {
    throw new ConfigValidationError('Learned router samples require non-empty feature vectors.');
  }
  for (const sample of samples) {
    if (!sample || !Array.isArray(sample.features) || sample.features.length !== featureCount) {
      throw new ConfigValidationError(
        `Every learned router sample must have ${featureCount} features.`,
      );
    }
    for (const value of sample.features) {
      if (!isFiniteNumber(value)) {
        throw new ConfigValidationError(
          `Learned router features must be finite, got ${String(value)}.`,
        );
      }
    }
  }
  let modelNames: string[];
  if (options.models !== undefined) {
    modelNames = validateModelNames(options.models, 'Learned router');
  } else {
    const union = new Set<string>();
    for (const sample of samples) {
      if (sample.losses && typeof sample.losses === 'object') {
        for (const key of Object.keys(sample.losses)) union.add(key);
      }
    }
    if (union.size === 0) {
      throw new ConfigValidationError('Learned router samples must include model losses.');
    }
    modelNames = [...union].sort();
  }
  const means = new Array<number>(featureCount).fill(0);
  const scales = new Array<number>(featureCount).fill(1);
  for (let feature = 0; feature < featureCount; feature++) {
    const column = samples.map((sample) => sample.features[feature]!);
    means[feature] = mean(column);
    const std = populationStd(column);
    scales[feature] = std < 1e-8 ? 1 : std;
  }
  const epsilon = 1e-6;
  const coefficients: Record<string, readonly number[]> = {};
  const intercepts: Record<string, number> = {};
  for (const name of modelNames) {
    const rows: number[][] = [];
    const targets: number[] = [];
    for (const sample of samples) {
      const raw = sample.losses?.[name];
      if (!isFiniteNumber(raw)) continue;
      const finiteLosses = modelNames
        .map((modelName) => sample.losses?.[modelName])
        .filter((value): value is number => isFiniteNumber(value))
        .map((value) => Math.max(value, 0));
      const med = median(finiteLosses);
      const denominator = Number.isFinite(med) && med > 0 ? med : 1;
      const loss = Math.max(raw, 0);
      targets.push(Math.log((loss + epsilon) / (denominator + epsilon)));
      rows.push(
        Array.from(
          { length: featureCount },
          (_, feature) => (sample.features[feature]! - means[feature]!) / scales[feature]!,
        ),
      );
    }
    if (targets.length === 0) {
      coefficients[name] = new Array<number>(featureCount).fill(0);
      intercepts[name] = 0;
      continue;
    }
    const targetMean = mean(targets);
    const matrix = Array.from({ length: featureCount }, () =>
      new Array<number>(featureCount).fill(0),
    );
    const rhs = new Array<number>(featureCount).fill(0);
    for (let row = 0; row < rows.length; row++) {
      const centered = targets[row]! - targetMean;
      const features = rows[row]!;
      for (let i = 0; i < featureCount; i++) {
        const xi = features[i]!;
        rhs[i] = rhs[i]! + xi * centered;
        for (let j = i; j < featureCount; j++) {
          matrix[i]![j] = matrix[i]![j]! + xi * features[j]!;
        }
      }
    }
    for (let i = 0; i < featureCount; i++) {
      for (let j = 0; j < i; j++) {
        matrix[i]![j] = matrix[j]![i]!;
      }
      matrix[i]![i] = matrix[i]![i]! + alpha;
    }
    coefficients[name] = solveLinearSystem(matrix, rhs);
    intercepts[name] = targetMean;
  }
  return new LearnedRouterModel({
    version: 1,
    models: modelNames,
    featureCount,
    alpha,
    means,
    scales,
    coefficients,
    intercepts,
  });
}
