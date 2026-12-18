/**
 * Dataset adapters converting exported fev-bench, GIFT-Eval and ProbTS
 * records into canonical strictly-causal evaluation episodes.
 *
 * All adapters accept either a parsed array of records or a JSON/JSONL string
 * (e.g. produced by Hugging Face `datasets.Dataset.to_json()` or a pandas
 * `to_json(orient="records", lines=True)` export).
 */

import { ConfigValidationError } from '../errors.js';
import { seasonalityFromFreq } from './metrics.js';
import type {
  CanonicalEpisode,
  EpisodeCovariate,
  FevTaskConfig,
  GiftEvalConfig,
  ProbtsConfig,
  WindowConfig,
} from './types.js';

/**
 * Parse a JSON array or JSONL string into record objects.
 */
export function parseExportRecords(
  input: string | readonly Record<string, unknown>[],
): Record<string, unknown>[] {
  if (Array.isArray(input)) {
    return input.map((record) => {
      if (!record || typeof record !== 'object' || Array.isArray(record)) {
        throw new ConfigValidationError('Each exported record must be a JSON object.');
      }
      return { ...record };
    });
  }
  if (typeof input !== 'string') {
    throw new ConfigValidationError('Dataset export must be a JSON/JSONL string or record array.');
  }
  const trimmed = input.trim();
  if (trimmed.length === 0) return [];
  if (trimmed.startsWith('[')) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (error) {
      throw new ConfigValidationError(
        `Invalid dataset JSON export: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
    return parseExportRecords(parsed as Record<string, unknown>[]);
  }
  const records: Record<string, unknown>[] = [];
  const lines = trimmed.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!.trim();
    if (line.length === 0) continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch (error) {
      throw new ConfigValidationError(
        `Invalid JSONL at line ${i + 1}: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new ConfigValidationError(`JSONL line ${i + 1} must be a JSON object.`);
    }
    records.push(parsed as Record<string, unknown>);
  }
  return records;
}

function isNumberOrNull(value: unknown): value is number | null {
  return value === null || typeof value === 'number';
}

/** Coerce a field to variate-major `number[][]` (one series per variate). */
function readSeriesField(
  record: Record<string, unknown>,
  field: string,
  context: string,
): number[][] {
  const value = record[field];
  if (!Array.isArray(value) || value.length === 0) {
    throw new ConfigValidationError(`${context}: field "${field}" must be a non-empty array.`);
  }
  if (Array.isArray(value[0])) {
    const rows = value as unknown[][];
    const length = rows[0]!.length;
    if (length === 0) {
      throw new ConfigValidationError(`${context}: field "${field}" series must be non-empty.`);
    }
    return rows.map((row, v) => {
      if (!Array.isArray(row) || row.length !== length) {
        throw new ConfigValidationError(
          `${context}: field "${field}" variate ${v} must have length ${length}.`,
        );
      }
      return row.map((cell, t) => {
        if (!isNumberOrNull(cell)) {
          throw new ConfigValidationError(
            `${context}: field "${field}" variate ${v} index ${t} must be a number or null.`,
          );
        }
        return cell === null ? Number.NaN : cell;
      });
    });
  }
  const flat = value.map((cell, t) => {
    if (!isNumberOrNull(cell)) {
      throw new ConfigValidationError(
        `${context}: field "${field}" index ${t} must be a number or null.`,
      );
    }
    return cell === null ? Number.NaN : cell;
  });
  return [flat];
}

function readVariateNames(
  record: Record<string, unknown>,
  variates: number,
  fallback: (index: number) => string,
): string[] {
  const raw = record.variates;
  if (raw !== undefined) {
    if (!Array.isArray(raw) || raw.length !== variates) {
      throw new ConfigValidationError(`"variates" metadata must contain ${variates} string names.`);
    }
    return raw.map((name, index) => {
      if (typeof name !== 'string' || name.length === 0) {
        throw new ConfigValidationError(
          `"variates" name at index ${index} must be a non-empty string.`,
        );
      }
      return name;
    });
  }
  return Array.from({ length: variates }, (_, index) => fallback(index));
}

function positiveInteger(value: unknown, name: string): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
    throw new ConfigValidationError(`${name} must be a positive integer, got ${String(value)}.`);
  }
  return value;
}

function validateWindowConfig(config: WindowConfig): {
  horizon: number;
  step: number;
  minContext: number;
  maxContext: number | null;
} {
  const horizon = positiveInteger(config.horizon, 'horizon');
  const step = positiveInteger(config.window_step_size ?? horizon, 'window_step_size');
  const minContext = positiveInteger(config.min_context_length ?? 1, 'min_context_length');
  const maxContext =
    config.max_context_length === undefined
      ? null
      : positiveInteger(config.max_context_length, 'max_context_length');
  return { horizon, step, minContext, maxContext };
}

/**
 * Resolve evaluation cutoffs (index of the first forecast step) for a series.
 */
export function resolveCutoffs(
  seriesLength: number,
  config: WindowConfig,
): {
  horizon: number;
  minContext: number;
  maxContext: number | null;
  cutoffs: number[];
} {
  const { horizon, step, minContext, maxContext } = validateWindowConfig(config);

  const validateCutoff = (cutoff: number, source: string): number => {
    if (!Number.isInteger(cutoff) || cutoff < 1) {
      throw new ConfigValidationError(
        `${source}: cutoff must be a positive integer, got ${String(cutoff)}.`,
      );
    }
    if (cutoff + horizon > seriesLength) {
      throw new ConfigValidationError(
        `${source}: cutoff ${cutoff} + horizon ${horizon} exceeds series length ${seriesLength}.`,
      );
    }
    const contextLength = Math.min(cutoff, maxContext ?? cutoff);
    if (contextLength < minContext) {
      throw new ConfigValidationError(
        `${source}: context length ${contextLength} is below min_context_length ${minContext}.`,
      );
    }
    return cutoff;
  };

  if (config.cutoffs !== undefined) {
    if (!Array.isArray(config.cutoffs) || config.cutoffs.length === 0) {
      throw new ConfigValidationError('cutoffs must be a non-empty array of integers.');
    }
    const cutoffs = Array.from(
      new Set(config.cutoffs.map((cutoff, index) => validateCutoff(cutoff, `cutoffs[${index}]`))),
    ).sort((a, b) => a - b);
    return { horizon, minContext, maxContext, cutoffs };
  }

  const lastCutoff = seriesLength - horizon;
  const cutoffs: number[] = [];
  if (lastCutoff >= 1) {
    for (let cutoff = lastCutoff; cutoff >= 1; cutoff -= step) {
      const contextLength = Math.min(cutoff, maxContext ?? cutoff);
      if (contextLength < minContext) break;
      cutoffs.push(cutoff);
    }
  }
  if (cutoffs.length === 0) {
    throw new ConfigValidationError(
      `Series length ${seriesLength} is too short for horizon ${horizon} with min_context_length ${minContext}.`,
    );
  }
  cutoffs.reverse();
  return { horizon, minContext, maxContext, cutoffs };
}

function sliceSeriesWindow(
  series: number[][],
  cutoff: number,
  horizon: number,
  maxContext: number | null,
): { history: number[][]; future: number[][] } {
  const start = Math.max(0, cutoff - (maxContext ?? cutoff));
  const history = series.map((values) => values.slice(start, cutoff));
  const future = series.map((values) => values.slice(cutoff, cutoff + horizon));
  return { history, future };
}

function resolveSeasonality(config: WindowConfig, frequency: string): number {
  return config.seasonality !== undefined
    ? positiveInteger(config.seasonality, 'seasonality')
    : seasonalityFromFreq(frequency);
}

/**
 * Convert fev-bench dataset records (native or long-format JSONL export) into
 * canonical episodes.
 *
 * Task configuration mirrors `fev.Task`: `target_column`, `id_column`,
 * `target_columns` (multiple aligned targets per row), `known_dynamic_columns`
 * (known-future covariates), optional `group_column` (group rows into one
 * multivariate episode) and rolling-window options.
 */
export function loadFevEpisodes(
  input: string | readonly Record<string, unknown>[],
  config: FevTaskConfig,
): CanonicalEpisode[] {
  const records = parseExportRecords(input);
  if (records.length === 0) return [];
  const horizon = positiveInteger(config.horizon, 'horizon');
  const idColumn = config.id_column ?? 'item_id';
  const targetColumns = config.target_columns ?? [config.target_column ?? 'target'];
  if (!Array.isArray(targetColumns) || targetColumns.length === 0) {
    throw new ConfigValidationError('target_columns must be a non-empty array of column names.');
  }

  const groups: Array<{ key: string; rows: Record<string, unknown>[] }> = [];
  if (config.group_column) {
    const map = new Map<string, Record<string, unknown>[]>();
    for (const record of records) {
      const rawKey = record[config.group_column];
      const key = rawKey === undefined || rawKey === null ? '' : String(rawKey);
      if (key.length === 0) {
        throw new ConfigValidationError(
          `Record is missing group_column "${config.group_column}" value.`,
        );
      }
      const bucket = map.get(key);
      if (bucket) bucket.push(record);
      else map.set(key, [record]);
    }
    for (const [key, rows] of map.entries()) groups.push({ key, rows });
  } else {
    records.forEach((record, index) => {
      const rawId = record[idColumn];
      const key = rawId === undefined || rawId === null ? `row_${index}` : String(rawId);
      groups.push({ key, rows: [record] });
    });
  }

  const episodes: CanonicalEpisode[] = [];
  for (const { key, rows } of groups) {
    const seriesPerRow: number[][][] = [];
    const rowVariates: string[][] = [];
    let sharedLength = 0;
    let hasSeries = false;
    for (let r = 0; r < rows.length; r++) {
      const row = rows[r]!;
      const rowSeries: number[][] = [];
      for (const column of targetColumns) {
        const series = readSeriesField(row, column, `fev record "${key}"`);
        if (series.length !== 1) {
          throw new ConfigValidationError(
            `fev record "${key}" target column "${column}" must be a single series (found ${series.length} variates).`,
          );
        }
        const values = series[0]!;
        if (!hasSeries) {
          sharedLength = values.length;
          hasSeries = true;
        } else if (values.length !== sharedLength) {
          throw new ConfigValidationError(
            `fev record "${key}" series lengths must align: expected ${sharedLength}, got ${values.length}.`,
          );
        }
        rowSeries.push(values);
      }
      seriesPerRow.push(rowSeries);
      if (rows.length === 1 && targetColumns.length > 1) {
        const provided = readVariateNames(row, targetColumns.length, (i) => targetColumns[i]!);
        rowVariates.push(provided);
      } else if (rows.length === 1) {
        rowVariates.push(readVariateNames(row, 1, () => key));
      } else {
        const rowId =
          row[idColumn] === undefined || row[idColumn] === null ? String(r) : String(row[idColumn]);
        const names =
          targetColumns.length === 1
            ? [rowId]
            : targetColumns.map((column) => `${rowId}:${column}`);
        rowVariates.push(names);
      }
    }

    const length = sharedLength;
    const window = resolveCutoffs(length, { ...config, horizon });
    const variateNames = rowVariates.flat();

    // Future covariates (known_dynamic_columns), aligned per variate.
    const covariateSeries: Array<{ name: string; perVariate: number[][] }> = [];
    for (const name of config.known_dynamic_columns ?? []) {
      const perVariate: number[][] = [];
      for (let r = 0; r < rows.length; r++) {
        const row = rows[r]!;
        const covariate = readSeriesField(row, name, `fev record "${key}" covariate`);
        if (covariate.length !== 1) {
          throw new ConfigValidationError(
            `fev record "${key}" covariate "${name}" must be a single series.`,
          );
        }
        const values = covariate[0]!;
        if (values.length !== length) {
          throw new ConfigValidationError(
            `fev record "${key}" covariate "${name}" length ${values.length} must match target length ${length}.`,
          );
        }
        for (let i = 0; i < targetColumns.length; i++) perVariate.push(values);
      }
      covariateSeries.push({ name, perVariate });
    }

    for (const cutoff of window.cutoffs) {
      const history: number[][] = [];
      const future: number[][] = [];
      for (const rowSeries of seriesPerRow) {
        for (const values of rowSeries) {
          const sliced = sliceSeriesWindow([values], cutoff, horizon, window.maxContext);
          history.push(sliced.history[0]!);
          future.push(sliced.future[0]!);
        }
      }
      const covariates: EpisodeCovariate[] = covariateSeries.map(({ name, perVariate }) => {
        const sliced = sliceSeriesWindow(perVariate, cutoff, horizon, window.maxContext);
        return { name, history: sliced.history, future: sliced.future };
      });
      const frequency = config.frequency ?? 'unknown';
      const episode: CanonicalEpisode = {
        id: `${key}@${cutoff}`,
        benchmark: 'fev-bench',
        frequency,
        seasonality: resolveSeasonality(config, frequency),
        horizon,
        variates: [...variateNames],
        history,
        future,
        metadata: { cutoff, group: key, source: 'fev-bench' },
      };
      if (covariates.length > 0) episode.covariates = covariates;
      episodes.push(episode);
    }
  }
  return episodes;
}

/**
 * Convert GIFT-Eval dataset records into canonical episodes.
 *
 * Expected record fields: `item_id` (or `id`), `target` (single series or
 * variate-major nested arrays), optional `freq`, `variates`, `horizon`.
 */
export function loadGiftEvalEpisodes(
  input: string | readonly Record<string, unknown>[],
  config: GiftEvalConfig,
): CanonicalEpisode[] {
  const records = parseExportRecords(input);
  if (records.length === 0) return [];
  const horizon = positiveInteger(config.horizon, 'horizon');
  const episodes: CanonicalEpisode[] = [];
  records.forEach((record, index) => {
    const rawId = record.item_id ?? record.id ?? `item_${index}`;
    const itemId = String(rawId);
    const series = readSeriesField(record, 'target', `GIFT-Eval record "${itemId}"`);
    const length = series[0]!.length;
    const frequency =
      typeof record.freq === 'string' && record.freq.length > 0
        ? record.freq
        : (config.frequency ?? 'unknown');
    const seasonality = resolveSeasonality(config, frequency);
    const variates = readVariateNames(record, series.length, (i) => `variate_${i}`);
    const window = resolveCutoffs(length, { ...config, horizon });
    for (const cutoff of window.cutoffs) {
      const sliced = sliceSeriesWindow(series, cutoff, horizon, window.maxContext);
      episodes.push({
        id: `${itemId}@${cutoff}`,
        benchmark: 'gift-eval',
        frequency,
        seasonality,
        horizon,
        variates: [...variates],
        history: sliced.history,
        future: sliced.future,
        metadata: {
          cutoff,
          start: record.start ?? null,
          item_id: itemId,
          num_variates: series.length,
        },
      });
    }
  });
  return episodes;
}

/**
 * Convert ProbTS dataset records into canonical episodes.
 *
 * Expected record fields: `context` (alias `past`, `past_data`, `history`),
 * `future` (alias `target`, `future_data`), optional `freq`, `prediction_length`.
 */
export function loadProbtsEpisodes(
  input: string | readonly Record<string, unknown>[],
  config: ProbtsConfig = {},
): CanonicalEpisode[] {
  const records = parseExportRecords(input);
  if (records.length === 0) return [];
  const episodes: CanonicalEpisode[] = [];
  records.forEach((record, index) => {
    const rawId = record.id ?? record.item_id ?? `series_${index}`;
    const id = String(rawId);
    const contextField = ['context', 'past', 'past_data', 'history'].find(
      (field) => record[field] !== undefined,
    );
    if (!contextField) {
      throw new ConfigValidationError(
        `ProbTS record "${id}" must provide one of context/past/past_data/history.`,
      );
    }
    const futureField = ['future', 'target', 'future_data'].find(
      (field) => record[field] !== undefined,
    );
    if (!futureField) {
      throw new ConfigValidationError(
        `ProbTS record "${id}" must provide one of future/target/future_data.`,
      );
    }
    const history = readSeriesField(record, contextField, `ProbTS record "${id}"`);
    const future = readSeriesField(record, futureField, `ProbTS record "${id}"`);
    if (history.length !== future.length) {
      throw new ConfigValidationError(
        `ProbTS record "${id}" history and future must have the same number of variates ` +
          `(${history.length} vs ${future.length}).`,
      );
    }
    const inferredHorizon =
      typeof record.prediction_length === 'number'
        ? positiveInteger(record.prediction_length, 'prediction_length')
        : future[0]!.length;
    const horizon = positiveInteger(config.horizon ?? inferredHorizon, 'horizon');
    if (future[0]!.length !== horizon) {
      throw new ConfigValidationError(
        `ProbTS record "${id}" future length ${future[0]!.length} must equal horizon ${horizon}.`,
      );
    }
    const frequency =
      typeof record.freq === 'string' && record.freq.length > 0
        ? record.freq
        : typeof record.frequency === 'string' && record.frequency.length > 0
          ? record.frequency
          : (config.frequency ?? 'unknown');
    const seasonality = resolveSeasonality(config, frequency);
    const variates = readVariateNames(record, history.length, (i) => `variate_${i}`);
    const episode: CanonicalEpisode = {
      id,
      benchmark: 'probts',
      frequency,
      seasonality,
      horizon,
      variates,
      history,
      future,
      metadata: { context_length: history[0]!.length, source: 'probts' },
    };
    episodes.push(episode);
  });
  return episodes;
}

/** Validate a canonical episode used for joint protocol scoring. */
export function validateEpisode(episode: CanonicalEpisode): void {
  if (!episode || typeof episode !== 'object') {
    throw new ConfigValidationError('Episode must be an object.');
  }
  const d = episode.variates.length;
  if (d === 0) throw new ConfigValidationError('Episode must contain at least one variate.');
  positiveInteger(episode.horizon, 'episode.horizon');
  positiveInteger(episode.seasonality, 'episode.seasonality');
  if (episode.history.length !== d || episode.future.length !== d) {
    throw new ConfigValidationError(
      `Episode "${episode.id}" history/future must contain ${d} variates.`,
    );
  }
  const historyLength = episode.history[0]!.length;
  if (historyLength === 0) {
    throw new ConfigValidationError(`Episode "${episode.id}" history must be non-empty.`);
  }
  for (let v = 0; v < d; v++) {
    if (episode.history[v]!.length !== historyLength) {
      throw new ConfigValidationError(`Episode "${episode.id}" history lengths must align.`);
    }
    if (episode.future[v]!.length !== episode.horizon) {
      throw new ConfigValidationError(
        `Episode "${episode.id}" future variate ${v} must have length ${episode.horizon}.`,
      );
    }
    for (const value of episode.history[v]!) {
      if (!Number.isFinite(value)) {
        throw new ConfigValidationError(
          `Episode "${episode.id}" history must contain finite values.`,
        );
      }
    }
    for (const value of episode.future[v]!) {
      if (!Number.isFinite(value)) {
        throw new ConfigValidationError(
          `Episode "${episode.id}" future must contain finite values for joint scoring.`,
        );
      }
    }
  }
}
