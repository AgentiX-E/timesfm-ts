/**
 * Deterministic output formatting and canonical serialization.
 *
 * TimesFM inference is deterministic for identical inputs and session
 * settings.  This module adds the second half of reproducible pipelines:
 * optional decimal rounding, `-0` normalisation, canonical JSON with sorted
 * object keys, and opt-in removal of wall-clock metadata fields.
 */

import { ConfigValidationError } from './errors.js';
import type { ForecastOutput } from './types.js';

/** Maximum supported decimal precision for deterministic rounding. */
export const MAX_DETERMINISTIC_DIGITS = 12;

/**
 * Wall-clock metadata field names excluded by default from canonical output.
 *
 * TimesFM forecast results themselves contain only numeric forecast arrays and
 * never include these fields; the list protects hosts that wrap the result
 * with timestamps before serialising.
 */
export const DEFAULT_WALL_CLOCK_FIELDS = [
  'predictedAt',
  'generatedAt',
  'createdAt',
  'updatedAt',
  'timestamp',
  'serverTime',
] as const;

/** Options for deterministic rounding and canonical serialization. */
export interface DeterministicSerializeOptions {
  /**
   * Round numbers to this many decimal places. `null` or `undefined` disables
   * rounding (values are still normalised so `-0` becomes `0`).
   */
  roundDigits?: number | null;
  /** Exclude wall-clock metadata fields (default `true`). */
  excludeWallClock?: boolean;
  /** Override the wall-clock field list. Defaults to {@link DEFAULT_WALL_CLOCK_FIELDS}. */
  wallClockFields?: readonly string[];
  /** Additional field names to drop from serialized objects. */
  extraExcludedFields?: readonly string[];
}

/**
 * Validate a decimal precision argument.
 *
 * @returns The validated integer, or `null` when rounding is disabled.
 * @throws {ConfigValidationError} when the precision is not an integer in
 *   `[0, MAX_DETERMINISTIC_DIGITS]`.
 */
export function validateRoundDigits(roundDigits: number | null | undefined): number | null {
  if (roundDigits === undefined || roundDigits === null) return null;
  if (!Number.isInteger(roundDigits) || roundDigits < 0 || roundDigits > MAX_DETERMINISTIC_DIGITS) {
    throw new ConfigValidationError(
      `roundDigits must be an integer between 0 and ${MAX_DETERMINISTIC_DIGITS}, got ${roundDigits}.`,
    );
  }
  return roundDigits;
}

/**
 * Round a number deterministically and normalise negative zero.
 *
 * Non-finite values are returned unchanged (JSON serialises them as `null`,
 * consistently across processes).
 */
export function roundDeterministic(value: number, digits: number): number {
  validateRoundDigits(digits);
  if (!Number.isFinite(value)) return value;
  if (value === 0) return 0; // normalises -0 to +0
  const factor = 10 ** digits;
  const scaled = value * factor;
  if (!Number.isFinite(scaled)) return value;
  const rounded = Math.round(scaled) / factor;
  return Object.is(rounded, -0) ? 0 : rounded;
}

/**
 * Return a rounded copy of a forecast output.
 *
 * When `roundDigits` is `null`, returns the input unchanged.  Works for both
 * `ForecastOutput` and `CovariateForecastOutput` (its `xregOutputs` field is
 * rounded when present).
 */
export function roundForecastOutput<T extends ForecastOutput>(
  output: T,
  roundDigits: number | null,
): T {
  const digits = validateRoundDigits(roundDigits);
  if (digits === null) return output;

  const mapSeries = (series: Float32Array): Float32Array => {
    const out = new Float32Array(series.length);
    for (let i = 0; i < series.length; i++) {
      out[i] = roundDeterministic(series[i]!, digits);
    }
    return out;
  };

  const result = {
    ...output,
    pointForecast: output.pointForecast.map(mapSeries),
    quantileForecast: output.quantileForecast.map((quantiles) => quantiles.map(mapSeries)),
  } as T;
  if (output.backcast) {
    result.backcast = output.backcast.map(mapSeries);
  }
  const extra = output as T & { xregOutputs?: Float32Array[] };
  const resultExtra = result as T & { xregOutputs?: Float32Array[] };
  if (Array.isArray(extra.xregOutputs)) {
    resultExtra.xregOutputs = extra.xregOutputs.map(mapSeries);
  }
  return result;
}

/**
 * Recursively convert a value into a JSON-safe canonical form:
 *
 * - typed arrays become plain arrays of numbers (rounded when requested);
 * - object keys are sorted lexicographically;
 * - `-0` becomes `0`;
 * - excluded / wall-clock keys are dropped;
 * - `undefined` object properties are omitted (matching JSON semantics).
 */
export function canonicalizeValue(
  value: unknown,
  options: DeterministicSerializeOptions = {},
): unknown {
  const digits = validateRoundDigits(options.roundDigits);
  const excludeWallClock = options.excludeWallClock ?? true;
  const wallClockFields = options.wallClockFields ?? DEFAULT_WALL_CLOCK_FIELDS;
  const excluded = new Set<string>([
    ...(excludeWallClock ? wallClockFields : []),
    ...(options.extraExcludedFields ?? []),
  ]);

  const normalizeNumber = (n: number): number => {
    if (digits !== null) return roundDeterministic(n, digits);
    return Object.is(n, -0) ? 0 : n;
  };

  const visit = (current: unknown): unknown => {
    if (current === null || current === undefined) return current;
    if (typeof current === 'number') return normalizeNumber(current);
    if (typeof current === 'string' || typeof current === 'boolean') return current;
    if (current instanceof Date) return current.toISOString();
    if (typeof ArrayBuffer !== 'undefined' && ArrayBuffer.isView(current)) {
      const view = current as unknown as { length: number; [index: number]: number };
      const out = new Array<number>(view.length);
      for (let i = 0; i < view.length; i++) out[i] = normalizeNumber(view[i]!);
      return out;
    }
    if (Array.isArray(current)) {
      return current.map(visit);
    }
    if (typeof current === 'object') {
      const obj = current as Record<string, unknown>;
      const out: Record<string, unknown> = {};
      for (const key of Object.keys(obj).sort()) {
        if (excluded.has(key)) continue;
        const child = obj[key];
        if (child === undefined) continue;
        out[key] = visit(child);
      }
      return out;
    }
    return undefined;
  };

  return visit(value);
}

/**
 * Serialize a forecast output to canonical JSON.
 *
 * Object keys are sorted, typed arrays become JSON arrays, rounding is
 * optional, and wall-clock metadata fields are excluded by default.  Identical
 * forecasts therefore produce byte-identical JSON across processes.
 */
export function serializeForecast(
  output: ForecastOutput & Record<string, unknown>,
  options: DeterministicSerializeOptions = {},
): string {
  return JSON.stringify(canonicalizeValue(output, options));
}

/**
 * Compute a deterministic 32-bit FNV-1a fingerprint of a canonical forecast.
 *
 * Returns an 8-character lowercase hex string.  Useful for cheap
 * reproducibility assertions across runs and processes.
 */
export function forecastFingerprint(
  output: ForecastOutput & Record<string, unknown>,
  options: DeterministicSerializeOptions = {},
): string {
  const json = serializeForecast(output, options);
  let hash = 0x811c9dc5;
  for (let i = 0; i < json.length; i++) {
    hash ^= json.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}
