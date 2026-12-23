/**
 * Forecast request validation helpers.
 *
 * TimesFM can forecast from very short histories by left-padding the context
 * with a validity mask, but production hosts often need stricter gates before
 * invoking the model (minimum history, horizon/context ratio, compiled
 * horizon ceiling).  This module centralises those checks and produces
 * stable error codes without coupling callers to internal pipeline details.
 */

import {
  ConfigValidationError,
  HorizonExceededError,
  InvalidContextError,
  InvalidHorizonError,
  type TimesFMError,
  type TimesFMErrorCode,
} from './errors.js';
import type { Series } from './types.js';

/** Absolute minimum number of observations required in each input series. */
export const MIN_CONTEXT_LENGTH = 1;

/** Recommended minimum context — one full input patch (32 steps). */
export const RECOMMENDED_CONTEXT_LENGTH = 32;

/**
 * Recommended context-to-horizon multiplier for quality-sensitive hosts.
 *
 * With `minContextPerHorizon: 4`, a request must satisfy
 * `context.length >= 4 * horizon` (equivalently `horizon <= context.length / 4`).
 */
export const RECOMMENDED_MIN_CONTEXT_PER_HORIZON = 4;

/** Minimal forecast request shape accepted by the validator. */
export interface ForecastRequestLike {
  horizon: number;
  inputs: readonly Series[];
}

/** Options controlling {@link validateForecastRequest}. */
export interface ForecastValidationOptions {
  /** Compiled maximum horizon. When set, `horizon > maxHorizon` is rejected. */
  maxHorizon?: number;
  /**
   * Minimum observations required per input series. Positive integer.
   * Default `1` (see {@link MIN_CONTEXT_LENGTH}).
   */
  minContextLength?: number;
  /**
   * Optional minimum context-to-horizon multiplier. When greater than zero,
   * each series must satisfy `series.length >= horizon * minContextPerHorizon`.
   * Use `4` to enforce `horizon <= context.length / 4`. Default `0` (disabled).
   */
  minContextPerHorizon?: number;
}

/** A single validation failure with a stable error code. */
export interface ForecastValidationIssue {
  /** Stable error code matching the error thrown by {@link assertForecastable}. */
  code: TimesFMErrorCode;
  /** Human-readable explanation. */
  message: string;
  /** Index of the offending series, when the issue is series-specific. */
  seriesIndex?: number;
}

function normalizeOptions(options: ForecastValidationOptions): Required<
  Pick<ForecastValidationOptions, 'minContextLength' | 'minContextPerHorizon'>
> & {
  maxHorizon?: number;
} {
  const minContextLength = options.minContextLength ?? MIN_CONTEXT_LENGTH;
  if (!Number.isInteger(minContextLength) || minContextLength < 1) {
    throw new ConfigValidationError(
      `minContextLength must be a positive integer, got ${minContextLength}.`,
    );
  }
  const minContextPerHorizon = options.minContextPerHorizon ?? 0;
  if (!Number.isFinite(minContextPerHorizon) || minContextPerHorizon < 0) {
    throw new ConfigValidationError(
      `minContextPerHorizon must be a non-negative finite number, got ${minContextPerHorizon}.`,
    );
  }
  if (
    options.maxHorizon !== undefined &&
    (!Number.isFinite(options.maxHorizon) || options.maxHorizon <= 0)
  ) {
    throw new ConfigValidationError(
      `maxHorizon must be a positive finite number, got ${options.maxHorizon}.`,
    );
  }
  return { minContextLength, minContextPerHorizon, maxHorizon: options.maxHorizon };
}

/**
 * Validate a forecast request without throwing.
 *
 * Returns every issue found (horizon and per-series context issues) so
 * callers can surface all problems at once.  An empty array means the
 * request is valid.
 */
export function validateForecastRequest(
  request: ForecastRequestLike,
  options: ForecastValidationOptions = {},
): ForecastValidationIssue[] {
  const opts = normalizeOptions(options);
  const issues: ForecastValidationIssue[] = [];

  const { horizon, inputs } = request;
  const horizonValid =
    typeof horizon === 'number' &&
    Number.isFinite(horizon) &&
    horizon > 0 &&
    Number.isInteger(horizon);

  if (!horizonValid) {
    issues.push({
      code: 'ERR_HORIZON_INVALID',
      message: `Horizon must be a positive finite integer, got ${String(horizon)}.`,
    });
  } else if (opts.maxHorizon !== undefined && horizon > opts.maxHorizon) {
    issues.push({
      code: 'ERR_HORIZON_EXCEEDED',
      message: `Horizon ${horizon} exceeds maxHorizon ${opts.maxHorizon}.`,
    });
  }

  if (!Array.isArray(inputs) || inputs.length === 0) {
    issues.push({
      code: 'ERR_CONTEXT_INVALID',
      message: 'Forecast inputs must contain at least one series.',
    });
    return issues;
  }

  for (let i = 0; i < inputs.length; i++) {
    const series = inputs[i] as unknown;
    if (
      series === null ||
      series === undefined ||
      typeof (series as { length?: unknown }).length !== 'number'
    ) {
      issues.push({
        code: 'ERR_CONTEXT_INVALID',
        message: `Input series ${i} must be an array-like series.`,
        seriesIndex: i,
      });
      continue;
    }
    const length = (series as { length: number }).length;
    if (!Number.isInteger(length) || length < opts.minContextLength) {
      issues.push({
        code: 'ERR_CONTEXT_INVALID',
        message: `Input series ${i} has length ${length}; minimum required context length is ${opts.minContextLength}.`,
        seriesIndex: i,
      });
      continue;
    }
    if (
      opts.minContextPerHorizon > 0 &&
      horizonValid &&
      length < horizon * opts.minContextPerHorizon
    ) {
      const required = horizon * opts.minContextPerHorizon;
      issues.push({
        code: 'ERR_CONTEXT_INVALID',
        message:
          `Input series ${i} has length ${length}; horizon ${horizon} requires context length ` +
          `>= ${required} (${opts.minContextPerHorizon}x horizon).`,
        seriesIndex: i,
      });
    }
  }

  return issues;
}

/** Map a validation issue to its typed error instance. */
export function forecastValidationError(issue: ForecastValidationIssue): TimesFMError {
  switch (issue.code) {
    case 'ERR_HORIZON_INVALID':
      return new InvalidHorizonError(issue.message);
    case 'ERR_HORIZON_EXCEEDED':
      return new HorizonExceededError(issue.message);
    default:
      return new InvalidContextError(issue.message);
  }
}

/**
 * Validate a forecast request and throw the first issue as a typed error.
 *
 * @throws {InvalidHorizonError} if the horizon is not a positive integer
 * @throws {HorizonExceededError} if the horizon exceeds `maxHorizon`
 * @throws {InvalidContextError} if inputs are missing or too short
 * @throws {ConfigValidationError} if the validation options themselves are invalid
 */
export function assertForecastable(
  request: ForecastRequestLike,
  options: ForecastValidationOptions = {},
): void {
  const issues = validateForecastRequest(request, options);
  if (issues.length > 0) {
    throw forecastValidationError(issues[0]!);
  }
}
