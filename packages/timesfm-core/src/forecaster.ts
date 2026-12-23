/**
 * Lifecycle-managed, deterministic forecaster wrapper.
 *
 * `createTimesfmForecaster()` wraps an already-loaded `TimesFMModel` with a
 * documented lifecycle, optional deterministic rounding/serialization, input
 * validation gates and an ordered batch API.  The underlying model is still
 * the single source of truth — callers keep ownership of the heavy ONNX
 * session and can share it across multiple forecasters.
 */

import { ConfigValidationError, ForecasterDisposedError, ModelNotCompiledError } from './errors.js';
import {
  serializeForecast,
  roundForecastOutput,
  validateRoundDigits,
  type DeterministicSerializeOptions,
} from './deterministic.js';
import {
  assertForecastable,
  forecastValidationError,
  validateForecastRequest,
} from './validation.js';
import type {
  CovariateForecastOutput,
  CovariateForecastParams,
  ForecastCallOptions,
  ForecastOutput,
  ITimesFMModel,
  Series,
} from './types.js';
import { forecastJoint as forecastJointImpl } from './multivariate/forecast.js';
import type { ForecastJointParams, JointForecastOutput } from './multivariate/types.js';

/** Model surface required by {@link TimesFMForecaster}. */
export type TimesFMForecasterModel = Pick<
  ITimesFMModel,
  | 'forecast'
  | 'forecastWithCovariates'
  | 'dispose'
  | 'isCompiled'
  | 'modelConfig'
  | 'forecastConfig'
>;

/** Options for {@link createTimesfmForecaster}. */
export interface TimesFMForecasterOptions {
  /** Loaded (and compiled) model instance. Not owned unless `ownsModel` is true. */
  model: TimesFMForecasterModel;
  /**
   * Seed used for stochastic workflows (multivariate joint sampling).
   * TimesFM univariate inference is deterministic and does not consume a seed.
   */
  seed?: number;
  /**
   * Enable deterministic rounding of forecast outputs. Default `true`; when
   * true and `roundDigits` is omitted, outputs are rounded to 6 decimals.
   * Set `false` to skip rounding (canonical serialization still normalises -0).
   */
  deterministic?: boolean;
  /**
   * Decimal precision for deterministic rounding. `null` disables rounding.
   * When omitted, defaults to `6` when `deterministic` is true and `null`
   * otherwise. Must be an integer in `[0, 12]`.
   */
  roundDigits?: number | null;
  /** Minimum observations per series. Positive integer. Default `1`. */
  minContextLength?: number;
  /**
   * Optional minimum context-to-horizon multiplier. When > 0 every series
   * must satisfy `length >= horizon * minContextPerHorizon` (e.g. `4` enforces
   * `horizon <= context.length / 4`). Default `0` (disabled).
   */
  minContextPerHorizon?: number;
  /**
   * Dispose the underlying model when `forecaster.dispose()` is called.
   * Default `false`: the model stays usable after the wrapper is disposed.
   */
  ownsModel?: boolean;
  /** Default per-call options merged under every `forecast()` call. */
  defaultForecastOptions?: ForecastCallOptions;
}

/** Default deterministic rounding precision. */
export const DEFAULT_ROUND_DIGITS = 6;

/**
 * Deterministic, lifecycle-managed wrapper around a `TimesFMModel`.
 *
 * Prefer creating one forecaster per loaded model and reusing it for the
 * process lifetime.  Call `dispose()` during graceful shutdown; the heavy
 * model is only released when `ownsModel` is true.
 */
export class TimesFMForecaster {
  private readonly _model: TimesFMForecasterModel;
  private readonly _seed: number | undefined;
  private readonly _deterministic: boolean;
  private readonly _roundDigits: number | null;
  private readonly _minContextLength: number;
  private readonly _minContextPerHorizon: number;
  private readonly _ownsModel: boolean;
  private readonly _defaultOptions: ForecastCallOptions | undefined;
  private _disposed = false;

  constructor(options: TimesFMForecasterOptions) {
    if (!options || typeof options !== 'object') {
      throw new ConfigValidationError('createTimesfmForecaster requires an options object.');
    }
    if (!options.model || typeof options.model.forecast !== 'function') {
      throw new ConfigValidationError(
        'createTimesfmForecaster requires a loaded model with a forecast() method.',
      );
    }
    if (
      options.seed !== undefined &&
      (typeof options.seed !== 'number' ||
        !Number.isFinite(options.seed) ||
        !Number.isInteger(options.seed))
    ) {
      throw new ConfigValidationError(
        `seed must be a finite integer, got ${String(options.seed)}.`,
      );
    }

    const minContextLength = options.minContextLength ?? 1;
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

    this._model = options.model;
    this._seed = options.seed;
    this._deterministic = options.deterministic ?? true;
    const defaultDigits = this._deterministic ? DEFAULT_ROUND_DIGITS : null;
    this._roundDigits = validateRoundDigits(
      options.roundDigits === undefined ? defaultDigits : options.roundDigits,
    );
    this._minContextLength = minContextLength;
    this._minContextPerHorizon = minContextPerHorizon;
    this._ownsModel = options.ownsModel ?? false;
    this._defaultOptions = options.defaultForecastOptions
      ? { ...options.defaultForecastOptions }
      : undefined;
  }

  /** Underlying model instance. */
  get model(): TimesFMForecasterModel {
    return this._model;
  }

  /** Seed used for stochastic workflows, if configured. */
  get seed(): number | undefined {
    return this._seed;
  }

  /** Whether deterministic output rounding is enabled. */
  get deterministic(): boolean {
    return this._deterministic;
  }

  /** Active rounding precision (`null` when rounding is disabled). */
  get roundDigits(): number | null {
    return this._roundDigits;
  }

  /** Minimum context length enforced on each forecast request. */
  get minContextLength(): number {
    return this._minContextLength;
  }

  /** Minimum context-to-horizon multiplier (`0` when disabled). */
  get minContextPerHorizon(): number {
    return this._minContextPerHorizon;
  }

  /** Whether `dispose()` also disposes the underlying model. */
  get ownsModel(): boolean {
    return this._ownsModel;
  }

  /** Whether `dispose()` has been called. */
  get isDisposed(): boolean {
    return this._disposed;
  }

  private _assertUsable(): void {
    if (this._disposed) {
      throw new ForecasterDisposedError(
        'Forecaster has been disposed. Create a new forecaster before forecasting.',
      );
    }
  }

  private _validationOptions(maxHorizon?: number): {
    maxHorizon?: number;
    minContextLength: number;
    minContextPerHorizon: number;
  } {
    return {
      maxHorizon,
      minContextLength: this._minContextLength,
      minContextPerHorizon: this._minContextPerHorizon,
    };
  }

  private _mergeOptions(override?: ForecastCallOptions): ForecastCallOptions | undefined {
    if (!this._defaultOptions && !override) return undefined;
    const merged: ForecastCallOptions = { ...this._defaultOptions, ...override };
    if (this._defaultOptions?.configOverrides || override?.configOverrides) {
      merged.configOverrides = {
        ...this._defaultOptions?.configOverrides,
        ...override?.configOverrides,
      };
    }
    return merged;
  }

  private _finalize<T extends ForecastOutput>(output: T): T {
    return this._roundDigits === null ? output : roundForecastOutput(output, this._roundDigits);
  }

  /**
   * Forecast one or more series and return a deterministic result.
   *
   * Validates horizon and context constraints before invoking the model.
   */
  async forecast(
    horizon: number,
    inputs: readonly Series[],
    options?: ForecastCallOptions,
  ): Promise<ForecastOutput> {
    this._assertUsable();
    if (!this._model.isCompiled) {
      throw new ModelNotCompiledError('Model not compiled. Call compile() before forecast().');
    }
    assertForecastable(
      { horizon, inputs },
      this._validationOptions(this._model.forecastConfig?.maxHorizon),
    );
    const output = await this._model.forecast(
      horizon,
      inputs as Series[],
      this._mergeOptions(options),
    );
    return this._finalize(output);
  }

  /**
   * Forecast an array of series independently, preserving input order.
   *
   * Equivalent to calling `forecast(horizon, [series])` for every element and
   * collecting the results in order. All requests are validated before any
   * inference runs; an empty input array returns an empty array.
   */
  async forecastBatch(
    inputs: readonly Series[],
    horizon: number,
    options?: ForecastCallOptions,
  ): Promise<ForecastOutput[]> {
    this._assertUsable();
    if (!Array.isArray(inputs) || inputs.length === 0) return [];
    if (!this._model.isCompiled) {
      throw new ModelNotCompiledError('Model not compiled. Call compile() before forecast().');
    }
    const issues = validateForecastRequest(
      { horizon, inputs },
      this._validationOptions(this._model.forecastConfig?.maxHorizon),
    );
    if (issues.length > 0) {
      throw forecastValidationError(issues[0]!);
    }
    const results: ForecastOutput[] = [];
    for (const series of inputs) {
      results.push(await this.forecast(horizon, [series], options));
    }
    return results;
  }

  /** Forecast with exogenous covariates through the wrapped model. */
  async forecastWithCovariates(params: CovariateForecastParams): Promise<CovariateForecastOutput> {
    this._assertUsable();
    const maxHorizon = this._model.forecastConfig?.maxHorizon;
    if (params.horizon !== undefined) {
      assertForecastable(
        { horizon: params.horizon, inputs: params.inputs },
        this._validationOptions(maxHorizon),
      );
    } else {
      // Without an explicit horizon only the minimum context gate applies.
      assertForecastable(
        { horizon: 1, inputs: params.inputs },
        { minContextLength: this._minContextLength, minContextPerHorizon: 0 },
      );
    }
    const output = await this._model.forecastWithCovariates(params);
    return this._finalize(output);
  }

  /**
   * Joint multivariate forecast with deterministic seed defaults.
   *
   * Uses the forecaster's `seed` when `params.seed` is omitted.  Rounding is
   * not applied to Monte Carlo joint samples.
   */
  async forecastJoint(params: ForecastJointParams): Promise<JointForecastOutput> {
    this._assertUsable();
    assertForecastable(
      { horizon: params.horizon, inputs: params.inputs },
      this._validationOptions(this._model.forecastConfig?.maxHorizon),
    );
    const effectiveParams: ForecastJointParams =
      params.seed === undefined && this._seed !== undefined
        ? { ...params, seed: this._seed }
        : params;
    return forecastJointImpl(this._model, effectiveParams);
  }

  /**
   * Serialize a forecast to canonical JSON using this forecaster's rounding
   * defaults.  Wall-clock metadata fields are excluded unless explicitly kept.
   */
  serialize(
    output: ForecastOutput & Record<string, unknown>,
    options: DeterministicSerializeOptions = {},
  ): string {
    return serializeForecast(output, {
      roundDigits: this._roundDigits,
      excludeWallClock: true,
      ...options,
    });
  }

  /**
   * Release wrapper state; optionally dispose the underlying model when
   * `ownsModel` is true.  Idempotent.
   */
  async dispose(): Promise<void> {
    if (this._disposed) return;
    this._disposed = true;
    if (this._ownsModel) {
      await this._model.dispose();
    }
  }
}

/**
 * Create a deterministic, lifecycle-managed forecaster around a loaded model.
 *
 * ```typescript
 * const model = await TimesFMModel.fromPretrained({ modelPath, deterministic: true });
 * model.compile(createForecastConfig());
 * const forecaster = createTimesfmForecaster({ model, seed: 42 });
 * const result = await forecaster.forecast(24, [series]);
 * const json = forecaster.serialize(result);
 * await forecaster.dispose();
 * ```
 */
export function createTimesfmForecaster(options: TimesFMForecasterOptions): TimesFMForecaster {
  return new TimesFMForecaster(options);
}
