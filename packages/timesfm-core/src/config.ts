/**
 * ForecastConfig management and validation.
 *
 * Mirrors the Python `ForecastConfig` frozen-dataclass semantics plus the
 * auto-adjustment logic in `compile()` that rounds `maxContext` and
 * `maxHorizon` to patch-size multiples.
 */

import {
  DEFAULT_FORECAST_CONFIG,
  TIMESFM_25_CONFIG,
  type ForecastConfig,
  type ModelConfig,
} from './types.js';
import { ConfigValidationError } from './errors.js';

/**
 * Validate and normalise a ForecastConfig against a ModelConfig.
 *
 * Returns a *new* object; the input is never mutated.
 *
 * Adjustments applied (matching the Python `compile()` logic):
 *  - `maxContext` rounded up to the next multiple of `inputPatchLen`.
 *  - `maxHorizon` rounded up to the next multiple of `outputPatchLen`.
 *  - If `useContinuousQuantileHead` is true, `maxHorizon` must be ≤
 *    `outputQuantileLen`.
 *
 * @throws {RangeError} if context + horizon exceeds the model's limit.
 */
export function validateAndNormalizeConfig(
  fc: ForecastConfig,
  mc: ModelConfig = TIMESFM_25_CONFIG,
): ForecastConfig {
  // --- Copy to avoid mutating the caller's object. ---
  let { maxContext, maxHorizon } = fc;

  // --- Ensure sane defaults (must run before validation & rounding) ---
  // NaN and Infinity are NOT caught by <= 0 checks, so guard them explicitly.
  if (!Number.isFinite(maxContext) || maxContext <= 0) {
    maxContext = mc.inputPatchLen;
  }
  if (!Number.isFinite(maxHorizon) || maxHorizon <= 0) {
    maxHorizon = mc.outputPatchLen;
  }

  // --- Round context to patch boundary ---
  if (maxContext % mc.inputPatchLen !== 0) {
    maxContext = Math.ceil(maxContext / mc.inputPatchLen) * mc.inputPatchLen;
  }

  // --- Round horizon to output-patch boundary ---
  if (maxHorizon % mc.outputPatchLen !== 0) {
    maxHorizon = Math.ceil(maxHorizon / mc.outputPatchLen) * mc.outputPatchLen;
  }

  // --- Validate perCoreBatchSize ---
  // NaN, 0, or negative would cause division by zero or NaN in model.forecast()
  if (!Number.isFinite(fc.perCoreBatchSize) || fc.perCoreBatchSize < 1) {
    throw new ConfigValidationError(`perCoreBatchSize must be ≥ 1, got ${fc.perCoreBatchSize}.`);
  }

  // --- ONNX graph sequence capacity ---
  // For fixed-shape graphs a larger maxContext cannot be encoded: the engine
  // would drop or misalign patches.  For dynamic-sequence graphs this is the
  // maximum supported patch count; either way reject over-capacity configs.
  const sequenceCapacity = mc.exportedPatches * mc.inputPatchLen;
  if (maxContext > sequenceCapacity) {
    throw new ConfigValidationError(
      `maxContext (${maxContext}) exceeds the ONNX model sequence capacity ` +
        `(${sequenceCapacity} = ${mc.exportedPatches} patches × ${mc.inputPatchLen} values). ` +
        `Use maxContext ≤ ${sequenceCapacity} or export a model with a larger patch dimension.`,
    );
  }

  // --- Hard limits ---
  if (maxContext + maxHorizon > mc.contextLimit) {
    throw new ConfigValidationError(
      `Context + horizon (${maxContext} + ${maxHorizon} = ${
        maxContext + maxHorizon
      }) exceeds the model's context limit (${mc.contextLimit}).`,
    );
  }

  if (fc.useContinuousQuantileHead && maxHorizon > mc.outputQuantileLen) {
    throw new ConfigValidationError(
      `Continuous quantile head requires maxHorizon ≤ ${mc.outputQuantileLen}, got ${maxHorizon}.`,
    );
  }

  return {
    ...fc,
    maxContext,
    maxHorizon,
  };
}

/**
 * Create a ForecastConfig by merging user overrides into the defaults,
 * then normalising.
 */
export function createForecastConfig(
  overrides: Partial<ForecastConfig> = {},
  mc: ModelConfig = TIMESFM_25_CONFIG,
): ForecastConfig {
  const merged: ForecastConfig = { ...DEFAULT_FORECAST_CONFIG, ...overrides };
  return validateAndNormalizeConfig(merged, mc);
}

/**
 * Check whether two ForecastConfigs are equivalent.
 *
 * Compares all fields that affect forecasting behaviour.  Useful for
 * detecting config drift in long-running pipelines and for test assertions
 * that verify config round-tripping through validateAndNormalizeConfig.
 */
export function configsEqual(a: ForecastConfig, b: ForecastConfig): boolean {
  const keys: Array<keyof ForecastConfig> = [
    'maxContext',
    'maxHorizon',
    'normalizeInputs',
    'useContinuousQuantileHead',
    'forceFlipInvariance',
    'inferIsPositive',
    'fixQuantileCrossing',
    'returnBackcast',
    'perCoreBatchSize',
  ];
  return keys.every((k) => a[k] === b[k]);
}

// ---------------------------------------------------------------------------
// Batch-size suggestion
// ---------------------------------------------------------------------------

/**
 * Options for {@link suggestBatchSize}.
 */
export interface SuggestBatchSizeOptions {
  /** Available RAM in GB (auto-detected via `os.freemem()` if omitted). */
  freeMemoryGB?: number;
  /** Fraction of free RAM to use (0–1, default 0.5). */
  memoryFraction?: number;
}

/**
 * Suggest a `perCoreBatchSize` based on available system memory.
 *
 * TimesFM 2.5 200M loads ~1.5 GB into RAM (model weights + activations).
 * Each additional batch element adds ~200 MB for intermediate tensors.
 * This function computes a safe batch size that fits within a configurable
 * fraction of free memory (default: 50 %).
 *
 * The result is clamped to [1, 16] — the model processes elements
 * concurrently via `Promise.all`, so diminishing returns apply beyond 8.
 *
 * ```typescript
 * import { suggestBatchSize, createForecastConfig } from '@agentix-e/timesfm-core';
 *
 * const bs = suggestBatchSize();
 * // or with explicit options:
 * const bs = suggestBatchSize({ freeMemoryGB: 8, memoryFraction: 0.5 });
 * const fc = createForecastConfig({ perCoreBatchSize: bs });
 * ```
 *
 * @param freeMemoryGBOrOptions  Available RAM in GB, or an options object.
 * @param memoryFractionArg      Fraction of free RAM to use (0–1, default 0.5).
 *                               Only used when the first argument is a number.
 * @returns Suggested batch size (1–16).
 */

/**
 * Detect available system memory in gigabytes without statically importing a
 * Node.js built-in module, so this module stays loadable in browsers.
 *
 * Resolution order:
 *   1. Node.js: `process.getBuiltinModule('os').freemem()` (Node >= 22).
 *   2. Browser: `navigator.deviceMemory` when exposed (Chromium).
 *   3. Unknown environment: `undefined` (callers fall back to batch size 1).
 */
function detectFreeMemoryGB(): number | undefined {
  const proc = (globalThis as { process?: { getBuiltinModule?: (id: string) => unknown } }).process;
  if (typeof proc?.getBuiltinModule === 'function') {
    try {
      const os = proc.getBuiltinModule('os') as { freemem?: () => number } | undefined;
      if (typeof os?.freemem === 'function') {
        const bytes = os.freemem();
        if (Number.isFinite(bytes) && bytes > 0) return bytes / 1024 ** 3;
      }
    } catch {
      // Fall through to browser detection / conservative default.
    }
  }
  const nav = (globalThis as { navigator?: { deviceMemory?: number } }).navigator;
  if (nav && typeof nav.deviceMemory === 'number' && Number.isFinite(nav.deviceMemory)) {
    if (nav.deviceMemory > 0) return nav.deviceMemory;
  }
  return undefined;
}

export function suggestBatchSize(
  freeMemoryGBOrOptions?: number | SuggestBatchSizeOptions,
  memoryFractionArg: number = 0.5,
): number {
  // ~1.5 GB for model + ONNX Runtime overhead
  const MODEL_OVERHEAD_GB = 1.5;
  // ~0.2 GB per additional batch element (intermediate tensors)
  const PER_BATCH_GB = 0.2;

  let freeMemoryGB: number | undefined;
  let memoryFraction: number = memoryFractionArg;

  if (typeof freeMemoryGBOrOptions === 'object' && freeMemoryGBOrOptions !== null) {
    freeMemoryGB = freeMemoryGBOrOptions.freeMemoryGB;
    memoryFraction = freeMemoryGBOrOptions.memoryFraction ?? 0.5;
  } else {
    freeMemoryGB = freeMemoryGBOrOptions;
    memoryFraction = memoryFractionArg;
  }

  if (freeMemoryGB === undefined) {
    freeMemoryGB = detectFreeMemoryGB() ?? 0;
  }

  const usableGB = freeMemoryGB * memoryFraction - MODEL_OVERHEAD_GB;
  if (usableGB <= 0) return 1;
  return Math.max(1, Math.min(16, Math.floor(usableGB / PER_BATCH_GB)));
}
