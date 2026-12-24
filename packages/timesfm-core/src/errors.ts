/**
 * Typed error hierarchy for timesfm-ts.
 *
 * All project errors extend `TimesFMError` so callers can catch them with a
 * single `instanceof` check.  Every error also carries a stable
 * machine-readable `code` from {@link ERROR_CODES} so host integrations can
 * map failures without parsing messages.
 *
 * Backward-compatible: every error class extends the built-in `Error`, so
 * existing `instanceof Error` / `rejects.toThrow()` assertions are
 * unaffected.
 */

// ---------------------------------------------------------------------------
// Stable error codes
// ---------------------------------------------------------------------------

/**
 * Stable error codes emitted by `error.code` on every {@link TimesFMError}.
 *
 * Codes are part of the public contract: they are never reused for a
 * different meaning and are stable across releases.
 */
export const ERROR_CODES = {
  /** Generic base error code. */
  TIMESFM_ERROR: 'ERR_TIMESFM',
  /** The model is not compiled. */
  MODEL_NOT_COMPILED: 'ERR_MODEL_NOT_COMPILED',
  /** The model file or model path is missing. */
  MODEL_NOT_FOUND: 'ERR_MODEL_NOT_FOUND',
  /** No inference runtime is available (optional package not installed). */
  RUNTIME_UNAVAILABLE: 'ERR_RUNTIME_UNAVAILABLE',
  /** Configuration validation failed. */
  CONFIG_INVALID: 'ERR_CONFIG_INVALID',
  /** The forecast horizon is not a positive finite integer. */
  HORIZON_INVALID: 'ERR_HORIZON_INVALID',
  /** The forecast horizon exceeds the compiled maximum. */
  HORIZON_EXCEEDED: 'ERR_HORIZON_EXCEEDED',
  /** Input context is empty or shorter than the required minimum. */
  CONTEXT_INVALID: 'ERR_CONTEXT_INVALID',
  /** Model download failed. */
  DOWNLOAD_FAILED: 'ERR_DOWNLOAD_FAILED',
  /** Proxy authentication failed (HTTP 407). */
  PROXY_AUTH: 'ERR_PROXY_AUTH',
  /** Downloaded file integrity verification failed. */
  CHECKSUM_MISMATCH: 'ERR_CHECKSUM_MISMATCH',
  /** Inference runtime execution failed. */
  INFERENCE_FAILED: 'ERR_INFERENCE_FAILED',
  /** Hierarchy definition is invalid. */
  HIERARCHY_INVALID: 'ERR_HIERARCHY_INVALID',
  /** Covariate / regression engine failure. */
  COVARIATE: 'ERR_COVARIATE',
  /** A forecaster instance was used after disposal. */
  FORECASTER_DISPOSED: 'ERR_FORECASTER_DISPOSED',
  /** LLM advisor request, response or configuration failed. */
  LLM_ADVISOR: 'ERR_LLM_ADVISOR',
  /** Agentic advisor tool loop, policy or plan validation failed. */
  AGENTIC_ADVISOR: 'ERR_AGENTIC_ADVISOR',
} as const;

/** Union of all stable error codes. */
export type TimesFMErrorCode = (typeof ERROR_CODES)[keyof typeof ERROR_CODES];

// ---------------------------------------------------------------------------
// Root
// ---------------------------------------------------------------------------

/** Base class for all TimesFM errors. */
export class TimesFMError extends Error {
  /** Stable machine-readable error code. */
  public readonly code: TimesFMErrorCode;

  constructor(message?: string, code: TimesFMErrorCode = ERROR_CODES.TIMESFM_ERROR) {
    super(message);
    this.name = 'TimesFMError';
    this.code = code;
  }
}

/**
 * Type guard for the TimesFM error hierarchy.
 *
 * Uses both `instanceof` and a duck-typed `code` check so errors created in
 * another realm (e.g. a bundled copy of timesfm-core) are still recognised.
 */
export function isTimesFMError(error: unknown): error is TimesFMError {
  if (error instanceof TimesFMError) return true;
  if (typeof error !== 'object' || error === null) return false;
  const candidate = error as { code?: unknown; message?: unknown };
  return (
    typeof candidate.message === 'string' &&
    typeof candidate.code === 'string' &&
    candidate.code.startsWith('ERR_')
  );
}

// ---------------------------------------------------------------------------
// Model lifecycle
// ---------------------------------------------------------------------------

/** The model has not been compiled yet. */
export class ModelNotCompiledError extends TimesFMError {
  constructor(message?: string) {
    super(message, ERROR_CODES.MODEL_NOT_COMPILED);
    this.name = 'ModelNotCompiledError';
  }
}

/** The model path is required but was not provided, or the model file is missing. */
export class ModelNotFoundError extends TimesFMError {
  constructor(message?: string) {
    super(message, ERROR_CODES.MODEL_NOT_FOUND);
    this.name = 'ModelNotFoundError';
  }
}

/**
 * No inference runtime is available for the requested operation.
 *
 * Thrown by `TimesFMModel.fromPretrained()` when no `engine` is injected and
 * the optional `@agentix-e/timesfm-node` package cannot be imported.
 */
export class RuntimeUnavailableError extends TimesFMError {
  constructor(message?: string) {
    super(message, ERROR_CODES.RUNTIME_UNAVAILABLE);
    this.name = 'RuntimeUnavailableError';
  }
}

// ---------------------------------------------------------------------------
// Configuration and input validation
// ---------------------------------------------------------------------------

/** Forecast configuration validation failed. */
export class ConfigValidationError extends TimesFMError {
  constructor(message?: string, code: TimesFMErrorCode = ERROR_CODES.CONFIG_INVALID) {
    super(message, code);
    this.name = 'ConfigValidationError';
  }
}

/** The forecast horizon is not a positive finite integer. */
export class InvalidHorizonError extends ConfigValidationError {
  constructor(message?: string) {
    super(message, ERROR_CODES.HORIZON_INVALID);
    this.name = 'InvalidHorizonError';
  }
}

/** The requested horizon exceeds the compiled maxHorizon. */
export class HorizonExceededError extends TimesFMError {
  constructor(message?: string) {
    super(message, ERROR_CODES.HORIZON_EXCEEDED);
    this.name = 'HorizonExceededError';
  }
}

/** Input context is empty or shorter than the required minimum. */
export class InvalidContextError extends TimesFMError {
  constructor(message?: string) {
    super(message, ERROR_CODES.CONTEXT_INVALID);
    this.name = 'InvalidContextError';
  }
}

/** A forecaster instance was used after `dispose()` was called. */
export class ForecasterDisposedError extends TimesFMError {
  constructor(message?: string) {
    super(message, ERROR_CODES.FORECASTER_DISPOSED);
    this.name = 'ForecasterDisposedError';
  }
}

// ---------------------------------------------------------------------------
// Model download
// ---------------------------------------------------------------------------

/** Generic download failure (HTTP error, network, etc.). */
export class DownloadError extends TimesFMError {
  constructor(
    message: string,
    public readonly httpStatus: number,
    code: TimesFMErrorCode = ERROR_CODES.DOWNLOAD_FAILED,
  ) {
    super(message, code);
    this.name = 'DownloadError';
  }
}

/** Proxy authentication failed (HTTP 407). */
export class ProxyAuthError extends DownloadError {
  constructor(message: string, httpStatus: number) {
    super(message, httpStatus, ERROR_CODES.PROXY_AUTH);
    this.name = 'ProxyAuthError';
  }
}

/** Downloaded file checksum does not match the expected value. */
export class ChecksumMismatchError extends TimesFMError {
  constructor(message?: string) {
    super(message, ERROR_CODES.CHECKSUM_MISMATCH);
    this.name = 'ChecksumMismatchError';
  }
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------

/** ONNX Runtime inference failure. */
export class InferenceError extends TimesFMError {
  constructor(
    message: string,
    public readonly cause?: Error,
  ) {
    super(message, ERROR_CODES.INFERENCE_FAILED);
    this.name = 'InferenceError';
  }
}

// ---------------------------------------------------------------------------
// Hierarchical reconciliation
// ---------------------------------------------------------------------------

/** Hierarchy definition validation failure (orphan nodes, cycles, etc.). */
export class HierarchyValidationError extends TimesFMError {
  constructor(message?: string) {
    super(message, ERROR_CODES.HIERARCHY_INVALID);
    this.name = 'HierarchyValidationError';
  }
}

/** Covariate / regression engine error. */
export class CovariateError extends TimesFMError {
  constructor(message?: string) {
    super(message, ERROR_CODES.COVARIATE);
    this.name = 'CovariateError';
  }
}

// ---------------------------------------------------------------------------
// Orchestration / LLM advisor
// ---------------------------------------------------------------------------

/**
 * LLM advisor failure (missing configuration, transport error, timeout or an
 * invalid recommendation payload).  Secrets such as API keys are never
 * included in the message.
 */
export class LlmAdvisorError extends TimesFMError {
  constructor(
    message: string,
    public readonly status?: number,
    /**
     * Explicit retryability override for client-level classification.  When
     * omitted, HTTP status drives the decision (408/429/5xx and transport
     * failures without a status are retryable, other statuses are not).
     */
    public readonly retryable?: boolean,
  ) {
    super(message, ERROR_CODES.LLM_ADVISOR);
    this.name = 'LlmAdvisorError';
  }
}

/**
 * Agentic advisor failure (invalid tool loop configuration, exhausted step
 * budget without a submitted plan, or an invalid submitted plan when fallback
 * is disabled).
 */
export class AgenticAdvisorError extends TimesFMError {
  constructor(message: string) {
    super(message, ERROR_CODES.AGENTIC_ADVISOR);
    this.name = 'AgenticAdvisorError';
  }
}
