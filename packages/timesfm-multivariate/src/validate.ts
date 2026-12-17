/**
 * Validation and serialization for {@link DependenceModel}.
 *
 * Deserialized models must be structurally valid and contain a
 * positive-definite correlation matrix before they reach the sampler.
 */

import { ConfigValidationError } from '@agentix-e/timesfm-core';
import { cholesky } from './linalg';
import type { DependenceDiagnostics, DependenceModel } from './types';

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isPositiveInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0;
}

function assertFiniteNumberArray(value: unknown, length: number, name: string): number[] {
  if (!Array.isArray(value) || value.length !== length) {
    throw new ConfigValidationError(`${name} must be an array of length ${length}.`);
  }
  for (let i = 0; i < length; i++) {
    if (!isFiniteNumber(value[i])) {
      throw new ConfigValidationError(`${name}[${i}] must be a finite number.`);
    }
  }
  return value as number[];
}

function assertCorrelationMatrix(value: unknown, n: number): number[][] {
  if (!Array.isArray(value) || value.length !== n) {
    throw new ConfigValidationError(`correlation must be a ${n}x${n} matrix.`);
  }
  const matrix: number[][] = [];
  for (let r = 0; r < n; r++) {
    const row = value[r];
    if (!Array.isArray(row) || row.length !== n) {
      throw new ConfigValidationError(`correlation row ${r} must have length ${n}.`);
    }
    for (let c = 0; c < n; c++) {
      if (!isFiniteNumber(row[c])) {
        throw new ConfigValidationError(`correlation[${r}][${c}] must be a finite number.`);
      }
    }
    matrix.push(row as number[]);
  }
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      if (Math.abs(matrix[r]![c]! - matrix[c]![r]!) > 1e-6) {
        throw new ConfigValidationError(`correlation must be symmetric at [${r}][${c}].`);
      }
    }
    if (Math.abs(matrix[r]![r]! - 1) > 1e-4) {
      throw new ConfigValidationError(`correlation diagonal at [${r}] must be 1.`);
    }
  }
  // Throws ConfigValidationError when the matrix is not positive definite.
  cholesky(matrix);
  return matrix;
}

function assertCoefficients(value: unknown, n: number, mode: string): number[][][] {
  if (!Array.isArray(value)) {
    throw new ConfigValidationError('coefficients must be an array.');
  }
  if (mode === 'var' && value.length === 0) {
    throw new ConfigValidationError('VAR dependence model must contain at least one lag.');
  }
  if (mode === 'copula' && value.length !== 0) {
    throw new ConfigValidationError('Copula dependence model must not contain VAR coefficients.');
  }
  const lags: number[][][] = [];
  for (let l = 0; l < value.length; l++) {
    const lag = value[l];
    if (!Array.isArray(lag) || lag.length !== n) {
      throw new ConfigValidationError(`coefficients[${l}] must have ${n} output matrices.`);
    }
    const matrices: number[][] = [];
    for (let i = 0; i < n; i++) {
      const row = lag[i];
      if (!Array.isArray(row) || row.length !== n) {
        throw new ConfigValidationError(`coefficients[${l}][${i}] must have length ${n}.`);
      }
      for (let j = 0; j < n; j++) {
        if (!isFiniteNumber(row[j])) {
          throw new ConfigValidationError(
            `coefficients[${l}][${i}][${j}] must be a finite number.`,
          );
        }
      }
      matrices.push(row as number[]);
    }
    lags.push(matrices);
  }
  return lags;
}

function assertDiagnostics(value: unknown, n: number): DependenceDiagnostics {
  if (!isRecord(value)) {
    throw new ConfigValidationError('diagnostics must be an object.');
  }
  if (!isPositiveInteger(value.nOrigins)) {
    throw new ConfigValidationError('diagnostics.nOrigins must be a positive integer.');
  }
  if (!isPositiveInteger(value.nHorizon)) {
    throw new ConfigValidationError('diagnostics.nHorizon must be a positive integer.');
  }
  if (value.nVariates !== n) {
    throw new ConfigValidationError('diagnostics.nVariates must match nVariates.');
  }
  if (!isFiniteNumber(value.shrinkage)) {
    throw new ConfigValidationError('diagnostics.shrinkage must be a finite number.');
  }
  if (
    typeof value.selectedLag !== 'number' ||
    !Number.isInteger(value.selectedLag) ||
    value.selectedLag < 0
  ) {
    throw new ConfigValidationError('diagnostics.selectedLag must be a non-negative integer.');
  }
  if (!isFiniteNumber(value.spectralRadius) || value.spectralRadius < 0) {
    throw new ConfigValidationError('diagnostics.spectralRadius must be a non-negative number.');
  }
  if (value.bicVar !== null && !isFiniteNumber(value.bicVar)) {
    throw new ConfigValidationError('diagnostics.bicVar must be finite or null.');
  }
  if (value.copulaLogLik !== null && !isFiniteNumber(value.copulaLogLik)) {
    throw new ConfigValidationError('diagnostics.copulaLogLik must be finite or null.');
  }
  if (value.df !== null && (!isFiniteNumber(value.df) || value.df <= 0)) {
    throw new ConfigValidationError('diagnostics.df must be positive or null.');
  }
  return {
    nOrigins: value.nOrigins,
    nHorizon: value.nHorizon,
    nVariates: n,
    shrinkage: value.shrinkage,
    selectedLag: value.selectedLag,
    spectralRadius: value.spectralRadius,
    bicVar: value.bicVar as number | null,
    copulaLogLik: value.copulaLogLik as number | null,
    df: value.df as number | null,
  };
}

/**
 * Validate an untrusted value as a {@link DependenceModel}.
 *
 * @throws ConfigValidationError when any structural or numerical check fails.
 */
export function validateDependenceModel(input: unknown): DependenceModel {
  if (!isRecord(input)) {
    throw new ConfigValidationError('Dependence model must be a JSON object.');
  }
  if (input.version !== 1) {
    throw new ConfigValidationError(
      `Dependence model must be a JSON object with version 1, got version ${String(input.version)}.`,
    );
  }
  if (!isPositiveInteger(input.nVariates)) {
    throw new ConfigValidationError('nVariates must be a positive integer.');
  }
  if (!isPositiveInteger(input.horizon)) {
    throw new ConfigValidationError('horizon must be a positive integer.');
  }
  const n = input.nVariates;
  const mode = input.mode;
  if (mode !== 'var' && mode !== 'copula') {
    throw new ConfigValidationError(`mode must be "var" or "copula", got ${String(mode)}.`);
  }
  const copula = input.copula;
  if (copula !== 'gaussian' && copula !== 't') {
    throw new ConfigValidationError(`copula must be "gaussian" or "t", got ${String(copula)}.`);
  }
  let df: number | null;
  if (input.df === null) {
    df = null;
  } else if (isFiniteNumber(input.df) && input.df > 0) {
    df = input.df;
  } else {
    throw new ConfigValidationError('df must be a positive finite number or null.');
  }
  if (mode === 'var' && copula !== 'gaussian') {
    throw new ConfigValidationError('VAR dependence models require the Gaussian copula.');
  }
  if (mode === 'var' && df !== null) {
    throw new ConfigValidationError('VAR dependence models must have df = null.');
  }
  if (copula === 'gaussian' && df !== null) {
    throw new ConfigValidationError('Gaussian copula models must have df = null.');
  }
  if (copula === 't' && df === null) {
    throw new ConfigValidationError('Student-t copula models require a positive df.');
  }
  const correlation = assertCorrelationMatrix(input.correlation, n);
  const coefficients = assertCoefficients(input.coefficients, n, mode);
  const innovationStd = assertFiniteNumberArray(input.innovationStd, n, 'innovationStd');
  if (innovationStd.some((value) => value < 0)) {
    throw new ConfigValidationError('innovationStd entries must be non-negative.');
  }
  const scales = assertFiniteNumberArray(input.scales, n, 'scales');
  if (scales.some((value) => value < 0)) {
    throw new ConfigValidationError('scales entries must be non-negative.');
  }
  if (!isFiniteNumber(input.horizonRho) || Math.abs(input.horizonRho) >= 1) {
    throw new ConfigValidationError('horizonRho must satisfy |horizonRho| < 1.');
  }
  const diagnostics = assertDiagnostics(input.diagnostics, n);
  return {
    version: 1,
    nVariates: n,
    horizon: input.horizon,
    mode,
    copula,
    df,
    correlation,
    coefficients,
    innovationStd,
    scales,
    horizonRho: input.horizonRho,
    diagnostics,
  };
}

/** Serialize a validated dependence model to JSON. */
export function serializeDependenceModel(model: DependenceModel): string {
  return JSON.stringify(validateDependenceModel(model));
}

/** Parse and validate a dependence model from JSON. */
export function deserializeDependenceModel(json: string): DependenceModel {
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new ConfigValidationError(`Invalid dependence model JSON: ${message}`);
  }
  return validateDependenceModel(parsed);
}
