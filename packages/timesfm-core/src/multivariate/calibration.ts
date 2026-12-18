/**
 * Dependence-model estimation from rolling-origin residuals.
 *
 * Calibration converts residual trajectories into per-variate mid-rank
 * pseudo-observations and normal scores, then selects either:
 *   - a Ridge VAR(p) model (BIC-selected) with Gaussian innovation copula, or
 *   - a Gaussian / Student-t copula across variates and forecast horizons.
 */

import { ConfigValidationError } from '../errors.js';
import { fitCorrelation, selectCopula } from './copula.js';
import { clamp, midRankUniforms, normInv, populationStd } from './stats.js';
import type {
  CopulaType,
  DependenceDiagnostics,
  DependenceFitOptions,
  DependenceModel,
  ResidualTensor,
} from './types.js';
import { fitVarModel } from './var.js';
import { validateDependenceModel } from './validate.js';

function validateResidualTensor(residuals: ResidualTensor): {
  nOrigins: number;
  horizon: number;
  nVariates: number;
} {
  if (!Array.isArray(residuals)) {
    throw new ConfigValidationError('Residual tensor must contain at least two origins.');
  }
  if (residuals.length > 0) {
    if (!Array.isArray(residuals[0]) || residuals[0]!.length < 1) {
      throw new ConfigValidationError('Residual tensor must contain at least one horizon step.');
    }
  }
  if (residuals.length < 2) {
    throw new ConfigValidationError('Residual tensor must contain at least two origins.');
  }
  const nOrigins = residuals.length;
  const horizon = residuals[0]!.length;
  const nVariates = residuals[0]![0]?.length ?? 0;
  if (nVariates < 1) {
    throw new ConfigValidationError('Residual tensor must contain at least one variate.');
  }
  for (let o = 0; o < nOrigins; o++) {
    const origin = residuals[o];
    if (!Array.isArray(origin) || origin.length !== horizon) {
      throw new ConfigValidationError(
        `Residual tensor origin ${o} must have ${horizon} horizon steps.`,
      );
    }
    for (let h = 0; h < horizon; h++) {
      const row = origin[h];
      if (!Array.isArray(row) || row.length !== nVariates) {
        throw new ConfigValidationError(
          `Residual tensor entry [${o}][${h}] must have ${nVariates} variates.`,
        );
      }
      for (let i = 0; i < nVariates; i++) {
        if (!Number.isFinite(row[i]!)) {
          throw new ConfigValidationError(
            `Residual tensor contains a non-finite value at [${o}][${h}][${i}].`,
          );
        }
      }
    }
  }
  return { nOrigins, horizon, nVariates };
}

function validateFitOptions(options: DependenceFitOptions): void {
  const copula = options.copula ?? 'auto';
  if (copula !== 'auto' && copula !== 'gaussian' && copula !== 't') {
    throw new ConfigValidationError(`Unknown copula "${String(copula)}". Use gaussian, t or auto.`);
  }
  const temporal = options.temporalModel ?? 'auto';
  if (temporal !== 'auto' && temporal !== 'var' && temporal !== 'copula') {
    throw new ConfigValidationError(
      `Unknown temporalModel "${String(temporal)}". Use auto, var or copula.`,
    );
  }
  const maxLag = options.maxLag ?? 2;
  if (!Number.isInteger(maxLag) || maxLag < 0) {
    throw new ConfigValidationError(`maxLag must be a non-negative integer, got ${maxLag}.`);
  }
  const ridge = options.ridge ?? 1e-3;
  if (!Number.isFinite(ridge) || ridge < 0) {
    throw new ConfigValidationError(`ridge must be a non-negative finite number, got ${ridge}.`);
  }
  const retention = options.varianceRetention ?? 0.98;
  if (!(retention > 0 && retention <= 1)) {
    throw new ConfigValidationError(`varianceRetention must be in (0, 1], got ${retention}.`);
  }
  if (options.df !== undefined && (!Number.isFinite(options.df) || !(options.df > 0))) {
    throw new ConfigValidationError(`df must be a positive finite number, got ${options.df}.`);
  }
  if (options.dfGrid !== undefined && options.dfGrid.length === 0) {
    throw new ConfigValidationError('dfGrid must not be empty.');
  }
  const maxRows = options.maxLikelihoodRows;
  if (maxRows !== undefined && (!Number.isInteger(maxRows) || maxRows < 1)) {
    throw new ConfigValidationError(
      `maxLikelihoodRows must be a positive integer, got ${maxRows}.`,
    );
  }
}

/**
 * Fit the residual dependence model from residual trajectories shaped
 * [origin][horizon][variate].
 */
export function fitDependenceModel(
  residuals: ResidualTensor,
  options: DependenceFitOptions = {},
): DependenceModel {
  const { nOrigins, horizon, nVariates } = validateResidualTensor(residuals);
  validateFitOptions(options);

  const temporalModel = options.temporalModel ?? 'auto';
  const copulaOption = options.copula ?? 'auto';
  const maxLag = options.maxLag ?? 2;
  const ridge = options.ridge ?? 1e-3;
  const varianceRetention = options.varianceRetention ?? 0.98;

  // Per-variate mid-rank pseudo-observations and normal scores (pooled over
  // origins and horizons), then reshaped back to the residual tensor layout.
  const flatRaw: number[][] = [];
  for (let i = 0; i < nVariates; i++) flatRaw.push([]);
  for (let o = 0; o < nOrigins; o++) {
    for (let h = 0; h < horizon; h++) {
      for (let i = 0; i < nVariates; i++) flatRaw[i]!.push(residuals[o]![h]![i]!);
    }
  }
  const flatU: number[][] = [];
  const flatQ: number[][] = [];
  const scales: number[] = [];
  for (let i = 0; i < nVariates; i++) {
    const raw = flatRaw[i]!;
    const u = midRankUniforms(raw);
    flatU.push(u);
    flatQ.push(u.map((value) => normInv(value)));
    scales.push(populationStd(raw));
  }
  const uTensor: number[][][] = [];
  const qTensor: number[][][] = [];
  for (let o = 0; o < nOrigins; o++) {
    const originU: number[][] = [];
    const originQ: number[][] = [];
    for (let h = 0; h < horizon; h++) {
      const rowU = new Array<number>(nVariates);
      const rowQ = new Array<number>(nVariates);
      const pooledIndex = o * horizon + h;
      for (let i = 0; i < nVariates; i++) {
        rowU[i] = flatU[i]![pooledIndex]!;
        rowQ[i] = flatQ[i]![pooledIndex]!;
      }
      originU.push(rowU);
      originQ.push(rowQ);
    }
    uTensor.push(originU);
    qTensor.push(originQ);
  }

  // Center normal scores per variate for temporal correlation estimation.
  const qMeans = new Array<number>(nVariates).fill(0);
  for (let o = 0; o < nOrigins; o++) {
    for (let h = 0; h < horizon; h++) {
      for (let i = 0; i < nVariates; i++) qMeans[i] = qMeans[i]! + qTensor[o]![h]![i]!;
    }
  }
  for (let i = 0; i < nVariates; i++) {
    qMeans[i] = qMeans[i]! / (nOrigins * horizon);
  }
  let horizonRho = 0;
  if (horizon > 1) {
    let numerator = 0;
    let sumSqA = 0;
    let sumSqB = 0;
    for (let o = 0; o < nOrigins; o++) {
      for (let h = 0; h < horizon - 1; h++) {
        for (let i = 0; i < nVariates; i++) {
          const a = qTensor[o]![h]![i]! - qMeans[i]!;
          const b = qTensor[o]![h + 1]![i]! - qMeans[i]!;
          numerator += a * b;
          sumSqA += a * a;
          sumSqB += b * b;
        }
      }
    }
    const denominator = Math.sqrt(sumSqA * sumSqB);
    if (denominator > 1e-12) {
      horizonRho = clamp(numerator / denominator, -0.99, 0.99);
    }
  }

  // VAR candidate fitted on contiguous one-step residual normal scores across
  // origins (valid when calibration origins are spaced by one time step).
  let varFit: ReturnType<typeof fitVarModel> | null = null;
  if (temporalModel !== 'copula' && maxLag > 0) {
    const oneStep = qTensor.map((origin) => origin[0]!.slice());
    varFit = fitVarModel(oneStep, { maxLag, ridge, varianceRetention });
  }
  let useVar = varFit !== null && varFit.lag > 0;
  if (useVar && temporalModel === 'auto' && copulaOption === 't') {
    // An explicit Student-t request is honored by switching to copula mode.
    useVar = false;
  }
  if (temporalModel === 'var' && !useVar) {
    throw new ConfigValidationError(
      'temporalModel="var" requires sufficient observations for a non-zero BIC-selected lag.',
    );
  }
  if (useVar && temporalModel === 'var' && copulaOption === 't') {
    throw new ConfigValidationError(
      'Student-t copula cannot be combined with VAR mode; use temporalModel="copula" or copula="gaussian".',
    );
  }

  let copula: CopulaType = 'gaussian';
  let df: number | null = null;
  let correlationFit: ReturnType<typeof fitCorrelation>;
  let copulaLogLik: number | null = null;
  let bicVar: number | null = null;
  if (useVar && varFit !== null) {
    correlationFit = fitCorrelation(varFit.innovations);
    bicVar = varFit.bicByLag[varFit.lag] ?? null;
  } else {
    const rowsQ: number[][] = [];
    const rowsU: number[][] = [];
    for (let o = 0; o < nOrigins; o++) {
      for (let h = 0; h < horizon; h++) {
        rowsQ.push(qTensor[o]![h]!.slice());
        rowsU.push(uTensor[o]![h]!.slice());
      }
    }
    correlationFit = fitCorrelation(rowsQ);
    const selection = selectCopula(rowsU, correlationFit.correlation, {
      copula: copulaOption,
      df: options.df,
      dfGrid: options.dfGrid,
      maxLikelihoodRows: options.maxLikelihoodRows,
    });
    copula = selection.copula;
    df = selection.df;
    copulaLogLik = selection.logLikBest;
    if (varFit !== null) {
      const zeroLagBic = varFit.bicByLag[0] ?? null;
      bicVar = zeroLagBic !== null && Number.isFinite(zeroLagBic) ? zeroLagBic : null;
    }
  }

  const diagnostics: DependenceDiagnostics = {
    nOrigins,
    nHorizon: horizon,
    nVariates,
    shrinkage: correlationFit.shrinkage,
    selectedLag: useVar && varFit !== null ? varFit.lag : 0,
    spectralRadius: useVar && varFit !== null ? varFit.spectralRadius : 0,
    bicVar,
    copulaLogLik,
    df,
  };
  const model: DependenceModel = {
    version: 1,
    nVariates,
    horizon,
    mode: useVar ? 'var' : 'copula',
    copula,
    df,
    correlation: correlationFit.correlation,
    coefficients: useVar && varFit !== null ? varFit.coefficients : [],
    innovationStd:
      useVar && varFit !== null ? varFit.innovationStd : new Array<number>(nVariates).fill(0),
    scales,
    horizonRho: useVar ? 0 : horizonRho,
    diagnostics,
  };
  return validateDependenceModel(model);
}
