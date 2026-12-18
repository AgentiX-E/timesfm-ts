/**
 * High-level multivariate workflows: rolling-origin calibration with any
 * marginal forecaster and joint forecasting on top of TimesFM (optionally
 * with XReg covariates).
 */

import { ConfigValidationError } from '../errors.js';
import type { CovariateForecastOutput } from '../types.js';
import { fitDependenceModel } from './calibration.js';
import { generateJointSamples } from './sampling.js';
import type {
  CalibrationOptions,
  DependenceModel,
  ForecastJointParams,
  JointForecastOutput,
  MarginalForecastModel,
  MarginalForecaster,
  ResidualTensor,
} from './types.js';
import { validateDependenceModel } from './validate.js';

function validateAlignedInputs(inputs: readonly Float32Array[], name: string): number {
  if (!Array.isArray(inputs) || inputs.length === 0) {
    throw new ConfigValidationError(`${name} must contain at least one series.`);
  }
  const length = inputs[0]!.length;
  if (length < 1) {
    throw new ConfigValidationError(`${name} series must be non-empty.`);
  }
  for (let i = 1; i < inputs.length; i++) {
    if (inputs[i]!.length !== length) {
      throw new ConfigValidationError(
        `${name} series must have equal lengths: series 0 has ${length}, series ${i} has ${inputs[i]!.length}.`,
      );
    }
  }
  return length;
}

/**
 * Calibrate a dependence model from rolling-origin residuals of any marginal
 * forecaster.
 *
 * A single batched forecast call is issued for all (origin, variate) pairs:
 * each origin truncates every input series at its cutoff, forecasts `horizon`
 * steps, and residuals are actual − point forecast.
 */
export async function calibrateDependence(
  forecaster: MarginalForecaster,
  options: CalibrationOptions,
): Promise<DependenceModel> {
  const totalLength = validateAlignedInputs(options.inputs, 'inputs');
  if (!Number.isInteger(options.horizon) || options.horizon < 1) {
    throw new ConfigValidationError(`horizon must be a positive integer, got ${options.horizon}.`);
  }
  const origins = options.origins ?? 8;
  if (!Number.isInteger(origins) || origins < 1) {
    throw new ConfigValidationError(`origins must be a positive integer, got ${origins}.`);
  }
  const stride = options.stride ?? 1;
  if (!Number.isInteger(stride) || stride < 1) {
    throw new ConfigValidationError(`stride must be a positive integer, got ${stride}.`);
  }
  const minContext = options.minContext ?? 32;
  if (!Number.isInteger(minContext) || minContext < 1) {
    throw new ConfigValidationError(`minContext must be a positive integer, got ${minContext}.`);
  }
  const firstCutoff = totalLength - options.horizon - (origins - 1) * stride;
  if (firstCutoff < minContext) {
    throw new ConfigValidationError(
      `Not enough history for ${origins} origins: earliest cutoff ${firstCutoff} is below minContext ${minContext}.`,
    );
  }
  const nVariates = options.inputs.length;
  const flatInputs: Float32Array[] = [];
  for (let o = 0; o < origins; o++) {
    const cutoff = firstCutoff + o * stride;
    for (let i = 0; i < nVariates; i++) flatInputs.push(options.inputs[i]!.slice(0, cutoff));
  }
  const output = await forecaster(flatInputs, options.horizon);
  if (
    !output ||
    !Array.isArray(output.pointForecast) ||
    output.pointForecast.length !== origins * nVariates
  ) {
    throw new ConfigValidationError(
      `Forecaster must return ${origins * nVariates} point forecasts for calibration.`,
    );
  }
  const residuals: ResidualTensor = [];
  for (let o = 0; o < origins; o++) {
    const cutoff = firstCutoff + o * stride;
    const originResiduals: number[][] = [];
    for (let h = 0; h < options.horizon; h++) {
      const row = new Array<number>(nVariates);
      for (let i = 0; i < nVariates; i++) {
        const forecast = output.pointForecast[o * nVariates + i]!;
        if (!forecast || forecast.length < options.horizon) {
          throw new ConfigValidationError(
            `Forecast for origin ${o}, variate ${i} is shorter than horizon ${options.horizon}.`,
          );
        }
        const predicted = forecast[h]!;
        if (!Number.isFinite(predicted)) {
          throw new ConfigValidationError(
            `Forecast for origin ${o}, variate ${i}, step ${h} is not finite.`,
          );
        }
        row[i] = options.inputs[i]![cutoff + h]! - predicted;
      }
      originResiduals.push(row);
    }
    residuals.push(originResiduals);
  }
  return fitDependenceModel(residuals, options.fit ?? {});
}

/**
 * Joint forecast with a TimesFM model and a fitted dependence model.
 *
 * Marginal forecasts come from `model.forecast()` or, when covariates are
 * supplied, `model.forecastWithCovariates()`. Joint sample paths are drawn
 * from the dependence model and mapped through the marginal quantiles.
 */
export async function forecastJoint(
  model: MarginalForecastModel,
  params: ForecastJointParams,
): Promise<JointForecastOutput> {
  const dependence = validateDependenceModel(params.dependence);
  validateAlignedInputs(params.inputs, 'inputs');
  if (params.inputs.length !== dependence.nVariates) {
    throw new ConfigValidationError(
      `Dependence model expects ${dependence.nVariates} variates, received ${params.inputs.length}.`,
    );
  }
  if (!Number.isInteger(params.horizon) || params.horizon < 1) {
    throw new ConfigValidationError(`horizon must be a positive integer, got ${params.horizon}.`);
  }
  let marginal;
  if (params.covariates) {
    if (params.covariates.horizon !== undefined && params.covariates.horizon !== params.horizon) {
      throw new ConfigValidationError(
        `covariates.horizon (${params.covariates.horizon}) must match horizon (${params.horizon}).`,
      );
    }
    marginal = await model.forecastWithCovariates({
      ...params.covariates,
      inputs: params.inputs,
      horizon: params.horizon,
    });
  } else {
    marginal = await model.forecast(params.horizon, params.inputs);
  }
  const sampled = generateJointSamples(marginal, dependence, {
    horizon: params.horizon,
    samples: params.samples,
    seed: params.seed,
    initialState: params.initialState,
  });
  const result: JointForecastOutput = {
    pointForecast: marginal.pointForecast,
    quantileForecast: marginal.quantileForecast,
    samples: sampled.samples,
    copula: sampled.copula,
    df: sampled.df,
    seed: sampled.seed,
    sampleCount: sampled.sampleCount,
  };
  if (marginal.backcast) result.backcast = marginal.backcast;
  const xreg = (marginal as CovariateForecastOutput).xregOutputs;
  if (Array.isArray(xreg)) result.xregOutputs = xreg;
  return result;
}
