/**
 * Protocol runner: calibrates the residual dependence layer on each
 * canonical episode's history, generates joint sample paths, and computes
 * joint, aggregate and benchmark-specific marginal metrics.
 */

import { ConfigValidationError } from '../errors.js';
import type { ForecastOutput } from '../types.js';
import { calibrateDependence, forecastJoint } from '../multivariate/forecast.js';
import type { MarginalForecastModel } from '../multivariate/types.js';
import { evaluateJointForecast } from '../multivariate/evaluation.js';
import { bootstrapCI, fevMetrics, giftEvalMetrics, probtsCombinedMetrics } from './metrics.js';
import { validateEpisode } from './loaders.js';
import type {
  CanonicalEpisode,
  EpisodeProtocolResult,
  ProtocolCalibrationOptions,
  ProtocolForecaster,
  ProtocolRunnerOptions,
  QuantileForecastValues,
  SuiteEvaluationResult,
  SuiteMetricSummary,
} from './types.js';

const SUMMARY_EXTRACTORS: Readonly<Record<string, (result: EpisodeProtocolResult) => number>> = {
  energyScore: (result) => result.metrics.energyScore,
  variogramScore: (result) => result.metrics.variogramScore,
  mae: (result) => result.metrics.mae,
  coverage80: (result) => result.metrics.coverage80,
  coverage90: (result) => result.metrics.coverage90,
  'fev.MASE': (result) => result.metrics.fev.MASE,
  'fev.SQL': (result) => result.metrics.fev.SQL,
  'fev.MQL': (result) => result.metrics.fev.MQL,
  'gift.MSE[mean]': (result) => result.metrics.gift['MSE[mean]'],
  'gift.MASE[0.5]': (result) => result.metrics.gift['MASE[0.5]'],
  'gift.MSIS': (result) => result.metrics.gift.MSIS,
  'probts.CRPS': (result) => result.metrics.probts.CRPS,
  'probts.ND-Sum': (result) => result.metrics.probts['ND-Sum'],
  'probts.CRPS-Sum': (result) => result.metrics.probts['CRPS-Sum'],
  aggregateMae: (result) => result.metrics.aggregate.mae,
  aggregateCoverage80: (result) => result.metrics.aggregate.coverage80,
};

function assertPositiveInteger(value: number, name: string): void {
  if (!Number.isInteger(value) || value < 1) {
    throw new ConfigValidationError(`${name} must be a positive integer, got ${value}.`);
  }
}

function resolveCalibration(
  episode: CanonicalEpisode,
  overrides: ProtocolCalibrationOptions | undefined,
): Required<Pick<ProtocolCalibrationOptions, 'origins' | 'stride' | 'minContext'>> & {
  fit: ProtocolCalibrationOptions['fit'];
} {
  const totalLength = episode.history[0]!.length;
  const available = totalLength - episode.horizon;
  const stride = overrides?.stride ?? 1;
  assertPositiveInteger(stride, 'calibration.stride');

  if (
    overrides?.origins !== undefined ||
    overrides?.minContext !== undefined ||
    overrides?.fit !== undefined
  ) {
    const minContext =
      overrides.minContext !== undefined
        ? overrides.minContext
        : Math.max(4, Math.floor(available / 2));
    const origins =
      overrides.origins !== undefined
        ? overrides.origins
        : Math.min(8, Math.max(2, Math.floor((available - minContext) / stride) + 1));
    return { origins, stride, minContext, fit: overrides.fit };
  }

  const minContext = Math.max(4, Math.floor(available / 3));
  const maxOrigins = Math.floor((available - minContext) / stride) + 1;
  if (!Number.isFinite(maxOrigins) || maxOrigins < 2) {
    throw new ConfigValidationError(
      `Episode "${episode.id}" has insufficient history (length ${totalLength}, horizon ${episode.horizon}) ` +
        'for rolling-origin calibration; provide a longer history or explicit calibration options.',
    );
  }
  return { origins: Math.min(8, maxOrigins), stride, minContext, fit: overrides?.fit };
}

function buildCovariates(
  episode: CanonicalEpisode,
  forecaster: ProtocolForecaster,
): ForecastJointParamsCovariates | undefined {
  if (!episode.covariates || episode.covariates.length === 0) return undefined;
  if (!forecaster.forecastWithCovariates) {
    throw new ConfigValidationError(
      `Episode "${episode.id}" provides covariates but the forecaster does not implement forecastWithCovariates.`,
    );
  }
  const d = episode.variates.length;
  const dynamicNumericalCovariates: Record<string, Float32Array[]> = {};
  for (const covariate of episode.covariates) {
    if (covariate.history.length !== d || covariate.future.length !== d) {
      throw new ConfigValidationError(
        `Episode "${episode.id}" covariate "${covariate.name}" must align with ${d} variates.`,
      );
    }
    const arrays: Float32Array[] = [];
    for (let v = 0; v < d; v++) {
      const history = covariate.history[v]!;
      const future = covariate.future[v]!;
      if (history.length !== episode.history[v]!.length) {
        throw new ConfigValidationError(
          `Episode "${episode.id}" covariate "${covariate.name}" history length must match series history.`,
        );
      }
      if (future.length !== episode.horizon) {
        throw new ConfigValidationError(
          `Episode "${episode.id}" covariate "${covariate.name}" future length must equal horizon.`,
        );
      }
      const combined = new Float32Array(history.length + future.length);
      combined.set(history, 0);
      combined.set(future, history.length);
      arrays.push(combined);
    }
    dynamicNumericalCovariates[covariate.name] = arrays;
  }
  return { dynamicNumericalCovariates };
}

type ForecastJointParamsCovariates = NonNullable<Parameters<typeof forecastJoint>[1]['covariates']>;

function toForecastValues(output: ForecastOutput): QuantileForecastValues {
  return {
    pointForecast: output.pointForecast.map((series) => Array.from(series)),
    quantileForecast: output.quantileForecast.map((quantiles) =>
      quantiles.map((path) => Array.from(path)),
    ),
  };
}

function weightedSeries(
  sources: readonly Float32Array[],
  weights: readonly number[],
  horizon: number,
): Float32Array {
  const result = new Float32Array(horizon);
  for (let h = 0; h < horizon; h++) {
    let sum = 0;
    for (let v = 0; v < weights.length; v++) {
      sum += weights[v]! * sources[v]![h]!;
    }
    result[h] = sum;
  }
  return result;
}

/**
 * Evaluate a single canonical episode with a marginal forecaster.
 *
 * Rolling-origin calibration is strictly causal (history only); the final
 * forecast uses the full episode history and is scored against `future`.
 */
export async function evaluateEpisode(
  episode: CanonicalEpisode,
  forecaster: ProtocolForecaster,
  options: ProtocolRunnerOptions = {},
): Promise<EpisodeProtocolResult> {
  validateEpisode(episode);
  const samples = options.samples ?? 200;
  const seed = options.seed ?? 42;
  assertPositiveInteger(samples, 'samples');

  const d = episode.variates.length;
  const horizon = episode.horizon;
  const weights = options.aggregateWeights
    ? [...options.aggregateWeights]
    : new Array<number>(d).fill(1);
  if (weights.length !== d) {
    throw new ConfigValidationError(
      `aggregateWeights must have length ${d}, got ${weights.length}.`,
    );
  }
  for (const weight of weights) {
    if (!Number.isFinite(weight)) {
      throw new ConfigValidationError('aggregateWeights must contain finite numbers.');
    }
  }
  const inputs = episode.history.map((series) => Float32Array.from(series));
  const calibration = resolveCalibration(episode, options.calibration);

  const dependence = await calibrateDependence((batch, h) => forecaster.forecast(batch, h), {
    inputs,
    horizon,
    origins: calibration.origins,
    stride: calibration.stride,
    minContext: calibration.minContext,
    fit: calibration.fit,
  });

  const covariates = buildCovariates(episode, forecaster);
  const marginalModel: MarginalForecastModel = {
    forecast: (h, batch) => forecaster.forecast(batch, h),
    forecastWithCovariates: async (params) => {
      return forecaster.forecastWithCovariates!(params);
    },
  };
  const joint = await forecastJoint(marginalModel, {
    inputs,
    horizon,
    dependence,
    samples,
    seed,
    ...(covariates ? { covariates } : {}),
  });

  const observations = episode.future.map((series) => Float32Array.from(series));
  const jointEval = evaluateJointForecast(joint.samples, joint.pointForecast, observations);
  const forecastValues = toForecastValues(joint);
  const fev = fevMetrics(episode, forecastValues);
  const gift = giftEvalMetrics(episode, forecastValues, joint.samples);
  const probts = probtsCombinedMetrics(episode, joint.samples, {
    ...(options.aggregateWeights ? { lossWeights: options.aggregateWeights } : {}),
  });

  const aggregateSamples: Float32Array[][] = joint.samples.map((sample) => [
    weightedSeries(sample, weights, horizon),
  ]);
  const aggregatePoint: Float32Array[] = [weightedSeries(joint.pointForecast, weights, horizon)];
  const aggregateObservations: Float32Array[] = [weightedSeries(observations, weights, horizon)];
  const aggregateEval = evaluateJointForecast(
    aggregateSamples,
    aggregatePoint,
    aggregateObservations,
  );

  return {
    episodeId: episode.id,
    benchmark: episode.benchmark,
    horizon,
    variates: [...episode.variates],
    metrics: {
      energyScore: jointEval.energyScore,
      variogramScore: jointEval.variogramScore,
      mae: jointEval.mae,
      coverage80: jointEval.coverage80,
      coverage90: jointEval.coverage90,
      fev,
      gift,
      probts,
      aggregate: {
        weights,
        mae: aggregateEval.mae,
        coverage80: aggregateEval.coverage80,
        coverage90: aggregateEval.coverage90,
      },
    },
    dependence: {
      mode: dependence.mode,
      copula: dependence.copula,
      df: dependence.df,
      selectedLag: dependence.diagnostics.selectedLag,
      spectralRadius: dependence.diagnostics.spectralRadius,
    },
    provenance: {
      samples,
      seed,
      calibratedOrigins: dependence.diagnostics.nOrigins,
    },
  };
}

/**
 * Evaluate a suite of episodes and compute per-metric bootstrap intervals
 * across episodes.
 */
export async function evaluateSuite(
  episodes: readonly CanonicalEpisode[],
  forecaster: ProtocolForecaster,
  options: ProtocolRunnerOptions = {},
): Promise<SuiteEvaluationResult> {
  if (!Array.isArray(episodes) || episodes.length === 0) {
    throw new ConfigValidationError('episodes must contain at least one canonical episode.');
  }
  const results: EpisodeProtocolResult[] = [];
  for (const episode of episodes) {
    results.push(await evaluateEpisode(episode, forecaster, options));
  }
  const summary: Record<string, SuiteMetricSummary> = {};
  for (const [name, extractor] of Object.entries(SUMMARY_EXTRACTORS)) {
    const values = results.map(extractor).filter((value) => Number.isFinite(value));
    if (values.length === 0) continue;
    const interval = bootstrapCI(values, {
      resamples: options.bootstrap?.resamples,
      confidence: options.bootstrap?.confidence,
      seed: options.bootstrap?.seed,
    });
    if (interval) {
      summary[name] = {
        mean: interval.mean,
        lower: interval.lower,
        upper: interval.upper,
        n: values.length,
      };
    }
  }
  return { episodes: results, summary };
}

export { SUMMARY_EXTRACTORS };
