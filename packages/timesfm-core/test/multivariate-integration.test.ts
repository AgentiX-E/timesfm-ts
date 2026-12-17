/**
 * Integration tests for multivariate joint forecasting with the real TimesFM
 * model and XReg covariate engine.
 *
 * Excluded from the unit tier; runs in the integration tier (vitest.config.ts).
 */

import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { TimesFMModel, createForecastConfig, type ForecastOutput } from '@agentix-e/timesfm-core';
import {
  aggregateSampleQuantiles,
  calibrateDependence,
  deserializeDependenceModel,
  evaluateJointForecast,
  eventProbability,
  forecastJoint,
  serializeDependenceModel,
  type DependenceModel,
  type MarginalForecastModel,
} from '../src/multivariate/index';
import { getTestModelPath } from '../../timesfm-core/test/helpers';

const MODEL_PATH = getTestModelPath();
const skipTests = process.env.VITEST_SKIP_ONNX_TESTS === 'true' || !MODEL_PATH;
const describeIf = skipTests ? describe.skip : describe;

const SERIES_LENGTH = 160;
const HORIZON = 8;
const FORECAST_INPUT_LENGTH = SERIES_LENGTH - HORIZON;

function buildSeries(): Float32Array[] {
  const common = new Float32Array(SERIES_LENGTH);
  const first = new Float32Array(SERIES_LENGTH);
  const second = new Float32Array(SERIES_LENGTH);
  for (let t = 0; t < SERIES_LENGTH; t++) {
    common[t] = 50 + 10 * Math.sin(t * 0.17) + 4 * Math.cos(t * 0.05) + 0.03 * t;
    first[t] = common[t]! + 1.5 * Math.sin(t * 0.9) + 0.4 * Math.cos(t * 1.7);
    second[t] = 0.7 * common[t]! + 15 + 1.2 * Math.cos(t * 0.8) + 0.3 * Math.sin(t * 2.1);
  }
  return [first, second];
}

describeIf('multivariate joint forecasting (integration)', () => {
  let model: TimesFMModel;
  let series: Float32Array[];
  let dependence: DependenceModel;

  beforeAll(async () => {
    model = await TimesFMModel.fromPretrained({ modelPath: MODEL_PATH! });
    model.compile(
      createForecastConfig({
        maxContext: 256,
        maxHorizon: 64,
        normalizeInputs: true,
        inferIsPositive: false,
        perCoreBatchSize: 2,
      }),
    );
    series = buildSeries();
    const forecaster = async (inputs: Float32Array[], horizon: number) =>
      model.forecast(horizon, inputs);
    dependence = await calibrateDependence(forecaster, {
      inputs: series,
      horizon: HORIZON,
      origins: 4,
      stride: 2,
      minContext: 64,
      fit: { temporalModel: 'copula', copula: 'gaussian' },
    });
  }, 120000);

  afterAll(async () => {
    if (model) await model.dispose();
  });

  it('calibrates a valid dependence model from rolling origins', () => {
    expect(dependence.version).toBe(1);
    expect(dependence.nVariates).toBe(2);
    expect(dependence.horizon).toBe(HORIZON);
    expect(dependence.mode).toBe('copula');
    expect(dependence.copula).toBe('gaussian');
    expect(dependence.df).toBeNull();
    expect(dependence.diagnostics.nOrigins).toBe(4);
    expect(dependence.diagnostics.nHorizon).toBe(HORIZON);
    expect(dependence.correlation).toHaveLength(2);
    expect(dependence.correlation[0]![0]).toBe(1);
    expect(dependence.correlation[1]![1]).toBe(1);
    expect(dependence.correlation[0]![1]).toBeCloseTo(dependence.correlation[1]![0]!, 8);
    expect(Math.abs(dependence.correlation[0]![1]!)).toBeLessThanOrEqual(1);
    expect(dependence.scales.every((value) => Number.isFinite(value) && value >= 0)).toBe(true);
    expect(Number.isFinite(dependence.horizonRho)).toBe(true);
    expect(Math.abs(dependence.horizonRho)).toBeLessThan(1);
  }, 120000);

  it('forecasts jointly and produces reproducible sample paths', async () => {
    const adapter: MarginalForecastModel = {
      forecast: (horizon, inputs) => model.forecast(horizon, inputs),
      forecastWithCovariates: (params) => model.forecastWithCovariates(params),
    };
    const history = series.map((values) => values.slice(0, FORECAST_INPUT_LENGTH));
    const restored = deserializeDependenceModel(serializeDependenceModel(dependence));
    const first = await forecastJoint(adapter, {
      inputs: history,
      horizon: HORIZON,
      dependence: restored,
      samples: 120,
      seed: 11,
    });
    const second = await forecastJoint(adapter, {
      inputs: history,
      horizon: HORIZON,
      dependence: restored,
      samples: 120,
      seed: 11,
    });
    expect(first.pointForecast).toHaveLength(2);
    expect(first.pointForecast[0]).toHaveLength(HORIZON);
    expect(first.quantileForecast).toHaveLength(2);
    expect(first.quantileForecast[0]).toHaveLength(10);
    expect(first.quantileForecast[0]![0]).toHaveLength(HORIZON);
    expect(first.samples).toHaveLength(120);
    expect(first.samples[0]).toHaveLength(2);
    expect(first.samples[0]![0]).toHaveLength(HORIZON);
    expect(first.sampleCount).toBe(120);
    expect(first.seed).toBe(11);
    expect(first.copula).toBe('gaussian');
    expect(first.df).toBeNull();
    for (let s = 0; s < 120; s++) {
      for (let i = 0; i < 2; i++) {
        for (let h = 0; h < HORIZON; h++) {
          expect(Number.isFinite(first.samples[s]![i]![h]!)).toBe(true);
          expect(first.samples[s]![i]![h]).toBe(second.samples[s]![i]![h]);
        }
      }
    }
    const aggregate = aggregateSampleQuantiles(first.samples, [0.5, 0.5], [0.1, 0.5, 0.9]);
    expect(aggregate.pointForecast).toHaveLength(HORIZON);
    expect(aggregate.quantileForecast).toHaveLength(3);
    expect(aggregate.levels).toEqual([0.1, 0.5, 0.9]);
    for (let h = 0; h < HORIZON; h++) {
      expect(Number.isFinite(aggregate.pointForecast[h]!)).toBe(true);
      expect(aggregate.quantileForecast[0]![h]!).toBeLessThanOrEqual(
        aggregate.quantileForecast[1]![h]!,
      );
      expect(aggregate.quantileForecast[1]![h]!).toBeLessThanOrEqual(
        aggregate.quantileForecast[2]![h]!,
      );
    }
    const probability = eventProbability(
      first.samples,
      (paths) => paths[0]![0]! > 0 && paths[1]![0]! > 0,
    );
    expect(probability).toBeGreaterThanOrEqual(0);
    expect(probability).toBeLessThanOrEqual(1);
  }, 120000);

  it('evaluates joint metrics against held-out observations', async () => {
    const adapter: MarginalForecastModel = {
      forecast: (horizon, inputs) => model.forecast(horizon, inputs),
      forecastWithCovariates: (params) => model.forecastWithCovariates(params),
    };
    const history = series.map((values) => values.slice(0, FORECAST_INPUT_LENGTH));
    const observations = series.map((values) => values.slice(FORECAST_INPUT_LENGTH));
    const result = await forecastJoint(adapter, {
      inputs: history,
      horizon: HORIZON,
      dependence,
      samples: 100,
      seed: 5,
    });
    const metrics = evaluateJointForecast(result.samples, result.pointForecast, observations);
    expect(metrics.energyScore).toBeGreaterThanOrEqual(0);
    expect(Number.isFinite(metrics.energyScore)).toBe(true);
    expect(metrics.variogramScore).toBeGreaterThanOrEqual(0);
    expect(Number.isFinite(metrics.variogramScore)).toBe(true);
    expect(metrics.mae).toBeGreaterThanOrEqual(0);
    expect(metrics.mae).toBeLessThan(25);
    expect(metrics.coverage80).toBeGreaterThanOrEqual(0);
    expect(metrics.coverage80).toBeLessThanOrEqual(1);
    expect(metrics.coverage90).toBeGreaterThanOrEqual(0);
    expect(metrics.coverage90).toBeLessThanOrEqual(1);
  }, 120000);

  it('forwards static and dynamic covariates with explicit horizon', async () => {
    const adapter: MarginalForecastModel = {
      forecast: (horizon: number, inputs: Float32Array[]): Promise<ForecastOutput> =>
        model.forecast(horizon, inputs),
      forecastWithCovariates: (params) => model.forecastWithCovariates(params),
    };
    const history = series.map((values) => values.slice(0, FORECAST_INPUT_LENGTH));
    const staticResult = await forecastJoint(adapter, {
      inputs: history,
      horizon: HORIZON,
      dependence,
      samples: 20,
      seed: 2,
      covariates: {
        staticNumericalCovariates: { level: [1, 0.5] },
        xregMode: 'xreg + timesfm',
      },
    });
    expect(staticResult.pointForecast[0]).toHaveLength(HORIZON);
    expect(staticResult.xregOutputs).toHaveLength(2);
    expect(staticResult.xregOutputs![0]).toHaveLength(HORIZON);
    expect(staticResult.samples).toHaveLength(20);

    const dynamicCovariates = series.map((_values) =>
      Float32Array.from({ length: FORECAST_INPUT_LENGTH + HORIZON }, (_, t) => Math.sin(t * 0.1)),
    );
    const dynamicResult = await forecastJoint(adapter, {
      inputs: history,
      horizon: HORIZON,
      dependence,
      samples: 20,
      seed: 2,
      covariates: {
        dynamicNumericalCovariates: { driver: dynamicCovariates },
        xregMode: 'xreg + timesfm',
      },
    });
    expect(dynamicResult.pointForecast[0]).toHaveLength(HORIZON);
    expect(dynamicResult.xregOutputs).toHaveLength(2);
    expect(dynamicResult.xregOutputs![1]).toHaveLength(HORIZON);
    expect(dynamicResult.samples).toHaveLength(20);
  }, 120000);
});
