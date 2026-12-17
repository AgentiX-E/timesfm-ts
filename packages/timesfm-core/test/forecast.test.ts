import { describe, it, expect, vi } from 'vitest';
import type { ForecastOutput } from '@agentix-e/timesfm-core';
import { calibrateDependence, forecastJoint } from '../src/multivariate/forecast';
import { serializeDependenceModel } from '../src/multivariate/validate';
import type { DependenceModel, ForecastJointParams } from '../src/multivariate/types';

function marginalOutput(nVariates: number, horizon: number, offset = 0): ForecastOutput {
  const pointForecast: Float32Array[] = [];
  const quantileForecast: Float32Array[][] = [];
  for (let i = 0; i < nVariates; i++) {
    const point = new Float32Array(horizon);
    for (let h = 0; h < horizon; h++) point[h] = offset + i * 10 + h;
    pointForecast.push(point);
    const quantiles: Float32Array[] = [];
    for (let q = 0; q < 10; q++) {
      const arr = new Float32Array(horizon);
      for (let h = 0; h < horizon; h++) arr[h] = point[h]! + (q - 5) * 0.5;
      quantiles.push(arr);
    }
    quantileForecast.push(quantiles);
  }
  return { pointForecast, quantileForecast };
}

function simpleModel(nVariates = 2): DependenceModel {
  return {
    version: 1,
    nVariates,
    horizon: 2,
    mode: 'copula',
    copula: 'gaussian',
    df: null,
    correlation: Array.from({ length: nVariates }, (_, i) =>
      Array.from({ length: nVariates }, (_, j) => (i === j ? 1 : 0.5)),
    ),
    coefficients: [],
    innovationStd: new Array<number>(nVariates).fill(0),
    scales: new Array<number>(nVariates).fill(1),
    horizonRho: 0,
    diagnostics: {
      nOrigins: 5,
      nHorizon: 2,
      nVariates,
      shrinkage: 0.1,
      selectedLag: 0,
      spectralRadius: 0,
      bicVar: null,
      copulaLogLik: 0,
      df: null,
    },
  };
}

describe('calibrateDependence', () => {
  it('validates inputs and calibration window', async () => {
    const forecaster = vi.fn(async (inputs: Float32Array[], h: number) =>
      marginalOutput(inputs.length, h),
    );
    const series = [new Float32Array(20).fill(1), new Float32Array(20).fill(2)];
    await expect(calibrateDependence(forecaster, { inputs: [], horizon: 2 })).rejects.toThrow(
      /at least one series/,
    );
    await expect(
      calibrateDependence(forecaster, { inputs: [new Float32Array(0)], horizon: 1 }),
    ).rejects.toThrow(/non-empty/);
    await expect(
      calibrateDependence(forecaster, {
        inputs: [new Float32Array(10), new Float32Array(9)],
        horizon: 1,
      }),
    ).rejects.toThrow(/equal lengths/);
    await expect(calibrateDependence(forecaster, { inputs: series, horizon: 0 })).rejects.toThrow(
      /horizon/,
    );
    await expect(
      calibrateDependence(forecaster, { inputs: series, horizon: 1, origins: 0 }),
    ).rejects.toThrow(/origins/);
    await expect(
      calibrateDependence(forecaster, { inputs: series, horizon: 1, stride: 0 }),
    ).rejects.toThrow(/stride/);
    await expect(
      calibrateDependence(forecaster, { inputs: series, horizon: 1, minContext: 0 }),
    ).rejects.toThrow(/minContext/);
    await expect(
      calibrateDependence(forecaster, {
        inputs: series,
        horizon: 2,
        origins: 10,
        minContext: 12,
      }),
    ).rejects.toThrow(/Not enough history/);
    expect(forecaster).not.toHaveBeenCalled();
  });

  it('runs rolling origins with defaults and fits the model', async () => {
    const calls: Array<{ lengths: number[]; horizon: number }> = [];
    const forecaster = vi.fn(async (inputs: Float32Array[], horizon: number) => {
      calls.push({ lengths: inputs.map((x) => x.length), horizon });
      // Deterministic residual pattern.
      const output = marginalOutput(inputs.length, horizon);
      for (let i = 0; i < output.pointForecast.length; i++) {
        for (let h = 0; h < horizon; h++) {
          output.pointForecast[i]![h] = inputs[i]![inputs[i]!.length - 1]! - 0.5 + h * 0.1;
        }
      }
      return output;
    });
    const series = [
      Float32Array.from({ length: 60 }, (_, i) => Math.sin(i * 0.4) + i * 0.01),
      Float32Array.from({ length: 60 }, (_, i) => Math.cos(i * 0.3) + i * 0.02),
    ];
    const model = await calibrateDependence(forecaster, {
      inputs: series,
      horizon: 2,
    });
    expect(calls).toHaveLength(1);
    expect(calls[0]!.horizon).toBe(2);
    // 8 default origins × 2 variates; cutoffs 51, 52, ..., 58.
    expect(calls[0]!.lengths).toHaveLength(16);
    expect(calls[0]!.lengths.slice(0, 4)).toEqual([51, 51, 52, 52]);
    expect(calls[0]!.lengths.slice(-2)).toEqual([58, 58]);
    expect(model.nVariates).toBe(2);
    expect(model.diagnostics.nOrigins).toBe(8);
    expect(model.diagnostics.nHorizon).toBe(2);
  });

  it('supports explicit stride and minContext', async () => {
    const seen: number[][] = [];
    const forecaster = async (inputs: Float32Array[], horizon: number) => {
      seen.push(inputs.map((input) => input.length));
      return marginalOutput(inputs.length, horizon);
    };
    const series = [new Float32Array(20).fill(1), new Float32Array(20).fill(2)];
    const model = await calibrateDependence(forecaster, {
      inputs: series,
      horizon: 2,
      origins: 3,
      stride: 2,
      minContext: 10,
      fit: { temporalModel: 'copula', copula: 'gaussian' },
    });
    // Cutoffs are 14, 16 and 18 for each of the two variates.
    expect(seen).toHaveLength(1);
    expect(seen[0]).toEqual([14, 14, 16, 16, 18, 18]);
    expect(model.diagnostics.nOrigins).toBe(3);
  });

  it('validates forecaster output shape and finiteness', async () => {
    const series = [new Float32Array(10).fill(1), new Float32Array(10).fill(2)];
    const base = { inputs: series, horizon: 2, origins: 2, minContext: 3 };
    await expect(
      calibrateDependence(async () => ({ pointForecast: [], quantileForecast: [] }), base),
    ).rejects.toThrow(/must return 4 point forecasts/);
    await expect(
      calibrateDependence(async (inputs, horizon) => {
        const out = marginalOutput(inputs.length, horizon);
        out.pointForecast[0] = new Float32Array(1);
        return out;
      }, base),
    ).rejects.toThrow(/shorter than horizon/);
    await expect(
      calibrateDependence(async (inputs, horizon) => {
        const out = marginalOutput(inputs.length, horizon);
        out.pointForecast[0]![1] = NaN;
        return out;
      }, base),
    ).rejects.toThrow(/not finite/);
  });
});

describe('forecastJoint', () => {
  function fakeModel(overrides: Record<string, unknown> = {}) {
    const forecast = vi.fn(async (horizon: number, inputs: Float32Array[]) =>
      marginalOutput(inputs.length, horizon),
    );
    const forecastWithCovariates = vi.fn(async (params: any) => {
      const out = marginalOutput(params.inputs.length, 2);
      return {
        ...out,
        backcast: params.inputs.map((x: Float32Array) => x.slice(0, 4)),
        xregOutputs: params.inputs.map(() => new Float32Array(2)),
      };
    });
    return { forecast, forecastWithCovariates, ...overrides };
  }

  it('validates inputs, dependence model and horizon', async () => {
    const model = fakeModel();
    const inputs = [new Float32Array(10), new Float32Array(10)];
    await expect(
      forecastJoint(model as any, {
        inputs,
        horizon: 2,
        dependence: {} as DependenceModel,
      }),
    ).rejects.toThrow(/JSON object/);
    await expect(
      forecastJoint(model as any, {
        inputs: [],
        horizon: 2,
        dependence: simpleModel(),
      }),
    ).rejects.toThrow(/at least one series/);
    await expect(
      forecastJoint(model as any, {
        inputs: [new Float32Array(0), new Float32Array(0)],
        horizon: 2,
        dependence: simpleModel(),
      }),
    ).rejects.toThrow(/non-empty/);
    await expect(
      forecastJoint(model as any, {
        inputs: [new Float32Array(5), new Float32Array(4)],
        horizon: 2,
        dependence: simpleModel(),
      }),
    ).rejects.toThrow(/equal lengths/);
    await expect(
      forecastJoint(model as any, {
        inputs: [new Float32Array(5)],
        horizon: 2,
        dependence: simpleModel(),
      }),
    ).rejects.toThrow(/expects 2 variates/);
    await expect(
      forecastJoint(model as any, {
        inputs,
        horizon: 0,
        dependence: simpleModel(),
      }),
    ).rejects.toThrow(/horizon/);
    expect(model.forecast).not.toHaveBeenCalled();
  });

  it('forecasts jointly with plain marginals', async () => {
    const model = fakeModel();
    const inputs = [new Float32Array(10).fill(1), new Float32Array(10).fill(2)];
    const result = await forecastJoint(model as any, {
      inputs,
      horizon: 2,
      dependence: simpleModel(),
      samples: 10,
      seed: 3,
    });
    expect(model.forecast).toHaveBeenCalledWith(2, inputs);
    expect(model.forecastWithCovariates).not.toHaveBeenCalled();
    expect(result.samples).toHaveLength(10);
    expect(result.seed).toBe(3);
    expect(result.copula).toBe('gaussian');
    expect(result.xregOutputs).toBeUndefined();
    expect(result.backcast).toBeUndefined();
    expect(result.pointForecast).toHaveLength(2);
  });

  it('forwards covariates and preserves xregOutputs and backcast', async () => {
    const model = fakeModel();
    const inputs = [new Float32Array(10).fill(1), new Float32Array(10).fill(2)];
    const params: ForecastJointParams = {
      inputs,
      horizon: 2,
      dependence: simpleModel(),
      samples: 5,
      covariates: {
        staticNumericalCovariates: { s: [1, 2] },
        xregMode: 'timesfm + xreg',
      },
    };
    const result = await forecastJoint(model as any, params);
    expect(model.forecastWithCovariates).toHaveBeenCalledWith({
      inputs,
      staticNumericalCovariates: { s: [1, 2] },
      xregMode: 'timesfm + xreg',
      horizon: 2,
    });
    expect(result.backcast).toHaveLength(2);
    expect(result.xregOutputs).toHaveLength(2);
    expect(result.sampleCount).toBe(5);
  });

  it('rejects a covariates horizon that disagrees with the joint horizon', async () => {
    const model = fakeModel();
    const inputs = [new Float32Array(10).fill(1), new Float32Array(10).fill(2)];
    await expect(
      forecastJoint(model as any, {
        inputs,
        horizon: 2,
        dependence: simpleModel(),
        covariates: { horizon: 4, staticNumericalCovariates: { s: [1, 2] } },
      }),
    ).rejects.toThrow(/covariates.horizon/);
    expect(model.forecastWithCovariates).not.toHaveBeenCalled();
  });

  it('round-trips a serialized model through forecastJoint', async () => {
    const model = fakeModel();
    const inputs = [new Float32Array(10).fill(1), new Float32Array(10).fill(2)];
    const serialized = serializeDependenceModel(simpleModel());
    const result = await forecastJoint(model as any, {
      inputs,
      horizon: 2,
      dependence: JSON.parse(serialized) as DependenceModel,
      samples: 3,
    });
    expect(result.samples).toHaveLength(3);
  });

  it('rejects malformed marginal forecasts', async () => {
    const badModel = {
      forecast: async () => ({
        pointForecast: [new Float32Array(2).fill(1)],
        quantileForecast: [[], []],
      }),
      forecastWithCovariates: vi.fn(),
    };
    await expect(
      forecastJoint(badModel as any, {
        inputs: [new Float32Array(5).fill(1), new Float32Array(5).fill(2)],
        horizon: 2,
        dependence: simpleModel(),
      }),
    ).rejects.toThrow(/series/);
  });
});
