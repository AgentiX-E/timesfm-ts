import { describe, it, expect, vi } from 'vitest';
import {
  ConfigValidationError,
  DEFAULT_ROUND_DIGITS,
  ForecasterDisposedError,
  InvalidContextError,
  HorizonExceededError,
  InvalidHorizonError,
  ModelNotCompiledError,
  createTimesfmForecaster,
  TimesFMForecaster,
  type DependenceModel,
  type ForecastCallOptions,
  type ForecastOutput,
  type ForecastConfig,
  type ModelConfig,
  type TimesFMForecasterModel,
} from '@agentix-e/timesfm-core';
import { createForecastConfig, TIMESFM_25_CONFIG } from '@agentix-e/timesfm-core';

function output(offset = 0): ForecastOutput {
  const point = new Float32Array([offset + 1.1234567, offset - 0.0000004]);
  const quantiles: Float32Array[] = [];
  for (let q = 0; q < 10; q++) {
    quantiles.push(new Float32Array([point[0]! + q * 0.1234567, point[1]! - q * 0.0000004]));
  }
  return { pointForecast: [point], quantileForecast: [quantiles] };
}

interface FakeModelOptions {
  compiled?: boolean;
  maxHorizon?: number;
  forecastResult?: (
    horizon: number,
    inputs: unknown[],
    options?: ForecastCallOptions,
  ) => Promise<ForecastOutput> | ForecastOutput;
  covResult?: () => Promise<ForecastOutput> | ForecastOutput;
}

function makeFakeModel(opts: FakeModelOptions = {}) {
  const forecast = vi.fn(
    async (horizon: number, inputs: unknown[], options?: ForecastCallOptions) => {
      if (opts.forecastResult) return opts.forecastResult(horizon, inputs, options);
      return output(inputs.length);
    },
  );
  const forecastWithCovariates = vi.fn(async () => {
    if (opts.covResult) return opts.covResult();
    return {
      ...output(),
      xregOutputs: [new Float32Array([4.5678901])],
    };
  });
  const dispose = vi.fn(async () => {});
  const model = {
    forecast,
    forecastWithCovariates,
    dispose,
    isCompiled: opts.compiled ?? true,
    modelConfig: TIMESFM_25_CONFIG as ModelConfig,
    forecastConfig: {
      ...createForecastConfig({ maxHorizon: opts.maxHorizon ?? 256 }),
    } as ForecastConfig,
  } as unknown as TimesFMForecasterModel;
  return { model, forecast, forecastWithCovariates, dispose };
}

function dependenceModel(): DependenceModel {
  return {
    version: 1,
    nVariates: 2,
    horizon: 2,
    mode: 'copula',
    copula: 'gaussian',
    df: null,
    correlation: [
      [1, 0.5],
      [0.5, 1],
    ],
    coefficients: [],
    innovationStd: [0, 0],
    scales: [1, 1],
    horizonRho: 0.2,
    diagnostics: {
      nOrigins: 5,
      nHorizon: 2,
      nVariates: 2,
      shrinkage: 0.1,
      selectedLag: 0,
      spectralRadius: 0,
      bicVar: null,
      copulaLogLik: 0,
      df: null,
    },
  };
}

describe('createTimesfmForecaster constructor', () => {
  it('returns a TimesFMForecaster with defaults', () => {
    const { model } = makeFakeModel();
    const f = createTimesfmForecaster({ model });
    expect(f).toBeInstanceOf(TimesFMForecaster);
    expect(f.model).toBe(model);
    expect(f.seed).toBeUndefined();
    expect(f.deterministic).toBe(true);
    expect(f.roundDigits).toBe(DEFAULT_ROUND_DIGITS);
    expect(f.minContextLength).toBe(1);
    expect(f.minContextPerHorizon).toBe(0);
    expect(f.ownsModel).toBe(false);
    expect(f.isDisposed).toBe(false);
  });

  it('validates the options object and model', () => {
    expect(() => createTimesfmForecaster(undefined as never)).toThrow(ConfigValidationError);
    expect(() => createTimesfmForecaster(null as never)).toThrow(ConfigValidationError);
    expect(() => createTimesfmForecaster({} as never)).toThrow(/loaded model/);
    expect(() => createTimesfmForecaster({ model: { forecast: 1 } as never })).toThrow(
      /loaded model/,
    );
  });

  it('validates seed, context constraints and precision', () => {
    const { model } = makeFakeModel();
    for (const seed of [1.5, NaN, Infinity, '1']) {
      expect(() => createTimesfmForecaster({ model, seed: seed as never })).toThrow(/seed/);
    }
    expect(createTimesfmForecaster({ model, seed: 7 }).seed).toBe(7);

    for (const minContextLength of [0, -1, 1.5, NaN]) {
      expect(() => createTimesfmForecaster({ model, minContextLength })).toThrow(
        /minContextLength/,
      );
    }
    for (const minContextPerHorizon of [-1, NaN, Infinity]) {
      expect(() => createTimesfmForecaster({ model, minContextPerHorizon })).toThrow(
        /minContextPerHorizon/,
      );
    }
    expect(() => createTimesfmForecaster({ model, roundDigits: 13 })).toThrow(
      ConfigValidationError,
    );
    expect(createTimesfmForecaster({ model, roundDigits: 2 }).roundDigits).toBe(2);
    expect(createTimesfmForecaster({ model, roundDigits: null }).roundDigits).toBeNull();
  });

  it('supports deterministic=false and explicit precision overrides', () => {
    const { model } = makeFakeModel();
    const off = createTimesfmForecaster({ model, deterministic: false });
    expect(off.deterministic).toBe(false);
    expect(off.roundDigits).toBeNull();

    const explicit = createTimesfmForecaster({ model, deterministic: false, roundDigits: 3 });
    expect(explicit.roundDigits).toBe(3);

    const owns = createTimesfmForecaster({ model, ownsModel: true });
    expect(owns.ownsModel).toBe(true);
  });
});

describe('TimesFMForecaster.forecast', () => {
  it('forwards requests, merges default options and rounds output', async () => {
    const { model, forecast } = makeFakeModel();
    const f = createTimesfmForecaster({
      model,
      roundDigits: 3,
      defaultForecastOptions: { configOverrides: { numSamples: 1 } },
    });
    const inputs = [new Float32Array([1, 2, 3, 4])];
    const result = await f.forecast(2, inputs, { configOverrides: { forceFlip: true } });
    expect(forecast).toHaveBeenCalledTimes(1);
    expect(forecast).toHaveBeenCalledWith(2, inputs, {
      configOverrides: { numSamples: 1, forceFlip: true },
    });
    const point = Array.from(result.pointForecast[0]!);
    expect(point[0]).toBeCloseTo(2.123, 5);
    expect(point[1]).toBe(1);
  });

  it('passes options through when no defaults are configured', async () => {
    const { model, forecast } = makeFakeModel();
    const f = createTimesfmForecaster({ model });
    await f.forecast(1, [new Float32Array([1, 2])]);
    expect(forecast.mock.calls[0]![2]).toBeUndefined();
    await f.forecast(1, [new Float32Array([1, 2])], { configOverrides: { numSamples: 2 } });
    expect(forecast.mock.calls[1]![2]).toEqual({ configOverrides: { numSamples: 2 } });
  });

  it('merges configOverrides when only defaults or only override sets them', async () => {
    const { model, forecast } = makeFakeModel();
    const defaultOnly = createTimesfmForecaster({
      model,
      defaultForecastOptions: { configOverrides: { numSamples: 1 } },
    });
    await defaultOnly.forecast(1, [new Float32Array([1])], { signal: undefined });
    expect(forecast.mock.calls[0]![2]).toEqual({ configOverrides: { numSamples: 1 } });

    const overrideOnly = createTimesfmForecaster({
      model,
      defaultForecastOptions: { intraOpNumThreads: 2 } as ForecastCallOptions,
    });
    await overrideOnly.forecast(1, [new Float32Array([1])], {
      configOverrides: { forceFlip: true },
    });
    expect(forecast.mock.calls[1]![2]).toEqual({
      intraOpNumThreads: 2,
      configOverrides: { forceFlip: true },
    });
  });

  it('passes default options through without config overrides', async () => {
    const { model, forecast } = makeFakeModel();
    const f = createTimesfmForecaster({
      model,
      defaultForecastOptions: { intraOpNumThreads: 2 } as ForecastCallOptions,
    });
    await f.forecast(1, [new Float32Array([1])]);
    expect(forecast.mock.calls[0]![2]).toEqual({ intraOpNumThreads: 2 });
  });

  it('returns unrounded output when rounding is disabled', async () => {
    const { model, forecast } = makeFakeModel();
    const raw = output();
    forecast.mockResolvedValueOnce(raw);
    const f = createTimesfmForecaster({ model, deterministic: false });
    const result = await f.forecast(1, [new Float32Array([1])]);
    expect(result).toBe(raw);
    expect(f.deterministic).toBe(false);
  });

  it('throws when not compiled', async () => {
    const { model } = makeFakeModel({ compiled: false });
    const f = createTimesfmForecaster({ model });
    await expect(f.forecast(1, [new Float32Array([1])])).rejects.toThrow(ModelNotCompiledError);
  });

  it('validates horizon and context before calling the model', async () => {
    const { model, forecast } = makeFakeModel();
    const f = createTimesfmForecaster({ model, minContextLength: 4, minContextPerHorizon: 2 });
    await expect(f.forecast(0, [new Float32Array([1])])).rejects.toThrow(InvalidHorizonError);
    await expect(f.forecast(300, [new Float32Array([1])])).rejects.toThrow(HorizonExceededError);
    await expect(f.forecast(2, [new Float32Array([1])])).rejects.toThrow(InvalidContextError);
    expect(forecast).not.toHaveBeenCalled();
  });

  it('throws after dispose', async () => {
    const { model } = makeFakeModel();
    const f = createTimesfmForecaster({ model });
    await f.dispose();
    expect(f.isDisposed).toBe(true);
    await expect(f.forecast(1, [new Float32Array([1])])).rejects.toThrow(ForecasterDisposedError);
  });
});

describe('TimesFMForecaster.forecastBatch', () => {
  it('forecasts each series independently in input order', async () => {
    const { model, forecast } = makeFakeModel({
      forecastResult: (h, inputs) => {
        expect(h).toBe(2);
        expect(inputs).toHaveLength(1);
        return output((inputs[0] as Float32Array)[0]!);
      },
    });
    const f = createTimesfmForecaster({ model, roundDigits: 2 });
    const a = new Float32Array([10, 20, 30]);
    const b = new Float32Array([50, 60]);
    const results = await f.forecastBatch([a, b], 2);
    expect(results).toHaveLength(2);
    expect(forecast).toHaveBeenCalledTimes(2);
    expect(forecast.mock.calls[0]![1]).toEqual([a]);
    expect(forecast.mock.calls[1]![1]).toEqual([b]);
    expect(results[0]!.pointForecast[0]![0]).toBeCloseTo(11.12, 2);
    expect(results[1]!.pointForecast[0]![0]).toBeCloseTo(51.12, 2);
  });

  it('returns [] for empty or non-array inputs without touching the model', async () => {
    const { model, forecast } = makeFakeModel();
    const f = createTimesfmForecaster({ model });
    expect(await f.forecastBatch([], 2)).toEqual([]);
    expect(await f.forecastBatch(undefined as never, 2)).toEqual([]);
    expect(forecast).not.toHaveBeenCalled();
  });

  it('validates all requests before running any inference', async () => {
    const { model, forecast } = makeFakeModel();
    const f = createTimesfmForecaster({ model, minContextLength: 2 });
    await expect(
      f.forecastBatch([new Float32Array([1, 2]), new Float32Array([1])], 2),
    ).rejects.toThrow(InvalidContextError);
    expect(forecast).not.toHaveBeenCalled();
  });

  it('throws when not compiled and after dispose', async () => {
    const uncompiled = makeFakeModel({ compiled: false });
    const f = createTimesfmForecaster({ model: uncompiled.model });
    await expect(f.forecastBatch([new Float32Array([1])], 1)).rejects.toThrow(
      ModelNotCompiledError,
    );

    const compiled = makeFakeModel();
    const g = createTimesfmForecaster({ model: compiled.model });
    await g.dispose();
    await expect(g.forecastBatch([new Float32Array([1])], 1)).rejects.toThrow(
      ForecasterDisposedError,
    );
  });
});

describe('TimesFMForecaster.forecastWithCovariates', () => {
  it('validates with explicit horizon and rounds outputs', async () => {
    const { model, forecastWithCovariates } = makeFakeModel();
    const f = createTimesfmForecaster({ model, roundDigits: 2, minContextPerHorizon: 4 });
    const result = await f.forecastWithCovariates({
      horizon: 2,
      inputs: [new Float32Array(8)],
      covariates: { dynamic: [] },
    } as never);
    expect(forecastWithCovariates).toHaveBeenCalledTimes(1);
    expect((result as { xregOutputs?: Float32Array[] }).xregOutputs![0]![0]).toBeCloseTo(4.57, 2);
  });

  it('applies only the minimum context gate when horizon is omitted', async () => {
    const { model, forecastWithCovariates } = makeFakeModel();
    const f = createTimesfmForecaster({ model, minContextLength: 3, minContextPerHorizon: 10 });
    await f.forecastWithCovariates({ inputs: [new Float32Array(3)] } as never);
    expect(forecastWithCovariates).toHaveBeenCalledTimes(1);
    await expect(
      f.forecastWithCovariates({ inputs: [new Float32Array(2)] } as never),
    ).rejects.toThrow(InvalidContextError);
  });

  it('throws after dispose', async () => {
    const { model } = makeFakeModel();
    const f = createTimesfmForecaster({ model });
    await f.dispose();
    await expect(
      f.forecastWithCovariates({ horizon: 1, inputs: [new Float32Array([1])] } as never),
    ).rejects.toThrow(ForecasterDisposedError);
  });
});

describe('TimesFMForecaster.forecastJoint', () => {
  function jointInputs() {
    return [new Float32Array(10).fill(1), new Float32Array(10).fill(2)];
  }

  it('inherits the forecaster seed when omitted', async () => {
    const { model } = makeFakeModel({
      forecastResult: () => {
        const base = output();
        const second = output(5);
        return {
          pointForecast: [base.pointForecast[0]!, second.pointForecast[0]!],
          quantileForecast: [base.quantileForecast[0]!, second.quantileForecast[0]!],
        };
      },
    });
    const f = createTimesfmForecaster({ model, seed: 1234 });
    const result = await f.forecastJoint({
      inputs: jointInputs(),
      horizon: 2,
      dependence: dependenceModel(),
      samples: 5,
    });
    expect(result.seed).toBe(1234);
    expect(result.sampleCount).toBe(5);
    expect(result.samples).toHaveLength(5);
  });

  it('honours an explicit params seed', async () => {
    const { model } = makeFakeModel({
      forecastResult: () => {
        const base = output();
        const second = output(5);
        return {
          pointForecast: [base.pointForecast[0]!, second.pointForecast[0]!],
          quantileForecast: [base.quantileForecast[0]!, second.quantileForecast[0]!],
        };
      },
    });
    const f = createTimesfmForecaster({ model, seed: 1234 });
    const result = await f.forecastJoint({
      inputs: jointInputs(),
      horizon: 2,
      dependence: dependenceModel(),
      samples: 3,
      seed: 99,
    });
    expect(result.seed).toBe(99);
  });

  it('validates horizon/context and disposal', async () => {
    const { model } = makeFakeModel({
      forecastResult: () => {
        const base = output();
        const second = output(5);
        return {
          pointForecast: [base.pointForecast[0]!, second.pointForecast[0]!],
          quantileForecast: [base.quantileForecast[0]!, second.quantileForecast[0]!],
        };
      },
    });
    const f = createTimesfmForecaster({ model, minContextLength: 4 });
    await expect(
      f.forecastJoint({
        inputs: jointInputs(),
        horizon: 0,
        dependence: dependenceModel(),
      }),
    ).rejects.toThrow(InvalidHorizonError);
    await expect(
      f.forecastJoint({ inputs: jointInputs(), horizon: 2, dependence: dependenceModel() }),
    ).resolves.toBeDefined();
    await f.dispose();
    await expect(
      f.forecastJoint({ inputs: jointInputs(), horizon: 2, dependence: dependenceModel() }),
    ).rejects.toThrow(ForecasterDisposedError);
  });
});

describe('TimesFMForecaster.serialize and dispose', () => {
  it('serializes using forecaster rounding defaults', async () => {
    const { model } = makeFakeModel();
    const f = createTimesfmForecaster({ model, roundDigits: 2 });
    const out = output() as ForecastOutput & Record<string, unknown>;
    out.predictedAt = 'ignored';
    const parsed = JSON.parse(f.serialize(out));
    expect(parsed).not.toHaveProperty('predictedAt');
    expect(parsed.pointForecast[0][0]).toBeCloseTo(1.12, 2);

    const kept = JSON.parse(f.serialize(out, { excludeWallClock: false, roundDigits: null }));
    expect(kept.predictedAt).toBe('ignored');
  });

  it('dispose is idempotent and only disposes owned models', async () => {
    const shared = makeFakeModel();
    const f1 = createTimesfmForecaster({ model: shared.model });
    await f1.dispose();
    await f1.dispose();
    expect(f1.isDisposed).toBe(true);
    expect(shared.dispose).not.toHaveBeenCalled();

    const owned = makeFakeModel();
    const f2 = createTimesfmForecaster({ model: owned.model, ownsModel: true });
    await f2.dispose();
    expect(owned.dispose).toHaveBeenCalledTimes(1);
  });
});
