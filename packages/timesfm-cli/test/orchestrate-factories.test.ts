import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
const {
  mockFromPretrained,
  mockTimesfmForecast,
  mockCompile,
  mockTimesfmDispose,
  mockCreateForecastConfig,
} = vi.hoisted(() => ({
  mockFromPretrained: vi.fn(),
  mockTimesfmForecast: vi.fn(),
  mockCompile: vi.fn(),
  mockTimesfmDispose: vi.fn(),
  mockCreateForecastConfig: vi.fn((options: unknown) => options),
}));

const {
  mockCreateChronos2Forecaster,
  mockChronos2Forecast,
  mockChronos2Dispose,
  mockCreateChronos3Forecaster,
  mockChronos3Forecast,
  mockChronos3Dispose,
} = vi.hoisted(() => ({
  mockCreateChronos2Forecaster: vi.fn(),
  mockChronos2Forecast: vi.fn(),
  mockChronos2Dispose: vi.fn(),
  mockCreateChronos3Forecaster: vi.fn(),
  mockChronos3Forecast: vi.fn(),
  mockChronos3Dispose: vi.fn(),
}));

vi.mock('@agentix-e/timesfm-core', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@agentix-e/timesfm-core')>();
  return {
    ...actual,
    TimesFMModel: { fromPretrained: mockFromPretrained },
    createForecastConfig: mockCreateForecastConfig,
  };
});

vi.mock('@agentix-e/timesfm-node', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@agentix-e/timesfm-node')>();
  return {
    ...actual,
    createChronos2Forecaster: mockCreateChronos2Forecaster,
    createChronos3Forecaster: mockCreateChronos3Forecaster,
  };
});

import { defaultOrchestrateModelFactories } from '../src/orchestrate';

function quantileRows(horizon: number, base: number): Float32Array[][] {
  const rows: Float32Array[] = [];
  for (let q = 0; q < 10; q++) {
    rows.push(Float32Array.from({ length: horizon }, (_, h) => base + q * 10 + h));
  }
  return [rows];
}

const context = { maxContext: 64, horizon: 4, trendDifferencing: false };
const series = {
  id: 's',
  group: 'g',
  frequency: 'D',
  history: Array.from({ length: 100 }, (_, i) => i + 1),
  horizon: 4,
};

beforeEach(() => {
  vi.clearAllMocks();
  mockFromPretrained.mockResolvedValue({
    modelConfig: { fake: true },
    compile: mockCompile,
    forecast: mockTimesfmForecast,
    dispose: mockTimesfmDispose,
  });
  mockTimesfmForecast.mockResolvedValue({
    pointForecast: [Float32Array.from([1, 2, 3, 4])],
    quantileForecast: quantileRows(4, 0),
  });
  mockCreateChronos2Forecaster.mockResolvedValue({
    forecast: mockChronos2Forecast,
    dispose: mockChronos2Dispose,
  });
  mockChronos2Forecast.mockResolvedValue({
    pointForecast: [Float32Array.from([5, 6, 7, 8])],
    quantileForecast: quantileRows(4, 1),
  });
  mockCreateChronos3Forecaster.mockResolvedValue({
    forecast: mockChronos3Forecast,
    dispose: mockChronos3Dispose,
  });
  mockChronos3Forecast.mockResolvedValue({
    pointForecast: [Float32Array.from([9, 10, 11, 12])],
    quantileForecast: quantileRows(4, 2),
  });
});

afterEach(() => {
  vi.clearAllMocks();
});

describe('defaultOrchestrateModelFactories', () => {
  it('loads TimesFM, truncates context, aligns compile options and converts output', async () => {
    const loaded = await defaultOrchestrateModelFactories.timesfm(
      { kind: 'timesfm', modelPath: '/tmp/timesfm.onnx' },
      context,
    );
    expect(loaded.model.name).toBe('timesfm-2.5');
    expect(mockFromPretrained).toHaveBeenCalledWith({ modelPath: '/tmp/timesfm.onnx' });
    expect(mockCompile).toHaveBeenCalledWith({ maxContext: 64, maxHorizon: 128 });
    const forecast = await loaded.model.forecast(series);
    const target = mockTimesfmForecast.mock.calls[0]![1][0] as Float32Array;
    expect(target.length).toBe(64);
    expect(target[0]).toBe(37);
    expect(target[63]).toBe(100);
    expect(forecast.point).toEqual([1, 2, 3, 4]);
    expect(forecast.quantiles).toHaveLength(9);
    expect(forecast.quantiles[0]).toEqual([10, 11, 12, 13]);
    expect(forecast.quantiles[8]).toEqual([90, 91, 92, 93]);
    await loaded.dispose();
    expect(mockTimesfmDispose).toHaveBeenCalledTimes(1);
  });

  it('uses the cached TimesFM path and strips trailing NaN from history', async () => {
    const loaded = await defaultOrchestrateModelFactories.timesfm({ kind: 'timesfm' }, context);
    expect(mockFromPretrained).toHaveBeenCalledTimes(1);
    await loaded.model.forecast({ ...series, history: [1, 2, 3, Number.NaN, Number.NaN] });
    const target = mockTimesfmForecast.mock.calls[0]![1][0] as Float32Array;
    expect(Array.from(target)).toEqual([1, 2, 3]);
  });

  it('aligns TimesFM horizon up to the output patch and caps at 1024', async () => {
    await defaultOrchestrateModelFactories.timesfm(
      { kind: 'timesfm', modelPath: '/m.onnx' },
      { ...context, horizon: 2000 },
    );
    expect(mockCompile).toHaveBeenCalledWith({ maxContext: 64, maxHorizon: 1024 });
  });

  it('loads Chronos-2, forwards maxContext and converts output', async () => {
    const loaded = await defaultOrchestrateModelFactories.chronos2(
      { kind: 'chronos2', modelPath: '/tmp/chronos2.onnx' },
      context,
    );
    expect(loaded.model.name).toBe('chronos-2');
    expect(mockCreateChronos2Forecaster).toHaveBeenCalledWith('/tmp/chronos2.onnx', {
      maxContext: 64,
    });
    const forecast = await loaded.model.forecast(series);
    const call = mockChronos2Forecast.mock.calls[0]![0] as {
      targets: Float32Array[];
      horizon: number;
    };
    expect(call.horizon).toBe(4);
    expect(call.targets[0]!.length).toBe(64);
    expect(forecast.point).toEqual([5, 6, 7, 8]);
    expect(forecast.quantiles[8]).toEqual([91, 92, 93, 94]);
    await loaded.dispose();
    expect(mockChronos2Dispose).toHaveBeenCalledTimes(1);
  });

  it('uses the default Chronos-2 path when none is provided', async () => {
    await defaultOrchestrateModelFactories.chronos2({ kind: 'chronos2' }, context);
    const modelPath = mockCreateChronos2Forecaster.mock.calls[0]![0] as string;
    expect(modelPath.endsWith('chronos-2.onnx')).toBe(true);
  });

  it('loads Chronos-3 with trend differencing and converts output', async () => {
    const loaded = await defaultOrchestrateModelFactories.chronos3(
      { kind: 'chronos3', modelPath: '/tmp/chronos3.onnx' },
      { ...context, trendDifferencing: true },
    );
    expect(loaded.model.name).toBe('chronos-3');
    expect(mockCreateChronos3Forecaster).toHaveBeenCalledWith('/tmp/chronos3.onnx', {
      maxContext: 64,
      trendDifferencing: true,
    });
    const forecast = await loaded.model.forecast(series);
    const call = mockChronos3Forecast.mock.calls[0]![0] as {
      targets: Float32Array[];
      horizon: number;
      trendDifferencing: boolean;
    };
    expect(call.trendDifferencing).toBe(true);
    expect(call.horizon).toBe(4);
    expect(forecast.point).toEqual([9, 10, 11, 12]);
    expect(forecast.quantiles[0]).toEqual([12, 13, 14, 15]);
    await loaded.dispose();
    expect(mockChronos3Dispose).toHaveBeenCalledTimes(1);
  });

  it('uses the default Chronos-3 path and custom names', async () => {
    const loaded = await defaultOrchestrateModelFactories.chronos3(
      { kind: 'chronos3', name: 'my-chronos' },
      context,
    );
    expect(loaded.model.name).toBe('my-chronos');
    const modelPath = mockCreateChronos3Forecaster.mock.calls[0]![0] as string;
    expect(modelPath.endsWith('chronos-3-small.onnx')).toBe(true);
    await loaded.model.forecast(series);
    const call = mockChronos3Forecast.mock.calls[0]![0] as { trendDifferencing: boolean };
    expect(call.trendDifferencing).toBe(false);
  });
});
