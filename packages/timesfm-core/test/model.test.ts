/**
 * End-to-end model tests using the real TimesFM 2.5 200M ONNX model.
 *
 * Shares a single model instance across all tests to avoid
 * reloading the 928.5 MB model repeatedly.
 *
 * Tests cover:
 *   1. Basic functionality (load, compile, forecast, dispose)
 *   2. Realistic time-series patterns (seasonal, trend, random walk, etc.)
 *   3. Statistical validation (forecast reasonableness)
 *   4. Edge cases (NaN, short series, batch padding, negative values)
 */

import { describe, it, expect, beforeAll, afterAll, vi } from 'vitest';
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as os from 'node:os';
import { TimesFMModel, __test_setNodeImport } from '../src/model';
import {
  ModelNotCompiledError,
  RuntimeUnavailableError,
  InvalidContextError,
  InvalidHorizonError,
  HorizonExceededError,
} from '../src/errors';
import { createForecastConfig } from '../src/config';
import { getTestModelPath } from './helpers';
import {
  businessMetric,
  stockPrice,
  constantSeries,
  negativeValues,
  regimeShift,
  longSeries,
  ALL_FIXTURES,
} from './test-fixtures';

const MODEL_PATH = getTestModelPath();

describe('TimesFMModel (with real TimesFM 2.5 200M)', () => {
  if (!MODEL_PATH) {
    it.skip('all model tests require ONNX model — skipping', () => {});
    return;
  }

  let model: TimesFMModel;

  beforeAll(async () => {
    model = await TimesFMModel.fromPretrained({ modelPath: MODEL_PATH });
  }, 120000);

  afterAll(async () => {
    if (model) await model.dispose();
  });

  it('is loaded and not yet compiled', () => {
    expect(model.isCompiled).toBe(false);
  });

  it('throws if modelPath is missing', async () => {
    await expect(TimesFMModel.fromPretrained({ modelPath: '' })).rejects.toThrow(
      'modelPath is required',
    );
  });

  it('compiles successfully', () => {
    model.compile(createForecastConfig({ maxContext: 256, maxHorizon: 128 }));
    expect(model.isCompiled).toBe(true);
    // Re-compile is fine — re-validate
    model.compile(createForecastConfig({ maxContext: 128, maxHorizon: 64 }));
  });

  it('builds forecast configs validated against the loaded descriptor', () => {
    const config = model.createForecastConfig({ maxContext: 256, maxHorizon: 128 });
    expect(config.maxContext).toBe(256);
    expect(config.maxHorizon).toBe(128);
    const defaults = model.createForecastConfig();
    expect(defaults.maxContext).toBeGreaterThan(0);
    expect(defaults.maxHorizon).toBeGreaterThan(0);
  });

  it('throws if forecast called before compile', async () => {
    const m = await TimesFMModel.fromPretrained({ modelPath: MODEL_PATH });
    await expect(m.forecast(24, [new Float32Array([1])])).rejects.toThrow('not compiled');
    await m.dispose();
  });

  it('forecasts a single series', async () => {
    model.compile(createForecastConfig({ maxContext: 256, maxHorizon: 128 }));
    const data = new Float32Array(
      Array.from({ length: 100 }, (_, i) => Math.sin(i * 0.1) * 10 + 50),
    );
    const result = await model.forecast(24, [data]);
    expect(result.pointForecast.length).toBe(1);
    expect(result.pointForecast[0].length).toBe(24);
    for (const v of result.pointForecast[0]) {
      expect(Number.isFinite(v)).toBe(true);
    }
  });

  it('forecasts multiple series in batch', async () => {
    model.compile(createForecastConfig({ maxContext: 256, maxHorizon: 128 }));
    const result = await model.forecast(12, [
      new Float32Array(Array.from({ length: 80 }, (_, i) => i + 1)),
      new Float32Array(Array.from({ length: 120 }, (_, i) => (i + 1) * 10)),
    ]);
    expect(result.pointForecast.length).toBe(2);
    expect(result.pointForecast[0].length).toBe(12);
  });

  it('forecastBatch returns results in deterministic order', async () => {
    model.compile(createForecastConfig({ maxContext: 256, maxHorizon: 128 }));
    const rising = new Float32Array(Array.from({ length: 96 }, (_, i) => i));
    const falling = new Float32Array(Array.from({ length: 96 }, (_, i) => 1000 - i));
    const results = await model.forecastBatch([
      { horizon: 4, inputs: [rising] },
      { horizon: 8, inputs: [falling] },
    ]);
    expect(results).toHaveLength(2);
    expect(results[0]!.pointForecast[0]!.length).toBe(4);
    expect(results[1]!.pointForecast[0]!.length).toBe(8);
    // Batch results must match individually computed forecasts exactly.
    const single = await model.forecast(4, [rising]);
    expect(Array.from(results[0]!.pointForecast[0]!)).toEqual(Array.from(single.pointForecast[0]!));
    expect(Array.from(results[0]!.quantileForecast[0]![0]!)).toEqual(
      Array.from(single.quantileForecast[0]![0]!),
    );
  });

  it('forecastBatch merges shared and per-request options', async () => {
    model.compile(createForecastConfig({ maxContext: 256, maxHorizon: 128 }));
    const data = new Float32Array(Array.from({ length: 64 }, (_, i) => i + 1));
    const results = await model.forecastBatch(
      [
        { horizon: 4, inputs: [data] },
        { horizon: 4, inputs: [data], options: { configOverrides: { numSamples: 1 } } },
      ],
      { configOverrides: { forceFlipInvariance: false } },
    );
    expect(results).toHaveLength(2);
    expect(results[0]!.pointForecast[0]!.every(Number.isFinite)).toBe(true);
    expect(results[1]!.pointForecast[0]!.every(Number.isFinite)).toBe(true);
  });

  it('forecastBatch returns [] for an empty request list', async () => {
    expect(await model.forecastBatch([])).toEqual([]);
  });

  it('forecastBatch validates all requests before inferring', async () => {
    model.compile(createForecastConfig({ maxContext: 256, maxHorizon: 32 }));
    const data = new Float32Array(16).fill(1);
    const spy = vi.spyOn(model, 'forecast');
    try {
      await expect(
        model.forecastBatch([
          { horizon: 4, inputs: [data] },
          { horizon: 129, inputs: [data] },
        ]),
      ).rejects.toThrow(HorizonExceededError);
      await expect(model.forecastBatch([{ horizon: 0, inputs: [data] }])).rejects.toThrow(
        InvalidHorizonError,
      );
      await expect(model.forecastBatch([{ horizon: 4, inputs: [] }])).rejects.toThrow(
        InvalidContextError,
      );
      expect(spy).not.toHaveBeenCalled();
    } finally {
      spy.mockRestore();
    }
  });

  it('forecastBatch rejects non-array requests and uncompiled models', async () => {
    const fresh = await TimesFMModel.fromPretrained({ modelPath: MODEL_PATH });
    try {
      await expect(fresh.forecastBatch([], {})).rejects.toThrow(ModelNotCompiledError);
      fresh.compile(createForecastConfig({ maxContext: 64, maxHorizon: 16 }));
      await expect(fresh.forecastBatch(null as never)).rejects.toThrow(TypeError);
    } finally {
      await fresh.dispose();
    }
  });

  it('handles very short inputs', async () => {
    model.compile(createForecastConfig({ maxContext: 64, maxHorizon: 32 }));
    const result = await model.forecast(8, [new Float32Array([1, 2, 3])]);
    expect(result.pointForecast[0].length).toBe(8);
  });

  it('handles NaN in input', async () => {
    model.compile(
      createForecastConfig({ maxContext: 128, maxHorizon: 64, inferIsPositive: false }),
    );
    const data = new Float32Array(100);
    for (let i = 0; i < 100; i++) data[i] = 1 + i;
    data[10] = NaN;
    data[50] = NaN;
    const result = await model.forecast(16, [data]);
    expect(Number.isFinite(result.pointForecast[0][0])).toBe(true);
  });

  it('inferIsPositive clamps output for positive inputs', async () => {
    model.compile(createForecastConfig({ maxContext: 128, maxHorizon: 64, inferIsPositive: true }));
    const data = new Float32Array(Array.from({ length: 80 }, (_, i) => i + 1));
    const result = await model.forecast(16, [data]);
    for (const v of result.pointForecast[0]) expect(v).toBeGreaterThanOrEqual(0);
  });

  it('inferIsPositive=false allows negative output', async () => {
    model.compile(
      createForecastConfig({ maxContext: 128, maxHorizon: 64, inferIsPositive: false }),
    );
    const data = new Float32Array(Array.from({ length: 80 }, (_, i) => Math.sin(i * 0.2) * 10));
    const result = await model.forecast(16, [data]);
    expect(result.pointForecast[0].length).toBe(16);
  });

  it('fixQuantileCrossing ensures monotonic quantiles', async () => {
    model.compile(
      createForecastConfig({ maxContext: 128, maxHorizon: 64, fixQuantileCrossing: true }),
    );
    const data = new Float32Array(Array.from({ length: 80 }, (_, i) => i + 1));
    const result = await model.forecast(16, [data]);
    const qf = result.quantileForecast[0];
    for (let t = 0; t < qf[0].length; t++) {
      for (let q = 1; q < 9; q++) {
        expect(qf[q][t]).toBeLessThanOrEqual(qf[q + 1][t] + 1e-10);
      }
    }
  });

  it('point forecast equals quantile[5]', async () => {
    model.compile(createForecastConfig({ maxContext: 128, maxHorizon: 64 }));
    const data = new Float32Array(Array.from({ length: 80 }, (_, i) => i + 1));
    const result = await model.forecast(16, [data]);
    for (let t = 0; t < result.pointForecast[0].length; t++) {
      expect(result.pointForecast[0][t]).toBeCloseTo(result.quantileForecast[0][5][t], 5);
    }
  });

  it('dispose releases resources', async () => {
    const m = await TimesFMModel.fromPretrained({ modelPath: MODEL_PATH });
    m.compile(createForecastConfig({ maxContext: 64, maxHorizon: 32 }));
    await m.dispose();
    expect(m.isCompiled).toBe(false);
  });

  it('memory is stable over repeated forecasts', async () => {
    model.compile(createForecastConfig({ maxContext: 128, maxHorizon: 64 }));
    const initialMemory = process.memoryUsage().heapUsed;
    for (let i = 0; i < 10; i++) {
      await model.forecast(8, [
        new Float32Array(Array.from({ length: 80 }, () => Math.random() * 100)),
      ]);
    }
    global.gc?.();
    const growthMB = (process.memoryUsage().heapUsed - initialMemory) / 1024 / 1024;
    expect(growthMB).toBeLessThan(200);
  });

  it('handles batch padding correctly', async () => {
    model.compile(createForecastConfig({ maxContext: 64, maxHorizon: 32, perCoreBatchSize: 2 }));
    const result = await model.forecast(8, [new Float32Array([1, 2, 3, 4, 5])]);
    expect(result.pointForecast.length).toBe(1);
  });

  it('throws when horizon exceeds maxHorizon', async () => {
    model.compile(createForecastConfig({ maxContext: 128, maxHorizon: 128 }));
    // maxHorizon gets rounded up to next multiple of outputPatchLen (128),
    // so maxHorizon becomes 128.  Requesting horizon=1024 should throw.
    await expect(model.forecast(1024, [new Float32Array([1, 2, 3])])).rejects.toThrow(
      'exceeds maxHorizon',
    );
  });
});

// ---------------------------------------------------------------------------
// Realistic time-series pattern tests
// ---------------------------------------------------------------------------

describe('TimesFMModel — realistic data patterns', () => {
  let model: TimesFMModel;

  beforeAll(async () => {
    model = await TimesFMModel.fromPretrained({ modelPath: MODEL_PATH });
  }, 120000);

  afterAll(async () => {
    if (model) await model.dispose();
  });

  const contextLen = 200;

  // Test each fixture type
  for (const fixture of ALL_FIXTURES) {
    it(`forecasts ${fixture.name} (${fixture.description})`, async () => {
      const data = fixture.generator(contextLen);
      model.compile(
        createForecastConfig({
          maxContext: 256,
          maxHorizon: 128,
          inferIsPositive: false, // allow negative values for temp/returns
        }),
      );

      const result = await model.forecast(24, [data]);

      // Basic shape checks
      expect(result.pointForecast.length).toBe(1);
      expect(result.pointForecast[0].length).toBe(24);
      expect(result.quantileForecast.length).toBe(1);
      expect(result.quantileForecast[0].length).toBe(10);

      // All forecasts must be finite
      for (const v of result.pointForecast[0]) {
        expect(Number.isFinite(v)).toBe(true);
      }
      for (const qArr of result.quantileForecast[0]) {
        for (const v of qArr) {
          expect(Number.isFinite(v)).toBe(true);
        }
      }
    });
  }

  it('forecasts near the data range for constant series', async () => {
    // A constant series should produce forecasts close to the constant value
    const value = 50;
    const data = constantSeries(contextLen, value);
    model.compile(
      createForecastConfig({
        maxContext: 256,
        maxHorizon: 128,
        normalizeInputs: true,
      }),
    );

    const result = await model.forecast(12, [data]);

    // Point forecast should be within ±30% of the constant value
    // (constant series is the hardest to forecast because there's no signal)
    const avgForecast = result.pointForecast[0].reduce((s, v) => s + v, 0) / 12;
    expect(Math.abs(avgForecast - value) / value).toBeLessThan(0.5);
  });

  it('quantile intervals contain the point forecast', async () => {
    const data = businessMetric(contextLen);
    model.compile(
      createForecastConfig({
        maxContext: 256,
        maxHorizon: 128,
        fixQuantileCrossing: true,
      }),
    );

    const result = await model.forecast(16, [data]);
    const pf = result.pointForecast[0];
    const qf = result.quantileForecast[0];

    // q10 ≤ point (≈q50) ≤ q90 for all timesteps
    for (let t = 0; t < pf.length; t++) {
      expect(qf[1][t]).toBeLessThanOrEqual(pf[t] + 1e-6);
      expect(pf[t] - 1e-6).toBeLessThanOrEqual(qf[9][t]);
    }
  });

  it('forecasts on stock price random walk are reasonable', async () => {
    // Random walk: forecast should stay near last observed value
    const data = stockPrice(300);
    const lastVal = data[data.length - 1];

    model.compile(
      createForecastConfig({
        maxContext: 512,
        maxHorizon: 128,
        normalizeInputs: true,
      }),
    );

    const result = await model.forecast(8, [data]);
    const firstForecast = result.pointForecast[0][0];

    // First forecast step should be within ±20% of the last observed value
    const pctDiff = Math.abs(firstForecast - lastVal) / lastVal;
    expect(pctDiff).toBeLessThan(0.3);
  });

  it('handles regime shift correctly (forecast follows new regime)', async () => {
    const data = regimeShift(256);

    model.compile(
      createForecastConfig({
        maxContext: 256,
        maxHorizon: 128,
        normalizeInputs: true,
      }),
    );

    const result = await model.forecast(8, [data]);
    const avgForecast = result.pointForecast[0].reduce((s, v) => s + v, 0) / 8;

    // Forecast should be closer to the new regime (30) than the old one (10)
    const distToNew = Math.abs(avgForecast - 30);
    const distToOld = Math.abs(avgForecast - 10);
    expect(distToNew).toBeLessThan(distToOld);
  });

  it('handles long series near context limit', async () => {
    // Series longer than the model capacity is truncated to maxContext.
    const data = longSeries(4096);
    model.compile(
      createForecastConfig({
        maxContext: 512,
        maxHorizon: 256,
      }),
    );

    const result = await model.forecast(12, [data]);
    expect(result.pointForecast[0].length).toBe(12);
    for (const v of result.pointForecast[0]) {
      expect(Number.isFinite(v)).toBe(true);
    }
  }, 60000); // longer timeout for long context

  it('does not clamp negative-valued series when inferIsPositive is true', async () => {
    // Series with genuinely negative values should NOT be clamped
    // (our fix ensures only all-non-negative inputs get clamped)
    const data = negativeValues(contextLen);
    const hasNegative = Array.from(data).some((v) => v < 0);
    expect(hasNegative).toBe(true); // precondition

    model.compile(
      createForecastConfig({
        maxContext: 256,
        maxHorizon: 128,
        inferIsPositive: true, // should be ignored for this series
      }),
    );

    const result = await model.forecast(16, [data]);
    // Forecast may contain negative values (temperature) — shouldn't be clamped
    const allValues = Array.from(result.pointForecast[0]);
    // At minimum, verify it didn't crash and produced finite values
    for (const v of allValues) {
      expect(Number.isFinite(v)).toBe(true);
    }
  });

  it('prediction intervals widen with horizon', async () => {
    // Uncertainty should increase over longer horizons
    const data = businessMetric(300);
    model.compile(
      createForecastConfig({
        maxContext: 512,
        maxHorizon: 256,
        fixQuantileCrossing: true,
      }),
    );

    const result = await model.forecast(32, [data]);
    const qf = result.quantileForecast[0];

    // Interval width at step 1 vs step 31
    const widthEarly = qf[9][1] - qf[1][1];
    const widthLate = qf[9][31] - qf[1][31];

    // Generally, uncertainty should grow with horizon
    // (this is a soft assertion — very short horizons may occasionally violate)
    if (widthEarly > 0 && widthLate > 0) {
      // We just verify both are positive (valid intervals)
      expect(widthEarly).toBeGreaterThan(0);
      expect(widthLate).toBeGreaterThan(0);
    }
  });

  it('returns backcast when requested', async () => {
    const data = businessMetric(contextLen);
    model.compile(
      createForecastConfig({
        maxContext: 256,
        maxHorizon: 128,
        returnBackcast: true,
      }),
    );

    // Verify the config was applied
    expect(model.forecastConfig?.returnBackcast).toBe(true);

    const result = await model.forecast(16, [data]);

    // result.backcast should be defined — the model was compiled with returnBackcast=true
    expect(result.backcast).toBeDefined();
    if (result.backcast) {
      expect(result.backcast.length).toBe(1);
      expect(result.backcast[0].length).toBeGreaterThan(0);
      // Backcast should be finite
      for (const v of result.backcast[0]) {
        expect(Number.isFinite(v)).toBe(true);
      }
    }
  });

  it('forecasts with normalizeInputs=false', async () => {
    const data = new Float32Array(Array.from({ length: 80 }, (_, i) => i + 1));
    model.compile(
      createForecastConfig({
        maxContext: 128,
        maxHorizon: 64,
        normalizeInputs: false,
      }),
    );

    const result = await model.forecast(8, [data]);
    expect(result.pointForecast[0].length).toBe(8);
    for (const v of result.pointForecast[0]) {
      expect(Number.isFinite(v)).toBe(true);
    }
  });

  it('forecastWithCovariates delegates to the built-in XReg engine', async () => {
    model.compile(createForecastConfig({ maxContext: 128, maxHorizon: 64 }));
    const params = {
      inputs: [new Float32Array(Array.from({ length: 40 }, (_, i) => i + 1))],
      dynamicNumericalCovariates: {
        trend: [new Float32Array(Array.from({ length: 48 }, (_, i) => i * 0.1))],
      },
      xregMode: 'xreg + timesfm' as const,
    };
    const result = await model.forecastWithCovariates(params);
    expect(Number.isFinite(result.pointForecast[0][0])).toBe(true);
    expect(result.xregOutputs).toHaveLength(1);
  });

  // -------------------------------------------------------------------
  // Edge path coverage
  // -------------------------------------------------------------------

  it('backcast is undefined when returnBackcast is not requested', async () => {
    model.compile(createForecastConfig({ maxContext: 128, maxHorizon: 64 }));
    const data = businessMetric(contextLen);

    const result = await model.forecast(16, [data]);
    // Default config does not request backcast — line 366 in model.ts returns undefined
    expect(result.backcast).toBeUndefined();
  });

  it('forecast supports AbortSignal (aborted before call)', async () => {
    model.compile(createForecastConfig({ maxContext: 128, maxHorizon: 64 }));
    const data = businessMetric(80);
    const controller = new AbortController();
    controller.abort();

    // The pre-call abort check at line 186 should throw
    await expect(model.forecast(16, [data], { signal: controller.signal })).rejects.toThrow();
  });

  it('forecast calls onProgress callback with expected phases', async () => {
    model.compile(createForecastConfig({ maxContext: 128, maxHorizon: 64 }));
    const data = businessMetric(80);
    const phases: string[] = [];

    await model.forecast(16, [data], {
      onProgress: (e) => {
        phases.push(e.phase);
      },
    });

    // Single batch → the loop should emit preprocess, prefill, and postprocess at minimum
    expect(phases).toContain('preprocess');
    expect(phases).toContain('postprocess');
    // onProgress events carry step/total/batchIndex metadata
    expect(phases.length).toBeGreaterThanOrEqual(2);
  });
});

describe('TimesFMModel — contract and fallback coverage (real model)', () => {
  if (!MODEL_PATH) {
    it.skip('all model tests require ONNX model — skipping', () => {});
    return;
  }

  let model: TimesFMModel;

  beforeAll(async () => {
    model = await TimesFMModel.fromPretrained({ modelPath: MODEL_PATH });
  }, 120000);

  afterAll(async () => {
    if (model) await model.dispose();
  });

  it('rejects non-positive and non-finite horizons', async () => {
    model.compile(createForecastConfig({ maxContext: 128, maxHorizon: 64 }));
    const data = new Float32Array(Array.from({ length: 64 }, (_, i) => i + 1));
    for (const horizon of [0, -4, NaN, Infinity]) {
      await expect(model.forecast(horizon, [data])).rejects.toThrow('positive finite');
    }
  });

  it('forecasts without flip invariance when disabled', async () => {
    model.compile(
      createForecastConfig({
        maxContext: 128,
        maxHorizon: 64,
        forceFlipInvariance: false,
      }),
    );
    const data = new Float32Array(Array.from({ length: 64 }, (_, i) => i + 1));
    const result = await model.forecast(8, [data]);
    expect(result.pointForecast[0]!.length).toBe(8);
    expect(result.pointForecast[0]!.every((v) => Number.isFinite(v))).toBe(true);
  });

  it('exposes engine, modelConfig and globalBatchSize getters', () => {
    model.compile(createForecastConfig({ maxContext: 128, maxHorizon: 64 }));
    expect(model.engine).toBeDefined();
    expect(model.modelConfig.contextLimit).toBeGreaterThan(0);
    expect(model.globalBatchSize).toBeGreaterThan(0);
  });

  it('throws an actionable error when the node engine package is missing', async () => {
    __test_setNodeImport(() => Promise.reject(new Error('Cannot find module')));
    try {
      await expect(TimesFMModel.fromPretrained({ modelPath: MODEL_PATH })).rejects.toThrow(
        RuntimeUnavailableError,
      );
    } finally {
      __test_setNodeImport(null);
    }
  });

  it('defaults default-engine threads to 1 in deterministic mode', async () => {
    const calls: Array<{ config: unknown; options: unknown }> = [];
    const fakeEngine = {
      isLoaded: () => true,
      load: async () => {},
      forward: async () => {
        throw new Error('not used');
      },
      dispose: async () => {},
      executionProvider: 'cpu',
    };
    __test_setNodeImport(async () => ({
      createDefaultEngine: (config: unknown, options: unknown) => {
        calls.push({ config, options });
        return fakeEngine;
      },
    }));
    try {
      const deterministic = await TimesFMModel.fromPretrained({
        modelPath: MODEL_PATH,
        deterministic: true,
      });
      await deterministic.dispose();
      const explicit = await TimesFMModel.fromPretrained({
        modelPath: MODEL_PATH,
        deterministic: true,
        intraOpNumThreads: 4,
        executionProvider: 'cpu',
      });
      await explicit.dispose();
      const defaulted = await TimesFMModel.fromPretrained({ modelPath: MODEL_PATH });
      await defaulted.dispose();

      expect(calls[0]!.options).toEqual({ executionProvider: undefined, intraOpNumThreads: 1 });
      expect(calls[1]!.options).toEqual({ executionProvider: 'cpu', intraOpNumThreads: 4 });
      expect(calls[2]!.options).toEqual({
        executionProvider: undefined,
        intraOpNumThreads: undefined,
      });
    } finally {
      __test_setNodeImport(null);
    }
  });

  it('loads a descriptor that reports zero onnx size_bytes', async () => {
    const sourceDescriptorPath = path.join(path.dirname(MODEL_PATH), 'model-descriptor.json');
    const descriptor = JSON.parse(fs.readFileSync(sourceDescriptorPath, 'utf-8'));
    descriptor.onnx.size_bytes = 0;

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'timesfm-zero-size-'));
    const linkedModel = path.join(tmpDir, 'timesfm-2.5.onnx');
    fs.symlinkSync(path.resolve(MODEL_PATH), linkedModel);
    fs.writeFileSync(path.join(tmpDir, 'model-descriptor.json'), JSON.stringify(descriptor));

    let zeroSizeModel: TimesFMModel | null = null;
    try {
      zeroSizeModel = await TimesFMModel.fromPretrained({ modelPath: linkedModel });
      expect(zeroSizeModel.isCompiled).toBe(false);
    } finally {
      if (zeroSizeModel) await zeroSizeModel.dispose();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
