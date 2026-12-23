import { describe, it, expect, vi } from 'vitest';
import {
  ConfigValidationError,
  HorizonExceededError,
  InferenceError,
} from '@agentix-e/timesfm-core';
import {
  CHRONOS3_DEFAULT_MAX_CONTEXT,
  CHRONOS3_DEFAULT_MAX_HORIZON,
  CHRONOS3_DEFAULT_MAX_OUTPUT_PATCHES,
  CHRONOS3_MODEL_CONTEXT_LENGTH,
  CHRONOS3_NATIVE_QUANTILE_LEVELS,
  CHRONOS3_OUTPUT_PATCH_SIZE,
  CHRONOS3_STANDARD_QUANTILE_LEVELS,
  CHRONOS3_UPSAMPLING_FACTOR,
  CHRONOS3_UPSAMPLING_MAX_HISTORY,
  Chronos3Forecaster,
  createChronos3Forecaster,
  loadChronos3Session,
  type Chronos3Options,
} from '../src/chronos3';
import {
  wrapOrtSession,
  type OnnxSessionLike,
  type OnnxTensorLike,
  type OrtRuntimeLike,
} from '../src/chronos2';

const ortMock = vi.hoisted(() => {
  const state: {
    createdPaths: string[];
    sessions: Array<{
      inputNames: readonly string[];
      outputNames: readonly string[];
      run: (feeds: Record<string, unknown>) => Promise<Record<string, unknown>>;
      release?: () => Promise<void>;
    }>;
  } = { createdPaths: [], sessions: [] };
  class Tensor {
    type: string;
    data: unknown;
    dims: readonly number[] | undefined;
    constructor(type: string, data: unknown, dims?: readonly number[]) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
  }
  return {
    state,
    Tensor,
    InferenceSession: {
      create: async (modelPath: string) => {
        state.createdPaths.push(modelPath);
        const session = state.sessions.shift();
        if (!session) throw new Error(`no mocked session for ${modelPath}`);
        return session;
      },
    },
  };
});

vi.mock('onnxruntime-node', () => ({
  Tensor: ortMock.Tensor,
  InferenceSession: ortMock.InferenceSession,
}));

const NATIVE_COUNT = CHRONOS3_NATIVE_QUANTILE_LEVELS.length;

function series(values: number[]): Float32Array {
  return Float32Array.from(values);
}

function makeQuantiles(
  horizon: number,
  fill: (q: number, h: number) => number,
  quantiles = NATIVE_COUNT,
): OnnxTensorLike {
  const data = new Float32Array(quantiles * horizon);
  for (let q = 0; q < quantiles; q++) {
    for (let h = 0; h < horizon; h++) {
      data[q * horizon + h] = fill(q, h);
    }
  }
  return { type: 'float32', data, dims: [1, quantiles, horizon] };
}

interface FakeSessionOptions {
  inputNames?: string[];
  outputNames?: string[];
  run?: (feeds: Record<string, OnnxTensorLike>) => Promise<Record<string, OnnxTensorLike>>;
  release?: () => Promise<void>;
}

function createSession(options: FakeSessionOptions = {}) {
  const calls: Array<Record<string, OnnxTensorLike>> = [];
  const session: OnnxSessionLike & { calls: Array<Record<string, OnnxTensorLike>> } = {
    inputNames: options.inputNames ?? ['context', 'future_covariates'],
    outputNames: options.outputNames ?? ['quantile_preds'],
    calls,
    run: async (feeds) => {
      calls.push(feeds);
      if (options.run) return options.run(feeds);
      const horizon = feeds['future_covariates']!.dims[1]!;
      return {
        quantile_preds: makeQuantiles(horizon, (q, h) => q + h * 0.01),
      };
    },
    ...(options.release ? { release: options.release } : {}),
  };
  return session;
}

const cleanOptions: Chronos3Options = {
  symmetricAveraging: false,
  contextUpsampling: false,
  clipNonnegative: false,
  snapIntegers: false,
};

describe('Chronos-3 constants', () => {
  it('exposes the native quantile grid, standard levels and defaults', () => {
    expect(NATIVE_COUNT).toBe(103);
    expect(CHRONOS3_NATIVE_QUANTILE_LEVELS[0]).toBe(0.001);
    expect(CHRONOS3_NATIVE_QUANTILE_LEVELS[1]).toBe(0.005);
    expect(CHRONOS3_NATIVE_QUANTILE_LEVELS[2]).toBe(0.01);
    expect(CHRONOS3_NATIVE_QUANTILE_LEVELS).toContain(0.5);
    expect(CHRONOS3_NATIVE_QUANTILE_LEVELS[102]).toBe(0.999);
    for (let i = 1; i < NATIVE_COUNT; i++) {
      expect(CHRONOS3_NATIVE_QUANTILE_LEVELS[i]!).toBeGreaterThan(
        CHRONOS3_NATIVE_QUANTILE_LEVELS[i - 1]!,
      );
    }
    expect(CHRONOS3_STANDARD_QUANTILE_LEVELS).toEqual([
      0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    ]);
    expect(CHRONOS3_OUTPUT_PATCH_SIZE).toBe(16);
    expect(CHRONOS3_MODEL_CONTEXT_LENGTH).toBe(32768);
    expect(CHRONOS3_DEFAULT_MAX_CONTEXT).toBe(2048);
    expect(CHRONOS3_DEFAULT_MAX_HORIZON).toBe(1024);
    expect(CHRONOS3_DEFAULT_MAX_OUTPUT_PATCHES).toBe(64);
    expect(CHRONOS3_UPSAMPLING_FACTOR).toBe(4);
    expect(CHRONOS3_UPSAMPLING_MAX_HISTORY).toBe(1024);
  });
});

describe('Chronos3Forecaster constructor', () => {
  it('validates the session interface and required inputs', () => {
    expect(() => new Chronos3Forecaster(null as unknown as OnnxSessionLike)).toThrow(
      ConfigValidationError,
    );
    expect(
      () => new Chronos3Forecaster({ inputNames: [], outputNames: [], run: async () => ({}) }),
    ).toThrow(/missing required input "context"/);
    expect(
      () =>
        new Chronos3Forecaster({
          inputNames: ['context'],
          outputNames: ['quantile_preds'],
          run: async () => ({}),
        }),
    ).toThrow(/missing required input "future_covariates"/);
    expect(() => new Chronos3Forecaster(createSession({ outputNames: [] }))).toThrow(
      /exposes no outputs/,
    );
  });

  it('validates numeric options', () => {
    const session = createSession();
    const invalid: Array<[Chronos3Options, RegExp]> = [
      [{ maxContext: 0 }, /maxContext/],
      [{ maxContext: 1.5 }, /maxContext/],
      [{ outputPatchSize: -1 }, /outputPatchSize/],
      [{ maxHorizon: 0 }, /maxHorizon/],
      [{ maxOutputPatches: 0 }, /maxOutputPatches/],
      [{ upsamplingFactor: 0 }, /upsamplingFactor/],
      [{ upsamplingMaxHistory: 0 }, /upsamplingMaxHistory/],
      [{ trendMinObservations: 0 }, /trendMinObservations/],
      [{ trendMinR2: -0.1 }, /trendMinR2/],
      [{ trendMinR2: 1.5 }, /trendMinR2/],
      [{ trendMinR2: Number.NaN }, /trendMinR2/],
    ];
    for (const [options, pattern] of invalid) {
      expect(() => new Chronos3Forecaster(session, options)).toThrow(pattern);
    }
  });

  it('uses the augmented defaults when options are omitted', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session);
    const out = await forecaster.forecast({ targets: [series([1, 2, 3])], horizon: 2 });
    expect(out).toBeTruthy();
    expect(session.calls).toHaveLength(2);
  });

  it('accepts custom patch sizing', () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      outputPatchSize: 8,
      maxHorizon: 32,
      maxOutputPatches: 4,
    });
    expect(forecaster).toBeInstanceOf(Chronos3Forecaster);
  });
});

describe('Chronos3Forecaster forecast', () => {
  it('pads the context to a patch multiple, emits all 103 native levels and standard paths', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    const out = await forecaster.forecast({ targets: [series([1, 2, 3])], horizon: 24 });
    expect(session.calls).toHaveLength(1);
    const feeds = session.calls[0]!;
    expect(feeds['context']!.dims).toEqual([1, 16]);
    const context = feeds['context']!.data as Float32Array;
    expect(context.slice(0, 13).every((v) => Number.isNaN(v))).toBe(true);
    expect(Array.from(context.slice(13))).toEqual([1, 2, 3]);
    expect(feeds['future_covariates']!.dims).toEqual([1, 32]);
    expect(
      Array.from(feeds['future_covariates']!.data as Float32Array).every((v) => Number.isNaN(v)),
    ).toBe(true);

    expect(out.horizon).toBe(24);
    expect(out.nativeQuantileLevels).toEqual([...CHRONOS3_NATIVE_QUANTILE_LEVELS]);
    expect(out.nativeQuantiles).toHaveLength(1);
    expect(out.nativeQuantiles[0]).toHaveLength(103);
    expect(out.pointForecast[0]).toHaveLength(24);
    expect(out.quantileForecast[0]).toHaveLength(10);
    for (const row of out.quantileForecast[0]!) expect(row).toHaveLength(24);

    // point = median (native index 51), standard levels map to native grid values
    for (let h = 0; h < 24; h++) {
      expect(out.pointForecast[0]![h]).toBeCloseTo(51 + h * 0.01, 5);
    }
    const pointPaths = out.quantileForecast[0]!;
    for (const level of [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]) {
      const q = CHRONOS3_NATIVE_QUANTILE_LEVELS.indexOf(level);
      const pathIndex = CHRONOS3_STANDARD_QUANTILE_LEVELS.indexOf(level) + 1;
      for (let h = 0; h < 24; h++) {
        expect(pointPaths[pathIndex]![h]).toBeCloseTo(q + h * 0.01, 5);
      }
    }
    // mean = trapezoidal integration of the native quantile curve over level width
    const levels = CHRONOS3_NATIVE_QUANTILE_LEVELS;
    const totalWidth = levels[NATIVE_COUNT - 1]! - levels[0]!;
    for (let h = 0; h < 3; h++) {
      let integral = 0;
      for (let q = 0; q < NATIVE_COUNT - 1; q++) {
        integral += (levels[q + 1]! - levels[q]!) * 0.5 * (q + h * 0.01 + (q + 1 + h * 0.01));
      }
      expect(pointPaths[0]![h]).toBeCloseTo(integral / totalWidth, 5);
    }
  });

  it('uses the first output name when the graph does not expose quantile_preds', async () => {
    const session = createSession({
      outputNames: ['scores'],
      run: async (feeds) => ({
        scores: makeQuantiles(feeds['future_covariates']!.dims[1]!, (q, h) => q + h),
      }),
    });
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    const out = await forecaster.forecast({ targets: [series([1])], horizon: 3 });
    expect(out.pointForecast[0]![0]).toBeCloseTo(51, 5);
  });

  it('forecasts multiple targets independently', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    const out = await forecaster.forecast({
      targets: [series([1, 2]), series([10, 20, 30])],
      horizon: 4,
    });
    expect(session.calls).toHaveLength(2);
    expect(out.pointForecast).toHaveLength(2);
    expect(out.quantileForecast).toHaveLength(2);
    expect(out.nativeQuantiles).toHaveLength(2);
    expect(out.pointForecast[0]![0]).toBeCloseTo(51, 5);
  });

  it('enforces monotone native quantiles before standard conversion', async () => {
    const session = createSession({
      run: async (feeds) => ({
        quantile_preds: makeQuantiles(feeds['future_covariates']!.dims[1]!, (q, h) => 200 - q + h),
      }),
    });
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    const out = await forecaster.forecast({ targets: [series([1, 2, 3])], horizon: 2 });
    const native = out.nativeQuantiles[0]!;
    for (let h = 0; h < 2; h++) {
      for (let q = 1; q < NATIVE_COUNT; q++) {
        expect(native[q]![h]).toBeGreaterThanOrEqual(native[q - 1]![h]!);
      }
    }
  });

  it('returns zero quantiles without inference for an all-NaN context', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    const out = await forecaster.forecast({
      targets: [series([Number.NaN, Number.NaN]), series([1, 2])],
      horizon: 5,
    });
    expect(session.calls).toHaveLength(1);
    expect(session.calls[0]!['context']!.data).toBeInstanceOf(Float32Array);
    expect(Array.from(out.pointForecast[0]!)).toEqual([0, 0, 0, 0, 0]);
    expect(out.nativeQuantiles[0]).toHaveLength(103);
    for (const row of out.quantileForecast[0]!) {
      expect(Array.from(row)).toEqual([0, 0, 0, 0, 0]);
    }
    expect(out.pointForecast[1]![0]).toBeCloseTo(51, 5);
  });

  it('truncates the context to maxContext, keeping the most recent observations', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, { ...cleanOptions, maxContext: 4 });
    await forecaster.forecast({ targets: [series([1, 2, 3, 4, 5, 6])], horizon: 3 });
    const context = session.calls[0]!['context']!;
    expect(context.dims).toEqual([1, 16]);
    const data = context.data as Float32Array;
    expect(Array.from(data.slice(12))).toEqual([3, 4, 5, 6]);
    expect(data.slice(0, 12).every((v) => Number.isNaN(v))).toBe(true);
  });

  it('validates forecast inputs and horizon limits', async () => {
    const forecaster = new Chronos3Forecaster(createSession(), {
      ...cleanOptions,
      maxHorizon: 32,
    });
    await expect(forecaster.forecast(null as never)).rejects.toBeInstanceOf(ConfigValidationError);
    await expect(forecaster.forecast({ targets: [], horizon: 1 })).rejects.toThrow(
      /at least one series/,
    );
    await expect(
      forecaster.forecast({ targets: [null as never], horizon: 1 }),
    ).rejects.toBeInstanceOf(ConfigValidationError);
    await expect(
      forecaster.forecast({ targets: [new Float32Array(0)], horizon: 1 }),
    ).rejects.toThrow(/non-empty Float32Array/);
    await expect(forecaster.forecast({ targets: [series([1])], horizon: 0 })).rejects.toThrow(
      /horizon must be a positive integer/,
    );
    await expect(forecaster.forecast({ targets: [series([1])], horizon: 1.5 })).rejects.toThrow(
      /horizon must be a positive integer/,
    );
    await expect(forecaster.forecast({ targets: [series([1])], horizon: 33 })).rejects.toThrow(
      HorizonExceededError,
    );
    await expect(
      forecaster.forecast({ targets: [series([1])], horizon: 32 }),
    ).resolves.toBeTruthy();
  });
});

describe('Chronos3Forecaster session errors', () => {
  it('wraps inference failures from Error and non-Error rejections', async () => {
    const withError = new Chronos3Forecaster(
      createSession({
        run: async () => {
          throw new Error('boom');
        },
      }),
      cleanOptions,
    );
    await expect(withError.forecast({ targets: [series([1])], horizon: 2 })).rejects.toThrow(
      /Chronos-3 inference failed: boom/,
    );
    const withString = new Chronos3Forecaster(
      createSession({
        run: async () => {
          throw 'raw-failure';
        },
      }),
      cleanOptions,
    );
    await expect(withString.forecast({ targets: [series([1])], horizon: 2 })).rejects.toThrow(
      /Chronos-3 inference failed: raw-failure/,
    );
  });

  it('rejects missing, non-float, misshaped and non-finite outputs', async () => {
    const missing = new Chronos3Forecaster(createSession({ run: async () => ({}) }), cleanOptions);
    await expect(missing.forecast({ targets: [series([1])], horizon: 2 })).rejects.toThrow(
      /did not return output "quantile_preds"/,
    );

    const wrongType = new Chronos3Forecaster(
      createSession({
        run: async () => ({
          quantile_preds: { type: 'int64', data: new BigInt64Array(1), dims: [1, 1, 1] },
        }),
      }),
      cleanOptions,
    );
    await expect(wrongType.forecast({ targets: [series([1])], horizon: 2 })).rejects.toThrow(
      /not a float32 tensor/,
    );

    const badShapes: number[][] = [
      [103, 16],
      [2, 103, 16],
      [1, 102, 16],
      [1, 103, 8],
    ];
    for (const dims of badShapes) {
      const forecaster = new Chronos3Forecaster(
        createSession({
          run: async () => ({
            quantile_preds: {
              type: 'float32',
              data: new Float32Array(dims.reduce((a, b) => a * b, 1)).fill(1),
              dims,
            },
          }),
        }),
        cleanOptions,
      );
      await expect(forecaster.forecast({ targets: [series([1])], horizon: 16 })).rejects.toThrow(
        /does not match expected/,
      );
    }

    const nonFinite = new Chronos3Forecaster(
      createSession({
        run: async (feeds) => ({
          quantile_preds: makeQuantiles(feeds['future_covariates']!.dims[1]!, (q, h) =>
            q === 0 && h === 0 ? Number.NaN : q + h,
          ),
        }),
      }),
      cleanOptions,
    );
    await expect(nonFinite.forecast({ targets: [series([1])], horizon: 2 })).rejects.toThrow(
      /non-finite quantile at level 0.001, step 0/,
    );
  });
});

describe('Chronos3Forecaster augmentations', () => {
  it('skips symmetric averaging when disabled', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    const out = await forecaster.forecast({ targets: [series([1, 2, 3])], horizon: 2 });
    expect(session.calls).toHaveLength(1);
    expect(out.nativeQuantiles[0]![0]![0]).toBeCloseTo(0, 5);
  });

  it('averages with the negated forecast of the negated series', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      symmetricAveraging: true,
    });
    const out = await forecaster.forecast({ targets: [series([1, 2, 3])], horizon: 2 });
    expect(session.calls).toHaveLength(2);
    const negatedContext = session.calls[1]!['context']!.data as Float32Array;
    expect(Array.from(negatedContext.slice(13))).toEqual([-1, -2, -3]);
    // mirrored quantile q becomes (native(q) - native(102-q)) / 2 = q - 51
    expect(out.nativeQuantiles[0]![0]![0]).toBeCloseTo(-51, 5);
    expect(out.nativeQuantiles[0]![102]![0]).toBeCloseTo(51, 5);
    expect(out.pointForecast[0]![0]).toBeCloseTo(0, 5);
  });

  it('skips symmetric averaging when the context minimum is exactly zero', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      symmetricAveraging: true,
    });
    const out = await forecaster.forecast({ targets: [series([0, 1, 2])], horizon: 2 });
    expect(session.calls).toHaveLength(1);
    expect(out.nativeQuantiles[0]![0]![0]).toBeCloseTo(0, 5);
  });

  it('handles missing leading observations during symmetric averaging', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      symmetricAveraging: true,
    });
    const out = await forecaster.forecast({
      targets: [series([Number.NaN, 1, 2, 3])],
      horizon: 2,
    });
    expect(session.calls).toHaveLength(2);
    expect(out.pointForecast[0]![0]).toBeCloseTo(0, 5);
  });

  it('upsamples short histories and averages the forecast back to the original resolution', async () => {
    const session = createSession({
      run: async (feeds) => ({
        quantile_preds: makeQuantiles(feeds['future_covariates']!.dims[1]!, (_q, h) => h),
      }),
    });
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      contextUpsampling: true,
    });
    const out = await forecaster.forecast({ targets: [series([1, 2, 3, 4])], horizon: 5 });
    expect(session.calls).toHaveLength(1);
    const feeds = session.calls[0]!;
    expect(feeds['context']!.dims).toEqual([1, 16]);
    expect(Array.from(feeds['context']!.data as Float32Array)).toEqual([
      1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4,
    ]);
    expect(feeds['future_covariates']!.dims).toEqual([1, 32]);
    for (let h = 0; h < 5; h++) {
      expect(out.nativeQuantiles[0]![0]![h]).toBeCloseTo(4 * h + 1.5, 5);
    }
  });

  it('pads the upsampled context to a patch multiple when needed', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      contextUpsampling: true,
    });
    await forecaster.forecast({ targets: [series([1, 2, 3])], horizon: 2 });
    const context = session.calls[0]!['context']!;
    expect(context.dims).toEqual([1, 16]);
    const data = context.data as Float32Array;
    expect(data.slice(0, 4).every((v) => Number.isNaN(v))).toBe(true);
    expect(Array.from(data.slice(4))).toEqual([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]);
  });

  it('supports a custom upsampling factor', async () => {
    const session = createSession({
      run: async (feeds) => ({
        quantile_preds: makeQuantiles(feeds['future_covariates']!.dims[1]!, (_q, h) => h),
      }),
    });
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      contextUpsampling: true,
      upsamplingFactor: 2,
    });
    const out = await forecaster.forecast({ targets: [series([1, 2])], horizon: 3 });
    expect(session.calls[0]!['future_covariates']!.dims).toEqual([1, 16]);
    expect(out.nativeQuantiles[0]![0]![0]).toBeCloseTo(0.5, 5);
    expect(out.nativeQuantiles[0]![0]![1]).toBeCloseTo(2.5, 5);
    expect(out.nativeQuantiles[0]![0]![2]).toBeCloseTo(4.5, 5);
  });

  it('skips upsampling when the upsampled horizon exceeds the direct limit', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      contextUpsampling: true,
    });
    await forecaster.forecast({ targets: [series([1, 2, 3])], horizon: 300 });
    expect(session.calls[0]!['context']!.dims).toEqual([1, 16]);
    expect(session.calls[0]!['future_covariates']!.dims).toEqual([1, 304]);
  });

  it('respects maxOutputPatches when deciding to upsample', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      contextUpsampling: true,
      maxOutputPatches: 1,
    });
    await forecaster.forecast({ targets: [series([1, 2, 3])], horizon: 5 });
    expect(session.calls[0]!['context']!.dims).toEqual([1, 16]);
    expect(session.calls[0]!['future_covariates']!.dims).toEqual([1, 16]);
  });

  it('skips upsampling when the observed span exceeds the history limit', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      contextUpsampling: true,
      upsamplingMaxHistory: 4,
    });
    await forecaster.forecast({ targets: [series([1, 2, 3, 4, 5])], horizon: 2 });
    expect(session.calls[0]!['context']!.dims).toEqual([1, 16]);
    expect(session.calls[0]!['future_covariates']!.dims).toEqual([1, 16]);
  });

  it('skips upsampling for histories longer than the default 1024 history cap', async () => {
    const session = createSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      contextUpsampling: true,
    });
    const history = new Float32Array(1025).fill(1);
    await forecaster.forecast({ targets: [history], horizon: 2 });
    expect(session.calls[0]!['context']!.dims[0]).toBe(1);
    expect(session.calls[0]!['context']!.dims[1]).toBeGreaterThan(1024);
  });

  it('clips forecasts at zero for non-negative contexts only', async () => {
    const session = createSession({
      run: async (feeds) => ({
        quantile_preds: makeQuantiles(feeds['future_covariates']!.dims[1]!, (q) => q - 200),
      }),
    });
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      clipNonnegative: true,
    });
    const clipped = await forecaster.forecast({ targets: [series([1, 2, 3])], horizon: 2 });
    expect(clipped.nativeQuantiles[0]![0]![0]).toBe(0);
    expect(clipped.pointForecast[0]![0]).toBe(0);

    const unclipped = await forecaster.forecast({
      targets: [series([Number.NaN, -1, 2, 3])],
      horizon: 2,
    });
    expect(unclipped.pointForecast[0]![0]).toBe(-149);

    const positiveSession = createSession();
    const positiveForecaster = new Chronos3Forecaster(positiveSession, {
      ...cleanOptions,
      clipNonnegative: true,
    });
    const kept = await positiveForecaster.forecast({ targets: [series([1, 2, 3])], horizon: 2 });
    expect(kept.pointForecast[0]![0]).toBeCloseTo(51, 5);
  });

  it('rounds forecasts half-to-even for integer-valued contexts only', async () => {
    const fractions = [0.25, 0.5, 0.75];
    const session = createSession({
      run: async (feeds) => ({
        quantile_preds: makeQuantiles(
          feeds['future_covariates']!.dims[1]!,
          (q, h) => q + fractions[h % fractions.length]!,
        ),
      }),
    });
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      snapIntegers: true,
    });
    const rounded = await forecaster.forecast({
      targets: [series([Number.NaN, 1, 2, 3])],
      horizon: 3,
    });
    // q=0: 0.25->0, 0.5->0 (tie to even), 0.75->1
    expect(rounded.nativeQuantiles[0]![0]![0]).toBe(0);
    expect(rounded.nativeQuantiles[0]![0]![1]).toBe(0);
    expect(rounded.nativeQuantiles[0]![0]![2]).toBe(1);
    // q=1: 1.25->1, 1.5->2 (tie to even), 1.75->2
    expect(rounded.nativeQuantiles[0]![1]![0]).toBe(1);
    expect(rounded.nativeQuantiles[0]![1]![1]).toBe(2);
    expect(rounded.nativeQuantiles[0]![1]![2]).toBe(2);

    const fractional = await forecaster.forecast({ targets: [series([1.5, 2.5])], horizon: 2 });
    expect(fractional.nativeQuantiles[0]![0]![0]).toBeCloseTo(0.25, 5);
  });
});

describe('Chronos3Forecaster trend differencing', () => {
  function trendSession() {
    let call = 0;
    return createSession({
      run: async (feeds) => {
        call++;
        const horizon = feeds['future_covariates']!.dims[1]!;
        return {
          quantile_preds: makeQuantiles(horizon, (q, h) => {
            const level = CHRONOS3_NATIVE_QUANTILE_LEVELS[q]!;
            return call === 1 ? level + h * 10 : level + h * 2;
          }),
        };
      },
    });
  }

  it('averages the direct forecast with the cumulated differenced forecast for trending contexts', async () => {
    const session = trendSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      trendDifferencing: true,
      clipNonnegative: false,
      snapIntegers: false,
    });
    const history = Array.from({ length: 12 }, (_, i) => i + 1);
    const out = await forecaster.forecast({ targets: [series(history)], horizon: 2 });
    expect(session.calls).toHaveLength(2);
    const differenced = session.calls[1]!['context']!.data as Float32Array;
    expect(Number.isNaN(differenced[3])).toBe(true);
    expect(Number.isNaN(differenced[4])).toBe(true);
    expect(Array.from(differenced.slice(5))).toEqual(new Array(11).fill(1));

    const sqrt2 = Math.sqrt(2);
    // Native quantile grid: q0 = 0.001, q51 = 0.5, q102 = 0.999.
    // Direct forecast at step 0 is q; cumulated differenced forecast is 12 + q.
    expect(out.nativeQuantiles[0]![0]![0]).toBeCloseTo(6 + 0.001, 4);
    expect(out.nativeQuantiles[0]![51]![0]).toBeCloseTo(6 + 0.5, 4);
    // Step 1: direct is q + 10; cumulated is 15 + sqrt(2) * (q - 0.5).
    expect(out.nativeQuantiles[0]![51]![1]).toBeCloseTo(12.75, 4);
    expect(out.nativeQuantiles[0]![102]![1]).toBeCloseTo(
      (10 + 0.999 + 15 + sqrt2 * (0.999 - 0.5)) / 2,
      4,
    );
    expect(out.nativeQuantiles[0]![0]![1]).toBeCloseTo(
      (10 + 0.001 + 15 + sqrt2 * (0.001 - 0.5)) / 2,
      4,
    );
  });

  it('supports horizontal (zero-offset) differenced forecasts', async () => {
    const session = createSession({
      run: async (feeds) => ({
        quantile_preds: makeQuantiles(feeds['future_covariates']!.dims[1]!, (_q, h) => h),
      }),
    });
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      trendDifferencing: true,
    });
    const history = Array.from({ length: 12 }, (_, i) => i + 1);
    const out = await forecaster.forecast({ targets: [series(history)], horizon: 2 });
    expect(session.calls).toHaveLength(2);
    // direct: [0, 1]; cumulated: [12, 13]; average: [6, 7]
    expect(Array.from(out.nativeQuantiles[0]![0]!)).toEqual([6, 7]);
    expect(Array.from(out.nativeQuantiles[0]![102]!)).toEqual([6, 7]);
  });

  it('detects exponential running totals and decreasing running totals', async () => {
    const history = Array.from({ length: 12 }, (_, i) => 2 ** i);
    const increasing = trendSession();
    const incForecaster = new Chronos3Forecaster(increasing, {
      ...cleanOptions,
      trendDifferencing: true,
    });
    await incForecaster.forecast({ targets: [series(history)], horizon: 2 });
    expect(increasing.calls).toHaveLength(2);

    const decreasing = trendSession();
    const decForecaster = new Chronos3Forecaster(decreasing, {
      ...cleanOptions,
      trendDifferencing: true,
    });
    await decForecaster.forecast({
      targets: [series([...history].reverse())],
      horizon: 2,
    });
    expect(decreasing.calls).toHaveLength(2);
  });

  it('skips trend differencing when linear fit fails and steps are not one-directional', async () => {
    const session = trendSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      trendDifferencing: true,
    });
    await forecaster.forecast({
      targets: [series([1, -1, 2, 0, 3, -2, 4, 1, 5, -3, 6, 2])],
      horizon: 2,
    });
    expect(session.calls).toHaveLength(1);
  });

  it('skips trend differencing for constant series, short contexts and missing trailing values', async () => {
    const forecasterWith = () => {
      const session = trendSession();
      return {
        session,
        forecaster: new Chronos3Forecaster(session, {
          ...cleanOptions,
          trendDifferencing: true,
        }),
      };
    };

    const constant = forecasterWith();
    await constant.forecaster.forecast({
      targets: [series(new Array(12).fill(5))],
      horizon: 2,
    });
    expect(constant.session.calls).toHaveLength(1);

    const short = forecasterWith();
    await short.forecaster.forecast({ targets: [series([1, 2, 3, 4])], horizon: 2 });
    expect(short.session.calls).toHaveLength(1);

    const trailingNaN = forecasterWith();
    await trailingNaN.forecaster.forecast({
      targets: [series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, Number.NaN])],
      horizon: 2,
    });
    expect(trailingNaN.session.calls).toHaveLength(1);
  });

  it('handles NaNs in linear and forward-filled trend detection', async () => {
    const leadingNaN = trendSession();
    const leadingForecaster = new Chronos3Forecaster(leadingNaN, {
      ...cleanOptions,
      trendDifferencing: true,
    });
    const linearWithNaN = [
      Number.NaN,
      Number.NaN,
      Number.NaN,
      Number.NaN,
      ...Array.from({ length: 12 }, (_, i) => i + 1),
    ];
    await leadingForecaster.forecast({ targets: [series(linearWithNaN)], horizon: 2 });
    expect(leadingNaN.calls).toHaveLength(2);

    const exponentialWithNaN = trendSession();
    const exponentialForecaster = new Chronos3Forecaster(exponentialWithNaN, {
      ...cleanOptions,
      trendDifferencing: true,
    });
    await exponentialForecaster.forecast({
      targets: [
        series([
          Number.NaN,
          Number.NaN,
          Number.NaN,
          ...Array.from({ length: 12 }, (_, i) => 2 ** i),
        ]),
      ],
      horizon: 2,
    });
    expect(exponentialWithNaN.calls).toHaveLength(2);

    const gap = trendSession();
    const gapForecaster = new Chronos3Forecaster(gap, {
      ...cleanOptions,
      trendDifferencing: true,
    });
    const gapSeries = [1, 2, Number.NaN, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
    await gapForecaster.forecast({ targets: [series(gapSeries)], horizon: 2 });
    expect(gap.calls).toHaveLength(2);
  });

  it('allows per-call trendDifferencing overrides', async () => {
    const defaultOff = trendSession();
    const offForecaster = new Chronos3Forecaster(defaultOff, cleanOptions);
    await offForecaster.forecast({
      targets: [series(Array.from({ length: 12 }, (_, i) => i + 1))],
      horizon: 2,
      trendDifferencing: true,
    });
    expect(defaultOff.calls).toHaveLength(2);

    const defaultOn = trendSession();
    const onForecaster = new Chronos3Forecaster(defaultOn, {
      ...cleanOptions,
      trendDifferencing: true,
    });
    await onForecaster.forecast({
      targets: [series(Array.from({ length: 12 }, (_, i) => i + 1))],
      horizon: 2,
      trendDifferencing: false,
    });
    expect(defaultOn.calls).toHaveLength(1);
  });

  it('respects custom trend thresholds', async () => {
    const session = trendSession();
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      trendDifferencing: true,
      trendMinR2: 0.99,
      trendMinObservations: 10,
    });
    // Exponential growth has R² ~0.57 < 0.99 but is a running total.
    await forecaster.forecast({
      targets: [series(Array.from({ length: 12 }, (_, i) => 2 ** i))],
      horizon: 2,
    });
    expect(session.calls).toHaveLength(2);
  });
});

function makeBatchQuantiles(
  batch: number,
  horizon: number,
  fill: (row: number, q: number, h: number) => number,
): OnnxTensorLike {
  const data = new Float32Array(batch * NATIVE_COUNT * horizon);
  for (let r = 0; r < batch; r++) {
    for (let q = 0; q < NATIVE_COUNT; q++) {
      for (let h = 0; h < horizon; h++) {
        data[(r * NATIVE_COUNT + q) * horizon + h] = fill(r, q, h);
      }
    }
  }
  return { type: 'float32', data, dims: [batch, NATIVE_COUNT, horizon] };
}

function createGroupSession(
  run: (feeds: Record<string, OnnxTensorLike>) => Promise<Record<string, OnnxTensorLike>>,
  inputNames = ['context', 'future_covariates', 'group_ids'],
) {
  return createSession({ inputNames, run });
}

describe('Chronos3Forecaster cross-learning', () => {
  it('sends group_ids on single-row forecasts for group-capable models', async () => {
    const session = createSession({
      inputNames: ['context', 'future_covariates', 'group_ids'],
      run: async (feeds) => ({
        quantile_preds: makeBatchQuantiles(
          feeds['context']!.dims[0]!,
          feeds['future_covariates']!.dims[1]!,
          (r, q, h) => q + h * 0.01,
        ),
      }),
    });
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    const out = await forecaster.forecast({ targets: [series([1, 2, 3])], horizon: 2 });
    expect(out.pointForecast[0]![0]).toBeCloseTo(51, 5);
    const feeds = session.calls[0]!;
    expect(feeds['group_ids']!.type).toBe('int64');
    expect(feeds['group_ids']!.dims).toEqual([1]);
    expect(Array.from(feeds['group_ids']!.data as BigInt64Array)).toEqual([0n]);
  });

  it('forecasts a group jointly with left-padded rows and zero group ids', async () => {
    const session = createGroupSession(async (feeds) => {
      const batch = feeds['context']!.dims[0]!;
      const horizon = feeds['future_covariates']!.dims[1]!;
      return {
        quantile_preds: makeBatchQuantiles(batch, horizon, (r, q, h) => 100 * r + q + h * 0.01),
      };
    });
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    const out = await forecaster.forecast({
      targets: [series([1, 2, 3]), series([4, 5]), series([6, 7, 8, 9, 10])],
      horizon: 24,
      crossLearning: true,
    });
    expect(session.calls).toHaveLength(1);
    const feeds = session.calls[0]!;
    expect(feeds['context']!.dims).toEqual([3, 16]);
    const context = feeds['context']!.data as Float32Array;
    expect(context.slice(0, 13).every((v) => Number.isNaN(v))).toBe(true);
    expect(Array.from(context.slice(13, 16))).toEqual([1, 2, 3]);
    expect(context.slice(16, 30).every((v) => Number.isNaN(v))).toBe(true);
    expect(Array.from(context.slice(30, 32))).toEqual([4, 5]);
    expect(Array.from(context.slice(43, 48))).toEqual([6, 7, 8, 9, 10]);
    expect(feeds['future_covariates']!.dims).toEqual([3, 32]);
    expect(feeds['group_ids']!.dims).toEqual([3]);
    expect(Array.from(feeds['group_ids']!.data as BigInt64Array)).toEqual([0n, 0n, 0n]);
    for (let r = 0; r < 3; r++) {
      expect(out.pointForecast[r]![0]).toBeCloseTo(100 * r + 51, 3);
      expect(out.quantileForecast[r]![1]![0]).toBeCloseTo(100 * r + 11, 3);
    }
  });

  it('splits targets into consecutive cross-learning batches', async () => {
    const session = createGroupSession(async (feeds) => {
      const batch = feeds['context']!.dims[0]!;
      return {
        quantile_preds: makeBatchQuantiles(batch, 16, (r, q) => r * 10 + q),
      };
    });
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    const out = await forecaster.forecast({
      targets: [series([1, 2]), series([3, 4]), series([5, 6])],
      horizon: 4,
      crossLearning: true,
      batchSize: 2,
    });
    expect(session.calls).toHaveLength(2);
    expect(session.calls[0]!['context']!.dims[0]).toBe(2);
    expect(session.calls[1]!['context']!.dims[0]).toBe(1);
    expect(out.pointForecast.map((row) => row[0])).toEqual([51, 61, 51]);
  });

  it('returns zero quantiles for all-NaN targets without inference', async () => {
    const session = createGroupSession(async (feeds) => {
      const batch = feeds['context']!.dims[0]!;
      return {
        quantile_preds: makeBatchQuantiles(batch, 16, (_r, q) => q),
      };
    });
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    const allNaN = new Float32Array([Number.NaN, Number.NaN]);
    const all = await forecaster.forecast({
      targets: [allNaN, allNaN],
      horizon: 4,
      crossLearning: true,
    });
    expect(session.calls).toHaveLength(0);
    for (const row of all.pointForecast) {
      expect(Array.from(row)).toEqual([0, 0, 0, 0]);
    }
    const mixed = await forecaster.forecast({
      targets: [allNaN, series([1, 2])],
      horizon: 4,
      crossLearning: true,
    });
    expect(session.calls).toHaveLength(1);
    expect(Array.from(mixed.pointForecast[0]!)).toEqual([0, 0, 0, 0]);
    expect(mixed.pointForecast[1]![0]).toBeCloseTo(51, 5);
  });

  it('rejects cross-learning on legacy models and invalid batch sizes', async () => {
    const legacy = new Chronos3Forecaster(createSession(), cleanOptions);
    await expect(
      legacy.forecast({ targets: [series([1, 2])], horizon: 2, crossLearning: true }),
    ).rejects.toThrow(/group_ids/);
    const group = new Chronos3Forecaster(
      createGroupSession(async (feeds) => ({
        quantile_preds: makeBatchQuantiles(
          feeds['context']!.dims[0]!,
          feeds['future_covariates']!.dims[1]!,
          (_r, q) => q,
        ),
      })),
      cleanOptions,
    );
    for (const batchSize of [0, -1, 1.5]) {
      await expect(
        group.forecast({
          targets: [series([1, 2])],
          horizon: 2,
          crossLearning: true,
          batchSize,
        }),
      ).rejects.toThrow(/batchSize/);
    }
    const ok = await group.forecast({
      targets: [series([1, 2]), series([3, 4])],
      horizon: 2,
      crossLearning: true,
      batchSize: 1,
    });
    expect(ok.pointForecast).toHaveLength(2);
  });

  it('upsamples the whole group when the longest history is eligible and averages back', async () => {
    const session = createGroupSession(async (feeds) => {
      const batch = feeds['context']!.dims[0]!;
      const horizon = feeds['future_covariates']!.dims[1]!;
      return {
        quantile_preds: makeBatchQuantiles(batch, horizon, (_r, q, h) => q + h * 0.01),
      };
    });
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      contextUpsampling: true,
    });
    const out = await forecaster.forecast({
      targets: [series([1, 2, 3, 4])],
      horizon: 2,
      crossLearning: true,
    });
    expect(session.calls).toHaveLength(1);
    const feeds = session.calls[0]!;
    expect(feeds['context']!.dims).toEqual([1, 16]);
    expect(feeds['future_covariates']!.dims).toEqual([1, 16]);
    expect(out.pointForecast[0]![0]).toBeCloseTo(51.015, 4);
    expect(out.pointForecast[0]![1]).toBeCloseTo(51.055, 4);
  });

  it('disables group upsampling when any row exceeds the history cap', async () => {
    const session = createGroupSession(async (feeds) => {
      const batch = feeds['context']!.dims[0]!;
      const horizon = feeds['future_covariates']!.dims[1]!;
      return {
        quantile_preds: makeBatchQuantiles(batch, horizon, (_r, q) => q),
      };
    });
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      contextUpsampling: true,
    });
    const long = new Float32Array(1025).fill(1);
    await forecaster.forecast({
      targets: [series([1, 2, 3, 4]), long],
      horizon: 2,
      crossLearning: true,
    });
    expect(session.calls).toHaveLength(1);
    expect(session.calls[0]!['context']!.dims).toEqual([2, 1040]);
  });

  it('averages the group with the negated forecast unless every row is floored at zero', async () => {
    const session = createGroupSession(async (feeds) => {
      const batch = feeds['context']!.dims[0]!;
      const context = feeds['context']!.data as Float32Array;
      const negated = context.find((v) => Number.isFinite(v))! < 0;
      return {
        quantile_preds: makeBatchQuantiles(batch, 16, (_r, q) => (negated ? q : q)),
      };
    });
    const forecaster = new Chronos3Forecaster(session, {
      ...cleanOptions,
      symmetricAveraging: true,
    });
    const out = await forecaster.forecast({
      targets: [series([0, 1, 2]), series([1, 2, 3])],
      horizon: 2,
      crossLearning: true,
    });
    expect(session.calls).toHaveLength(2);
    expect(out.pointForecast[0]![0]).toBeCloseTo(51, 5);
    expect(out.pointForecast[1]![0]).toBeCloseTo(0, 5);
    const flooredSession = createGroupSession(async (feeds) => ({
      quantile_preds: makeBatchQuantiles(feeds['context']!.dims[0]!, 16, (_r, q) => q),
    }));
    const floored = new Chronos3Forecaster(flooredSession, {
      ...cleanOptions,
      symmetricAveraging: true,
    });
    await floored.forecast({
      targets: [series([0, 1, 2]), series([0, 2, 3])],
      horizon: 2,
      crossLearning: true,
    });
    expect(flooredSession.calls).toHaveLength(1);
  });

  it('runs trend differencing on the trending rows only as their own group', async () => {
    const session = createGroupSession(async (feeds) => {
      const batch = feeds['context']!.dims[0]!;
      const context = feeds['context']!.data as Float32Array;
      const isDifferenced = Number.isNaN(context[12]);
      return {
        quantile_preds: makeBatchQuantiles(batch, 16, (_r, q, h) =>
          isDifferenced ? q * 0.01 + h * 0.001 : q + h * 0.01,
        ),
      };
    });
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    const ramp = (start: number) => Float32Array.from({ length: 20 }, (_, i) => start + i);
    const flat = series(new Array(20).fill(5));
    const out = await forecaster.forecast({
      targets: [ramp(0), flat, ramp(10)],
      horizon: 2,
      trendDifferencing: true,
      crossLearning: true,
    });
    expect(session.calls).toHaveLength(2);
    const differenced = session.calls[1]!;
    expect(differenced['context']!.dims).toEqual([2, 32]);
    const data = differenced['context']!.data as Float32Array;
    expect(Number.isNaN(data[12])).toBe(true);
    expect(data[13]).toBe(1);
    expect(Number.isNaN(data[32 + 12])).toBe(true);
    expect(data[32 + 13]).toBe(1);
    expect(out.pointForecast[1]![0]).toBeCloseTo(51, 5);
    expect(out.pointForecast[0]![0]).toBeLessThan(51);
  });

  it('skips trend differencing in a group with no trending rows', async () => {
    const session = createGroupSession(async (feeds) => ({
      quantile_preds: makeBatchQuantiles(feeds['context']!.dims[0]!, 16, (_r, q) => q),
    }));
    const forecaster = new Chronos3Forecaster(session, cleanOptions);
    await forecaster.forecast({
      targets: [series(new Array(20).fill(5)), series(new Array(20).fill(7))],
      horizon: 2,
      trendDifferencing: true,
      crossLearning: true,
    });
    expect(session.calls).toHaveLength(1);
  });

  it('surfaces group inference failures and malformed batch outputs', async () => {
    const failing = new Chronos3Forecaster(
      createGroupSession(async () => {
        throw 'boom';
      }),
      cleanOptions,
    );
    await expect(
      failing.forecast({ targets: [series([1, 2])], horizon: 2, crossLearning: true }),
    ).rejects.toThrow(/Chronos-3 inference failed: boom/);
    const wrongBatch = new Chronos3Forecaster(
      createGroupSession(async () => ({
        quantile_preds: makeBatchQuantiles(1, 16, (_r, q) => q),
      })),
      cleanOptions,
    );
    await expect(
      wrongBatch.forecast({
        targets: [series([1, 2]), series([3, 4])],
        horizon: 2,
        crossLearning: true,
      }),
    ).rejects.toThrow(/expected \[2, 103, >= 2\]/);
    const nonFinite = new Chronos3Forecaster(
      createGroupSession(async (feeds) => ({
        quantile_preds: makeBatchQuantiles(feeds['context']!.dims[0]!, 16, (_r, q, h) =>
          q === 0 && h === 0 ? Number.NaN : q,
        ),
      })),
      cleanOptions,
    );
    await expect(
      nonFinite.forecast({
        targets: [series([1, 2]), series([3, 4])],
        horizon: 2,
        crossLearning: true,
      }),
    ).rejects.toThrow(/non-finite quantile/);
  });
});

describe('Chronos3Forecaster dispose', () => {
  it('releases once, is idempotent and blocks later forecasts', async () => {
    const release = vi.fn(async () => {});
    const forecaster = new Chronos3Forecaster(createSession({ release }), cleanOptions);
    await forecaster.forecast({ targets: [series([1, 2])], horizon: 2 });
    await forecaster.dispose();
    await forecaster.dispose();
    expect(release).toHaveBeenCalledTimes(1);
    await expect(forecaster.forecast({ targets: [series([1, 2])], horizon: 2 })).rejects.toThrow(
      InferenceError,
    );
  });

  it('disposes sessions without a release hook', async () => {
    const forecaster = new Chronos3Forecaster(createSession(), cleanOptions);
    await expect(forecaster.dispose()).resolves.toBeUndefined();
  });
});

describe('Chronos-3 session loading', () => {
  it('rejects empty model paths', async () => {
    await expect(loadChronos3Session('')).rejects.toBeInstanceOf(ConfigValidationError);
  });

  it('loads through an injected runtime and wraps ORT sessions', async () => {
    const createdPaths: string[] = [];
    const raw = {
      inputNames: ['context', 'future_covariates'],
      outputNames: ['quantile_preds'],
      run: async () => ({
        quantile_preds: { data: new Float32Array([1, 2]), dims: [1, 1, 2] },
      }),
      release: async () => {},
    };
    const ort: OrtRuntimeLike = {
      Tensor: ortMock.Tensor as unknown as OrtRuntimeLike['Tensor'],
      InferenceSession: {
        create: async (path: string) => {
          createdPaths.push(path);
          return raw;
        },
      },
    };
    const session = await loadChronos3Session('injected-model.onnx', { ort });
    expect(createdPaths).toEqual(['injected-model.onnx']);
    expect(session.inputNames).toEqual(['context', 'future_covariates']);
    approveSession(session);
    const wrapped = wrapOrtSession(ort, raw as never);
    const outputs = await wrapped.run({
      context: { type: 'float32', data: new Float32Array([1]), dims: [1, 1] },
    });
    expect(outputs['quantile_preds']!.dims).toEqual([1, 1, 2]);
  });

  it('loads through the dynamic onnxruntime-node import', async () => {
    const raw = {
      inputNames: ['context', 'future_covariates'],
      outputNames: ['quantile_preds'],
      run: async (feeds: Record<string, unknown>) => {
        const future = feeds['future_covariates'] as { dims: number[] };
        return { quantile_preds: makeQuantiles(future.dims[1]!, (q, h) => q + h) };
      },
      release: async () => {},
    };
    ortMock.state.createdPaths = [];
    ortMock.state.sessions.push(raw as never);
    const session = await loadChronos3Session('dynamic-model.onnx');
    expect(ortMock.state.createdPaths).toEqual(['dynamic-model.onnx']);
    expect(session.outputNames).toEqual(['quantile_preds']);

    ortMock.state.sessions.push(raw as never);
    const forecaster = await createChronos3Forecaster('created-model.onnx', {
      ...cleanOptions,
      maxContext: 64,
    });
    expect(forecaster).toBeInstanceOf(Chronos3Forecaster);
    const out = await forecaster.forecast({ targets: [series([1, 2])], horizon: 16 });
    expect(out.horizon).toBe(16);
    await expect(createChronos3Forecaster('', {})).rejects.toBeInstanceOf(ConfigValidationError);
  });
});

function approveSession(session: OnnxSessionLike): void {
  expect(Array.isArray(session.inputNames)).toBe(true);
  expect(Array.isArray(session.outputNames)).toBe(true);
}
