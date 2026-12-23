import { describe, it, expect, vi } from 'vitest';
import {
  ConfigValidationError,
  HorizonExceededError,
  InferenceError,
} from '@agentix-e/timesfm-core';
import {
  CHRONOS2_DEFAULT_MAX_CONTEXT,
  CHRONOS2_DEFAULT_MAX_HORIZON,
  CHRONOS2_NATIVE_QUANTILE_LEVELS,
  CHRONOS2_OUTPUT_PATCH_SIZE,
  CHRONOS2_STANDARD_QUANTILE_LEVELS,
  Chronos2Forecaster,
  createChronos2Forecaster,
  loadChronos2Session,
  wrapOrtSession,
  type Chronos2ForecastParams,
  type OnnxSessionLike,
  type OnnxTensorLike,
  type OrtRuntimeLike,
} from '../src/chronos2';

const REQUIRED_INPUTS = [
  'context',
  'group_ids',
  'attention_mask',
  'future_covariates',
  'future_covariates_mask',
];

/** Mutable onnxruntime-node mock backing the dynamic import tests. */
const ortMock = vi.hoisted(() => {
  const state: {
    createdPaths: string[];
    sessions: Array<{
      inputNames: readonly string[];
      outputNames: readonly string[];
      run: (feeds: Record<string, unknown>) => Promise<Record<string, unknown>>;
      release: () => Promise<void>;
    }>;
    tensors: Array<{ type: string; data: unknown; dims: readonly number[] | undefined }>;
  } = { createdPaths: [], sessions: [], tensors: [] };
  class Tensor {
    type: string;
    data: unknown;
    dims: readonly number[] | undefined;
    constructor(type: string, data: unknown, dims?: readonly number[]) {
      this.type = type;
      this.data = data;
      this.dims = dims;
      state.tensors.push({ type, data, dims });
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

function makeOutput(
  batch: number,
  quantiles: number,
  horizon: number,
  fill: (b: number, q: number, h: number) => number = (b, q, h) => b * 100 + q * 10 + h * 0.1,
): OnnxTensorLike {
  const data = new Float32Array(batch * quantiles * horizon);
  for (let b = 0; b < batch; b++) {
    for (let q = 0; q < quantiles; q++) {
      for (let h = 0; h < horizon; h++) {
        data[(b * quantiles + q) * horizon + h] = fill(b, q, h);
      }
    }
  }
  return { type: 'float32', data, dims: [batch, quantiles, horizon] };
}

interface MockSessionOptions {
  inputNames?: string[];
  outputNames?: string[];
  outputs?: (feeds: Record<string, OnnxTensorLike>) => Record<string, OnnxTensorLike>;
  run?: (feeds: Record<string, OnnxTensorLike>) => Promise<Record<string, OnnxTensorLike>>;
  release?: () => Promise<void>;
}

function createMockSession(options: MockSessionOptions = {}) {
  const calls: Array<Record<string, OnnxTensorLike>> = [];
  const session: OnnxSessionLike & { calls: Array<Record<string, OnnxTensorLike>> } = {
    inputNames: options.inputNames ?? [...REQUIRED_INPUTS],
    outputNames: options.outputNames ?? ['quantile_preds'],
    calls,
    run: async (feeds) => {
      calls.push(feeds);
      if (options.run) return options.run(feeds);
      if (options.outputs) return options.outputs(feeds);
      const future = feeds['future_covariates']!;
      const [batch, horizon] = future.dims;
      return {
        quantile_preds: makeOutput(batch!, CHRONOS2_NATIVE_QUANTILE_LEVELS.length, horizon!),
      };
    },
    ...(options.release ? { release: options.release } : {}),
  };
  return session;
}

function series(values: number[]): Float32Array {
  return Float32Array.from(values);
}

describe('Chronos-2 constants', () => {
  it('exposes native quantile levels, standard levels and defaults', () => {
    expect(CHRONOS2_NATIVE_QUANTILE_LEVELS).toHaveLength(21);
    expect(CHRONOS2_NATIVE_QUANTILE_LEVELS[0]).toBe(0.01);
    expect(CHRONOS2_NATIVE_QUANTILE_LEVELS[10]).toBe(0.5);
    expect(CHRONOS2_NATIVE_QUANTILE_LEVELS[20]).toBe(0.99);
    for (let i = 1; i < CHRONOS2_NATIVE_QUANTILE_LEVELS.length; i++) {
      expect(CHRONOS2_NATIVE_QUANTILE_LEVELS[i]!).toBeGreaterThan(
        CHRONOS2_NATIVE_QUANTILE_LEVELS[i - 1]!,
      );
    }
    expect(CHRONOS2_STANDARD_QUANTILE_LEVELS).toEqual([
      0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
    ]);
    expect(CHRONOS2_DEFAULT_MAX_CONTEXT).toBe(2048);
    expect(CHRONOS2_OUTPUT_PATCH_SIZE).toBe(16);
    expect(CHRONOS2_DEFAULT_MAX_HORIZON).toBe(1024);
    expect(Object.isFrozen(CHRONOS2_NATIVE_QUANTILE_LEVELS)).toBe(true);
    expect(Object.isFrozen(CHRONOS2_STANDARD_QUANTILE_LEVELS)).toBe(true);
  });
});

describe('Chronos2Forecaster construction', () => {
  it('rejects non-session values', () => {
    expect(() => new Chronos2Forecaster(null as unknown as OnnxSessionLike)).toThrow(
      /session-like object/,
    );
    expect(() => new Chronos2Forecaster({} as OnnxSessionLike)).toThrow(/session-like object/);
    expect(
      () =>
        new Chronos2Forecaster({
          inputNames: 'context',
          outputNames: [],
        } as unknown as OnnxSessionLike),
    ).toThrow(/session-like object/);
  });

  it('requires every graph input and at least one output', () => {
    for (const missing of REQUIRED_INPUTS) {
      const session = createMockSession({
        inputNames: REQUIRED_INPUTS.filter((name) => name !== missing),
      });
      expect(() => new Chronos2Forecaster(session)).toThrow(
        new RegExp(`missing required input "${missing}"`),
      );
    }
    const noOutput = createMockSession({ outputNames: [] });
    expect(() => new Chronos2Forecaster(noOutput)).toThrow(/exposes no outputs/);
  });

  it('validates numeric options and quantile levels', () => {
    const session = createMockSession();
    expect(() => new Chronos2Forecaster(session, { maxContext: 0 })).toThrow(/maxContext/);
    expect(() => new Chronos2Forecaster(session, { maxContext: 1.5 })).toThrow(/maxContext/);
    expect(() => new Chronos2Forecaster(session, { outputPatchSize: 0 })).toThrow(
      /outputPatchSize/,
    );
    expect(() => new Chronos2Forecaster(session, { maxHorizon: -1 })).toThrow(/maxHorizon/);
    expect(
      () => new Chronos2Forecaster(session, { quantileLevels: [0.5] as unknown as number[] }),
    ).toThrow(/at least two levels/);
    expect(
      () => new Chronos2Forecaster(session, { quantileLevels: 'bad' as unknown as number[] }),
    ).toThrow(/at least two levels/);
    expect(() => new Chronos2Forecaster(session, { quantileLevels: [0, 0.5] })).toThrow(
      /lie in \(0, 1\)/,
    );
    expect(() => new Chronos2Forecaster(session, { quantileLevels: [0.5, NaN] })).toThrow(
      /lie in \(0, 1\)/,
    );
    expect(() => new Chronos2Forecaster(session, { quantileLevels: [0.5, 0.5] })).toThrow(
      /strictly increasing/,
    );
    expect(() => new Chronos2Forecaster(session, { quantileLevels: [0.6, 0.5] })).toThrow(
      /strictly increasing/,
    );
    expect(() => new Chronos2Forecaster(session, { quantileLevels: [0.2, 0.8] })).toThrow(
      /do not cover required standard level/,
    );
    expect(
      () => new Chronos2Forecaster(session, { quantileLevels: [0.05, 0.5, 0.95, 1.2] }),
    ).toThrow(/lie in \(0, 1\)/);
  });

  it('accepts custom options and exact/sparse quantile grids', () => {
    const session = createMockSession();
    const forecaster = new Chronos2Forecaster(session, {
      maxContext: 64,
      outputPatchSize: 8,
      maxHorizon: 64,
      quantileLevels: [0.1, 0.5, 0.9],
    });
    expect(forecaster).toBeInstanceOf(Chronos2Forecaster);
  });
});

describe('Chronos2Forecaster forecast validation', () => {
  it('validates params shape and target series', async () => {
    const session = createMockSession();
    const forecaster = new Chronos2Forecaster(session);
    await expect(forecaster.forecast(null as unknown as Chronos2ForecastParams)).rejects.toThrow(
      /targets must contain/,
    );
    await expect(forecaster.forecast({ targets: [], horizon: 16 })).rejects.toThrow(
      /targets must contain/,
    );
    await expect(forecaster.forecast({ targets: [series([1, 2])], horizon: 0 })).rejects.toThrow(
      /horizon must be a positive integer/,
    );
    await expect(forecaster.forecast({ targets: [series([1, 2])], horizon: 1.5 })).rejects.toThrow(
      /horizon must be a positive integer/,
    );
    await expect(
      forecaster.forecast({ targets: [[1, 2]] as unknown as Float32Array[], horizon: 16 }),
    ).rejects.toThrow(/target 0 must be a non-empty Float32Array/);
    await expect(
      forecaster.forecast({ targets: [new Float32Array(0)], horizon: 16 }),
    ).rejects.toThrow(/target 0 must be a non-empty Float32Array/);
    await expect(
      forecaster.forecast({ targets: [series([NaN, NaN])], horizon: 16 }),
    ).rejects.toThrow(/no finite observations/);
    await expect(
      forecaster.forecast({ targets: [series([1, 2])], horizon: 17 }),
    ).resolves.toBeDefined();
  });

  it('enforces maxHorizon on the padded horizon', async () => {
    const session = createMockSession({
      outputs: (feeds) => ({
        quantile_preds: makeOutput(
          feeds['future_covariates']!.dims[0]!,
          CHRONOS2_NATIVE_QUANTILE_LEVELS.length,
          feeds['future_covariates']!.dims[1]!,
        ),
      }),
    });
    const forecaster = new Chronos2Forecaster(session, { maxHorizon: 32 });
    await expect(
      forecaster.forecast({ targets: [series([1, 2])], horizon: 33 }),
    ).rejects.toBeInstanceOf(HorizonExceededError);
    // 20 steps pad to 32, within the limit.
    const ok = await forecaster.forecast({ targets: [series([1, 2])], horizon: 20 });
    expect(ok.horizon).toBe(20);
    expect(session.calls[0]!['future_covariates']!.dims).toEqual([1, 32]);
  });

  it('validates covariates and group IDs', async () => {
    const session = createMockSession();
    const forecaster = new Chronos2Forecaster(session);
    await expect(
      forecaster.forecast({
        targets: [series([1, 2])],
        horizon: 16,
        covariates: [{ history: [1, 2] as unknown as Float32Array }],
      }),
    ).rejects.toThrow(/covariate 0 history/);
    await expect(
      forecaster.forecast({
        targets: [series([1, 2])],
        horizon: 16,
        covariates: [{ history: new Float32Array(0) }],
      }),
    ).rejects.toThrow(/covariate 0 history/);
    await expect(
      forecaster.forecast({
        targets: [series([1, 2])],
        horizon: 16,
        covariates: [{ history: series([1, 2]), future: series([1, 2, 3]) }],
      }),
    ).rejects.toThrow(/covariate 0 future must be a Float32Array of length horizon 16/);
    await expect(
      forecaster.forecast({
        targets: [series([1, 2])],
        horizon: 16,
        covariates: [{ history: series([1, 2]), future: [1] as unknown as Float32Array }],
      }),
    ).rejects.toThrow(/covariate 0 future/);
    await expect(
      forecaster.forecast({
        targets: [series([1, 2])],
        horizon: 16,
        groupIds: [0, 1],
      }),
    ).rejects.toThrow(/groupIds must have length 1/);
    await expect(
      forecaster.forecast({
        targets: [series([1, 2])],
        horizon: 16,
        groupIds: [0.5],
      }),
    ).rejects.toThrow(/groupIds\[0\] must be an integer/);
  });
});

describe('Chronos2Forecaster tensor construction', () => {
  it('left-pads short series with NaN and zero mask, truncates long context', async () => {
    const session = createMockSession();
    const forecaster = new Chronos2Forecaster(session, { maxContext: 4 });
    await forecaster.forecast({
      targets: [series([1, 2, NaN, 4, 5, 6])],
      horizon: 16,
      covariates: [{ history: series([9, 8]) }],
    });
    const feeds = session.calls[0]!;
    // Context width is rounded up to a multiple of the 16-step output patch size.
    expect(feeds['context']!.dims).toEqual([2, 16]);
    // Target truncates to maxContext (4) and keeps its right-most window [NaN, 4, 5, 6].
    const context = feeds['context']!.data as Float32Array;
    expect(context.slice(0, 12).every((v) => Number.isNaN(v))).toBe(true);
    expect(context.slice(12, 16)).toEqual(Float32Array.from([NaN, 4, 5, 6]));
    // Covariate is right-aligned and left-padded with NaN to width 16.
    expect(context.slice(16, 30).every((v) => Number.isNaN(v))).toBe(true);
    expect(context[30]).toBe(9);
    expect(context[31]).toBe(8);
    const mask = feeds['attention_mask']!.data as Float32Array;
    expect(Array.from(mask.slice(0, 12))).toEqual(new Array(12).fill(0));
    expect(Array.from(mask.slice(12, 16))).toEqual([0, 1, 1, 1]);
    expect(Array.from(mask.slice(16, 30))).toEqual(new Array(14).fill(0));
    expect(Array.from(mask.slice(30, 32))).toEqual([1, 1]);
    expect(feeds['attention_mask']!.dims).toEqual([2, 16]);
  });

  it('aligns context length up to the output patch size for every series length', async () => {
    const session = createMockSession();
    const forecaster = new Chronos2Forecaster(session, { outputPatchSize: 8, maxContext: 40 });
    await forecaster.forecast({
      targets: [series(new Array(9).fill(1))],
      horizon: 8,
    });
    expect(session.calls[0]!['context']!.dims).toEqual([1, 16]);
    // A series whose length is already a patch multiple is not padded further.
    await forecaster.forecast({
      targets: [series(new Array(40).fill(1))],
      horizon: 8,
    });
    expect(session.calls[1]!['context']!.dims).toEqual([1, 40]);
    // A series longer than maxContext is truncated to maxContext first.
    await forecaster.forecast({
      targets: [series(new Array(64).fill(2))],
      horizon: 8,
    });
    expect(session.calls[2]!['context']!.dims).toEqual([1, 40]);
    expect((session.calls[2]!['context']!.data as Float32Array).slice(-1)[0]).toBe(2);
  });

  it('marks interior NaNs as missing without shifting values', async () => {
    const session = createMockSession();
    const forecaster = new Chronos2Forecaster(session);
    await forecaster.forecast({
      targets: [series([1, NaN, 3])],
      horizon: 16,
    });
    const feeds = session.calls[0]!;
    const context = feeds['context']!.data as Float32Array;
    expect(context.slice(0, 13).every((v) => Number.isNaN(v))).toBe(true);
    expect(context[13]).toBe(1);
    expect(Number.isNaN(context[14]!)).toBe(true);
    expect(context[15]).toBe(3);
    const mask = feeds['attention_mask']!.data as Float32Array;
    expect(Array.from(mask.slice(0, 13))).toEqual(new Array(13).fill(0));
    expect(Array.from(mask.slice(13, 16))).toEqual([1, 0, 1]);
    expect(feeds['context']!.dims).toEqual([1, 16]);
  });

  it('populates future covariates with masks and NaN padding', async () => {
    const session = createMockSession();
    const forecaster = new Chronos2Forecaster(session);
    const future = new Float32Array(17);
    future.fill(NaN);
    future[0] = 4;
    future[16] = 7;
    await forecaster.forecast({
      targets: [series([1, 2])],
      horizon: 17,
      covariates: [{ history: series([1, 2, 3]), future }, { history: series([5, 6]) }],
    });
    const feeds = session.calls[0]!;
    const covData = feeds['future_covariates']!.data as Float32Array;
    const covMask = feeds['future_covariates_mask']!.data as Float32Array;
    expect(feeds['future_covariates']!.dims).toEqual([3, 32]);
    expect(feeds['future_covariates_mask']!.dims).toEqual([3, 32]);
    // Row 0 is the target: entirely missing.
    expect(covData.slice(0, 32).every((v) => Number.isNaN(v))).toBe(true);
    expect(covMask.slice(0, 32).every((v) => v === 0)).toBe(true);
    // Row 1 is the first covariate: steps 0 and 16 known, rest unknown.
    expect(covData[32]).toBe(4);
    expect(covMask[32]).toBe(1);
    expect(covData[32 + 16]).toBe(7);
    expect(covMask[32 + 16]).toBe(1);
    expect(Number.isNaN(covData[32 + 1]!)).toBe(true);
    expect(covMask[32 + 1]).toBe(0);
    expect(Number.isNaN(covData[32 + 17]!)).toBe(true);
    expect(covMask[32 + 17]).toBe(0);
    // Row 2 is the future-less covariate: entirely unknown.
    expect(covMask.slice(64, 96).every((v) => v === 0)).toBe(true);
    expect(covData.slice(64, 96).every((v) => Number.isNaN(v))).toBe(true);
  });

  it('encodes default joint, independent and explicit group IDs', async () => {
    const session = createMockSession();
    const forecaster = new Chronos2Forecaster(session);
    const targets = [series([1, 2]), series([3, 4])];
    const covariate = { history: series([5, 6]) };

    const joint = await forecaster.forecast({
      targets,
      horizon: 16,
      covariates: [covariate],
    });
    expect(joint.joint).toBe(true);
    expect(Array.from(session.calls[0]!['group_ids']!.data as BigInt64Array)).toEqual([0n, 0n, 0n]);
    expect(session.calls[0]!['group_ids']!.dims).toEqual([3]);

    const independent = await forecaster.forecast({
      targets,
      horizon: 16,
      covariates: [covariate],
      joint: false,
    });
    expect(independent.joint).toBe(false);
    expect(Array.from(session.calls[1]!['group_ids']!.data as BigInt64Array)).toEqual([0n, 1n, 2n]);

    const sharedExplicit = await forecaster.forecast({
      targets,
      horizon: 16,
      groupIds: [7, 7],
    });
    expect(sharedExplicit.joint).toBe(true);
    expect(Array.from(session.calls[2]!['group_ids']!.data as BigInt64Array)).toEqual([7n, 7n]);

    const mixedExplicit = await forecaster.forecast({
      targets,
      horizon: 16,
      groupIds: [3, 4],
    });
    expect(mixedExplicit.joint).toBe(false);
    expect(Array.from(session.calls[3]!['group_ids']!.data as BigInt64Array)).toEqual([3n, 4n]);
  });

  it('passes scalar num_output_patches when the graph exposes it', async () => {
    const withScalar = createMockSession({
      inputNames: [...REQUIRED_INPUTS, 'num_output_patches'],
    });
    const forecaster = new Chronos2Forecaster(withScalar);
    await forecaster.forecast({ targets: [series([1, 2])], horizon: 20 });
    const feed = withScalar.calls[0]!['num_output_patches']!;
    expect(feed.type).toBe('int64');
    expect(feed.dims).toEqual([]);
    expect(Array.from(feed.data as BigInt64Array)).toEqual([2n]);

    const withoutScalar = createMockSession();
    const plain = new Chronos2Forecaster(withoutScalar);
    await plain.forecast({ targets: [series([1, 2])], horizon: 20 });
    expect(withoutScalar.calls[0]!['num_output_patches']).toBeUndefined();
  });
});

describe('Chronos2Forecaster outputs', () => {
  it('interpolates standard quantiles and integrates the mean', async () => {
    // Native levels 0.1, 0.5, 0.9 with linear values across levels.
    const levels = [0.1, 0.5, 0.9];
    const session = createMockSession({
      outputs: (feeds) => ({
        quantile_preds: makeOutput(feeds['future_covariates']!.dims[0]!, 3, 16, (_b, q, h) => {
          const levelValues = [10, 20, 40];
          return levelValues[q]! + h;
        }),
      }),
    });
    const forecaster = new Chronos2Forecaster(session, { quantileLevels: levels });
    const output = await forecaster.forecast({ targets: [series([1, 2])], horizon: 2 });
    expect(output.horizon).toBe(2);
    expect(output.nativeQuantileLevels).toEqual(levels);
    expect(output.nativeQuantiles).toHaveLength(1);
    expect(output.nativeQuantiles[0]).toHaveLength(3);
    expect(Array.from(output.nativeQuantiles[0]![0]!)).toEqual([10, 11]);
    expect(Array.from(output.nativeQuantiles[0]![1]!)).toEqual([20, 21]);
    expect(Array.from(output.nativeQuantiles[0]![2]!)).toEqual([40, 41]);
    // quantileForecast = [mean, q10, q20, ..., q90]
    expect(output.quantileForecast).toHaveLength(1);
    expect(output.quantileForecast[0]).toHaveLength(10);
    // Mean = weighted trapezoid over [0.1, 0.9] (22.5 at step 0).
    expect(output.quantileForecast[0]![0]![0]!).toBeCloseTo(22.5, 5);
    expect(output.quantileForecast[0]![0]![1]!).toBeCloseTo(23.5, 5);
    // Standard levels interpolate linearly across native levels.
    const standard = output.quantileForecast[0]!.slice(1);
    const expectedByLevel: Record<string, number> = {
      '0.1': 10,
      '0.2': 12.5,
      '0.3': 15,
      '0.4': 17.5,
      '0.5': 20,
      '0.6': 25,
      '0.7': 30,
      '0.8': 35,
      '0.9': 40,
    };
    CHRONOS2_STANDARD_QUANTILE_LEVELS.forEach((level, index) => {
      expect(standard[index]![0]!).toBeCloseTo(expectedByLevel[String(level)]!, 5);
      expect(standard[index]![1]!).toBeCloseTo(expectedByLevel[String(level)]! + 1, 5);
    });
    expect(output.pointForecast[0]![0]!).toBeCloseTo(20, 5);
    expect(output.pointForecast[0]![1]!).toBeCloseTo(21, 5);
  });

  it('matches native levels exactly for the default 21-quantile grid', async () => {
    const session = createMockSession();
    const forecaster = new Chronos2Forecaster(session);
    const output = await forecaster.forecast({
      targets: [series([1, 2]), series([3, 4, 5])],
      horizon: 3,
    });
    expect(output.pointForecast).toHaveLength(2);
    for (let t = 0; t < 2; t++) {
      expect(output.pointForecast[t]!.length).toBe(3);
      expect(output.nativeQuantiles[t]).toHaveLength(21);
      expect(output.quantileForecast[t]).toHaveLength(10);
      // Native q50 is index 10 and standard q50 is quantileForecast[5].
      for (let h = 0; h < 3; h++) {
        expect(output.quantileForecast[t]![5]![h]).toBe(output.nativeQuantiles[t]![10]![h]);
        expect(output.pointForecast[t]![h]).toBe(output.quantileForecast[t]![5]![h]);
      }
      // Standard q10 corresponds to native index 2.
      for (let h = 0; h < 3; h++) {
        expect(output.quantileForecast[t]![1]![h]).toBe(output.nativeQuantiles[t]![2]![h]);
      }
    }
  });

  it('enforces monotone quantiles when the graph emits crossings', async () => {
    const session = createMockSession({
      outputs: (feeds) => ({
        quantile_preds: makeOutput(feeds['future_covariates']!.dims[0]!, 3, 16, (b, q, h) => {
          // q=1 is below q=0 to force a crossing.
          const base = q === 1 ? -5 : q * 10;
          return base + b * 100 + h;
        }),
      }),
    });
    const forecaster = new Chronos2Forecaster(session, {
      quantileLevels: [0.1, 0.5, 0.9],
    });
    const output = await forecaster.forecast({ targets: [series([1, 2])], horizon: 1 });
    expect(Array.from(output.nativeQuantiles[0]![0]!)).toEqual([0]);
    expect(Array.from(output.nativeQuantiles[0]![1]!)).toEqual([0]);
    expect(Array.from(output.nativeQuantiles[0]![2]!)).toEqual([20]);
  });

  it('truncates padded outputs to the requested horizon', async () => {
    const session = createMockSession({
      outputs: (feeds) => ({
        quantile_preds: makeOutput(
          feeds['future_covariates']!.dims[0]!,
          3,
          feeds['future_covariates']!.dims[1]!,
          (_b, q, h) => (h >= 17 ? NaN : q * 10 + h),
        ),
      }),
    });
    const forecaster = new Chronos2Forecaster(session, {
      quantileLevels: [0.1, 0.5, 0.9],
    });
    const output = await forecaster.forecast({ targets: [series([1, 2])], horizon: 17 });
    expect(output.pointForecast[0]).toHaveLength(17);
    expect(output.pointForecast[0]![16]).toBe(26);
    // Padded NaNs beyond index 16 are ignored.
    expect(output.nativeQuantiles[0]![0]).toHaveLength(17);
  });

  it('uses the first output name when quantile_preds is absent', async () => {
    const session = createMockSession({
      outputNames: ['logits'],
      outputs: (feeds) => ({
        logits: makeOutput(feeds['future_covariates']!.dims[0]!, 3, 16),
      }),
    });
    const forecaster = new Chronos2Forecaster(session, { quantileLevels: [0.1, 0.5, 0.9] });
    const output = await forecaster.forecast({ targets: [series([1, 2])], horizon: 1 });
    expect(output.pointForecast[0]![0]).toBeCloseTo(10, 5);
  });
});

describe('Chronos2Forecaster inference failures', () => {
  it('wraps run errors with InferenceError and preserves cause', async () => {
    const cause = new Error('boom');
    const sessionError = createMockSession({
      run: async () => {
        throw cause;
      },
    });
    const forecaster = new Chronos2Forecaster(sessionError);
    let caught: unknown;
    try {
      await forecaster.forecast({ targets: [series([1, 2])], horizon: 16 });
    } catch (error) {
      caught = error;
    }
    expect(caught).toBeInstanceOf(InferenceError);
    expect((caught as Error).message).toMatch(/inference failed: boom/);
    expect((caught as Error).cause).toBe(cause);

    const sessionString = createMockSession({
      run: async () => {
        throw 'oops';
      },
    });
    const forecasterString = new Chronos2Forecaster(sessionString);
    await expect(
      forecasterString.forecast({ targets: [series([1, 2])], horizon: 16 }),
    ).rejects.toThrow(/inference failed: oops/);
  });

  it('rejects missing, mistyped and malformed outputs', async () => {
    const target = { targets: [series([1, 2])], horizon: 16 };
    await expect(
      new Chronos2Forecaster(createMockSession({ outputs: () => ({}) })).forecast(target),
    ).rejects.toThrow(/did not return output "quantile_preds"/);

    await expect(
      new Chronos2Forecaster(
        createMockSession({
          outputs: () => ({
            quantile_preds: {
              type: 'int64',
              data: new BigInt64Array(21 * 16),
              dims: [1, 21, 16],
            },
          }),
        }),
      ).forecast(target),
    ).rejects.toThrow(/not a float32 tensor/);

    const twoDim = createMockSession({
      outputs: () => ({
        quantile_preds: {
          type: 'float32',
          data: new Float32Array(21),
          dims: [1, 21],
        },
      }),
    });
    await expect(new Chronos2Forecaster(twoDim).forecast(target)).rejects.toThrow(/output shape/);
    const wrongDims: Array<[number, number, number]> = [
      [2, 21, 16],
      [1, 20, 16],
      [1, 21, 32],
    ];
    for (const dims of wrongDims) {
      const output = makeOutput(1, dims[1], dims[2]);
      const session = createMockSession({
        outputs: () => ({ quantile_preds: { ...output, dims } }),
      });
      await expect(new Chronos2Forecaster(session).forecast(target)).rejects.toThrow(
        /output shape/,
      );
    }

    const shapeSession = createMockSession({
      outputs: () => ({
        quantile_preds: {
          type: 'float32',
          data: new Float32Array(10),
          dims: [1, 21, 16],
        },
      }),
    });
    await expect(new Chronos2Forecaster(shapeSession).forecast(target)).rejects.toThrow(
      /length is inconsistent/,
    );

    const nonFinite = createMockSession({
      outputs: () => {
        const output = makeOutput(1, 21, 16);
        (output.data as Float32Array)[5] = NaN;
        return { quantile_preds: output };
      },
    });
    await expect(new Chronos2Forecaster(nonFinite).forecast(target)).rejects.toThrow(
      /non-finite quantile/,
    );
  });
});

describe('Chronos2Forecaster dispose', () => {
  it('releases once, is idempotent and blocks later forecasts', async () => {
    const release = vi.fn(async () => {});
    const forecaster = new Chronos2Forecaster(createMockSession({ release }));
    await forecaster.forecast({ targets: [series([1, 2])], horizon: 16 });
    await forecaster.dispose();
    await forecaster.dispose();
    expect(release).toHaveBeenCalledTimes(1);
    await expect(forecaster.forecast({ targets: [series([1, 2])], horizon: 16 })).rejects.toThrow(
      /has been disposed/,
    );
  });

  it('disposes sessions without a release hook', async () => {
    const forecaster = new Chronos2Forecaster(createMockSession());
    await expect(forecaster.dispose()).resolves.toBeUndefined();
  });
});

describe('wrapOrtSession and loaders', () => {
  it('converts feeds and outputs for a raw ORT session', async () => {
    const run = vi.fn(async (feeds: Record<string, unknown>) => {
      expect(feeds['context']).toBeInstanceOf(ortMock.Tensor);
      expect(feeds['group_ids']).toBeInstanceOf(ortMock.Tensor);
      return {
        quantile_preds: {
          data: new Float32Array([1, 2, 3]),
          dims: [1, 3],
        },
        extra: {
          data: new BigInt64Array([4n]),
        },
        missingDims: {
          data: new Float32Array([5]),
          dims: undefined,
        },
      };
    });
    const release = vi.fn(async () => {});
    const raw = {
      inputNames: ['context', 'group_ids'],
      outputNames: ['quantile_preds', 'extra'],
      run,
      release,
    };
    const ort: OrtRuntimeLike = {
      Tensor: ortMock.Tensor as unknown as OrtRuntimeLike['Tensor'],
      InferenceSession: {
        create: async () => raw,
      },
    };
    const session = wrapOrtSession(ort, raw);
    expect(session.inputNames).toEqual(['context', 'group_ids']);
    expect(session.outputNames).toEqual(['quantile_preds', 'extra']);
    const outputs = await session.run({
      context: { type: 'float32', data: new Float32Array([1]), dims: [1, 1] },
      group_ids: { type: 'int64', data: new BigInt64Array([0n]), dims: [1] },
    });
    const captured = ortMock.state.tensors.slice(-2);
    expect(captured[0]!.type).toBe('float32');
    expect(captured[0]!.dims).toEqual([1, 1]);
    expect(captured[1]!.type).toBe('int64');
    expect(outputs['quantile_preds']).toEqual({
      type: 'float32',
      data: new Float32Array([1, 2, 3]),
      dims: [1, 3],
    });
    expect(outputs['extra']!.type).toBe('int64');
    expect(Array.from(outputs['extra']!.data as BigInt64Array)).toEqual([4n]);
    expect(outputs['missingDims']!.dims).toEqual([]);
    await session.release!();
    expect(release).toHaveBeenCalledTimes(1);
  });

  it('rejects unsupported output tensor data types', async () => {
    const raw = {
      inputNames: [],
      outputNames: [],
      run: async () => ({ out: { data: [1, 2], dims: [2] } }),
    };
    const ort = {
      Tensor: ortMock.Tensor as unknown as OrtRuntimeLike['Tensor'],
      InferenceSession: { create: async () => raw },
    } as OrtRuntimeLike;
    const session = wrapOrtSession(ort, raw);
    await expect(session.run({})).rejects.toBeInstanceOf(InferenceError);
    await expect(session.release!()).resolves.toBeUndefined();
  });

  it('validates model paths and loads through the injected runtime', async () => {
    await expect(loadChronos2Session('')).rejects.toBeInstanceOf(ConfigValidationError);
    const session = createMockSession();
    ortMock.state.createdPaths = [];
    const loaded = await loadChronos2Session('fake-model.onnx', {
      ort: {
        Tensor: ortMock.Tensor as unknown as OrtRuntimeLike['Tensor'],
        InferenceSession: {
          create: async (path: string) => {
            ortMock.state.createdPaths.push(path);
            return session as unknown as Awaited<
              ReturnType<OrtRuntimeLike['InferenceSession']['create']>
            >;
          },
        },
      },
    });
    expect(ortMock.state.createdPaths).toEqual(['fake-model.onnx']);
    expect(loaded.inputNames).toEqual(session.inputNames);
  });

  it('loads through the dynamic onnxruntime-node import', async () => {
    ortMock.state.createdPaths = [];
    const session = createMockSession();
    ortMock.state.sessions.push({
      inputNames: session.inputNames,
      outputNames: session.outputNames,
      run: async (feeds) => session.run(feeds as Record<string, OnnxTensorLike>),
      release: async () => {},
    });
    const loaded = await loadChronos2Session('dynamic-model.onnx');
    expect(ortMock.state.createdPaths).toEqual(['dynamic-model.onnx']);
    expect(loaded.outputNames).toEqual(['quantile_preds']);

    ortMock.state.sessions.push({
      inputNames: session.inputNames,
      outputNames: session.outputNames,
      run: async (feeds) => session.run(feeds as Record<string, OnnxTensorLike>),
      release: async () => {},
    });
    const forecaster = await createChronos2Forecaster('created-model.onnx', { maxContext: 128 });
    expect(forecaster).toBeInstanceOf(Chronos2Forecaster);
    const output = await forecaster.forecast({ targets: [series([1, 2])], horizon: 16 });
    expect(output.horizon).toBe(16);
    await expect(createChronos2Forecaster('', {})).rejects.toBeInstanceOf(ConfigValidationError);
  });
});
