import { describe, it, expect, vi } from 'vitest';
import {
  InferenceError,
  type OnnxModelSource,
  type OnnxSessionLike,
  type OrtRuntimeLike,
} from '@agentix-e/timesfm-core/browser';
import { configureOrtWebWasm, type WebOrtSettings } from '../src/web-engine';
import { loadWebOnnxSession, type WebOnnxSessionOptions } from '../src/web-onnx';
import { createChronos2Forecaster, createChronos3Forecaster } from '../src/chronos';

interface SessionBehavior {
  inputNames?: readonly string[];
  outputNames?: readonly string[];
  run: (
    feeds: Record<string, { type: string; data: unknown; dims: number[] }>,
  ) => Promise<Record<string, { data: unknown; dims: readonly number[] }>>;
  release?: () => Promise<void>;
}

function makeOrt(createBehavior: (options?: Record<string, unknown>) => Promise<SessionBehavior>) {
  const created: Array<{ source: OnnxModelSource; options?: Record<string, unknown> }> = [];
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
  const ort = {
    Tensor,
    InferenceSession: {
      create: async (source: OnnxModelSource, options?: Record<string, unknown>) => {
        created.push({ source, options });
        return createBehavior(options);
      },
    },
    env: { wasm: { wasmPaths: '/wasm/' }, version: '1.22.0' },
  } as unknown as OrtRuntimeLike;
  return { ort, created };
}

const logger = () => ({ info: vi.fn(), warn: vi.fn(), error: vi.fn() });

describe('configureOrtWebWasm', () => {
  it('keeps or appends a trailing slash to custom WASM paths', async () => {
    const build = () =>
      ({ env: { wasm: {} as Record<string, unknown> } }) as unknown as WebOrtSettings;
    const a = build();
    await configureOrtWebWasm(a, { wasmPath: '/vendor/ort' }, async () => '/never/');
    expect(a.env.wasm.wasmPaths).toBe('/vendor/ort/');
    const b = build();
    await configureOrtWebWasm(b, { wasmPath: '/vendor/ort/' }, async () => '/never/');
    expect(b.env.wasm.wasmPaths).toBe('/vendor/ort/');
    expect(a.env.wasm.numThreads).toBe(1);
    expect(a.env.wasm.simd).toBe(true);
  });

  it('falls back to the jsdelivr CDN with configured, runtime or default versions', async () => {
    const detectNull = async () => null;
    const explicit = { env: { wasm: { wasmPaths: '' } } } as unknown as WebOrtSettings;
    await configureOrtWebWasm(explicit, { cdnVersion: '1.23.0' }, detectNull);
    expect(explicit.env.wasm.wasmPaths).toBe(
      'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/',
    );

    const runtimeVersion = {
      env: { version: '1.24.1', wasm: { wasmPaths: '' } },
    } as unknown as WebOrtSettings;
    await configureOrtWebWasm(runtimeVersion, {}, detectNull);
    expect(runtimeVersion.env.wasm.wasmPaths).toBe(
      'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.24.1/dist/',
    );

    const noVersion = { env: { wasm: { wasmPaths: '' } } } as unknown as WebOrtSettings;
    await configureOrtWebWasm(noVersion, {}, detectNull);
    expect(noVersion.env.wasm.wasmPaths).toBe(
      'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/',
    );
  });

  it('preserves an existing wasmPaths and prefers detected Node paths', async () => {
    const existing = {
      env: { wasm: { wasmPaths: '/already/there/' } },
    } as unknown as WebOrtSettings;
    await configureOrtWebWasm(existing, {}, async () => '/detected/');
    expect(existing.env.wasm.wasmPaths).toBe('/already/there/');

    const detected = { env: { wasm: { wasmPaths: '' } } } as unknown as WebOrtSettings;
    await configureOrtWebWasm(detected, {}, async () => '/detected/');
    expect(detected.env.wasm.wasmPaths).toBe('/detected/');
  });
});

describe('loadWebOnnxSession', () => {
  it('rejects empty model sources', async () => {
    await expect(loadWebOnnxSession('')).rejects.toThrow(InferenceError);
    await expect(loadWebOnnxSession('')).rejects.toThrow('non-empty string');
  });

  it('falls back across execution providers and logs diagnostics', async () => {
    const log = logger();
    const seenProviders: unknown[] = [];
    const { ort, created } = makeOrt(async (options) => {
      seenProviders.push(options?.executionProviders);
      if ((options?.executionProviders as string[])[0] === 'webgpu') {
        throw new Error('webgpu unavailable');
      }
      return {
        inputNames: ['context'],
        outputNames: ['out'],
        run: async () => ({ out: { data: new Float32Array([2]), dims: [1] } }),
      };
    });
    const options: WebOnnxSessionOptions = {
      ort,
      executionProviders: ['webgpu', 'wasm'],
      wasmPath: '/vendor/ort/',
      logger: log,
      sessionOptions: { intraOpNumThreads: 1 },
    };
    const session = await loadWebOnnxSession('/models/chronos.onnx', options);
    expect(seenProviders).toEqual([['webgpu'], ['wasm']]);
    expect(created).toHaveLength(2);
    expect(created[0]!.source).toBe('/models/chronos.onnx');
    expect(created[1]!.options).toMatchObject({
      executionProviders: ['wasm'],
      intraOpNumThreads: 1,
    });
    expect(session.inputNames).toEqual(['context']);
    expect(session.outputNames).toEqual(['out']);
    expect(log.warn).toHaveBeenCalledTimes(1);
    expect(log.info).toHaveBeenCalledWith('[Chronos Web] Loaded model with wasm provider', {
      provider: 'wasm',
    });
  });

  it('imports onnxruntime-web dynamically when no runtime is injected', async () => {
    const ort = await import('onnxruntime-web');
    const saved = ort.env.wasm.wasmPaths;
    try {
      await expect(
        loadWebOnnxSession(new ArrayBuffer(8), {
          executionProviders: ['wasm'],
          wasmPath: '/vendor/ort',
        }),
      ).rejects.toThrow(InferenceError);
      expect(ort.env.wasm.wasmPaths).toBe('/vendor/ort/');
    } finally {
      ort.env.wasm.wasmPaths = saved;
    }
  });

  it('uses the default provider order and default session options', async () => {
    const seen: Array<unknown> = [];
    const { ort } = makeOrt(async (options) => {
      seen.push(options?.executionProviders);
      throw new Error('nope');
    });
    await expect(loadWebOnnxSession('/models/chronos.onnx', { ort })).rejects.toThrow(
      InferenceError,
    );
    expect(seen).toEqual([['webgpu'], ['wasm']]);
  });

  it('throws InferenceError with the last provider error', async () => {
    const log = logger();
    const { ort } = makeOrt(async () => {
      throw 'plain failure';
    });
    const promise = loadWebOnnxSession('/models/chronos.onnx', {
      ort,
      executionProviders: ['wasm', 'webgl'],
      logger: log,
    });
    await expect(promise).rejects.toThrow(
      '[Chronos Web] All execution providers failed. Last error: plain failure',
    );
    await expect(promise).rejects.toThrow(InferenceError);
    expect(log.error).toHaveBeenCalledTimes(1);
  });

  it('serializes concurrent runs and keeps going after a rejection', async () => {
    const events: string[] = [];
    let rejectFirst!: (error: Error) => void;
    let call = 0;
    const { ort } = makeOrt(async () => ({
      run: async () => {
        call++;
        if (call === 1) {
          events.push('run1-start');
          await new Promise<void>((_resolve, reject) => {
            rejectFirst = reject;
          });
          events.push('run1-end');
          return { q: { data: new Float32Array([1]), dims: [1] } };
        }
        events.push(`run${call}-start`);
        return { q: { data: new Float32Array([call]), dims: [1] } };
      },
    }));
    const session: OnnxSessionLike = await loadWebOnnxSession('/models/chronos.onnx', {
      ort,
      executionProviders: ['wasm'],
    });
    const feeds = {
      context: { type: 'float32' as const, data: new Float32Array([1]), dims: [1, 1] },
    };
    const first = session.run(feeds);
    const second = session.run(feeds);
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(events).toEqual(['run1-start']);
    rejectFirst(new Error('first failed'));
    await expect(first).rejects.toThrow('first failed');
    await expect(second).resolves.toMatchObject({ q: { data: new Float32Array([2]) } });
    expect(events).toEqual(['run1-start', 'run2-start']);

    const third = session.run(feeds);
    await expect(third).resolves.toMatchObject({ q: { data: new Float32Array([3]) } });
  });

  it('forwards release and tolerates sessions without release', async () => {
    let released = 0;
    const { ort } = makeOrt(async () => ({
      run: async () => ({}),
      release: async () => {
        released++;
      },
    }));
    const withRelease = await loadWebOnnxSession('/models/a.onnx', {
      ort,
      executionProviders: ['wasm'],
    });
    await withRelease.release!();
    expect(released).toBe(1);

    const { ort: ort2 } = makeOrt(async () => ({ run: async () => ({}) }));
    const withoutRelease = await loadWebOnnxSession('/models/b.onnx', {
      ort: ort2,
      executionProviders: ['wasm'],
    });
    await expect(withoutRelease.release!()).resolves.toBeUndefined();
  });
});

function makeQuantileOrt(nativeLevels: number, base: number, step: number) {
  return makeOrt(async () => {
    const run = async (feeds: Record<string, { dims: number[]; data: unknown }>) => {
      const horizon = feeds.future_covariates!.dims[1]!;
      const batch = feeds.context!.dims[0]!;
      const data = new Float32Array(batch * nativeLevels * horizon);
      for (let b = 0; b < batch; b++) {
        for (let q = 0; q < nativeLevels; q++) {
          for (let h = 0; h < horizon; h++) {
            data[(b * nativeLevels + q) * horizon + h] = base + q * step;
          }
        }
      }
      return { quantile_preds: { data, dims: [batch, nativeLevels, horizon] } };
    };
    return {
      inputNames: [
        'context',
        'group_ids',
        'attention_mask',
        'future_covariates',
        'future_covariates_mask',
      ],
      outputNames: ['quantile_preds'],
      run,
    };
  });
}

describe('browser Chronos forecasters', () => {
  it('runs Chronos-3 inference through the injected web runtime', async () => {
    const { ort, created } = makeQuantileOrt(103, 1, 0.01);
    const forecaster = await createChronos3Forecaster(
      new Uint8Array([1, 2, 3]),
      {
        symmetricAveraging: false,
        contextUpsampling: false,
        clipNonnegative: false,
        snapIntegers: false,
      },
      { ort, executionProviders: ['wasm'], wasmPath: '/vendor/ort/' },
    );
    expect(created[0]!.source).toBeInstanceOf(Uint8Array);
    const result = await forecaster.forecast({
      targets: [Float32Array.from([1, 2, 3])],
      horizon: 2,
    });
    expect(result.nativeQuantiles[0]).toHaveLength(103);
    // Median native level (index 51) = base + 51 * step = 1.51
    expect(result.nativeQuantiles[0]![51]![0]).toBeCloseTo(1.51, 6);
    expect(result.pointForecast[0]![0]).toBeCloseTo(1.51, 6);
    await forecaster.dispose();
  });

  it('runs Chronos-2 joint inference through the injected web runtime', async () => {
    const { ort } = makeQuantileOrt(21, 2, 0.01);
    const forecaster = await createChronos2Forecaster(
      'https://example.test/chronos2.onnx',
      { outputPatchSize: 16, maxHorizon: 32 },
      { ort, executionProviders: ['wasm'] },
    );
    const result = await forecaster.forecast({
      targets: [Float32Array.from(Array.from({ length: 16 }, (_, i) => i + 1))],
      horizon: 3,
    });
    expect(result.nativeQuantiles[0]).toHaveLength(21);
    // q50 native index 10 = base + 10 * step = 2.1
    expect(result.nativeQuantiles[0]![10]![0]).toBeCloseTo(2.1, 6);
    expect(result.pointForecast[0]![0]).toBeCloseTo(2.1, 6);
    await forecaster.dispose();
  });
});
