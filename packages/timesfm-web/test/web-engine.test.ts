/**
 * Tests for TimesFMWebInferenceEngine and model-loader.
 *
 * Note: Full end-to-end tests require onnxruntime-web's WASM backend,
 * which needs a browser or Node.js with WASM support.
 * These tests focus on:
 * 1. API correctness (construction, lifecycle)
 * 2. Error handling (calling forward before load, etc.)
 * 3. Provider fallback logic (mocked)
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import type { ModelConfig } from '@agentix-e/timesfm-core';
import { TIMESFM_25_CONFIG } from '@agentix-e/timesfm-core';
import { TimesFMWebInferenceEngine, detectNodeWasmPath } from '../src/web-engine';
import { checkModelAvailability } from '../src/model-loader';

// ---------------------------------------------------------------------------
// Test config
// ---------------------------------------------------------------------------

const TEST_CONFIG: ModelConfig = TIMESFM_25_CONFIG;

// ---------------------------------------------------------------------------
// TimesFMWebInferenceEngine
// ---------------------------------------------------------------------------

describe('TimesFMWebInferenceEngine', () => {
  let engine: TimesFMWebInferenceEngine;

  beforeEach(() => {
    engine = new TimesFMWebInferenceEngine(TEST_CONFIG);
  });

  describe('construction', () => {
    it('creates an engine with default providers', () => {
      expect(engine).toBeDefined();
      expect(engine.isLoaded()).toBe(false);
    });

    it('accepts custom provider order', () => {
      const e = new TimesFMWebInferenceEngine(TEST_CONFIG, ['wasm', 'webgl']);
      expect(e).toBeDefined();
      expect(e.isLoaded()).toBe(false);
    });
  });

  describe('lifecycle', () => {
    it('isLoaded returns false before load()', () => {
      expect(engine.isLoaded()).toBe(false);
    });

    it('forward throws before load()', async () => {
      await expect(engine.forward([new Float32Array(64)], [new Uint8Array(1)])).rejects.toThrow(
        'not loaded',
      );
    });
  });

  describe('dispose', () => {
    it('dispose works on unloaded engine', async () => {
      await expect(engine.dispose()).resolves.toBeUndefined();
      expect(engine.isLoaded()).toBe(false);
    });
  });

  describe('load with ArrayBuffer', () => {
    it('accepts ArrayBuffer', async () => {
      // Create a minimal valid ONNX buffer (just a mock for the API test)
      // In reality, onnxruntime-web would fail on this invalid data,
      // but we're testing that the API accepts it.
      const buffer = new ArrayBuffer(1024);

      // The actual load will fail because it's not a valid ONNX model,
      // but we verify the API contract is correct.
      await expect(engine.load(buffer)).rejects.toThrow();
      // Engine should not be loaded after failed load
      expect(engine.isLoaded()).toBe(false);
    });
  });
});

// ---------------------------------------------------------------------------
// checkModelAvailability
// ---------------------------------------------------------------------------

describe('checkModelAvailability', () => {
  it('returns null for non-existent URL', async () => {
    // In Node.js test environment, fetch will fail for non-existent URLs
    const result = await checkModelAvailability('https://invalid.example.com/model.onnx');
    expect(result).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Internal wiring tests using a lightweight session stub
// ---------------------------------------------------------------------------

interface FakeSession {
  inputNames: string[];
  outputNames: string[];
  run: (
    feeds: Record<string, { dims?: readonly number[]; data?: Float32Array }>,
  ) => Promise<Record<string, unknown>>;
  release?: () => void;
}

function attachSession(
  engine: TimesFMWebInferenceEngine,
  ort: unknown,
  session: FakeSession,
): void {
  const internals = engine as unknown as {
    _session: unknown;
    _ortModule: unknown;
    _loaded: boolean;
  };
  internals._ortModule = ort;
  internals._session = session;
  internals._loaded = true;
}

describe('TimesFMWebInferenceEngine internal branches', () => {
  it('resolves Node WASM paths and falls back to null on failure', async () => {
    const detected = await detectNodeWasmPath();
    expect(detected).not.toBeNull();
    expect(detected!.endsWith('/')).toBe(true);

    await expect(
      detectNodeWasmPath(async () => {
        throw new Error('cannot resolve');
      }),
    ).resolves.toBeNull();
    await expect(detectNodeWasmPath(() => '/tmp/ort/dist/ort.node.min.js')).resolves.toBe(
      '/tmp/ort/dist/',
    );
    await expect(detectNodeWasmPath(() => '/')).resolves.toBe('/');
  });

  it('configures custom WASM paths with or without a trailing slash', async () => {
    const ort = await import('onnxruntime-web');
    const saved = ort.env.wasm.wasmPaths;
    const buffer = new ArrayBuffer(8);
    try {
      const e1 = new TimesFMWebInferenceEngine(TEST_CONFIG, ['wasm']);
      e1.setWasmPath('/custom/wasm');
      await expect(e1.load(buffer)).rejects.toThrow();
      expect(ort.env.wasm.wasmPaths).toBe('/custom/wasm/');

      const e2 = new TimesFMWebInferenceEngine(TEST_CONFIG, ['wasm']);
      e2.setWasmPath('/custom/wasm/');
      await expect(e2.load(buffer)).rejects.toThrow();
      expect(ort.env.wasm.wasmPaths).toBe('/custom/wasm/');
    } finally {
      ort.env.wasm.wasmPaths = saved;
    }
  });

  it('auto-detects the Node WASM path when none is configured', async () => {
    const ort = await import('onnxruntime-web');
    const saved = ort.env.wasm.wasmPaths;
    try {
      ort.env.wasm.wasmPaths = '';
      const e = new TimesFMWebInferenceEngine(TEST_CONFIG, ['wasm']);
      await expect(e.load(new ArrayBuffer(8))).rejects.toThrow('All execution providers failed');
      expect(typeof ort.env.wasm.wasmPaths).toBe('string');
      expect(ort.env.wasm.wasmPaths.length).toBeGreaterThan(0);
    } finally {
      ort.env.wasm.wasmPaths = saved;
    }
  });

  it('maps non-canonical output names positionally and handles missing tensors', async () => {
    const ort = await import('onnxruntime-web');
    const engine = new TimesFMWebInferenceEngine(TEST_CONFIG);
    let capturedFeeds: Record<string, unknown> | null = null;
    const session: FakeSession = {
      inputNames: ['input_emb'],
      outputNames: ['foo', 'bar', 'baz', 'qux'],
      run: async (feeds) => {
        capturedFeeds = feeds;
        return {
          foo: new ort.Tensor('float32', new Float32Array([1, 2]), [2]),
          bar: new ort.Tensor('float32', new Float32Array([3]), [1]),
          baz: { type: 'float32', data: null },
          qux: new ort.Tensor('float32', new Float32Array([4]), [1]),
        };
      },
    };
    attachSession(engine, ort, session);

    const result = await engine.forward([new Float32Array(32).fill(1)], [new Uint8Array(32)]);
    expect(capturedFeeds).not.toBeNull();
    expect(Array.from(result.inputEmbeddings[0]!)).toEqual([1, 2]);
    expect(Array.from(result.outputEmbeddings[0]!)).toEqual([3]);
    expect(result.outputTimeSeries[0]!.length).toBe(0);
    expect(Array.from(result.outputQuantileSpread[0]!)).toEqual([4]);

    // A single output name means later canonical indices fall back to the
    // preferred logical name, which is absent from the results.
    const sparseEngine = new TimesFMWebInferenceEngine(TEST_CONFIG);
    attachSession(sparseEngine, ort, {
      inputNames: [],
      outputNames: ['only_output'],
      run: async () => ({ only_output: undefined }),
    });
    const sparse = await sparseEngine.forward([new Float32Array(32)], [new Uint8Array(32)]);
    expect(sparse.inputEmbeddings[0]!.length).toBe(0);
    expect(sparse.outputEmbeddings[0]!.length).toBe(0);
  });

  it('uses the "inputs" feed name when the session reports no input names', async () => {
    const ort = await import('onnxruntime-web');
    const engine = new TimesFMWebInferenceEngine(TEST_CONFIG);
    let feedKey = '';
    attachSession(engine, ort, {
      inputNames: [],
      outputNames: ['input_emb', 'output_emb', 'output_ts', 'output_qs'],
      run: async (feeds) => {
        feedKey = Object.keys(feeds)[0]!;
        return {};
      },
    });
    await engine.forward([new Float32Array(32)], [new Uint8Array(32)]);
    expect(feedKey).toBe('inputs');
  });

  it('rejects non-float32 output tensors', async () => {
    const ort = await import('onnxruntime-web');
    const engine = new TimesFMWebInferenceEngine(TEST_CONFIG);
    attachSession(engine, ort, {
      inputNames: ['inputs'],
      outputNames: ['input_emb', 'output_emb', 'output_ts', 'output_qs'],
      run: async () => ({
        input_emb: new ort.Tensor('int64', new BigInt64Array([1n]), [1]),
        output_emb: new ort.Tensor('float32', new Float32Array([1]), [1]),
        output_ts: new ort.Tensor('float32', new Float32Array([1]), [1]),
        output_qs: new ort.Tensor('float32', new Float32Array([1]), [1]),
      }),
    });
    await expect(engine.forward([new Float32Array(32)], [new Uint8Array(32)])).rejects.toThrow(
      'Expected float32 tensor',
    );
  });

  it('validates dynamic patch counts and passes exact runtime shapes', async () => {
    const ort = await import('onnxruntime-web');
    const dynamicConfig: ModelConfig = {
      ...TIMESFM_25_CONFIG,
      dynamicSequence: true,
      exportedPatches: 2,
    };
    const engine = new TimesFMWebInferenceEngine(dynamicConfig);
    const shapes: number[][] = [];
    let lastFeed: Record<string, { data?: Float32Array }> = {};
    attachSession(engine, ort, {
      inputNames: ['inputs'],
      outputNames: ['input_emb', 'output_emb', 'output_ts', 'output_qs'],
      run: async (feeds) => {
        const t = feeds['inputs'] as { dims?: readonly number[]; data?: Float32Array };
        shapes.push(Array.from(t.dims ?? []));
        lastFeed = feeds as Record<string, { data?: Float32Array }>;
        return {};
      },
    });

    await expect(
      engine.forward([new Float32Array(32 * 3)], [new Uint8Array(32 * 3)]),
    ).rejects.toThrow('exceeding the dynamic ONNX model sequence capacity');
    await expect(engine.forward([new Float32Array(0)], [new Uint8Array(0)])).rejects.toThrow(
      'at least one patch',
    );

    await engine.forward(
      [new Float32Array(Array.from({ length: 64 }, (_, i) => i + 1))],
      [new Uint8Array(64).fill(1)],
    );
    expect(shapes).toEqual([[1, 2, 64]]);
    const data = lastFeed['inputs']!.data!;
    expect(data[0]).toBe(1);
    expect(data[33]).toBe(1); // mask interleaved after the 32 values
    expect(data[64]).toBe(33);
  });

  it('pads fixed-shape graphs with zero-filled patches', async () => {
    const ort = await import('onnxruntime-web');
    const fixedConfig: ModelConfig = {
      ...TIMESFM_25_CONFIG,
      dynamicSequence: false,
      exportedPatches: 2,
    };
    const engine = new TimesFMWebInferenceEngine(fixedConfig);
    let captured: { dims?: readonly number[]; data?: Float32Array } | null = null;
    attachSession(engine, ort, {
      inputNames: ['inputs'],
      outputNames: ['input_emb', 'output_emb', 'output_ts', 'output_qs'],
      run: async (feeds) => {
        captured = feeds['inputs'] as { dims?: readonly number[]; data?: Float32Array };
        return {};
      },
    });

    await engine.forward([new Float32Array(32).fill(2)], [new Uint8Array(32)]);
    expect(Array.from(captured!.dims!)).toEqual([1, 2, 64]);
    expect(captured!.data![0]).toBe(2);
    // Second patch is zero-filled padding
    expect(captured!.data![64]).toBe(0);
    expect(captured!.data![96]).toBe(0);
  });

  it('warms up with the appropriate patch count and skips when no session exists', async () => {
    const ort = await import('onnxruntime-web');
    const unloaded = new TimesFMWebInferenceEngine(TEST_CONFIG);
    const internalUnloaded = unloaded as unknown as { _warmup(): Promise<void> };
    await expect(internalUnloaded._warmup()).resolves.toBeUndefined();

    const shapes: number[][] = [];
    const engine = new TimesFMWebInferenceEngine({
      ...TIMESFM_25_CONFIG,
      dynamicSequence: true,
      exportedPatches: 3,
    });
    attachSession(engine, ort, {
      inputNames: ['custom_input'],
      outputNames: ['input_emb'],
      run: async (feeds) => {
        const t = feeds['custom_input'] as { dims?: readonly number[] };
        shapes.push(Array.from(t.dims ?? []));
        return {};
      },
    });
    await (engine as unknown as { _warmup(): Promise<void> })._warmup();
    expect(shapes).toEqual([[1, 1, 64]]);

    const fixedEngine = new TimesFMWebInferenceEngine({
      ...TIMESFM_25_CONFIG,
      dynamicSequence: false,
      exportedPatches: 4,
    });
    attachSession(fixedEngine, ort, {
      inputNames: ['input_emb'],
      outputNames: ['input_emb'],
      run: async (feeds) => {
        const t = feeds['input_emb'] as { dims?: readonly number[] };
        shapes.push(Array.from(t.dims ?? []));
        return {};
      },
    });
    await (fixedEngine as unknown as { _warmup(): Promise<void> })._warmup();

    const nameless = new TimesFMWebInferenceEngine(TEST_CONFIG);
    let called = false;
    attachSession(nameless, ort, {
      inputNames: [],
      outputNames: [],
      run: async () => {
        called = true;
        return {};
      },
    });
    await (nameless as unknown as { _warmup(): Promise<void> })._warmup();
    expect(called).toBe(false);
  });

  it('disposes sessions with throwing or missing release methods', async () => {
    const ort = await import('onnxruntime-web');
    const throwing = new TimesFMWebInferenceEngine(TEST_CONFIG);
    attachSession(throwing, ort, {
      inputNames: [],
      outputNames: [],
      run: async () => ({}),
      release: () => {
        throw new Error('release failed');
      },
    });
    await expect(throwing.dispose()).resolves.toBeUndefined();
    expect(throwing.isLoaded()).toBe(false);

    const plain = new TimesFMWebInferenceEngine(TEST_CONFIG);
    attachSession(plain, ort, {
      inputNames: [],
      outputNames: [],
      run: async () => ({}),
    });
    await expect(plain.dispose()).resolves.toBeUndefined();
    expect(plain.isLoaded()).toBe(false);
  });

  it('throws when forward runs without loaded module/session', async () => {
    const engine = new TimesFMWebInferenceEngine(TEST_CONFIG);
    const internals = engine as unknown as { _session: unknown; _ortModule: unknown };
    internals._session = { inputNames: [], outputNames: [], run: async () => ({}) };
    internals._ortModule = null;
    await expect(engine.forward([new Float32Array(32)], [new Uint8Array(32)])).rejects.toThrow(
      'not loaded',
    );
  });

  it('treats warmup failures as non-fatal and honors skipWarmup', async () => {
    const ort = await import('onnxruntime-web');
    const createSpy = vi.spyOn(ort.InferenceSession, 'create').mockResolvedValue({
      inputNames: ['inputs'],
      outputNames: ['input_emb', 'output_emb', 'output_ts', 'output_qs'],
      run: async () => {
        throw new Error('warmup boom');
      },
      release: () => {},
    } as never);
    try {
      const warnings: string[] = [];
      const logger = {
        info: () => {},
        warn: (m: string) => warnings.push(m),
        error: () => {},
      };
      const engine = new TimesFMWebInferenceEngine(TEST_CONFIG, ['wasm'], '1.22.0', logger);
      await engine.load(new ArrayBuffer(8));
      expect(engine.isLoaded()).toBe(true);
      expect(warnings.some((m) => m.includes('Warmup inference failed'))).toBe(true);

      let runCalls = 0;
      createSpy.mockResolvedValue({
        inputNames: ['inputs'],
        outputNames: ['input_emb', 'output_emb', 'output_ts', 'output_qs'],
        run: async () => {
          runCalls++;
          return {};
        },
        release: () => {},
      } as never);
      const skipEngine = new TimesFMWebInferenceEngine(TEST_CONFIG, ['wasm'], '1.22.0', logger);
      await skipEngine.load(new ArrayBuffer(8), { skipWarmup: true });
      expect(skipEngine.isLoaded()).toBe(true);
      expect(runCalls).toBe(0);
    } finally {
      createSpy.mockRestore();
    }
  });

  it('uses the console logger by default when no logger is injected', async () => {
    const ort = await import('onnxruntime-web');
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
    const createSpy = vi.spyOn(ort.InferenceSession, 'create').mockResolvedValue({
      inputNames: ['inputs'],
      outputNames: ['input_emb', 'output_emb', 'output_ts', 'output_qs'],
      run: async () => ({}),
      release: () => {},
    } as never);
    try {
      const engine = new TimesFMWebInferenceEngine(TEST_CONFIG, ['wasm']);
      await engine.load(new ArrayBuffer(8), { skipWarmup: true });
      expect(logSpy).toHaveBeenCalledWith(expect.stringContaining('Loaded model with wasm'));
    } finally {
      createSpy.mockRestore();
      logSpy.mockRestore();
    }
  });
});
