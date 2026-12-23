/**
 * Tests for the ONNX inference engine.
 *
 * Uses the real TimesFM 2.5 200M ONNX model via ONNX Runtime.
 * Tests include realistic input data patterns for meaningful signal validation.
 */

import { describe, it, expect, beforeAll, afterAll, vi } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { TimesFMNodeEngine } from '../src/node-engine';
import { ModelNotFoundError, TIMESFM_25_CONFIG } from '@agentix-e/timesfm-core';
import { getTestModelPath } from '../../timesfm-core/test/helpers';

const MODEL_PATH = getTestModelPath();
const mc = TIMESFM_25_CONFIG;

/**
 * Detect whether the model next to the ONNX file exports a dynamic sequence
 * axis.  Fixed-shape models (input_shape [1, P, 64]) and dynamic-sequence
 * models (input_shape [1, capacity, 64]) share the same test file, so the
 * dynamic-only suite is gated on the sibling descriptor rather than assumed.
 */
function modelSupportsDynamicSequence(): boolean {
  if (!MODEL_PATH) return false;
  const descriptorPath = join(dirname(MODEL_PATH), 'model-descriptor.json');
  if (!existsSync(descriptorPath)) return false;
  try {
    const desc = JSON.parse(readFileSync(descriptorPath, 'utf-8')) as {
      onnx?: { dynamic_sequence?: unknown };
    };
    return desc.onnx?.dynamic_sequence === true;
  } catch {
    return false;
  }
}

const MODEL_SUPPORTS_DYNAMIC = modelSupportsDynamicSequence();

// The real exported ONNX model has shape [1, MODEL_PATCHES, tokenizerInputDims]
// for fixed exports, or [1, capacity, tokenizerInputDims] for dynamic exports.
const MODEL_BATCH = 1;
const MODEL_PATCHES = mc.exportedPatches;

import { mulberry32 } from '../../timesfm-core/test/test-fixtures';

// ---------------------------------------------------------------------------
// Helpers: generate realistic input patterns
// ---------------------------------------------------------------------------

/** Generate a single patched input with sinusoidal signal + light noise. */
function generateSineInput(numPatches: number): { input: Float32Array; mask: Uint8Array } {
  const rng = mulberry32(42);
  const patchLen = mc.inputPatchLen;
  const totalLen = numPatches * patchLen;
  const input = new Float32Array(totalLen);
  const mask = new Uint8Array(totalLen); // all valid

  let offset = 0;
  for (let p = 0; p < numPatches; p++) {
    for (let i = 0; i < patchLen; i++) {
      input[offset + i] = Math.sin((offset + i) * 0.15) * 20 + 50 + (rng() - 0.5) * 2;
    }
    offset += patchLen;
  }
  return { input, mask };
}

/** Generate input with linear trend + noise (business-metric-like). */
function generateTrendInput(numPatches: number): { input: Float32Array; mask: Uint8Array } {
  const rng = mulberry32(99);
  const patchLen = mc.inputPatchLen;
  const totalLen = numPatches * patchLen;
  const input = new Float32Array(totalLen);
  const mask = new Uint8Array(totalLen);

  for (let i = 0; i < totalLen; i++) {
    input[i] = 100 + i * 0.5 + Math.sin(i * 0.3) * 10 + (rng() - 0.5) * 4;
  }
  return { input, mask };
}

/** Generate all-zeros input (edge case). */
function generateZeroInput(numPatches: number): { input: Float32Array; mask: Uint8Array } {
  const patchLen = mc.inputPatchLen;
  const totalLen = numPatches * patchLen;
  return {
    input: new Float32Array(totalLen),
    mask: new Uint8Array(totalLen),
  };
}

describe('TimesFMNodeEngine — load validation', () => {
  it('throws ModelNotFoundError for empty or missing model paths', async () => {
    const eng = new TimesFMNodeEngine();
    await expect(eng.load('')).rejects.toThrow(ModelNotFoundError);
    await expect(eng.load('/definitely/missing/timesfm-2.5.onnx')).rejects.toThrow(
      ModelNotFoundError,
    );
    expect(eng.isLoaded()).toBe(false);
  });
});

if (!MODEL_PATH) {
  console.warn('[engine.test] ONNX model not found — all engine tests will be skipped.');
}

// Use conditional describe to skip when model is absent (maintains CI/local parity)
const engineDescribe = MODEL_PATH ? describe : describe.skip;

engineDescribe('TimesFMNodeEngine', () => {
  let engine: TimesFMNodeEngine;

  beforeAll(async () => {
    engine = new TimesFMNodeEngine();
    await engine.load(MODEL_PATH);
  }, 60000);

  afterAll(async () => {
    await engine.dispose();
  });

  it('loads and reports loaded state', () => {
    expect(engine.isLoaded()).toBe(true);
  });

  it('produces correct output shapes with zero input', async () => {
    const { input, mask } = generateZeroInput(MODEL_PATCHES);
    const output = await engine.forward([input], [mask]);

    // Input embeddings: [batch, numPatches * modelDims]
    expect(output.inputEmbeddings.length).toBe(MODEL_BATCH);
    expect(output.inputEmbeddings[0].length).toBe(MODEL_PATCHES * mc.modelDims);

    // Output time series: [batch, numPatches * outputPatchLen * numQuantiles]
    expect(output.outputTimeSeries.length).toBe(MODEL_BATCH);
    expect(output.outputTimeSeries[0].length).toBe(
      MODEL_PATCHES * mc.outputPatchLen * mc.numQuantiles,
    );

    // Quantile spread: [batch, numPatches * outputQuantileLen * numQuantiles]
    expect(output.outputQuantileSpread.length).toBe(MODEL_BATCH);
    expect(output.outputQuantileSpread[0].length).toBe(
      MODEL_PATCHES * mc.outputQuantileLen * mc.numQuantiles,
    );
  });

  it('produces correct output shapes with sine input', async () => {
    const { input, mask } = generateSineInput(MODEL_PATCHES);
    const output = await engine.forward([input], [mask]);

    expect(output.outputTimeSeries.length).toBe(MODEL_BATCH);
    expect(output.outputTimeSeries[0].length).toBe(
      MODEL_PATCHES * mc.outputPatchLen * mc.numQuantiles,
    );

    // Output should contain meaningful values (not all zeros)
    const ts = output.outputTimeSeries[0];
    let nonZeroCount = 0;
    for (let i = 0; i < ts.length; i++) {
      if (Math.abs(ts[i]) > 1e-6) nonZeroCount++;
    }
    expect(nonZeroCount).toBeGreaterThan(0);
  });

  it('produces deterministic output (same input → same output)', async () => {
    const { input, mask } = generateSineInput(MODEL_PATCHES);

    const out1 = await engine.forward([input], [mask]);
    const out2 = await engine.forward([input], [mask]);

    // Compare outputs — must be bitwise identical
    for (let i = 0; i < out1.outputTimeSeries[0].length; i++) {
      expect(out1.outputTimeSeries[0][i]).toBe(out2.outputTimeSeries[0][i]);
    }
  });

  it('different inputs produce different outputs', async () => {
    const { input: input1, mask: mask1 } = generateSineInput(MODEL_PATCHES);
    const { input: input2, mask: mask2 } = generateTrendInput(MODEL_PATCHES);

    const out1 = await engine.forward([input1], [mask1]);
    const out2 = await engine.forward([input2], [mask2]);

    // At least some values should differ between outputs
    let diffCount = 0;
    for (let i = 0; i < out1.outputTimeSeries[0].length; i++) {
      if (out1.outputTimeSeries[0][i] !== out2.outputTimeSeries[0][i]) {
        diffCount++;
      }
    }
    expect(diffCount).toBeGreaterThan(0);
  });

  it('produces output with reasonable value range for sine input', async () => {
    const { input, mask } = generateSineInput(MODEL_PATCHES);
    const output = await engine.forward([input], [mask]);
    const ts = output.outputTimeSeries[0];

    // Values should be finite and within a reasonable range
    // (TimesFM 2.5 produces internally normalized outputs)
    for (const v of ts) {
      expect(Number.isFinite(v)).toBe(true);
      expect(Math.abs(v)).toBeLessThan(1e6); // not insanely large
    }
  });

  it('disposes correctly', async () => {
    const eng = new TimesFMNodeEngine();
    await eng.load(MODEL_PATH);
    await eng.dispose();
    expect(eng.isLoaded()).toBe(false);
  });

  it('dispose handles release failure gracefully', async () => {
    const eng = new TimesFMNodeEngine();
    await eng.load(MODEL_PATH);
    // Monkey-patch private session to make release throw
    const session = (eng as any)._session;
    if (session) {
      session.release = () => Promise.reject(new Error('mock release failure'));
    }
    // Should not throw even when release fails
    await eng.dispose();
    expect(eng.isLoaded()).toBe(false);
  });

  it('throws if forward called before load', async () => {
    const eng = new TimesFMNodeEngine();
    await expect(eng.forward([new Float32Array(32)], [new Uint8Array(32)])).rejects.toThrow(
      'not loaded',
    );
  });

  // ── Decode-loop integration with real model ─────────────────────────
  // These tests verify the actual pretrained TimesFM model's autoregressive
  // decode behavior end-to-end — no mocked engine, no synthetic outputs.
  // They complement the algorithmic unit tests in decode-loop.test.ts
  // (which use DeterministicInferenceEngine for precise call-count spying).

  it('decode-loop: multi-step AR produces finite output', async () => {
    // Use the real decode() function with the pretrained model.
    // A horizon of 384 with outputPatchLen=128 means 2 AR decode steps
    // (numDecodeSteps = floor((384-1)/128) = 2).
    const { decode } = await import('@agentix-e/timesfm-core');
    const { preprocess } = await import('@agentix-e/timesfm-core');
    const { createForecastConfig } = await import('@agentix-e/timesfm-core');

    const fc = createForecastConfig({ maxContext: 128, maxHorizon: 384 });
    const data = new Float32Array(Array.from({ length: 80 }, (_, i) => i + 1));

    const preprocessed = preprocess([data], fc, mc);
    const result = await decode(
      engine,
      preprocessed.patchedInputs,
      preprocessed.patchedMasks,
      preprocessed.contextMu,
      preprocessed.contextSigma,
      preprocessed.lastStats,
      fc.maxHorizon,
      fc,
      mc,
    );

    // AR outputs should exist (2 decode steps → arOutputs populated)
    expect(result.arOutputs).not.toBeNull();
    expect(result.arOutputs!.length).toBe(1); // 1 batch element
    const arFlat = result.arOutputs![0];
    // Each AR step produces outputPatchLen * numQuantiles = 128 * 10 = 1280 floats
    expect(arFlat.length).toBe(mc.outputPatchLen * mc.numQuantiles * 2);

    // All values must be finite
    for (let i = 0; i < arFlat.length; i++) {
      expect(Number.isFinite(arFlat[i])).toBe(true);
    }
  });

  it('decode-loop: zero-step AR (horizon ≤ outputPatchLen) returns null arOutputs', async () => {
    const { decode } = await import('@agentix-e/timesfm-core');
    const { preprocess } = await import('@agentix-e/timesfm-core');
    const { createForecastConfig } = await import('@agentix-e/timesfm-core');

    // horizon=128 == outputPatchLen → 0 AR decode steps
    const fc = createForecastConfig({ maxContext: 128, maxHorizon: 128 });
    const data = new Float32Array(Array.from({ length: 80 }, (_, i) => i + 1));

    const preprocessed = preprocess([data], fc, mc);
    const result = await decode(
      engine,
      preprocessed.patchedInputs,
      preprocessed.patchedMasks,
      preprocessed.contextMu,
      preprocessed.contextSigma,
      preprocessed.lastStats,
      fc.maxHorizon,
      fc,
      mc,
    );

    // 0 decode steps → arOutputs is null
    expect(result.arOutputs).toBeNull();
    // pfOutputs should still be valid
    expect(result.pfOutputs.length).toBe(1);
    expect(result.pfOutputs[0].length).toBeGreaterThan(0);
  });

  it('reports default execution provider as CPU', () => {
    const eng = new TimesFMNodeEngine();
    expect(eng.executionProvider).toBe('CPUExecutionProvider');
  });

  it('accepts custom execution provider', () => {
    const eng = new TimesFMNodeEngine(TIMESFM_25_CONFIG, { executionProvider: 'cuda' });
    expect(eng.executionProvider).toBe('CUDAExecutionProvider');
  });
});

// ---------------------------------------------------------------------------
// Engine edge-case and error coverage
// ---------------------------------------------------------------------------

describe('TimesFMNodeEngine — edge cases', () => {
  it('falls back to the CPU provider for unknown provider names', () => {
    const eng = new TimesFMNodeEngine(mc, { executionProvider: 'unknown-provider' });
    expect(eng.executionProvider).toBe('CPUExecutionProvider');
  });

  it('createDefaultEngine returns a usable node engine', async () => {
    const { createDefaultEngine } = await import('../src/node-engine');
    const eng = createDefaultEngine(mc, { executionProvider: 'cpu', intraOpNumThreads: 1 });
    expect(eng).toBeInstanceOf(TimesFMNodeEngine);
    expect(eng.isLoaded()).toBe(false);
    await eng.dispose();
  });

  it('skips warmup when requested', async () => {
    if (!MODEL_PATH) return;
    const eng = new TimesFMNodeEngine(mc);
    await eng.load(MODEL_PATH, { skipWarmup: true });
    expect(eng.isLoaded()).toBe(true);
    await eng.dispose();
  });

  it('pads short inputs for fixed-shape engines', async () => {
    if (!MODEL_PATH) return;
    const eng = new TimesFMNodeEngine(mc);
    await eng.load(MODEL_PATH, { skipWarmup: true });
    try {
      const output = await eng.forward([new Float32Array(32)], [new Uint8Array(32)]);
      expect(output.outputTimeSeries[0]!.length).toBe(
        mc.exportedPatches * mc.outputPatchLen * mc.numQuantiles,
      );
    } finally {
      await eng.dispose();
    }
  });

  it('warmup short-circuits without a session or input names', async () => {
    const eng = new TimesFMNodeEngine(mc);
    await expect((eng as any)._warmup()).resolves.toBeUndefined();

    const fakeOrt = { Tensor: class {} };
    (eng as any)._ortModule = fakeOrt;
    (eng as any)._session = { inputNames: [], run: async () => ({}) };
    await expect((eng as any)._warmup()).resolves.toBeUndefined();
  });

  it('warns but does not throw when warmup inference fails', async () => {
    const eng = new TimesFMNodeEngine(mc);
    const spy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    (eng as any)._ortModule = {
      Tensor: class {
        constructor(..._args: unknown[]) {}
      },
    };
    (eng as any)._session = {
      inputNames: ['inputs'],
      run: async () => {
        throw new Error('warmup boom');
      },
    };
    try {
      await (eng as any)._warmup();
      expect(spy).toHaveBeenCalledWith(expect.stringContaining('Warmup inference failed'));
    } finally {
      spy.mockRestore();
    }
  });

  it('wraps inference errors raised by the session', async () => {
    const eng = new TimesFMNodeEngine(mc);
    (eng as any)._ortModule = { Tensor: class {} };
    (eng as any)._session = {
      inputNames: ['inputs'],
      outputNames: ['input_emb', 'output_emb', 'output_ts', 'output_qs'],
      run: async () => {
        throw new Error('session failure');
      },
    };
    await expect(eng.forward([new Float32Array(32)], [new Uint8Array(32)])).rejects.toThrow(
      'ONNX Runtime inference failed: session failure',
    );
  });

  it('wraps non-Error rejections without attaching a cause', async () => {
    const eng = new TimesFMNodeEngine(mc);
    (eng as any)._ortModule = { Tensor: class {} };
    (eng as any)._session = {
      inputNames: ['inputs'],
      outputNames: ['input_emb', 'output_emb', 'output_ts', 'output_qs'],
      run: async () => {
        throw 'plain string failure';
      },
    };
    let caught: unknown;
    try {
      await eng.forward([new Float32Array(32)], [new Uint8Array(32)]);
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(Error);
    expect((caught as Error).message).toContain('ONNX Runtime inference failed');
    expect((caught as { cause?: unknown }).cause).toBeUndefined();
  });

  it('throws when the session reports no input names', async () => {
    const eng = new TimesFMNodeEngine(mc);
    (eng as any)._ortModule = { Tensor: class {} };
    (eng as any)._session = {
      inputNames: [],
      outputNames: [],
      run: async () => ({}),
    };
    await expect(eng.forward([new Float32Array(32)], [new Uint8Array(32)])).rejects.toThrow(
      'Model session has no input names defined',
    );
  });

  it('resolves canonical outputs from alternate output names', async () => {
    const smallConfig = { ...mc, exportedPatches: 2 };
    const eng = new TimesFMNodeEngine(smallConfig);
    const data = new Float32Array(4);
    (eng as any)._ortModule = {
      Tensor: class {
        constructor(..._args: unknown[]) {}
      },
    };
    (eng as any)._session = {
      inputNames: ['inputs'],
      outputNames: ['input_emb', 'output_emb', 'output_ts', 'output_qs'],
      run: async () => ({
        input_emb: { type: 'float32', data },
        output_emb: { type: 'float32', data },
        output_ts: { type: 'float32', data },
        output_qs: { type: 'float32', data },
      }),
    };
    const out = await eng.forward([new Float32Array(32)], [new Uint8Array(32)]);
    expect(out.inputEmbeddings[0]!.length).toBe(4);
    expect(out.outputQuantileSpread[0]!.length).toBe(4);

    // Alternate names: preferred names missing → fall back to positional order.
    (eng as any)._session = {
      inputNames: ['inputs'],
      outputNames: ['emb_in', 'emb_out', 'ts', 'qs'],
      run: async () => ({
        emb_in: { type: 'float32', data },
        emb_out: { type: 'float32', data },
        ts: { type: 'float32', data },
        qs: { type: 'float32', data },
      }),
    };
    const alt = await eng.forward([new Float32Array(32)], [new Uint8Array(32)]);
    expect(alt.outputTimeSeries[0]!.length).toBe(4);
  });

  it('rejects non-float32 model outputs', async () => {
    const eng = new TimesFMNodeEngine({ ...mc, exportedPatches: 1 });
    const data = new Float64Array(4);
    (eng as any)._ortModule = {
      Tensor: class {
        constructor(..._args: unknown[]) {}
      },
    };
    (eng as any)._session = {
      inputNames: ['inputs'],
      outputNames: ['input_emb', 'output_emb', 'output_ts', 'output_qs'],
      run: async () => ({
        input_emb: { type: 'float64', data },
        output_emb: { type: 'float64', data },
        output_ts: { type: 'float64', data },
        output_qs: { type: 'float64', data },
      }),
    };
    await expect(eng.forward([new Float32Array(32)], [new Uint8Array(32)])).rejects.toThrow(
      'Expected float32 tensor',
    );
  });

  it('throws for unknown output names that cannot be mapped positionally', async () => {
    const eng = new TimesFMNodeEngine({ ...mc, exportedPatches: 1 });
    (eng as any)._ortModule = {
      Tensor: class {
        constructor(..._args: unknown[]) {}
      },
    };
    (eng as any)._session = {
      inputNames: ['inputs'],
      outputNames: ['only_one'],
      run: async () => ({ only_one: { type: 'float32', data: new Float32Array(4) } }),
    };
    await expect(eng.forward([new Float32Array(32)], [new Uint8Array(32)])).rejects.toThrow(
      'ONNX Runtime inference failed',
    );
  });

  it('disposes release-capable sessions cleanly', async () => {
    const eng = new TimesFMNodeEngine(mc);
    let released = false;
    (eng as any)._session = {
      release: async () => {
        released = true;
      },
    };
    (eng as any)._ortModule = {};
    await eng.dispose();
    expect(released).toBe(true);
    expect(eng.isLoaded()).toBe(false);
  });
});

const dynamicEngineDescribe = MODEL_PATH && MODEL_SUPPORTS_DYNAMIC ? describe : describe.skip;

dynamicEngineDescribe('TimesFMNodeEngine — dynamic sequence models', () => {
  const dynamicConfig = { ...mc, exportedPatches: 512, dynamicSequence: true };
  let eng: TimesFMNodeEngine;

  beforeAll(async () => {
    eng = new TimesFMNodeEngine(dynamicConfig);
    await eng.load(MODEL_PATH, { skipWarmup: true });
  }, 60000);

  afterAll(async () => {
    await eng.dispose();
  });

  it('runs with the exact input patch count', async () => {
    const output = await eng.forward(
      [new Float32Array(2 * mc.inputPatchLen)],
      [new Uint8Array(2 * mc.inputPatchLen)],
    );
    expect(output.outputTimeSeries[0]!.length).toBe(2 * mc.outputPatchLen * mc.numQuantiles);
    expect(output.outputQuantileSpread[0]!.length).toBe(2 * mc.outputQuantileLen * mc.numQuantiles);
  });

  it('rejects inputs exceeding the dynamic sequence capacity', async () => {
    const patches = dynamicConfig.exportedPatches + 1;
    await expect(
      eng.forward(
        [new Float32Array(patches * mc.inputPatchLen)],
        [new Uint8Array(patches * mc.inputPatchLen)],
      ),
    ).rejects.toThrow('exceeding the dynamic ONNX model sequence capacity');
  });

  it('rejects inputs with zero patches', async () => {
    await expect(eng.forward([new Float32Array(0)], [new Uint8Array(0)])).rejects.toThrow(
      'at least one patch',
    );
  });
});
