# Custom Inference Engine Guide

> How to implement a custom `IInferenceEngine` for TimesFM — bring your own backend.

## Overview

`timesfm-ts` separates model logic (in `@agentix-e/timesfm-core`) from the inference backend via the `IInferenceEngine` interface. This design makes it possible to run TimesFM on any platform — not just Node.js native ONNX or browser WASM.

Built-in engines:

- `@agentix-e/timesfm-node` — `onnxruntime-node` (CPU/CUDA/DirectML)
- `@agentix-e/timesfm-web` — `onnxruntime-web` (WASM/WebGPU/WebGL)

This guide covers implementing a **custom engine** for other runtimes (e.g., `onnxruntime-react-native`, TensorFlow.js, custom C++ backend, Edge Functions).

## When to Implement a Custom Engine

- **React Native** — use a mobile-optimized ONNX runtime
- **Cloudflare Workers / Deno Deploy** — use a WASI-compatible runtime
- **Custom hardware** — FPGA, TPU, or other inference accelerators
- **Testing** — create a lightweight engine for fast unit tests (see `test/helpers/deterministic-engine.ts` for an example)

## The `IInferenceEngine` Interface

```typescript
// From @agentix-e/timesfm-core
export interface IInferenceEngine {
  /** Load model weights and initialize the inference session. */
  load(modelPath: string, options?: { skipWarmup?: boolean }): Promise<void>;

  /**
   * Run a single forward pass through the model.
   *
   * @param inputs  Patched & normed input series [batchSize, numPatches * 32].
   *                Each Float32Array contains numPatches*32 float values.
   * @param masks   Patch-level masks [batchSize, numPatches * 32].
   *                0 = visible (valid data), 1 = masked (padding/ignore).
   * @returns Raw model outputs — see RawModelOutput below.
   */
  forward(inputs: Float32Array[], masks: Uint8Array[]): Promise<RawModelOutput>;

  /** Release all resources (memory, sessions, GPU contexts). */
  dispose(): Promise<void>;

  /** Whether the engine has been loaded and is ready for inference. */
  isLoaded(): boolean;
}
```

## The `RawModelOutput` Contract

Your `forward()` must return a `RawModelOutput` with **four outputs** matching the TimesFM ONNX model signature:

```typescript
export interface RawModelOutput {
  /** Input embeddings [batchSize, numPatches, modelDims=1280] — per batch element. */
  inputEmbeddings: Float32Array[];

  /** Output embeddings [batchSize, numPatches, modelDims=1280] — per batch element. */
  outputEmbeddings: Float32Array[];

  /** Point output [batchSize, numPatches, outputPatchLen*numQuantiles=1280] — per batch element.
   *  Layout: interleaved (time × quantile). For each time step (0..127):
   *    [mean, q10, q20, q30, q40, q50, q60, q70, q80, q90]
   */
  outputTimeSeries: Float32Array[];

  /** Quantile spread output [batchSize, numPatches, outputQuantileLen*numQuantiles=10240].
   *  Only used when `useContinuousQuantileHead` is true.
   *  Layout: same interleaved (time × quantile) pattern.
   */
  outputQuantileSpread: Float32Array[];
}
```

### ONNX Model Input/Output Names

The exported TimesFM 2.5 ONNX model expects:

- **Input**: `inputs` — shape `[1, P, 64]` where P is the runtime patch count (dynamic-sequence exports: exact count, 1..512; fixed-shape exports: `exportedPatches` = 16) and tokenizer_dim=64
- **Outputs**: `input_emb`, `output_emb`, `output_ts`, `output_qs`

> **Important**: Output names may vary between model versions. The built-in engines use `resolveOutputName()` to handle this. Your engine should do the same — see the name resolution logic in `node-engine.ts` or `web-engine.ts`.

## Tokenizer Input Format

Each patch is represented as **64 floats**: 32 values + 32 masks (interleaved within each patch).

```
Patch 0: [v0, v1, ..., v31, m0, m1, ..., m31]
Patch 1: [v32, v33, ..., v63, m32, m33, ..., m63]
...
```

- `mask[i] = 0` → position `i` contains valid data
- `mask[i] = 1` → position `i` is padding (should be ignored)

The `inputs` and `masks` arrays passed to `forward()` are **flat** (not interleaved). Your engine must interleave them per patch when building the ONNX tensor.

## Implementation Checklist

1. ✅ Implement `load()` — create the inference session, handle model paths/URLs, run optional warmup
2. ✅ Implement `forward()` — interleave values and masks, build input tensor, run inference, extract outputs
3. ✅ Implement `dispose()` — release resources, null out session references
4. ✅ Implement `isLoaded()` — return session readiness
5. ✅ Handle dynamic vs fixed shapes — when `config.dynamicSequence === true`, send the exact patch count and reject counts above `config.exportedPatches` or below 1; for fixed-shape exports pad shorter inputs to `config.exportedPatches` with zero values and mask=0 (trailing positions are causally masked; mask=1 would be counted as leading padding)
6. ✅ Handle output name resolution — use canonical name fallback

## Example: Minimal Engine

```typescript
import type { IInferenceEngine, RawModelOutput, ModelConfig } from '@agentix-e/timesfm-core';

export class MinimalEngine implements IInferenceEngine {
  private _loaded = false;
  private _config: ModelConfig;

  constructor(config: ModelConfig) {
    this._config = config;
  }

  async load(modelPath: string): Promise<void> {
    // Initialize your runtime here
    this._loaded = true;
  }

  async forward(inputs: Float32Array[], masks: Uint8Array[]): Promise<RawModelOutput> {
    if (!this._loaded) throw new Error('Engine not loaded');

    const batchSize = inputs.length;
    const inputPatchLen = this._config.inputPatchLen; // 32
    const tokenizerLen = this._config.tokenizerInputDims; // 64
    const exportedPatches = this._config.exportedPatches; // 16

    // Build input tensors per batch element
    const inputEmbs: Float32Array[] = [];
    const outputEmbs: Float32Array[] = [];
    const outputTSs: Float32Array[] = [];
    const outputQSs: Float32Array[] = [];

    for (let b = 0; b < batchSize; b++) {
      const input = inputs[b]!;
      const mask = masks[b]!;
      const numInputPatches = Math.floor(input.length / inputPatchLen);

      // Interleave values and masks per patch.
      // Dynamic exports use the exact patch count; fixed exports pad to exportedPatches.
      const dynamic = this._config.dynamicSequence === true;
      const runtimePatches = dynamic ? numInputPatches : exportedPatches;
      const flatTensor = new Float32Array(1 * runtimePatches * tokenizerLen);
      for (let p = 0; p < runtimePatches; p++) {
        const base = p * tokenizerLen;
        if (p < numInputPatches) {
          for (let i = 0; i < inputPatchLen; i++) {
            flatTensor[base + i] = input[p * inputPatchLen + i]!;
            flatTensor[base + inputPatchLen + i] = mask[p * inputPatchLen + i]!;
          }
        } else {
          // Trailing unused position (fixed-shape padding): values=0, mask=0
          for (let i = 0; i < inputPatchLen; i++) {
            flatTensor[base + i] = 0;
            flatTensor[base + inputPatchLen + i] = 0;
          }
        }
      }

      // Run inference with your backend...
      // const result = await yourRuntime.run('inputs', flatTensor, [1, runtimePatches, tokenizerLen]);

      // Extract outputs matching RawModelOutput shape
      // inputEmbs.push(result.input_emb);    // [exportedPatches * modelDims]
      // outputEmbs.push(result.output_emb);  // [exportedPatches * modelDims]
      // outputTSs.push(result.output_ts);    // [exportedPatches * outputPatchLen * numQuantiles]
      // outputQSs.push(result.output_qs);    // [exportedPatches * outputQuantileLen * numQuantiles]
    }

    return {
      inputEmbeddings: inputEmbs,
      outputEmbeddings: outputEmbs,
      outputTimeSeries: outputTSs,
      outputQuantileSpread: outputQSs,
    };
  }

  async dispose(): Promise<void> {
    this._loaded = false;
  }

  isLoaded(): boolean {
    return this._loaded;
  }
}
```

## Injecting Your Engine

```typescript
import { TimesFMModel, createForecastConfig } from '@agentix-e/timesfm-core';
import { MinimalEngine } from './minimal-engine';

const engine = new MinimalEngine(TIMESFM_25_CONFIG);
await engine.load('/path/to/timesfm-2.5.onnx');

// Dependency injection — no automatic import of timesfm-node
const model = await TimesFMModel.fromPretrained({
  modelPath: '/path/to/timesfm-2.5.onnx',
  engine,
});

model.compile(createForecastConfig({ maxContext: 512, maxHorizon: 128 }));
const result = await model.forecast(24, [inputData]);
```

## Warmup

The first inference call after loading JIT-compiles the ONNX graph. This can add several seconds of latency. The built-in engines run a dummy warmup inference during `load()` (unless `skipWarmup: true` is passed).

Implement warmup by running a single forward pass with dummy all-zero input of shape `[1, 1, tokenizerInputDims]` for dynamic-sequence exports or `[1, exportedPatches, tokenizerInputDims]` for fixed-shape exports.

## Testing Your Engine

Reference implementations are in:

- `packages/timesfm-core/test/helpers/deterministic-engine.ts` — minimal engine for unit tests
- `packages/timesfm-node/src/node-engine.ts` — full production engine
- `packages/timesfm-web/src/web-engine.ts` — browser engine

All engines must be compatible with the `decode()` function in `packages/timesfm-core/src/inference/decode-loop.ts`, which calls `forward()` during both the prefill and autoregressive decode phases.

## Thread Safety

The `forward()` function may be called concurrently via `Promise.all` (e.g., main path + flip invariance path). Your engine must be safe for concurrent calls — either by serializing internally or by supporting parallel sessions.

ONNX Runtime sessions are safe for concurrent `session.run()` calls — but custom runtimes may not be. Document any concurrency limitations in your engine's documentation.
