/**
 * Autoregressive decode loop for TimesFM.
 *
 * This is the core inference algorithm:
 *
 *   Phase 1 — Prefill:
 *     Feed all context patches through the transformer.  The model produces
 *     output patches (each covering outputPatchLen future steps) and populates
 *     the KV cache.
 *
 *   Phase 2 — Autoregressive Decode:
 *     Take the last output patch's median value, split it into sub-patches,
 *     feed each back through the model to generate the next chunk of the
 *     forecast horizon.
 *
 * Mirrors the `decode()` method in timesfm_2p5_torch.py.
 *
 * @module decode-loop
 */

import {
  TIMESFM_25_CONFIG,
  type IInferenceEngine,
  type ModelConfig,
  type ForecastConfig,
} from '../types.js';
import { updateRunningStats, type RunningStats } from '../utils/stats.js';
import { revinBatch4D } from '../utils/revin.js';
import { concat } from '../utils/tensor-utils.js';

// ---------------------------------------------------------------------------
// Output types
// ---------------------------------------------------------------------------

export interface DecodeResult {
  /** Denormalised output: [batch][numPatches, outputPatchLen, numQuantiles] — prefill outputs. */
  pfOutputs: Float32Array[];
  /** Denormalised quantile spread: [batch][outputQuantileLen, numQuantiles] — from last patch. */
  quantileSpreads: Float32Array[];
  /**
   * Denormalised AR outputs: [batch] — each entry is the concatenated
   * flat quantile array from all autoregressive decode steps.
   * Indexing: arOutputs[b] contains all AR steps for batch element b,
   * each step produces outputPatchLen * numQuantiles floats in the same
   * interleaved (time × quantile) layout as the prefill output, allowing
   * uniform post-processing across all forecast steps.
   */
  arOutputs: Float32Array[] | null;
}

// ---------------------------------------------------------------------------
// Main decode function
// ---------------------------------------------------------------------------

/**
 * Run the full decode loop.
 *
 * **Concurrency safety**: This function is pure with respect to the engine
 * — it reads from the engine but never mutates shared state.  Multiple
 * `decode()` calls can run concurrently (e.g., main path + flip path in
 * `Promise.all`) without races, provided the engine supports concurrent
 * `forward()` calls.  ONNX Runtime sessions are safe for concurrent use.
 *
 * @param engine    Inference backend (ONNX Runtime).
 * @param normedInputs   Pre-normalised patched inputs [batch][numPatches * inputPatchLen].
 * @param patchedMasks   Patch masks [batch][numPatches * inputPatchLen].
 * @param contextMu      Per-patch means [batchSize * numPatches].
 * @param contextSigma   Per-patch stds [batchSize * numPatches].
 * @param lastStats      Running stats after last context patch (for AR decode start).
 * @param horizon        Forecast horizon.
 * @param fc             Forecast config.
 * @param mc             Model config.
 * @param signal         Optional AbortSignal for cancellation.
 */
export async function decode(
  engine: IInferenceEngine,
  normedInputs: Float32Array[],
  patchedMasks: Uint8Array[],
  contextMu: Float32Array[],
  contextSigma: Float32Array[],
  lastStats: RunningStats[],
  horizon: number,
  fc: ForecastConfig,
  mc: ModelConfig = TIMESFM_25_CONFIG,
  signal?: AbortSignal,
): Promise<DecodeResult> {
  const batchSize = normedInputs.length;
  const inputPatchLen = mc.inputPatchLen;
  const dynamic = mc.dynamicSequence === true;
  const numInputPatches = Math.floor(fc.maxContext / inputPatchLen);
  const actualInputPatches = Math.floor((normedInputs[0]?.length ?? 0) / inputPatchLen);
  if (dynamic && actualInputPatches < 1) {
    throw new RangeError('decode: inputs must contain at least one patch for dynamic models.');
  }
  if (dynamic && actualInputPatches > mc.exportedPatches) {
    throw new RangeError(
      `decode: input has ${actualInputPatches} patches, exceeding the dynamic ONNX model ` +
        `sequence capacity (${mc.exportedPatches} patches).`,
    );
  }

  // Number of sequence positions produced by the model for a prefill pass:
  // fixed-shape graphs always emit `exportedPatches` positions; dynamic
  // graphs emit exactly the number of input patches.
  const modelPatches = dynamic ? actualInputPatches : mc.exportedPatches;

  // Pad contextMu/contextSigma to match the model output sequence length.
  // Layout is batch-major: index = b * modelPatches + p.
  const paddedContextMu: Float32Array[] = [];
  const paddedContextSigma: Float32Array[] = [];

  for (let b = 0; b < batchSize; b++) {
    for (let p = 0; p < modelPatches; p++) {
      if (p < actualInputPatches && p < numInputPatches) {
        const statIdx = b * numInputPatches + p;
        const muEntry = contextMu[statIdx];
        const sigmaEntry = contextSigma[statIdx];
        paddedContextMu.push(muEntry && muEntry.length > 0 ? muEntry : new Float32Array([0]));
        paddedContextSigma.push(
          sigmaEntry && sigmaEntry.length > 0 ? sigmaEntry : new Float32Array([1.0]),
        );
      } else {
        paddedContextMu.push(new Float32Array([0]));
        paddedContextSigma.push(new Float32Array([1.0]));
      }
    }
  }
  const numDecodeSteps = Math.max(0, Math.floor((horizon - 1) / mc.outputPatchLen));

  // ---- Phase 1: Prefill ----

  // Abort check before long-running prefill
  signal?.throwIfAborted();

  // Run the model's forward pass
  const rawOutput = await engine.forward(normedInputs, patchedMasks);
  const { outputTimeSeries, outputQuantileSpread } = rawOutput;

  // Denormalise prefill outputs
  // outputTimeSeries is [batch][modelPatches * outputPatchLen * numQuantiles]
  const pfDenormed = revinBatch4D(
    outputTimeSeries,
    paddedContextMu,
    paddedContextSigma,
    true,
    modelPatches,
    mc.outputPatchLen,
    mc.numQuantiles,
  );

  // Trim padding back to actual valid patches (fixed-shape graphs may emit
  // more positions than the number of valid input patches).
  const validPatchCount = Math.min(actualInputPatches, modelPatches);
  const perPatch = mc.outputPatchLen * mc.numQuantiles;
  const pfTrimmed: Float32Array[] = [];
  for (let b = 0; b < batchSize; b++) {
    const validLen = validPatchCount * perPatch;
    pfTrimmed.push(pfDenormed[b]!.slice(0, validLen));
  }

  // Extract quantile spread from the last *valid* input patch.
  //
  // Fixed-shape ONNX graphs always produce `exportedPatches` sequence
  // positions, but when maxContext < exportedPatches * inputPatchLen the
  // trailing positions are padding patches (masked inputs, zero stats).  The
  // Python reference takes the last real input patch, which is index
  // `actualInputPatches - 1` of the model output — not `modelPatches - 1`.
  const quantileSpreads: Float32Array[] = [];
  const lastValidPatchIndex = Math.max(0, validPatchCount - 1);
  for (let b = 0; b < batchSize; b++) {
    const qsLen = mc.outputQuantileLen * mc.numQuantiles;
    const perPatchQS = outputQuantileSpread[b]!.length / modelPatches;
    const blockStart = lastValidPatchIndex * perPatchQS;
    const lastPatchQS = outputQuantileSpread[b]!.slice(blockStart, blockStart + perPatchQS);
    const statIndex = b * modelPatches + lastValidPatchIndex;
    const lastMu = paddedContextMu[statIndex]![0]!;
    const lastSigma = paddedContextSigma[statIndex]![0]!;
    const safeS = lastSigma < 1e-6 ? 1.0 : lastSigma;
    const denormed = new Float32Array(qsLen);
    for (let o = 0; o < mc.outputQuantileLen; o++) {
      const base = o * mc.numQuantiles;
      for (let q = 0; q < mc.numQuantiles; q++) {
        const idx = base + q;
        denormed[idx] = idx < lastPatchQS.length ? lastPatchQS[idx]! * safeS + lastMu : 0;
      }
    }
    quantileSpreads.push(denormed);
  }

  // ---- Phase 2: Autoregressive Decode ----

  if (numDecodeSteps === 0) {
    return { pfOutputs: pfTrimmed, quantileSpreads, arOutputs: null };
  }

  // Extract last valid output patch's median as the seed for AR decode
  const arOutputsByBatch: Float32Array[][] = Array.from({ length: batchSize }, () => []);

  let arSeeds: Float32Array[] = [];
  for (let b = 0; b < batchSize; b++) {
    const lastPatchStart = (validPatchCount - 1) * perPatch;
    const seed = new Float32Array(mc.outputPatchLen);
    for (let o = 0; o < mc.outputPatchLen; o++) {
      const idx = lastPatchStart + o * mc.numQuantiles + mc.decodeIndex;
      seed[o] = pfTrimmed[b]![idx]!;
    }
    arSeeds.push(seed);
  }

  const arStats = lastStats.map((s) => ({ ...s }));
  const m = mc.outputPatchesPerInput;

  // Full token history required for exact causal attention.  Mirrors the
  // Python KV-cache path: every AR sub-patch is appended to the normalised
  // context tokens so future queries attend to the entire history.
  const historyValues: Float32Array[] = normedInputs.map((arr) => new Float32Array(arr));
  const historyMasks: Uint8Array[] = patchedMasks.map((arr) => new Uint8Array(arr));
  for (let step = 0; step < numDecodeSteps; step++) {
    // Check for abort at each decode step boundary
    signal?.throwIfAborted();

    const lastSubMu = new Float32Array(batchSize);
    const lastSubSigma = new Float32Array(batchSize);

    // Split each AR seed (length outputPatchLen=128) into m sub-patches of
    // length inputPatchLen=32, update running stats and append the
    // per-sub-patch normalised tokens to the history.
    for (let b = 0; b < batchSize; b++) {
      let stats = arStats[b]!;
      const seed = arSeeds[b]!;
      for (let sp = 0; sp < m; sp++) {
        const offset = sp * inputPatchLen;
        const patch = seed.slice(offset, offset + inputPatchLen);
        const zeroMask = new Uint8Array(inputPatchLen);

        const [updated] = updateRunningStats(stats, patch, zeroMask);
        stats = updated;

        const safeS = stats.sigma < 1e-6 ? 1.0 : stats.sigma;
        const normPatch = new Float32Array(inputPatchLen);
        for (let i = 0; i < inputPatchLen; i++) {
          normPatch[i] = (patch[i]! - stats.mu) / safeS;
        }

        const prevValues = historyValues[b]!;
        const nextValues = new Float32Array(prevValues.length + inputPatchLen);
        nextValues.set(prevValues, 0);
        nextValues.set(normPatch, prevValues.length);
        historyValues[b] = nextValues;

        const prevMasks = historyMasks[b]!;
        const nextMasks = new Uint8Array(prevMasks.length + inputPatchLen);
        nextMasks.set(prevMasks, 0);
        historyMasks[b] = nextMasks;

        lastSubMu[b] = stats.mu;
        lastSubSigma[b] = stats.sigma;
      }
      arStats[b] = stats;
    }

    const totalHistoryPatches = actualInputPatches + (step + 1) * m;

    let forwardInputs: Float32Array[];
    let forwardMasks: Uint8Array[];
    let lastOutputPatchIndex: number;
    if (dynamic) {
      if (totalHistoryPatches > mc.exportedPatches) {
        throw new RangeError(
          `decode: AR history has ${totalHistoryPatches} patches, exceeding the dynamic ` +
            `ONNX model sequence capacity (${mc.exportedPatches} patches).`,
        );
      }
      forwardInputs = historyValues;
      forwardMasks = historyMasks;
      lastOutputPatchIndex = totalHistoryPatches - 1;
    } else {
      // Fixed-shape graphs cannot exceed exportedPatches tokens.  Use the
      // most recent window of tokens (exact whenever the full history fits).
      const windowPatches = Math.min(totalHistoryPatches, mc.exportedPatches);
      const windowLen = windowPatches * inputPatchLen;
      forwardInputs = historyValues.map((arr) => arr.slice(arr.length - windowLen));
      forwardMasks = historyMasks.map((arr) => arr.slice(arr.length - windowLen));
      lastOutputPatchIndex = windowPatches - 1;
    }

    // Run model forward on the history (dynamic) / recent window (fixed)
    const arRaw = await engine.forward(forwardInputs, forwardMasks);

    // Extract the output patch for the last token (the last new sub-patch)
    // and denormalise it with that sub-patch's running stats.
    const nextSeeds: Float32Array[] = [];
    for (let b = 0; b < batchSize; b++) {
      const rawTS = arRaw.outputTimeSeries[b]!;
      const start = lastOutputPatchIndex * perPatch;
      const safeS = lastSubSigma[b]! < 1e-6 ? 1.0 : lastSubSigma[b]!;
      const mu = lastSubMu[b]!;

      const arStepForecast = new Float32Array(perPatch);
      for (let k = 0; k < perPatch; k++) {
        arStepForecast[k] = (rawTS[start + k] ?? 0) * safeS + mu;
      }
      arOutputsByBatch[b]!.push(arStepForecast);

      const seed = new Float32Array(mc.outputPatchLen);
      for (let o = 0; o < mc.outputPatchLen; o++) {
        let seedVal = arStepForecast[o * mc.numQuantiles + mc.decodeIndex]!;
        if (!Number.isFinite(seedVal)) {
          // Replace NaN/Inf with zero — pathological inputs may produce
          // undefined values at extreme quantiles after RevIN reversal
          seedVal = 0;
        }
        seed[o] = seedVal;
      }
      nextSeeds.push(seed);
    }

    arSeeds = nextSeeds;
  }

  // Flatten per-batch AR outputs: arOutputs[b] = concat of all step outputs for batch b
  const arOutputs = arOutputsByBatch.map((arrs) => concat(arrs));

  return { pfOutputs: pfTrimmed, quantileSpreads, arOutputs };
}
