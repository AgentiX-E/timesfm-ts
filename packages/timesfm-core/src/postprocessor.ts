/**
 * Output post-processing pipeline for TimesFM.
 *
 * Applies all ForecastConfig flags to the raw decode output:
 *   1. Assemble full forecast (last output patch + AR outputs, truncate to horizon)
 *   2. Flip invariance enforcement
 *   3. Continuous quantile head calibration
 *   4. Return backcast (if requested)
 *   5. Quantile crossing fix
 *   6. Input z-score normalization / denormalization reversal
 *   7. Positive-value clamping
 *   8. Split into point and quantile output arrays
 *
 * Mirrors the logic in `compile()` / `_compiled_decode()` in
 * timesfm_2p5_torch.py.
 */

import {
  TIMESFM_25_CONFIG,
  type ForecastConfig,
  type ModelConfig,
  type ForecastOutput,
} from './types.js';
import { elementwiseMean, negate, clipMin } from './utils/tensor-utils.js';
import type { DecodeResult } from './inference/decode-loop.js';

// ---------------------------------------------------------------------------
// Main post-processing entry point
// ---------------------------------------------------------------------------

/**
 * Apply all post-processing steps to model decode output.
 *
 * @param decodeResult   Raw output from the decode loop.
 * @param horizon        Requested forecast horizon.
 * @param fc             Forecast configuration.
 * @param mc             Model configuration.
 * @param inputStats     Pre-computed {mu, sigma} per batch element for z-score reversal.
 *                       Only used when fc.normalizeInputs is true.
 * @param flipDecode     Decode result for negated inputs (if forceFlipInvariance).
 */
export function postProcess(
  decodeResult: DecodeResult,
  horizon: number,
  fc: ForecastConfig,
  mc: ModelConfig = TIMESFM_25_CONFIG,
  inputStats: { mu: number; sigma: number }[] | null = null,
  flipDecode: DecodeResult | null = null,
  isPositiveFlags: boolean[] | null = null,
): ForecastOutput {
  const batchSize = decodeResult.pfOutputs.length;
  const { pfOutputs, quantileSpreads, arOutputs } = decodeResult;
  const numQ = mc.numQuantiles;
  const perPatch = mc.outputPatchLen * numQ;

  // ---- Step 1: Assemble full forecast (last output patch + AR outputs) ----
  // Keeps the full un-truncated horizon so flip averaging, the continuous
  // quantile head and backcast extraction all see identical shapes to the
  // Python reference (`compile()` / `_compiled_decode()`).
  let fullForecasts: Float32Array[] = [];
  for (let b = 0; b < batchSize; b++) {
    const pf = pfOutputs[b]!;
    const lastPatch = pf.length > perPatch ? pf.slice(pf.length - perPatch) : pf;
    let full: Float32Array;
    if (arOutputs && arOutputs[b]) {
      const ar = arOutputs[b]!;
      full = new Float32Array(lastPatch.length + ar.length);
      full.set(lastPatch, 0);
      full.set(ar, lastPatch.length);
    } else {
      full = new Float32Array(lastPatch);
    }
    fullForecasts.push(full);
  }

  let spreads: Float32Array[] = quantileSpreads;
  const pfForBackcast: Float32Array[] = pfOutputs;

  // ---- Step 2: Flip invariance ----
  // Formula: forecast_final = (forecast(x) - forecast(-x)) / 2
  // Applied consistently to the forecast, quantile spreads, and prefill
  // outputs (backcast) exactly as in the Python reference.
  if (fc.forceFlipInvariance && flipDecode) {
    const { pfOutputs: flipPf, quantileSpreads: flipQs, arOutputs: flipAr } = flipDecode;

    spreads = spreads.map((qs, b) => {
      const flipSpread = flipQuantileArray(flipQs[b] ?? new Float32Array(qs.length), numQ);
      return elementwiseMean(qs, negate(flipSpread));
    });

    for (let b = 0; b < batchSize; b++) {
      const flipPfArr = flipPf[b]!;
      const flipLastPatch =
        flipPfArr.length > perPatch ? flipPfArr.slice(flipPfArr.length - perPatch) : flipPfArr;
      const flippedLast = flipQuantileArray(flipLastPatch, numQ);

      let flippedFull = flippedLast;
      if (flipAr && flipAr[b]) {
        const flippedAr = flipQuantileArray(flipAr[b]!, numQ);
        flippedFull = new Float32Array(flippedLast.length + flippedAr.length);
        flippedFull.set(flippedLast, 0);
        flippedFull.set(flippedAr, flippedLast.length);
      }

      fullForecasts[b] = elementwiseMean(fullForecasts[b]!, negate(flippedFull));

      // Average the prefill outputs too — the backcast is extracted from
      // these averaged tensors in the reference implementation.
      const flippedPf = flipQuantileArray(flipPfArr, numQ);
      pfForBackcast[b] = elementwiseMean(pfOutputs[b]!, negate(flippedPf));
    }
  }

  // ---- Step 3: Continuous quantile head ----
  if (fc.useContinuousQuantileHead) {
    fullForecasts = applyContinuousQuantileHead(
      fullForecasts.map((f) => f),
      spreads,
      horizon,
      mc,
    );
  }

  // --- Truncate forecast horizon ---
  const forecastLength = horizon * numQ;
  const truncatedForecasts: Float32Array[] = fullForecasts.map((f) =>
    f.length > forecastLength ? f.slice(0, forecastLength) : f,
  );

  // ---- Step 4: Backcast extraction (last output patch excluded) ----
  // Python: `pf_outputs[:, :-1, :p, :].reshape(batch, -1, q)` — first
  // `inputPatchLen` steps of every non-final output patch.  The returned
  // backcast is the median (decodeIndex) reconstruction in 1-D per series,
  // matching the documented `ForecastOutput.backcast` contract and XReg
  // residual computation.
  let backcastFullQuantiles: Float32Array[] | null = null;
  if (fc.returnBackcast) {
    backcastFullQuantiles = pfForBackcast.map((pf) => {
      const numPatches = Math.floor(pf.length / perPatch);
      if (numPatches < 2) return new Float32Array(0);
      const backSteps = (numPatches - 1) * mc.inputPatchLen;
      const back = new Float32Array(backSteps * numQ);
      for (let p = 0; p < numPatches - 1; p++) {
        const patchStart = p * perPatch;
        for (let i = 0; i < mc.inputPatchLen; i++) {
          const srcBase = patchStart + i * numQ;
          const dstBase = (p * mc.inputPatchLen + i) * numQ;
          for (let q = 0; q < numQ; q++) {
            back[dstBase + q] = pf[srcBase + q]!;
          }
        }
      }
      return back;
    });
  }

  // Combine [backcast | forecast] before crossing fix, normalization reversal
  // and positive clamping — matching the Python reference order.
  let combined: Float32Array[] = truncatedForecasts.map((forecast, b) => {
    const back = backcastFullQuantiles?.[b];
    if (!back || back.length === 0) return forecast;
    const out = new Float32Array(back.length + forecast.length);
    out.set(back, 0);
    out.set(forecast, back.length);
    return out;
  });

  // ---- Step 5: Fix quantile crossing ----
  if (fc.fixQuantileCrossing) {
    combined = combined.map((f) => fixQuantileCrossing(f, numQ, mc.decodeIndex));
  }

  // ---- Step 6: Input normalization reversal ----
  if (fc.normalizeInputs && inputStats) {
    combined = reverseInputNormalization(combined, inputStats);
  }

  // ---- Step 7: Positive clamping ----
  // Only clamp series whose cleaned raw input was all ≥ 0 (matching the
  // Python reference behavior).  Applied to the combined vector exactly
  // like the reference (includes backcast).
  if (fc.inferIsPositive && isPositiveFlags) {
    combined = combined.map((f, b) => (isPositiveFlags[b] ? clipMin(f, 0) : f));
  }

  // ---- Step 8: Split into point, quantile, and backcast outputs ----
  const pointForecast: Float32Array[] = [];
  const quantileForecast: Float32Array[][] = [];
  const backcastOutputs: Float32Array[] | undefined = fc.returnBackcast ? [] : undefined;

  for (let b = 0; b < batchSize; b++) {
    const back = backcastFullQuantiles?.[b];
    const backSteps = back ? Math.floor(back.length / numQ) : 0;
    const values = combined[b]!;

    const pointArr = new Float32Array(horizon);
    const quantArr: Float32Array[] = [];
    for (let q = 0; q < numQ; q++) quantArr.push(new Float32Array(horizon));

    for (let h = 0; h < horizon; h++) {
      const base = (backSteps + h) * numQ;
      for (let q = 0; q < numQ; q++) {
        const val = values[base + q];
        quantArr[q]![h] = val !== undefined && Number.isFinite(val) ? val : 0;
      }
      pointArr[h] = quantArr[mc.decodeIndex]![h]!;
    }

    pointForecast.push(pointArr);
    quantileForecast.push(quantArr);

    if (backcastOutputs) {
      const bc = new Float32Array(backSteps);
      for (let h = 0; h < backSteps; h++) {
        const val = values[h * numQ + mc.decodeIndex];
        bc[h] = val !== undefined && Number.isFinite(val) ? val : 0;
      }
      backcastOutputs.push(bc);
    }
  }

  return { pointForecast, quantileForecast, backcast: backcastOutputs };
}

// ---------------------------------------------------------------------------
// Flip invariance helpers
// ---------------------------------------------------------------------------

/**
 * Flip the ordering of quantiles (excluding the mean at index 0):
 * [mean, q10, q20, ..., q90] → [mean, q90, q80, ..., q10]
 *
 * @param arr        The flat quantile array to flip.
 * @param numQuantiles  Number of quantiles per step (10 for TimesFM 2.5).
 * @param inPlace    If true, writes the result back into `arr` instead of allocating.
 *                   Default false (safe, allocates new array).
 */
export function flipQuantileArray(
  arr: Float32Array,
  numQuantiles: number,
  inPlace = false,
): Float32Array {
  const numSteps = Math.floor(arr.length / numQuantiles);
  const result = inPlace ? arr : new Float32Array(arr.length);
  // Copy the mean (index 0) for each step if not in-place
  if (!inPlace) {
    for (let t = 0; t < numSteps; t++) {
      result[t * numQuantiles] = arr[t * numQuantiles]!;
    }
  }

  for (let t = 0; t < numSteps; t++) {
    const base = t * numQuantiles;
    // Swap quantiles 1↔9, 2↔8, 3↔7, 4↔6; mean stays at 0
    for (let q = 1; q < numQuantiles; q++) {
      const dst = base + q;
      const src = base + numQuantiles - q;
      // In-place: only copy when src > dst to avoid overwriting
      if (inPlace && src > dst) {
        const tmp = arr[dst]!;
        result[dst] = arr[src]!;
        result[src] = tmp;
      } else if (!inPlace) {
        result[dst] = arr[src]!;
      }
    }
  }

  return result;
}

// ---------------------------------------------------------------------------
// Continuous quantile head
// ---------------------------------------------------------------------------

/**
 * Replace the fixed-bucket quantiles with the continuous quantile head's
 * calibrated values for quantiles 1-4 and 6-9.
 *
 * q_new = quantile_spread[q] - quantile_spread[5] + full_forecast[5]
 */
export function applyContinuousQuantileHead(
  fullForecasts: Float32Array[],
  quantileSpreads: Float32Array[],
  horizon: number,
  mc: ModelConfig,
): Float32Array[] {
  return fullForecasts.map((ff, b) => {
    const qs = quantileSpreads[b]!;
    const result = new Float32Array(ff.length);
    const numSteps = Math.floor(ff.length / mc.numQuantiles);

    for (let h = 0; h < Math.min(numSteps, horizon); h++) {
      const base = h * mc.numQuantiles;

      // Mean stays unchanged
      result[base] = ff[base]!;

      // Apply quantile spread calibration: q_new = spread[q] - spread[median] + forecast[median]
      // All quantiles except mean (0) and median share the same formula.
      for (let q = 1; q < mc.numQuantiles; q++) {
        if (q === mc.decodeIndex) {
          // Median stays unchanged
          result[base + mc.decodeIndex] = ff[base + mc.decodeIndex]!;
          continue;
        }
        const qsIdx = h * mc.numQuantiles + q;
        const spreadVal = qsIdx < qs.length ? qs[qsIdx]! : 0;
        const medianIdx = h * mc.numQuantiles + mc.decodeIndex;
        const medianSpread = medianIdx < qs.length ? qs[medianIdx]! : 0;
        result[base + q] = spreadVal - medianSpread + ff[base + mc.decodeIndex]!;
      }
    }

    // Copy remaining values unchanged (only applicable when numSteps < ff.length / mc.numQuantiles)
    for (let i = numSteps * mc.numQuantiles; i < ff.length; i++) {
      result[i] = ff[i]!;
    }

    return result;
  });
}

// ---------------------------------------------------------------------------
// Quantile crossing fix
// ---------------------------------------------------------------------------

/**
 * Ensure monotonicity: q10 ≤ q20 ≤ … ≤ q90.
 *
 * Lowers quantiles below the decode median are corrected rightward:
 * if q[i] > q[i+1], set q[i] = q[i+1].
 * Upper quantiles above the median are corrected leftward:
 * if q[i] < q[i-1], set q[i] = q[i-1].
 * Median and mean (index 0) are not modified.
 */
export function fixQuantileCrossing(
  arr: Float32Array,
  numQuantiles: number,
  decodeIndex: number,
): Float32Array {
  const result = new Float32Array(arr);
  const numSteps = Math.floor(arr.length / numQuantiles);

  for (let t = 0; t < numSteps; t++) {
    const base = t * numQuantiles;

    // Lower quantiles: ensure q[i] ≤ q[i+1]
    for (let q = decodeIndex - 1; q >= 1; q--) {
      if (result[base + q]! > result[base + q + 1]!) {
        result[base + q] = result[base + q + 1]!;
      }
    }

    // Upper quantiles: ensure q[i] ≥ q[i-1]
    for (let q = decodeIndex + 1; q <= numQuantiles - 1; q++) {
      if (result[base + q]! < result[base + q - 1]!) {
        result[base + q] = result[base + q - 1]!;
      }
    }
  }

  return result;
}

// ---------------------------------------------------------------------------
// Input z-score normalization reversal
// ---------------------------------------------------------------------------

/**
 * Reverse the effect of `normalizeInputs` using pre-computed statistics
 * from the original (pre-normalized) inputs.
 */
export function reverseInputNormalization(
  forecasts: Float32Array[],
  stats: { mu: number; sigma: number }[],
): Float32Array[] {
  return forecasts.map((ff, b) => {
    const { mu, sigma } = stats[b] ?? { mu: 0, sigma: 1 };
    const safeSigma = sigma < 1e-6 ? 1.0 : sigma;
    const result = new Float32Array(ff.length);
    for (let i = 0; i < ff.length; i++) {
      result[i] = ff[i]! * safeSigma + mu;
    }
    return result;
  });
}
