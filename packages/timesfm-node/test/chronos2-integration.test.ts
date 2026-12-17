/**
 * Integration tests for the Chronos-2 ONNX backend using the real dynamic
 * fp32 export (OpenSTEF/chronos-2-onnx, Apache-2.0).
 *
 * Excluded from the unit tier; runs in the integration tier when the model is
 * available via TIMESFM_CHRONOS2_MODEL or a standard model directory.
 */

import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import * as fs from 'node:fs';
import * as path from 'node:path';
import {
  CHRONOS2_NATIVE_QUANTILE_LEVELS,
  CHRONOS2_STANDARD_QUANTILE_LEVELS,
  Chronos2Forecaster,
  createChronos2Forecaster,
} from '../src/chronos2';
import { defaultChronos2ModelPath } from '../src/chronos2-downloader';

function resolveChronos2ModelPath(): string | null {
  const envPath = process.env.TIMESFM_CHRONOS2_MODEL;
  if (envPath) return fs.existsSync(envPath) ? envPath : null;
  const candidates = [
    path.resolve(__dirname, '..', '..', '..', 'models', 'chronos-2.onnx'),
    defaultChronos2ModelPath(),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

const MODEL_PATH = resolveChronos2ModelPath();
const describeIf = MODEL_PATH ? describe : describe.skip;

function makeSeries(length: number, scale = 1, offset = 0): Float32Array {
  return Float32Array.from(
    { length },
    (_, t) => offset + scale * (Math.sin(t * 0.2) * 5 + Math.cos(t * 0.07) * 3 + 0.02 * t),
  );
}

describeIf('Chronos-2 ONNX backend (integration)', () => {
  let forecaster: Chronos2Forecaster;

  beforeAll(async () => {
    forecaster = await createChronos2Forecaster(MODEL_PATH!);
  }, 120000);

  afterAll(async () => {
    if (forecaster) await forecaster.dispose();
  });

  it('produces monotone quantiles for a single target with a padded horizon', async () => {
    const target = makeSeries(64);
    const output = await forecaster.forecast({ targets: [target], horizon: 24 });
    expect(output.horizon).toBe(24);
    expect(output.joint).toBe(true);
    expect(output.pointForecast).toHaveLength(1);
    expect(output.pointForecast[0]).toHaveLength(24);
    expect(output.quantileForecast[0]).toHaveLength(10);
    expect(output.quantileForecast[0]![0]).toHaveLength(24);
    expect(output.nativeQuantileLevels).toEqual([...CHRONOS2_NATIVE_QUANTILE_LEVELS]);
    expect(output.nativeQuantiles[0]).toHaveLength(21);
    expect(output.nativeQuantiles[0]![0]).toHaveLength(24);
    for (let q = 0; q < 21; q++) {
      for (let h = 0; h < 24; h++) {
        expect(Number.isFinite(output.nativeQuantiles[0]![q]![h]!)).toBe(true);
        if (q > 0) {
          expect(output.nativeQuantiles[0]![q]![h]!).toBeGreaterThanOrEqual(
            output.nativeQuantiles[0]![q - 1]![h]!,
          );
        }
      }
    }
    // q50 is the median and the point forecast.
    for (let h = 0; h < 24; h++) {
      expect(output.pointForecast[0]![h]).toBe(output.quantileForecast[0]![5]![h]);
    }
    // Standard levels match the corresponding native levels exactly.
    CHRONOS2_STANDARD_QUANTILE_LEVELS.forEach((level, index) => {
      const nativeIndex = CHRONOS2_NATIVE_QUANTILE_LEVELS.indexOf(level);
      expect(nativeIndex).toBeGreaterThanOrEqual(0);
      for (let h = 0; h < 24; h++) {
        expect(output.quantileForecast[0]![index + 1]![h]).toBeCloseTo(
          output.nativeQuantiles[0]![nativeIndex]![h]!,
          3,
        );
      }
    });
  }, 120000);

  it('uses joint attention across targets and respects independent groups', async () => {
    const first = makeSeries(64, 1, 10);
    const second = makeSeries(48, 0.5, -20);
    const joint = await forecaster.forecast({ targets: [first, second], horizon: 16 });
    expect(joint.joint).toBe(true);
    expect(joint.pointForecast).toHaveLength(2);
    const independent = await forecaster.forecast({
      targets: [first, second],
      horizon: 16,
      joint: false,
    });
    expect(independent.joint).toBe(false);
    let maxDifference = 0;
    for (let t = 0; t < 2; t++) {
      for (let h = 0; h < 16; h++) {
        maxDifference = Math.max(
          maxDifference,
          Math.abs(joint.pointForecast[t]![h]! - independent.pointForecast[t]![h]!),
        );
      }
    }
    expect(maxDifference).toBeGreaterThan(0.01);
    // Explicit shared group IDs match default joint behavior.
    const explicit = await forecaster.forecast({
      targets: [first, second],
      horizon: 16,
      groupIds: [0, 0],
    });
    expect(explicit.joint).toBe(true);
    for (let t = 0; t < 2; t++) {
      for (let h = 0; h < 16; h++) {
        expect(explicit.pointForecast[t]![h]).toBeCloseTo(joint.pointForecast[t]![h]!, 4);
      }
    }
  }, 120000);

  it('injects known future covariates into the joint forecast', async () => {
    const target = makeSeries(64);
    const baseline = await forecaster.forecast({ targets: [target], horizon: 16 });
    const future = Float32Array.from({ length: 16 }, (_, h) => 20 * Math.sin(h * 0.6) + 50);
    const covariateHistory = makeSeries(64, 2, 25);
    const withCovariate = await forecaster.forecast({
      targets: [target],
      horizon: 16,
      covariates: [{ name: 'driver', history: covariateHistory, future }],
    });
    expect(withCovariate.pointForecast).toHaveLength(1);
    expect(withCovariate.pointForecast[0]).toHaveLength(16);
    let maxDifference = 0;
    for (let h = 0; h < 16; h++) {
      maxDifference = Math.max(
        maxDifference,
        Math.abs(withCovariate.pointForecast[0]![h]! - baseline.pointForecast[0]![h]!),
      );
    }
    expect(maxDifference).toBeGreaterThan(0.01);
  }, 120000);

  it('releases the session idempotently', async () => {
    await forecaster.dispose();
    await forecaster.dispose();
    await expect(forecaster.forecast({ targets: [makeSeries(32)], horizon: 16 })).rejects.toThrow(
      /disposed/,
    );
  }, 120000);
});
