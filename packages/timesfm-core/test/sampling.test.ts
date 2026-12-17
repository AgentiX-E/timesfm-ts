import { describe, it, expect } from 'vitest';
import type { ForecastOutput } from '@agentix-e/timesfm-core';
import {
  aggregateSampleQuantiles,
  eventProbability,
  generateJointSamples,
} from '../src/multivariate/sampling';
import type { DependenceModel } from '../src/multivariate/types';

function makeMarginal(nVariates = 2, horizon = 2): ForecastOutput {
  const pointForecast: Float32Array[] = [];
  const quantileForecast: Float32Array[][] = [];
  for (let i = 0; i < nVariates; i++) {
    const center = i === 0 ? 10 : 100;
    const point = new Float32Array(horizon);
    for (let h = 0; h < horizon; h++) point[h] = center + h;
    pointForecast.push(point);
    const quantiles: Float32Array[] = [];
    const mean = new Float32Array(horizon);
    for (let h = 0; h < horizon; h++) mean[h] = center + h;
    quantiles.push(mean);
    for (let k = 0; k < 9; k++) {
      const p = 0.1 + k * 0.1;
      const arr = new Float32Array(horizon);
      for (let h = 0; h < horizon; h++) arr[h] = center + h + (p - 0.5) * 20;
      quantiles.push(arr);
    }
    quantileForecast.push(quantiles);
  }
  return { pointForecast, quantileForecast };
}

function makeModel(overrides: Partial<DependenceModel> = {}): DependenceModel {
  const base: DependenceModel = {
    version: 1,
    nVariates: 2,
    horizon: 2,
    mode: 'copula',
    copula: 'gaussian',
    df: null,
    correlation: [
      [1, 0.8],
      [0.8, 1],
    ],
    coefficients: [],
    innovationStd: [0, 0],
    scales: [1, 1],
    horizonRho: 0,
    diagnostics: {
      nOrigins: 10,
      nHorizon: 2,
      nVariates: 2,
      shrinkage: 0.1,
      selectedLag: 0,
      spectralRadius: 0,
      bicVar: null,
      copulaLogLik: 0,
      df: null,
    },
  };
  return { ...base, ...overrides, diagnostics: { ...base.diagnostics, ...overrides.diagnostics } };
}

function correlation(a: Float32Array, b: Float32Array): number {
  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < a.length; i++) {
    meanA += a[i]!;
    meanB += b[i]!;
  }
  meanA /= a.length;
  meanB /= b.length;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i]! - meanA;
    const y = b[i]! - meanB;
    num += x * y;
    da += x * x;
    db += y * y;
  }
  return num / Math.sqrt(da * db);
}

describe('generateJointSamples', () => {
  it('validates options and marginal shapes', () => {
    const marginal = makeMarginal();
    const model = makeModel();
    expect(() => generateJointSamples(marginal, {})).toThrow(/JSON object/);
    expect(() => generateJointSamples(marginal, model, { horizon: 0 })).toThrow(/horizon/);
    expect(() => generateJointSamples(makeMarginal(1, 2), model)).toThrow(/series/);
    expect(() => generateJointSamples(marginal, model, { samples: 0 })).toThrow(/samples/);
    expect(() => generateJointSamples(marginal, model, { samples: 1.5 })).toThrow(/samples/);
    expect(() => generateJointSamples(marginal, model, { samples: 100001 })).toThrow(/samples/);
    expect(() => generateJointSamples(marginal, model, { seed: 1.5 })).toThrow(/seed|integer/);
    // Missing pointForecast falls back to a zero horizon and is rejected.
    expect(() =>
      generateJointSamples(
        { quantileForecast: marginal.quantileForecast } as ForecastOutput,
        model,
      ),
    ).toThrow(/horizon/);
    expect(() => aggregateSampleQuantiles([[[]]], [1], [0.5])).toThrow(/horizon/);
    expect(() => aggregateSampleQuantiles([[new Float32Array(0)]], [1], [0.5])).toThrow(/horizon/);
    expect(() => aggregateSampleQuantiles([[]] as unknown as Float32Array[][], [], [0.5])).toThrow(
      /horizon/,
    );
  });

  it('generates reproducible Gaussian copula samples with cross-variate dependence', () => {
    const marginal = makeMarginal(2, 2);
    const model = makeModel();
    const first = generateJointSamples(marginal, model, { samples: 700, seed: 7 });
    const second = generateJointSamples(marginal, model, { samples: 700, seed: 7 });
    expect(first.sampleCount).toBe(700);
    expect(first.seed).toBe(7);
    expect(first.copula).toBe('gaussian');
    expect(first.df).toBeNull();
    expect(first.samples).toHaveLength(700);
    expect(first.samples[0]).toHaveLength(2);
    expect(first.samples[0]![0]).toHaveLength(2);
    for (let s = 0; s < first.samples.length; s++) {
      for (let i = 0; i < 2; i++) {
        for (let h = 0; h < 2; h++) {
          expect(first.samples[s]![i]![h]).toBe(second.samples[s]![i]![h]);
          expect(Number.isFinite(first.samples[s]![i]![h]!)).toBe(true);
        }
      }
    }
    const valuesA = new Float32Array(700);
    const valuesB = new Float32Array(700);
    for (let s = 0; s < 700; s++) {
      valuesA[s] = first.samples[s]![0]![0]!;
      valuesB[s] = first.samples[s]![1]![0]!;
    }
    expect(correlation(valuesA, valuesB)).toBeGreaterThan(0.6);
  });

  it('supports horizon AR(1) correlation and single-step horizons', () => {
    const marginal = makeMarginal(2, 2);
    const model = makeModel({ horizonRho: 0.7 });
    const result = generateJointSamples(marginal, model, { samples: 400, seed: 3 });
    const step0 = new Float32Array(400);
    const step1 = new Float32Array(400);
    for (let s = 0; s < 400; s++) {
      step0[s] = result.samples[s]![0]![0]!;
      step1[s] = result.samples[s]![0]![1]!;
    }
    expect(correlation(step0, step1)).toBeGreaterThan(0.3);

    const single = generateJointSamples(makeMarginal(2, 1), model, { horizon: 1, samples: 5 });
    expect(single.samples[0]![0]).toHaveLength(1);
  });

  it('samples Student-t copula paths with heavy tails', () => {
    const marginal = makeMarginal(2, 2);
    const model = makeModel({ copula: 't', df: 4 });
    const result = generateJointSamples(marginal, model, { samples: 50, seed: 11 });
    expect(result.copula).toBe('t');
    expect(result.df).toBe(4);
    for (const sample of result.samples) {
      for (const series of sample) {
        for (const value of series) expect(Number.isFinite(value)).toBe(true);
      }
    }
  });

  it('uses default seed and sample count when omitted', () => {
    const result = generateJointSamples(makeMarginal(2, 2), makeModel());
    expect(result.sampleCount).toBe(200);
    expect(result.seed).toBe(42);
  });

  it('samples VAR mode with initial state validation', () => {
    const model = makeModel({
      mode: 'var',
      coefficients: [
        [
          [0.5, 0.1],
          [-0.1, 0.4],
        ],
      ],
      innovationStd: [0.2, 0.3],
    });
    const marginal = makeMarginal(2, 3);
    const first = generateJointSamples(marginal, model, {
      horizon: 3,
      samples: 20,
      seed: 5,
      initialState: [1, -1],
    });
    const second = generateJointSamples(marginal, model, {
      horizon: 3,
      samples: 20,
      seed: 5,
      initialState: [1, -1],
    });
    const different = generateJointSamples(marginal, model, {
      horizon: 3,
      samples: 1,
      seed: 5,
      initialState: [-1, 1],
    });
    expect(first.samples[0]![0]![0]).toBe(second.samples[0]![0]![0]);
    expect(first.samples[0]![0]![0]).not.toBe(different.samples[0]![0]![0]);
    expect(() => generateJointSamples(marginal, model, { horizon: 3, initialState: [1] })).toThrow(
      /initialState must have length/,
    );
    expect(() =>
      generateJointSamples(marginal, model, { horizon: 3, initialState: [1, NaN] }),
    ).toThrow(/finite/);
  });

  it('supports VAR lags greater than one with default zero state', () => {
    const model = makeModel({
      mode: 'var',
      coefficients: [
        [
          [0.4, 0],
          [0, 0.3],
        ],
        [
          [0.1, 0.05],
          [0, 0.1],
        ],
      ],
      innovationStd: [0.1, 0.1],
    });
    const result = generateJointSamples(makeMarginal(2, 4), model, {
      horizon: 4,
      samples: 5,
      seed: 1,
    });
    expect(result.samples).toHaveLength(5);
    expect(result.samples[0]![1]![3]).toBeTypeOf('number');
  });
});

describe('aggregateSampleQuantiles', () => {
  const samples = [
    [new Float32Array([1, 2]), new Float32Array([10, 20])],
    [new Float32Array([3, 4]), new Float32Array([30, 40])],
  ];

  it('computes weighted aggregate quantiles', () => {
    const result = aggregateSampleQuantiles(samples, [1, 1], [0.25, 0.5, 0.75]);
    expect(result.levels).toEqual([0.25, 0.5, 0.75]);
    expect(result.pointForecast[0]).toBeCloseTo(22, 6);
    expect(result.pointForecast[1]).toBeCloseTo(33, 6);
    expect(result.quantileForecast[0]![0]).toBeCloseTo(16.5, 6);
    expect(result.quantileForecast[2]![1]).toBeCloseTo(38.5, 6);
    // Weighted scaling.
    const weighted = aggregateSampleQuantiles(samples, [0.5, 0.5], [0.5]);
    expect(weighted.pointForecast[0]).toBeCloseTo(11, 6);
  });

  it('uses default levels and validates inputs', () => {
    const result = aggregateSampleQuantiles(samples, [1, 1]);
    expect(result.levels).toHaveLength(9);
    expect(() => aggregateSampleQuantiles([], [1])).toThrow(/non-empty/);
    expect(() => aggregateSampleQuantiles(samples, [1])).toThrow(/weights/);
    expect(() => aggregateSampleQuantiles(samples, [NaN, 1])).toThrow(/finite/);
    expect(() => aggregateSampleQuantiles(samples, [1, 1], [])).toThrow(/levels/);
    expect(() => aggregateSampleQuantiles(samples, [1, 1], [0])).toThrow(/lie in/);
    expect(() => aggregateSampleQuantiles(samples, [1, 1], [1.2])).toThrow(/lie in/);
    const emptyHorizon = [[new Float32Array(0)], [new Float32Array(0)]];
    expect(() => aggregateSampleQuantiles(emptyHorizon, [1])).toThrow(/horizon/);
    const mismatchedVariates = [samples[0]!, [samples[1]![0]!]];
    expect(() => aggregateSampleQuantiles(mismatchedVariates, [1, 1])).toThrow(/variates/);
    const mismatchedHorizon = [samples[0]!, [samples[1]![0]!, new Float32Array(1)]];
    expect(() => aggregateSampleQuantiles(mismatchedHorizon, [1, 1])).toThrow(/horizon/);
    const nonFinite = [
      [new Float32Array([1]), new Float32Array([2])],
      [new Float32Array([NaN]), new Float32Array([2])],
    ];
    expect(() => aggregateSampleQuantiles(nonFinite, [1, 1])).toThrow(/non-finite/);
  });
});

describe('eventProbability', () => {
  it('computes the fraction of samples satisfying the event', () => {
    const samples = [
      [new Float32Array([1]), new Float32Array([2])],
      [new Float32Array([5]), new Float32Array([2])],
      [new Float32Array([10]), new Float32Array([2])],
      [new Float32Array([20]), new Float32Array([2])],
    ];
    expect(eventProbability(samples, (s) => s[0]![0]! > 4)).toBe(0.75);
    expect(eventProbability(samples, () => false)).toBe(0);
    expect(() => eventProbability([], () => true)).toThrow(/non-empty/);
  });
});
