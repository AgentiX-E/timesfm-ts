import { describe, it, expect } from 'vitest';
import {
  energyScore,
  evaluateJointForecast,
  intervalCoverage,
  maeForecast,
  variogramScore,
} from '../src/multivariate/evaluation';

function makeSamples(): Float32Array[][] {
  return [
    [new Float32Array([1, 2]), new Float32Array([10, 20])],
    [new Float32Array([3, 4]), new Float32Array([30, 40])],
  ];
}

function makeObservations(): Float32Array[] {
  return [new Float32Array([2, 3]), new Float32Array([20, 30])];
}

describe('evaluation metrics', () => {
  it('computes energy score for known samples', () => {
    const samples: Float32Array[][] = [[new Float32Array([0]), new Float32Array([0])]];
    const obs = [new Float32Array([3]), new Float32Array([4])];
    // Single sample: ES = Euclidean distance = 5.
    expect(energyScore(samples, obs)).toBeCloseTo(5, 10);

    const twoSamples: Float32Array[][] = [
      [new Float32Array([0]), new Float32Array([0])],
      [new Float32Array([6]), new Float32Array([8])],
    ];
    const obs2 = [new Float32Array([0]), new Float32Array([0])];
    // mean distance to truth = (0 + 10)/2 = 5; mean pairwise = (0+10+10+0)/4 = 5; ES = 2.5.
    expect(energyScore(twoSamples, obs2)).toBeCloseTo(2.5, 10);
  });

  it('computes variogram score for known samples', () => {
    const samples: Float32Array[][] = [
      [new Float32Array([0]), new Float32Array([2])],
      [new Float32Array([0]), new Float32Array([4])],
    ];
    const obs = [new Float32Array([0]), new Float32Array([1])];
    // truth pair diff = 1^0.5 = 1; expected sample diff = (sqrt2 + 2)/2.
    const expected = (Math.sqrt(2) + 2) / 2;
    const expectedScore = (1 - expected) ** 2;
    expect(variogramScore(samples, obs)).toBeCloseTo(expectedScore, 10);
    expect(variogramScore(samples, obs, 1)).toBeCloseTo((1 - 3) ** 2, 10);
    expect(() => variogramScore(samples, obs, 0)).toThrow(/positive/);
  });

  it('computes MAE and interval coverage', () => {
    const samples = makeSamples();
    const obs = makeObservations();
    expect(maeForecast([new Float32Array([2, 4])], [new Float32Array([1, 1])])).toBeCloseTo(2, 10);
    expect(intervalCoverage(samples, obs, 0.8)).toBeGreaterThanOrEqual(0);
    expect(intervalCoverage(samples, obs, 0.8)).toBeLessThanOrEqual(1);
    expect(intervalCoverage(samples, obs)).toBeGreaterThanOrEqual(0);
    // An observation outside the sample range is not covered.
    expect(
      intervalCoverage(
        [
          [new Float32Array([1]), new Float32Array([2])],
          [new Float32Array([3]), new Float32Array([4])],
        ],
        [new Float32Array([100]), new Float32Array([-100])],
        0.8,
      ),
    ).toBe(0);
    expect(() => intervalCoverage(samples, obs, 0)).toThrow(/coverage level/);
  });

  it('evaluates the full joint bundle', () => {
    const samples = makeSamples();
    const obs = makeObservations();
    const result = evaluateJointForecast(samples, samples[0]!, obs);
    expect(result.energyScore).toBeGreaterThanOrEqual(0);
    expect(result.variogramScore).toBeGreaterThanOrEqual(0);
    expect(result.mae).toBeGreaterThanOrEqual(0);
    expect(result.coverage80).toBeGreaterThanOrEqual(0);
    expect(result.coverage90).toBeGreaterThanOrEqual(0);
    const custom = evaluateJointForecast(samples, samples[0]!, obs, { variogramExponent: 1 });
    expect(custom.variogramScore).toBeGreaterThanOrEqual(0);
  });

  it('validates sample and observation shapes', () => {
    expect(() => energyScore([], [])).toThrow(/samples/);
    expect(() => energyScore(makeSamples(), [])).toThrow(/observations/);
    expect(() => energyScore(makeSamples(), [new Float32Array(0)])).toThrow(/horizon/);
    expect(() =>
      energyScore(makeSamples(), [new Float32Array([1]), new Float32Array([1, 2])]),
    ).toThrow(/horizon/);
    expect(() =>
      energyScore(makeSamples(), [new Float32Array([NaN]), new Float32Array([1])]),
    ).toThrow(/non-finite/);
    expect(() => energyScore([makeSamples()[0]!], [new Float32Array([1, 2])])).toThrow(/variates/);
    const wrongHorizon = [[new Float32Array([1]), new Float32Array([1])]];
    expect(() =>
      energyScore(wrongHorizon, [new Float32Array([1, 2]), new Float32Array([1, 2])]),
    ).toThrow(/horizon/);
    const nonFiniteSample = [[new Float32Array([NaN, 1]), new Float32Array([1, 1])]];
    expect(() =>
      energyScore(nonFiniteSample, [new Float32Array([1, 1]), new Float32Array([1, 1])]),
    ).toThrow(/non-finite/);
  });

  it('validates MAE inputs', () => {
    expect(() => maeForecast([], [])).toThrow(/at least one variate/);
    expect(() => maeForecast([new Float32Array([1])], [])).toThrow(/same variates/);
    expect(() => maeForecast([new Float32Array([1])], [new Float32Array([1, 2])])).toThrow(
      /same horizon/,
    );
    expect(() => maeForecast([new Float32Array([NaN])], [new Float32Array([1])])).toThrow(
      /non-finite/,
    );
    expect(() => maeForecast([new Float32Array(0)], [new Float32Array(0)])).toThrow(/empty/);
  });
});
