import { describe, it, expect } from 'vitest';
import {
  clamp,
  logGamma,
  mean,
  midRankUniforms,
  normCdf,
  normInv,
  normPdf,
  normalScores,
  populationStd,
  regularizedBeta,
  sampleQuantile,
  tCdf,
  tInv,
} from '../src/multivariate/stats';

describe('stats helpers', () => {
  it('clamp bounds values', () => {
    expect(clamp(5, 0, 10)).toBe(5);
    expect(clamp(-1, 0, 10)).toBe(0);
    expect(clamp(12, 0, 10)).toBe(10);
  });

  it('logGamma matches reference values and handles reflection', () => {
    expect(logGamma(0.5)).toBeCloseTo(0.5 * Math.log(Math.PI), 10);
    expect(logGamma(5)).toBeCloseTo(Math.log(24), 10);
    expect(logGamma(1)).toBeCloseTo(0, 12);
    expect(logGamma(0.25)).toBeCloseTo(1.2880225246980774, 10);
    expect(Number.isNaN(logGamma(NaN))).toBe(true);
    expect(Number.isNaN(logGamma(Infinity))).toBe(true);
  });

  it('normPdf and normCdf match reference values', () => {
    expect(normPdf(0)).toBeCloseTo(0.3989422804014327, 12);
    expect(normPdf(1)).toBeCloseTo(0.24197072451914337, 12);
    expect(normCdf(0)).toBeCloseTo(0.5, 10);
    expect(normCdf(-2)).toBeCloseTo(0.02275013194817921, 7);
    expect(normCdf(1.5)).toBeCloseTo(0.9331927987311419, 7);
    expect(normCdf(-Infinity)).toBe(0);
    expect(normCdf(Infinity)).toBe(1);
    expect(normCdf(-40)).toBe(0);
    expect(normCdf(40)).toBe(1);
    expect(Number.isNaN(normCdf(NaN))).toBe(true);
  });

  it('normInv inverts normCdf accurately across tails', () => {
    expect(normInv(0)).toBe(-Infinity);
    expect(normInv(1)).toBe(Infinity);
    expect(Number.isNaN(normInv(NaN))).toBe(true);
    expect(normInv(0.5)).toBeCloseTo(0, 10);
    expect(normInv(0.975)).toBeCloseTo(1.959963984540054, 8);
    expect(normInv(0.025)).toBeCloseTo(-1.959963984540054, 8);
    expect(normInv(0.001)).toBeCloseTo(-3.090232306167813, 7);
    expect(normInv(0.999)).toBeCloseTo(3.090232306167813, 7);
    for (const p of [0.001, 0.01, 0.2, 0.5, 0.8, 0.99, 0.999]) {
      expect(normCdf(normInv(p))).toBeCloseTo(p, 7);
    }
  });

  it('regularizedBeta validates and computes reference values', () => {
    expect(() => regularizedBeta(0.5, 0, 1)).toThrow(/positive/);
    expect(() => regularizedBeta(0.5, 1, -1)).toThrow(/positive/);
    expect(regularizedBeta(0, 1, 1)).toBe(0);
    expect(regularizedBeta(1, 1, 1)).toBe(1);
    expect(regularizedBeta(0.5, 1, 1)).toBeCloseTo(0.5, 12);
    expect(regularizedBeta(0.3, 2, 3)).toBeCloseTo(0.3483, 8);
    expect(regularizedBeta(0.8, 0.5, 0.5)).toBeCloseTo(0.7048327647, 9);
    // Exercise both symmetry branches of the continued fraction.
    expect(regularizedBeta(0.99, 0.5, 0.5)).toBeCloseTo(0.9362314391, 9);
  });

  it('tCdf matches Student-t reference values', () => {
    expect(() => tCdf(0, 0)).toThrow(/positive/);
    expect(() => tCdf(0, Infinity)).toThrow(/positive/);
    expect(Number.isNaN(tCdf(NaN, 5))).toBe(true);
    expect(tCdf(Infinity, 5)).toBe(1);
    expect(tCdf(-Infinity, 5)).toBe(0);
    expect(tCdf(0, 5)).toBeCloseTo(0.5, 12);
    expect(tCdf(2, 5)).toBeCloseTo(0.9490302605850709, 7);
    expect(tCdf(-2, 5)).toBeCloseTo(0.05096973941492914, 7);
    expect(tCdf(1.5, 3)).toBeCloseTo(0.8847080673775886, 10);
  });

  it('tInv is the inverse of tCdf', () => {
    expect(() => tInv(0.5, 0)).toThrow(/positive/);
    expect(() => tInv(0.5, Infinity)).toThrow(/positive/);
    expect(Number.isNaN(tInv(NaN, 5))).toBe(true);
    expect(tInv(0, 5)).toBe(-Infinity);
    expect(tInv(1, 5)).toBe(Infinity);
    expect(tInv(0.5, 5)).toBe(0);
    expect(tInv(0.025, 5)).toBeCloseTo(-2.5705818366, 6);
    expect(tInv(0.975, 5)).toBeCloseTo(2.5705818366, 6);
    expect(tInv(0.2, 10)).toBeCloseTo(-0.8790578286, 6);
    for (const x of [-3, -1, 0, 0.7, 2.5]) {
      expect(tInv(tCdf(x, 4), 4)).toBeCloseTo(x, 6);
    }
  });

  it('mean and populationStd handle empty and normal inputs', () => {
    expect(mean([1, 2, 3])).toBe(2);
    expect(populationStd([])).toBe(0);
    expect(populationStd([2, 2, 2])).toBe(0);
    expect(populationStd([1, 3])).toBeCloseTo(1, 12);
  });

  it('midRankUniforms handles ties and ordering', () => {
    expect(() => midRankUniforms([])).toThrow(/empty/);
    expect(midRankUniforms([10, 20, 30])).toEqual([0.5 / 3, 1.5 / 3, 2.5 / 3]);
    const tied = midRankUniforms([5, 1, 5]);
    expect(tied[1]).toBeCloseTo(0.5 / 3, 12);
    expect(tied[0]).toBeCloseTo(tied[2]!, 12);
    expect(tied[0]).toBeCloseTo(2 / 3, 12);
    const scores = normalScores([1, 2, 3]);
    expect(scores[0]).toBeLessThan(0);
    expect(scores[1]).toBeCloseTo(0, 10);
    expect(scores[2]).toBeGreaterThan(0);
  });

  it('sampleQuantile interpolates and validates input', () => {
    expect(() => sampleQuantile([], 0.5)).toThrow(/empty/);
    expect(() => sampleQuantile([1], NaN)).toThrow(/finite/);
    expect(sampleQuantile([4, 1, 3], 0)).toBe(1);
    expect(sampleQuantile([4, 1, 3], 1)).toBe(4);
    expect(sampleQuantile([1, 2, 3, 4, 5], 0.5)).toBe(3);
    expect(sampleQuantile([10, 20], 0.25)).toBeCloseTo(12.5, 12);
    expect(sampleQuantile([7], 0.7)).toBe(7);
  });
});
