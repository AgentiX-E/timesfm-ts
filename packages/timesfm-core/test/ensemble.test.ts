import { describe, it, expect } from 'vitest';
import {
  AdaptiveEnsemble,
  combineQuantileForecasts,
  normalizeEnsembleWeights,
  type EnsembleForecastLike,
} from '../src/ensemble.js';

function makeComponent(point: number[], quantiles: number[][]): EnsembleForecastLike {
  return { point, quantiles };
}

describe('normalizeEnsembleWeights', () => {
  it('normalizes positive weights to sum to 1', () => {
    expect(normalizeEnsembleWeights([1, 1])).toEqual([0.5, 0.5]);
    expect(normalizeEnsembleWeights([2, 1, 1])).toEqual([0.5, 0.25, 0.25]);
  });

  it('allows zero weights as long as the sum is positive', () => {
    expect(normalizeEnsembleWeights([0, 3])).toEqual([0, 1]);
  });

  it('rejects empty, negative, non-finite and zero-sum weights', () => {
    expect(() => normalizeEnsembleWeights([])).toThrow(/At least one ensemble weight/);
    expect(() => normalizeEnsembleWeights([1, -1])).toThrow(/finite and non-negative/);
    expect(() => normalizeEnsembleWeights([1, Number.NaN])).toThrow(/finite and non-negative/);
    expect(() => normalizeEnsembleWeights([1, Number.POSITIVE_INFINITY])).toThrow(
      /finite and non-negative/,
    );
    expect(() => normalizeEnsembleWeights([0, 0])).toThrow(/sum to a positive/);
  });
});

describe('combineQuantileForecasts', () => {
  const a = makeComponent(
    [1, 2],
    [
      [0, 1],
      [1, 2],
    ],
  );
  const b = makeComponent(
    [3, 4],
    [
      [2, 3],
      [3, 4],
    ],
  );

  it('averages point and quantile paths with equal weights by default', () => {
    const out = combineQuantileForecasts([a, b]);
    expect(out.point).toEqual([2, 3]);
    expect(out.quantiles).toEqual([
      [1, 2],
      [2, 3],
    ]);
  });

  it('respects explicit weights and normalizes them', () => {
    const out = combineQuantileForecasts([a, b], [3, 1]);
    expect(out.point).toEqual([1.5, 2.5]);
    expect(out.quantiles).toEqual([
      [0.5, 1.5],
      [1.5, 2.5],
    ]);
  });

  it('returns a copy of a single component with leading zeros weight', () => {
    const out = combineQuantileForecasts([a], [5]);
    expect(out.point).toEqual([1, 2]);
    expect(out.quantiles).toEqual([
      [0, 1],
      [1, 2],
    ]);
    // Weight zero components are ignored entirely.
    const weighted = combineQuantileForecasts([a, b], [1, 0]);
    expect(weighted.point).toEqual([1, 2]);
    expect(weighted.quantiles).toEqual([
      [0, 1],
      [1, 2],
    ]);
  });

  it('renormalizes weights over finite contributors when a value is NaN', () => {
    const withNan = makeComponent(
      [Number.NaN, 2],
      [
        [Number.NaN, Number.POSITIVE_INFINITY],
        [1, 2],
      ],
    );
    const out = combineQuantileForecasts([withNan, b], [1, 1]);
    expect(out.point).toEqual([3, 3]);
    expect(out.quantiles).toEqual([
      [2, 3],
      [2, 3],
    ]);
  });

  it('returns NaN when no contributor is finite at a position', () => {
    const nanA = makeComponent([Number.NaN], [[Number.NaN]]);
    const nanB = makeComponent([Number.NaN], [[Number.NaN]]);
    const out = combineQuantileForecasts([nanA, nanB]);
    expect(Number.isNaN(out.point[0]!)).toBe(true);
    expect(Number.isNaN(out.quantiles[0]![0]!)).toBe(true);
  });

  it('rejects empty components, mismatched shapes and bad weights', () => {
    expect(() => combineQuantileForecasts([])).toThrow(/At least one forecast component/);
    expect(() => combineQuantileForecasts([makeComponent([], [])])).toThrow(/positive horizon/);
    expect(() => combineQuantileForecasts([a, makeComponent([1, 2, 3], a.quantiles)])).toThrow(
      /point forecast length/,
    );
    expect(() => combineQuantileForecasts([a, makeComponent([1, 2], [a.quantiles[0]!])])).toThrow(
      /quantile paths/,
    );
    expect(() => combineQuantileForecasts([a, makeComponent([1, 2], [[1], [2]])])).toThrow(
      /quantile path 0 length/,
    );
    expect(() => combineQuantileForecasts([a, b], [1])).toThrow(/Expected 2 ensemble weights/);
    expect(() => combineQuantileForecasts([a, b], [1, -1])).toThrow(/finite and non-negative/);
  });
});

describe('AdaptiveEnsemble', () => {
  it('starts uniform and shifts weight toward the lower-loss component', () => {
    const ensemble = new AdaptiveEnsemble(2, { learningRate: 1 });
    expect(ensemble.size).toBe(2);
    expect(ensemble.weights).toEqual([0.5, 0.5]);
    const updated = ensemble.update([0.1, 0.5]);
    expect(updated[0]!).toBeGreaterThan(updated[1]!);
    expect(updated[0]! + updated[1]!).toBeCloseTo(1, 12);
    // Repeated updates keep concentrating on component 0.
    for (let i = 0; i < 5; i++) ensemble.update([0.1, 0.5]);
    expect(ensemble.weights[0]!).toBeGreaterThan(0.9);
    // Returned arrays are copies.
    const snapshot = ensemble.weights;
    snapshot[0] = -1;
    expect(ensemble.weights[0]!).toBeGreaterThan(0);
  });

  it('keeps weights unchanged when losses are equal', () => {
    const ensemble = new AdaptiveEnsemble(3, { learningRate: 2 });
    const updated = ensemble.update([0.4, 0.4, 0.4]);
    expect(updated[0]!).toBeCloseTo(1 / 3, 12);
    expect(updated[1]!).toBeCloseTo(1 / 3, 12);
    expect(updated[2]!).toBeCloseTo(1 / 3, 12);
  });

  it('applies the minWeight floor and renormalizes', () => {
    const ensemble = new AdaptiveEnsemble(2, { learningRate: 10, minWeight: 0.2 });
    for (let i = 0; i < 20; i++) ensemble.update([0, 10]);
    const weights = ensemble.weights;
    expect(weights[1]!).toBeCloseTo(0.2 / 1.2, 12);
    expect(weights[0]!).toBeCloseTo(1 / 1.2, 12);
    expect(weights[0]! + weights[1]!).toBeCloseTo(1, 12);
  });

  it('supports custom initial weights, including zeros, and reset', () => {
    const ensemble = new AdaptiveEnsemble(2, { initialWeights: [0, 1] });
    expect(ensemble.weights).toEqual([0, 1]);
    expect(ensemble.update([0, 1])).toEqual([0, 1]);
    ensemble.reset();
    expect(ensemble.weights).toEqual([0, 1]);

    const uniform = new AdaptiveEnsemble(2, { initialWeights: [2, 1] });
    expect(uniform.weights).toEqual([2 / 3, 1 / 3]);
    uniform.update([1, 0]);
    uniform.reset();
    expect(uniform.weights).toEqual([2 / 3, 1 / 3]);
  });

  it('works with a single component', () => {
    const ensemble = new AdaptiveEnsemble(1);
    expect(ensemble.update([0.25])).toEqual([1]);
  });

  it('validates constructor arguments', () => {
    expect(() => new AdaptiveEnsemble(0)).toThrow(/positive integer/);
    expect(() => new AdaptiveEnsemble(1.5)).toThrow(/positive integer/);
    expect(() => new AdaptiveEnsemble(2, { learningRate: 0 })).toThrow(
      /learningRate must be finite and > 0/,
    );
    expect(() => new AdaptiveEnsemble(2, { learningRate: Number.NaN })).toThrow(
      /learningRate must be finite and > 0/,
    );
    expect(() => new AdaptiveEnsemble(2, { minWeight: -0.1 })).toThrow(/minWeight must satisfy/);
    expect(() => new AdaptiveEnsemble(2, { minWeight: 0.5 })).toThrow(/minWeight must satisfy/);
    expect(() => new AdaptiveEnsemble(2, { initialWeights: [1] })).toThrow(
      /Expected 2 initial weights/,
    );
    expect(() => new AdaptiveEnsemble(2, { initialWeights: [0, 0] })).toThrow(/sum to a positive/);
  });

  it('validates losses passed to update', () => {
    const ensemble = new AdaptiveEnsemble(2);
    expect(() => ensemble.update([0.1])).toThrow(/Expected 2 losses/);
    expect(() => ensemble.update([0.1, -0.2])).toThrow(/finite and non-negative/);
    expect(() => ensemble.update([0.1, Number.NaN])).toThrow(/finite and non-negative/);
  });
});
