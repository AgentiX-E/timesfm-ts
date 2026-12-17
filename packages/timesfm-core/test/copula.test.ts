import { describe, it, expect } from 'vitest';
import {
  fitCorrelation,
  gaussianCopulaLogLikelihood,
  selectCopula,
  studentTCopulaLogLikelihood,
} from '../src/multivariate/copula';

describe('fitCorrelation', () => {
  it('validates inputs', () => {
    expect(() => fitCorrelation([])).toThrow(/zero rows/);
    expect(() => fitCorrelation([[]])).toThrow(/at least one variate/);
    expect(() => fitCorrelation([[1, 2], [3]])).toThrow(/equal length/);
    expect(() => fitCorrelation([[1, NaN]])).toThrow(/non-finite/);
  });

  it('returns [[1]] for a single variate', () => {
    const fit = fitCorrelation([[1], [2], [3]]);
    expect(fit.correlation).toEqual([[1]]);
    expect(fit.shrinkage).toBe(1);
    expect(fit.sampleSize).toBe(3);
  });

  it('recovers positive and negative correlation with shrinkage', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const x = Math.sin(i * 0.7);
      const noise = Math.cos(i * 1.3) * 0.2;
      rows.push([x, x + noise]);
    }
    const fit = fitCorrelation(rows);
    expect(fit.correlation[0]![0]).toBe(1);
    expect(fit.correlation[1]![1]).toBe(1);
    expect(fit.correlation[0]![1]).toBeGreaterThan(0.7);
    expect(fit.correlation[0]![1]).toBe(fit.correlation[1]![0]);
    expect(fit.shrinkage).toBeGreaterThanOrEqual(0);
    expect(fit.shrinkage).toBeLessThanOrEqual(1);
    const anti = rows.map(([a, b]) => [a, -(b ?? 0)]);
    expect(fitCorrelation(anti).correlation[0]![1]).toBeLessThan(-0.7);
  });

  it('handles zero-variance columns and shrinkage fallback', () => {
    const constantSecond = [
      [1, 5],
      [2, 5],
      [3, 5],
      [4, 5],
    ];
    const fit = fitCorrelation(constantSecond);
    expect(fit.correlation[0]![0]).toBe(1);
    expect(fit.correlation[1]![1]).toBe(1);
    expect(fit.correlation[0]![1]).toBe(0);

    const allConstant = [
      [1, 1],
      [1, 1],
    ];
    expect(fitCorrelation(allConstant).correlation).toEqual([
      [1, 0],
      [0, 1],
    ]);

    // Orthogonal standardized columns give S = I, denominator = 0 -> shrinkage 1.
    const orthogonal = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ];
    const orthoFit = fitCorrelation(orthogonal);
    expect(orthoFit.shrinkage).toBe(1);
    expect(orthoFit.correlation).toEqual([
      [1, 0],
      [0, 1],
    ]);
  });
});

describe('copula log-likelihoods', () => {
  const identity = [
    [1, 0],
    [0, 1],
  ];
  const correlated = [
    [1, 0.5],
    [0.5, 1],
  ];

  it('gaussianCopulaLogLikelihood returns zero for identity and finite for correlated', () => {
    const rows = [
      [0.2, 0.8],
      [0.5, 0.5],
    ];
    expect(gaussianCopulaLogLikelihood(rows, identity)).toBeCloseTo(0, 10);
    expect(Number.isFinite(gaussianCopulaLogLikelihood(rows, correlated))).toBe(true);
  });

  it('studentTCopulaLogLikelihood validates df and produces finite values', () => {
    const rows = [
      [0.2, 0.8],
      [0.4, 0.6],
      [0.7, 0.3],
    ];
    expect(() => studentTCopulaLogLikelihood(rows, identity, 0)).toThrow(/positive/);
    expect(() => studentTCopulaLogLikelihood(rows, identity, NaN)).toThrow(/positive/);
    const ll = studentTCopulaLogLikelihood(rows, correlated, 5);
    expect(Number.isFinite(ll)).toBe(true);
    const llLow = studentTCopulaLogLikelihood(
      [
        [0.01, 0.01],
        [0.99, 0.99],
      ],
      correlated,
      3,
    );
    expect(Number.isFinite(llLow)).toBe(true);
  });
});

describe('selectCopula', () => {
  function pseudoFromNormal(
    seed: number,
    count: number,
  ): { pseudo: number[][]; correlation: number[][] } {
    let state = seed >>> 0;
    const next = (): number => {
      state = (state * 1664525 + 1013904223) >>> 0;
      return state / 4294967296;
    };
    // Box-Muller pairs.
    const normals: number[] = [];
    while (normals.length < count * 2) {
      const u = Math.max(next(), 1e-9);
      const v = next();
      const r = Math.sqrt(-2 * Math.log(u));
      normals.push(r * Math.cos(2 * Math.PI * v), r * Math.sin(2 * Math.PI * v));
    }
    const rows: number[][] = [];
    for (let i = 0; i < count; i++) {
      const z0 = normals[2 * i]!;
      const z1 = 0.5 * z0 + Math.sqrt(0.75) * normals[2 * i + 1]!;
      const u0 = Math.min(0.999, Math.max(0.001, 0.5 * (1 + erfApprox(z0 / Math.SQRT2))));
      const u1 = Math.min(0.999, Math.max(0.001, 0.5 * (1 + erfApprox(z1 / Math.SQRT2))));
      rows.push([u0, u1]);
    }
    return {
      pseudo: rows,
      correlation: [
        [1, 0.5],
        [0.5, 1],
      ],
    };
  }

  function erfApprox(x: number): number {
    // Sufficient for building test pseudo observations.
    const sign = x < 0 ? -1 : 1;
    const ax = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * ax);
    const y =
      1 -
      ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
        t *
        Math.exp(-ax * ax);
    return sign * y;
  }

  it('validates inputs', () => {
    expect(() => selectCopula([], [[1]])).toThrow(/zero observations/);
    expect(() => selectCopula([[0.5, 0.5]], [[1]])).toThrow(/dimension/);
    expect(() =>
      selectCopula(
        [[0.5, 0.5]],
        [
          [1, 0],
          [0, 1],
        ],
        { copula: 'bogus' as 'auto' },
      ),
    ).toThrow(/Unknown copula/);
    expect(() =>
      selectCopula(
        [[0.5, 0.5]],
        [
          [1, 0],
          [0, 1],
        ],
        { df: 0 },
      ),
    ).toThrow(/df/);
    expect(() =>
      selectCopula(
        [[0.5, 0.5]],
        [
          [1, 0],
          [0, 1],
        ],
        { maxLikelihoodRows: 0 },
      ),
    ).toThrow(/maxLikelihoodRows/);
    expect(() =>
      selectCopula(
        [[0.5, 0.5]],
        [
          [1, 0],
          [0, 1],
        ],
        { copula: 't', dfGrid: [] },
      ),
    ).toThrow(/grid/);
    expect(() =>
      selectCopula(
        [[0.5, 0.5]],
        [
          [1, 0],
          [0, 1],
        ],
        { copula: 't', dfGrid: [5, 0] },
      ),
    ).toThrow(/positive/);
  });

  it('supports explicit Gaussian and Student-t selections', () => {
    const { pseudo, correlation } = pseudoFromNormal(1, 80);
    const gaussian = selectCopula(pseudo, correlation, { copula: 'gaussian' });
    expect(gaussian.copula).toBe('gaussian');
    expect(gaussian.df).toBeNull();
    expect(gaussian.logLikBest).toBe(gaussian.logLikGaussian);

    const tExplicit = selectCopula(pseudo, correlation, { copula: 't', df: 7 });
    expect(tExplicit.copula).toBe('t');
    expect(tExplicit.df).toBe(7);
    expect(Number.isFinite(tExplicit.logLikBest)).toBe(true);

    const tGrid = selectCopula(pseudo, correlation, {
      copula: 't',
      dfGrid: [3, 5, 10],
      maxLikelihoodRows: 20,
    });
    expect(tGrid.copula).toBe('t');
    expect([3, 5, 10]).toContain(tGrid.df);

    const auto = selectCopula(pseudo, correlation, { copula: 'auto' });
    expect(['gaussian', 't']).toContain(auto.copula);

    // Rows with extreme tail concentration favor the Student-t copula.
    const tailRows: number[][] = [];
    for (let i = 0; i < 50; i++) {
      if (i % 5 === 0) tailRows.push([0.005, 0.005]);
      else if (i % 5 === 1) tailRows.push([0.995, 0.995]);
      else tailRows.push([0.2 + (i % 10) * 0.06, 0.25 + ((i * 3) % 10) * 0.05]);
    }
    const heavy = selectCopula(
      tailRows,
      [
        [1, 0.9],
        [0.9, 1],
      ],
      {
        copula: 'auto',
        dfGrid: [3, 5, 10, 30],
      },
    );
    expect(heavy.copula).toBe('t');
    expect(heavy.df).toBeLessThanOrEqual(30);
  });
});
