import { describe, it, expect } from 'vitest';
import {
  ar1CorrelationMatrix,
  assertFiniteMatrix,
  cholesky,
  dot,
  ensurePSDCorrelation,
  identity,
  invertMatrix,
  logDetPSD,
  matMul,
  matVec,
  solveLinear,
  symmetricEigen,
  transpose,
  zeros,
} from '../src/multivariate/linalg';

describe('linalg basics', () => {
  it('constructs zeros and identity', () => {
    expect(zeros(2, 3)).toEqual([
      [0, 0, 0],
      [0, 0, 0],
    ]);
    expect(identity(2)).toEqual([
      [1, 0],
      [0, 1],
    ]);
  });

  it('validates finite rectangular matrices', () => {
    expect(() => assertFiniteMatrix([], 'm')).toThrow(/non-empty/);
    expect(() => assertFiniteMatrix([[]], 'm')).toThrow(/at least one column/);
    expect(() => assertFiniteMatrix([[1, 2], [3]], 'm')).toThrow(/rectangular/);
    expect(() => assertFiniteMatrix([[1, NaN]], 'm')).toThrow(/non-finite/);
    expect(() => assertFiniteMatrix([[1, 2]], 'm')).not.toThrow();
  });

  it('transpose, matMul, matVec and dot', () => {
    expect(
      transpose([
        [1, 2, 3],
        [4, 5, 6],
      ]),
    ).toEqual([
      [1, 4],
      [2, 5],
      [3, 6],
    ]);
    expect(
      matMul(
        [
          [1, 2],
          [3, 4],
        ],
        [
          [5, 6],
          [7, 8],
        ],
      ),
    ).toEqual([
      [19, 22],
      [43, 50],
    ]);
    // Zero coefficient branch skips inner loop but still matches.
    expect(
      matMul(
        [
          [0, 2],
          [1, 0],
        ],
        [
          [3, 4],
          [5, 6],
        ],
      ),
    ).toEqual([
      [10, 12],
      [3, 4],
    ]);
    expect(() => matMul([[1, 2]], [[1, 2]])).toThrow(/mismatch/);
    expect(
      matVec(
        [
          [1, 2],
          [3, 4],
        ],
        [1, 2],
      ),
    ).toEqual([5, 11]);
    expect(() => matVec([[1, 2]], [1])).toThrow(/mismatch/);
    expect(dot([1, 2, 3], [4, 5, 6])).toBe(32);
  });
});

describe('decompositions and solvers', () => {
  it('cholesky reconstructs PD matrices and rejects invalid ones', () => {
    const a = [
      [4, 2],
      [2, 3],
    ];
    const l = cholesky(a);
    expect(l[1]![0]).toBeCloseTo(1, 12);
    const reconstructed = matMul(l, transpose(l));
    expect(reconstructed[0]![0]).toBeCloseTo(4, 12);
    expect(reconstructed[1]![1]).toBeCloseTo(3, 12);
    expect(reconstructed[0]![1]).toBeCloseTo(2, 12);
    expect(() => cholesky([])).toThrow(/square/);
    expect(() => cholesky([[1, 2], [3]])).toThrow(/square/);
    expect(() =>
      cholesky([
        [1, 2],
        [2, 1],
      ]),
    ).toThrow(/positive definite/);
    expect(() => cholesky([[0]])).toThrow(/positive definite/);
  });

  it('solveLinear and invertMatrix handle pivoting and errors', () => {
    expect(() => solveLinear([], [])).toThrow(/square/);
    expect(() => solveLinear([[1, 2], [3]], [[1], [2]])).toThrow(/square/);
    expect(() => solveLinear([[1]], [])).toThrow(/square/);
    expect(() =>
      solveLinear(
        [
          [1, 1],
          [1, 1],
        ],
        [[1], [2]],
      ),
    ).toThrow(/singular/);
    // Pivot swap required (zero on diagonal).
    const x = solveLinear(
      [
        [0, 1],
        [1, 0],
      ],
      [[2], [3]],
    );
    expect(x).toEqual([[3], [2]]);
    // Identity coefficient skips zero factors and hits factor === 0 branch.
    expect(
      solveLinear(identity(2), [
        [1, 2],
        [3, 4],
      ]),
    ).toEqual([
      [1, 2],
      [3, 4],
    ]);
    const inv = invertMatrix([
      [4, 7],
      [2, 6],
    ]);
    expect(inv[0]![0]).toBeCloseTo(0.6, 12);
    expect(inv[0]![1]).toBeCloseTo(-0.7, 12);
    expect(inv[1]![0]).toBeCloseTo(-0.2, 12);
    expect(inv[1]![1]).toBeCloseTo(0.4, 12);
  });

  it('symmetricEigen diagonalizes symmetric matrices', () => {
    expect(() => symmetricEigen([[1, NaN]])).toThrow(/non-finite/);
    expect(() =>
      symmetricEigen([
        [1, 2, 3],
        [2, 3, 4],
      ]),
    ).toThrow(/square/);
    const diagonal = [
      [2, 0],
      [0, 3],
    ];
    const diagResult = symmetricEigen(diagonal);
    expect(diagResult.values.sort((a, b) => a - b)).toEqual([2, 3]);
    const rotation = [
      [0, 1],
      [1, 0],
    ];
    const rotResult = symmetricEigen(rotation);
    expect(rotResult.values.sort((a, b) => a - b)[0]).toBeCloseTo(-1, 10);
    expect(rotResult.values.sort((a, b) => a - b)[1]).toBeCloseTo(1, 10);
    const a = [
      [4, 1, 2],
      [1, 3, 0],
      [2, 0, 5],
    ];
    const { values, vectors } = symmetricEigen(a);
    // Reconstruct A = V diag(values) V^T.
    const reconstructed = zeros(3, 3);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = 0; k < 3; k++) sum += vectors[r]![k]! * values[k]! * vectors[c]![k]!;
        reconstructed[r]![c] = sum;
      }
    }
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        expect(reconstructed[r]![c]).toBeCloseTo(a[r]![c]!, 8);
      }
    }
  });

  it('symmetricEigen skips negligible off-diagonal entries within a sweep', () => {
    const { values, vectors } = symmetricEigen([
      [2, 0, 0],
      [0, 3, 1],
      [0, 1, 4],
    ]);
    const sorted = [...values].sort((a, b) => a - b);
    expect(sorted[0]!).toBeCloseTo(2, 10);
    expect(sorted[1]!).toBeCloseTo((7 - Math.sqrt(5)) / 2, 10);
    expect(sorted[2]!).toBeCloseTo((7 + Math.sqrt(5)) / 2, 10);
    expect(vectors.length).toBe(3);
    expect(() => symmetricEigen([[1, 2]])).toThrow(/square/);
  });

  it('ensurePSDCorrelation repairs non-PSD matrices', () => {
    expect(() => ensurePSDCorrelation([])).toThrow(/square/);
    expect(() => ensurePSDCorrelation([[1, 2]])).toThrow(/non-finite|square/);
    expect(() =>
      ensurePSDCorrelation([
        [1, NaN],
        [NaN, 1],
      ]),
    ).toThrow(/non-finite/);
    const repaired = ensurePSDCorrelation([
      [1, 2],
      [2, 1],
    ]);
    expect(repaired[0]![0]).toBe(1);
    expect(repaired[1]![1]).toBe(1);
    expect(repaired[0]![1]).toBeCloseTo(repaired[1]![0]!, 12);
    expect(() => cholesky(repaired)).not.toThrow();
    const valid = ensurePSDCorrelation([
      [1, 0.5],
      [0.5, 1],
    ]);
    expect(valid[0]![1]).toBeCloseTo(0.5, 10);
  });

  it('ar1CorrelationMatrix and logDetPSD', () => {
    expect(() => ar1CorrelationMatrix(0, 0.5)).toThrow(/length/);
    expect(() => ar1CorrelationMatrix(2.5, 0.5)).toThrow(/length/);
    expect(() => ar1CorrelationMatrix(2, 1)).toThrow(/rho/);
    expect(() => ar1CorrelationMatrix(2, NaN)).toThrow(/rho/);
    const t = ar1CorrelationMatrix(3, 0.5);
    expect(t[0]).toEqual([1, 0.5, 0.25]);
    expect(t[2]).toEqual([0.25, 0.5, 1]);
    expect(logDetPSD(identity(3))).toBeCloseTo(0, 12);
    expect(
      logDetPSD([
        [2, 0],
        [0, 3],
      ]),
    ).toBeCloseTo(Math.log(6), 12);
  });
});
