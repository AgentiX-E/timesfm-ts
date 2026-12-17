/**
 * Dense linear algebra helpers for the multivariate dependence layer.
 *
 * Pure TypeScript (no native bindings) so the package runs identically in
 * Node.js and browser environments. All functions validate their inputs and
 * throw {@link ConfigValidationError} on invalid or non-finite data.
 */

import { ConfigValidationError } from '@agentix-e/timesfm-core';

// ---------------------------------------------------------------------------
// Basic matrix construction
// ---------------------------------------------------------------------------

/** Create a rows × cols matrix filled with zeros. */
export function zeros(rows: number, cols: number): number[][] {
  const out: number[][] = [];
  for (let r = 0; r < rows; r++) {
    const row = new Array<number>(cols).fill(0);
    out.push(row);
  }
  return out;
}

/** Create an n × n identity matrix. */
export function identity(n: number): number[][] {
  const out = zeros(n, n);
  for (let i = 0; i < n; i++) out[i]![i] = 1;
  return out;
}

/** Validate that `matrix` is rectangular and contains only finite numbers. */
export function assertFiniteMatrix(matrix: readonly (readonly number[])[], name: string): void {
  if (!Array.isArray(matrix) || matrix.length === 0) {
    throw new ConfigValidationError(`${name} must be a non-empty matrix.`);
  }
  const cols = matrix[0]!.length;
  if (cols === 0) {
    throw new ConfigValidationError(`${name} must have at least one column.`);
  }
  for (let r = 0; r < matrix.length; r++) {
    const row = matrix[r]!;
    if (row.length !== cols) {
      throw new ConfigValidationError(`${name} must be rectangular.`);
    }
    for (let c = 0; c < cols; c++) {
      if (!Number.isFinite(row[c]!)) {
        throw new ConfigValidationError(`${name} contains a non-finite value at [${r}, ${c}].`);
      }
    }
  }
}

/** Transpose a rectangular matrix. */
export function transpose(matrix: readonly (readonly number[])[]): number[][] {
  const rows = matrix.length;
  const cols = matrix[0]!.length;
  const out = zeros(cols, rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) out[c]![r] = matrix[r]![c]!;
  }
  return out;
}

/** Matrix multiply A (m × k) by B (k × n). */
export function matMul(
  a: readonly (readonly number[])[],
  b: readonly (readonly number[])[],
): number[][] {
  const m = a.length;
  const k = a[0]!.length;
  const n = b[0]!.length;
  if (b.length !== k) {
    throw new ConfigValidationError(
      `Matrix multiplication dimension mismatch: ${m}x${k} vs ${b.length}x${n}.`,
    );
  }
  const out = zeros(m, n);
  for (let i = 0; i < m; i++) {
    const ai = a[i]!;
    const oi = out[i]!;
    for (let p = 0; p < k; p++) {
      const aip = ai[p]!;
      if (aip === 0) continue;
      const bp = b[p]!;
      for (let j = 0; j < n; j++) oi[j] = oi[j]! + aip * bp[j]!;
    }
  }
  return out;
}

/** Matrix-vector product A (m × n) · x (n). */
export function matVec(
  matrix: readonly (readonly number[])[],
  vector: readonly number[],
): number[] {
  const n = matrix[0]!.length;
  if (vector.length !== n) {
    throw new ConfigValidationError(
      `Matrix-vector dimension mismatch: ${matrix.length}x${n} vs ${vector.length}.`,
    );
  }
  const out: number[] = [];
  for (let i = 0; i < matrix.length; i++) {
    let sum = 0;
    const row = matrix[i]!;
    for (let j = 0; j < n; j++) sum += row[j]! * vector[j]!;
    out.push(sum);
  }
  return out;
}

/** Dot product of two equal-length vectors. */
export function dot(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i]! * b[i]!;
  return sum;
}

// ---------------------------------------------------------------------------
// Decompositions and solvers
// ---------------------------------------------------------------------------

/**
 * Lower-triangular Cholesky factor L such that A = L Lᵀ.
 *
 * Throws {@link ConfigValidationError} when A is not symmetric positive
 * definite within numerical tolerance.
 */
export function cholesky(a: readonly (readonly number[])[]): number[][] {
  const n = a.length;
  if (n === 0 || a.some((row) => row.length !== n)) {
    throw new ConfigValidationError('Cholesky decomposition requires a non-empty square matrix.');
  }
  const l = zeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = a[i]![j]!;
      for (let k = 0; k < j; k++) sum -= l[i]![k]! * l[j]![k]!;
      if (i === j) {
        if (!(sum > 0) || !Number.isFinite(sum)) {
          throw new ConfigValidationError(
            `Matrix is not positive definite at pivot ${i} (value ${sum}).`,
          );
        }
        l[i]![i] = Math.sqrt(sum);
      } else {
        l[i]![j] = sum / l[j]![j]!;
      }
    }
  }
  return l;
}

/**
 * Solve A X = B for square A (n × n) and B (n × m) using Gauss-Jordan
 * elimination with partial pivoting.
 */
export function solveLinear(
  a: readonly (readonly number[])[],
  b: readonly (readonly number[])[],
): number[][] {
  const n = a.length;
  const m = b[0]?.length ?? 0;
  if (n === 0 || a.some((row) => row.length !== n) || b.length !== n || m === 0) {
    throw new ConfigValidationError(
      'solveLinear requires square A and non-empty B with matching rows.',
    );
  }
  const aug: number[][] = [];
  for (let r = 0; r < n; r++) {
    const row = new Array<number>(n + m);
    for (let c = 0; c < n; c++) row[c] = a[r]![c]!;
    for (let c = 0; c < m; c++) row[n + c] = b[r]![c]!;
    aug.push(row);
  }
  for (let col = 0; col < n; col++) {
    let pivot = col;
    let pivotAbs = Math.abs(aug[col]![col]!);
    for (let r = col + 1; r < n; r++) {
      const candidate = Math.abs(aug[r]![col]!);
      if (candidate > pivotAbs) {
        pivot = r;
        pivotAbs = candidate;
      }
    }
    if (!(pivotAbs > 1e-14) || !Number.isFinite(pivotAbs)) {
      throw new ConfigValidationError(`Linear system is singular at column ${col}.`);
    }
    if (pivot !== col) {
      const tmp = aug[col]!;
      aug[col] = aug[pivot]!;
      aug[pivot] = tmp;
    }
    const pivotRow = aug[col]!;
    const pivotVal = pivotRow[col]!;
    for (let c = col; c < n + m; c++) pivotRow[c] = pivotRow[c]! / pivotVal;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = aug[r]![col]!;
      if (factor === 0) continue;
      const row = aug[r]!;
      for (let c = col; c < n + m; c++) row[c] = row[c]! - factor * pivotRow[c]!;
    }
  }
  const out: number[][] = [];
  for (let r = 0; r < n; r++) out.push(aug[r]!.slice(n));
  return out;
}

/** Invert a square matrix via Gauss-Jordan elimination. */
export function invertMatrix(a: readonly (readonly number[])[]): number[][] {
  return solveLinear(a, identity(a.length));
}

/**
 * Jacobi eigendecomposition of a real symmetric matrix.
 *
 * Returns eigenvalues and a matrix whose column `k` is the eigenvector for
 * `values[k]`, so that A = V diag(values) Vᵀ.
 */
export function symmetricEigen(a: readonly (readonly number[])[]): {
  values: number[];
  vectors: number[][];
} {
  const n = a.length;
  assertFiniteMatrix(a, 'symmetricEigen input');
  if (a.some((row) => row.length !== n)) {
    throw new ConfigValidationError('symmetricEigen requires a square matrix.');
  }
  const m = a.map((row) => [...row]);
  const v = identity(n);
  const maxSweeps = Math.max(1, 60 * n);
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let offDiagonal = 0;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) offDiagonal += m[p]![q]! * m[p]![q]!;
    }
    if (offDiagonal < 1e-24) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = m[p]![q]!;
        if (Math.abs(apq) < 1e-18) continue;
        const theta = (m[q]![q]! - m[p]![p]!) / (2 * apq);
        const t =
          theta === 0 ? 1 : Math.sign(theta) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const mkp = m[k]![p]!;
          const mkq = m[k]![q]!;
          m[k]![p] = c * mkp - s * mkq;
          m[k]![q] = s * mkp + c * mkq;
        }
        for (let k = 0; k < n; k++) {
          const mpk = m[p]![k]!;
          const mqk = m[q]![k]!;
          m[p]![k] = c * mpk - s * mqk;
          m[q]![k] = s * mpk + c * mqk;
        }
        m[p]![q] = 0;
        m[q]![p] = 0;
        for (let k = 0; k < n; k++) {
          const vkp = v[k]![p]!;
          const vkq = v[k]![q]!;
          v[k]![p] = c * vkp - s * vkq;
          v[k]![q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const values: number[] = [];
  for (let i = 0; i < n; i++) values.push(m[i]![i]!);
  return { values, vectors: v };
}

/**
 * Repair a symmetric matrix into a valid correlation matrix.
 *
 * Steps: symmetrize, clip negative eigenvalues to a small positive floor,
 * reconstruct, then rescale the diagonal to exactly one. The result is
 * guaranteed positive definite for Cholesky factorization.
 */
export function ensurePSDCorrelation(input: readonly (readonly number[])[]): number[][] {
  const n = input.length;
  if (n === 0 || input.some((row) => row.length !== n)) {
    throw new ConfigValidationError('Correlation matrix must be non-empty and square.');
  }
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      if (!Number.isFinite(input[r]![c]!)) {
        throw new ConfigValidationError(
          `Correlation matrix contains a non-finite value at [${r}, ${c}].`,
        );
      }
    }
  }
  const sym = zeros(n, n);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      sym[r]![c] = 0.5 * (input[r]![c]! + input[c]![r]!);
    }
  }
  const { values, vectors } = symmetricEigen(sym);
  let maxAbs = 0;
  for (const value of values) maxAbs = Math.max(maxAbs, Math.abs(value));
  const floor = Math.max(1e-8, maxAbs * 1e-10);
  const clipped = values.map((value) => (value < floor ? floor : value));
  const reconstructed = zeros(n, n);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      let sum = 0;
      for (let k = 0; k < n; k++) {
        sum += vectors[r]![k]! * clipped[k]! * vectors[c]![k]!;
      }
      reconstructed[r]![c] = sum;
    }
  }
  const out = zeros(n, n);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const denom = Math.sqrt(reconstructed[r]![r]! * reconstructed[c]![c]!);
      out[r]![c] = r === c ? 1 : reconstructed[r]![c]! / denom;
    }
  }
  return out;
}

/** Build an AR(1) correlation matrix T[i][j] = rho^|i-j|. */
export function ar1CorrelationMatrix(length: number, rho: number): number[][] {
  if (!Number.isInteger(length) || length < 1) {
    throw new ConfigValidationError(
      `AR(1) correlation length must be a positive integer, got ${length}.`,
    );
  }
  if (!Number.isFinite(rho) || Math.abs(rho) >= 1) {
    throw new ConfigValidationError(`AR(1) correlation rho must satisfy |rho| < 1, got ${rho}.`);
  }
  const out = zeros(length, length);
  for (let i = 0; i < length; i++) {
    for (let j = 0; j < length; j++) out[i]![j] = Math.pow(rho, Math.abs(i - j));
  }
  return out;
}

/** Log determinant of a positive-definite matrix using its Cholesky factor. */
export function logDetPSD(matrix: readonly (readonly number[])[]): number {
  const l = cholesky(matrix);
  let sum = 0;
  for (let i = 0; i < l.length; i++) sum += 2 * Math.log(l[i]![i]!);
  return sum;
}
