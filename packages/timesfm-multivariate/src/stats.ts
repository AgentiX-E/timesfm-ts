/**
 * Probability and statistics helpers for copula and residual calibration.
 *
 * All functions are deterministic, pure TypeScript implementations with
 * accuracy suitable for Monte Carlo dependence estimation (1e-7 or better
 * for the normal CDF, 1e-10 for the incomplete beta function).
 */

import { ConfigValidationError } from '@agentix-e/timesfm-core';

const SQRT_TWO_PI = Math.sqrt(2 * Math.PI);
const LANCZOS_G = 7;
const LANCZOS_COEFFICIENTS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
  1.5056327351493116e-7,
];

// ---------------------------------------------------------------------------
// Basic helpers
// ---------------------------------------------------------------------------

/** Clamp a value into [lo, hi]. */
export function clamp(value: number, lo: number, hi: number): number {
  return value < lo ? lo : value > hi ? hi : value;
}

/** Natural logarithm of the gamma function (Lanczos approximation). */
export function logGamma(x: number): number {
  if (!Number.isFinite(x)) return NaN;
  if (x < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  }
  const shifted = x - 1;
  let sum = LANCZOS_COEFFICIENTS[0]!;
  for (let i = 1; i < LANCZOS_COEFFICIENTS.length; i++) {
    sum += LANCZOS_COEFFICIENTS[i]! / (shifted + i);
  }
  const t = shifted + LANCZOS_G + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (shifted + 0.5) * Math.log(t) - t + Math.log(sum);
}

/** Standard normal probability density function. */
export function normPdf(x: number): number {
  return Math.exp(-0.5 * x * x) / SQRT_TWO_PI;
}

// W. J. Cody rational Chebyshev approximations (netlib specfun), accurate to
// near machine precision over the full double range.
const ERF_A = [
  3.16112274387056, 1.13864154151050156e2, 3.77485237685302021e2, 3.20937758913846947e3,
  1.85777706184603153e-1,
];
const ERF_B = [
  2.36012909523441209e1, 2.44024637934444173e2, 1.28261652607737228e3, 2.84423683343917062e3,
];
const ERF_C = [
  5.64188496988670089e-1, 8.88314979438837594, 6.61191906371416295e1, 2.98635138197400131e2,
  8.8195222124176909e2, 1.71204761263407058e3, 2.05107837782607147e3, 1.23033935479799725e3,
  2.15311535474403846e-8,
];
const ERF_D = [
  1.57449261107098347e1, 1.17693950891312499e2, 5.37181101862009858e2, 1.62138957456669019e3,
  3.29079923573345963e3, 4.36261909014324716e3, 3.43936767414372164e3, 1.23033935480374942e3,
];
const ERF_P = [
  3.05326634961232344e-1, 3.60344899949804439e-1, 1.25781726111229246e-1, 1.60837851487422766e-2,
  6.58749161529837803e-4, 1.63153871373020978e-2,
];
const ERF_Q = [
  2.56852019228982242, 1.87295284992346047, 5.27905102951428412e-1, 6.05183413124413191e-2,
  2.33520497626869185e-3,
];
const SQRPI = 0.5641895835477562869480794515608;

/** Complementary error function for x >= 0 (Cody approximation). */
function erfcPositive(x: number): number {
  if (x === 0) return 1;
  if (x <= 0.46875) {
    const ysq = x * x;
    let xnum = ERF_A[4]! * ysq;
    let xden = ysq;
    for (let i = 0; i < 3; i++) {
      xnum = (xnum + ERF_A[i]!) * ysq;
      xden = (xden + ERF_B[i]!) * ysq;
    }
    const erf = (x * (xnum + ERF_A[3]!)) / (xden + ERF_B[3]!);
    return 1 - erf;
  }
  if (x <= 4) {
    let xnum = ERF_C[8]! * x;
    let xden = x;
    for (let i = 0; i < 7; i++) {
      xnum = (xnum + ERF_C[i]!) * x;
      xden = (xden + ERF_D[i]!) * x;
    }
    let result = (xnum + ERF_C[7]!) / (xden + ERF_D[7]!);
    const xsq = Math.trunc(x * 16) / 16;
    const del = (x - xsq) * (x + xsq);
    result *= Math.exp(-xsq * xsq) * Math.exp(-del);
    return result;
  }
  if (x >= 26.543) return 0;
  const ysq = 1 / (x * x);
  let xnum = ERF_P[5]! * ysq;
  let xden = ysq;
  for (let i = 0; i < 4; i++) {
    xnum = (xnum + ERF_P[i]!) * ysq;
    xden = (xden + ERF_Q[i]!) * ysq;
  }
  let result = (ysq * (xnum + ERF_P[4]!)) / (xden + ERF_Q[4]!);
  result = (SQRPI - result) / x;
  const xsq = Math.trunc(x * 16) / 16;
  const del = (x - xsq) * (x + xsq);
  result *= Math.exp(-xsq * xsq) * Math.exp(-del);
  return result;
}

/** Complementary error function. */
function erfc(x: number): number {
  return x >= 0 ? erfcPositive(x) : 2 - erfcPositive(-x);
}

/** Standard normal cumulative distribution function. */
export function normCdf(x: number): number {
  if (Number.isNaN(x)) return NaN;
  if (x === Infinity) return 1;
  if (x === -Infinity) return 0;
  return 0.5 * erfc(-x / Math.SQRT2);
}

/** Inverse standard normal CDF (Acklam approximation + one Newton step). */
export function normInv(p: number): number {
  if (Number.isNaN(p)) return NaN;
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  if (p === 0.5) return 0;
  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2,
    -3.066479806614716e1, 2.506628277459239,
  ];
  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1,
    -1.328068155288572e1,
  ];
  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734,
    4.374664141464968, 2.938163982698783,
  ];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
  const lower = 0.02425;
  const upper = 1 - lower;
  let x: number;
  const tail = (q: number): number =>
    (((((c[0]! * q + c[1]!) * q + c[2]!) * q + c[3]!) * q + c[4]!) * q + c[5]!) /
    ((((d[0]! * q + d[1]!) * q + d[2]!) * q + d[3]!) * q + 1);
  if (p < lower) {
    x = tail(Math.sqrt(-2 * Math.log(p)));
  } else if (p <= upper) {
    const q = p - 0.5;
    const r = q * q;
    x =
      ((((((a[0]! * r + a[1]!) * r + a[2]!) * r + a[3]!) * r + a[4]!) * r + a[5]!) * q) /
      (((((b[0]! * r + b[1]!) * r + b[2]!) * r + b[3]!) * r + b[4]!) * r + 1);
  } else {
    x = -tail(Math.sqrt(-2 * Math.log(1 - p)));
  }
  // One Halley refinement step keeps the error below 1e-12.
  const err = normCdf(x) - p;
  const u = err * SQRT_TWO_PI * Math.exp(0.5 * x * x);
  return x - u / (1 + 0.5 * x * u);
}

// ---------------------------------------------------------------------------
// Incomplete beta / Student-t distribution
// ---------------------------------------------------------------------------

function betaContinuedFraction(x: number, a: number, b: number): number {
  const maxIterations = 200;
  const epsilon = 3e-14;
  const fpMin = 1e-300;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < fpMin) d = fpMin;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= maxIterations; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1) < epsilon) break;
  }
  return h;
}

/** Regularized incomplete beta function I_x(a, b). */
export function regularizedBeta(x: number, a: number, b: number): number {
  if (a <= 0 || b <= 0) {
    throw new ConfigValidationError(`Beta parameters must be positive, got a=${a}, b=${b}.`);
  }
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const front = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x),
  );
  if (x < (a + 1) / (a + b + 2)) {
    return (front * betaContinuedFraction(x, a, b)) / a;
  }
  return 1 - (front * betaContinuedFraction(1 - x, b, a)) / b;
}

/** Student-t cumulative distribution function. */
export function tCdf(t: number, df: number): number {
  if (!(df > 0) || !Number.isFinite(df)) {
    throw new ConfigValidationError(`Student-t degrees of freedom must be positive, got ${df}.`);
  }
  if (Number.isNaN(t)) return NaN;
  if (t === Infinity) return 1;
  if (t === -Infinity) return 0;
  const x = df / (df + t * t);
  const ib = regularizedBeta(x, df / 2, 0.5);
  return t >= 0 ? 1 - 0.5 * ib : 0.5 * ib;
}

/** Inverse Student-t CDF via bracketing bisection. */
export function tInv(p: number, df: number): number {
  if (!(df > 0) || !Number.isFinite(df)) {
    throw new ConfigValidationError(`Student-t degrees of freedom must be positive, got ${df}.`);
  }
  if (Number.isNaN(p)) return NaN;
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  if (p === 0.5) return 0;
  if (p < 0.5) return -tInv(1 - p, df);
  let hi = 1;
  while (tCdf(hi, df) < p) hi *= 2;
  let lo = 0;
  for (let i = 0; i < 70; i++) {
    const mid = 0.5 * (lo + hi);
    if (tCdf(mid, df) < p) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

// ---------------------------------------------------------------------------
// Sample statistics and ranks
// ---------------------------------------------------------------------------

/** Population mean of a numeric array. */
export function mean(values: readonly number[]): number {
  let sum = 0;
  for (const value of values) sum += value;
  return sum / values.length;
}

/** Population standard deviation of a numeric array. */
export function populationStd(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const mu = mean(values);
  let sum = 0;
  for (const value of values) {
    const d = value - mu;
    sum += d * d;
  }
  return Math.sqrt(sum / values.length);
}

/**
 * Mid-rank uniform pseudo-observations in (0, 1).
 *
 * Ties receive the average rank so the mapping stays deterministic and
 * strictly inside the open unit interval.
 */
export function midRankUniforms(values: readonly number[]): number[] {
  const n = values.length;
  if (n === 0) {
    throw new ConfigValidationError('Cannot compute ranks of an empty array.');
  }
  const indexed = values.map((value, index) => ({ value, index }));
  indexed.sort((x, y) => x.value - y.value || x.index - y.index);
  const out = new Array<number>(n);
  let start = 0;
  while (start < n) {
    let end = start + 1;
    while (end < n && indexed[end]!.value === indexed[start]!.value) end++;
    // 1-based average rank for positions [start, end - 1] is (start + 1 + end) / 2.
    const averageRank = (start + 1 + end) / 2;
    const u = (averageRank - 0.5) / n;
    for (let k = start; k < end; k++) out[indexed[k]!.index] = u;
    start = end;
  }
  return out;
}

/** Normal scores Φ⁻¹ of mid-rank pseudo-observations. */
export function normalScores(values: readonly number[]): number[] {
  return midRankUniforms(values).map((u) => normInv(u));
}

/** Linear-interpolated empirical quantile (R type 7) of an unsorted sample. */
export function sampleQuantile(values: readonly number[], probability: number): number {
  if (values.length === 0) {
    throw new ConfigValidationError('Cannot compute a quantile of an empty sample.');
  }
  if (!Number.isFinite(probability)) {
    throw new ConfigValidationError(`Quantile probability must be finite, got ${probability}.`);
  }
  if (probability <= 0) return Math.min(...values);
  if (probability >= 1) return Math.max(...values);
  const sorted = [...values].sort((a, b) => a - b);
  const position = (sorted.length - 1) * probability;
  const lower = Math.floor(position);
  const upper = Math.min(sorted.length - 1, lower + 1);
  const fraction = position - lower;
  return sorted[lower]! * (1 - fraction) + sorted[upper]! * fraction;
}
