/**
 * Deterministic pseudo-random number generation for joint sampling.
 *
 * Uses a mulberry32 uniform generator with Box-Muller normals and the
 * Marsaglia-Tsang gamma sampler (used for chi-square radial factors in the
 * Student-t copula). Identical seeds always produce identical samples.
 */

import { ConfigValidationError } from '@agentix-e/timesfm-core';

export class SeededRandom {
  private state: number;
  private spareNormal: number | null = null;

  constructor(seed: number) {
    if (!Number.isInteger(seed) || !Number.isFinite(seed)) {
      throw new ConfigValidationError(`PRNG seed must be a finite integer, got ${seed}.`);
    }
    this.state = seed >>> 0;
  }

  /** Next uniform draw in [0, 1). */
  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = this.state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Next standard normal draw (Box-Muller with cache). */
  normal(): number {
    if (this.spareNormal !== null) {
      const value = this.spareNormal;
      this.spareNormal = null;
      return value;
    }
    let u = 0;
    while (u <= Number.EPSILON) u = this.next();
    const v = this.next();
    const radius = Math.sqrt(-2 * Math.log(u));
    this.spareNormal = radius * Math.sin(2 * Math.PI * v);
    return radius * Math.cos(2 * Math.PI * v);
  }

  /** Gamma(shape, scale=1) draw using Marsaglia-Tsang with boost for shape < 1. */
  private gamma(shape: number): number {
    if (shape < 1) {
      const u = Math.max(this.next(), Number.EPSILON);
      return this.gamma(shape + 1) * Math.pow(u, 1 / shape);
    }
    const d = shape - 1 / 3;
    const c = 1 / Math.sqrt(9 * d);
    for (;;) {
      const x = this.normal();
      const base = 1 + c * x;
      if (base <= 0) continue;
      const v = base * base * base;
      const u = this.next();
      if (u < 1 - 0.0331 * x * x * x * x) return d * v;
      if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
    }
  }

  /** Chi-square draw with `df` degrees of freedom. */
  chiSquare(df: number): number {
    if (!Number.isFinite(df) || !(df > 0)) {
      throw new ConfigValidationError(`Chi-square degrees of freedom must be positive, got ${df}.`);
    }
    return 2 * this.gamma(df / 2);
  }
}
