import { describe, it, expect } from 'vitest';
import { SeededRandom } from '../src/multivariate/random';

describe('SeededRandom', () => {
  it('validates the seed', () => {
    expect(() => new SeededRandom(1.5)).toThrow(/integer/);
    expect(() => new SeededRandom(NaN)).toThrow(/integer/);
    expect(() => new SeededRandom(Infinity)).toThrow(/integer/);
    expect(new SeededRandom(0).next()).toBeGreaterThanOrEqual(0);
  });

  it('is deterministic for the same seed', () => {
    const a = new SeededRandom(123);
    const b = new SeededRandom(123);
    const seqA = Array.from({ length: 5 }, () => a.next());
    const seqB = Array.from({ length: 5 }, () => b.next());
    expect(seqA).toEqual(seqB);
    for (const value of seqA) {
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThan(1);
    }
    expect(seqA).not.toEqual(Array.from({ length: 5 }, () => new SeededRandom(124).next()));
  });

  it('produces standard normal draws with cached spare', () => {
    const rng = new SeededRandom(7);
    const draws = Array.from({ length: 2000 }, () => rng.normal());
    const mean = draws.reduce((a, b) => a + b, 0) / draws.length;
    const variance = draws.reduce((a, b) => a + (b - mean) * (b - mean), 0) / draws.length;
    expect(Math.abs(mean)).toBeLessThan(0.1);
    expect(variance).toBeGreaterThan(0.8);
    expect(variance).toBeLessThan(1.2);
  });

  it('skips zero uniform draws in Box-Muller', () => {
    class ZeroThenHalf extends SeededRandom {
      private calls = 0;
      override next(): number {
        this.calls++;
        return this.calls === 1 ? 0 : 0.5;
      }
    }
    const rng = new ZeroThenHalf(1);
    const value = rng.normal();
    expect(Number.isFinite(value)).toBe(true);
  });

  it('validates chi-square degrees of freedom', () => {
    const rng = new SeededRandom(1);
    expect(() => rng.chiSquare(0)).toThrow(/positive/);
    expect(() => rng.chiSquare(NaN)).toThrow(/positive/);
    expect(() => rng.chiSquare(Infinity)).toThrow(/positive/);
  });

  it('samples chi-square with fractional and integer degrees of freedom', () => {
    const rng = new SeededRandom(99);
    const draws = Array.from({ length: 4000 }, () => rng.chiSquare(3.5));
    const avg = draws.reduce((a, b) => a + b, 0) / draws.length;
    expect(avg).toBeGreaterThan(3.1);
    expect(avg).toBeLessThan(3.9);
    for (const value of draws) expect(value).toBeGreaterThan(0);
  });

  it('covers gamma rejection branches with forced draws', () => {
    class Forced extends SeededRandom {
      private normalIndex = 0;
      private uniformIndex = 0;
      constructor(
        private readonly normals: number[],
        private readonly uniforms: number[],
      ) {
        super(1);
      }
      override normal(): number {
        return this.normals[Math.min(this.normalIndex++, this.normals.length - 1)]!;
      }
      override next(): number {
        return this.uniforms[Math.min(this.uniformIndex++, this.uniforms.length - 1)]!;
      }
    }
    // base <= 0 rejection then acceptance.
    const rejectNegative = new Forced([-10, 0], [0.5]);
    expect(rejectNegative.chiSquare(2)).toBeGreaterThan(0);
    // Log-step rejection then acceptance.
    const rejectLog = new Forced([3, 0], [0.95, 0.5]);
    expect(rejectLog.chiSquare(2)).toBeGreaterThan(0);
  });

  it('samples chi-square for degrees of freedom below two (gamma shape < 1)', () => {
    const rng = new SeededRandom(321);
    const draws = Array.from({ length: 4000 }, () => rng.chiSquare(1));
    const avg = draws.reduce((a, b) => a + b, 0) / draws.length;
    expect(avg).toBeGreaterThan(0.92);
    expect(avg).toBeLessThan(1.08);
    for (const value of draws) {
      expect(value).toBeGreaterThan(0);
      expect(Number.isFinite(value)).toBe(true);
    }
  });
});
