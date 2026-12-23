import { describe, it, expect } from 'vitest';
import {
  DEFAULT_WALL_CLOCK_FIELDS,
  MAX_DETERMINISTIC_DIGITS,
  canonicalizeValue,
  forecastFingerprint,
  roundDeterministic,
  roundForecastOutput,
  serializeForecast,
  validateRoundDigits,
  ConfigValidationError,
} from '@agentix-e/timesfm-core';
import type { ForecastOutput } from '@agentix-e/timesfm-core';

function makeOutput(): ForecastOutput {
  return {
    pointForecast: [new Float32Array([1.1234567, -0.0000001, -0])],
    quantileForecast: [
      [new Float32Array([1.2345678, 2.3456789]), new Float32Array([0.0000004, -0.0000004])],
    ],
    backcast: [new Float32Array([9.87654321, -1.23456789])],
  };
}

describe('validateRoundDigits', () => {
  it('returns null for undefined and null', () => {
    expect(validateRoundDigits(undefined)).toBeNull();
    expect(validateRoundDigits(null)).toBeNull();
  });

  it('accepts integers in [0, MAX_DETERMINISTIC_DIGITS]', () => {
    expect(validateRoundDigits(0)).toBe(0);
    expect(validateRoundDigits(6)).toBe(6);
    expect(validateRoundDigits(MAX_DETERMINISTIC_DIGITS)).toBe(MAX_DETERMINISTIC_DIGITS);
  });

  it('rejects negative, fractional, oversized and non-finite values', () => {
    for (const bad of [-1, 1.5, MAX_DETERMINISTIC_DIGITS + 1, NaN, Infinity]) {
      expect(() => validateRoundDigits(bad)).toThrow(ConfigValidationError);
      expect(() => validateRoundDigits(bad)).toThrow(/roundDigits must be an integer/);
    }
  });
});

describe('roundDeterministic', () => {
  it('rounds to the requested precision', () => {
    expect(roundDeterministic(1.23456, 2)).toBe(1.23);
    expect(roundDeterministic(1.235, 2)).toBe(1.24);
    expect(roundDeterministic(123.4, 0)).toBe(123);
  });

  it('normalises negative zero to positive zero', () => {
    expect(Object.is(roundDeterministic(-0, 3), 0)).toBe(true);
    expect(Object.is(roundDeterministic(0, 3), 0)).toBe(true);
    const rounded = roundDeterministic(-0.0000001, 6);
    expect(Object.is(rounded, 0)).toBe(true);
  });

  it('returns non-finite values unchanged', () => {
    expect(Number.isNaN(roundDeterministic(NaN, 2))).toBe(true);
    expect(roundDeterministic(Infinity, 2)).toBe(Infinity);
    expect(roundDeterministic(-Infinity, 2)).toBe(-Infinity);
  });

  it('returns values whose scaled form overflows unchanged', () => {
    expect(roundDeterministic(1e308, 12)).toBe(1e308);
  });

  it('validates digits', () => {
    expect(() => roundDeterministic(1, 13)).toThrow(ConfigValidationError);
  });
});

describe('roundForecastOutput', () => {
  it('returns the input unchanged when rounding is disabled', () => {
    const out = makeOutput();
    expect(roundForecastOutput(out, null)).toBe(out);
  });

  it('rounds point, quantile, backcast and xreg series without mutating input', () => {
    const out = makeOutput() as ForecastOutput & { xregOutputs?: Float32Array[] };
    out.xregOutputs = [new Float32Array([3.14159265, -0.0000004])];
    out.pointForecast[0]![0] = 1.1234567;

    const rounded = roundForecastOutput(out, 3) as ForecastOutput & {
      xregOutputs?: Float32Array[];
    };
    const point = Array.from(rounded.pointForecast[0]!);
    expect(point[0]).toBeCloseTo(1.123, 5);
    expect(point[1]).toBe(0);
    expect(point[2]).toBe(0);
    const q0 = Array.from(rounded.quantileForecast[0]![0]!);
    expect(q0[0]).toBeCloseTo(1.235, 5);
    expect(q0[1]).toBeCloseTo(2.346, 5);
    expect(Array.from(rounded.quantileForecast[0]![1]!)).toEqual([0, 0]);
    const backcast = Array.from(rounded.backcast![0]!);
    expect(backcast[0]).toBeCloseTo(9.877, 5);
    expect(backcast[1]).toBeCloseTo(-1.235, 5);
    const xreg = Array.from(rounded.xregOutputs![0]!);
    expect(xreg[0]).toBeCloseTo(3.142, 5);
    expect(xreg[1]).toBe(0);

    // Input must remain untouched.
    expect(out.pointForecast[0]![0]).toBeCloseTo(1.1234567, 5);
    expect(out.xregOutputs![0]![0]).toBeCloseTo(3.14159265, 5);
  });

  it('omits backcast and xregOutputs when absent', () => {
    const out: ForecastOutput = {
      pointForecast: [new Float32Array([1.2345])],
      quantileForecast: [[new Float32Array([1.2345])]],
    };
    const rounded = roundForecastOutput(out, 2);
    expect('backcast' in rounded).toBe(false);
    expect('xregOutputs' in rounded).toBe(false);
  });
});

describe('canonicalizeValue', () => {
  it('normalises primitives and special values', () => {
    expect(canonicalizeValue(null)).toBeNull();
    expect(canonicalizeValue(undefined)).toBeUndefined();
    expect(canonicalizeValue(-0)).toBe(0);
    expect(canonicalizeValue('x')).toBe('x');
    expect(canonicalizeValue(true)).toBe(true);
    const date = new Date('2024-01-02T03:04:05.000Z');
    expect(canonicalizeValue(date)).toBe('2024-01-02T03:04:05.000Z');
    // Unsupported values are dropped (undefined => omitted from JSON).
    expect(canonicalizeValue(() => 1)).toBeUndefined();
  });

  it('rounds numeric values when roundDigits is provided', () => {
    expect(canonicalizeValue(1.23456, { roundDigits: 2 })).toBe(1.23);
    expect(canonicalizeValue(NaN, { roundDigits: 2 })).toBeNaN();
  });

  it('converts typed arrays and arrays recursively', () => {
    const result = canonicalizeValue(
      {
        values: new Float32Array([1.23456, -0]),
        nested: [new Int16Array([1, 2]), 'a'],
      },
      { roundDigits: 2 },
    );
    expect(result).toEqual({ nested: [[1, 2], 'a'], values: [1.23, 0] });
  });

  it('sorts object keys and drops undefined properties', () => {
    const result = canonicalizeValue({ b: 2, a: 1, c: undefined });
    expect(result).toEqual({ a: 1, b: 2 });
    expect(Object.keys(result as Record<string, unknown>)).toEqual(['a', 'b']);
  });

  it('excludes wall-clock fields by default', () => {
    const result = canonicalizeValue({
      value: 1,
      predictedAt: '2024-01-01',
      generatedAt: '2024-01-01',
      createdAt: '2024-01-01',
      updatedAt: '2024-01-01',
      timestamp: '2024-01-01',
      serverTime: '2024-01-01',
    }) as Record<string, unknown>;
    expect(result).toEqual({ value: 1 });
    for (const field of DEFAULT_WALL_CLOCK_FIELDS) {
      expect(field in result).toBe(false);
    }
  });

  it('can keep wall-clock fields or customise the excluded list', () => {
    const kept = canonicalizeValue(
      { value: 1, predictedAt: 'now' },
      { excludeWallClock: false },
    ) as Record<string, unknown>;
    expect(kept.predictedAt).toBe('now');

    const custom = canonicalizeValue(
      { value: 1, predictedAt: 'now', secret: 'x' },
      { wallClockFields: ['secret'] },
    ) as Record<string, unknown>;
    expect(custom).toEqual({ predictedAt: 'now', value: 1 });
  });

  it('drops extraExcludedFields alongside defaults', () => {
    const result = canonicalizeValue(
      { value: 1, predictedAt: 'now', debug: true },
      { extraExcludedFields: ['debug'] },
    ) as Record<string, unknown>;
    expect(result).toEqual({ value: 1 });
  });
});

describe('serializeForecast', () => {
  it('produces canonical JSON with sorted keys and plain arrays', () => {
    const output = makeOutput() as ForecastOutput & Record<string, unknown>;
    output.predictedAt = '2024-01-01';
    output.extra = { b: 2, a: 1 };
    const json = serializeForecast(output, { roundDigits: 2 });
    const parsed = JSON.parse(json);
    expect(parsed).not.toHaveProperty('predictedAt');
    expect(parsed.extra).toEqual({ a: 1, b: 2 });
    expect(parsed.pointForecast).toEqual([[1.12, 0, 0]]);
    expect(Object.keys(parsed)).toEqual(['backcast', 'extra', 'pointForecast', 'quantileForecast']);
    // Repeated calls are byte-identical.
    expect(serializeForecast(output, { roundDigits: 2 })).toBe(json);
  });

  it('defaults to no rounding and preserves distinct values', () => {
    const output = makeOutput() as ForecastOutput & Record<string, unknown>;
    const parsed = JSON.parse(serializeForecast(output));
    expect(parsed.pointForecast[0][0]).toBeCloseTo(1.1234567, 7);
  });
});

describe('forecastFingerprint', () => {
  it('returns a stable 8-char hex fingerprint', () => {
    const a = makeOutput() as ForecastOutput & Record<string, unknown>;
    const b = makeOutput() as ForecastOutput & Record<string, unknown>;
    b.predictedAt = 'different-time';
    const fp = forecastFingerprint(a, { roundDigits: 4 });
    expect(fp).toMatch(/^[0-9a-f]{8}$/);
    expect(forecastFingerprint(b, { roundDigits: 4 })).toBe(fp);
  });

  it('changes when forecast values change', () => {
    const a = makeOutput() as ForecastOutput & Record<string, unknown>;
    const b = makeOutput() as ForecastOutput & Record<string, unknown>;
    b.pointForecast[0]![0] = 42;
    expect(forecastFingerprint(a)).not.toBe(forecastFingerprint(b));
  });
});
