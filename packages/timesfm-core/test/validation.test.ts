import { describe, it, expect } from 'vitest';
import {
  MIN_CONTEXT_LENGTH,
  RECOMMENDED_CONTEXT_LENGTH,
  RECOMMENDED_MIN_CONTEXT_PER_HORIZON,
  assertForecastable,
  forecastValidationError,
  validateForecastRequest,
  ConfigValidationError,
  HorizonExceededError,
  InvalidContextError,
  InvalidHorizonError,
} from '@agentix-e/timesfm-core';

const series = (length: number): number[] => new Array<number>(length).fill(1);

describe('validation constants', () => {
  it('expose documented defaults', () => {
    expect(MIN_CONTEXT_LENGTH).toBe(1);
    expect(RECOMMENDED_CONTEXT_LENGTH).toBe(32);
    expect(RECOMMENDED_MIN_CONTEXT_PER_HORIZON).toBe(4);
  });
});

describe('validateForecastRequest', () => {
  it('accepts a valid request with defaults', () => {
    expect(validateForecastRequest({ horizon: 4, inputs: [series(1)] })).toEqual([]);
  });

  it('does not throw on non-array inputs and reports them', () => {
    const issues = validateForecastRequest({
      horizon: 1,
      inputs: null as unknown as number[][],
    });
    expect(issues).toHaveLength(1);
    expect(issues[0]).toMatchObject({ code: 'ERR_CONTEXT_INVALID' });

    const emptyIssues = validateForecastRequest({ horizon: 1, inputs: [] });
    expect(emptyIssues[0]!.message).toMatch(/at least one series/);
  });

  it('rejects invalid horizons with a stable code', () => {
    for (const horizon of [0, -1, 1.5, NaN, Infinity, '2' as unknown as number]) {
      const issues = validateForecastRequest({ horizon, inputs: [series(10)] });
      expect(issues[0]).toMatchObject({ code: 'ERR_HORIZON_INVALID' });
    }
  });

  it('reports horizon exceeding maxHorizon', () => {
    const issues = validateForecastRequest(
      { horizon: 10, inputs: [series(10)] },
      { maxHorizon: 5 },
    );
    expect(issues).toHaveLength(1);
    expect(issues[0]).toMatchObject({ code: 'ERR_HORIZON_EXCEEDED' });
    expect(issues[0]!.message).toMatch(/exceeds maxHorizon 5/);
  });

  it('accepts a horizon equal to maxHorizon', () => {
    expect(
      validateForecastRequest({ horizon: 5, inputs: [series(10)] }, { maxHorizon: 5 }),
    ).toEqual([]);
  });

  it('reports malformed and too-short series', () => {
    const issues = validateForecastRequest(
      {
        horizon: 1,
        inputs: [
          null as unknown as number[],
          undefined as unknown as number[],
          {} as unknown as number[],
          series(1),
          series(5),
        ],
      },
      { minContextLength: 4 },
    );
    expect(issues.map((i) => i.seriesIndex)).toEqual([0, 1, 2, 3]);
    expect(issues[3]!.message).toMatch(/length 1; minimum required context length is 4/);
  });

  it('rejects non-integer series length', () => {
    const issues = validateForecastRequest({
      horizon: 1,
      inputs: [{ length: 1.5 } as unknown as number[]],
    });
    expect(issues[0]).toMatchObject({ code: 'ERR_CONTEXT_INVALID', seriesIndex: 0 });
  });

  it('enforces minContextPerHorizon across all series', () => {
    const issues = validateForecastRequest(
      { horizon: 4, inputs: [series(16), series(12)] },
      { minContextPerHorizon: 4 },
    );
    expect(issues).toHaveLength(1);
    expect(issues[0]).toMatchObject({ code: 'ERR_CONTEXT_INVALID', seriesIndex: 1 });
    expect(issues[0]!.message).toMatch(/requires context length >= 16/);
  });

  it('skips the context-per-horizon check when horizon is invalid', () => {
    const issues = validateForecastRequest(
      { horizon: 0, inputs: [series(1)] },
      { minContextPerHorizon: 4, minContextLength: 1 },
    );
    expect(issues).toHaveLength(1);
    expect(issues[0]!.code).toBe('ERR_HORIZON_INVALID');
  });

  it('collects multiple issues at once', () => {
    const issues = validateForecastRequest(
      { horizon: 10, inputs: [series(1), series(2)] },
      { maxHorizon: 5, minContextPerHorizon: 1, minContextLength: 1 },
    );
    expect(issues).toHaveLength(3);
    expect(issues[0]!.code).toBe('ERR_HORIZON_EXCEEDED');
  });

  it('validates option values', () => {
    const req = { horizon: 1, inputs: [series(4)] };
    for (const minContextLength of [0, -1, 1.5, NaN]) {
      expect(() => validateForecastRequest(req, { minContextLength })).toThrow(
        ConfigValidationError,
      );
    }
    for (const minContextPerHorizon of [-1, NaN, Infinity]) {
      expect(() => validateForecastRequest(req, { minContextPerHorizon })).toThrow(
        ConfigValidationError,
      );
    }
    for (const maxHorizon of [0, -2, NaN, Infinity]) {
      expect(() => validateForecastRequest(req, { maxHorizon })).toThrow(ConfigValidationError);
    }
  });
});

describe('forecastValidationError', () => {
  it('maps codes to typed errors', () => {
    expect(forecastValidationError({ code: 'ERR_HORIZON_INVALID', message: 'bad' })).toBeInstanceOf(
      InvalidHorizonError,
    );
    expect(
      forecastValidationError({ code: 'ERR_HORIZON_EXCEEDED', message: 'high' }),
    ).toBeInstanceOf(HorizonExceededError);
    expect(
      forecastValidationError({ code: 'ERR_CONTEXT_INVALID', message: 'short' }),
    ).toBeInstanceOf(InvalidContextError);
  });
});

describe('assertForecastable', () => {
  it('passes for a valid request', () => {
    expect(() =>
      assertForecastable({ horizon: 2, inputs: [series(8)] }, { minContextPerHorizon: 4 }),
    ).not.toThrow();
  });

  it('throws the first issue as its typed error', () => {
    expect(() => assertForecastable({ horizon: 0, inputs: [series(4)] })).toThrow(
      InvalidHorizonError,
    );
    expect(() =>
      assertForecastable({ horizon: 4, inputs: [series(4)] }, { maxHorizon: 2 }),
    ).toThrow(HorizonExceededError);
    expect(() =>
      assertForecastable(
        { horizon: 4, inputs: [series(2)] },
        {
          minContextPerHorizon: 1,
        },
      ),
    ).toThrow(InvalidContextError);
  });

  it('propagates option validation errors', () => {
    expect(() =>
      assertForecastable({ horizon: 1, inputs: [series(4)] }, { minContextLength: 0 }),
    ).toThrow(ConfigValidationError);
  });
});
