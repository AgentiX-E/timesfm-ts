import { describe, it, expect } from 'vitest';
import { fitDependenceModel } from '../src/multivariate/calibration';
import type { ResidualTensor } from '../src/multivariate/types';

function constantResiduals(
  nOrigins: number,
  horizon: number,
  nVariates: number,
  fill = 0,
): ResidualTensor {
  const out: number[][][] = [];
  for (let o = 0; o < nOrigins; o++) {
    const origin: number[][] = [];
    for (let h = 0; h < horizon; h++) {
      origin.push(new Array<number>(nVariates).fill(fill));
    }
    out.push(origin);
  }
  return out;
}

function arResiduals(nOrigins: number, horizon: number): ResidualTensor {
  const out: ResidualTensor = [];
  const states = [0.3, -0.2];
  for (let o = 0; o < nOrigins; o++) {
    // Deterministic pseudo-noise.
    const noise0 = Math.sin(o * 1.7) * 0.6;
    const noise1 = Math.cos(o * 2.3) * 0.5;
    states[0] = 0.8 * states[0]! + noise0;
    states[1] = 0.25 * states[0]! + 0.6 * states[1]! + noise1;
    const origin: number[][] = [];
    for (let h = 0; h < horizon; h++) {
      origin.push([
        states[0]! + Math.sin((o + h) * 0.7) * 0.2,
        states[1]! + Math.cos((o + h) * 0.9) * 0.2,
      ]);
    }
    out.push(origin);
  }
  return out;
}

describe('fitDependenceModel', () => {
  it('validates residual tensor shape and finiteness', () => {
    expect(() => fitDependenceModel(null as unknown as ResidualTensor)).toThrow(
      /at least two origins/,
    );
    expect(() => fitDependenceModel([])).toThrow(/at least two origins/);
    expect(() => fitDependenceModel([[]])).toThrow(/at least one horizon/);
    expect(() =>
      fitDependenceModel([
        [[], []],
        [[], []],
      ]),
    ).toThrow(/one variate/);
    expect(() => fitDependenceModel([[[1]], []] as unknown as ResidualTensor)).toThrow(
      /horizon steps/,
    );
    expect(() => fitDependenceModel([[[1, 2]], [[1]]] as unknown as ResidualTensor)).toThrow(
      /must have 2 variates/,
    );
    expect(() => fitDependenceModel([[[1, 2]], [[NaN, 2]]])).toThrow(/non-finite/);
    expect(() => fitDependenceModel([[[1]], [[1]]], { temporalModel: 'bogus' as 'auto' })).toThrow(
      /temporalModel/,
    );
  });

  it('validates fit options', () => {
    const residuals = constantResiduals(4, 2, 2);
    expect(() => fitDependenceModel(residuals, { copula: 'bogus' as 'auto' })).toThrow(
      /Unknown copula/,
    );
    expect(() => fitDependenceModel(residuals, { maxLag: -1 })).toThrow(/maxLag/);
    expect(() => fitDependenceModel(residuals, { maxLag: 1.5 })).toThrow(/maxLag/);
    expect(() => fitDependenceModel(residuals, { ridge: -1 })).toThrow(/ridge/);
    expect(() => fitDependenceModel(residuals, { varianceRetention: 0 })).toThrow(
      /varianceRetention/,
    );
    expect(() => fitDependenceModel(residuals, { varianceRetention: 2 })).toThrow(
      /varianceRetention/,
    );
    expect(() => fitDependenceModel(residuals, { df: 0 })).toThrow(/df/);
    expect(() => fitDependenceModel(residuals, { dfGrid: [] })).toThrow(/dfGrid/);
    expect(() => fitDependenceModel(residuals, { maxLikelihoodRows: 0 })).toThrow(
      /maxLikelihoodRows/,
    );
  });

  it('fits a Gaussian copula model when forced to copula mode', () => {
    const residuals = arResiduals(40, 3);
    const model = fitDependenceModel(residuals, {
      temporalModel: 'copula',
      copula: 'gaussian',
    });
    expect(model.mode).toBe('copula');
    expect(model.copula).toBe('gaussian');
    expect(model.df).toBeNull();
    expect(model.coefficients).toEqual([]);
    expect(model.correlation.length).toBe(2);
    expect(model.correlation[0]![0]).toBe(1);
    expect(Math.abs(model.correlation[0]![1]!)).toBeLessThanOrEqual(1);
    expect(model.horizonRho).toBeGreaterThanOrEqual(-0.99);
    expect(model.horizonRho).toBeLessThanOrEqual(0.99);
    expect(model.diagnostics.nOrigins).toBe(40);
    expect(model.diagnostics.nHorizon).toBe(3);
    expect(model.diagnostics.selectedLag).toBe(0);
    expect(model.diagnostics.spectralRadius).toBe(0);
    expect(model.diagnostics.copulaLogLik).toBeTypeOf('number');
    expect(model.diagnostics.bicVar).toBeNull();
    expect(model.scales.length).toBe(2);
    expect(model.innovationStd).toEqual([0, 0]);
  });

  it('fits a Student-t copula with explicit and estimated degrees of freedom', () => {
    const residuals = arResiduals(30, 2);
    const explicit = fitDependenceModel(residuals, {
      temporalModel: 'copula',
      copula: 't',
      df: 4,
    });
    expect(explicit.copula).toBe('t');
    expect(explicit.df).toBe(4);
    expect(explicit.diagnostics.df).toBe(4);

    const estimated = fitDependenceModel(residuals, {
      temporalModel: 'copula',
      copula: 't',
      dfGrid: [3, 5, 10],
      maxLikelihoodRows: 16,
    });
    expect(estimated.copula).toBe('t');
    expect([3, 5, 10]).toContain(estimated.df);
  });

  it('selects VAR mode when BIC favors temporal lags', () => {
    const residuals = arResiduals(120, 3);
    const model = fitDependenceModel(residuals, {
      temporalModel: 'auto',
      copula: 'auto',
      maxLag: 2,
    });
    expect(model.mode).toBe('var');
    expect(model.copula).toBe('gaussian');
    expect(model.df).toBeNull();
    expect(model.coefficients.length).toBeGreaterThanOrEqual(1);
    expect(model.innovationStd.length).toBe(2);
    expect(model.horizonRho).toBe(0);
    expect(model.diagnostics.selectedLag).toBeGreaterThanOrEqual(1);
    expect(model.diagnostics.spectralRadius).toBeGreaterThan(0);
    expect(model.diagnostics.copulaLogLik).toBeNull();
    expect(model.diagnostics.bicVar).toBeTypeOf('number');
  });

  it('honors an explicit Student-t request in auto mode by using copula mode', () => {
    const residuals = arResiduals(80, 2);
    const model = fitDependenceModel(residuals, {
      temporalModel: 'auto',
      copula: 't',
      df: 6,
    });
    expect(model.mode).toBe('copula');
    expect(model.copula).toBe('t');
    expect(model.df).toBe(6);
  });

  it('throws for invalid forced VAR configurations', () => {
    const constant = constantResiduals(12, 2, 2, 0.5);
    // Constant residuals: VAR coefficient fit yields zero lag.
    expect(() => fitDependenceModel(constant, { temporalModel: 'var', maxLag: 1 })).toThrow(
      /requires sufficient observations/,
    );
    const residuals = arResiduals(60, 2);
    expect(() =>
      fitDependenceModel(residuals, { temporalModel: 'var', copula: 't', df: 5 }),
    ).toThrow(/Student-t copula cannot be combined/);
  });

  it('handles constant residuals, single-horizon tensors and zero scales', () => {
    const constant = constantResiduals(6, 1, 2, 0);
    const model = fitDependenceModel(constant, { temporalModel: 'copula', copula: 'gaussian' });
    expect(model.horizon).toBe(1);
    expect(model.horizonRho).toBe(0);
    expect(model.scales).toEqual([0, 0]);
    expect(model.correlation).toEqual([
      [1, 0],
      [0, 1],
    ]);
    expect(model.diagnostics.shrinkage).toBe(1);
  });

  it('handles a single variate', () => {
    const residuals: ResidualTensor = [];
    for (let o = 0; o < 10; o++) {
      residuals.push([[Math.sin(o * 0.5)], [Math.cos(o * 0.3)]]);
    }
    const model = fitDependenceModel(residuals, { temporalModel: 'copula' });
    expect(model.nVariates).toBe(1);
    expect(model.correlation).toEqual([[1]]);
    expect(model.coefficients).toEqual([]);
  });
});
