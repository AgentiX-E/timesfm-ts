import { describe, it, expect } from 'vitest';
import { fitDependenceModel } from '../src/multivariate/calibration';
import {
  deserializeDependenceModel,
  serializeDependenceModel,
  validateDependenceModel,
} from '../src/multivariate/validate';
import type { DependenceModel } from '../src/multivariate/types';

function baseModel(): DependenceModel {
  const residuals: number[][][] = [];
  for (let o = 0; o < 30; o++) {
    residuals.push([
      [Math.sin(o * 0.6), Math.cos(o * 0.4)],
      [Math.cos(o * 0.5), Math.sin(o * 0.7)],
    ]);
  }
  return fitDependenceModel(residuals, { temporalModel: 'copula', copula: 'gaussian' });
}

function clone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

describe('validateDependenceModel', () => {
  const base = baseModel();

  it('round-trips through serialization', () => {
    const json = serializeDependenceModel(base);
    const parsed = deserializeDependenceModel(json);
    expect(parsed).toEqual(base);
  });

  it('rejects invalid JSON', () => {
    expect(() => deserializeDependenceModel('{not json')).toThrow(/Invalid dependence model JSON/);
    expect(() => deserializeDependenceModel('null')).toThrow(/JSON object/);
  });

  it('rejects invalid top-level metadata', () => {
    expect(() => validateDependenceModel(null)).toThrow(/JSON object/);
    expect(() => validateDependenceModel([])).toThrow(/JSON object/);
    const cases: Array<(m: any) => void> = [
      (m) => (m.version = 2),
      (m) => (m.nVariates = 0),
      (m) => (m.nVariates = 1.5),
      (m) => (m.horizon = 0),
      (m) => (m.mode = 'other'),
      (m) => (m.copula = 'clayton'),
      (m) => (m.df = 'bad'),
      (m) => (m.df = 0),
      (m) => {
        m.mode = 'var';
        m.copula = 't';
        m.df = 5;
      },
      (m) => {
        m.mode = 'var';
        m.df = 5;
      },
      (m) => (m.df = 5),
      (m) => {
        m.copula = 't';
        m.df = null;
      },
    ];
    for (const mutate of cases) {
      const model = clone(base);
      mutate(model);
      expect(() => validateDependenceModel(model)).toThrow();
    }
  });

  it('rejects malformed correlation matrices', () => {
    const cases: Array<(m: any) => void> = [
      (m) => (m.correlation = 'bad'),
      (m) => (m.correlation = [[1, 0]]),
      (m) =>
        (m.correlation = [
          [1, 0, 0],
          [0, 1, 0],
        ]),
      (m) => (m.correlation = [[1, 0], [0]]),
      (m) =>
        (m.correlation = [
          [1, NaN],
          [NaN, 1],
        ]),
      (m) =>
        (m.correlation = [
          [1, 0.2],
          [0.3, 1],
        ]),
      (m) =>
        (m.correlation = [
          [2, 0],
          [0, 1],
        ]),
      (m) =>
        (m.correlation = [
          [1, 2],
          [2, 1],
        ]),
    ];
    for (const mutate of cases) {
      const model = clone(base);
      mutate(model);
      expect(() => validateDependenceModel(model)).toThrow();
    }
  });

  it('rejects malformed coefficients', () => {
    const cases: Array<(m: any) => void> = [
      (m) => (m.coefficients = 'bad'),
      (m) => (m.coefficients = [[[0.1]]]),
      (m) =>
        (m.coefficients = [
          [
            [0.1, 0],
            [0, 1],
          ],
        ]),
      (m) => (m.coefficients = [[0.1]]),
      (m) =>
        (m.coefficients = [
          [
            [0.1, 0],
            [0, 1],
          ],
        ]),
      (m) =>
        (m.coefficients = [
          [
            [0.1, NaN],
            [0, 1],
          ],
        ]),
    ];
    for (const mutate of cases) {
      const model = clone(base);
      mutate(model);
      expect(() => validateDependenceModel(model)).toThrow();
    }
    const varModel: any = clone(base);
    varModel.mode = 'var';
    varModel.coefficients = [];
    expect(() => validateDependenceModel(varModel)).toThrow(/at least one lag/);
    varModel.coefficients = [
      [
        [0.5, 0],
        [0, 0.5],
      ],
    ];
    expect(() => validateDependenceModel(varModel)).not.toThrow();
  });

  it('rejects malformed VAR coefficient entries in var mode', () => {
    const varBase: any = clone(base);
    varBase.mode = 'var';
    varBase.df = null;
    varBase.coefficients = [
      [
        [0.5, 0],
        [0, 0.5],
      ],
    ];
    const cases: Array<unknown> = [
      [0.5],
      [],
      [[0.5]],
      [[0.5, 0]],
      [[[0.1, 0], 5]],
      [[[0.1, 0], [0]]],
      [
        [
          [NaN, 0],
          [0, 0.5],
        ],
      ],
    ];
    for (const coefficients of cases) {
      const model: any = clone(varBase);
      model.coefficients = coefficients;
      expect(() => validateDependenceModel(model)).toThrow();
    }
  });

  it('rejects malformed vectors, horizonRho and diagnostics', () => {
    const cases: Array<(m: any) => void> = [
      (m) => (m.innovationStd = [1]),
      (m) => (m.innovationStd = [1, NaN]),
      (m) => (m.innovationStd = [-1, 1]),
      (m) => (m.scales = [1]),
      (m) => (m.scales = [1, Infinity]),
      (m) => (m.scales = [-1, 1]),
      (m) => (m.horizonRho = 1),
      (m) => (m.horizonRho = NaN),
      (m) => (m.diagnostics = null),
      (m) => (m.diagnostics.nOrigins = 0),
      (m) => (m.diagnostics.nHorizon = 0),
      (m) => (m.diagnostics.nVariates = 3),
      (m) => (m.diagnostics.shrinkage = NaN),
      (m) => (m.diagnostics.selectedLag = -1),
      (m) => (m.diagnostics.selectedLag = 1.5),
      (m) => (m.diagnostics.spectralRadius = -1),
      (m) => (m.diagnostics.spectralRadius = NaN),
      (m) => (m.diagnostics.bicVar = 'x'),
      (m) => (m.diagnostics.copulaLogLik = 'x'),
      (m) => (m.diagnostics.df = 0),
    ];
    for (const mutate of cases) {
      const model = clone(base);
      mutate(model);
      expect(() => validateDependenceModel(model), String(mutate)).toThrow();
    }
  });

  it('accepts a valid Student-t model and null diagnostics fields', () => {
    const model: any = clone(base);
    model.copula = 't';
    model.df = 5;
    model.diagnostics.df = 5;
    model.diagnostics.copulaLogLik = null;
    model.diagnostics.bicVar = null;
    expect(() => validateDependenceModel(model)).not.toThrow();
  });
});
