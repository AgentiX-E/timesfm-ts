import { describe, it, expect } from 'vitest';
import { SUMMARY_EXTRACTORS, evaluateEpisode, evaluateSuite } from '../src/benchmarks/runner';
import type {
  CanonicalEpisode,
  EpisodeCovariate,
  ProtocolForecaster,
} from '../src/benchmarks/types';
import { ConfigValidationError } from '../src/errors';
import type { CovariateForecastParams, ForecastOutput } from '../src/types';

function valueAt(variate: number, t: number): number {
  return (
    20 +
    variate * 7 +
    3 * Math.sin(t * 0.45 + variate * 0.7) +
    0.05 * t +
    0.4 * Math.cos(t * 1.3 + variate)
  );
}

function buildSeries(length: number, variates = 2): number[][] {
  return Array.from({ length: variates }, (_, v) =>
    Array.from({ length }, (_, t) => valueAt(v, t)),
  );
}

function makeEpisode(overrides: Partial<CanonicalEpisode> = {}): CanonicalEpisode {
  const historyLength = overrides.history?.[0]?.length ?? 24;
  const horizon = overrides.horizon ?? 2;
  const variates = overrides.variates ?? ['a', 'b'];
  const history = overrides.history ?? buildSeries(historyLength, variates.length);
  const future =
    overrides.future ??
    variates.map((_, v) =>
      Array.from({ length: horizon }, (_, h) => valueAt(v, historyLength + h)),
    );
  return {
    id: 'ep-1',
    benchmark: 'fev-bench',
    frequency: 'D',
    seasonality: 4,
    horizon,
    variates,
    history,
    future,
    metadata: { source: 'test' },
    ...overrides,
    ...(overrides.history ? { history } : {}),
    ...(overrides.future ? { future } : {}),
  };
}

function forecastOutput(inputs: Float32Array[], horizon: number): ForecastOutput {
  return {
    pointForecast: inputs.map((series) => {
      const last = series[series.length - 1] ?? 0;
      const previous = series[series.length - 2] ?? last;
      const drift = (last - previous) * 0.5;
      return Float32Array.from({ length: horizon }, (_, h) => last + drift * (h + 1));
    }),
    quantileForecast: inputs.map((series) => {
      const last = series[series.length - 1] ?? 0;
      const paths: Float32Array[] = [];
      for (let q = 0; q < 10; q++) {
        const offset = q === 0 ? 0 : (q / 10 - 0.5) * 4;
        paths.push(Float32Array.from({ length: horizon }, (_, h) => last + h * 0.1 + offset));
      }
      return paths;
    }),
  };
}

interface RecordingForecaster extends ProtocolForecaster {
  calls: number;
  covariateCalls: CovariateForecastParams[];
}

function makeForecaster(options: { withCovariates?: boolean } = {}): RecordingForecaster {
  const forecaster: RecordingForecaster = {
    calls: 0,
    covariateCalls: [],
    async forecast(inputs, horizon) {
      forecaster.calls += 1;
      return forecastOutput(inputs, horizon);
    },
  };
  if (options.withCovariates !== false) {
    forecaster.forecastWithCovariates = async (params) => {
      forecaster.covariateCalls.push(params);
      return {
        ...forecastOutput(params.inputs, params.horizon ?? 2),
        xregOutputs: params.inputs.map(() => new Float32Array(params.horizon ?? 2)),
      };
    };
  }
  return forecaster;
}

function makeCovariates(episode: CanonicalEpisode): EpisodeCovariate[] {
  const d = episode.variates.length;
  const historyLength = episode.history[0]!.length;
  return [
    {
      name: 'promo',
      history: Array.from({ length: d }, (_, v) =>
        Array.from({ length: historyLength }, (_, t) => (t + v) % 2),
      ),
      future: Array.from({ length: d }, (_, v) =>
        Array.from({ length: episode.horizon }, (_, h) => (h + v) % 2),
      ),
    },
  ];
}

describe('evaluateEpisode', () => {
  it('runs the full protocol with default settings', async () => {
    const episode = makeEpisode();
    const forecaster = makeForecaster();
    const result = await evaluateEpisode(episode, forecaster);
    expect(result.episodeId).toBe('ep-1');
    expect(result.benchmark).toBe('fev-bench');
    expect(result.horizon).toBe(2);
    expect(result.variates).toEqual(['a', 'b']);
    expect(result.provenance).toEqual({ samples: 200, seed: 42, calibratedOrigins: 8 });
    expect(['var', 'copula']).toContain(result.dependence.mode);
    expect(['gaussian', 't']).toContain(result.dependence.copula);
    if (result.dependence.copula === 't') {
      expect(result.dependence.df).not.toBeNull();
    } else {
      expect(result.dependence.df).toBeNull();
    }
    expect(Number.isFinite(result.dependence.selectedLag)).toBe(true);
    expect(Number.isFinite(result.dependence.spectralRadius)).toBe(true);

    const { metrics } = result;
    for (const key of [
      'energyScore',
      'variogramScore',
      'mae',
      'coverage80',
      'coverage90',
    ] as const) {
      expect(Number.isFinite(metrics[key])).toBe(true);
    }
    expect(metrics.coverage80).toBeGreaterThanOrEqual(0);
    expect(metrics.coverage80).toBeLessThanOrEqual(1);
    expect(metrics.coverage90).toBeGreaterThanOrEqual(0);
    expect(metrics.coverage90).toBeLessThanOrEqual(1);
    expect(Number.isFinite(metrics.fev.MASE)).toBe(true);
    expect(Number.isFinite(metrics.fev.SQL)).toBe(true);
    expect(Number.isFinite(metrics.fev.MQL)).toBe(true);
    expect(Number.isFinite(metrics.gift['MSE[mean]'])).toBe(true);
    expect(Number.isFinite(metrics.gift['MASE[0.5]'])).toBe(true);
    expect(Number.isFinite(metrics.gift.MSIS)).toBe(true);
    expect(Number.isFinite(metrics.gift['ND[0.5]'])).toBe(true);
    expect(Number.isFinite(metrics.probts.CRPS)).toBe(true);
    expect(Number.isFinite(metrics.probts['ND-Sum'])).toBe(true);
    expect(Number.isFinite(metrics.probts['CRPS-Sum'])).toBe(true);
    expect(Number.isFinite(metrics.probts.MASE)).toBe(true);
    expect(metrics.aggregate.weights).toEqual([1, 1]);
    expect(metrics.aggregate.mae).toBeGreaterThanOrEqual(0);
    expect(metrics.aggregate.coverage80).toBeGreaterThanOrEqual(0);
    expect(metrics.aggregate.coverage90).toBeGreaterThanOrEqual(0);
    expect(forecaster.calls).toBeGreaterThan(0);
  });

  it('is deterministic for a fixed seed and honours runner options', async () => {
    const episode = makeEpisode();
    const first = await evaluateEpisode(episode, makeForecaster(), {
      samples: 60,
      seed: 7,
      aggregateWeights: [0.5, 1.5],
      calibration: {
        origins: 4,
        stride: 2,
        minContext: 8,
        fit: { temporalModel: 'copula', copula: 'gaussian' },
      },
    });
    const second = await evaluateEpisode(episode, makeForecaster(), {
      samples: 60,
      seed: 7,
      aggregateWeights: [0.5, 1.5],
      calibration: {
        origins: 4,
        stride: 2,
        minContext: 8,
        fit: { temporalModel: 'copula', copula: 'gaussian' },
      },
    });
    expect(first.provenance).toEqual({ samples: 60, seed: 7, calibratedOrigins: 4 });
    expect(first.metrics.aggregate.weights).toEqual([0.5, 1.5]);
    expect(second).toEqual(first);
  });

  it('accepts partial calibration overrides', async () => {
    const episode = makeEpisode();
    const strideOnly = await evaluateEpisode(episode, makeForecaster(), {
      samples: 40,
      calibration: { stride: 2 },
    });
    expect(strideOnly.provenance.calibratedOrigins).toBe(8);

    const fitOnly = await evaluateEpisode(episode, makeForecaster(), {
      samples: 40,
      calibration: { fit: { copula: 'gaussian', temporalModel: 'copula' } },
    });
    expect(fitOnly.provenance.calibratedOrigins).toBeGreaterThan(0);

    const originsOnly = await evaluateEpisode(episode, makeForecaster(), {
      samples: 40,
      calibration: { origins: 3 },
    });
    expect(originsOnly.provenance.calibratedOrigins).toBe(3);

    const minContextOnly = await evaluateEpisode(episode, makeForecaster(), {
      samples: 40,
      calibration: { minContext: 6 },
    });
    expect(minContextOnly.provenance.calibratedOrigins).toBeGreaterThan(0);
  });

  it('rejects invalid runner and calibration options', async () => {
    const episode = makeEpisode();
    await expect(evaluateEpisode(episode, makeForecaster(), { samples: 0 })).rejects.toThrow(
      /samples must be a positive integer/,
    );
    await expect(
      evaluateEpisode(episode, makeForecaster(), { calibration: { stride: 0 } }),
    ).rejects.toThrow(/calibration.stride/);
    await expect(
      evaluateEpisode(episode, makeForecaster(), { aggregateWeights: [1] }),
    ).rejects.toThrow(/aggregateWeights must have length 2/);
    await expect(
      evaluateEpisode(episode, makeForecaster(), {
        aggregateWeights: [1, Number.NaN],
      }),
    ).rejects.toThrow(/aggregateWeights must contain finite numbers/);
    const shortEpisode = makeEpisode({
      history: buildSeries(6),
      future: buildSeries(8).map((s) => s.slice(6, 8)),
    });
    await expect(evaluateEpisode(shortEpisode, makeForecaster())).rejects.toThrow(
      /insufficient history/,
    );
    await expect(
      evaluateEpisode(episode, makeForecaster(), {
        calibration: { origins: 8, minContext: 20 },
      }),
    ).rejects.toThrow(/Not enough history/);
  });

  it('forwards covariates to forecastWithCovariates', async () => {
    const base = makeEpisode();
    const episode = makeEpisode({ covariates: makeCovariates(base) });
    const forecaster = makeForecaster({ withCovariates: true });
    const result = await evaluateEpisode(episode, forecaster, {
      samples: 40,
      calibration: { origins: 3, minContext: 8 },
    });
    expect(forecaster.covariateCalls).toHaveLength(1);
    const params = forecaster.covariateCalls[0]!;
    expect(params.horizon).toBe(2);
    expect(params.inputs).toHaveLength(2);
    expect(params.dynamicNumericalCovariates?.promo).toHaveLength(2);
    expect(params.dynamicNumericalCovariates?.promo?.[0]).toHaveLength(26);
    expect(Array.from(params.dynamicNumericalCovariates!.promo![0]!.slice(24, 26))).toEqual([0, 1]);
    expect(Number.isFinite(result.metrics.energyScore)).toBe(true);
  });

  it('validates covariates against the episode and forecaster', async () => {
    const base = makeEpisode();
    const noCovariateSupport = makeForecaster({ withCovariates: false });
    await expect(
      evaluateEpisode(makeEpisode({ covariates: makeCovariates(base) }), noCovariateSupport, {
        samples: 40,
        calibration: { origins: 3, minContext: 8 },
      }),
    ).rejects.toThrow(/does not implement forecastWithCovariates/);

    const episodeWithBadVariates = makeEpisode({
      covariates: [
        {
          name: 'promo',
          history: [[0, 1]],
          future: [
            [0, 1],
            [0, 1],
          ],
        },
      ],
    });
    await expect(
      evaluateEpisode(episodeWithBadVariates, makeForecaster(), {
        samples: 40,
        calibration: { origins: 3, minContext: 8 },
      }),
    ).rejects.toThrow(/covariate "promo" must align with 2 variates/);

    const badHistory = makeCovariates(base);
    badHistory[0]!.history = [[0], [1]];
    await expect(
      evaluateEpisode(makeEpisode({ covariates: badHistory }), makeForecaster(), {
        samples: 40,
        calibration: { origins: 3, minContext: 8 },
      }),
    ).rejects.toThrow(/history length must match series history/);

    const badFuture = makeCovariates(base);
    badFuture[0]!.future = [[0], [1]];
    await expect(
      evaluateEpisode(makeEpisode({ covariates: badFuture }), makeForecaster(), {
        samples: 40,
        calibration: { origins: 3, minContext: 8 },
      }),
    ).rejects.toThrow(/future length must equal horizon/);
  });
});

describe('evaluateSuite', () => {
  it('aggregates suite metrics with bootstrap intervals', async () => {
    const episodes = [
      makeEpisode({ id: 'ep-a' }),
      makeEpisode({ id: 'ep-b', benchmark: 'gift-eval' }),
    ];
    const suite = await evaluateSuite(episodes, makeForecaster(), {
      samples: 50,
      bootstrap: { resamples: 100, confidence: 0.9, seed: 5 },
    });
    expect(suite.episodes).toHaveLength(2);
    expect(Object.keys(suite.summary).sort()).toEqual(Object.keys(SUMMARY_EXTRACTORS).sort());
    for (const entry of Object.values(suite.summary)) {
      expect(entry.n).toBe(2);
      expect(entry.lower).toBeLessThanOrEqual(entry.upper);
      expect(entry.mean).toBeGreaterThanOrEqual(entry.lower);
      expect(entry.mean).toBeLessThanOrEqual(entry.upper);
    }
    const repeat = await evaluateSuite(episodes, makeForecaster(), {
      samples: 50,
      bootstrap: { resamples: 100, confidence: 0.9, seed: 5 },
    });
    expect(repeat.summary).toEqual(suite.summary);
  });

  it('omits metrics that are undefined for some episodes', async () => {
    const longSeason = makeEpisode({
      id: 'seasonal-nan',
      history: buildSeries(24),
      future: buildSeries(26).map((s) => s.slice(24)),
      seasonality: 30,
      covariates: undefined,
    });
    const suite = await evaluateSuite([longSeason], makeForecaster(), {
      samples: 30,
      calibration: { origins: 3, minContext: 8 },
    });
    expect(suite.summary['fev.MASE']).toBeUndefined();
    expect(suite.summary['fev.SQL']).toBeUndefined();
    expect(suite.summary['gift.MASE[0.5]']).toBeUndefined();
    expect(suite.summary['gift.MSIS']).toBeUndefined();
    expect(suite.summary['fev.MQL']).toBeDefined();
    expect(suite.summary.energyScore).toBeDefined();
  });

  it('rejects an empty suite', async () => {
    await expect(evaluateSuite([], makeForecaster())).rejects.toThrow(ConfigValidationError);
    await expect(
      evaluateSuite([] as unknown as CanonicalEpisode[], makeForecaster()),
    ).rejects.toThrow(/at least one canonical episode/);
  });
});
