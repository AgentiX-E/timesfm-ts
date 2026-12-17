/**
 * Integration tests for benchmark protocol adapters and runner with the real
 * TimesFM model.
 *
 * Excluded from the unit tier; runs in the integration tier (vitest.config.ts).
 */

import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { TimesFMModel, createForecastConfig } from '@agentix-e/timesfm-core';
import {
  evaluateEpisode,
  evaluateSuite,
  loadFevEpisodes,
  loadGiftEvalEpisodes,
  loadProbtsEpisodes,
  type ProtocolForecaster,
} from '../src/benchmarks/index';
import { getTestModelPath } from './helpers';

const MODEL_PATH = getTestModelPath();
const skipTests = process.env.VITEST_SKIP_ONNX_TESTS === 'true' || !MODEL_PATH;
const describeIf = skipTests ? describe.skip : describe;

const SERIES_LENGTH = 128;
const HISTORY_LENGTH = 120;
const HORIZON = 8;

function buildSeries(): number[][] {
  return [0, 1].map((v) =>
    Array.from({ length: SERIES_LENGTH }, (_, t) => {
      const common = 50 + 10 * Math.sin(t * 0.17) + 4 * Math.cos(t * 0.05) + 0.03 * t;
      return v === 0
        ? common + 1.5 * Math.sin(t * 0.9) + 0.4 * Math.cos(t * 1.7)
        : 0.7 * common + 15 + 1.2 * Math.cos(t * 0.8) + 0.3 * Math.sin(t * 2.1);
    }),
  );
}

describeIf('benchmark protocol runner (integration)', () => {
  let model: TimesFMModel;
  let series: number[][];
  let forecaster: ProtocolForecaster;

  beforeAll(async () => {
    model = await TimesFMModel.fromPretrained({ modelPath: MODEL_PATH! });
    model.compile(
      createForecastConfig({
        maxContext: 256,
        maxHorizon: 64,
        normalizeInputs: true,
        inferIsPositive: false,
        perCoreBatchSize: 2,
      }),
    );
    series = buildSeries();
    forecaster = {
      forecast: (inputs, horizon) => model.forecast(horizon, inputs),
      forecastWithCovariates: (params) => model.forecastWithCovariates(params),
    };
  }, 120000);

  afterAll(async () => {
    if (model) await model.dispose();
  });

  it('evaluates fev, GIFT-Eval and ProbTS episodes end to end', async () => {
    const records = [{ item_id: 'series-1', target: series[0], cov: series[1] }];
    const episodes = loadFevEpisodes(records, {
      horizon: HORIZON,
      cutoffs: [HISTORY_LENGTH],
      frequency: 'H',
    });
    expect(episodes).toHaveLength(1);
    const result = await evaluateEpisode(episodes[0]!, forecaster, {
      samples: 80,
      seed: 13,
      calibration: {
        origins: 3,
        stride: 6,
        minContext: 64,
        fit: { temporalModel: 'copula', copula: 'gaussian' },
      },
    });
    expect(result.episodeId).toBe('series-1@120');
    expect(result.provenance.calibratedOrigins).toBe(3);
    expect(Number.isFinite(result.metrics.energyScore)).toBe(true);
    expect(Number.isFinite(result.metrics.variogramScore)).toBe(true);
    expect(Number.isFinite(result.metrics.fev.MASE)).toBe(true);
    expect(Number.isFinite(result.metrics.gift['MSE[mean]'])).toBe(true);
    expect(Number.isFinite(result.metrics.probts.CRPS)).toBe(true);
    expect(result.metrics.coverage80).toBeGreaterThanOrEqual(0);

    const giftEpisodes = loadGiftEvalEpisodes([{ item_id: 'g1', freq: 'H', target: series }], {
      horizon: HORIZON,
      cutoffs: [HISTORY_LENGTH],
    });
    const giftResult = await evaluateEpisode(giftEpisodes[0]!, forecaster, {
      samples: 60,
      seed: 21,
      calibration: {
        origins: 2,
        stride: 6,
        minContext: 64,
        fit: { temporalModel: 'copula', copula: 'gaussian' },
      },
    });
    expect(giftResult.benchmark).toBe('gift-eval');
    expect(Number.isFinite(giftResult.metrics.gift.MSIS)).toBe(true);

    const probtsEpisodes = loadProbtsEpisodes([
      {
        id: 'p1',
        context: series.map((values) => values.slice(0, HISTORY_LENGTH)),
        future: series.map((values) => values.slice(HISTORY_LENGTH, HISTORY_LENGTH + HORIZON)),
        freq: 'H',
      },
    ]);
    const probtsResult = await evaluateEpisode(probtsEpisodes[0]!, forecaster, {
      samples: 60,
      seed: 33,
      calibration: {
        origins: 2,
        stride: 6,
        minContext: 64,
        fit: { temporalModel: 'copula', copula: 'gaussian' },
      },
    });
    expect(probtsResult.benchmark).toBe('probts');
    expect(Number.isFinite(probtsResult.metrics.probts['CRPS-Sum'])).toBe(true);
  }, 120000);

  it('evaluates a suite with bootstrap summaries', async () => {
    const episodes = [
      ...loadFevEpisodes([{ item_id: 's1', target: series[0] }], {
        horizon: HORIZON,
        cutoffs: [HISTORY_LENGTH],
        frequency: 'H',
      }),
      ...loadGiftEvalEpisodes([{ item_id: 's2', freq: 'H', target: series[1] }], {
        horizon: HORIZON,
        cutoffs: [HISTORY_LENGTH],
      }),
    ];
    const suite = await evaluateSuite(episodes, forecaster, {
      samples: 50,
      seed: 5,
      calibration: {
        origins: 2,
        stride: 6,
        minContext: 64,
        fit: { temporalModel: 'copula', copula: 'gaussian' },
      },
      bootstrap: { resamples: 100, confidence: 0.9, seed: 9 },
    });
    expect(suite.episodes).toHaveLength(2);
    expect(suite.summary.energyScore?.n).toBe(2);
    expect(suite.summary.energyScore!.lower).toBeLessThanOrEqual(suite.summary.energyScore!.upper);
  }, 120000);

  it('routes known-future covariates through XReg', async () => {
    const episode = loadFevEpisodes([{ item_id: 'cov', target: series[0], promo: series[1] }], {
      horizon: HORIZON,
      cutoffs: [HISTORY_LENGTH],
      frequency: 'H',
      known_dynamic_columns: ['promo'],
    })[0]!;
    const result = await evaluateEpisode(episode, forecaster, {
      samples: 50,
      seed: 17,
      calibration: {
        origins: 2,
        stride: 6,
        minContext: 64,
        fit: { temporalModel: 'copula', copula: 'gaussian' },
      },
    });
    expect(Number.isFinite(result.metrics.energyScore)).toBe(true);
  }, 120000);
});
