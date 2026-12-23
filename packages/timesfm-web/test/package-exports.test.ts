import { describe, it, expect } from 'vitest';
import * as root from '@agentix-e/timesfm-web';
import * as benchmarks from '../src/benchmarks';

describe('@agentix-e/timesfm-web exports', () => {
  it('re-exports browser-safe core capabilities alongside the web engine', () => {
    expect(typeof root.TimesFMModel).toBe('function');
    expect(typeof root.TimesFMWebInferenceEngine).toBe('function');
    expect(typeof root.loadModelFromUrl).toBe('function');
    expect(typeof root.checkModelAvailability).toBe('function');
    expect(typeof root.createChronos2Forecaster).toBe('function');
    expect(typeof root.createChronos3Forecaster).toBe('function');
    expect(typeof root.loadWebOnnxSession).toBe('function');
    expect(typeof root.configureOrtWebWasm).toBe('function');
    expect(typeof root.Chronos2Forecaster).toBe('function');
    expect(typeof root.Chronos3Forecaster).toBe('function');
    expect(typeof root.forecastWithCovariates).toBe('function');
    expect(typeof root.reconcileForecast).toBe('function');
    expect(typeof root.forecastJoint).toBe('function');
    expect(typeof root.giftEvalMetrics).toBe('function');
    expect(typeof root.evaluateSuite).toBe('function');
    expect(typeof root.scoreGiftEvalWindow).toBe('function');
    // Node-only downloader/proxy APIs must stay out of the browser bundle.
    expect(root.downloadFile).toBeUndefined();
    expect(root.resolveProxyConfig).toBeUndefined();
    expect(root.replaceFile).toBeUndefined();
  });

  it('exposes the benchmarks subpath entry', () => {
    expect(typeof benchmarks.evaluateEpisode).toBe('function');
    expect(typeof benchmarks.loadProbtsEpisodes).toBe('function');
  });
});
