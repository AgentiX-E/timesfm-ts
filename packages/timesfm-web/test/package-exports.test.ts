import { describe, it, expect } from 'vitest';
import * as root from '@agentix-e/timesfm-web';
import * as benchmarks from '../src/benchmarks';

describe('@agentix-e/timesfm-web exports', () => {
  it('re-exports core capabilities alongside the web engine', () => {
    expect(typeof root.TimesFMModel).toBe('function');
    expect(typeof root.TimesFMWebInferenceEngine).toBe('function');
    expect(typeof root.loadModelFromUrl).toBe('function');
    expect(typeof root.checkModelAvailability).toBe('function');
    expect(typeof root.forecastWithCovariates).toBe('function');
    expect(typeof root.reconcileForecast).toBe('function');
    expect(typeof root.forecastJoint).toBe('function');
    expect(typeof root.giftEvalMetrics).toBe('function');
    expect(typeof root.evaluateSuite).toBe('function');
    expect(typeof root.downloadFile).toBe('function');
    expect(typeof root.resolveProxyConfig).toBe('function');
    expect(typeof root.replaceFile).toBe('function');
  });

  it('exposes the benchmarks subpath entry', () => {
    expect(typeof benchmarks.evaluateEpisode).toBe('function');
    expect(typeof benchmarks.loadProbtsEpisodes).toBe('function');
  });
});
