import { describe, it, expect } from 'vitest';
import * as root from '@agentix-e/timesfm-node';
import * as benchmarks from '../src/benchmarks';

describe('@agentix-e/timesfm-node exports', () => {
  it('re-exports core capabilities and node backends from the root entry', () => {
    expect(typeof root.TimesFMModel).toBe('function');
    expect(typeof root.TimesFMNodeEngine).toBe('function');
    expect(typeof root.createDefaultEngine).toBe('function');
    expect(typeof root.forecastWithCovariates).toBe('function');
    expect(typeof root.OneHotEncoder).toBe('function');
    expect(typeof root.reconcileForecast).toBe('function');
    expect(typeof root.forecastJoint).toBe('function');
    expect(typeof root.calibrateDependence).toBe('function');
    expect(typeof root.fitDependenceModel).toBe('function');
    expect(typeof root.Chronos2Forecaster).toBe('function');
    expect(typeof root.Chronos3Forecaster).toBe('function');
    expect(typeof root.createChronos3Forecaster).toBe('function');
    expect(typeof root.loadChronos3Session).toBe('function');
    expect(typeof root.downloadChronos2Model).toBe('function');
    expect(typeof root.defaultChronos2ModelPath).toBe('function');
    expect(root.CHRONOS2_GITHUB_RELEASE_URL).toContain('chronos2-latest');
    expect(root.CHRONOS2_HUGGINGFACE_URL).toContain('huggingface.co');
    expect(typeof root.downloadFile).toBe('function');
    expect(typeof root.resolveProxyConfig).toBe('function');
    expect(typeof root.replaceFile).toBe('function');
    expect(typeof root.verifyFileIntegrity).toBe('function');
    expect(typeof root.fevMetrics).toBe('function');
    expect(typeof root.evaluateEpisode).toBe('function');
  });

  it('exposes the benchmarks subpath entry', () => {
    expect(typeof benchmarks.fevMetrics).toBe('function');
    expect(typeof benchmarks.evaluateSuite).toBe('function');
    expect(typeof benchmarks.loadFevEpisodes).toBe('function');
    expect(typeof benchmarks.probtsCombinedMetrics).toBe('function');
  });
});
