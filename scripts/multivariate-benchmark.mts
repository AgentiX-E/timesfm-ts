#!/usr/bin/env node
/**
 * Multivariate dependence-layer benchmark suite (run with tsx).
 *
 * Verifies parameter recovery and proper-scoring-rule performance on
 * controlled synthetic data-generating processes (DGPs):
 *
 *   1. Gaussian copula recovery (3 variates, known correlation)
 *   2. Student-t copula recovery (heavy tails, df estimation)
 *   3. VAR(1) cross-variate lead-lag/feedback recovery (BIC lag selection)
 *   4. Joint vs independent forecast quality (energy/variogram scores,
 *      80/90% interval coverage) with horizon AR(1) correlation
 *
 * The script is deterministic and runs without an ONNX model. It exits
 * non-zero when any acceptance check fails.
 *
 * Usage:
 *   pnpm benchmark:multivariate
 *   pnpm exec tsx scripts/multivariate-benchmark.mts --json report.json --md report.md
 */

import fs from 'node:fs';
import path from 'node:path';
import * as mv from '../packages/timesfm-core/src/multivariate/index.ts';
import { normCdf, normInv, tCdf } from '../packages/timesfm-core/src/multivariate/stats.ts';
import { SeededRandom } from '../packages/timesfm-core/src/multivariate/random.ts';

const args = process.argv.slice(2);
function getArg(flag) {
  const index = args.indexOf(flag);
  return index >= 0 && index + 1 < args.length ? args[index + 1] : null;
}
const jsonPath = getArg('--json');
const mdPath = getArg('--md');

const QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
const STD_QUANTILES = QUANTILE_LEVELS.map((level) => normInv(level));

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function cholesky(matrix) {
  const n = matrix.length;
  const lower = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = matrix[i][j];
      for (let k = 0; k < j; k++) sum -= lower[i][k] * lower[j][k];
      if (i === j) lower[i][j] = Math.sqrt(sum);
      else lower[i][j] = sum / lower[j][j];
    }
  }
  return lower;
}

function standardNormalVector(rng, d) {
  const out = new Array(d);
  for (let i = 0; i < d; i++) out[i] = rng.normal();
  return out;
}

function correlatedNormals(rng, lower, d) {
  const g = standardNormalVector(rng, d);
  const out = new Array(d).fill(0);
  for (let i = 0; i < d; i++) {
    let sum = 0;
    for (let j = 0; j <= i; j++) sum += lower[i][j] * g[j];
    out[i] = sum;
  }
  return out;
}

function clipNormalScore(z) {
  return Math.max(-6, Math.min(6, z));
}

/** Marginal forecast matching a standard normal quantile function. */
function standardNormalMarginal(d, horizon) {
  const pointForecast = [];
  const quantileForecast = [];
  for (let i = 0; i < d; i++) {
    pointForecast.push(new Float32Array(horizon));
    const quantiles = [new Float32Array(horizon)];
    for (const value of STD_QUANTILES) {
      const arr = new Float32Array(horizon);
      arr.fill(value);
      quantiles.push(arr);
    }
    quantileForecast.push(quantiles);
  }
  return { pointForecast, quantileForecast };
}

function maxAbsDiffMatrix(a, b) {
  let best = 0;
  for (let i = 0; i < a.length; i++) {
    for (let j = 0; j < a[i].length; j++) {
      best = Math.max(best, Math.abs(a[i][j] - b[i][j]));
    }
  }
  return best;
}

function average(values) {
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

// ---------------------------------------------------------------------------
// Scenario 1: Gaussian copula recovery
// ---------------------------------------------------------------------------

function runGaussianCopulaScenario() {
  const d = 3;
  const trueCorrelation = [
    [1, 0.75, 0.35],
    [0.75, 1, 0.25],
    [0.35, 0.25, 1],
  ];
  const lower = cholesky(trueCorrelation);
  const rng = new SeededRandom(101);
  const nOrigins = 320;
  const horizon = 3;
  const residuals = [];
  for (let o = 0; o < nOrigins; o++) {
    const trajectory = [];
    for (let h = 0; h < horizon; h++) {
      const z = correlatedNormals(rng, lower, d);
      trajectory.push(z.map((value) => clipNormalScore(value)));
    }
    residuals.push(trajectory);
  }
  const model = mv.fitDependenceModel(residuals, {
    temporalModel: 'copula',
    copula: 'auto',
    maxLikelihoodRows: 512,
  });
  const correlationError = maxAbsDiffMatrix(model.correlation, trueCorrelation);
  const horizonRhoError = Math.abs(model.horizonRho);
  const acceptedCopula = model.copula === 'gaussian' || (model.copula === 't' && model.df >= 20);
  const checks = [
    {
      name: 'copula selected (Gaussian or large-df t)',
      value: `${model.copula}${model.df ? `(df=${model.df})` : ''}`,
      passed: acceptedCopula,
    },
    {
      name: 'max correlation error',
      value: correlationError,
      threshold: 0.08,
      passed: correlationError <= 0.08,
    },
    {
      name: '|horizonRho|',
      value: horizonRhoError,
      threshold: 0.12,
      passed: horizonRhoError <= 0.12,
    },
  ];
  return {
    name: 'gaussian-copula-recovery',
    description: '3-variate Gaussian copula with known correlation matrix',
    metrics: {
      nOrigins,
      horizon,
      correlationError,
      horizonRho: model.horizonRho,
      copula: model.copula,
      df: model.df,
      shrinkage: model.diagnostics.shrinkage,
    },
    checks,
    passed: checks.every((check) => check.passed),
  };
}

// ---------------------------------------------------------------------------
// Scenario 2: Student-t copula recovery
// ---------------------------------------------------------------------------

function runStudentTCopulaScenario() {
  const d = 2;
  const trueDf = 4;
  const trueCorrelation = [
    [1, 0.7],
    [0.7, 1],
  ];
  const lower = cholesky(trueCorrelation);
  const rng = new SeededRandom(202);
  const nOrigins = 420;
  const horizon = 2;
  const residuals = [];
  for (let o = 0; o < nOrigins; o++) {
    const trajectory = [];
    for (let h = 0; h < horizon; h++) {
      const z = correlatedNormals(rng, lower, d);
      const scale = Math.sqrt(trueDf / rng.chiSquare(trueDf));
      const row = z.map((value) => {
        const t = value * scale;
        const u = tCdf(t, trueDf);
        return clipNormalScore(normInv(Math.min(1 - 1e-12, Math.max(1e-12, u))));
      });
      trajectory.push(row);
    }
    residuals.push(trajectory);
  }
  const model = mv.fitDependenceModel(residuals, {
    temporalModel: 'copula',
    copula: 'auto',
    dfGrid: [2.5, 3, 4, 5, 6, 8, 12, 20],
    maxLikelihoodRows: 512,
  });
  const checks = [
    { name: 'Student-t copula selected', value: model.copula, passed: model.copula === 't' },
    {
      name: 'estimated df in [2.5, 12]',
      value: model.df,
      threshold: '[2.5, 12]',
      passed: model.df !== null && model.df >= 2.5 && model.df <= 12,
    },
    {
      name: 'OAS shrinkage applied',
      value: model.diagnostics.shrinkage,
      passed:
        model.diagnostics.shrinkage >= 0 &&
        model.correlation.every((row) => row.every(Number.isFinite)),
    },
  ];
  return {
    name: 'student-t-copula-recovery',
    description: `2-variate Student-t copula with true df=${trueDf}`,
    metrics: {
      nOrigins,
      horizon,
      trueDf,
      copula: model.copula,
      estimatedDf: model.df,
      correlation: model.correlation,
    },
    checks,
    passed: checks.every((check) => check.passed),
  };
}

// ---------------------------------------------------------------------------
// Scenario 3: VAR(1) cross-variate feedback recovery
// ---------------------------------------------------------------------------

function runVarScenario() {
  const d = 2;
  const trueCoefficients = [
    [0.55, 0.25],
    [0.15, 0.45],
  ];
  const innovationCorrelation = [
    [1, 0.5],
    [0.5, 1],
  ];
  const lower = cholesky(innovationCorrelation);
  const rng = new SeededRandom(303);
  const nOrigins = 600;
  let previous = [0, 0];
  const residuals = [];
  for (let o = 0; o < nOrigins; o++) {
    const eps = correlatedNormals(rng, lower, d);
    const current = new Array(d);
    for (let i = 0; i < d; i++) {
      let sum = eps[i];
      for (let j = 0; j < d; j++) sum += trueCoefficients[i][j] * previous[j];
      current[i] = sum;
    }
    previous = current;
    residuals.push([current.slice(), [current[0] + 0.1 * eps[1], current[1] - 0.1 * eps[0]]]);
  }
  const model = mv.fitDependenceModel(residuals, {
    temporalModel: 'auto',
    copula: 'auto',
    maxLag: 2,
  });
  const recovered = model.coefficients[0] ?? [
    [0, 0],
    [0, 0],
  ];
  const coefficientError = maxAbsDiffMatrix(recovered, trueCoefficients);
  const checks = [
    { name: 'VAR mode selected', value: model.mode, passed: model.mode === 'var' },
    {
      name: 'lag >= 1 selected',
      value: model.diagnostics.selectedLag,
      passed: model.diagnostics.selectedLag >= 1,
    },
    {
      name: 'spectral radius below retention',
      value: model.diagnostics.spectralRadius,
      threshold: 0.98,
      passed: model.diagnostics.spectralRadius > 0 && model.diagnostics.spectralRadius < 0.98,
    },
    {
      name: 'max coefficient error',
      value: coefficientError,
      threshold: 0.25,
      passed: coefficientError <= 0.25,
    },
  ];
  return {
    name: 'var1-feedback-recovery',
    description: 'Bivariate VAR(1) with cross-variate feedback and correlated innovations',
    metrics: {
      nOrigins,
      mode: model.mode,
      selectedLag: model.diagnostics.selectedLag,
      spectralRadius: model.diagnostics.spectralRadius,
      coefficientError,
      recoveredLag1: recovered,
      innovationStd: model.innovationStd,
    },
    checks,
    passed: checks.every((check) => check.passed),
  };
}

// ---------------------------------------------------------------------------
// Scenario 4: Joint vs independent forecast quality
// ---------------------------------------------------------------------------

function runJointScoringScenario() {
  const d = 2;
  const horizon = 2;
  const trueCorrelation = [
    [1, 0.8],
    [0.8, 1],
  ];
  const trueHorizonRho = 0.5;
  const lower = cholesky(trueCorrelation);
  const rng = new SeededRandom(404);

  const drawTrajectory = () => {
    const trajectory = [];
    const previous = new Array(d).fill(0);
    for (let h = 0; h < horizon; h++) {
      const base = correlatedNormals(rng, lower, d);
      const row = new Array(d);
      for (let i = 0; i < d; i++) {
        const z =
          h === 0
            ? base[i]
            : trueHorizonRho * previous[i] + Math.sqrt(1 - trueHorizonRho ** 2) * base[i];
        previous[i] = z;
        const u = normCdf(z);
        row[i] = clipNormalScore(normInv(Math.min(1 - 1e-12, Math.max(1e-12, u))));
      }
      trajectory.push(row);
    }
    return trajectory;
  };

  const nOrigins = 420;
  const calibrationResiduals = [];
  for (let o = 0; o < nOrigins; o++) calibrationResiduals.push(drawTrajectory());

  const model = mv.fitDependenceModel(calibrationResiduals, {
    temporalModel: 'copula',
    copula: 'gaussian',
  });
  const horizonRhoError = Math.abs(model.horizonRho - trueHorizonRho);
  const marginal = standardNormalMarginal(d, horizon);
  const jointSamples = mv.generateJointSamples(marginal, model, {
    horizon,
    samples: 400,
    seed: 17,
  }).samples;
  const independentModel = {
    ...model,
    correlation: Array.from({ length: d }, (_, i) =>
      Array.from({ length: d }, (_, j) => (i === j ? 1 : 0)),
    ),
    horizonRho: 0,
  };
  const independentSamples = mv.generateJointSamples(marginal, independentModel, {
    horizon,
    samples: 400,
    seed: 17,
  }).samples;

  const nObservations = 120;
  const jointEnergy = [];
  const independentEnergy = [];
  const jointVariogram = [];
  const independentVariogram = [];
  const jointCoverage80 = [];
  const jointCoverage90 = [];
  for (let o = 0; o < nObservations; o++) {
    const trajectory = drawTrajectory();
    const observations = [];
    for (let i = 0; i < d; i++) {
      observations.push(Float32Array.from(trajectory.map((row) => row[i])));
    }
    jointEnergy.push(mv.energyScore(jointSamples, observations));
    independentEnergy.push(mv.energyScore(independentSamples, observations));
    jointVariogram.push(mv.variogramScore(jointSamples, observations));
    independentVariogram.push(mv.variogramScore(independentSamples, observations));
    jointCoverage80.push(mv.intervalCoverage(jointSamples, observations, 0.8));
    jointCoverage90.push(mv.intervalCoverage(jointSamples, observations, 0.9));
  }
  const meanJointEnergy = average(jointEnergy);
  const meanIndependentEnergy = average(independentEnergy);
  const energyImprovement = 1 - meanJointEnergy / meanIndependentEnergy;
  const meanJointVariogram = average(jointVariogram);
  const meanIndependentVariogram = average(independentVariogram);
  const variogramImprovement = 1 - meanJointVariogram / meanIndependentVariogram;
  const coverage80 = average(jointCoverage80);
  const coverage90 = average(jointCoverage90);
  const checks = [
    {
      name: 'horizonRho error',
      value: horizonRhoError,
      threshold: 0.12,
      passed: horizonRhoError <= 0.12,
    },
    {
      name: 'energy score improvement over independent',
      value: energyImprovement,
      threshold: 0.015,
      passed: energyImprovement >= 0.015,
    },
    {
      name: 'variogram score improvement over independent',
      value: variogramImprovement,
      threshold: 0.25,
      passed: variogramImprovement >= 0.25,
    },
    {
      name: 'coverage80 in [0.68, 0.92]',
      value: coverage80,
      passed: coverage80 >= 0.68 && coverage80 <= 0.92,
    },
    {
      name: 'coverage90 in [0.8, 0.97]',
      value: coverage90,
      passed: coverage90 >= 0.8 && coverage90 <= 0.97,
    },
  ];
  return {
    name: 'joint-vs-independent-scoring',
    description: 'Gaussian copula rho=0.8, horizon AR(1) rho=0.5, 120 held-out trajectories',
    metrics: {
      nOrigins,
      trueHorizonRho,
      horizonRho: model.horizonRho,
      horizonRhoError,
      jointEnergyScore: meanJointEnergy,
      independentEnergyScore: meanIndependentEnergy,
      energyImprovement,
      jointVariogramScore: meanJointVariogram,
      independentVariogramScore: meanIndependentVariogram,
      variogramImprovement,
      coverage80,
      coverage90,
      samples: 400,
    },
    checks,
    passed: checks.every((check) => check.passed),
  };
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

const scenarios = [
  runGaussianCopulaScenario(),
  runStudentTCopulaScenario(),
  runVarScenario(),
  runJointScoringScenario(),
];
const allPassed = scenarios.every((scenario) => scenario.passed);

const report = {
  generated_at: new Date().toISOString(),
  suite: 'timesfm-core multivariate synthetic dependence benchmark',
  scenarios,
  summary: {
    total: scenarios.length,
    passed: scenarios.filter((scenario) => scenario.passed).length,
    all_passed: allPassed,
  },
};

console.log('Multivariate dependence benchmark');
for (const scenario of scenarios) {
  console.log(`${scenario.passed ? 'PASS' : 'FAIL'} ${scenario.name} — ${scenario.description}`);
  for (const check of scenario.checks) {
    const valueText =
      typeof check.value === 'number' ? check.value.toFixed(4) : String(check.value);
    const thresholdText = check.threshold !== undefined ? ` (threshold ${check.threshold})` : '';
    console.log(`  ${check.passed ? 'ok' : 'FAIL'} ${check.name}: ${valueText}${thresholdText}`);
  }
}

const markdown = [
  '# Multivariate Dependence Benchmark',
  '',
  `Generated: ${report.generated_at}`,
  '',
  '| Scenario | Status | Key metrics |',
  '| --- | --- | --- |',
  ...scenarios.map((scenario) => {
    const keyMetrics = scenario.checks
      .map(
        (check) =>
          `${check.name}: ${typeof check.value === 'number' ? check.value.toFixed(4) : check.value}`,
      )
      .join('; ');
    return `| ${scenario.name} | ${scenario.passed ? 'PASS' : 'FAIL'} | ${keyMetrics} |`;
  }),
  '',
  allPassed ? 'All acceptance checks passed.' : 'One or more acceptance checks failed.',
  '',
].join('\n');

if (jsonPath) {
  fs.mkdirSync(path.dirname(path.resolve(jsonPath)), { recursive: true });
  fs.writeFileSync(jsonPath, JSON.stringify(report, null, 2));
  console.log(`JSON report written to ${jsonPath}`);
}
if (mdPath) {
  fs.mkdirSync(path.dirname(path.resolve(mdPath)), { recursive: true });
  fs.writeFileSync(mdPath, markdown);
  console.log(`Markdown report written to ${mdPath}`);
}

if (!allPassed) process.exit(1);
