/**
 * Exogenous covariates (XReg) extension for TimesFM.
 *
 * Enables forecast_with_covariates() with support for:
 *   - Dynamic numerical covariates
 *   - Dynamic categorical covariates
 *   - Static numerical covariates
 *   - Static categorical covariates
 *
 * Two modes:
 *   - "xreg + timesfm": Fit covariates → forecast residuals → combine.
 *   - "timesfm + xreg": Forecast → fit covariates on residuals → combine.
 *
 * Also available as the `@agentix-e/timesfm-core/xreg` subpath and
 * re-exported from the `@agentix-e/timesfm-node` / `@agentix-e/timesfm-web`
 * entry points.
 *
 * @module timesfm-core/xreg
 */

export { forecastWithCovariates } from './xreg-engine.js';
export { OneHotEncoder } from './one-hot-encoder.js';
export type { OneHotEncoderState } from './one-hot-encoder.js';
export type {
  Category,
  CovariateForecastOutput,
  CovariateForecastParams,
  XRegMode,
} from '../types.js';
