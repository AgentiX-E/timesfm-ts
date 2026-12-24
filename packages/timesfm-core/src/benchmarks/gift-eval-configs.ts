/**
 * Complete GIFT-Eval configuration catalogue (all 97 benchmark configs).
 *
 * The official `dataset_configurations.csv` of the GIFT-Eval repository names
 * each configuration as `<dataset>/<frequency>/<term>` (e.g.
 * `m4_monthly/M/short`) and assigns one of seven domains and a variate count.
 * The `Salesforce/GiftEvalParquet` files use `<dataset>_<frequency>_<term>`
 * directory names (slashes replaced by underscores), which is the identifier
 * stored in the benchmark window JSONL (`config` field).
 *
 * This module embeds the official catalogue so that reporting, domain/term
 * aggregation and dataset preparation never depend on network access or on a
 * short-term subset list.
 */

/** The seven GIFT-Eval benchmark domains. */
export type GiftEvalDomain =
  | 'Econ/Fin'
  | 'Energy'
  | 'Healthcare'
  | 'Nature'
  | 'Sales'
  | 'Transport'
  | 'Web/CloudOps';

/** Evaluation horizon term used by GIFT-Eval. */
export type GiftEvalTerm = 'short' | 'medium' | 'long';

/** Static metadata of one GIFT-Eval configuration. */
export interface GiftEvalConfigInfo {
  /** Parquet configuration identifier (`<dataset>_<frequency>_<term>`). */
  readonly config: string;
  /** GIFT-Eval domain of the dataset. */
  readonly domain: GiftEvalDomain;
  /** Raw sampling frequency token (`5T`, `H`, `D`, `W`, `M`, `Q`, `A`, `10S`, ...). */
  readonly frequency: string;
  /** Horizon term (`short`, `medium`, `long`). */
  readonly term: GiftEvalTerm;
  /** Number of variates in the underlying multivariate dataset. */
  readonly numVariates: number;
}

/** Ordered list of the seven GIFT-Eval domains. */
export const GIFT_EVAL_DOMAINS: readonly GiftEvalDomain[] = [
  'Econ/Fin',
  'Energy',
  'Healthcare',
  'Nature',
  'Sales',
  'Transport',
  'Web/CloudOps',
];

/** Ordered list of the three GIFT-Eval horizon terms. */
export const GIFT_EVAL_TERMS: readonly GiftEvalTerm[] = ['short', 'medium', 'long'];

/** Number of configurations in the official GIFT-Eval benchmark. */
export const GIFT_EVAL_CONFIG_COUNT = 97;

const CONFIG_ROWS: readonly (readonly [string, GiftEvalDomain, string, GiftEvalTerm, number])[] = [
  ['bitbrains_fast_storage_5T_long', 'Web/CloudOps', '5T', 'long', 2],
  ['bitbrains_fast_storage_5T_medium', 'Web/CloudOps', '5T', 'medium', 2],
  ['bitbrains_fast_storage_5T_short', 'Web/CloudOps', '5T', 'short', 2],
  ['bitbrains_fast_storage_H_short', 'Web/CloudOps', 'H', 'short', 2],
  ['bitbrains_rnd_5T_long', 'Web/CloudOps', '5T', 'long', 2],
  ['bitbrains_rnd_5T_medium', 'Web/CloudOps', '5T', 'medium', 2],
  ['bitbrains_rnd_5T_short', 'Web/CloudOps', '5T', 'short', 2],
  ['bitbrains_rnd_H_short', 'Web/CloudOps', 'H', 'short', 2],
  ['bizitobs_application_10S_long', 'Web/CloudOps', '10S', 'long', 2],
  ['bizitobs_application_10S_medium', 'Web/CloudOps', '10S', 'medium', 2],
  ['bizitobs_application_10S_short', 'Web/CloudOps', '10S', 'short', 2],
  ['bizitobs_l2c_5T_long', 'Web/CloudOps', '5T', 'long', 7],
  ['bizitobs_l2c_5T_medium', 'Web/CloudOps', '5T', 'medium', 7],
  ['bizitobs_l2c_5T_short', 'Web/CloudOps', '5T', 'short', 7],
  ['bizitobs_l2c_H_long', 'Web/CloudOps', 'H', 'long', 7],
  ['bizitobs_l2c_H_medium', 'Web/CloudOps', 'H', 'medium', 7],
  ['bizitobs_l2c_H_short', 'Web/CloudOps', 'H', 'short', 7],
  ['bizitobs_service_10S_long', 'Web/CloudOps', '10S', 'long', 2],
  ['bizitobs_service_10S_medium', 'Web/CloudOps', '10S', 'medium', 2],
  ['bizitobs_service_10S_short', 'Web/CloudOps', '10S', 'short', 2],
  ['car_parts_M_short', 'Sales', 'M', 'short', 1],
  ['covid_deaths_D_short', 'Healthcare', 'D', 'short', 1],
  ['electricity_15T_long', 'Energy', '15T', 'long', 1],
  ['electricity_15T_medium', 'Energy', '15T', 'medium', 1],
  ['electricity_15T_short', 'Energy', '15T', 'short', 1],
  ['electricity_D_short', 'Energy', 'D', 'short', 1],
  ['electricity_H_long', 'Energy', 'H', 'long', 1],
  ['electricity_H_medium', 'Energy', 'H', 'medium', 1],
  ['electricity_H_short', 'Energy', 'H', 'short', 1],
  ['electricity_W_short', 'Energy', 'W', 'short', 1],
  ['ett1_15T_long', 'Energy', '15T', 'long', 7],
  ['ett1_15T_medium', 'Energy', '15T', 'medium', 7],
  ['ett1_15T_short', 'Energy', '15T', 'short', 7],
  ['ett1_D_short', 'Energy', 'D', 'short', 7],
  ['ett1_H_long', 'Energy', 'H', 'long', 7],
  ['ett1_H_medium', 'Energy', 'H', 'medium', 7],
  ['ett1_H_short', 'Energy', 'H', 'short', 7],
  ['ett1_W_short', 'Energy', 'W', 'short', 7],
  ['ett2_15T_long', 'Energy', '15T', 'long', 7],
  ['ett2_15T_medium', 'Energy', '15T', 'medium', 7],
  ['ett2_15T_short', 'Energy', '15T', 'short', 7],
  ['ett2_D_short', 'Energy', 'D', 'short', 7],
  ['ett2_H_long', 'Energy', 'H', 'long', 7],
  ['ett2_H_medium', 'Energy', 'H', 'medium', 7],
  ['ett2_H_short', 'Energy', 'H', 'short', 7],
  ['ett2_W_short', 'Energy', 'W', 'short', 7],
  ['hierarchical_sales_D_short', 'Sales', 'D', 'short', 1],
  ['hierarchical_sales_W_short', 'Sales', 'W', 'short', 1],
  ['hospital_M_short', 'Healthcare', 'M', 'short', 1],
  ['jena_weather_10T_long', 'Nature', '10T', 'long', 21],
  ['jena_weather_10T_medium', 'Nature', '10T', 'medium', 21],
  ['jena_weather_10T_short', 'Nature', '10T', 'short', 21],
  ['jena_weather_D_short', 'Nature', 'D', 'short', 21],
  ['jena_weather_H_long', 'Nature', 'H', 'long', 21],
  ['jena_weather_H_medium', 'Nature', 'H', 'medium', 21],
  ['jena_weather_H_short', 'Nature', 'H', 'short', 21],
  ['kdd_cup_2018_D_short', 'Nature', 'D', 'short', 1],
  ['kdd_cup_2018_H_long', 'Nature', 'H', 'long', 1],
  ['kdd_cup_2018_H_medium', 'Nature', 'H', 'medium', 1],
  ['kdd_cup_2018_H_short', 'Nature', 'H', 'short', 1],
  ['loop_seattle_5T_long', 'Transport', '5T', 'long', 1],
  ['loop_seattle_5T_medium', 'Transport', '5T', 'medium', 1],
  ['loop_seattle_5T_short', 'Transport', '5T', 'short', 1],
  ['loop_seattle_D_short', 'Transport', 'D', 'short', 1],
  ['loop_seattle_H_long', 'Transport', 'H', 'long', 1],
  ['loop_seattle_H_medium', 'Transport', 'H', 'medium', 1],
  ['loop_seattle_H_short', 'Transport', 'H', 'short', 1],
  ['m4_daily_D_short', 'Econ/Fin', 'D', 'short', 1],
  ['m4_hourly_H_short', 'Econ/Fin', 'H', 'short', 1],
  ['m4_monthly_M_short', 'Econ/Fin', 'M', 'short', 1],
  ['m4_quarterly_Q_short', 'Econ/Fin', 'Q', 'short', 1],
  ['m4_weekly_W_short', 'Econ/Fin', 'W', 'short', 1],
  ['m4_yearly_A_short', 'Econ/Fin', 'A', 'short', 1],
  ['m_dense_D_short', 'Transport', 'D', 'short', 1],
  ['m_dense_H_long', 'Transport', 'H', 'long', 1],
  ['m_dense_H_medium', 'Transport', 'H', 'medium', 1],
  ['m_dense_H_short', 'Transport', 'H', 'short', 1],
  ['restaurant_D_short', 'Sales', 'D', 'short', 1],
  ['saugeen_D_short', 'Nature', 'D', 'short', 1],
  ['saugeen_M_short', 'Nature', 'M', 'short', 1],
  ['saugeen_W_short', 'Nature', 'W', 'short', 1],
  ['solar_10T_long', 'Energy', '10T', 'long', 1],
  ['solar_10T_medium', 'Energy', '10T', 'medium', 1],
  ['solar_10T_short', 'Energy', '10T', 'short', 1],
  ['solar_D_short', 'Energy', 'D', 'short', 1],
  ['solar_H_long', 'Energy', 'H', 'long', 1],
  ['solar_H_medium', 'Energy', 'H', 'medium', 1],
  ['solar_H_short', 'Energy', 'H', 'short', 1],
  ['solar_W_short', 'Energy', 'W', 'short', 1],
  ['sz_taxi_15T_long', 'Transport', '15T', 'long', 1],
  ['sz_taxi_15T_medium', 'Transport', '15T', 'medium', 1],
  ['sz_taxi_15T_short', 'Transport', '15T', 'short', 1],
  ['sz_taxi_H_short', 'Transport', 'H', 'short', 1],
  ['temperature_rain_D_short', 'Nature', 'D', 'short', 1],
  ['us_births_D_short', 'Healthcare', 'D', 'short', 1],
  ['us_births_M_short', 'Healthcare', 'M', 'short', 1],
  ['us_births_W_short', 'Healthcare', 'W', 'short', 1],
];

/** All 97 GIFT-Eval configurations keyed by their parquet identifier. */
export const GIFT_EVAL_CONFIGS: Readonly<Record<string, GiftEvalConfigInfo>> = Object.freeze(
  Object.fromEntries(
    CONFIG_ROWS.map(([config, domain, frequency, term, numVariates]) => [
      config,
      Object.freeze({ config, domain, frequency, term, numVariates }),
    ]),
  ),
);

/**
 * Convert an official `<dataset>/<frequency>/<term>` configuration name into
 * the parquet identifier used by `Salesforce/GiftEvalParquet` and this
 * library's benchmark JSONL (`/` replaced by `_`).
 */
export function normalizeGiftEvalConfigName(name: string): string {
  return name.trim().replace(/\//g, '_');
}

/**
 * Look up the metadata of a GIFT-Eval configuration.
 *
 * Both the parquet form (`m4_monthly_M_short`) and the official slash form
 * (`m4_monthly/M/short`) are accepted.  Returns `undefined` for unknown
 * configurations so callers can decide whether to reject or to fall back to
 * `Unknown` reporting.
 */
export function giftEvalConfigInfo(config: string): GiftEvalConfigInfo | undefined {
  if (typeof config !== 'string' || config.length === 0) return undefined;
  return GIFT_EVAL_CONFIGS[normalizeGiftEvalConfigName(config)];
}

/** Total variates annotated for one configuration (0 when unknown). */
export function giftEvalVariates(config: string): number {
  return giftEvalConfigInfo(config)?.numVariates ?? 0;
}
