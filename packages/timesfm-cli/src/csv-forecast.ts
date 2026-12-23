/**
 * CSV forecasting engine for the TimesFM CLI.
 *
 * Reads a CSV file, extracts time series, runs TimesFM forecasts,
 * and outputs results as CSV or JSON.
 *
 * @module csv-forecast
 */

import * as fs from 'node:fs';
import { parse } from 'csv-parse/sync';
import { stringify } from 'csv-stringify/sync';
import { TimesFMModel, createForecastConfig, stripTrailingNaNs } from '@agentix-e/timesfm-core';

// ---------------------------------------------------------------------------
// Logger interface
// ---------------------------------------------------------------------------

/**
 * Progress logger for CSV forecasting operations.
 *
 * Inject a custom implementation to capture progress events
 * for logging pipelines or to suppress output in quiet mode.
 * Defaults to `console.error` when omitted.
 */
export interface CSVForecastLogger {
  info(msg: string): void;
  error(msg: string): void;
}

function defaultLog(msg: string): void {
  console.error(msg);
}

const defaultLogger: CSVForecastLogger = {
  info: defaultLog,
  error: defaultLog,
};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface CSVForecastOptions {
  inputPath: string;
  horizon: number;
  modelPath: string;
  dateCol: string;
  valueCols?: string[];
  outputPath?: string;
  outputFormat: 'csv' | 'json';
  maxContext: number;
  normalizeInputs: boolean;
  forceFlipInvariance: boolean;
  inferIsPositive: boolean;
  fixQuantileCrossing: boolean;
  useContinuousQuantileHead: boolean;
  /** Optional progress logger (defaults to console.error). */
  logger?: CSVForecastLogger;
  /** Forecasting backend: TimesFM 2.5 (default) or Chronos-3. */
  backend?: 'timesfm' | 'chronos3';
  /** Chronos-3 trend differencing (default false; official predict_df enables it for daily data). */
  trendDifferencing?: boolean;
}

interface ParsedCSV {
  dates: string[];
  series: Map<string, Float32Array>;
}

// ---------------------------------------------------------------------------
// CSV parsing
// ---------------------------------------------------------------------------

/** Size above which parseCSVData warns about synchronous reads (> 100 MiB). */
const LARGE_CSV_WARNING_BYTES = 100 * 1024 * 1024;

/**
 * Emit a warning when a CSV file exceeds the safe synchronous-read size.
 */
export function warnIfLargeCSV(sizeBytes: number): void {
  if (sizeBytes > LARGE_CSV_WARNING_BYTES) {
    console.warn(
      `Warning: CSV file is ${(sizeBytes / 1024 / 1024).toFixed(0)} MB — ` +
        `reading large files synchronously may block the event loop. ` +
        `Consider splitting the file into smaller chunks.`,
    );
  }
}

export function parseCSVData(filePath: string, dateCol: string, valueCols?: string[]): ParsedCSV {
  const stat = fs.statSync(filePath);
  warnIfLargeCSV(stat.size);
  const raw = fs.readFileSync(filePath, 'utf-8');
  const records: Record<string, string>[] = parse(raw, {
    columns: true,
    skip_empty_lines: true,
    trim: true,
  });

  if (records.length === 0) {
    throw new Error(`Empty CSV file: ${filePath}`);
  }

  // Identify columns
  const allCols = Object.keys(records[0]!);
  const numericCols = valueCols ?? allCols.filter((c) => c !== dateCol);

  // Extract dates
  const dates = records.map((r) => r[dateCol] ?? '');

  // Extract series
  const series = new Map<string, Float32Array>();
  for (const col of numericCols) {
    const values: number[] = [];
    for (const record of records) {
      const v = parseFloat(record[col]!);
      values.push(Number.isFinite(v) ? v : NaN);
    }
    series.set(col, removeTrailingNaN(new Float32Array(values)));
  }

  return { dates, series };
}

/**
 * Remove trailing NaN values from a Float32Array.
 *
 * Export is kept for backward compatibility. Internally delegates
 * to @agentix-e/timesfm-core's stripTrailingNaNs for consistency.
 */
export function removeTrailingNaN(arr: Float32Array): Float32Array {
  return stripTrailingNaNs(arr);
}

// ---------------------------------------------------------------------------
// Main forecast function
// ---------------------------------------------------------------------------

export async function csvForecast(options: CSVForecastOptions): Promise<void> {
  const log = options.logger ?? defaultLogger;
  const backend = options.backend ?? 'timesfm';
  if (backend !== 'timesfm' && backend !== 'chronos3') {
    throw new Error(`Unsupported backend "${String(backend)}" (expected "timesfm" or "chronos3").`);
  }

  // Parse input
  const { series } = parseCSVData(options.inputPath, options.dateCol, options.valueCols);

  log.info(`Loaded ${series.size} series from ${options.inputPath}`);

  const inputList: Float32Array[] = [];
  const seriesNames: string[] = [];

  for (const [name, data] of series) {
    inputList.push(data);
    seriesNames.push(name);
  }

  const writeResult = (result: {
    pointForecast: Float32Array[];
    quantileForecast: Float32Array[][];
  }): void => {
    if (options.outputFormat === 'json') {
      outputJSON(result, seriesNames, options, log);
    } else {
      outputCSV(result, seriesNames, options, log);
    }
  };

  if (backend === 'chronos3') {
    const { createChronos3Forecaster } = await import('@agentix-e/timesfm-node');
    const forecaster = await createChronos3Forecaster(options.modelPath, {
      maxContext: options.maxContext,
      trendDifferencing: options.trendDifferencing ?? false,
    });
    try {
      log.info(
        `Forecasting ${inputList.length} series for ${options.horizon} steps with Chronos-3...`,
      );
      const result = await forecaster.forecast({
        targets: inputList,
        horizon: options.horizon,
      });
      writeResult(result);
    } finally {
      await forecaster.dispose();
    }
    log.info('Done.');
    return;
  }

  // Create model
  const model = await TimesFMModel.fromPretrained({
    modelPath: options.modelPath,
  });

  try {
    // Compile
    const fc = createForecastConfig({
      maxContext: options.maxContext,
      maxHorizon: options.horizon,
      normalizeInputs: options.normalizeInputs,
      forceFlipInvariance: options.forceFlipInvariance,
      inferIsPositive: options.inferIsPositive,
      fixQuantileCrossing: options.fixQuantileCrossing,
      useContinuousQuantileHead: options.useContinuousQuantileHead,
    });

    model.compile(fc);
    log.info(`Compiled model with maxContext=${fc.maxContext}, maxHorizon=${fc.maxHorizon}`);

    // Forecast
    log.info(`Forecasting ${inputList.length} series for ${options.horizon} steps...`);
    const result = await model.forecast(options.horizon, inputList);

    writeResult(result);
  } finally {
    await model.dispose();
  }

  log.info('Done.');
}

// ---------------------------------------------------------------------------
// Output formatters
// ---------------------------------------------------------------------------

export function outputCSV(
  result: { pointForecast: Float32Array[]; quantileForecast: Float32Array[][] },
  seriesNames: string[],
  options: CSVForecastOptions,
  log?: CSVForecastLogger,
): void {
  const logFn = log ?? defaultLogger;
  const rows: Record<string, string | number>[] = [];

  for (let s = 0; s < result.pointForecast.length; s++) {
    const pf = result.pointForecast[s]!;
    const qf = result.quantileForecast[s]!;

    for (let h = 0; h < pf.length; h++) {
      rows.push({
        series_id: seriesNames[s]!,
        horizon_step: h + 1,
        point_forecast: pf[h]!,
        q10: qf[1]![h]!,
        q50: qf[5]![h]!,
        q90: qf[9]![h]!,
      });
    }
  }

  const csv = stringify(rows, { header: true });

  if (options.outputPath) {
    fs.writeFileSync(options.outputPath, csv);
    logFn.info(`Wrote ${rows.length} rows to ${options.outputPath}`);
  } else {
    process.stdout.write(csv);
  }
}

export function outputJSON(
  result: { pointForecast: Float32Array[]; quantileForecast: Float32Array[][] },
  seriesNames: string[],
  options: CSVForecastOptions,
  log?: CSVForecastLogger,
): void {
  const logFn = log ?? defaultLogger;
  const output: Record<string, unknown> = {
    model: options.backend === 'chronos3' ? 'chronos-3' : 'timesfm-2.5',
    horizon: options.horizon,
    series: {},
  };

  const seriesOut = output.series as Record<string, unknown>;
  for (let s = 0; s < result.pointForecast.length; s++) {
    seriesOut[seriesNames[s]!] = {
      point_forecast: Array.from(result.pointForecast[s]!),
      lower_80: Array.from(result.quantileForecast[s]![1]!), // q10
      upper_80: Array.from(result.quantileForecast[s]![9]!), // q90
      quantiles: {
        q10: Array.from(result.quantileForecast[s]![1]!),
        q20: Array.from(result.quantileForecast[s]![2]!),
        q30: Array.from(result.quantileForecast[s]![3]!),
        q40: Array.from(result.quantileForecast[s]![4]!),
        q50: Array.from(result.quantileForecast[s]![5]!),
        q60: Array.from(result.quantileForecast[s]![6]!),
        q70: Array.from(result.quantileForecast[s]![7]!),
        q80: Array.from(result.quantileForecast[s]![8]!),
        q90: Array.from(result.quantileForecast[s]![9]!),
      },
    };
  }

  const json = JSON.stringify(output, null, 2);

  if (options.outputPath) {
    fs.writeFileSync(options.outputPath, json);
    logFn.info(`Wrote JSON to ${options.outputPath}`);
  } else {
    process.stdout.write(json);
  }
}
