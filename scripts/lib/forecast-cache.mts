/**
 * Streaming forecast-cache reader/writer for the GIFT-Eval benchmark and the
 * offline advisor evaluation.
 *
 * Large 97-configuration × 50-window runs hold thousands of long-horizon
 * forecasts per model. Serializing all of them into one JSON string exceeds
 * V8's maximum string length (~512 MB), so schema 4 stores the cache as
 * NDJSON:
 *
 *   line 1: {"schema":4,"format":"ndjson","contextCap":...,"chronos3CrossLearning":...,"windows":[...]}
 *   line n: {"m":"<model>","i":<windowIndex>,"f":<GiftEvalForecast>}
 *
 * Reading streams line by line and writing emits one forecast per line to a
 * temp file that is atomically renamed into place, so an interrupted write
 * never corrupts a previously completed cache. Legacy single-JSON caches
 * (schema 1–3) remain readable and are upgraded on the next write.
 */

import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';

import type { GiftEvalForecast } from '../../packages/timesfm-core/src/benchmarks/gift-eval.ts';

export const FORECAST_CACHE_SCHEMA = 4;

export interface ForecastCacheData {
  schema: number;
  contextCap: number;
  chronos3CrossLearning?: boolean | null;
  windows: string[];
  models: Record<string, Record<string, GiftEvalForecast>>;
}

export interface ForecastCacheWriteData {
  contextCap: number;
  chronos3CrossLearning?: boolean | null;
  windows: readonly string[];
  models: ReadonlyMap<string, ReadonlyMap<number, GiftEvalForecast>>;
}

/** Write an entire string to a file descriptor, retrying partial writes. */
function writeAll(fd: number, text: string): void {
  const buffer = Buffer.from(text, 'utf-8');
  let offset = 0;
  while (offset < buffer.length) {
    offset += fs.writeSync(fd, buffer, offset, buffer.length - offset);
  }
}

/**
 * Serialize a forecast cache without ever holding the full JSON document in
 * memory. Each forecast is stringified on its own; the file is replaced
 * atomically when the final header/body write succeeds.
 */
export function writeForecastCache(cachePath: string, data: ForecastCacheWriteData): void {
  const resolved = path.resolve(cachePath);
  const temporary = `${resolved}.tmp-${process.pid}`;
  const fd = fs.openSync(temporary, 'w');
  try {
    writeAll(
      fd,
      `${JSON.stringify({
        schema: FORECAST_CACHE_SCHEMA,
        format: 'ndjson',
        contextCap: data.contextCap,
        chronos3CrossLearning: data.chronos3CrossLearning ?? null,
        windows: data.windows,
      })}\n`,
    );
    for (const [modelName, entries] of data.models) {
      for (const [index, forecast] of entries) {
        writeAll(fd, `${JSON.stringify({ m: modelName, i: index, f: forecast })}\n`);
      }
    }
  } catch (error) {
    fs.closeSync(fd);
    fs.rmSync(temporary, { force: true });
    throw error;
  }
  fs.closeSync(fd);
  fs.renameSync(temporary, resolved);
}

/**
 * Stream a forecast cache from disk. Schema 4 NDJSON files are parsed line by
 * line with bounded memory; legacy schema 1–3 JSON files are returned as-is.
 */
export async function readForecastCache(cachePath: string): Promise<ForecastCacheData> {
  const stream = fs.createReadStream(cachePath, { encoding: 'utf-8', highWaterMark: 1 << 20 });
  const lines = readline.createInterface({ input: stream, crlfDelay: Infinity });
  let header: Omit<ForecastCacheData, 'models'> | null = null;
  const models: Record<string, Record<string, GiftEvalForecast>> = {};
  try {
    for await (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) continue;
      if (header === null) {
        const first = JSON.parse(line) as Record<string, unknown>;
        if (first.schema === FORECAST_CACHE_SCHEMA && first.format === 'ndjson') {
          if (!Array.isArray(first.windows)) {
            throw new Error('Forecast cache header is missing the windows signature list.');
          }
          header = {
            schema: FORECAST_CACHE_SCHEMA,
            contextCap: Number(first.contextCap),
            chronos3CrossLearning: (first.chronos3CrossLearning ?? null) as boolean | null,
            windows: first.windows as string[],
          };
          continue;
        }
        if (
          [1, 2, 3].includes(Number(first.schema)) &&
          typeof first.models === 'object' &&
          first.models !== null &&
          Array.isArray(first.windows)
        ) {
          return first as unknown as ForecastCacheData;
        }
        throw new Error(`Unsupported forecast cache schema: ${String(first.schema)}`);
      }
      const entry = JSON.parse(line) as { m?: string; i?: number; f?: GiftEvalForecast };
      if (typeof entry.m !== 'string' || !Number.isInteger(entry.i) || !entry.f) {
        throw new Error('Malformed forecast cache line: expected {"m","i","f"}.');
      }
      (models[entry.m] ??= {})[String(entry.i)] = entry.f;
    }
  } finally {
    lines.close();
    stream.destroy();
  }
  if (header === null) throw new Error('Forecast cache file is empty.');
  return { ...header, models };
}
