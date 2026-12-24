import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import type { GiftEvalForecast } from '../src/benchmarks/gift-eval.ts';
import {
  FORECAST_CACHE_SCHEMA,
  readForecastCache,
  writeForecastCache,
} from '../../../scripts/lib/forecast-cache.mts';

function forecast(point: number[], q10: number, q90: number): GiftEvalForecast {
  return {
    point,
    quantiles: [point.map(() => q10), point.map(() => q90)],
  };
}

describe('forecast cache NDJSON streaming format', () => {
  let dir: string;

  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'timesfm-cache-'));
  });

  afterEach(() => {
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('round-trips forecasts and metadata through schema 4 NDJSON', async () => {
    const cachePath = path.join(dir, 'cache.ndjson');
    const models = new Map<string, Map<number, GiftEvalForecast>>();
    const first = new Map<number, GiftEvalForecast>([
      [0, forecast([1, 2], 0, 3)],
      [7, forecast([4, 5, 6], 3, 7)],
    ]);
    const second = new Map<number, GiftEvalForecast>([[2, forecast([9], 8, 10)]]);
    models.set('model-a', first);
    models.set('model-b', second);

    writeForecastCache(cachePath, {
      contextCap: 128,
      chronos3CrossLearning: true,
      windows: ['cfg|item|H|3', 'cfg|item2|H|1'],
      models,
    });

    const lines = fs.readFileSync(cachePath, 'utf-8').trim().split('\n');
    expect(lines).toHaveLength(1 + 3);
    expect(JSON.parse(lines[0]!)).toMatchObject({
      schema: FORECAST_CACHE_SCHEMA,
      format: 'ndjson',
      contextCap: 128,
      chronos3CrossLearning: true,
    });

    const loaded = await readForecastCache(cachePath);
    expect(loaded.schema).toBe(FORECAST_CACHE_SCHEMA);
    expect(loaded.contextCap).toBe(128);
    expect(loaded.chronos3CrossLearning).toBe(true);
    expect(loaded.windows).toEqual(['cfg|item|H|3', 'cfg|item2|H|1']);
    expect(loaded.models['model-a']?.['0']).toEqual(forecast([1, 2], 0, 3));
    expect(loaded.models['model-a']?.['7']).toEqual(forecast([4, 5, 6], 3, 7));
    expect(loaded.models['model-b']?.['2']).toEqual(forecast([9], 8, 10));
    expect(fs.existsSync(`${cachePath}.tmp-${process.pid}`)).toBe(false);
  });

  it('stores a null cross-learning setting when unknown', async () => {
    const cachePath = path.join(dir, 'unknown.ndjson');
    writeForecastCache(cachePath, {
      contextCap: 64,
      windows: ['w'],
      models: new Map(),
    });
    const loaded = await readForecastCache(cachePath);
    expect(loaded.chronos3CrossLearning).toBeNull();
    expect(loaded.models).toEqual({});
  });

  it('reads legacy schema 1-3 single-document caches', async () => {
    const legacyPath = path.join(dir, 'legacy.json');
    const payload = {
      schema: 3,
      contextCap: 2048,
      chronos3CrossLearning: false,
      windows: ['cfg|item|D|2'],
      models: { 'model-a': { '5': forecast([3, 4], 2, 6) } },
    };
    fs.writeFileSync(legacyPath, JSON.stringify(payload));
    const loaded = await readForecastCache(legacyPath);
    expect(loaded).toEqual(payload);
  });

  it.each([
    ['unsupported schema', JSON.stringify({ schema: 99, windows: [] }), /Unsupported/],
    ['legacy without models', JSON.stringify({ schema: 3, windows: [] }), /Unsupported/],
    [
      'ndjson header without windows',
      `${JSON.stringify({ schema: 4, format: 'ndjson', contextCap: 1 })}\n`,
      /missing the windows/,
    ],
    [
      'malformed ndjson entry',
      `${JSON.stringify({ schema: 4, format: 'ndjson', contextCap: 1, windows: [] })}\n` +
        `${JSON.stringify({ m: 'model-a', i: 1.5, f: { point: [], quantiles: [] } })}\n`,
      /Malformed/,
    ],
    ['empty file', '', /empty/],
  ])('rejects %s', async (_label, contents, pattern) => {
    const cachePath = path.join(dir, 'bad.ndjson');
    fs.writeFileSync(cachePath, contents);
    await expect(readForecastCache(cachePath)).rejects.toThrow(pattern);
  });

  it('leaves the previous cache intact when a write fails', () => {
    const cachePath = path.join(dir, 'existing.ndjson');
    writeForecastCache(cachePath, {
      contextCap: 1,
      windows: [],
      models: new Map(),
    });
    const before = fs.readFileSync(cachePath, 'utf-8');
    const cyclic = forecast([1], 0, 1) as { point: unknown[] };
    cyclic.point = [cyclic]; // JSON.stringify throws on circular structures
    expect(() =>
      writeForecastCache(cachePath, {
        contextCap: 1,
        windows: [],
        models: new Map([['bad', new Map([[0, cyclic as unknown as GiftEvalForecast]])]]),
      }),
    ).toThrow(/circular/i);
    expect(fs.readFileSync(cachePath, 'utf-8')).toBe(before);
    expect(fs.existsSync(`${cachePath}.tmp-${process.pid}`)).toBe(false);
  });
});
