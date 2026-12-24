import { describe, it, expect } from 'vitest';
import {
  GIFT_EVAL_CONFIGS,
  GIFT_EVAL_CONFIG_COUNT,
  GIFT_EVAL_DOMAINS,
  GIFT_EVAL_TERMS,
  giftEvalConfigInfo,
  giftEvalVariates,
  normalizeGiftEvalConfigName,
} from '../src/benchmarks/gift-eval-configs.js';

describe('GIFT-Eval configuration catalogue', () => {
  it('contains exactly the 97 official configurations', () => {
    expect(GIFT_EVAL_CONFIG_COUNT).toBe(97);
    expect(Object.keys(GIFT_EVAL_CONFIGS)).toHaveLength(97);
    expect(new Set(Object.keys(GIFT_EVAL_CONFIGS)).size).toBe(97);
  });

  it('exposes every entry with internally consistent metadata', () => {
    for (const [key, info] of Object.entries(GIFT_EVAL_CONFIGS)) {
      expect(info.config).toBe(key);
      expect(GIFT_EVAL_DOMAINS).toContain(info.domain);
      expect(GIFT_EVAL_TERMS).toContain(info.term);
      expect(info.frequency.length).toBeGreaterThan(0);
      expect(Number.isInteger(info.numVariates)).toBe(true);
      expect(info.numVariates).toBeGreaterThan(0);
      expect(key.endsWith(`_${info.frequency}_${info.term}`)).toBe(true);
      expect(Object.isFrozen(info)).toBe(true);
    }
    expect(Object.isFrozen(GIFT_EVAL_CONFIGS)).toBe(true);
  });

  it('matches the official domain and term distributions', () => {
    const counts = new Map<string, number>();
    const terms = new Map<string, number>();
    for (const info of Object.values(GIFT_EVAL_CONFIGS)) {
      counts.set(info.domain, (counts.get(info.domain) ?? 0) + 1);
      terms.set(info.term, (terms.get(info.term) ?? 0) + 1);
    }
    expect(Object.fromEntries(counts)).toEqual({
      Energy: 32,
      'Web/CloudOps': 20,
      Nature: 15,
      Transport: 15,
      'Econ/Fin': 6,
      Healthcare: 5,
      Sales: 4,
    });
    expect(Object.fromEntries(terms)).toEqual({ short: 55, long: 21, medium: 21 });
    expect(terms.size).toBe(GIFT_EVAL_TERMS.length);
  });

  it('covers all seven domains with at least four configurations each', () => {
    expect(GIFT_EVAL_DOMAINS).toHaveLength(7);
    for (const domain of GIFT_EVAL_DOMAINS) {
      const count = Object.values(GIFT_EVAL_CONFIGS).filter((c) => c.domain === domain).length;
      expect(count).toBeGreaterThanOrEqual(4);
    }
  });
});

describe('giftEvalConfigInfo', () => {
  it('looks up parquet identifiers directly', () => {
    const info = giftEvalConfigInfo('m4_monthly_M_short');
    expect(info).toMatchObject({
      config: 'm4_monthly_M_short',
      domain: 'Econ/Fin',
      frequency: 'M',
      term: 'short',
      numVariates: 1,
    });
  });

  it('accepts official slash-separated names and surrounding whitespace', () => {
    expect(giftEvalConfigInfo('m4_monthly/M/short')?.config).toBe('m4_monthly_M_short');
    expect(giftEvalConfigInfo('  jena_weather/10T/long  ')?.config).toBe('jena_weather_10T_long');
    expect(giftEvalConfigInfo('bitbrains_fast_storage/5T/medium')?.numVariates).toBe(2);
  });

  it('returns undefined for unknown, empty or non-string inputs', () => {
    expect(giftEvalConfigInfo('unknown_config')).toBeUndefined();
    expect(giftEvalConfigInfo('')).toBeUndefined();
    expect(giftEvalConfigInfo('   ')).toBeUndefined();
    expect(giftEvalConfigInfo(undefined as unknown as string)).toBeUndefined();
    expect(giftEvalConfigInfo(42 as unknown as string)).toBeUndefined();
  });
});

describe('giftEvalVariates', () => {
  it('returns the annotated variate count and zero for unknown configs', () => {
    expect(giftEvalVariates('jena_weather_H_short')).toBe(21);
    expect(giftEvalVariates('ett1_D_short')).toBe(7);
    expect(giftEvalVariates('m4_daily_D_short')).toBe(1);
    expect(giftEvalVariates('does_not_exist')).toBe(0);
  });
});

describe('normalizeGiftEvalConfigName', () => {
  it('converts slash-separated names to parquet identifiers', () => {
    expect(normalizeGiftEvalConfigName('solar/10T/short')).toBe('solar_10T_short');
    expect(normalizeGiftEvalConfigName('us_births/W/short')).toBe('us_births_W_short');
    expect(normalizeGiftEvalConfigName('  a/b/c ')).toBe('a_b_c');
    expect(normalizeGiftEvalConfigName('already_normalized')).toBe('already_normalized');
  });
});
