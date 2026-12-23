import { describe, it, expect } from 'vitest';
import {
  loadFevEpisodes,
  loadGiftEvalEpisodes,
  loadProbtsEpisodes,
  parseExportRecords,
  resolveCutoffs,
  validateEpisode,
} from '../src/benchmarks/loaders';
import type { CanonicalEpisode } from '../src/benchmarks/types';
import { ConfigValidationError } from '../src/errors';

function linear(start: number, length: number, step = 1): number[] {
  return Array.from({ length }, (_, i) => start + i * step);
}

describe('parseExportRecords', () => {
  it('copies record arrays and rejects non-object entries', () => {
    const input = [{ a: 1 }, { b: 2 }];
    const parsed = parseExportRecords(input);
    expect(parsed).toEqual(input);
    expect(parsed).not.toBe(input);
    expect(parsed[0]).not.toBe(input[0]);
    expect(() => parseExportRecords([null as unknown as Record<string, unknown>])).toThrow(
      /must be a JSON object/,
    );
    expect(() => parseExportRecords([[1, 2] as unknown as Record<string, unknown>])).toThrow(
      /must be a JSON object/,
    );
    expect(() => parseExportRecords(42 as unknown as Record<string, unknown>[])).toThrow(
      /JSON\/JSONL string or record array/,
    );
  });

  it('parses JSON arrays, JSONL and empty input', () => {
    expect(parseExportRecords('   ')).toEqual([]);
    expect(parseExportRecords('[{"id":1},{"id":2}]')).toEqual([{ id: 1 }, { id: 2 }]);
    expect(parseExportRecords('{"id":1}\r\n\n{"id":2}\n')).toEqual([{ id: 1 }, { id: 2 }]);
  });

  it('reports malformed JSON and JSONL entries', () => {
    expect(() => parseExportRecords('[{"id":1},')).toThrow(/Invalid dataset JSON export/);
    expect(() => parseExportRecords('[1,2]')).toThrow(/must be a JSON object/);
    expect(() => parseExportRecords('{"id":1}\nnot-json')).toThrow(/Invalid JSONL at line 2/);
    expect(() => parseExportRecords('{"id":1}\n\n42')).toThrow(
      /JSONL line 3 must be a JSON object/,
    );
    expect(() => parseExportRecords('123')).toThrow(/JSONL line 1 must be a JSON object/);
  });
});

describe('resolveCutoffs', () => {
  it('validates window configuration', () => {
    expect(() => resolveCutoffs(10, {})).toThrow(/horizon must be a positive integer/);
    expect(() => resolveCutoffs(10, { horizon: 0 })).toThrow(ConfigValidationError);
    expect(() => resolveCutoffs(10, { horizon: 2, window_step_size: 0 })).toThrow(
      /window_step_size/,
    );
    expect(() => resolveCutoffs(10, { horizon: 2, min_context_length: 0 })).toThrow(
      /min_context_length/,
    );
    expect(() => resolveCutoffs(10, { horizon: 2, max_context_length: -1 })).toThrow(
      /max_context_length/,
    );
  });

  it('generates rolling cutoffs with default and custom strides', () => {
    expect(resolveCutoffs(10, { horizon: 2 })).toEqual({
      horizon: 2,
      minContext: 1,
      maxContext: null,
      cutoffs: [2, 4, 6, 8],
    });
    expect(resolveCutoffs(10, { horizon: 2, window_step_size: 3 }).cutoffs).toEqual([2, 5, 8]);
    expect(
      resolveCutoffs(10, { horizon: 2, window_step_size: 2, min_context_length: 3 }).cutoffs,
    ).toEqual([4, 6, 8]);
    expect(
      resolveCutoffs(10, {
        horizon: 2,
        min_context_length: 3,
        max_context_length: 4,
      }),
    ).toEqual({ horizon: 2, minContext: 3, maxContext: 4, cutoffs: [4, 6, 8] });
  });

  it('accepts explicit cutoffs with deduplication and sorting', () => {
    const resolved = resolveCutoffs(10, {
      horizon: 2,
      cutoffs: [8, 4, 8, 6],
      min_context_length: 2,
      max_context_length: 5,
    });
    expect(resolved.cutoffs).toEqual([4, 6, 8]);
    expect(resolved.maxContext).toBe(5);
  });

  it('rejects invalid or infeasible windows', () => {
    expect(() => resolveCutoffs(10, { horizon: 2, cutoffs: [] })).toThrow(/non-empty array/);
    expect(() => resolveCutoffs(10, { horizon: 2, cutoffs: [4.5] })).toThrow(
      /cutoffs\[0\]: cutoff must be a positive integer/,
    );
    expect(() => resolveCutoffs(10, { horizon: 2, cutoffs: [0] })).toThrow(/positive integer/);
    expect(() => resolveCutoffs(10, { horizon: 2, cutoffs: [9] })).toThrow(/exceeds series length/);
    expect(() => resolveCutoffs(10, { horizon: 2, cutoffs: [2], min_context_length: 3 })).toThrow(
      /below min_context_length/,
    );
    expect(() => resolveCutoffs(3, { horizon: 2, min_context_length: 2 })).toThrow(
      /too short for horizon 2/,
    );
    expect(() => resolveCutoffs(2, { horizon: 2 })).toThrow(/too short/);
  });
});

describe('loadFevEpisodes', () => {
  it('loads native single-target records with rolling windows', () => {
    const records = [{ item_id: 'A', target: linear(1, 10) }];
    const episodes = loadFevEpisodes(records, {
      horizon: 2,
      cutoffs: [4, 8],
      frequency: 'D',
      max_context_length: 3,
    });
    expect(episodes).toHaveLength(2);
    const first = episodes[0]!;
    expect(first.id).toBe('A@4');
    expect(first.benchmark).toBe('fev-bench');
    expect(first.frequency).toBe('D');
    expect(first.seasonality).toBe(1);
    expect(first.variates).toEqual(['A']);
    expect(first.history).toEqual([[2, 3, 4]]);
    expect(first.future).toEqual([[5, 6]]);
    expect(first.metadata).toEqual({ cutoff: 4, group: 'A', source: 'fev-bench' });
    expect(first.covariates).toBeUndefined();
    expect(episodes[1]!.history).toEqual([[6, 7, 8]]);
  });

  it('accepts JSONL strings and defaults missing identifiers', () => {
    const input = [
      JSON.stringify({ target: linear(1, 6) }),
      JSON.stringify({ item_id: 'B', target: linear(10, 6) }),
    ].join('\n');
    const episodes = loadFevEpisodes(input, {
      horizon: 2,
      cutoffs: [4],
      seasonality: 4,
    });
    expect(episodes).toHaveLength(2);
    expect(episodes[0]!.id).toBe('row_0@4');
    expect(episodes[0]!.variates).toEqual(['row_0']);
    expect(episodes[0]!.seasonality).toBe(4);
    expect(episodes[0]!.frequency).toBe('unknown');
    expect(episodes[1]!.id).toBe('B@4');
    expect(loadFevEpisodes([], { horizon: 2 })).toEqual([]);
  });

  it('aligns multiple target columns and known-future covariates', () => {
    const record = {
      item_id: 'M',
      sales: linear(1, 10),
      returns: linear(2, 10, 2),
      promo: [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    };
    const episodes = loadFevEpisodes([record], {
      horizon: 2,
      cutoffs: [4],
      target_columns: ['sales', 'returns'],
      known_dynamic_columns: ['promo'],
      frequency: 'W',
    });
    expect(episodes).toHaveLength(1);
    const episode = episodes[0]!;
    expect(episode.variates).toEqual(['sales', 'returns']);
    expect(episode.seasonality).toBe(1);
    expect(episode.future).toEqual([
      [5, 6],
      [10, 12],
    ]);
    expect(episode.covariates).toEqual([
      {
        name: 'promo',
        history: [
          [0, 1, 0, 1],
          [0, 1, 0, 1],
        ],
        future: [
          [0, 1],
          [0, 1],
        ],
      },
    ]);

    const withNames = loadFevEpisodes(
      [{ item_id: 'M', sales: linear(1, 6), returns: linear(2, 6), variates: ['s', 'r'] }],
      {
        horizon: 1,
        cutoffs: [4],
        target_columns: ['sales', 'returns'],
        target_column: 'ignored',
      },
    );
    expect(withNames[0]!.variates).toEqual(['s', 'r']);
  });

  it('groups rows into one multivariate episode', () => {
    const grouped = loadFevEpisodes(
      [
        { store: 'g1', item_id: 'i1', target: linear(1, 8) },
        { store: 'g1', item_id: 'i2', target: linear(10, 8) },
      ],
      { horizon: 2, cutoffs: [5], group_column: 'store', id_column: 'item_id' },
    );
    expect(grouped).toHaveLength(1);
    expect(grouped[0]!.id).toBe('g1@5');
    expect(grouped[0]!.variates).toEqual(['i1', 'i2']);
    expect(grouped[0]!.future).toEqual([
      [6, 7],
      [15, 16],
    ]);

    const multiTarget = loadFevEpisodes(
      [
        { store: 'g2', item_id: 'i1', t1: linear(1, 6), t2: linear(2, 6), promo: linear(0, 6) },
        { store: 'g2', item_id: 'i2', t1: linear(3, 6), t2: linear(4, 6), promo: linear(5, 6) },
      ],
      {
        horizon: 1,
        cutoffs: [4],
        group_column: 'store',
        id_column: 'item_id',
        target_columns: ['t1', 't2'],
        known_dynamic_columns: ['promo'],
      },
    );
    expect(multiTarget[0]!.variates).toEqual(['i1:t1', 'i1:t2', 'i2:t1', 'i2:t2']);
    expect(multiTarget[0]!.covariates![0]!.history).toEqual([
      [0, 1, 2, 3],
      [0, 1, 2, 3],
      [5, 6, 7, 8],
      [5, 6, 7, 8],
    ]);

    const unnamedRows = loadFevEpisodes(
      [
        { store: 'g3', target: linear(1, 6) },
        { store: 'g3', target: linear(2, 6) },
      ],
      { horizon: 1, cutoffs: [4], group_column: 'store', target_column: 'target' },
    );
    expect(unnamedRows[0]!.variates).toEqual(['0', '1']);
  });

  it('validates fev records and configuration', () => {
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', target: linear(1, 6) }], {
        horizon: 2,
        target_columns: [],
      }),
    ).toThrow(/target_columns must be a non-empty array/);
    expect(() =>
      loadFevEpisodes(
        [
          {
            item_id: 'x',
            target: [
              [1, 2, 3, 4],
              [5, 6, 7, 8],
            ],
          },
        ],
        {
          horizon: 1,
          cutoffs: [3],
        },
      ),
    ).toThrow(/must be a single series/);
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', t1: linear(1, 6), t2: linear(2, 5) }], {
        horizon: 1,
        cutoffs: [3],
        target_columns: ['t1', 't2'],
      }),
    ).toThrow(/series lengths must align/);
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', target: linear(1, 6), variates: [] }], {
        horizon: 1,
        cutoffs: [3],
      }),
    ).toThrow(/variates.*1 string names/);
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', target: linear(1, 6), variates: [''] }], {
        horizon: 1,
        cutoffs: [3],
      }),
    ).toThrow(/non-empty string/);
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', target: linear(1, 6), variates: [42] }], {
        horizon: 1,
        cutoffs: [3],
      }),
    ).toThrow(/non-empty string/);
    expect(() =>
      loadFevEpisodes([{ store: '', item_id: 'x', target: linear(1, 6) }], {
        horizon: 1,
        cutoffs: [3],
        group_column: 'store',
      }),
    ).toThrow(/missing group_column/);
    expect(() =>
      loadFevEpisodes(
        [
          { store: 'g', item_id: 'a', target: linear(1, 6) },
          { store: 'g', item_id: 'b', target: linear(1, 7) },
        ],
        { horizon: 1, cutoffs: [3], group_column: 'store' },
      ),
    ).toThrow(/series lengths must align/);
    expect(() =>
      loadFevEpisodes(
        [
          { store: 'g', item_id: 'a', target: linear(1, 6), promo: linear(0, 6) },
          {
            store: 'g',
            item_id: 'b',
            target: linear(2, 6),
            promo: [
              [0, 1, 0, 1, 0, 1],
              [1, 0, 1, 0, 1, 0],
            ],
          },
        ],
        { horizon: 1, cutoffs: [3], group_column: 'store', known_dynamic_columns: ['promo'] },
      ),
    ).toThrow(/covariate "promo" must be a single series/);
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', target: linear(1, 6), promo: linear(0, 5) }], {
        horizon: 1,
        cutoffs: [3],
        known_dynamic_columns: ['promo'],
      }),
    ).toThrow(/length 5 must match target length 6/);
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', target: linear(1, 6) }], {
        horizon: 1,
        cutoffs: [3],
        seasonality: 0,
      }),
    ).toThrow(/seasonality must be a positive integer/);
    const withNull = loadFevEpisodes([{ item_id: 'x', target: [1, 2, 3, null, 5, 6] }], {
      horizon: 2,
      cutoffs: [4],
    });
    expect(withNull[0]!.history[0]!.slice(0, 3)).toEqual([1, 2, 3]);
    expect(Number.isNaN(withNull[0]!.history[0]![3])).toBe(true);
    expect(withNull[0]!.future[0]).toEqual([5, 6]);
  });

  it('rejects non-numeric and ragged series fields', () => {
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', target: linear(1, 6), bad: [] }], {
        horizon: 1,
        cutoffs: [3],
        target_column: 'bad',
      }),
    ).toThrow(/non-empty array/);
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', target: linear(1, 6), bad: [[]] }], {
        horizon: 1,
        cutoffs: [3],
        target_column: 'bad',
      }),
    ).toThrow(/series must be non-empty/);
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', target: linear(1, 6), bad: [['a']] }], {
        horizon: 1,
        cutoffs: [3],
        target_column: 'bad',
      }),
    ).toThrow(/must be a number or null/);
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', target: linear(1, 6), bad: ['a'] }], {
        horizon: 1,
        cutoffs: [3],
        target_column: 'bad',
      }),
    ).toThrow(/must be a number or null/);
    expect(() =>
      loadFevEpisodes([{ item_id: 'x', target: linear(1, 6), bad: [[1, 2], [3]] }], {
        horizon: 1,
        cutoffs: [3],
        target_column: 'bad',
      }),
    ).toThrow(/variate 1 must have length/);
  });
});

describe('loadGiftEvalEpisodes', () => {
  it('loads single and multivariate records with metadata', () => {
    const episodes = loadGiftEvalEpisodes(
      [
        { item_id: 'g1', freq: 'H', target: linear(1, 8), start: '2024-01-01' },
        { id: 'g2', target: [linear(1, 8), linear(2, 8)] },
        { target: linear(5, 6), variates: ['x'] },
      ],
      { horizon: 2, cutoffs: [4], frequency: 'M' },
    );
    expect(episodes).toHaveLength(3);
    expect(episodes[0]!.id).toBe('g1@4');
    expect(episodes[0]!.benchmark).toBe('gift-eval');
    expect(episodes[0]!.frequency).toBe('H');
    expect(episodes[0]!.seasonality).toBe(24);
    expect(episodes[0]!.history).toEqual([[1, 2, 3, 4]]);
    expect(episodes[0]!.metadata).toEqual({
      cutoff: 4,
      start: '2024-01-01',
      item_id: 'g1',
      num_variates: 1,
    });
    expect(episodes[1]!.variates).toEqual(['variate_0', 'variate_1']);
    expect(episodes[1]!.frequency).toBe('M');
    expect(episodes[1]!.seasonality).toBe(12);
    expect(episodes[2]!.id).toBe('item_2@4');
    expect(episodes[2]!.variates).toEqual(['x']);
    expect(episodes[2]!.metadata!.start).toBeNull();
  });

  it('supports rolling windows and seasonality overrides', () => {
    const episodes = loadGiftEvalEpisodes([{ id: 'g', target: linear(1, 10) }], {
      horizon: 2,
      window_step_size: 4,
      seasonality: 5,
    });
    expect(episodes.map((episode) => episode.id)).toEqual(['g@4', 'g@8']);
    expect(episodes.map((episode) => episode.history[0]!.length)).toEqual([4, 8]);
    expect(episodes[0]!.seasonality).toBe(5);
    expect(loadGiftEvalEpisodes('[]', { horizon: 2 })).toEqual([]);
  });

  it('validates GIFT-Eval records', () => {
    expect(() =>
      loadGiftEvalEpisodes([{ id: 'g', target: linear(1, 6), variates: ['a', 'b'] }], {
        horizon: 1,
        cutoffs: [3],
      }),
    ).toThrow(/variates.*1 string names/);
    expect(() => loadGiftEvalEpisodes([{ id: 'g', target: linear(1, 6) }], { horizon: 0 })).toThrow(
      /horizon must be a positive integer/,
    );
    expect(() =>
      loadGiftEvalEpisodes(
        [
          {
            id: 'g',
            target: [
              [1, 2, 3],
              [4, 5],
            ],
          },
        ],
        {
          horizon: 1,
          cutoffs: [2],
        },
      ),
    ).toThrow(/variate 1 must have length 3/);
  });
});

describe('loadProbtsEpisodes', () => {
  it('loads aliases, inferred horizons and default identifiers', () => {
    const episodes = loadProbtsEpisodes([
      { context: linear(1, 4), future: linear(5, 2), freq: 'D' },
      { id: 'p2', past: linear(1, 4), target: linear(5, 3), prediction_length: 3 },
      {
        item_id: 'p3',
        past_data: [linear(1, 4), linear(2, 4)],
        future_data: [linear(5, 2), linear(6, 2)],
      },
      { id: 'p4', history: linear(1, 5), future: linear(6, 1), frequency: 'Q', variates: ['v'] },
    ]);
    expect(episodes).toHaveLength(4);
    expect(episodes[0]!.id).toBe('series_0');
    expect(episodes[0]!.horizon).toBe(2);
    expect(episodes[0]!.frequency).toBe('D');
    expect(episodes[0]!.seasonality).toBe(1);
    expect(episodes[0]!.variates).toEqual(['variate_0']);
    expect(episodes[0]!.metadata).toEqual({ context_length: 4, source: 'probts' });
    expect(episodes[1]!.id).toBe('p2');
    expect(episodes[1]!.horizon).toBe(3);
    expect(episodes[1]!.frequency).toBe('unknown');
    expect(episodes[2]!.id).toBe('p3');
    expect(episodes[2]!.variates).toEqual(['variate_0', 'variate_1']);
    expect(episodes[2]!.history).toHaveLength(2);
    expect(episodes[3]!.frequency).toBe('Q');
    expect(episodes[3]!.seasonality).toBe(4);
    expect(episodes[3]!.variates).toEqual(['v']);
    expect(loadProbtsEpisodes([], {})).toEqual([]);
  });

  it('applies configuration overrides and frequency fallbacks', () => {
    const episodes = loadProbtsEpisodes([{ context: linear(1, 4), future: linear(5, 2) }], {
      horizon: 2,
      frequency: 'M',
      seasonality: 3,
    });
    expect(episodes[0]!.seasonality).toBe(3);
    const fallbackFrequency = loadProbtsEpisodes(
      [{ context: linear(1, 4), future: linear(5, 2) }],
      { frequency: 'W' },
    );
    expect(fallbackFrequency[0]!.frequency).toBe('W');
    expect(fallbackFrequency[0]!.seasonality).toBe(1);
    const nonStringFreq = loadProbtsEpisodes([
      { context: linear(1, 4), future: linear(5, 2), freq: 5, frequency: 7 },
    ]);
    expect(nonStringFreq[0]!.frequency).toBe('unknown');
  });

  it('validates ProbTS records', () => {
    expect(() => loadProbtsEpisodes([{ future: linear(1, 2) }])).toThrow(
      /must provide one of context/,
    );
    expect(() => loadProbtsEpisodes([{ context: linear(1, 4) }])).toThrow(
      /must provide one of future/,
    );
    expect(() =>
      loadProbtsEpisodes([
        { id: 'p', context: [linear(1, 4)], future: [linear(1, 2), linear(2, 2)] },
      ]),
    ).toThrow(/same number of variates/);
    expect(() =>
      loadProbtsEpisodes([
        { id: 'p', context: linear(1, 4), future: linear(1, 2), prediction_length: 0 },
      ]),
    ).toThrow(/prediction_length/);
    expect(() =>
      loadProbtsEpisodes([{ id: 'p', context: linear(1, 4), future: linear(1, 2) }], {
        horizon: 3,
      }),
    ).toThrow(/future length 2 must equal horizon 3/);
    expect(() =>
      loadProbtsEpisodes([{ id: 'p', context: linear(1, 4), future: linear(1, 2) }], {
        seasonality: 0,
      }),
    ).toThrow(/seasonality must be a positive integer/);
  });
});

describe('validateEpisode', () => {
  const valid: CanonicalEpisode = {
    id: 'ep',
    benchmark: 'fev-bench',
    frequency: 'D',
    seasonality: 1,
    horizon: 2,
    variates: ['a', 'b'],
    history: [
      [1, 2, 3, 4],
      [5, 6, 7, 8],
    ],
    future: [
      [9, 10],
      [11, 12],
    ],
  };

  it('accepts a valid episode', () => {
    expect(() => validateEpisode(valid)).not.toThrow();
  });

  it('rejects malformed episodes', () => {
    expect(() => validateEpisode(null as unknown as CanonicalEpisode)).toThrow(/must be an object/);
    expect(() => validateEpisode({ ...valid, variates: [] })).toThrow(/at least one variate/);
    expect(() => validateEpisode({ ...valid, horizon: 0 })).toThrow(/episode.horizon/);
    expect(() => validateEpisode({ ...valid, seasonality: 0 })).toThrow(/episode.seasonality/);
    expect(() => validateEpisode({ ...valid, history: [[1]] })).toThrow(
      /history\/future must contain 2 variates/,
    );
    expect(() => validateEpisode({ ...valid, future: [[1, 2]] })).toThrow(
      /history\/future must contain 2 variates/,
    );
    const emptyHistory: CanonicalEpisode = {
      ...valid,
      history: [[], []],
    };
    expect(() => validateEpisode(emptyHistory)).toThrow(/history must be non-empty/);
    expect(() =>
      validateEpisode({
        ...valid,
        history: [
          [1, 2],
          [1, 2, 3],
        ],
      }),
    ).toThrow(/history lengths must align/);
    expect(() => validateEpisode({ ...valid, future: [[9, 10], [11]] })).toThrow(
      /future variate 1 must have length 2/,
    );
    expect(() =>
      validateEpisode({
        ...valid,
        history: [
          [1, Number.NaN],
          [2, 3],
        ],
        future: [
          [1, 2],
          [3, 4],
        ],
      }),
    ).toThrow(/history must contain finite values/);
    expect(() =>
      validateEpisode({
        ...valid,
        future: [
          [1, 2],
          [3, Number.POSITIVE_INFINITY],
        ],
      }),
    ).toThrow(/future must contain finite values/);
  });
});
