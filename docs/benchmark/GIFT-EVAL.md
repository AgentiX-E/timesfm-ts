# GIFT-Eval Head-to-Head Benchmark

This document defines how `timesfm-ts` reproduces the public
[GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval) protocol on real
`Salesforce/GiftEvalParquet` windows and compares its two shipped ONNX backends
(TimesFM 2.5 200M and Chronos-2) under identical conditions. The latest results
are in [`gift-eval-head-to-head.md`](./gift-eval-head-to-head.md) and the
machine-readable JSON report is in
[`gift-eval-head-to-head.json`](./gift-eval-head-to-head.json).

## Why this benchmark exists

The accuracy suite (`pnpm benchmark:accuracy`) proves the runtime beats naive
baselines on bundled datasets, but it does not place the model on the public
GIFT-Eval leaderboard. This benchmark closes that gap by:

1. using the real GIFT-Eval parquet test windows (not synthetic series),
2. implementing the exact leaderboard metric definitions
   (`MASE[0.5]`, `WQL` over q10..q90, GluonTS seasonality),
3. normalizing by `Seasonal_Naive` per configuration and aggregating with a
   geometric mean across configurations — the leaderboard statistic, and
4. running TimesFM 2.5 and Chronos-2 on the same windows with the same
   context cap and horizon, so the head-to-head ratios are paired.

## Protocol

| Aspect         | Specification                                                                                                                                                                                |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --- | ---------------------------------------------------- |
| Data source    | `Salesforce/GiftEvalParquet` — one `<config>.parquet` per configuration                                                                                                                      |
| Configurations | 21 short-term configurations spanning all seven GIFT-Eval domains (Energy, Healthcare, Nature, Sales, Econ/Fin, Transport, Web/CloudOps)                                                     |
| Windows        | Up to 50 deterministic windows per configuration (940 total)                                                                                                                                 |
| Context        | Most recent `min(history.length, 2048)` observations, identical for both models; NaN preserved and masked (`attention_mask = 0` for Chronos-2)                                               |
| Horizon        | Each window's `len(future)` (6–48 steps)                                                                                                                                                     |
| Metrics        | MAE, RMSE, MASE (GluonTS seasonality), WQL (mean pinball loss ×2 over q10..q90 divided by `mean                                                                                              | y   | `), empirical 80% coverage; NaN future labels masked |
| Aggregation    | Equal weight per window; per-config `normMASE = MASE_model / MASE_seasonal-naive` on paired windows; overall score = geometric mean over configs                                             |
| Backends       | TimesFM 2.5 200M ONNX (dynamic sequence model, `maxContext` 2048) and Chronos-2 ONNX (`maxContext` 2048, context length padded left with NaN to a multiple of the 16-step output patch size) |
| Hardware       | CPU only (onnxruntime-node), single deterministic pass                                                                                                                                       |

### Metric details

- **Seasonality** follows `gluonts.time_feature.get_seasonality`
  (`packages/timesfm-core/src/benchmarks/metrics.ts::seasonalityFromFreq`):
  `15T → 96`, `10T → 144`, `H → 24`, `D → 1`, `W → 1`, `M → 12`, `Q → 4`,
  `A → 1`, `B → 5`; multipliers must divide the base period. The
  `D → 1` mapping is the upstream GIFT-Eval/GluonTS behavior and is kept to
  match the leaderboard rather than "fixing" it locally.
- **MASE** is `mean|y - y_hat| / mean|y_t - y_{t-m}|` over finite future
  positions and finite history differences, computed by `scoreGiftEvalWindow`
  in `packages/timesfm-core/src/benchmarks/gift-eval.ts`.
- **WQL** is the mean over q10..q90 of `2 * quantile_loss / mean|y|` across
  finite future positions, matching the fev-bench definition. Windows with
  `sum|y| = 0` produce `NaN` WQL and are excluded from WQL aggregates.
- **80% coverage** is the fraction of finite future positions inside the q10..
  q90 interval.
- **Normalized MASE**: for each config, the candidate and `seasonal-naive`
  window scores are paired by window index; the ratio of their mean MASE is the
  config statistic. The overall score is the geometric mean of positive config
  ratios. This reproduces the leaderboard's `MASE[0.5] / Seasonal_Naive`
  geometric-mean convention on the evaluated subset.

### Deterministic subset selection

`scripts/prepare-gift-eval-subset.py` streams each parquet file and keeps the
`per-config` rows with the smallest `sha1("<config>|<item_id>")`, sorted by
`item_id`. Selection depends only on configuration names and item IDs, so any
machine produces the same subset JSONL; the sample is unbiased with respect to
series values. NaN/inf observations, if any, are serialized as JSON `null`.

## Reproduction

```bash
# 1. Download the GIFT-Eval parquet configurations (requires `huggingface-cli`
#    or any HF mirror; the dataset repo is `Salesforce/GiftEvalParquet`).
#    Example for one configuration:
#    hf download Salesforce/GiftEvalParquet --include "ett1_H_short.parquet" \
#      --local-dir /data/gifteval

# 2. Build the deterministic subset (50 windows per config, ~940 windows)
python3 scripts/prepare-gift-eval-subset.py \
  --input-dir /data/gifteval \
  --output ~/.cache/tsfm-bench/gifteval-subset-50.jsonl \
  --per-config 50

# 3. Obtain the ONNX models
#    TimesFM 2.5: models/timesfm-2.5.onnx (or pnpm export:model)
#    Chronos-2:   pnpm download:chronos2-model --source auto

# 4. Run the head-to-head benchmark (~3.5 min on CPU for the 940-window subset)
pnpm benchmark:gift-eval -- \
  --data ~/.cache/tsfm-bench/gifteval-subset-50.jsonl \
  --timesfm-model models/timesfm-2.5.onnx \
  --chronos-model models/chronos-2.onnx \
  --json docs/benchmark/gift-eval-head-to-head.json \
  --md docs/benchmark/gift-eval-head-to-head.md
```

Useful flags: `--configs a,b` to restrict configs, `--limit-per-config N` for a
fast smoke run, `--models timesfm,chronos2,baselines`, `--max-context 2048`.
Model paths can also come from `TIMESFM_MODEL_PATH` and
`TIMESFM_CHRONOS2_MODEL_PATH`; the subset defaults to
`GIFT_EVAL_SUBSET` / `~/.cache/tsfm-bench/gifteval-subset-50.jsonl`. A window
that fails for one model is recorded in `errors` and skipped from paired
comparisons without shifting other windows.

## Results (940 windows, 2026-12-23)

| Model          | Windows |    MAE |   RMSE |  MASE |    WQL | 80% coverage | normMASE (geo) |
| -------------- | ------: | -----: | -----: | ----: | -----: | -----------: | -------------: |
| TimesFM 2.5    |     940 | 160.61 | 194.92 | 3.364 | 0.3296 |        0.802 |         0.6766 |
| Chronos-2      |     940 | 168.49 | 205.00 | 3.268 | 0.3251 |        0.769 |         0.6631 |
| Seasonal naive |     940 | 228.72 | 273.62 | 4.402 | 0.5018 |        0.129 |          1.000 |
| Naive          |     940 | 309.05 | 373.27 | 5.034 | 0.9877 |        0.115 |          1.000 |

### Head-to-head (paired windows)

| Metric                                    | TimesFM 2.5 vs Chronos-2 | Interpretation                        |
| ----------------------------------------- | ------------------------ | ------------------------------------- |
| WQL ratio (geo mean of per-window ratios) | **1.0305**               | Chronos-2 has ~3.1% lower WQL         |
| WQL win rate (TimesFM wins)               | 421W / 0T / 488L (0.463) | Chronos-2 wins more windows           |
| MAE ratio (geo mean)                      | **0.9841**               | TimesFM has ~1.6% lower MAE           |
| MAE win rate (TimesFM wins)               | 485W / 0T / 455L (0.516) | TimesFM slightly ahead on point error |

Domain breakdown (paired): Chronos-2 leads WQL on Econ/Fin (ratio 1.013),
Energy (1.143), Nature (1.009), Transport (1.002) and Sales (1.009); TimesFM
leads on Healthcare (0.951) and Web/CloudOps (0.978). TimesFM's largest WQL
win is `covid_deaths_D_short` (0.856) and `temperature_rain_D_short` (0.978);
Chronos-2's largest wins are `solar_10T_short` (1.625) and `m4_yearly_A_short`
(1.121). Full per-config and per-domain tables are in
[`gift-eval-head-to-head.md`](./gift-eval-head-to-head.md).

## Relation to the public leaderboard

Leaderboard snapshot (recomputed from `SalesforceAIResearch/gift-eval`
`results/*/all_results.csv`, geometric-mean normalized MASE over 97 configs):

| Model              | Type       | normMASE (geo) |
| ------------------ | ---------- | -------------: |
| Acto-Agent-1       | agentic    |         0.6046 |
| PDM-Nano           | zero-shot  |         0.6370 |
| Chronos-3 (Large)  | pretrained |         0.6372 |
| TimesFM-3          | zero-shot  |         0.6668 |
| TiRex-2-Pretrained | pretrained |         0.6777 |
| Chronos-2          | pretrained |         0.6978 |
| TimesFM-2.5        | zero-shot  |         0.7050 |

Notes on interpreting the subset numbers:

- The subset covers the 21 short-term configurations (horizons 6–48) rather than
  all 97 configurations, so absolute normalized MASE (0.6766 / 0.6631) is lower
  than the full-benchmark values (0.7050 / 0.6978). The ordering is preserved:
  Chronos-2 ahead of TimesFM 2.5, consistent with the full leaderboard.
- The implementation executes the official pretrained weights through our ONNX
  runtime; runtime engineering cannot change the weight-level accuracy ceiling.
  On raw GIFT-Eval accuracy, **timesfm-ts is not SOTA**. Best zero-shot is
  **PDM-Nano (0.6370)**, best pretrained is **Chronos-3 (Large) (0.6372)**,
  TimesFM-3 reaches 0.6668, and Acto-Agent-1 (0.6046) leads overall.
- Paths to close the accuracy gap (tracked as follow-up work):
  1. Add ONNX exports / loaders for TimesFM-3 and Chronos-3 through the same
     backend interface so the runtime can execute newer weights.
  2. Evaluate an ensemble/stacking policy across the two shipped backends
     (TimesFM 2.5 + Chronos-2), using the paired windows from this benchmark
     for out-of-sample validation.
  3. Integrate TiRex-2 / Toto-2 ONNX backends if portable weights become
     available.
- The product-level SOTA claim is limited to the TypeScript/Node/browser
  runtime axis (deterministic output, browser WASM verified in Chromium, full
  protocol/covariate tooling, typed errors), not to raw forecasting accuracy.

## Limitations

- Subset, not full GIFT-Eval: 21 of 97 configurations, at most 50 windows per
  config. Conclusions about relative model ordering are stable, but absolute
  leaderboard gap estimates require the full dataset (the same scripts accept a
  full parquet directory and `--per-config` can be raised).
- Univariate protocol only: Chronos-2's multivariate/covariate features are not
  exercised by GIFT-Eval's univariate evaluation.
- Single deterministic pass with a 2048-step context cap (GIFT-Eval models use
  their own context limits); per-window histories longer than 2048 are
  truncated identically for both models.
- CPU timings are not a throughput comparison; use `pnpm benchmark` for latency
  measurements.
