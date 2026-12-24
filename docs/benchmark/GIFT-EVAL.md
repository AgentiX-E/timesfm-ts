# GIFT-Eval Head-to-Head Benchmark

This document defines how `timesfm-ts` reproduces the public
[GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval) protocol on real
`Salesforce/GiftEvalParquet` windows and compares the three shipped ONNX
backends (TimesFM 2.5 200M, Chronos-2 120M and Chronos-3 Tiny 25M / Mini 46M /
Small 156M) under identical conditions. The primary study covers **all 97
GIFT-Eval configurations** (short, medium and long terms; 4145 windows at 50
per configuration, 4128–4129 scored with finite futures, context capped at
2048), followed by the earlier 21-configuration component ablations (trend differencing,
cross-learning, native context, size scaling, Chronos-3 Base and Large on CPU,
TiRex-2 and Toto-2 ONNX, learned combiners), an offline advisor holdout study
and the gap to the public leaderboard. The latest results are in
[`gift-eval-head-to-head.md`](./gift-eval-head-to-head.md) and the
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
4. running all three backends on the same windows with the same context cap
   and horizon, so head-to-head ratios and ensemble gains are paired.

## Protocol

| Aspect         | Specification                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data source    | `Salesforce/GiftEvalParquet` — one `<config>.parquet` per configuration (or `<config>/train.parquet`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Configurations | Primary study: all 97 configurations (Energy 32, Web/CloudOps 20, Nature 15, Transport 15, Econ/Fin 6, Healthcare 5, Sales 4; short 55, medium 21, long 21). Component ablations: the 21 short-term configurations. The frozen catalogue lives in `packages/timesfm-core/src/benchmarks/gift-eval-configs.ts`                                                                                                                                                                                                                                                                                                                                                           |
| Windows        | Deterministic SHA-1 per-config subsample of up to 50 windows per configuration (4145 windows across the 97 configurations; 4128–4129 scored after masking windows whose futures are entirely NaN); the canonical 97-configuration report scores all 50 per configuration                                                                                                                                                                                                                                                                                                                                                                                                |
| Context        | Most recent `min(history.length, 2048)` observations, identical for every model; NaNs preserved and masked                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Horizon        | Each window's `len(future)` — 6–48 steps (short), 480–600 (medium), 720–900 (long)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Metrics        | MAE, RMSE, MASE (GluonTS seasonality), WQL (per config: summed `2 × pinball loss` over q10..q90 and all windows divided by summed `\|y\|`, i.e. GluonTS `MeanWeightedSumQuantileLoss`), empirical 80% coverage; NaN future labels masked                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Aggregation    | MAE/RMSE/MASE/WQL/80% coverage are macro-averaged over the evaluated configs (equal weight per config); per-config `normMASE = MASE_model / MASE_seasonal-naive` on paired windows; overall `normMASE` = geometric mean over configs                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Backends       | TimesFM 2.5 200M ONNX (`maxContext` 2048); Chronos-2 ONNX (`maxContext` 2048, context NaN-padded left to a multiple of the 16-step output patch); Chronos-3 ONNX (`maxContext` 2048, dynamic-batch graph with `group_ids`, exported by `scripts/export-chronos3-onnx.py`; the 97-configuration report runs Tiny, Mini and Small with cross-learning enabled, Base and Large are measured in the 21-configuration ablations with the same loader)                                                                                                                                                                                                                        |
| Inference mode | CPU only (onnxruntime-node), single deterministic pass. Chronos-3 applies the official pipeline enhancements (negation-symmetric averaging, trend differencing for daily or coarser frequencies matching `predict_df`, 4× context upsampling for histories ≤1024 steps, non-negativity clipping, integer snapping) and cross-learning group attention for graphs with `group_ids` (batches ≤128, grouped within each config by rolling-window index so windows of the same series never share a batch; the batcher also caps rows × padded-patches² at 10M, so 2048-context batches keep 128 rows while 32768-context batches use 2); Chronos-2 uses its graph directly |
| Hardware       | Deterministic CPU runs; timings are not a throughput comparison                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

### Metric details

- **Seasonality** follows `gluonts.time_feature.get_seasonality`
  (`packages/timesfm-core/src/benchmarks/metrics.ts::seasonalityFromFreq`):
  `15T → 96`, `10T → 144`, `H → 24`, `D → 1`, `W → 1`, `M → 12`, `Q → 4`,
  `A → 1`, `B → 5`; multipliers must divide the base period. The `D → 1`
  mapping is the upstream GIFT-Eval/GluonTS behavior and is kept to match the
  leaderboard rather than "fixing" it locally.
- **MASE** is `mean|y - y_hat| / mean|y_t - y_{t-m}|` over finite future
  positions and finite history differences, computed by `scoreGiftEvalWindow`
  in `packages/timesfm-core/src/benchmarks/gift-eval.ts`.
- **WQL** follows GluonTS `MeanWeightedSumQuantileLoss`: within each
  configuration the weighted pinball losses (`2 * quantile_loss` summed over
  q10..q90, windows and finite future positions) are divided by the summed
  `|y|` of the same windows, then averaged over the evaluated configurations
  (97 in the primary study, 21 in the component-ablation subset). Windows
  with `sum|y| = 0` produce `NaN` window WQL and contribute no loss or
  denominator. This reproduces the public leaderboard's
  `mean_weighted_sum_quantile_loss` definition; on the overlapping 21
  configurations, per-config WQL correlates at Pearson **r = 0.997–0.998**
  with the `SalesforceAIResearch/gift-eval` results CSV for Chronos-3
  Tiny/Small/Base (subset means 0.1825 / 0.1747 / 0.1763 vs leaderboard
  21-config means 0.1864 / 0.1808 / 0.1801).
- **80% coverage** is the fraction of finite future positions inside the q10..
  q90 interval.
- **Aggregation**: MAE, RMSE, MASE, WQL and 80% coverage are macro-averaged
  over configurations (equal weight per config), matching the leaderboard's
  mean over dataset configurations.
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
#    Chronos-3:   python3 scripts/export-chronos3-onnx.py \
#                   --model amazon/chronos-3-tiny \
#                   --output models/chronos-3-tiny.onnx
#                 (requires `pip install "chronos-forecasting==3.0.0" torch numpy`;
#                  pass amazon/chronos-3-mini or amazon/chronos-3-small and a
#                  matching --output/--chronos3-model path for size scaling)
#    Chronos-3 Large (1.5B, 3.02 GB fp16 weights) needs a two-step CPU path:
#    export in float16, then promote/quantize for onnxruntime-node:
python3 scripts/export-chronos3-onnx.py --model amazon/chronos-3-large \
  --dtype float16 --output models/chronos-3-large-fp16.onnx --skip-verify
python3 scripts/quantize-chronos3-onnx.py \
  --input models/chronos-3-large-fp16.onnx \
  --output models/chronos-3-large-int8.onnx

# 4. Run all three backends on the same windows (~4 min on CPU for 940 windows)
pnpm benchmark:gift-eval \
  --data ~/.cache/tsfm-bench/gifteval-subset-50.jsonl \
  --timesfm-model models/timesfm-2.5.onnx \
  --chronos-model models/chronos-2.onnx \
  --chronos3-model models/chronos-3-tiny.onnx \
  --json docs/benchmark/gift-eval-head-to-head.json \
  --md docs/benchmark/gift-eval-head-to-head.md

# 5. Score an exported Toto-2 graph on the same subset (ONNX Runtime CPU)
python3 scripts/benchmark-toto2-onnx.py \
  --model models/toto-2.0-313m.onnx \
  --data ~/.cache/tsfm-bench/gifteval-subset-50.jsonl \
  --context 4096 --batch-size 4 --output-json toto2-313m.json
```

Useful flags: `--configs a,b` to restrict configs, `--limit-per-config N` for a
fast smoke run, `--models timesfm,chronos2,chronos3,baselines` to select
backends, `--max-context 2048`, `--chronos3-trend-differencing auto|on|off` (default `auto`),
`--chronos3-cross-learning auto|on|off` (default `auto` = on when the graph
exposes `group_ids`), `--chronos3-batch-size <n>` (default 128; the batcher also
shrinks batches by a row·patch² memory budget so `--max-context 32768` uses two
rows per batch on CPU), `--ensemble-learning-rate` /
`--ensemble-min-weight` for the online Hedge variant, and `--forecast-cache
<file>` to persist or reuse per-window model forecasts. The cache is incremental:
a cache containing TimesFM 2.5 and Chronos-2 forecasts computes only the missing
Chronos-3 forecasts and writes all three back; changing `--chronos3-model` to a
Mini/Small export relabels the rows (e.g. `chronos-3-mini`) automatically. Since
schema 4 the cache is streamed as NDJSON (one header line with the schema,
context cap, cross-learning flag and window signatures, then one
`{m,i,f}` forecast per line) through an atomic temp-file rename, so 97-config ×
50-window runs never materialize a single multi-hundred-MB JSON string (the
earlier single-document serializer hit V8's maximum string length); legacy
schema 1–3 JSON caches stay readable and are upgraded on the next write. Model paths can also come from
`TIMESFM_MODEL_PATH`, `TIMESFM_CHRONOS2_MODEL_PATH` and
`TIMESFM_CHRONOS3_MODEL_PATH`; the subset defaults to `GIFT_EVAL_SUBSET` /
`~/.cache/tsfm-bench/gifteval-subset-50.jsonl`. A window that fails for one
model is recorded in `errors` and skipped from paired comparisons without
shifting other windows.

### Chronos-3 export contract

`scripts/export-chronos3-onnx.py` exports the Apache-2.0 `amazon/chronos-3-*`
weights to fp32 ONNX with dynamic batch and horizon (`context [B,T]` with
`T % 16 == 0`, `future_covariates [B,H]` with `H % 16 == 0`, `group_ids [B]`
int64, output `quantile_preds [B,103,H]`). Distinct group ids reproduce
independent per-row forecasts; identical ids enable cross-learning group
attention across the rows of the batch. It patches only export-hostile
constructs: nanmean → masked sums, arcsinh → log form, unfold → reshape,
boolean `where` → bitwise ops, and moves the final quantile `cummax` to the
runtime (enforced in `Chronos3Forecaster`). It supports the univariate path;
text steering, aggregation heads and future covariates are not exported. The
same script can export `amazon/chronos-3-mini`, `-small`, `-base` and `-large`
once downloaded locally; Mini, Small, Base and Large all run on CPU, with
Large exported in float16 and converted to int8 by
`scripts/quantize-chronos3-onnx.py` (see the Large section below). Legacy
two-input exports remain supported by the forecaster with cross-learning
disabled.

## 97-configuration study (all GIFT-Eval domains, 2026-12-24)

This is the primary protocol. It covers **all 97 GIFT-Eval configurations**
(`packages/timesfm-core/src/benchmarks/gift-eval-configs.ts`: Energy 32,
Web/CloudOps 20, Nature 15, Transport 15, Econ/Fin 6, Healthcare 5, Sales 4;
short 55, medium 21, long 21) instead of only the 21 short-term subset. The
dataset was built with the streaming remote mode of
`scripts/prepare-gift-eval-subset.py` (50 windows per configuration, 4145
windows total, history truncated to 32768 steps, horizons up to 900) and the
canonical report scores **all 4145 windows** (4128–4129 per model after masking
windows whose futures are entirely NaN). Context is capped at 2048 steps for
every model; Chronos-3 Tiny, Mini and Small run the official pipeline with
trend differencing `auto` and cross-learning enabled (128-row batches). Report:
[`gift-eval-head-to-head.json`](./gift-eval-head-to-head.json) (schema 6)
and [`gift-eval-head-to-head.md`](./gift-eval-head-to-head.md). The earlier
10-window pass (939 windows) is superseded by this full 50-window replication;
its numbers are kept only where explicitly labeled as the 10-window pass.

### Overall results (50 windows per configuration, 4145 windows)

| Model                                   | Windows |        MAE |    RMSE |  MASE |        WQL | 80% coverage | normMASE (geo) |
| --------------------------------------- | ------: | ---------: | ------: | ----: | ---------: | -----------: | -------------: |
| **Chronos-3 Small (cross-learning)**    |    4129 |     560.98 |  655.13 | 1.397 |     0.2002 |        0.814 |     **0.6855** |
| Ensemble equal (Ch3 Tiny + Small)       |    4129 |     551.23 |  646.23 | 1.414 | **0.1997** |        0.814 |         0.6897 |
| Ensemble equal (Ch2 + Ch3 Mini + Small) |    4128 |     556.28 |  656.27 | 1.421 |     0.2000 |        0.792 |         0.6900 |
| Ensemble equal (Ch2 + Ch3 Tiny + Small) |    4128 |     561.91 |  661.73 | 1.420 |     0.1998 |        0.793 |         0.6900 |
| Ensemble equal (all five checkpoints)   |    4128 |     553.06 |  654.39 | 1.427 |     0.2012 |        0.795 |         0.6903 |
| Ensemble equal (TimesFM + Chronos-2)    |    4128 |     585.40 |  706.41 | 1.460 |     0.2069 |        0.782 |         0.6997 |
| Ensemble adaptive (Hedge, TF + Ch2)     |    4128 |     578.81 |  696.96 | 1.486 |     0.2103 |        0.781 |         0.7106 |
| Chronos-3 Mini (cross-learning)         |    4129 | **542.20** |  640.65 | 1.440 |     0.2013 |        0.816 |         0.6990 |
| Chronos-3 Tiny (cross-learning)         |    4129 |     559.52 |  659.18 | 1.447 |     0.2016 |        0.817 |         0.7029 |
| Chronos-2                               |    4128 |     604.78 |  732.81 | 1.475 |     0.2056 |        0.758 |         0.7091 |
| TimesFM 2.5                             |    4129 |     578.76 |  696.26 | 1.496 |     0.2162 |        0.798 |         0.7135 |
| Seasonal naive                          |    4129 |     752.11 |  883.28 | 2.001 |     0.3716 |        0.107 |    1.000 (ref) |
| Naive                                   |    4129 |     862.31 | 1032.13 | 2.577 |     0.4329 |        0.103 |    1.000 (ref) |

Chronos-3 Small is the best single checkpoint by normalized MASE (0.6855) and
macro-WQL (0.2002), ahead of Chronos-3 Mini (0.6990), Tiny (0.7029), Chronos-2
(0.7091) and TimesFM 2.5 (0.7135). Chronos-3 Mini has the lowest macro-MAE
(542.20) and 80% coverage is well calibrated for all Chronos-3 checkpoints
(0.814–0.817) and TimesFM 2.5 (0.798). Every model beats seasonal naive by
29–32 percent on normalized MASE. With the scale-shift window diluted across 50
windows, macro-WQL is no longer dominated by one configuration and the single
model ranking is consistent between MASE and WQL (Small best on both). No
equal-weight combination beats Small alone on normalized MASE (the best,
Ch2 + Ch3 Mini + Small and Ch2 + Ch3 Tiny + Small, reach 0.6900 / 0.6897);
the best ensemble WQL is 0.1997 (Ch3 Tiny + Small), only 0.0005 lower than
Small's 0.2002 and at higher MASE/MAE than Mini. Causal Hedge (`ensemble-adaptive`,
TimesFM + Chronos-2) does not lower WQL or normalized MASE.

### By horizon term (50-window sample)

| Term   | Configs | Model                   | Windows |    MAE |  MASE |    WQL | normMASE (geo) |
| ------ | ------: | ----------------------- | ------: | -----: | ----: | -----: | -------------: |
| short  |      55 | TimesFM 2.5             |    2360 | 947.60 | 1.880 | 0.2008 |          0.682 |
| short  |      55 | Chronos-2               |    2359 | 995.82 | 1.852 | 0.1937 |          0.679 |
| short  |      55 | Chronos-3 Tiny (cross)  |    2360 | 914.31 | 1.811 | 0.1913 |          0.678 |
| short  |      55 | Chronos-3 Mini (cross)  |    2360 | 882.77 | 1.806 | 0.1904 |          0.677 |
| short  |      55 | Chronos-3 Small (cross) |    2360 | 916.49 | 1.745 | 0.1906 |          0.665 |
| medium |      21 | TimesFM 2.5             |     905 |  89.85 | 0.918 | 0.2504 |          0.738 |
| medium |      21 | Chronos-2               |     905 |  84.08 | 0.932 | 0.2333 |          0.745 |
| medium |      21 | Chronos-3 Tiny (cross)  |     905 |  91.72 | 0.911 | 0.2275 |          0.725 |
| medium |      21 | Chronos-3 Mini (cross)  |     905 |  91.49 | 0.903 | 0.2264 |          0.718 |
| medium |      21 | Chronos-3 Small (cross) |     905 |  91.29 | 0.884 | 0.2277 |          0.702 |
| long   |      21 | TimesFM 2.5             |     864 | 101.67 | 1.066 | 0.2223 |          0.776 |
| long   |      21 | Chronos-2               |     864 | 101.33 | 1.031 | 0.2094 |          0.755 |
| long   |      21 | Chronos-3 Tiny (cross)  |     864 |  98.10 | 1.031 | 0.2026 |          0.749 |
| long   |      21 | Chronos-3 Mini (cross)  |     864 | 100.92 | 1.020 | 0.2045 |          0.740 |
| long   |      21 | Chronos-3 Small (cross) |     864 |  99.55 | 1.000 | 0.1978 |          0.725 |

Chronos-3 Small leads normalized MASE and WQL on all three horizon terms
(short 0.665 / 0.1906; medium 0.702 / 0.2277; long 0.725 / 0.1978), while
TimesFM 2.5 remains competitive on short-term normalized MASE (0.682) but has
the highest WQL on every term (0.2008 / 0.2504 / 0.2223). Chronos-2 has the
lowest medium-term MAE (84.08) and Chronos-3 Tiny the lowest long-term MAE
(98.10).

### By domain (50-window sample)

| Domain       | Configs | Windows | TimesFM 2.5 | Chronos-2 | Ch3 Tiny | Ch3 Mini | Ch3 Small | Best normMASE |
| ------------ | ------: | ------: | ----------: | --------: | -------: | -------: | --------: | ------------- |
| Econ/Fin     |       6 |     300 |       0.759 |     0.774 |    0.719 |    0.715 |     0.682 | Small         |
| Energy       |      32 |    1368 |       0.842 |     0.812 |    0.810 |    0.797 |     0.789 | Small         |
| Healthcare   |       5 |     136 |       0.581 |     0.567 |    0.549 |    0.532 |     0.576 | Mini          |
| Nature       |      15 |     623 |       0.731 |     0.728 |    0.721 |    0.715 |     0.705 | Small         |
| Sales        |       4 |     200 |       0.617 |     0.608 |    0.602 |    0.600 |     0.597 | Small         |
| Transport    |      15 |     750 |       0.620 |     0.627 |    0.626 |    0.626 |     0.604 | Small         |
| Web/CloudOps |      20 |     768 |       0.635 |     0.652 |    0.654 |    0.663 |     0.634 | Small         |

Cells are geometric-mean per-config normalized MASE over the configs of each
domain (window counts are available windows before NaN-future masking).
Chronos-3 Small wins six of seven domains; Chronos-3 Mini wins Healthcare.
TimesFM 2.5 leads on no domain but stays close on short-term-heavy domains
(Transport 0.620, Sales 0.617). Macro-WQL per domain is available in the JSON
report; the domain-level tables in
[`gift-eval-head-to-head.md`](./gift-eval-head-to-head.md) include the same
breakdown.

### Extreme-window robustness: `bitbrains_fast_storage_5T_short`

The 50-window sample already contains the full robustness set of this
configuration (45 windows with finite futures; 5 windows have all-NaN futures
and are excluded from scoring, and Chronos-2 raises a target-with-no-finite-observations
error on two of them). It still contains one abrupt 16× level drop
(`fastStorage_1248_dim0_window13`: history decays from ~10,500 to ~632,
future ≈ 26) on which Chronos-3 quantile heads overshoot but whose contribution
is diluted by the large `Σ|y|` of the remaining windows:

| Model                   | Windows | 50w normMASE | 50w WQL | 50w MAE | 80% coverage |
| ----------------------- | ------: | -----------: | ------: | ------: | -----------: |
| TimesFM 2.5             |      45 |       0.7332 |  0.5087 |  322.20 |        0.798 |
| Chronos-2               |      45 |       1.9373 |  0.5441 |  367.47 |        0.758 |
| Chronos-3 Tiny (cross)  |      45 |       2.0500 |  0.5801 |  366.97 |        0.817 |
| Chronos-3 Mini (cross)  |      45 |       4.1774 |  0.6646 |  431.41 |        0.816 |
| Chronos-3 Small (cross) |      45 |       3.3211 |  0.6501 |  411.93 |        0.814 |
| Seasonal naive          |      45 |       1.0000 |  1.7384 |  995.63 |        0.107 |

The pathological window is real (the Chronos checkpoints do fail on an abrupt
level drop), but with 45 windows TimesFM 2.5 is the clear winner on that
configuration (normMASE 0.7332 vs 1.94–4.18 for the Chronos models), while the
config-level pooled WQL ratio still shows high variance on a small `Σ|y|`
denominator. Excluding this single configuration (96 configurations)
restores the ordering without changing the leader:

| Model                     | 96-config normMASE | 96-config WQL | 96-config MAE |
| ------------------------- | -----------------: | ------------: | ------------: |
| Chronos-3 Small (cross)   |         **0.6744** |    **0.1955** |        562.53 |
| Chronos-3 Mini (cross)    |             0.6861 |        0.1964 |    **543.35** |
| Chronos-3 Tiny (cross)    |             0.6951 |        0.1976 |        561.52 |
| Chronos-2                 |             0.7017 |        0.2021 |        607.26 |
| TimesFM 2.5               |             0.7133 |        0.2131 |        581.43 |
| Ensemble equal (TF + Ch2) |             0.6952 |        0.2036 |        587.92 |
| Ensemble adaptive         |             0.7040 |        0.2067 |        581.15 |

Excluding that configuration, all five checkpoints are within ~0.018
macro-WQL of each other (0.1955–0.2131), Chronos-3 Small has the best
normalized MASE and macro-WQL, and Chronos-3 Mini the best macro-MAE. The
sensitivity table is reported alongside the primary table because config-level
WQL is a pooled ratio and one configuration can shift macro aggregates.

### Offline adaptive recommendation (validation / holdout)

`scripts/benchmark-advisor.mts` evaluates the orchestration layer's offline
advisor on the same 97-configuration 50-window sample using a deterministic
half split per configuration: even windows are validation evidence (2077
windows) and odd windows are held out (2068 windows; 2059–2060 evaluated per
plan after masking windows without finite futures). Plans are derived only
from validation evidence and scored on the holdout. The table uses the
orchestration scorer (`scoreOrchestrationForecasts`: metrics pooled over
holdout windows; `normalizedMaseForForecasts`: geometric mean of per-configuration
MASE ratios), so its absolute WQL is not comparable to the macro-over-config
table above; plan ranking is the valid comparison.

| Model / plan                                 |        WQL | normMASE (geo) |        MAE | Decisions |
| -------------------------------------------- | ---------: | -------------: | ---------: | --------: |
| chronos-3-small (single, holdout)            |     0.0683 |     **0.6815** | **764.63** |         – |
| chronos-3-mini (single, holdout)             |     0.0689 |         0.6951 |     788.26 |         – |
| chronos-3-tiny (single, holdout)             |     0.0691 |         0.6969 |     822.26 |         – |
| chronos-2 (single, holdout)                  |     0.0714 |         0.7113 |     910.26 |         – |
| timesfm-2.5 (single, holdout)                |     0.0719 |         0.7200 |     858.10 |         – |
| Best fixed model (validation overall)        |     0.0683 |         0.6815 |     764.63 |         0 |
| Heuristic per-config selection (MASE)        |     0.0691 |         0.6819 |     767.34 |        97 |
| Heuristic per-config blend (MASE, T=0.2 K=3) |     0.0678 |         0.6821 |     791.33 |        97 |
| Heuristic per-config selection (WQL)         |     0.0685 |         0.6885 |     767.34 |        97 |
| Heuristic per-config blend (WQL, T=0.2 K=3)  | **0.0677** |         0.6829 |     779.46 |        97 |
| Heuristic selection, gate=0.05 (WQL)         |     0.0682 |         0.6804 |     761.00 |        97 |
| Heuristic blend, gate=0.05 (WQL, T=0.2 K=3)  |     0.0681 |         0.6809 |     761.60 |        97 |
| Heuristic selection, gate=0.08 (MASE)        |     0.0682 |     **0.6791** | **761.19** |        97 |
| Heuristic blend, gate=0.08 (MASE, T=0.2 K=3) |     0.0682 |         0.6800 |     761.68 |        97 |
| Learned router (WQL, select, alpha=1000)     |     0.0707 |         0.6811 |     851.52 |      2068 |
| Learned router (WQL, blend, alpha=1000)      |     0.0704 |         0.6814 |     851.30 |      2068 |
| Learned router (MASE, select, alpha=100)     |     0.0736 |         0.6843 |     933.61 |      2068 |
| Agentic deterministic (WQL, gate=0.05)       |     0.0685 |         0.6885 |     767.34 |        97 |
| Agentic deterministic (MASE, gate=0.05)      |     0.0691 |         0.6819 |     767.34 |        97 |

With 25 validation windows per configuration, the best fixed model
(Chronos-3 Small, selected on validation) remains the best plan on normalized
MASE and MAE. Per-config selection is within 0.0004 normalized MASE of Small
but loses WQL (0.0691 / 0.0685 vs 0.0683); the softmax blend improves holdout
WQL slightly (0.0677–0.0678, 0.0005–0.0006 below Small) at a cost of 15–27 MAE
and 0.0006–0.0014 normalized MASE. This is the honest larger-sample result and
it differs from the earlier 10-window pass (5 validation windows per
configuration), where the same MASE-evidence blend reached 0.6537 / 0.0506 /
157.42 and beat Small (0.6560 / 0.0521 / 169.68) on all three metrics
(selection 0.6562 / 0.0519 / 159.41). The difference is selection noise:
validation and holdout per-configuration MASE winners agree on only 45 of 97
configurations (validation winners: Small 53, Mini 15, Chronos-2 13, TimesFM
10, Tiny 6; holdout winners: Small 41, Chronos-2 17, Mini 15, Tiny 14,
TimesFM 10), even though both distributions centre on Small. A config-level
router has little exploitable signal on this split, consistent with FairAMO's
bound that orchestration over frozen candidates improves MASE by less than 6%
relative to the best single model. The deterministic heuristics remain
available (`policy: 'select'` is the backward-compatible default;
`policy: 'blend'` is a WQL-leaning trade-off), and the library does not
overfit defaults to either split.

A confidence gate (`--heuristic-min-confidence`) makes low-margin groups
inherit the default model and recovers most of the selection overfitting: on
the WQL objective a 0.05 gate (80/97 groups gated) scores 0.0682 / 0.6804 /
761.00 (blend 0.0681 / 0.6809 / 761.60) and on the MASE objective a 0.08 gate
(88/97 gated) scores 0.0682 / 0.6791 / 761.19 (blend 0.0682 / 0.6800 / 761.68),
beating Small and ungated selection on all three holdout metrics. The gain
over Small is not statistically significant under paired config-cluster
bootstrap (normalized-MASE delta -0.0010, 95% CI [-0.0121, +0.0102],
P(better) 0.56; versus ungated selection P(better) 0.99), and an inner
validation split selected larger thresholds (0.15–0.2) that did not
consistently beat Small, so the gate is opt-in (`minConfidence: 0` default).

#### Gate stability across validation splits

`scripts/benchmark-gate-stability.mts` sweeps the gate on deterministic
random stratified splits of the same 97 × 50 cache: validation fractions
0.2/0.3/0.5/0.7/0.8 per configuration, five seeds per fraction and gates
`0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2`. Mean deltas versus Chronos-3 Small
over the five seeds (mean normMASE delta / mean WQL delta / mean gated groups;
`0.2` has 828 validation / 3317 holdout windows, `0.5` 2077/2068, `0.8`
3317/828):

| Validation fraction | Objective | Gate 0                | Gate 0.05              | Gate 0.08              |
| ------------------: | --------- | --------------------- | ---------------------- | ---------------------- |
|                 0.2 | WQL       | +0.0005 / +0.0012 / 0 | +0.0025 / +0.0007 / 73 | +0.0023 / +0.0005 / 85 |
|                 0.3 | WQL       | -0.0039 / +0.0006 / 0 | -0.0038 / +0.0002 / 74 | -0.0043 / +0.0002 / 86 |
|                 0.5 | WQL       | -0.0062 / +0.0018 / 0 | -0.0020 / +0.0010 / 79 | -0.0021 / +0.0011 / 87 |
|                 0.7 | WQL       | -0.0010 / +0.0004 / 0 | -0.0011 / -0.0002 / 80 | -0.0025 / -0.0001 / 89 |
|                 0.8 | WQL       | +0.0031 / +0.0002 / 0 | -0.0001 / -0.0002 / 82 | -0.0034 / -0.0002 / 90 |
|                 0.2 | MASE      | +0.0015 / +0.0003 / 0 | +0.0024 / +0.0001 / 76 | +0.0014 / +0.0001 / 87 |
|                 0.3 | MASE      | -0.0003 / +0.0004 / 0 | -0.0042 / -0.0001 / 79 | -0.0042 / -0.0001 / 88 |
|                 0.5 | MASE      | -0.0050 / +0.0004 / 0 | -0.0048 / -0.0001 / 80 | -0.0044 / -0.0001 / 89 |
|                 0.7 | MASE      | -0.0051 / -0.0002 / 0 | -0.0051 / -0.0002 / 83 | -0.0044 / -0.0002 / 89 |
|                 0.8 | MASE      | -0.0048 / -0.0007 / 0 | -0.0038 / -0.0003 / 82 | -0.0038 / -0.0003 / 89 |

On the primary 50/50 random split (25 validation windows per configuration,
seed 0, 2000 paired config-cluster resamples) every gate's normalized-MASE
interval crosses zero versus Small: WQL objective gate 0.05 Δ normMASE -0.0001
(95 % CI [-0.0117, +0.0100], P 0.494), Δ WQL -0.0011 ([-0.0029, +0.0000],
P 0.964), gate 0.08 Δ normMASE -0.0035 ([-0.0115, +0.0005], P 0.630), Δ WQL
-0.0001 (P 0.952); MASE objective gate 0.02 Δ normMASE -0.0037 ([-0.0153,
+0.0068], P 0.754), Δ WQL -0.0017 ([-0.0040, -0.0001], P 0.983), gate 0.05
Δ normMASE -0.0033 ([-0.0147, +0.0067], P 0.733), Δ WQL -0.0011 (P 0.957).
Gates of 0.15–0.2 gate 94–97 % of groups and reduce to the default model
(effect 0). At fraction 0.2 every positive gate worsens normalized MASE,
because thin validation evidence makes the threshold discard genuine winners.
The 5-seed win rates vary from 20 % to 100 % across cells; the decision is to
keep `minConfidence: 0` as the default and document `0.05` as the opt-in
trade-off for hosts with at least ~12–15 validation windows per group.

#### Agentic advisor acceptance

`scripts/benchmark-advisor.mts --agentic --bootstrap-samples 2000` evaluates
the deterministic `AgenticAdvisor` on the same alternating 25/25 split (8-step
trace: `model_overview`, `bootstrap_margins`, five `evaluate_candidate` calls
and `submit_plan`). On the WQL objective bootstrap screening flags 12/97
significant groups and validation WQL ranks `select` 0.062015 < `blend`
0.062400 < `select+gate` 0.062959 < `blend+gate` 0.063139 < `select+groups`
0.063759, so the loop submits `select`: holdout WQL 0.0685, normMASE 0.6885,
MAE 767.34 (97 decisions), identical to heuristic selection (paired bootstrap
versus best-fixed: Δ normMASE +0.0070, 95 % CI [-0.0067, +0.0209], P 0.148;
Δ WQL -0.0033, [-0.0080, +0.0002], P 0.970). On the MASE objective 14/97
groups are significant, `select` wins validation (MASE 1.159937, normMASE
0.6478) and reaches holdout 0.0691 / 0.6819 / 767.34, again identical to
heuristic selection (versus best-fixed Δ normMASE +0.0004, [-0.0124, +0.0123],
P 0.477; Δ WQL -0.0016, [-0.0037, +0.0001], P 0.966). The agentic layer is
therefore accepted as an auditable, injectable tool loop that reproduces the
heuristic baseline on this protocol, not as a free accuracy gain; the
validation/holdout disagreement between `select` and `blend` is within noise.

The live `agentic-llm` path was validated through
`.github/workflows/llm-advisor.yml` (`advisor=agentic-llm`, DeepSeek
`deepseek-chat`, 97-configuration 4-window subset, 192/192 windows). Run
`51585859256` returned a 7-step trace that recovered from two invalid tool
calls but submitted a degenerate gate-0.9 candidate (all 97 groups default,
WQL 0.0482 / normMASE 0.6735 / MAE 211.11, equal to best-fixed Tiny). After the
default prompt was extended to require evaluating the baseline `select`
candidate and to document valid tool arguments (commit `cfeaa03`), run
`51586882517` finished in 5 steps (`select` → `bootstrap_margins` → gated and
group-restricted candidates → `submit_plan` for `select`) and matched the
heuristic selection at WQL 0.0478 / normMASE 0.6701 / MAE 210.25, beating
best-fixed Tiny (0.0482 / 0.6735 / 211.11).

The built-in ridge learned router (`--learned-router`, 60 label-free features
per series, 2068 per-series decisions, ridge penalty chosen by 5-fold grouped
cross-validation on validation windows) does not beat the best fixed model
either. On the WQL objective (`alpha=1000`) it reaches normMASE 0.6811 (0.0004
below Small) but WQL 0.0707 and MAE 851.52; on the MASE objective (`alpha=100`)
it reaches 0.6843 / 0.0736 / 933.61; blending the top-K predictions with
softmax weights (`--learned-mode blend`, `alpha=1000`) changes nothing
(0.6814 / 0.0704 / 851.30), so the loss is in the predicted ordering, not the
decision rule. Per-series freedom overfits 25-window
validation evidence: the series/regime features are weakly predictive and the
heuristic's implicit default to Small is a stronger prior. Offline experiments
with a 155-feature set confirm the ceiling: ridge reached 0.6802 (WQL
objective) / 0.6828 (MASE objective), compact 60-feature ridge 0.6812 / 0.6849
and group-only ridge 0.6835 / 0.6845; grouped-CV tuned XGBoost reached 0.6779
/ WQL 0.0668 / MAE 761.81 (WQL objective) and 0.6798 / 0.0683 / 764.84 (MASE
objective), with paired bootstrap intervals crossing zero against Small
(delta -0.0035, 95% interval [-0.0123, +0.0015], P(better) 0.771; delta
-0.0016, 95% interval [-0.0047, +0.0007], P(better) 0.873). Confidence gating
the ridge router against the heuristic reached 0.6790–0.6795 normMASE on the
MASE objective (delta -0.0021, 95% interval [-0.0131, +0.0081], P 0.64) but
degraded WQL/MAE (0.0728–0.0729 / 928–934), and no gate beat Small on
normalized MASE on the WQL objective. The library ships
the trainable, serializable router (`LearnedRouterModel`,
`LearnedRouterAdvisor`, `buildLearnedRouterSamples`) but no pre-fitted weights;
hosts train on their own backtests and inject it via `ForecastAdvisor`.

On the full 50-window sample an in-sample per-configuration oracle over the
five checkpoints reaches normalized MASE **0.6598** (macro WQL 0.1967, MAE
518.87; selecting by WQL instead gives 0.6680 / 0.1933 / 516.21). On the
holdout half the per-configuration oracle is **0.6634** (2.65% below Small's
0.6815) and the per-window oracle is **0.6206** (8.9% below), upper bounds on
routing headroom that would require substantially better validation evidence
than 25 windows per configuration to realize. The optional `--llm` path uses an
OpenAI-compatible endpoint, sends only series profiles and metric evidence
(`buildAdvisorInput`; no raw observations or labels), validates the returned
JSON plan strictly and falls back to the heuristic plan on failure. The
focused `.github/workflows/llm-advisor.yml` workflow scores Chronos-3 Tiny and
Small on a 97-configuration, 4-window subset (192 validation / 192 holdout
windows, context cap 2048) and evaluates the live advisor. With the minimal
plan schema (per-decision rationale and confidence optional), DeepSeek
`deepseek-chat` returned valid plans in runs `51557892379` and `51567170641`
(90 s timeout, `max_tokens` 8192): 97 `select` decisions (66 small / 31 tiny)
matching the heuristic on every group, WQL 0.0478, normMASE 0.6701 and MAE
210.25 on the holdout half (single Tiny 0.0482 / 0.6735 / 211.11; Small 0.0492
/ 0.6775 / 232.29). Zhipu `glm-4-flash` also returned a valid 97-decision plan
in run `51565995623` (300 s timeout, `max_tokens` 8192), but selected Tiny for
every group (31/97 agreement with the heuristic) and scored 0.0482 / 0.6735,
equal to best-fixed Tiny; verbose per-decision rationales had overflowed the
cap (`finish_reason=length` at 8192 and 16384 tokens), and `glm-4.5-flash`
timed out after 240 s. Earlier 97-configuration runs fell back to the heuristic
plan (DeepSeek HTTP 401, Zhipu 60 s timeout). A live LLM plan is therefore
measured on both providers, while the deterministic heuristic remains the
default because it matches or beats both. With heterogeneous candidates
(`models=all`: TimesFM 2.5, Chronos-2, Chronos-3 Tiny/Small; run `51574381530`,
DeepSeek `deepseek-chat`, 180 s timeout, `max_tokens` 8192) the LLM returned 95
`select` decisions plus 2 omitted groups inheriting `defaultModel`
`chronos-2`, matched the heuristic on all 97 groups and routed across all four
models (42 Small, 22 Chronos-2, 18 TimesFM, 13 Tiny): WQL 0.0487, normMASE
0.6721, MAE 214.67 on the 192-window holdout, versus best-fixed Chronos-2
(0.0469 / 0.6871 / 212.40) and heuristic blend (0.0472 / 0.6674 / 211.24).

### Reproduction

```bash
# 1. Stream all 97 configurations from the Hugging Face dataset repo
python3 scripts/prepare-gift-eval-subset.py \
  --remote-base-url https://huggingface.co/datasets/Salesforce/GiftEvalParquet/resolve/main \
  --output ~/.cache/tsfm-bench/gifteval-97subset-50.jsonl \
  --per-config 50 --max-history 32768

# 2. Run all backends on identical windows (all 50 per configuration)
pnpm exec tsx scripts/gift-eval-benchmark.mts \
  --data ~/.cache/tsfm-bench/gifteval-97subset-50.jsonl \
  --limit-per-config 50 --max-context 2048 \
  --timesfm-model models/timesfm-2.5.onnx \
  --chronos-model models/chronos-2.onnx \
  --chronos3-model models/chronos-3-tiny.onnx \
  --chronos3-model models/chronos-3-mini.onnx \
  --chronos3-model models/chronos-3-small.onnx \
  --forecast-cache ~/.cache/tsfm-bench/cache-97x50.json \
  --json docs/benchmark/gift-eval-head-to-head.json \
  --md docs/benchmark/gift-eval-head-to-head.md

# 3. Evaluate the offline heuristic, agentic and optional LLM advisors
pnpm exec tsx scripts/benchmark-advisor.mts \
  --data ~/.cache/tsfm-bench/gifteval-97subset-50.jsonl \
  --cache ~/.cache/tsfm-bench/cache-97x50.json --limit-per-config 50 \
  --metric mase --blend-temperature 0.2 --blend-top-k 3 \
  --agentic --bootstrap-samples 2000 \
  --json advisor-report.json --md advisor-report.md

# 4. Sweep the confidence gate across validation splits
pnpm exec tsx scripts/benchmark-gate-stability.mts \
  --data ~/.cache/tsfm-bench/gifteval-97subset-50.jsonl \
  --cache ~/.cache/tsfm-bench/cache-97x50.json --metric wql \
  --json gate-stability.json --md gate-stability.md
```

The full 97×50 run takes ≈2 h on the sandbox CPU for TimesFM 2.5 and ≈0.6 h
for all four Chronos checkpoints combined; the incremental schema 4 NDJSON
cache makes the run resumable per model.

## 21-configuration subset results (940 windows, 2026-12-23)

Canonical report: Chronos-3 uses the official `predict_df` pipeline defaults
including trend differencing for daily or coarser frequencies
(`--chronos3-trend-differencing auto`) and cross-learning group attention
(`--chronos3-cross-learning auto`, enabled for graphs with `group_ids`).
Metrics follow the official config-level WQL and macro-over-config aggregation
defined above.

| Model                               | Windows |        MAE |       RMSE |      MASE |        WQL | 80% coverage | normMASE (geo) |
| ----------------------------------- | ------: | ---------: | ---------: | --------: | ---------: | -----------: | -------------: |
| TimesFM 2.5                         |     940 |     155.03 |     190.65 |     3.355 |     0.1913 |        0.803 |         0.6765 |
| Chronos-2                           |     940 |     161.41 |     198.34 |     3.260 |     0.1799 |        0.770 |         0.6621 |
| **Chronos-3 Tiny (cross-learning)** |     940 | **146.70** | **182.33** | **3.135** | **0.1798** |    **0.834** |     **0.6520** |
| Ensemble equal (TF + Ch2)           |     940 |     154.56 |     190.38 |     3.252 |     0.1822 |        0.791 |         0.6580 |
| Ensemble Hedge (TF + Ch2)           |     940 |     157.03 |     193.37 |     3.274 |     0.1798 |        0.786 |         0.6573 |
| Ensemble equal (TF + Ch3)           |     940 |     147.90 |     183.28 |     3.224 |     0.1835 |        0.820 |         0.6540 |
| Ensemble equal (Ch2 + Ch3)          |     940 |     150.47 |     186.87 |     3.151 | **0.1776** |        0.801 |         0.6484 |
| Ensemble equal (TF + Ch2 + Ch3)     |     940 |     149.56 |     185.50 |     3.196 |     0.1802 |        0.802 |         0.6498 |
| Seasonal naive                      |     940 |     246.02 |     298.30 |     4.428 |     0.3344 |        0.116 |          1.000 |
| Naive                               |     940 |     318.09 |     387.75 |     5.000 |     0.3807 |        0.104 |          1.000 |

### Chronos-3 Tiny (25M, Apache-2.0)

With cross-learning group attention under the official GIFT-Eval aggregation,
Chronos-3 Tiny beats both shipped backends on every metric: MAE **146.70** (vs
155.03 TimesFM 2.5, 161.41 Chronos-2), RMSE **182.33**, MASE **3.135** (vs
3.355 / 3.260), macro WQL **0.1798** (vs 0.1913 / 0.1799), 80% coverage
**0.834** (vs 0.803 / 0.770) and `normMASE (geo)` **0.6520** (vs 0.6765 /
0.6621). On the paired windows the WQL geometric-mean ratio is **0.9206** vs
TimesFM 2.5 (544W/365L) and **0.9478** vs Chronos-2 (507W/402L), with MAE
ratios **0.9217** / **0.9219** (win rates 0.593 / 0.573).

Domain-level WQL (macro over the configs of each domain): Tiny leads Econ/Fin
(0.0566 vs 0.0620 TimesFM / 0.0605 Chronos-2), Healthcare (0.0301 vs 0.0316 /
0.0359), Nature (0.2781 vs 0.2806 / 0.2809), Sales (0.5799 vs 0.5927 / 0.5951)
and Web/CloudOps (0.1762 vs 0.1767 / 0.1914); Chronos-2 leads Energy (0.1883 vs
0.2070 / 0.2408) and Transport (0.1409 vs 0.1410 / 0.1420). Full tables are in
[`gift-eval-head-to-head.md`](./gift-eval-head-to-head.md).

### Chronos-3 trend differencing ablation

The official pipeline also includes trend differencing: contexts that are close
to a least-squares line (R² ≥ 0.7) or monotone running totals are re-forecast
from their first differences, and the two quantile forecasts are averaged via
the cumulative-spread rule of `chronos.chronos3.trend.cumulate`. The official
`predict()` default is off, while `predict_df()` / `predict_fev()` enable it
for daily or coarser frequencies. Evaluating the `auto` mode (matching
`predict_df`) against `off` on the same 940 windows:

| Checkpoint | Mode |    MAE |      MASE |        WQL | 80% coverage | normMASE (geo) |
| ---------- | ---- | -----: | --------: | ---------: | -----------: | -------------: |
| Tiny       | off  | 156.93 |     3.090 |     0.1834 |        0.854 |         0.6646 |
| Tiny       | auto | 151.26 |     3.144 |     0.1825 |        0.855 |         0.6603 |
| Mini       | off  | 150.43 |     3.049 |     0.1774 |        0.867 |         0.6457 |
| Mini       | auto | 149.59 |     3.100 |     0.1774 |        0.860 |         0.6448 |
| Small      | off  | 153.29 | **2.976** |     0.1752 |        0.865 |         0.6446 |
| Small      | auto | 151.51 |     3.051 | **0.1747** |        0.860 |     **0.6422** |

Trend differencing improves MAE and config-averaged `normMASE` for every size
(Tiny 156.93 → 151.26, normMASE 0.6646 → 0.6603; Small 153.29 → 151.51,
normMASE 0.6446 → 0.6422) and lowers WQL marginally; pooled MASE rises
slightly (driven by M4 yearly and COVID-deaths configs where the differenced
median path is less accurate) and coverage narrows by ~0.5–1.2 points. The
same rule is verified against the official PyTorch pipeline on a trending
synthetic series (max absolute difference within float32 tolerance). The
forecaster exposes `trendDifferencing` (default `false`, matching `predict`)
and `trendMinR2` / `trendMinObservations`, plus a per-forecast override; the
benchmark selects `auto` by default and can ablate with
`--chronos3-trend-differencing on|off`. The table uses independent forecasts
(cross-learning off) so the effect of trend differencing is isolated.

### Chronos-3 cross-learning group attention

The official `predict_df` / `predict_fev` pipeline runs with
`cross_learning=True`: the exporter emits a dynamic-batch graph with `context
[B,T]`, `future_covariates [B,H]` and `group_ids [B]` int64 → `quantile_preds
[B,103,H]`, and rows that share a group id attend to each other in the
group-attention layers. `Chronos3Forecaster` exposes `crossLearning` and
`batchSize` (default 128) plus the `supportsCrossLearning` getter, and mirrors
the official pipeline: rows are left NaN-padded to a common length, the batch
is chunked by `batchSize`, upsampling is decided per group, symmetric averaging
applies to non-floored rows, trend differencing runs only on the trending
subset as an independent group, and clipping/snapping/all-NaN fallback are per
row. Legacy two-input exports keep working with cross-learning disabled.

Numerical parity against the official PyTorch `cross_learning=True` pipeline
was verified for Tiny and Small: max absolute difference 1.0 (one integer
rounding step) with relative error ≤4.6e-4, and identical first-step medians to
1e-3. The benchmark batches within each configuration, grouping by rolling
window index so different windows of the same series never share a batch
(`--chronos3-cross-learning auto|on|off`; the cache schema stores the resolved
setting and invalidates cached Chronos-3 forecasts when it changes).

| Checkpoint | Mode |        MAE |       RMSE |      MASE |        WQL | 80% coverage | normMASE (geo) |
| ---------- | ---- | ---------: | ---------: | --------: | ---------: | -----------: | -------------: |
| Tiny       | off  |     151.26 |     187.73 |     3.143 |     0.1825 |        0.855 |         0.6603 |
| Tiny       | on   | **146.70** | **182.33** | **3.135** | **0.1798** |        0.834 |     **0.6520** |
| Mini       | off  |     149.59 |     186.50 |     3.100 |     0.1774 |        0.860 |         0.6448 |
| Mini       | on   |     145.13 |     181.12 |     3.048 |     0.1756 |        0.833 |         0.6398 |
| Small      | off  |     151.51 |     186.62 |     3.051 |     0.1747 |        0.860 |         0.6422 |
| Small      | on   | **142.70** | **176.26** | **2.933** | **0.1725** |        0.834 |     **0.6153** |
| Base       | off  |     163.67 |     201.40 |     3.510 |     0.1763 |        0.855 |         0.6608 |
| Base       | on   |     164.80 |     203.98 |     3.411 |     0.1756 |        0.823 |         0.6492 |

Cross-learning improves MASE, WQL and normMASE for every checkpoint, and
also MAE/RMSE for Tiny, Mini and Small: Tiny MAE −4.55, RMSE −5.40, MASE
−0.008, WQL −0.0027, normMASE −0.0083 (paired WQL ratio 0.9713, 507W/346L;
MASE/MAE ratio 0.9797); Mini MAE −4.46, RMSE −5.38, MASE −0.051, WQL −0.0018,
normMASE −0.0050 (paired WQL ratio 0.9753, 505W/341L; MASE/MAE ratio 0.9927);
Small MAE −8.82, RMSE −10.36, MASE −0.117, WQL −0.0022, normMASE −0.0269
(paired WQL ratio 0.9508, 553W/296L; MASE/MAE ratio 0.9684); Base MASE −0.099,
WQL −0.0007, normMASE −0.0116 (paired WQL ratio 0.9673, 522W/325L; MASE/MAE
ratio 0.9786) while its MAE rises 1.13, RMSE 2.58 and coverage falls to
0.823. Coverage
narrows by ~2 points everywhere because group attention sharpens the quantile
spread. Mini and Small used the canonical 128-row (≤50 rows per group)
batches; Base cross-learning used `--chronos3-batch-size 16` because a
128-row batch exceeded the 8 GB sandbox at window 464 of 940 (the same
cross-learning semantics, with groups of at most 16 rows, 7m31s wall time,
4.5 GB peak RSS).

Per-config wins for Tiny include `bizitobs_l2c` (WQL 0.2009 → 0.1762),
`m4_hourly` (MAE 313.3 → 210.0) and `m4_yearly` (normMASE 0.868 → 0.803);
regressions are `m4_daily` (normMASE 0.865 → 0.953), `m4_weekly` (0.741 →
0.777) and `solar_10T` (WQL 0.3489 → 0.3559). For Small the largest gains are
`m4_daily` (WQL 0.0366 → 0.0231, MAE 293.5 → 187.4, normMASE 1.351 → 0.910),
`m4_yearly` (WQL 0.0962 → 0.0884, MAE 863.1 → 779.3, normMASE 0.869 → 0.742),
`ett1_D` (0.2741 → 0.2678), `jena_weather` (0.0438 → 0.0390) and `bizitobs`
(0.1806 → 0.1694); `car_parts` (0.8296 → 0.8519) and `m4_monthly` (0.1031 →
0.1046) regress slightly. For Mini the largest gains are `m4_hourly` (MAE
311.6 → 224.9, WQL 0.0178 → 0.0140), `m4_yearly` (normMASE 0.856 → 0.782) and
`m4_daily` regresses (normMASE 0.899 → 0.974). Base gains on `m4_yearly`
(normMASE 0.865 → 0.769), `m4_hourly` (MAE 289.5 → 268.7), `ett1_15T` (WQL
0.1384 → 0.1351) and `jena_weather` (0.0410 → 0.0392) but regresses on
`m4_daily` (WQL 0.0684 → 0.0789) and `ett1_D` (0.2838 → 0.2944).

Small with cross-learning reaches `normMASE` **0.6153** and macro WQL
**0.1725**, the best values in this repository's CPU study and, on the
21-config subset, below the full-leaderboard scores of PDM-Nano (0.6370) and
Chronos-3 Large (0.6372); the subset is not directly comparable with the
97-config leaderboard (see below).

### Chronos-3 size scaling (Tiny / Mini / Small / Base on CPU)

All CPU-feasible Apache-2.0 checkpoints were exported with
`scripts/export-chronos3-onnx.py` and evaluated with the canonical trend
differencing mode by changing only `--chronos3-model` (TimesFM 2.5 and
Chronos-2 forecasts reused from the same cache), both with cross-learning off
and on. Mini, Small and Base were re-exported with the dynamic-batch
`group_ids` input; Base uses the low-memory dynamo + external-data path (the
default legacy exporter needs more than 8 GB RAM) and runs on CPU at ~2.4 GB
RSS per single-row pass:

| Checkpoint | Params |  ONNX size | Mode |        MAE |   RMSE |      MASE |        WQL | 80% coverage | normMASE (geo) |
| ---------- | -----: | ---------: | ---- | ---------: | -----: | --------: | ---------: | -----------: | -------------: |
| Tiny       |    25M |   67.6 MiB | off  |     151.26 | 187.73 |     3.143 |     0.1825 |        0.855 |         0.6603 |
| Tiny       |        |            | on   | **146.70** | 182.33 |     3.135 |     0.1798 |        0.834 |         0.6520 |
| Mini       |    46M |  130.1 MiB | off  |     149.59 | 186.50 |     3.100 |     0.1774 |        0.860 |         0.6448 |
| Mini       |        |            | on   |     145.13 | 181.12 |     3.048 |     0.1756 |        0.833 |         0.6398 |
| Small      |   156M |  459.7 MiB | off  |     151.51 | 186.62 |     3.051 | **0.1747** |        0.860 |         0.6422 |
| Small      |        |            | on   | **142.70** | 176.26 | **2.933** | **0.1725** |        0.834 |     **0.6153** |
| Base       |   473M | 1463.1 MiB | off  |     163.67 | 201.40 |     3.510 |     0.1763 |        0.855 |         0.6608 |
| Base       |        |            | on   |     164.80 | 203.98 |     3.411 |     0.1756 |        0.823 |         0.6492 |

Independent capacity improves the probabilistic metrics with checkpoint size
(WQL 0.1825 → 0.1774 → 0.1747, MASE 3.143 → 3.100 → 3.051, normMASE 0.6603 →
0.6448 → 0.6422) while MAE is non-monotonic (Mini best at 149.59, Small
151.51). Mini is the cost-effective default upgrade; Small costs ~105s on the
same CPU for 940 windows at the 2048-step cap. Cross-learning preserves the
ordering—Small (0.6153) < Mini (0.6398) < Base (0.6492) < Tiny (0.6520)—and
Small with cross-learning is the best single configuration in the study. Base
at the shared 2048-step cap shows the cost of truncation: long-history trend
configurations (notably `m4_daily`) lose most of the context the 473M model was
trained on, so its MAE/MASE and normalized MASE regress despite a competitive
WQL; the native-context ablation below isolates this protocol effect.

### Native-context ablation (model context limit vs shared 2048 cap)

The official GIFT-Eval notebooks feed each model its full native context
(TimesFM 2.5 up to 15360, Chronos-2 8192, Chronos-3 32768) instead of a
shared cap. Recomputing only the 345 windows whose history exceeds 2048 with
`--max-context` set to `32768` (shorter histories are unchanged) gives:

| Checkpoint | Context cap |        MAE |      MASE |        WQL | 80% coverage | normMASE (geo) |
| ---------- | ----------: | ---------: | --------: | ---------: | -----------: | -------------: |
| Tiny       |        2048 |     151.26 |     3.144 |     0.1825 |        0.855 |         0.6603 |
| Tiny       |       32768 |     151.23 |     3.144 |     0.1826 |        0.855 |         0.6594 |
| Small      |        2048 |     151.51 |     3.051 | **0.1747** |        0.860 |         0.6422 |
| Small      |       32768 | **149.38** | **3.026** |     0.1764 |        0.856 |     **0.6407** |
| Base       |        2048 |     163.67 |     3.510 |     0.1763 |        0.855 |         0.6608 |
| Base       |       32768 |     158.00 |     3.428 |     0.1763 |        0.857 |         0.6542 |

For Tiny the native context is essentially neutral (normMASE −0.0009, WQL
+0.0001). For Small it improves MAE by 2.13, MASE by 0.025 and normMASE by
0.0015 (driven by long-history Energy/Nature configs), while WQL rises 0.0017
because 32768-step contexts on sparse near-zero-target rows widen quantile
intervals that the |y|-normalized metric penalizes. Base benefits most in
point accuracy (MAE −5.67, MASE −0.082, normMASE −0.0066) with neutral WQL
(0.1763), confirming that its 2048-cap regression is truncation rather than
capacity; the shared-2048 cap is
therefore kept for the canonical head-to-head, with native context available
through `--max-context`.

Cross-learning at native context (Small, `--max-context 32768`): recomputing
all 940 windows with `--chronos3-cross-learning on` and the memory-aware
batcher (two rows per 32768-step batch, 10m13s, 5.0 GB RSS) gives:

| Small variant  | Context cap |        MAE |       RMSE |      MASE |        WQL | 80% coverage | normMASE (geo) |
| -------------- | ----------: | ---------: | ---------: | --------: | ---------: | -----------: | -------------: |
| independent    |       32768 |     149.38 |     184.52 |     3.026 |     0.1764 |        0.856 |         0.6407 |
| cross-learning |        2048 |     142.70 |     176.26 | **2.933** | **0.1725** |        0.834 |     **0.6153** |
| cross-learning |       32768 | **142.07** | **175.72** |     2.935 |     0.1741 |        0.833 |         0.6164 |

Native context does not stack with cross-learning: relative to cross-learning
at 2048 it lowers MAE by 0.62 and RMSE by 0.54, but MASE rises 0.002, WQL
0.0016 and normMASE 0.0011 (paired WQL ratio 1.0001, 198W/199L; MASE/MAE ratio
1.0046, 192W/215L across the 397 windows whose forecasts change). Per-config
gains are `jena_weather` (WQL 0.0390 → 0.0353), `m4_daily` (0.0231 → 0.0226)
and `us_births` (0.0159 → 0.0151); regressions are `solar_10T` (0.2587 →
0.2943) and `ett1_15T` (0.1332 → 0.1367). Cross-learning at the shared 2048
cap therefore remains the canonical configuration; the batcher keeps 128-row
batches at 2048 and shrinks to 2 rows at 32768 through the
`CHRONOS3_CROSS_LEARNING_PATCH_BUDGET` row·patch² limit (override with
`--chronos3-batch-size`).

### Chronos-3 Large (1.5B) on CPU: float16 export and int8 quantization

Chronos-3 Large (`amazon/chronos-3-large`, Apache-2.0; 36 layers, `d_model`
1536, 24 heads, 32768-step native context, 3.02 GB of fp16 safetensors) is the
largest public Chronos-3 checkpoint and the pretrained leader (full-leaderboard
normMASE 0.6372). A float32 export cannot fit in the 8 GB sandbox: loading
the checkpoint reaches ~6.3 GB RSS and the export is killed (SIGKILL, 12 MiB
free). The reproducible CPU path is therefore two-step:

1. **Float16 export** — `scripts/export-chronos3-onnx.py --dtype float16`
   loads the checkpoint with `dtype=torch.float16` (~1.0 GB RSS) and exports
   in 190.8 s to a 31 MiB graph plus 2.90 GB of external fp16 data. ONNX
   Runtime's CPU provider cannot execute that graph (no fp16 `MatMul` kernel
   and no CPU `CastLike` kernel; every run is killed after `Could not find a
CPU kernel ... CastLike`).
2. **Streaming fp16 → fp32 / int8 conversion** —
   `scripts/quantize-chronos3-onnx.py` rewrites the graph tensor by tensor so
   peak memory stays near one weight matrix. It promotes all fp16 initializers,
   intermediate value types and `Cast(to=FP16)` attributes to fp32, and by
   default replaces every `MatMul(x, Transpose(W))` (375 nodes) and `Gemm`
   (3 nodes) with dynamic activation quantization and per-output-channel int8
   weights:

   ```
   DynamicQuantizeLinear(A) -> (q_a, s_a, zp_a)
   MatMulInteger(q_a, W_q^T, zp_a) -> Cast<int32, fp32>
     -> Mul(per-column weight scale) -> Mul(s_a)
   ```

   The result is a 31 MiB graph plus 1.52 GB of external data that loads in
   15.4 s (1.65 GB RSS) and runs a 2048-step single row in 0.34 s on CPU.
   `--fp32-only` performs only the exact promotion (Tiny max abs difference
   **0.0** against the native fp32 export); int8 weights add max abs 0.035 /
   mean abs 0.0039 (0.45% relative) on Small and 0.104 / 0.00997 on Tiny for
   the same deterministic test input. The residual `CastLike` constant-folding
   warnings from ORT are harmless.

Large int8 with cross-learning (`--chronos3-batch-size 8`, 949 s wall time,
~3.3 GB peak RSS; batch size 8 is the largest that fits the 8 GB sandbox for
this graph, while Small/Mini/Tiny use 128-row batches):

| Checkpoint   | Mode                 |        MAE |       RMSE |      MASE |        WQL | 80% coverage | normMASE (geo) |
| ------------ | -------------------- | ---------: | ---------: | --------: | ---------: | -----------: | -------------: |
| Tiny         | cross-learning       |     146.70 |     182.33 |     3.135 |     0.1798 |        0.834 |         0.6520 |
| Mini         | cross-learning       |     145.13 |     181.12 |     3.048 |     0.1756 |        0.833 |         0.6398 |
| **Small**    | **cross-learning**   | **142.70** | **176.26** | **2.933** | **0.1725** |    **0.834** |     **0.6153** |
| Small        | cross, 8-row batches |     143.94 |     178.04 |     3.023 |     0.1728 |        0.830 |         0.6197 |
| Large (int8) | cross-learning       |     145.89 |     180.26 |     3.213 |     0.1749 |        0.833 |         0.6237 |
| Base         | cross-learning       |     164.80 |     203.98 |     3.411 |     0.1756 |        0.823 |         0.6492 |

Large int8 improves on Tiny, Mini and Base cross-learning on normMASE and WQL
but does not beat Small cross-learning (0.6237 vs 0.6153, WQL 0.1749 vs
0.1725, MAE 145.89 vs 142.70); its MASE (3.213) is also above Small (2.933).
A batch-size control isolates the memory constraint: rerunning Small with the
same 8-row cross-learning batches (`--chronos3-batch-size 8`, 155 s) gives
MAE 143.94, RMSE 178.04, MASE 3.023, WQL 0.1728, 80% coverage 0.830 and
normMASE **0.6197**, so shrinking the group costs Small 0.0044 normMASE and
0.0003 WQL. At matched batch size Large int8 is still 0.0040 normMASE above
Small, so the remaining gap comes from int8 weight error (0.45% relative) and
from truncating Large's 32768-step native context to the shared 2048 cap (the
native context cannot be run at 1.5B parameters inside 8 GB). The result
confirms that the CPU path scales to the 1.5B checkpoint, while Small
cross-learning remains the best accuracy-per-memory point in this study
(156M weights, 460 MiB fp32 graph, ~105 s for 940 windows vs 949 s and
~3.3 GB RSS for Large int8).

### Agentic leaders and orchestration lessons (2026-12 snapshot)

The public GIFT-Eval board is led by agentic systems that combine several
foundation models per configuration: **Acto-Agent-1** (published normMASE
0.6046, CRPS 0.41), **EXAONE-Forecast-Agent** (0.6099 / 0.42), **TS-Evolve-v2**
(0.6179 / 0.42), **LLDW** (0.62 / 0.42, best mean rank), **RegLab-AH-3**
(0.6195 / 0.42) and **STRIDE w/ Synapse** (0.63 / 0.42). Only partial
pipelines are public: STRIDE distills reasoning traces into a lightweight LLM
whose hidden states are projected into a TSFM encoder and improves Chronos-2
from 0.698 to 0.674 on its own (and Synapse from 0.699 to 0.625 when
ensembled); **TW3Cast** (best non-agentic entry, mean MASE rank 19.4) freezes
a routing table selected on the training split over lightly fine-tuned public
TSFM experts; **FairAMO** reports a controlled frozen-candidate study showing
that orchestration reduces MASE by less than 6 % relative to the best single
TSFM, with gains bounded by candidate complementarity and historical evidence
saturating after a few recent windows.

These findings bracket what a zero-shot CPU orchestration layer can achieve
with the five checkpoints available here. On the 97-configuration 50-window
split the best single model is Chronos-3 Small (0.6815 holdout); deterministic
per-config selection (0.6819) and the softmax blend (0.6821 MASE evidence /
0.6829 WQL evidence) do not beat it on normalized MASE, and the blend buys
only 0.0005–0.0006 WQL at a 15–27 MAE cost. The built-in ridge learned router
is also behind on WQL/MAE (WQL objective 0.6811 / 0.0707 / 851.52; MASE
objective 0.6843 / 0.0736 / 933.61), as is the best XGBoost research variant
(0.6779 / 0.0668 / 761.81, bootstrap interval against Small crossing zero).
The holdout per-configuration
oracle is 0.6634 (2.7 % relative) and the per-window oracle 0.6206 (8.9 %
relative); the config-level bound sits inside FairAMO's `< 6 %` ceiling. On
the earlier 10-window split with 5 validation windows per configuration the
same blend reached 0.6537 vs 0.6560 for Small, illustrating how much noise
per-config routing carries. Closing the remaining gap to 0.6046 therefore
needs stronger or more complementary candidates (Chronos-3 Base/Large, Toto-2,
TiRex-2) and/or light fine-tuning of the experts (TW3Cast-style) or an
agentic layer with external tools, not a different combiner over the same five
checkpoints; the library exposes `ForecastAdvisor` /
`createForecastAdvisor`, the bounded tool-using `AgenticAdvisor` (`AgentTool`
registry, deterministic and LLM policies, audit trace) and the trainable
`LearnedRouterAdvisor` so hosts with such experts, tools or a learned router
can plug them in without changing the pipeline.

### TW3Cast-style specialists and frozen routing on CPU

TW3Cast (Thierry & Rochet, 2026) reaches third place on the public board with
no agent and no LLM: a frozen table over lightly fine-tuned Chronos-2 / TiRex /
Toto experts (LoRA or full fine-tunes trained on the training split), one of
four modes per configuration (specialist, quantile blend containing a
specialist, base-model blend, or a backtest tournament), guarded by a dual
accuracy + calibration criterion, an asymmetric margin and conservative
per-window gating. Its own ablation shows why naive per-config routing is not
enough: the best single base model ranks 33.8, serving the tournament
everywhere ranks 38.0, and the full frozen router ranks 19.4 — routing helps
only when the table is built conservatively from a proper training split.

A CPU-only reproduction of the fine-tuning leg is not feasible in this sandbox
(Chronos-2/TiRex/Toto full or LoRA fine-tuning needs GPU hours and the upstream
`chronos-forecasting` training stack), so the cheapest CPU proxy — a
per-(configuration, model) "calibration specialist" that shifts the point
median and each quantile by the empirical residual quantile fitted on the 25
validation windows — was tested on the same 97-configuration holdout (2068
windows). It degrades normalized MASE substantially: Chronos-3 Small moves
from 0.6815 to 0.7183 (delta +0.0739, paired config-cluster bootstrap 95 % CI
[0.0189, 0.1488]), while WQL stays at 0.0683 and MAE only improves from 764.63
to 758.73; selecting calibrated models reaches 0.7305. Conservative gated
selection over raw forecasts (switch away from the global winner only when the
validation gain exceeds a 0.02–0.2 relative margin and calibration is within
0.1 of 0.8 coverage) lands at 0.6847–0.6907 normalized MASE, never beating
best-fixed Small (0.6815). Shift calibration is therefore not shipped as a
substitute for fine-tuned experts; TW3Cast's gain comes from the specialists
themselves, and reproducing it needs GPU fine-tuning plus a training-split
routing table. The library already provides the integration surface
(`ForecastAdvisor`, `LearnedRouterAdvisor`, serializable plans and per-series
decisions) for such experts when they are trained outside the CPU sandbox.

### Third-party ONNX checkpoints: licence survey and TiRex-2

Stronger public models on the full leaderboard were surveyed for licence and
ONNX portability:

| Model            | Licence        | Availability / ONNX portability                                                                               | Verdict                                  |
| ---------------- | -------------- | ------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| TiRex-2 (NX-AI)  | Apache-2.0     | ONNX graph (`context` NaN-padded to 2048+320, `group_vector`, `target_mask`); Python `PostProcessor` required | Portable; measured below                 |
| Toto-2 (Datadog) | Apache-2.0     | PyTorch, Python ≥3.12 or vendoring; 4m–2.5B checkpoints                                                       | ONNX export measured below; behind Small |
| ChakraTS-OS-10M  | Non-Commercial | Gated download with registration token                                                                        | Not usable in this project               |
| PDM-Nano         | API only       | No downloadable weights                                                                                       | Not usable                               |
| Acto-Agent-1     | Agentic system | No standalone weights / ONNX; tool-use layer outside the runtime                                              | Out of scope for an ONNX forecaster      |
| TimesFM-3        | Restricted     | —                                                                                                             | Intentionally unsupported                |

TiRex-2 (`NX-AI/TiRex-2`, Apache-2.0) was evaluated on the same 940 windows
with its ONNX graph (single row 0.134 s, batch of two 0.203 s, 88 s total) and
with a faithful port of its official `PostProcessor`: OLS trend detection on
the full history (`R²` threshold 0.87), first-differenced re-forecasting with
the official inverse transform (`sign · rss · t^(0.51-0.5) · √1.68` plus the
restored constant) on trending windows (78 of 940), and bandwidth
recalibration (`median + √0.90 · t^(0.52-0.5) · (q - median)`) on
non-differenced rows.

| Variant               |        MAE |       RMSE |      MASE |        WQL | 80% coverage | normMASE (geo) |
| --------------------- | ---------: | ---------: | --------: | ---------: | -----------: | -------------: |
| TiRex-2 raw ONNX      |     156.70 |     189.69 |     3.550 |     0.1871 |        0.818 |         0.6672 |
| TiRex-2 full postproc |     152.13 |     184.26 |     3.534 |     0.1865 |        0.807 |         0.6623 |
| Chronos-3 Tiny cross  |     146.70 |     182.33 |     3.135 |     0.1798 |        0.834 |         0.6520 |
| Chronos-3 Small cross | **142.70** | **176.26** | **2.933** | **0.1725** |    **0.834** |     **0.6153** |

Even with the complete official post-processing, TiRex-2 trails both the
Tiny and Small cross-learning checkpoints on every metric of this protocol.
Its ONNX graph is portable (Apache-2.0, no bespoke operators), but its
accuracy advantage on the 97-config leaderboard (0.6777) does not transfer to
this 21-config short-term subset, and it would add a Python-only pre/post
processing contract without a CPU accuracy gain. Toto-2 was the remaining
Apache-2.0 candidate that could plausibly beat Small; its ONNX export and
subset evaluation are reported below (it does not beat Small).

### Toto-2 ONNX export and release standardization

`scripts/export-toto2-onnx.py` exports `Datadog/Toto-2.0-<size>` through a
single-pass wrapper around `Toto2Model` (`patch_size` 32, decoder-only patched
transformer with alternating time/variate attention, `PatchedCausalStdScaler`,
`asinh` embedding and 9 quantile knots 0.1..0.9). Contract:

- inputs: `target [B,1,ctx]` float32, `target_mask [B,1,ctx]` bool,
  `series_ids [B,1]` int64, `future_placeholder [B,1,pred]` float32
  (placeholder only carries the horizon);
- output: `quantiles [9,B,1,pred]` float32, sorted, `ctx`/`pred` multiples of 32.

The export uses symbolic `batch`/`ctx`/`pred` dimensions, `dynamo=True`,
opset 20, external data for 313m and larger, and casts every `GatherND` index
input to int64 after export because ONNX Runtime CPU rejects int32 indices.
Verification compares the wrapper against `Toto2Model.forecast(...,
decode_block_size=768)` and against ONNX Runtime CPU on three shapes: max abs
diff is 0.0 for PyTorch wrapper vs `forecast` and 1.07e-6..1.43e-6 for
wrapper vs ORT on 4m and 313m; the 313m artifact is 17 MiB graph + 1.3 GB
external data (4m is a single ~8.3 MiB file).

`scripts/benchmark-toto2-onnx.py` scores exported Toto-2 graphs on the same
940 windows with the exact leaderboard definitions (GluonTS seasonality,
per-config WQL, macro averages, seasonal-naive-normalized geometric normMASE;
ONNX Runtime CPU only):

| Variant                       |        MAE |       RMSE |      MASE |        WQL | 80% coverage | normMASE (geo) |
| ----------------------------- | ---------: | ---------: | --------: | ---------: | -----------: | -------------: |
| Toto-2.0 4m (2048, batch 16)  |     153.51 |     189.93 |     3.099 |     0.1918 |        0.797 |         0.6865 |
| Toto-2.0 4m (4096, batch 16)  |     153.02 |     189.64 |     3.094 |     0.1915 |        0.797 |         0.6841 |
| Toto-2.0 313m (2048, batch 4) |     151.24 |     188.82 |     2.975 |     0.1820 |        0.822 |         0.6472 |
| Toto-2.0 313m (4096, batch 4) |     150.96 |     188.39 |     2.964 |     0.1803 |        0.826 |         0.6415 |
| Chronos-3 Tiny cross (2048)   |     146.70 |     182.33 |     3.135 |     0.1798 |        0.834 |         0.6520 |
| Chronos-3 Small cross (2048)  | **142.70** | **176.26** | **2.933** | **0.1725** |    **0.834** |     **0.6153** |

Toto-2 313m at its native 4096 context improves over 2048 and slightly beats
Chronos-3 Tiny on the geometric normMASE (0.6415 vs 0.6520), but it is worse
than Tiny/Small on WQL, MAE, RMSE and coverage, uses ~1.3 GB of external
weights versus Small's 460 MiB, and runs slower (159 s vs ~105 s for 940
windows at 2048). It is therefore not promoted into the TypeScript runtime; it
remains reproducible via the export script, the `toto2-<size>-onnx.zip` release
assets and the evaluation script. The official 97-config leaderboard agrees:
Toto-2 313m/1B (normMASE 0.7028/0.6992) sits behind Chronos-3 Large (0.6372).

All supported checkpoints now follow the same CI/release pipeline used for
TimesFM 2.5: TimesFM 2.5 via `model-release.yml`; Chronos-2 via
`chronos2-model-release.yml`; Chronos-3 (`tiny..large`) via
`chronos3-model-release.yml` (dispatch input `size`); Toto-2 (`4m/22m/313m`)
via `toto2-model-release.yml`. Each workflow runs on a GitHub-hosted
`ubuntu-latest` runner (4 vCPU, 16 GB RAM, 14 GB SSD), exports or quantizes
the checkpoint, writes a descriptor, packages a zip below the 2 GiB release
asset limit, validates the packaged zip, and publishes an immutable
`<family>-<size>-<sha>` release plus a rolling `<family>-<size>-latest`
pointer. This avoids the 8 GB sandbox RAM bottleneck for Chronos-3 Large
(exported as fp16 then int8-quantized) and for Toto-2 313m, while the GitHub
Runner disk limit (14 GB) still excludes fp32 Chronos-3 Large and Toto-2
1B/2.5B weights from hosted runners.

### Learned combiners, online Hedge and the agentic advisor layer

All combiner experiments used the cached per-window quantile forecasts of the
four cross-learning checkpoints (Tiny, Mini, Small, Base) aligned by window ID,
scored with the official per-config WQL:

| Combiner                                                |     Macro WQL | normMASE (geo) |    MAE | Verdict                                   |
| ------------------------------------------------------- | ------------: | -------------: | -----: | ----------------------------------------- |
| Small cross-learning (single model)                     |        0.1725 |         0.6153 | 142.70 | Best fixed choice                         |
| Global 0.1-step weight grid oracle                      |        0.1725 |              — |      — | Optimum is the Small vertex               |
| Per-config weight-grid oracle                           |        0.1705 |              — |      — | Headroom ≤0.002, needs label leakage      |
| Best-model-per-config oracle                            | 0.1706–0.1721 |              — |      — | Same ceiling                              |
| Causal Hedge (`eta = 0.05`, 4 models)                   |        0.1737 |         0.6253 | 141.88 | Better MAE, worse WQL/normMASE than Small |
| Feature-gated softmax combiner (10 features, in-sample) |        0.1706 |              — |      — | Overfits                                  |
| Feature-gated softmax combiner (leave-one-config-out)   |        0.1746 |              — |      — | Worse than Small alone; not shipped       |

The gate was trained with the official config-weighted pinball objective and
Adam; its analytic gradient matched a numerical check to <0.1%. The
leave-one-config-out result (0.1746 vs 0.1725 for Small) shows that a fixed
gate does not transfer across configurations, so the library ships **no
pre-fitted combiner weights**. Instead, `packages/timesfm-core/src/forecast-advisor.ts`
exposes the reusable pieces:

- `profileSeries(history, frequency, horizon)` — length, missing fraction,
  GluonTS seasonality, OLS trend R²/score, volatility and seasonal
  autocorrelation computed from history only.
- `memoryAwareBatchSize(contextLength, maxBatchSize, patchBudget, patchSize)` —
  the same rows × padded-patches² budget used by the benchmark batcher.
- `recommendForecastPlan(profile, capabilities, options)` — encodes the
  measured policy (shared 2048 cap with cross-learning; native context for
  independent long histories; automatic trend differencing on daily-or-coarser
  frequencies; memory-aware batch size) with a rationale per decision, and
  validates unsupported requests instead of guessing.
- `FeatureGatedCombiner` — a softmax-gated quantile combiner over
  `combineQuantileForecasts` for callers that fit gate weights on their own
  held-out validation data, with strict shape/finiteness validation.

### Ensemble (Vincentized quantile averaging)

`combineQuantileForecasts` performs weighted quantile averaging (Vincentization)
over the point path and each of the nine quantile paths (q10..q90). All members
run on the same truncated context and horizon, so the blend is label-free.

- **Equal-weight pairs and triple** (label-free, primary ledger, Chronos-3
  member uses cross-learning): the lowest config-averaged normalized MASE is
  **0.6484** (Chronos-2 + Chronos-3 Tiny), followed by 0.6498 (three-way),
  0.6540 (TimesFM + Chronos-3 Tiny) and 0.6580 (TimesFM + Chronos-2); the
  lowest macro MAE is **147.90** (TimesFM + Chronos-3 Tiny) and the lowest
  macro WQL is **0.1776** (Chronos-2 + Chronos-3 Tiny). Every blend remains
  above the single-model cross-learning results (Small 0.6153 / WQL 0.1725 /
  MAE 142.70; Tiny 0.6520 / 0.1798 / 146.70).
- **Larger-checkpoint blends** (cross-learning off for all members):
  equal-weight Small + Mini reaches the best ensemble config-averaged normMASE
  **0.6413** (MAE 149.83, WQL 0.1758, MASE 3.048); TimesFM 2.5 + Mini gives
  the best ensemble macro MAE **147.42** (WQL 0.1818, normMASE 0.6504);
  Chronos-2 + Small reaches normMASE 0.6443 / WQL 0.1758 and the three-way
  TimesFM + Chronos-2 + Small blend reaches normMASE 0.6464 / WQL 0.1785 /
  MAE 150.14. A 0.6-weight Small blend with Chronos-2 reaches WQL 0.1754.
- **Cross-learning blends**: equal-weight blends of the cross-learning
  checkpoints also fail to beat Small cross-learning alone
  (0.6153 / WQL 0.1725 / MAE 142.70): Small + Mini 0.6247 / 0.1735 / 142.47,
  Small + Tiny 0.6294 / 0.1753 / 142.87, Small + Base 0.6329 / 0.1734 /
  152.38, and the three-way Small + Mini + Base 0.6333 / 0.1736 / 148.41.
- **WQL caveat**: no ensemble beats Chronos-3 Small's single-model macro WQL
  (0.1725 with cross-learning; 0.1747 independent). Averaging quantile curves
  from differently calibrated models widens or shifts the intervals of the
  best model, raising pinball loss even when point/MASE metrics improve. For
  probabilistic WQL use Chronos-3 Small with cross-learning; ensembles only
  help when a stronger checkpoint is unavailable.
- **Online Hedge (TimesFM + Chronos-2)** (`AdaptiveEnsemble`, `eta = 0.5`,
  `minWeight = 0.2`): WQL 0.1798, MAE 157.03, normMASE 0.6573, final weights
  0.167 / 0.833. Because the 940 windows are independent and sorted
  deterministically, Hedge is a production-online demonstration rather than a
  valid label-free benchmark result; equal weights are the valid result.

### Head-to-head pairs (paired windows)

| Pair (A vs B)                         | WQL ratio (A/B) |        WQL win rate A | MAE ratio (A/B) | MAE win rate A |
| ------------------------------------- | --------------: | --------------------: | --------------: | -------------: |
| TimesFM 2.5 vs Chronos-2              |          1.0318 |     0.466 (424W/485L) |          0.9845 |          0.522 |
| Chronos-3 Tiny (cross) vs TimesFM 2.5 |      **0.9206** | **0.598 (544W/365L)** |      **0.9217** |      **0.593** |
| Chronos-3 Tiny (cross) vs Chronos-2   |      **0.9478** | **0.558 (507W/402L)** |      **0.9219** |      **0.573** |

A ratio below 1 means the first model has lower error on the paired windows.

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

Notes on interpreting the numbers:

- **97-configuration study vs leaderboard**: on all 97 configurations with
  all 50 deterministic windows (4145) the measured normalized MASE is
  **0.6855** (Chronos-3 Small), **0.6990** (Chronos-3 Mini), **0.7029**
  (Tiny), **0.7091** (Chronos-2) and **0.7135** (TimesFM 2.5), against
  published full-split values of 0.6514 / 0.6645 / 0.6767 / 0.6978 / 0.7050.
  Excluding the single configuration with the abrupt scale-shift window
  (`bitbrains_fast_storage_5T_short`), the measured ordering matches the
  published ranking exactly: Small 0.6744, Mini 0.6861, Tiny 0.6951,
  Chronos-2 0.7017, TimesFM 2.5 0.7133 — 0.004–0.023 normalized MASE above the
  full-test-split values. Recomputing per-config ratios directly from the
  official `results/*/all_results.csv` and `Seasonal_Naive` files gives a
  log-correlation of 0.89 for TimesFM 2.5 and 0.76 for Small, with 50–51 of 97
  configs within 5%; the largest gaps are the `bitbrains_rnd_*` and
  `bizitobs_l2c_*` configurations, where our deterministic 50-window
  subsample and shared 2048-step context cap differ from the full official
  test split (per-config WQL on the 21-config overlap still correlates at
  r = 0.997–0.998). The remaining offset is therefore protocol/sample
  difference rather than metric implementation. TimesFM-3 (0.6668 published)
  remains unsupported, and the agentic leaders (0.6046–0.6179) are outside
  what any single exported checkpoint can reach.
- The 21-configuration ablation subset covers short-term configurations
  (horizons 6–48) only, so its values are not directly comparable with the
  full leaderboard: on the 97 configurations the leaderboard reports 0.6767 /
  0.6645 / 0.6514 / 0.6445 for Chronos-3 Tiny / Mini / Small / Base, 0.6978
  for Chronos-2 and 0.7050 for TimesFM 2.5 (geometric mean of per-config
  normalized MASE). On the 21-configuration subset independent Chronos-3
  Tiny/Mini/Small score 0.6603 / 0.6448 / 0.6422 and Base (2048 cap) 0.6608;
  cross-learning lifts Tiny to **0.6520**, Mini to 0.6398, Small to
  **0.6153** (WQL 0.1725) and Base to 0.6492. The subset is easier than the
  full 97-config average (our per-config WQL matches the leaderboard at
  r = 0.997–0.998 and subset WQL means are 0.003–0.006 below the leaderboard
  means on the same configs). Within the subset, Small cross-learning beats
  all single models and all measured ensembles, Large int8 (0.6237) improves
  on Tiny/Mini/Base cross-learning but not on Small, Tiny/Mini cross-learning
  beat both other backends, native-context independent Small reaches 0.6407,
  and Base's 2048-cap regression is a truncation effect that the
  native-context ablation addresses (native context does not improve on Small
  cross-learning at 2048).
- Per-config WQL reproduction against the public leaderboard was verified on
  the overlapping 21 configurations: Pearson r = 0.997 (Tiny), 0.998 (Small),
  0.997 (Base) with subset means 0.1825 / 0.1747 / 0.1763 (independent) vs
  leaderboard 21-config means 0.1864 / 0.1808 / 0.1801. This confirms the ONNX
  runtime is executing the official Chronos-3 pipeline faithfully.
- The implementation executes official/exported pretrained weights through the
  ONNX runtime; runtime engineering cannot change the weight-level accuracy
  ceiling, but protocol-exact inference (trend differencing, cross-learning
  group attention) realizes the full accuracy of the exported checkpoint. On
  raw GIFT-Eval accuracy **timesfm-ts is not SOTA**: best zero-shot is
  **PDM-Nano (0.6370)**, best pretrained is **Chronos-3 Large (0.6372)**,
  TimesFM-3 reaches 0.6668, and Acto-Agent-1 (0.6046) leads overall.
  Chronos-3 Small's full-leaderboard 0.6514 is 0.0142 normMASE above Large, so
  the remaining capacity gap is the Large tier; on the 97-configuration
  50-window sample Small measures 0.6855 (0.6744 excluding the outlier
  configuration), 0.023 above its published full-split value under the shared
  2048-step context cap and deterministic 50-window subsample, and the
  measured model ordering matches the leaderboard once that configuration is
  excluded.
- **TimesFM-3 is intentionally not supported** because its license restricts
  redistribution and use in this project. The repository therefore ships no
  TimesFM-3 export/loader path or weights.
- Paths to close the remaining accuracy gap:
  1. **Done (Mini/Small/Base + trend differencing + cross-learning +
     native-context ablation)**: exported and measured Mini (46M), Small
     (156M) and Base (473M); implemented official trend differencing and
     cross-learning group attention (dynamic-batch `group_ids` export,
     ONNX↔PyTorch parity on Tiny and Small) and quantified both ablations.
     Small with cross-learning is the best CPU point (normMASE **0.6153**,
     WQL **0.1725**, MAE **142.70**); Tiny/Mini/Base cross-learning reach
     0.6520 / 0.6398 / 0.6492; independent Small at native context reaches
     0.6407; Base native-context independent reaches 0.6542.
  2. **Done (cross-learning size scaling and native-context combination)**:
     Mini and Base cross-learning were measured with the same graph and
     flags; Small cross-learning at `--max-context 32768` (memory-aware
     two-row batches) reaches 0.6164 / WQL 0.1741 / MAE 142.07 and does not
     beat the 2048 cross-learning result (0.6153 / 0.1725 / 142.70), so the
     remaining runtime levers are exhausted for the exported checkpoints.
  3. **Done (learned combiners and ensembles)**: implemented
     `combineQuantileForecasts` / `AdaptiveEnsemble` /
     `FeatureGatedCombiner` and quantified causal Hedge (WQL 0.1737), the
     0.1-step weight-grid oracle (0.1725, optimum at Small), per-config
     oracles (0.1705–0.1721) and leave-one-config-out feature gating (0.1746)
     — no blend or learned combiner beats Small cross-learning's 0.6153 / WQL
     0.1725. The library therefore ships generic combiner and advisor tools
     (`profileSeries`, `recommendForecastPlan`, `memoryAwareBatchSize`,
     `FeatureGatedCombiner`) without pre-fitted weights.
  4. **Done (Large on CPU)**: Chronos-3 Large (1.5B) exported in float16 and
     converted by `scripts/quantize-chronos3-onnx.py` to an int8 CPU graph;
     cross-learning with 8-row batches reaches normMASE 0.6237 / WQL 0.1749 /
     MAE 145.89 (949 s, ~3.3 GB RSS). Small with matched 8-row batches reaches
     0.6197, so Small at 128 rows (0.6153) remains the best point.
  5. **Done (third-party licence/ONNX survey and Toto-2 export)**: TiRex-2
     (Apache-2.0, official ONNX) reaches 0.6672 raw and 0.6623 with its full
     post-processor — behind Tiny and Small cross-learning. Toto-2
     (Apache-2.0) ONNX export is parity-verified and scored on the same 940
     windows: 313m at 4096 context reaches normMASE 0.6415 / WQL 0.1803 /
     MAE 150.96, which beats Tiny on normMASE but trails Small
     (0.6153 / 0.1725 / 142.70) on every accuracy-per-cost metric. ChakraTS is
     non-commercial, PDM-Nano is API-only, Acto-Agent-1 is agentic, and
     TimesFM-3 is unsupported for licence reasons.
  6. **Done (all 97 configurations, 50 windows each, and orchestration)**: the
     benchmark scores all 4145 deterministic windows: Chronos-3 Small 0.6855
     (normMASE; WQL 0.2002), Mini 0.6990, Tiny 0.7029, Chronos-2 0.7091,
     TimesFM 2.5 0.7135; excluding the outlier configuration the ordering
     matches the leaderboard (Small 0.6744, Mini 0.6861, Tiny 0.6951,
     Chronos-2 0.7017, TimesFM 0.7133). The library ships the agentic
     orchestration layer (`runParallelOrchestration`, `heuristicAdvisorPlan`,
     `LlmForecastAdvisor`, `LearnedRouterAdvisor`, `orchestrateForecasts`,
     `scripts/benchmark-advisor.mts`);
     per-configuration winner diversity gives an in-sample oracle bound of
     0.6598, and on the 25/25 (2077/2068) validation/holdout split the best
     fixed Small model stays best on normalized MASE/MAE (0.6815 / 764.63),
     selection reaches 0.6819, and the softmax blend trades 0.0014 normalized
     MASE / 27 MAE for a 0.0005 WQL reduction (0.0678); the built-in ridge
     learned router reaches 0.6811 / 0.0707 / 851.52 on the WQL objective and
     0.6843 / 0.0736 / 933.61 on the MASE objective (no pre-fitted weights
     shipped); the holdout
     per-configuration oracle is 0.6634 and per-window oracle 0.6206. The
     streaming schema 4 NDJSON cache made the 97×50 run resumable after the
     earlier single-document serializer hit V8's string limit. The agentic
     advisor layer (`AgenticAdvisor`, five CPU tools, deterministic and LLM
     policies, audit trace) reproduces the heuristic selection on the 97×50
     split with 8-step traces (WQL 0.0685 / 0.6885, MASE 0.0691 / 0.6819); a
     five-fraction × five-seed gate stability study keeps the default
     `minConfidence: 0` (all paired bootstrap intervals cross zero; the gate is
     an opt-in trade-off).
  7. **Remaining**: close the rest of the gap to the agentic leaders
     (Acto-Agent-1 0.6046, EXAONE-Forecast-Agent 0.6099, TS-Evolve-v2 0.6179,
     TSRouter 0.6469, TIMEHEDGE 0.6497) — which requires either larger
     checkpoints outside the CPU budget (Chronos-3 Large fp32 / Toto-2
     1B–2.5B), fine-tuned experts with a frozen routing table (TW3Cast), or an
     agentic layer with external tools; no portable open-weight checkpoint
     surveyed beats Chronos-3 Small cross-learning on this CPU protocol, and
     the frozen-candidate routing headroom is only 2.7 % (config oracle) on the
     50-window split. Live LLM advisor validation is complete for both
     providers: DeepSeek `deepseek-chat` (run `51567170641`) matches the
     heuristic at 0.0478 WQL / 0.6701 normMASE, and Zhipu `glm-4-flash` (run
     `51565995623`) returns a valid plan equal to best-fixed Tiny; `glm-4.5-flash`
     remained too slow at 240 s.
- Product-level SOTA claim is limited to the TypeScript/Node/browser runtime
  axis (deterministic output, browser WASM verified in Chromium, full
  protocol/covariate tooling, typed errors), not to raw forecasting accuracy.

## Limitations

- Configuration coverage is complete (97 of 97) and the primary study scores
  all 50 deterministic windows per configuration (4145 windows, 4128–4129
  after NaN-future masking); component ablations use at most 50 windows on 21
  configurations. The full GIFT-Eval test split has more windows for several
  configurations, so absolute leaderboard gap estimates remain
  sample-dependent (per-config ratios from the official results correlate at
  r = 0.76–0.89 in log space, and 50–51 of 97 configs are within 5%; the
  offset is 0.004–0.023 normalized MASE after excluding the outlier, with
  `--per-config` and `--limit-per-config` able to run the full parquet
  directory). Config-level WQL is a pooled ratio and is sensitive to small
  `Σ|y|` samples: a single scale-shift window still makes
  `bitbrains_fast_storage_5T_short` an outlier at 45 scored windows
  (normMASE 3.32 for Small vs 0.733 for TimesFM), so macro-WQL must be read
  together with the 96-configuration sensitivity table and per-config
  breakdown.
- Univariate protocol only: Chronos-2 native multivariate/covariate features and
  Chronos-3 text steering/covariate/aggregation heads are not exercised by
  GIFT-Eval's univariate evaluation; the Chronos-3 ONNX export covers the
  univariate path only. Cross-learning group attention is implemented for
  graphs exported with `group_ids` (Tiny and Small parity-verified against the
  official PyTorch pipeline); batches are formed within each configuration by
  rolling-window index, so different windows of the same series never share a
  group. The full 97-config GIFT-Eval protocol processes datasets in file order
  with batch size 128, so batch composition (and therefore the exact
  cross-learning gain) can differ slightly from a full leaderboard run; the
  cross-learning ablation here is measured on the same 940 windows and same
  batching for both settings. Base cross-learning uses 16-row batches (a
  128-row batch exceeds the 8 GB sandbox) and native-context Small
  cross-learning uses 2-row batches at 32768 steps through the memory-aware
  batcher; both keep the same cross-learning semantics. Legacy two-input
  graphs fall back to singleton groups.
- Shared 2048-step context cap in the canonical head-to-head (official
  notebooks use each model's native context); per-window histories longer than
  2048 are truncated identically for every model. The native-context ablation
  quantifies the difference for Chronos-3 Tiny, Small and Base independent
  forecasts and for Small cross-learning.
- Chronos-3's pipeline enhancements (symmetric averaging, trend differencing,
  4× upsampling for histories ≤1024) trade CPU time for accuracy; no latency
  comparison is made here. CPU wall time for the 940 windows at 2048 context is
  ~25s Tiny / ~43s Mini / ~105s Small; Base cross-learning (16-row batches)
  takes ~7.5 min and ~4.5 GB RSS, Small native-context cross-learning
  (2-row batches) takes ~10 min and ~5.0 GB RSS, and Large int8 cross-learning
  (8-row batches) takes ~16 min and ~3.3 GB RSS. Large is only available
  through float16 export + int8 quantization: the fp32 checkpoint (3.0 GB)
  cannot be exported or loaded in 8 GB, fp16 ONNX has no CPU kernel, and the
  int8 weights add a measured 0.45% relative weight error (Small max abs
  0.035 / mean abs 0.0039; Tiny 0.104 / 0.00997). The official Large score
  (0.6372 on 97 configs) therefore cannot be reproduced exactly on CPU; the
  int8 subset result (0.6237) is an upper-bound comparison under the shared
  2048-step cap and 8-row batches.
- Combiner experiments are offline post-hoc analyses over cached forecasts;
  the learned gate was validated leave-one-config-out (0.1746 vs Small 0.1725)
  and is not shipped with fitted weights. Online Hedge results depend on the
  deterministic window order and are reported only as a causality check.
- Advisor evaluation splits each configuration deterministically into even
  (validation) and odd (holdout) windows, derives plans from validation
  evidence only and scores them on holdout; at the 50-window cap that leaves
  25 validation windows per configuration (2077 validation / 2068 holdout).
  Even at 25 windows, validation and holdout per-configuration winners agree on
  only 45 of 97 configurations, so selection is noisy: on holdout, best fixed
  Small leads normalized MASE and MAE (0.6815 / 764.63), selection is within
  0.0004 normalized MASE but worse on WQL/MAE, and the softmax blend improves
  WQL by 0.0005–0.0006 at a cost of 15–27 MAE and 0.0006–0.0014 normalized
  MASE. The earlier 10-window pass (5 validation windows per configuration)
  had shown the blend beating Small on all three metrics (0.6537 / 0.0506 /
  157.42 vs 0.6560 / 0.0521 / 169.68); the larger split does not replicate
  that advantage, so defaults are not tuned to the smaller split. On the
  50-window holdout the per-configuration oracle is 0.6634 and the per-window
  oracle 0.6206 (the 10-window split's values were 0.6268 / 0.6061). Scoring
  uses the full observed history for MASE scaling and the seasonal-naive
  baseline even though cached forecasts were generated from the context-capped
  series. On the 50-window split the built-in ridge learned router (60
  label-free features, 2068 per-series decisions, grouped-CV alpha) reached
  0.6811 / WQL 0.0707 / MAE 851.52 on the WQL objective (alpha=1000) and
  0.6843 / 0.0736 / 933.61 on the MASE objective (alpha=100); offline
  155-feature ridge reached 0.6802 / 0.6828, and grouped-CV XGBoost reached
  0.6779 / WQL 0.0668 / MAE 761.81 (WQL objective) and 0.6798 / 0.0683 /
  764.84 (MASE objective) with bootstrap intervals crossing zero against Small
  (delta -0.0035 [-0.0123, +0.0015] P 0.771; delta -0.0016 [-0.0047, +0.0007]
  P 0.873). The earlier 10-window pilot (155 series/forecast features plus 20
  validation-evidence features, five-seed gradient-boosted regression)
  reached 0.6478–0.6523 holdout normMASE on the WQL objective (seed spread
  0.6465–0.6572 across objectives), only 0.004–0.008 below the heuristic's
  0.6562 with a bootstrap interval that also crosses zero. No pre-fitted
  router weights are shipped; the library provides the trainable,
  serializable `LearnedRouterModel` / `LearnedRouterAdvisor` and
  `buildLearnedRouterSamples`, and the generic `ForecastAdvisor` contract
  remains the integration point for hosts that train their own router.
  `scripts/benchmark-advisor.mts` reports the orchestration scorer's pooled
  WQL (not macro-over-config WQL), so its absolute WQL values are not
  comparable to the benchmark table; plan rankings and normalized MASE are.
  The optional LLM advisor sends only series profiles and metric evidence
  (never raw observations or labels), validates the JSON plan strictly and
  falls back to the heuristic plan; LLM evaluations depend on the caller's
  provider and are not part of the static report.
- CPU timings are not a throughput comparison; use `pnpm benchmark` for latency
  measurements.
