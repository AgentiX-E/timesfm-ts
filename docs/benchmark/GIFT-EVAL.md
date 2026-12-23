# GIFT-Eval Head-to-Head Benchmark

This document defines how `timesfm-ts` reproduces the public
[GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval) protocol on real
`Salesforce/GiftEvalParquet` windows and compares the three shipped ONNX
backends (TimesFM 2.5 200M, Chronos-2 28M and Chronos-3, with Tiny 25M using
cross-learning group attention as the canonical checkpoint and Mini 46M /
Small 156M size scaling measured below)
under identical conditions. The latest results are in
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

| Aspect         | Specification                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data source    | `Salesforce/GiftEvalParquet` — one `<config>.parquet` per configuration                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Configurations | 21 short-term configurations spanning all seven GIFT-Eval domains (Energy, Healthcare, Nature, Sales, Econ/Fin, Transport, Web/CloudOps)                                                                                                                                                                                                                                                                                                                                                                                                  |
| Windows        | Up to 50 deterministic windows per configuration (940 total)                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Context        | Most recent `min(history.length, 2048)` observations, identical for every model; NaNs preserved and masked                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Horizon        | Each window's `len(future)` (6–48 steps)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Metrics        | MAE, RMSE, MASE (GluonTS seasonality), WQL (per config: summed `2 × pinball loss` over q10..q90 and all windows divided by summed `\|y\|`, i.e. GluonTS `MeanWeightedSumQuantileLoss`), empirical 80% coverage; NaN future labels masked                                                                                                                                                                                                                                                                                                  |
| Aggregation    | MAE/RMSE/MASE/WQL/80% coverage are macro-averaged over the 21 configs (equal weight per config); per-config `normMASE = MASE_model / MASE_seasonal-naive` on paired windows; overall `normMASE` = geometric mean over configs                                                                                                                                                                                                                                                                                                             |
| Backends       | TimesFM 2.5 200M ONNX (`maxContext` 2048); Chronos-2 ONNX (`maxContext` 2048, context NaN-padded left to a multiple of the 16-step output patch); Chronos-3 ONNX (`maxContext` 2048, dynamic-batch graph with `group_ids`, exported by `scripts/export-chronos3-onnx.py`; Tiny is the canonical report with cross-learning enabled, Mini/Small are size-scaled with the same loader)                                                                                                                                                      |
| Inference mode | CPU only (onnxruntime-node), single deterministic pass. Chronos-3 applies the official pipeline enhancements (negation-symmetric averaging, trend differencing for daily or coarser frequencies matching `predict_df`, 4× context upsampling for histories ≤1024 steps, non-negativity clipping, integer snapping) and cross-learning group attention for graphs with `group_ids` (batches ≤128, grouped within each config by rolling-window index so windows of the same series never share a batch); Chronos-2 uses its graph directly |
| Hardware       | Deterministic CPU runs; timings are not a throughput comparison                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |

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
  `|y|` of the same windows, then averaged over the 21 configurations. Windows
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

# 4. Run all three backends on the same windows (~4 min on CPU for 940 windows)
pnpm benchmark:gift-eval \
  --data ~/.cache/tsfm-bench/gifteval-subset-50.jsonl \
  --timesfm-model models/timesfm-2.5.onnx \
  --chronos-model models/chronos-2.onnx \
  --chronos3-model models/chronos-3-tiny.onnx \
  --json docs/benchmark/gift-eval-head-to-head.json \
  --md docs/benchmark/gift-eval-head-to-head.md
```

Useful flags: `--configs a,b` to restrict configs, `--limit-per-config N` for a
fast smoke run, `--models timesfm,chronos2,chronos3,baselines` to select
backends, `--max-context 2048`, `--chronos3-trend-differencing auto|on|off` (default `auto`),
`--chronos3-cross-learning auto|on|off` (default `auto` = on when the graph
exposes `group_ids`), `--ensemble-learning-rate` /
`--ensemble-min-weight` for the online Hedge variant, and `--forecast-cache
<file>` to persist or reuse per-window model forecasts. The cache is incremental:
a cache containing TimesFM 2.5 and Chronos-2 forecasts computes only the missing
Chronos-3 forecasts and writes all three back; changing `--chronos3-model` to a
Mini/Small export relabels the rows (e.g. `chronos-3-mini`) automatically. Model paths can also come from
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
same script can export `amazon/chronos-3-mini`, `-small` and `-base` (Base via
a low-memory dynamo + external-data variant) once downloaded locally; Tiny,
Mini, Small and Base all run on CPU, while Large is impractical in the 8 GB
CPU sandbox. Legacy two-input exports remain supported by the forecaster with
cross-learning disabled.

## Results (940 windows, 2026-12-23)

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
| Mini       | off  | 150.43 |     3.050 |     0.1776 |        0.867 |         0.6459 |
| Mini       | auto | 149.60 |     3.100 |     0.1775 |        0.859 |         0.6451 |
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
| Small      | off  |     151.51 |     186.62 |     3.051 |     0.1747 |        0.860 |         0.6422 |
| Small      | on   | **142.70** | **176.26** | **2.933** | **0.1725** |        0.834 |     **0.6153** |

Cross-learning improves every headline metric for both checkpoints: Tiny MAE
−4.55, MASE −0.008, WQL −0.0027, normMASE −0.0083 (paired WQL ratio 0.9713,
507W/346L; MASE/MAE ratio 0.9797); Small MAE −8.82, MASE −0.117, WQL −0.0022,
normMASE −0.0269 (paired WQL ratio 0.9508, 553W/296L; MASE/MAE ratio 0.9684).
Coverage narrows by ~2 points because group attention sharpens the quantile
spread. Per-config wins for Tiny include `bizitobs_l2c` (WQL 0.2009 → 0.1762),
`m4_hourly` (MAE 313.3 → 210.0) and `m4_yearly` (normMASE 0.868 → 0.803);
regressions are `m4_daily` (normMASE 0.865 → 0.953), `m4_weekly` (0.741 →
0.777) and `solar_10T` (WQL 0.3489 → 0.3559). For Small the largest gains are
`m4_daily` (WQL 0.0366 → 0.0231, MAE 293.5 → 187.4, normMASE 1.351 → 0.910),
`m4_yearly` (WQL 0.0962 → 0.0884, MAE 863.1 → 779.3, normMASE 0.869 → 0.742),
`ett1_D` (0.2741 → 0.2678), `jena_weather` (0.0438 → 0.0390) and `bizitobs`
(0.1806 → 0.1694); `car_parts` (0.8296 → 0.8519) and `m4_monthly` (0.1031 →
0.1046) regress slightly.

Small with cross-learning reaches `normMASE` **0.6153** and macro WQL
**0.1725**, the best values in this repository's CPU study and, on the
21-config subset, below the full-leaderboard scores of PDM-Nano (0.6370) and
Chronos-3 Large (0.6372); the subset is not directly comparable with the
97-config leaderboard (see below).

### Chronos-3 size scaling (Tiny / Mini / Small / Base on CPU)

All CPU-feasible Apache-2.0 checkpoints were exported with
`scripts/export-chronos3-onnx.py` and evaluated with the canonical trend
differencing mode and cross-learning off by changing only
`--chronos3-model` (TimesFM 2.5 and Chronos-2 forecasts reused from the same
cache). Base was exported with a low-memory dynamo + external-data path (the
default legacy exporter needs more than 8 GB RAM) and runs on CPU at ~2.4 GB
RSS:

| Checkpoint  | Params |  ONNX size |        MAE |   RMSE |  MASE |        WQL | 80% coverage | normMASE (geo) |
| ----------- | -----: | ---------: | ---------: | -----: | ----: | ---------: | -----------: | -------------: |
| Tiny        |    25M |   67.6 MiB |     151.26 | 187.73 | 3.144 |     0.1825 |        0.855 |         0.6603 |
| Mini        |    46M |  130.1 MiB | **149.60** | 186.50 | 3.100 |     0.1775 |        0.859 |         0.6451 |
| Small       |   156M |  459.7 MiB |     151.51 | 186.62 | 3.051 | **0.1747** |        0.860 |     **0.6422** |
| Base (2048) |   383M | 1463.1 MiB |     163.67 | 201.40 | 3.510 |     0.1763 |        0.855 |         0.6608 |

Capacity improves the probabilistic metrics with checkpoint size (WQL 0.1825
→ 0.1775 → 0.1747, MASE 3.144 → 3.100 → 3.051, normMASE 0.6603 → 0.6451 →
0.6422) while MAE is non-monotonic (Mini best at 149.60, Small 151.51). Mini
is the cost-effective default upgrade; Small costs ~105s on the same CPU for
940 windows at the 2048-step cap. Cross-learning changes the ranking: Small
with cross-learning reaches 0.6153 / WQL 0.1725 / MAE 142.70 and Tiny reaches
0.6520 / 0.1798 / 146.70 (table above); the cross-learning ablation is
measured for Tiny and Small, while Mini and Base are reported independent.
Base at the shared 2048-step cap shows the
cost of truncation: long-history trend configurations (notably `m4_daily`)
lose most of the context the 383M model was trained on, so its MAE/MASE and
normalized MASE regress despite a competitive WQL; the native-context ablation
below isolates this protocol effect.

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

Notes on interpreting the subset numbers:

- The subset covers the 21 short-term configurations (horizons 6–48) rather
  than all 97 configurations, so absolute normalized MASE is not directly
  comparable with the full leaderboard: on the 97 configurations the
  leaderboard reports 0.6767 / 0.6645 / 0.6514 / 0.6445 for Chronos-3
  Tiny / Mini / Small / Base, 0.6978 for Chronos-2 and 0.7050 for TimesFM 2.5
  (geometric mean of per-config normalized MASE). On the subset independent
  Chronos-3 Tiny/Mini/Small score 0.6603 / 0.6451 / 0.6422 and Base (2048 cap)
  0.6608; cross-learning lifts Tiny to **0.6520** and Small to **0.6153**
  (WQL 0.1725). The subset is easier than the full 97-config average (our
  per-config WQL matches the leaderboard at r = 0.997–0.998 and subset WQL
  means are 0.003–0.006 below the leaderboard means on the same configs).
  Within the subset, Small cross-learning beats all single models and all
  measured ensembles, Tiny cross-learning beats both other backends, and
  native-context Small reaches 0.6407; Base's 2048-cap regression is a
  truncation effect that the native-context ablation addresses.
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
  the remaining capacity gap is the Large tier; our 21-config Small
  cross-learning 0.6153 is not directly comparable to the 97-config leaderboard
  and is reported only as within-subset evidence.
- **TimesFM-3 is intentionally not supported** because its license restricts
  redistribution and use in this project. The repository therefore ships no
  TimesFM-3 export/loader path or weights.
- Paths to close the remaining accuracy gap:
  1. **Done (Mini/Small/Base + trend differencing + cross-learning +
     native-context ablation)**: exported and measured Mini (46M), Small
     (156M) and Base (383M); implemented official trend differencing and
     cross-learning group attention (dynamic-batch `group_ids` export,
     ONNX↔PyTorch parity on Tiny and Small) and quantified both ablations.
     Small with cross-learning is the best CPU point (normMASE **0.6153**,
     WQL **0.1725**, MAE **142.70**); Tiny cross-learning reaches **0.6520**;
     independent Small at native context reaches 0.6407; Base native-context
     is in the ablation table.
  2. **Next runtime lever: cross-learning for larger checkpoints and
     cross-learning + native context.** Mini/Base cross-learning were not
     measured (Base is the largest CPU-feasible tier); Small cross-learning at
     `--max-context 32768` could combine both levers. Both require only the
     same loader and flags; no architecture change is needed.
  3. Ensemble/stacking: implemented (`combineQuantileForecasts` /
     `AdaptiveEnsemble`) and quantified above — no blend beats Small
     cross-learning's 0.6153 / WQL 0.1725. Closing the gap to PDM-Nano /
     Chronos-3 Large on the full benchmark requires larger weights or a learned
     combiner.
  4. Evaluate portable TiRex-2 / Toto-2 / ChakraTS ONNX exports if compatible
     license terms allow redistribution; agentic Acto-style tool use needs a
     model/agent layer outside the runtime's scope.
- Product-level SOTA claim is limited to the TypeScript/Node/browser runtime
  axis (deterministic output, browser WASM verified in Chromium, full
  protocol/covariate tooling, typed errors), not to raw forecasting accuracy.

## Limitations

- Subset, not full GIFT-Eval: 21 of 97 configurations, at most 50 windows per
  config. Conclusions about relative model ordering are stable, but absolute
  leaderboard gap estimates require the full dataset (the same scripts accept a
  full parquet directory and `--per-config` can be raised).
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
  batching for both settings. Legacy two-input graphs fall back to singleton
  groups.
- Shared 2048-step context cap in the canonical head-to-head (official
  notebooks use each model's native context); per-window histories longer than
  2048 are truncated identically for every model. The native-context ablation
  quantifies the difference for Chronos-3 Tiny and Small (and Base for the
  long-history subset, independent forecasts); cross-learning is measured at
  the shared 2048 cap only.
- Chronos-3's pipeline enhancements (symmetric averaging, trend differencing,
  4× upsampling for histories ≤1024) trade CPU time for accuracy; no latency
  comparison is made here. CPU wall time for the 940 windows at 2048 context is
  ~25s Tiny / ~43s Mini / ~105s Small; Base runs on CPU (~2.4 GB RSS) but is
  ~6–8× slower per forward pass and was evaluated on the long-history subset
  for the native-context ablation. Large (3.0 GB fp32 weights) is not
  practical in the 8 GB CPU sandbox.
- CPU timings are not a throughput comparison; use `pnpm benchmark` for latency
  measurements.
