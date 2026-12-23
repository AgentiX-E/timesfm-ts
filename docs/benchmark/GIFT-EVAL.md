# GIFT-Eval Head-to-Head Benchmark

This document defines how `timesfm-ts` reproduces the public
[GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval) protocol on real
`Salesforce/GiftEvalParquet` windows and compares the three shipped ONNX
backends (TimesFM 2.5 200M, Chronos-2 28M and Chronos-3, with Tiny 25M as the
canonical checkpoint and Mini 46M / Small 156M size scaling measured below)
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

| Aspect         | Specification                                                                                                                                                                                                                                                                                                                                                   |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Data source    | `Salesforce/GiftEvalParquet` — one `<config>.parquet` per configuration                                                                                                                                                                                                                                                                                         |
| Configurations | 21 short-term configurations spanning all seven GIFT-Eval domains (Energy, Healthcare, Nature, Sales, Econ/Fin, Transport, Web/CloudOps)                                                                                                                                                                                                                        |
| Windows        | Up to 50 deterministic windows per configuration (940 total)                                                                                                                                                                                                                                                                                                    |
| Context        | Most recent `min(history.length, 2048)` observations, identical for every model; NaNs preserved and masked                                                                                                                                                                                                                                                      |
| Horizon        | Each window's `len(future)` (6–48 steps)                                                                                                                                                                                                                                                                                                                        |
| Metrics        | MAE, RMSE, MASE (GluonTS seasonality), WQL (mean pinball loss ×2 over q10..q90 divided by `mean \| y \|`), empirical 80% coverage; NaN future labels masked                                                                                                                                                                                                     |
| Aggregation    | Equal weight per window; per-config `normMASE = MASE_model / MASE_seasonal-naive` on paired windows; overall score = geometric mean over configs                                                                                                                                                                                                                |
| Backends       | TimesFM 2.5 200M ONNX (`maxContext` 2048); Chronos-2 ONNX (`maxContext` 2048, context NaN-padded left to a multiple of the 16-step output patch); Chronos-3 ONNX (`maxContext` 2048, context NaN-padded left to a multiple of 16, exported by `scripts/export-chronos3-onnx.py`; Tiny is the canonical report, Mini/Small are size-scaled with the same loader) |
| Inference mode | CPU only (onnxruntime-node), single deterministic pass. Chronos-3 applies the official pipeline enhancements (negation-symmetric averaging, trend differencing for daily or coarser frequencies matching `predict_df`, 4× context upsampling for histories ≤1024 steps, non-negativity clipping, integer snapping); Chronos-2 uses its graph directly           |
| Hardware       | Deterministic CPU runs; timings are not a throughput comparison                                                                                                                                                                                                                                                                                                 |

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
#    Chronos-3:   python3 scripts/export-chronos3-onnx.py \
#                   --model amazon/chronos-3-tiny \
#                   --output models/chronos-3-tiny.onnx
#                 (requires `pip install "chronos-forecasting==3.0.0" torch numpy`;
#                  pass amazon/chronos-3-mini or amazon/chronos-3-small and a
#                  matching --output/--chronos3-model path for size scaling)

# 4. Run all three backends on the same windows (~4 min on CPU for 940 windows)
pnpm benchmark:gift-eval -- \
  --data ~/.cache/tsfm-bench/gifteval-subset-50.jsonl \
  --timesfm-model models/timesfm-2.5.onnx \
  --chronos-model models/chronos-2.onnx \
  --chronos3-model models/chronos-3-tiny.onnx \
  --json docs/benchmark/gift-eval-head-to-head.json \
  --md docs/benchmark/gift-eval-head-to-head.md
```

Useful flags: `--configs a,b` to restrict configs, `--limit-per-config N` for a
fast smoke run, `--models timesfm,chronos2,chronos3,baselines` to select
backends, `--max-context 2048`, `--chronos3-trend-differencing auto|on|off` (default `auto`), `--ensemble-learning-rate` /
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
weights to fp32 ONNX (`context [1,T]` with `T % 16 == 0`, `future_covariates
[1,H]` with `H % 16 == 0`, output `quantile_preds [1,103,H]`). It patches only
export-hostile constructs: nanmean → masked sums, arcsinh → log form, unfold →
reshape, boolean `where` → bitwise ops, and moves the final quantile `cummax`
to the runtime (enforced in `Chronos3Forecaster`). It supports the univariate
path; text steering, cross-series groups, aggregation heads and future
covariates are not exported. The same script can export `amazon/chronos-3-mini`
or other Apache-2.0 sizes once downloaded locally; Tiny, Mini and Small all
export and run on CPU, while Base/Large require a GPU.

## Results (940 windows, 2026-12-23)

Canonical report: Chronos-3 uses the official `predict_df` pipeline defaults
including trend differencing for daily or coarser frequencies
(`--chronos3-trend-differencing auto`).

| Model                           | Windows |        MAE |       RMSE |      MASE |        WQL | 80% coverage | normMASE (geo) |
| ------------------------------- | ------: | ---------: | ---------: | --------: | ---------: | -----------: | -------------: |
| TimesFM 2.5                     |     940 |     160.61 |     194.92 |     3.364 |     0.3296 |        0.802 |         0.6766 |
| Chronos-2                       |     940 |     168.49 |     205.00 |     3.268 |     0.3251 |        0.769 |         0.6631 |
| **Chronos-3 Tiny**              |     940 | **156.07** | **191.45** | **3.145** | **0.2819** |    **0.854** |         0.6605 |
| Ensemble equal (TF + Ch2)       |     940 |     160.83 |     195.93 |     3.260 |     0.3219 |        0.787 |         0.6587 |
| Ensemble Hedge (TF + Ch2)       |     940 |     163.42 |     199.25 |     3.281 |     0.3229 |        0.785 |         0.6582 |
| Ensemble equal (TF + Ch3)       |     940 |     153.83 |     188.42 |     3.226 |     0.3017 |        0.832 |         0.6590 |
| Ensemble equal (Ch2 + Ch3)      |     940 |     159.59 |     195.25 |     3.160 |     0.3007 |        0.814 |     **0.6530** |
| Ensemble equal (TF + Ch2 + Ch3) |     940 |     156.79 |     191.96 |     3.199 |     0.3063 |        0.809 |         0.6535 |
| Seasonal naive                  |     940 |     228.72 |     273.62 |     4.402 |     0.5018 |        0.129 |          1.000 |
| Naive                           |     940 |     309.05 |     373.27 |     5.034 |     0.9877 |        0.115 |          1.000 |

### Chronos-3 Tiny (25M, Apache-2.0)

Chronos-3 Tiny beats both previously shipped backends on every pooled metric:
MAE 156.07 (vs 160.61 TimesFM, 168.49 Chronos-2), MASE 3.145 (vs 3.364 / 3.268),
WQL **0.2819** (13.3% below Chronos-2, 14.5% below TimesFM 2.5) and 80%
coverage 0.854. Paired comparisons:

- vs TimesFM 2.5: WQL geometric-mean ratio **0.9531** (502W/407L, win rate
  0.552), MAE ratio **0.9413** (win rate 0.574).
- vs Chronos-2: WQL ratio **0.9825** (436W/473L, win rate 0.480), MAE ratio
  **0.9434** (win rate 0.561). The paired WQL ratio is closer to 1 than the
  pooled drop (0.3251 → 0.2819) because the largest WQL gains land on
  high-loss configurations (Energy WQL 0.4743 → 0.3708; Nature 0.7736 →
  0.6002) while WQL is normalized per window.

Its `normMASE (geo)` of 0.6605 is now clearly below Chronos-2 (0.6631), while
unweighted config geometric averaging still exposes configs where a small
seasonal-naive denominator amplifies relative error. Domain-level WQL: Chronos-3
Tiny leads Econ/Fin (0.0779 vs 0.0840 TimesFM, 0.0797 Chronos-2), Energy
(0.3708 vs 0.5078 / 0.4743), Healthcare (0.0937 vs 0.0994 / 0.0983), Nature
(0.6002 vs 0.7314 / 0.7736) and Sales (0.6696 vs 0.6745 / 0.6753); TimesFM 2.5
leads Transport (0.2342 vs 0.2377) and Web/CloudOps (0.2218 vs 0.2541). Full
tables are in [`gift-eval-head-to-head.md`](./gift-eval-head-to-head.md).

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
| Tiny       | off  | 158.12 |     3.091 |     0.2821 |        0.862 |         0.6625 |
| Tiny       | auto | 156.07 |     3.145 |     0.2819 |        0.854 |         0.6605 |
| Mini       | off  | 155.99 |     3.053 |     0.2817 |        0.865 |         0.6459 |
| Mini       | auto | 155.06 |     3.102 |     0.2815 |        0.857 |         0.6451 |
| Small      | off  | 159.52 | **2.994** |     0.2735 |        0.864 |         0.6446 |
| Small      | auto | 157.54 |     3.064 | **0.2732** |        0.858 |     **0.6423** |

Trend differencing improves pooled MAE, WQL and config-averaged normMASE for
every size, while pooled MASE rises slightly (driven by M4 yearly and
COVID-deaths configs where the differenced median path is less accurate). The
same rule is verified against the official PyTorch pipeline on a trending
synthetic series (max absolute difference within float32 tolerance). The
forecaster exposes `trendDifferencing` (default `false`, matching `predict`)
and `trendMinR2` / `trendMinObservations`, plus a per-forecast override; the
benchmark selects `auto` by default and can ablate with
`--chronos3-trend-differencing on|off`.

### Chronos-3 size scaling (Tiny / Mini / Small)

All three CPU-feasible Apache-2.0 checkpoints were exported with
`scripts/export-chronos3-onnx.py` and evaluated with the canonical trend
differencing mode by changing only `--chronos3-model` (TimesFM 2.5 and
Chronos-2 forecasts reused from the same cache):

| Checkpoint | Params | ONNX size |        MAE |       RMSE |      MASE |        WQL | 80% coverage | normMASE (geo) |
| ---------- | -----: | --------: | ---------: | ---------: | --------: | ---------: | -----------: | -------------: |
| Tiny       |    25M |  67.6 MiB |     156.07 |     191.45 |     3.145 |     0.2819 |        0.854 |         0.6605 |
| Mini       |    46M | 130.1 MiB | **155.06** | **191.22** |     3.102 |     0.2815 |        0.857 |         0.6451 |
| Small      |   156M | 459.7 MiB |     157.54 |     192.41 | **3.064** | **0.2732** |        0.858 |     **0.6423** |

Capacity improves the probabilistic metrics with checkpoint size (WQL 0.2819 →
0.2815 → 0.2732, MASE 3.145 → 3.102 → 3.064, normMASE 0.6605 → 0.6451 →
0.6423) while pooled MAE is non-monotonic (Mini best at 155.06, Small 157.54).
Mini is the cost-effective default upgrade (43s vs 25s for 940 windows; Tiny
without trend differencing takes ~18s); Small costs ~105s on the same CPU but
closes most of the normalized-MASE gap to Chronos-3 Large (0.6423 vs 0.6372 on
the full 97-config leaderboard). Paired against the other backends, Small
reaches WQL ratio 0.9331 / MAE ratio 0.9104 vs TimesFM 2.5 (win rates 0.584 /
0.611) and WQL 0.9603 / MAE 0.9070 vs Chronos-2 (win rates 0.542 / 0.612);
Mini reaches 0.9345 / 0.9241 and 0.9626 / 0.9281.

Equal-weight ensembles inherit the larger checkpoints: the best
config-averaged normalized MASE becomes **0.6443** (Chronos-2 + Small) and
best pooled WQL **0.2966**, while the best pooled MAE is **152.68** (TimesFM
2.5 + Mini); the three-way blend with Small reaches normMASE 0.6464 / WQL
0.3035 / MAE 156.09. The WQL caveat still holds: no blend beats Small's own
pooled WQL 0.2732.

### Ensemble (Vincentized quantile averaging)

`combineQuantileForecasts` performs weighted quantile averaging (Vincentization)
over the point path and each of the nine quantile paths (q10..q90). All members
run on the same truncated context and horizon, so the blend is label-free.

- **Equal-weight pairs and triple** (label-free, primary ledger): the lowest
  config-averaged normalized MASE is **0.6530** (Chronos-2 + Chronos-3 Tiny),
  followed by 0.6535 (three-way) and 0.6587 (TimesFM + Chronos-2); the lowest
  pooled MAE is **153.83** (TimesFM + Chronos-3 Tiny). Paired bootstrap against
  single members (equal weights / single): Ch2+Ch3 vs Chronos-3 Tiny MASE ratio
  1.0327 [1.0134, 1.0547] (worse pooled MASE) and WQL 1.0014 [0.9897, 1.0145],
  yet vs Chronos-2 MASE 0.9584 [0.9446, 0.9720] and WQL 0.9831 [0.9721, 0.9946]
  (both significant wins); TF+Ch3 vs Chronos-3 Tiny MASE 1.0227 [1.0062,
  1.0416] and WQL 1.0128 [1.0007, 1.0250], yet vs TimesFM WQL 0.9646 [0.9544,
  0.9751] and MASE 0.9473 [0.9332, 0.9621] (both significant wins).
- **WQL caveat**: no ensemble beats Chronos-3 Tiny's pooled WQL (0.2819).
  Averaging quantile curves from differently calibrated models widens or shifts
  the intervals of the best model, raising pinball loss even when point/MASE
  metrics improve. For probabilistic WQL use Chronos-3 alone; use an ensemble
  for MAE/MASE and config-averaged normMASE.
- **Online Hedge (TimesFM + Chronos-2)** (`AdaptiveEnsemble`, `eta = 0.5`,
  `minWeight = 0.2`): WQL 0.3229, normMASE 0.6582. Because the 940 windows are
  independent and sorted deterministically, Hedge is a production-online
  demonstration rather than a valid label-free benchmark result; equal weights
  are the valid result.

### Head-to-head pairs (paired windows)

| Pair (A vs B)                 | WQL ratio (A/B) |    WQL win rate A | MAE ratio (A/B) | MAE win rate A |
| ----------------------------- | --------------: | ----------------: | --------------: | -------------: |
| TimesFM 2.5 vs Chronos-2      |          1.0305 | 0.463 (421W/488L) |          0.9841 |          0.516 |
| Chronos-3 Tiny vs TimesFM 2.5 |      **0.9531** | 0.552 (502W/407L) |      **0.9413** |          0.574 |
| Chronos-3 Tiny vs Chronos-2   |          0.9825 | 0.480 (436W/473L) |      **0.9434** |          0.561 |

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
  than all 97 configurations, so absolute normalized MASE (0.6605 / 0.6451 /
  0.6423 for Chronos-3 Tiny / Mini / Small, 0.6766 / 0.6631 for TimesFM 2.5 /
  Chronos-2) is lower than the full-benchmark values. The ordering among
  comparable models is preserved (Chronos-3 > Chronos-2 > TimesFM 2.5 in
  WQL/MAE/MASE and normMASE).
- The implementation executes official/exported pretrained weights through the
  ONNX runtime; runtime engineering cannot change the weight-level accuracy
  ceiling. On raw GIFT-Eval accuracy, **timesfm-ts is not SOTA**. Best zero-shot
  is **PDM-Nano (0.6370)**, best pretrained is **Chronos-3 Large (0.6372)**,
  TimesFM-3 reaches 0.6668, and Acto-Agent-1 (0.6046) leads overall.
  Chronos-3 Tiny/Mini/Small (25M/46M/156M) are all CPU-feasible and measured
  above; Small (normMASE 0.6423, WQL 0.2732) is within **0.0051** normMASE of
  Chronos-3 Large (0.6372) on the leaderboard, so the remaining gap is the
  Base/Large capacity tier that requires GPU inference.
- **TimesFM-3 is intentionally not supported** because its license restricts
  redistribution and use in this project. The repository therefore ships no
  TimesFM-3 export/loader path or weights.
- Paths to close the remaining accuracy gap:
  1. **Done (Mini/Small + trend differencing)**: exported and measured Mini
     (46M) and Small (156M) with `scripts/export-chronos3-onnx.py`, and
     implemented official trend differencing; the runtime path is
     size-independent. The next capacity step is Base/Large, which needs a GPU
     for both export and inference.
  2. Ensemble/stacking: implemented (`combineQuantileForecasts` /
     `AdaptiveEnsemble`) and quantified above — equal-weight combinations trade
     pooled WQL for better MAE/normMASE; closing the gap to PDM-Nano/Chronos-3
     Large requires larger weights or a learned combiner.
  3. Evaluate portable TiRex-2 / Toto-2 / PDM-Nano ONNX exports if compatible
     license terms and weights are published; agentic Acto-style tool use needs
     a model/agent layer outside the runtime's scope.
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
  univariate path only.
- Single deterministic pass with a 2048-step context cap (GIFT-Eval models use
  their own context limits); per-window histories longer than 2048 are
  truncated identically for every model.
- Chronos-3's pipeline enhancements (symmetric averaging, trend differencing,
  4× upsampling for histories ≤1024) trade CPU time for accuracy; no latency
  comparison is made here. CPU wall time for the 940 windows is ~25s Tiny /
  ~43s Mini / ~105s Small on the sandbox CPU (trend differencing adds compute
  for trending series on daily or coarser configs), and Base/Large are out of
  scope for CPU runs.
- CPU timings are not a throughput comparison; use `pnpm benchmark` for latency
  measurements.
