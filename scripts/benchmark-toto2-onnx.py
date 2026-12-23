#!/usr/bin/env python3
"""Score an exported Toto-2.0 ONNX graph on the GIFT-Eval subset JSONL.

Implements the same metric definitions as `packages/timesfm-core/src/benchmarks/gift-eval.ts`
(MASE with GluonTS seasonality, per-config MeanWeightedSumQuantileLoss over
q10..q90, macro averaging over configs, geometric-mean normMASE against
seasonal-naive).  The Toto-2 graph contract is produced by
`scripts/export-toto2-onnx.py`: inputs `target [B,1,ctx]`, `target_mask
[B,1,ctx]`, `series_ids [B,1]`, `future_placeholder [B,1,pred]` and output
`quantiles [9,B,1,pred]`, with `ctx`/`pred` multiples of the 32-step patch.
History is truncated to the most recent `--context` observations, left-padded
with masked zeros, and horizons are padded up to a multiple of 32.  No Python
Torch dependency is needed for scoring; only `onnxruntime` and `numpy`.

Usage:
    python3 scripts/benchmark-toto2-onnx.py --model models/toto-2.0-313m.onnx \
        --data ~/.cache/tsfm-bench/gifteval-subset-50.jsonl --context 2048
"""
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


def seasonality_from_freq(freq):
    if not freq:
        return 1
    head = freq.strip().upper().split("-")[0]
    import re
    m = re.match(r"^(\d*)\s*([A-Z]+)$", head)
    if not m:
        return 1
    mult = int(m.group(1)) if m.group(1) else 1
    unit = m.group(2)
    base = {"S": 3600, "T": 1440, "MIN": 1440, "H": 24, "D": 1, "W": 1, "M": 12, "ME": 12, "MS": 12, "Q": 4, "QE": 4, "A": 1, "AS": 1, "Y": 1, "YE": 1, "B": 5}
    base_period = base.get(unit, 1)
    if mult < 1 or base_period % mult != 0:
        return 1
    return base_period // mult


def abs_seasonal_error(series, period):
    period = max(1, int(math.floor(period)))
    if len(series) <= period:
        return float("nan")
    total = 0.0
    count = 0
    for t in range(period, len(series)):
        a, b = series[t], series[t - period]
        if math.isfinite(a) and math.isfinite(b):
            total += abs(a - b)
            count += 1
    return float("nan") if count == 0 else total / count


def last_finite(series, idx):
    while idx >= 0:
        v = series[idx]
        if v is not None and math.isfinite(v):
            return float(v)
        idx -= 1
    return None


def seasonal_naive(history, horizon, period):
    fallback = last_finite(history, len(history) - 1) or 0.0
    cycle = []
    for k in range(period):
        idx = len(history) - period + k
        v = last_finite(history, idx) if idx >= 0 else None
        cycle.append(v if v is not None else fallback)
    return [cycle[h % period] for h in range(horizon)]


def qloss(y, pred, level):
    return 2.0 * abs((y - pred) * ((1.0 if y <= pred else 0.0) - level))


def score_window(history, future, point, quantiles, level_spec):
    h = len(future)
    valid = [i for i in range(h) if math.isfinite(future[i])]
    if not valid:
        return None
    period = level_spec["seasonality"]
    abs_err = sum(abs(future[i] - point[i]) for i in valid)
    sq_err = sum((future[i] - point[i]) ** 2 for i in valid)
    n = len(valid)
    mae = abs_err / n
    rmse = math.sqrt(sq_err / n)
    scale = abs_seasonal_error(history, period)
    mase = mae / scale if math.isfinite(scale) and scale > 0 else float("nan")
    abs_t = sum(abs(future[i]) for i in valid)
    covered = sum(1 for i in valid if quantiles[0][i] <= future[i] <= quantiles[-1][i])
    cov = covered / n
    if abs_t > 0:
        losses = []
        for qi, lv in enumerate(level_spec["levels"]):
            s = sum(qloss(future[i], quantiles[qi][i], lv) for i in valid)
            losses.append(s / abs_t)
        wql = sum(x for x in losses if math.isfinite(x)) / max(1, sum(1 for x in losses if math.isfinite(x))) if any(math.isfinite(x) for x in losses) else float("nan")
    else:
        wql = float("nan")
    return {"mae": mae, "rmse": rmse, "mase": mase, "wql": wql, "coverage80": cov, "evaluated": n, "absTargetSum": abs_t}


def mean_finite(vals):
    xs = [v for v in vals if v is not None and math.isfinite(v)]
    return sum(xs) / len(xs) if xs else float("nan")


def summarize(scores):
    sl = [s for s in scores]
    num = sum(s["wql"] * s["absTargetSum"] for s in sl if math.isfinite(s["wql"]) and s["absTargetSum"] > 0)
    den = sum(s["absTargetSum"] for s in sl if math.isfinite(s["wql"]) and s["absTargetSum"] > 0)
    return {
        "windows": sum(1 for s in sl if s["evaluated"] > 0),
        "mae": mean_finite([s["mae"] for s in sl]),
        "rmse": mean_finite([s["rmse"] for s in sl]),
        "mase": mean_finite([s["mase"] for s in sl]),
        "wql": num / den if den > 0 else float("nan"),
        "coverage80": mean_finite([s["coverage80"] for s in sl]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--output-json", default="")
    args = ap.parse_args()

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.model, sess_options=so, providers=["CPUExecutionProvider"])

    rows = []
    with open(args.data) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]
    ctx = args.context
    assert ctx % 32 == 0

    # Prepare groups by padded pred length.
    pred_mult = 32
    prepared = []
    for r in rows:
        h = len(r["future"])
        pred = ((h + pred_mult - 1) // pred_mult) * pred_mult
        hist = [v if isinstance(v, (int, float)) and math.isfinite(v) else float("nan") for v in r["history"]]
        hist = hist[-ctx:]
        pad = ctx - len(hist)
        tgt = np.zeros((ctx,), dtype=np.float32)
        mask = np.zeros((ctx,), dtype=bool)
        if hist:
            arr = np.asarray(hist, dtype=np.float32)
            mask[pad:] = np.isfinite(arr)
            tgt[pad:] = np.where(np.isfinite(arr), arr, 0.0)
        fut = np.asarray([v if isinstance(v, (int, float)) and math.isfinite(v) else np.nan for v in r["future"]], dtype=np.float64)
        prepared.append((r, pred, tgt, mask, fut))

    groups = defaultdict(list)
    for p in prepared:
        groups[p[1]].append(p)

    scores_by_config = defaultdict(list)
    sn_by_config = defaultdict(list)
    levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    t0 = time.time()
    done = 0
    for pred, items in groups.items():
        for start in range(0, len(items), args.batch_size):
            chunk = items[start : start + args.batch_size]
            b = len(chunk)
            target = np.stack([c[2] for c in chunk])[:, None, :]
            mask = np.stack([c[3] for c in chunk])[:, None, :]
            ids = np.zeros((b, 1), dtype=np.int64)
            fut = np.zeros((b, 1, pred), dtype=np.float32)
            out = sess.run(None, {"target": target, "target_mask": mask, "series_ids": ids, "future_placeholder": fut})[0]
            # out: [9, B, 1, pred]
            for bi, (r, _pred, _t, _m, future) in enumerate(chunk):
                h = len(future)
                q = [out[qi, bi, 0, :h].astype(np.float64) for qi in range(9)]
                point = q[4]
                period = r.get("seasonality") or seasonality_from_freq(r["frequency"])
                meta = {"seasonality": period, "levels": levels}
                sc = score_window([v if isinstance(v, (int, float)) else float("nan") for v in r["history"]], list(future), list(point), [list(x) for x in q], meta)
                scores_by_config[r["config"]].append(sc)
                sn_point = seasonal_naive([v if isinstance(v, (int, float)) else float("nan") for v in r["history"]], h, period)
                sn_q = [sn_point] * 9
                sn_sc = score_window([v if isinstance(v, (int, float)) else float("nan") for v in r["history"]], list(future), sn_point, sn_q, meta)
                sn_by_config[r["config"]].append(sn_sc)
                done += 1
            if done % max(1, args.batch_size * 10) < args.batch_size:
                print(f"scored {done}/{len(rows)} in {time.time()-t0:.1f}s", flush=True)

    configs = sorted(scores_by_config)
    per_config = {}
    for cfg in configs:
        per_config[cfg] = {"model": summarize(scores_by_config[cfg]), "seasonal_naive": summarize(sn_by_config[cfg])}
    # macro average summaries over configs
    def macro(key, field):
        return mean_finite([per_config[c][key][field] for c in configs])

    ratios = []
    for c in configs:
        m = per_config[c]["model"]["mase"]
        sn = per_config[c]["seasonal_naive"]["mase"]
        if math.isfinite(m) and math.isfinite(sn) and m > 0 and sn > 0:
            ratios.append(m / sn)
    norm = math.exp(sum(math.log(x) for x in ratios) / len(ratios)) if ratios else float("nan")
    overall = {
        "windows": sum(per_config[c]["model"]["windows"] for c in configs),
        "mae": macro("model", "mae"),
        "rmse": macro("model", "rmse"),
        "mase": macro("model", "mase"),
        "wql": macro("model", "wql"),
        "coverage80": macro("model", "coverage80"),
        "normMASE": norm,
        "configs": len(configs),
        "seconds": round(time.time() - t0, 1),
    }
    report = {"overall": overall, "per_config": per_config}
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print("SUMMARY", json.dumps(overall), flush=True)


if __name__ == "__main__":
    main()
