#!/usr/bin/env python3
"""Build a deterministic GIFT-Eval subset JSONL from GiftEvalParquet files.

Downloads are expected to live in ``--input-dir`` as one ``<config>.parquet``
per dataset configuration (``Salesforce/GiftEvalParquet``).  For each config
the rows with the smallest SHA-1 hash of ``"<config>|<item_id>"`` are selected
so that repeated runs produce an identical, unbiased subsample.  Rows are
emitted sorted by ``item_id`` as JSON objects with fields:

    config, item_id, frequency, history, future

Missing/NaN observations are serialized as ``null`` so the output is strict
JSON parseable by the TypeScript benchmark runner.
"""

import argparse
import glob
import hashlib
import heapq
import json
import os
import sys
from typing import Any, Iterator

import pyarrow.parquet as pq


def row_key(config: str, item_id: str) -> int:
    """Stable deterministic ordering key for subsample selection."""
    return int(hashlib.sha1(f"{config}|{item_id}".encode("utf-8")).hexdigest()[:16], 16)


def clean_values(values: Any) -> list[float | None]:
    """Convert parquet cell values to JSON-safe floats (NaN/inf -> null)."""
    out: list[float | None] = []
    for value in values:
        if value is None:
            out.append(None)
            continue
        number = float(value)
        out.append(number if number == number and abs(number) != float("inf") else None)
    return out


def select_rows(path: str, per_config: int) -> list[dict[str, Any]]:
    """Stream a parquet file and keep the lowest-key ``per_config`` rows."""
    parquet_file = pq.ParquetFile(path)
    # Heap entries are (-key, seq, row): Python's min-heap then exposes the
    # largest selected key at heap[0], enabling O(rows log k) selection.
    heap: list[tuple[int, int, dict[str, Any]]] = []
    sequence = 0
    for batch in parquet_file.iter_batches(
        batch_size=256, columns=["item_id", "frequency", "history_value", "future_value"]
    ):
        for row in batch.to_pylist():
            sequence += 1
            if row["item_id"] is None:
                continue
            key = row_key(os.path.basename(path)[:-8], str(row["item_id"]))
            if len(heap) < per_config:
                heapq.heappush(heap, (-key, sequence, row))
            elif -key > heap[0][0]:
                heapq.heapreplace(heap, (-key, sequence, row))
    rows = [entry[2] for entry in heap]
    rows.sort(key=lambda item: str(item["item_id"]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="directory with <config>.parquet files")
    parser.add_argument("--output", required=True, help="output JSONL path")
    parser.add_argument(
        "--per-config", type=int, default=50, help="maximum windows per config (default: 50)"
    )
    args = parser.parse_args()

    if args.per_config < 1:
        raise SystemExit("--per-config must be >= 1")

    config_files = sorted(glob.glob(os.path.join(args.input_dir, "*.parquet")))
    if not config_files:
        raise SystemExit(f"no parquet files found in {args.input_dir}")

    total = 0
    with open(args.output, "w", encoding="utf-8") as sink:
        for path in config_files:
            config = os.path.basename(path)[: -len(".parquet")]
            rows = select_rows(path, args.per_config)
            for row in rows:
                payload = {
                    "config": config,
                    "item_id": str(row["item_id"]),
                    "frequency": str(row["frequency"]),
                    "history": clean_values(row["history_value"]),
                    "future": clean_values(row["future_value"]),
                }
                sink.write(json.dumps(payload, separators=(",", ":")) + "\n")
                total += 1
            print(f"{config}: selected {len(rows)} windows", file=sys.stderr)
    print(f"wrote {total} windows to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
