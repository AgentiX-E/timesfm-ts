#!/usr/bin/env python3
"""Build a deterministic GIFT-Eval JSONL from GiftEvalParquet files.

Supports both layouts of ``Salesforce/GiftEvalParquet``:

* flat (older mirrors): ``<input-dir>/<config>.parquet``
* directory layout (Hugging Face repo): ``<input-dir>/<config>/train.parquet``

For each configuration the rows with the smallest SHA-1 hash of
``"<config>|<item_id>"`` are selected so that repeated runs on any machine
produce an identical, unbiased subsample.  Rows are emitted sorted by
``item_id`` as JSON objects with fields:

    config, item_id, frequency, history, future

Missing/NaN observations are serialized as ``null`` so the output is strict
JSON parseable by the TypeScript benchmark runner.  Pass
``--per-config 0`` to emit every row (full leaderboard set) and
``--max-history N`` to keep only the most recent ``N`` observations of each
window's history (0 keeps the full history; ``32768`` matches the largest
native context of the shipped Chronos-3 checkpoints).
"""

import argparse
import glob
import hashlib
import heapq
import json
import os
import sys
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS = ["item_id", "frequency", "history_value", "future_value"]


def row_key(config: str, item_id: str) -> int:
    """Stable deterministic ordering key for subsample selection."""
    return int(hashlib.sha1(f"{config}|{item_id}".encode("utf-8")).hexdigest()[:16], 16)


def clean_values(values: Any, max_history: int = 0) -> list[float | None]:
    """Convert parquet cell values to JSON-safe floats (NaN/inf -> null).

    When ``max_history > 0`` only the most recent ``max_history`` values are
    kept.
    """
    if max_history > 0 and len(values) > max_history:
        values = values[len(values) - max_history :]
    out: list[float | None] = []
    for value in values:
        if value is None:
            out.append(None)
            continue
        number = float(value)
        out.append(number if number == number and abs(number) != float("inf") else None)
    return out


def select_rows(
    path: str, config: str, per_config: int
) -> list[dict[str, Any]]:
    """Select the ``per_config`` lowest-key rows of one parquet file.

    The first pass reads only the ``item_id`` column (small) to determine the
    selected rows; the second pass reads the heavy list columns for the row
    groups that contain a selected row.  ``per_config <= 0`` selects every row.
    """
    parquet_file = pq.ParquetFile(path)
    if per_config <= 0:
        rows: list[dict[str, Any]] = []
        for batch in parquet_file.iter_batches(batch_size=32, columns=COLUMNS):
            for row in batch.to_pylist():
                if row["item_id"] is not None:
                    rows.append(row)
        rows.sort(key=lambda item: str(item["item_id"]))
        return rows

    heap: list[tuple[int, int, Any]] = []
    sequence = 0
    for batch in parquet_file.iter_batches(batch_size=4096, columns=["item_id"]):
        values = batch.column("item_id").to_pylist()
        for item_id in values:
            sequence += 1
            if item_id is None:
                continue
            key = row_key(config, str(item_id))
            entry = (-key, sequence, str(item_id))
            if len(heap) < per_config:
                heapq.heappush(heap, entry)
            elif -key > heap[0][0]:
                heapq.heapreplace(heap, entry)
    selected_ids = {entry[2] for entry in heap}
    if not selected_ids:
        return []

    # Row-group boundaries so we only read the groups that hold selected rows.
    row_groups = []
    offset = 0
    metadata = parquet_file.metadata
    for rg in range(metadata.num_row_groups):
        count = metadata.row_group(rg).num_rows
        row_groups.append((rg, offset, offset + count))
        offset += count

    # Track which global rows belong to selected ids (without materializing
    # the heavy columns): read item_id batches again and keep positions.
    positions: list[tuple[int, str]] = []
    cursor = 0
    for batch in parquet_file.iter_batches(batch_size=4096, columns=["item_id"]):
        for item_id in batch.column("item_id").to_pylist():
            if item_id is not None and str(item_id) in selected_ids:
                positions.append((cursor, str(item_id)))
            cursor += 1
    wanted_by_group: dict[int, set[int]] = {}
    for global_row, _ in positions:
        for rg, start, end in row_groups:
            if start <= global_row < end:
                wanted_by_group.setdefault(rg, set()).add(global_row)
                break

    rows_by_id: dict[str, dict[str, Any]] = {}
    for rg, start, end in row_groups:
        wanted = wanted_by_group.get(rg)
        if not wanted:
            continue
        # Read the heavy list columns in bounded batches: choose a batch size
        # from the row group's average in-memory row size so peak worker memory
        # stays around 64 MiB even for very wide history columns.
        group_meta = metadata.row_group(rg)
        bytes_per_row = max(1.0, group_meta.total_byte_size / max(1, group_meta.num_rows))
        batch_size = max(1, min(32, int((64 * 1024 * 1024) / bytes_per_row)))
        offset = start
        for batch in parquet_file.iter_batches(
            batch_size=batch_size, row_groups=[rg], columns=COLUMNS
        ):
            local_index = [
                i for i in range(batch.num_rows) if (offset + i) in wanted
            ]
            if local_index:
                taken = batch.take(pa.array(local_index, type=pa.int64()))
                for row in taken.to_pylist():
                    if row["item_id"] is not None:
                        rows_by_id[str(row["item_id"])] = row
            offset += batch.num_rows
    rows = [rows_by_id[item_id] for item_id in sorted(rows_by_id)]
    return rows


def discover_configs(input_dir: str) -> list[tuple[str, str]]:
    """Return ``(config, parquet_path)`` pairs for both supported layouts."""
    found: dict[str, str] = {}
    for path in glob.glob(os.path.join(input_dir, "*.parquet")):
        found[os.path.basename(path)[: -len(".parquet")]] = path
    for path in glob.glob(os.path.join(input_dir, "*", "train.parquet")):
        config = os.path.basename(os.path.dirname(path))
        found.setdefault(config, path)
    return sorted(found.items())


def write_config(
    path: str,
    config: str,
    sink_path: str,
    per_config: int,
    max_history: int,
) -> int:
    """Write one configuration's selected windows to ``sink_path``."""
    rows = select_rows(path, config, per_config)
    with open(sink_path, "w", encoding="utf-8") as sink:
        for row in rows:
            payload = {
                "config": config,
                "item_id": str(row["item_id"]),
                "frequency": str(row["frequency"]),
                "history": clean_values(row["history_value"], max_history),
                "future": clean_values(row["future_value"]),
            }
            sink.write(json.dumps(payload, separators=(",", ":")) + "\n")
    return len(rows)


def _worker(args: tuple[str, str, str, int, int]) -> tuple[str, str, int]:
    config, path, part_path, per_config, max_history = args
    count = write_config(path, config, part_path, per_config, max_history)
    return config, part_path, count


def discover_remote_configs(tree_url: str) -> list[str]:
    """List configuration names from a Hugging Face tree API response."""
    with urllib.request.urlopen(tree_url, timeout=60) as response:
        entries = json.loads(response.read().decode("utf-8"))
    configs = []
    for entry in entries:
        entry_path = entry.get("path", "") if isinstance(entry, dict) else ""
        if entry_path.endswith("/train.parquet") and entry_path.count("/") == 1:
            configs.append(entry_path.split("/")[0])
    return sorted(set(configs))


def merge_parts(output: str, parts: list[tuple[str, int]], keep_parts: bool) -> None:
    """Concatenate ordered per-configuration part files into ``output``."""
    with open(output, "w", encoding="utf-8") as sink:
        for part_path, _ in parts:
            with open(part_path, "r", encoding="utf-8") as part:
                while True:
                    chunk = part.read(1 << 20)
                    if not chunk:
                        break
                    sink.write(chunk)
            if not keep_parts:
                os.remove(part_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input-dir", help="directory with GIFT-Eval parquet files (required unless --remote-base-url is set)"
    )
    parser.add_argument(
        "--remote-base-url",
        default="",
        help="stream parquet files from <base>/<config>/train.parquet (e.g. the Hugging Face resolve URL); implies --workers 1",
    )
    parser.add_argument(
        "--remote-tree-url",
        default="https://huggingface.co/api/datasets/Salesforce/GiftEvalParquet/tree/main?recursive=true",
        help="JSON tree listing used to discover configurations in remote mode",
    )
    parser.add_argument(
        "--keep-parts",
        action="store_true",
        help="keep per-configuration .part-<config> files after merging",
    )
    parser.add_argument("--output", required=True, help="output JSONL path")
    parser.add_argument(
        "--per-config",
        type=int,
        default=50,
        help="maximum windows per config (default: 50; 0 = all rows)",
    )
    parser.add_argument(
        "--max-history",
        type=int,
        default=0,
        help="keep only the most recent N history observations (default: 0 = full history)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel worker processes per configuration (default: 1)",
    )
    parser.add_argument(
        "--configs",
        default="",
        help="comma-separated config filter (default: every discovered config)",
    )
    args = parser.parse_args()

    if args.max_history < 0:
        raise SystemExit("--max-history must be >= 0")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")

    selected = [name.strip() for name in args.configs.split(",") if name.strip()]
    output_dir = os.path.dirname(os.path.abspath(args.output))
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    if args.remote_base_url:
        configs = discover_remote_configs(args.remote_tree_url)
        if selected:
            wanted = set(selected)
            configs = [config for config in configs if config in wanted]
        if not configs:
            raise SystemExit("no remote GIFT-Eval configurations found")
        base = args.remote_base_url.rstrip("/")
        parts: dict[str, tuple[str, int]] = {}
        for config in configs:
            part_path = f"{args.output}.part-{config}"
            if os.path.exists(part_path) and os.path.getsize(part_path) > 0:
                with open(part_path, "r", encoding="utf-8") as part:
                    count = sum(1 for line in part if line.strip())
                parts[config] = (part_path, count)
                print(f"{config}: reusing {count} cached windows", file=sys.stderr)
                continue
            url = f"{base}/{config}/train.parquet"
            with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                print(f"{config}: downloading {url}", file=sys.stderr)
                urllib.request.urlretrieve(url, tmp_path)
                count = write_config(tmp_path, config, part_path, args.per_config, args.max_history)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            parts[config] = (part_path, count)
            print(f"{config}: selected {count} windows", file=sys.stderr)
        merge_parts(args.output, [parts[config] for config in configs], args.keep_parts)
        total = sum(count for _, count in parts.values())
        print(
            f"wrote {total} windows from {len(configs)} configs to {args.output}",
            file=sys.stderr,
        )
        return

    if not args.input_dir:
        raise SystemExit("--input-dir is required unless --remote-base-url is set")
    config_files = discover_configs(args.input_dir)
    if selected:
        wanted = set(selected)
        config_files = [(config, path) for config, path in config_files if config in wanted]
    if not config_files:
        raise SystemExit(f"no GIFT-Eval parquet files found in {args.input_dir}")

    total = 0
    if args.workers == 1 or len(config_files) == 1:
        with open(args.output, "w", encoding="utf-8") as sink:
            for config, path in config_files:
                rows = select_rows(path, config, args.per_config)
                for row in rows:
                    payload = {
                        "config": config,
                        "item_id": str(row["item_id"]),
                        "frequency": str(row["frequency"]),
                        "history": clean_values(row["history_value"], args.max_history),
                        "future": clean_values(row["future_value"]),
                    }
                    sink.write(json.dumps(payload, separators=(",", ":")) + "\n")
                    total += 1
                print(f"{config}: selected {len(rows)} windows", file=sys.stderr)
    else:
        jobs = [
            (config, path, f"{args.output}.part-{config}", args.per_config, args.max_history)
            for config, path in config_files
        ]
        results: dict[str, tuple[str, int]] = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for config, part_path, count in pool.map(_worker, jobs):
                results[config] = (part_path, count)
                print(f"{config}: selected {count} windows", file=sys.stderr)
        merge_parts(
            args.output,
            [results[config] for config, _ in config_files],
            args.keep_parts,
        )
        total = sum(count for _, count in results.values())

    print(
        f"wrote {total} windows from {len(config_files)} configs to {args.output}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
