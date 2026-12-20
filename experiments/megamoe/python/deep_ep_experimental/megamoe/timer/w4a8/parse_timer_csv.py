#!/usr/bin/env python3
# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Decode raw per-rank MegaMoe timer buffers into readable CSV files."""

import argparse
from array import array
import csv
import json
from pathlib import Path
import sys

from deep_ep._timer import core_info, validate_event_lane

from .protocol import (
    CYCLE_TO_US, FIXED_NAMES, LAYOUT, MAX_DYNAMIC_ITER, N_CORE_COUNT, layout_for_size, tail_events, task_metadata,
)


def load_raw(path: Path):
    # 原始二进制采用 little-endian int64，避免数千万 Python int 的内存开销。
    values = array("q")
    if path.suffix == ".bin":
        size, remainder = divmod(path.stat().st_size, 8)
        if remainder:
            raise ValueError(f"{path}: raw timer is not aligned to int64")
        layout_for_size(size)
        with path.open("rb") as stream:
            values.fromfile(stream, size)
        if sys.byteorder != "little":
            values.byteswap()
    else:
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.reader(stream):
                values.extend(int(item.strip()) for item in row if item.strip())
    layout_for_size(len(values))
    return values


def event_names(dynamic_counts: list[int], layout=LAYOUT) -> list[tuple[str, int]]:
    result = [(name, index) for index, name in enumerate(FIXED_NAMES)]
    for type_id, prefix in enumerate(layout.names):
        count = max(dynamic_counts[core * layout.dynamic_iter_per_core + type_id] for core in range(N_CORE_COUNT))
        if count < 0 or count > MAX_DYNAMIC_ITER:
            raise ValueError(
                f"{prefix}: device reported {count} tasks, but the trace "
                f"capacity is {MAX_DYNAMIC_ITER}; increase MAX_DYNAMIC_ITER "
                "in both schemas and rebuild"
            )
        result.extend(
            (
                f"{prefix}_{task_index}",
                len(FIXED_NAMES) + type_id * MAX_DYNAMIC_ITER + task_index,
            )
            for task_index in range(count)
        )
    return result


def decode(raw_path: Path, output_path: Path) -> None:
    raw = load_raw(raw_path)
    layout = layout_for_size(len(raw))
    counters = memoryview(raw)[: layout.timing_counters]
    dynamic_counts = raw[layout.timing_counters : layout.metadata_offset]
    for core in range(N_CORE_COUNT):
        for type_id, name in enumerate(layout.names):
            count = dynamic_counts[core * layout.dynamic_iter_per_core + type_id]
            if not 0 <= count <= MAX_DYNAMIC_ITER:
                raise ValueError(f"{raw_path}: core={core} {name} count={count}; rebuild/increase timer capacity")
    names = event_names(dynamic_counts, layout)
    names.extend(tail_events(raw, layout))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        header = ["core_id", "group_id", "core_type", "sub_id"]
        for name, _ in names:
            header.extend(
                (
                    f"{name}_start_cycle",
                    f"{name}_end_cycle",
                    f"{name}_duration(us)",
                    f"{name}_task",
                    f"{name}_wave_id",
                )
            )
        header.extend(f"{name}_task_count" for name in layout.names)
        writer.writerow(header)
        for core_id in range(N_CORE_COUNT):
            group_id, core_type, sub_id = core_info(core_id)
            row: list[object] = [core_id, group_id, core_type, sub_id]
            base = core_id * layout.counters_per_core
            for name, logical_index in names:
                start = counters[base + logical_index * 2]
                end = counters[base + logical_index * 2 + 1]
                validate_event_lane(name, core_id, core_type, start, end)
                duration = (end - start) / CYCLE_TO_US if end > start else 0.0
                task = task_metadata(raw, core_id, logical_index, layout) if end > start > 0 else {}
                wave = raw[layout.wave_id_offset + core_id * layout.wave_id_per_core + logical_index]
                if end > start > 0 and wave < -1:
                    raise ValueError(f"{raw_path}: core={core_id} {name} invalid wave ID {wave}")
                row.extend(
                    (start, end, f"{duration:.3f}", json.dumps(task, separators=(",", ":")) if task else "", wave)
                )
            dynamic_base = core_id * layout.dynamic_iter_per_core
            row.extend(dynamic_counts[dynamic_base + type_id] for type_id in range(len(layout.names)))
            writer.writerow(row)
    print(f"[TIMER] parsed {raw_path} -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=Path("timer"))
    parser.add_argument("--rank-start", type=int, default=0)
    parser.add_argument("--rank-end", type=int, default=7)
    args = parser.parse_args()
    for rank in range(args.rank_start, args.rank_end + 1):
        raw_path = args.dir / f"rank_{rank}_npu_time.csv"
        if not raw_path.exists():
            raise FileNotFoundError(raw_path)
        decode(raw_path, args.dir / f"rank_{rank}_npu_time_parsed.csv")


if __name__ == "__main__":
    main()
