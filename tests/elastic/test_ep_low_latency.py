# Copyright (c) 2026, Lu Lu
# Modified by ryan_li 2026

"""Installed-wheel LL functional/performance ST, modeled on DeepEP test_ep.py.

Run explicitly; ordinary pytest never initializes NPU devices from this module.
Use --help for launch, configuration, and profiling options.
"""

import argparse
import csv
import gc
import math
import re
import tempfile
import json
from itertools import product
import os
from pathlib import Path
import random
import runpy
import statistics
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation

__test__ = False


MATRIX_FIELDS = ("num_tokens", "dtype", "num_experts", "hidden", "num_topk", "do_cpu_sync", "fp8_scale_dtype")


class MatrixValues(argparse.Action):
    """Keep scalar command compatibility while accepting space-separated values."""

    def __call__(self, parser, namespace, values, option_string=None):
        values = list(dict.fromkeys(values))
        setattr(namespace, self.dest, values[0] if len(values) == 1 else values)


def matrix_cases(args):
    axes = [value if isinstance(value, list) else [value] for value in (getattr(args, key) for key in MATRIX_FIELDS)]
    for values in product(*axes):
        case = argparse.Namespace(**vars(args))
        for key, value in zip(MATRIX_FIELDS, values):
            setattr(case, key, value)
        yield case


def case_config(args, m):
    return {
        "B": args.num_tokens,
        "M": m,
        "H": args.hidden,
        "num_topk": args.num_topk,
        "num_experts": args.num_experts,
        "dtype": args.dtype,
        "do_cpu_sync": bool(args.do_cpu_sync),
        "fp8_scale_dtype": args.fp8_scale_dtype,
    }


def validate_native_cases(native, cases, world):
    """Host-only capability checks for every combination, before communication."""
    for case in cases:
        dtype = {"bf16": "bfloat16", "fp16": "float16", "fp8": "float8_e4m3fn"}[case.dtype]
        shape = (world, case.num_tokens, case.hidden, case.num_topk, case.num_experts)
        try:
            if native.low_latency_layout(*shape, dtype) is None:
                raise ValueError("dispatch layout rejected")
            native.low_latency_combine_tiling(
                *shape, "float16" if case.dtype == "fp16" else "bfloat16", validate_args(case, world)
            )
        except (ValueError, RuntimeError) as exc:
            raise ValueError(
                f"Unsupported LL combination {case_config(case, validate_args(case, world))}: {exc}"
            ) from exc


def make_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Matrix axes accept space-separated values: --num-tokens 8 16 --dtype bf16 fp8 --do-cpu-sync 0 1",
    )
    parser.add_argument("--config", help="JSON settings and Cartesian matrix")
    parser.add_argument("--plan", action="store_true", help="Print the case matrix without importing Torch")
    parser.add_argument("--output-dir", default="benchmark-runs", help="Parent for a unique run directory and traces")
    parser.add_argument(
        "--perf-tail",
        type=int,
        default=0,
        help="Statistics use the last N measured iterations; 0 (default) uses all",
    )
    parser.add_argument("--num-processes", type=int, default=8, help="Local spawned processes, as in DeepEP")
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr", default=None)
    parser.add_argument("--master-port", type=int, default=None)
    parser.add_argument("--shmem-ip-port", default=None)
    parser.add_argument("--shmem-port", type=int, default=None)
    parser.add_argument(
        "--num-tokens", nargs="+", action=MatrixValues, type=int, default=16, help="Actual B, identical on all ranks"
    )
    parser.add_argument("--num-max-tokens-per-rank", type=int, default=None, help="M; omitted means actual B")
    parser.add_argument("--hidden", nargs="+", action=MatrixValues, type=int, default=7168)
    parser.add_argument("--num-topk", nargs="+", action=MatrixValues, type=int, default=8)
    parser.add_argument("--num-experts", nargs="+", action=MatrixValues, type=int, default=128)
    parser.add_argument("--dtype", nargs="+", action=MatrixValues, choices=("bf16", "fp16", "fp8"), default="bf16")
    parser.add_argument(
        "--fp8-scale-dtype",
        nargs="+",
        action=MatrixValues,
        choices=("int32", "float32"),
        default="int32",
        help="FP8 scale formats; ignored for BF16/FP16",
    )
    parser.add_argument("--do-cpu-sync", nargs="+", action=MatrixValues, type=int, choices=(0, 1), default=1)
    parser.add_argument("--group-backend", choices=("hccl", "gloo"), default="hccl")
    parser.add_argument(
        "--without-buffer-group",
        action="store_true",
        help="Keep the test control group, but construct Buffer with rank/world_size",
    )
    parser.add_argument("--route", choices=("normal",), default="normal")
    parser.add_argument("--do-handle-copy", type=int, choices=(0, 1), default=1)
    parser.add_argument("--num-sms", type=int, default=0, help="LL only supports the default fixed schedule")
    parser.add_argument("--num-qps", type=int, default=0)
    parser.add_argument(
        "--num-bytes", type=int, default=8 << 30, help="LL requires exactly 8 GiB; no additional workspace is allocated"
    )
    parser.add_argument("--num-cpu-timeout-secs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--trace-ops", action="store_true", help="Print per-rank Host call boundaries; affects performance"
    )
    parser.add_argument(
        "--fresh-buffer-per-case", action="store_true", help="Temporary diagnostic: recreate Buffer for each case"
    )
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument("--skip-perf-test", action="store_true")
    parser.add_argument("--test-first-only", action="store_true")
    parser.add_argument("--delay-rows", type=int, default=118260)
    parser.add_argument("--delay-cols", type=int, default=30720)
    parser.add_argument(
        "--delay-exp-before", type=int, default=None, help="Pre-kernel exp padding; default: disabled (0)"
    )
    parser.add_argument(
        "--delay-exp-after", type=int, default=None, help="Exp padding after the first kernel; default: 1000"
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--num-iters", type=int, default=50)
    parser.add_argument(
        "--clock-align",
        action="store_true",
        help="Wait on the LL stream for a common device time before each measured kernel",
    )
    parser.add_argument("--clock-align-samples", type=int, default=64, help="Four-timestamp samples per window")
    parser.add_argument("--clock-align-warmup-samples", type=int, default=8)
    parser.add_argument(
        "--clock-align-calibration-windows", type=int, default=3, help="Training windows plus one independent holdout"
    )
    parser.add_argument("--clock-align-calibration-gap-secs", type=float, default=5.0)
    parser.add_argument(
        "--clock-align-model-max-age-secs",
        type=float,
        default=60.0,
        help="Refit all ranks when any rate reaches this age, or a fresh anchor fails validation",
    )
    parser.add_argument(
        "--clock-align-lead-us",
        type=int,
        default=200000,
        help="Lead from the latest reference-domain anchor each round",
    )
    parser.add_argument(
        "--clock-align-interval-us", type=int, default=1000, help="Minimum spacing between adjacent reference targets"
    )
    parser.add_argument(
        "--clock-align-timeout-secs", type=int, default=10, help="Device timeout for each protocol poll"
    )
    parser.add_argument(
        "--clock-align-max-pair-error-ns",
        type=float,
        help="Reject a round before launch when the two largest deadline error bounds sum above this",
    )
    parser.add_argument("--dispatch-only", action="store_true")
    parser.add_argument("--repeat-combine", type=int, default=2)
    parser.add_argument("--output", help="New rank-0 JSON result file (will not overwrite)")
    return parser


DISPATCH_KERNEL = "dispatch_server_dedup_kernel"
COMBINE_KERNEL = "combine_server_dedup_kernel"
CLOCK_WAIT_KERNEL = "deepep_clock_sleep_at_kernel"
PROFILER_LOGICAL_NAMES = {
    DISPATCH_KERNEL: DISPATCH_KERNEL,
    "dispatch_jit": DISPATCH_KERNEL,
    COMBINE_KERNEL: COMBINE_KERNEL,
    CLOCK_WAIT_KERNEL: CLOCK_WAIT_KERNEL,
}


def profiler_kernel_records(root, entries, logical=None):
    """Keep exact task names and provenance, ordered only by rank-local timestamps."""
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, entries)) + r")\b")
    aliases = PROFILER_LOGICAL_NAMES if logical is None else logical
    rows = []
    for path in sorted(Path(root).rglob("kernel_details.csv")):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                fields = {key.replace(" ", "").lower(): value for key, value in row.items() if key}
                name = fields.get("name") or fields.get("opname") or ""
                match = pattern.search(name)
                if not match:
                    continue
                entry = match.group()
                duration = float(fields.get("duration(us)") or fields.get("taskduration(us)") or "nan")
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"Invalid kernel duration in {path}: {duration}")
                raw_start = fields.get("starttime(us)")
                try:
                    start = Decimal(raw_start) if raw_start else None
                except InvalidOperation as exc:
                    raise ValueError(f"Invalid kernel start time in {path}: {raw_start}") from exc
                rows.append(
                    dict(
                        entry=entry,
                        logical=aliases.get(entry, entry),
                        name=name.strip(),
                        duration=duration,
                        start=start,
                        stream=fields.get("streamid", fields.get("stream_id", fields.get("stream"))),
                        source=str(path),
                    )
                )
    if rows and all(row["start"] is not None and row["start"].is_finite() for row in rows):
        rows.sort(key=lambda row: row["start"])
    return rows


def kernel_durations(root, kernel, expected, clock_align=False, *, audit=None):
    """Verify one LL task per round and, when enabled, its preceding wait on the same stream."""
    logical = PROFILER_LOGICAL_NAMES.get(kernel, kernel)
    entries = PROFILER_LOGICAL_NAMES if logical in (DISPATCH_KERNEL, COMBINE_KERNEL) else (kernel,)
    rows = profiler_kernel_records(root, entries)
    samples = [row for row in rows if row["logical"] == logical]
    if len(samples) != expected:
        raise ValueError(f"{kernel}: expected {expected} profiler records, found {len(samples)} in {root}")
    names = {row["name"] for row in samples}
    if len(names) > 1:
        raise ValueError(f"Mixed {kernel} profiler task names in {root}: {sorted(names)}")
    if expected > 1 or clock_align:
        starts = [row["start"] for row in rows]
        if any(start is None or not start.is_finite() for start in starts) or len(set(starts)) != len(rows):
            raise ValueError(f"{kernel}: distinct local start times are required to identify all {expected} iterations")
    sequence = ([CLOCK_WAIT_KERNEL, logical] if clock_align else [logical]) * expected
    if [row["logical"] for row in rows] != sequence:
        raise ValueError(f"{kernel}: unexpected LL kernel count or order in {root}, expected {expected} rounds")
    if clock_align:
        streams = {row["stream"] for row in rows}
        if len(streams) != 1 or "" in streams:
            raise ValueError(f"{kernel}: wait and LL tasks must share one stream in {root}, found {streams}")
        for before, after in zip(rows, rows[1:]):
            # Epoch timestamps near 1e15 us lose sub-microsecond gaps as floats.
            # Text exports round the start and duration fields independently.
            if before["start"] + Decimal(str(before["duration"])) > after["start"] + Decimal("0.001"):
                raise ValueError(f"{kernel}: overlapping wait or LL task in {root}")
    if audit is not None:
        audit.update(
            task_names=sorted(names),
            records=len(samples),
            wait_records=len(rows) - len(samples),
            stream_id=rows[0]["stream"] if rows else None,
            stream_verified=clock_align and rows[0]["stream"] is not None,
        )
    return [row["duration"] for row in samples]


def sample_stats(values):
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("Kernel samples must be finite and positive")
    ordered = sorted(values)

    return {
        "samples": len(values),
        "mean_us": statistics.mean(values),
        "min_us": ordered[0],
        "median_us": statistics.median(values),
        "max_us": ordered[-1],
        "p95_us": percentile(ordered, 0.95),
        "p99_us": percentile(ordered, 0.99),
    }


def summarize_kernel(samples_by_rank, kernel, tail):
    # Each column is one measured iteration. Device clocks are local to each rank.
    round_max = [max(column) for column in zip(*samples_by_rank, strict=True)]
    round_stats = sample_stats(round_max[-tail:] if tail else round_max)
    ranks = []
    for rank, raw in enumerate(samples_by_rank):
        selected = raw[-tail:] if tail else raw
        ranks.append({"rank": rank, **sample_stats(selected), "kernel_us": raw})
    fastest = min(ranks, key=lambda row: row["mean_us"])
    slowest = max(ranks, key=lambda row: row["mean_us"])
    return {
        "measurement": "kernel_duration_us",
        "kernel": kernel,
        "perf_tail": tail,
        "round_max_kernel_us": round_max,
        "round_max_stats": round_stats,
        "ranks": ranks,
        "min_rank_mean_kernel_us": fastest["mean_us"],
        "median_rank_mean_kernel_us": statistics.median(row["mean_us"] for row in ranks),
        "max_rank_mean_kernel_us": slowest["mean_us"],
        "fastest_rank": fastest["rank"],
        "slowest_rank": slowest["rank"],
    }


def case_result_summary(result):
    """Keep per-rank statistics in case results; raw samples have their own files."""
    summary = dict(result)
    for operation in ("dispatch", "combine"):
        if operation in result:
            summary[operation] = {
                **result[operation],
                "ranks": [
                    {key: value for key, value in row.items() if key != "kernel_us"}
                    for row in result[operation]["ranks"]
                ],
            }
            summary[operation].pop("round_max_kernel_us", None)
    return summary


def write_reports(directory, report):
    directory = Path(directory)
    (directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    summaries, ranks, rounds = [], [], []
    for result in report["results"]:
        for operation in ("dispatch", "combine"):
            if operation not in result:
                continue
            perf = result[operation]
            base = {"case_id": result["case_id"], **result["config"], "route": result["route"], "operation": operation}
            round_stats = perf.get("round_max_stats", {})
            summaries.append(
                {
                    **base,
                    **{
                        f"round_max_{key}": round_stats.get(key)
                        for key in ("samples", "mean_us", "median_us", "p95_us", "p99_us", "min_us", "max_us")
                    },
                    **{
                        key: perf[key]
                        for key in (
                            "min_rank_mean_kernel_us",
                            "median_rank_mean_kernel_us",
                            "max_rank_mean_kernel_us",
                            "slowest_rank",
                        )
                    },
                }
            )
            ranks.extend(
                {**base, **{key: value for key, value in rank.items() if key != "kernel_us"}} for rank in perf["ranks"]
            )
            rounds.extend(
                {**base, "iteration": iteration, "round_max_kernel_us": duration}
                for iteration, duration in enumerate(perf.get("round_max_kernel_us", []), start=1)
            )
    for filename, rows in (("summary.csv", summaries), ("ranks.csv", ranks), ("rounds.csv", rounds)):
        if rows:
            with (directory / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--config")
    config_path = probe.parse_known_args(argv)[0].config
    configured = []
    if config_path:
        config = json.loads(Path(config_path).read_text())
        if not isinstance(config, dict):
            raise ValueError("ST config must be a JSON object")
        matrix = config.pop("matrix", {})
        if not isinstance(matrix, dict) or set(matrix) - set(MATRIX_FIELDS):
            raise ValueError("matrix supports only " + ", ".join(MATRIX_FIELDS))
        hosts = config.pop("hosts", None)
        if hosts is not None:
            if not isinstance(hosts, list) or not hosts or not all(isinstance(host, str) and host for host in hosts):
                raise ValueError("hosts must be a nonempty list of addresses")
            config.setdefault("num_nodes", len(hosts))
            config.setdefault("master_addr", hosts[0])
        if "loops" in config:
            if "num_iters" in config:
                raise ValueError("Use loops or num_iters, not both")
            config["num_iters"] = config.pop("loops")
        if set(config) & set(matrix):
            raise ValueError("Matrix axes must not also appear at the config root")
        config.update(matrix)
        actions = {action.dest: action for action in make_parser()._actions}
        for key, value in config.items():
            if key not in actions or key in {"help", "config", "plan", "node_rank"}:
                raise ValueError(f"Unknown or per-node config field: {key}")
            action = actions[key]
            option = "--" + key.replace("_", "-")
            if isinstance(action, argparse._StoreTrueAction):
                if type(value) is not bool:
                    raise ValueError(f"{key} must be boolean")
                if value:
                    configured.append(option)
            else:
                values = value if isinstance(value, list) else [value]
                if not values or (isinstance(value, list) and key not in MATRIX_FIELDS):
                    raise ValueError(f"Invalid values for {key}")
                configured.extend(
                    [
                        option,
                        *(
                            str(int(item)) if key == "do_cpu_sync" and isinstance(item, bool) else str(item)
                            for item in values
                        ),
                    ]
                )
    args = make_parser().parse_args(configured + argv)
    resolve_delay_counts(args)
    if args.shmem_port is not None:
        if not 0 < args.shmem_port < 65536:
            raise ValueError("Invalid shmem_port")
        address = args.master_addr or os.environ.get("MASTER_ADDR")
        if not address:
            raise ValueError("shmem_port requires an explicit master address")
        if args.shmem_ip_port is not None:
            raise ValueError("Use shmem_port or shmem_ip_port, not both")
        args.shmem_ip_port = f"tcp://{address}:{args.shmem_port}"
    return args


def launch_config(args, environ):
    """Support DeepEP-style node identities and torchrun process identities."""
    if "LOCAL_RANK" in environ:
        if not all(key in environ for key in ("RANK", "WORLD_SIZE")):
            raise ValueError("torchrun requires RANK, WORLD_SIZE and LOCAL_RANK")
        world, rank, local = (int(environ[key]) for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
        if not 0 <= rank < world or local < 0:
            raise ValueError("Invalid torchrun process identity")
        return world, rank, local
    nodes = int(environ.get("WORLD_SIZE", args.num_nodes))
    node = int(environ.get("RANK", args.node_rank))
    if nodes < 1 or args.num_processes < 1 or not 0 <= node < nodes:
        raise ValueError("Invalid node count, node rank or local process count")
    return nodes * args.num_processes, node * args.num_processes, None


def resolve_delay_counts(args):
    for name, default in (("delay_exp_before", 0), ("delay_exp_after", 1000)):
        if getattr(args, name) is None:
            setattr(args, name, default)


def validate_args(args, world):
    resolve_delay_counts(args)
    if any(isinstance(getattr(args, key), list) for key in MATRIX_FIELDS):
        capacities = []
        for case in matrix_cases(args):
            try:
                capacities.append(validate_args(case, world))
            except ValueError as exc:
                values = {key: getattr(case, key) for key in MATRIX_FIELDS}
                raise ValueError(f"Unsupported LL combination {values}: {exc}") from exc
        return max(capacities)
    if args.num_bytes != 8 << 30:
        raise ValueError("LL ST requires --num-bytes 8589934592 (exactly 8 GiB)")
    if world not in (16, 32, 64, 128, 256):
        raise ValueError("LL ST requires EP16/32/64/128/256; EP8 would exercise HT, not LL")
    m = args.num_tokens if args.num_max_tokens_per_rank is None else args.num_max_tokens_per_rank
    if not 0 < args.num_tokens <= m <= 256:
        raise ValueError("LL ST requires 0 < actual B <= M <= 256")
    if not 4 <= args.hidden <= 2147483647:
        raise ValueError("H must be >=4 for ST row identifiers and fit native int; native layout checks apply")
    if not 1 <= args.num_topk <= 16 or not world <= args.num_experts <= 1024 or args.num_experts % world:
        raise ValueError("Require K=1..16, EP<=E<=1024 and E divisible by EP")
    if args.num_sms != 0 or args.num_qps != 0:
        raise ValueError("LL ST requires --num-sms=0 and --num-qps=0; no HT fallback is permitted")
    if args.warmup < 0 or args.num_iters < 1 or args.repeat_combine < 2:
        raise ValueError("Require warmup>=0, num-iters>=1 and repeat-combine>=2")
    if not 1 <= args.num_cpu_timeout_secs <= 300:
        raise ValueError("num-cpu-timeout-secs must be in [1,300]")
    if not (2 << 20) <= args.num_bytes <= (32 << 30) or args.num_bytes % (2 << 20):
        raise ValueError("num-bytes must be 2 MiB aligned and between 2 MiB and 32 GiB")
    if args.delay_rows <= 0 or args.delay_cols <= 0 or min(args.delay_exp_before, args.delay_exp_after) < 0:
        raise ValueError("Delay tensor dimensions must be positive and exp counts nonnegative")
    if not 0 <= args.perf_tail <= args.num_iters:
        raise ValueError("Require 0 <= perf-tail <= num-iters")
    if args.clock_align and args.skip_perf_test:
        raise ValueError("--clock-align requires performance sampling")
    for name, low, high in (
        ("samples", 8, 256),
        ("warmup_samples", 0, 32),
        ("calibration_windows", 3, 16),
        ("calibration_gap_secs", 0, 120),
        ("lead_us", 1000, 10_000_000),
        ("interval_us", 100, 1_000_000),
        ("timeout_secs", 1, 60),
    ):
        if not low <= getattr(args, "clock_align_" + name) <= high:
            raise ValueError(f"clock-align-{name.replace('_', '-')} must be in [{low},{high}]")
    if not 0 < args.clock_align_model_max_age_secs <= 3600:
        raise ValueError("clock-align-model-max-age-secs must be in (0,3600]")
    limit = args.clock_align_max_pair_error_ns
    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        raise ValueError("clock-align-max-pair-error-ns must be positive and finite")
    if args.output and Path(args.output).exists():
        raise ValueError("Output file already exists")
    return m


def make_routes(world, b, k, e, seed):
    """Independent CPU routes: no repeated experts within any token."""
    rng = random.Random(seed)
    result = []
    for _ in range(world):
        rows = []
        for _ in range(b):
            chosen = rng.sample(range(e), k)
            rows.append(chosen)
        result.append(rows)
    return result


def expert_entries(routes, experts, world, rank):
    local = experts // world
    result = [[] for _ in range(local)]
    for source, rows in enumerate(routes):
        for token, selected in enumerate(rows):
            for expert in selected:
                if rank * local <= expert < (rank + 1) * local:
                    result[expert - rank * local].append((source, token))
    return result


def payload(sources, tokens, hidden, dtype):
    import torch

    sources, tokens = torch.as_tensor(sources), torch.as_tensor(tokens)
    cols = torch.arange(hidden)
    values = ((sources[:, None] * 3 + tokens[:, None] * 5 + cols) % 17 - 8).to(dtype)
    # Four small exact integers identify every row, even with FP8 input.
    values[:, 0], values[:, 1] = sources // 16, sources % 16
    values[:, 2], values[:, 3] = tokens // 16, tokens % 16
    return values


def fp8_scales(sources, tokens, hidden, scale_dtype):
    import torch

    groups = (hidden + 127) // 128
    if scale_dtype == "int32":
        return torch.full((len(sources), groups), 0x7F7F7F7F, dtype=torch.int32)
    # Finite, positive non-unit values with distinct low mantissa bits per row/group.
    bits = (
        0x3F000001
        + torch.as_tensor(sources)[:, None] * 65536
        + torch.as_tensor(tokens)[:, None] * 128
        + torch.arange(groups)
    )
    return bits.to(torch.int32).contiguous().view(torch.float32)


def expected_combine(routes, rank, hidden, dtype, fp32_scales=False):
    import torch

    b, k = len(routes[rank]), len(routes[rank][0])
    x = payload([rank] * b, list(range(b)), hidden, dtype).float()
    if fp32_scales:
        x *= fp8_scales([rank] * b, list(range(b)), hidden, "float32").repeat_interleave(128, dim=1)[:, :hidden]
    expected = torch.zeros_like(x)
    for token in range(b):
        for slot in range(k):
            expert = routes[rank][token][slot]
            if expert >= 0:
                expert_value = (x[token] * ((expert % 4 + 1) / 4) + (expert % 3 - 1) / 8).to(dtype).float()
                expected[token] += expert_value * ((slot + 1) / 32)
    return expected.to(dtype)


def prepare_experts(recv, counts, rank, experts, world, expert_dtype):
    import torch

    values = recv[0] if isinstance(recv, tuple) else recv
    output = torch.zeros(values.shape, dtype=expert_dtype, device=values.device)
    start = 0
    for local, count in enumerate(counts):
        expert = rank * (experts // world) + local
        block = values[start : start + count].float()
        if isinstance(recv, tuple) and recv[1].dtype == torch.float32:
            block = block * recv[1][start : start + count].repeat_interleave(128, dim=1)[:, : values.shape[1]]
        output[start : start + count] = (block * ((expert % 4 + 1) / 4) + (expert % 3 - 1) / 8).to(expert_dtype)
        start += count
    return output


def verify_dispatch(recv, handle, entries, args, world, m):
    import torch

    counts = [len(rows) for rows in entries]
    r = sum(counts)
    exact = bool(args.do_cpu_sync) and not args.without_buffer_group
    c = world * m * min(args.num_topk, args.num_experts // world)
    values = recv[0] if isinstance(recv, tuple) else recv
    expected_rows = r if exact else c
    if tuple(values.shape) != (expected_rows, args.hidden) or handle.num_expanded_tokens != expected_rows:
        raise AssertionError("LL R/C shape or handle row count differs from the contract")
    if any(
        value is not None
        for value in (
            handle.expert_recv_counts,
            handle.num_unaligned_recv_tokens_per_expert,
            handle.psum_num_recv_tokens_per_expert,
        )
    ):
        raise AssertionError("LL handle count tensors must be None")
    if int(handle.send_counts[-1].item()) != r:
        raise AssertionError("LL send_counts does not end at exact R")
    if handle.num_recv_tokens != (None if exact else world * m):
        raise AssertionError("LL recv token metadata differs from R/C contract")
    if handle.num_recv_tokens_per_expert_list != (None if exact else []):
        raise AssertionError("Unexpected CPU expert-list field")
    if isinstance(recv, tuple):
        if recv[1].dtype != getattr(torch, args.fp8_scale_dtype) or recv[1].shape != (
            expected_rows,
            (args.hidden + 127) // 128,
        ):
            raise AssertionError("FP8 scale layout mismatch")
    start = 0
    for rows in entries:
        block = values[start : start + len(rows)].float().cpu()
        if rows:
            ids = (block[:, 0].to(torch.int64) * 16 + block[:, 1].to(torch.int64)) * args.num_tokens
            ids += block[:, 2].to(torch.int64) * 16 + block[:, 3].to(torch.int64)
            order = ids.argsort()
            sources, tokens = zip(*rows)
            reference = payload(sources, tokens, args.hidden, torch.float32)
            torch.testing.assert_close(block[order], reference, rtol=0, atol=0)
            if isinstance(recv, tuple):
                actual_scales = recv[1][start : start + len(rows)].cpu()[order].contiguous()
                reference_scales = fp8_scales(sources, tokens, args.hidden, args.fp8_scale_dtype)
                if not torch.equal(actual_scales.view(torch.int32), reference_scales.view(torch.int32)):
                    raise AssertionError("FP8 scale bits or row association were not preserved")
        start += len(rows)


def control_device(args, torch):
    return "npu" if args.group_backend == "hccl" else "cpu"


def trace_call(args, label, action, *values, **kwargs):
    """Log Host boundaries without introducing device synchronization."""
    enabled = getattr(args, "trace_ops", False)

    def report(state):
        import torch.distributed as dist

        print(
            "[LL ST TRACE] "
            + json.dumps(
                {
                    "time": datetime.now().isoformat(timespec="milliseconds"),
                    "rank": dist.get_rank(),
                    "case_id": getattr(args, "case_id", None),
                    "phase": getattr(args, "_case_phase", None),
                    "op": label,
                    "state": state,
                }
            ),
            flush=True,
        )

    if enabled:
        report("enter")
    try:
        result = action(*values, **kwargs)
    except Exception:
        if enabled:
            report("error")
        raise
    if enabled:
        report("return")
    return result


def agree_check(action, args, rank):
    """Make assertion failures visible to all peers before another device call."""
    import torch
    import torch.distributed as dist

    error = None
    try:
        trace_call(args, "check.action", action)
    except Exception as exc:
        error = exc
        print(f"[rank {rank}] check failed: {exc}", flush=True)
    status = torch.tensor([int(error is not None)], dtype=torch.int32, device=control_device(args, torch))
    trace_call(args, "check.all_reduce", dist.all_reduce, status, op=dist.ReduceOp.MAX)
    if trace_call(args, "check.status.item", status.item):
        raise AssertionError("LL ST correctness failed on at least one rank") from error


def completion_boundary(args=None):
    """Test-side all-rank completion required by the existing LL call contract."""
    import torch
    import torch.distributed as dist

    trace_call(args, "boundary.synchronize.before", torch.npu.synchronize)
    trace_call(args, "boundary.barrier", dist.barrier)
    trace_call(args, "boundary.synchronize.after", torch.npu.synchronize)


def record_case_progress(args, rank, m, mode, phase, error=None):
    """Persist case identity outside timed loops so interrupted runs remain diagnosable."""
    previous = getattr(args, "_case_phase", None)
    args._case_phase = phase
    entry = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "rank": rank,
        "case_id": args.case_id,
        "route": mode,
        "config": case_config(args, m),
        "phase": phase,
    }
    if error is not None:
        entry.update(failed_phase=previous, error=f"{type(error).__name__}: {error}")
    directory = Path(args.run_directory) / f"case_{args.case_id:05d}" / mode
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"progress_rank_{rank:03d}.jsonl").open("a") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if rank == 0 or error is not None:
        print("[LL ST] " + json.dumps(entry, ensure_ascii=False), flush=True)


def percentile(values, fraction):
    if not values or not 0.0 <= fraction <= 1.0:
        raise ValueError("Percentile requires nonempty values and a fraction in [0,1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lo = int(position)
    return ordered[lo] + (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]) * (position - lo)


def write_clock_report(directory, report):
    path = Path(directory) / "clock_alignment.json"
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def clock_run_report(args, world):
    return dict(
        schema="deepep_clock_alignment.per_round.v1",
        enabled=args.clock_align,
        status="running" if args.clock_align else "disabled",
        world_size=world,
        config=clock_config(args),
        operations=[],
        alignment_scope="Model-domain wait releases, not physical LL first-instruction times",
    )


def clock_config(args):
    return {key: value for key, value in vars(args).items() if key.startswith("clock_align")}


def gather_checked(args, stage, action):
    """Exchange local results or errors before any rank starts the next exchange."""
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        item = dict(rank=rank, stage=stage, value=action())
    except Exception as exc:
        item = dict(rank=rank, stage=stage, error=f"{type(exc).__name__}: {exc}")
    peers = [None] * world
    trace_call(args, stage, dist.all_gather_object, peers, item)
    if [(p["rank"], p["stage"]) for p in peers] != [(i, stage) for i in range(world)]:
        raise RuntimeError(f"Inconsistent rank order or phase at {stage}")
    errors = {p["rank"]: p["error"] for p in peers if "error" in p}
    if errors:
        raise RuntimeError(f"LL ST failed during {stage} by rank: {errors}")
    return [p["value"] for p in peers]


def clock_alignment_state(buffer, native=None):
    from deep_ep._native import require_native
    from deep_ep._runtime import runtime_of
    from deep_ep.utils import ll_clock_model

    native = native or require_native("LL clock alignment")
    if (
        getattr(native, "low_latency_clock_alignment_version", None) != 1
        or getattr(native, "low_latency_clock_cycles_per_second", None) != ll_clock_model.CYCLES_PER_SECOND
        or not all(
            callable(getattr(native, name, None)) for name in ("low_latency_clock_sync", "low_latency_clock_sleep_at")
        )
    ):
        raise RuntimeError("Rebuild and install the wheel with LL clock alignment v1 (1 GHz)")
    runtime = runtime_of(buffer)
    if runtime.low_latency_comm_args is None:
        raise RuntimeError("Clock alignment requires initialized LL communication arguments")
    return dict(runtime=runtime, native=native, clock=ll_clock_model)


def clock_window(state, args, operation, window, keep_rows=False):
    """Use a fresh protocol generation even for refits within a single case."""
    import torch

    runtime, clock = state["runtime"], state["clock"]
    generation = getattr(args, "_clock_generation", 0) + 1
    args._clock_generation = generation
    if generation >= 1 << 32 or not 0 <= args.case_id < 1 << 16:
        raise ValueError("Clock protocol generation exhausted")
    magic = 0xC10C000000000000 | (args.case_id << 32) | generation
    count = args.clock_align_samples
    with torch.npu.stream(runtime.stream):
        # Unwritten rows (e.g. after a device timeout) must never pass sample validation.
        samples = torch.zeros((count, clock.SAMPLE_WORDS), dtype=torch.int64, device=f"npu:{runtime.device}")
        state["native"].low_latency_clock_sync(
            runtime.native,
            runtime.low_latency_comm_args,
            samples,
            count,
            args.clock_align_warmup_samples,
            magic,
            args.clock_align_timeout_secs * clock.CYCLES_PER_SECOND,
            runtime.stream.npu_stream,
        )
    runtime.stream.synchronize()
    rows = samples.cpu().tolist()
    for index, row in enumerate(rows):
        status = (row[6] >> 32) & 0xFFFFFFFF
        if status not in (0, 1):
            reason = "timeout" if status == 2 else f"device status {status}"
            raise RuntimeError(f"{operation} clock window {window} sample {index}: {reason}")
    anchor = clock.window_from_rows(rows, runtime.rank, window)
    return (anchor, rows) if keep_rows else anchor


def calibrate_clock_model(state, args, operation, reason="initial"):
    """Keep training samples and a disjoint holdout. All peers admit the same model list."""
    clock, runtime, report = state["clock"], state["runtime"], state["report"]
    calibration = dict(reason=reason, success=False, windows=[])
    report["calibrations"].append(calibration)
    windows = []
    for index in range(args.clock_align_calibration_windows):
        peers = gather_checked(
            args,
            f"{operation}.clock.calibrate.{index}",
            lambda: clock_window(state, args, operation, index, keep_rows=True),
        )
        windows.append(peers[runtime.rank][0])
        if runtime.rank == 0:
            calibration["windows"].append([dict(anchor=anchor, rows=rows) for anchor, rows in peers])
        if index + 1 < args.clock_align_calibration_windows:
            time.sleep(args.clock_align_calibration_gap_secs)
    models = gather_checked(args, f"{operation}.clock.models", lambda: clock.fit_model(windows, runtime.rank))
    calibration["models"] = models
    clock.validate_models(models, runtime.world_size)
    calibration["success"] = True
    state["models"] = models


def prepare_clock_alignment(buffer, args, operation):
    import torch
    import torch.distributed as dist

    report = dict(
        case_id=args.case_id, operation=operation, status="calibrating", calibrations=[], rounds=[], reference_rank=0
    )
    if dist.get_rank() == 0:
        args._clock_report["operations"].append(report)
    state = dict(report=report)

    def initialize():
        state.update(clock_alignment_state(buffer))
        runtime = state["runtime"]
        if (runtime.rank, runtime.world_size) != (dist.get_rank(), dist.get_world_size()):
            raise RuntimeError("LL runtime and control group ranks differ")
        with torch.npu.stream(runtime.stream):
            state["releases"] = torch.zeros(args.num_iters, dtype=torch.int64, device=f"npu:{runtime.device}")
        return state["clock"].MODEL_SCHEMA

    schemas = gather_checked(args, f"{operation}.clock.initialize", initialize)
    if len(set(schemas)) != 1:
        raise RuntimeError(f"Inconsistent clock model versions: {schemas}")
    report.update(
        model_schema=schemas[0],
        cycles_per_second=state["clock"].CYCLES_PER_SECOND,
        config=case_config(args, args.num_max_tokens_per_rank or args.num_tokens),
    )
    calibrate_clock_model(state, args, operation)
    report["status"] = "measuring"
    return state


def clock_round_plan(clock, models, previous_target, args):
    """Refresh the base after B's barriers and padding. Interval is a minimum spacing."""
    # Native v1 runs at 1 GHz. Keep absolute counters integral, including above 2**53.
    target = max(clock.reference_now(model) for model in models) + args.clock_align_lead_us * 1000
    if previous_target is not None:
        target = max(target, previous_target + args.clock_align_interval_us * 1000)
    peers = []
    for model in models:
        deadline = clock.local_deadline(model, target)
        peers.append(
            dict(rank=model["rank"], local_deadline=deadline, deadline_error=clock.error_budget(model, deadline))
        )
    errors = sorted((peer["deadline_error"]["total_ns"] for peer in peers), reverse=True)
    return dict(
        reference_target=target, ranks=peers, global_max_error_ns=errors[0], pair_error_bound_ns=sum(errors[:2])
    )


def prepare_clock_round(state, args, operation, iteration):
    clock, runtime, report = state["clock"], state["runtime"], state["report"]
    models = state["models"]

    def refresh():
        anchor = clock_window(state, args, operation, args.clock_align_calibration_windows + iteration)
        # Each process checks only its own calibration age. Host clocks need not agree.
        return anchor, clock.model_age_seconds(models[runtime.rank])

    peers = gather_checked(args, f"{operation}.clock.anchor.{iteration}", refresh)
    reason = None
    for model, (anchor, age) in zip(models, peers, strict=True):
        if age >= args.clock_align_model_max_age_secs:
            reason = f"rank {model['rank']} rate expired"
            break
        if abs(clock.reanchor_residual(model, anchor)) > clock.reanchor_limit(model, anchor):
            reason = f"rank {model['rank']} anchor residual exceeded prediction bound"
            break
    if reason:
        calibrate_clock_model(state, args, operation, reason)
    else:
        state["models"] = [clock.reanchor(m, p[0]) for m, p in zip(models, peers, strict=True)]
        clock.validate_models(state["models"], runtime.world_size)

    previous = report["rounds"][-1]["reference_target"] if iteration else None
    plan = clock_round_plan(clock, state["models"], previous, args)
    plan.update(
        iteration=iteration + 1,
        calibration=len(report["calibrations"]) - 1,
        anchors=[anchor for anchor, _ in peers],
        reanchored=not reason,
    )
    report["rounds"].append(plan)
    limit = args.clock_align_max_pair_error_ns
    if limit is not None and plan["pair_error_bound_ns"] > limit:
        raise RuntimeError(
            f"Clock pair error bound {plan['pair_error_bound_ns']} ns exceeds "
            f"--clock-align-max-pair-error-ns={limit} at {operation} round {iteration + 1}"
        )
    return plan["ranks"][runtime.rank]["local_deadline"]


def enqueue_clock_alignment(state, iteration, deadline):
    """Called inside the LL stream after producer waits, count reads and tiling uploads."""
    runtime = state["runtime"]
    state["native"].low_latency_clock_sleep_at(
        runtime.native, deadline, state["releases"][iteration : iteration + 1], runtime.stream.npu_stream
    )


def aligned_invoke(state, operation, iteration, deadline, invoke):
    runtime = state["runtime"]
    submitted = False

    def before_launch(name):
        nonlocal submitted
        if submitted or name != operation:
            raise RuntimeError(f"Unexpected LL launch {name} during {operation} round {iteration + 1}")
        enqueue_clock_alignment(state, iteration, deadline)
        submitted = True

    runtime._ll_before_launch = before_launch
    try:
        output = invoke()
        if not submitted:
            raise RuntimeError("Installed wheel lacks the LL pre-launch clock hook")
        return output
    finally:
        del runtime._ll_before_launch


def finish_clock_alignment(state, args, operation):
    """Recover each release with the fit and anchor that produced that round's deadline."""
    report, clock = state["report"], state["clock"]
    releases = gather_checked(args, f"{operation}.clock.releases", lambda: state["releases"].cpu().tolist())
    if any(len(row) != args.num_iters for row in releases) or len(report["rounds"]) != args.num_iters:
        raise RuntimeError("Clock release count differs from measured rounds")
    skews, lateness = [], []
    for index, plan in enumerate(report["rounds"]):
        models = report["calibrations"][plan["calibration"]]["models"]
        corrected, errors = [], []
        for rank, peer in enumerate(plan["ranks"]):
            model = models[rank]
            if plan["reanchored"]:
                model = clock.reanchor(model, plan["anchors"][rank])
            release = int(releases[rank][index])
            if release < peer["local_deadline"]:
                raise RuntimeError(f"Missing or early clock release on rank {rank}, round {index + 1}")
            reference = clock.forward_reference(model, release)
            error = clock.error_budget(model, release)
            peer.update(
                local_release_cycles=release,
                reference_release=reference,
                lateness_ns=reference - plan["reference_target"],
                release_error=error,
            )
            corrected.append(reference)
            errors.append(error["total_ns"])
            lateness.append(peer["lateness_ns"])
        skews.append(max(corrected) - min(corrected))
        plan.update(release_skew_ns=skews[-1], release_pair_error_bound_ns=sum(sorted(errors)[-2:]))
    summary = dict(
        accuracy_status="reported_only" if args.clock_align_max_pair_error_ns is None else "threshold_met",
        pair_error_bound_ns_max=max(p["pair_error_bound_ns"] for p in report["rounds"]),
        global_max_error_ns=max(p["global_max_error_ns"] for p in report["rounds"]),
        release_pair_error_bound_ns_max=max(p["release_pair_error_bound_ns"] for p in report["rounds"]),
    )
    for label, values in (("release_skew", skews), ("release_lateness", lateness)):
        for quantile in (50, 95, 99):
            summary[f"{label}_p{quantile}_ns"] = percentile(values, quantile / 100)
        summary[f"{label}_max_ns"] = max(values)
    report.update(status="completed", summary=summary)
    return summary


@contextmanager
def sampling_gc_guard():
    """Keep cyclic collections out of calibration and measured launches."""
    enabled = gc.isenabled()
    if enabled:
        gc.collect()
        gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def measure(invoke, args, operation, profile_dir, progress=None, *, buffer=None):
    """Measure exported device kernel tasks; never substitute Host wall time."""
    import torch
    import torch.distributed as dist
    import torch_npu

    kernel = f"{operation}_server_dedup_kernel"
    if progress:
        progress(f"{operation}.warmup")
    for _ in range(args.warmup):
        completion_boundary(args)
        output = trace_call(args, f"{operation}.invoke", invoke)
        assert output[-1].event is None
        trace_call(args, "device.synchronize", torch.npu.synchronize)
        del output
    with sampling_gc_guard():
        completion_boundary(args)
        state = None
        if args.clock_align:
            if progress:
                progress(f"{operation}.calibrate")
            state = prepare_clock_alignment(buffer, args, operation)
        if progress:
            progress(f"{operation}.profile")
        Path(profile_dir).mkdir(parents=True, exist_ok=True)
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profile_dir)),
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                export_type=torch_npu.profiler.ExportType.Text,
                l2_cache=False,
                data_simplification=False,
            ),
            profile_memory=True,
            with_stack=False,
            with_flops=False,
            with_modules=False,
        ):
            # One capture, no profiler.step(), matching profile_operator's launch pattern.
            alignment = torch.randn(128, dtype=torch.float32, device=control_device(args, torch))
            request = trace_call(
                args, f"{operation}.alignment.initial", dist.all_reduce, alignment, op=dist.ReduceOp.SUM, async_op=True
            )
            trace_call(args, f"{operation}.alignment.wait", request.wait)
            delay = torch.zeros(args.delay_rows, args.delay_cols, dtype=torch.float32, device="npu")
            for _ in range(args.delay_exp_before):
                torch.exp(delay, out=delay)
            for iteration in range(args.num_iters):
                completion_boundary(args)
                if state is not None:
                    deadline = prepare_clock_round(state, args, operation, iteration)
                with torch.profiler.record_function(f"deepep_ll_{operation}"):
                    if state is None:
                        output = trace_call(args, f"{operation}.invoke", invoke)
                    else:
                        output = trace_call(
                            args, f"{operation}.invoke", aligned_invoke, state, operation, iteration, deadline, invoke
                        )
                    assert output[-1].event is None
                if iteration == 0:
                    for _ in range(args.delay_exp_after):
                        torch.exp(delay, out=delay)
                    trace_call(
                        args,
                        f"{operation}.alignment.after_exp",
                        dist.all_reduce,
                        alignment,
                        op=dist.ReduceOp.SUM,
                        async_op=False,
                    )
                trace_call(args, "device.synchronize", torch.npu.synchronize)
                # Match warmup: release this result before the next invocation allocates its outputs.
                del output
            del delay, alignment
    if state is not None:
        clock_summary = finish_clock_alignment(state, args, operation)
    if progress:
        progress(f"{operation}.read_profile")
    samples = []

    def parse_profile():
        audit = {}
        samples.extend(kernel_durations(profile_dir, kernel, args.num_iters, clock_align=args.clock_align, audit=audit))
        Path(profile_dir).mkdir(parents=True, exist_ok=True)
        (Path(profile_dir) / "samples.json").write_text(
            json.dumps({"kernel": kernel, "kernel_us": samples, "profiler": audit}) + "\n"
        )

    agree_check(parse_profile, args, dist.get_rank())
    gathered = [None] * dist.get_world_size()
    trace_call(args, f"{operation}.samples.all_gather", dist.all_gather_object, gathered, samples)
    result = summarize_kernel(gathered, kernel, args.perf_tail)
    if state is not None:
        result["clock_alignment"] = clock_summary
    return result


def benchmark_environment(args, rank, world, libraries):
    """Distinguish the test checkout from the installed wheel and its bundled SHMEM."""
    import socket
    import subprocess

    import deep_ep
    import torch
    import torch_npu

    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        git_commit = None
    try:
        info = json.loads(Path(deep_ep.__file__).with_name("_build_info.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        info = {}
    cann_version = None
    if os.environ.get("ASCEND_HOME_PATH"):
        version_file = Path(os.environ["ASCEND_HOME_PATH"]) / "compiler/version.info"
        try:
            lines = version_file.read_text(encoding="utf-8").splitlines()
            cann_version = next((line.partition("=")[2].strip() for line in lines if line.startswith("Version=")), None)
        except (OSError, ValueError):
            pass
    device = torch.npu.current_device()
    try:
        name = torch.npu.get_device_name(device)
    except (AttributeError, RuntimeError):
        name = None
    try:
        properties = torch.npu.get_device_properties(device)
        device_aiv_cores = getattr(properties, "vector_core_num", None)
    except (AttributeError, RuntimeError):
        device_aiv_cores = None
    native = sys.modules.get("deep_ep._C")
    return {
        "rank": rank,
        "world_size": world,
        "hostname": socket.gethostname(),
        "local_rank": device,
        "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "pid": os.getpid(),
        "session": os.getsid(0) if hasattr(os, "getsid") else None,
        "git_commit": git_commit,
        "wheel_source_sha256": info.get("source_sha256"),
        "cann_version": cann_version,
        "build_cann_version": info.get("cann", {}).get("version"),
        "shmem_revision": info.get("shmem", {}).get("revision"),
        "torch_version": str(torch.__version__),
        "torch_npu_version": str(torch_npu.__version__),
        "npu_model": name,
        "ll_aiv_cores": getattr(native, "low_latency_aiv_cores", None),
        "device_aiv_cores": device_aiv_cores,
        "clock_align": args.clock_align,
        "libraries": libraries,
    }


def audit_environment(args, rank, world):
    import hashlib

    mapped = {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if len(line.split()) >= 6}
    classes = [
        [p for p in mapped if "/deep_ep/_C." in p and p.endswith(".so")],
        [p for p in mapped if p.endswith("/libdeepep_kernels.so")],
        [p for p in mapped if p.endswith("/libshmem.so")],
        [p for p in mapped if p.endswith("/aclshmem_bootstrap_config_store.so")],
    ]
    if not all(len(paths) == 1 for paths in classes):
        raise AssertionError(f"Cannot audit native/SDK mappings: {classes}")
    libraries = {paths[0]: hashlib.sha256(Path(paths[0]).read_bytes()).hexdigest() for paths in classes}
    live = benchmark_environment(args, rank, world, libraries)
    (Path(args.run_directory) / f"loaded_rank_{rank:03d}.json").write_text(json.dumps(live))
    return live


def run_case(buffer, args, rank, world, m, mode):
    import torch

    def progress(phase):
        record_case_progress(args, rank, m, mode, phase)

    progress("prepare")
    routes = make_routes(world, args.num_tokens, args.num_topk, args.num_experts, args.seed)
    entries = expert_entries(routes, args.num_experts, world, rank)
    counts = [len(rows) for rows in entries]
    expert_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    x = payload([rank] * args.num_tokens, range(args.num_tokens), args.hidden, expert_dtype)
    if args.dtype == "fp8":
        x = (
            x.to(torch.float8_e4m3fn).npu(),
            fp8_scales([rank] * args.num_tokens, range(args.num_tokens), args.hidden, args.fp8_scale_dtype).npu(),
        )
    else:
        x = x.npu()
    indices = torch.tensor(routes[rank], dtype=torch.int64, device="npu")
    weights = torch.arange(1, args.num_topk + 1, dtype=torch.float32, device="npu") / 32
    weights = weights.repeat(args.num_tokens, 1).contiguous()

    def dispatch():
        return buffer.dispatch(
            x,
            topk_idx=indices,
            topk_weights=weights,
            num_experts=args.num_experts,
            num_max_tokens_per_rank=m,
            do_expand=True,
            do_cpu_sync=bool(args.do_cpu_sync),
            do_handle_copy=bool(args.do_handle_copy),
            num_compute_units=args.num_sms,
            num_qps=args.num_qps,
        )

    environment = gather_checked(args, "environment", lambda: audit_environment(args, rank, world))
    if args.case_id == 0:
        args._environment = environment
    progress("dispatch.check")
    completion_boundary(args)
    recv, recv_idx, recv_weights, handle, event = trace_call(args, "dispatch.invoke", dispatch)
    assert event.event is None
    trace_call(args, "device.synchronize", torch.npu.synchronize)

    def check_backend():
        if not handle.is_low_latency or recv_idx is not None or recv_weights is not None:
            raise AssertionError("ST did not execute the LL backend or returned unexpected public weights")
        if handle.source_weights is None or handle.destination_index is None:
            raise AssertionError("LL handle lost its native tables/weights")

    agree_check(check_backend, args, rank)  # Never allow --skip-check to hide an HT fallback.
    if not args.skip_check:
        agree_check(lambda: verify_dispatch(recv, handle, entries, args, world, m), args, rank)
    if args.dispatch_only:
        result = {
            "case_id": args.case_id,
            "route": mode,
            "correctness": "skipped" if args.skip_check else "passed",
            "backend": "ll",
            "config": case_config(args, m),
            "tested_operations": ["dispatch"],
        }
        if not args.skip_perf_test:
            profile = Path(args.run_directory) / f"case_{args.case_id:05d}" / mode
            result["dispatch"] = measure(
                dispatch, args, "dispatch", profile / "dispatch" / f"rank_{rank:03d}", progress, buffer=buffer
            )
        if rank == 0:
            print(json.dumps(result, ensure_ascii=False), flush=True)
        completion_boundary(args)
        progress("complete")
        return result
    expert_output = prepare_experts(recv, counts, rank, args.num_experts, world, expert_dtype)
    expected = (
        expected_combine(
            routes,
            rank,
            args.hidden,
            expert_dtype,
            fp32_scales=args.dtype == "fp8" and args.fp8_scale_dtype == "float32",
        )
        if not args.skip_check
        else None
    )
    for repeat in range(args.repeat_combine):
        progress(f"combine.check.{repeat}")
        completion_boundary(args)
        out, returned_weights, completed = trace_call(
            args, "combine.invoke", buffer.combine, expert_output, handle, topk_weights=None
        )
        assert completed.event is None
        trace_call(args, "device.synchronize", torch.npu.synchronize)

        def check_combine():
            if returned_weights is not None or tuple(out.shape) != (args.num_tokens, args.hidden):
                raise AssertionError("LL combine public outputs differ from the contract")
            if expected is not None:
                torch.testing.assert_close(
                    out.cpu(),
                    expected,
                    rtol=0.01 if args.dtype != "fp16" else 0.003,
                    atol=0.03125 if args.dtype != "fp16" else 0.004,
                )

        agree_check(check_combine, args, rank)
    result = {
        "case_id": args.case_id,
        "route": mode,
        "correctness": "skipped" if args.skip_check else "passed",
        "backend": "ll",
        "config": case_config(args, m),
    }
    if not args.skip_perf_test:
        if rank == 0:
            print(f"[LL ST] timing dispatch/combine: warmup={args.warmup}, iterations={args.num_iters}", flush=True)
        profile = Path(args.run_directory) / f"case_{args.case_id:05d}" / mode
        rank_directory = f"rank_{rank:03d}"
        result["dispatch"] = measure(
            dispatch, args, "dispatch", profile / "dispatch" / rank_directory, progress, buffer=buffer
        )
        # Prepare fresh matching metadata and expert output outside the combine capture.
        progress("dispatch.refresh")
        completion_boundary(args)
        recv, _, _, handle, event = trace_call(args, "dispatch.invoke", dispatch)
        assert event.event is None
        trace_call(args, "device.synchronize", torch.npu.synchronize)
        expert_output = prepare_experts(recv, counts, rank, args.num_experts, world, expert_dtype)
        result["combine"] = measure(
            lambda: buffer.combine(expert_output, handle, topk_weights=None),
            args,
            "combine",
            profile / "combine" / rank_directory,
            progress,
            buffer=buffer,
        )
    if rank == 0:
        print(json.dumps(result, ensure_ascii=False), flush=True)
    completion_boundary(args)
    progress("complete")
    return result


def worker(local_rank, args):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    world, identity, external_local = launch_config(args, os.environ)
    rank = identity if external_local is not None else identity + local_rank
    m = validate_args(args, world)
    cases = list(matrix_cases(args))
    torch.npu.set_device(local_rank)
    torch.set_num_threads(1)
    helpers = runpy.run_path(str(Path(__file__).with_name("test_dispatch.py")))
    deep_ep = helpers["_import_installed_deep_ep"]()
    if rank == 0:
        print(f"[LL ST] Python: {sys.executable}; installed package: {deep_ep.__file__}", flush=True)
    from deep_ep._native import require_native

    native = require_native("LL ST")
    if not callable(getattr(native, "dispatch_low_latency", None)):
        raise RuntimeError("Installed wheel has no LL native entry; rebuild and install the migrated package")
    validate_native_cases(native, cases, world)
    dist.init_process_group(
        args.group_backend,
        init_method="env://",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=args.num_cpu_timeout_secs),
    )
    buffer = None
    clock_report = clock_run_report(args, world)
    try:
        run_directory = [None]

        def reserve_directory():
            if rank == 0:
                parent = Path(args.output_dir).absolute()
                parent.mkdir(parents=True, exist_ok=True)
                run_directory[0] = tempfile.mkdtemp(prefix=datetime.now().strftime("%m%d%H%M_"), dir=parent)

        agree_check(reserve_directory, args, rank)
        dist.broadcast_object_list(run_directory, src=0)
        args.run_directory = run_directory[0]
        modes = ("normal",)

        def save_plan():
            if rank == 0:
                manifest = {
                    "world_size": world,
                    "case_count": len(cases),
                    "routes": modes,
                    "cases": [
                        {"case_id": i, "config": case_config(case, validate_args(case, world))}
                        for i, case in enumerate(cases)
                    ],
                }
                (Path(args.run_directory) / "cases.json").write_text(json.dumps(manifest, indent=2) + "\n")
                print(f"[LL ST] run directory: {args.run_directory}", flush=True)

        agree_check(save_plan, args, rank)
        # Even a single rank with alignment disabled would diverge on the first exchange.
        schedule = dict(
            clock=clock_config(args),
            cases=[case_config(c, validate_args(c, world)) for c in cases],
            warmup=args.warmup,
            iterations=args.num_iters,
            dispatch_only=args.dispatch_only,
            repeats=args.repeat_combine,
            skip_check=args.skip_check,
            skip_perf=args.skip_perf_test,
            fresh_buffer=args.fresh_buffer_per_case,
            without_buffer_group=args.without_buffer_group,
            seed=args.seed,
            do_handle_copy=args.do_handle_copy,
            perf_tail=args.perf_tail,
            delay=[args.delay_rows, args.delay_cols, args.delay_exp_before, args.delay_exp_after],
        )
        schedules = [None] * world
        dist.all_gather_object(schedules, schedule)
        if any(peer != schedule for peer in schedules):
            raise RuntimeError("LL cases, clock configuration or sampling schedule differ across ranks")
        identity_args = (
            {"rank": rank, "world_size": world} if args.without_buffer_group else {"group": dist.group.WORLD}
        )

        def create_buffer(case):
            return trace_call(
                case,
                "buffer.create",
                deep_ep.ElasticBuffer,
                **identity_args,
                num_bytes=args.num_bytes,
                num_max_tokens_per_rank=m,
                hidden=0,
                num_topk=0,
                explicitly_destroy=True,
                num_cpu_timeout_secs=args.num_cpu_timeout_secs,
            )

        if not args.fresh_buffer_per_case:
            buffer = create_buffer(args)
        with torch.no_grad():
            results = []
            for case_id, case in enumerate(cases):
                case_m = validate_args(case, world)
                case.run_directory = args.run_directory
                case.case_id = case_id
                case._clock_report = clock_report
                if args.fresh_buffer_per_case:
                    buffer = create_buffer(case)
                for mode in modes:
                    try:
                        result = run_case(buffer, case, rank, world, case_m, mode)
                    except Exception as exc:
                        try:
                            record_case_progress(case, rank, case_m, mode, "failed", exc)
                        except Exception as log_error:
                            print(
                                f"[rank {rank}] case={case_id} route={mode}: cannot save failure: {log_error}",
                                flush=True,
                            )
                        raise
                    result["case_id"] = case_id
                    results.append(result)

                    def save_case():
                        if rank == 0:
                            directory = Path(args.run_directory) / f"case_{case_id:05d}" / mode
                            directory.mkdir(parents=True, exist_ok=True)
                            (directory / "result.json").write_text(
                                json.dumps(case_result_summary(result), indent=2) + "\n"
                            )

                    agree_check(save_case, case, rank)
                if args.fresh_buffer_per_case:
                    trace_call(case, "buffer.destroy", buffer.destroy)
                    buffer = None
        if rank == 0:
            if args.clock_align:
                clock_report["status"] = "completed"
            write_clock_report(args.run_directory, clock_report)
            report = {
                "environment": cases[0]._environment,
                "clock_alignment": {"enabled": args.clock_align, "report": "clock_alignment.json"},
                "status": "completed",
                "world_size": world,
                "case_count": len(cases),
                "result_count": len(results),
                "config": vars(args),
                "package": deep_ep.__file__,
                "measurement": "device kernel duration in us; maximum across ranks per iteration, then statistics across iterations",
                "alignment": "all ranks complete prior NPU work before each measured dispatch and combine",
                "results": results,
            }
            write_reports(args.run_directory, report)
            if args.output:
                path = Path(args.output)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(report, stream, indent=2)
                    stream.write("\n")
            print(
                f"[LL ST] saved {len(cases)} combinations / {len(results)} results to {args.run_directory}", flush=True
            )
    except Exception as exc:
        import traceback

        if rank == 0 and hasattr(args, "run_directory"):
            error = f"{type(exc).__name__}: {exc}"
            clock_report.update(status="failed", error=error)
            if clock_report["operations"] and clock_report["operations"][-1]["status"] != "completed":
                clock_report["operations"][-1].update(status="failed", error=error)
            try:
                write_clock_report(args.run_directory, clock_report)
            except (OSError, ValueError) as log_error:
                print(f"Cannot save clock failure: {log_error}", flush=True)
        traceback.print_exc()
        raise
    finally:
        # Runtime/device failures are not recovered or retried on HT.
        if buffer is not None:
            buffer.destroy()
        dist.destroy_process_group()


def configure_endpoints(args, environ):
    address = args.master_addr or environ.get("MASTER_ADDR")
    port = args.master_port if args.master_port is not None else environ.get("MASTER_PORT")
    endpoint = args.shmem_ip_port or environ.get("DEEPEP_SHMEM_ENDPOINT")
    if not address or port is None or not endpoint:
        raise ValueError(
            "Explicit MASTER_ADDR, MASTER_PORT and SHMEM endpoint are required via arguments/config or environment"
        )
    try:
        port = int(port)
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid master_port") from exc
    if not 0 < port < 65536:
        raise ValueError("Invalid master_port")
    environ.update(MASTER_ADDR=address, MASTER_PORT=str(port), DEEPEP_SHMEM_ENDPOINT=endpoint)


def main(argv=None):
    args = parse_args(argv)
    world, _, local = launch_config(args, os.environ)
    validate_args(args, world)
    if args.plan:
        cases = [
            {"case_id": i, **case_config(case, validate_args(case, world))} for i, case in enumerate(matrix_cases(args))
        ]
        print(
            json.dumps(
                {"world_size": world, "case_count": len(cases), "cases": cases, "clock": clock_config(args)}, indent=2
            )
        )
        return
    configure_endpoints(args, os.environ)
    if local is not None:
        worker(local, args)
    else:
        import torch.multiprocessing as mp

        mp.spawn(worker, args=(args,), nprocs=args.num_processes, join=True)


if __name__ == "__main__":
    main()
