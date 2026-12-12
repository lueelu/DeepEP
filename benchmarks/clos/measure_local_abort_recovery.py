r"""Measure Global Clos V2 recovery with one delayed, live rank on one Linux NPU host.

Run on four NPUs with:
    torchrun --standalone --nproc-per-node=4 benchmarks/clos/measure_local_abort_recovery.py \
        --keep-other-buffer --delay-s 3 --output ep4-recovery

All ranks keep their process and HCCL group. Each trial retires one SHMEM
instance and constructs a fresh one. With --keep-other-buffer a second
instance reuses its original handle after every recovery. Its checks and all
CPU reference comparisons run outside the measured intervals.

Release and rebuild use host wall time. Rebuild includes device synchronization.
The first dispatch and combine use completion events on the caller stream.
The first-pair wall time ends after both device operations complete. Raw host
timestamps are monotonic nanoseconds on this host. Summary durations are in ms.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
from types import SimpleNamespace


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2], help="DeepEP source checkout")
    parser.add_argument("--output", type=Path, required=True, help="new directory for per-rank JSONL and summary")
    parser.add_argument(
        "--mode",
        choices=("both", "collective", "local"),
        default="both",
        help="collective calls destroy(), local calls abort_local()",
    )
    parser.add_argument(
        "--keep-other-buffer",
        action="store_true",
        help="keep a second Buffer live and verify its saved handle each trial",
    )
    parser.add_argument("--trials", type=int, default=3, help="recovery trials per mode")
    parser.add_argument("--delay-s", type=float, default=3.0, help="delay before one rank starts old-Buffer release")
    parser.add_argument("--late-rank", type=int, default=-1, help="-1 selects the last rank")
    parser.add_argument("--tokens", type=int, default=129)
    parser.add_argument("--hidden", type=int, default=2816)
    parser.add_argument("--num-sms", type=int, default=32)
    args = parser.parse_args()
    if args.trials < 1 or min(args.tokens, args.hidden, args.num_sms) < 1:
        parser.error("trials, tokens, hidden and num-sms must be positive")
    if not math.isfinite(args.delay_s) or args.delay_s < 0:
        parser.error("delay-s must be a finite nonnegative number")
    return args


def trial_summary(rows, late_rank):
    late = next(row for row in rows if row["rank"] == late_rank)
    survivors = [row for row in rows if row["rank"] != late_rank]
    return {
        "mode": late["mode"],
        "trial": late["trial"],
        "trigger_skew_ms": (max(r["trigger"] for r in rows) - min(r["trigger"] for r in rows)) / 1e6,
        "late_rank_delay_ms": (late["release_start"] - late["trigger"]) / 1e6,
        "release_max_ms": max(r["release_end"] - r["release_start"] for r in rows) / 1e6,
        "survivor_release_max_ms": max(r["release_end"] - r["release_start"] for r in survivors) / 1e6,
        "all_survivors_returned_before_late_entered": max(r["release_end"] for r in survivors) < late["release_start"],
        "rebuild_max_ms": max(r["created"] - r["create_start"] for r in rows) / 1e6,
        "first_dispatch_stream_max_ms": max(r["first_dispatch_stream_ms"] for r in rows),
        "first_combine_stream_max_ms": max(r["first_combine_stream_ms"] for r in rows),
        "first_pair_max_ms": max(r["pair_done"] - r["created"] for r in rows) / 1e6,
        "fenced_to_first_pair_ms": (max(r["pair_done"] for r in rows) - min(r["trigger"] for r in rows)) / 1e6,
    }


def summarize(groups):
    results = {}
    for mode in dict.fromkeys(group["mode"] for group in groups):
        subset = [group for group in groups if group["mode"] == mode]
        stat = {
            "trials": len(subset),
            "early_release_trials": sum(group["all_survivors_returned_before_late_entered"] for group in subset),
        }
        for field in (key for key in subset[0] if key.endswith("_ms")):
            values = sorted(group[field] for group in subset)
            stat[field] = {"p50": median(values), "p95": values[math.ceil(0.95 * len(values)) - 1], "max": values[-1]}
        results[mode] = stat
    return results


def build_identity(repo):
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    lock = json.loads((repo / "dependencies.lock.json").read_text(encoding="utf-8"))
    libraries = {}
    maps = Path("/proc/self/maps")
    if maps.is_file():
        for line in maps.read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) != 6 or not fields[5].startswith("/"):
                continue
            path = Path(fields[5])
            if path.name.startswith(("libshmem", "libdeepep", "_clos_C.")) and str(path) not in libraries:
                if path.is_file():
                    libraries[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "test_checkout": head.stdout.strip() or None,
        "shmem_lock": lock["shmem"]["revision"],
        "rank0_libraries": libraries,
    }


def main():
    args = parse_args()
    size = int(os.environ.get("WORLD_SIZE", 0))
    if size < 2 or size != int(os.environ.get("LOCAL_WORLD_SIZE", 0)):
        raise SystemExit("Use single-host torchrun with at least two NPU ranks")
    late = size - 1 if args.late_rank == -1 else args.late_rank
    if not 0 <= late < size:
        raise SystemExit("late-rank must be in the EP group")
    source = args.repo.resolve() / "tests/clos/source"
    if not (source / "test_multi_buffer.py").is_file():
        raise SystemExit("Point --repo to the PR checkout containing tests/clos/source/test_multi_buffer.py")
    sys.path.insert(0, str(source))
    import torch
    import torch.distributed as dist
    import test_multi_buffer as checks
    from deep_ep import ElasticBuffer

    rank = int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    modes = ("collective", "local") if args.mode == "both" else (args.mode,)
    cfg = SimpleNamespace(
        api="v2",
        ep_size=size,
        hidden=args.hidden,
        num_tokens=args.tokens,
        num_topk=8,
        experts_per_rank=32,
        num_aiv=args.num_sms,
        dtype="bf16",
        seed=20260823,
        expert_alignment=1,
        expand=False,
        inject_error=False,
        allocate_on_comm_stream=False,
    )
    golden = checks.golden
    capacity = ElasticBuffer.get_buffer_size_hint(
        group, args.tokens, args.hidden, cfg.num_topk, machine_type="global_clos"
    )
    routes = golden._make_topk_idx(rank, cfg).to("npu")
    weights = golden._make_weights(rank, cfg).to("npu")
    caller_stream = torch.npu.current_stream()
    pair_start, dispatch_done, combine_done = (torch.npu.Event(enable_timing=True) for _ in range(3))

    def create():
        return ElasticBuffer(
            group,
            capacity,
            machine_type="global_clos",
            explicitly_destroy=True,
            num_max_tokens_per_rank=args.tokens,
            hidden=args.hidden,
            num_topk=cfg.num_topk,
            use_fp8_dispatch=False,
            use_1g_huge_pages=False,
        )

    def first_pair(owner, x):
        pair_start.record()
        out = checks.wait(
            owner.dispatch(
                x,
                topk_idx=routes,
                topk_weights=weights,
                num_experts=size * cfg.experts_per_rank,
                num_sms=args.num_sms,
                do_expand=False,
                async_with_compute_stream=True,
            )
        )
        dispatch_done.record()
        combined = checks.wait(
            owner.combine(out[0], out[3], topk_weights=out[2], num_sms=args.num_sms, async_with_compute_stream=True)
        )
        # The current stream has waited on both DeepEP completion events.
        combine_done.record()
        caller_stream.synchronize()
        return out, combined

    def verify(out, combined, delta):
        cfg.num_channels = out[3].num_channels
        checks.check_dispatch(out[:4], cfg, rank, delta)
        expected_x, expected_w = golden._combine_reference(rank, cfg, delta=delta)
        golden._assert_equal("recovery combine", combined[0], expected_x)
        golden._assert_equal("recovery combine weights", combined[1], expected_w)

    def fence():
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()

    owner = create()
    # Resolve any lazy communication and reference setup before starting the trials.
    warm = first_pair(owner, golden._to_npu(golden._make_dispatch_x(rank, cfg)))
    verify(*warm, 0.0)
    del warm
    other = create() if args.keep_other_buffer else None
    other_handle = None
    if other is not None:
        warm = first_pair(other, golden._to_npu(golden._make_dispatch_x(rank, cfg, 8.0)))
        verify(*warm, 8.0)
        other_handle = warm[0][3]
        del warm
    groups = []
    with (args.output / f"rank-{rank}.jsonl").open("x", encoding="utf-8") as raw:
        for trial in range(1, args.trials + 1):
            for index, mode in enumerate(modes):
                delta = float(2 * trial + index)
                x = golden._to_npu(golden._make_dispatch_x(rank, cfg, delta))
                # All old communication is complete before delaying the selected rank.
                fence()
                trigger = time.perf_counter_ns()
                if rank == late and args.delay_s:
                    time.sleep(args.delay_s)
                start = time.perf_counter_ns()
                if mode == "collective":
                    owner.destroy()
                else:
                    owner.abort_local()
                end = time.perf_counter_ns()
                # Align constructor entry separately from the caller's release time.
                # This HCCL rendezvous is possible because the delayed rank is alive.
                fence()
                create_start = time.perf_counter_ns()
                owner = create()
                torch.npu.synchronize()
                created = time.perf_counter_ns()
                out, combined = first_pair(owner, x)
                done = time.perf_counter_ns()
                dispatch_ms = pair_start.elapsed_time(dispatch_done)
                combine_ms = dispatch_done.elapsed_time(combine_done)
                if not all(0 < ms < math.inf for ms in (dispatch_ms, combine_ms)):
                    raise ValueError(f"Invalid NPU completion timings: dispatch={dispatch_ms}, combine={combine_ms}")
                verify(out, combined, delta)
                del out, combined
                if other is not None:
                    cfg.num_channels = other_handle.num_channels
                    other_delta = delta + 32.0
                    cached = checks.dispatch(other, cfg, rank, other_delta, handle=other_handle)
                    checks.check_dispatch(cached, cfg, rank, other_delta, cached=True)
                    checks.combine(other, cached, cfg, rank, other_delta)
                    del cached
                row = dict(
                    rank=rank,
                    pid=os.getpid(),
                    trial=trial,
                    mode=mode,
                    trigger=trigger,
                    release_start=start,
                    release_end=end,
                    create_start=create_start,
                    created=created,
                    pair_done=done,
                    first_dispatch_stream_ms=dispatch_ms,
                    first_combine_stream_ms=combine_ms,
                    other_buffer_verified=other is not None,
                )
                print(json.dumps(row), file=raw, flush=True)
                rows = [None] * size
                dist.all_gather_object(rows, row, group=group)
                if rank == 0:
                    groups.append(trial_summary(rows, late))
                    print("RECOVERY_TRIAL", json.dumps(groups[-1]), flush=True)
    owner.destroy()
    if other is not None:
        del other_handle
        other.destroy()
    dist.destroy_process_group()
    if rank == 0:
        report = dict(
            scope="single_host_same_members",
            build=build_identity(args.repo.resolve()),
            ep=size,
            late_rank=late,
            delay_s=args.delay_s,
            keep_other_buffer=args.keep_other_buffer,
            tokens=args.tokens,
            hidden=args.hidden,
            num_sms=args.num_sms,
            units="ms",
            summary=summarize(groups),
            trials=groups,
        )
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("RECOVERY_PASSED", json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
