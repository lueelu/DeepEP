# Copyright (c) 2026
"""Device driver for the opt38 A / token_in_dispatch reproduction (PR75 repair).

Run with torchrun on two hosts (16 ranks each), RDMA LL backend, 8 GiB
symmetric workspace:

    DEEPEP_LL_BACKEND=rdma torchrun --nproc-per-node 16 test_opt38_a.py \
        --ep-size 32 --group-backend hccl [--ub-policy reference]

Lifecycle: exactly one batch of 113 fresh samples (3 correctness + 10 warmup +
100 formal). Inputs/outputs are preallocated before timing; the submit path
only prepares native Dispatch calls. Every sample's outputs and six tables are
verified; sample 0 also snapshots the full mirror and paired dense inbox and
runs the actual-table weighted consumption chain on rank 0.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import struct
import sys
from pathlib import Path

__test__ = False

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from deep_ep.utils import opt38a_reference as ref  # noqa: E402
from deep_ep.utils import opt38a_protocol as proto  # noqa: E402

POLICY_CODE = {"strict": 0, "reference": 1}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep-size", type=int, default=32)
    parser.add_argument("--num-bytes", type=int, default=8 * 1024 ** 3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--correctness", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--measured", type=int, default=100)
    parser.add_argument("--group-backend", default="hccl")
    parser.add_argument("--ub-policy", choices=("strict", "reference"), default="strict")
    parser.add_argument("--output-dir", default="opt38_a_run")
    parser.add_argument("--skip-payload", action="store_true",
                        help="correctness-only debug mode; does not produce a valid perf result")
    parser.add_argument("--no-consumption", action="store_true")
    return parser.parse_args()


def upload(byte_data, dtype=__import__("torch").uint8):
    import torch

    return torch.frombuffer(bytearray(byte_data), dtype=dtype).npu()


def main():
    args = parse_args()
    if args.ep_size != 32:
        raise SystemExit("opt38 A is fixed to 32 ranks")
    import torch
    import torch.distributed as dist
    from deep_ep.backends.mesh_clos.elastic import ElasticBuffer
    from deep_ep._runtime import runtime_of
    from deep_ep._native import require_native

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank % 16))
    if world != 32:
        raise SystemExit("opt38 A requires WORLD_SIZE=32")
    os.environ["DEEPEP_LL_BACKEND"] = "rdma"
    torch.npu.set_device(local_rank)
    dist.init_process_group(args.group_backend, init_method="env://", rank=rank, world_size=world)

    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    routes = ref.generate_routes(seed_offset=args.seed)
    expected = ref.rank_tables(routes, rank)
    rows = expected["total_rows"]
    topk_bytes = ref.topk_input_bytes(routes, rank)
    dense_bytes = ref.dense_input_bytes(rank)

    # Device-side expected artifacts (built once, outside timing).
    exp_meta = upload(ref.pack_tables(expected))
    exp_ids = upload(ref.identity_bytes(expected), torch.int32).view(rows, 4)
    exp_out = (upload(ref.output_bytes(routes, expected)).view(rows, ref.H)
               if not args.skip_payload else None)
    exp_scales = (upload(ref.output_scales_bytes(expected), torch.int32).view(rows, ref.SCALE_GROUPS)
                  if not args.skip_payload else None)
    exp_totals = torch.tensor(expected["totals"], dtype=torch.int64, device="npu")
    mirror_bytes = b"".join(ref.topk_input_bytes(routes, s) for s in range(32))
    exp_mirror = upload(mirror_bytes)
    exp_dense = upload(ref.dense_input_bytes(proto.paired_source(rank)))

    buffer = None
    try:
        total = args.correctness + args.warmup + args.measured
        plan = proto.lifecycle_plan(args.correctness, args.warmup, args.measured)
        buffer = ElasticBuffer(group=dist.group.WORLD, num_bytes=args.num_bytes, explicitly_destroy=True)
        runtime = runtime_of(buffer)
        if runtime.device != local_rank:
            raise RuntimeError(f"opt38 A local device mismatch: {runtime.device} != {local_rank}")

        # R2: negotiate one UB policy and audit value across all ranks.
        audit = buffer.opt38a_ub_audit(args.ub_policy)
        audit_vec = torch.tensor([
            int(audit["reported_ub_bytes"]), int(audit["explicit_ub_end"]),
            int(bool(audit["strict_allowed"])), POLICY_CODE[args.ub_policy],
        ], dtype=torch.int32, device="npu")
        lo = audit_vec.clone()
        hi = audit_vec.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX)
        if not torch.equal(lo, hi):
            raise RuntimeError(f"opt38 A ranks disagree on UB audit/policy: {lo.tolist()} vs {hi.tolist()}")
        strict_flag = audit_vec[2].clone()
        dist.all_reduce(strict_flag, op=dist.ReduceOp.MIN)
        if args.ub_policy == "strict" and int(strict_flag.item()) == 0:
            audit["status"] = "UB_VALIDATION_PENDING"
            if rank == 0:
                print(json.dumps({"status": audit["status"], "audit": audit}), flush=True)
            raise SystemExit(3)
        if int(strict_flag.item()) == 0:
            audit["status"] = "REFERENCE_UNPROVEN"

        native = require_native("opt38 A driver")
        if runtime.low_latency_comm_args is None:
            runtime.low_latency_comm_args = buffer._upload_low_latency(
                native.low_latency_comm_args(runtime.native), torch.device("npu", runtime.device)
            )
        comm_args = runtime.low_latency_comm_args

        def make_set():
            return {
                "topk_input": upload(topk_bytes),
                "dense_input": upload(dense_bytes),
                "output": torch.empty((8192, 3584), dtype=torch.float8_e4m3fn, device="npu"),
                "output_scales": torch.empty((8192, 28), dtype=torch.int32, device="npu"),
                "identities": torch.empty((8192, 4), dtype=torch.int32, device="npu"),
                "expert_totals": torch.empty((12,), dtype=torch.int64, device="npu"),
                "metadata": torch.full((658080,), 0xA5, dtype=torch.uint8, device="npu"),
                "comm_args": comm_args,
            }

        sets = [make_set() for _ in range(total)]

        def verify(index):
            tensors = sets[index]
            errors = []
            if not torch.equal(tensors["metadata"], exp_meta):
                errors.append("metadata")
            if not torch.equal(tensors["identities"][:rows], exp_ids):
                errors.append("identities")
            if not torch.equal(tensors["expert_totals"], exp_totals):
                errors.append("expert_totals")
            if not args.skip_payload:
                if not torch.equal(tensors["output"].view(torch.uint8)[:rows], exp_out):
                    errors.append("output_fp8")
                if not torch.equal(tensors["output_scales"][:rows], exp_scales):
                    errors.append("output_scales")
            return errors

        dist.barrier()
        buffer.prefill_opt38_a(total, args.ub_policy)
        dist.barrier()

        correctness_end = args.correctness
        warmup_end = args.correctness + args.warmup

        def write_failure(phase, sample, detail):
            payload = {"rank": rank, "phase": phase, "sample": sample, "detail": detail,
                       "device_status": "FAILED", "performance_status": "NOT_RUN",
                       "mean_us": None, "difference_us": None, "relative_difference_pct": None}
            (out_dir / f"opt38a_failure_rank{rank:03d}.json").write_text(json.dumps(payload, indent=2))

        def gate(errors, phase, sample):
            local_ok = 0 if errors else 1
            flag = torch.tensor([local_ok], dtype=torch.int32, device="npu")
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            if int(flag.item()) == 0:
                if errors:
                    write_failure(phase, sample, errors)
                if rank == 0:
                    print(json.dumps({"status": "STOPPED", "phase": phase,
                                      "sample": sample, "errors": errors}), flush=True)
                raise SystemExit(5)

        def guarded(phase, sample, action):
            local_ok = True
            try:
                action()
            except SystemExit:
                # gate() already coordinated the all-rank stop before exiting.
                raise
            except Exception as exc:  # noqa: BLE001
                local_ok = False
                write_failure(phase, sample, [f"{type(exc).__name__}: {exc}"])
            flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device="npu")
            try:
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            except Exception:  # noqa: BLE001
                raise
            if int(flag.item()) == 0:
                if local_ok:
                    write_failure(phase, sample, ["peer rank failed"])
                if rank == 0:
                    print(json.dumps({"status": "STOPPED", "phase": phase, "sample": sample,
                                      "errors": [] if local_ok else ["local failure"]}), flush=True)
                raise SystemExit(5)

        checked = {"mirror": False, "dense": False, "samples": 0}

        # sample0: submit -> complete -> full output/snapshot check -> all ranks.
        def sample0():
            buffer.dispatch_opt38_a_submit(sets[0], 0, args.ub_policy, synchronize=False)
            torch.npu.synchronize()
            errors = verify(0)
            snap = buffer.opt38a_snapshot(0)
            checked["mirror"] = bool(torch.equal(snap["mirror"], exp_mirror))
            checked["dense"] = bool(torch.equal(snap["dense"], exp_dense))
            if not checked["mirror"]:
                errors.append("mirror")
            if not checked["dense"]:
                errors.append("paired_dense")
            checked["samples"] += 1
            gate(errors, "sample0", 0)
        guarded("sample0", 0, sample0)

        # sample0 actual-table consumption must gate sample1 and later phases.
        chain_stats = None
        chain_ok = True
        if not args.no_consumption:
            width = ref.META_BYTES + 8192 * 16
            local = torch.cat([
                sets[0]["metadata"],
                sets[0]["identities"].view(torch.uint8).reshape(-1),
            ]).contiguous()
            gathered = [torch.empty(width, dtype=torch.uint8, device="npu") for _ in range(world)]
            dist.all_gather(gathered, local)
            local_chain_ok = 1
            if rank == 0:
                tables = {}
                for r in range(world):
                    raw = gathered[r].detach().cpu().numpy().tobytes()
                    tables[r] = ref.unpack_tables(raw[:ref.META_BYTES], raw[ref.META_BYTES:])
                chain_stats = ref.consumption_chain(tables, routes)
                local_chain_ok = int(
                    all(chain_stats[k] == v for k, v in ref.EXPECTED_CONSUMPTION.items())
                    and chain_stats["max_error"] <= 1e-6
                )
            chain_flag = torch.tensor([local_chain_ok], dtype=torch.int32, device="npu")
            dist.all_reduce(chain_flag, op=dist.ReduceOp.MIN)
            chain_ok = int(chain_flag.item()) == 1
            gate([] if chain_ok else ["consumption"], "sample0-consumption", 0)
            dist.barrier()

        # sample1, sample2: each completes and gates the next one.
        for index in range(1, correctness_end):
            def one(index=index):
                buffer.dispatch_opt38_a_submit(sets[index], index, args.ub_policy, synchronize=False)
                torch.npu.synchronize()
                checked["samples"] += 1
                gate(verify(index), "correctness", index)
            guarded("correctness", index, one)

        # warmup 3..12: submit ten, complete once, verify each before any timing.
        def warmup():
            for index in range(correctness_end, warmup_end):
                buffer.dispatch_opt38_a_submit(sets[index], index, args.ub_policy, synchronize=False)
            torch.npu.synchronize()
            errors = []
            for index in range(correctness_end, warmup_end):
                errors.extend(f"{index}:{item}" for item in verify(index))
                checked["samples"] += 1
            gate(errors, "warmup", -1)
        guarded("warmup", -1, warmup)

        # formal 13..112: async submits, one completion, then every output/tables check.
        def formal():
            for index in range(warmup_end, total):
                buffer.dispatch_opt38_a_submit(sets[index], index, args.ub_policy, synchronize=False)
            torch.npu.synchronize()
            errors = []
            for index in range(warmup_end, total):
                errors.extend(f"{index}:{item}" for item in verify(index))
                checked["samples"] += 1
            gate(errors, "formal", -1)
        guarded("formal", -1, formal)

        outputs_ok = checked["samples"] == total
        state = proto.error_state(outputs_ok, chain_ok)

        payload_checked = not args.skip_payload
        all_113 = payload_checked and total == 113 and outputs_ok and chain_ok
        status = {
            "protocol": proto.PROTOCOL,
            "geometry": {"EP": 32, "R": 16, "B": 32, "H": ref.H, "K": ref.K, "E": ref.E},
            "sample_count": total,
            "correctness_count": args.correctness,
            "warmup_count": args.warmup,
            "formal_count": args.measured,
            "graph_used": False,
            "dispatch_trace_enabled": False,
            "ub_policy": args.ub_policy,
            "ub_audit": audit,
            "rank": rank,
            "output_state": state,
            "consumption": chain_stats,
            "device_status": "COMPLETED",
            "performance_status": "NOT_RUN",
            "formal_gate": "NOT_REQUESTED",
            "mean_us": None,
            "difference_us": None,
            "relative_difference_pct": None,
            "all_113_outputs_checked": all_113,
            "sample_index": {"correctness": [0, args.correctness],
                             "warmup": [args.correctness, args.correctness + args.warmup],
                             "formal": [args.correctness + args.warmup, total]},
            "evidence": {
                "outputs_checked": outputs_ok,
                "payload_checked": payload_checked,
                "tables_checked": outputs_ok,
                "totals_checked": outputs_ok,
                "mirror_checked": checked["mirror"],
                "paired_dense_checked": checked["dense"],
                "consumption_checked": not args.no_consumption and chain_ok,
                "all_113_outputs_checked": all_113,
            },
            "input_fingerprints": ref.input_fingerprints(routes),
        }
        (out_dir / f"opt38a_rank{rank:03d}.json").write_text(json.dumps(status, indent=2))
        if rank == 0:
            print(json.dumps({k: status[k] for k in ("output_state", "ub_policy", "consumption")},
                             indent=2), flush=True)
    finally:
        # Cleanup must never mask the first phase/runtime error.
        try:
            if buffer is not None:
                buffer.destroy()
        except Exception:  # noqa: BLE001
            pass
        try:
            dist.destroy_process_group()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
