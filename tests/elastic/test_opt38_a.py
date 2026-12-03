# Copyright (c) 2026
"""Device driver for the opt38 A / token_in_dispatch reproduction.

Run with torchrun on two hosts (16 ranks each), RDMA LL backend, 8 GiB
symmetric workspace:

    DEEPEP_LL_BACKEND=rdma torchrun --nproc-per-node 16 test_opt38_a.py \
        --ep-size 32 --group-backend hccl

The driver generates the exact section-5 inputs, runs the frozen 113-sample
lifecycle (3 correctness + 10 warmup + 100 measured), verifies every sample's
six tables and outputs against the offline reference, runs the actual-table
weighted consumption chain on rank 0, and records per-call event timings.
It is a script, not a pytest module.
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep-size", type=int, default=32)
    parser.add_argument("--num-bytes", type=int, default=8 * 1024 ** 3)
    parser.add_argument("--seed", type=int, default=0, help="route seed offset")
    parser.add_argument("--correctness", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--measured", type=int, default=100)
    parser.add_argument("--group-backend", default="hccl")
    parser.add_argument("--output-dir", default="opt38_a_run")
    parser.add_argument("--skip-payload", action="store_true",
                        help="skip the 29 MiB FP8 output comparison on correctness samples")
    parser.add_argument("--no-consumption", action="store_true")
    parser.add_argument("--skip-timing", action="store_true")
    return parser.parse_args()


def upload(byte_data):
    import torch

    return torch.frombuffer(bytearray(byte_data), dtype=torch.uint8).npu()


def tensor_bytes(tensor):
    return tensor.detach().cpu().numpy().tobytes()


def main():
    args = parse_args()
    if args.ep_size != 32:
        raise SystemExit("opt38 A is fixed to 32 ranks")
    import torch
    import torch.distributed as dist
    from deep_ep.backends.mesh_clos.elastic import ElasticBuffer
    from deep_ep._runtime import runtime_of

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world != 32:
        raise SystemExit("opt38 A requires WORLD_SIZE=32")

    os.environ["DEEPEP_LL_BACKEND"] = "rdma"
    dist.init_process_group(args.group_backend, init_method="env://", rank=rank, world_size=world)
    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    routes = ref.generate_routes(seed_offset=args.seed)
    topk_bytes = ref.topk_input_bytes(routes, rank)
    dense_bytes = ref.dense_input_bytes(rank)
    expected = ref.rank_tables(routes, rank)
    expected_meta = ref.pack_tables(expected)
    expected_ids = ref.identity_bytes(expected)
    expected_totals = struct.pack("<12q", *expected["totals"])
    expected_out = None if args.skip_payload else ref.output_bytes(routes, expected)
    expected_scales = None if args.skip_payload else ref.output_scales_bytes(expected)

    buffer = ElasticBuffer(
        rank=rank, world_size=world, num_bytes=args.num_bytes, explicitly_destroy=True
    )
    runtime = runtime_of(buffer)
    try:
        total = args.correctness + args.warmup + args.measured
        if total > 113:
            raise SystemExit("opt38 A supports at most 113 fresh samples per batch")
        dist.barrier()
        buffer.prefill_opt38_a(total)
        dist.barrier()
        errors = []
        samples = []
        first_artifacts = None
        for index in range(total):
            topk = upload(topk_bytes)
            dense = upload(dense_bytes)
            tensors = buffer.dispatch_opt38_a(topk, dense, index, synchronize=True)
            rows = expected["total_rows"]
            meta = tensor_bytes(tensors["metadata"])
            full_identities = tensor_bytes(tensors["identities"])
            identities = full_identities[:rows * 16]
            totals = tensor_bytes(tensors["expert_totals"])
            local_errors = []
            if meta != expected_meta:
                local_errors.append("metadata")
                actual = ref.unpack_tables(meta, identities)
                for field in ("descriptor", "send_counts", "token_type", "destination", "relay",
                              "source_mask", "source_weights_bits"):
                    if actual[field] != expected[field]:
                        local_errors.append("metadata." + field)
            if identities != expected_ids:
                local_errors.append("identities")
            if totals != expected_totals:
                local_errors.append("expert_totals")
            if index < args.correctness and not args.skip_payload:
                if tensor_bytes(tensors["output"])[:rows * ref.H] != expected_out:
                    local_errors.append("output_fp8")
                if tensor_bytes(tensors["output_scales"])[:rows * ref.SCALE_GROUPS * 4] != expected_scales:
                    local_errors.append("output_scales")
            samples.append({"index": index, "errors": local_errors})
            if local_errors:
                errors.append({"index": index, "errors": local_errors})
            if index == 0:
                first_artifacts = (meta, full_identities)

        flag = torch.tensor([1 if errors else 0], dtype=torch.int32, device="npu")
        dist.all_reduce(flag)
        if int(flag.item()) != 0:
            raise RuntimeError(f"rank {rank} correctness failed: {errors[:3]}")

        chain_stats = None
        if not args.no_consumption:
            # Gather every rank's actual six tables + identities.
            width = ref.META_BYTES + 8192 * 16
            local = torch.frombuffer(bytearray(first_artifacts[0] + first_artifacts[1]),
                                     dtype=torch.uint8).npu()
            gathered = [torch.empty(width, dtype=torch.uint8, device="npu") for _ in range(world)]
            dist.all_gather(gathered, local)
            chain_ok = 1
            if rank == 0:
                tables = {}
                for r in range(world):
                    raw = gathered[r].detach().cpu().numpy().tobytes()
                    tables[r] = ref.unpack_tables(raw[:ref.META_BYTES], raw[ref.META_BYTES:])
                chain_stats = ref.consumption_chain(tables, routes)
                ok = all(chain_stats[k] == v for k, v in ref.EXPECTED_CONSUMPTION.items())
                chain_ok = 1 if ok and chain_stats["max_error"] <= 1e-6 else 0
                if not chain_ok:
                    print(f"consumption chain failed: {chain_stats}", flush=True)
            chain_flag = torch.tensor([chain_ok], dtype=torch.int32, device="npu")
            dist.all_reduce(chain_flag)
            if int(chain_flag.item()) != 1:
                raise RuntimeError(f"consumption chain failed on rank 0: {chain_stats}")
            dist.barrier()

        timings = []
        if not args.skip_timing and args.measured > 0:
            start_index = args.correctness + args.warmup
            for index in range(start_index, total):
                topk = upload(topk_bytes)
                dense = upload(dense_bytes)
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                with torch.npu.stream(runtime.stream):
                    start.record()
                    live = buffer.dispatch_opt38_a(topk, dense, index, synchronize=False)
                    end.record()
                end.synchronize()
                del live
                timings.append(start.elapsed_time(end) * 1000.0)  # event timing, us
            dist.barrier()

        tail = timings[-50:] if len(timings) >= 50 else timings
        result = {
            "rank": rank,
            "samples": total,
            "errors": errors,
            "consumption": chain_stats,
            "event_us": {
                "raw": timings,
                "tail50_mean": statistics.fmean(tail) if tail else None,
            },
            "measurement_note": "event timing covers the timed Dispatch task only; prefill is "
                                "done once before the batch and excluded. The section 24.5 "
                                "formal protocol still needs the device profiler taskDuration "
                                "of dispatch_opt38a_jit plus the Exp100 batch prefix.",
        }
        if rank == 0:
            (out_dir / "summary_rank000.json").write_text(json.dumps(result, indent=2))
            print(json.dumps({k: result[k] for k in ("rank", "samples", "consumption")}, indent=2))
        else:
            (out_dir / f"summary_rank{rank:03d}.json").write_text(json.dumps(result, indent=2))
    finally:
        try:
            buffer.destroy()
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
