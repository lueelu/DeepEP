# Copyright (c) 2026
"""Formal opt38 A timing tool: clock-sync-affine-per-topk-exp100-direct100-v1.

Reuses the repository's affine clock model and native clock-wait entries. The
formal run is one batch of 113 fresh samples: 3 correctness, 10 warmup, 100
direct wait+Dispatch submissions. Only the profiler taskDuration of
`dispatch_opt38a_jit` enters the tail50 aggregate.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

__test__ = False

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from deep_ep.utils import opt38a_reference as ref  # noqa: E402
from deep_ep.utils import opt38a_protocol as proto  # noqa: E402
from deep_ep.utils import ll_clock_model  # noqa: E402


def load_ll_st():
    path = PROJECT_ROOT / "tests" / "elastic" / "test_ep_low_latency.py"
    spec = importlib.util.spec_from_file_location("deepep_ll_st_timing", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep-size", type=int, default=32)
    parser.add_argument("--num-bytes", type=int, default=8 * 1024 ** 3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--group-backend", default="hccl")
    parser.add_argument("--ub-policy", choices=("strict", "reference"), default="reference")
    parser.add_argument("--output-dir", default="opt38_a_timing")
    parser.add_argument("--calibration-gap-secs", type=float, default=20.0)
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--skip-clock-wait", action="store_true",
                        help="explicitly run without clock waits; the formal gate fails")
    parser.add_argument("--prepare-only", action="store_true",
                        help="prepare prefill/calibration/Exp/deadlines and stop")
    return parser.parse_args()


def main():
    args = parse_args()
    import torch
    import torch.distributed as dist
    import torch_npu
    from deep_ep.backends.mesh_clos.elastic import ElasticBuffer
    from deep_ep._runtime import runtime_of
    from deep_ep._native import require_native

    llst = load_ll_st()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank % 16))
    if args.ep_size != 32 or world != 32:
        raise SystemExit("opt38 A timing requires EP32 / WORLD_SIZE=32")
    os.environ["DEEPEP_LL_BACKEND"] = "rdma"
    torch.npu.set_device(local_rank)
    dist.init_process_group(args.group_backend, init_method="env://", rank=rank, world_size=world)

    out_dir = Path(args.output_dir)
    profile_dir = out_dir / f"profile_rank{rank:03d}"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    routes = ref.generate_routes(seed_offset=args.seed)
    expected = ref.rank_tables(routes, rank)
    rows = expected["total_rows"]
    topk_bytes = ref.topk_input_bytes(routes, rank)
    dense_bytes = ref.dense_input_bytes(rank)
    exp_meta = torch.frombuffer(bytearray(ref.pack_tables(expected)), dtype=torch.uint8).npu()
    exp_ids = torch.frombuffer(bytearray(ref.identity_bytes(expected)), dtype=torch.int32).npu().view(rows, 4)
    exp_out = torch.frombuffer(bytearray(ref.output_bytes(routes, expected)), dtype=torch.uint8).npu().view(rows, ref.H)
    exp_scales = torch.frombuffer(bytearray(ref.output_scales_bytes(expected)), dtype=torch.int32).npu().view(
        rows, ref.SCALE_GROUPS)
    exp_totals = torch.tensor(expected["totals"], dtype=torch.int64, device="npu")
    mirror_bytes = b"".join(ref.topk_input_bytes(routes, s) for s in range(32))
    exp_mirror = torch.frombuffer(bytearray(mirror_bytes), dtype=torch.uint8).npu()
    exp_dense = torch.frombuffer(bytearray(ref.dense_input_bytes(proto.paired_source(rank))),
                                 dtype=torch.uint8).npu()

    buffer = None
    try:
        buffer = ElasticBuffer(group=dist.group.WORLD, num_bytes=args.num_bytes, explicitly_destroy=True)
        runtime = runtime_of(buffer)
        native = require_native("opt38 A timing")
        audit = buffer.opt38a_ub_audit(args.ub_policy)
        if args.ub_policy == "strict" and not audit["strict_allowed"]:
            raise SystemExit(f"UB_VALIDATION_PENDING: {audit}")
        if runtime.low_latency_comm_args is None:
            runtime.low_latency_comm_args = buffer._upload_low_latency(
                native.low_latency_comm_args(runtime.native), torch.device("npu", runtime.device)
            )
        llst.clock_wait_table_contract(native)

        def make_set():
            return {
                "topk_input": torch.frombuffer(bytearray(topk_bytes), dtype=torch.uint8).npu(),
                "dense_input": torch.frombuffer(bytearray(dense_bytes), dtype=torch.uint8).npu(),
                "output": torch.empty((8192, 3584), dtype=torch.float8_e4m3fn, device="npu"),
                "output_scales": torch.empty((8192, 28), dtype=torch.int32, device="npu"),
                "identities": torch.empty((8192, 4), dtype=torch.int32, device="npu"),
                "expert_totals": torch.empty((12,), dtype=torch.int64, device="npu"),
                "metadata": torch.full((658080,), 0xA5, dtype=torch.uint8, device="npu"),
                "comm_args": runtime.low_latency_comm_args,
            }

        total = 113
        sets = [make_set() for _ in range(total)]

        def verify(index):
            t = sets[index]
            if not torch.equal(t["metadata"], exp_meta):
                return "metadata"
            if not torch.equal(t["identities"][:rows], exp_ids):
                return "identities"
            if not torch.equal(t["expert_totals"], exp_totals):
                return "expert_totals"
            if not torch.equal(t["output"].view(torch.uint8)[:rows], exp_out):
                return "output_fp8"
            if not torch.equal(t["output_scales"][:rows], exp_scales):
                return "output_scales"
            return None

        dist.barrier()
        buffer.prefill_opt38_a(total, args.ub_policy)
        dist.barrier()

        mirror_ok = dense_ok = False
        for index in range(3):
            buffer.dispatch_opt38_a_submit(sets[index], index, args.ub_policy)
            error = verify(index)
            if error:
                raise RuntimeError(f"correctness sample {index} failed: {error}")
            if index == 0:
                snap = buffer.opt38a_snapshot(0)
                mirror_ok = bool(torch.equal(snap["mirror"], exp_mirror))
                dense_ok = bool(torch.equal(snap["dense"], exp_dense))
                if not mirror_ok or not dense_ok:
                    raise RuntimeError("snapshot mirror/paired-dense check failed")
        for index in range(3, 13):
            buffer.dispatch_opt38_a_submit(sets[index], index, args.ub_policy)
        torch.npu.synchronize()
        for index in range(3, 13):
            error = verify(index)
            if error:
                raise RuntimeError(f"warmup sample {index} failed: {error}")

        args_ns = SimpleNamespace(
            group_backend=args.group_backend, case_id=0, trace_rank=rank, trace_ops=False,
            clock_align_samples=64, clock_align_warmup_samples=8,
            clock_align_calibration_windows=4,
            clock_align_calibration_gap_secs=args.calibration_gap_secs,
            clock_align_lead_us=2000000, clock_align_interval_us=200,
            clock_align_max_pair_error_ns=None, clock_align_timeout_secs=30,
            num_iters=100, _clock_alignment_generation=0,
        )
        state = llst.clock_alignment_state(buffer)
        model, models, raw = llst.calibrate_clock_model(state, args_ns, "dispatch")

        # Batch prefix: 100 in-place Exp on one 118260 x 30720 FP32 tensor.
        delay = torch.zeros((118260, 30720), dtype=torch.float32, device="npu")
        wait_records = torch.empty((100, 56, 16), dtype=torch.int64, device="npu")
        deadline_tensor = torch.empty((100,), dtype=torch.int64, device="npu")
        batch_tag = 0x4F503338
        state_extra = {"window_rows": [], "reanchor": None}

        def prepare_clock_evidence():
            """Exp100, then a fresh anchor with age/residual/holdout enforcement."""
            llst.enqueue_exp_prefix(delay)
            torch.npu.synchronize()
            age = ll_clock_model.model_age_seconds(model)
            window, window_rows = llst.clock_window(state, args_ns, "dispatch", 99, keep_rows=True)
            state_extra["window_rows"] = window_rows
            residual = ll_clock_model.reanchor_residual(model, window)
            limit = ll_clock_model.reanchor_limit(model, window)
            recalibrated = age > proto.MAX_MODEL_AGE_SECS or abs(residual) > limit
            if recalibrated:
                model_fit, models_fit, raw_fit = llst.calibrate_clock_model(state, args_ns, "dispatch")
                holdout_ok = all(bool(item.get("residual_validated")) for item in models_fit)
            else:
                model_fit = ll_clock_model.reanchor(model, window)
                models_fit = llst.host_gather(args_ns, model_fit, "dispatch.clock.reanchor")
                llst.validate_clock_models(models_fit, world, "reanchor", rank)
                holdout_ok = True
            state_extra["reanchor"] = {
                "age_secs": round(age, 3), "residual_cycles": residual,
                "limit_cycles": limit, "holdout_validated": holdout_ok,
                "recalibrated": bool(recalibrated),
            }
            reference_target = llst.reference_base(models_fit, args_ns.clock_align_lead_us)
            targets = [reference_target + index * args_ns.clock_align_interval_us * 1000
                       for index in range(100)]
            table = [ll_clock_model.local_deadline(model_fit, target) for target in targets]
            deadline_tensor.copy_(torch.tensor(table, dtype=torch.int64, device="npu"))
            wait_records.fill_(-1)
            return model_fit, models_fit, raw_fit, table

        def write_prepared(model_fit, table):
            prepared = {
                "prefill_done": True,
                "exp100_done": True,
                "clock_model": model_fit,
                "reanchor": state_extra["reanchor"],
                "deadline_count": len(table),
                "deadlines": table,
                "wait_records_dtype": "int64",
                "wait_record_core_dim": 56,
                "wait_record_stride_words": 16,
            }
            (out_dir / f"opt38a_prepared_rank{rank:03d}.json").write_text(json.dumps(prepared, indent=2))

        if args.prepare_only:
            model, models, raw, deadlines = prepare_clock_evidence()
            write_prepared(model, deadlines)
            dist.barrier()
            if rank == 0:
                print(json.dumps({"status": "PREPARED", "deadlines": len(deadlines)}), flush=True)
            return
        if args.skip_clock_wait:
            failed = {
                "protocol": proto.PROTOCOL,
                "performance_status": "FORMAL_GATE_FAILED",
                "formal_gate": proto.formal_gate(True, 0, 0, False, skipped=True),
                "mean_us": None, "difference_us": None, "relative_difference_pct": None,
                "rank": rank,
            }
            (out_dir / f"opt38a_timing_failed_rank{rank:03d}.json").write_text(json.dumps(failed, indent=2))
            stop = torch.tensor([0], dtype=torch.int32, device="npu")
            dist.all_reduce(stop, op=dist.ReduceOp.MIN)
            return

        with torch_npu.profiler.profile(
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1, skip_first=0),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(profile_dir)),
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                export_type=torch_npu.profiler.ExportType.Text,
                l2_cache=False, data_simplification=False),
            profile_memory=False, with_stack=False, with_flops=False, with_modules=False,
        ) as profiler:
            model, models, raw, deadlines = prepare_clock_evidence()
            write_prepared(model, deadlines)
            dist.barrier()
            with torch.npu.stream(runtime.stream):
                for index in range(100):
                    native.low_latency_clock_wait_table(
                        runtime.native, deadline_tensor, 100, index, wait_records, batch_tag, True,
                        runtime.stream.npu_stream
                    )
                    buffer.dispatch_opt38_a_submit(sets[13 + index], 13 + index, args.ub_policy)
                torch.npu.synchronize()
            profiler.step()

        verify_errors = []
        if not args.skip_verify:
            for index in range(13, 113):
                error = verify(index)
                if error:
                    verify_errors.append(f"formal sample {index}: {error}")

        rows_all = llst.profiler_kernel_records(
            str(profile_dir), (proto.KERNEL_NAME,), {proto.KERNEL_NAME: proto.KERNEL_NAME})
        dispatches = [row for row in rows_all if row["logical"] == proto.KERNEL_NAME]
        ordered = llst.profiler_kernel_records(
            str(profile_dir), (llst.WAIT_PROFILER_ENTRY, proto.KERNEL_NAME),
            {llst.WAIT_PROFILER_ENTRY: llst.WAIT_PROFILER_ENTRY,
             proto.KERNEL_NAME: proto.KERNEL_NAME})
        waits = [row for row in ordered if row["logical"] == llst.WAIT_PROFILER_ENTRY]
        exp_rows = llst.profiler_kernel_records(
            str(profile_dir), proto.EXP_PROFILER_ENTRIES,
            {name: "exp" for name in proto.EXP_PROFILER_ENTRIES})

        profile_errors = []
        if len(dispatches) != 100:
            profile_errors.append(f"expected 100 {proto.KERNEL_NAME} tasks, found {len(dispatches)}")
        if len(waits) != 100:
            profile_errors.append(f"expected 100 formal clock-wait tasks, found {len(waits)}")
        if [row["logical"] for row in ordered] != [llst.WAIT_PROFILER_ENTRY, proto.KERNEL_NAME] * 100:
            profile_errors.append("formal sequence is not wait -> Dispatch for all 100 iterations")
        durations = [row["duration"] for row in dispatches]

        timeline = [
            {"name": row["name"], "start_us": row["start"], "duration_us": row["duration"],
             "rank": rank}
            for row in ordered + exp_rows if row.get("start") is not None
        ]
        timeline_errors = proto.validate_profile_timeline(timeline, [rank])

        wait_errors = proto.validate_wait_records(
            wait_records.detach().cpu().tolist(), deadlines, batch_tag)
        anchor = state_extra["reanchor"]
        model_errors = [] if anchor["recalibrated"] else proto.clock_model_rejection(
            anchor["age_secs"], anchor["residual_cycles"], anchor["limit_cycles"],
            anchor["holdout_validated"])

        # Actual-table weighted consumption chain from sample 0.
        width = ref.META_BYTES + 8192 * 16
        local = torch.cat([
            sets[0]["metadata"],
            sets[0]["identities"].view(torch.uint8).reshape(-1),
        ]).contiguous()
        gathered_tables = [torch.empty(width, dtype=torch.uint8, device="npu") for _ in range(world)]
        dist.all_gather(gathered_tables, local)
        local_chain_ok = 1
        chain_stats = None
        if rank == 0:
            tables = {}
            for r in range(world):
                blob = gathered_tables[r].detach().cpu().numpy().tobytes()
                tables[r] = ref.unpack_tables(blob[:ref.META_BYTES], blob[ref.META_BYTES:])
            chain_stats = ref.consumption_chain(tables, routes)
            local_chain_ok = int(
                all(chain_stats[k] == v for k, v in ref.EXPECTED_CONSUMPTION.items())
                and chain_stats["max_error"] <= 1e-6)
        chain_flag = torch.tensor([local_chain_ok], dtype=torch.int32, device="npu")
        dist.all_reduce(chain_flag, op=dist.ReduceOp.MIN)
        chain_ok = int(chain_flag.item()) == 1

        outputs_all = not args.skip_verify and not verify_errors and chain_ok
        evidence = {
            "outputs_checked": not args.skip_verify and not verify_errors,
            "payload_checked": not args.skip_verify,
            "tables_checked": True, "totals_checked": True,
            "mirror_checked": mirror_ok, "paired_dense_checked": dense_ok,
            "consumption_checked": chain_ok, "all_113_outputs_checked": outputs_all,
            "wait_records_checked": not wait_errors,
            "direct100_sequence_checked": not timeline_errors,
            "exp100_checked": not timeline_errors,
            "clock_model_checked": not model_errors,
        }
        missing = proto.evidence_missing(evidence)
        gate = proto.formal_gate(True, len(waits), len(dispatches), outputs_all)
        failures = []
        if wait_errors:
            failures.append(f"wait_errors={wait_errors[:3]}")
        if missing:
            failures.append(f"missing={missing}")
        if timeline_errors:
            failures.append(f"timeline_errors={timeline_errors[:3]}")
        if profile_errors:
            failures.append(f"profile_errors={profile_errors[:3]}")
        if verify_errors:
            failures.append(f"verify_errors={verify_errors[:3]}")
        if model_errors:
            failures.append(f"model_errors={model_errors[:3]}")
        if failures:
            gate = {"status": "FORMAL_GATE_FAILED", "detail": "; ".join(failures)}
        local_ok = gate["status"] == "PASSED"
        flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device="npu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        if int(flag.item()) == 0:
            if not local_ok:
                failed = {
                    "protocol": proto.PROTOCOL, "rank": rank, "formal_gate": gate,
                    "performance_status": "FORMAL_GATE_FAILED",
                    "mean_us": None, "difference_us": None, "relative_difference_pct": None,
                    "wait_errors": wait_errors[:20], "timeline_errors": timeline_errors[:20],
                    "profile_errors": profile_errors[:20], "verify_errors": verify_errors[:20],
                    "model_errors": model_errors, "evidence_missing": missing,
                    "evidence": evidence, "reanchor": anchor, "consumption": chain_stats,
                }
                (out_dir / f"opt38a_timing_failed_rank{rank:03d}.json").write_text(json.dumps(failed, indent=2))
            return

        gathered = [None] * world
        dist.all_gather_object(gathered, durations)
        summary = proto.tail50_summary({r: gathered[r] for r in range(world)}) if rank == 0 else None
        if rank == 0:
            summary.update({
                "protocol": proto.PROTOCOL,
                "kernel": proto.KERNEL_NAME,
                "ub_policy": args.ub_policy,
                "ub_audit": audit,
                "clock_models": models,
                "calibration_rows": raw,
                "reanchor": anchor,
                "reanchor_rows": state_extra["window_rows"],
                "deadline_table": deadlines,
                "performance_status": "MEASURED",
                "formal_gate": gate,
                "graph_used": False,
                "dispatch_trace_enabled": False,
                "sample_index": {"correctness": [0, 3], "warmup": [3, 13], "formal": [13, 113]},
                "all_113_outputs_checked": outputs_all,
                "evidence": evidence,
                "profile_counts": {"exp": len(exp_rows), "wait": len(waits),
                                   "dispatch": len(dispatches)},
                "consumption": chain_stats,
                "wait_error_count": len(wait_errors),
            })
            (out_dir / "opt38a_timing_summary.json").write_text(json.dumps(summary, indent=2))
            print(json.dumps({k: summary[k] for k in
                              ("mean_us", "difference_us", "relative_difference_pct",
                               "per_rank_mean_us", "samples")}, indent=2), flush=True)
        dist.barrier()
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
