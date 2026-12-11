# Copyright (c) 2026, Lu Lu
"""V2 Combine-only benchmark with a real Dispatch handle; launch with torchrun."""

import argparse
import csv
from datetime import timedelta
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import struct

__test__ = False


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--rank-lengths", type=int, nargs=16, metavar="N", action="append",
                        help="EP16 logical token count per rank. Repeat for multiple distributions in one session.")
    result.add_argument("--tokens", type=int, nargs="+", help="EP16 defaults to powers of two through BS512")
    result.add_argument("--hidden", type=int)
    result.add_argument("--topk", type=int, default=8)
    result.add_argument("--experts", type=int)
    result.add_argument("--shape", type=int, nargs=2, action="append", metavar=("HIDDEN", "EXPERTS"),
                        help="Repeat to run multiple shapes on one buffer, overriding --hidden and --experts")
    result.add_argument("--capacity", type=int, help="Fixed Dispatch capacity for every BS (default: max(256, BS) per call)")
    result.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    result.add_argument("--handle-format", choices=("dispatch", "put1-dispatch"), default="put1-dispatch")
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--warmup", type=int, default=5)
    result.add_argument("--iters", type=int, default=100)
    result.add_argument("--perf-tail", type=int, default=50, help="Number of final in-graph Combine calls to summarize")
    result.add_argument("--timer", choices=["profiler"], default="profiler", help=argparse.SUPPRESS)
    result.add_argument("--clock-lead-us", type=int, default=200000)
    result.add_argument("--clock-interval-us", type=int, default=5000)
    result.add_argument("--route", choices=["normal", "rank-hot"], default="normal",
                        help="rank-hot concentrates routes on the first K experts to exercise row tiling")
    result.add_argument("--exact-rows", action="store_true",
                        help="Request exact Dispatch receive shapes, including [0,H] on empty expert ranks")
    result.add_argument(
        "--check-only", action="store_true", help="Run Dispatch/Combine E2E correctness without profiling"
    )
    result.add_argument("--output", type=Path, required=True)
    return result


def benchmark_cases(args, world):
    shapes = [tuple(pair) for pair in args.shape] if args.shape else [(args.hidden, args.experts)]
    if len(shapes) != len(set(shapes)):
        raise ValueError("Duplicate benchmark shape")
    cases = []
    for hidden, experts in shapes:
        if hidden < 4 or not 1 <= args.topk <= 16 or not world <= experts <= 1024 or experts % world:
            raise ValueError("Require H>=4, K=1..16, EP<=E<=1024 and E divisible by EP")
        output = args.output / f"h{hidden}-e{experts}" if args.shape else args.output
        cases.extend((hidden, experts, output, bs) for bs in args.tokens)
    return cases


def set_workload_defaults(args, world):
    if args.tokens is None:
        if world == 16:
            if args.capacity is None:
                args.capacity = 512
            if args.capacity < 1:
                raise ValueError("Dispatch capacity must be positive")
            args.tokens = [1 << i for i in range(10) if (1 << i) <= args.capacity]
        else:
            args.tokens = [1, 2, 4, 32, 48, 64, 256]
    if world == 16 and not args.shape and args.hidden is None and args.experts is None:
        args.shape = [(3840, 384), (4096, 640)]
    if args.hidden is None:
        args.hidden = 3584
    if args.experts is None:
        args.experts = 640 if world == 16 and args.hidden == 4096 else 384


def rank_mean_report(gathered, tail):
    if tail <= 0 or not gathered or not gathered[0] or any(len(row) != len(gathered[0]) for row in gathered):
        raise ValueError("All ranks must report the same nonempty iteration count and a positive tail")
    if any(not math.isfinite(t) or t <= 0 for row in gathered for t in row):
        raise ValueError("Invalid kernel duration")
    iterations = [statistics.mean(column) for column in zip(*gathered)]
    selected = iterations[-tail:]
    return dict(mean_us=statistics.mean(selected), p50_us=statistics.median(selected),
                min_us=min(selected), max_us=max(selected), samples=len(selected),
                first_iteration=len(iterations) - len(selected) + 1, iterations_us=iterations)


def graph_kernel_durations(reference, directory, iterations):
    rows = reference.profiler_kernel_records(directory, ("clock_wait_table", "combine_put_jit"))
    if [row["entry"] for row in rows] != ["clock_wait_table", "combine_put_jit"] * iterations:
        raise ValueError("Expected one device wait and one PUT Combine per measured iteration")
    return [row["duration"] for row in rows[1::2]]


def check_clock_windows(peers):
    for index, records in enumerate(zip(*peers), start=1):
        if max(enter for enter, _ in records) >= min(release for _, release in records):
            raise ValueError(f"Ranks did not all finish before wait {index} released; increase the clock spacing")


def route_digest(routes):
    return hashlib.sha256(
        b"".join(struct.pack("<i", expert) for rows in routes for row in rows for expert in row)
    ).hexdigest()


def check_put_destinations(entries, types, destinations, rank, world, bs, capacity, topk):
    """Check the capacity-based physical row and BS-based inbox against the input routes."""
    group = 4 if world == 16 else 16
    row = 0
    for local_expert, records in enumerate(entries):
        occurrences = [0] * world
        for source, token in records:
            q = occurrences[source]
            occurrences[source] += 1
            role = types[row]
            if role == 3:  # Terminal member sent to the group's reduction rank.
                physical, owner, slot = destinations[row]
                region = ((source + rank) % world) * len(entries) + local_expert
                if (physical != region * capacity + q or owner // group != rank // group
                        or slot // topk != source * bs + token or slot % topk == 0):
                    raise AssertionError(f"Invalid terminal PUT destination at row {row}: {destinations[row]}")
            elif role in (1, 2):
                origin, source_token, slot = destinations[row]
                if (origin, source_token) != (source, token) or not 0 <= slot < topk:
                    raise AssertionError(f"Invalid return destination at row {row}: {destinations[row]}")
            else:
                raise AssertionError(f"Invalid Dispatch token type {role} at row {row}")
            row += 1


def benchmark_graph(buffer, expert, handle, expected, args, reference, rank, directory):
    import torch
    import torch.distributed as dist
    import torch_npu

    stream = buffer.get_comm_stream()

    def boundary():
        torch.npu.synchronize()
        dist.barrier()

    tolerance = dict(rtol=0, atol=0) if handle.world_size == 16 else dict(rtol=0.01, atol=0.03125)

    def invoke():
        return buffer.combine(expert, handle, allocate_on_comm_stream=True, async_with_compute_stream=True)

    # Compile and upload immutable tiling outside capture. Keep all captured
    # resources (including completion events and the borrowed output) alive.
    boundary()
    with torch.npu.stream(stream):
        eager, _, done = invoke()
        done.current_stream_wait(release_handle=True)
    boundary()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        output, _, captured_event = invoke()
    reference.agree_check(lambda: torch.testing.assert_close(eager.cpu(), expected, **tolerance), args, rank)
    # Change actual expert values across both inbox banks. Every rank finishes
    # the preceding replay before any rank reuses its symmetric workspace.
    for sign in (-1, 1, -1, 1):
        boundary()
        with torch.npu.stream(stream):
            expert.neg_()
            graph.replay()
        stream.synchronize()
        reference.agree_check(lambda: torch.testing.assert_close(output.cpu(), expected * sign,
                              **tolerance), args, rank)
    if args.check_only:
        return None
    state = reference.clock_alignment_state(buffer)
    native, session = state["native"], state["runtime"].native
    for _ in range(args.warmup):
        boundary()
        with torch.npu.stream(stream):
            graph.replay()
    boundary()
    words, stride = reference.clock_wait_table_contract(native)
    cores = native.low_latency_core_config()["active_aiv"]
    table = torch.zeros(args.iters, dtype=torch.int64, device=expert.device)
    records = torch.full((args.iters, cores, stride), -1, dtype=torch.int64, device=expert.device)
    batch = args.case_id + 1

    def clock_wait(index):
        native.low_latency_clock_wait_table(session, table, args.iters, index, records, batch, True,
                                            stream.npu_stream)

    # Compile the wait kernel before graph capture. The deadline table has a
    # fixed address and is populated only after all ranks have captured.
    boundary()
    clock_wait(0)
    stream.synchronize()
    records.fill_(-1)
    boundary()
    measured = torch.npu.NPUGraph()
    captured = []
    with torch.npu.graph(measured, stream=stream):
        for i in range(args.iters):
            clock_wait(i)
            captured.append(invoke())
    boundary()
    model, _, _ = reference.calibrate_clock_model(state, args, "combine")
    record = torch.empty(1, dtype=torch.int64, device=expert.device)
    target = torch.empty_like(record)
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(directory)),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            export_type=torch_npu.profiler.ExportType.Text, data_simplification=False),
    ):
        boundary()
        if rank == 0:
            native.low_latency_clock_sleep_at(session, 0, record, stream.npu_stream)
            stream.synchronize()
            target.fill_(reference.ll_clock_model.forward_reference(model, record.item()) + args.clock_lead_us * 1000)
        dist.broadcast(target, src=0)
        base = target.item()
        deadlines = [reference.ll_clock_model.local_deadline(model, base + i * args.clock_interval_us * 1000)
                     for i in range(args.iters)]
        with torch.npu.stream(stream):
            table.copy_(torch.tensor(deadlines, dtype=torch.int64))
            measured.replay()
        stream.synchronize()

    samples, windows = [], []
    local_hierarchy = handle.world_size == 16
    late = 0

    def read_samples():
        nonlocal late
        rows = records.tolist()
        evidence = reference.validate_wait_records(rows, iterations=args.iters, cores=cores, words=words,
                       stride_words=stride, batch_tag=batch, table=None if local_hierarchy else deadlines, rank=rank, label="combine")
        if local_hierarchy:
            for i, slots in enumerate(rows):
                if any(slot[1] < deadlines[i] for slot in slots):
                    raise RuntimeError(f"Rank {rank} clock released early in iteration {i}")
                late += sum(slot[0] >= deadlines[i] for slot in slots)
        for i, last_enter in enumerate(evidence["local_enter"]):
            first_release = min(slot[1] for slot in rows[i])
            # A wait starts only after this rank's preceding Combine finishes.
            # Compare in reference-clock units including the model uncertainty.
            upper = (reference.ll_clock_model.forward_reference(model, last_enter)
                     + reference.ll_clock_model.error_budget(model, last_enter)["total_ns"])
            lower = (reference.ll_clock_model.forward_reference(model, first_release)
                     - reference.ll_clock_model.error_budget(model, first_release)["total_ns"])
            windows.append((upper, lower))
        checks = range(args.iters) if local_hierarchy else (0, args.iters - 1)
        for index in checks:
            torch.testing.assert_close(captured[index][0].cpu(), expected, **tolerance)
        samples.extend(graph_kernel_durations(reference, directory, args.iters))

    reference.agree_check(read_samples, args, rank)
    peers = reference.host_gather(args, windows, "combine.clock.windows")
    args.clock_quality = "aligned"
    if local_hierarchy:
        late_count = sum(reference.host_gather(args, late, "combine.clock.late"))
        overlaps = [i for i, slots in enumerate(zip(*peers)) if max(s[0] for s in slots) >= min(s[1] for s in slots)]
        if late_count or overlaps:
            args.clock_quality = f"unverified (late core-iterations={late_count}, overlapping iterations={overlaps})"
            if rank == 0:
                print(f"WARNING: clock alignment {args.clock_quality}", flush=True)
    else:
        check_clock_windows(peers)
    return samples


def reference_output(torch, reference, tokens, rank, hidden, experts, w):
    # Round the other half's subtotal to the wire dtype before final accumulation.
    bs = len(tokens)
    x = reference.payload([rank] * bs, range(bs), hidden, torch.bfloat16).to(torch.float8_e4m3fn).float()
    out = torch.zeros_like(x)
    for t, choices in enumerate(tokens):
        local, remote = torch.zeros_like(x[t]), torch.zeros_like(x[t])
        for k, expert in enumerate(choices):
            if expert >= 0:
                value = (x[t] * ((expert % 4 + 1) / 4) + (expert % 3 - 1) / 8).bfloat16().float()
                subtotal = local if expert // (experts // 2) == rank // 8 else remote
                subtotal += value * w[t, k]
        out[t] = local + remote.bfloat16().float()
    return out.bfloat16()


def write_case(args, reference, rank, world, bs, rows, storage_rows, route_hash, samples, sizes=None):
    rank_dir = args.output / f"rank-{rank}"
    capacity = args.capacity if args.capacity is not None else max(256, bs)
    correctness = dict(
        correctness="PASS", rank=rank, world=world, bs=bs, route=args.route, route_sha256=route_hash,
        handle_format=args.handle_format, capacity=capacity,
        received_rows=rows, expert_storage_rows=storage_rows, dtype=args.dtype, exact_rows=args.exact_rows,
    )
    if sizes is not None:
        correctness.update(rank_lengths=sizes, local_output_rows=sizes[rank])
    (rank_dir / f"bs-{bs}-correctness.json").write_text(json.dumps(correctness) + "\n")
    if args.check_only:
        return
    gathered = reference.host_gather(args, samples, f"combine.bs{bs}.samples")
    if rank == 0:
        report = rank_mean_report(gathered, args.perf_tail)
        row = dict(bs=bs, capacity=capacity, timer=args.timer, route=args.route, handle_format=args.handle_format, world=world, route_sha256=route_hash, clock_quality=args.clock_quality,
                   **{key: value for key, value in report.items() if key != "iterations_us"})
        if sizes is not None:
            row["rank_lengths"] = sizes
        (args.output / f"bs-{bs}-rank-mean.json").write_text(
            json.dumps(dict(row, iterations_us=report["iterations_us"], samples_by_rank=gathered), indent=2))
        summary = args.output / "summary.csv"
        new = not summary.exists()
        with summary.open("a", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(f"BS={bs} mean={row['mean_us']:.3f} us p50={row['p50_us']:.3f} us "
              f"iterations={row['first_iteration']}–{args.iters}", flush=True)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.warmup < 0 or min(args.iters, args.perf_tail, args.clock_lead_us, args.clock_interval_us) < 1:
        raise ValueError("Invalid warmup/iteration count")
    if os.environ.get("DEEPEP_LL_BACKEND", "rdma") != "rdma":
        raise ValueError("This benchmark tests the RDMA V2 Combine path")
    os.environ["DEEPEP_LL_BACKEND"] = "rdma"
    world, rank, local = (int(os.environ[key]) for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
    if int(os.environ["LOCAL_WORLD_SIZE"]) != 16 or world not in (16, 32, 64, 128, 256):
        raise ValueError("Use the Dispatch topology: 16 participating ranks per host")
    lengths = args.rank_lengths or []
    equal_tokens = args.tokens
    if lengths:
        if world != 16 or any(n < 0 or n > 512 for sizes in lengths for n in sizes):
            raise ValueError("--rank-lengths requires EP16 and lengths in [0,512]")
        if len({tuple(sizes) for sizes in lengths}) != len(lengths):
            raise ValueError("Duplicate rank-length distribution")
        args.tokens = sorted(set(equal_tokens or []) | {max(1, max(sizes)) for sizes in lengths})
    set_workload_defaults(args, world)
    limit = 512 if world == 16 else 256
    session_capacity = args.capacity if args.capacity is not None else max(256, max(args.tokens))
    if min(args.tokens) < 1 or not max(args.tokens) <= session_capacity <= limit:
        raise ValueError(f"Require 1 <= tokens <= capacity <= {limit}")
    if world == 16 and (args.dtype != "bf16" or not 1 <= args.topk <= 8):
        raise ValueError("EP16 uses FP8 Dispatch and BF16 Combine with K in [1,8]")
    cases = []
    for h, e, out, bs in benchmark_cases(args, world):
        if not lengths or bs in (equal_tokens or []):
            cases.append((h, e, out, bs, None))
        for sizes in lengths:
            if bs == max(1, max(sizes)):
                label = "lengths-" + "-".join(map(str, sizes))
                cases.append((h, e, out / label, bs, sizes))
    if not os.environ.get("DEEPEP_SHMEM_ENDPOINT"):
        raise ValueError("Set DEEPEP_SHMEM_ENDPOINT to this job's bootstrap endpoint")

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    torch.npu.set_device(local)
    torch.set_num_threads(1)
    dist.init_process_group("hccl", timeout=timedelta(minutes=30))
    sync = torch.zeros(1, dtype=torch.int32, device="npu")
    dist.all_reduce(sync)
    torch.npu.synchronize()  # Materialize HCCL before the shared SHMEM Session.
    elastic_dir = Path(__file__).resolve().parents[1] / "elastic"
    spec = importlib.util.spec_from_file_location("ll_combine_reference", elastic_dir / "test_ep_low_latency.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    deep_ep = runpy.run_path(str(elastic_dir / "test_dispatch.py"))["_import_installed_deep_ep"]()
    from deep_ep._native import require_native
    native = require_native("Combine benchmark")
    args.handle_format = "put1-dispatch"
    options = dict(vars(args), output=str(args.output), cases=[(h, e, bs, sizes) for h, e, _, bs, sizes in cases])
    peer_options = [None] * world
    dist.all_gather_object(peer_options, options)
    if any(value != options for value in peer_options):
        raise ValueError("All ranks must use the same Combine benchmark options")
    args.group_backend = "hccl"
    clock_options = reference.make_parser()
    for key in ("clock_align_samples", "clock_align_warmup_samples", "clock_align_timeout_secs",
                "clock_align_calibration_windows", "clock_align_calibration_gap_secs"):
        setattr(args, key, clock_options.get_default(key))
    for output in dict.fromkeys(out for _, _, out, _, _ in cases):
        (output / f"rank-{rank}").mkdir(parents=True, exist_ok=False)
    buffer = deep_ep.ElasticBuffer(
        group=dist.group.WORLD,
        num_bytes=8 << 30,
        num_max_tokens_per_rank=session_capacity,
        hidden=0,
        num_topk=0,
        explicitly_destroy=True,
        machine_type="mesh_clos",
    )
    if rank == 0:
        print(
            f"V2 UBX Combine EP={world} BS={args.tokens} warmup={args.warmup} iters={args.iters} "
            f"timer={args.timer} gate=device-clock graph=ACLGraph "
            f"stats=per-iteration-rank-mean tail={args.perf_tail}",
            flush=True,
        )
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    with torch.no_grad():
        for args.case_id, (args.hidden, args.experts, args.output, bs, sizes) in enumerate(cases):
            rank_dir = args.output / f"rank-{rank}"
            if args.shape and rank == 0 and bs == args.tokens[0]:
                print(f"H={args.hidden} E={args.experts}", flush=True)
            args.num_tokens = bs
            capacity = args.capacity if args.capacity is not None else max(256, bs)
            if args.route == "rank-hot":
                routes = [[list(range(args.topk)) for _ in range(bs)] for _ in range(world)]
            else:
                routes = reference.make_routes(world, bs, args.topk, args.experts, args.seed)
            if sizes is not None:
                for owner_rows, length in zip(routes, sizes):
                    for token in range(length, bs):
                        owner_rows[token] = [-1] * args.topk
            route_hash = route_digest(routes)
            entries = reference.expert_entries(routes, args.experts, world, rank)
            x = reference.payload([rank] * bs, range(bs), args.hidden, torch.bfloat16).npu()
            indices = torch.tensor(routes[rank], dtype=torch.int64, device="npu")
            weights = (torch.arange(1, args.topk + 1, dtype=torch.float32, device="npu") / 32).repeat(bs, 1)
            if world == 16:
                x = (x.to(torch.float8_e4m3fn),
                     reference.fp8_scales([rank] * bs, range(bs), args.hidden, "int32").npu())
            recv, _, _, handle, dispatched = buffer.dispatch(
                x,
                topk_idx=indices,
                topk_weights=weights,
                num_experts=args.experts,
                num_max_tokens_per_rank=capacity,
                do_expand=True,
                do_cpu_sync=args.exact_rows,
            )
            dispatched.current_stream_wait()
            prefix = handle.send_counts.tolist()
            rows = prefix[-1]

            pair8 = world == 16
            put_tag = native.low_latency_pair8_tag if pair8 else native.low_latency_put_route_tag
            args.handle_format = "pair8-dispatch" if pair8 else "put1-dispatch"

            def check_dispatch():
                if getattr(handle, "_put_route_tag", None) != put_tag:
                    raise ValueError("Expected a matching native handle from the installed Dispatch")
                if not handle.is_low_latency or prefix != reference.expected_send_counts(entries, world):
                    raise AssertionError("Dispatch receive prefix differs from the input routes")
                payload = recv[0] if isinstance(recv, tuple) else recv
                if args.exact_rows and payload.shape[0] != rows:
                    raise AssertionError(f"Expected {rows} expert rows, got {payload.shape[0]}")
                if args.check_only and world > 16:
                    check_put_destinations(entries, handle.token_type[:rows].tolist(),
                                           handle.destination_index[:rows].tolist(), rank, world,
                                           bs, capacity, args.topk)

            reference.agree_check(check_dispatch, args, rank)
            expert = reference.prepare_experts(recv, [len(rows) for rows in entries], rank, args.experts, world, dtype)
            if world == 16:
                expected = reference_output(torch, reference, routes[rank], rank, args.hidden, args.experts, weights.cpu())
            else:
                expected = reference.expected_combine(routes, rank, args.hidden, dtype)
            torch.npu.synchronize()

            if sizes is not None:
                # Emulate a length-aware Dispatch handle after routing the masked, padded input.
                handle.num_tokens = sizes[rank]
                handle._pair8_lengths = (sizes[rank ^ 8], handle.pair8_plan.shape[1], min(sizes), max(sizes))
                expected = expected[:handle.num_tokens]
            samples = benchmark_graph(buffer, expert, handle, expected, args, reference, rank,
                                      rank_dir / f"bs-{bs}-profile")
            write_case(args, reference, rank, world, bs, rows, expert.shape[0], route_hash, samples, sizes)
    buffer.destroy()
    # Release the benchmark's closure cell and cyclic references while the
    # backend modules and process group are still alive.
    buffer = None
    gc.collect()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
