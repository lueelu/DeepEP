"""torchrun worker for bench_rank_recheck. One process group and Buffer per compatible batch."""

from dataclasses import replace
from datetime import timedelta
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import bench_v2_bandwidth as bench
from bench_v1_bandwidth import V1Operations
from bandwidth_multinode import library_identity
from stage_metrics import (
    PROFILE_GUARD_ITERS,
    L2CacheFlush,
    ProfileSamples,
    byte_ledger,
    prepare_v2_sample,
    route_counts,
    write_json,
)

WARMUP, SAMPLES = 10, 30
WIDTH = SAMPLES + 2 * PROFILE_GUARD_ITERS


def sequence(ops):
    # Mirror _profile_operator: unprofiled warmup, profiling warmup, active step.
    block = [op for op in ops for _ in range(WIDTH)]
    return (
        [op for op in ops for _ in range(WARMUP)]
        + block
        + [ops[0]] * PROFILE_GUARD_ITERS
        + block
        + [ops[-1]] * PROFILE_GUARD_ITERS
    )


def profile(job, path, buffer, calls, flush, device, local_aiv):
    import torch
    import torch.distributed as dist
    import profiling

    ops = job["ops"]
    v2 = job["api"] == "v2"
    steps = iter(sequence(ops))
    args = SimpleNamespace(
        profile_dir=str(path / "profiler"), profile_warmup=WARMUP * len(ops), profile_iters=WIDTH * len(ops)
    )
    op = None

    def before():
        nonlocal op
        op = next(steps)
        if v2:
            prepare_v2_sample(buffer, flush)
        elif op.startswith("combine"):
            torch.npu.synchronize()
            buffer.barrier()

    def invoke():
        if not v2:
            flush()
        return calls[op]()

    dist.barrier()
    try:
        profiling._profile_operator(
            dist.get_rank(),
            args,
            job["case"],
            invoke,
            before_iteration=before,
            sample_callback=ProfileSamples(torch),
            guard_iters=PROFILE_GUARD_ITERS,
            synchronize_each_iteration=True,
        )
    except profiling._ProfileComplete:
        pass
    if next(steps, None) is not None:
        raise RuntimeError("profiler schedule did not finish")
    stages = {"dispatch-unweighted": "dispatch", "cached-dispatch-weighted": "cached-dispatch"}
    captures = bench.parse_profile_collective(
        dist,
        path / "profile_error.json",
        args.profile_dir,
        [stages.get(o, o) for o in ops],
        bool(job["expand"]),
        SAMPLES,
        device,
        job["aiv"],
        api=job["api"],
        flush_l2_cache=True,
        sample_markers=True,
        all_rank_sync_each_iteration=v2,
        notify_aiv=32 if v2 else 0,
        permute_aiv=local_aiv,
        reduce_aiv=48 if v2 else 0,
    )
    return dict(zip(ops, captures, strict=True))


class Candidate:
    """Override a single Buffer's per-call plans only after the default QPs exist."""

    def __init__(self, base, job):
        self.base = base
        self.job = job

    def __getattr__(self, name):
        return getattr(self.base, name)

    def for_launch(self, cores, size, operation, **kw):
        original = self.base.for_launch(cores, size, operation, **kw)
        plan = self.job["plan"]
        if not plan or (operation == "dispatch") != ("dispatch" in self.job["ops"][0]):
            return original
        p, w, q, v, *mode = plan
        candidate = replace(
            original,
            peers_per_worker=p,
            workers_per_peer=w,
            qps_per_worker=q,
            wqes_per_visit=v,
            weight_mode=mode[0] if mode else original.weight_mode,
        )
        candidate.validate_num_aiv(cores)
        return candidate


class Trace:
    """Collect actual plan arguments during correctness calls, never inside profiling."""

    def __init__(self, native):
        self.native = native
        self.plan = None

    def __getattr__(self, name):
        fn = getattr(self.native, name)
        if "intranode_dispatch" not in name and "intranode_combine" not in name:
            return fn

        def invoke(*args, **kwargs):
            (self.plan,) = [x for x in args if isinstance(x, list) and len(x) == 9 and all(type(n) is int for n in x)]
            return fn(*args, **kwargs)

        return invoke

    def record(self, module, job, op):
        combine = op.startswith("combine")
        launch = list(module.last_combine_launch() if combine else module.last_dispatch_launch())
        plan = self.plan
        if not plan or plan[:2] != [1, 0] or launch[:6] != [0, *plan[3:7], job["aiv"]]:
            raise ValueError(f"{op}: native plan {plan} vs launch {launch}")
        if (
            op in job["ops"]
            and job["plan"]
            and (list(job["plan"][:4]) != plan[3:7] or (len(job["plan"]) == 5 and plan[8] != job["plan"][4]))
        ):
            raise ValueError(f"{op}: override did not reach native launch")
        options = (
            ("combine_payload_max_rows", "combine_wqe_fast")
            if combine
            else (
                "dispatch_overlap_options",
                "dispatch_metadata_options",
                "dispatch_channel_metadata",
                "dispatch_channel_metadata_tile_tokens",
            )
        )
        info = {k: getattr(module, "last_" + k)() for k in options}
        if job["build"] == "X" and (info["dispatch_overlap_options"] & 1) != int(job["tag"] == "Xoff"):
            raise ValueError("10-AIV copy control did not take effect")
        self.plan = None
        return dict(plan=plan, launch=launch, **info)


def prepare_calls(job, buffer, golden, args, ref, rank):
    import torch
    import profiling
    from deep_ep.backends.direct import Config
    from deep_ep.backends.direct._native import load_native_module

    mod = load_native_module()
    native = buffer._native
    trace = Trace(native)
    v2 = job["api"] == "v2"
    expanded = bool(job["expand"])
    ops = job["ops"]
    weights = golden._make_weights(rank, args).to("npu")
    new_weights = weights * 2
    x = golden._make_x(rank, args).to("npu")
    idx = golden._make_topk_idx(rank, args).to("npu")
    cached_x = golden._make_x(rank, args, delta=1).to("npu") if any(o.startswith("cached") for o in ops) else None
    if not v2:
        legacy = V1Operations(buffer, Config(args.num_aiv), idx, weights, 256, False)

    def dispatch(cached=False, weighted=True):
        data = cached_x if cached else x
        if not v2:
            return legacy.dispatch(data, (handle, None) if cached else None)
        return buffer.dispatch(
            data,
            topk_idx=None if cached else idx,
            topk_weights=(new_weights if cached else weights) if weighted else None,
            handle=handle if cached else None,
            num_experts=256,
            num_sms=args.num_aiv,
            notify_num_sms=32,
            do_expand=expanded,
            expert_alignment=1,
            async_with_compute_stream=True,
        )

    def combine(weighted):
        values = recv_weights if weighted else None
        if not v2:
            return legacy.combine(owned, (handle, None), values)
        return buffer.combine(
            owned, handle, topk_weights=values, num_sms=args.num_aiv, reduce_num_sms=48, async_with_compute_stream=True
        )

    calls = {
        "dispatch": dispatch,
        "dispatch-unweighted": lambda: dispatch(weighted=False),
        "cached-dispatch": lambda: dispatch(True, False),
        "cached-dispatch-weighted": lambda: dispatch(True, True),
        "combine_unweighted": lambda: combine(False),
        "combine_weighted": lambda: combine(True),
    }
    records = {}

    def checked(op):
        result = calls[op]()
        profiling._consume_profile_result(result)
        records[op] = trace.record(mod, job, op)
        return result if v2 else result[1 if op.startswith("combine") else 0]

    eq = golden._assert_equal
    buffer._native = trace
    try:
        fresh = checked("dispatch")
        recv, indices, recv_weights = fresh[:3]
        handle = fresh[3 if v2 else 4]
        layout = handle._dispatch_layout if v2 else handle
        base = ref("fresh")
        for pos, key in ((2, "recv_channel_prefix"), (3, "recv_src_idx"), (5, "send_head")):
            eq(key, layout[pos], base[key])
        if v2:
            if (handle.num_channels, handle.num_sms, handle.num_recv_tokens) != (32, args.num_aiv, len(base["recv_x"])):
                raise ValueError("unexpected V2 handle")
        else:
            eq("prefix", layout[0], base["rank_prefix"])
            eq("local prefix", layout[1], base["local_channel_prefix"])
            eq("experts", torch.tensor(fresh[3], dtype=torch.int32), base["expert_counts"])
            for tensor in (recv, indices, recv_weights, layout[3]):
                golden._assert_recv_storage("fresh", tensor, buffer)
        if expanded:
            for tensor, key in zip(
                handle._permute_layout[:3], ("expert_offsets", "actual_expert_counts", "recv_to_expanded_idx")
            ):
                eq(key, tensor, base[key])
            if indices is not None or handle._permute_layout[3] != base["expert_counts"].tolist():
                raise ValueError("incorrect expanded metadata")
        else:
            eq("indices", indices, base["recv_topk_idx"])
        eq("payload", recv, base["expected"])
        eq("weights", recv_weights, base["weights"])
        if any(o.startswith("combine") for o in ops):
            owned = recv.clone()
        for op in ops:
            if op == "dispatch":
                continue
            result = checked(op)
            if op.startswith("combine"):
                payload, values = ref("combine")
                eq(op, result[0], payload)
                if op == "combine_weighted":
                    eq(op, result[1], values)
                elif result[1] is not None:
                    raise ValueError("unexpected combine weights")
            else:
                cached = op.startswith("cached")
                expected = ref("cached" if cached else "fresh")
                eq(op, result[0], expected["expected"])
                if op == "cached-dispatch-weighted":
                    eq(op, result[2], expected["weights"] * 2)
                elif result[2] is not None:
                    raise ValueError("unexpected dispatch weights")
                if op == "cached-dispatch" and result[1] is not None:
                    raise ValueError("unexpected cached indices")
                if not cached and not expanded:
                    eq(op, result[1], expected["recv_topk_idx"])
        torch.npu.synchronize()
    finally:
        buffer._native = native
    return calls, records


def diagnostic(job, calls, path):
    """Separate, untimed device traces, including the shared sender. V1 combine has no split epilogue."""
    from deep_ep.backends.direct._native import load_native_module
    import profiling
    import torch

    module = load_native_module()
    for op in job["ops"]:
        kind = "combine" if op.startswith("combine") else "dispatch"
        if kind == "combine" and job["api"] == "v1":
            continue
        name = f"DEEPEP_CLOS_{kind.upper()}_DEVICE_TIMING"
        os.environ[name] = "1"
        try:
            profiling._consume_profile_result(calls[op]())
            torch.npu.synchronize()
            trace = getattr(module, f"take_{kind}_device_timing")()
            write_json(
                path / f"{op}-diagnostic.json",
                dict(
                    fields=getattr(module, kind + "_device_timing_fields"),
                    cycles_per_us=module.dispatch_device_timing_cycles_per_us,
                    cores=trace.cpu().tolist(),
                ),
            )
        finally:
            del os.environ[name]


def allocate(first, group):
    from deep_ep.backends.global_clos import Buffer, ElasticBuffer
    from deep_ep.backends.direct import Config

    base = dict(combine_notify=True, explicitly_destroy=True, transport="udma", use_1g_huge_pages=False)
    if first["api"] == "v1":
        size = Config(32).get_nvl_buffer_size_hint(
            1536 * 2, 8, 4096, num_topk=8, use_fp8_dispatch=False, machine_type="global_clos"
        )
        return Buffer(group, num_nvl_bytes=size, **base), size, 0
    from deep_ep.backends.direct.config import _MAX_NUM_AIV

    hint = ElasticBuffer.get_buffer_size_hint
    options = {"transport": "udma"} if "transport" in inspect.signature(hint).parameters else {}
    size = hint(group, 4096, 2816 if first["ep"] == 8 else 1536, 8, use_fp8_dispatch=False, **options)
    if first["ep"] == 8 and first["tag"] in ("K", "M", "B180"):
        if size > 180 * 1024**2:
            raise ValueError("180 MiB cannot hold the requested batch")
        size = 180 * 1024**2
    b = ElasticBuffer(group, num_bytes=size, num_max_tokens_per_rank=4096, fused_layout_notify=False, **base)
    return b, b.num_bytes, min(b.num_device_aiv, _MAX_NUM_AIV)


def main():
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist

    sys.path.insert(0, str(bench.REPO / "tests/clos"))
    import common as golden

    manifest = Path(sys.argv[1])
    jobs = json.loads(manifest.read_text())
    first = jobs[0]
    rank = int(os.environ["RANK"])
    world = first["ep"]
    device = (rank + 1) % world if first["tag"] == "Rot" else rank
    torch.set_num_threads(1)
    torch.npu.set_device(device)
    dist.init_process_group("gloo", timeout=timedelta(seconds=600))
    if dist.get_world_size() != world or torch.npu.current_device() != device:
        raise ValueError("EP or device mapping mismatch")
    root = manifest.parent
    directory = root / f"rank{rank}"
    buffer, size, local_aiv = allocate(first, dist.group.WORLD)
    print("BUFFER_CREATED", rank, device, size, flush=True)
    identity = bench.loaded_identity()
    site = (root.parent.parent / "builds" / first["build"] / "site").resolve()
    if not Path(identity["python_module"]["path"]).is_relative_to(site):
        raise ValueError("imported package outside selected wheel")
    installed = json.loads((site.parent / "build.json").read_text())["installed"]
    for name in ("libdeepep_clos_kernels.so", "libshmem.so", "_clos_C."):
        (lib,) = [x for x in identity["libraries"] if Path(x["path"]).name.startswith(name)]
        if installed[str(Path(lib["path"]).relative_to(site))] != lib["sha256"]:
            raise ValueError(f"library differs from selected wheel: {name}")
    identities = [None] * world
    dist.all_gather_object(identities, library_identity(identity))
    if any(item != identities[0] for item in identities):
        raise ValueError("loaded libraries differ")
    write_json(directory / "identity.json", identity)
    args = SimpleNamespace(
        ep_size=world,
        experts_per_rank=256 // world,
        num_tokens=4096,
        num_topk=8,
        seed=20260823,
        expert_alignment=1,
        dtype="bf16",
    )
    routes = [golden._make_topk_idx(i, args) for i in range(world)]
    counts = route_counts([r.tolist() for r in routes], args.experts_per_rank)
    route_hash = hashlib.sha256(json.dumps(routes[rank].tolist(), indent=2).encode()).hexdigest()
    policy = buffer.udma_auto_policy
    cache = {}

    def reference(which):
        if which not in cache:
            if which == "combine":
                cache[which] = golden._combine_reference(rank, args)
            else:
                ref = golden._dispatch_reference(rank, args, delta=int(which == "cached"))
                ref.update(expected=ref["recv_x"], weights=ref["recv_topk_weights"])
                if job["expand"]:
                    exp = golden._permute_reference(
                        ref["recv_x"], ref["recv_topk_idx"], ref["recv_topk_weights"], ref["expert_counts"]
                    )
                    ref.update(exp, expected=exp["expanded_x"], weights=exp["expanded_topk_weights"])
                cache[which] = ref
        return cache[which]

    flush = L2CacheFlush(torch, buffer, True)
    last = None
    for i, job in enumerate(jobs):
        key = job["tag"] + "__" + job["case"]
        if rank == 0:
            print(f"CAPTURE {i + 1}/{len(jobs)}", key, job["ops"], flush=True)
        args.hidden, args.num_aiv = job["hidden"], job["aiv"]
        args.num_channels = 32 if job["api"] == "v2" else args.num_aiv
        shape = args.hidden, args.num_channels, job["expand"]
        if shape != last:
            cache.clear()
            last = shape
        dist.barrier()
        if job["build"] == "X":
            os.environ["DEEPEP_CLOS_DIAG_TEN_HELPERS"] = str(int(job["tag"] == "Xon"))
        buffer._udma_auto_policy = Candidate(policy, job) if job["plan"] else policy
        calls, records = prepare_calls(job, buffer, golden, args, reference, rank)
        captures = profile(job, directory / key, buffer, calls, flush, device, local_aiv)
        operators = {}
        for op, data in captures.items():
            ledger = byte_ledger(
                counts,
                rank,
                tokens=4096,
                hidden=args.hidden,
                topk=8,
                dtype="bf16",
                idx_bytes=routes[rank].element_size(),
                op=op if op.startswith("combine") else "dispatch",
            )
            operators[op] = dict(logical=ledger["official_logical_bytes"], native=records[op], profile=data)
        result = dict(rank=rank, device=device, route=route_hash, workspace=size, operators=operators)
        write_json(directory / key / "result.json", result)
        if job["tag"] == "B":
            diagnostic(job, calls, directory / key)
        del calls
        torch.npu.synchronize()
        dist.barrier()
        if rank == 0:
            marker = root.parent / (key + ".json")
            write_json(root / marker.name, dict(job=job, attempt=root.name))
            if i + 1 < len(jobs):
                (root / marker.name).replace(marker)
            with (root.parent.parent / "progress.log").open("a") as f:
                print(job["batch"], key, "measured", len(job["ops"]), file=f)
    buffer._udma_auto_policy = policy
    dist.barrier()
    buffer.destroy()
    torch.npu.synchronize()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
