#!/usr/bin/env python3
"""EP64 cross-precision regression for the installed LL wheel, launched by torchrun.

Use public forward calls for isolated and mixed outputs. The mixed owner
holds one SHMEM session, two independent LL windows and a standalone S0
A8W8 MTE view. Only the owner may destroy the resident session.
"""

import argparse
from collections import Counter
import gc
from importlib.resources import files
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch_npu  # noqa: F401

from deep_ep._runtime import _host_boot_id
from deep_ep_experimental.megamoe import api, benchmark, reference

H, INTERMEDIATE, K, WORLD, CAP = 5120, 2304, 6, 64, 1024
A8, A4, W8 = "a8w4", "a4w4", "a8w8"
MMA = {A8: "fp8xfp4", A4: "fp4xfp4", W8: "fp8xfp8"}
BS = (32, 64, 128, 256, 512, 1024)


def check(ok, detail):
    if not ok:
        raise AssertionError(detail)


def log(fp, stage, **fields):
    print(json.dumps(dict(stage=stage, **fields), allow_nan=False), file=fp, flush=True)


def pair(arrays, fp8):
    w, scale = (torch.from_numpy(arr).npu() for arr in arrays)
    return (w.view(torch.float8_e4m3fn) if fp8 else w), scale.view(torch.float8_e8m0fnu)


def weights(mode, local, rank, seed):
    if mode == W8:
        # Independent routed FP8 weights. Generate finite E4M3 magnitudes up
        # to 6 and independent sign bits, with bounded CPU scratch per rank.
        rng = np.random.default_rng(seed + 42000 + rank)

        def projection(n, k):
            x = rng.integers(0, 0x4D, (local, n, k), dtype=np.uint8)
            x |= rng.integers(0, 2, x.shape, dtype=np.uint8) << 7
            sf = rng.integers(117, 121, (local, n, k // 64, 2), dtype=np.uint8)
            return pair((x, sf), True)

        return api.transform_weights_for_mega_moe(projection(2 * INTERMEDIATE, H), projection(H, INTERMEDIATE)), {}
    layout = "a4w4_nd" if mode == A4 else "auto"
    routed = reference.make_weights(local, H, INTERMEDIATE, seed + rank, weight_bits=4)
    shared = reference.make_weights(1, H, INTERMEDIATE, seed + 100000, weight_bits=8)
    w = api.transform_weights_for_mega_moe(*(pair(p, False) for p in routed), layout=layout)
    s = api.transform_weights_for_mega_moe(*(pair(p, True) for p in shared), layout=layout, shared=True)
    return w, dict(shared_l1_weights=s[0], shared_l2_weights=s[1])


def make_case(group, hosts, model, bs, routing, seed):
    rank = group.rank()
    experts = model["num_experts"]
    local = experts // WORLD
    cfg = dict(model=model, seed=seed + (137 if routing == "random" else 0))
    x, ids, p = benchmark.inputs(cfg, rank, bs, routing, world=WORLD)
    x8, sf8 = pair(reference.quantize_deepgemm(x), True)
    x4, sf4 = pair(reference.quantize_deepgemm(x, fp4=True), False)
    values = dict(
        x=x8,
        x_sf=sf8,
        x_fp4=x4,
        x_fp4_sf=sf4,
        topk_idx=torch.from_numpy(ids).npu(),
        topk_weights=torch.from_numpy(p).npu(),
    )
    hist = np.bincount(ids.reshape(-1), minlength=experts)
    sources = np.asarray(group.all_gather(hist.tolist(), f"hist {bs} {routing}"), dtype=np.int64)
    check(sources.shape == (WORLD, experts) and np.all(sources.sum(axis=1) == bs * K), "route histogram")
    mine = sources[:, rank * local : (rank + 1) * local]
    remote = int(mine[np.asarray(hosts) != hosts[rank]].sum())
    check(remote > 0, "no cross-host routes")
    return SimpleNamespace(bs=bs, routing=routing, values=values, counts=mine.sum(axis=0).tolist(), remote=remote)


def stage(buf, mode, case):
    for name, value in case.values.items():
        if mode == A4 or name not in ("x_fp4", "x_fp4_sf"):
            getattr(buf, name)[: case.bs].copy_(value)


def slot(local, case, mode):
    return SimpleNamespace(
        y=torch.full((case.bs, H), float("nan"), dtype=torch.bfloat16, device="npu"),
        counts=torch.zeros(local, dtype=torch.int32, device="npu"),
        rows=None if mode == W8 else torch.empty(32, dtype=torch.int32, device="npu"),
    )


def public_call(buf, mode, projections, snapshot):
    routed, shared = projections
    fn = api.fp4_fp4_mega_moe if mode == A4 else api.fp8_fp4_mega_moe
    if mode != W8:
        buf._ll_a8.transport.rows.fill_(-1)
    fn(snapshot.y, *routed, buf, **shared, cumulative_local_expert_recv_stats=snapshot.counts, activation_clamp=10.0)
    backend = "mte_optimized" if mode == W8 else "hybrid_ll"
    check(
        buf.last_launched_backend == backend and buf.routed_mode == mode,
        f"{mode} unexpectedly launched {buf.routed_mode}/{buf.last_launched_backend}",
    )
    if mode == W8:
        check(
            not buf.peer_queues_reserved and not buf.num_shared_experts and buf._ll_a8 is None,
            "A8W8 must be a separate S0 MTE layer",
        )
        check(all(w.dtype == torch.float8_e4m3fn for w, _ in routed), "A8W8 routed dtype")
    else:
        check(
            buf._ll_a8.native_a4 == (mode == A4) and buf.flash_schedule.get("hybrid_ll") == 1,
            f"incorrect LL specialization for {mode}",
        )
        snapshot.rows.copy_(buf._ll_a8.transport.rows)


def bits_to_float(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def verify(fp, phase, step, mode, case, snapshot, expected=None):
    label = f"{phase} step={step} {mode} BS{case.bs} {case.routing}"
    counts = snapshot.counts.cpu().tolist()
    check(counts == case.counts, f"{label} counts {counts} expected {case.counts}")
    sent = None
    if mode != W8:
        rows = snapshot.rows.cpu().tolist()
        sent = sum(rows)
        check(min(rows) >= 0 and sent == case.remote, f"{label} CTP rows {sent} expected {case.remote}, owners={rows}")
    raw = snapshot.y.view(torch.int16).cpu().numpy().view(np.uint16)
    check(not np.any((raw & 0x7F80) == 0x7F80), f"{label} nonfinite output")
    check(np.all(np.any((raw & 0x7FFF) != 0, axis=1)), f"{label} empty row")
    if expected is not None and not np.array_equal(raw, expected):
        errors = reference.error_metrics(bits_to_float(raw), bits_to_float(expected))
        mismatch = int(np.count_nonzero(raw != expected))
        raise AssertionError(f"{label} {mismatch} BF16 differences from isolated {mode}: {errors}")
    log(
        fp,
        phase,
        public_forward="fp4_fp4_mega_moe" if mode == A4 else "fp8_fp4_mega_moe",
        step=step,
        mode=mode,
        bs=case.bs,
        routing=case.routing,
        counts=counts,
        ctp_rows=sent,
        backend="mte_optimized" if mode == W8 else "hybrid_ll",
        shared=int(mode != W8),
        checked_values=int(raw.size),
        bitwise_equal=True if expected is not None else None,
    )
    return raw


def create_buffer(group, model, mode):
    ll = mode != W8
    return api.SymmBuffer(
        group,
        **model,
        mma_type=MMA[mode],
        ranks_per_node=8,
        num_shared_experts=int(ll),
        num_max_tokens_per_rank=CAP,
        combine_transport="hybrid" if ll else "mte",
        hybrid_ll=ll,
        route_weight_before_quant=ll,
    )


def release(group, buf, label):
    torch.npu.synchronize()
    group.barrier(f"drained {label}")
    buf.destroy()
    check(buf._runtime.closed and buf._ll_a8 is None and buf.x is None, f"{label} stale view")
    check(not api.require_native("MegaMoE").runtime_busy(), f"{label} stale runtime")
    gc.collect()
    group.barrier(f"released {label}")


def isolated(group, model, cases, mode, projections, fp):
    buf = create_buffer(group, model, mode)
    local = model["num_experts"] // WORLD
    baseline = []
    for index, case in enumerate(cases):
        stage(buf, mode, case)
        buf.validate_inputs(case.bs)
        buf.prepare(case.bs)
        snapshot = slot(local, case, mode)
        public_call(buf, mode, projections, snapshot)
        baseline.append(verify(fp, "isolated", index, mode, case, snapshot))
    release(group, buf, f"isolated {mode}")
    return baseline


def rounds(n, cycles):
    # Each run covers all six directed transitions including W8 -> A8 at
    # the chunk boundary. Reverse input order to vary both LL parity banks.
    for cycle in range(cycles):
        for j in range(0, n, 2):
            a, b = j, (j + 1) % n
            if cycle % 2:
                a, b = b, a
            seq = [(A8, a), (A4, b), (W8, a), (A4, a), (A8, b), (W8, b)]
            if cycle == cycles - 1 and j + 2 >= n:
                seq.append((A8, a))
            yield seq


def identity(buf):
    # No references to windows or cached tensors may outlive owner.destroy().
    plans = tuple((key, id(plan)) for key, plan in buf._plans_by_key.items())
    state = (id(buf), id(buf._runtime), id(buf._runtime.stream), plans)
    ll = buf._ll_a8
    if ll is None:
        return state
    check(ll.packed is not None and len(ll.packed) == 8, "missing LL weight cache")
    return state + (
        id(ll),
        id(ll.transport),
        ll.transport.buffer.data_ptr(),
        id(ll.packed),
        tuple(t.data_ptr() for t in ll.packed),
    )


def alternating(group, model, cases, cycles, baselines, layers, fp):
    local = model["num_experts"] // WORLD
    owner = api.SymmBuffer.mixed_ll(group, **model, num_max_tokens_per_rank=CAP, ranks_per_node=8, num_shared_experts=1)
    views = {mode: getattr(owner, mode) for mode in MMA}
    check(len({id(v) for v in views.values()}) == 3, "expected three resident views")
    runtime = views[W8]._runtime
    check(
        all(isinstance(v, api.SymmBuffer) and v._runtime is runtime for v in views.values()),
        "expected a single SHMEM runtime",
    )
    for bs in dict.fromkeys(c.bs for c in cases):
        owner.prepare(bs)
    for mode, buf in views.items():
        stage(buf, mode, cases[0])
        snapshot = slot(local, cases[0], mode)
        public_call(buf, mode, layers[mode], snapshot)
        verify(fp, "warmup", 0, mode, cases[0], snapshot, baselines[mode][0])
    windows = [views[m]._ll_a8.transport.buffer.data_ptr() for m in (A8, A4)]
    sizes = [views[m]._ll_a8.transport.buffer.numel() for m in (A8, A4)]
    check(windows[0] != windows[1] and sizes[0] == sizes[1], "expected independent LL windows")
    check(views[A8]._ll_a8.packed is not views[A4]._ll_a8.packed, "shared LL weight cache")
    identities = {mode: identity(v) for mode, v in views.items()}
    log(
        fp,
        "resident",
        mte_bytes=runtime.native.capacity,
        ll_bytes=sizes[0],
        mte_plans=len(views[W8]._plans_by_key),
        shmem_sessions=1,
        ll_windows=2,
        w4_api="SymmBuffer.mixed_ll",
        public_api=True,
        distinct_windows=True,
    )
    previous = None
    transitions = Counter()
    seen = Counter()
    step = 0
    for seq in rounds(len(cases), cycles):
        pending = [slot(local, cases[index], mode) for mode, index in seq]
        # Do not synchronize, inspect tensor values, prepare plans, change
        # groups or re-register memory between the submissions in this chunk.
        for (mode, index), snap in zip(seq, pending):
            buf = getattr(owner, mode)
            stage(buf, mode, cases[index])
            public_call(buf, mode, layers[mode], snap)
            check(identity(buf) == identities[mode], f"{mode} rebuilt a view, plan, transport or weight cache")
        torch.npu.synchronize()
        for (mode, index), snap in zip(seq, pending):
            verify(fp, "mixed", step, mode, cases[index], snap, baselines[mode][index])
            if previous is not None:
                transitions[f"{previous}->{mode}"] += 1
            previous = mode
            seen[mode] += 1
            step += 1
    check(set(transitions) == {f"{a}->{b}" for a in MMA for b in MMA if a != b}, "missing transition")
    check(all(identity(getattr(owner, m)) == identities[m] for m in MMA), "resident state changed")
    group.barrier("all alternating calls verified and drained")
    owner.destroy()
    check(runtime.closed and not api.require_native("MegaMoE").runtime_busy(), "SHMEM runtime still active")
    check(all(v._ll_a8 is None and v.x is None for v in views.values()), "stale mixed view after destroy")
    gc.collect()
    group.barrier("released public mixed owner")
    log(fp, "released", owner_destroyed=True, plans_reused=True, caches_reused=True, windows_reused=True)
    return dict(
        mixed_forwards=step,
        calls=dict(seen),
        transitions=dict(transitions),
        public_api=True,
        w4_api="SymmBuffer.mixed_ll",
        shmem_sessions=1,
        ll_windows=2,
        plans_reused=True,
        caches_reused=True,
        windows_reused=True,
        owner_destroyed=True,
    )


def run(args, group, fp, source):
    rank = group.rank()
    hosts = group.all_gather(_host_boot_id(), "host mapping")
    check(
        all(hosts) and len(set(hosts)) == 8 and all(len(set(hosts[i : i + 8])) == 1 for i in range(0, WORLD, 8)),
        "need 8 hosts x 8 ranks",
    )
    model = dict(num_experts=args.experts, num_topk=K, hidden=H, intermediate_hidden=INTERMEDIATE)
    routes = ("balanced", "random") if args.routing == "both" else (args.routing,)
    cases = [make_case(group, hosts, model, bs, route, args.seed) for bs in args.bs for route in routes]
    baselines, layers = {}, {}
    for mode in MMA:
        if rank == 0:
            print(f"[LL mixed] E{args.experts} isolated {mode}", flush=True)
        layers[mode] = weights(mode, args.experts // WORLD, rank, args.seed)
        baselines[mode] = isolated(group, model, cases, mode, layers[mode], fp)
    if rank == 0:
        print(f"[LL mixed] E{args.experts} alternating, {len(cases)} input variants", flush=True)
    report = alternating(group, model, cases, args.cycles, baselines, layers, fp)
    reports = group.all_gather(report, "verified all mixed steps")
    check(len(reports) == WORLD and all(row == report for row in reports), "rank coverage differs")
    return dict(
        passed=True,
        world=WORLD,
        source_sha256=source,
        experts=args.experts,
        bs=args.bs,
        routing=args.routing,
        cycles=args.cycles,
        seed=args.seed,
        isolated_cases=len(cases) * 3,
        comparison="BF16 bitwise vs isolated public forwards",
        **report,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, choices=(384, 448), default=384)
    parser.add_argument("--bs", type=int, nargs="+", choices=BS, default=[32, 1024])
    parser.add_argument("--routing", choices=("balanced", "random", "both"), default="balanced")
    parser.add_argument("--cycles", type=int, default=34)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--source-sha256", help="Expected installed DeepEP build source digest")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.cycles < 1 or len(set(args.bs)) != len(args.bs):
        parser.error("Need positive cycles and distinct batch sizes")
    check(int(os.environ["WORLD_SIZE"]) == WORLD and int(os.environ["LOCAL_WORLD_SIZE"]) == 8, "requires EP64")
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = api.StoreGroup.from_env()
    rank = group.rank()
    try:
        source = json.loads(files("deep_ep").joinpath("_build_info.json").read_text())["source_sha256"]
        check(source and (not args.source_sha256 or source == args.source_sha256), "DeepEP source digest")
        # Each host can use a local output path. The workload and wheel must agree.
        signature = dict(vars(args), source_sha256=source)
        signature.pop("output_dir")
        check(all(v == signature for v in group.all_gather(signature, "run signature")), "rank arguments differ")
        path = Path(args.output_dir)
        path.mkdir(parents=True, exist_ok=True)
        with (path / f"rank_{rank:02d}.jsonl").open("x", encoding="utf-8") as fp:
            log(fp, "start", rank=rank, args=signature, native=api._extension().__file__)
            torch.distributed.init_process_group("hccl")
            try:
                report = run(args, group, fp, source)
            except BaseException as exc:
                log(fp, "failure", error=repr(exc))
                raise
            torch.distributed.destroy_process_group()
            log(fp, "complete", **report)
            group.close()
            if rank == 0:
                with (path / "summary.json").open("x", encoding="utf-8") as summary:
                    print(json.dumps(report, indent=2), file=summary)
                print(json.dumps(report), flush=True)
    except BaseException as exc:
        group.abort(f"LL mixed rank={rank} {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
