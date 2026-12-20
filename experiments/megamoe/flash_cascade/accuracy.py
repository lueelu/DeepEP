# Adapted from mega_test 6bf1c8b, benchmark/flash_accuracy.py.
"""Compare DeepEP Flash, an explicit HCCL + NPU expert cascade, and a verified CPU archive.

Run under torchrun. Only balanced (equal split) full-token acceptance is measured here.
No timings from the reference path are valid for reporting kernel performance.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np


def route_order(ids, experts, world):
    """Build an independent stable permutation. One send row per (token, slot)."""
    if experts % world or np.any(ids < 0) or np.any(ids >= experts):
        raise ValueError("Invalid expert IDs or EP partition")
    flat = ids.reshape(-1)
    ranks = flat // (experts // world)
    counts = np.bincount(ranks, minlength=world)
    if not np.all(counts == counts[0]):
        raise ValueError("This validation driver requires balanced, equal peer splits")
    order = np.argsort(ranks, kind="stable")
    return order, np.argsort(order)


def measurement(actual, expected):
    """Apply the same rank and full-token gates to all three comparisons."""
    from deep_ep_experimental.megamoe import benchmark, golden, reference

    result = golden.compare(actual, expected)
    result.update(reference.error_metrics(actual, expected))
    limit = benchmark.DEEPGEMM_RELATIVE_RMSE_LIMIT
    if result["finite"]:
        token, error = benchmark._worst_token_error(actual, expected, range(len(expected)))
        if result["relative_rmse"] > limit:
            result.update(passed=False, reason=f"rank relative RMSE exceeds {limit:.2%}")
        elif error > limit:
            result.update(passed=False, reason=f"token {token} relative RMSE {error:.4%} exceeds {limit:.2%}")
    else:
        invalid = ~np.isfinite(actual).all(axis=1) | ~np.isfinite(expected).all(axis=1)
        token, error = int(np.argmax(invalid)), None
        result["passed"] = False
    result.update(
        relative_rmse_limit=limit,
        token_relative_rmse_limit=limit,
        token_rmse_atol=benchmark.DEEPGEMM_TOKEN_RMSE_ATOL,
        checked_token_count=len(expected),
        worst_token_index=token,
        max_token_relative_rmse=error,
    )
    return result


def worst_token(reports, pair):
    def score(report):
        value = report["metrics"][pair]["max_token_relative_rmse"]
        return float("inf") if value is None else value

    report = max(reports, key=score)
    metric = report["metrics"][pair]
    error = metric["max_token_relative_rmse"]
    value = "non-finite" if error is None else f"{error:.4%}"
    return f"{pair}={value} rank={report['rank']} token={metric['worst_token_index']}"


def npu(array):
    import torch

    return torch.from_numpy(np.ascontiguousarray(array)).npu()


def exchange(tensor):
    import torch
    from torch import distributed as dist

    result = torch.empty_like(tensor)
    dist.all_to_all_single(result, tensor.contiguous())
    return result


def cascade(x, ids, weights, routed, shared, mode, rank, world):
    import torch
    from .expert import expert_forward

    bs, hidden = x.shape
    k = ids.shape[1]
    local = routed[0][0].shape[0]
    order, reverse = route_order(ids, local * world, world)
    # Carry the original global expert ID in FP32 (exact for E<=448) alongside the weight.
    meta = np.stack((ids.reshape(-1)[order], weights.reshape(-1)[order]), axis=1).astype(np.float32)
    source = npu(x).to(torch.bfloat16)
    received = exchange(source.index_select(0, npu(order // k)))
    received_meta = exchange(npu(meta))
    destination = received_meta[:, 0].contiguous().cpu().numpy().astype(np.int64) - rank * local
    if destination.min() < 0 or destination.max() >= local:
        raise RuntimeError("Dispatch delivered an expert to the wrong owner")
    counts = np.bincount(destination, minlength=local)
    perm = np.argsort(destination, kind="stable")
    indices = npu(perm)
    tokens = received.index_select(0, indices)
    gates = received_meta.index_select(0, indices)[:, 1].contiguous()
    groups = []
    start = 0
    for expert, length in enumerate(counts.tolist()):
        if not length:
            continue
        stop = start + length
        pairs = [(w[expert], s[expert]) for w, s in routed]
        groups.append(expert_forward(tokens[start:stop], *pairs, route_weight=gates[start:stop], routed_mode=mode))
        start = stop
    restored = torch.cat(groups, dim=0).index_select(0, npu(np.argsort(perm)))
    contributions = exchange(restored).index_select(0, npu(reverse)).reshape(bs, k, hidden)
    y = contributions[:, 0].float()
    for slot in range(1, k):
        y = y + contributions[:, slot].float()
    if shared:
        y = y + expert_forward(source, *((w[0], s[0]) for w, s in shared)).float()
    return y.to(torch.bfloat16), counts


def check_case(config, group, args):
    import torch
    from deep_ep_experimental.megamoe import api, benchmark, golden, reference

    from importlib.resources import files

    source = json.loads(files("deep_ep").joinpath("_build_info.json").read_text())["source_sha256"]
    model = config["model"]
    rank, world = group.rank(), group.size()
    local, shared_count = model["num_experts"] // world, model["num_shared_experts"]
    hidden, intermediate = model["hidden"], model["intermediate_hidden"]
    mode = benchmark.numerical_settings(config)["routed_mode"]
    a4 = mode == "a4w4"
    run = f"{mode}_E{model['num_experts']}_S{shared_count}"
    directory = args.output / run
    directory.mkdir(exist_ok=True, parents=True)
    # Verify every CPU file before allocating communication state.
    expected = {}
    for bs in config["bs_values"]:
        spec = golden.contract(config, world, bs, "fp8", "balanced", 0)
        y, counts, selected = golden.load(args.golden_dir, spec, rank)
        if not np.array_equal(selected, np.arange(bs)):
            raise ValueError("Sampled Golden is not sufficient")
        expected[bs] = (y, counts)

    def weights(count, seed, shared=False):
        raw = reference.make_weights(count, hidden, intermediate, seed, weight_bits=8 if shared else 4)
        return tuple(
            (npu(w).view(torch.float8_e4m3fn) if shared else npu(w), npu(sf).view(torch.float8_e8m0fnu))
            for w, sf in raw
        )

    with torch.no_grad():
        routed = weights(local, config["seed"] + rank)
        shared = weights(1, config["seed"] + 100000, True) if shared_count else ()
        cases = {}
        for bs in config["bs_values"]:
            x, ids, gates = benchmark.inputs(config, rank, bs, world=world)
            cascaded, local_counts = cascade(x, ids, gates, routed, shared, mode, rank, world)
            cases[bs] = (cascaded.float().cpu().numpy(), local_counts)
            if rank == 0:
                print(f"[CASCADE] {run} BS={bs} local_rows={sum(local_counts)}", flush=True)

        layout = "a4w4_nd" if a4 else "auto"
        packed = api.transform_weights_for_mega_moe(*routed, layout=layout)
        shared_kwargs = {}
        if shared:
            pair = api.transform_weights_for_mega_moe(*shared, layout=layout, shared=True)
            shared_kwargs = dict(shared_l1_weights=pair[0], shared_l2_weights=pair[1])
        del routed, shared
        if args.mixed_ll:
            owner = api.SymmBuffer.mixed_ll(
                group, **model, num_max_tokens_per_rank=max(config["bs_values"]), ranks_per_node=8
            )
            buffer = owner.a4w4 if a4 else owner.a8w4
        else:
            buffer = api.SymmBuffer(
                group,
                **model,
                num_max_tokens_per_rank=max(config["bs_values"]),
                mma_type="fp4xfp4" if a4 else "fp8xfp4",
                ranks_per_node=8,
                route_weight_before_quant=True,
                combine_transport="mte",
            )
            owner = buffer
        forward = api.fp4_fp4_mega_moe if a4 else api.fp8_fp4_mega_moe
        for bs in config["bs_values"]:
            x, ids, gates = benchmark.inputs(config, rank, bs, world=world)
            if a4:
                data, sf = reference.quantize_deepgemm(x, fp4=True)
                buffer.x_fp4[:bs].copy_(npu(data))
                buffer.x_fp4_sf[:bs].copy_(npu(sf).view(torch.float8_e8m0fnu))
            if not a4 or shared_count:
                data, sf = reference.quantize_deepgemm(x)
                buffer.x[:bs].copy_(npu(data).view(torch.float8_e4m3fn))
                buffer.x_sf[:bs].copy_(npu(sf).view(torch.float8_e8m0fnu))
            buffer.topk_idx[:bs].copy_(npu(ids))
            buffer.topk_weights[:bs].copy_(npu(gates))
            buffer.validate_inputs(bs)
            owner.prepare(bs)
            y = torch.empty((bs, hidden), device="npu", dtype=torch.bfloat16)
            stats = torch.full((local,), 7, device="npu", dtype=torch.int32)
            first = None
            for iteration in range(2):
                forward(
                    y, *packed, buffer, activation_clamp=10.0, cumulative_local_expert_recv_stats=stats, **shared_kwargs
                )
                if iteration == 0:
                    first = stats.clone()
            actual = y.float().cpu().numpy()
            cpu, cpu_counts = expected[bs]
            other, other_counts = cases[bs]
            metrics = {
                "deepep_cpu": measurement(actual, cpu),
                "cascade_cpu": measurement(other, cpu),
                "deepep_cascade": measurement(actual, other),
            }
            counts_ok = (
                np.array_equal(cpu_counts, other_counts)
                and np.array_equal(first.cpu().numpy() - 7, cpu_counts)
                and np.array_equal(stats.cpu().numpy(), 7 + 2 * cpu_counts)
            )
            passed = bool(
                counts_ok
                and buffer.routed_mode == mode
                and buffer.last_launched_backend == ("hybrid_ll" if args.mixed_ll else "mte_optimized")
                and all(m["passed"] for m in metrics.values())
            )
            record = dict(
                case=run,
                source_sha256=source,
                mixed_ll=args.mixed_ll,
                bs=bs,
                ep=world,
                rank=rank,
                passed=passed,
                tokens=bs,
                counts_equal=counts_ok,
                backend=buffer.last_launched_backend,
                mode=buffer.routed_mode,
                seed=config["seed"],
                metrics=metrics,
            )
            reports = group.all_gather(record, f"compare {run}/{bs}")
            if rank == 0:
                dest = directory / f"bs_{bs}.json"
                with dest.open("x", encoding="utf-8") as f:
                    json.dump(reports, f, indent=2, allow_nan=False)
                errors = [r["metrics"]["deepep_cascade"]["relative_rmse"] for r in reports]
                rank_error = "non-finite" if None in errors else f"{max(errors):.6g}"
                worst = " | ".join(worst_token(reports, pair) for pair in metrics)
                print(
                    f"[CHECK] {run} BS={bs} passed={all(r['passed'] for r in reports)} "
                    f"rRMSE={rank_error} max_token_relative_rmse {worst}",
                    flush=True,
                )
            if not all(r["passed"] for r in reports):
                raise AssertionError(f"Three-way validation failed for {run} BS={bs}")
        owner.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed-ll", action="store_true", help="Compare resident EP64 W4 LL layers with the cascade")
    parser.add_argument("--suite", type=Path, required=True, help="DeepEP experiments/megamoe/tests/w4a4")
    parser.add_argument("--golden-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experts", type=int, choices=(384, 448), nargs="+", default=[384, 448])
    parser.add_argument("--shared", type=int, choices=(0, 1), nargs="+", default=[0, 1])
    parser.add_argument("--mode", choices=("a4w4", "a8w4"), nargs="+", default=["a4w4", "a8w4"])
    parser.add_argument("--bs-values", default="32,64,128,256,512,1024")
    args = parser.parse_args()
    if args.mixed_ll and args.shared != [1]:
        parser.error("--mixed-ll requires --shared 1")
    import torch
    import torch_npu  # noqa: F401
    from deep_ep_experimental.megamoe import api, benchmark

    if not hasattr(benchmark, "_worst_token_error"):
        raise RuntimeError("Install a DeepEP wheel with the Flash per-token accuracy check")
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = api.StoreGroup.from_env()
    try:
        if group.size() not in (8, 16, 32, 64) or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
            raise ValueError("Use 8 ranks per node, EP8/16/32/64")
        torch.distributed.init_process_group("hccl")
        for experts in args.experts:
            for mode in args.mode:
                for shared in args.shared:
                    suffix = "_s0" if not shared else ""
                    path = args.suite / f"flash_ep64_e{experts}{suffix}.json"
                    config = benchmark.load_config(str(path), args.bs_values, numerics="deepgemm-" + mode)
                    check_case(config, group, args)
        torch.distributed.destroy_process_group()
        group.close()
    except BaseException as exc:
        group.abort(str(exc))
        raise


if __name__ == "__main__":
    main()
