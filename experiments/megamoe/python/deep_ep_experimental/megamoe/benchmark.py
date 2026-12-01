# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Installed-package accuracy/performance runner. Launch with torchrun, not st/run.sh."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import lru_cache
import random
import threading
from importlib.resources import files
import json
import os
from pathlib import Path

from .timer.__main__ import parse_ranks
from .numerics import prequant_route_weight, validate_mma_type
from .validation import collective_check
from .performance import (
    alignment_config,
    collect_profile,
    enqueue_batch,
    flush_l2_before_call,
    forward_durations,
    measure_synchronized_forward,
    summarize_rounds,
)


def load_config(name, bs_values=None):
    path = Path(name)
    if not path.is_file():
        path = files(__package__).joinpath("configs", name + ".json")
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "model", "bs_values", "warmup", "iters", "seed"}
    if (
        not required <= set(config)
        or set(config) - required - {"alignment", "activation_clamp", "shared_dtype", "weight_mode"}
        or config["schema_version"] != 1
    ):
        raise ValueError("Invalid config schema; see the packaged smoke.json")
    if "shared_dtype" in config and config["shared_dtype"] not in ("fp4", "fp8"):
        raise ValueError("shared_dtype must be 'fp4' or 'fp8'")
    optional = {
        "shared_intermediate_hidden",
        "shared_output_rounding",
        "activation_clamp",
        "topk_weights_type",
        "activation",
        "mma_type",
    }
    if set(config["model"]) - optional != {"hidden", "intermediate_hidden", "num_experts", "num_topk", "num_shared_experts"}:
        raise ValueError("Model must specify H, intermediate width, global experts, top-k and shared experts")
    from .numerics import normalize_clamp

    model = config["model"]
    if model.get("activation", "swiglu") not in ("swiglu", "gelu"):
        raise ValueError("activation must be 'swiglu' or 'gelu'")
    mma_type = model.get("mma_type", "fp8xfp4")
    validate_mma_type(mma_type)
    if model.get("activation") == "gelu" and "activation_clamp" in model:
        raise ValueError("activation_clamp is only defined for SwiGLU")
    normalize_clamp(model.get("activation_clamp"))
    default_route_mode = 1 if config["model"].get("activation", "swiglu") == "gelu" else 0
    route_mode = config["model"].get("topk_weights_type", default_route_mode)
    if type(route_mode) is not int or route_mode not in (0, 1):
        raise ValueError("topk_weights_type must be 0 or 1")
    if bs_values is not None:
        config["bs_values"] = [int(part) for part in bs_values.split(",")]
    batches = config["bs_values"]
    if not batches or any(type(b) is not int or not 0 < b <= 65536 for b in batches):
        raise ValueError("BS values must be integers in [1,65536]")
    for name, minimum in (("warmup", 0), ("iters", 1), ("seed", 0)):
        if type(config[name]) is not int or config[name] < minimum:
            raise ValueError(f"Invalid {name}")
    if config.get("shared_dtype", "fp4") not in ("fp4", "fp8") or config.get("weight_mode", "tensor") not in (
        "tensor",
        "list",
    ):
        raise ValueError("Unknown shared_dtype or weight_mode")
    config["alignment"] = alignment_config(config)
    return config


ROUTING_SEED = 20261014
_cache_lock = threading.Lock()


@lru_cache(maxsize=1)
def _global_routes(bs, ep, experts, topk, seed):
    import numpy as np

    local_experts = experts // ep
    tokens = ep * bs
    # total/ep = BS*TopK exactly; this mode never creates a hot rank.
    remaining = [bs * topk] * ep
    occurrences = [0] * ep
    cap = (topk + ep - 1) // ep
    rng = random.Random(seed + bs * 1000 + 2)
    routes = np.empty((tokens, topk), dtype=np.int32)
    for token in range(tokens):
        left = tokens - token
        # Anything that cannot fit in subsequent tokens must go in this one.
        counts = [max(0, n - (left - 1) * cap) for n in remaining]
        chosen = [rank for rank, count in enumerate(counts) for _ in range(count)]
        if len(chosen) > topk or any(n > cap for n in counts):
            raise RuntimeError("Infeasible random-balanced rank quotas")
        while len(chosen) < topk:
            candidates = [r for r in range(ep) if counts[r] < cap and remaining[r] > counts[r]]
            if not candidates:
                raise RuntimeError("Random-balanced routing exhausted its candidates")
            rank = rng.choices(candidates, weights=[remaining[r] - counts[r] for r in candidates])[0]
            chosen.append(rank)
            counts[rank] += 1
        rng.shuffle(chosen)
        for slot, rank in enumerate(chosen):
            # Advance on EACH occurrence, including repeated destinations in EP4.
            routes[token, slot] = rank * local_experts + occurrences[rank] % local_experts
            remaining[rank] -= 1
            occurrences[rank] += 1
    if any(remaining):
        raise RuntimeError("Random-balanced routing left unassigned quotas")
    routes.setflags(write=False)
    return routes


def random_balanced_indices(bs, ep, experts, topk, rank, *, seed=ROUTING_SEED):
    """Return this source rank's deterministic slice of the global token stream.

    The routing seed intentionally matches the supplied script, independently
    of the model/input seed. Cache one global table per process, not per source
    rank; CPU Golden threads share it. Callers receive a writable private copy.
    """
    if any(type(n) is not int for n in (bs, ep, experts, topk, rank, seed)):
        raise ValueError("Routing dimensions and seed must be integers")
    if bs <= 0 or ep <= 0 or experts <= 0 or experts % ep or not 0 < topk <= experts or not 0 <= rank < ep:
        raise ValueError("Invalid random-balanced BS/EP/experts/TopK/rank")
    with _cache_lock:
        routes = _global_routes(bs, ep, experts, topk, seed)
        return routes[rank * bs : (rank + 1) * bs].copy()


def inputs(config, rank, bs, routing="balanced", *, world):
    import numpy as np
    from .reference import bf16

    model = config["model"]
    if world <= 0 or model["num_experts"] <= 0 or model["num_experts"] % world:
        raise ValueError("Global experts must divide positive EP size")
    if not 0 <= rank < world or bs <= 0 or not 0 < model["num_topk"] <= model["num_experts"]:
        raise ValueError("Invalid rank, BS or top-k for input generation")
    rng = np.random.default_rng(config["seed"] + rank * 1009 + bs)
    x = np.empty((bs, model["hidden"]), dtype=np.float32)
    for begin in range(0, bs, 256):
        rows = x[begin : begin + 256]
        rows[:] = bf16(rng.normal(0, 0.2, rows.shape).astype(np.float32))
    if routing == "balanced":
        # Enumerate destinations rank-first, then advance the local expert. Each source
        # takes its own slice of the global [token, top-k] route stream.
        local_experts = model["num_experts"] // world
        route_start = rank * bs * model["num_topk"]
        routes = np.arange(route_start, route_start + bs * model["num_topk"], dtype=np.int64)
        ids = ((routes % world) * local_experts + (routes // world) % local_experts).reshape(bs, model["num_topk"])
    elif routing == "random-balanced":
        ids = random_balanced_indices(bs, world, model["num_experts"], model["num_topk"], rank)
    elif routing == "skewed":
        ids = np.broadcast_to(np.arange(model["num_topk"]), (bs, model["num_topk"]))
    elif routing == "random":
        ids = np.array([rng.choice(model["num_experts"], model["num_topk"], replace=False) for _ in range(bs)])
    else:
        raise ValueError(f"Unknown routing pattern: {routing}")
    weights = rng.random(ids.shape, dtype=np.float32)
    if routing == "random":
        weights = 2 * weights - 1  # 精度覆盖负权重；不能隐含依赖概率非负。
    weights /= np.abs(weights).sum(axis=1, keepdims=True)
    return x, ids.astype(np.int32), weights


def copy_quantized_input(x, mma_type, data_out, scale_out):
    import torch
    from .reference import quantize_activation

    for begin in range(0, len(x), 256):
        rows = slice(begin, min(len(x), begin + 256))
        data, scale = quantize_activation(x[rows], mma_type)
        codes = torch.from_numpy(data).npu()
        data_out[rows].copy_(codes.view(torch.float8_e4m3fn))
        scale_out[rows].copy_(torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu))


def accuracy(
    config,
    rank,
    world,
    bs,
    output,
    counts,
    check_tokens,
    routing="balanced",
    cumulative_stats=None,
    *,
    group,
    golden_dir,
    input_kind,
    implementation="megamoe",
):
    import numpy as np
    from .golden import cache_path, compare, contract, load
    from .reference import error_metrics

    spec = contract(config, world, bs, input_kind, routing, check_tokens)
    expected, expected_local, selected = load(golden_dir, spec, rank)
    full_output = output.float().cpu().numpy()
    actual = full_output[selected]
    report = compare(actual, expected)
    report.update(error_metrics(actual, expected))
    report["finite"] = bool(np.isfinite(full_output).all())
    report.update(
        rank=rank,
        checked_token_count=len(selected),
        total_tokens=bs,
        check_tokens=check_tokens,
        golden_path=str(cache_path(golden_dir, spec, rank)),
        implementation=implementation,
        counts_equal=bool(np.array_equal(counts.cpu().numpy(), expected_local)),
        policy="cpu_mixed_error",
        reference="cached_numpy_quantization_aware_not_bitwise",
    )
    report["passed"] &= report["counts_equal"] and report["finite"]
    if cumulative_stats is not None:
        report["cumulative_counts_equal"] = bool(np.array_equal(cumulative_stats.cpu().numpy(), 7 + 2 * expected_local))
        report["passed"] &= report["cumulative_counts_equal"]
    # 仅交换小报告，不把 [BS,H] 矩阵或全量 token 索引放进 Store。
    return group.all_gather(report, f"accuracy reports BS={bs}")


def default_timer_ranks(world, ranks_per_node, *, urma):
    if not urma:
        return list(range(min(world, 8)))
    if ranks_per_node < 1 or world % ranks_per_node:
        raise ValueError("LOCAL_WORLD_SIZE must divide the EP world size")
    samples_per_node = min(4, ranks_per_node)
    return [
        node_start + sample * ranks_per_node // samples_per_node
        for node_start in range(0, world, ranks_per_node)
        for sample in range(samples_per_node)
    ]


def routed_weights(config, world, rank, *, paired=False):
    from .reference import make_weights

    model = config["model"]
    activation = model.get("activation", "swiglu")
    width = model["intermediate_hidden"]
    first, second = make_weights(
        model["num_experts"] // world, model["hidden"], width, config["seed"] + rank,
        "swiglu" if paired else activation, model.get("mma_type", "fp8xfp4"),
    )
    if paired and activation == "gelu":
        first = tuple(array[:, :width].copy() for array in first)
    return first, second


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="smoke", help="Packaged name or JSON path")
    parser.add_argument("--bs-values", help="Only model config override, e.g. 96,4096")
    parser.add_argument("--mode", choices=("accuracy", "perf"), default="accuracy")
    parser.add_argument("--profile-memory-peak", action=argparse.BooleanOptionalAction, default=None,
                        help="Sample device-wide HBM usage during setup and execution (default: accuracy on, perf off)")
    parser.add_argument("--backend", choices=("mte", "mte_roce"),
                        help="Select single-host EP4/8/16 MTE or two-host EP32 MTE+RoCE")
    parser.add_argument("--perf-scope", choices=("all", "host", "timer", "memory"), default="all",
                        help="Run all performance measures, host timing, timer tracing, or memory-only forwards")
    parser.add_argument("--paired-weights", action="store_true",
                        help="For performance comparisons, share SwiGLU gate and GMM2 weights with GELU")
    parser.add_argument("--urma-window-tokens", type=int, choices=(64, 128, 256),
                        help="Fix the URMA window for a same-window comparison")
    parser.add_argument("--input", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument(
        "--routing",
        choices=("balanced", "random", "skewed", "random-balanced"),
        default="balanced",
        help="Reproducible accuracy stress pattern; record the same pattern for performance comparisons",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="New run directory; must not already exist")
    parser.add_argument("--timer", action="store_true", help="One separate instrumented call per case")
    parser.add_argument("--timer-ranks", type=parse_ranks, help="Default: four evenly spaced ranks per URMA node; first eight ranks for MTE")
    parser.add_argument("--check-tokens", type=int, default=0, help="Accuracy samples per rank; default 0 checks all")
    parser.add_argument(
        "--golden-dir", type=Path, default=Path("benchmark-golden"), help="Precomputed CPU Golden cache"
    )
    parser.add_argument("--relative-rmse", type=float, default=0.02, help="Timer on/off output tolerance only")
    parser.add_argument("--dual-reference", action="store_true", help="Require fused vs CPU and fused vs NPU cascade to pass")
    parser.add_argument("--accuracy-cascade", choices=("prefill", "decode"),
                        help="NPU operator cascade for accuracy (default: prefill)")
    parser.add_argument("--cascade-only", action="store_true", help="Check only the NPU cascade against an existing CPU Golden")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-decode-cascade", action="store_true",
                            help="Compare fused MegaMoE with the moe_test Decode operator cascade")
    comparison.add_argument("--compare-prefill-cascade", action="store_true",
                            help="Compare fused MegaMoE with the GELU AllToAll Prefill cascade")
    args = parser.parse_args()
    config = load_config(args.config, args.bs_values)
    if args.accuracy_cascade and not (args.dual_reference or args.cascade_only):
        parser.error("--accuracy-cascade requires --dual-reference or --cascade-only")
    if args.cascade_only and (args.mode != "accuracy" or args.dual_reference or args.timer):
        parser.error("--cascade-only requires standalone accuracy without dual-reference or timer")
    if args.check_tokens < 0 or not 0 < args.relative_rmse < 1:
        parser.error("Invalid accuracy sample count or tolerance")
    if args.mode != "perf" and (args.perf_scope != "all" or args.paired_weights):
        parser.error("--perf-scope and --paired-weights require --mode perf")
    if args.perf_scope == "timer" and not args.timer:
        parser.error("--perf-scope timer requires --timer")
    if args.perf_scope == "host" and args.timer:
        parser.error("--perf-scope host cannot be combined with --timer")
    if args.perf_scope == "memory" and (args.timer or args.paired_weights or args.profile_memory_peak is not True):
        parser.error("--perf-scope memory requires --profile-memory-peak, with timer and paired weights disabled")
    cascade_kind = "decode" if args.compare_decode_cascade else ("prefill" if args.compare_prefill_cascade else None)
    if cascade_kind:
        try:
            _validate_cascade_comparison(args, config, cascade_kind)
        except ValueError as error:
            parser.error(str(error))
    import torch
    import torch_npu  # noqa: F401 - Registers NPU dtype/device/stream support.
    from .api import StoreGroup

    torch.set_num_threads(1)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    group = StoreGroup.from_env()
    try:
        run(args, config, group)
    except BaseException as error:
        group.abort(f"benchmark: {type(error).__name__}: {error}")
        # 异常 rank 不再进入 SHMEM 全体清理屏障；保留根因，由启动器终止本次作业。
        raise


def _validate_cascade_comparison(args, config, kind):
    if (
        args.mode != "perf" or args.timer or getattr(args, "dual_reference", False)
        or getattr(args, "paired_weights", False) or getattr(args, "perf_scope", "all") not in ("all", "memory")
    ):
        raise ValueError(f"--compare-{kind}-cascade requires plain perf mode (timer off)")
    model = config["model"]
    if kind == "decode":
        from .decode_cascade import validate_decode_case

        validate_decode_case(config)
    elif model.get("activation", "swiglu") not in ("gelu", "swiglu") or model["num_shared_experts"]:
        raise ValueError("Prefill comparison requires GELU or SwiGLU and zero shared experts")


def run(args, config, group):
    with ExitStack() as monitors:
        _run(args, config, group, monitors)


def _run(args, config, group, monitors):
    from .backend import select_backend

    requested_backend = getattr(args, "backend", None)
    backend = (
        select_backend(group, max(config["bs_values"]), int(os.environ["LOCAL_WORLD_SIZE"]))
        if requested_backend is None else requested_backend
    )
    urma = backend == "urma"
    roce = backend == "mte_roce"
    import torch
    from .api import SymmBuffer, fp8_fp4_mega_moe, transform_weights_for_mega_moe
    from .reference import make_weights, quantize_input
    rank, world = group.rank(), group.size()
    ranks_per_node = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    perf_scope = getattr(args, "perf_scope", "all")
    sample_peak = getattr(args, "profile_memory_peak", None)
    if sample_peak is None:
        sample_peak = args.mode == "accuracy"
    paired_weights = bool(getattr(args, "paired_weights", False))
    model = config["model"]
    compare_decode = bool(getattr(args, "compare_decode_cascade", False))
    compare_prefill = bool(getattr(args, "compare_prefill_cascade", False))
    cascade_kind = "decode" if compare_decode else ("prefill" if compare_prefill else None)
    accuracy_kind = None
    if getattr(args, "dual_reference", False) or getattr(args, "cascade_only", False):
        accuracy_kind = getattr(args, "accuracy_cascade", None) or "prefill"
    operator_kind = accuracy_kind or cascade_kind
    decode_gelu = operator_kind == "decode" and model.get("activation") == "gelu"
    urma_window_tokens = getattr(args, "urma_window_tokens", None)
    collective_check(
        group,
        "benchmark configuration",
        None,
        (
            config,
            args.mode,
            args.input,
            args.routing,
            args.timer,
            args.timer_ranks,
            ranks_per_node,
            args.check_tokens,
            args.relative_rmse,
            bool(getattr(args, "dual_reference", False)),
            bool(getattr(args, "cascade_only", False)),
            accuracy_kind,
            sample_peak,
            perf_scope,
            paired_weights,
            compare_decode,
            compare_prefill,
            urma_window_tokens,
            requested_backend,
        ),
    )
    mma_type = model.get("mma_type", "fp8xfp4")
    validate_mma_type(mma_type)
    if args.input not in ("bf16", "fp8"):
        raise ValueError("input must be bf16 or fp8")
    if cascade_kind:
        if compare_decode and compare_prefill:
            raise ValueError("Select a single cascade comparison")
        _validate_cascade_comparison(args, config, cascade_kind)
    if accuracy_kind == "decode":
        from .decode_cascade import validate_decode_case
        validate_decode_case(config)
    if cascade_kind or (accuracy_kind and not getattr(args, "cascade_only", False)):
        import torch_npu

        required_ops = ["npu_dynamic_mx_quant", "npu_grouped_matmul"]
        decode_fused = False
        if operator_kind == "decode":
            from .decode_cascade import uses_fused_gmm1

            decode_fused = uses_fused_gmm1(model)
            required_ops += ["npu_moe_distribute_dispatch_v2", "npu_moe_distribute_combine_v2"]
            if not decode_fused:
                required_ops.append("npu_moe_init_routing_v2")
            else:
                required_ops.append("npu_format_cast" if decode_gelu else "npu_grouped_matmul_swiglu_quant_v2")
        else:
            required_ops += ["npu_moe_init_routing_v2", "npu_moe_re_routing", "npu_moe_finalize_routing"]
        missing = [name for name in required_ops if not callable(getattr(torch_npu, name, None))]
        collective_check(group, "cascade operators", f"Missing torch_npu operators: {', '.join(missing)}" if missing else None)
        if decode_gelu and decode_fused:
            from .decode_cascade import load_fused_gelu_op

            error = None
            try:
                load_fused_gelu_op()
            except Exception as failure:
                error = f"{type(failure).__name__}: {failure}"
            collective_check(group, "Decode fused GELU operator", error)
    if roce and (paired_weights or urma_window_tokens is not None):
        raise ValueError("MTE+RoCE does not accept --paired-weights or --urma-window-tokens")
    if "shared_dtype" in config and not roce:
        raise ValueError("The benchmark shared_dtype option requires --backend mte_roce")
    if paired_weights and model["num_shared_experts"]:
        raise ValueError("--paired-weights requires routed W4A8 or W8A8 with zero shared experts")
    if urma and args.input != "fp8":
        raise ValueError("URMA requires --input fp8")
    timer_ranks = args.timer_ranks if args.timer_ranks is not None else default_timer_ranks(
        world, ranks_per_node, urma=urma or roce,
    )
    if any(value >= world for value in timer_ranks):
        raise ValueError("timer rank exceeds EP world size")
    if config["model"]["num_experts"] % world:
        raise ValueError("Global experts must divide EP")
    device_identity = None
    if perf_scope in ("host", "timer"):
        from deep_ep._machine import physical_device
        from deep_ep._runtime import _host_boot_id

        error = None
        try:
            host_boot_id = _host_boot_id()
            if not host_boot_id:
                raise ValueError("Linux host boot ID is unavailable")
            chip = physical_device()
            if chip < 0:
                raise ValueError(f"Invalid physical NPU ID {chip}")
            device_identity = dict(host_boot_id=host_boot_id, physical_device=chip)
        except Exception as failure:
            error = str(failure) or type(failure).__name__
        collective_check(group, "benchmark device identity", error)
    if args.mode == "accuracy":
        from .golden import contract, load

        error = None
        try:
            for bs in config["bs_values"]:
                load(args.golden_dir, contract(config, world, bs, args.input, args.routing, args.check_tokens), rank)
        except Exception as failure:
            error = f"rank={rank} Golden validation: {failure}"
        collective_check(group, "accuracy Golden cache", error)
    # 每台机器可使用独立输出盘；rank 子目录防止共享盘写冲突，不收集机器凭据。
    output_error = None
    try:
        rank_dir = args.output_dir / f"rank_{rank}"
        rank_dir.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        output_error = str(error)
    errors = group.all_gather(output_error, "output directory")
    if any(errors):
        raise RuntimeError(f"Output creation failed; choose a new output directory: {errors}")
    manifest = dict(
        config=config,
        input=args.input,
        mode=args.mode,
        dual_reference=bool(getattr(args, "dual_reference", False)),
        profile_memory_peak=sample_peak,
        perf_scope=perf_scope,
        paired_weights=paired_weights,
        routing=args.routing,
        ep_size=world,
        rank=rank,
        local_rank=int(os.environ["LOCAL_RANK"]),
        ranks_per_node=ranks_per_node,
        run_id=os.environ.get("TORCHELASTIC_RUN_ID"),
        timer_ranks=timer_ranks,
        host_coordination="tcpstore",
        backend=backend,
        device_communication=(
            "shmem_mte_roce" if roce
            else "shmem_mte_udma" if urma
            else "shmem_mte_roce" if world == 32 and int(os.environ["LOCAL_WORLD_SIZE"]) == 16
            else "shmem_mte"
        ),
        api="fp8_fp4_mega_moe",
        numerical_contract=(
            "ascend_pre_quant_route_weight_v1" if prequant_route_weight(config["model"]) else "ascend_post_gmm2_route_weight_v1"
        ),
        created_utc=datetime.now(timezone.utc).isoformat(),
        build=json.loads(files("deep_ep").joinpath("_build_info.json").read_text()),
    )
    if accuracy_kind:
        manifest["accuracy_cascade"] = accuracy_kind
    if getattr(args, "cascade_only", False):
        from .cascade_accuracy import run_cascade_accuracy

        manifest.update(api=f"{accuracy_kind.capitalize()}Cascade", device_communication="hccl", accuracy_stage="cascade")
        (rank_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        run_cascade_accuracy(args, config, group, rank_dir, sample_peak)
        group.close()
        return
    if device_identity is not None:
        manifest["device_identity"] = device_identity
    if urma:
        manifest.update(
            implementation="consumer",
            precision="routed_w8" if mma_type == "fp8xfp8" else "routed_w4_shared_w8",
            wait_events=False,
            device_routing_in_kernel=True,
        )
    if (
        not urma
        and model.get("shared_intermediate_hidden", model["intermediate_hidden"]) != model["intermediate_hidden"]
    ):
        raise ValueError("MTE shared width must match routed width")
    if getattr(args, "dual_reference", False) and args.mode != "accuracy":
        raise ValueError("--dual-reference requires --mode accuracy")
    if sample_peak:
        from .device_memory import DeviceMemorySampler, combine_device_memory_samples, summarize_device_memory_peaks

        device = torch.npu.current_device()
        setup_sampler = monitors.enter_context(DeviceMemorySampler(torch.npu, device))
    buffer = SymmBuffer(
        group,
        num_max_tokens_per_rank=max(config["bs_values"]),
        ranks_per_node=ranks_per_node,
        **({"backend": requested_backend} if requested_backend is not None else {}),
        **({"urma_window_tokens": urma_window_tokens} if urma_window_tokens is not None else {}),
        **{k: v for k, v in model.items() if k not in ("shared_intermediate_hidden", "shared_output_rounding", "activation_clamp")},
    )
    windows_by_bs = {bs: buffer.num_forward_windows(bs) for bs in config["bs_values"]}
    if buffer._urma_windowed:
        manifest["device_communication"] = "shmem_mte_roce" if world == 32 else "shmem_mte"
    manifest.update(
        windows_per_forward_by_bs=windows_by_bs,
        window_tokens=buffer.window_tokens,
        kernel_duration_scope="sum_of_window_kernels_per_forward" if perf_scope == "all" else None,
        timer_scope="first_window_only" if args.timer else "disabled",
    )
    if cascade_kind:
        manifest[f"compare_{cascade_kind}_cascade"] = True
        if perf_scope == "all":
            manifest["kernel_duration_scope"] = "all_forward_device_tasks"
    if compare_decode:
        from .decode_cascade import uses_fused_gmm1

        manifest["decode_gmm1_operator"] = (
            "unfused torch_npu.npu_grouped_matmul" if not uses_fused_gmm1(model) else
            "cann_ops_transformer.ops.grouped_matmul_activation_quant" if decode_gelu else
            "torch_npu.npu_grouped_matmul_swiglu_quant_v2"
        )
    (rank_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def device_pair(pair):
        data, scale = pair
        codes = torch.from_numpy(data).npu()
        if mma_type == "fp8xfp8":
            codes = codes.view(torch.float8_e4m3fn)
        return codes, torch.from_numpy(scale).npu().view(torch.float8_e8m0fnu)

    if args.timer and not buffer.timer_enabled:
        raise RuntimeError("Timer requires a supported matrix mode and DEEPEP_MEGAMOE_TIMER=ON")
    activation_name = model.get("activation", "swiglu")
    raw = routed_weights(config, world, rank, paired=paired_weights)
    def prepare(raw, shared=False):
        from .reference import expand_fp4_to_fp8
        from .weights import prepare_weights_for_mega_moe

        shared_fp8 = shared and (urma or roce or config.get("shared_dtype") == "fp8")

        def shared_pair(pair):
            data, scale = device_pair(expand_fp4_to_fp8(pair))
            return data.view(torch.float8_e4m3fn), scale

        pairs = tuple(shared_pair(pair) if shared_fp8 else device_pair(pair) for pair in raw)
        if config.get("weight_mode") == "list":
            groups = [list(zip(w.unbind(), sf.unbind(), strict=True)) for w, sf in pairs]
            owner = prepare_weights_for_mega_moe(*groups, shared=shared)
            return owner.l1, owner.l2
        if shared:
            if model["num_shared_experts"] > 1:
                owner = prepare_weights_for_mega_moe(*pairs, shared=True)
                return owner.l1, owner.l2
            pairs = tuple((w[0], sf[0]) for w, sf in pairs)
        return transform_weights_for_mega_moe(
            *pairs, activation=activation_name, shared=shared, backend=backend, mma_type=mma_type,
        )

    prepared = prepare(raw)
    shared_raw, shared_kwargs = None, {}
    if model["num_shared_experts"]:
        shared_raw = make_weights(
            model["num_shared_experts"],
            model["hidden"],
            model.get("shared_intermediate_hidden", model["intermediate_hidden"]),
            config["seed"] + 100000,
            activation_name,
        )
        shared = prepare(shared_raw, shared=True)
        shared_kwargs = dict(shared_l1_weights=shared[0], shared_l2_weights=shared[1])
    cascade = None
    cascade_owned = False
    if getattr(args, "dual_reference", False):
        from .cascade import init_process_group
        from .cascade_accuracy import make_accuracy_cascade

        cascade_owned = init_process_group(group)
        cascade = make_accuracy_cascade(accuracy_kind, model, raw, shared_raw, group)
    guard = perf_cascade = None
    if cascade_kind or (urma and args.mode == "perf" and perf_scope == "all"):
        from .performance import UrmaLaunchGuard

        alignment = config["alignment"]
        repeats = 0 if perf_scope == "memory" else alignment["repeats"]
        guard = UrmaLaunchGuard(group, (alignment["rows"], alignment["cols"]), repeats)
        if compare_decode:
            from .decode_cascade import DecodeCascade

            perf_cascade = DecodeCascade(model, raw, host_group=group)
        elif compare_prefill:
            from .prefill_cascade import PrefillCascade

            perf_cascade = PrefillCascade(model, raw, host_group=group)
        else:
            guard.prepare_per_call_alignment()
        if perf_scope != "memory":
            manifest["alignment"] = guard.describe()
            (rank_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if sample_peak:
        # Share the preparation samples; each BS gets its own measurement interval.
        monitors.close()
        setup_memory = setup_sampler.report()
    seen_bs: dict[int, int] = {}
    for bs in config["bs_values"]:
        repeat_idx = seen_bs.get(bs, 0)
        seen_bs[bs] = repeat_idx + 1
        case = rank_dir / (f"bs_{bs}" if repeat_idx == 0 else f"bs_{bs}_repeat{repeat_idx}")
        case.mkdir()
        if sample_peak:
            case_sampler = monitors.enter_context(DeviceMemorySampler(torch.npu, device))
        torch.npu.reset_peak_memory_stats()
        x, ids, weights = inputs(config, rank, bs, args.routing, world=world)
        if args.input == "bf16":
            activation = torch.from_numpy(x).to(device="npu", dtype=torch.bfloat16)
        else:
            data, scale = quantize_input(x)
            buffer.x[:bs].copy_(torch.from_numpy(data).npu().view(torch.float8_e4m3fn))
            buffer.x_sf[:bs].copy_(torch.from_numpy(scale).npu().view(torch.int16).reshape(bs, model["hidden"] // 64))
            activation = None
        buffer.topk_idx[:bs].copy_(torch.from_numpy(ids).to(torch.int64))
        buffer.topk_weights[:bs].copy_(torch.from_numpy(weights))
        result = torch.empty((bs, model["hidden"]), device="npu", dtype=torch.bfloat16)

        def call(timer=None, stats=None):
            fp8_fp4_mega_moe(
                result,
                *prepared,
                buffer,
                cumulative_local_expert_recv_stats=stats,
                x=activation,
                timer=timer,
                activation=activation_name,
                activation_clamp=config.get("activation_clamp", model.get("activation_clamp")),
                **shared_kwargs,
            )

        if urma and not cascade_kind:
            # Shared dimensions are inferred by native forward. Allocate its
            # workspace before profiling, using the same public call as MTE.
            if args.mode == "perf" and perf_scope != "memory":
                flush_l2_before_call()
            call()
            torch.npu.synchronize()
        resources = dict(
            workspace_bytes=buffer._plan.workspace_bytes if buffer._plan is not None else 0,
            symmetric_buffer_bytes=buffer.num_bytes,
            prepared_bs=bs,
            max_tokens=buffer.num_max_tokens_per_rank,
            windows_per_forward=windows_by_bs[bs],
            window_tokens=buffer.window_tokens,
            timer_token_range_half_open=[0, min(bs, buffer.window_tokens)] if args.timer and rank in timer_ranks else None,
        )
        resources_path = case / "resources.json"
        resources_path.write_text(json.dumps(resources, indent=2), encoding="utf-8")
        timer = _allocate_case_timer(buffer, group, bs, rank in timer_ranks) if args.timer and not roce else None
        prefix = None
        if not cascade_kind and not urma and perf_scope == "all" and (args.mode == "perf" or (args.timer and not roce)):
            error = None
            try:
                alignment = config["alignment"]
                prefix = torch.zeros((alignment["rows"], alignment["cols"]), dtype=torch.float32, device="npu")
                torch.exp(prefix, out=prefix)  # 预热 Exp，不能把懒初始化带入采集批次。
            except Exception as failure:
                error = f"rank={rank} BS={bs} alignment={config['alignment']}: {failure}"
            collective_check(group, f"alignment allocation BS={bs}", error)
            if rank == 0:
                print(
                    f"[PROFILE] BS={bs} alignment={alignment} "
                    f"temporary_bytes={alignment['rows'] * alignment['cols'] * 4} "
                    f"batch_iterations={config['iters']}",
                    flush=True,
                )
        if perf_scope != "memory" and not cascade_kind and not (urma and args.mode == "perf" and perf_scope == "all"):
            for _ in range(config["warmup"]):
                if args.mode == "perf":
                    flush_l2_before_call()
                call()
            torch.npu.synchronize()
            group.barrier(f"warmup BS={bs}")
        if perf_scope == "memory":
            for _ in range(config["warmup"] + config["iters"]):
                call()
                if perf_cascade is not None:
                    quantized = (buffer.x[:bs], buffer.x_sf[:bs]) if activation is None else None
                    perf_cascade.forward(activation, buffer.topk_idx[:bs], buffer.topk_weights[:bs],
                                         input_kind=args.input, quantized=quantized)
                torch.npu.synchronize()
        elif args.mode == "accuracy":
            stats = torch.full((model["num_experts"] // world,), 7, dtype=torch.int32, device="npu")
            call(stats=stats)
            counts = stats - 7
            call(stats=stats)  # 非零初值和重复累加，验证公开接口而非内部 forward。
            torch.npu.synchronize()
            if cascade is None:
                reports = accuracy(config, rank, world, bs, result, counts, args.check_tokens, args.routing, stats,
                                   group=group, golden_dir=args.golden_dir, input_kind=args.input)
            else:
                from .golden import cache_path, contract, load
                from .accuracy import compare_direct_outputs

                spec = contract(config, world, bs, args.input, args.routing, args.check_tokens)
                expected, expected_counts, selected = load(args.golden_dir, spec, rank)
                other, other_counts = cascade.forward_with_counts(
                    activation,
                    buffer.topk_idx[:bs].to(torch.int32),
                    buffer.topk_weights[:bs],
                    input_kind=args.input,
                    quantized=(
                        buffer.x[:bs],
                        buffer.x_sf[:bs].view(torch.uint8).view(torch.float8_e8m0fnu).reshape(bs, model["hidden"] // 32),
                    )
                    if activation is None
                    else None,
                )
                dual = compare_direct_outputs(
                    result, other,
                    expected,
                    counts.cpu().numpy(),
                    other_counts.cpu().numpy(),
                    expected_counts,
                    selected,
                    reference_kind=accuracy_kind,
                )
                cumulative_ok = bool((stats == 7 + 2 * counts).all().item())
                dual.update(rank=rank, total_tokens=bs, golden_path=str(cache_path(args.golden_dir, spec, rank)),
                            cumulative_counts_equal=cumulative_ok)
                if not cumulative_ok:
                    dual.update(passed=False, reason=dual["reason"] + "; cumulative expert count mismatch")
                reports = group.all_gather(dual, f"dual reference BS={bs}")
            (case / "accuracy.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
            if not all(item["passed"] for item in reports):
                raise AssertionError(f"BS={bs}: accuracy FAILED; see {case / 'accuracy.json'}")
            if rank == 0:
                print(
                    f"[ACCURACY] BS={bs} all {world} ranks passed ({args.input}, sampled={args.check_tokens})",
                    flush=True,
                )
        elif perf_cascade is not None:
            from .cascade_performance import measure_cascade_comparison

            ids = buffer.topk_idx[:bs]
            weights = buffer.topk_weights[:bs]
            quantized = (buffer.x[:bs], buffer.x_sf[:bs]) if args.input != "bf16" else None

            def call_cascade():
                return perf_cascade.forward(activation, ids, weights, input_kind=args.input, quantized=quantized)

            # Materialize workspace and lazy operator initialization on both arms before sampling.
            call()
            call_cascade()
            torch.npu.synchronize()
            group.barrier(f"{cascade_kind} comparison setup BS={bs}")
            comparison = measure_cascade_comparison(
                call, call_cascade, group, torch, config, case, bs, ranks_per_node, guard, cascade_kind=cascade_kind,
                expected_fused_windows=windows_by_bs[bs],
            )
            comparison.update(fused_backend=backend, input=args.input, model=model, routing=args.routing,
                              ep_size=world, per_rank_tokens=bs, windows_per_fused_forward=windows_by_bs[bs])
            if compare_decode:
                comparison["decode_cascade"]["gmm1_operator"] = manifest["decode_gmm1_operator"]
            if decode_gelu:
                comparison["fused"]["gelu_variant"] = "erf"
                comparison["decode_cascade"]["gelu_variant"] = (
                    "tanh" if perf_cascade.gmm1 is not None else "erf"
                )
            if compare_prefill:
                from .prefill_cascade import FFN_ROW_TILE, PREFILL_TOKEN_WINDOW

                comparison.update(prefill_token_window=PREFILL_TOKEN_WINDOW, ffn_row_tile=FFN_ROW_TILE)
            report_path = case / f"{cascade_kind}_comparison.json"
            report_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
            if rank == 0:
                print(f"[CASCADE PERF] BS={bs} {report_path}", flush=True)
        elif urma and perf_scope == "all":
            from .performance import measure_profiled_forward, summarize_profile_rounds

            capture = measure_profiled_forward(
                call,
                warmup=config["warmup"],
                iters=config["iters"],
                guard=guard,
                directory=case / "profiler",
                fine_forward=(lambda: call(timer)) if args.timer else None,
                windows_per_forward=windows_by_bs[bs],
            )
            (case / "kernel_samples.json").write_text(json.dumps(capture["samples"], indent=2), encoding="utf-8")
            per_rank = group.all_gather(capture["durations_us"], f"profiling BS={bs}")
            report = summarize_profile_rounds(per_rank, ranks_per_node)
            report.update(
                includes_device_routing=True,
                windows_per_forward=windows_by_bs[bs],
                kernel_duration_scope=manifest["kernel_duration_scope"],
            )
            performance_path = case / "performance.json"
        elif perf_scope == "all":
            samples = collect_profile(call, group, torch, config, prefix, case / "profiler", bs, windows_by_bs[bs])
            (case / "kernel_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
            timings = forward_durations(samples, windows_by_bs[bs])
            per_rank = group.all_gather(timings, f"profiling BS={bs}")
            report = summarize_rounds(per_rank, int(os.environ["LOCAL_WORLD_SIZE"]))
            report.update(
                alignment=config["alignment"],
                windows_per_forward=windows_by_bs[bs],
                kernel_duration_scope=manifest["kernel_duration_scope"],
            )
            performance_path = case / "profiling.json"
            if rank == 0:
                print(
                    f"[PERF] BS={bs} MegaMoe kernel sum={report['mean_us']:.3f}us windows={windows_by_bs[bs]} "
                    f"rank-max-mean={report['rank_max_mean_us']:.3f}us "
                    f"rounds={report['rounds']}/{report['recorded_rounds']} "
                    f"(last ceil(iters/2); kernel Duration; rank-min mean; timer off)",
                    flush=True,
                )
        if args.mode == "perf" and perf_scope in ("all", "host") and not cascade_kind:
            if perf_scope == "host":
                report = dict(windows_per_forward=windows_by_bs[bs])
                performance_path = case / "performance.json"
            report["host_e2e"] = measure_synchronized_forward(call, group, torch, config["iters"], bs)
            performance_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.timer:
            uninstrumented = result.float().cpu().numpy() if args.mode == "accuracy" else None
            if roce:
                # Keep the trace buffer and zeroing out of formal profiling and host E2E.
                timer = _allocate_case_timer(buffer, group, bs, rank in timer_ranks)
                group.barrier(f"MTE+RoCE timer BS={bs}")
                flush_l2_before_call()
                call(timer)
            elif perf_scope == "timer":
                flush_l2_before_call()
                call(timer)
            elif urma:
                if args.mode == "accuracy":
                    call(timer)
            else:
                torch.npu.synchronize()
                group.barrier(f"timer before warmup BS={bs}")
                for _ in range(config["warmup"]):
                    call()
                torch.npu.synchronize()
                group.barrier(f"timer batch BS={bs}")
                enqueue_batch(call, torch, prefix, config["alignment"], config["iters"], timer)
            torch.npu.synchronize()
            if uninstrumented is not None:
                from .reference import error_metrics

                instrumented = result.float().cpu().numpy()
                metrics = error_metrics(instrumented, uninstrumented)
                if timer is not None:
                    first_window = slice(0, buffer.window_tokens)
                    metrics["first_window"] = error_metrics(instrumented[first_window], uninstrumented[first_window])
                comparisons = group.all_gather(dict(rank=rank, **metrics), f"timer accuracy BS={bs}")
                (case / "timer_accuracy.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
                checks = [*comparisons, *(item["first_window"] for item in comparisons if "first_window" in item)]
                if any(not item["finite"] or item["relative_rmse"] > args.relative_rmse for item in checks):
                    raise AssertionError(f"BS={bs}: timer-on/off output mismatch")
            if urma:
                from .urma_trace import export_diagnostics

                export_diagnostics(group, timer, case, timer_ranks=timer_ranks)
            elif roce:
                _export_roce_timer(group, timer, case, rank, bs, min(bs, buffer.window_tokens))
            else:
                _export_mte_timer(args.output_dir, bs, rank, group, timer)
            del timer
        del prefix
        device_free, device_total = torch.npu.mem_get_info(torch.npu.current_device())
        resources.update(
            torch_peak_allocated_bytes=torch.npu.max_memory_allocated(),
            torch_peak_reserved_bytes=torch.npu.max_memory_reserved(),
            device_total_bytes=device_total,
            device_free_after_case_bytes=device_free,
        )
        if sample_peak:
            monitors.close()
            case_memory = case_sampler.report()
            peak = combine_device_memory_samples([setup_memory, case_memory])
            peak["setup_peak_used_bytes"] = setup_memory["peak_used_bytes"]
            peak["case_peak_used_bytes"] = case_memory["peak_used_bytes"]
            peak["case_periodic_sample_count"] = case_memory["periodic_sample_count"]
            peak["shared_process_across_bs"] = len(config["bs_values"]) > 1
            peak["scope"] = "fused"
            if cascade_kind:
                peak["scope"] = f"fused_and_{cascade_kind}_cascade"
            elif cascade is not None:
                peak["scope"] = "fused_and_accuracy_reference"
            resources["device_memory_peak"] = peak
            peers = group.all_gather(peak, f"device memory peak BS={bs}")
            summary = summarize_device_memory_peaks(peers)
            resources["device_memory_peak_group"] = summary
            if rank == 0:
                print(f"[HBM] BS={bs} max used {summary['max_peak_used_bytes'] / 2**30:.2f} GiB "
                      f"(rank {summary['max_peak_used_rank']}), max occupancy {summary['max_peak_used_pct']:.2f}% "
                      f"(rank {summary['max_peak_used_pct_rank']})", flush=True)
        resources_path.write_text(json.dumps(resources, indent=2), encoding="utf-8")
        group.barrier(f"case complete BS={bs}")
    group.barrier("before SHMEM teardown")
    buffer.destroy()
    if guard is not None:
        guard.close()
    if cascade_owned:
        import torch.distributed as dist

        dist.destroy_process_group()
    group.close()


def _allocate_case_timer(buffer, group, bs, sampled):
    timer, error = None, None
    try:
        if sampled:
            timer = buffer.allocate_timer()
    except Exception as failure:
        error = str(failure) or type(failure).__name__
    collective_check(group, f"timer allocation BS={bs}", error)
    return timer


def _export_roce_timer(group, timer, case, rank, bs, window_tokens):
    error = None
    if timer is not None:
        try:
            from .roce_trace import export_diagnostics

            raw = timer.cpu().numpy().astype("<i8", copy=False).reshape(-1)
            export_diagnostics(raw, case, rank, bs, window_tokens)
        except Exception as failure:
            error = str(failure) or type(failure).__name__
    collective_check(group, f"MTE+RoCE timer export BS={bs}", error)


def _export_mte_timer(output_dir, bs, rank, group, timer):
    timer_dir = output_dir / f"bs_{bs}" / "timer"
    breakdown = None
    if timer is not None:
        from .timer.breakdown import compact_events, rank_breakdown

        timer_dir.mkdir(parents=True, exist_ok=True)
        raw_timer = timer.cpu().numpy().astype("<i8", copy=False).reshape(-1)
        raw_timer.tofile(timer_dir / f"rank_{rank}_npu_time.bin")
        breakdown = rank_breakdown(compact_events(raw_timer, rank), rank)
        del raw_timer
        print(f"[TIMER] rank={rank} BS={bs} raw saved; offline parse required", flush=True)
    records = group.all_gather(breakdown, f"timer breakdown BS={bs}")
    if rank == 0:
        from .timer.breakdown import write_breakdown

        timer_dir.mkdir(parents=True, exist_ok=True)
        write_breakdown([r for r in records if r is not None], timer_dir, f"BS={bs}")


if __name__ == "__main__":
    main()
