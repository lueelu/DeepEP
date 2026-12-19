"""Benchmark one DeepEP MoE layer, isolated dispatch with attention replay, or both."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, fields
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import statistics

from .._utils import aggregate_samples
from .config import (
    CASES,
    LAYER_METRICS,
    LAYER_MODES,
    LAYER_OUTPUTS,
    REPLAY_MODES,
    REPLAY_OUTPUTS,
    build_test_plan,
    Config,
    selected_cases,
)

# Plan generation and report aggregation also work on hosts without the NPU runtime.
try:
    import torch_npu
    import torch
    import torch.distributed as dist
    import deep_ep
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "torch_npu", "deep_ep"}:
        raise
    RUNTIME_ERROR = exc
else:
    from .adapters import DeepEPAdapter
    from .layer import MoELayer, RecomputeDispatch, compare_outputs
    from .model import initialize_dispatch_inputs

    RUNTIME_ERROR = None

DEFAULT_WORKSPACE = Path(__file__).resolve().parents[2] / "benchmark-runs" / "moe-overlap"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    model = parser.add_argument_group("MoE dimensions and computation")
    for key in ("tokens", "hidden", "experts", "topk", "width", "shared_width", "seed"):
        model.add_argument(
            "--" + key.replace("_", "-"), type=int, default=getattr(Config, key), help=key.replace("_", " ")
        )
    model.add_argument("--recompute-experts", action="store_true", help="Rebuild expert activations during backward")
    model.add_argument("--clamp", type=float, default=Config.clamp, help="SwiGLU clamp limit, zero disables clipping")
    model.add_argument(
        "--weight-init-std", type=float, default=Config.weight_init_std, help="Weight standard deviation"
    )

    comm = parser.add_argument_group("Communication and stream limits")
    comm.add_argument("--api", choices=("v1_global_clos", "v2_elastic"), default=Config.api, help="DeepEP interface")
    comm.add_argument("--ep", type=int, default=Config.ep, help="Expert parallel group size")
    comm.add_argument("--compact", dest="do_expand", action="store_false", help="Use compact V2 dispatch")
    comm.add_argument("--num-sms", type=int, help="V1 shared core count (32 for V1, 0 for V2)")
    for op in ("dispatch", "combine", "reduce"):
        comm.add_argument(f"--{op}-num-sms", type=int, default=getattr(Config, f"{op}_num_sms"), help=f"V2 {op} cores")
    comm.add_argument("--compute-vector-cores", type=int, help="Compute stream vector cores, zero for uncapped control")

    sampling = parser.add_argument_group("Sampling, accuracy and attention replay")
    for key in (
        "warmup",
        "iterations",
        "repeats",
        "profile_iterations",
        "attention_tokens",
        "attention_heads",
        "attention_head_dim",
    ):
        sampling.add_argument(
            "--" + key.replace("_", "-"), type=int, default=getattr(Config, key), help=key.replace("_", " ")
        )
    sampling.add_argument("--precision-rtol", type=float, default=Config.precision_rtol, help="Relative tolerance")
    sampling.add_argument("--precision-atol", type=float, default=Config.precision_atol, help="Serial RMS multiplier")
    parser.add_argument(
        "--case", choices=CASES, default="layer", help="Run the layer, dispatch replay or both in order"
    )
    parser.add_argument("--execute", action="store_true", help="Run on an allocated EP4/EP16 NPU group")
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--out", type=Path, help="New run directory inside --workspace")
    args = parser.parse_args(argv)
    if args.num_sms is None:
        args.num_sms = Config.num_sms if args.api == "v1_global_clos" else 0
    try:
        config = Config(**{field.name: getattr(args, field.name) for field in fields(Config)})
    except ValueError as exc:
        parser.error(str(exc))
    if not args.execute:
        print(json.dumps(build_test_plan(config, args.case), indent=2))
        return
    if args.out is None:
        parser.error("--out is required with --execute")
    workspace = args.workspace.resolve()
    out = (workspace / args.out).resolve()
    if not out.is_relative_to(workspace):
        parser.error("Output must stay inside --workspace")
    run_benchmark(config, out, case=args.case)


def run_benchmark(config, out, *, case="layer"):
    if RUNTIME_ERROR is not None:
        raise RuntimeError(f"Missing runtime module for --execute: {RUNTIME_ERROR.name}") from RUNTIME_ERROR
    rank = int(os.environ.get("RANK", -1))
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", config.ep))
    if (
        int(os.environ.get("WORLD_SIZE", 0)) != config.ep
        or not 0 <= rank < config.ep
        or not 0 <= local_rank < local_size
    ):
        raise ValueError("Use torchrun with WORLD_SIZE equal to configured EP and valid rank settings")
    torch.set_num_threads(1)
    torch.npu.set_device(local_rank)
    if not torch.npu.is_available() or torch.npu.device_count() != local_size:
        raise RuntimeError("Visible NPUs must match LOCAL_WORLD_SIZE and be usable")

    dest = out / f"rank{rank}"
    if dest.exists() or (out / "summary.json").exists():
        raise ValueError("Output already exists, choose a new --out directory")
    dest.mkdir(parents=True, exist_ok=False)
    report = dict(
        rank=rank,
        case=case,
        config=asdict(config),
        precision_passed=False,
        destroyed=False,
        trials=[],
        windows={},
    )
    group_created = False
    try:
        report["environment"] = collect_environment(local_rank)
        dist.init_process_group("gloo", timeout=timedelta(seconds=180))
        group_created = True
        with compute_stream_limit(config.compute_vector_cores) as limits:
            if limits is not None:
                report["compute_stream_limit"] = limits
            adapter = DeepEPAdapter(config, dist.group.WORLD, deep_ep)
            try:
                with torch.no_grad():
                    run_measurements(config, adapter, report, dest)
                torch.npu.synchronize()
                dist.barrier()
            finally:
                adapter.destroy()
                report["destroyed"] = True

        write_json(dest / "report.json", report)
        reports = [None] * config.ep if rank == 0 else None
        dist.gather_object(report, reports, dst=0)
        if rank == 0:
            summary = summarize_results(reports)
            write_json(out / "summary.json", summary)
            print(json.dumps({**summary.get("overlap_benefit", {}), **summary["window_summary"]}, indent=2), flush=True)
        dist.barrier()
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        write_json(dest / "report.json", report)
        raise
    finally:
        if group_created:
            dist.destroy_process_group()


def run_measurements(config, adapter, report, dest):
    cases = selected_cases(report["case"])
    rank = report["rank"]
    workloads = {}
    if "layer" in cases:
        workloads["layer"] = MoELayer(config, adapter, rank)
    if "recompute_dispatch" in cases:
        data = workloads["layer"].data if "layer" in workloads else initialize_dispatch_inputs(config, rank)
        workloads["recompute_dispatch"] = RecomputeDispatch(config, adapter, data)

    validate_schedules(config, workloads)
    report["precision_passed"] = True
    report["communication_core_counts"] = adapter.core_counts
    for case, workload in workloads.items():
        if case == "recompute_dispatch":
            report["windows"][case] = {mode: [] for mode in REPLAY_MODES}
        for repeat in range(config.repeats):
            for mode in measurement_order(case, repeat):
                for _ in range(config.warmup):
                    run_iteration(case, workload, mode)
                samples = [run_iteration(case, workload, mode) for _ in range(config.iterations)]
                if case == "layer":
                    report["trials"].append(dict(mode=mode, repeat=repeat, samples=samples))
                else:
                    report["windows"][case][mode].append(samples)
            write_json(dest / "report.json", report)

    # Profile after every case has finished collecting latency samples.
    if config.profile_iterations:
        for case, workload in workloads.items():
            profile_workload(config, case, workload, dest)


def measurement_order(case, repeat):
    """Alternate layer schedules and rotate replay controls to vary execution order."""
    modes = tuple(LAYER_MODES) if case == "layer" else REPLAY_MODES
    if case == "recompute_dispatch":
        offset = repeat % len(modes)
        modes = modes[offset:] + modes[:offset]
    return modes[::-1] if repeat % 2 else modes


def run_iteration(case, workload, mode, *, timed=True):
    """Prepare all ranks outside the timer. Return timings or the outputs to validate."""
    if case == "layer":
        workload.reset_expert_gradients()
    torch.npu.synchronize()
    dist.barrier()
    if case == "layer":
        outputs, times = workload.forward_backward(parallel=LAYER_MODES[mode], timed=timed)
        return times if timed else outputs
    with torch.profiler.record_function(f"moe/window/{case}/{mode}"):
        result = workload.run(mode, timed=timed)
    if not timed:
        torch.npu.synchronize()
    return result


def validate_schedules(config, workloads):
    for case, workload in workloads.items():
        mode = "parallel" if case == "layer" else "overlap"
        names = LAYER_OUTPUTS if case == "layer" else REPLAY_OUTPUTS
        serial = run_iteration(case, workload, "serial", timed=False)
        # The next layer iteration clears the gradient buffers returned by the first.
        serial = {name: tensor.clone() for name, tensor in serial.items()}
        parallel = run_iteration(case, workload, mode, timed=False)
        compare_outputs(serial, parallel, config, names)
        del serial, parallel


def profile_workload(config, case, workload, dest):
    modes = tuple(LAYER_MODES) if case == "layer" else ("serial", "overlap")
    if case == "recompute_dispatch" and config.compute_vector_cores is not None:
        modes = ("compute_only", *modes)
    profiler = torch_npu.profiler
    for mode in modes:
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            record_shapes=True,
            on_trace_ready=profiler.tensorboard_trace_handler(str(dest / f"profile_{case}_{mode}")),
            experimental_config=profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1),
        ) as prof:
            for _ in range(config.profile_iterations):
                run_iteration(case, workload, mode)
                prof.step()


@contextmanager
def compute_stream_limit(requested):
    """None keeps the current stream. Zero runs the uncapped control on a fresh stream."""
    if requested is None:
        yield None
        return

    npu = torch_npu.npu
    # The eager stream-limit API requires public tensor formats. Restore the
    # process setting after both the capped run and its uncapped control.
    initial_format = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    if initial_format not in (b"enable", b"disable"):
        raise RuntimeError(f"Unknown ALLOW_INTERNAL_FORMAT setting: {initial_format!r}")
    with ExitStack() as scope:
        if initial_format == b"enable":
            npu.config.allow_internal_format = False
            scope.callback(setattr, npu.config, "allow_internal_format", True)
        stream = npu.Stream()
        scope.enter_context(npu.stream(stream))
        initial = dict(npu.get_stream_limit(stream))
        if requested > initial["vector_core_num"]:
            raise ValueError(f"Requested {requested} vector cores; available: {initial}")
        effective = initial
        if requested:
            scope.callback(npu.reset_stream_limit, stream)
            npu.set_stream_limit(stream, vector_num=requested)
            effective = dict(npu.get_stream_limit(stream))
            if effective != {**initial, "vector_core_num": requested}:
                raise RuntimeError(f"Unexpected compute stream limits after requesting {requested}: {effective}")
        yield dict(requested=requested, initial=initial, effective=effective, stream_id=stream.stream_id)


def collect_environment(local_rank):
    return dict(
        torch=torch.__version__,
        torch_npu=getattr(torch_npu, "__version__", "unknown"),
        device=torch.npu.get_device_name(local_rank),
        deepep_path=str(Path(deep_ep.__file__).resolve().parent),
    )


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def aggregate_latency(rank_repeats, config, metric=None):
    """For each aligned iteration, take the slowest rank before averaging by repeat."""
    if any(len(rows) != config["repeats"] for rows in rank_repeats):
        raise ValueError("Wrong repetition count")
    means, values = [], []
    for rows in zip(*rank_repeats):
        if metric is not None:
            rows = [[sample[metric] for sample in row] for row in rows]
        maximums, _ = aggregate_samples(rows, config["ep"], config["iterations"])
        means.append(statistics.mean(maximums))
        values.extend(maximums)
    return dict(
        mean=statistics.mean(values),
        median=statistics.median(values),
        stdev=statistics.stdev(values),
        n=len(values),
        repeat_means=means,
    )


def calculate_latency_reduction(serial, parallel):
    """Give each pair of repeat means equal weight."""
    if len(serial) != len(parallel) or len(serial) < 2:
        raise ValueError("Need at least two paired repeats")
    if any(not math.isfinite(v) or v <= 0 for row in (serial, parallel) for v in row):
        raise ValueError("Timing samples must be finite and positive")
    gains = [100 * (s - p) / s for s, p in zip(serial, parallel)]
    return dict(
        benefit_percent=statistics.mean(gains),
        repeat_benefit_percent=gains,
        stdev_percentage_points=statistics.stdev(gains),
        repeats=len(gains),
    )


def summarize_recompute_dispatch(reports, config):
    windows = [report["windows"]["recompute_dispatch"] for report in reports]
    if any(window.keys() != set(REPLAY_MODES) for window in windows):
        raise ValueError("Expected all four recompute_dispatch controls")
    controls = {mode: aggregate_latency([window[mode] for window in windows], config) for mode in REPLAY_MODES}
    return dict(
        controls=controls,
        overlap_benefit=calculate_latency_reduction(
            controls["serial"]["repeat_means"], controls["overlap"]["repeat_means"]
        ),
    )


def validate_reports(reports):
    first = reports[0]
    config = first["config"]
    ep = config["ep"]
    if ep not in (4, 16) or len(reports) != ep or {r["rank"] for r in reports} != set(range(ep)):
        raise ValueError("Expected exactly one report per rank")
    cases = selected_cases(first["case"])
    expected_windows = set(cases) - {"layer"}
    requested = config["compute_vector_cores"]
    for report in reports:
        if report["config"] != config or report["case"] != first["case"]:
            raise ValueError("Rank configuration or case mismatch")
        if not report["precision_passed"] or not report["destroyed"]:
            raise ValueError("Schedule checks or buffer cleanup failed")
        for key in ("torch", "torch_npu"):
            if report["environment"][key] != first["environment"][key]:
                raise ValueError(f"Rank implementation mismatch: {key}")
        if set(report["windows"]) != expected_windows or bool(report["trials"]) != ("layer" in cases):
            raise ValueError("Reported workloads do not match selected case")
        if requested is not None:
            policy = report["compute_stream_limit"]
            expected = dict(policy["initial"])
            if requested:
                expected["vector_core_num"] = requested
            if (
                policy["requested"] != requested
                or policy["effective"] != expected
                or expected != first["compute_stream_limit"]["effective"]
            ):
                raise ValueError("Compute stream limits differ from configuration or between ranks")


def summarize_results(reports):
    if not reports:
        raise ValueError("Rank reports are required")
    validate_reports(reports)
    first = reports[0]
    config = first["config"]
    ep = config["ep"]
    summary = dict(
        config=config,
        case=first["case"],
        precision_passed=True,
        environment=first["environment"],
        units="us",
        window_summary={},
    )
    if config["compute_vector_cores"] is not None:
        policy = first["compute_stream_limit"]
        summary["compute_stream_limit"] = dict(requested=policy["requested"], effective=policy["effective"])
    if first["case"] in ("recompute_dispatch", "all"):
        summary["window_summary"]["recompute_dispatch"] = summarize_recompute_dispatch(reports, config)
    if first["case"] == "recompute_dispatch":
        summary["scope"] = f"real_NPU_EP{ep}_MoE_window_recompute_dispatch"
        return summary

    # Layer modes alternate order, so pair by repeat ID rather than list position.
    repeats = range(config["repeats"])
    expected = {(mode, rep) for mode in LAYER_MODES for rep in repeats}
    rank_trials = []
    for report in reports:
        trials = report["trials"]
        indexed = {(trial["mode"], trial["repeat"]): trial["samples"] for trial in trials}
        if indexed.keys() != expected or len(indexed) != len(trials):
            raise ValueError("Missing or duplicate layer mode/repeat")
        rank_trials.append(indexed)
    modes = {}
    for mode in LAYER_MODES:
        rows = [[trials[mode, rep] for rep in repeats] for trials in rank_trials]
        modes[mode] = {metric: aggregate_latency(rows, config, metric) for metric in LAYER_METRICS}
    benefits = {
        metric: calculate_latency_reduction(
            modes["serial"][metric]["repeat_means"], modes["parallel"][metric]["repeat_means"]
        )
        for metric in LAYER_METRICS
    }
    summary.update(scope=f"real_NPU_EP{ep}_single_MoE_layer", modes=modes, overlap_benefit={"parallel": benefits})
    return summary


if __name__ == "__main__":
    main()
