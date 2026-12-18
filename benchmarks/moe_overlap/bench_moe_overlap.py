"""Benchmark a single DeepEP MoE layer, isolated dispatch with attention replay, or both."""

import argparse
from contextlib import ExitStack, contextmanager
import datetime
import hashlib
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import platform
import statistics as st
import subprocess
import sys

# Keep report aggregation usable on a host without the device runtime.
from .._utils import aggregate_samples
from .config import (
    CASES,
    CONTROLS,
    DIAGNOSTICS,
    LAYER_METRICS,
    LAYER_MODES,
    REPLAY_OUTPUTS,
    WINDOWS,
    build_test_plan,
    layer_scope,
    load_config,
    selected_cases,
)

CONFIG_DIR = Path(__file__).parent / "configs"
PRESETS = {path.stem: path for path in CONFIG_DIR.glob("*.json")}
DEFAULT_WORKSPACE = Path(__file__).resolve().parents[2] / "benchmark-runs" / "moe-overlap"


def paired_latency_comparison(serial, parallel):
    """Compute the reduction within each repeat before averaging percentages."""
    if len(serial) != len(parallel) or len(serial) < 2:
        raise ValueError("Need at least two paired repeats")
    if any(not math.isfinite(v) or v <= 0 for row in (serial, parallel) for v in row):
        raise ValueError("Timing samples must be finite and positive")
    gains = [100 * (s - p) / s for s, p in zip(serial, parallel)]
    return dict(
        benefit_percent=st.mean(gains),
        repeat_benefit_percent=gains,
        stdev_percentage_points=st.stdev(gains),
        independent_repeats=len(gains),
    )


def _repeat_stats(rank_repeats, config, metric=None):
    """Reduce aligned [rank][repeat][iteration] samples before computing repeat means."""
    if any(len(repeats) != config["repeats"] for repeats in rank_repeats):
        raise ValueError("Wrong repetition count")
    means, values = [], []
    for rows in zip(*rank_repeats):
        if metric is not None:
            rows = [[sample[metric] for sample in row] for row in rows]
        maximums, _ = aggregate_samples(rows, config["ep"], config["iterations"])
        means.append(st.mean(maximums))
        values.extend(maximums)
    return dict(
        mean=st.mean(values),
        median=st.median(values),
        stdev=st.stdev(values),
        n=len(values),
        repeat_means=means,
    )


def window_summary(reports, case, config):
    controls = {
        control: _repeat_stats([report["windows"][case][control] for report in reports], config) for control in CONTROLS
    }
    return dict(
        controls=controls,
        overlap_benefit=paired_latency_comparison(
            controls["serial"]["repeat_means"], controls["overlap"]["repeat_means"]
        ),
        benefit_kind="measured_window_time_reduction_not_temporal_overlap",
        scenario=WINDOWS[case],
    )


def summarize(reports):
    if not reports:
        raise ValueError("Rank reports are required")
    first = reports[0]
    config = first["config"]
    ep = config["ep"]
    if ep not in (4, 16) or len(reports) != ep or {r["rank"] for r in reports} != set(range(ep)):
        raise ValueError("Exactly the configured EP group's rank reports are required")
    case = first["case"]
    windows = tuple(name for name in selected_cases(case) if name in DIAGNOSTICS)
    expected_windows = set(windows)
    requested = config.get("compute_vector_cores")
    limits = first["compute_stream_limit"]["effective"] if requested is not None else None
    for report in reports:
        if report["config"] != config or not report["precision_passed"] or not report["destroyed"]:
            raise ValueError("Configuration/precision/lifecycle mismatch")
        for key in ("torch", "torch_npu", "benchmark_sha256", "deepep_artifact_sha256"):
            if report["environment"].get(key) != first["environment"].get(key):
                raise ValueError("Rank implementation mismatch: " + key)
        if report["case"] != case:
            raise ValueError("Rank case mismatch")
        if case in DIAGNOSTICS and report.get("trials"):
            raise ValueError("Unexpected layer samples in an isolated diagnostic")
        if set(report["windows"]) != expected_windows or set(report.get("window_cases", windows)) != expected_windows:
            raise ValueError("Incomplete window reports")
        if requested is not None:
            policy = report["compute_stream_limit"]
            expected = dict(policy["initial"])
            if requested:
                expected["vector_core_num"] = requested
            if policy["requested"] != requested or policy["effective"] != expected or expected != limits:
                raise ValueError("Compute stream limits differ from configuration or between ranks")

    summary = dict(
        config=config,
        precision_passed=True,
        environment=first["environment"],
        rank_environments=[report["environment"] for report in reports],
        units="us",
        method="per-sample slowest rank, mean paired percentage reduction across repeats",
        window_summary={name: window_summary(reports, name, config) for name in windows},
    )
    if requested is not None:
        summary["compute_stream_limit"] = dict(requested=requested, effective=limits)
    if case in DIAGNOSTICS:
        summary["scope"] = f"real_NPU_EP{ep}_MoE_window_{case}"
        return summary

    # Modes run in alternating order, so align them by repeat ID before pairing.
    repeats = range(config["repeats"])
    expected_trials = {(mode, rep) for mode in LAYER_MODES for rep in repeats}
    rank_trials = []
    for report in reports:
        trials = report["trials"]
        indexed = {(trial["mode"], trial["repeat"]): trial["samples"] for trial in trials}
        if indexed.keys() != expected_trials or len(indexed) != len(trials):
            raise ValueError("Missing/duplicate mode/repeat")
        rank_trials.append(indexed)
    modes = {}
    for mode in LAYER_MODES:
        rank_repeats = [[trials[mode, rep] for rep in repeats] for trials in rank_trials]
        modes[mode] = {metric: _repeat_stats(rank_repeats, config, metric) for metric in LAYER_METRICS}
    benefits = {
        metric: paired_latency_comparison(
            modes["serial"][metric]["repeat_means"], modes["parallel"][metric]["repeat_means"]
        )
        for metric in LAYER_METRICS
    }
    return dict(
        scope=layer_scope(ep),
        **summary,
        modes=modes,
        overlap_benefit={"parallel": benefits},
        benefit_kind="measured_layer_or_window_time_reduction_not_temporal_overlap",
    )


@contextmanager
def compute_stream_limit(requested):
    """None keeps the current stream. Zero runs the uncapped control on a fresh stream."""
    if requested is None:
        yield None
        return

    import torch_npu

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


def collect_environment_fingerprint():
    import deep_ep
    import torch
    import torch_npu

    root = Path(deep_ep.__file__).resolve().parent
    files = {root / "__init__.py", root / "buffer.py", *root.rglob("*.so")}
    distribution_version = None
    # Native extensions may live in sibling ascend_deepep, not deep_ep.
    try:
        distribution = md.distribution("ascend-deepep")
        distribution_version = distribution.version
        for item in distribution.files or ():
            if str(item).endswith(".so"):
                files.add(Path(distribution.locate_file(item)).resolve())
    except md.PackageNotFoundError:
        pass
    hashes = {}
    for path in sorted(files):
        if not path.is_file():
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        key = (
            str(path.relative_to(root))
            if path.is_relative_to(root)
            else "distribution/" + str(path.relative_to(root.parent))
            if path.is_relative_to(root.parent)
            else str(path)
        )
        hashes[key] = digest.hexdigest()
    revision = None
    for path in root.parents:
        if (path / ".git").exists():
            result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
            revision = result.stdout.strip() if result.returncode == 0 else None
            break

    def read(path):
        try:
            return Path(path).read_text()
        except OSError:
            return None

    cann = read("/usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/ascend_toolkit_install.info")
    code = hashlib.sha256()
    benchmark = Path(__file__).parent
    for path in sorted(benchmark.glob("*.py"), key=lambda path: path.name):
        code.update(path.name.encode() + path.read_bytes())
    return dict(
        torch=torch.__version__,
        torch_npu=getattr(torch_npu, "__version__", "unknown"),
        python=sys.version.split()[0],
        platform=platform.platform(),
        device_names=[torch.npu.get_device_name(i) for i in range(torch.npu.device_count())],
        visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        driver=read("/usr/local/Ascend/driver/version.info"),
        cann=cann,
        task_queue=os.environ.get("TASK_QUEUE_ENABLE"),
        cpu_affinity=os.environ.get("CPU_AFFINITY_CONF"),
        deepep_path=str(root),
        deepep_git_revision=revision,
        deepep_artifact_sha256=hashes,
        deepep_distribution_version=distribution_version,
        benchmark_sha256=code.hexdigest(),
    )


def _check_schedules(config, layer, replay, report, prepare_iteration):
    import torch

    from .layer import check_schedule_outputs

    checks = []
    if layer is not None:
        prepare_iteration("layer")
        serial, _ = layer.forward_backward(parallel=False)
        # Resetting the layer clears the returned gradient buffers in place.
        serial = {name: tensor.clone() for name, tensor in serial.items()}
        prepare_iteration("layer")
        parallel, _ = layer.forward_backward(parallel=True)
        check_schedule_outputs(serial, parallel, config)
        del serial, parallel
        checks.append("serial vs parallel on all six layer outputs with frozen gates")

    if replay is not None:
        report["attention_proxy"] = dict(
            tokens=min(config.tokens, config.attention_tokens),
            heads=config.attention_heads,
            head_dim=config.attention_head_dim,
            implementation="eager_causal_QKV_softmax_output_projection",
            matches_profile_MLA=False,
        )
        prepare_iteration("recompute_dispatch")
        serial = replay.run("serial", timed=False)
        torch.npu.synchronize()
        serial = {name: tensor.clone() for name, tensor in serial.items()}
        prepare_iteration("recompute_dispatch")
        overlap = replay.run("overlap", timed=False)
        torch.npu.synchronize()
        check_schedule_outputs(serial, overlap, config, names=REPLAY_OUTPUTS)
        checks.append("serial vs overlap on dispatch round-trip and attention outputs")

    report["window_precision_checked"] = report["window_cases"]
    report["precision_passed"] = True
    report["precision_scope"] = " and ".join(checks)


def _measure(config, adapter, report, dest, save_rank_report):
    import torch
    import torch.distributed as dist
    import torch_npu

    from .layer import MoELayer, RecomputeDispatch
    from .model import initialize_dispatch_inputs

    cases = selected_cases(report["case"])
    rank = report["rank"]
    layer = MoELayer(config, adapter, rank) if "layer" in cases else None
    replay = None
    if "recompute_dispatch" in cases:
        # Reuse layer inputs when available. An isolated replay needs no expert weights or gradients.
        data = layer.data if layer is not None else initialize_dispatch_inputs(config, rank)
        replay = RecomputeDispatch(config, adapter, data)

    def prepare_iteration(case):
        if case == "layer":
            layer.reset_expert_gradients()
        torch.npu.synchronize()
        dist.barrier()

    _check_schedules(config, layer, replay, report, prepare_iteration)
    report["communication_core_counts"] = adapter.core_counts
    save_rank_report()

    def sample(case, mode):
        prepare_iteration(case)
        if case == "layer":
            _, timing = layer.forward_backward(parallel=LAYER_MODES[mode], timed=True)
            return timing
        with torch.profiler.record_function(f"moe/window/{case}/{mode}"):
            return replay.run(mode)

    for case in cases:
        if case != "layer":
            report["windows"][case] = {control: [] for control in CONTROLS}
        for rep in range(config.repeats):
            modes = list(LAYER_MODES) if case == "layer" else list(CONTROLS)
            if case != "layer":
                offset = rep % len(modes)
                modes = modes[offset:] + modes[:offset]
            if rep % 2:
                modes.reverse()
            for mode in modes:
                for _ in range(config.warmup):
                    sample(case, mode)
                samples = [sample(case, mode) for _ in range(config.iterations)]
                if case == "layer":
                    report["trials"].append(dict(mode=mode, repeat=rep, samples=samples))
                else:
                    report["windows"][case][mode].append(samples)
                save_rank_report()

    if not config.profile_iterations:
        return
    # Profile separately after collecting all latency samples.
    for case in cases:
        modes = tuple(LAYER_MODES) if case == "layer" else ("serial", "overlap")
        if config.compute_vector_cores is not None and case in DIAGNOSTICS:
            modes = ("compute_only", *modes)
        for mode in modes:
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                record_shapes=True,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(dest / f"profile_{case}_{mode}")),
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1
                ),
            ) as prof:
                for _ in range(config.profile_iterations):
                    sample(case, mode)
                    prof.step()


def run_benchmark(config, out, *, case="layer"):
    import deep_ep
    import torch
    import torch.distributed as dist
    import torch_npu

    from .adapters import DeepEPAdapter

    config.validate()
    window_cases = [name for name in selected_cases(case) if name in DIAGNOSTICS]
    rank = int(os.environ.get("RANK", "-1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", config.ep))
    if (
        int(os.environ.get("WORLD_SIZE", 0)) != config.ep
        or not 0 <= local_rank < local_world_size
        or not 0 <= rank < config.ep
    ):
        raise ValueError("Use torchrun with WORLD_SIZE equal to configured EP and valid local rank")
    torch.set_num_threads(1)
    npu = torch_npu.npu
    npu.set_device(local_rank)
    if npu.device_count() != local_world_size or not npu.is_available():
        raise RuntimeError("Visible NPUs must match LOCAL_WORLD_SIZE and be usable")
    dest = out / f"rank{rank}"
    dest.mkdir(parents=True, exist_ok=False)
    adapter = None
    process_group_initialized = False
    resources = ExitStack()
    report = dict(
        rank=rank,
        world_size=config.ep,
        config=config.dictionary(),
        precision_passed=False,
        destroyed=False,
        trials=[],
        windows={},
        case=case,
        scope=f"real_NPU_EP{config.ep}_MoE_window_" + case if case in DIAGNOSTICS else layer_scope(config.ep),
        window_cases=window_cases,
        scenarios={key: WINDOWS[key] for key in window_cases},
    )

    def save_rank_report():
        (dest / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    try:
        report["environment"] = collect_environment_fingerprint()
        save_rank_report()
        dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=180))
        process_group_initialized = True
        stream_policy = resources.enter_context(compute_stream_limit(config.compute_vector_cores))
        if stream_policy is not None:
            report["compute_stream_limit"] = stream_policy
            save_rank_report()
        adapter = DeepEPAdapter(config, dist.group.WORLD, deep_ep)
        report["resolved_buffer_class"] = type(adapter.buffer).__module__ + "." + type(adapter.buffer).__name__
        with torch.no_grad():
            _measure(config, adapter, report, dest, save_rank_report)
        npu.synchronize()
        dist.barrier()
        adapter.destroy()
        report["destroyed"] = True
        save_rank_report()
        gathered_reports = [None] * config.ep
        dist.all_gather_object(gathered_reports, report)
        if rank == 0:
            result = summarize(gathered_reports)
            (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
            benefits = {**result.get("overlap_benefit", {}), **result["window_summary"]}
            print(json.dumps(benefits, ensure_ascii=False, indent=2), flush=True)
        dist.barrier()
    except Exception as exc:
        report["error"] = dict(type=type(exc).__name__, message=str(exc))
        save_rank_report()
        raise
    finally:
        if adapter is not None and not report["destroyed"]:
            # Device failure may require torchrun to terminate peers; retain first error.
            try:
                adapter.destroy()
            except Exception:
                pass
        try:
            resources.close()
        finally:
            if process_group_initialized:
                dist.destroy_process_group()


def output_path(workspace, requested):
    """Allow ranks to create separate output directories for the same launch."""
    out = (workspace / requested).resolve()
    if not out.is_relative_to(workspace):
        raise ValueError("Output must stay inside --workspace")
    if (out / f"rank{os.environ.get('RANK', '-1')}").exists() or (out / "summary.json").exists():
        raise ValueError("Output already exists; choose a new --out directory")
    return out


def runtime_environment(workspace):
    sys.dont_write_bytecode = True
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TORCH_EXTENSIONS_DIR"] = str(workspace / "cache" / "extensions")
    os.environ["XDG_CACHE_HOME"] = str(workspace / "cache")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, help="Path to a benchmark JSON file")
    source.add_argument("--preset", choices=sorted(PRESETS), default="v1_ep4_smoke")
    parser.add_argument(
        "--case",
        choices=CASES,
        default="layer",
        help="Run the layer only (default), isolated recompute_dispatch, or the layer followed by the diagnostic (all)",
    )
    parser.add_argument("--execute", action="store_true", help="Run on an allocated EP4/EP16 NPU group")
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--out", type=Path, help="New run directory inside --workspace")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config or PRESETS[args.preset])
        if not args.execute:
            print(json.dumps(build_test_plan(config, args.case), indent=2))
            return
        if args.out is None:
            parser.error("--out is required with --execute")
        workspace = args.workspace.resolve()
        out = output_path(workspace, args.out)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    # Planning works without Torch. Set cache and thread options before loading the NPU runtime.
    runtime_environment(workspace)
    run_benchmark(config, out, case=args.case)


if __name__ == "__main__":
    main()
