"""Hardware execution. No remote access, installation, or device selection automation."""

from contextlib import ExitStack
import datetime
from functools import partial
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import deep_ep
import torch
import torch_npu
import torch.distributed as dist

try:
    from pointer_gmm import npu_grouped_matmul_add_ptr_
except ImportError:
    npu_grouped_matmul_add_ptr_ = None

from .adapters import DeepEPAdapter
from .analysis.metrics import summarize, compare_benchmark_regression
from .environment import compute_stream_limit
from .layer import MoELayer
from .scenarios import DIAGNOSTICS, WINDOWS, CONTROLS, LAYER_MODES, layer_scope
from .validation.local_cpu_check import run_local_cpu_check
from .validation.sampled_moe_reference import compare_sampled_moe_results, compute_sampled_moe_reference


SOURCE_TOLERANCE = dict(rtol=0.06, atol=0.002)


def check_sampled_wgrad(layer, wgrad_ctx, expert_counts):
    x, dpre_activation, activation_output, dz = wgrad_ctx
    offset = 0
    for expert_id, token_count in enumerate(expert_counts.cpu().tolist()):
        if expert_id in {0, len(expert_counts) // 2, len(expert_counts) - 1}:
            for lhs, rhs, target in [(x, dpre_activation, layer.expert_dw1), (activation_output, dz, layer.expert_dw2)]:
                expected_gradient = (
                    lhs[offset : offset + token_count, :4].cpu().float().t()
                    @ rhs[offset : offset + token_count, :4].cpu().float()
                )
                if layer.config.wgrad_backend == "gmm_add":
                    expected_gradient = expected_gradient.bfloat16().float()
                torch.testing.assert_close(target[expert_id, :4, :4].cpu(), expected_gradient, rtol=0.04, atol=0.002)
        offset += token_count


def collect_environment_fingerprint():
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
    sources = (
        path.relative_to(benchmark).as_posix()
        for directory in (benchmark, benchmark / "validation", benchmark / "analysis")
        for path in directory.glob("*.py")
    )
    for name in sorted(sources):
        code.update(name.encode() + (benchmark / name).read_bytes())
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


def run_benchmark(config, out, margin=0, *, baseline=None, case="layer", reference=None):
    config.validate()
    window_cases = list(DIAGNOSTICS) if case == "all" else [case] if case in DIAGNOSTICS else []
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
    torch.npu.set_device(local_rank)
    if torch.npu.device_count() != local_world_size or not torch.npu.is_available():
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
        reported_overlap_reference=reference,
        scenarios={key: WINDOWS[key] for key in window_cases},
    )

    def save_rank_report():
        (dest / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    try:
        report["environment"] = collect_environment_fingerprint()
        save_rank_report()
        dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=180))
        process_group_initialized = True
        stream_policy = resources.enter_context(compute_stream_limit(torch_npu, config.compute_vector_cores))
        if stream_policy is not None:
            report["compute_stream_limit"] = stream_policy
            save_rank_report()
        pointer = npu_grouped_matmul_add_ptr_ if config.wgrad_backend == "pointer" else None
        if config.wgrad_backend == "pointer" and not callable(pointer):
            raise RuntimeError("pointer_gmm explicitly requested but unavailable")
        adapter = DeepEPAdapter(config, dist.group.WORLD, deep_ep)
        report["resolved_buffer_class"] = type(adapter.buffer).__module__ + "." + type(adapter.buffer).__name__
        layer = MoELayer(config, adapter, rank, ops=torch_npu, pointer=pointer)
        report["cpu_oracle"] = run_local_cpu_check(config)
        sampled_reference_outputs = compute_sampled_moe_reference(layer, rank)
        fp32_reference_outputs = (
            sampled_reference_outputs
            if config.source_reference_dtype == "fp32"
            else compute_sampled_moe_reference(layer, rank, "fp32")
        )

        def prepare_iteration():
            layer.reset_expert_gradients()
            torch.npu.synchronize()
            dist.barrier()

        def prepare_case(window_case):
            # Fixture creation is excluded from every measured/profiler window.
            prepare_iteration()
            layer.prepare_windows([window_case])
            torch.npu.synchronize()
            dist.barrier()

        precision_reference = None
        with torch.no_grad():
            for mode, parallel in LAYER_MODES.items():
                prepare_iteration()
                actual, _ = layer.forward_backward(
                    parallel=parallel,
                    check_wgrad=partial(check_sampled_wgrad, layer) if precision_reference is None else None,
                )
                if precision_reference is None:
                    precision_reference = {output_name: tensor.clone() for output_name, tensor in actual.items()}
                    report["communication_core_counts"] = adapter.core_counts
                    report["source_reference"] = dict(dtype=config.source_reference_dtype, **SOURCE_TOLERANCE)
                    report["source_reference_diagnostic"] = compare_sampled_moe_results(
                        actual, sampled_reference_outputs
                    )
                    report["fp32_reference_diagnostic"] = compare_sampled_moe_results(actual, fp32_reference_outputs)
                    report["fp32_reference_diagnostic"]["gating"] = config.source_reference_dtype == "fp32"
                    save_rank_report()
                    for token, y, dx in sampled_reference_outputs:
                        torch.testing.assert_close(actual["Y"][token].cpu().float(), y, **SOURCE_TOLERANCE)
                        torch.testing.assert_close(actual["dX"][token].cpu().float(), dx, **SOURCE_TOLERANCE)
                for key in precision_reference:
                    torch.testing.assert_close(
                        actual[key], precision_reference[key], rtol=config.precision_rtol, atol=config.precision_atol
                    )
                    if not bool(torch.isfinite(actual[key]).all().item()):
                        raise RuntimeError("Nonfinite " + key)
            del precision_reference
            layer.prepare_windows(window_cases)
            if "recompute_dispatch" in window_cases:
                report["attention_proxy"] = dict(
                    tokens=min(config.tokens, config.attention_tokens),
                    heads=config.attention_heads,
                    head_dim=config.attention_head_dim,
                    implementation="eager_causal_QKV_softmax_output_projection",
                    matches_profile_MLA=False,
                )
            del actual

            def snapshot(value):
                if isinstance(value, torch.Tensor):
                    return value.clone()
                if isinstance(value, tuple):
                    return tuple(snapshot(item) for item in value)
                if isinstance(value, dict):
                    return {key: snapshot(item) for key, item in value.items()}
                return value

            for window_case in window_cases:
                prepare_case(window_case)
                expected = None
                for control in ("serial", "overlap"):
                    prepare_iteration()
                    checked = layer.run_diagnostic_window(window_case, control, timed=False)
                    torch.npu.synchronize()
                    torch.testing.assert_close(
                        checked["communication_output"],
                        layer.data["x"],
                        rtol=config.precision_rtol,
                        atol=config.precision_atol,
                    )
                    if expected is None:
                        expected = snapshot(checked)
                    torch.testing.assert_close(
                        checked, expected, rtol=config.precision_rtol, atol=config.precision_atol
                    )
            report["window_precision_checked"] = window_cases
            report["precision_passed"] = True
            report["precision_scope"] = (
                "independent tiny CPU autograd; sampled source Y/dX using "
                + config.source_reference_dtype
                + " operator arithmetic; sampled local dW; all six outputs cross-mode; frozen gates"
            )
            save_rank_report()
            for rep in range(config.repeats if case in ("all", "layer") else 0):
                modes = list(LAYER_MODES)
                if rep % 2:
                    modes.reverse()
                for mode in modes:
                    parallel = LAYER_MODES[mode]
                    for _ in range(config.warmup):
                        prepare_iteration()
                        layer.forward_backward(parallel=parallel, timed=True)
                    samples = []
                    for _ in range(config.iterations):
                        prepare_iteration()
                        _, timing = layer.forward_backward(parallel=parallel, timed=True)
                        samples.append(timing)
                    report["trials"].append(dict(mode=mode, repeat=rep, samples=samples))
                    save_rank_report()
            for window_case in window_cases:
                prepare_case(window_case)
                report["windows"][window_case] = {control: [] for control in CONTROLS}
                for rep in range(config.repeats):
                    controls = list(CONTROLS)
                    controls = controls[rep % 4 :] + controls[: rep % 4]
                    if rep % 2:
                        controls.reverse()
                    for control in controls:
                        for _ in range(config.warmup):
                            prepare_iteration()
                            layer.run_diagnostic_window(window_case, control)
                        values = []
                        for _ in range(config.iterations):
                            prepare_iteration()
                            with torch.profiler.record_function(f"moe/window/{window_case}/{control}"):
                                values.append(layer.run_diagnostic_window(window_case, control))
                        report["windows"][window_case][control].append(values)
                    save_rank_report()
            if config.profile_iterations:
                profile_cases = ["layer", *window_cases] if case == "all" else [case]
                for profile_case in profile_cases:
                    if profile_case in DIAGNOSTICS:
                        prepare_case(profile_case)
                    modes = ("serial", "overlap") if profile_case in DIAGNOSTICS else tuple(LAYER_MODES)
                    if config.compute_vector_cores is not None and profile_case in DIAGNOSTICS:
                        modes = ("compute_only", *modes)
                    for mode in modes:
                        with torch_npu.profiler.profile(
                            activities=[
                                torch_npu.profiler.ProfilerActivity.CPU,
                                torch_npu.profiler.ProfilerActivity.NPU,
                            ],
                            record_shapes=True,
                            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                                str(dest / f"profile_{profile_case}_{mode}")
                            ),
                            experimental_config=torch_npu.profiler._ExperimentalConfig(
                                profiler_level=torch_npu.profiler.ProfilerLevel.Level1
                            ),
                        ) as prof:
                            for _ in range(config.profile_iterations):
                                prepare_iteration()
                                if profile_case in DIAGNOSTICS:
                                    with torch.profiler.record_function(f"moe/window/{profile_case}/{mode}"):
                                        layer.run_diagnostic_window(profile_case, mode)
                                else:
                                    parallel = LAYER_MODES[mode]
                                    layer.forward_backward(parallel=parallel, timed=True)
                                prof.step()
        torch.npu.synchronize()
        dist.barrier()
        adapter.destroy()
        report["destroyed"] = True
        save_rank_report()
        gathered_reports = [None] * config.ep
        dist.all_gather_object(gathered_reports, report)
        if rank == 0:
            result = summarize(gathered_reports, margin)
            (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
            if baseline:
                comparison = compare_benchmark_regression(json.loads(baseline.read_text()), result, margin)
                (out / "regression.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2))
            print(
                json.dumps(result.get("overlap_benefit", result.get("window_summary")), ensure_ascii=False, indent=2),
                flush=True,
            )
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
