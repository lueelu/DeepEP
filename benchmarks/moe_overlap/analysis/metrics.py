"""Independent repeat means, slowest rank per sample, explicit uncertainty."""

import math
import statistics as st

from ..scenarios import DIAGNOSTICS, WINDOWS, CONTROLS, LAYER_MODES, LAYER_METRICS, layer_scope
from .overlap_observations import comparison


def stats(values):
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Timing samples must be finite and positive")
    return dict(
        mean=st.mean(values), median=st.median(values), stdev=st.stdev(values) if len(values) > 1 else 0, n=len(values)
    )


def t_critical_value(df):
    # Conservative two-sided 95% t values, using the smaller available df.
    table = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
        10: 2.228,
        15: 2.132,
        20: 2.086,
        30: 2.042,
        60: 2.0,
    }
    if df < 1:
        raise ValueError("Need independent repeats")
    return next((table[k] for k in reversed(sorted(table)) if k <= df), 12.706)


def verdict(mean, ci_half_width, margin):
    if mean - ci_half_width > margin:
        return "speedup"
    if mean + ci_half_width < -margin:
        return "regression"
    if margin > 0 and abs(mean) + ci_half_width <= margin:
        return "equivalent"
    if mean == ci_half_width == 0:
        return "unchanged"
    return "inconclusive"


def paired_latency_comparison(baseline, candidate, margin=0):
    if len(baseline) != len(candidate) or len(baseline) < 2:
        raise ValueError("Need paired independent repeats")
    stats(baseline)
    stats(candidate)
    gains = [100 * (serial_us - candidate_us) / serial_us for serial_us, candidate_us in zip(baseline, candidate)]
    mean = st.mean(gains)
    ci_half_width = t_critical_value(len(gains) - 1) * st.stdev(gains) / math.sqrt(len(gains))
    return dict(
        benefit_percent=mean,
        ci95=[mean - ci_half_width, mean + ci_half_width],
        independent_repeats=len(gains),
        margin_percent=margin,
        conclusion=verdict(mean, ci_half_width, margin),
    )


def window_summary(reports, case, config, margin, reference):
    controls = {}
    for control in CONTROLS:
        repetitions = [rank_report["windows"][case][control] for rank_report in reports]
        if any(len(reps) != config["repeats"] for reps in repetitions):
            raise ValueError("Wrong window repetition count")
        means, values = [], []
        for repeat_index in range(config["repeats"]):
            arrays = [reps[repeat_index] for reps in repetitions]
            if any(len(rank_samples) != config["iterations"] for rank_samples in arrays):
                raise ValueError("Wrong window sample count")
            samples = [
                max(rank_samples[sample_index] for rank_samples in arrays)
                for sample_index in range(config["iterations"])
            ]
            stats(samples)
            values.extend(samples)
            means.append(st.mean(samples))
        controls[control] = dict(**stats(values), repeat_means=means)
    return dict(
        controls=controls,
        overlap_benefit=paired_latency_comparison(
            controls["serial"]["repeat_means"], controls["overlap"]["repeat_means"], margin
        ),
        benefit_kind="measured_window_time_reduction_not_temporal_overlap",
        temporal_overlap=dict(status="requires_device_trace", derived_from_timings=False),
        scenario=WINDOWS[case],
        reported_reference=comparison(reference, case, configuration=config),
    )


def summarize(reports, margin=0):
    if not reports:
        raise ValueError("Rank reports are required")
    first = reports[0]
    config = first["config"]
    ep = config["ep"]
    if ep not in (4, 16) or len(reports) != ep or {rank_report["rank"] for rank_report in reports} != set(range(ep)):
        raise ValueError("Exactly the configured EP group's rank reports are required")
    reference = first.get("reported_overlap_reference")
    for rank_report in reports:
        if rank_report["config"] != config or not rank_report["precision_passed"] or not rank_report["destroyed"]:
            raise ValueError("Configuration/precision/lifecycle mismatch")
        for key in ("torch", "torch_npu", "benchmark_sha256", "deepep_artifact_sha256"):
            if rank_report["environment"].get(key) != first["environment"].get(key):
                raise ValueError("Rank implementation mismatch: " + key)
        if rank_report.get("case", "all") != first.get("case", "all"):
            raise ValueError("Rank case mismatch")
        if rank_report.get("reported_overlap_reference") != reference:
            raise ValueError("Rank reference mismatch")
    common = dict(
        config=config,
        precision_passed=True,
        environment=first["environment"],
        rank_environments=[rank_report["environment"] for rank_report in reports],
        units="us",
        method="per-sample slowest rank; CI uses independent repeat means",
        reported_overlap_reference=reference,
    )
    if config.get("compute_vector_cores") is not None:
        requested = config["compute_vector_cores"]
        limits = first["compute_stream_limit"]["effective"]
        for rank_report in reports:
            policy = rank_report["compute_stream_limit"]
            expected = dict(policy["initial"])
            if requested:
                expected["vector_core_num"] = requested
            if policy["requested"] != requested or policy["effective"] != expected or expected != limits:
                raise ValueError("Compute stream limits differ from configuration or between ranks")
        common["compute_stream_limit"] = dict(requested=requested, effective=limits)
    if first.get("case") in DIAGNOSTICS:
        case = first["case"]
        return dict(
            scope=f"real_NPU_EP{ep}_MoE_window_" + case,
            **common,
            window_summary={case: window_summary(reports, case, config, margin, reference)},
        )
    modes = LAYER_MODES
    expected = {(mode, repeat_index) for mode in modes for repeat_index in range(config["repeats"])}
    rank_trial_maps = []
    for rank_report in reports:
        indexed = {(trial["mode"], trial["repeat"]): trial for trial in rank_report["trials"]}
        if set(indexed) != expected or len(indexed) != len(rank_report["trials"]):
            raise ValueError("Missing/duplicate mode/repeat")
        if any(len(trial["samples"]) != config["iterations"] for trial in indexed.values()):
            raise ValueError("Wrong sample count")
        rank_trial_maps.append(indexed)
    rows = {}
    for mode in modes:
        rows[mode] = {}
        for metric in LAYER_METRICS:
            means, values = [], []
            for repeat_index in range(config["repeats"]):
                samples = [
                    max(
                        rank_trial_map[(mode, repeat_index)]["samples"][sample_index][metric]
                        for rank_trial_map in rank_trial_maps
                    )
                    for sample_index in range(config["iterations"])
                ]
                stats(samples)
                means.append(st.mean(samples))
                values.extend(samples)
            rows[mode][metric] = dict(**stats(values), repeat_means=means)
    benefits = {
        mode: {
            metric: paired_latency_comparison(
                rows["serial"][metric]["repeat_means"], rows[mode][metric]["repeat_means"], margin
            )
            for metric in LAYER_METRICS
        }
        for mode in modes
        if mode != "serial"
    }
    cases = set(first["windows"])
    if not cases <= set(DIAGNOSTICS):
        raise ValueError("Unknown window report")
    for rank_report in reports:
        if set(rank_report["windows"]) != cases or set(rank_report.get("window_cases", cases)) != cases:
            raise ValueError("Incomplete window reports")
    return dict(
        scope=layer_scope(ep),
        **common,
        modes=rows,
        overlap_benefit=benefits,
        benefit_kind="measured_layer_or_window_time_reduction_not_temporal_overlap",
        window_summary={
            case: window_summary(reports, case, config, margin, reference) for case in DIAGNOSTICS if case in cases
        },
    )


def compare_benchmark_regression(baseline, candidate, margin=0):
    if margin < 0 or not math.isfinite(margin):
        raise ValueError("Invalid regression margin")
    required_scope = layer_scope(baseline.get("config", {}).get("ep", 4))
    if any(report.get("scope") != required_scope for report in (baseline, candidate)):
        return dict(status="invalid", reason="Only real NPU layer reports may establish performance baselines")
    # Sample counts may grow; workload, API/backend, hardware and framework must match.
    ignored = {"iterations", "repeats", "warmup", "profile_iterations"}

    def signature(report):
        return {key: value for key, value in report["config"].items() if key not in ignored}

    if signature(baseline) != signature(candidate):
        return dict(status="invalid", reason="Workload/API/backend changed")
    for key in (
        "torch",
        "torch_npu",
        "device_names",
        "driver",
        "cann",
        "task_queue",
        "cpu_affinity",
        "benchmark_sha256",
    ):
        if baseline["environment"].get(key) != candidate["environment"].get(key):
            return dict(status="invalid", reason="Environment changed: " + key)
    if baseline.get("compute_stream_limit") != candidate.get("compute_stream_limit"):
        return dict(status="invalid", reason="Compute stream limits changed")
    if not baseline.get("precision_passed") or not candidate.get("precision_passed"):
        return dict(status="invalid", reason="Correctness did not pass")
    if any(set(report.get("modes", {})) != set(LAYER_MODES) for report in (baseline, candidate)):
        return dict(status="invalid", reason="Incompatible layer schedules")
    result = {}
    for mode in LAYER_MODES:
        result[mode] = {}
        for metric in LAYER_METRICS:
            baseline_means = baseline["modes"][mode][metric]["repeat_means"]
            candidate_means = candidate["modes"][mode][metric]["repeat_means"]
            stats(baseline_means)
            stats(candidate_means)
            if min(len(baseline_means), len(candidate_means)) < 2:
                raise ValueError("Need independent repeat samples")
            scale = st.mean(baseline_means)
            mean = 100 * (scale - st.mean(candidate_means)) / scale
            ci_half_width = (
                t_critical_value(min(len(baseline_means), len(candidate_means)) - 1)
                * math.sqrt(
                    st.variance(baseline_means) / len(baseline_means)
                    + st.variance(candidate_means) / len(candidate_means)
                )
                * 100
                / scale
            )
            result[mode][metric] = dict(
                benefit_percent=mean,
                ci95=[mean - ci_half_width, mean + ci_half_width],
                conclusion=verdict(mean, ci_half_width, margin),
            )
    return dict(
        status="compared",
        margin_percent=margin,
        results=result,
        scope="same-mode code regression, not operator replacement or overlap benefit",
    )
