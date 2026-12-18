"""Independent repeat means, slowest rank per sample, explicit uncertainty."""

import math
import statistics as st

from .._utils import aggregate_samples
from .config import CONTROLS, DIAGNOSTICS, LAYER_METRICS, LAYER_MODES, WINDOWS, layer_scope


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
    return dict(**stats(values), repeat_means=means)


def window_summary(reports, case, config, margin):
    controls = {
        control: _repeat_stats([report["windows"][case][control] for report in reports], config) for control in CONTROLS
    }
    return dict(
        controls=controls,
        overlap_benefit=paired_latency_comparison(
            controls["serial"]["repeat_means"], controls["overlap"]["repeat_means"], margin
        ),
        benefit_kind="measured_window_time_reduction_not_temporal_overlap",
        scenario=WINDOWS[case],
    )


def summarize(reports, margin=0):
    if not reports:
        raise ValueError("Rank reports are required")
    first = reports[0]
    config = first["config"]
    ep = config["ep"]
    if ep not in (4, 16) or len(reports) != ep or {rank_report["rank"] for rank_report in reports} != set(range(ep)):
        raise ValueError("Exactly the configured EP group's rank reports are required")
    for rank_report in reports:
        if rank_report["config"] != config or not rank_report["precision_passed"] or not rank_report["destroyed"]:
            raise ValueError("Configuration/precision/lifecycle mismatch")
        for key in ("torch", "torch_npu", "benchmark_sha256", "deepep_artifact_sha256"):
            if rank_report["environment"].get(key) != first["environment"].get(key):
                raise ValueError("Rank implementation mismatch: " + key)
        if rank_report.get("case", "all") != first.get("case", "all"):
            raise ValueError("Rank case mismatch")
    common = dict(
        config=config,
        precision_passed=True,
        environment=first["environment"],
        rank_environments=[rank_report["environment"] for rank_report in reports],
        units="us",
        method="per-sample slowest rank; CI uses independent repeat means",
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
            window_summary={case: window_summary(reports, case, config, margin)},
        )
    repeats = range(config["repeats"])
    expected = {(mode, rep) for mode in LAYER_MODES for rep in repeats}
    rank_trials = []
    for report in reports:
        trials = report["trials"]
        indexed = {(trial["mode"], trial["repeat"]): trial["samples"] for trial in trials}
        if indexed.keys() != expected or len(indexed) != len(trials):
            raise ValueError("Missing/duplicate mode/repeat")
        rank_trials.append(indexed)
    rows = {}
    for mode in LAYER_MODES:
        rank_repeats = [[trials[mode, rep] for rep in repeats] for trials in rank_trials]
        rows[mode] = {metric: _repeat_stats(rank_repeats, config, metric) for metric in LAYER_METRICS}
    benefits = {
        mode: {
            metric: paired_latency_comparison(
                rows["serial"][metric]["repeat_means"], rows[mode][metric]["repeat_means"], margin
            )
            for metric in LAYER_METRICS
        }
        for mode in LAYER_MODES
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
        window_summary={case: window_summary(reports, case, config, margin) for case in DIAGNOSTICS if case in cases},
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
