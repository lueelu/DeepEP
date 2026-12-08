"""Scheduling, recomputation and workload-sized rank reduction checks."""

import importlib.util

import copy
from unittest.mock import patch

import pytest

from benchmarks.moe_overlap.config import Config
from benchmarks.moe_overlap.metrics import summarize, regression
from benchmarks.moe_overlap.scenarios import WINDOWS, CONTROLS, LAYER_MODES, LAYER_METRICS, layer_scope


if importlib.util.find_spec("torch"):
    from benchmarks.moe_overlap.adapters import LocalReference
    from benchmarks.moe_overlap.layer import Layer
    import torch
    from benchmarks.moe_overlap.layer import autograd_reference
    import benchmarks.moe_overlap.layer as module


@pytest.fixture
def layer():
    pytest.importorskip("torch")

    c = Config(tokens=3, hidden=4, experts=8, topk=2, width=3, shared_width=3, recompute_experts=True)
    return Layer(c, LocalReference(c.experts))


def test_both_layer_modes_match_autograd(layer):
    oracle = autograd_reference(layer.data)
    assert len(LAYER_MODES) == 2
    for parallel in LAYER_MODES.values():
        layer.reset()
        with torch.no_grad():
            out, _ = layer.step(parallel=parallel)
        torch.testing.assert_close(out, oracle, rtol=1e-10, atol=1e-12)


def test_cached_dispatch_wait_moves_across_only_independent_work(layer):
    events = []

    class Logging(LocalReference):
        def cached(self, *args):
            value, _ = super().cached(*args)
            events.append("cached")
            return value, "cached_event"

        def wait(self, event):
            if event == "cached_event":
                events.append("wait")

    layer.adapter = Logging(layer.c.experts)
    shared, expert = module.shared_backward, module.expert_forward

    def shared_call(*args):
        events.append("shared_backward")
        return shared(*args)

    def expert_call(*args):
        events.append("expert_forward")
        return expert(*args)

    for cached in (False, True):
        events.clear()
        layer.reset()
        with (
            torch.no_grad(),
            patch.object(module, "shared_backward", shared_call),
            patch.object(module, "expert_forward", expert_call),
        ):
            layer.step(parallel=cached)
        start = events.index("cached")
        assert events[start : start + 4] == (
            ["cached", "shared_backward", "expert_forward", "wait"]
            if cached
            else ["cached", "wait", "shared_backward", "expert_forward"]
        )


@pytest.mark.parametrize("case", ["recompute_dispatch"])
def test_replay_serial_parallel_and_isolated_outputs(layer, case):
    with torch.no_grad():
        layer.step()
        layer.prepare_windows([case])
        results = {}
        for control in CONTROLS:
            layer.reset()
            result = layer.window(case, control, timed=False)
            results[control] = copy.deepcopy(result)
        torch.testing.assert_close(results["serial"], results["overlap"], rtol=1e-10, atol=1e-12)
        assert results["comm_only"]["compute_output"] is None
        assert results["compute_only"]["communication_output"] is None
        torch.testing.assert_close(results["serial"]["compute_output"], results["compute_only"]["compute_output"])
        torch.testing.assert_close(results["serial"]["communication_output"], layer.data["x"])


def test_forward_combine_cannot_read_result_before_wait(layer):
    with torch.no_grad():
        expected, _ = layer.step()
    state = {"ready": False}

    class Guard:
        def __init__(self, value):
            self.value = value

        def __add__(self, other):
            assert state["ready"], "Read an unfinished combine result"
            return self.value + other

    class Checked(LocalReference):
        def combine(self, *args):
            out, _ = super().combine(*args)
            state["ready"] = False
            return Guard(out), "combine"

        def wait(self, event):
            if event == "combine":
                state["ready"] = True

    layer.adapter = Checked(layer.c.experts)
    for parallel in LAYER_MODES.values():
        layer.reset()
        out, _ = layer.step(parallel=parallel)
        torch.testing.assert_close(out["Y"], expected["Y"])


def test_attention_proxy_matches_independent_sdpa(layer):
    layer.prepare_windows(["recompute_dispatch"])
    x, wqkv, wo, heads = layer.attention_fixture
    q, k, v = (x @ wqkv).chunk(3, -1)
    q, k, v = [part.reshape(x.shape[0], heads, -1).transpose(0, 1) for part in (q, k, v)]
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = expected.transpose(0, 1).reshape(x.shape[0], -1) @ wo
    out = layer.window("recompute_dispatch", "compute_only", timed=False)["compute_output"]
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-9)


def reports(ep=4):
    c = Config(
        tokens=2,
        hidden=4,
        experts=32,
        topk=2,
        width=3,
        shared_width=3,
        ep=ep,
        iterations=2,
        repeats=3,
    ).dictionary()
    result = []
    for rank in range(ep):
        trials = [
            dict(
                mode=mode,
                repeat=rep,
                samples=[
                    {metric: (100 + rank + rep) * (1 if mode == "serial" else 0.9) for metric in LAYER_METRICS}
                    for _ in range(2)
                ],
            )
            for mode in LAYER_MODES
            for rep in range(3)
        ]
        windows = {
            case: {control: [[float(100 + rank)] * 2 for _ in range(3)] for control in CONTROLS}
            for case in ["recompute_dispatch"]
        }
        result.append(
            dict(
                rank=rank,
                world_size=ep,
                config=c,
                precision_passed=True,
                destroyed=True,
                trials=trials,
                windows=windows,
                window_cases=["recompute_dispatch"],
                case="all",
                environment=dict(torch="test", torch_npu="test", benchmark_sha256="test"),
            )
        )
    return result


@pytest.mark.parametrize("ep", [4, 16])
def test_layer_rank_aggregation_and_regression(ep):
    data = reports(ep)
    out = summarize(data)
    assert out["scope"] == layer_scope(ep)
    assert len(out["modes"]) == 2
    assert out["modes"]["serial"]["backward_cached_dispatch_window_us"]["repeat_means"] == [99 + ep, 100 + ep, 101 + ep]
    assert set(out["window_summary"]) == {"recompute_dispatch"}
    assert out["window_summary"]["recompute_dispatch"]["temporal_overlap"] == dict(
        status="requires_device_trace", derived_from_timings=False
    )
    assert regression(out, out)["status"] == "compared"
    with pytest.raises(ValueError):
        summarize(data[:-1])


def test_reference_workload_mismatch_preserves_measured_benefit():
    data = reports()
    reference = dict(ratio_definition="communication_time", cases=dict.fromkeys(WINDOWS, 25), context=dict(ep=16))
    for report in data:
        report["reported_overlap_reference"] = reference
    out = summarize(data)
    assert out["window_summary"]["recompute_dispatch"]["reported_reference"]["status"] == "workload_mismatch"
    assert out["window_summary"]["recompute_dispatch"]["overlap_benefit"]["benefit_percent"] == 0
    assert (
        out["window_summary"]["recompute_dispatch"]["reported_reference"]["reported_overlap_percent"]
        == reference["cases"]["recompute_dispatch"]
    )


def test_previous_rank_and_summary_fields_remain_readable():
    ranks = reports()
    current = summarize(ranks)
    old_names = {
        "forward_dispatch_window_us": "a_window_us",
        "backward_cached_dispatch_window_us": "c_window_us",
        "backward_combine_window_us": "d_window_us",
    }
    for rank in ranks:
        rank["windows"]["R"] = rank["windows"].pop("recompute_dispatch")
        rank["window_cases"] = ["R"]
        for trial in rank["trials"]:
            for sample in trial["samples"]:
                for name, previous in old_names.items():
                    sample[previous] = sample.pop(name)
    assert summarize(ranks) == current

    previous_summary = copy.deepcopy(current)
    previous_summary["scope"] += "_A_C_D"
    for row in previous_summary["modes"].values():
        for name, previous in old_names.items():
            row[previous] = row.pop(name)
    assert regression(previous_summary, current) == regression(current, current)
