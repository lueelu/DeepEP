"""Synthetic counter and peer data for the LL stream clock scheduler, CPU only."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


st = load_module("ll_st", Path(__file__).with_name("test_ep_low_latency.py"))
clock = load_module("clock", Path(__file__).resolve().parents[2] / "deep_ep/utils/ll_clock_model.py")
BASE = (1 << 56) + 7  # Well beyond exact float integer precision.


def window(rank, index, epoch=0, shift=0):
    local = BASE + (index + 10 * epoch) * 10**9
    reference = local + rank * (1000 + epoch * 100) + shift
    error = 5 * rank
    rows = [[local - error, reference, reference, local + error, 2 * error, reference - local, i, 0] for i in range(8)]
    return clock.window_from_rows(rows, rank, index), rows


def test_four_timestamp_admission_and_rate_precision():
    _, rows = window(1, 0)
    rows[0][4] += 1  # Torn RTT.
    rows[1][6] |= 1 << 32  # Bad device status.
    assert clock.window_from_rows(rows, 1)["sequence"] == 2
    rows[2][5] -= 1  # Torn offset drops the window below 75% valid samples.
    with pytest.raises(RuntimeError, match="valid samples"):
        clock.window_from_rows(rows, 1)

    windows = [window(1, i, shift=20000 * i)[0] for i in range(3)]
    model = clock.fit_model(windows, 1)
    clock.validate_model(model)
    assert (model["alpha_num"], model["alpha_den"]) == (50001, 50000)
    assert model["offset_cycles"] == 1000 and model["holdout_window"] == 2
    assert clock.forward_reference(model, BASE + 50000) == BASE + 51001
    assert clock.local_deadline(model, BASE + 51002) == BASE + 50001
    assert clock.error_budget(model, BASE + 10**9)["total_ns"] == 16
    windows[-1]["r"] += 1000
    invalid = clock.fit_model(windows, 1)
    assert invalid["alpha_num"] == model["alpha_num"]  # Holdout did not affect the fit.
    with pytest.raises(ValueError, match="held-out"):
        clock.validate_model(invalid)
    with pytest.raises(ValueError, match="resolve"):
        clock.validate_model(clock.fit_model(windows[:1], 1))


@pytest.fixture
def session(monkeypatch):
    args = st.parse_args(["--clock-align", "--num-iters", "2", "--clock-align-samples", "8"])
    args.clock_align_calibration_gap_secs = 0
    args.clock_align_calibration_windows = 3
    report = dict(calibrations=[], rounds=[])
    state = dict(clock=clock, runtime=SimpleNamespace(rank=0, world_size=2), report=report)
    remote = SimpleNamespace(age=0, shift=3, releases=[])

    def local_window(state, args, operation, window_id, keep_rows=False):
        result = window(0, window_id, len(report["calibrations"]) - 1)
        return result if keep_rows else result[0]

    def gather(args, stage, action):
        epoch = len(report["calibrations"]) - 1
        if stage.endswith(".releases"):
            return remote.releases
        local = action()
        if stage.endswith(".models"):
            peer = clock.fit_model([window(1, i, epoch)[0] for i in range(3)], 1)
        elif ".calibrate." in stage:
            peer = window(1, local[0]["window"], epoch)
        else:
            peer = window(1, local[0]["window"], epoch, remote.shift)[0], remote.age
        return [local, peer]

    monkeypatch.setattr(st, "clock_window", local_window)
    monkeypatch.setattr(st, "gather_checked", gather)
    st.calibrate_clock_model(state, args, "dispatch")
    return state, args, remote


@pytest.mark.parametrize("trigger", ["age", "residual"])
def test_peer_refit_preserves_each_rounds_release_model(session, trigger, tmp_path):
    state, args, remote = session
    report = state["report"]
    assert report["calibrations"][0]["success"]
    assert report["calibrations"][0]["windows"][0][1]["rows"] == window(1, 0)[1]
    first = st.prepare_clock_round(state, args, "dispatch", 0)
    assert first == BASE + 3 * 10**9 + 1003 + args.clock_align_lead_us * 1000
    assert state["models"][1]["offset_cycles"] == 1003
    plan = st.clock_round_plan(clock, state["models"], first, args)
    assert plan["reference_target"] == first + args.clock_align_interval_us * 1000
    if trigger == "age":
        remote.age = args.clock_align_model_max_age_secs
    else:
        remote.shift = 10000
    second = st.prepare_clock_round(state, args, "dispatch", 1)
    assert second > plan["reference_target"]
    assert [p["calibration"] for p in report["rounds"]] == [0, 1]
    assert [p["reanchored"] for p in report["rounds"]] == [True, False]
    assert state["models"][1]["offset_cycles"] == 1100
    remote.releases = [[first, second], [first - 1003 + 10, second - 1100 + 30]]
    summary = st.finish_clock_alignment(state, args, "dispatch")
    assert summary["accuracy_status"] == "reported_only"
    assert [summary[f"release_skew_p{p}_ns"] for p in (50, 95, 99)] == pytest.approx([20, 29, 29.8])
    assert summary["release_skew_max_ns"] == summary["release_lateness_max_ns"] == 30
    assert summary["release_pair_error_bound_ns_max"] > 0
    run = st.clock_run_report(args, 2)
    run["operations"].append(report)
    st.write_clock_report(tmp_path, run)
    saved = json.loads((tmp_path / "clock_alignment.json").read_text())["operations"][0]
    assert saved["rounds"][0]["ranks"][1]["reference_release"] == first + 10


def test_missing_release_is_never_counted_as_a_sample(session):
    state, args, remote = session
    args.num_iters = 1
    deadline = st.prepare_clock_round(state, args, "dispatch", 0)
    remote.releases = [[deadline], [0]]
    with pytest.raises(RuntimeError, match="early clock release"):
        st.finish_clock_alignment(state, args, "dispatch")


def test_pair_bound_uses_two_largest_peer_errors(session):
    state, args, _ = session
    third = clock.fit_model([window(2, i)[0] for i in range(3)], 2)
    plan = st.clock_round_plan(clock, [*state["models"], third], None, args)
    errors = [peer["deadline_error"]["total_ns"] for peer in plan["ranks"]]
    assert errors[2] > errors[1] > errors[0]
    assert plan["global_max_error_ns"] == errors[2]
    assert plan["pair_error_bound_ns"] == errors[1] + errors[2]


def test_reject_excessive_pair_bound_before_submission(session):
    state, args, _ = session
    args.clock_align_max_pair_error_ns = 1
    with pytest.raises(RuntimeError, match="pair error bound"):
        st.prepare_clock_round(state, args, "dispatch", 0)


@pytest.mark.parametrize(
    "setting,value",
    [
        ("calibration-windows", "2"),
        ("samples", "257"),
        ("warmup-samples", "-1"),
        ("calibration-gap-secs", "nan"),
        ("model-max-age-secs", "0"),
        ("max-pair-error-ns", "inf"),
        ("interval-us", "0"),
        ("lead-us", "0"),
        ("timeout-secs", "61"),
    ],
)
def test_clock_parameter_bounds(setting, value):
    with pytest.raises(ValueError):
        st.validate_args(st.parse_args(["--clock-align", f"--clock-align-{setting}", value]), 16)


@pytest.mark.parametrize("operation", ["dispatch", "combine"])
@pytest.mark.parametrize("aligned", [False, True])
def test_measure_keeps_round_boundaries_and_releases_outputs(tmp_path, monkeypatch, operation, aligned):
    """Trace actual measure() control flow without importing torch or the installed wheel."""
    import sys
    from contextlib import nullcontext

    args = st.parse_args(["--num-iters", "2", "--warmup", "1", "--delay-exp-after", "0"])
    args.clock_align = aligned
    calls = []
    kernel = f"{operation}_server_dedup_kernel"
    tasks = []

    class Output:
        event = None

        def __del__(self):
            calls.append("release")

    def wait(session, deadline, release, stream):
        assert stream == 123 and release == [deadline]
        calls.append("wait")
        tasks.append(st.CLOCK_WAIT_KERNEL)

    runtime = SimpleNamespace(native=object(), stream=SimpleNamespace(npu_stream=123))
    state = dict(runtime=runtime, releases=[100, 200], native=SimpleNamespace(low_latency_clock_sleep_at=wait))

    gc_states = []

    def invoke():
        gc_states.append(st.gc.isenabled())
        calls.append("inputs")
        if hasattr(runtime, "_ll_before_launch"):
            runtime._ll_before_launch(operation)
        calls.append("launch")
        if calls.count("launch") > 1:
            tasks.append(kernel)
        return (Output(),)

    def plan(state, args, operation, iteration):
        calls.append("plan")
        return (iteration + 1) * 100

    def gather(out, local):
        out[:] = [local, [9, 1]]

    dist = SimpleNamespace(
        barrier=lambda: calls.append("barrier"),
        all_reduce=lambda *a, **kw: SimpleNamespace(wait=lambda: None),
        ReduceOp=SimpleNamespace(SUM=0),
        get_rank=lambda: 0,
        get_world_size=lambda: 2,
        all_gather_object=gather,
    )
    torch = SimpleNamespace(
        npu=SimpleNamespace(synchronize=lambda: calls.append("sync")),
        distributed=dist,
        float32=object(),
        profiler=SimpleNamespace(record_function=lambda name: nullcontext()),
        randn=lambda *a, **kw: None,
        zeros=lambda *a, **kw: None,
    )
    profiler = SimpleNamespace(
        profile=lambda **kw: nullcontext(),
        ProfilerActivity=SimpleNamespace(CPU=1, NPU=2),
        schedule=lambda **kw: None,
        tensorboard_trace_handler=lambda path: None,
        _ExperimentalConfig=lambda **kw: None,
        AiCMetrics=SimpleNamespace(PipeUtilization=1),
        ProfilerLevel=SimpleNamespace(Level1=1),
        ExportType=SimpleNamespace(Text=1),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(profiler=profiler))
    monkeypatch.setattr(st, "prepare_clock_alignment", lambda buffer, args, op: state)
    monkeypatch.setattr(st, "prepare_clock_round", plan)
    monkeypatch.setattr(st, "finish_clock_alignment", lambda *a: {"completed": True})

    def parse(action, args, rank):
        (tmp_path / "kernel_details.csv").write_text(
            "Name,Duration(us),Start Time(us),Stream ID\n"
            + "".join(
                f"{name},{42 if name == st.CLOCK_WAIT_KERNEL else 4},{i * 100},123\n" for i, name in enumerate(tasks)
            )
        )
        action()

    monkeypatch.setattr(st, "agree_check", parse)
    initial_gc = st.gc.isenabled()
    result = st.measure(invoke, args, operation, tmp_path, buffer=object())
    assert gc_states == [initial_gc, False, False]
    assert st.gc.isenabled() == initial_gc
    boundary = ["sync", "barrier", "sync"]
    warmup = boundary + ["inputs", "launch", "sync", "release"]
    prefix = ["plan", "inputs", "wait"] if aligned else ["inputs"]
    assert calls == warmup + boundary + (boundary + prefix + ["launch", "sync", "release"]) * 2
    assert not hasattr(runtime, "_ll_before_launch")
    assert result["round_max_kernel_us"] == [9, 4]
    assert ("clock_alignment" in result) == aligned


def test_failed_launch_removes_private_hook():
    runtime = SimpleNamespace()
    state = dict(runtime=runtime)
    with pytest.raises(RuntimeError, match="Unexpected"):
        st.aligned_invoke(state, "dispatch", 0, 1, lambda: runtime._ll_before_launch("combine"))
    assert not hasattr(runtime, "_ll_before_launch")


def test_peer_errors_prevent_progress(monkeypatch):
    import sys

    def gather(out, local):
        out[:] = [local, dict(rank=1, stage="clock.models", error="bad model")]

    dist = SimpleNamespace(get_world_size=lambda: 2, get_rank=lambda: 0, all_gather_object=gather)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(distributed=dist))
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    with pytest.raises(RuntimeError, match="bad model"):
        st.gather_checked(st.parse_args([]), "clock.models", lambda: "ready")
