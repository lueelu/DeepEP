"""CPU checks for the per-round LL profiler and run metadata."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("ll_st", Path(__file__).with_name("test_ep_low_latency.py"))
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


@pytest.mark.parametrize("entry", [st.DISPATCH_KERNEL, "dispatch_jit", st.COMBINE_KERNEL])
def test_aligned_capture_orders_local_pairs_and_ignores_control_tasks(tmp_path, entry):
    path = tmp_path / "kernel_details.csv"
    path.write_text(
        "Op Name,Task Duration(us),Start Time(us),Stream ID\n"
        f"{entry},4,40,7\n"
        "deepep_clock_sync_kernel,1,5,7\n"
        f"{st.CLOCK_WAIT_KERNEL},2,10,7\n"
        f"{entry},3,20,7\n"
        "HcomAllGather,2,25,3\n"
        f"{st.CLOCK_WAIT_KERNEL},1,30,7\n"
    )
    kernel = st.COMBINE_KERNEL if entry == st.COMBINE_KERNEL else st.DISPATCH_KERNEL
    assert st.kernel_durations(tmp_path, kernel, 2, clock_align=True) == [3, 4]
    row = st.profiler_kernel_records(tmp_path, [entry])[0]
    assert (row["name"], row["logical"], row["source"]) == (entry, kernel, str(path))
    with pytest.raises(ValueError, match="order"):
        st.kernel_durations(tmp_path, kernel, 2)


@pytest.mark.parametrize(
    "rows, error",
    [
        ("d", "order"),
        ("dw", "order"),
        ("wwd", "order"),
        ("wdc", "order"),
        ("wdd", "expected 1"),
    ],
)
def test_reject_missing_reordered_or_extra_tasks(tmp_path, rows, error):
    tasks = {"w": st.CLOCK_WAIT_KERNEL, "d": st.DISPATCH_KERNEL, "c": st.COMBINE_KERNEL}
    (tmp_path / "kernel_details.csv").write_text(
        "Name,Duration(us),Start Time(us)\n" + "".join(f"{tasks[key]},1,{10 * i}\n" for i, key in enumerate(rows))
    )
    with pytest.raises(ValueError, match=error):
        st.kernel_durations(tmp_path, st.DISPATCH_KERNEL, 1, clock_align=True)


@pytest.mark.parametrize("start,stream,error", [("10", "7", "distinct"), ("12", "9", "stream"), ("", "7", "distinct")])
def test_check_wait_start_and_stream(tmp_path, start, stream, error):
    (tmp_path / "kernel_details.csv").write_text(
        "Name,Duration(us),Start Time(us),Stream ID\n"
        f"{st.CLOCK_WAIT_KERNEL},1,10,7\n{st.COMBINE_KERNEL},1,{start},{stream}\n"
    )
    with pytest.raises(ValueError, match=error):
        st.kernel_durations(tmp_path, st.COMBINE_KERNEL, 1, clock_align=True)


def test_mixed_dispatch_aliases_are_ambiguous(tmp_path):
    (tmp_path / "kernel_details.csv").write_text(
        f"Name,Duration(us),Start Time(us)\n{st.DISPATCH_KERNEL},1,10\ndispatch_jit,3,20\n"
    )
    with pytest.raises(ValueError, match="Mixed"):
        st.kernel_durations(tmp_path, st.DISPATCH_KERNEL, 2)


def test_environment_uses_installed_wheel_metadata(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "deep_ep", SimpleNamespace(__file__=str(tmp_path / "__init__.py")))
    monkeypatch.setitem(sys.modules, "deep_ep._C", SimpleNamespace(low_latency_aiv_cores=64))
    npu = SimpleNamespace(current_device=lambda: 3, get_device_name=lambda device: f"model-{device}")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=npu, __version__="torch-test"))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(__version__="torch-npu-test"))
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    (tmp_path / "_build_info.json").write_text(json.dumps({"cann": {"version": "build"}, "shmem": {"revision": "rev"}}))
    (tmp_path / "compiler").mkdir()
    (tmp_path / "compiler/version.info").write_text("Version=runtime\n")
    report = st.benchmark_environment(SimpleNamespace(clock_align=True), 11, 16, {"libshmem.so": "digest"})
    assert report["build_cann_version"] == "build" and report["cann_version"] == "runtime"
    assert report["shmem_revision"] == "rev" and report["libraries"]["libshmem.so"] == "digest"
    assert report["npu_model"] == "model-3" and report["ll_aiv_cores"] == 64
    assert report["local_rank"] == 3 and report["rank"] == 11
    json.dumps(report)


@pytest.mark.parametrize("stream, start, message", [("", 30, "stream"), ("1", 11, "overlapping")])
def test_aligned_tasks_require_stream_and_nonoverlap(tmp_path, stream, start, message):
    (tmp_path / "kernel_details.csv").write_text(
        "Name,Duration(us),Start Time(us),Stream ID\n"
        f"{st.CLOCK_WAIT_KERNEL},3,10,{stream}\n{st.COMBINE_KERNEL},1,{start},{stream}\n"
    )
    with pytest.raises(ValueError, match=message):
        st.kernel_durations(tmp_path, st.COMBINE_KERNEL, 1, clock_align=True)


def test_missing_stream_column_is_reported(tmp_path):
    (tmp_path / "kernel_details.csv").write_text(
        f"Name,Duration(us),Start Time(us)\n{st.CLOCK_WAIT_KERNEL},3,10\n{st.DISPATCH_KERNEL},1,18\n"
    )
    audit = {}
    assert st.kernel_durations(tmp_path, st.DISPATCH_KERNEL, 1, clock_align=True, audit=audit) == [1]
    assert audit["wait_records"] == 1 and not audit["stream_verified"]


@pytest.mark.parametrize("start,overlap", [("1797243040385754.594", False), ("1797243040385754.570", True)])
def test_aligned_epoch_timestamps_preserve_nanosecond_gaps(tmp_path, start, overlap):
    (tmp_path / "kernel_details.csv").write_text(
        "Name,Duration(us),Start Time(us),Stream ID\n"
        f"{st.CLOCK_WAIT_KERNEL},193819.434,1797243040191935.138,58\n"
        f"{st.DISPATCH_KERNEL},98.424,{start},58\n"
    )
    if overlap:
        with pytest.raises(ValueError, match="overlapping"):
            st.kernel_durations(tmp_path, st.DISPATCH_KERNEL, 1, clock_align=True)
    else:
        assert st.kernel_durations(tmp_path, st.DISPATCH_KERNEL, 1, clock_align=True) == [98.424]


@pytest.mark.parametrize("enabled", [True, False])
def test_sampling_gc_restores_state_on_error(monkeypatch, enabled):
    calls = []
    monkeypatch.setattr(
        st,
        "gc",
        SimpleNamespace(
            isenabled=lambda: enabled,
            collect=lambda: calls.append("collect"),
            disable=lambda: calls.append("disable"),
            enable=lambda: calls.append("enable"),
        ),
    )
    with pytest.raises(RuntimeError, match="calibration failed"):
        with st.sampling_gc_guard():
            assert calls == (["collect", "disable"] if enabled else [])
            raise RuntimeError("calibration failed")
    assert calls == (["collect", "disable", "enable"] if enabled else [])
