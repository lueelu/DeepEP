"""Device-clock calibration contract, runnable on a CPU-only host."""

import json
from types import SimpleNamespace

import pytest

from deep_ep_experimental.megamoe.clock_align import (
    ClockAlign,
    calibrated_bases,
    estimate_offset,
    release_skew,
    release_target,
)
from deep_ep_experimental.megamoe.performance import read_kernel_samples, summarize_timer_pair
from deep_ep_experimental.megamoe.timer.w4a8.trace_parser import clock_bases


def record(rank, target=5000):
    return dict(
        rank=rank,
        cycles_per_us=1000,
        reference_cycle=target,
        offset_cycles=120 * rank,
        error_bound_cycles=4,
        entered_cycle=target - 30,
        release_cycle=target + rank,
        release_skew_cycles=1,
    )


def test_minimum_rtt_and_signed_offsets():
    assert estimate_offset([(1, 60, 70, 100), (100, 211, 221, 132)]) == (100, 11)
    assert estimate_offset([(200, 108, 112, 221)]) == (-100, 9)
    assert estimate_offset([(100, 100, 100, 100)]) == (0, 0)
    assert estimate_offset([]) is None
    assert estimate_offset([(1, 1, 1, 1)] * 63 + [(0, 0, 0, 0)]) is None
    assert estimate_offset([(1, 2, 4, 2)] * 17 + [(1, 1, 1, 1)] * 47) is None
    assert estimate_offset([(0, 0, 0, 0)] * 16 + [(1, 1, 1, 1)] * 48) == (0, 0)


def test_reference_tick_and_deadline():
    assert release_target([(1, 1234), (1, 9999999)], 200000) == 201000000
    with pytest.raises(RuntimeError, match="calibration failed"):
        release_target([(1, 1234), (0, 90)], 200000)
    assert release_skew([(123, 1000), (456, 1002)], 1000) == 2
    for late in [(1000, 1001), (999, 999)]:
        with pytest.raises(RuntimeError, match="deadline missed"):
            release_skew([(900, 1001), late], 1000)


def test_trace_uses_reference_minus_offset():
    rows = {rank: record(rank) for rank in range(2)}
    assert calibrated_bases(rows) == {0: 5000, 1: 4880}
    rows[1] = record(1, 8000)
    with pytest.raises(ValueError, match="references differ"):
        calibrated_bases(rows)
    rows[1] = record(0)
    with pytest.raises(ValueError, match="rank 1"):
        calibrated_bases(rows)


def test_profiler_omits_probe_and_wait_and_trace_requires_all_clocks(tmp_path):
    (tmp_path / "kernel_details.csv").write_text(
        "Name,Start Time(us),Duration(us)\n"
        "deepep::megamoe::clock::ep_clock_exchange,10,120\n"
        "deepep::megamoe::clock::ep_clock_release,130,200000\n"
        "mega_moe_optimized_kernel,200130,140\n",
        encoding="utf-8",
    )
    assert read_kernel_samples(tmp_path, 1)[0]["duration_us"] == 140
    (tmp_path / "rank_0_clock.json").write_text(json.dumps(record(0)))
    with pytest.raises(FileNotFoundError):
        clock_bases(tmp_path, (0, 1))
    (tmp_path / "rank_1_clock.json").write_text(json.dumps(record(1)))
    assert clock_bases(tmp_path, (0, 1)) == {0: 5000, 1: 4880}


def test_timer_pair_rejects_missing_or_mixed_calibration():
    ranks = [
        [dict(timer=flag, duration_us=[10], clock_alignment=[record(rank)]) for flag in (False, True, True, False)]
        for rank in range(2)
    ]
    assert summarize_timer_pair(ranks)["clock_align"]
    ranks[1][2]["clock_alignment"] = [record(1, 9000)]
    with pytest.raises(ValueError, match="references differ"):
        summarize_timer_pair(ranks)
    ranks[1][2].pop("clock_alignment")
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_timer_pair(ranks)


def test_wait_enqueued_before_kernel_and_read_after_submission():
    events = []
    group = SimpleNamespace(rank=lambda: 1, size=lambda: 2)

    class DeviceData:
        def __init__(self, value):
            self.value = value

        def cpu(self):
            return self

        def tolist(self):
            events.append("read")
            return self.value

    def sample(reset):
        events.append("reset" if reset else "sample")
        return DeviceData([(100, 211, 221, 132)] * 64)

    def wait(deadline):
        events.append(("wait", deadline))
        if not deadline:
            return [None, SimpleNamespace(item=lambda: 400)]
        return DeviceData([deadline - 30, deadline + 1])

    torch = SimpleNamespace(
        npu=SimpleNamespace(current_stream=lambda: SimpleNamespace(synchronize=lambda: events.append("sync"))),
        distributed=SimpleNamespace(barrier=lambda group: events.append("barrier")),
    )
    plan = SimpleNamespace(backend_name="mte", _clock_wait=wait, _clock_sample=sample)
    buffer = SimpleNamespace(group=group, x=SimpleNamespace(device=None), _plan=plan)
    clock = ClockAlign(torch, group, buffer, 1000)
    clock._gather = lambda pair: [(1, 500), pair] if pair[0] == 1 else [(1999000, 2000000), pair]
    info = clock.invoke(lambda timer: events.append(("kernel", timer)), "trace")
    assert events == [
        "reset",
        "sync",
        "barrier",
        "sample",
        "read",
        ("wait", 0),
        ("wait", 1999900),
        ("kernel", "trace"),
        "read",
    ]
    assert info["reference_cycle"] == 2000000 and info["release_skew_cycles"] == 1
    assert info["offset_cycles"] == 100 and info["error_bound_cycles"] == 11
    buffer._plan = SimpleNamespace(backend_name="urma")
    with pytest.raises(RuntimeError, match="MTE plan"):
        clock.invoke(lambda _: None, None)
