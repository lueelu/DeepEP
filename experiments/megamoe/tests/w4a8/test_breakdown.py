# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

import json

import numpy as np
import pytest

from deep_ep_experimental.megamoe.timer.w4a8 import protocol as p
from deep_ep_experimental.megamoe.timer.w4a8.breakdown import compact_events, rank_breakdown, write_breakdown
from deep_ep_experimental.megamoe.timer.w4a8.parse_timer_csv import decode
from deep_ep_experimental.megamoe.timer.w4a8.trace_parser import raw_events_for_rank, trace_events


def event(name, begin, end, group=0):
    return dict(name=name, rank=0, group_id=group, sub_id=0, start_cycle=begin * 1000, end_cycle=end * 1000)


def fixture_events(offset=0):
    events = [
        event("AIV_INPUT_BUFFER_INIT", 1, 11),
        event("AIV_INPUT_CROSS_RANK_SYNC", 11, 5011),
        event("AIV_DISPATCH_0", 5011, 5041),
        event("AIC_GMM1_0", 5041, 5081),
        event("AIC_GMM2_0", 5091, 5121),
        event("AIC_GMM1_0", 5041, 5081, 1),
        event("AIV_UNPERMUTE", 5121, 5131),
        event("AIC_GMM2_WAIT_0", 5071, 5091),
    ]
    return [dict(e, start_cycle=e["start_cycle"] + offset, end_cycle=e["end_cycle"] + offset) for e in events]


def test_breakdown_keeps_5ms_sync_and_uses_one_critical_lane(tmp_path):
    result = rank_breakdown(fixture_events(), 0)
    assert result["status"] == "ok"
    assert [result[k] for k in ("head_us", "launch_us", "gmm_window_us", "tail_us")] == [5010, 30, 80, 10]
    assert result["visible_span_us"] == 5130
    assert result["gmm1_spans_us"] == 40  # two parallel lanes, not 80
    assert result["gmm_uncovered_us"] == 10
    assert result["input_sync_max_us"] == 5000
    assert rank_breakdown(fixture_events(123456789), 0) == result
    write_breakdown([result], tmp_path, "BS=96")
    report = json.loads((tmp_path / "timer_breakdown.json").read_text())
    assert report["ranks"] == [result]
    assert "input-sync NOT compressed" in (tmp_path / "timer_breakdown.txt").read_text()


def test_missing_stages_not_zero_and_overlap_rejected():
    report = rank_breakdown([event("AIV_DISPATCH", 1, 2)], 0)
    assert report["status"] == "unavailable" and "head_us" not in report
    with pytest.raises(ValueError, match="overlapping"):
        rank_breakdown(fixture_events() + [event("AIC_GMM2_1", 5071, 5121)], 0)


@pytest.mark.parametrize("layout,early", [(p.LAYOUT, False), (p.LEGACY_LAYOUT, False), (p.LAYOUT, True)])
def test_raw_fast_path_matches_csv_breakdown(tmp_path, layout, early):
    path = tmp_path / "timer.bin"
    # 稀疏 mmap，使用真实协议偏移，避免为单测分配整个打点区。
    raw = np.memmap(path, dtype="<i8", mode="w+", shape=(layout.total,))
    for item in fixture_events():
        family = item["name"].removesuffix("_0")
        core = item["group_id"] * 3 + (0 if family.startswith("AIC") else 2)
        if family in p.FIXED_NAMES:
            slot = p.FIXED_NAMES.index(family)
        else:
            kind = layout.names.index(family)
            slot = len(p.FIXED_NAMES) + kind * p.MAX_DYNAMIC_ITER
            raw[layout.timing_counters + core * layout.dynamic_iter_per_core + kind] = 1
        offset = core * layout.counters_per_core + slot * 2
        raw[offset : offset + 2] = item["start_cycle"], item["end_cycle"]
    if early:
        for core, rows in ((1, 0), (2, 2), (4, 3)):
            base = core * layout.counters_per_core + p.EARLY_REDUCE_SLOT * 2
            raw[base : base + 5] = [5115000, 5116000 + core * 1000, 5131000, 5135000, rows]
            wave = layout.wave_id_offset + core * layout.wave_id_per_core + p.EARLY_REDUCE_SLOT
            raw[wave : wave + 2] = p.NO_WAVE
    raw.flush()
    direct = rank_breakdown(compact_events(raw, 0), 0)
    parsed = tmp_path / "parsed.csv"
    decode(path, parsed)
    events = raw_events_for_rank(parsed, 0)
    assert direct == rank_breakdown(events, 0)
    if early:
        assert direct["early_reduced_rows"] == 5
        assert direct["early_reduce_max_us"] == 5
        assert direct["combine_recycle_max_us"] == 4
        assert direct["tail_us"] == 14
        empty = rank_breakdown([e for e in events if e["core_type"] == "AIV"], 0)
        assert empty["status"] == "unavailable" and empty["early_reduced_rows"] == 5
        write_breakdown([direct], tmp_path, "early")
        assert "early_reduced_rows" in (tmp_path / "timer_breakdown.txt").read_text()
        assert json.loads((tmp_path / "timer_breakdown.json").read_text())["ranks"] == [direct]
        trace = trace_events(events, "keep", 0)
        intervals = [e["args"] for e in trace if e["args"]["event_family"] == "AIV_EARLY_REDUCE"]
        assert [e["early_reduced_rows"] for e in intervals] == [0, 2, 3]
        assert all(e["wave_scope"] == "global" for e in intervals)
        raw[layout.counters_per_core + p.EARLY_REDUCED_ROWS] = -1
        with pytest.raises(ValueError, match="early reduction count"):
            compact_events(raw, 0)
    else:
        assert "early_reduced_rows" not in direct
        assert "AIV_EARLY_REDUCE" not in parsed.read_text()
        assert direct["tail_us"] == 10
    raw[layout.timing_counters] = p.MAX_DYNAMIC_ITER + 1
    with pytest.raises(ValueError, match="count"):
        compact_events(raw, 0)
    raw._mmap.close()
