"""Candidate admissibility, profiler accounting and real QP-mask coverage."""

import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("clos_fast_sweep", ROOT / "benchmarks/clos/bench_fast_sweep.py")
sweep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sweep)
sys.path.insert(0, str(ROOT / "benchmarks/clos"))


def test_grouped_profile_separates_operators_and_guards(tmp_path):
    from stage_metrics import PROFILE_SAMPLE_RANGE, parse_profile

    # Two blocks with two guards at each end. Only samples 2,3 and 8,9 count.
    events, rows = [], []
    for i in range(12):
        t = i * 100
        for edge, offset in [("start", 10), ("end", 90)]:
            marker = dict(name=f"{PROFILE_SAMPLE_RANGE}{i}/{edge}", ph="X", ts=t + offset, dur=4, pid=1, tid=1)
            events.extend(
                [
                    dict(marker, cat="cpu_op"),
                    dict(marker, pid=7),
                    dict(name="torch_to_npu", ph="s", ts=t + offset + 1, pid=1, tid=1, id=t + offset),
                    dict(name="torch_to_npu", ph="f", ts=t + offset, pid=2, tid=2, id=t + offset),
                    dict(name="EVENT RECORD", ph="X", ts=t + offset, dur=1, pid=2, tid=2),
                ]
            )
        rows.append(["deepep_instance_sync_kernel", t + 2, 1, 0, 1, 1])
        if i < 6:
            kernels = [("cached_notify_dispatch_kernel", 8), ("direct_dispatch_udma_kernel", 8)]
        else:
            kernels = [
                ("cached_notify_combine_kernel", 8),
                ("direct_combine_udma_comm_kernel", 8),
                ("direct_combine_udma_reduce_kernel", 48),
            ]
        for pos, (name, cores) in enumerate(kernels):
            rows.append([name, t + 20 + pos * 20, i + 1, 0, 1, cores])
    (tmp_path / "trace_view.json").write_text(json.dumps(events))
    (tmp_path / "profiler_info.json").write_text("{}")
    with (tmp_path / "kernel_details.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Start Time(us)", "Duration(us)", "Device_id", "Step Id", "Block Num"])
        writer.writerows(rows)
    ops = ["cached-dispatch", "combine_unweighted"]

    def parse():
        return parse_profile(
            tmp_path, ops, False, 2, 0, 8, reduce_aiv=48, sample_markers=True, all_rank_sync_each_iteration=True
        )

    blocks = parse()
    assert [[s["comm_us"] for s in block["samples"]] for block in blocks] == [["3", "4"], ["9", "10"]]
    ops.reverse()
    with pytest.raises(ValueError):
        parse()


@pytest.mark.parametrize("ep", [2, 4, 8, 16, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("aiv", [8, 16, 20, 32, 64])
def test_admission_and_unique_candidates(ep, aiv):
    group = min(8, ep)
    configs = sweep.candidates(ep, aiv, group)
    assert configs
    assert len({c["id"] for c in configs}) == len(configs)
    for c in configs:
        owners = ((ep - 1) + c["peers"] - 1) // c["peers"]
        assert c["payload_aivs"] == owners * c["workers"] <= aiv
        assert owners * c["workers"] * c["qps"] <= 32
        assert c["workers"] == 1 or c["qps"] == 1
        if c["peers"] == 64:
            assert ep == 512 and c["workers"] == c["qps"] == 1
        assert c["order"] == "rank"


def test_rank_candidates_and_auto_baseline():
    configs = sweep.candidates(64, 32, 8)
    assert configs[0]["id"] == "rank_p4_w1_q1_v32"
    assert {c["order"] for c in configs} == {"rank"}
    ep128 = sweep.candidates(128, 8, 16)
    assert ep128[0]["id"] == "rank_p16_w1_q1_v32"
    assert ep128[0]["payload_aivs"] == 8
    assert all(c["order"] == "rank" for c in ep128)
    for cores, peers in ((8, 32), (32, 16)):
        ep256 = sweep.candidates(256, cores, 16)
        assert ep256[0]["peers"] == peers and ep256[0]["workers"] == ep256[0]["qps"] == 1
    for cores, peers, senders in ((8, 64, 8), (16, 64, 8), (30, 64, 8), (32, 16, 32), (64, 16, 32)):
        ep512 = sweep.candidates(512, cores, 16)
        assert ep512[0]["id"] == f"rank_p{peers}_w1_q1_v32"
        assert ep512[0]["payload_aivs"] == senders
    for cores in (2, 4, 6):
        with pytest.raises(ValueError, match="communication cores"):
            sweep.candidates(64, cores, 16)


@pytest.mark.parametrize("ep", [4, 8, 16, 32])
@pytest.mark.parametrize("aiv", [8, 20])
def test_modes_keep_identity_and_prune_only_equivalent_spare_copy(ep, aiv):
    base = sweep.candidates(ep, aiv, min(8, ep))
    combined = sweep.combine_candidates(base, sweep.SELF_COPY_MODES, aiv)
    assert len({c["id"] for c in combined}) == len(combined)
    assert len([c for c in combined if c["self_copy_mode"] == "default"]) == len(base)
    assert len([c for c in combined if c["self_copy_mode"] == "self_copy_after_submit"]) == len(base)
    assert len([c for c in combined if c["self_copy_mode"] == "parallel_self_copy"]) == sum(
        c["payload_aivs"] < aiv for c in base
    )
    assert len(sweep.combine_candidates(base, ["parallel_self_copy"], aiv)) == len(base)


def test_mode_switch_drains_work_and_clears_previous_flags(monkeypatch):
    events = []
    monkeypatch.setenv(sweep.COMBINE_SELF_COPY_ENV, "1")
    monkeypatch.setenv(sweep.COMBINE_AFTER_SUBMIT_ENV, "1")
    torch = SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: events.append("drain")))
    buffer = object()

    def configure(actual_buffer, config):
        assert actual_buffer is buffer
        assert events[-1] == "drain"
        events.append((os.environ[sweep.COMBINE_SELF_COPY_ENV], os.environ[sweep.COMBINE_AFTER_SUBMIT_ENV]))

    monkeypatch.setattr(sweep, "configure", configure)
    for mode in ("self_copy_after_submit", "parallel_self_copy", "default", "self_copy_after_submit"):
        sweep.activate_candidate(torch, buffer, {"self_copy_mode": mode})
    sweep.activate_candidate(torch, buffer, {"id": "dispatch"})
    assert events[1::2] == [("0", "1"), ("1", "0"), ("0", "0"), ("0", "1"), ("0", "0")]


def test_multi_mode_cli_and_conflicts():
    assert sweep.parse_args(["--ep-size", "512"]).experts == 512
    args = sweep.parse_args(["--combine-self-copy-modes", *sweep.SELF_COPY_MODES])
    assert args.combine_self_copy_modes == list(sweep.SELF_COPY_MODES)
    for argv in (
        ["--combine-self-copy-modes", "default", "default"],
        ["--combine-self-copy-modes", "default", "--combine-self-copy-after-submit"],
        ["--combine-parallel-self-copy", "--combine-self-copy-after-submit"],
        ["--include-weighted-combine", "--combine-parallel-self-copy"],
        ["--strategies", "rank_p1_w1_q1_v32", "--smoke"],
    ):
        with pytest.raises(SystemExit):
            sweep.parse_args(argv)


def test_extended_visit_scan_keeps_qp_reservation_fixed(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sweep",
            "--ep-size",
            "64",
            "--ranks-per-group",
            "16",
            "--case",
            "8192,6144,8,8",
            "--visits",
            "32",
            "64",
            "128",
            "--strategies",
            "rank_p8_w1_q1_v32",
            "rank_p8_w1_q1_v64",
            "rank_p8_w1_q1_v128",
            "--plan-only",
        ],
    )
    sweep.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["qp_reservation"] == "tuning_union"
    assert {c["visit"] for c in plan["plans"][0]["configs"]} == {32, 64, 128}
    for bad in (0, 33, 96, 129, 256):
        with pytest.raises(SystemExit):
            sweep.parse_args(["--visits", str(bad)])


def test_weighted_fixed_strategy_plan(tmp_path, monkeypatch, capsys):
    argv = [
        "sweep",
        "--ep-size",
        "8",
        "--case",
        "8192,2816,8,32",
        "--include-weighted-combine",
        "--strategies",
        "rank_p1_w1_q1_v32",
        "--combine-self-copy-modes",
        *sweep.SELF_COPY_MODES,
        "--plan-only",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    sweep.main()
    plan = json.loads(capsys.readouterr().out)["plans"][0]
    ops = plan["operations"]
    assert len(ops["cached_dispatch"]) == 1
    assert len(ops["combine_unweighted"]) == 3
    assert {c["self_copy_mode"] for c in ops["combine_weighted"]} == {"default", "self_copy_after_submit"}
    assert all(
        c["order"] == "rank" and c["peers"] == c["workers"] == c["qps"] == 1 and c["visit"] == 32
        for cs in ops.values()
        for c in cs
    )
    argv[argv.index("rank_p1_w1_q1_v32")] = "group_p1_w99_q1_v32"
    with pytest.raises(ValueError, match="invalid strategies"):
        sweep.main()


def test_weighted_replay_modes():
    c = sweep.candidates(8, 32, 8)[0]
    legal = {c["id"]: c}
    for mode in ("default", "self_copy_after_submit"):
        candidate = sweep.combine_candidates([c], [mode], 32, weighted=True)[0]
        assert sweep.replay_config(candidate, "combine_weighted", {}, legal) == candidate
        with pytest.raises(ValueError, match="does not support"):
            sweep.replay_config(candidate, "combine_weighted", {}, legal, "parallel_self_copy")


def test_cli_plan_without_framework():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "benchmarks/clos/bench_fast_sweep.py"),
            "--ep-size",
            "4",
            "--case",
            "2048,6144,8,20",
            "--plan-only",
            "--smoke",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert '"hidden": 6144' in result.stdout


@pytest.mark.parametrize("case", ["0,2816,8,32", "8192,2816,8,3", "8192,2817,8,32", "1,2,3"])
def test_bad_shapes(case):
    with pytest.raises(SystemExit):
        sweep.parse_args(["--case", case])


def test_replay_rejects_incomplete_or_illegal_strategy(tmp_path, monkeypatch, capsys):
    shape = sweep.parse_shape("2048,6144,8,20")
    configs = sweep.candidates(4, 20, 4)
    selected = {
        "cached_dispatch": {"winner": {"config": configs[0]}},
        "combine_unweighted": {"winner": {"config": configs[-1]}},
    }
    report = dict(
        ep=4,
        experts=256,
        seed=20260823,
        ranks_per_group=4,
        huge_pages=True,
        flush_l2=False,
        results=[dict(shape=shape, operations=selected)],
    )
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    argv = ["sweep", "--ep-size", "4", "--case", "2048,6144,8,20", "--plan-only", "--replay-report", str(path)]
    monkeypatch.setattr(sys, "argv", argv)
    sweep.main()
    plan = json.loads(capsys.readouterr().out)["plans"][0]
    assert len(plan["configs"]) == 2
    assert plan["operations"]["cached_dispatch"] == [configs[0]]
    assert plan["operations"]["combine_unweighted"] == sweep.combine_candidates([configs[-1]], ["default"], 20)
    selected["combine_unweighted"]["winner"]["config"] = configs[-1] | {"qps": 99}
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="invalid candidate"):
        sweep.main()
    report["flush_l2"] = True
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="settings must match"):
        sweep.main()


def test_replay_preserves_old_and_new_modes():
    config = sweep.candidates(4, 8, 4)[0]
    legal = {config["id"]: config}
    for mode in sweep.SELF_COPY_MODES:
        old = dict(
            combine_parallel_self_copy=mode == "parallel_self_copy",
            combine_self_copy_after_submit=mode == "self_copy_after_submit",
        )
        expected = sweep.combine_candidates([config], [mode], 8)[0]
        assert sweep.replay_config(config, "combine_unweighted", old, legal) == expected
        assert sweep.replay_config(expected, "combine_unweighted", {}, legal) == expected
        overridden = sweep.replay_config(expected, "combine_unweighted", {}, legal, "default")
        assert overridden["self_copy_mode"] == "default"
        with pytest.raises(ValueError, match="invalid candidate"):
            sweep.replay_config(expected | {"id": config["id"]}, "combine_unweighted", {}, legal)
        with pytest.raises(ValueError, match="invalid candidate"):
            sweep.replay_config(expected, "cached_dispatch", {}, legal)


@pytest.mark.parametrize("weighted", [False, True])
def test_full_runner_reuses_one_buffer_across_aiv_and_modes(tmp_path, monkeypatch, weighted):
    """Exercise orchestration without NPU; this is not kernel validation."""
    from types import ModuleType
    import weakref

    class Tensor:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __getitem__(self, key):
            return self

        def __ne__(self, other):
            return self

        def __floordiv__(self, other):
            return self

        def __int__(self):
            return 0

    tensor = Tensor()
    instances, measured, configured = [], [], []
    receive_indices = []

    class Buffer:
        @staticmethod
        def get_buffer_size_hint(group, capacity, hidden, topk, *, transport):
            assert transport == "udma"
            return 1024

        def __init__(self, *args, **kwargs):
            instances.append(self)
            self.destroyed = False

        def dispatch(self, *args, **kwargs):
            weights = tensor if kwargs.get("topk_weights") is not None else None
            idx = None
            if "handle" not in kwargs:
                idx = Tensor()
                receive_indices.append(weakref.ref(idx))
            return tensor, idx, weights, SimpleNamespace(num_recv_tokens=8192), tensor

        def combine(self, *args, **kwargs):
            return tensor, tensor

        def destroy(self):
            self.destroyed = True

    group = SimpleNamespace(agree=lambda value: None)
    torch = ModuleType("torch")
    torch.npu = SimpleNamespace(set_device=lambda d: None, synchronize=lambda: None, empty_cache=lambda: None)
    torch.Generator = lambda: tensor
    torch.rand = torch.randn = lambda *a, **kw: tensor
    torch.bfloat16 = "bf16"
    torch.float32 = "fp32"
    dist = ModuleType("torch.distributed")
    dist.TCPStore = lambda *a, **kw: object()
    torch.distributed = dist
    names = [
        "deep_ep",
        "deep_ep.backends",
        "deep_ep.backends.direct",
        "deep_ep.backends.direct.buffer",
        "deep_ep.backends.direct.elastic",
        "deep_ep.backends.direct.dtypes",
        "torch_npu",
    ]
    for name in names:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    elastic = sys.modules["deep_ep.backends.direct.elastic"]
    elastic.ElasticBuffer = Buffer
    elastic.__file__ = str(tmp_path / "elastic.py")
    (tmp_path / "elastic.py").write_text("# fake")
    native = tmp_path / "_clos_C.so"
    native.write_bytes(b"fake")
    (tmp_path / "libdeepep_clos_kernels.so").write_bytes(b"fake")
    (tmp_path / ".libs").mkdir()
    (tmp_path / ".libs/libshmem.so").write_bytes(b"fake")
    sys.modules["deep_ep.backends.direct.dtypes"].topk_idx_t = "int64"
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: SimpleNamespace(origin=str(native)))
    monkeypatch.setattr(sweep, "StoreGroup", lambda *a: group)
    monkeypatch.setattr(sweep, "configure", lambda b, c: configured.append((b, c)))
    for name, value in {
        "RANK": "0",
        "WORLD_SIZE": "4",
        "LOCAL_RANK": "0",
        "MASTER_ADDR": "localhost",
        sweep.COMBINE_SELF_COPY_ENV: "0",
        sweep.COMBINE_AFTER_SUBMIT_ENV: "0",
        "DEEPEP_CLOS_TUNING_SESSION": "0",
    }.items():
        monkeypatch.setenv(name, value)

    def measure(torch, torch_npu, buffer, group, args, directory, op, configs, invoke, logical_bytes, samples):
        assert receive_indices and receive_indices[-1]() is None
        measured.append((op, directory.name, configs))
        if op != "cached_dispatch":
            assert logical_bytes == 8192 * (2816 * 2 + (8 * 4 if op == "combine_weighted" else 0))
        for c in configs:
            sweep.activate_candidate(torch, buffer, c)
            invoke()
        return [
            dict(config=c, GBps=100 + i, mean_us=10, samples_per_rank=samples)
            for i, c in reversed(list(enumerate(configs)))
        ]

    monkeypatch.setattr(sweep, "measure", measure)
    out = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sweep",
            "--ep-size",
            "4",
            "--case",
            "8192,2816,8,8",
            "--case",
            "8192,2816,8,20",
            "--smoke",
            "--output",
            str(out),
            "--combine-self-copy-modes",
            *sweep.SELF_COPY_MODES,
        ]
        + (["--include-weighted-combine"] if weighted else []),
    )
    sweep.main()
    assert len(instances) == 1 and instances[0].destroyed
    assert all(b is instances[0] for b, c in configured)
    coarse = [(op, cs) for op, name, cs in measured if name.endswith("_coarse")]
    assert len(coarse) == (6 if weighted else 4)  # dispatch is not repeated per mode
    for op, cs in coarse:
        if op == "cached_dispatch":
            assert all("self_copy_mode" not in c for c in cs)
        elif op == "combine_unweighted":
            assert {c["self_copy_mode"] for c in cs} == set(sweep.SELF_COPY_MODES)
        else:
            assert {c["self_copy_mode"] for c in cs} == {"default", "self_copy_after_submit"}
    report = json.loads((out / "report.json").read_text())
    assert report["buffer_initializations"] == 1 and len(report["results"]) == 2
    for result in report["results"]:
        winner = result["operations"]["combine_unweighted"]["winner"]
        assert "self_copy_mode" in winner["config"] and len(winner["repeats"]) == 2
        assert ("combine_weighted" in result["operations"]) == weighted
        if weighted:
            assert result["operations"]["combine_weighted"]["logical_row_bytes"] == 5664


@pytest.mark.parametrize("op", ["cached_dispatch", "combine_unweighted", "combine_weighted"])
def test_profile_stage_separation_and_missing_sample(tmp_path, op):
    combine = op != "cached_dispatch"
    names = ["cached_notify_combine_kernel"]
    names += (
        ["cached_notify_combine_kernel", "direct_combine_udma_comm_kernel", "direct_combine_udma_reduce_kernel"]
        if combine
        else ["cached_notify_dispatch_kernel", "direct_dispatch_udma_kernel"]
    )
    warmup, samples = 2, 3
    calls = warmup + samples + 2 + 4
    path = tmp_path / "kernel_details.csv"
    rows = []
    for call in range(calls):
        for stage, name in enumerate(names):
            rows.append(
                {
                    "Name": name,
                    "Start Time(us)": call * 10000 + stage * 1000,
                    "Duration(us)": [100, 200, 300, 400][stage],
                }
            )

    def save():
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    save()
    result = sweep.parse_capture(tmp_path, op, [{"id": "test"}], warmup, samples)[0]
    assert result["mean_us"] == 300
    assert result["barrier_us"] == 100
    assert result["notify_us"] == 200
    assert result["reduce_us"] == (400 if combine else 0)
    rows.pop()
    save()
    with pytest.raises(RuntimeError, match="incomplete capture"):
        sweep.parse_capture(tmp_path, op, [{"id": "test"}], warmup, samples)


def test_production_qp_union_covers_all_schedules(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler required for production QP union execution")
    harness = tmp_path / "coverage.cpp"
    harness.write_text(
        r"""
#include "common/udma_schedule.h"
#include <cassert>
#include <cstdio>
using namespace ascend_deepep::udma;
int main() {
  for (uint32_t world : {2U,4U,8U,16U,32U,64U,128U,256U,512U})
  for (uint32_t group : {1U,2U,4U,8U,16U,32U}) {
    if (group > world || world % group) continue;
    for (uint32_t rank=0; rank<world; ++rank)
    for (uint32_t peer=0; peer<world; ++peer) {
      const auto mask=TuningPeerMask(rank,peer,world,group);
      assert(mask==TuningPeerMask(peer,rank,world,group));
      if (rank==peer) { assert(mask==0); continue; }
      assert(mask & 1);
      for (uint32_t order=0; order==0; ++order)
      for (uint32_t peers : {1U,2U,4U,8U,16U,32U,64U})
      for (uint32_t lanes : {1U,2U}) {
        if (peers==64 && (world!=512 || lanes!=1)) continue;
        const auto workers=Workers(world,peers,order,group);
        if (workers*lanes>32) continue;
        const auto owner=Owner(rank,peer,world,peers,order,group);
        assert(owner<workers);
        for (uint32_t lane=0;lane<lanes;++lane)
          assert(mask & (uint64_t{1} << (owner*lanes+lane)));
      }
    }
  }
  std::puts("QP_UNION_OK");
}
""".replace("#include <cstdio>", "#include <cstdio>\n#include <initializer_list>")
    )
    binary = tmp_path / "coverage"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-I" + str(ROOT / "csrc/direct"),
            str(harness),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    try:
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60, check=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise
    assert "QP_UNION_OK" in result.stdout


def test_exact_qp_reservation_matches_worker_assignment(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler required")
    harness = tmp_path / "reservation.cpp"
    harness.write_text(r"""
#include "runtime/udma_qp_reservation.h"
#include <cassert>
#include <iostream>
using namespace ascend_deepep::udma;
// These checks execute during compilation even when Windows blocks the EXE.
constexpr bool pair_coverage(uint32_t world,uint32_t group,uint32_t order,uint32_t p,uint32_t lanes,
                             uint32_t rank,uint32_t peer) {
  uint64_t expected=0;
  for (uint32_t src : {rank,peer})
  for (uint32_t owner=0;owner<Workers(world,p,order,group);++owner)
  for (uint32_t i=0;i<WorkerCount(src,world,owner,p,order,group);++i) {
    const auto dst=WorkerPeer(src,world,owner,p,i,order,group,lanes);
    if (dst==(src==rank ? peer : rank)) for(uint32_t lane=0;lane<lanes;++lane)
      expected |= uint64_t{1}<<(owner*lanes+lane);
  }
  const auto actual=QpReservation::Mask(rank,peer,world,group,order,p,lanes);
  return actual==expected && actual==QpReservation::Mask(peer,rank,world,group,order,p,lanes);
}
static_assert(pair_coverage(4,4,0,1,2,0,3));
static_assert(pair_coverage(8,8,0,2,1,0,7));
static_assert(pair_coverage(16,16,0,2,2,3,15));
static_assert(pair_coverage(32,16,0,4,1,0,31));
static_assert(pair_coverage(64,16,0,8,1,0,63));
static_assert(pair_coverage(256,16,0,32,2,17,255));
static_assert(pair_coverage(128,16,0,16,1,17,127));
static_assert(pair_coverage(128,16,0,16,2,127,0));
static_assert(Workers(128,16)==8);
static_assert(DispatchLiveSendUbBytes(16,1)==23200);
static_assert(DispatchLiveSendUbBytes(16,2)==26784);
static_assert(pair_coverage(256,16,0,32,1,127,255));
static_assert(pair_coverage(512,16,0,64,1,511,0));
static_assert(pair_coverage(512,16,0,32,1,256,255));
static_assert(pair_coverage(512,16,0,16,1,0,511));
static_assert(ValidPeers(64) && !ValidPeers(0) && !ValidPeers(48) && !ValidPeers(128));
static_assert(MaxRankPeers(256,1)==32 && MaxRankPeers(512,1)==64 && MaxRankPeers(512,2)==32);
static_assert(Workers(512,64)==8 && WorkerCount(511,512,7,64)==63);
static_assert(RankPeerCapacity(64)==64 && DispatchLiveSendUbBytes(64,1)==83104);
static_assert(DispatchMetadataScratchOffset(64,1,512,64)==101536);
static_assert(pair_coverage(64,16,0,8,1,0,0));
static_assert(WorkerPeer(0,128,0,16,0,kXorRankOrder)==16);
static_assert(WorkerPeer(16,128,0,8,0,kXorRankOrder)==0);
static_assert(WorkerPeer(0,128,8,8,0,kXorRankOrder)==24);
static_assert(WorkerPeer(0,128,15,8,6,kXorRankOrder)==15);
static_assert(WorkerPeer(0,256,0,32,0,kXorRankOrder)==16);
static_assert(WorkerPeer(0,256,8,16,0,kXorRankOrder)==32);
static_assert(WorkerPeer(0,256,7,16,15,kXorRankOrder)==255);
static_assert(WorkerPeer(0,256,15,16,14,kXorRankOrder)==15);
static_assert(!UseXorOrder(256,8,kXorRankOrder));
static_assert(WorkerPeer(0,16,1,2,0,kXorRankOrder,16,1)==3);
static_assert(WorkerPeer(0,16,1,2,0,kXorRankOrder,16,2)==5);
static_assert(WorkerPeer(0,120,0,8,0,kXorRankOrder)==1);
static_assert(QpReservation::Mask(0,16,128,16,kXorRankOrder,16,1)==1);
static_assert(QpReservation::Mask(0,32,128,16,kXorRankOrder,8,1)==2);
static_assert(pair_coverage(16,16,kXorRankOrder,2,2,3,15));
static_assert(pair_coverage(512,16,kXorRankOrder,64,1,511,0));
static_assert(pair_coverage(512,16,kXorRankOrder,16,1,0,511));
static_assert(WorkerPeer(0,512,8,16,0,kXorRankOrder)==32);
static_assert(WorkerPeer(0,512,16,16,0,kXorRankOrder)==48);
static_assert(WorkerPeer(0,512,24,16,0,kXorRankOrder)==64);
static_assert(WorkerPeer(0,512,31,16,14,kXorRankOrder)==15);
static_assert(!UseXorOrder(512,32,kXorRankOrder));
static_assert(MetadataFirst(512,64,16,kXorRankOrder,16,1)==8);

struct Schedule { uint32_t p, lanes; };
void check_reservation(uint32_t world, std::initializer_list<Schedule> plans, uint32_t channels=0, uint32_t qp0=0) {
  const uint32_t group = world<16 ? world : world%16==0 ? 16 : 8;
  std::string spec;
  for (auto [p,lanes] : plans) {
    if (!spec.empty()) spec += ";";
    spec += "rank:"+std::to_string(p)+":"+std::to_string(lanes)+":1";
  }
  std::vector<QpReservation> reservations;
  for (uint32_t rank=0; rank<world; ++rank) reservations.emplace_back(spec,rank,world,group);
  std::vector<std::vector<uint64_t>> expected(world, std::vector<uint64_t>(world));
  // Accumulate each sender's bits at both endpoints independently of Host Owner().
  for (uint32_t src=0; src<world; ++src) {
    const auto& res=reservations[src];
    const auto order=res.DeviceOrder();
    assert(res.ExplicitQps() && order==kXorRankOrder);
    for (auto [p,lanes] : plans) {
      assert(res.Allows(kRankOrder,p,1,lanes) && res.Allows(kRankOrder,p,lanes,1));
      std::vector<bool> seen(world);
      uint32_t count=0;
      for (uint32_t owner=0; owner<Workers(world,p); ++owner)
      for (uint32_t i=0; i<WorkerCount(src,world,owner,p); ++i) {
        const auto dst=WorkerPeer(src,world,owner,p,i,order,group,lanes);
        assert(src!=dst && dst<world && !seen[dst]);
        seen[dst]=true;
        ++count;
        assert(Owner(src,dst,world,p,order,group,lanes)==owner);
        if (UseXorOrder(world,p,order)) {
          assert(WorkerPeer(dst,world,owner,p,i,order,group,lanes)==src);
          if ((world==256 && p==32) || (world==512 && p==64)) {
            assert(WorkerPeer(src,world,owner+8*(i/16),16,i%16,order,group,lanes)==dst);
          }
        } else {
          assert(dst==(src+1+owner*p+i)%world);
        }
        for (uint32_t lane=0; lane<lanes; ++lane) {
          const auto bit=uint64_t{1}<<(owner*lanes+lane);
          expected[src][dst] |= bit;
          expected[dst][src] |= bit;
        }
      }
      assert(count==world-1);
    }
  }
  for (uint32_t rank=0; rank<world; ++rank) {
    assert(reservations[rank].Masks()==expected[rank]);
    uint32_t entries=0, zero=0;
    for (uint32_t peer=0; peer<world; ++peer) {
      const auto mask=expected[rank][peer];
      assert(mask==reservations[peer].Masks()[rank]);
      assert((mask==0)==(rank==peer) && (mask>>32)==0);
      zero+=mask&1;
      for (auto bits=mask; bits; bits&=bits-1) ++entries;
    }
    if (channels) assert(entries==channels && zero==qp0);
    if (world==512 && channels) assert(!reservations[rank].Allows(kRankOrder,32,1,1));
  }
}
int main() {
  assert(!QpReservation().ExplicitQps() && QpReservation().DeviceOrder()==kRankOrder);
  check_reservation(16,{{2,1},{2,2},{4,2}},44,4);
  check_reservation(32,{{4,1}},31,4);
  check_reservation(64,{{4,1},{8,1}},94,8);
  check_reservation(120,{{4,1},{8,1},{16,1}},667,32);
  check_reservation(128,{{8,1},{16,1}},190,16);
  check_reservation(256,{{16,1},{32,1}},382,32);
  check_reservation(512,{{16,1},{64,1}},894,64);
  for (uint32_t world : {4U,8U,16U,32U,64U,128U,256U,512U})
  for (uint32_t p : {1U,2U,4U,8U,16U,32U,64U})
  for (uint32_t lanes : {1U,2U}) {
    if (p>MaxRankPeers(world,lanes) || Workers(world,p)*lanes>32) continue;
    check_reservation(world,{{p,lanes}});
  }
  const QpReservation narrow("rank:8:1:1",0,64,16);
  assert(!narrow.Allows(0,4,1,1));
  assert(!narrow.Allows(0,8,1,2));
  const QpReservation both("rank:8:1:1;rank:4:1:1",0,64,16);
  assert(both.Allows(0,8,1,1) && both.Allows(0,4,1,1));
  const QpReservation p16("rank:16:1:1",0,128,16);
  assert(p16.Allows(0,16,1,1));
  assert(!p16.Allows(0,8,1,1) && !p16.Allows(0,16,1,2));
  assert(!p16.Allows(1,16,1,1) && !p16.Allows(3,16,1,1));
  const QpReservation ab("rank:16:1:1;rank:32:1:1",0,256,16);
  assert(ab.Allows(0,16,1,1) && ab.Allows(0,32,1,1));
  const QpReservation p32("rank:32:1:1",0,256,16);
  assert(p32.Allows(0,32,1,1) && !p32.Allows(0,16,1,1));
  const QpReservation all512("rank:16:1:1;rank:64:1:1",511,512,16);
  assert(all512.Allows(0,16,1,1) && !all512.Allows(0,32,1,1) && all512.Allows(0,64,1,1));
  assert(!all512.Allows(0,64,2,1) && !all512.Allows(0,64,1,2));
  const QpReservation p64("rank:64:1:1",511,512,16);
  assert(p64.Allows(0,64,1,1) && !p64.Allows(0,32,1,1));
  assert(!QpReservation("rank:32:1:1",511,512,16).Allows(0,64,1,1));
  for (const auto* bad : {"rank:64:2:1", "rank:64:1:2", "rank:8:1:1"}) {
    bool rejected=false;
    try { QpReservation unused(bad,0,512,16); } catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected);
  }
  for (const auto world : {256U,513U}) {
    bool rejected=false;
    try { QpReservation unused("rank:64:1:1",0,world,1); } catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected);
  }
  static_assert(DispatchLiveSendUbBytes(32,1)==43168);
  static_assert(DispatchLiveSendUbBytes(32,2)==50336);
  static_assert(RankPeerCapacity(4)==8 && RankPeerCapacity(16)==16 && RankPeerCapacity(32)==32);
  for (const auto* bad : {"rank:0:1:1","rank:8:2:2","rank:8:1:1;","rank:8:1", "rank:8:1:1:1", "rank:-1:1:1", "unknown:8:1:1", "group:16:1:1", "group_round_robin:16:1:1", ";"}) {
    bool rejected=false;
    try { QpReservation unused(bad,0,64,16); } catch (const std::invalid_argument&) { rejected=true; }
    assert(rejected);
  }
  assert(QpReservation().Masks().empty());
  assert(!QpReservation().Allows(3,4,2,1));
  assert(QpReservation().Allows(0,4,2,1));
  for (uint32_t world : {32U,64U}) {
    QpReservation r(world==32 ? "rank:4:1:1" : "rank:8:1:1",0,world,16);
    uint32_t before=0,after=0;
    for (uint32_t peer=0;peer<world;++peer) for (uint32_t bit=0;bit<32;++bit) {
      before+=(TuningPeerMask(0,peer,world,16)>>bit)&1;
      after+=(r.Masks()[peer]>>bit)&1;
    }
    assert(after<before);
    std::cout << "EP" << world << " peer-QP entries " << before << " -> " << after << '\n';
  }
  std::cout << "QP_RESERVATION_OK\n";
}
""")
    binary = tmp_path / "reservation.exe"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-UNDEBUG", "-I" + str(ROOT / "csrc/direct"), str(harness), "-o", str(binary)],
        check=True,
        capture_output=True,
        timeout=90,
    )
    try:
        result = subprocess.run([str(binary)], capture_output=True, text=True, check=True, timeout=90)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise
    assert "QP_RESERVATION_OK" in result.stdout
    print(result.stdout)
