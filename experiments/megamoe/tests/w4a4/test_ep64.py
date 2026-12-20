"""Check packaged LL cases on CPU and optionally verify existing 64-rank benchmark output."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from deep_ep_experimental.megamoe.benchmark import check_hybrid_schedule, flash_options, load_config
from deep_ep_experimental.megamoe.clock_align import calibrated_bases

from . import BATCHES

WORLD = 64


@pytest.fixture(params=[f"ep64_ll_{mode}_e{e}" for mode in ("a8w4", "a4w4") for e in (384, 448)])
def ll_case(request):
    name = request.param
    cfg = load_config(name)
    mode = cfg["numerics"].removeprefix("deepgemm-")
    assert name == f"ep64_ll_{mode}_e{cfg['model']['num_experts']}"
    assert tuple(cfg["bs_values"]) == BATCHES
    assert (cfg["warmup"], cfg["iters"], cfg["seed"]) == (10, 30, 1234)
    assert cfg["shared_weight_bits"] == 8 and cfg["model"]["num_shared_experts"] == 1
    assert (cfg["model"]["hidden"], cfg["model"]["intermediate_hidden"], cfg["model"]["num_topk"]) == (5120, 2304, 6)
    assert flash_options(cfg, WORLD, mode) == {"hybrid_ll": True, "combine_transport": "hybrid"}
    return name, cfg, mode


def test_ll_rejects_transport_fallback(ll_case):
    _, cfg, mode = ll_case
    opts = flash_options(cfg, WORLD, mode)
    schedule = dict(
        hybrid_ll=1,
        peer_put=1,
        routed_bits=4 if mode == "a4w4" else 8,
        combine_banks=2,
        combine_bank_bytes=60 << 20,
        ctp_owners=32,
        ctp_planes=2,
    )
    check_hybrid_schedule(opts, {"flash_schedule": schedule}, cfg["model"], mode, True)
    for field in schedule:
        with pytest.raises(RuntimeError, match="Invalid EP64 LL transport"):
            check_hybrid_schedule(opts, {"flash_schedule": {**schedule, field: 0}}, cfg["model"], mode, True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rank_max_percentiles(samples, iterations):
    """Use every measured launch, independently of the default tail-half mean."""
    assert len(samples) == WORLD and all(len(rank) == iterations for rank in samples)
    maxima = []
    for step in zip(*samples):
        calibrated_bases({rank: item["clock_alignment"] for rank, item in enumerate(step)})
        durations = [item["duration_us"] for item in step]
        assert all(0 < t < float("inf") for t in durations)
        maxima.append(max(durations))
    return np.percentile(maxima, (50, 95))


def test_percentiles_include_early_rounds_and_rotating_stragglers():
    def sample(rank, t):
        record = dict(
            rank=rank,
            cycles_per_us=1000,
            reference_cycle=10,
            offset_cycles=0,
            entered_cycle=8,
            release_cycle=11,
            error_bound_cycles=0,
            release_skew_cycles=0,
        )
        return dict(duration_us=t, clock_alignment=record)

    ranks = [[sample(r, 10 if r == 0 else 1), sample(r, 6 if r == 63 else 1)] for r in range(WORLD)]
    assert rank_max_percentiles(ranks, 2) == pytest.approx([8, 9.8])
    with pytest.raises(AssertionError):
        rank_max_percentiles(ranks[:-1], 2)
    ranks[0][0]["duration_us"] = float("nan")
    with pytest.raises(AssertionError):
        rank_max_percentiles(ranks, 2)


@pytest.mark.skipif(not os.getenv("DEEPEP_EP64_RESULTS"), reason="requires EP64 LL benchmark archives")
def test_ll_results(ll_case):
    name, cfg, mode = ll_case
    root = Path(os.environ["DEEPEP_EP64_RESULTS"])
    sources = set()
    for phase in ("accuracy", "perf"):
        for rank in range(WORLD):
            manifest = read(root / f"{phase}-{name}" / f"rank_{rank}" / "manifest.json")
            assert (manifest["rank"], manifest["ep_size"], manifest["mode"]) == (rank, WORLD, phase)
            assert manifest["config"] == cfg and manifest["input"] == "fp8" and manifest["routing"] == "balanced"
            assert manifest["owner"] == "SymmBuffer.mixed_ll" and manifest["kernel_variant"] == "hybrid_ll"
            assert manifest["device_communication"] == "mte+ctp" and manifest["peer_queues_reserved"] is True
            assert manifest["routed_gmm1"] == manifest["routed_gmm2"] == mode and manifest["shared_mode"] == "a8w8"
            assert not manifest["paired_timer"] and manifest["clock_align"] is (phase == "perf")
            assert manifest["clock_align_lead_us"] == 200000
            sources.add(manifest["build"]["source_sha256"])
    assert len(sources) == 1 and all(sources)
    for bs in BATCHES:
        reports = read(root / f"accuracy-{name}" / "rank_0" / f"bs_{bs}" / "accuracy.json")
        check_accuracy(reports, bs, cfg["model"]["hidden"], mode)
        folders = [root / f"perf-{name}" / f"rank_{rank}" / f"bs_{bs}" for rank in range(WORLD)]
        samples = [read(folder / "kernel_samples.json") for folder in folders]
        p50, p95 = rank_max_percentiles(samples, cfg["iters"])
        print(f"{name} BS={bs} P50={p50:.3f} us P95={p95:.3f} us")


def check_accuracy(reports, bs, hidden, routed):
    assert sorted(r["rank"] for r in reports) == list(range(WORLD))
    for row in reports:
        assert row["numerical_contract"] == f"deepgemm_{routed}_pre_quant_v1"
        assert row["policy"] == "cpu_mixed_error"
        assert row["checked_token_count"] == row["total_tokens"] == bs
        assert row["elements"] == bs * hidden
        assert (row["diff_thd"], row["pct_thd"], row["max_diff"]) == (0.01, 0.05, 0.1)
        assert row["passed"] is True and row["finite"] is True
        assert 0 <= row["relative_rmse"] <= row["relative_rmse_limit"] == 0.02
        assert 0 <= row["max_token_relative_rmse"] <= row["token_relative_rmse_limit"] == 0.02
        assert row["token_rmse_atol"] == 2.0**-14
        assert type(row["worst_token_index"]) is int and 0 <= row["worst_token_index"] < bs
        assert row["counts_equal"] is True and row["cumulative_counts_equal"] is True
        assert 0 <= row["bad_elements"] <= 0.05 * row["elements"]
        assert 0 <= row["max_mixed_error"] <= 0.1


def test_reject_missing_ranks_sampled_tokens_and_incorrect_counts():
    reports = [
        dict(
            rank=rank,
            numerical_contract="deepgemm_a4w4_pre_quant_v1",
            policy="cpu_mixed_error",
            checked_token_count=32,
            total_tokens=32,
            elements=32 * 5120,
            bad_elements=0,
            max_mixed_error=0,
            relative_rmse=0.02,
            relative_rmse_limit=0.02,
            max_token_relative_rmse=0.019,
            token_relative_rmse_limit=0.02,
            token_rmse_atol=2.0**-14,
            worst_token_index=31,
            diff_thd=0.01,
            pct_thd=0.05,
            max_diff=0.1,
            passed=True,
            finite=True,
            counts_equal=True,
            cumulative_counts_equal=True,
        )
        for rank in range(WORLD)
    ]
    check_accuracy(reports, 32, 5120, "a4w4")
    with pytest.raises(AssertionError):
        check_accuracy(reports[:-1], 32, 5120, "a4w4")
    with pytest.raises(AssertionError):
        check_accuracy(reports, 32, 5120, "a8w4")
    for change in (
        dict(rank=0),
        dict(checked_token_count=2),
        dict(counts_equal=False),
        dict(cumulative_counts_equal=False),
        dict(bad_elements=8193),
        dict(max_mixed_error=0.101),
        dict(relative_rmse=0.021),
        dict(relative_rmse_limit=0.5),
        dict(max_token_relative_rmse=0.3),
        dict(token_relative_rmse_limit=0.3),
        dict(token_rmse_atol=0.01),
        dict(worst_token_index=32),
    ):
        with pytest.raises(AssertionError):
            check_accuracy([*reports[:-1], {**reports[-1], **change}], 32, 5120, "a4w4")
