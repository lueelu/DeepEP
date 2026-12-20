"""CPU checks for the Flash cascade shipped with the DeepEP source tree."""

import json
from pathlib import Path

import numpy as np
import pytest

from deep_ep_experimental.megamoe import benchmark
from experiments.megamoe.flash_cascade import accuracy, report


@pytest.mark.parametrize("ep,experts", [(8, 384), (64, 448)])
def test_balanced_routes_preserve_token_slots(ep, experts):
    config = benchmark.load_config(Path(__file__).parent / "w4a4" / f"flash_ep64_e{experts}.json")
    _, ids, weights = benchmark.inputs(config, ep - 1, 32, world=ep)
    order, reverse = accuracy.route_order(ids, experts, ep)
    owners = ids.ravel() // (experts // ep)
    for peer, slots in enumerate(np.split(order, ep)):
        np.testing.assert_array_equal(slots, np.flatnonzero(owners == peer))
    np.testing.assert_array_equal(weights.ravel()[order][reverse], weights.ravel())

    ids[0, 0] = ids[0, 1]
    with pytest.raises(ValueError, match="balanced"):
        accuracy.route_order(ids, experts, ep)


def make_archive(tmp_path, expected, ep, **transport):
    clean = accuracy.measurement(expected, expected)
    path = tmp_path / "a4w4_E384_S1" / "bs_32.json"
    path.parent.mkdir()
    records = [
        dict(
            case=path.parent.name,
            mode="a4w4",
            ep=ep,
            rank=rank,
            seed=1234,
            bs=32,
            tokens=32,
            **transport,
            counts_equal=True,
            passed=True,
            metrics=dict.fromkeys(report.PAIRS, clean),
        )
        for rank in range(ep)
    ]
    return path, records


def test_mixed_ll_requires_matching_transport_on_every_rank(tmp_path):
    expected = np.full((32, 5120), 0.01, dtype=np.float32)
    path, records = make_archive(tmp_path, expected, 64, mixed_ll=True, backend="hybrid_ll")
    args = [str(tmp_path), "--ep", "64", "--shared", "1", "--mode", "a4w4", "--experts", "384", "--bs-values", "32"]
    path.write_text(json.dumps(records), encoding="utf-8")
    assert report.main([*args, "--mixed-ll"]) == 0
    assert report.main(args) == 1
    for field, wrong in (("backend", "mte_optimized"), ("mixed_ll", False)):
        bad = [*records[:-1], {**records[-1], field: wrong}]
        path.write_text(json.dumps(bad), encoding="utf-8")
        assert report.main([*args, "--mixed-ll"]) == 1


@pytest.mark.parametrize("ep,shared", [("8", "1"), ("64", "0")])
def test_mixed_ll_rejects_other_topologies(tmp_path, ep, shared):
    with pytest.raises(SystemExit) as error:
        report.main([str(tmp_path), "--ep", ep, "--mixed-ll", "--shared", shared])
    assert error.value.code == 2


@pytest.mark.parametrize("pair", ["deepep_cpu", "cascade_cpu", "deepep_cascade"])
def test_cascade_report_rechecks_each_token(tmp_path, pair):
    expected = np.full((32, 5120), 0.01, dtype=np.float32)
    path, records = make_archive(tmp_path, expected, 8, backend="mte_optimized")

    def summarize():
        path.write_text(json.dumps(records, allow_nan=False), encoding="utf-8")
        return report.summarize(tmp_path, 8, "a4w4", 384, 1, 32)

    row = summarize()
    assert row["status"] == "PASS" and row["tokens"] == 8 * 32

    # This single token passes both the mixed-element and rank-average checks.
    actual = expected.copy()
    actual[17] *= 0.9
    bad = accuracy.measurement(actual, expected)
    assert bad["bad_elements"] == 0 and bad["relative_rmse"] < 0.02
    assert not bad["passed"] and bad["worst_token_index"] == 17
    # The report must detect the error even if a stale producer marked the record as passing.
    records[5]["metrics"][pair] = dict(bad, passed=True)
    row = summarize()
    assert row["status"] == "FAIL"
    assert row[f"{pair}_worst_token_rank"] == 5
    assert row[f"{pair}_worst_token_index"] == 17
    assert row[f"{pair}_max_token_relative_rmse"] == pytest.approx(0.1)
