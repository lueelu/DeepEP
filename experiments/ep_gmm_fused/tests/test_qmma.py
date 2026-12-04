# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""QMMA case catalog and launch-plan regressions."""

from collections import Counter

import pytest


def test_qmma_plan_and_replay(tmp_path):
    import json

    from .framework.cases import load_cases
    from .qmma_run import main
    from .run import main as legacy_main

    base = ["accuracy", "--dry-run", "--output", str(tmp_path)]
    assert main([*base, "--run-id", "full", "--ep-size", "4"]) == 0
    manifest = tmp_path / "full" / "cases.json"
    cases = load_cases(manifest)
    assert len(cases) == 50
    sample = next(case for case in cases if case.format == 2 and case.m == 17)
    assert (sample.m, sample.n, sample.k, sample.ep_size) == (17, 12288, 4096, 4)
    assert sample.case_id == "bf16-k4096-small-m17"

    assert legacy_main([*base, "--run-id", "replay", "--cases", str(manifest), "--case-id", sample.case_id]) == 0
    run = tmp_path / "replay"
    assert load_cases(run / "cases.json") == [sample]
    plan = json.loads((run / "plan.json").read_text())
    assert len(plan["selections"]) == len(plan["commands"]) == 1
    assert plan["selections"][0]["world_size"] == 4
    assert "--nproc_per_node=4" in plan["commands"][0]
    assert "experiments.ep_gmm_fused.tests.framework.qmma_worker" in plan["commands"][0]


@pytest.mark.parametrize(
    ("world_size", "ranks_per_node", "case_id", "category"),
    [
        (8, 4, "bf16-k4096-small-m17", "qmma_bf16_small_m"),
        (16, 8, "bf16-k4096-small-m17", "qmma_bf16_small_m"),
        (32, 16, "mxfp8-m10000", "qmma_mxfp8"),
        (32, 16, "bf16-k4096-small-m17", "qmma_bf16_small_m"),
    ],
)
def test_qmma_cross_node_plan(tmp_path, world_size, ranks_per_node, case_id, category):
    import json

    from .qmma_run import main

    common = [
        "accuracy",
        "--ep-size",
        str(world_size),
        "--nnodes",
        "2",
        "--nproc-per-node",
        str(ranks_per_node),
        "--case-id",
        case_id,
        "--master-addr",
        "192.0.2.10",
        "--dry-run",
        "--output",
        str(tmp_path),
        "--run-id",
        "dual-node",
    ]
    assert main([*common, "--node-rank", "0"]) == 0
    plan = json.loads((tmp_path / "dual-node" / "plan.json").read_text())
    assert plan["selections"] == [
        {
            "case_id": case_id,
            "world_size": world_size,
            "node_count": 2,
            "ranks_per_node": ranks_per_node,
            "category": category,
            "scenario": {"category": category},
        }
    ]
    command = plan["commands"][0]
    assert "--nnodes=2" in command
    assert "--node_rank=0" in command
    assert f"--nproc_per_node={ranks_per_node}" in command


def test_qmma_ep32_uses_aligned_cases_for_all_formats():
    from .framework.qmma_cases import qmma_cases

    cases = qmma_cases(seed=1, ep_size=32)
    assert Counter(case.format for case in cases) == {0: 10, 1: 10, 2: 30}
    for case in cases:
        tile_n = 128 if case.format == 2 else 256
        assert case.n % (tile_n * case.ep_size) == 0


def test_qmma_ep32_bf16_heap_accounts_for_256_row_tile():
    from .framework.qmma_cases import QmmaCase, required_symmetric_bytes

    case = QmmaCase(format=2, m=17, n=12288, k=4096, ep_size=32)
    # One round with 256 TX rows, 17 output rows, and 32 peers' control data.
    data_bytes = (256 + 17) * 12288 * 2
    ready_bytes = (2 * 32 + 2) * 64
    producer_bytes = 32 * 64 * 64
    assert required_symmetric_bytes(case) == (data_bytes + ready_bytes + producer_bytes + 4095) // 4096 * 4096


@pytest.mark.parametrize(
    "ep_size,nnodes,nproc,match",
    [
        (16, 2, 4, "one EP group"),
        (32, 1, 32, "at most 16 ranks per node"),
        (32, 3, 8, "at most 2 nodes"),
    ],
)
def test_qmma_rejects_unsupported_topologies(ep_size, nnodes, nproc, match):
    from .framework.qmma_cases import validate_qmma_topology

    with pytest.raises(ValueError, match=match):
        validate_qmma_topology(ep_size=ep_size, nnodes=nnodes, nproc_per_node=nproc)
