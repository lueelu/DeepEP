# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""CPU tests for replay, topology and shared-runner compatibility."""

import json

import pytest

from . import alltoall_matmul_run, run
from .framework.alltoall_matmul_cases import alltoall_matmul_cases
from .framework.cases import CaseSpec, load_cases, save_cases
from .framework.qmma_cases import QmmaCase


def test_cases_round_trip_with_existing_gmm(tmp_path):
    cases = [CaseSpec(), QmmaCase(format=2, m=17, n=12288, k=4096, ep_size=4), *alltoall_matmul_cases(7, 8, 8)]
    path = tmp_path / "cases.json"
    save_cases(path, cases)
    assert load_cases(path) == cases


@pytest.mark.parametrize("nodes,local_size,world", [(1, 8, 8), (1, 16, 16), (2, 8, 16)])
def test_plan_and_replay(tmp_path, nodes, local_size, world):
    common = [
        "accuracy",
        "--output",
        str(tmp_path),
        "--dry-run",
        "--nnodes",
        str(nodes),
        "--nproc-per-node",
        str(local_size),
    ]
    assert alltoall_matmul_run.main([*common, "--run-id", "first", "--ep-size", str(world), "--group-size", "8"]) == 0
    assert alltoall_matmul_run.main([*common, "--run-id", "replay", "--cases", str(tmp_path / "first/cases.json")]) == 0
    original = json.loads((tmp_path / "first/plan.json").read_text())
    replay = json.loads((tmp_path / "replay/plan.json").read_text())
    assert replay["selections"] == original["selections"]
    assert len(original["selections"]) == 6
    assert all(s["world_size"] == world for s in original["selections"])
    assert all("experiments.ep_gmm_fused.tests.framework.alltoall_matmul_worker" in c for c in original["commands"])
    assert {c.group_size for c in load_cases(tmp_path / "first/cases.json")} == {8}


def test_topology_rejected_before_launch(tmp_path):
    with pytest.raises(SystemExit):
        alltoall_matmul_run.main(
            [
                "accuracy",
                "--dry-run",
                "--ep-size",
                "8",
                "--nnodes",
                "2",
                "--nproc-per-node",
                "8",
                "--output",
                str(tmp_path),
            ]
        )
    assert not list(tmp_path.iterdir())


def test_legacy_runner_keeps_gmm_worker(tmp_path):
    cases = tmp_path / "legacy.json"
    save_cases(cases, [CaseSpec()])
    assert (
        run.main(["accuracy", "--cases", str(cases), "--dry-run", "--output", str(tmp_path), "--run-id", "legacy"]) == 0
    )
    plan = json.loads((tmp_path / "legacy/plan.json").read_text())
    command = plan["commands"][0]
    assert "experiments.ep_gmm_fused.tests.framework.worker" in command
    assert command[command.index("--mode") + 1] == "accuracy"
    assert command[command.index("--bootstrap") + 1] == "group"
