"""Offline entry points and output isolation for the MoE overlap benchmark."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from benchmarks.moe_overlap.cli import CONFIG_DIR, load_config, main
from benchmarks.moe_overlap.config import build_test_plan
from benchmarks.moe_overlap.workspace import output_path

ROOT = Path(__file__).resolve().parents[2]


def test_plan_without_site_packages():
    result = subprocess.run(
        [sys.executable, "-S", "-m", "benchmarks.moe_overlap", "--case", "recompute_dispatch"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    plan = json.loads(result.stdout)
    assert plan["selected_case"] == "recompute_dispatch"
    assert plan["configuration"]["weight_init_std"] == 0.006
    assert set(plan["modes"]) == {"serial", "parallel"}
    assert "not full training" in plan["scope"]


@pytest.mark.parametrize("text", ['{"tokens": 4, "tokens": 8}', '{"toknes": 4}', "[]"])
def test_reject_ambiguous_configs(tmp_path, text):
    config = tmp_path / "config.json"
    config.write_text(text)
    with pytest.raises(ValueError):
        load_config(config)


def test_output_escape_and_overwrite_are_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="inside"):
        output_path(tmp_path, Path("../escape"))
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(ValueError, match="already exists"):
        output_path(tmp_path, existing)
    (existing / "rank0").mkdir()
    monkeypatch.setenv("RANK", "1")
    assert output_path(tmp_path, existing, execute=True) == existing
    monkeypatch.setenv("RANK", "0")
    with pytest.raises(ValueError, match="already exists"):
        output_path(tmp_path, existing, execute=True)


def test_compare_rejects_cpu_as_performance_baseline(tmp_path):
    report = tmp_path / "cpu.json"
    report.write_text('{"scope": "CPU"}')
    result = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "benchmarks.moe_overlap",
            "--compare",
            str(report),
            str(report),
            "--workspace",
            str(tmp_path),
            "--out",
            "comparison",
        ],
        cwd=ROOT,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        text=True,
        capture_output=True,
    )
    assert result.returncode == 2
    assert json.loads((tmp_path / "comparison/regression.json").read_text())["status"] == "invalid"


@pytest.mark.parametrize(
    "case", ["forward_dispatch", "forward_combine", "backward_cached_dispatch", "backward_combine"]
)
def test_layer_windows_are_not_standalone_cases(case):
    with pytest.raises(SystemExit) as error:
        main(["--case", case])
    assert error.value.code == 2


@pytest.mark.parametrize("preset", ["v1_ep4_smoke", "v2_ep4_smoke", "v2_ep16_compact_smoke", "v2_ep16_compact_perf"])
def test_presets_enable_all_three_parallel_windows(preset):
    result = build_test_plan(load_config(CONFIG_DIR / f"{preset}.json"))
    assert result["modes"] == {
        "serial": dict(
            overlap_forward_dispatch=False, overlap_backward_cached_dispatch=False, overlap_backward_combine=False
        ),
        "parallel": dict(
            overlap_forward_dispatch=True, overlap_backward_cached_dispatch=True, overlap_backward_combine=True
        ),
    }
    assert set(result["metrics"]) == {
        "forward_dispatch_window_us",
        "backward_cached_dispatch_window_us",
        "backward_combine_window_us",
        "total_us",
    }
