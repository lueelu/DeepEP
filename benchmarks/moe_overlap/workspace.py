"""Shared output paths for benchmark runs and trace analysis."""

import os
from pathlib import Path

DEFAULT_WORKSPACE = Path(__file__).resolve().parents[2] / "benchmark-runs" / "moe-overlap"


def output_path(workspace, requested, execute=False):
    """Allow each rank its own new directory under an explicitly chosen workspace."""
    out = (workspace / requested).resolve()
    if not out.is_relative_to(workspace):
        raise ValueError("Output must stay inside --workspace")
    target = out / f"rank{os.environ.get('RANK', '-1')}" if execute else out
    if target.exists() or (out / "summary.json").exists():
        raise ValueError("Output already exists; choose a new --out directory")
    return out
