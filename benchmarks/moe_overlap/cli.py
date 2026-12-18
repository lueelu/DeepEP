"""Plan, validate, execute and compare an EP4/EP16 MoE overlap benchmark."""

import argparse
from dataclasses import fields
import json
import os
from pathlib import Path
import sys

from .._config import load_config as load_json
from .config import Config, DIAGNOSTICS, build_test_plan
from .environment import check_software_environment
from .metrics import compare_benchmark_regression

CONFIG_DIR = Path(__file__).parent / "configs"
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


def load_config(path):
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a JSON object")
    unknown = set(raw) - {field.name for field in fields(Config)}
    if unknown:
        raise ValueError("Unknown configuration fields: " + ", ".join(sorted(unknown)))
    return Config(**raw).validate()


def runtime_environment(workspace):
    sys.dont_write_bytecode = True
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TORCH_EXTENSIONS_DIR"] = str(workspace / "cache" / "extensions")
    os.environ["XDG_CACHE_HOME"] = str(workspace / "cache")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "1")


def write_result(out, name, result):
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
        (out / name).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "v1_ep4_smoke.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Execute on an explicitly allocated EP4/EP16 NPU group")
    mode.add_argument("--check-env", action="store_true", help="Check software imports and signatures only")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--out", type=Path, help="New result directory, relative to --workspace or absolute within it")
    parser.add_argument("--margin-percent", type=float, default=0)
    parser.add_argument("--case", choices=[*DIAGNOSTICS, "layer", "all"], default="layer")
    args = parser.parse_args(argv)
    if not 0 <= args.margin_percent < 100:
        parser.error("margin must be in [0, 100)")
    try:
        config = None if args.compare else load_config(args.config)
        workspace = args.workspace.resolve()
        if not (args.execute or args.compare or args.check_env):
            result = build_test_plan(config)
            result["selected_case"] = args.case
            result["isolated_windows_enabled"] = args.case != "layer"
            print(json.dumps(result, indent=2))
            return
        if args.out is None and not args.check_env:
            parser.error("--out is required")
        out = output_path(workspace, args.out, args.execute) if args.out is not None else None
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    runtime_environment(workspace)
    if args.check_env:
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        result = check_software_environment(config)
        write_result(out, "environment.json", result)
        if not result["software_checks_passed"]:
            raise SystemExit(2)
    elif args.execute:
        from .runner import run_benchmark

        run_benchmark(config, out, args.margin_percent, case=args.case)
    else:
        result = compare_benchmark_regression(
            *(json.loads(path.read_text()) for path in args.compare), args.margin_percent
        )
        write_result(out, "regression.json", result)
        if result["status"] == "invalid":
            raise SystemExit(2)
        if any(item["conclusion"] == "regression" for row in result["results"].values() for item in row.values()):
            raise SystemExit(3)
