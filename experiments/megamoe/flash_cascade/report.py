# Adapted from mega_test 6bf1c8b, benchmark/flash_report.py.
"""Validate Flash three-way accuracy archives and write one CSV row per case.

    python -m flash_cascade.report results/ep8 --ep 8 --csv results/ep8.csv
    python -m flash_cascade.report results/ep64 --ep 64 --mixed-ll --shared 1

The default matrix comprises 48 cases. Exit 0 requires every selected case to
pass. Old rank-only archives remain readable as LEGACY and cannot pass the
new gate. Any status other than PASS yields exit 1.
"""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import sys


MODES = ("a4w4", "a8w4")
EXPERTS = (384, 448)
BATCHES = (32, 64, 128, 256, 512, 1024)
PAIRS = ("deepep_cpu", "cascade_cpu", "deepep_cascade")
ERRORS = ("relative_rmse", "max_mixed_error", "max_abs_error", "bad_fraction")
TOKEN_FIELDS = {
    "relative_rmse_limit",
    "token_relative_rmse_limit",
    "token_rmse_atol",
    "checked_token_count",
    "max_token_relative_rmse",
    "worst_token_index",
}
TOKEN_COLUMNS = ("max_token_relative_rmse", "worst_token_rank", "worst_token_index")
COLUMNS = (
    "ep",
    "case",
    "mode",
    "experts",
    "shared",
    "bs",
    "seed",
    "ranks",
    "tokens",
    "counts_equal",
    "status",
    "error",
) + tuple(f"{pair}_{key}" for pair in PAIRS for key in ERRORS + TOKEN_COLUMNS)


def check_metric(metric, bs):
    """Recheck the producer's per-rank limits independently of the pass flags."""
    size = bs * 5120
    if type(metric["elements"]) is not int or metric["elements"] != size:
        raise ValueError("expected BS * 5120 elements")
    if (metric["diff_thd"], metric["pct_thd"], metric["max_diff"]) != (0.01, 0.05, 0.1):
        raise ValueError("unexpected mixed-error thresholds")
    bad = metric["bad_elements"]
    if type(bad) is not int or not 0 <= bad <= size:
        raise ValueError("invalid bad_elements")
    numeric = ["relative_rmse", "max_mixed_error", "max_abs_error", "max_abs"]
    if TOKEN_FIELDS.intersection(metric):
        if not TOKEN_FIELDS.issubset(metric):
            raise ValueError("incomplete token metrics")
        if (metric["relative_rmse_limit"], metric["token_relative_rmse_limit"], metric["token_rmse_atol"]) != (
            0.02,
            0.02,
            2.0**-14,
        ):
            raise ValueError("unexpected rank or token thresholds")
        if type(metric["checked_token_count"]) is not int or metric["checked_token_count"] != bs:
            raise ValueError("expected all tokens checked")
        if type(metric["worst_token_index"]) is not int or not 0 <= metric["worst_token_index"] < bs:
            raise ValueError("invalid worst_token_index")
        numeric.append("max_token_relative_rmse")
    for key in numeric:
        value = metric[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {key}")
    return dict(
        relative_rmse=metric["relative_rmse"],
        max_mixed_error=metric["max_mixed_error"],
        max_abs_error=metric["max_abs_error"],
        bad_fraction=bad / size,
    )


def summarize(root, ep, mode, experts, shared, bs, seed=1234, *, mixed_ll=False):
    case = f"{mode}_E{experts}_S{shared}"
    path = root / case / f"bs_{bs}.json"
    row = dict(
        ep=ep,
        case=case,
        mode=mode,
        experts=experts,
        shared=shared,
        bs=bs,
        seed=seed,
        ranks=0,
        tokens=0,
        counts_equal="",
        status="FAIL",
        error="",
    )
    context = "archive"
    try:
        reports = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(reports, list):
            raise ValueError("expected a list of rank reports")
        row["ranks"] = len(reports)
        ranks = [r["rank"] for r in reports]
        if any(type(r) is not int for r in ranks) or sorted(ranks) != list(range(ep)):
            raise ValueError(f"expected ranks 0..{ep - 1} exactly once")
        row["counts_equal"] = int(all(r.get("counts_equal") is True for r in reports))
        checked = 0
        for report in sorted(reports, key=lambda item: item["rank"]):
            rank = report["rank"]
            context = f"rank {rank}"
            # Older MTE archives predate the mixed_ll flag.
            if report.get("mixed_ll", False) is not mixed_ll:
                raise ValueError("unexpected mixed_ll")
            for key, expected in (
                ("case", case),
                ("mode", mode),
                ("backend", "hybrid_ll" if mixed_ll else "mte_optimized"),
                ("ep", ep),
                ("bs", bs),
                ("tokens", bs),
                ("seed", seed),
            ):
                if type(report[key]) is not type(expected) or report[key] != expected:
                    raise ValueError(f"unexpected {key}")
            row["tokens"] += report["tokens"]
            if report.get("counts_equal") is not True:
                row["error"] = row["error"] or f"{context} expert count mismatch"
            for pair in PAIRS:
                context = f"rank {rank} {pair}"
                metric = report["metrics"][pair]
                values = check_metric(metric, bs)
                if "max_token_relative_rmse" in metric:
                    checked += 1
                    score = metric["max_token_relative_rmse"]
                    column = f"{pair}_max_token_relative_rmse"
                    if score > row.get(column, -1):
                        row[column] = score
                        row[f"{pair}_worst_token_rank"] = rank
                        row[f"{pair}_worst_token_index"] = metric["worst_token_index"]
                    if score > 0.02:
                        row["error"] = row["error"] or f"{context} token {metric['worst_token_index']} exceeds 0.02"
                for key, value in values.items():
                    column = f"{pair}_{key}"
                    row[column] = max(value, row.get(column, 0))
                for key, limit in (("relative_rmse", 0.02), ("max_mixed_error", 0.1), ("bad_fraction", 0.05)):
                    if values[key] > limit:
                        row["error"] = row["error"] or f"{context} {key} exceeds {limit}"
                if metric["finite"] is not True or metric["passed"] is not True:
                    row["error"] = row["error"] or f"{context} failed"
            if report["passed"] is not True:
                row["error"] = row["error"] or f"rank {rank} failed"
        if checked not in (0, ep * len(PAIRS)):
            raise ValueError("mixed rank-only and per-token measurements")
        if not row["error"]:
            if checked:
                row["status"] = "PASS"
            else:
                row.update(status="LEGACY", error="rank-only archive, rerun cascade for per-token checks")
    except FileNotFoundError:
        row.update(status="MISSING", error="missing archive")
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        row.update(status="INVALID", error=f"{context} {exc}")
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="Output directory of flash_cascade.accuracy")
    parser.add_argument("--ep", type=int, choices=(8, 16, 32, 64), required=True)
    parser.add_argument("--mixed-ll", action="store_true", help="Require EP64 S1 Hybrid LL on every rank")
    parser.add_argument("--csv", type=Path, help="Default <root>/flash_ep<EP>.csv")
    parser.add_argument("--mode", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--experts", type=int, choices=EXPERTS, nargs="+", default=EXPERTS)
    parser.add_argument("--shared", type=int, choices=(0, 1), nargs="+", default=(0, 1))
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--bs-values", help="Comma-separated positive batch sizes")
    args = parser.parse_args(argv)
    if args.mixed_ll and (args.ep != 64 or args.shared != [1]):
        parser.error("--mixed-ll requires --ep 64 --shared 1")
    try:
        batches = BATCHES if args.bs_values is None else [int(v) for v in args.bs_values.split(",")]
    except ValueError:
        parser.error("--bs-values requires comma-separated integers")
    axes = (args.mode, args.experts, args.shared, batches)
    if min(batches) < 1 or any(len(set(axis)) != len(axis) for axis in axes):
        parser.error("batch sizes must be positive and selections must not contain duplicates")
    if not args.root.is_dir():
        parser.error("root must be an existing accuracy output directory")
    dest = args.csv or args.root / f"flash_ep{args.ep}.csv"
    if dest.suffix.lower() != ".csv":
        parser.error("--csv must name a CSV file")
    rows = [summarize(args.root, args.ep, *case, seed=args.seed, mixed_ll=args.mixed_ll) for case in product(*axes)]
    with dest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    passed = sum(row["status"] == "PASS" for row in rows)
    print(f"EP{args.ep} passed {passed}/{len(rows)} cases, CSV {dest}", file=sys.stderr)
    return int(passed != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
