"""Enumerate the installed A/B source's legal Event grid on a CPU, without torch."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .framework.cases import load_cases
from .framework.catalog import tiling_case, tiling_module
from .tune import matched_cases


def profile_grid(case, *, cores, width, budget, chunks):
    tiles = tiling_module()
    spec = dict(tiling_case(case), workspace_bytes=budget, ranks_per_node=width, pipeline_chunks=chunks)
    grid = tiles.candidates_for_case(spec, strategy="exhaustive", max_candidates=None, aic_cores=cores)
    if grid[0] != tiles.default_tiling(spec, aic_cores=cores):
        raise ValueError(f"native default invalid for {case.case_id}")
    counts = Counter(item["workspace_stages"] for item in grid)
    return dict(operator=case.operator, case_id=case.case_id, k=case.k, n=case.n,
                local_experts=case.local_experts, legal_grid_count=len(grid),
                stages=dict(sorted(counts.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep", type=int, required=True)
    parser.add_argument("--cases", type=Path, help="Optional workload file for the chosen EP.")
    parser.add_argument("--aic-cores", type=int, default=32)
    parser.add_argument("--ranks-per-node", type=int, default=8)
    parser.add_argument("--workspace-mib", type=int)
    parser.add_argument("--pipeline-chunks", type=int, default=-1, choices=(-1, 1, 2, 4))
    args = parser.parse_args()
    if args.ep <= 8 or not 0 < args.ranks_per_node < args.ep or args.ep % args.ranks_per_node:
        parser.error("multi-node EP requires a proper divisor for --ranks-per-node")
    tiles = tiling_module()
    budget = tiles.LARGE_EP_WORKSPACE_BYTES if args.workspace_mib is None else args.workspace_mib << 20
    if budget <= 0 or args.aic_cores <= 0:
        parser.error("workspace and core count must be positive")
    if args.cases:
        cases = load_cases(args.cases)
    else:
        groups = {64: (14,), 128: (7,)}.get(args.ep, (7, 14))
        cases = [c for c in matched_cases(args.ep) if c.local_experts in groups]
    if any(c.ep_size != args.ep or c.expected_error or c.operator == "composition" for c in cases):
        parser.error("require valid single-operator cases for the chosen EP")
    rows = [profile_grid(c, cores=args.aic_cores, width=args.ranks_per_node, budget=budget,
                         chunks=args.pipeline_chunks) for c in cases]
    print(json.dumps(dict(dry_run=True, variant=tiles.AB_VARIANT, ep=args.ep, workspace_bytes=budget,
                          legal_grid_count=sum(r["legal_grid_count"] for r in rows), cases=rows),
                     indent=2))


if __name__ == "__main__":
    main()
