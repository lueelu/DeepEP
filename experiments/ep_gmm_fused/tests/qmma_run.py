# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""Run or report Ascend950 QuantMatmulAllToAll device accuracy cases."""

import argparse

from .framework.cases import load_cases
from .framework.catalog import category
from .framework.qmma_cases import QMMA, QMMA_EP_SIZES, qmma_cases, validate_qmma_topology


def generate_cases(args):
    if args.ep_size is None:
        raise ValueError("--ep-size is required when generating QMMA cases")
    if args.ep_size not in QMMA_EP_SIZES:
        raise ValueError(f"QMMA requires EP in {QMMA_EP_SIZES}")
    return qmma_cases(args.seed, args.ep_size)


def validate_cases(args, cases, *, bootstrap="group"):
    if not cases:
        return
    if args.mode != "accuracy":
        raise ValueError("QMMA cases support only accuracy")
    if bootstrap != "group":
        raise ValueError("QMMA requires group bootstrap")
    for ep_size in sorted({case.ep_size for case in cases}):
        validate_qmma_topology(ep_size=ep_size, nnodes=args.nnodes, nproc_per_node=args.nproc_per_node)


def worker_args(args, case_file, directory):
    return [
        "experiments.ep_gmm_fused.tests.framework.qmma_worker",
        "--case",
        str(case_file),
        "--output",
        str(directory),
        "--timeout",
        str(args.timeout),
        "--golden-block-rows",
        str(args.golden_block_rows),
    ]


def main(argv=None):
    from .run import report_run, run_cases

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("accuracy", "report"))
    parser.add_argument("--cases", help="saved schema_version=1 case manifest (exact replay)")
    parser.add_argument("--case-id")
    parser.add_argument("--ep-size", type=int, choices=QMMA_EP_SIZES)
    parser.add_argument("--category", action="append", help="include category; repeat to select several")
    parser.add_argument("--exclude-category", action="append", default=[])
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--golden-block-rows", type=int, default=1024)
    parser.add_argument("--blas-threads", type=int, default=1, help="CPU BLAS threads per worker")
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--output", default="benchmark-runs/ep_gmm_fused")
    parser.add_argument("--run-id")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--nproc-per-node", type=int)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29500)
    args = parser.parse_args(argv)
    if (
        min(args.shard_count, args.golden_block_rows, args.blas_threads) < 1
        or not 0 <= args.shard_index < args.shard_count
    ):
        parser.error("invalid shard, block size or BLAS thread count")
    if args.mode == "report":
        return 0 if report_run(args.output)["passed"] else 1
    if min(args.nnodes, args.timeout) < 1:
        parser.error("nnodes and timeout must be positive")
    if args.nnodes > 1 and (not args.run_id or not args.nproc_per_node):
        parser.error("multi-node runs require a shared --run-id, shared output filesystem and --nproc-per-node")
    if not 0 <= args.node_rank < args.nnodes:
        parser.error("node-rank outside nnodes")
    try:
        cases = load_cases(args.cases) if args.cases else generate_cases(args)
        cases = [
            case
            for case in cases
            if case.operator == QMMA
            and (args.case_id is None or case.case_id == args.case_id)
            and (args.ep_size is None or case.ep_size == args.ep_size)
            and (not args.category or category(case) in args.category)
            and category(case) not in args.exclude_category
        ][args.shard_index :: args.shard_count]
        if not cases:
            parser.error("case selection is empty")
        validate_cases(args, cases)
    except ValueError as error:
        parser.error(str(error))
    return run_cases(args, parser, cases)


if __name__ == "__main__":
    raise SystemExit(main())
