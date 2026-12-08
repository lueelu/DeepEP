# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Generate, replay and report AllToAll MatMul device correctness cases."""

import argparse

from .framework.alltoall_matmul_cases import ALLTOALL_MATMUL, alltoall_matmul_cases
from .framework.cases import load_cases


def worker_args(args, case_file, directory):
    return [
        "experiments.ep_gmm_fused.tests.framework.alltoall_matmul_worker",
        "--case",
        str(case_file),
        "--output",
        str(directory),
        "--timeout",
        str(args.timeout),
        "--bootstrap",
        args.bootstrap,
    ]


def main(argv=None):
    from .run import report_run, run_cases

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("accuracy", "report"))
    parser.add_argument("--cases", help="saved schema_version=1 case manifest")
    parser.add_argument("--case-id")
    parser.add_argument("--ep-size", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=16, help="must match the compiled rank-group size")
    parser.add_argument("--dtype", choices=("bf16", "mxfp8"))
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--output", default="benchmark-runs/alltoall_matmul")
    parser.add_argument("--run-id")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bootstrap", choices=("group", "default"), default="group")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--blas-threads", type=int, default=2)
    parser.add_argument("--nproc-per-node", type=int)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29500)
    args = parser.parse_args(argv)
    if args.mode == "report":
        return 0 if report_run(args.output)["passed"] else 1
    if args.nnodes > 1 and (not args.run_id or not args.nproc_per_node):
        parser.error("multi-node runs require a shared --run-id and --nproc-per-node")
    try:
        cases = (
            load_cases(args.cases) if args.cases else alltoall_matmul_cases(args.seed, args.ep_size, args.group_size)
        )
    except ValueError as error:
        parser.error(str(error))
    cases = [
        c
        for c in cases
        if c.operator == ALLTOALL_MATMUL
        and (args.case_id is None or c.case_id == args.case_id)
        and (args.dtype is None or c.dtype == args.dtype)
    ]
    if not cases:
        parser.error("select at least one AllToAll MatMul case")
    for case in cases:
        world = (args.nproc_per_node or case.ep_size) * args.nnodes
        if args.nnodes < 1 or world != case.ep_size or not 0 <= args.node_rank < args.nnodes:
            parser.error("nproc-per-node * nnodes must equal EP size; node-rank must select a launched node")
    return run_cases(args, parser, cases, worker_args=worker_args)


if __name__ == "__main__":
    raise SystemExit(main())
