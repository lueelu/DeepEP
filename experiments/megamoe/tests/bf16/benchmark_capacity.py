"""Standalone BF16 training benchmark with per-source expert capacity truncation.

Run like test_mega_moe.py 0,1 --skip precision, adding --capacity-factor 0.75.
The balanced input, NPU Event windows, baseline chain and reports are shared.
"""

import argparse
import math
import os
import sys
from unittest.mock import patch

import perf_compare as perf
import test_mega_moe as runner


def parse_args(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--capacity-factor", type=float, default=0.75, help="Per-source expert capacity factor (0, 1)")
    if "-h" in argv or "--help" in argv:
        parser.print_help()
        print("Single balanced training case only. Performance mode (--skip precision) is automatic.")
    options, remaining = parser.parse_known_args(argv)
    if not any(token.partition("=")[0] == "--skip" for token in remaining):
        remaining.extend(["--skip", "precision"])
    args = runner.parse_args(remaining)
    if args.skip != "precision":
        parser.error("This benchmark only supports --skip precision")
    if args.suite:
        cases = runner.suite_cases(args)
        if len(cases) != 1 or args.list_cases or args.isolate_cases or args.timer:
            parser.error("Select one balanced case with --suite and --case-id, without suite-only options or --timer")
        config = runner.parse_args(runner.case_argv(args, cases[0], 0, args.output))
        config.output = args.output
        config.source_case = cases[0]["id"]
        args = config
    if args.inference or args.compare_forward or args.compare_backward or args.routing_mode != "balanced":
        parser.error("Use a single balanced training case")
    world = int(os.environ.get("WORLD_SIZE", len(args.devices)))
    experts = world * args.expert_per_rank
    slots = args.seq * args.topk
    args.capacity_factor = options.capacity_factor
    if not 0 < args.capacity_factor < 1:
        parser.error("--capacity-factor must be in (0, 1)")
    args.expert_capacity = math.ceil(slots * args.capacity_factor / experts)
    if args.expert_capacity * experts >= slots:
        parser.error("Capacity rounding leaves no dropped slots. Reduce --capacity-factor or increase --seq.")
    return args


_original_inputs = runner.make_inputs
_original_plan = perf.baseline_plan


def capacity_inputs(args, rank, world, global_tokens=False):
    import torch

    if global_tokens:
        raise ValueError("Expected local performance inputs")
    inputs = _original_inputs(args, rank, world, global_tokens=False)
    ids, weights = inputs["ids"], inputs["p"]
    experts = world * args.expert_per_rank
    cap = args.expert_capacity
    # Stable sorts keep the highest weights per expert, breaking ties in original slot order.
    by_score = weights.flatten().float().argsort(descending=True, stable=True)
    ordered = by_score[ids.flatten()[by_score].argsort(stable=True)]
    counts = torch.bincount(ids.flatten().long(), minlength=experts)
    if int(counts.min()) < cap:
        raise ValueError("Balanced routing must supply at least capacity rows to every expert")
    starts = counts.cumsum(0) - counts
    keep = ordered[starts[:, None] + torch.arange(cap)]
    dropped = torch.ones_like(ids, dtype=torch.bool)
    dropped.view(-1)[keep] = False
    ids.masked_fill_(dropped, -1)
    weights.masked_fill_(dropped, 0)
    # Each source retains exactly cap rows per expert, including for uneven input splits.
    inputs["all_counts"].fill_(world * cap)
    inputs["source_to_destination_rows"].fill_(args.expert_per_rank * cap)
    if rank == 0:
        print(
            f"[CAPACITY] factor={args.capacity_factor} per_source_expert={cap} "
            f"valid/rank={cap * experts} dropped/rank={ids.numel() - cap * experts} "
            f"drop_rate={1 - cap * experts / ids.numel():.2%}",
            flush=True,
        )
    return inputs


def capacity_plan(ids, w1, w2, group, args, rank, world, mode):
    # Only the metadata builder sees compact IDs. The timed chain still uses [M, K] weights and gradients.
    flat = ids.detach().cpu().flatten()
    valid = (flat >= 0).nonzero().flatten()
    compact = flat[valid].reshape(-1, 1)
    plan, reason = _original_plan(compact, w1, w2, group, args, rank, world, mode)
    if plan is not None:
        plan.tokens, plan.topk = ids.shape
        order = valid[plan.order.cpu()]
        plan.order = order.to(ids.device)
        plan.route_row = (order // plan.topk).to(ids.device)
        plan.counts = plan.counts.to(ids.device)
    return plan, reason


def capacity_measure(op, tensors, capacity, args, mode, output):
    # measure uses seq * topk only for its RFK FLOP model. Preserve the real shape in the tensors and report.
    import torch.distributed as dist

    valid = args.expert_capacity * args.expert_per_rank * dist.get_world_size()
    metrics = argparse.Namespace(**vars(args))
    metrics.seq, metrics.topk = valid, 1
    report, counts = perf.measure(op, tensors, capacity, metrics, mode, output)
    report["valid_routes_per_rank"] = valid
    report["dropped_routes_per_rank"] = args.seq * args.topk - valid
    return report, counts


def run_rank(local_rank, args, rank=None, world=None):
    # Install adapters only inside this benchmark's worker, including spawned processes.
    runner._LOG_LEVEL = args.log
    with (
        patch.object(runner, "make_inputs", capacity_inputs),
        patch.object(perf, "baseline_plan", capacity_plan),
        patch.object(runner, "measure", capacity_measure),
    ):
        runner.run_rank(local_rank, args, rank, world)


def main(argv):
    args = parse_args(argv)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(map(str, args.devices))
    runner.installed_root()
    if "RANK" in os.environ:
        run_rank(int(os.environ["LOCAL_RANK"]), args, int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]))
    else:
        import torch.multiprocessing as mp

        mp.spawn(run_rank, args=(args,), nprocs=len(args.devices), join=True)


if __name__ == "__main__":
    main(sys.argv[1:])
