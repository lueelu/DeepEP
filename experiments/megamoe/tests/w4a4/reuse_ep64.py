r"""Flash window reuse regression. The EP size comes from torchrun.

Use an installed MegaMoE wheel and a separate, unused SHMEM port, for example:

    export DEEPEP_SHMEM_ENDPOINT=tcp://${MASTER_ADDR}:26733
    torchrun --nnodes="$NNODES" --nproc-per-node=8 --node-rank="$NODE_RANK" \
        --master-addr="$MASTER_ADDR" --master-port=29654 --max-restarts=0 \
        experiments/megamoe/tests/w4a4/reuse_ep64.py --matrix --combine-transport auto

Each distinct input gets a fresh MTE reference window. This checks reuse and
transport equivalence. Run the CPU Golden accuracy suite separately for numerics.
"""

import argparse
from itertools import product
import json
import os
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np

from deep_ep_experimental.megamoe import api, benchmark, reference
from deep_ep_experimental.megamoe.validation import collective_check

EXPERTS = (384, 448)
MODES = ("a4w4", "a8w4")


class Case(NamedTuple):
    bs: int
    routing: str
    seed_offset: int


# The count generation repeats after 64 calls. Use a different input and
# destination set on return, then cross the 256/257 boundary in both directions.
FIRST = Case(1, "balanced", 0)
LAST = Case(1, "skewed", 1)
PREFILL = (Case(257, "balanced", 2), Case(257, "random", 3), Case(257, "random", 4))
EDGE = Case(256, "balanced", 5)
ROUNDS = (FIRST,) + PREFILL * 21 + (LAST, EDGE, PREFILL[2], EDGE, FIRST)
CASES = tuple(dict.fromkeys(ROUNDS))
DELAYED_ROUNDS = (64, 66)  # zero-based decode and prefill launches
CAPACITY = max(case.bs for case in CASES)


def configuration(experts, shared, mode):
    suffix = "" if shared else "_s0"
    path = Path(__file__).with_name(f"flash_ep64_e{experts}{suffix}.json")
    return benchmark.load_config(path, "1,256,257", numerics=f"deepgemm-{mode}")


def late_source(experts, world):
    # The first padded source row beyond the dense table is rank 48/56
    # on EP64. On EP8 the stride is exact, so delay the last valid rank.
    local = experts // world
    stride = (local + 7) // 8 * 8
    late = min(world - 1, (experts + stride - 1) // stride)
    # The skewed return targets rank 0. If it also relays the delayed
    # source, its own local barrier hides a stale count in the padded tail.
    if world != 64 and late % 8 == 0 and late + 1 < world:
        late += 1
    return late


def device_pair(torch, pair, *, fp8):
    data, scale = (torch.from_numpy(array).npu() for array in pair)
    return (data.view(torch.float8_e4m3fn) if fp8 else data), scale.view(torch.float8_e8m0fnu)


def prepare_weights(torch, config, rank, a4, world):
    model = config["model"]
    layout = "a4w4_nd" if a4 else "auto"

    def prepare(experts, seed, shared):
        raw = reference.make_weights(
            experts, model["hidden"], model["intermediate_hidden"], seed, weight_bits=8 if shared else 4
        )
        return api.transform_weights_for_mega_moe(
            *(device_pair(torch, pair, fp8=shared) for pair in raw), shared=shared, layout=layout
        )

    routed = prepare(model["num_experts"] // world, config["seed"] + rank, False)
    extra = {}
    if model["num_shared_experts"]:
        first, second = prepare(1, config["seed"] + 100000, True)
        extra.update(shared_l1_weights=first, shared_l2_weights=second)
    return routed, extra


def receive_counts(histograms, rank, world):
    # Exchange only route histograms, never activations or outputs.
    counts = np.asarray(histograms, dtype=np.int64)
    if (
        counts.shape[:2] != (world, len(CASES))
        or counts.ndim != 3
        or counts.shape[2] not in EXPERTS
        or counts.shape[2] % world
    ):
        raise ValueError(f"Incomplete EP{world} routing histograms: {counts.shape}")
    if np.any(counts < 0) or not np.all(counts.sum(axis=2) == [case.bs * 6 for case in CASES]):
        raise ValueError("Invalid source route count")
    local = counts.shape[2] // world
    return dict(zip(CASES, counts.sum(axis=0)[:, rank * local : (rank + 1) * local]))


def prepare_inputs(torch, config, group, a4):
    rank = group.rank()
    model = config["model"]
    payloads, histograms = {}, []
    for case in CASES:
        seed = config["seed"] + case.seed_offset
        x, ids, weights = benchmark.inputs(dict(config, seed=seed), rank, case.bs, case.routing, world=group.size())
        histograms.append(np.bincount(ids.ravel(), minlength=model["num_experts"]).tolist())
        values = dict(topk_idx=torch.from_numpy(ids).npu(), topk_weights=torch.from_numpy(weights).npu())
        if a4:
            packed = reference.quantize_deepgemm(x, fp4=True)
            values["x_fp4"], values["x_fp4_sf"] = device_pair(torch, packed, fp8=False)
        if not a4 or model["num_shared_experts"]:
            values["x"], values["x_sf"] = device_pair(torch, reference.quantize_deepgemm(x), fp8=True)
        payloads[case] = values
    return payloads, receive_counts(group.all_gather(histograms, "reuse source counts"), rank, group.size())


def verify_round(index, case, output, expected, stats, cumulative):
    label = f"round={index} {case}"
    if not np.array_equal(stats, cumulative):
        raise AssertionError(f"{label} cumulative expert counts {stats} != {cumulative}")
    if not np.isfinite(output).all() or not np.all(np.any(output != 0, axis=1)):
        raise AssertionError(f"{label} non-finite or empty output row")
    if expected is not None and not np.array_equal(output, expected):
        metrics = reference.error_metrics(output, expected)
        raise AssertionError(f"{label} output differs from isolated MTE: {metrics}")


def run_scenario(torch, group, config, transport, late_ms, early_reduce=False, a4_mte_schedule=0):
    model, rank = config["model"], group.rank()
    experts = model["num_experts"]
    settings = benchmark.numerical_settings(config)
    a4 = settings["routed_mode"] == "a4w4"
    forward = api.fp4_fp4_mega_moe if a4 else api.fp8_fp4_mega_moe
    world = group.size()
    delayed = late_source(experts, world)
    routed, extra = prepare_weights(torch, config, rank, a4, world)
    payloads, counts = prepare_inputs(torch, config, group, a4)
    isolated = {}

    def session(rounds, *, reuse):
        selected_transport = transport if reuse else "mte"
        buffer = api.SymmBuffer(
            group,
            **model,
            num_max_tokens_per_rank=CAPACITY,
            ranks_per_node=int(os.environ.get("LOCAL_WORLD_SIZE", "8")),
            mma_type="fp4xfp4" if a4 else "fp8xfp4",
            route_weight_before_quant=True,
            combine_transport=selected_transport,
            early_reduce=bool(early_reduce and reuse),
            # Use the untuned kernel and a fresh window as the numerical reference.
            a4_mte_schedule=a4_mte_schedule if reuse else 0,
        )

        def stage(case):
            for name, data in payloads[case].items():
                getattr(buffer, name)[: case.bs].copy_(data)

        # All collective validation and plan construction precedes the test.
        # In particular there must be no extra forward between launches 0 and 64.
        for case in dict.fromkeys(rounds):
            stage(case)
            buffer.validate_inputs(case.bs)
            buffer.prepare(case.bs)
            if buffer.routed_mode != settings["routed_mode"]:
                raise RuntimeError(f"Unexpected prepared precision {buffer.routed_mode}")
        stats = torch.full((experts // world,), 7, device="npu", dtype=torch.int32)
        snapshots = []
        torch.npu.synchronize()
        group.barrier("reuse session ready")
        for index, case in enumerate(rounds):
            stage(case)
            out = torch.full((case.bs, model["hidden"]), float("nan"), device="npu", dtype=torch.bfloat16)
            if reuse and index in DELAYED_ROUNDS:
                torch.npu.synchronize()
                group.barrier(f"before late source round={index}")
                if rank == delayed:
                    time.sleep(late_ms / 1000)
            forward(
                out,
                *routed,
                buffer,
                **extra,
                cumulative_local_expert_recv_stats=stats,
                activation_clamp=settings["activation_clamp"],
            )
            if buffer.last_launched_backend != "mte_optimized" or buffer.routed_mode != settings["routed_mode"]:
                raise RuntimeError(f"round={index} unexpected backend or precision: {buffer.last_launched_backend}")
            # Keep every launch observable without synchronizing between queued calls.
            snapshots.append((out, stats.clone()))
        torch.npu.synchronize()
        group.barrier("reuse session complete")
        queues = buffer.peer_queues_reserved
        buffer.destroy()
        if selected_transport != "auto" and queues != (selected_transport == "hybrid"):
            raise AssertionError(f"Requested {selected_transport}, peer_queues_reserved={queues}")

        cumulative = np.full(experts // world, 7, dtype=np.int64)
        for index, (case, (out, recv)) in enumerate(zip(rounds, snapshots)):
            cumulative += counts[case]
            output = out.float().cpu().numpy()
            verify_round(index, case, output, isolated[case] if reuse else None, recv.cpu().numpy(), cumulative)
            if not reuse:
                isolated[case] = output
        return queues

    for case in CASES:
        session((case,), reuse=False)
    if rank == 0:
        print(f"[REUSE] running {len(ROUNDS)} calls, late rank={delayed}", flush=True)
    queues = session(ROUNDS, reuse=True)
    group.barrier("reuse all ranks verified")
    return dict(
        passed=True,
        ep_size=world,
        model=model,
        routed_mode=settings["routed_mode"],
        combine_transport=transport,
        peer_queues_reserved=queues,
        isolated_mte_inputs=len(isolated),
        rounds=len(ROUNDS),
        checked_tokens_per_rank=sum(case.bs for case in ROUNDS),
        late_rank=delayed,
        late_ms=late_ms,
        early_reduce=early_reduce,
        a4_mte_schedule=a4_mte_schedule,
        delayed_rounds_zero_based=DELAYED_ROUNDS,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", action="store_true", help="Run all eight E/S/precision combinations")
    parser.add_argument("--num-experts", type=int, choices=EXPERTS)
    parser.add_argument("--shared", type=int, choices=(0, 1))
    parser.add_argument("--routed-mode", choices=MODES)
    parser.add_argument("--combine-transport", choices=("auto", "mte", "hybrid"), default="auto")
    parser.add_argument("--early-reduce", action="store_true")
    parser.add_argument("--a4-mte-schedule", type=int, choices=range(8), default=0)
    parser.add_argument("--late-ms", type=int, default=50, help="Delay the selected source after the host barrier")
    args = parser.parse_args(argv)
    if args.late_ms <= 0:
        parser.error("--late-ms must be positive")
    if args.matrix and any(v is not None for v in (args.num_experts, args.shared, args.routed_mode)):
        parser.error("--matrix cannot be combined with individual case selectors")
    if args.matrix:
        args.scenarios = list(product(EXPERTS, (0, 1), MODES))
    else:
        shared = 1 if args.shared is None else args.shared
        args.scenarios = [(args.num_experts or 384, shared, args.routed_mode or "a4w4")]
    if args.a4_mte_schedule and (
        args.matrix
        or args.routed_mode == "a8w4"
        or args.combine_transport == "hybrid"
        or (args.a4_mte_schedule & 4 and args.shared == 0)
    ):
        parser.error("Use A4 MTE scheduling on one A4W4 case and enable S1 for shared overlap")
    return args


def main():
    args = parse_args()
    world = int(os.environ.get("WORLD_SIZE", 0))
    local = int(os.environ.get("LOCAL_WORLD_SIZE", 0))
    if not (2 <= world <= 128 and 1 <= local <= world and world % local == 0):
        raise RuntimeError("Use torchrun with 2-128 ranks and equal ranks per node")
    if args.a4_mte_schedule and world not in (8, 16, 32):
        raise ValueError("A4 MTE scheduling requires EP8/16/32")
    valid = [s for s in args.scenarios if s[0] % world == 0 and s[0] // world <= 128]
    if not valid:
        raise ValueError(f"No selected model can shard its experts across EP{world}")
    args.scenarios = valid
    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    group = api.StoreGroup.from_env()
    try:
        collective_check(
            group,
            "reuse options",
            None,
            (args.scenarios, args.combine_transport, args.late_ms, args.early_reduce, args.a4_mte_schedule),
        )
        for scenario in args.scenarios:
            config = configuration(*scenario)
            collective_check(group, "reuse config", None, config)
            if group.rank() == 0:
                print(f"[REUSE] {scenario} transport={args.combine_transport}", flush=True)
            report = run_scenario(
                torch, group, config, args.combine_transport, args.late_ms, args.early_reduce, args.a4_mte_schedule
            )
            if group.rank() == 0:
                print(json.dumps(report), flush=True)
        group.close()
    except BaseException as error:
        group.abort(f"reuse: {type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
