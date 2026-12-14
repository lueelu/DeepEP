# Copyright (c) 2026, Lu Lu
"""Single-host accuracy checks for the installed public mesh_pcie V2 buffer."""

import argparse
from datetime import timedelta
from importlib.resources import files
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

import deep_ep


def run_check(check, tokens):
    rank, world = dist.get_rank(), dist.get_world_size()
    hidden, topk, experts = 7168, 6, 256
    local_experts = experts // world
    warmup = torch.tensor([rank + 1], dtype=torch.int32, device="npu")
    dist.all_reduce(warmup)
    if warmup.item() != world * (world + 1) // 2:
        raise RuntimeError("HCCL process group did not include all EP ranks")

    slot = torch.arange(tokens * topk, dtype=torch.int64).reshape(tokens, topk) % local_experts
    route = (slot + (rank + 1) % world * local_experts).npu()
    weights = (torch.arange(tokens * topk, dtype=torch.float32).reshape(tokens, topk) % 17 + 1) / 32
    rows = torch.arange(tokens, dtype=torch.float32).view(-1, 1).remainder(32)
    columns = torch.arange(hidden, dtype=torch.float32).remainder(16)
    outgoing = (rows + columns + 32 * rank).bfloat16()
    incoming = (rows + columns + 32 * ((rank - 1) % world)).bfloat16()

    checks = 0
    for fp8 in (False, True):
        buffer = deep_ep.ElasticBuffer(
            group=dist.group.WORLD,
            num_max_tokens_per_rank=tokens,
            hidden=hidden,
            num_topk=topk,
            use_fp8_dispatch=fp8,
            machine_type="mesh_pcie",
            explicitly_destroy=True,
        )
        try:
            if buffer.machine_type != "mesh_pcie" or buffer.transport != "mte":
                raise RuntimeError("Expected the public mesh_pcie Direct MTE backend")
            payload = outgoing.npu()
            if fp8:
                # Transfer FP8 as raw bytes so exact comparisons do not depend on a cast kernel.
                encoded = outgoing.float().div(16).to(torch.float8_e4m3fn).view(torch.uint8)
                expected = incoming.float().div(16).to(torch.float8_e4m3fn).view(torch.uint8)
                scales = (rows + torch.arange(hidden // 128, dtype=torch.float32) + rank + 1) / 64
                expected_scales = (
                    rows + torch.arange(hidden // 128, dtype=torch.float32) + (rank - 1) % world + 1
                ) / 64
                payload = (encoded.npu(), scales.npu())
            for weighted in (False, True):
                received, indices, recv_weights, handle, event = buffer.dispatch(
                    payload,
                    topk_idx=route,
                    topk_weights=weights.npu() if weighted else None,
                    num_experts=experts,
                    num_sms=8,
                    do_expand=False,
                    async_with_compute_stream=True,
                )
                event.current_stream_wait()
                if check == "dispatch":
                    if fp8:
                        torch.testing.assert_close(received[0].cpu(), expected, atol=0, rtol=0)
                        torch.testing.assert_close(received[1].cpu(), expected_scales, atol=0, rtol=0)
                    else:
                        torch.testing.assert_close(received.cpu(), incoming, atol=0, rtol=0)
                    torch.testing.assert_close(indices.cpu(), slot, atol=0, rtol=0)
                    if weighted:
                        torch.testing.assert_close(recv_weights.cpu(), weights, atol=0, rtol=0)
                    elif recv_weights is not None:
                        raise AssertionError("Dispatch returned an unrequested weights tensor")
                else:
                    expert_input = received[0].view(torch.float8_e4m3fn).bfloat16() if fp8 else received
                    result, returned_weights, event = buffer.combine(
                        expert_input * 2,
                        handle,
                        topk_weights=recv_weights,
                        num_sms=8,
                        async_with_compute_stream=True,
                    )
                    event.current_stream_wait()
                    expected_result = (
                        outgoing.float().div(16).to(torch.float8_e4m3fn).bfloat16() if fp8 else outgoing
                    ) * 2
                    torch.testing.assert_close(result.cpu(), expected_result, atol=0, rtol=0)
                    if weighted:
                        torch.testing.assert_close(returned_weights.cpu(), weights, atol=0, rtol=0)
                    elif returned_weights is not None:
                        raise AssertionError("Combine returned an unrequested weights tensor")
                checks += 1
        finally:
            buffer.destroy()
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=("dispatch", "combine"), required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if int(os.environ["LOCAL_WORLD_SIZE"]) != world:
        parser.error("mesh_pcie checks require all ranks on one host")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    try:
        checks = run_check(args.check, args.tokens)
        torch.npu.synchronize()
    finally:
        dist.destroy_process_group()
    build = json.loads(files("deep_ep").joinpath("_build_info.json").read_text(encoding="utf-8"))
    report = dict(
        rank=rank,
        world_size=world,
        check=args.check,
        tokens=args.tokens,
        machine_type="mesh_pcie",
        transport="mte",
        checks=checks,
        source_sha256=build["source_sha256"],
        passed=True,
    )
    with (args.output / f"rank-{rank}.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream)
    print(f"EP{world} mesh_pcie {args.check}: rank {rank}, {checks} cases passed", flush=True)


if __name__ == "__main__":
    main()
