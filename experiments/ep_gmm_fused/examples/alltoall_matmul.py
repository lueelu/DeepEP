# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""torchrun example: full-output CPU validation, then repeated asynchronous calls."""

import argparse
import json
import importlib
import os
import time

import torch
import torch.distributed as dist
import torch_npu

from deep_ep._native import require_native
from deep_ep_experimental.ep_gmm_fused import alltoall_matmul, init_shmem_group, destroy_shmem_group


def tensor_and_scale(rows, columns, seed, quantized):
    generator = torch.Generator().manual_seed(seed)
    values = torch.randint(-8, 9, (rows, columns), generator=generator).float() / 8
    if not quantized:
        tensor = values.to(torch.bfloat16)
        return tensor, None, tensor.float()
    tensor = values.to(torch.float8_e4m3fn)
    exponents = torch.randint(-2, 3, (rows, columns // 32), generator=generator)
    raw = (exponents + 127).to(torch.uint8).reshape(rows, columns // 64, 2)
    scale = raw.view(torch.float8_e8m0fnu)
    decoded = tensor.float() * torch.pow(2.0, exponents.float()).repeat_interleave(32, dim=1)
    return tensor, scale, decoded


def run(args):
    torch.set_num_threads(2)
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device_id = int(os.environ["LOCAL_RANK"])
    k = args.k if args.k is not None else world * 256
    if k % world or (args.dtype == "mxfp8" and (k // world) % 64):
        raise ValueError("K/world must be integral and, for MXFP8, divisible by 64")
    if not 0 <= args.warmup < args.iterations:
        raise ValueError("require 0 <= warmup < iterations")
    quantized = args.dtype == "mxfp8"
    a, a_scale, _ = tensor_and_scale(world * args.m, k // world, 100 + rank, quantized)
    b, b_scale, decoded_b = tensor_and_scale(args.n, k, 1000 + rank, quantized)
    expected = torch.zeros((args.m, args.n), dtype=torch.float32)
    for source in range(world):
        _, _, decoded_a = tensor_and_scale(world * args.m, k // world, 100 + source, quantized)
        chunk = decoded_a[rank * args.m : (rank + 1) * args.m]
        expected.add_(chunk @ decoded_b[:, source * (k // world) : (source + 1) * (k // world)].T)
    expected = expected.to(torch.bfloat16)
    torch_npu.npu.set_device(device_id)
    device = f"npu:{device_id}"
    a, b = a.to(device), b.to(device)
    scales = {} if not quantized else dict(a_scale=a_scale.to(device), b_scale=b_scale.to(device))
    dist.init_process_group("hccl")
    require_native("AllToAll MatMul workspace query")
    importlib.import_module("deep_ep_experimental.ep_gmm_fused._C")
    workspace_bytes, heap_size, compiled_group = torch.ops.deep_ep_ep_gmm_fused._alltoall_matmul_workspace(
        [args.m, args.n, k, world, args.window_rows, args.ring_slots, int(quantized)]
    )
    group_size = compiled_group if args.group_size is None else args.group_size
    init = dict(local_rank=device_id, heap_size=heap_size, group_size=group_size)
    if args.init_method:
        init.update(rank=rank, world_size=world, init_method=args.init_method.removeprefix("tcp://"))
    else:
        init["group"] = dist.group.WORLD
    config = init_shmem_group(**init)
    scales.update(window_rows=args.window_rows, ring_slots=args.ring_slots)
    try:
        # Input producer and output consumer are ordinary Torch operations on
        # the current stream; the operator itself does not synchronize the host.
        y = alltoall_matmul(a.clone(), b, **scales)
        actual = (y.float() + 1).cpu() - 1
        torch.testing.assert_close(actual, expected.float(), rtol=0.015625, atol=0.03125)
        out = torch.empty_like(y)
        assert alltoall_matmul(a, b, out=out, **scales) is out
        torch.testing.assert_close(out.cpu(), expected, rtol=0.015625, atol=0.03125)
        # Exercise workspace reuse across streams, including temporary inputs.
        with torch.npu.stream(torch.npu.Stream()):
            y = alltoall_matmul(a.clone(), b, **scales)
            torch.testing.assert_close(y.cpu(), expected, rtol=0.015625, atol=0.03125)
        # Submit several calls before any host wait, retaining independent
        # outputs while temporary input storage is managed by the allocator.
        queued = [alltoall_matmul(a.clone(), b, **scales) for _ in range(3)]
        for result in queued:
            torch.testing.assert_close(result.cpu(), expected, rtol=0.015625, atol=0.03125)
        samples = []
        for iteration in range(args.iterations):
            torch.npu.synchronize()
            begin = time.perf_counter_ns()
            alltoall_matmul(a, b, out=out, **scales)
            torch.npu.synchronize()
            elapsed_us = (time.perf_counter_ns() - begin) / 1000
            if iteration >= args.warmup:
                samples.append(elapsed_us)
        torch.testing.assert_close(out.cpu(), expected, rtol=0.015625, atol=0.03125)
        report = dict(
            rank=rank,
            world_size=world,
            group_size=config.group_size,
            dtype=args.dtype,
            shape=[args.m, args.n, k],
            correct=True,
            workspace_bytes=workspace_bytes,
            samples_us=samples,
            mean_us=sum(samples) / len(samples),
            timing="host submit-to-sync, including per-call device barrier and Torch dispatch",
        )
        # Keep the JSON and newline in one write when ranks share stdout.
        os.write(1, (json.dumps(report) + "\n").encode())
    finally:
        destroy_shmem_group()
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("bf16", "mxfp8"), default="bf16")
    parser.add_argument("--m", type=int, default=529)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--k", type=int)
    parser.add_argument("--group-size", type=int, help="must match the wheel's compiled group size")
    parser.add_argument("--window-rows", type=int, default=512)
    parser.add_argument("--ring-slots", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--init-method", help="optional SHMEM ip:port endpoint; defaults to ProcessGroup unique ID")
    run(parser.parse_args())
