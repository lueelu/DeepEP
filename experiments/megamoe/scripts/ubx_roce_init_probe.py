#!/usr/bin/env python3
"""Run the UBX EP32 L01 MegaMoE buffer constructor and teardown under torchrun."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import socket
import sys
import time


def emit(stage, status, **details):
    row = dict(
        timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        host=socket.gethostname(), pid=os.getpid(),
        rank=os.environ.get("RANK"), local_rank=os.environ.get("LOCAL_RANK"),
        stage=stage, status=status, **details,
    )
    sys.stdout.write(json.dumps(row, ensure_ascii=True) + "\n")
    sys.stdout.flush()


@contextmanager
def stage(name, **details):
    start = time.monotonic()
    emit(name, "begin", **details)
    try:
        yield
    except BaseException as error:
        emit(name, "failed", elapsed_s=round(time.monotonic() - start, 3),
             exception=type(error).__name__, error=str(error))
        raise
    emit(name, "ok", elapsed_s=round(time.monotonic() - start, 3))


def launch_rank():
    required = ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR",
                "MASTER_PORT", "DEEPEP_SHMEM_ENDPOINT")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise ValueError("Missing torchrun/SHMEM environment: " + ", ".join(missing))
    world, local_world, rank, local_rank = (int(os.environ[name]) for name in required[:4])
    if (world, local_world) != (32, 16):
        raise ValueError(f"L01 requires WORLD_SIZE=32 and LOCAL_WORLD_SIZE=16, got {world} and {local_world}")
    if not (0 <= rank < world and 0 <= local_rank < local_world and rank % local_world == local_rank):
        raise ValueError(f"Expected contiguous 16-rank nodes, got RANK={rank} and LOCAL_RANK={local_rank}")
    return local_rank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    with stage("environment", python=sys.executable, master_addr=os.environ.get("MASTER_ADDR"),
               master_port=os.environ.get("MASTER_PORT"), shmem_endpoint=os.environ.get("DEEPEP_SHMEM_ENDPOINT")):
        local_rank = launch_rank()
        if args.local_rank is not None and args.local_rank != local_rank:
            raise ValueError("--local-rank differs from LOCAL_RANK")
    with stage("imports"):
        import torch
        import torch_npu  # noqa: F401 - registers NPU support on torch
        from deep_ep_experimental.megamoe.api import StoreGroup, SymmBuffer

    with stage("set_device"):
        torch.set_num_threads(1)
        torch.npu.set_device(local_rank)
    with stage("store_connect"):
        group = StoreGroup.from_env()
    try:
        with stage("buffer_init"):
            buffer = SymmBuffer(
                group, num_experts=800, num_max_tokens_per_rank=39280, num_topk=25,
                hidden=4096, intermediate_hidden=1536, num_shared_experts=0,
                activation="gelu", mma_type="fp8xfp4", topk_weights_type=1,
                ranks_per_node=16, backend="mte_roce",
            )
        with stage("buffer_destroy"):
            buffer.destroy()
        with stage("store_close"):
            group.close()
    except BaseException as error:
        # Tell peers about the original failure without entering collective teardown.
        try:
            group.abort(f"L01 init probe: {type(error).__name__}: {error}")
        except Exception as abort_error:
            emit("store_abort", "failed", error=str(abort_error))
        raise


if __name__ == "__main__":
    main()
