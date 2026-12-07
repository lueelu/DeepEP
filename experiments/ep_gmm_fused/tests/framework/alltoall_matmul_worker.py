# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Installed-wheel correctness and lifecycle checks for AllToAll MatMul."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path

from .alltoall_matmul_cases import AllToAllMatmulCase
from .installed import load_installed_ep_gmm_fused
from .worker import environment


def run(args):
    record = json.loads(Path(args.case).read_text())
    case = AllToAllMatmulCase(**{k: v for k, v in record.items() if k != "case_id"})
    package = load_installed_ep_gmm_fused()
    import torch
    import torch.distributed as dist
    import torch_npu

    from ..reference.alltoall_matmul import make_inputs

    rank, local_rank, world = (int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
    if world != case.ep_size:
        raise ValueError("one AllToAll MatMul group must span all launched ranks")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "case": case.record(),
        "global_rank": rank,
        "world_size": world,
        "mode": "accuracy",
        "passed": False,
        "lifecycle_cycles_completed": 0,
        "phase": "setup",
    }
    try:
        torch_npu.npu.set_device(local_rank)
        report["environment"] = environment(torch, torch_npu, package)
        dist.init_process_group("hccl", timeout=timedelta(seconds=args.timeout))
        # Load the optional native extension before querying its exact ring/heap sizing.
        import importlib
        from deep_ep._native import require_native

        require_native("AllToAll MatMul workspace query")
        importlib.import_module("deep_ep_experimental.ep_gmm_fused._C")
        geometry = [case.m, case.n, case.k, world, case.window_rows, case.ring_slots, int(case.dtype == "mxfp8")]
        workspace, heap, compiled_group = torch.ops.deep_ep_ep_gmm_fused._alltoall_matmul_workspace(geometry)
        if compiled_group != case.group_size:
            raise ValueError("case group_size must match the installed wheel")
        inputs, expected = make_inputs(torch, case, rank, f"npu:{local_rank}")
        a, b, a_scale, b_scale = inputs
        kwargs = dict(a_scale=a_scale, b_scale=b_scale, window_rows=case.window_rows, ring_slots=case.ring_slots)
        init = dict(group_size=case.group_size, local_rank=local_rank, heap_size=heap)
        if args.bootstrap == "group":
            init["group"] = dist.group.WORLD
        else:
            init.update(
                rank=rank,
                world_size=world,
                init_method=f"{os.environ['MASTER_ADDR']}:{int(os.environ['MASTER_PORT']) + 1}",
            )
        # Input/reference preparation can finish at different times across hosts.
        dist.barrier()
        for cycle in range(2):
            report.update(lifecycle_cycle=cycle + 1, phase="initialize")
            package.init_shmem_group(**init)
            report["phase"] = "first_call"
            result = package.alltoall_matmul(a.clone(), b, **kwargs)
            torch.testing.assert_close(result.cpu(), expected, rtol=0.015625, atol=0.03125)
            report["phase"] = "workspace_reuse"
            out = torch.empty_like(result)
            assert package.alltoall_matmul(a, b, out=out, **kwargs) is out
            torch.testing.assert_close(out.cpu(), expected, rtol=0.015625, atol=0.03125)
            producer = torch_npu.npu.current_stream()
            consumer = torch_npu.npu.Stream()
            consumer.wait_stream(producer)
            with torch_npu.npu.stream(consumer):
                result = package.alltoall_matmul(a.clone(), b, **kwargs)
                torch.testing.assert_close(result.cpu(), expected, rtol=0.015625, atol=0.03125)
            queued = [package.alltoall_matmul(a.clone(), b, **kwargs) for _ in range(3)]
            for result in queued:
                torch.testing.assert_close(result.cpu(), expected, rtol=0.015625, atol=0.03125)
            report["phase"] = "destroy"
            package.destroy_shmem_group()
            # Finalize may return at different times; do not reuse its endpoint until all ranks finish.
            dist.barrier()
            report["lifecycle_cycles_completed"] = cycle + 1
        report.update(
            passed=True,
            accuracy_checked=True,
            workspace_bytes=workspace,
            heap_bytes=heap,
            bootstrap=args.bootstrap,
            lifecycle_cycles=2,
            phase="complete",
        )
        dist.destroy_process_group()
    except Exception as error:
        report["error"] = repr(error)
        raise
    finally:
        (output / f"rank-{rank}.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--bootstrap", choices=("group", "default"), default="group")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
