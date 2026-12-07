# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""Per-rank device accuracy worker for QuantMatmulAllToAll."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path

from .installed import load_installed_ep_gmm_fused
from .qmma_cases import QmmaCase, required_symmetric_bytes, validate_qmma_topology
from .worker import environment


def run(args):
    record = json.loads(Path(args.case).read_text())
    case = QmmaCase(**{k: v for k, v in record.items() if k != "case_id"})
    package = load_installed_ep_gmm_fused()
    import torch
    import torch.distributed as dist
    import torch_npu

    from ..reference.qmma import check_qmma_output, make_qmma_inputs

    rank, local_rank, size, local_size = (
        int(os.environ[key]) for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
    )
    if local_size < 1 or size % local_size:
        raise ValueError("QMMA requires an equal number of ranks on every node")
    node_count = size // local_size
    _, _, world_size = validate_qmma_topology(
        ep_size=case.ep_size,
        nnodes=node_count,
        nproc_per_node=local_size,
    )
    node_rank = rank // local_size
    heap_size = required_symmetric_bytes(case)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "case": case.record(),
        "global_rank": rank,
        "ep_rank": rank,
        "node_rank": node_rank,
        "node_count": node_count,
        "ranks_per_node": local_size,
        "world_size": world_size,
        "cross_node": node_count > 1,
        "domain": 0,
        "mode": "accuracy",
        "accuracy_checked": False,
        "requested_heap_bytes": heap_size,
    }
    try:
        torch_npu.npu.set_device(local_rank)
        report["environment"] = environment(torch, torch_npu, package)
        # 两种握手方式:设置了环境变量 QMMA_DIRECT_SHMEM(值为 "ip:port")时直接用它握手,
        # 地址模式直接使用 SHMEM，进程组模式通过 HCCL 广播 unique ID。
        direct_bootstrap = os.environ.get("QMMA_DIRECT_SHMEM", "")
        report["direct_shmem_bootstrap"] = direct_bootstrap or None
        if direct_bootstrap:
            package.init_shmem_group(
                rank=rank,
                world_size=size,
                local_rank=local_rank,
                init_method=direct_bootstrap,
                heap_size=heap_size,
            )
        else:
            dist.init_process_group("hccl", timeout=timedelta(seconds=args.timeout))
            package.init_shmem_group(
                group=dist.group.WORLD,
                local_rank=local_rank,
                heap_size=heap_size,
            )
        # 生成输入与标准答案,然后调用算子(测试里 comm_interval 用默认值 0,即自动)。
        inputs, reference = make_qmma_inputs(torch, case, f"npu:{local_rank}", rank, block_rows=args.golden_block_rows)
        result = package.quant_matmul_alltoall(*inputs, format=case.format)
        accuracy = {"passed": True, "backend": "structured-cpu", "comparison": "exact-bf16"}
        try:
            stats, failure = check_qmma_output(torch, result, reference, case, rank, block_rows=args.golden_block_rows)
            accuracy["metrics"] = stats
            if failure:
                accuracy.update(passed=False, error=failure)
        except AssertionError as error:
            accuracy.update(passed=False, error=str(error))
        report["accuracy"] = accuracy
        report["accuracy_checked"] = True
        if direct_bootstrap:
            all_ranks_passed = bool(accuracy["passed"])
        else:
            passed = torch.tensor([int(accuracy["passed"])], dtype=torch.int32, device=f"npu:{local_rank}")
            dist.all_reduce(passed, op=dist.ReduceOp.MIN)
            all_ranks_passed = bool(passed.item())
        # 销毁通信域(集合操作,所有 rank 都要调),然后销毁进程组。
        package.destroy_shmem_group()
        if not direct_bootstrap:
            dist.destroy_process_group()
        if not all_ranks_passed:
            raise AssertionError("QMMA output check failed on at least one rank")
        report["passed"] = True
    except Exception as error:
        report.update(passed=False, error=repr(error))
        raise
    finally:
        (output / f"rank-{rank}.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--golden-block-rows", type=int, default=1024)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
