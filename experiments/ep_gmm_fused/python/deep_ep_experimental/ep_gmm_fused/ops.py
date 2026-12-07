# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Modified by zhu-mingzhe71 2026
"""Stable Python facade for CatCCOS UDMA operators."""

import struct
from numbers import Integral
from typing import Mapping, Optional, Sequence, Tuple, Union

import torch

from .runtime import get_shmem_config, get_udma_config
from ._tiling import TILING_FIELDS, validate_tiling


RouteInput = Union[torch.Tensor, Sequence[int]]


def _tiling_arguments(operator, tiling, x, weight, ep_size, output_all_to_allv=False):
    if tiling is None:
        return {}
    profile = validate_tiling(
        operator,
        tiling,
        output_all_to_allv=output_all_to_allv,
        m=x.shape[0],
        n=weight.shape[2],
        k=x.shape[1],
        world_size=ep_size,
    )
    return {"tiling": [profile[name] for name in TILING_FIELDS[operator]]}


_MOE_ROUTE_MAX_RANKS = 8
_MOE_ROUTE_MAX_LOCAL_EXPERTS = 64
_MOE_ROUTE_MAX_SEGMENTS = _MOE_ROUTE_MAX_RANKS * _MOE_ROUTE_MAX_LOCAL_EXPERTS
_MOE_ROUTE_HEADER_SIZE = 4 * 4
_MOE_ROUTE_PEER_ROWS_OFFSET = _MOE_ROUTE_HEADER_SIZE
_MOE_ROUTE_EXPERT_ROWS_OFFSET = _MOE_ROUTE_PEER_ROWS_OFFSET + _MOE_ROUTE_MAX_RANKS * 8
_MOE_ROUTE_SEGMENTS_OFFSET = _MOE_ROUTE_EXPERT_ROWS_OFFSET + _MOE_ROUTE_MAX_LOCAL_EXPERTS * 8
_MOE_ROUTE_SEGMENT_SIZE = 24
_MOE_ROUTE_METADATA_SIZE = _MOE_ROUTE_SEGMENTS_OFFSET + _MOE_ROUTE_MAX_SEGMENTS * _MOE_ROUTE_SEGMENT_SIZE


def _host_route_values(route: RouteInput, name: str):
    if torch.is_tensor(route):
        if route.device.type != "cpu":
            return None
        if route.dtype != torch.int64:
            raise TypeError("{} CPU tensor must have dtype torch.int64".format(name))
        values = route.reshape(-1).tolist()
    else:
        if isinstance(route, (str, bytes)):
            raise TypeError("{} must be a Tensor or a sequence of integers".format(name))
        try:
            values = list(route)
        except TypeError as error:
            raise TypeError("{} must be a Tensor or a sequence of integers".format(name)) from error

    normalized = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("{}[{}] must be an integer".format(name, index))
        value = int(value)
        if value < 0:
            raise ValueError("{}[{}] must be non-negative".format(name, index))
        normalized.append(value)
    return normalized


def _normalize_route(
    route: RouteInput,
    name: str,
    x: torch.Tensor,
    expected_elements: int,
):
    host_values = _host_route_values(route, name)
    if host_values is not None:
        if len(host_values) != expected_elements:
            raise ValueError("{} must contain {} elements".format(name, expected_elements))
        return (
            torch.tensor(host_values, dtype=torch.int64, device=x.device),
            host_values,
        )

    if route.dtype != torch.int64:
        raise TypeError("{} NPU tensor must have dtype torch.int64".format(name))
    if route.device != x.device:
        raise ValueError("{} and x must be on the same NPU".format(name))
    route = route.reshape(-1).contiguous()
    if route.numel() != expected_elements:
        raise ValueError("{} must contain {} elements".format(name, expected_elements))
    return route, None


def _normalize_received_rows(
    received_rows: Optional[int],
    global_route: torch.Tensor,
    global_host_values,
    max_rows: int,
) -> int:
    host_sum = sum(global_host_values) if global_host_values is not None else None
    if received_rows is None:
        received_rows = host_sum if host_sum is not None else int(global_route.sum().item())
    elif isinstance(received_rows, bool) or not isinstance(received_rows, Integral):
        raise TypeError("received_rows must be an integer")
    else:
        received_rows = int(received_rows)

    if received_rows < 0 or received_rows > max_rows:
        raise ValueError("received_rows must be in [0, ep_size * x.shape[0]]")
    if host_sum is not None and received_rows != host_sum:
        raise ValueError("received_rows does not match sum(global_tokens_per_local_expert)")
    return received_rows


def _build_route_metadata(
    global_host_values,
    ep_size: int,
    expert_num: int,
    device,
) -> torch.Tensor:
    """Pack CatCCOS route prefixes on the host and copy them to the NPU."""
    local_expert_num = expert_num // ep_size
    if ep_size > _MOE_ROUTE_MAX_RANKS:
        raise ValueError("route metadata supports at most 8 EP ranks")
    if local_expert_num > _MOE_ROUTE_MAX_LOCAL_EXPERTS:
        raise ValueError("route metadata supports at most 64 local experts")

    segment_count = ep_size * local_expert_num
    metadata = bytearray(_MOE_ROUTE_METADATA_SIZE)
    struct.pack_into(
        "<IIII",
        metadata,
        0,
        ep_size,
        local_expert_num,
        segment_count,
        0,
    )
    source_offsets = [0] * ep_size
    peer_rows = [0] * ep_size
    expert_rows = [0] * local_expert_num
    output_offset = 0
    segment_index = 0
    for local_expert in range(local_expert_num):
        for source_rank in range(ep_size):
            rows = global_host_values[source_rank * local_expert_num + local_expert]
            if rows > 0xFFFFFFFF:
                raise ValueError("global_tokens_per_local_expert values must fit uint32")
            struct.pack_into(
                "<QQIHH",
                metadata,
                _MOE_ROUTE_SEGMENTS_OFFSET + segment_index * _MOE_ROUTE_SEGMENT_SIZE,
                source_offsets[source_rank],
                output_offset,
                rows,
                source_rank,
                local_expert,
            )
            source_offsets[source_rank] += rows
            peer_rows[source_rank] += rows
            expert_rows[local_expert] += rows
            output_offset += rows
            segment_index += 1

    for source_rank, rows in enumerate(peer_rows):
        struct.pack_into("<Q", metadata, _MOE_ROUTE_PEER_ROWS_OFFSET + source_rank * 8, rows)
    for local_expert, rows in enumerate(expert_rows):
        struct.pack_into(
            "<Q",
            metadata,
            _MOE_ROUTE_EXPERT_ROWS_OFFSET + local_expert * 8,
            rows,
        )

    # frombuffer avoids converting the 12.6-KiB descriptor into Python ints.
    # The following .to() is the one additional H2D accepted by the host-route
    # convenience path.
    return torch.frombuffer(metadata, dtype=torch.uint8).to(device=device)


def alltoallv_gmm(
    x: torch.Tensor,
    weight: torch.Tensor,
    local_tokens_per_expert: RouteInput,
    global_tokens_per_local_expert: RouteInput,
    *,
    ep_size: int,
    expert_num: int,
    received_rows: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    output_all_to_allv: bool = False,
    all_to_allv_out: Optional[torch.Tensor] = None,
    tiling: Optional[Mapping[str, int]] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Dispatch tokens with UDMA and apply the destination rank's grouped matmuls.

    ``x`` is ordered by global expert according to ``local_tokens_per_expert``.
    Route inputs may be flat int64 tensors or host integer sequences with
    ``expert_num`` elements. The global table is laid out by source rank and
    then local expert.
    It is a regular contiguous BF16 NPU tensor; UDMA reads it directly as the
    local source of remote PUT operations, without symmetric-input staging.
    The output has exact shape ``[received_rows, n]``, where ``received_rows``
    equals the sum of the global route table. Pass the host-known value to avoid
    a device-to-host synchronization when the global route is an NPU tensor.
    Host routes are a convenience path that performs a small host-to-device copy
    on every call. When exporting AllToAllV, a host global route additionally
    builds and copies CatCCOS route-prefix metadata so the kernel can select its
    optimized metadata path. Reuse device route tensors for performance-critical
    loops; their export path avoids D2H and uses the compatible kernel fallback.

    When ``output_all_to_allv=True``, the call returns ``(output,
    all_to_allv_output)``. The second tensor is the exact BF16 activation consumed
    by grouped matmul, ordered by local expert first and source rank second, with
    shape ``[sum(global_tokens_per_local_expert), k]``. The default path selects
    the original kernel variant and performs no export copy.

    ``tiling`` overrides the built-in shape profile with a measured search
    result. Every rank must pass the same configuration for this collective.
    Load it once with :func:`load_tiling_config` outside the hot loop.
    """
    config = get_udma_config()
    if ep_size != config.world_size:
        raise ValueError("TP=1 requires ep_size == UDMA world_size")
    if expert_num <= 0 or expert_num % ep_size:
        raise ValueError("expert_num must be positive and divisible by ep_size")
    tiling_arguments = _tiling_arguments(
        "all_to_allv_grouped_mat_mul",
        tiling,
        x,
        weight,
        ep_size,
        output_all_to_allv,
    )
    local_tokens_per_expert, local_host_values = _normalize_route(
        local_tokens_per_expert,
        "local_tokens_per_expert",
        x,
        expert_num,
    )
    global_tokens_per_local_expert, global_host_values = _normalize_route(
        global_tokens_per_local_expert,
        "global_tokens_per_local_expert",
        x,
        expert_num,
    )
    if local_host_values is not None and sum(local_host_values) != x.shape[0]:
        raise ValueError("sum(local_tokens_per_expert) must equal x.shape[0]")
    received_rows = _normalize_received_rows(
        received_rows,
        global_tokens_per_local_expert,
        global_host_values,
        ep_size * x.shape[0],
    )
    arguments = (
        x,
        weight,
        local_tokens_per_expert,
        global_tokens_per_local_expert,
        ep_size,
        expert_num,
        received_rows,
    )
    if all_to_allv_out is not None and not output_all_to_allv:
        raise ValueError("all_to_allv_out requires output_all_to_allv=True")
    if not output_all_to_allv:
        if out is None:
            return torch.ops.deep_ep_ep_gmm_fused.all_to_allv_grouped_mat_mul_udma(*arguments, **tiling_arguments)
        return torch.ops.deep_ep_ep_gmm_fused.all_to_allv_grouped_mat_mul_udma_out(*arguments, out, **tiling_arguments)

    if all_to_allv_out is None:
        all_to_allv_out = torch.empty((received_rows, x.shape[1]), dtype=x.dtype, device=x.device)
    elif tuple(all_to_allv_out.shape) != (received_rows, x.shape[1]):
        raise ValueError("all_to_allv_out must have shape [sum(global_tokens_per_local_expert), x.shape[1]]")
    route_metadata = (
        _build_route_metadata(global_host_values, ep_size, expert_num, x.device)
        if global_host_values is not None
        else None
    )
    if out is None:
        return torch.ops.deep_ep_ep_gmm_fused.all_to_allv_grouped_mat_mul_udma_export(
            *arguments, route_metadata, all_to_allv_out, **tiling_arguments
        )
    return torch.ops.deep_ep_ep_gmm_fused.all_to_allv_grouped_mat_mul_udma_out_export(
        *arguments, route_metadata, out, all_to_allv_out, **tiling_arguments
    )


def gmm_alltoallv(
    x: torch.Tensor,
    weight: torch.Tensor,
    local_tokens_per_expert: RouteInput,
    global_tokens_per_local_expert: RouteInput,
    *,
    ep_size: int,
    expert_num: int,
    out: Optional[torch.Tensor] = None,
    tiling: Optional[Mapping[str, int]] = None,
) -> torch.Tensor:
    """Apply local grouped matmuls and return tokens with UDMA AllToAllV.

    ``x`` is a regular contiguous BF16 NPU tensor grouped by this rank's local
    experts and has ``sum(global_tokens_per_local_expert)`` rows. The result has
    shape ``[sum(local_tokens_per_expert), n]`` and resides in regular NPU memory.
    Route inputs may be flat int64 tensors or host integer sequences with
    ``expert_num`` elements. The global table is laid out by source rank and
    then local expert. Host routes are copied to the same NPU as ``x`` on every
    call. When ``local_tokens_per_expert`` is host-resident, its known sum is
    used to allocate the exact output without a route-count D2H synchronization.
    UDMA GET writes directly to that local allocation, so a reusable ``out`` can
    be created with :func:`torch.empty` and no symmetric-output staging or D2D
    copy is required.

    ``tiling`` accepts a search result loaded with :func:`load_tiling_config`.
    Meta/FakeTensor and ``torch.compile`` require ``out`` with shape
    ``[sum(local_tokens_per_expert), weight.shape[2]]``; that row count cannot
    be inferred from the input shape under imbalanced routing.
    All ranks in the collective must use the same configuration.
    """
    config = get_udma_config()
    if ep_size != config.world_size:
        raise ValueError("TP=1 requires ep_size == UDMA world_size")
    if expert_num <= 0 or expert_num % ep_size:
        raise ValueError("expert_num must be positive and divisible by ep_size")
    tiling_arguments = _tiling_arguments(
        "grouped_mat_mul_all_to_allv",
        tiling,
        x,
        weight,
        ep_size,
    )
    local_tokens_per_expert, local_host_values = _normalize_route(
        local_tokens_per_expert,
        "local_tokens_per_expert",
        x,
        expert_num,
    )
    global_tokens_per_local_expert, global_host_values = _normalize_route(
        global_tokens_per_local_expert,
        "global_tokens_per_local_expert",
        x,
        expert_num,
    )
    if global_host_values is not None and sum(global_host_values) != x.shape[0]:
        raise ValueError("sum(global_tokens_per_local_expert) must equal x.shape[0]")
    if local_host_values is not None:
        output_rows = sum(local_host_values)
        expected_output_shape = (output_rows, weight.shape[2])
        if out is None:
            out = torch.empty(expected_output_shape, dtype=x.dtype, device=x.device)
        elif tuple(out.shape) != expected_output_shape:
            raise ValueError("out must have shape [sum(local_tokens_per_expert), n]")
    arguments = (
        x,
        weight,
        local_tokens_per_expert,
        global_tokens_per_local_expert,
        ep_size,
        expert_num,
    )
    if out is None:
        return torch.ops.deep_ep_ep_gmm_fused.grouped_mat_mul_all_to_allv_udma(*arguments, **tiling_arguments)
    return torch.ops.deep_ep_ep_gmm_fused.grouped_mat_mul_all_to_allv_udma_out(*arguments, out, **tiling_arguments)


# Descriptive aliases share the callable, signature and return contract.
all_to_allv_grouped_matmul = alltoallv_gmm
grouped_matmul_all_to_allv = gmm_alltoallv


def quant_matmul_alltoall(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: Optional[torch.Tensor] = None,
    b_scale: Optional[torch.Tensor] = None,
    *,
    format: int,
    comm_interval: int = 0,
    lanes: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    本函数做两件事:(1) 在本卡上计算 Y = A x B;(2) 把 Y 按列平均切成 world_size 份,
    第 j 份通过 AllToAll 寄给第 j 张卡。调用结束后,每张卡都拿到
    [world_size*m, n/world_size] 的 BF16 结果,其中第 i 段 m 行来自 rank i。

    参数:
        a:   输入矩阵。MXFP8: [m, k],1 字节元素;MXFP4: [m, k/2](两个 4 位值打包成 1 字节);
             BF16: [m, k],torch.bfloat16。
        b:   权重矩阵。MXFP8: [k, n];MXFP4: [k, n/2];BF16: [k, n]。
        a_scale: A 的缩放系数,仅 MX 格式需要。形状 [m, padded_groups],每元素 1 字节(E8M0)。
        b_scale: B 的缩放系数,仅 MX 格式需要。形状 [padded_groups/2, n, 2]。
             其中 groups = ceil(k / 32)(每 32 个元素共享一个缩放系数),padded_groups 是把 groups 补成偶数。
        format: 0 = MXFP8,1 = MXFP4,2 = BF16。
        comm_interval: 通信间隔,即每算完多少个 M 方向的 tile 就发起一次通信。0 表示自动:
             min(32, max(1, ceil(m / 256)))。
        lanes: 通信队列对个数。一般不传(默认用初始化时的值);传了则必须与初始化时的值一致。
        out:  可选,预先分配好的输出张量。形状必须是 [world_size*m, n/world_size],BF16、连续、与 a 同一块 NPU。

    返回:
        torch.Tensor,形状 [world_size*m, n/world_size],dtype 为 torch.bfloat16。传了 out 时返回的就是 out 本身。

    注意:
        - 调用前必须已在所有 rank 上执行 init_shmem_group()，ep_size 取初始化时的 world_size。
        - 这是集合通信操作:所有 rank 必须以相同的参数、相同的顺序调用。
        - 算子排入当前 NPU stream 后返回。跨 stream 传递输入或输出时，调用方负责建立流依赖。
        - k 必须是 32 的倍数;n 必须能被 world_size 整除,且 n/world_size 必须是 256 的倍数(BF16 为 128 的倍数)。
        - init_shmem_group() 时的 heap_size 须覆盖算子所需的对称内存，否则会报 "shape exceeds heap_size"。
    """
    ep_size = get_shmem_config().world_size
    native = torch.ops.deep_ep_ep_gmm_fused
    if out is None:
        return native.quant_matmul_alltoall(a, b, a_scale, b_scale, format, comm_interval, ep_size, lanes)
    return native.quant_matmul_alltoall_out(a, b, a_scale, b_scale, format, comm_interval, ep_size, out, lanes)


def alltoall_matmul(a, b, *, a_scale=None, b_scale=None, out=None, window_rows=512, ring_slots=4):
    """Compute AllToAll(A) @ B.T on the current NPU stream, producing BF16 [M,N].

    A is contiguous [world*M,K/world], B is [N,K]. MXFP8 takes E8M0 scales
    [world*M,(K/world)/64,2] and [N,K/64,2]. All tensors use NPU ND storage.
    Initialize with init_shmem_group(); its group_size must match the wheel's
    EP_GMM_FUSED_ALLTOALL_GROUP_SIZE. The first call fixes the shape, dtype,
    window_rows and ring_slots until destroy_shmem_group(). Calls reuse the
    symmetric ring without a host wait. Cross-stream tensor dependencies are
    the caller's responsibility. Eager forward execution only.
    """
    get_shmem_config()
    native = torch.ops.deep_ep_ep_gmm_fused
    if out is None:
        return native.alltoall_matmul(a, b, a_scale, b_scale, window_rows, ring_slots)
    return native.alltoall_matmul_out(a, b, a_scale, b_scale, out, window_rows, ring_slots)
