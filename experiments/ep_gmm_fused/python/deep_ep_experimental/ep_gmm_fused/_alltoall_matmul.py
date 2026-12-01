# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Fixed-shape AllToAll + MatMul with a reusable symmetric window ring."""

from contextlib import contextmanager
from dataclasses import dataclass
from importlib import import_module
import os
import threading

import torch

from deep_ep._native import require_native
from .runtime import _resolve_master_addr


@dataclass(frozen=True)
class AllToAllMatmulConfig:
    m: int
    n: int
    k: int
    dtype: str
    rank: int
    world_size: int
    group_size: int
    device: str
    init_method: str
    window_rows: int
    ring_slots: int
    workspace_bytes: int
    heap_size: int


_lock = threading.RLock()
_config = None
_session = None
_anchor = None
_closing = False
_leases = 0
_context_owned = False


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def init_alltoall_matmul(
    *, m, n, k, dtype="bf16", rank=None, world_size=None, device_id=None,
    group_size=None, init_method=None, window_rows=512, ring_slots=4, heap_size=None,
):
    """Collectively initialize one fixed-shape communication domain.

    M is each rank's output rows; K is the full reduction dimension.
    ``group_size`` must match EP_GMM_FUSED_ALLTOALL_GROUP_SIZE in the wheel.
    Peers with equal ``rank // group_size`` use UDMA; other peers use RDMA.
    Host placement and LOCAL_WORLD_SIZE do not select the transport.
    All members must pass the same geometry and call operators in the same order.
    One host thread owns initialization, calls and explicit collective teardown.
    """
    global _config, _session, _anchor, _closing
    import torch_npu

    with _lock:
        if _closing:
            raise RuntimeError("AllToAll MatMul setup/cleanup failed; destroy the group before reuse")
        if dtype not in ("bf16", "mxfp8"):
            raise ValueError("dtype must be bf16 or mxfp8")
        rank = int(os.environ.get("RANK", "0")) if rank is None else rank
        world_size = int(os.environ.get("WORLD_SIZE", "0")) if world_size is None else world_size
        if device_id is None:
            device_id = int(os.environ.get("LOCAL_RANK", torch_npu.npu.current_device()))
        for name, value, minimum in (
            ("m", m, 1), ("n", n, 1), ("k", k, 1), ("rank", rank, 0),
            ("world_size", world_size, 2), ("device_id", device_id, 0),
            ("window_rows", window_rows, 1), ("ring_slots", ring_slots, 2),
        ):
            _integer(value, name, minimum)
        if rank >= world_size:
            raise ValueError("rank must be smaller than world_size")
        if init_method is None:
            host = _resolve_master_addr(os.environ.get("ALLTOALL_MASTER_ADDR", os.environ.get("MASTER_ADDR", "127.0.0.1")))
            port = int(os.environ.get("ALLTOALL_MASTER_PORT", int(os.environ.get("MASTER_PORT", "29500")) + 1))
            if not 1 <= port <= 65535:
                raise ValueError("AllToAll bootstrap port must be in [1, 65535]")
            init_method = f"tcp://{host}:{port}"
        if not isinstance(init_method, str) or not init_method.startswith("tcp://"):
            raise ValueError("init_method must be a tcp://host:port endpoint")
        torch_npu.npu.set_device(device_id)
        core = require_native("AllToAll MatMul")
        if not hasattr(core, "create_alltoall_matmul_runtime"):
            raise RuntimeError("Install a wheel built with the AllToAll MatMul EP_GMM_FUSED extension")
        import_module(f"{__package__}._C")
        native = torch.ops.deep_ep_ep_gmm_fused
        geometry = [m, n, k, world_size, window_rows, ring_slots, int(dtype == "mxfp8")]
        workspace_bytes, required_heap, compiled_group = native._alltoall_matmul_workspace(geometry)
        group_size = compiled_group if group_size is None else _integer(group_size, "group_size", 1)
        if group_size != compiled_group:
            raise ValueError(f"group_size={group_size} differs from the wheel's compiled group size {compiled_group}")
        heap_size = required_heap if heap_size is None else _integer(heap_size, "heap_size", 1)
        if heap_size < required_heap:
            raise ValueError(f"heap_size must be at least {required_heap} bytes for this window layout")
        requested = AllToAllMatmulConfig(
            m, n, k, dtype, rank, world_size, group_size, f"npu:{device_id}", init_method,
            window_rows, ring_slots, workspace_bytes, heap_size,
        )
        if _config is not None:
            if requested != _config:
                raise RuntimeError("AllToAll MatMul is initialized with a different configuration")
            return _config
        anchor = torch.empty(0, dtype=torch.uint8, device=requested.device)
        session = core.create_alltoall_matmul_runtime(
            rank, world_size, group_size, heap_size, workspace_bytes, init_method,
        )
        # Retain ownership after any attachment failure; teardown is a collective.
        _session, _anchor, _config, _closing = session, anchor, requested, True
        native._attach_alltoall_matmul(
            anchor, rank, core.udma_workspace_address(session), session.capacity, geometry,
        )
        _closing = False
        return requested


def alltoall_matmul(a, b, *, a_scale=None, b_scale=None, out=None):
    """Compute AllToAll(A) @ B.T, returning BF16 [M,N] on the current NPU stream.

    A is contiguous [world*M,K/world], B is contiguous [N,K]. MXFP8 additionally
    takes E8M0 scales [world*M,(K/world)/64,2] and [N,K/64,2]. Inputs are ND NPU
    tensors; no implicit packing, transpose or cast is performed. This is an
    eager, forward-only collective; graph capture/compile are not qualified.
    """
    with _lock:
        if _config is None or _closing:
            raise RuntimeError("call init_alltoall_matmul() before the operator")
        native = torch.ops.deep_ep_ep_gmm_fused
        if out is None:
            return native.alltoall_matmul(a, b, a_scale, b_scale)
        native.alltoall_matmul_out(a, b, a_scale, b_scale, out)
        return out


def destroy_alltoall_matmul():
    """Collectively release this domain after all outstanding stream work."""
    global _config, _session, _anchor, _closing
    import torch_npu

    with _lock:
        if _leases:
            raise RuntimeError("cannot destroy a domain while alltoall_matmul_group contexts are active")
        if _session is not None:
            _closing = True
            with torch_npu.npu.device(_config.device):
                torch.ops.deep_ep_ep_gmm_fused._detach_alltoall_matmul(_anchor)
                _session.close()
            _config = _session = _anchor = None
            _closing = False


@contextmanager
def alltoall_matmul_group(**kwargs):
    """Own an initialized domain for the duration of a collective example."""
    global _leases, _context_owned
    with _lock:
        existed = _config is not None
        config = init_alltoall_matmul(**kwargs)
        if _leases == 0:
            _context_owned = not existed
        _leases += 1
    try:
        yield config
    finally:
        with _lock:
            _leases -= 1
            if _leases == 0 and _context_owned:
                _context_owned = False
                destroy_alltoall_matmul()
