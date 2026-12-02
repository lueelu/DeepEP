# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Modified by zhu-mingzhe71 2026
"""EP_GMM_FUSED adapters for the UDMA and QMMA communication domains."""

import ipaddress
import os
import socket
import hashlib
import importlib
import json
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

import torch

from deep_ep._native import require_native


@dataclass(frozen=True)
class UdmaConfig:
    rank: int
    world_size: int
    init_method: str
    heap_size: int
    device: str
    mode: str = "default"
    members: tuple = ()


# QMMA 通信域的配置快照。init_qmma_group 成功后创建一份,之后每次调用算子都会读取它。
class QmmaConfig:
    """Process-local QMMA domain; the device kernel and tiling stay in CatCCOS."""

    def __init__(self, rank: int, world_size: int, lanes: int, heap_size: int):
        self.rank = rank
        self.world_size = world_size
        self.lanes = lanes
        self.heap_size = heap_size


_config: Optional[UdmaConfig] = None
_anchor: Optional[torch.Tensor] = None
_qmma_config: Optional[QmmaConfig] = None
_qmma_anchor: Optional[torch.Tensor] = None
_group_ref = None
_lock = threading.RLock()
_leases = 0
_context_owned = False
_session = None
_closing = False
_WORKSPACE_BYTES = 400 * 1024 * 1024 + 4096


def _env_int(name: str, default: Optional[int] = None) -> int:
    value = os.environ.get(name)
    if value is None:
        if default is None:
            raise RuntimeError(f"{name} is required")
        return default
    return int(value)


def _resolve_master_addr(host: str) -> str:
    """Return the numeric IPv4 address required by the SHMEM bootstrap."""
    try:
        return str(ipaddress.IPv4Address(host))
    except ipaddress.AddressValueError:
        try:
            return socket.gethostbyname(host)
        except OSError as error:
            raise RuntimeError(
                f"Unable to resolve UDMA bootstrap host {host!r} to an IPv4 address. "
                "Set UDMA_MASTER_ADDR to a reachable numeric IPv4 address."
            ) from error


def _control_device(group, device):
    backend = str(torch.distributed.get_backend(group)).lower()
    if backend == "hccl":
        return device
    if backend == "gloo":
        return "cpu"
    raise ValueError(f"group bootstrap supports HCCL or Gloo, got {backend}")


def _agree(group, device, config, valid, uid_size):
    """Fixed-size exchange also detects partial/reconfigured initialization."""
    common = (config.world_size, config.heap_size, config.members, config.mode, uid_size)
    digest = hashlib.sha256(json.dumps(common).encode()).digest()
    payload = torch.tensor([int(valid), int(_config is not None), *digest], dtype=torch.uint8, device=device)
    peers = [torch.empty_like(payload) for _ in range(config.world_size)]
    torch.distributed.all_gather(peers, payload, group=group)
    values = [peer.cpu().tolist() for peer in peers]
    if any(not value[0] for value in values) or any(value[1:] != values[0][1:] for value in values):
        raise RuntimeError("EP group initialization disagrees across ranks (domain/device/heap/state/UID ABI)")


def init_udma_group(
    *, group=None, rank=None, world_size=None, local_rank=None, init_method=None, heap_size=1 << 30
) -> UdmaConfig:
    """Initialize one process-local UDMA domain, collectively across its EP ranks.

    ``group=None`` preserves the PR's DEFAULT bootstrap and environment fallback.
    ``group=ep_group`` borrows a Gloo/HCCL ProcessGroup only to exchange an official
    SHMEM unique ID. It uses the currently bound NPU unless local_rank is supplied.
    A process can own one domain. Calls on all members must have the same order.
    Initialize, invoke operators and destroy in order on the same host thread.
    Existing external SHMEM instances cannot be implicitly adopted.
    """
    global _anchor, _config, _group_ref, _session, _closing
    with _lock:
        import torch_npu

        if _closing:
            raise RuntimeError("UDMA setup or cleanup did not complete; destroy the group collectively before reuse")
        if group is not None:
            if any(value is not None for value in (rank, world_size, init_method)):
                raise ValueError("group cannot be combined with rank, world_size or init_method")
            dist = torch.distributed
            if not dist.is_initialized():
                raise RuntimeError("initialize torch.distributed before using group")
            rank, world_size = dist.get_rank(group), dist.get_world_size(group)
            if rank < 0:
                raise ValueError("this process is not a member of group")
            members = tuple(dist.get_process_group_ranks(group))
            local_rank = torch_npu.npu.current_device() if local_rank is None else local_rank
            requested = UdmaConfig(rank, world_size, "", heap_size, f"npu:{local_rank}", "unique_id", members)
        else:
            rank = _env_int("RANK", 0) if rank is None else rank
            world_size = _env_int("WORLD_SIZE", 1) if world_size is None else world_size
            local_rank = _env_int("LOCAL_RANK", rank) if local_rank is None else local_rank
            if init_method is None:
                host = _resolve_master_addr(
                    os.environ.get("UDMA_MASTER_ADDR", os.environ.get("MASTER_ADDR", "127.0.0.1"))
                )
                port = int(os.environ.get("UDMA_MASTER_PORT", int(os.environ.get("MASTER_PORT", "29500")) + 1))
                if not 1 <= port <= 65535:
                    raise ValueError("UDMA bootstrap port must be in [1, 65535]")
                init_method = f"tcp://{host}:{port}"
            requested = UdmaConfig(rank, world_size, init_method, heap_size, f"npu:{local_rank}")
        valid = (
            all(isinstance(v, int) and not isinstance(v, bool) for v in (rank, world_size, heap_size, local_rank))
            and 0 <= rank < world_size <= 8
            and local_rank >= 0
            and _WORKSPACE_BYTES < heap_size < 1 << 63
            and (_config is None or (requested == _config and group is _group_ref))
        )
        if group is None and not valid:
            raise ValueError("invalid or incompatible UDMA rank/world/device/heap configuration")
        torch_npu.npu.set_device(local_rank)
        core = require_native("EP_GMM_FUSED")
        if not hasattr(core, "create_udma_runtime"):
            raise RuntimeError("Install a wheel built with DEEPEP_BUILD_EP_GMM_FUSED=ON")
        importlib.import_module(f"{__package__}._C")
        anchor = _anchor if _anchor is not None else torch.empty(0, dtype=torch.uint8, device=requested.device)
        native = torch.ops.deep_ep_ep_gmm_fused
        if group is not None:
            device = _control_device(group, requested.device)
            uid_size = core.udma_unique_id_size()
            valid = valid and (_config is not None or not core.runtime_busy())
            _agree(group, device, requested, valid, uid_size)
        if _config is not None:
            return _config
        uid_bytes = []
        if group is not None:
            # The source argument is a GLOBAL rank, even when EP does not include 0.
            root = members[0]
            uid = torch.empty(uid_size, dtype=torch.uint8, device=device)
            status = torch.ones(1, dtype=torch.uint8, device=device)
            root_error = None
            if rank == 0:
                try:
                    uid.copy_(torch.tensor(core.udma_unique_id(), dtype=torch.uint8, device=device))
                except Exception as error:
                    root_error = error
                    status.zero_()
            dist.broadcast(status, src=root, group=group)
            if not status.item():
                raise RuntimeError("EP root failed to create SHMEM unique ID") from root_error
            dist.broadcast(uid, src=root, group=group)
            uid_bytes = uid.cpu().tolist()
            torch_npu.npu.synchronize()
        session = core.create_udma_runtime(
            rank, world_size, heap_size, _WORKSPACE_BYTES, requested.init_method, uid_bytes
        )
        # Retain the owner even if attachment fails. Cleanup is an explicit
        # collective; never start it implicitly on one failed rank.
        _session = session
        _anchor, _config, _group_ref = anchor, requested, group
        _closing = True
        native._attach_udma(anchor, rank, world_size, core.udma_workspace_address(session), session.capacity)
        _closing = False
        return requested


def destroy_udma_group() -> None:
    """Synchronize and free owned resources; never destroy the borrowed ProcessGroup."""
    global _anchor, _config, _group_ref, _session, _closing
    with _lock:
        if _leases:
            raise RuntimeError("cannot destroy UDMA while udma_group contexts are active")
        if _session is not None:
            import torch_npu

            _closing = True
            with torch_npu.npu.device(_config.device):
                # Stop borrowing only after all kernels using the workspace finish.
                torch.ops.deep_ep_ep_gmm_fused._detach_udma(_anchor)
                _session.close()
            _anchor = _config = _group_ref = _session = None
            _closing = False


def get_udma_config() -> UdmaConfig:
    if _closing:
        raise RuntimeError("UDMA setup or cleanup did not complete; the workspace is unavailable")
    if _config is None:
        raise RuntimeError("UDMA is not initialized; call init_udma_group() first")
    return _config


@contextmanager
def udma_group(**kwargs) -> Iterator[UdmaConfig]:
    global _leases, _context_owned
    with _lock:
        was_initialized = _config is not None
        config = init_udma_group(**kwargs)
        if _leases == 0:
            _context_owned = not was_initialized
        _leases += 1
    try:
        yield config
    finally:
        with _lock:
            _leases -= 1
            if _leases == 0 and _context_owned:
                _context_owned = False
                destroy_udma_group()


# 决定"控制面"张量(用来广播 unique ID 和状态标志)放在哪个设备上:
#   HCCL 进程组:用 NPU(广播走 NPU 之间的 HCCL 通信);
#   Gloo 进程组:用 CPU(Gloo 是 CPU 上的通信后端)。
def _qmma_control_device(group, default_device):
    backend = str(torch.distributed.get_backend(group)).lower()
    if backend == "hccl":
        return default_device
    if backend == "gloo":
        return "cpu"
    raise ValueError(f"QMMA group bootstrap supports HCCL or Gloo, got {backend}")


def _require_qmma_native_core():
    """Load the component module before looking up its registered operators."""
    core = require_native("EP_GMM_FUSED")
    importlib.import_module(f"{__package__}._C")
    return core


def init_qmma_group(
    *,
    group=None,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    local_rank: Optional[int] = None,
    init_method: Optional[str] = None,
    lanes: int = 1,
    heap_size: int = 1 << 30,
) -> QmmaConfig:
    """初始化 QMMA 的通信域。这是集合操作,所有 rank 都要按相同的顺序调用。

    两种握手方式(二选一):
      1. 传 group(推荐):借用一个已初始化的 torch.distributed 进程组(HCCL 或 Gloo)。
         rank 0 生成 SHMEM unique ID("入场暗号"),通过 broadcast 广播给所有 rank,
         大家用同一个暗号加入同一个通信域。此时 rank / world_size 自动从 group 读取。
      2. 不传 group:手动给出 rank、world_size 和 init_method("ip:port" 形式的握手地址)。
         rank 0 在这个地址上监听,其他 rank 连上来交换握手信息。

    参数:
        group:        torch.distributed 的进程组;不能与 rank / world_size / init_method 同时给。
        rank:         本 rank 在通信域里的编号(不传 group 时必填)。
        world_size:   通信域的 rank 总数,范围 2~32(不传 group 时必填)。
        local_rank:   本进程使用的 NPU 编号;默认取当前已绑定的 NPU(group 模式)或 rank。
        init_method:  "ip:port" 握手地址(不传 group 时必填)。
        lanes:        每对 rank 之间的队列对(QP)个数,范围 1~4。
        heap_size:    对称堆大小(字节),默认 1 GiB。必须不小于算子形状所需的对称内存;
                      测试框架用 qmma_cases.required_symmetric_bytes 按形状计算。

    返回:
        QmmaConfig:初始化后的配置(rank / world_size / lanes / heap_size)。
    """
    global _qmma_anchor, _qmma_config
    if _qmma_config is not None:
        raise RuntimeError("QMMA group is already initialized")
    if lanes < 1 or lanes > 4:
        raise ValueError("lanes must be in [1, 4]")
    if heap_size <= 0:
        raise ValueError("heap_size must be positive")

    import torch_npu

    if group is not None:
        if any(value is not None for value in (rank, world_size, init_method)):
            raise ValueError("group cannot be combined with rank, world_size or init_method")
        dist = torch.distributed
        if not dist.is_initialized():
            raise RuntimeError("initialize torch.distributed before using group")
        rank = dist.get_rank(group)
        world_size = dist.get_world_size(group)
        local_rank = torch_npu.npu.current_device() if local_rank is None else local_rank
        device = f"npu:{local_rank}"
        if init_method is None:
            init_method = ""
    else:
        if rank is None or world_size is None:
            raise ValueError("rank and world_size are required without a process group")
        if local_rank is None:
            local_rank = rank

    if not 0 <= rank < world_size <= 32 or world_size < 2:
        raise ValueError("QMMA requires 0 <= rank < world_size and 2 <= world_size <= 32")
    if local_rank < 0:
        raise ValueError("local_rank must be non-negative")
    if init_method is None:
        raise ValueError("init_method is required without a distributed process group")
    torch_npu.npu.set_device(local_rank)
    anchor = torch.empty(0, dtype=torch.uint8, device=f"npu:{local_rank}")

    core = _require_qmma_native_core()
    native = torch.ops.deep_ep_ep_gmm_fused
    if group is not None:
        # ---- 用进程组广播 unique ID ----
        control_device = _qmma_control_device(group, f"npu:{local_rank}")
        uid_size = native._qmma_unique_id_size()
        members = tuple(torch.distributed.get_process_group_ranks(group))
        root = members[0]
        uid = torch.empty(uid_size, dtype=torch.int32, device=control_device)
        status = torch.ones(1, dtype=torch.int32, device=control_device)
        if rank == 0:
            try:
                uid.copy_(torch.tensor(native._qmma_unique_id(), dtype=torch.int32, device=control_device))
            except Exception:
                status.zero_()
        # 先广播状态,再广播暗号:这样 root 失败时所有 rank 都能一起报错,而不是各自挂起等待。
        torch.distributed.broadcast(status, src=root, group=group)
        if not bool(status.item()):
            raise RuntimeError("QMMA root failed to create the SHMEM unique ID")
        torch.distributed.broadcast(uid, src=root, group=group)
        unique_id = uid.cpu().tolist()
        anchor = torch.empty(0, dtype=torch.uint8, device=device)
    else:
        # 手动模式不用 unique ID,由 C++ 按 "ip:port" 握手。
        unique_id = []
    if len(init_method.encode("utf-8")) >= 256:
        raise ValueError("init_method is too long")
    if core.runtime_busy():
        raise RuntimeError("A SHMEM runtime already exists in this process")
    torch_npu.npu.synchronize()
    try:
        # 调用 C++ 的 _initialize_qmma(对应 QmmaRuntime::Initialize),真正建立通信域。
        native._initialize_qmma(anchor, rank, world_size, lanes, heap_size, init_method, unique_id)
    except Exception:
        try:
            native._poison_qmma()
        except Exception:
            pass
        raise
    # 记住锚点和配置,供之后的算子调用和 destroy 使用。
    _qmma_anchor = anchor
    _qmma_config = QmmaConfig(rank, world_size, lanes, heap_size)
    return _qmma_config


def destroy_qmma_group() -> None:
    """
    中文说明:销毁 QMMA 通信域。这是集合操作,所有 rank 都要调用。对应 C++ 的 QmmaRuntime::Destroy:
    先等算子用过的流跑完,做一次全体 barrier,再释放对称内存并结束 SHMEM 运行时。
    """
    global _qmma_anchor, _qmma_config
    if _qmma_config is None:
        return
    importlib.import_module(f"{__package__}._C")
    torch.ops.deep_ep_ep_gmm_fused._destroy_qmma(_qmma_anchor)
    _qmma_anchor = None
    _qmma_config = None


def _get_qmma_config() -> QmmaConfig:
    if _qmma_config is None:
        raise RuntimeError("QMMA is not initialized; call init_qmma_group() first")
    return _qmma_config
