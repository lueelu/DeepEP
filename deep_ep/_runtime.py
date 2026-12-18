# Copyright (c) 2026, Lu Lu

"""Shared V1/V2 resource owner; no EP algorithms are enabled by this module."""

import hashlib
import ipaddress
import os
import threading
import warnings
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from uuid import UUID

from ._machine import gather_records, placement_hosts
from ._native import dispatch_jit_enabled, npu_api, require_native
from ._store import StoreGroup

from ._backend_lock import LOCK as _LOCK

_OWNERS = set()


def integer(name, value, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def endpoint():
    value = os.environ.get("DEEPEP_SHMEM_ENDPOINT", "")
    if not value.startswith("tcp://") or len(value) >= 64:
        raise ValueError("Set DEEPEP_SHMEM_ENDPOINT=tcp://<IPv4>:<unused-port>")
    host, separator, port = value[6:].partition(":")
    if not separator or not port.isdecimal() or not 1024 <= int(port) <= 65535:
        raise ValueError("DEEPEP_SHMEM_ENDPOINT requires an unprivileged TCP port")
    ipaddress.IPv4Address(host)
    return value


def _host_boot_id():
    # hostname 可能在不同机器上重复；Linux boot_id 在本机各进程间一致。
    try:
        return UUID(Path("/proc/sys/kernel/random/boot_id").read_text().strip()).hex
    except (OSError, ValueError):
        # 先参加配置交换，让所有 rank 一起失败，不能退回不可靠的 hostname。
        return ""


def _physical_device_id(logical_device: int, visible_devices: str) -> int:
    """Resolve a local ordinal when launchers expose different devices to each rank."""
    if not visible_devices:
        return logical_device
    try:
        devices = [int(item.strip()) for item in visible_devices.split(",")]
    except ValueError:
        return -1
    if min(devices) < 0 or len(set(devices)) != len(devices) or not 0 <= logical_device < len(devices):
        return -1
    return devices[logical_device]


def rank_and_world(group, rank=None, world_size=None):
    """Resolve an explicit SHMEM identity or an existing framework group."""
    if group is None:
        from .buffers._elastic_layout import WORLD_SIZES

        integer("world_size", world_size, 2, 512)
        if world_size not in WORLD_SIZES:
            raise ValueError("Runtime supports EP2/4/8/16/32/64/128/256/512")
        integer("rank", rank, 0, world_size - 1)
        return rank, world_size
    if rank is not None or world_size is not None:
        raise ValueError("Pass either group or rank/world_size, not both")
    import torch.distributed as dist

    if not isinstance(group, dist.ProcessGroup):
        raise TypeError("group must be an initialized torch.distributed ProcessGroup")
    return dist.get_rank(group), dist.get_world_size(group)


class Runtime:
    """One explicit collective lifetime per Buffer; live owners are retained."""

    _megamoe = False
    _megamoe_train = False

    def __init__(
        self,
        group,
        capacity,
        timeout=120,
        *,
        udma=False,
        rank=None,
        world_size=None,
        bootstrap="default",
        combine_only=False,
        use_1g_huge_pages=False,
        debug_collectives=False,
    ):
        global _OWNERS
        native = require_native("Runtime.__init__")
        megamoe_backend = getattr(self, "_megamoe_backend", "mte")
        max_capacity = ((32 << 30) if megamoe_backend == "urma" else (1 << 30)) if self._megamoe else (1 << 63) - 1
        integer("capacity", capacity, 2 << 20, max_capacity)
        if capacity % (2 << 20):
            raise ValueError("capacity must be aligned to 2 MiB")
        integer("timeout", timeout, 1, 3600)
        if bootstrap not in ("default", "mpi"):
            raise ValueError("bootstrap must be default or mpi")
        if bootstrap == "mpi":
            if group is not None or not udma or self._megamoe:
                raise ValueError("MPI bootstrap requires explicit rank/world_size and the Elastic UDMA runtime")
            if not callable(getattr(native, "create_mpi_runtime", None)):
                raise RuntimeError("Rebuild/install DeepEP with MPI bootstrap support")
            try:
                mpi_rank, mpi_size = (int(os.environ[name]) for name in ("PMI_RANK", "PMI_SIZE"))
            except (KeyError, ValueError) as exc:
                raise ValueError("MPI bootstrap requires an MPICH launcher with PMI_RANK/PMI_SIZE") from exc
            if (rank, world_size) != (mpi_rank, mpi_size):
                raise ValueError("Explicit rank/world_size disagree with MPI_COMM_WORLD")
        address = "" if bootstrap == "mpi" else endpoint()
        if type(combine_only) is not bool or (combine_only and not udma):
            raise ValueError("combine_only requires a UDMA runtime and a bool value")
        self.combine_only = combine_only
        if type(use_1g_huge_pages) is not bool or (use_1g_huge_pages and (not udma or self._megamoe)):
            raise ValueError("use_1g_huge_pages requires an Elastic UDMA runtime and a bool value")
        self.use_1g_huge_pages = use_1g_huge_pages
        if type(debug_collectives) is not bool:
            raise TypeError("debug_collectives must be bool")
        if debug_collectives and group is None:
            raise ValueError("debug_collectives=True requires a ProcessGroup")
        self.debug_collectives = debug_collectives
        dense_qps = os.environ.get("DEEPEP_SHMEM_DENSE_QPS", "0")
        if dense_qps not in ("0", "1"):
            raise ValueError("DEEPEP_SHMEM_DENSE_QPS must be 0 or 1")
        self.bootstrap = bootstrap
        megamoe = self._megamoe or self._megamoe_train
        store_group = megamoe and isinstance(group, StoreGroup)
        if self._megamoe and (group is None or udma):
            raise ValueError("MegaMoE requires a ProcessGroup or StoreGroup and the MTE runtime")
        if self._megamoe_train and (udma or bootstrap != "default"):
            raise ValueError("MegaMoE training requires the MTE/default runtime")
        if store_group:
            if rank is not None or world_size is not None:
                raise ValueError("Pass either group or rank/world_size, not both")
            rank, size = group.rank(), group.size()
        elif self._megamoe_train and group is None:
            size = integer("world_size", world_size, 2, 1024)
            rank = integer("rank", rank, 0, size - 1)
        else:
            rank, size = rank_and_world(group, rank, world_size)
        factory = native.Runtime
        if megamoe:
            integer("world_size", size, 2, 1024 if self._megamoe_train else 128)
            factory = getattr(native, "create_megamoe_runtime", None)
            if factory is None:
                raise RuntimeError("Rebuild with DEEPEP_BUILD_MEGAMOE=ON")
            if self._megamoe_train:
                factory = partial(factory, bf16=True)
            elif megamoe_backend != "mte":
                factory = partial(factory, backend=megamoe_backend)
        else:
            from .buffers._elastic_layout import WORLD_SIZES

            if size not in WORLD_SIZES:
                raise ValueError("Runtime supports EP2/4/8/16/32/64/128/256/512")
        if group is not None and not store_group:
            import torch
            import torch.distributed as dist

            backend = str(dist.get_backend(group))
            if backend not in {"gloo", "hccl"}:
                raise NotImplementedError("Runtime bootstrap supports Gloo or HCCL process groups")
        npu = npu_api()
        self.device = npu.current_device()
        self.group = group
        self.ht_dispatch_program = None
        self.low_latency_comm_args = None
        self.closed = False
        with _LOCK:
            busy = native.runtime_busy() or any(
                owner.group is not group
                or owner.device != self.device
                or megamoe
                or owner._megamoe
                or owner._megamoe_train
                or bootstrap == "mpi"
                or owner.bootstrap == "mpi"
                for owner in _OWNERS
            )
            instance_id = native.next_instance_id()
            dynamic_meta = getattr(native, "shmem_dynamic_meta", False)
            jit_enabled = dispatch_jit_enabled(native)
            ll_world = 16 <= size <= 256
            preload_error = None
            # Dynamic SHMEM registers device modules before its first arena.
            # A later arena in the same group can have an 8 GiB LL workspace.
            if jit_enabled and dynamic_meta and udma and not combine_only and not busy:
                try:
                    from ._jit import preload_mesh

                    preload_mesh(native, low_latency=ll_world)
                except Exception as error:
                    preload_error = error
            if group is None:
                if busy:
                    raise RuntimeError("This process already owns a SHMEM runtime")
                if preload_error is not None:
                    raise RuntimeError(
                        f"Mesh Dispatch preload failed before SHMEM init: {preload_error}"
                    ) from preload_error
            else:

                def digest(value):
                    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:7], "little")

                # AOT skips the JIT first-use collectives. Check the mode in the existing exchange.
                status = int(busy) + 2 * int(preload_error is not None) + 4 * int(not jit_enabled)
                local_values = [capacity, timeout, digest(address), status]
                if megamoe:
                    host_id = _host_boot_id()
                    visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
                    local_values.extend(
                        [
                            digest(host_id) if host_id else 0,
                            digest(visible_devices),
                            _physical_device_id(self.device, visible_devices),
                        ]
                    )
                # Reserve eight flag bits: MegaMoE URMA and SHMEM metadata
                # mode must not alias each other or the runtime instance ID.
                local_values.append(
                    256 * instance_id
                    + int(udma)
                    + 2 * int(combine_only)
                    + 4 * int(dense_qps)
                    + 8 * int(use_1g_huge_pages)
                    + 16 * int(debug_collectives)
                    + 32 * int(self._megamoe_train)
                    + 64 * int(self._megamoe and megamoe_backend == "urma")
                    + 128 * int(dynamic_meta)
                )
                if store_group:
                    values = group.all_gather(local_values, "runtime configuration")
                else:
                    with torch.inference_mode(False), torch.no_grad():
                        local = torch.tensor(
                            local_values, dtype=torch.int64, device=f"npu:{self.device}" if backend == "hccl" else "cpu"
                        )
                        peers = [torch.empty_like(local) for _ in range(size)]
                    dist.all_gather(peers, local, group=group)
                    values = [value.cpu().tolist() for value in peers]
                failed = [peer for peer, value in enumerate(values) if value[3] & 2]
                if failed:
                    detail = f": {preload_error}" if preload_error is not None else ""
                    raise RuntimeError(
                        f"Mesh Dispatch preload failed on ranks {failed} before SHMEM init{detail}"
                    ) from preload_error
                if any(value[3] & 1 for value in values):
                    raise RuntimeError("A rank already owns a SHMEM runtime; destroy it collectively first")
                if any((value[3] & 4) != (values[0][3] & 4) for value in values):
                    raise ValueError("Ranks disagree on the Dispatch JIT build mode")
                if any(value[:3] != values[0][:3] for value in values):
                    raise ValueError("Ranks disagree on workspace capacity, timeout or bootstrap endpoint")
                if any(value[-1] != values[0][-1] for value in values):
                    raise ValueError(
                        "Ranks disagree on MTE/URMA runtime engines, QP configuration, page size, "
                        "debug_collectives or SHMEM metadata mode"
                    )
                if megamoe:
                    invalid_hosts = [i for i, value in enumerate(values) if value[4] == 0]
                    if invalid_hosts:
                        raise RuntimeError(
                            f"Cannot read a valid Linux /proc/sys/kernel/random/boot_id on group ranks {invalid_hosts}; "
                            "host identity is required before SHMEM initialization"
                        )
                    invalid_devices = [i for i, value in enumerate(values) if value[6] < 0]
                    if invalid_devices:
                        raise ValueError(f"Invalid visible-device mapping on group ranks {invalid_devices}")
                    devices = {}
                    for peer_rank, value in enumerate(values):
                        key = (value[4], value[6])
                        if key in devices:
                            raise ValueError(
                                f"Each rank must use a distinct local NPU: group ranks {devices[key]} and "
                                f"{peer_rank} use physical device {value[6]} on the same Linux host"
                            )
                        devices[key] = peer_rank
            uid = []
            if group is not None and not megamoe:
                result = None
                if rank == 0:
                    try:
                        result = (native.instance_unique_id(), None)
                    except Exception as exc:
                        result = (None, str(exc))
                gathered = [None] * size
                dist.all_gather_object(gathered, result, group=group)
                uid, error = gathered[0]
                if error:
                    raise RuntimeError(f"SHMEM UID creation failed: {error}")
            self.rank, self.world_size = rank, size
            self.capacity = capacity
            self.notify_lock = threading.RLock()
            self.notify_failed = False
            self.notify_inflight = None
            self.stream = npu.current_stream(self.device) if self._megamoe_train else npu.Stream(device=self.device)
            hosts = placement_hosts(group) if udma and group is not None else ()
            self.cross_host = bool(hosts)
            placement = (hosts,) if hosts else ()
            self.native = (
                native.create_combine_runtime(
                    rank, size, capacity, address, timeout, bootstrap == "mpi", use_1g_huge_pages, uid, *placement
                )
                if combine_only
                else native.create_mpi_runtime(rank, size, capacity, timeout, use_1g_huge_pages)
                if bootstrap == "mpi"
                else (
                    native.Runtime(rank, size, capacity, address, timeout, udma, use_1g_huge_pages, uid, *placement)
                    if not megamoe
                    else factory(rank, size, capacity, address, timeout)
                )
            )
            try:
                peer_error = getattr(self.native, "peer_access_error", "")
                self.ht_route_check_pending = self.cross_host and self.native.ht_route_check_pending
                if self.cross_host:
                    # Report any rank's peer access failure to the whole group before the first device barrier.
                    errors = gather_records(group, peer_error)
                    peer_error = next((f"EP rank {i}: {err}" for i, err in enumerate(errors) if err), "")
                if peer_error:
                    raise RuntimeError(peer_error)
            except Exception as error:
                if not self.cross_host:
                    self.close()
                    raise
                try:
                    self.native.abort_initialization()
                except Exception as cleanup_error:
                    error.add_note(f"native initialization cleanup: {cleanup_error}")
                finally:
                    self.closed = True
                raise
            _OWNERS.add(self)
            if capacity == 8 << 30 and ll_world:
                # LL peers must finish initialization before any payload writes.
                self.native.barrier()

    def ensure_alive(self):
        if self.closed:
            raise RuntimeError("Buffer runtime has been destroyed")
        if npu_api().current_device() != self.device:
            raise RuntimeError("Use Buffer on its creating NPU device")

    def close(self):
        global _OWNERS
        with getattr(self, "notify_lock", nullcontext()), _LOCK:
            if self.closed:
                return
            self.ensure_alive()
            self.stream.synchronize()
            self.native.close()
            self.notify_inflight = None
            self.ht_dispatch_program = None
            self.low_latency_comm_args = None
            self.closed = True
            _OWNERS.discard(self)

    def barrier(self):
        self.ensure_alive()
        npu_api().current_stream(self.device).synchronize()
        self.stream.synchronize()
        self.native.barrier()


def runtime_of(buffer):
    runtime = getattr(buffer, "_runtime", None)
    if runtime is None:
        raise RuntimeError("Buffer runtime was not initialized")
    return runtime


def warn_unclosed(buffer):
    runtime = getattr(buffer, "_runtime", None)
    if runtime is not None and not runtime.closed:
        warnings.warn(
            "Buffer.destroy() must be called collectively before process-group teardown; "
            "resources are retained to avoid a collective in garbage collection",
            ResourceWarning,
            stacklevel=2,
        )
