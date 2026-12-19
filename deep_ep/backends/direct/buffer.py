"""Ascend expert-parallel communication Buffer."""

from __future__ import annotations

import os
import warnings
from contextlib import contextmanager, nullcontext
from threading import RLock
from typing import Any, List, Optional, Tuple, Union

from deep_ep._backend_lock import LOCK as _BOOTSTRAP_LOCK
from deep_ep.utils.api_statistics import initialize_api_statistics, record_native

from deep_ep.errors import NotifyWaitAborted

from ._native import get_native_class, load_native_module
from ._lifecycle import BufferLifecycle, exclusive, raise_if_notify_aborted, remember_init
from .config import Config, _MAX_NUM_AIV, _resolve_dispatch_channels, _validate_nonnegative_int, _validate_num_sms
from .event import EventHandle, EventOverlap
from deep_ep.token_layout import PermuteHandle
from .resources import Handle, Slot, SlotState
from .udma_policy import resolve_udma_policy, validate_manual_config


_ORPHANED_NATIVE_RESOURCES: list[tuple[Any, ...]] = []
_COMMUNICATION_STREAMS: dict[tuple[int, int], Any] = {}
_COMMUNICATION_STREAM_LOCK = RLock()
_MAX_SHMEM_INTRANODE_RANKS = 1024
_SUPPORTED_TRANSPORTS = frozenset(("auto", "mte", "roce", "sdma", "udma"))
_NO_TRACE = nullcontext()


def _cached_metadata_args(weights, send_head, omit_indices, split_notify):
    if weights is not None and any(
        os.environ.get(name, "1") == "1"
        for name in ("DEEPEP_CLOS_CACHED_WEIGHT_PACK", "DEEPEP_CLOS_CACHED_OMIT_TOPK_OUTPUT")
    ):
        if getattr(load_native_module(), "dispatch_metadata_output_version", 0) != 2:
            raise RuntimeError("rebuild host and kernels for cached weight packing")
        return send_head, omit_indices
    return (None, False) if split_notify else ()


def _route_version(indices):
    # Inference tensors have no version counter. Their immutability is a caller contract.
    if indices is None or (hasattr(indices, "is_inference") and indices.is_inference()):
        return None
    return getattr(indices, "_version", None)


class _V1Handle(tuple):
    """Six-tensor compatibility tuple retaining its originating Buffer."""

    def __new__(
        cls, tensors, owner, dispatch_plan=None, combine_plan=None, route_topk=0, topk_idx=None, expert_counts=None
    ):
        handle = super().__new__(cls, tensors)
        handle._buffer_owner = owner
        handle._dispatch_plan = dispatch_plan
        handle._combine_plan = combine_plan
        handle._route_topk = route_topk
        handle._topk_idx = topk_idx
        handle._topk_version = _route_version(topk_idx)
        # Native cached dispatch uses only the length. Reuse the existing counts
        # tensor instead of allocating an empty shape carrier on every replay.
        handle._expert_counts = expert_counts if topk_idx is not None else None
        return handle

    @property
    def num_channels(self) -> int:
        return int(self[1].size(1))


def _is_blackwell() -> bool:
    return False


class Buffer(BufferLifecycle):
    """Own one CANN SHMEM communication session and symmetric workspace.

    UDMA defaults to automatic peer/rank host tuning. Core counts
    still come from Config/set_num_sms; fewer cores group more peers per worker.
    Budgets that cannot fit even eight peers per worker raise before submission.

    ``num_bytes`` is the usable communication-workspace capacity. The native
    runtime maps it into one CANN SHMEM heap together with its metadata.
    ``transport`` selects the CANN SHMEM data-operation engine; ``auto`` uses
    MTE. ``udma`` enables both MTE and UDMA resources and selects the UDMA
    dispatch kernel; other transports keep the MTE dispatch kernel.
    ``udma_schedule="peer"`` retains the peer-owned UDMA scheduler. Experimental
    ``"token"`` assigns input channels/return rows to half the AIVs (at most 32),
    each with its own QP to all peers. All ranks must select the same schedule
    and launch configuration; changing schedule requires a new Buffer.
    ``udma_dispatch_peer_order`` and ``udma_combine_peer_order`` select immutable
    ``rank`` traversal in peer mode.
    Group orders require ``udma_ranks_per_group``, a positive divisor of EP size;
    groups are contiguous EP-local ranks, not automatically discovered servers.
    ``use_1g_huge_pages`` registers the workspace as one caller-owned CANN VMM
    buffer backed by 1 GiB HBM pages. It is disabled by default.
    ``shmem_ip_port=None`` selects UID bootstrap within the EP group. An
    IP/port endpoint must be passed explicitly; this class does not read
    ``ASCEND_DEEPEP_SHMEM_IP_PORT`` from the environment.
    ``low_latency_mode`` is retained by the native runtime for subsequent
    kernel/resource selection. The public layout, dispatch and combine
    signatures are identical for both dispatch implementations.
    """

    # ``num_sms`` follows the DeepEP public name for compatibility. On Ascend
    # it is the number of AIV task blocks used by a communication kernel. Zero
    # asks the backend to select the platform default explicitly.
    num_sms: int = 32

    @property
    def shmem_init_timeout_secs(self) -> int:
        """SHMEM initialization and bootstrap timeout in seconds (read-only)."""
        return self._shmem_init_timeout_secs

    @property
    def combine_notify(self) -> bool:
        """Whether this Buffer requests a separate combine rendezvous (read-only)."""
        return self._combine_notify

    @remember_init
    def __init__(
        self,
        group: Any,
        num_nvl_bytes: int = 0,
        num_rdma_bytes: int = 0,
        low_latency_mode: bool = False,
        num_qps_per_rank: int = 24,
        allow_nvlink_for_low_latency_mode: bool = True,
        allow_mnnvl: bool = False,
        explicitly_destroy: bool = False,
        enable_shrink: bool = False,
        comm: Optional[Any] = None,
        *,
        num_bytes: Optional[int] = None,
        transport: str = "auto",
        udma_schedule: Optional[str] = None,
        udma_dispatch_peer_order: Optional[str] = None,
        udma_combine_peer_order: Optional[str] = None,
        udma_ranks_per_group: Optional[int] = None,
        udma_peers_per_group_per_worker: Optional[int] = None,
        udma_workers_per_peer: Optional[int] = None,
        udma_qps_per_worker: Optional[int] = None,
        udma_auto_policy: bool = True,
        use_1g_huge_pages: bool = False,
        shmem_init_timeout_secs: int = 600,
        combine_notify: bool = False,
        shmem_ip_port: Optional[str] = None,
        num_max_tokens_per_rank: Optional[int] = None,
    ) -> None:
        _validate_shmem_init_timeout(shmem_init_timeout_secs)
        self._shmem_init_timeout_secs = shmem_init_timeout_secs
        if type(combine_notify) is not bool:
            raise TypeError("combine_notify must be a bool")
        self._combine_notify = combine_notify
        if _is_capturing():
            raise RuntimeError("construct Buffer outside NPU graph capture")
        if num_max_tokens_per_rank is not None:
            if isinstance(num_max_tokens_per_rank, bool) or not isinstance(num_max_tokens_per_rank, int):
                raise TypeError("num_max_tokens_per_rank must be an integer")
            if num_max_tokens_per_rank <= 0:
                raise ValueError("num_max_tokens_per_rank must be positive")
        rank, resolved_num_ranks, resolved_group = _resolve_group_or_comm(group, comm)
        resolved_num_bytes, resolved_nvl_bytes = _resolve_workspace_bytes(num_nvl_bytes, num_bytes)
        resolved_transport = _normalize_transport(transport)
        self._udma_auto_policy = resolve_udma_policy(
            udma_auto_policy,
            resolved_num_ranks,
            resolved_transport,
            udma_schedule,
            udma_dispatch_peer_order,
            udma_combine_peer_order,
            udma_ranks_per_group,
            udma_peers_per_group_per_worker,
            udma_workers_per_peer,
            udma_qps_per_worker,
            rank=rank,
            operation_config=True,
        )
        if self._udma_auto_policy is not None:
            udma_schedule = "peer"
            udma_dispatch_peer_order = udma_combine_peer_order = "rank"
            udma_ranks_per_group = self._udma_auto_policy.ranks_per_group
            udma_peers_per_group_per_worker = None
            udma_workers_per_peer = self._udma_auto_policy.workers_per_peer
            udma_qps_per_worker = self._udma_auto_policy.qps_per_worker
        else:
            udma_workers_per_peer = 1 if udma_workers_per_peer is None else udma_workers_per_peer
            udma_qps_per_worker = 1 if udma_qps_per_worker is None else udma_qps_per_worker
        udma_schedule = "peer" if udma_schedule is None else udma_schedule
        udma_dispatch_peer_order = "rank" if udma_dispatch_peer_order is None else udma_dispatch_peer_order
        udma_combine_peer_order = "rank" if udma_combine_peer_order is None else udma_combine_peer_order
        if udma_schedule not in ("peer", "token"):
            raise ValueError("udma_schedule must be 'peer' or 'token'")
        if udma_schedule == "token" and resolved_transport != "udma":
            raise ValueError("udma_schedule='token' requires transport='udma'")
        _validate_constructor(
            rank,
            resolved_num_ranks,
            resolved_nvl_bytes,
            num_rdma_bytes,
            low_latency_mode,
            num_qps_per_rank,
            allow_nvlink_for_low_latency_mode,
            allow_mnnvl,
            explicitly_destroy,
            enable_shrink,
            use_1g_huge_pages,
        )
        resolved_ip_port = shmem_ip_port
        if resolved_ip_port is not None and (not isinstance(resolved_ip_port, str) or not resolved_ip_port):
            raise ValueError("shmem_ip_port must be a non-empty string when specified")

        self.group = resolved_group
        self.rank = rank
        self.group_size = resolved_num_ranks
        self.num_ranks = resolved_num_ranks
        self.num_bytes = resolved_num_bytes
        self.num_nvl_bytes = resolved_nvl_bytes
        self.num_rdma_bytes = num_rdma_bytes
        self.transport = resolved_transport
        self._udma_schedule = udma_schedule
        peer_options = _validate_udma_peer_order(
            resolved_transport,
            udma_schedule,
            resolved_num_ranks,
            udma_dispatch_peer_order,
            udma_combine_peer_order,
            udma_ranks_per_group,
            udma_peers_per_group_per_worker,
            udma_workers_per_peer,
            udma_qps_per_worker,
        )
        self._udma_dispatch_peer_order = udma_dispatch_peer_order
        self._udma_combine_peer_order = udma_combine_peer_order
        self._udma_ranks_per_group = udma_ranks_per_group
        self._udma_peers_per_group_per_worker = (peer_options[3] or None) if len(peer_options) >= 4 else None
        self._udma_workers_per_peer = udma_workers_per_peer
        self._udma_qps_per_worker = udma_qps_per_worker
        self.low_latency_mode = low_latency_mode
        self.use_1g_huge_pages = use_1g_huge_pages
        self.num_qps_per_rank = num_qps_per_rank
        self.allow_nvlink_for_low_latency_mode = allow_nvlink_for_low_latency_mode
        self.allow_mnnvl = allow_mnnvl
        self.explicitly_destroy = explicitly_destroy
        self.enable_shrink = enable_shrink
        self._num_max_tokens_per_rank = num_max_tokens_per_rank

        self._lock = RLock()
        self._destroyed = False
        self._failed_event_tensors: Optional[Tuple[Any, ...]] = None
        self._kernel_trace = None
        self._trace_session = None
        from ...utils.kernel_trace import _recorder_enabled, attach_trace_session

        trace_enabled = resolved_transport == "udma" and _recorder_enabled()
        native_type = get_native_class("BufferRuntime")
        with _BOOTSTRAP_LOCK:
            unique_id, bootstrap_key = _prepare_shmem_bootstrap(
                resolved_group,
                comm,
                rank,
                resolved_num_ranks,
                resolved_num_bytes,
                resolved_transport,
                use_1g_huge_pages,
                resolved_ip_port,
                num_max_tokens_per_rank,
                udma_schedule,
                peer_options,
                combine_notify=combine_notify,
                shmem_init_timeout_secs=shmem_init_timeout_secs,
                trace_enabled=trace_enabled,
                **(
                    {"udma_auto_options": self._udma_auto_policy.signature()}
                    if self._udma_auto_policy is not None
                    else {}
                ),
            )
            self._native = native_type(
                rank,
                resolved_num_ranks,
                resolved_num_bytes,
                resolved_transport,
                low_latency_mode,
                resolved_ip_port or "",
                use_1g_huge_pages,
                unique_id,
                bootstrap_key,
                True,  # V1 requests shared Jetty when the resolved transport is UDMA.
                udma_schedule == "token",
                # Older manual options omit trailing defaults. Fill them before
                # appending the resource flag so it cannot become a QP count.
                *(peer_options + (0, 0, 0, 0, 1, 1)[len(peer_options) :]),
                self._udma_auto_policy is not None,
                self._udma_auto_policy.reservation_spec() if self._udma_auto_policy is not None else "",
                combine_notify,
                False,  # V1 does not fuse layout/notify.
                shmem_init_timeout_secs,
            )
            self.num_device_aiv = int(self._native.num_device_aiv())
            mapping_check = getattr(self, "_validate_native_mappings", None)
            if mapping_check is not None:
                mapping_check(comm if comm is not None else resolved_group)
            # Slot/generation tracks one layout -> dispatch -> combine session.
            # The native runtime owns the symmetric workspace itself.
            self._slot = Slot(0, owner=self, native_resources=self._native)
            self._communication_stream = get_global_comm_stream()
            if trace_enabled:
                self._kernel_trace, self._trace_session = attach_trace_session(
                    load_native_module(), resolved_group, rank, resolved_num_ranks, _bootstrap_all_gather, comm=comm
                )
        initialize_api_statistics()

    @property
    def udma_auto_policy(self):
        """Resolved immutable tuning parameters, or None. Does not bind core counts."""
        return self._udma_auto_policy

    @property
    def udma_dispatch_peer_order(self) -> str:
        return self._udma_dispatch_peer_order

    @property
    def udma_combine_peer_order(self) -> str:
        return self._udma_combine_peer_order

    @property
    def udma_ranks_per_group(self) -> Optional[int]:
        return self._udma_ranks_per_group

    @property
    def udma_workers_per_peer(self) -> int:
        return self._udma_workers_per_peer

    @property
    def udma_qps_per_worker(self) -> int:
        return self._udma_qps_per_worker

    @property
    def udma_peers_per_group_per_worker(self) -> Optional[int]:
        return self._udma_peers_per_group_per_worker

    @property
    def udma_schedule(self) -> str:
        """Immutable schedule; choose before SHMEM creates its peer/QP bindings."""
        return self._udma_schedule

    @property
    def slot(self) -> Slot:
        return self._slot

    @property
    def num_max_tokens_per_rank(self) -> Optional[int]:
        """Immutable common capacity; permits different local T, including zero.

        All EP ranks must agree on this value at construction. Size the SHMEM
        buffer using this capacity. None retains the equal-T V1 convention.
        Graph replay retains shapes/addresses: change values or mask routes
        with -1, rather than resizing tensors. Keep Buffer alive until every
        graph using it has been reset and all replay work has finished.
        Replay overwrites the graph's fixed outputs and handles; copy anything
        needed by a later backward pass before the next replay. Graphs sharing
        this Buffer must serialize communication through its common stream.
        """
        return self._num_max_tokens_per_rank

    @property
    def comm_meta_ptr(self) -> int:
        self._ensure_alive()
        return int(self._native.get_comm_meta_ptr())

    @property
    def native(self) -> Any:
        """Return the native resource owner for later runtime integration."""

        self._ensure_alive()
        return self._native

    @property
    def runtime(self) -> Any:
        """DeepEP-compatible alias for the native runtime object."""

        return self.native

    @property
    def communication_stream(self) -> Any:
        """Return the NPU stream reserved for communication operations."""

        return self.get_comm_stream()

    def is_available(self) -> bool:
        return not self._destroyed and bool(self._native.is_initialized())

    def acquire_slot(self) -> Slot:
        with self._lock:
            self._ensure_alive()
            self._slot.acquire()
            return self._slot

    def create_handle(self, slot: Slot, put_offset: Any) -> Handle:
        """Bind a dispatch ``put_offset`` handle to the active generation."""

        self._validate_slot(slot)
        if slot.state is not SlotState.DISPATCH_READY:
            raise RuntimeError("a Handle can only be created for a DISPATCH_READY Slot")
        if put_offset is None:
            raise ValueError("put_offset must not be None")
        return Handle(self, slot, put_offset)

    def validate_handle(self, handle: Handle) -> None:
        if not isinstance(handle, Handle):
            raise TypeError("handle must be a Handle")
        self._ensure_alive()
        handle.validate(self)

    def barrier(self) -> None:
        self._ensure_alive(allow_aborted=True)
        self._native.barrier()

    def _release_local_references(self) -> None:
        self._slot._discard()
        self._failed_event_tensors = None

    def _destroy_for_reinitialize(self) -> None:
        self.destroy()

    @exclusive
    def destroy(self) -> None:
        """Free the communication workspace when no operation is active."""

        if _is_capturing():
            raise RuntimeError("destroy Buffer outside NPU graph capture")
        with _BOOTSTRAP_LOCK, self._lock:
            if self._local_abort_incomplete():
                raise RuntimeError("Cannot collectively destroy a Buffer with incomplete local abort")
            if self._destroyed:
                return
            if self._slot.state is not SlotState.FREE:
                raise RuntimeError(
                    f"cannot destroy Buffer with active Slot: {self._slot.state.value}@{self._slot.generation}"
                )
            # Device work enqueued on the communication stream must finish
            # before its SHMEM queues and symmetric allocations are released.
            self._communication_stream.synchronize()
            try:
                self._detach_trace(synchronized=True)
            finally:
                self._native.destroy()
                self._destroyed = True
                self._failed_event_tensors = None
                self._communication_stream = None

    def _detach_trace(self, *, synchronized=False) -> None:
        identity = getattr(self, "_kernel_trace", None)
        session = getattr(self, "_trace_session", None)
        if identity is None and session is None:
            return
        from ...utils.kernel_trace import detach_trace_session

        self._kernel_trace = None
        self._trace_session = None
        detach_trace_session(identity, session, synchronized=synchronized)

    @staticmethod
    def is_sm90_compiled() -> bool:
        """Return whether CUDA SM90-specific kernels are available."""

        return False

    @staticmethod
    def set_num_sms(new_num_sms: int) -> None:
        """Set communication AIV task-block count using DeepEP's API name.

        ``new_num_sms`` does not change or reserve physical NPU cores. The value is
        copied to :attr:`Config.num_aiv`. Peer UDMA uses the fresh Notify
        count for logical channels. Even values retain DeepEP's configuration
        contract, and zero resets selection to the platform default.
        """

        if not isinstance(new_num_sms, int) or isinstance(new_num_sms, bool):
            raise TypeError("new_num_sms must be an integer")
        if new_num_sms < 0:
            raise ValueError("new_num_sms must be greater than or equal to zero")
        if 0 < new_num_sms < 8:
            raise ValueError("communication num_sms must be at least 8 (or zero for default)")
        if new_num_sms % 2:
            raise ValueError("new_num_sms must be even")
        if new_num_sms > _MAX_NUM_AIV:
            raise ValueError(f"new_num_sms must not exceed {_MAX_NUM_AIV}")
        Buffer.num_sms = new_num_sms

    def get_comm_stream(self) -> Any:
        """Return the internal NPU communication stream."""

        self._ensure_alive(allow_aborted=True)
        return self._communication_stream

    def _finish_comm_event(
        self,
        async_finish: bool,
        extra_tensors: Tuple[Any, ...],
        *,
        dispatch_consumers: Optional[Tuple[Any, ...]] = None,
    ) -> EventOverlap:
        try:
            if dispatch_consumers is not None:
                streams = {}
                _record_recv_outputs_on_current_stream(*dispatch_consumers, streams=streams)
            event = _try_record_event(self._communication_stream)
            if async_finish:
                resources = _compact_extra_tensors(extra_tensors)
                if dispatch_consumers is None:
                    return EventOverlap._from_resources(event, resources)
                # Native Layout and Dispatch protect inputs and outputs on the
                # execution stream. Keep all owners, even for shared views.
                return EventOverlap._from_resources(
                    event,
                    resources,
                    producer_tensors=(),
                    consumer_tensors=dispatch_consumers,
                    consumer_streams=tuple(streams.values()),
                )
            event.current_stream_wait()
        except Exception:
            # Native work has already been submitted. Do not reuse this Buffer
            # or let its outputs/SHMEM be reclaimed without a successful drain.
            # Explicit destroy() waits on the communication stream before
            # releasing these references. No synchronization is added here,
            # including when event recording fails during graph capture.
            self._failed_event_tensors = _compact_extra_tensors(extra_tensors)
            raise
        return EventOverlap()

    def get_dispatch_layout(
        self,
        topk_idx: Any,
        num_experts: int,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
        *,
        config: Optional[Config] = None,
    ) -> Tuple[Any, Optional[Any], Any, Any, EventOverlap]:
        """Build dispatch metadata. Pass the dispatch Config to match its AIV count on UDMA."""

        self._ensure_alive()
        _validate_operation_flags(async_finish, allocate_on_comm_stream)
        allocation_stream_id = _get_allocation_stream_id(allocate_on_comm_stream)
        _validate_previous_event(previous_event)
        if self.transport == "udma":
            layout_sms = (Buffer.num_sms if config is None else _config_to_native_args(config)[0]) or 32
            _validate_num_sms(layout_sms, self.num_device_aiv)
            layout = self._native.get_dispatch_layout_v2_simt
            layout_args = (layout_sms, allocation_stream_id)
        else:
            layout = self._native.get_dispatch_layout
            layout_args = (allocation_stream_id,)
        with _use_comm_stream_after_dependency(self._communication_stream, previous_event, allocation_stream_id):
            (
                num_tokens_per_rank,
                num_tokens_per_rdma_rank,
                num_tokens_per_expert,
                is_token_in_rank,
            ) = record_native(
                "get_dispatch_layout",
                layout,
                topk_idx,
                num_experts,
                *layout_args,
            )
        outputs = (num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank)
        event = self._finish_comm_event(async_finish, (topk_idx, *outputs), dispatch_consumers=outputs)
        return (*outputs, event)

    def dispatch(
        self,
        x: Union[Any, Tuple[Any, Any]],
        handle: Optional[Tuple[Any, ...]] = None,
        num_tokens_per_rank: Optional[Any] = None,
        num_tokens_per_rdma_rank: Optional[Any] = None,
        is_token_in_rank: Optional[Any] = None,
        num_tokens_per_expert: Optional[Any] = None,
        topk_idx: Optional[Any] = None,
        topk_weights: Optional[Any] = None,
        expert_alignment: int = 1,
        num_worst_tokens: int = 0,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
        zero_copy: bool = False,
        *,
        notify_num_sms: Optional[int] = None,
    ) -> Tuple[
        Union[Any, Tuple[Any, Any]],
        Optional[Any],
        Optional[Any],
        Optional[List[int]],
        Optional[Tuple[Any, ...]],
        EventOverlap,
    ]:
        """Dispatch tokens with the DeepEP V1 Python signature.

        Fresh and cached dispatch return independently owned GM tensors.
        Both values of the legacy zero_copy argument use the same dispatch path.
        UDMA writes payloads directly into the output tensors.
        Fresh peer UDMA uses 32 Notify channels by default. Pass notify_num_sms=0
        to follow Config. Cached dispatch keeps the original partition even if
        the communication core count changes. For weighted replay supply new
        contiguous FP32 topk_weights with the original handle, omit topk_idx,
        and keep the original indices unchanged. The third return value holds
        the newly routed weights. Plain six-tuples support payload-only replay.
        Non-cached fixed output requires num_worst_tokens == group_size * C,
        where C is num_max_tokens_per_rank (or local T with the equal-T default).
        A smaller bound is rejected before any communication is launched.
        """

        self._ensure_alive()
        if not isinstance(zero_copy, bool):
            raise TypeError("zero_copy must be a bool")
        _validate_operation_flags(async_finish, allocate_on_comm_stream)
        allocation_stream_id = _get_allocation_stream_id(allocate_on_comm_stream)
        _validate_previous_event(previous_event)
        x_tensor, x_scales = _split_x_and_scales(x)
        if self.num_max_tokens_per_rank is not None and x_tensor.size(0) > self.num_max_tokens_per_rank:
            raise ValueError("local token count exceeds num_max_tokens_per_rank")
        capturing = _is_capturing()
        if capturing and handle is None and num_worst_tokens <= 0:
            raise RuntimeError("NPU graph dispatch requires num_worst_tokens > 0 (no CPU count readback)")
        if handle is None and num_worst_tokens > 0:
            capacity = self.num_max_tokens_per_rank if self.num_max_tokens_per_rank is not None else x_tensor.size(0)
            if num_worst_tokens != self.group_size * capacity:
                raise ValueError("fixed dispatch output requires num_worst_tokens == group_size * capacity")
        if self._udma_auto_policy is not None:
            config = self._udma_auto_policy.resolve_config(config, Buffer.num_sms, rank=self.rank)
        elif self.transport == "udma":
            validate_manual_config(
                config, self.udma_schedule, self.udma_dispatch_peer_order, self.udma_combine_peer_order
            )
        elif config is None:
            config = self.get_dispatch_config(self.group_size)
        num_aiv, nvl_send, nvl_recv = _config_to_native_args(config)
        dispatch_sms = num_aiv or 32
        _validate_num_sms(dispatch_sms, self.num_device_aiv)
        if handle is not None:
            if isinstance(handle, _V1Handle) and handle._buffer_owner is not self:
                raise ValueError("V1 handle belongs to a different Buffer")
            if topk_idx is not None:
                raise ValueError("cached dispatch requires topk_idx=None")
            if topk_weights is not None:
                if not isinstance(handle, _V1Handle) or handle._topk_idx is None:
                    raise ValueError("weighted cached dispatch requires the original V1 handle with topk_idx")
                if handle._topk_version != _route_version(handle._topk_idx):
                    raise ValueError("topk_idx changed after dispatch; rebuild the V1 handle")
                topk_idx = handle._topk_idx
            (
                rank_prefix_matrix,
                channel_prefix_matrix,
                _recv_channel_prefix_matrix,
                recv_src_idx,
                is_token_in_rank_from_handle,
                _send_head,
            ) = _unpack_v1_handle(handle)
        channels = _resolve_dispatch_channels(
            notify_num_sms,
            dispatch_sms,
            self.num_device_aiv,
            peer_udma=self.transport == "udma" and self.udma_schedule == "peer",
            cached_channels=int(channel_prefix_matrix.size(1)) if handle is not None else None,
        )
        split_notify = channels != dispatch_sms
        notify_args = (channels,) if split_notify else ()
        launch_policy = (
            self._udma_auto_policy.for_launch(
                num_aiv,
                int(x_tensor.size(1)) * x_tensor.element_size(),
                "dispatch",
                element_bytes=x_tensor.element_size(),
                v2=False,
            )
            if self._udma_auto_policy is not None
            else None
        )
        del num_tokens_per_rdma_rank
        trace_session = getattr(self, "_trace_session", None)
        trace_call = _NO_TRACE

        if handle is not None:
            extra = _cached_metadata_args(topk_weights, _send_head, True, split_notify)
            num_recv_tokens = int(recv_src_idx.size(0))
            if trace_session is not None and not capturing:
                trace_handle = handle if isinstance(handle, _V1Handle) else None
                num_tokens = x_tensor.size(0)
                trace_call = trace_session.call_shape(
                    "dispatch",
                    x_tensor,
                    num_tokens=num_tokens,
                    num_experts=getattr(trace_handle, "_trace_num_experts", None),
                    topk=getattr(trace_handle, "_trace_topk", None),
                    handle=trace_handle,
                    cached=True,
                    capacity=self.num_max_tokens_per_rank or num_tokens,
                )
            with (
                _use_comm_stream_after_dependency(self._communication_stream, previous_event, allocation_stream_id),
                trace_call,
            ):
                try:
                    (
                        recv_x,
                        recv_x_scales,
                        _recv_topk_idx,
                        recv_topk_weights,
                        _num_recv_tokens_per_expert_list,
                        _rank_prefix_matrix,
                        _channel_prefix_matrix,
                        _recv_channel_prefix_matrix,
                        _recv_src_idx,
                        _send_head,
                        dispatch_plan,
                        _combine_plan,
                    ) = record_native(
                        "intranode_dispatch",
                        self._native.intranode_dispatch_with_plan,
                        x_tensor,
                        x_scales,
                        topk_idx,
                        topk_weights,
                        None,
                        is_token_in_rank_from_handle,
                        handle._expert_counts if topk_weights is not None else None,
                        num_recv_tokens,
                        rank_prefix_matrix,
                        channel_prefix_matrix,
                        expert_alignment,
                        num_worst_tokens,
                        num_aiv,
                        nvl_send,
                        nvl_recv,
                        False,  # Reserved in the native dispatch schema.
                        allocation_stream_id,
                        self.num_max_tokens_per_rank,
                        config.udma_peers_per_worker,
                        config.udma_wqes_per_visit,
                        getattr(handle, "_dispatch_plan", None),
                        launch_policy.native_plan() if launch_policy else [],
                        *extra,
                        *notify_args,
                    )
                except Exception as exc:
                    raise_if_notify_aborted(self, exc)
                    raise
            # A plain V1 tuple may require a newly built, independent plan.
            outputs = (recv_x, recv_x_scales, recv_topk_weights)
            routes = (
                _dispatch_route_tensors(handle, dispatch_plan, getattr(handle, "_combine_plan", None))
                if async_finish
                else (dispatch_plan,)
            )
            event = self._finish_comm_event(
                async_finish,
                (*outputs, topk_idx, topk_weights, dispatch_plan, *handle),
                dispatch_consumers=(*outputs, *routes),
            )
            return (
                _pack_x_and_scales(recv_x, recv_x_scales, x_scales is not None),
                None,
                recv_topk_weights,
                None,
                None,
                event,
            )

        if num_tokens_per_rank is None:
            raise ValueError("num_tokens_per_rank is required for non-cached dispatch")
        if is_token_in_rank is None:
            raise ValueError("is_token_in_rank is required for non-cached dispatch")
        if num_tokens_per_expert is None:
            raise ValueError("num_tokens_per_expert is required for non-cached dispatch")
        if trace_session is not None and not capturing:
            num_tokens = x_tensor.size(0)
            trace_num_experts = num_tokens_per_expert.numel()
            trace_topk = topk_idx.size(1) if getattr(topk_idx, "ndim", None) == 2 else None
            trace_call = trace_session.call_shape(
                "dispatch",
                x_tensor,
                num_tokens=num_tokens,
                num_experts=trace_num_experts,
                topk=trace_topk,
                capacity=self.num_max_tokens_per_rank or num_tokens,
            )
        with (
            _use_comm_stream_after_dependency(self._communication_stream, previous_event, allocation_stream_id),
            trace_call as trace_metadata,
        ):
            try:
                (
                    recv_x,
                    recv_x_scales,
                    recv_topk_idx,
                    recv_topk_weights,
                    num_recv_tokens_per_expert_list,
                    rank_prefix_matrix,
                    channel_prefix_matrix,
                    recv_channel_prefix_matrix,
                    recv_src_idx,
                    send_head,
                    dispatch_plan,
                    combine_plan,
                ) = record_native(
                    "intranode_dispatch",
                    self._native.intranode_dispatch_with_plan,
                    x_tensor,
                    x_scales,
                    topk_idx,
                    topk_weights,
                    num_tokens_per_rank,
                    is_token_in_rank,
                    num_tokens_per_expert,
                    0,
                    None,
                    None,
                    expert_alignment,
                    num_worst_tokens,
                    num_aiv,
                    nvl_send,
                    nvl_recv,
                    False,
                    allocation_stream_id,
                    self.num_max_tokens_per_rank,
                    config.udma_peers_per_worker,
                    config.udma_wqes_per_visit,
                    None,
                    launch_policy.native_plan() if launch_policy else [],
                    *((None, False, channels) if split_notify else ()),
                )
            except Exception as exc:
                raise_if_notify_aborted(self, exc)
                raise
        v1_handle = _V1Handle(
            (
                rank_prefix_matrix,
                channel_prefix_matrix,
                recv_channel_prefix_matrix,
                recv_src_idx,
                is_token_in_rank,
                send_head,
            ),
            self,
            dispatch_plan,
            combine_plan,
            int(topk_idx.size(1)) if combine_plan is not None else 0,
            topk_idx,
            num_tokens_per_expert,
        )
        if trace_metadata is not None:
            v1_handle._trace_num_experts = trace_num_experts
            v1_handle._trace_topk = trace_topk
            v1_handle._trace_handle_id = trace_metadata["handle_id"]
            if "dispatch_count" in trace_metadata:
                v1_handle._trace_dispatch_count = trace_metadata["dispatch_count"]
        outputs = (recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights)
        event = self._finish_comm_event(
            async_finish,
            (*outputs, *v1_handle, dispatch_plan, combine_plan),
            dispatch_consumers=(*outputs, *_dispatch_route_tensors(v1_handle, dispatch_plan, combine_plan)),
        )
        return (
            _pack_x_and_scales(recv_x, recv_x_scales, x_scales is not None),
            recv_topk_idx,
            recv_topk_weights,
            list(num_recv_tokens_per_expert_list),
            v1_handle,
            event,
        )

    def combine(
        self,
        x: Any,
        handle: Tuple[Any, ...],
        topk_weights: Optional[Any] = None,
        bias: Union[Any, Tuple[Any, Any], None] = None,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
        *,
        combine_num_sms: int = 0,
        reduce_num_sms: int = 0,
    ) -> Tuple[Any, Optional[Any], EventOverlap]:
        """Submit communication and reduction on the same stream and return one completion event.

        On UDMA, combine_num_sms and reduce_num_sms independently override the
        communication and reduction AIV counts. Zero inherits the V1 Config
        for that stage. Dispatch channels and the original handle stay unchanged.
        """

        self._ensure_alive()
        _validate_operation_flags(async_finish, allocate_on_comm_stream)
        allocation_stream_id = _get_allocation_stream_id(allocate_on_comm_stream)
        _validate_previous_event(previous_event)
        if self._udma_auto_policy is not None:
            config = self._udma_auto_policy.resolve_config(config, Buffer.num_sms, rank=self.rank)
        elif self.transport == "udma":
            validate_manual_config(
                config, self.udma_schedule, self.udma_dispatch_peer_order, self.udma_combine_peer_order
            )
        elif config is None:
            config = self.get_combine_config(self.group_size)
        num_aiv, nvl_send, nvl_recv = _config_to_native_args(config)
        _validate_nonnegative_int("combine_num_sms", combine_num_sms)
        _validate_nonnegative_int("reduce_num_sms", reduce_num_sms)
        default_aiv = num_aiv or 32
        comm_aiv = combine_num_sms or default_aiv
        reduce_aiv = reduce_num_sms or default_aiv
        _validate_num_sms(comm_aiv)
        _validate_num_sms(reduce_aiv, communication=False)
        if self.transport != "udma" and (comm_aiv != default_aiv or reduce_aiv != default_aiv):
            raise ValueError("independent combine/reduce core counts require UDMA")
        launch_policy = (
            self._udma_auto_policy.for_launch(
                comm_aiv,
                int(x.size(1)) * x.element_size(),
                "weighted" if topk_weights is not None else "combine",
                v2=False,
            )
            if self._udma_auto_policy is not None
            else None
        )
        if isinstance(handle, _V1Handle) and handle._buffer_owner is not self:
            raise ValueError("V1 handle belongs to a different Buffer")
        (
            rank_prefix_matrix,
            _send_channel_prefix_matrix,
            channel_prefix_matrix,
            src_idx,
            _is_recv_token_in_rank,
            send_head,
        ) = _unpack_v1_handle(handle)
        bias_0, bias_1 = self._unpack_bias(bias)

        trace_session = getattr(self, "_trace_session", None)
        trace_call = _NO_TRACE
        if trace_session is not None and not _is_capturing():
            trace_handle = handle if isinstance(handle, _V1Handle) else None
            num_tokens = send_head.size(0)
            trace_topk = getattr(trace_handle, "_trace_topk", None)
            if trace_topk is None and getattr(topk_weights, "ndim", None) == 2:
                trace_topk = topk_weights.size(1)
            trace_call = trace_session.call_shape(
                "combine",
                x,
                num_tokens=num_tokens,
                num_experts=getattr(trace_handle, "_trace_num_experts", None),
                topk=trace_topk,
                handle=trace_handle,
                capacity=self.num_max_tokens_per_rank or num_tokens,
            )
        with (
            _use_comm_stream_after_dependency(self._communication_stream, previous_event, allocation_stream_id),
            trace_call,
        ):
            recv_x, recv_topk_weights = record_native(
                "intranode_combine",
                self._native.intranode_combine,
                x,
                topk_weights,
                bias_0,
                bias_1,
                src_idx,
                rank_prefix_matrix,
                channel_prefix_matrix,
                send_head,
                comm_aiv,
                nvl_send,
                nvl_recv,
                allocation_stream_id,
                self.num_max_tokens_per_rank,
                launch_policy.peers_per_worker if launch_policy else config.udma_peers_per_worker,
                launch_policy.wqes_per_visit if launch_policy else config.udma_wqes_per_visit,
                launch_policy.native_plan() if launch_policy else [],
                getattr(handle, "_combine_plan", None),
                getattr(handle, "_route_topk", 0),
                reduce_aiv,
            )
        _record_recv_outputs_on_current_stream(recv_x, recv_topk_weights)
        event = self._finish_comm_event(async_finish, (recv_x, recv_topk_weights))
        return recv_x, recv_topk_weights, event

    def permute(
        self,
        x: Union[Any, Tuple[Any, Any]],
        recv_topk_idx: Optional[Any] = None,
        topk_weights: Optional[Any] = None,
        num_tokens_per_expert: Optional[List[int]] = None,
        expert_alignment: Optional[int] = None,
        handle: Optional[PermuteHandle] = None,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[
        Union[Any, Tuple[Any, Any]],
        Optional[Any],
        PermuteHandle,
        EventOverlap,
    ]:
        """Permute rows using all device AIVs unless config explicitly selects cores."""

        self._ensure_alive()
        _validate_operation_flags(async_finish, allocate_on_comm_stream)
        allocation_stream_id = _get_allocation_stream_id(allocate_on_comm_stream)
        _validate_previous_event(previous_event)
        x_tensor, x_scales = _split_x_and_scales(x)
        num_aiv = 0 if config is None else _config_to_native_args(config)[0]

        if handle is None:
            if recv_topk_idx is None:
                raise ValueError("recv_topk_idx is required for non-cached permute")
            if num_tokens_per_expert is None:
                raise ValueError("num_tokens_per_expert is required for non-cached permute")
            if expert_alignment is None:
                expert_alignment = 1
            aligned_counts = _validate_permute_counts(num_tokens_per_expert, expert_alignment)
            cached_num_expanded_tokens = 0
            cached_expert_offsets = None
            cached_actual_expert_counts = None
            cached_mapping = None
        else:
            if not isinstance(handle, PermuteHandle):
                raise TypeError("handle must be an PermuteHandle")
            if int(x_tensor.size(0)) != handle.num_recv_tokens:
                raise ValueError("cached permute x must match the handle num_recv_tokens")
            if recv_topk_idx is not None:
                raise ValueError("cached permute requires recv_topk_idx=None")
            if num_tokens_per_expert is not None:
                raise ValueError("cached permute requires num_tokens_per_expert=None")
            if expert_alignment is not None and (expert_alignment != handle.expert_alignment):
                raise ValueError("cached permute expert_alignment must match the handle")
            expert_alignment = handle.expert_alignment
            aligned_counts = []
            cached_num_expanded_tokens = handle.num_expanded_tokens
            cached_expert_offsets = handle.expert_offsets
            cached_actual_expert_counts = handle.actual_expert_counts
            cached_mapping = handle.recv_to_expanded_idx

        with _use_comm_stream_after_dependency(self._communication_stream, previous_event, allocation_stream_id):
            (
                expanded_x,
                expanded_x_scales,
                expanded_topk_weights,
                expert_offsets,
                actual_expert_counts,
                recv_to_expanded_idx,
            ) = self._native.permute(
                x_tensor,
                x_scales,
                recv_topk_idx,
                topk_weights,
                aligned_counts,
                expert_alignment,
                cached_num_expanded_tokens,
                cached_expert_offsets,
                cached_actual_expert_counts,
                cached_mapping,
                num_aiv,
                allocation_stream_id,
            )

        if handle is None:
            handle = PermuteHandle(
                expert_offsets,
                actual_expert_counts,
                recv_to_expanded_idx,
                aligned_counts,
                int(x_tensor.size(0)),
                sum(aligned_counts),
                int(recv_topk_idx.size(1)),
                expert_alignment,
            )
        _record_recv_outputs_on_current_stream(
            expanded_x,
            expanded_x_scales,
            expanded_topk_weights,
            handle.expert_offsets,
            handle.actual_expert_counts,
            handle.recv_to_expanded_idx,
        )
        event = self._finish_comm_event(
            async_finish,
            (
                expanded_x,
                expanded_x_scales,
                expanded_topk_weights,
                handle.expert_offsets,
                handle.actual_expert_counts,
                handle.recv_to_expanded_idx,
            ),
        )
        return (
            _pack_x_and_scales(
                expanded_x,
                expanded_x_scales,
                x_scales is not None,
            ),
            expanded_topk_weights,
            handle,
            event,
        )

    def unpermute(
        self,
        x: Any,
        handle: PermuteHandle,
        topk_weights: Optional[Any] = None,
        expanded_values: Optional[Any] = None,
        config: Optional[Config] = None,
        previous_event: Optional[EventOverlap] = None,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> Tuple[Any, Optional[Any], EventOverlap]:
        """Unpermute rows using all device AIVs unless config explicitly selects cores.

        One unweighted contributor is copied bit-for-bit, including signed zero
        and NaN payloads. Multiple contributors retain ordered FP32 reduction.
        """

        self._ensure_alive()
        _validate_operation_flags(async_finish, allocate_on_comm_stream)
        allocation_stream_id = _get_allocation_stream_id(allocate_on_comm_stream)
        _validate_previous_event(previous_event)
        if not isinstance(handle, PermuteHandle):
            raise TypeError("handle must be an PermuteHandle")
        if int(x.size(0)) != handle.num_expanded_tokens:
            raise ValueError("unpermute x must match the handle num_expanded_tokens")
        num_aiv = 0 if config is None else _config_to_native_args(config)[0]
        with _use_comm_stream_after_dependency(self._communication_stream, previous_event, allocation_stream_id):
            aggregated_x, aggregated_values = self._native.unpermute(
                x,
                topk_weights,
                expanded_values,
                handle.recv_to_expanded_idx,
                num_aiv,
                allocation_stream_id,
            )
        _record_recv_outputs_on_current_stream(aggregated_x, aggregated_values)
        event = self._finish_comm_event(
            async_finish,
            (
                aggregated_x,
                aggregated_values,
                handle.expert_offsets,
                handle.actual_expert_counts,
                handle.recv_to_expanded_idx,
            ),
        )
        return aggregated_x, aggregated_values, event

    @staticmethod
    def capture() -> EventOverlap:
        """Record an event on the current NPU stream."""

        return EventOverlap(EventHandle())

    @staticmethod
    def _is_blackwell() -> bool:
        """Compatibility helper for integrations that probe the GPU architecture."""

        return _is_blackwell()

    @staticmethod
    def _unpack_bias(bias: Union[Any, Tuple[Any, Any], None]) -> Tuple[Optional[Any], Optional[Any]]:
        if bias is None:
            return None, None
        if isinstance(bias, tuple):
            if len(bias) > 2:
                raise ValueError("bias tuple must have at most two tensors")
            return bias[0] if len(bias) >= 1 else None, bias[1] if len(bias) == 2 else None
        return bias, None

    @staticmethod
    def get_dispatch_config(num_ranks: int) -> Config:
        _validate_config_world_size(num_ranks)
        return Config(Buffer.num_sms)

    @staticmethod
    def get_combine_config(num_ranks: int) -> Config:
        _validate_config_world_size(num_ranks)
        return Config(Buffer.num_sms)

    def _validate_slot(self, slot: Slot) -> None:
        self._ensure_alive()
        if not isinstance(slot, Slot):
            raise TypeError("slot must be a Slot")
        if slot is not self._slot or slot.owner is not self:
            raise ValueError("Slot belongs to a different Buffer")

    def _ensure_alive(self, *, allow_aborted: bool = False) -> None:
        if self._destroyed:
            raise RuntimeError("Buffer has been destroyed")
        if self._failed_event_tensors is not None:
            raise RuntimeError("Buffer has a failed completion event; call destroy() before replacing it")
        if not allow_aborted and getattr(self, "_host_wait_aborted", False):
            raise NotifyWaitAborted("Notify wait was aborted; reinitialize the Buffer before reuse")

    def __del__(self) -> None:
        try:
            if getattr(self, "_destroyed", True):
                return
            slot = getattr(self, "_slot", None)
            native = getattr(self, "_native", None)
            failed_tensors = getattr(self, "_failed_event_tensors", None)
            if failed_tensors is not None and native is not None:
                # Event failure cannot prove that submitted device work has
                # stopped. Never fall through to unsynchronized native cleanup.
                orphaned = globals().get("_ORPHANED_NATIVE_RESOURCES")
                if orphaned is not None:
                    orphaned.append((native, self._communication_stream, failed_tensors))
                warnings.warn(
                    "Buffer was finalized after a completion event failure; "
                    "resources will be retained until process teardown",
                    ResourceWarning,
                    stacklevel=2,
                )
                return
            if slot is not None and native is not None and slot.state is not SlotState.FREE:
                # There is no safe collective cleanup when ranks reach Python
                # finalization independently. Keep in-flight resources alive
                # until process teardown instead of invalidating device work.
                orphaned = globals().get("_ORPHANED_NATIVE_RESOURCES")
                if orphaned is not None:
                    orphaned.append((native, slot))
                warnings.warn(
                    "Buffer was finalized with an active Slot; native resources "
                    "will be retained until process teardown",
                    ResourceWarning,
                    stacklevel=2,
                )
                return
            self._detach_trace()
        except Exception:
            # Python may already be partially finalized.
            pass


def _split_x_and_scales(x: Union[Any, Tuple[Any, Any]]) -> Tuple[Any, Optional[Any]]:
    if isinstance(x, tuple):
        if len(x) != 2:
            raise ValueError("FP8 dispatch input tuple must contain (x, x_scales)")
        return x[0], x[1]
    return x, None


def _pack_x_and_scales(x: Any, x_scales: Optional[Any], return_tuple: bool) -> Union[Any, Tuple[Any, Any]]:
    if return_tuple:
        return x, x_scales
    return x


def _dispatch_route_tensors(layout, plan, combine_plan=None):
    # record_stream tracks storage, including views with different offsets.
    # Collapse UDMA prefixes, send head and plans only when they share storage.
    # Older native builds, MTE and rebuilt plans keep separate registrations.
    if hasattr(plan, "untyped_storage"):
        storage = plan.untyped_storage()
        if (
            layout[0].untyped_storage() is storage
            and layout[1].untyped_storage() is storage
            and layout[2].untyped_storage() is storage
            and layout[5].untyped_storage() is storage
        ):
            if combine_plan is None or combine_plan.untyped_storage() is storage:
                return layout[0], layout[3], layout[4]
            return layout[0], layout[3], layout[4], combine_plan
    return (*layout, plan, combine_plan)


def _record_recv_outputs_on_current_stream(*tensors: Any, streams: Optional[dict] = None) -> None:
    # Register owned outputs and handles on the caller stream regardless of which stream allocated them.
    import torch

    # Share only within one caller-stream scope, never across API calls or a
    # stream-context change. Keep every registration, including repeated tensors.
    if streams is None:
        streams = {}
    for tensor in tensors:
        if tensor is None:
            continue
        device = tensor.device
        if device.type == "npu":
            if device not in streams:
                streams[device] = torch.npu.current_stream(device)
            tensor.record_stream(streams[device])


def _validate_operation_flags(async_finish: bool, allocate_on_comm_stream: bool) -> None:
    if not isinstance(async_finish, bool):
        raise TypeError("async_finish must be a bool")
    if not isinstance(allocate_on_comm_stream, bool):
        raise TypeError("allocate_on_comm_stream must be a bool")


def _is_capturing() -> bool:
    import torch

    query = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    return bool(query()) if query is not None else False


def _validate_previous_event(previous_event: Any) -> None:
    if previous_event is not None and not hasattr(previous_event, "event"):
        raise TypeError("previous_event must expose an event attribute or be None")


def _get_allocation_stream_id(allocate_on_comm_stream: bool) -> Optional[int]:
    if allocate_on_comm_stream:
        return None
    import torch

    if not hasattr(torch, "npu") or not hasattr(torch.npu, "current_stream"):
        return None  # CPU-only API mocks.
    return torch.npu.current_stream().stream_id


@contextmanager
def _use_comm_stream(stream: Any):
    import torch

    if not hasattr(torch, "npu") or not hasattr(torch.npu, "stream"):
        yield
        return
    # Never catch exceptions thrown by the operation inside this context.
    with torch.npu.stream(stream):
        yield


@contextmanager
def _use_comm_stream_after_dependency(stream: Any, previous_event: Any, allocation_stream_id: Optional[int]):
    dependency_event = getattr(previous_event, "event", None)
    allocation_ready = None
    if dependency_event is None:
        # Record before switching streams so the communication stream waits
        # for all compute work submitted before this operation.
        dependency_event = _try_record_event(None)
    elif allocation_stream_id is not None and allocation_stream_id != stream.stream_id:
        # The explicit input event may precede the last use of a block reused
        # by empty() on the caller stream. record_stream protects later reuse
        # only. Order the first communication write after that previous use.
        allocation_ready = _try_record_event(None)

    with _use_comm_stream(stream):
        dependency_event.current_stream_wait()
        if allocation_ready is not None:
            allocation_ready.current_stream_wait()
        yield


def _try_record_event(stream: Any) -> EventHandle:
    # A missing/broken event API must not turn required stream dependencies
    # into successful no-ops. CPU tests provide an explicit event mock.
    return EventHandle(stream)


def _compact_extra_tensors(values: Tuple[Any, ...]) -> Tuple[Any, ...]:
    tensors = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, (tuple, list)):
            tensors.extend(item for item in value if item is not None)
        else:
            tensors.append(value)
    return tuple(tensors)


def _config_to_native_args(config: Any) -> Tuple[int, int, int]:
    num_aiv = getattr(config, "num_aiv", getattr(config, "num_sms", None))
    nvl_send = getattr(config, "num_max_nvl_chunked_send_tokens", None)
    nvl_recv = getattr(config, "num_max_nvl_chunked_recv_tokens", None)
    values = {
        "num_aiv": num_aiv,
        "num_max_nvl_chunked_send_tokens": nvl_send,
        "num_max_nvl_chunked_recv_tokens": nvl_recv,
    }
    for name, value in values.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"config.{name} must be an integer")
    return int(num_aiv), int(nvl_send), int(nvl_recv)


def _validate_permute_counts(counts: List[int], expert_alignment: int) -> List[int]:
    if not isinstance(expert_alignment, int) or isinstance(expert_alignment, bool):
        raise TypeError("expert_alignment must be an integer")
    if expert_alignment <= 0:
        raise ValueError("expert_alignment must be positive")
    if not isinstance(counts, (list, tuple)) or not counts:
        raise TypeError("num_tokens_per_expert must be a non-empty list")
    result = []
    for count in counts:
        if not isinstance(count, int) or isinstance(count, bool):
            raise TypeError("expert token counts must be integers")
        if count < 0:
            raise ValueError("expert token counts must be nonnegative")
        if count % expert_alignment:
            raise ValueError("expert token counts must be aligned to expert_alignment")
        result.append(count)
    return result


def _unpack_v1_handle(handle: Tuple[Any, ...]) -> Tuple[Any, Any, Any, Any, Any, Any]:
    if not isinstance(handle, (tuple, list)) or len(handle) != 6:
        raise TypeError("handle must be the 6-item tuple returned by dispatch")
    return tuple(handle)  # type: ignore[return-value]


def _validate_constructor(
    rank: int,
    num_ranks: int,
    num_nvl_bytes: int,
    num_rdma_bytes: int,
    low_latency_mode: bool,
    num_qps_per_rank: int,
    allow_nvlink_for_low_latency_mode: bool,
    allow_mnnvl: bool,
    explicitly_destroy: bool,
    enable_shrink: bool,
    use_1g_huge_pages: bool,
) -> None:
    integer_values = {
        "rank": rank,
        "num_ranks": num_ranks,
        "num_nvl_bytes": num_nvl_bytes,
        "num_rdma_bytes": num_rdma_bytes,
        "num_qps_per_rank": num_qps_per_rank,
    }
    for name, value in integer_values.items():
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
    if num_ranks < 2 or num_ranks > _MAX_SHMEM_INTRANODE_RANKS or rank < 0 or rank >= num_ranks:
        raise ValueError(f"Buffer requires 0 <= rank < num_ranks and 2 <= num_ranks <= {_MAX_SHMEM_INTRANODE_RANKS}")
    if num_nvl_bytes < 0:
        raise ValueError("num_nvl_bytes must be greater than or equal to zero")
    if num_rdma_bytes < 0:
        raise ValueError("num_rdma_bytes must be greater than or equal to zero")
    if num_qps_per_rank <= 0:
        raise ValueError("num_qps_per_rank must be greater than zero")
    bool_values = {
        "low_latency_mode": low_latency_mode,
        "allow_nvlink_for_low_latency_mode": allow_nvlink_for_low_latency_mode,
        "allow_mnnvl": allow_mnnvl,
        "explicitly_destroy": explicitly_destroy,
        "enable_shrink": enable_shrink,
        "use_1g_huge_pages": use_1g_huge_pages,
    }
    for name, value in bool_values.items():
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a bool")


def _normalize_transport(transport: str) -> str:
    if not isinstance(transport, str):
        raise TypeError("transport must be a string")
    normalized = transport.lower()
    if normalized not in _SUPPORTED_TRANSPORTS:
        supported = ", ".join(sorted(_SUPPORTED_TRANSPORTS))
        raise ValueError(f"unsupported transport {transport!r}; expected one of: {supported}")
    return normalized


def _bootstrap_all_gather(group: Any, comm: Any, size: int, value: Any) -> list:
    if comm is not None:
        return comm.allgather(value)
    import torch.distributed as dist

    values = [None] * size
    dist.all_gather_object(values, value, group=group)
    return values


def _validate_udma_peer_order(
    transport,
    schedule,
    size,
    dispatch_order,
    combine_order,
    ranks_per_group,
    peers_per_group_per_worker=None,
    workers_per_peer=1,
    qps_per_worker=1,
):
    """Validate immutable EP-local topology and return native enum values."""
    orders = ("rank",)
    if dispatch_order not in orders or combine_order not in orders:
        raise ValueError("only rank peer order is supported")
    if ranks_per_group is not None:
        if isinstance(ranks_per_group, bool) or not isinstance(ranks_per_group, int):
            raise TypeError("udma_ranks_per_group must be an integer or None")
        if ranks_per_group <= 0 or ranks_per_group > size or size % ranks_per_group:
            raise ValueError("udma_ranks_per_group must be a positive divisor of the EP group size")
    if ranks_per_group is not None and (transport != "udma" or schedule != "peer"):
        raise ValueError("UDMA peer order/group size requires transport='udma' and udma_schedule='peer'")
    if isinstance(workers_per_peer, bool) or not isinstance(workers_per_peer, int) or workers_per_peer not in (1, 2):
        raise ValueError("udma_workers_per_peer must be 1 or 2")
    if isinstance(qps_per_worker, bool) or not isinstance(qps_per_worker, int) or qps_per_worker not in (1, 2):
        raise ValueError("udma_qps_per_worker must be 1 or 2")
    if qps_per_worker != 1 and (workers_per_peer != 1 or transport != "udma" or schedule != "peer"):
        raise ValueError("two QPs per worker require UDMA peer schedule and workers_per_peer=1")
    qp_lanes = workers_per_peer * qps_per_worker
    if workers_per_peer != 1 and (transport != "udma" or schedule != "peer"):
        raise ValueError("multiple workers per peer require transport='udma' and udma_schedule='peer'")
    if ((size - 1 + 31) // 32) * qp_lanes > 32:
        raise ValueError("no peer configuration fits the 32 sending QP limit")
    result = (0, 0, ranks_per_group or 0)
    if peers_per_group_per_worker is not None:
        raise ValueError("udma_peers_per_group_per_worker is no longer supported")
    if qps_per_worker != 1:
        return result + (0, workers_per_peer, qps_per_worker)
    return result + ((0, workers_per_peer) if workers_per_peer != 1 else ())


def _validate_shmem_init_timeout(seconds: int) -> None:
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise TypeError("shmem_init_timeout_secs must be an integer")
    # SHMEM bootstrap converts seconds to uint32 milliseconds.
    if not 1 <= seconds <= 4294967:
        raise ValueError("shmem_init_timeout_secs must be in [1, 4294967] seconds")


def _prepare_shmem_bootstrap(
    group,
    comm,
    rank,
    size,
    num_bytes,
    transport,
    use_1g_huge_pages,
    ip_port,
    num_max_tokens_per_rank=None,
    udma_schedule="peer",
    udma_peer_options=(0, 0, 0),
    udma_auto_options=None,
    combine_notify=False,
    fused_layout_notify=False,
    shmem_init_timeout_secs=600,
    trace_enabled=False,
):
    native = load_native_module()
    options = (
        trace_enabled,
        num_bytes,
        transport,
        use_1g_huge_pages,
        ip_port,
        os.environ.get("SHMEM_UID_SESSION_ID") if ip_port is None else None,
        num_max_tokens_per_rank,
        udma_schedule,
        udma_peer_options,
        combine_notify,
        fused_layout_notify,
        shmem_init_timeout_secs,
    )
    if udma_auto_options is not None:
        options += (udma_auto_options,)
    # This key is compared only within this process. Buffer retains group, so
    # its identity cannot be recycled while the associated runtime is alive.
    key = repr((id(group) if comm is None else id(comm), transport, udma_schedule, udma_peer_options))
    state, uid = native.get_shmem_bootstrap(key)
    peers = _bootstrap_all_gather(group, comm, size, (options, state, uid))
    if any(peer[0][0] != trace_enabled for peer in peers):
        raise ValueError(
            "all EP ranks must agree on trace enablement (DEEPEP_TRACE_RECORDER_ENABLE and DEEPEP_TRACE_DIR)"
        )
    if any(peer[0] != options for peer in peers):
        raise ValueError("all EP ranks must use the same workspace/transport/huge-page/bootstrap options")
    if any(peer[1] < 0 for peer in peers):
        raise RuntimeError("CANN SHMEM already has an active Buffer for a different group or configuration")
    if any(peer[1] != state or peer[2] != uid for peer in peers):
        raise RuntimeError("EP ranks disagree on the next Buffer instance ID")
    if ip_port is not None:
        return [], key

    # Only EP rank 0 reserves an endpoint. Other ranks receive its opaque UID,
    # never create their own endpoint or interpret a peer's socket descriptor.
    result = None
    if rank == 0:
        try:
            result = (native.get_shmem_unique_id(), None)
        except Exception as exc:
            result = (None, str(exc))
    result = _bootstrap_all_gather(group, comm, size, result)[0]
    if result[1] is not None:
        raise RuntimeError(f"EP rank 0 failed to create a SHMEM unique ID: {result[1]}")
    return result[0], key


def _resolve_workspace_bytes(num_nvl_bytes: int, num_bytes: Optional[int]) -> Tuple[int, int]:
    if not isinstance(num_nvl_bytes, int) or isinstance(num_nvl_bytes, bool):
        raise TypeError("num_nvl_bytes must be an integer")
    if num_nvl_bytes < 0:
        raise ValueError("num_nvl_bytes must be greater than or equal to zero")
    if num_bytes is not None:
        if not isinstance(num_bytes, int) or isinstance(num_bytes, bool):
            raise TypeError("num_bytes must be an integer")
        if num_bytes < 0:
            raise ValueError("num_bytes must be greater than or equal to zero")
        if num_nvl_bytes not in (0, num_bytes):
            raise ValueError("num_bytes and num_nvl_bytes specify different workspace sizes")
        return num_bytes, num_bytes
    return num_nvl_bytes, num_nvl_bytes


def _resolve_group_or_comm(group: Any, comm: Optional[Any]) -> Tuple[int, int, Any]:
    """Resolve rank information from a DeepEP-style process group or MPI comm."""

    if group is None and comm is None:
        raise ValueError("Either 'group' or 'comm' must be provided.")
    if group is not None and comm is not None:
        raise ValueError("Only one of 'group' or 'comm' should be provided.")
    if comm is not None:
        rank_method = getattr(comm, "Get_rank", None)
        size_method = getattr(comm, "Get_size", None)
        if callable(rank_method) and callable(size_method):
            return int(rank_method()), int(size_method()), comm
        raise TypeError("comm must provide Get_rank()/Get_size()")

    rank_method = getattr(group, "rank", None)
    size_method = getattr(group, "size", None)
    if callable(rank_method) and callable(size_method):
        return int(rank_method()), int(size_method()), group

    try:
        import torch.distributed as dist
    except ImportError as exc:
        raise TypeError("group does not provide rank()/size()") from exc
    try:
        return int(dist.get_rank(group)), int(dist.get_world_size(group)), group
    except (RuntimeError, TypeError, ValueError) as exc:
        raise TypeError("group must be a valid torch.distributed process group") from exc


def get_global_comm_stream() -> Any:
    """Return the process/device communication stream shared by V1 and V2.

    Keep it alive independently of any Buffer. Callers must submit collective
    operations in the same order on all ranks; sharing a stream does not order
    independent Host threads across ranks.
    """

    try:
        import torch_npu  # noqa: F401
        import torch
    except ImportError as exc:
        raise ImportError("torch_npu must be installed before creating a Buffer communication stream") from exc
    device = int(torch.npu.current_device())
    key = (os.getpid(), device)
    with _COMMUNICATION_STREAM_LOCK:
        stream = _COMMUNICATION_STREAMS.get(key)
        if stream is None:
            stream = torch.npu.Stream(device=device)
            _COMMUNICATION_STREAMS[key] = stream
        return stream


def _validate_config_world_size(num_ranks: int) -> None:
    if not isinstance(num_ranks, int) or isinstance(num_ranks, bool):
        raise TypeError("num_ranks must be an integer")
    if num_ranks < 2 or num_ranks > _MAX_SHMEM_INTRANODE_RANKS:
        raise ValueError(f"num_ranks must be between 2 and {_MAX_SHMEM_INTRANODE_RANKS}")
