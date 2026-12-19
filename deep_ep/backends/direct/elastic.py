"""DeepEP V2 elastic intranode API for Ascend NPUs."""

from __future__ import annotations

import math
import os
from contextlib import contextmanager, nullcontext
from functools import cached_property
from typing import Any, List, Optional, Tuple, Union

from deep_ep.errors import NotifyWaitAborted
from deep_ep.utils.api_statistics import initialize_api_statistics, record_native

from ._native import get_native_class, load_native_module
from ._lifecycle import BufferLifecycle, exclusive, raise_if_notify_aborted, remember_init
from .buffer import (
    _BOOTSTRAP_LOCK,
    _bootstrap_all_gather,
    _cached_metadata_args,
    _compact_extra_tensors,
    get_global_comm_stream,
    _get_allocation_stream_id,
    _normalize_transport,
    _prepare_shmem_bootstrap,
    _record_recv_outputs_on_current_stream,
    _resolve_group_or_comm,
    _route_version,
    _try_record_event,
    _use_comm_stream,
    _validate_udma_peer_order,
    _validate_shmem_init_timeout,
)
from .config import Config, _direct_buffer_size_hint, _MAX_NUM_AIV, _resolve_dispatch_channels, _validate_num_sms
from .dtypes import topk_idx_t
from .event import EventHandle, EventOverlap
from .udma_policy import resolve_udma_policy


_ELASTIC_BUFFER_ALIGNMENT = 2 * 1024 * 1024
_DEFAULT_HCCS_GBS = 200.0
_BF16_BYTES = 2
_INT64_MAX = (1 << 63) - 1
_MAX_SHMEM_INTRANODE_RANKS = 1024
_MAX_TOPK = 128


def _v2_size_hint(
    num_ranks: int,
    capacity: int,
    hidden: int,
    topk: int,
    fp8: bool,
    transport: Optional[str],
    schedule: str,
    *,
    reserve_cached_pack: bool = True,
) -> int:
    """Use the same schedule and route bound for allocation and both Dispatch checks."""
    return _direct_buffer_size_hint(
        num_ranks,
        capacity,
        hidden * (1 if fp8 else _BF16_BYTES),
        hidden * _BF16_BYTES,
        topk,
        reserve_scales=fp8,
        transport=transport,
        reserve_cached_pack=reserve_cached_pack,
        schedule=schedule,
    )


class EPHandle:
    """Routing metadata returned by DeepEP-compatible dispatch APIs."""

    def __init__(
        self,
        do_expand: bool,
        num_experts: int,
        expert_alignment: int,
        num_max_tokens_per_rank: int,
        num_sms: int,
        topk_idx: Any,
        num_recv_tokens: int,
        num_expanded_tokens: int,
        num_recv_tokens_per_expert_list: List[int],
        psum_num_recv_tokens_per_scaleup_rank: Any,
        psum_num_recv_tokens_per_expert: Any,
        num_unaligned_recv_tokens_per_expert: Any,
        recv_src_metadata: Any,
        dst_buffer_slot_idx: Any,
        token_metadata_at_forward: Optional[Any],
        channel_linked_list: Optional[Any],
    ) -> None:
        if topk_idx is None:
            raise ValueError("topk_idx must not be None")
        self.do_expand = do_expand
        self.num_experts = num_experts
        self.expert_alignment = expert_alignment
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_sms = num_sms
        self.num_channels = num_sms  # Fresh dispatch records its logical routing layout.
        self.topk_idx = topk_idx
        self.num_recv_tokens = num_recv_tokens
        self.num_expanded_tokens = num_expanded_tokens
        self.num_recv_tokens_per_expert_list = num_recv_tokens_per_expert_list
        self.psum_num_recv_tokens_per_scaleup_rank = psum_num_recv_tokens_per_scaleup_rank
        self.psum_num_recv_tokens_per_expert = psum_num_recv_tokens_per_expert
        self.num_unaligned_recv_tokens_per_expert = num_unaligned_recv_tokens_per_expert
        # Explicit construction may already supply these compatibility tensors.
        if recv_src_metadata is not None:
            self.recv_src_metadata = recv_src_metadata
        if dst_buffer_slot_idx is not None:
            self.dst_buffer_slot_idx = dst_buffer_slot_idx
        self.token_metadata_at_forward = token_metadata_at_forward
        self.channel_linked_list = channel_linked_list

        # Kept for source compatibility. The current Ascend path does not
        # install DeepEP's optional deterministic-sort hook.
        self.cached_recv_src_metadata_before_sort = None
        self._kind = "elastic"
        self._buffer_token: Optional[object] = None

    @cached_property
    def recv_src_metadata(self):
        """Materialize the public [global token, master, K expanded rows] on demand."""
        if self._buffer_token is None:
            return None
        import torch

        prefix = self.psum_num_recv_tokens_per_scaleup_rank
        source = self._dispatch_layout[3]
        if self.do_expand:
            routes = self._permute_layout[2]
        else:
            routes = self._recv_topk_idx
            if self._recv_topk_version != _route_version(routes):
                raise ValueError("read recv_src_metadata before modifying recv_topk_idx")
        _record_recv_outputs_on_current_stream(prefix, source, routes)
        rows, k = self.num_recv_tokens, self.topk_idx.size(1)
        metadata = source.new_full((rows, k + 2), -1)
        if not rows:
            return metadata
        row = torch.arange(rows, dtype=torch.int32, device=source.device)
        # The inclusive rank boundaries may repeat for empty source ranks.
        rank = torch.searchsorted(prefix, row, right=True, out_int32=True)
        valid = rank < prefix.numel()
        metadata[:, 0] = torch.where(valid, rank * self.num_max_tokens_per_rank + source, -1)
        hits = (routes >= 0).int()
        # Include a sentinel for an empty row, also for fixed-capacity tails.
        first = torch.cat((hits, hits.new_ones((rows, 1))), dim=1).argmax(dim=1).int()
        metadata[:, 1] = torch.where(valid, rank * k + first, -1)
        if self.do_expand:
            metadata[:, 2:] = routes
        return metadata

    @cached_property
    def dst_buffer_slot_idx(self):
        """Reconstruct only the first top-k slot for each distinct destination."""
        if self._buffer_token is None:
            return None
        import torch

        topk = self.topk_idx
        _, ends, _, _, _, head = self._dispatch_layout
        _record_recv_outputs_on_current_stream(topk, ends, head)
        tokens, k = topk.shape
        if not tokens:
            return head.new_empty((tokens, k))
        world, channels = ends.shape
        width = (tokens + channels - 1) // channels
        channel = torch.arange(tokens, device=topk.device)[:, None] // width
        peers = torch.where(topk >= 0, topk.long() // (self.num_experts // world), -1)
        keep = (peers >= 0) & (peers < world)
        for j in range(1, k):
            keep[:, j] &= (peers[:, :j] != peers[:, j : j + 1]).all(dim=1)
        peers = peers.clamp(0, world - 1)
        ordinal = head.gather(1, peers)
        prev = ends[peers, (channel - 1).clamp_min(0)]
        base = self._buffer_owner.rank * self.num_max_tokens_per_rank
        return torch.where(keep, base + ordinal + torch.where(channel > 0, prev, 0), -1)

    @property
    def num_compute_units(self):
        """Platform-neutral alias for the retained public AIV-count field."""
        return self.num_sms


class ElasticBuffer(BufferLifecycle):
    """DeepEP V2 intranode buffer with an API independent from V1 ``Buffer``.

    Fresh dispatch defaults to 32 communication AIVs; UDMA peer notify
    independently defaults to 32 AIVs/channels. Cached dispatch and combine
    inherit EPHandle communication cores. UDMA tunes peer/rank scheduling.

    Dispatch and combine share the direct communication backend. V2 keeps EPHandle,
    optional expert expansion and independently allocated GM outputs. UDMA
    uses the same shared-Jetty scheduler as V1; MTE retains its own transport.
    ``use_1g_huge_pages`` optionally backs the symmetric workspace with 1 GiB
    HBM pages through CANN SHMEM's user-buffer initialization path.
    """

    @property
    def shmem_init_timeout_secs(self) -> int:
        """SHMEM initialization and bootstrap timeout in seconds (read-only)."""
        return self._shmem_init_timeout_secs

    @property
    def combine_notify(self) -> bool:
        """Whether this Buffer requests a separate combine rendezvous (read-only)."""
        return self._combine_notify

    @property
    def fused_layout_notify(self) -> bool:
        """Whether fresh UDMA dispatch fuses layout into notify (read-only)."""
        return self._fused_layout_notify

    @remember_init
    def __init__(
        self,
        group: Any,
        num_bytes: Optional[int] = None,
        num_cpu_bytes: int = 0,
        num_max_tokens_per_rank: int = 0,
        hidden: int = 0,
        num_topk: int = 0,
        use_fp8_dispatch: bool = False,
        deterministic: bool = False,
        allow_hybrid_mode: bool = True,
        allow_multiple_reduction: bool = True,
        prefer_overlap_with_compute: bool = True,
        sl_idx: int = 3,
        num_allocated_qps: int = 0,
        num_cpu_timeout_secs: int = 300,
        num_gpu_timeout_secs: int = 100,
        explicitly_destroy: bool = False,
        use_1g_huge_pages: bool = False,
        *,
        shmem_ip_port: Optional[str] = None,
        transport: Optional[str] = None,
        udma_schedule: Optional[str] = None,
        udma_dispatch_peer_order: Optional[str] = None,
        udma_combine_peer_order: Optional[str] = None,
        udma_ranks_per_group: Optional[int] = None,
        udma_peers_per_group_per_worker: Optional[int] = None,
        udma_workers_per_peer: Optional[int] = None,
        udma_qps_per_worker: Optional[int] = None,
        udma_peers_per_worker: Optional[int] = None,
        udma_wqes_per_visit: Optional[int] = None,
        udma_auto_policy: bool = True,
        shmem_init_timeout_secs: int = 600,
        combine_notify: bool = False,
        fused_layout_notify: bool = False,
    ) -> None:
        _validate_shmem_init_timeout(shmem_init_timeout_secs)
        self._shmem_init_timeout_secs = shmem_init_timeout_secs
        if type(combine_notify) is not bool:
            raise TypeError("combine_notify must be a bool")
        self._combine_notify = combine_notify
        if type(fused_layout_notify) is not bool:
            raise TypeError("fused_layout_notify must be a bool")
        self._fused_layout_notify = fused_layout_notify
        rank, num_ranks, resolved_group = _resolve_group_or_comm(group, None)
        transport = _normalize_transport(transport or os.environ.get("ASCEND_DEEPEP_TRANSPORT", "auto"))
        self._udma_auto_policy = resolve_udma_policy(
            udma_auto_policy,
            num_ranks,
            transport,
            udma_schedule,
            udma_dispatch_peer_order,
            udma_combine_peer_order,
            udma_ranks_per_group,
            udma_peers_per_group_per_worker,
            udma_workers_per_peer,
            udma_qps_per_worker,
            udma_peers_per_worker,
            udma_wqes_per_visit,
            rank=rank,
        )
        if self._udma_auto_policy is not None:
            udma_schedule = "peer"
            udma_dispatch_peer_order = udma_combine_peer_order = "rank"
            udma_ranks_per_group = self._udma_auto_policy.ranks_per_group
            udma_peers_per_group_per_worker = None
            policy = self._udma_auto_policy
            udma_workers_per_peer, udma_qps_per_worker = policy.workers_per_peer, policy.qps_per_worker
            udma_peers_per_worker, udma_wqes_per_visit = policy.peers_per_worker, policy.wqes_per_visit
        else:
            udma_workers_per_peer = 1 if udma_workers_per_peer is None else udma_workers_per_peer
            udma_qps_per_worker = 1 if udma_qps_per_worker is None else udma_qps_per_worker
            udma_peers_per_worker = 4 if udma_peers_per_worker is None else udma_peers_per_worker
            udma_wqes_per_visit = 8 if udma_wqes_per_visit is None else udma_wqes_per_visit
        udma_schedule = "peer" if udma_schedule is None else udma_schedule
        udma_dispatch_peer_order = "rank" if udma_dispatch_peer_order is None else udma_dispatch_peer_order
        udma_combine_peer_order = "rank" if udma_combine_peer_order is None else udma_combine_peer_order
        if fused_layout_notify and transport != "udma":
            raise ValueError("fused_layout_notify requires UDMA transport")
        if udma_schedule not in ("peer", "token"):
            raise ValueError("udma_schedule must be 'peer' or 'token'")
        if udma_schedule == "token" and transport != "udma":
            raise ValueError("udma_schedule='token' requires transport='udma'")
        self._udma_config = Config(
            udma_peers_per_worker=udma_peers_per_worker,
            udma_wqes_per_visit=udma_wqes_per_visit,
        )
        self._udma_schedule = udma_schedule
        peer_options = _validate_udma_peer_order(
            transport,
            udma_schedule,
            num_ranks,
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
        _validate_elastic_constructor(
            rank=rank,
            num_ranks=num_ranks,
            num_bytes=num_bytes,
            num_cpu_bytes=num_cpu_bytes,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            hidden=hidden,
            num_topk=num_topk,
            use_fp8_dispatch=use_fp8_dispatch,
            deterministic=deterministic,
            allow_hybrid_mode=allow_hybrid_mode,
            allow_multiple_reduction=allow_multiple_reduction,
            prefer_overlap_with_compute=prefer_overlap_with_compute,
            sl_idx=sl_idx,
            num_allocated_qps=num_allocated_qps,
            num_cpu_timeout_secs=num_cpu_timeout_secs,
            num_gpu_timeout_secs=num_gpu_timeout_secs,
            explicitly_destroy=explicitly_destroy,
            use_1g_huge_pages=use_1g_huge_pages,
        )
        if shmem_ip_port is not None and (not isinstance(shmem_ip_port, str) or not shmem_ip_port):
            raise ValueError("shmem_ip_port must be a non-empty string when specified")
        if num_bytes is None:
            if num_max_tokens_per_rank <= 0 or hidden <= 0:
                raise ValueError("num_max_tokens_per_rank and hidden must be positive when num_bytes is not provided")
            num_bytes = _v2_size_hint(
                num_ranks, num_max_tokens_per_rank, hidden, num_topk, use_fp8_dispatch, transport, udma_schedule
            )

        # SHMEM capacity and routing capacity are symmetric properties. Check
        # them before constructing the native SHMEM runtime so mismatches fail
        # collectively instead of hanging during initialization.
        _validate_group_consensus(
            resolved_group,
            "num_max_tokens_per_rank",
            num_max_tokens_per_rank,
        )
        _validate_group_consensus(resolved_group, "num_bytes", num_bytes)
        _validate_group_consensus(resolved_group, "use_1g_huge_pages", use_1g_huge_pages)

        self.group = resolved_group
        self.rank_idx = rank
        self.rank = rank
        self.num_ranks = num_ranks
        self.group_size = num_ranks
        self.num_scaleout_ranks = 1
        self.num_scaleup_ranks = num_ranks
        self.scaleout_rank_idx = 0
        self.scaleup_rank_idx = rank
        self.num_rdma_ranks = 1
        self.num_nvlink_ranks = num_ranks
        self.num_bytes = num_bytes
        self.num_cpu_bytes = num_cpu_bytes
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.hidden = hidden
        self.num_topk = num_topk
        self.use_fp8_dispatch = use_fp8_dispatch
        # Keep DeepEP's public configuration value for API compatibility. The
        # current Ascend kernel path does not branch on this option.
        self.deterministic = deterministic
        self.allow_hybrid_mode = allow_hybrid_mode
        self.allow_multiple_reduction = allow_multiple_reduction
        self.prefer_overlap_with_compute = prefer_overlap_with_compute
        self.sl_idx = sl_idx
        self.num_allocated_qps = num_allocated_qps
        self.num_cpu_timeout_secs = num_cpu_timeout_secs
        self.num_gpu_timeout_secs = num_gpu_timeout_secs
        self.explicitly_destroy = explicitly_destroy
        self.use_1g_huge_pages = use_1g_huge_pages
        self._destroyed = False
        self._handle_token = object()
        self._kernel_trace = None
        self._trace_session = None

        self.transport = transport
        # Retained only to reject obsolete private overlap experiments: expanded
        # combine now always consumes a fully materialized unpermute tensor.
        self._use_early_single_source_combine = False
        self._unpermute_pipeline_chunk_tokens = 0
        _validate_group_consensus(resolved_group, "udma_peers_per_worker", udma_peers_per_worker)
        _validate_group_consensus(resolved_group, "udma_wqes_per_visit", udma_wqes_per_visit)
        from ...utils.kernel_trace import _recorder_enabled, attach_trace_session

        trace_enabled = transport == "udma" and _recorder_enabled()
        native_type = get_native_class("BufferRuntime")
        with _BOOTSTRAP_LOCK:
            unique_id, bootstrap_key = _prepare_shmem_bootstrap(
                resolved_group,
                None,
                rank,
                num_ranks,
                num_bytes,
                transport,
                use_1g_huge_pages,
                shmem_ip_port,
                num_max_tokens_per_rank or None,
                udma_schedule,
                peer_options,
                combine_notify=combine_notify,
                shmem_init_timeout_secs=shmem_init_timeout_secs,
                fused_layout_notify=fused_layout_notify,
                trace_enabled=trace_enabled,
                **(
                    {"udma_auto_options": self._udma_auto_policy.signature()}
                    if self._udma_auto_policy is not None
                    else {}
                ),
            )
            self._native = native_type(
                rank,
                num_ranks,
                num_bytes,
                transport,
                False,
                shmem_ip_port or "",
                use_1g_huge_pages,
                unique_id,
                bootstrap_key,
                True,
                udma_schedule == "token",
                # Keep the appended flag after all six native peer fields.
                *(peer_options + (0, 0, 0, 0, 1, 1)[len(peer_options) :]),
                self._udma_auto_policy is not None,
                self._udma_auto_policy.reservation_spec() if self._udma_auto_policy is not None else "",
                combine_notify,
                fused_layout_notify,
                shmem_init_timeout_secs,
            )
            mapping_check = getattr(self, "_validate_native_mappings", None)
            if mapping_check is not None:
                mapping_check(resolved_group)
        self.num_device_aiv = int(self._native.num_device_aiv())
        if self.num_device_aiv < 2:
            raise RuntimeError("V2 elastic communication requires at least 2 AIVs")
        self.runtime = self._native
        self._communication_stream = get_global_comm_stream()

        # Match the V2 initialization visibility contract on the communication
        # stream. The native barrier kernel is shared by the direct resource layer.
        self.barrier(use_comm_stream=True, with_cpu_sync=True)
        if trace_enabled:
            self._kernel_trace, self._trace_session = attach_trace_session(
                load_native_module(), resolved_group, rank, num_ranks, _bootstrap_all_gather
            )
        initialize_api_statistics()

    @property
    def udma_auto_policy(self):
        """Resolved immutable tuning parameters, or None. Does not bind core counts."""
        return self._udma_auto_policy

    @property
    def udma_schedule(self) -> str:
        return self._udma_schedule

    @property
    def udma_peers_per_worker(self) -> int:
        return self._udma_config.udma_peers_per_worker

    @property
    def udma_wqes_per_visit(self) -> int:
        return self._udma_config.udma_wqes_per_visit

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

    @staticmethod
    def get_buffer_size_hint(
        group: Any,
        num_max_tokens_per_rank: int,
        hidden: int,
        num_topk: int = 0,
        use_fp8_dispatch: bool = False,
        allow_hybrid_mode: bool = True,
        allow_multiple_reduction: bool = True,
        transport: Optional[str] = None,
    ) -> int:
        """Estimate 2-MiB-aligned intranode dispatch/combine SHMEM capacity.

        An unspecified top-k reserves 32 entries on UDMA. Pass the actual
        width for larger routes (up to 128). The estimate reserves up
        to 1024 local experts per rank and 128 FP8 scale columns per token.
        It reserves metadata for all supported AIVs, including explicit
        64-AIV launches on Ascend950. UDMA receives payload in owned GM.
        Peer UDMA budgets min(top-k, group size) BF16 returns per source
        token. Dispatch metadata still covers worst-case receive skew.
        """

        _, num_ranks, _ = _resolve_group_or_comm(group, None)
        if num_ranks < 2 or num_ranks > _MAX_SHMEM_INTRANODE_RANKS:
            raise ValueError(f"group size must be between 2 and {_MAX_SHMEM_INTRANODE_RANKS}")
        _validate_positive_int("num_max_tokens_per_rank", num_max_tokens_per_rank)
        _validate_positive_int("hidden", hidden)
        _validate_nonnegative_int("num_topk", num_topk)
        _validate_bool("use_fp8_dispatch", use_fp8_dispatch)
        _validate_bool("allow_hybrid_mode", allow_hybrid_mode)
        _validate_bool("allow_multiple_reduction", allow_multiple_reduction)
        if not allow_multiple_reduction:
            raise NotImplementedError("combine without multiple reduction is not implemented")

        return _v2_size_hint(num_ranks, num_max_tokens_per_rank, hidden, num_topk, use_fp8_dispatch, transport, "peer")

    def _release_local_references(self) -> None:
        self.runtime = None

    def _destroy_for_reinitialize(self) -> None:
        self._destroy_runtime()

    @exclusive
    def destroy(self) -> None:
        """Synchronize and release an explicit-lifetime V2 runtime."""

        if not self.explicitly_destroy:
            raise RuntimeError("destroy() requires explicitly_destroy=True at construction")
        self._destroy_runtime()

    @exclusive
    def _destroy_runtime(self) -> None:
        """Run DeepEP's collective teardown path once."""

        with _BOOTSTRAP_LOCK:
            if self._local_abort_incomplete():
                raise RuntimeError("Cannot collectively destroy a Buffer with incomplete local abort")
            if self._destroyed:
                return
            self.barrier(use_comm_stream=True, with_cpu_sync=True)
            try:
                self._detach_trace(synchronized=True)
            finally:
                self._native.destroy()
                self._destroyed = True
                self.runtime = None
                self._native = None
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

    def barrier(
        self,
        use_comm_stream: bool = True,
        with_cpu_sync: bool = False,
        sequential: bool = True,
    ) -> None:
        """Order compute around one all-rank device barrier."""

        _validate_bool("sequential", sequential)
        del sequential  # There is only one intra-node scale-up domain.

        stream_barrier(self, use_comm_stream=use_comm_stream, with_cpu_sync=with_cpu_sync)

    @staticmethod
    def capture() -> EventHandle:
        """Record and return an event on the current compute stream."""

        return EventHandle()

    def get_comm_stream(self) -> Any:
        self._ensure_alive(allow_aborted=True)
        return self._communication_stream

    def get_physical_domain_size(self) -> Tuple[int, int]:
        self._ensure_alive(allow_aborted=True)
        return 1, self.num_ranks

    def get_logical_domain_size(self) -> Tuple[int, int]:
        self._ensure_alive(allow_aborted=True)
        return 1, self.num_ranks

    def get_theoretical_num_sms(
        self,
        num_experts: int,
        num_topk: int,
        num_scaleout_topk: int = 0,
        rdma_gbs: float = 0,
        nvlink_gbs: float = 0,
        sm_read_gbs: float = 200,
        sm_write_gbs: float = 50,
    ) -> int:
        """Estimate an even AIV task-block count for intranode communication."""

        _validate_positive_int("num_experts", num_experts)
        _validate_positive_int("num_topk", num_topk)
        _validate_nonnegative_int("num_scaleout_topk", num_scaleout_topk)
        if num_scaleout_topk != 0:
            raise NotImplementedError("scale-out routing is not implemented")
        if num_experts % self.num_ranks:
            raise ValueError("num_experts must be divisible by world_size")
        if num_topk > num_experts:
            raise ValueError("num_topk must not exceed num_experts")
        _validate_nonnegative_real("rdma_gbs", rdma_gbs)
        _validate_nonnegative_real("nvlink_gbs", nvlink_gbs)
        _validate_positive_real("sm_read_gbs", sm_read_gbs)
        _validate_positive_real("sm_write_gbs", sm_write_gbs)

        max_even_aiv = min(_MAX_NUM_AIV, self.num_device_aiv)
        max_even_aiv -= max_even_aiv % 2
        if max_even_aiv < 8:
            raise RuntimeError("communication requires at least 8 available AIVs")
        if not self.prefer_overlap_with_compute:
            return max_even_aiv

        # Expected distinct destination ranks under a balanced top-k gate.
        experts_per_rank = num_experts // self.num_ranks
        probability_missed = 1.0
        for index in range(num_topk):
            remaining_nonlocal = num_experts - experts_per_rank - index
            if remaining_nonlocal <= 0:
                probability_missed = 0.0
                break
            probability_missed *= remaining_nonlocal / (num_experts - index)
        expected_ranks = self.num_ranks * (1.0 - probability_missed)

        target_gbs = nvlink_gbs or _DEFAULT_HCCS_GBS
        traffic_fraction = max(1.0 / self.num_ranks, expected_ranks / self.num_ranks)
        read_blocks = math.ceil(target_gbs * traffic_fraction / sm_read_gbs)
        write_blocks = math.ceil(target_gbs * traffic_fraction / sm_write_gbs)
        recommended = max(math.ceil(expected_ranks), read_blocks, write_blocks)
        recommended = _align_up(math.ceil(recommended * 1.25), 2)
        return min(max(8, recommended), max_even_aiv)

    def get_theoretical_num_qps(self, num_sms: int) -> int:
        _validate_nonnegative_int("num_sms", num_sms)
        return 0

    def dispatch(
        self,
        x: Union[Any, Tuple[Any, Any]],
        topk_idx: Optional[Any] = None,
        topk_weights: Optional[Any] = None,
        cumulative_local_expert_recv_stats: Optional[Any] = None,
        num_experts: Optional[int] = None,
        num_max_tokens_per_rank: Optional[int] = None,
        expert_alignment: Optional[int] = None,
        num_sms: int = 0,
        num_qps: int = 0,
        previous_event: Optional[EventHandle] = None,
        previous_event_before_epilogue: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        handle: Optional[EPHandle] = None,
        do_handle_copy: bool = True,
        do_cpu_sync: Optional[bool] = None,
        do_expand: bool = False,
        do_zero_padding: bool = False,
        use_tma_aligned_col_major_sf: bool = False,
        notify_num_sms: Optional[int] = None,
        permute_num_sms: int = 0,
    ) -> Tuple[Any, Optional[Any], Optional[Any], EPHandle, EventOverlap]:
        """Dispatch through the intranode kernel, optionally expanding rows.

        num_sms selects communication AIVs. permute_num_sms independently selects
        expansion AIVs; zero uses all available device AIVs. notify_num_sms
        selects fresh notify AIVs/logical channels (default 32 for UDMA
        peer dispatch). None inherits cached channels; zero explicitly follows
        num_sms for fresh calls. Independent counts require UDMA
        peer scheduling. Cached calls cannot change the routing layout; their
        synchronization-only notify kernel follows the resolved num_sms.
        Cached UDMA peer calls may override num_sms without modifying the
        handle's default core count or logical channels. Zero reuses that default.
        Cached weight packing uses the SHMEM workspace tail in eager and graph
        mode. If it does not fit, dispatch raises before launching cached notify.
        Layout copies topk_idx into the handle by default. With do_handle_copy=False,
        keep the original indices unchanged. Wait for completion before reading
        lazy handle metadata, and keep non-expanded recv_topk_idx unchanged until
        the first read of recv_src_metadata.
        Keep the Buffer and handle alive until the last replay completes.
        """

        probe = getattr(self, "_dispatch_python_probe", None) if handle is None else None
        if probe is not None:
            probe.begin()
        host_timing = None
        timing_flag = os.environ.get("DEEPEP_CLOS_DISPATCH_HOST_TIMING", "0")
        if timing_flag not in ("0", "1"):
            raise ValueError("DEEPEP_CLOS_DISPATCH_HOST_TIMING must be 0 or 1")
        if timing_flag == "1":
            host_timing = load_native_module()
            if getattr(host_timing, "fused_notify_pipeline_version", 0) != 1:
                raise RuntimeError("rebuild native/device libraries for notify pipeline diagnostics")
            host_timing.begin_dispatch_host_timing()
        self._ensure_alive()
        _validate_dispatch_scope(
            x,
            do_expand,
            do_zero_padding,
            use_tma_aligned_col_major_sf,
            async_with_compute_stream,
            allocate_on_comm_stream,
            previous_event,
            previous_event_before_epilogue,
        )
        allocation_stream_id = _get_allocation_stream_id(allocate_on_comm_stream)
        _validate_nonnegative_int("num_qps", num_qps)
        if num_qps != 0:
            raise NotImplementedError("intranode V2 does not use RDMA QPs")
        if cumulative_local_expert_recv_stats is not None:
            raise NotImplementedError("intranode dispatch does not accept cumulative expert stats")
        if isinstance(x, tuple):
            if len(x) != 2:
                raise ValueError("FP8 input must be (x, x_scales)")
            x_tensor, x_scales = x
        else:
            x_tensor, x_scales = x, None
        if (x_scales is not None) != self.use_fp8_dispatch:
            raise ValueError("FP8 input must match use_fp8_dispatch")

        cached_mode = handle is not None
        if cached_mode:
            self._validate_handle(handle)
            if do_expand != handle.do_expand:
                raise ValueError("cached dispatch do_expand must match EPHandle")
            if topk_idx is not None:
                raise ValueError("cached dispatch requires topk_idx=None")
            if do_cpu_sync not in (None, False):
                raise ValueError("cached dispatch does not support CPU sync")
            resolved_topk_idx = handle.topk_idx
            resolved_num_experts = _value_or(num_experts, handle.num_experts)
            resolved_capacity = _value_or(num_max_tokens_per_rank, handle.num_max_tokens_per_rank)
            resolved_alignment = _value_or(expert_alignment, handle.expert_alignment)
            if (
                resolved_num_experts,
                resolved_capacity,
                resolved_alignment,
            ) != (
                handle.num_experts,
                handle.num_max_tokens_per_rank,
                handle.expert_alignment,
            ):
                raise ValueError("cached dispatch arguments must match EPHandle")
            resolved_num_sms = handle.num_sms if num_sms == 0 else num_sms
            if resolved_num_sms != handle.num_sms and not (self.transport == "udma" and self._udma_schedule == "peer"):
                raise ValueError("independent cached dispatch cores require UDMA peer dispatch")
            resolved_do_cpu_sync = False
        else:
            if topk_idx is None:
                raise ValueError("topk_idx is required for non-cached dispatch")
            if num_experts is None:
                raise ValueError("num_experts is required for non-cached dispatch")
            resolved_topk_idx = topk_idx
            resolved_num_experts = num_experts
            if self.num_max_tokens_per_rank:
                if num_max_tokens_per_rank is not None:
                    _validate_positive_int("num_max_tokens_per_rank", num_max_tokens_per_rank)
                    if num_max_tokens_per_rank != self.num_max_tokens_per_rank:
                        raise ValueError("dispatch num_max_tokens_per_rank must match ElasticBuffer")
                resolved_capacity = self.num_max_tokens_per_rank
            else:
                resolved_capacity = num_max_tokens_per_rank
                _validate_group_consensus(self.group, "num_max_tokens_per_rank", resolved_capacity)
                _validate_positive_int("num_max_tokens_per_rank", resolved_capacity)
            resolved_alignment = _value_or(expert_alignment, 1)
            resolved_do_cpu_sync = _value_or(do_cpu_sync, True)
            resolved_num_sms = 32 if num_sms == 0 else num_sms

        _validate_dispatch_tensors(
            x_tensor,
            x_scales,
            resolved_topk_idx,
            topk_weights,
            cumulative_local_expert_recv_stats,
            resolved_num_experts,
            self.num_ranks,
            resolved_capacity,
            resolved_alignment,
            self.hidden,
            self.num_topk,
            do_expand,
        )
        if do_expand and not cached_mode and not resolved_do_cpu_sync:
            raise NotImplementedError("first expanded dispatch requires do_cpu_sync=True for expert counts")
        workspace_shape = (
            self.num_ranks,
            resolved_capacity,
            int(x_tensor.size(1)),
            int(resolved_topk_idx.size(1)),
            self.use_fp8_dispatch,
            self.transport,
            self._udma_schedule,
        )
        required_num_bytes = _v2_size_hint(*workspace_shape)
        if self.num_bytes < required_num_bytes and self.transport == "udma":
            # Explicitly sized Buffers can fit this call without fitting every
            # possible channel count. Native dispatch checks its exact packed
            # tail before launching cached notify. Keep the other reservations.
            required_num_bytes = _v2_size_hint(*workspace_shape, reserve_cached_pack=False)
        if self.num_bytes < required_num_bytes:
            raise RuntimeError(
                "elastic dispatch requires at least "
                f"{required_num_bytes} bytes of symmetric workspace, got "
                f"{self.num_bytes}"
            )
        _validate_num_sms(resolved_num_sms, self.num_device_aiv)
        _validate_nonnegative_int("permute_num_sms", permute_num_sms)
        permute_sms = permute_num_sms or min(_MAX_NUM_AIV, self.num_device_aiv)
        _validate_num_sms(permute_sms, self.num_device_aiv, communication=False)
        if permute_num_sms and not do_expand:
            raise ValueError("permute_num_sms requires do_expand=True")
        peer_udma = self.transport == "udma" and self._udma_schedule == "peer"
        resolved_notify_sms = _resolve_dispatch_channels(
            notify_num_sms,
            resolved_num_sms,
            self.num_device_aiv,
            peer_udma=peer_udma,
            cached_channels=getattr(handle, "num_channels", handle.num_sms) if cached_mode else None,
        )
        split_notify = resolved_notify_sms != resolved_num_sms
        if split_notify:
            if getattr(load_native_module(), "dispatch_notify_cores_version", 0) != 1:
                raise RuntimeError("rebuild Host/kernel libraries for independent notify cores")
        if do_expand and (self._use_early_single_source_combine or self._unpermute_pipeline_chunk_tokens):
            raise ValueError("expanded dispatch/combine requires contiguous serial aggregation")
        notify_args = (resolved_notify_sms,) if split_notify else ()
        policy = (
            self._udma_auto_policy.for_launch(
                resolved_num_sms,
                int(x_tensor.size(1)) * x_tensor.element_size(),
                "dispatch",
                element_bytes=x_tensor.element_size(),
                expanded=do_expand,
            )
            if self._udma_auto_policy is not None
            else None
        )
        _validate_bool("do_handle_copy", do_handle_copy)
        _validate_bool("do_cpu_sync", resolved_do_cpu_sync)
        if not cached_mode and self.num_max_tokens_per_rank == 0:
            self.num_max_tokens_per_rank = resolved_capacity

        fused_layout = "1" if self.fused_layout_notify and not cached_mode else "0"
        # Independent V2 layout follows dispatch's resolved core count by default.
        # Explicit fusion owns layout itself; it needs no separate layout launch.
        simt_layout = (
            os.environ.get("DEEPEP_CLOS_V2_SIMT_LAYOUT", "0" if fused_layout == "1" else "1")
            if not cached_mode
            else "0"
        )
        if simt_layout not in ("0", "1"):
            raise ValueError("DEEPEP_CLOS_V2_SIMT_LAYOUT must be 0 or 1")
        host_entry_option = os.environ.get("DEEPEP_CLOS_DISPATCH_HOST_ENTRY", "1")
        if host_entry_option not in ("0", "1"):
            raise ValueError("DEEPEP_CLOS_DISPATCH_HOST_ENTRY must be 0 or 1")
        if simt_layout == "1" and fused_layout == "1":
            raise ValueError("V2 SIMT layout requires separate layout/notify")
        host_prep = os.environ.get("DEEPEP_CLOS_NOTIFY_HOST_PREP", "0") if not cached_mode else "0"
        defer_plan = os.environ.get("DEEPEP_CLOS_NOTIFY_DEFER_PLAN", "0") if not cached_mode else "0"
        if host_prep not in ("0", "1") or defer_plan not in ("0", "1"):
            raise ValueError("notify HOST_PREP/DEFER_PLAN options must be 0 or 1")
        if host_prep == "1" or defer_plan == "1":
            if fused_layout != "1":
                raise ValueError("notify HOST_PREP/DEFER_PLAN require fused layout notify")
            if getattr(load_native_module(), "fused_notify_pipeline_version", 0) != 1:
                raise RuntimeError("rebuild native/device libraries for notify pipeline options")
        if fused_layout == "1" and host_prep == "0":
            import torch

            allocation_stream = self._communication_stream if allocate_on_comm_stream else _current_npu_stream()
        if probe is not None:
            probe.mark("dependency_begin")
        dependency = previous_event or _try_record_event(None)
        if probe is not None:
            probe.mark("dependency_end")
        trace_session = getattr(self, "_trace_session", None)
        trace_call = (
            trace_session.call(
                "dispatch",
                x_tensor,
                resolved_topk_idx,
                resolved_num_experts,
                handle,
                cached=cached_mode,
                expanded=do_expand,
                capacity=resolved_capacity,
                _probe=probe,
            )
            if trace_session is not None
            else nullcontext(None)
        )
        if probe is not None:
            probe.mark("trace_created")
        with trace_call as trace_metadata:
            if probe is not None:
                probe.mark("trace_entered")
            with _use_stream_after_event(self._communication_stream, dependency):
                if probe is not None:
                    probe.mark("stream_entered")
                    probe.mark("layout_begin")
                host_entry = (
                    not cached_mode
                    and fused_layout == "0"
                    and host_entry_option == "1"
                    and getattr(load_native_module(), "dispatch_host_entry_version", 0) == 1
                )
                if cached_mode:
                    dispatch_layout = handle._dispatch_layout
                    rank_prefix_matrix, channel_prefix_matrix, _, _, is_token_in_rank, _ = dispatch_layout
                    num_tokens_per_rank = None
                    num_tokens_per_expert = None
                    kernel_topk_idx = None
                    if topk_weights is not None:
                        # Native dispatch needs topk_idx to route weights and derives the expert
                        # count from this tensor's length. Cached notify ignores its
                        # contents, since the prefix matrices are already available.
                        import torch

                        kernel_topk_idx = resolved_topk_idx
                        num_tokens_per_expert = torch.empty(
                            (resolved_num_experts,), dtype=torch.int32, device=x_tensor.device
                        )
                else:
                    kernel_topk_idx = resolved_topk_idx
                    # Layout stores its resident index tile together with the mask.
                    snapshot = resolved_topk_idx.new_empty(resolved_topk_idx.shape) if do_handle_copy else None
                    if fused_layout == "1":
                        if self.transport != "udma":
                            raise ValueError("fused layout requires fresh V2 UDMA dispatch")
                        if getattr(load_native_module(), "fused_layout_notify_version", 0) != 2:
                            raise RuntimeError("rebuild both native and device libraries for fused layout notify")
                        if host_prep == "1":
                            num_tokens_per_rank, _, num_tokens_per_expert, is_token_in_rank = record_native(
                                "get_dispatch_layout",
                                self._native.allocate_dispatch_layout,
                                resolved_topk_idx,
                                resolved_num_experts,
                                allocation_stream_id,
                            )
                        else:
                            with _use_comm_stream(allocation_stream):
                                num_tokens_per_rank = torch.empty(
                                    (self.num_ranks,), device=x_tensor.device, dtype=torch.int32
                                )
                                num_tokens_per_expert = torch.empty(
                                    (resolved_num_experts,), device=x_tensor.device, dtype=torch.int32
                                )
                                is_token_in_rank = torch.empty(
                                    (x_tensor.shape[0], self.num_ranks), device=x_tensor.device, dtype=torch.bool
                                )
                    elif host_entry:
                        # Allocate and launch layout inside the following native
                        # fresh-dispatch call, keeping intermediate tensors native.
                        num_tokens_per_rank = num_tokens_per_expert = is_token_in_rank = None
                    elif simt_layout == "1":
                        if getattr(load_native_module(), "v2_simt_layout_version", 0) != 1:
                            raise RuntimeError("rebuild host and kernels for V2 SIMT layout")
                        (
                            num_tokens_per_rank,
                            _,
                            num_tokens_per_expert,
                            is_token_in_rank,
                        ) = record_native(
                            "get_dispatch_layout",
                            self._native.get_dispatch_layout_v2_simt,
                            resolved_topk_idx,
                            resolved_num_experts,
                            resolved_num_sms,
                            allocation_stream_id,
                            snapshot,
                        )
                    else:
                        (
                            num_tokens_per_rank,
                            _,
                            num_tokens_per_expert,
                            is_token_in_rank,
                        ) = record_native(
                            "get_dispatch_layout",
                            self._native.get_dispatch_layout,
                            resolved_topk_idx,
                            resolved_num_experts,
                            allocation_stream_id,
                            snapshot,
                        )
                    rank_prefix_matrix = None
                    channel_prefix_matrix = None
                if probe is not None:
                    probe.mark("layout_end")
                config = Config(
                    num_aiv=resolved_num_sms,
                    udma_peers_per_worker=policy.peers_per_worker
                    if policy
                    else self._udma_config.udma_peers_per_worker,
                    udma_wqes_per_visit=policy.wqes_per_visit if policy else self._udma_config.udma_wqes_per_visit,
                )
                if not host_entry:
                    dispatch_args = (
                        x_tensor,
                        x_scales,
                        kernel_topk_idx,
                        topk_weights,
                        num_tokens_per_rank,
                        is_token_in_rank,
                        num_tokens_per_expert,
                        handle.num_recv_tokens if cached_mode else 0,
                        rank_prefix_matrix,
                        channel_prefix_matrix,
                        resolved_alignment,
                        0 if cached_mode or resolved_do_cpu_sync else resolved_capacity * self.num_ranks,
                        config.num_aiv,
                        config.num_max_nvl_chunked_send_tokens,
                        config.num_max_nvl_chunked_recv_tokens,
                        False,
                        allocation_stream_id,
                        resolved_capacity,
                        config.udma_peers_per_worker,
                        config.udma_wqes_per_visit,
                        handle._dispatch_plan if cached_mode else None,
                    )
                if probe is not None:
                    probe.mark("args_ready")
                if cached_mode:
                    extra = _cached_metadata_args(topk_weights, handle._dispatch_layout[5], not do_expand, split_notify)
                    try:
                        # Cached calls reuse the original handle's Combine plan.
                        *result, _ = record_native(
                            "intranode_dispatch",
                            self._native.intranode_dispatch_with_plan,
                            *dispatch_args,
                            policy.native_plan() if policy else [],
                            *extra,
                            *notify_args,
                        )
                    except Exception as exc:
                        raise_if_notify_aborted(self, exc)
                        raise
                    public_handle = None
                elif host_entry:
                    try:
                        result, public_handle, is_token_in_rank = record_native(
                            "intranode_dispatch",
                            self._native.intranode_dispatch_from_topk,
                            x_tensor,
                            x_scales,
                            kernel_topk_idx,
                            topk_weights,
                            resolved_num_experts,
                            resolved_alignment,
                            0 if resolved_do_cpu_sync else resolved_capacity * self.num_ranks,
                            config.num_aiv,
                            config.num_max_nvl_chunked_send_tokens,
                            config.num_max_nvl_chunked_recv_tokens,
                            allocation_stream_id,
                            resolved_capacity,
                            config.udma_peers_per_worker,
                            config.udma_wqes_per_visit,
                            do_expand,
                            policy.native_plan() if policy else [],
                            simt_layout == "1",
                            resolved_notify_sms,
                            snapshot,
                        )
                    except Exception as exc:
                        raise_if_notify_aborted(self, exc)
                        raise
                else:
                    # Permute writes the final expert prefix before this API returns.
                    try:
                        result, public_handle = record_native(
                            "intranode_dispatch",
                            self._native.intranode_dispatch_with_handle,
                            *dispatch_args,
                            do_expand,
                            policy.native_plan() if policy else [],
                            resolved_notify_sms,
                            snapshot if fused_layout == "1" else None,
                        )
                    except Exception as exc:
                        raise_if_notify_aborted(self, exc)
                        raise
                if probe is not None:
                    probe.mark("native_end")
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
                ) = result
                if not cached_mode:
                    dispatch_layout = (
                        rank_prefix_matrix,
                        channel_prefix_matrix,
                        recv_channel_prefix_matrix,
                        recv_src_idx,
                        is_token_in_rank,
                        send_head,
                    )
                num_recv_tokens = int(recv_x.size(0))
                if previous_event_before_epilogue is not None:
                    previous_event_before_epilogue.current_stream_wait()
                if do_expand:
                    if cached_mode:
                        offsets, actual_counts, mapping, aligned_counts = handle._permute_layout
                        permute_topk_idx = None
                    else:
                        if not num_recv_tokens_per_expert_list:
                            raise RuntimeError("expanded dispatch requires per-expert counts")
                        aligned_counts = list(num_recv_tokens_per_expert_list)
                        offsets = actual_counts = mapping = None
                        permute_topk_idx = recv_topk_idx
                    (
                        recv_x,
                        recv_x_scales,
                        recv_topk_weights,
                        offsets,
                        actual_counts,
                        mapping,
                    ) = self._native.permute(
                        recv_x,
                        recv_x_scales,
                        permute_topk_idx,
                        recv_topk_weights,
                        [] if cached_mode else aligned_counts,
                        resolved_alignment,
                        handle.num_expanded_tokens if cached_mode else 0,
                        offsets,
                        actual_counts,
                        mapping,
                        permute_sms,
                        allocation_stream_id,
                        None if cached_mode else public_handle[1],
                        None,
                    )
                    recv_topk_idx = None
                    num_expanded_tokens = int(recv_x.size(0))
                    permute_layout = (offsets, actual_counts, mapping, aligned_counts)
                else:
                    num_expanded_tokens = 0
                    permute_layout = None
                if cached_mode:
                    # The routing indices came from the handle, not this call.
                    recv_topk_idx = None
                if probe is not None:
                    probe.mark("epilogue_end")
            if probe is not None:
                probe.mark("stream_exited")
        if probe is not None:
            probe.mark("trace_exited")

        if not cached_mode:
            handle = EPHandle(
                do_expand,
                resolved_num_experts,
                resolved_alignment,
                resolved_capacity,
                resolved_num_sms,
                snapshot if do_handle_copy else resolved_topk_idx,
                num_recv_tokens,
                num_expanded_tokens,
                list(num_recv_tokens_per_expert_list),
                public_handle[0],
                public_handle[1],
                public_handle[2],
                None,
                None,
                None,
                None,
            )
            if trace_metadata is not None:
                handle._trace_handle_id = trace_metadata["handle_id"]
                if "dispatch_count" in trace_metadata:
                    handle._trace_dispatch_count = trace_metadata["dispatch_count"]
            handle._buffer_token = self._handle_token
            handle._buffer_owner = self
            handle._udma_policy = policy
            handle._dispatch_layout = dispatch_layout
            # Expanded handles already own the full route map. Otherwise reuse
            # the returned local indices for the public master-lane projection.
            handle._recv_topk_idx = recv_topk_idx
            handle._recv_topk_version = _route_version(recv_topk_idx)
            handle.num_channels = resolved_notify_sms
            handle._dispatch_plan = dispatch_plan
            handle._route_topk = int(resolved_topk_idx.size(1))
            handle._combine_plan = None
            if peer_udma:
                if len(public_handle) != 4:
                    raise RuntimeError("rebuild the Global Clos native libraries for lazy handle metadata")
                handle._combine_plan = public_handle[3]
            handle._permute_layout = permute_layout

        if probe is not None:
            probe.mark("handle_end")
        # Only returned data is registered on the caller/consumer stream.
        # Handle metadata remains owned and protected for communication-stream use.
        # Expert counts are a Python list; FP8 scales are part of returned recv_x.
        consumer_tensors = (recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights)
        consumer_streams = {}
        _record_recv_outputs_on_current_stream(*consumer_tensors, streams=consumer_streams)
        if probe is not None:
            probe.mark("outputs_recorded")

        if x_scales is not None:
            recv_x = (recv_x, recv_x_scales)

        if probe is not None:
            probe.mark("finish_event_begin")
        event = self._finish_comm_event(
            async_with_compute_stream,
            (
                recv_x,
                recv_topk_idx,
                recv_topk_weights,
                dispatch_plan,
                x_tensor,
                x_scales,
                topk_weights,
                handle,
            ),
            consumer_tensors=consumer_tensors,
            # Native input Record() and StreamAllocator.Empty() already protect
            # communication use, including cached and cross-stream allocations.
            # Keep the same owners without registering them again in Python.
            producer_tensors=(),
            consumer_streams=tuple(consumer_streams.values()),
        )
        if probe is not None:
            probe.mark("finish_event_end")
            probe.finish()
        if host_timing is not None:
            host_timing.end_dispatch_host_timing()
        return recv_x, recv_topk_idx, recv_topk_weights, handle, event

    @staticmethod
    def _unpack_bias(bias: Union[Any, Tuple[Any, Any], None]) -> Tuple[Optional[Any], Optional[Any]]:
        if bias is None:
            return None, None
        if isinstance(bias, tuple):
            if len(bias) != 2:
                raise ValueError("bias tuple must contain exactly two tensors")
            return bias[0], bias[1]
        return bias, None

    def combine(
        self,
        x: Any,
        handle: EPHandle,
        topk_weights: Optional[Any] = None,
        bias: Union[Any, Tuple[Any, Any], None] = None,
        num_sms: int = 0,
        num_qps: int = 0,
        previous_event: Optional[EventHandle] = None,
        previous_event_before_epilogue: Optional[EventHandle] = None,
        async_with_compute_stream: bool = False,
        allocate_on_comm_stream: bool = False,
        *,
        combine_num_sms: int = 0,
        reduce_num_sms: int = 0,
        unpermute_num_sms: int = 0,
    ) -> Tuple[Any, Optional[Any], EventOverlap]:
        """Combine intranode rows, aggregating expanded rows first.

        Communication and final reduction use separate kernels, as in the legacy
        ElasticBuffer API. previous_event_before_epilogue is waited on the
        communication stream after communication and before final reduction.
        combine_num_sms/reduce_num_sms independently select UDMA communication
        and final reduction AIVs. Zero inherits num_sms (or the handle when it
        is also zero). unpermute_num_sms independently selects ordinary
        pre-combine aggregation AIVs; zero uses all available device AIVs.
        Private early-single/pipeline modes are rejected: unpermute always
        materializes contiguous rows before combine.
        """

        self._ensure_alive()
        self._validate_handle(handle)
        _validate_combine_tensors(x, handle, topk_weights, bias)
        _validate_bool("async_with_compute_stream", async_with_compute_stream)
        _validate_bool("allocate_on_comm_stream", allocate_on_comm_stream)
        allocation_stream_id = _get_allocation_stream_id(allocate_on_comm_stream)
        _validate_event_dependency(previous_event, allocate_on_comm_stream)
        _validate_epilogue_event(previous_event_before_epilogue)
        _validate_nonnegative_int("num_qps", num_qps)
        if num_qps != 0:
            raise NotImplementedError("intranode V2 does not use RDMA QPs")
        resolved_num_sms = handle.num_sms if num_sms == 0 else num_sms
        _validate_num_sms(resolved_num_sms, self.num_device_aiv)
        if resolved_num_sms != handle.num_sms:
            raise ValueError("combine num_sms must match dispatch EPHandle")
        _validate_nonnegative_int("combine_num_sms", combine_num_sms)
        _validate_nonnegative_int("reduce_num_sms", reduce_num_sms)
        comm_sms = combine_num_sms or resolved_num_sms
        reduce_sms = reduce_num_sms or resolved_num_sms
        _validate_num_sms(comm_sms, self.num_device_aiv)
        _validate_num_sms(reduce_sms, self.num_device_aiv, communication=False)
        _validate_nonnegative_int("unpermute_num_sms", unpermute_num_sms)
        unpermute_sms = unpermute_num_sms or min(_MAX_NUM_AIV, self.num_device_aiv)
        _validate_num_sms(unpermute_sms, self.num_device_aiv, communication=False)
        if unpermute_num_sms and not handle.do_expand:
            raise ValueError("unpermute_num_sms requires an expanded handle")
        if handle.do_expand and (self._use_early_single_source_combine or self._unpermute_pipeline_chunk_tokens):
            raise ValueError("expanded dispatch/combine requires contiguous serial aggregation")
        if self.transport != "udma" and (comm_sms != handle.num_sms or reduce_sms != handle.num_sms):
            raise ValueError("independent combine/reduce core counts require UDMA")
        policy = (
            self._udma_auto_policy.for_launch(
                comm_sms,
                int(x.size(1)) * x.element_size(),
                "weighted" if topk_weights is not None else "combine",
                bf16=str(x.dtype) == "torch.bfloat16",
                # Serial unpermute completes on this stream before communication.
                expanded=False,
            )
            if self._udma_auto_policy is not None
            else None
        )
        bias_0, bias_1 = self._unpack_bias(bias)
        config = Config(
            num_aiv=comm_sms,
            udma_peers_per_worker=policy.peers_per_worker if policy else self._udma_config.udma_peers_per_worker,
            udma_wqes_per_visit=policy.wqes_per_visit if policy else self._udma_config.udma_wqes_per_visit,
        )
        (
            rank_prefix_matrix,
            send_channel_prefix_matrix,
            recv_channel_prefix_matrix,
            recv_src_idx,
            _,
            send_head,
        ) = handle._dispatch_layout

        dependency = previous_event or _try_record_event(None)
        trace_session = getattr(self, "_trace_session", None)
        trace_call = (
            trace_session.call(
                "combine",
                x,
                handle.topk_idx,
                handle.num_experts,
                handle,
                expanded=handle.do_expand,
                capacity=handle.num_max_tokens_per_rank,
            )
            if trace_session is not None
            else nullcontext(None)
        )
        with trace_call, _use_stream_after_event(self._communication_stream, dependency):
            combine_x, combine_topk_weights = x, topk_weights
            if handle.do_expand:
                _, _, recv_to_expanded_idx, _ = handle._permute_layout
                # Preserve combine's separate weight output. Passing these as
                # unpermute's route weights would multiply them into x.
                combine_x, combine_topk_weights = self._native.unpermute(
                    x,
                    None,
                    topk_weights,
                    recv_to_expanded_idx,
                    unpermute_sms,
                    allocation_stream_id,
                    None,
                    None,
                )
            epilogue = record_native(
                "intranode_combine",
                self._native._intranode_combine_begin,
                combine_x,
                combine_topk_weights,
                bias_0,
                bias_1,
                recv_src_idx,
                rank_prefix_matrix,
                recv_channel_prefix_matrix,
                send_head,
                config.num_aiv,
                config.num_max_nvl_chunked_send_tokens,
                config.num_max_nvl_chunked_recv_tokens,
                allocation_stream_id,
                handle.num_max_tokens_per_rank,
                config.udma_peers_per_worker,
                config.udma_wqes_per_visit,
                None,
                None,
                None,
                0,
                reduce_sms,
                policy.native_plan() if policy else [],
                send_channel_prefix_matrix,
                handle._combine_plan,
                handle._route_topk,
            )
            if previous_event_before_epilogue is not None:
                previous_event_before_epilogue.current_stream_wait()
            combined_x, combined_topk_weights = epilogue.run()

        _record_recv_outputs_on_current_stream(combined_x, combined_topk_weights)
        event = self._finish_comm_event(
            async_with_compute_stream,
            (
                combined_x,
                combined_topk_weights,
                combine_x,
                combine_topk_weights,
                x,
                topk_weights,
                bias,
                handle,
                epilogue,
            ),
        )
        return combined_x, combined_topk_weights, event

    def _finish_comm_event(
        self,
        async_with_compute_stream: bool,
        extra_tensors: Tuple[Any, ...],
        *,
        consumer_tensors: Optional[Tuple[Any, ...]] = None,
        producer_tensors: Optional[Tuple[Any, ...]] = None,
        consumer_streams: Optional[Tuple[Any, ...]] = None,
    ) -> EventOverlap:
        event = _try_record_event(self._communication_stream)
        if async_with_compute_stream:
            return EventOverlap._from_resources(
                event,
                _compact_extra_tensors(extra_tensors),
                consumer_tensors=consumer_tensors,
                producer_tensors=producer_tensors,
                consumer_streams=consumer_streams,
            )
        event.current_stream_wait()
        return EventOverlap()

    def _validate_handle(self, handle: EPHandle) -> None:
        if not isinstance(handle, EPHandle):
            raise TypeError("handle must be an EPHandle")
        if getattr(handle, "_kind", "elastic") != "elastic":
            raise ValueError("EPHandle belongs to a different dispatch mode")
        if handle._buffer_token is not self._handle_token:
            raise ValueError("EPHandle belongs to a different ElasticBuffer")

    def _ensure_alive(self, *, allow_aborted: bool = False) -> None:
        if self._destroyed or self._native is None:
            raise RuntimeError("ElasticBuffer has been destroyed")
        if not allow_aborted and getattr(self, "_host_wait_aborted", False):
            raise NotifyWaitAborted("Notify wait was aborted; reinitialize the Buffer before reuse")

    def __del__(self) -> None:
        try:
            if getattr(self, "_destroyed", True):
                return
            if not getattr(self, "explicitly_destroy", True):
                try:
                    self._destroy_runtime()
                    return
                except Exception:
                    # Finalizers cannot propagate. Fall back to native local
                    # teardown if collective teardown is no longer possible.
                    pass
            self._detach_trace()
            self.runtime = None
            self._native = None
            self._communication_stream = None
            self._destroyed = True
        except Exception:
            pass


@contextmanager
def _use_stream_after_event(stream: Any, event: Optional[EventHandle]):
    with _use_comm_stream(stream):
        if event is not None:
            event.current_stream_wait()
        yield


def _validate_group_consensus(group: Any, name: str, value: Any) -> None:
    """Validate a value shared by all ranks in the group."""

    try:
        import torch.distributed as dist
    except ImportError:
        return
    if not dist.is_available() or not dist.is_initialized():
        return
    _, num_ranks, resolved_group = _resolve_group_or_comm(group, None)
    values = [None] * num_ranks
    dist.all_gather_object(values, value, group=resolved_group)
    if any(type(peer_value) is not type(value) or peer_value != value for peer_value in values):
        raise ValueError(f"all ranks must use the same {name}; got {values}")


def stream_barrier(buffer, *, use_comm_stream: bool, with_cpu_sync: bool) -> None:
    """Order a Direct V1 or V2 Buffer's existing streams around the same SHMEM collective."""
    buffer._ensure_alive(allow_aborted=True)
    _validate_bool("use_comm_stream", use_comm_stream)
    _validate_bool("with_cpu_sync", with_cpu_sync)
    compute_stream = _current_npu_stream()
    stream = buffer._communication_stream if use_comm_stream else compute_stream
    barrier_complete = None
    context = _use_comm_stream(stream) if use_comm_stream else nullcontext()
    with context:
        if use_comm_stream:
            # DeepEP: stream_wait(comm_stream, compute_stream).
            compute_ready = EventHandle(compute_stream)
            compute_ready.current_stream_wait()
        if with_cpu_sync:
            _synchronize_npu_device()
        # One representative AIV per rank invokes a barrier whose scope is
        # all SHMEM PEs/ranks; this is not a one-core-only synchronization.
        buffer._native.elastic_barrier(1)
        if use_comm_stream:
            barrier_complete = EventHandle(stream)
    if with_cpu_sync:
        _synchronize_npu_device()
    if barrier_complete is not None:
        # DeepEP: stream_wait(compute_stream, comm_stream).
        with _use_comm_stream(compute_stream):
            barrier_complete.current_stream_wait()


def _current_npu_stream() -> Any:
    try:
        import torch_npu  # noqa: F401
        import torch
    except ImportError as exc:
        raise ImportError("torch_npu is required for ElasticBuffer.barrier") from exc
    return torch.npu.current_stream()


def _synchronize_npu_device() -> None:
    """Wait for all work submitted to the current NPU device."""

    try:
        import torch_npu  # noqa: F401
        import torch
    except ImportError as exc:
        raise ImportError("torch_npu is required for ElasticBuffer.barrier") from exc
    torch.npu.synchronize()


def _validate_elastic_constructor(**values: Any) -> None:
    rank = values["rank"]
    num_ranks = values["num_ranks"]
    if num_ranks < 2 or num_ranks > _MAX_SHMEM_INTRANODE_RANKS:
        raise ValueError(f"world_size must be between 2 and {_MAX_SHMEM_INTRANODE_RANKS}")
    if rank < 0 or rank >= num_ranks:
        raise ValueError("rank must be in [0, world_size)")
    for name in (
        "num_cpu_bytes",
        "num_max_tokens_per_rank",
        "hidden",
        "num_topk",
        "sl_idx",
        "num_allocated_qps",
    ):
        _validate_nonnegative_int(name, values[name])
    for name in ("num_cpu_timeout_secs", "num_gpu_timeout_secs"):
        _validate_positive_int(name, values[name])
    for name in (
        "use_fp8_dispatch",
        "deterministic",
        "allow_hybrid_mode",
        "allow_multiple_reduction",
        "prefer_overlap_with_compute",
        "explicitly_destroy",
        "use_1g_huge_pages",
    ):
        _validate_bool(name, values[name])
    if values["num_cpu_bytes"] != 0:
        raise NotImplementedError("V2 CPU and hybrid buffers are not implemented")
    if values["num_topk"] > _MAX_TOPK:
        raise ValueError(f"num_topk must not exceed {_MAX_TOPK}")
    if not values["allow_multiple_reduction"]:
        raise NotImplementedError("this V2 implementation requires allow_multiple_reduction=True")
    num_bytes = values["num_bytes"]
    if num_bytes is not None:
        _validate_positive_int("num_bytes", num_bytes)
        if num_bytes % _ELASTIC_BUFFER_ALIGNMENT:
            raise ValueError("num_bytes must be 2 MiB aligned")


def _validate_dispatch_scope(
    x: Any,
    do_expand: bool,
    do_zero_padding: bool,
    use_tma_aligned_col_major_sf: bool,
    async_with_compute_stream: bool,
    allocate_on_comm_stream: bool,
    previous_event: Optional[EventHandle],
    previous_event_before_epilogue: Optional[EventHandle],
) -> None:
    for name, value in (
        ("do_expand", do_expand),
        ("do_zero_padding", do_zero_padding),
        ("use_tma_aligned_col_major_sf", use_tma_aligned_col_major_sf),
        ("async_with_compute_stream", async_with_compute_stream),
        ("allocate_on_comm_stream", allocate_on_comm_stream),
    ):
        _validate_bool(name, value)
    if do_zero_padding:
        raise NotImplementedError("V2 zero padding is not implemented")
    if use_tma_aligned_col_major_sf:
        raise NotImplementedError("CUDA TMA scale-factor layout is not supported")
    _validate_event_dependency(previous_event, allocate_on_comm_stream)
    _validate_epilogue_event(previous_event_before_epilogue)


def _validate_epilogue_event(event: Optional[EventHandle]) -> None:
    if event is not None and not isinstance(event, EventHandle):
        raise TypeError("previous_event_before_epilogue must be an EventHandle or None")


def _validate_event_dependency(event: Optional[EventHandle], allocate_on_comm_stream: bool) -> None:
    if event is not None and not isinstance(event, EventHandle):
        raise TypeError("previous_event must be an EventHandle or None")
    if event is not None and not allocate_on_comm_stream:
        raise ValueError("allocate_on_comm_stream must be True when a previous event is provided")


def _validate_dispatch_tensors(
    x: Any,
    x_scales: Optional[Any],
    topk_idx: Any,
    topk_weights: Optional[Any],
    cumulative_stats: Optional[Any],
    num_experts: int,
    num_ranks: int,
    capacity: int,
    expert_alignment: int,
    configured_hidden: int,
    configured_topk: int,
    do_expand: bool,
) -> None:
    import torch

    if not isinstance(x, torch.Tensor) or x.dim() != 2:
        raise TypeError("x must be a 2D torch.Tensor")
    if x_scales is None:
        if x.dtype != torch.bfloat16:
            raise TypeError("BF16 x must have dtype torch.bfloat16")
    else:
        if x.element_size() != 1:
            raise TypeError("FP8 x must use a one-byte dtype")
        if not isinstance(x_scales, torch.Tensor) or x_scales.dim() != 2:
            raise TypeError("x_scales must be a 2D tensor")
        if x_scales.dtype not in (torch.float32, torch.int32):
            raise TypeError("x_scales must have dtype float32 or int32")
        if x_scales.size(0) != x.size(0):
            raise ValueError("x_scales and x must have the same num_tokens")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    if not isinstance(topk_idx, torch.Tensor) or topk_idx.dim() != 2:
        raise TypeError("topk_idx must be a 2D torch.Tensor")
    if topk_idx.dtype != topk_idx_t:
        raise TypeError("topk_idx must have dtype deep_ep.topk_idx_t")
    if not topk_idx.is_contiguous():
        raise ValueError("topk_idx must be contiguous")
    if topk_idx.size(0) != x.size(0):
        raise ValueError("x and topk_idx must have the same num_tokens")
    if topk_idx.size(1) <= 0:
        raise ValueError("topk_idx must contain at least one selection column")
    if topk_idx.size(1) > _MAX_TOPK:
        raise ValueError(f"topk_idx width must not exceed {_MAX_TOPK}")
    _validate_positive_int("num_experts", num_experts)
    _validate_positive_int("num_max_tokens_per_rank", capacity)
    _validate_positive_int("expert_alignment", expert_alignment)
    if num_experts % num_ranks:
        raise ValueError("num_experts must be divisible by world_size")
    if not do_expand and expert_alignment != 1:
        raise NotImplementedError("non-expanded V2 currently supports expert_alignment=1 only")
    if x.size(0) > capacity:
        raise ValueError("x.size(0) exceeds num_max_tokens_per_rank")
    if configured_hidden and x.size(1) != configured_hidden:
        raise ValueError("x hidden size does not match ElasticBuffer.hidden")
    if configured_topk and topk_idx.size(1) != configured_topk:
        raise ValueError("topk_idx width does not match ElasticBuffer.num_topk")
    if topk_weights is not None:
        if not isinstance(topk_weights, torch.Tensor):
            raise TypeError("topk_weights must be a torch.Tensor or None")
        if topk_weights.dtype != torch.float32:
            raise TypeError("topk_weights must have dtype torch.float32")
        if tuple(topk_weights.shape) != tuple(topk_idx.shape):
            raise ValueError("topk_weights must have the same shape as topk_idx")
        if not topk_weights.is_contiguous():
            raise ValueError("topk_weights must be contiguous")
    if cumulative_stats is not None:
        expected_local_experts = num_experts // num_ranks
        if not isinstance(cumulative_stats, torch.Tensor):
            raise TypeError("cumulative_local_expert_recv_stats must be a tensor or None")
        if cumulative_stats.dtype != torch.int32:
            raise TypeError("cumulative_local_expert_recv_stats must have dtype torch.int32")
        if tuple(cumulative_stats.shape) != (expected_local_experts,):
            raise ValueError("cumulative_local_expert_recv_stats has an invalid shape")


def _validate_combine_tensors(
    x: Any,
    handle: EPHandle,
    topk_weights: Optional[Any],
    bias: Union[Any, Tuple[Any, Any], None],
) -> None:
    import torch

    if not isinstance(x, torch.Tensor) or x.dim() != 2:
        raise TypeError("x must be a 2D torch.Tensor")
    if x.dtype != torch.bfloat16:
        raise TypeError("x must have dtype torch.bfloat16")
    if not x.is_contiguous():
        raise ValueError("x must be contiguous")
    expected_tokens = handle.num_expanded_tokens if handle.do_expand else handle.num_recv_tokens
    if x.size(0) != expected_tokens:
        raise ValueError("x.size(0) must match the handle's token count")
    num_topk = int(handle.topk_idx.size(1))
    if topk_weights is not None:
        if not isinstance(topk_weights, torch.Tensor):
            raise TypeError("topk_weights must be a torch.Tensor or None")
        if topk_weights.dtype != torch.float32:
            raise TypeError("topk_weights must have dtype torch.float32")
        expected_shape = (expected_tokens,) if handle.do_expand else (expected_tokens, num_topk)
        if tuple(topk_weights.shape) != expected_shape:
            raise ValueError("topk_weights has an invalid shape")
        if not topk_weights.is_contiguous():
            raise ValueError("topk_weights must be contiguous")
    bias_0, bias_1 = ElasticBuffer._unpack_bias(bias)
    expected_bias_shape = (int(handle.topk_idx.size(0)), int(x.size(1)))
    for name, value in (("bias_0", bias_0), ("bias_1", bias_1)):
        if value is None:
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.dtype != torch.bfloat16:
            raise TypeError(f"{name} must have dtype torch.bfloat16")
        if tuple(value.shape) != expected_bias_shape:
            raise ValueError(f"{name} has an invalid shape")


def _validate_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")


def _validate_nonnegative_int(name: str, value: Any) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    if value > _INT64_MAX:
        raise OverflowError(f"{name} exceeds int64")


def _validate_positive_int(name: str, value: Any) -> None:
    _validate_nonnegative_int(name, value)
    if value == 0:
        raise ValueError(f"{name} must be positive")


def _validate_nonnegative_real(name: str, value: Any) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _validate_positive_real(name: str, value: Any) -> None:
    _validate_nonnegative_real(name, value)
    if value == 0:
        raise ValueError(f"{name} must be positive")


def _value_or(value: Optional[Any], default: Any) -> Any:
    return default if value is None else value


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


__all__ = ["ElasticBuffer", "EPHandle"]
