"""Configuration values used by Ascend communication tiling."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ._build_config import CATLASS_ARCH as _BUILD_CATLASS_ARCH
from .dtypes import topk_idx_bytes
from .utils import align_up


_KERNEL_PLATFORM_CONFIG = Path(__file__).resolve().parent / "lib" / "platform_config.txt"
if _KERNEL_PLATFORM_CONFIG.exists():
    _platform_values = dict(
        line.split("=", 1) for line in _KERNEL_PLATFORM_CONFIG.read_text(encoding="ascii").splitlines() if "=" in line
    )
    _CATLASS_ARCH = int(_platform_values["catlass_arch"])
else:
    _CATLASS_ARCH = _BUILD_CATLASS_ARCH
if _CATLASS_ARCH == 3510:
    _MAX_NUM_AIV = 64
elif _CATLASS_ARCH == 2201:
    _MAX_NUM_AIV = 48
else:
    raise RuntimeError(f"unsupported build-time CATLASS_ARCH: {_CATLASS_ARCH}")
_DEFAULT_NUM_TOKENS_FOR_SIZE_HINT = 8192
_MAX_SHMEM_INTRANODE_RANKS = 1024
_MAX_LOCAL_EXPERTS_FOR_SIZE_HINT = 1024
_DEFAULT_V2_TOPK_FOR_SIZE_HINT = 32
_MAX_TOPK_FOR_SIZE_HINT = 128
_MAX_UDMA_PEER_RANKS = 512
_MAX_SCALES_FOR_SIZE_HINT = 128
_INT_BYTES = 4
_FLOAT_BYTES = 4
_COUNT_ALIGNMENT_ELEMS = 8
_WORKSPACE_ALIGNMENT = 32
_NOTIFY_WORKSPACE_ALIGNMENT = 512
_UDMA_COMPLETION_SIGNAL_BYTES = 512
_SHMEM_ALLOCATION_ALIGNMENT = 2 * 1024 * 1024


@dataclass(frozen=True, init=False)
class Config:
    """Host-selected fields shared by dispatch/combine tiling.

    A zero-valued AIV count requests the backend default. NVL and RDMA chunk
    fields follow the public names used by DeepEP.
    The RDMA fields are reserved for future inter-node kernels; the current
    intra-node implementation does not allocate RDMA workspace.
    """

    num_aiv: int = 0
    udma_peers_per_worker: int = 4
    udma_wqes_per_visit: int = 8
    num_max_nvl_chunked_send_tokens: int = 6
    num_max_nvl_chunked_recv_tokens: int = 256
    num_max_rdma_chunked_send_tokens: int = 6
    num_max_rdma_chunked_recv_tokens: int = 256

    def __init__(
        self,
        num_aiv: int = 0,
        num_max_nvl_chunked_send_tokens: int = 6,
        num_max_nvl_chunked_recv_tokens: int = 256,
        num_max_rdma_chunked_send_tokens: int = 6,
        num_max_rdma_chunked_recv_tokens: int = 256,
        *,
        udma_peers_per_worker: int | None = None,
        udma_wqes_per_visit: int | None = None,
        num_sms: int | None = None,
        num_max_shmem_chunked_send_tokens: int | None = None,
        num_max_shmem_chunked_recv_tokens: int | None = None,
    ) -> None:
        """Create a communication tuning configuration.

        The first five positional arguments represent AIV, NVL send/receive
        chunk capacity and reserved RDMA send/receive chunk capacity. The
        positional order and NVL field names match DeepEP. ``num_sms`` is
        accepted as an alias for ``num_aiv``.
        """

        num_aiv = _resolve_alias("num_aiv", num_aiv, 0, "num_sms", num_sms)
        num_max_nvl_chunked_send_tokens = _resolve_alias(
            "num_max_nvl_chunked_send_tokens",
            num_max_nvl_chunked_send_tokens,
            6,
            "num_max_shmem_chunked_send_tokens",
            num_max_shmem_chunked_send_tokens,
        )
        num_max_nvl_chunked_recv_tokens = _resolve_alias(
            "num_max_nvl_chunked_recv_tokens",
            num_max_nvl_chunked_recv_tokens,
            256,
            "num_max_shmem_chunked_recv_tokens",
            num_max_shmem_chunked_recv_tokens,
        )
        # Keep resolved legacy values while remembering explicit tuning for auto warnings and manual validation.
        object.__setattr__(self, "_udma_peers_explicit", udma_peers_per_worker is not None)
        object.__setattr__(self, "_udma_wqes_explicit", udma_wqes_per_visit is not None)
        values = {
            "num_aiv": num_aiv,
            "udma_peers_per_worker": 4 if udma_peers_per_worker is None else udma_peers_per_worker,
            "udma_wqes_per_visit": 8 if udma_wqes_per_visit is None else udma_wqes_per_visit,
            "num_max_nvl_chunked_send_tokens": num_max_nvl_chunked_send_tokens,
            "num_max_nvl_chunked_recv_tokens": num_max_nvl_chunked_recv_tokens,
            "num_max_rdma_chunked_send_tokens": num_max_rdma_chunked_send_tokens,
            "num_max_rdma_chunked_recv_tokens": num_max_rdma_chunked_recv_tokens,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self.__post_init__()

    def __post_init__(self) -> None:
        for name, allowed in (
            ("udma_peers_per_worker", (1, 2, 4, 8, 16, 32, 64)),
            ("udma_wqes_per_visit", (4, 8, 16, 32, 64, 128)),
        ):
            value = getattr(self, name)
            _validate_positive_int(name, value)
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")
        _validate_nonnegative_int("num_aiv", self.num_aiv)
        if 0 < self.num_aiv < 8:
            raise ValueError("communication num_aiv must be at least 8 (or zero for default)")
        if self.num_aiv % 2:
            raise ValueError("num_aiv must be even")
        if self.num_aiv > _MAX_NUM_AIV:
            raise ValueError(f"num_aiv must not exceed {_MAX_NUM_AIV}")

        self._validate_chunk_pair(
            "nvl",
            self.num_max_nvl_chunked_send_tokens,
            self.num_max_nvl_chunked_recv_tokens,
        )
        self._validate_chunk_pair(
            "rdma",
            self.num_max_rdma_chunked_send_tokens,
            self.num_max_rdma_chunked_recv_tokens,
        )

    @property
    def uses_platform_defaults(self) -> bool:
        return self.num_aiv == 0

    @property
    def num_sms(self) -> int:
        """Return the configured AIV task-block count."""

        return self.num_aiv

    @property
    def num_max_shmem_chunked_send_tokens(self) -> int:
        """Compatibility alias for the former Ascend-specific public name."""

        return self.num_max_nvl_chunked_send_tokens

    @property
    def num_max_shmem_chunked_recv_tokens(self) -> int:
        """Compatibility alias for the former Ascend-specific public name."""

        return self.num_max_nvl_chunked_recv_tokens

    def get_nvl_buffer_size_hint(
        self,
        hidden_bytes: int,
        num_ranks: int,
        num_tokens: int = _DEFAULT_NUM_TOKENS_FOR_SIZE_HINT,
        *,
        num_topk: int = 0,
        use_fp8_dispatch: bool | None = None,
        machine_type: str | None = None,
    ) -> int:
        """Estimate Direct dispatch and combine capacity in bytes per rank.

        With a known dispatch dtype, hidden_bytes is its actual row width.
        For the legacy dtype-independent call, pass the largest payload row
        width across dispatch and combine (2 * hidden for BF16 combine).
        An unspecified dtype reserves FP8 scales and an unspecified top-k
        reserves 128 columns and fixed return partitions. For global_clos,
        pass the topk_idx width used by fresh dispatch to size compact returns.
        Omit machine_type for a portable upper bound or match the Buffer's
        machine_type for transport-specific sizing.
        """
        _validate_size_hint_inputs(hidden_bytes, num_ranks)
        _validate_positive_int("num_tokens", num_tokens)
        if use_fp8_dispatch is not None and not isinstance(use_fp8_dispatch, bool):
            raise TypeError("use_fp8_dispatch must be a bool")
        transport = None
        if machine_type is not None:
            from deep_ep._machine import _TRANSPORT_BY_MACHINE, select

            machine = select(machine_type)["machine_type"]
            if machine not in _TRANSPORT_BY_MACHINE:
                raise ValueError("Direct workspace sizing requires global_clos or mesh_pcie")
            transport = _TRANSPORT_BY_MACHINE[machine]
        return _direct_buffer_size_hint(
            num_ranks,
            num_tokens,
            hidden_bytes,
            hidden_bytes * (2 if use_fp8_dispatch else 1),
            num_topk,
            reserve_scales=use_fp8_dispatch is not False,
            transport=transport,
            schedule="peer" if num_topk else None,
        )

    def get_rdma_buffer_size_hint(self, hidden_bytes: int, num_ranks: int) -> int:
        """Return the reserved RDMA workspace requirement.

        Inputs are validated even though the current intra-node path does not
        consume an RDMA workspace and therefore returns zero.
        """

        _validate_size_hint_inputs(hidden_bytes, num_ranks)
        return 0

    @staticmethod
    def _validate_chunk_pair(name: str, send_tokens: int, recv_tokens: int) -> None:
        for field_name, value in (
            (f"num_max_{name}_chunked_send_tokens", send_tokens),
            (f"num_max_{name}_chunked_recv_tokens", recv_tokens),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{field_name} must be an integer")
            if value <= 0:
                raise ValueError(f"{field_name} must be greater than zero")
        if send_tokens >= recv_tokens:
            raise ValueError(
                f"num_max_{name}_chunked_send_tokens must be smaller than num_max_{name}_chunked_recv_tokens"
            )
        if name == "rdma" and send_tokens > recv_tokens // 2:
            raise ValueError(
                "num_max_rdma_chunked_send_tokens must not exceed half of num_max_rdma_chunked_recv_tokens"
            )


def _validate_num_sms(num_sms: int, num_device_aiv: int = _MAX_NUM_AIV, *, communication: bool = True) -> None:
    _validate_positive_int("num_sms", num_sms)
    if num_sms > (1 << 63) - 1:
        raise OverflowError("num_sms exceeds int64")
    if communication and num_sms < 8:
        raise ValueError("communication num_sms must be at least 8")
    if num_sms % 2:
        raise ValueError("num_sms must be even")
    max_num_aiv = min(_MAX_NUM_AIV, num_device_aiv)
    if num_sms > max_num_aiv:
        raise ValueError(f"num_sms must not exceed {max_num_aiv}")


def _resolve_dispatch_channels(
    notify_num_sms: int | None, dispatch_sms: int, num_device_aiv: int, *, peer_udma: bool, cached_channels: int | None
) -> int:
    """Fresh Notify owns one logical channel per AIV. Replay preserves that partition."""
    if notify_num_sms is not None:
        _validate_nonnegative_int("notify_num_sms", notify_num_sms)
    if cached_channels is not None:
        if notify_num_sms and notify_num_sms != cached_channels:
            raise ValueError("cached dispatch notify_num_sms must match the handle's channel count")
        channels = cached_channels
    elif notify_num_sms is None and peer_udma:
        channels = 32
    else:
        channels = notify_num_sms or dispatch_sms
    _validate_num_sms(channels, num_device_aiv)
    if channels != dispatch_sms and not peer_udma:
        raise ValueError("independent notify cores require UDMA peer dispatch")
    return channels


def _validate_nonnegative_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be greater than or equal to zero")


def _validate_positive_int(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")


@lru_cache(maxsize=128)
def _max_packed_rows_per_rank(num_tokens: int, max_channels: int) -> int:
    # Every channel owns ceil(T / channels) rows rounded up to eight.
    # The largest padded footprint can occur at an intermediate channel count.
    return max(align_up(num_tokens, channels * 8) for channels in range(8, max_channels + 1, 2))


def _direct_buffer_size_hint(
    num_ranks: int,
    num_tokens: int,
    dispatch_row_bytes: int,
    combine_row_bytes: int,
    num_topk: int,
    *,
    reserve_scales: bool,
    transport: str | None,
    reserve_cached_pack: bool = True,
    schedule: str | None = None,
) -> int:
    _validate_nonnegative_int("num_topk", num_topk)
    if num_topk > _MAX_TOPK_FOR_SIZE_HINT:
        raise ValueError(f"num_topk must not exceed {_MAX_TOPK_FOR_SIZE_HINT}")
    # Keep the zero sentinel on ElasticBuffer so Dispatch can validate the
    # actual route width. Only the automatic V2 UDMA reservation defaults to 32.
    default_topk = (
        _DEFAULT_V2_TOPK_FOR_SIZE_HINT if schedule is not None and transport == "udma" else _MAX_TOPK_FOR_SIZE_HINT
    )
    topk = num_topk or default_topk
    # A Buffer may be reused with any supported communication/notify core count.
    channels = _MAX_NUM_AIV
    rank_stride = align_up(num_ranks, _COUNT_ALIGNMENT_ELEMS)
    expert_stride = align_up(num_ranks * _MAX_LOCAL_EXPERTS_FOR_SIZE_HINT, _COUNT_ALIGNMENT_ELEMS)
    notify_elems = (
        num_ranks * num_ranks
        + num_ranks * align_up(channels, _COUNT_ALIGNMENT_ELEMS)
        + rank_stride
        + expert_stride
        + channels * rank_stride
    )
    header = num_ranks * _UDMA_COMPLETION_SIGNAL_BYTES
    notify = align_up(notify_elems * _INT_BYTES, _NOTIFY_WORKSPACE_ALIGNMENT)

    slots = num_tokens * num_ranks
    weight_row = align_up(topk * _FLOAT_BYTES, _WORKSPACE_ALIGNMENT)
    index_row = align_up(topk * topk_idx_bytes, _WORKSPACE_ALIGNMENT)
    scale_row = _MAX_SCALES_FOR_SIZE_HINT * _FLOAT_BYTES if reserve_scales else 0
    # Only UDMA can receive directly into recv_x. An unspecified transport
    # needs the larger of the MTE payload and the UDMA cached metadata.
    payload_bytes = 0 if transport == "udma" else slots * align_up(dispatch_row_bytes, _WORKSPACE_ALIGNMENT)
    packed_bytes = 0
    if reserve_cached_pack and transport in (None, "udma") and num_ranks <= _MAX_UDMA_PEER_RANKS:
        packed_rows = num_ranks * _max_packed_rows_per_rank(num_tokens, channels)
        packed_bytes = packed_rows * topk * (topk_idx_bytes + _FLOAT_BYTES)
    dispatch = (
        align_up(num_ranks * channels * _INT_BYTES, _WORKSPACE_ALIGNMENT)
        + align_up(slots * _INT_BYTES, _WORKSPACE_ALIGNMENT)
        + slots * (index_row + weight_row + scale_row)
        + max(payload_bytes, packed_bytes)
        + num_tokens * scale_row
    )
    # Dispatch and combine reuse the same region after the fixed header and notify.
    # V1 and V2 peer UDMA return at most one row per distinct expert rank.
    # Mask-only V1, token scheduling and MTE retain fixed partitions.
    returns = num_tokens * min(num_ranks, topk) if transport == "udma" and schedule == "peer" else slots
    combine = returns * (align_up(combine_row_bytes, _WORKSPACE_ALIGNMENT) + weight_row)
    total = align_up(header + notify + max(dispatch, combine), _SHMEM_ALLOCATION_ALIGNMENT)
    if total > (1 << 63) - 1:
        raise OverflowError("Direct workspace exceeds int64")
    return total


def _validate_size_hint_inputs(hidden_bytes: int, num_ranks: int) -> None:
    for name, value in (("hidden_bytes", hidden_bytes), ("num_ranks", num_ranks)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
    if hidden_bytes <= 0:
        raise ValueError("hidden_bytes must be greater than zero")
    if num_ranks < 2 or num_ranks > _MAX_SHMEM_INTRANODE_RANKS:
        raise ValueError(f"num_ranks must be between 2 and {_MAX_SHMEM_INTRANODE_RANKS}")


def _resolve_alias(
    primary_name: str,
    primary_value: int,
    primary_default: int,
    alias_name: str,
    alias_value: int | None,
) -> int:
    if alias_value is None:
        return primary_value
    if primary_value != primary_default and primary_value != alias_value:
        raise ValueError(f"{primary_name} and {alias_name} must not conflict")
    return alias_value
