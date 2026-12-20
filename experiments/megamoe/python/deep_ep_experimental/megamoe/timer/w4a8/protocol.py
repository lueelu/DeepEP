# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Host mirror of kernels/mega_moe/common/ascend_timer_v2.hpp."""

from dataclasses import dataclass

FIXED_NAMES = [
    "KERNEL_TIMING",
    "AIV_INPUT_BUFFER_INIT",
    "AIV_QUANT",
    "AIV_ROUTE_MASK",
    "AIV_RESET",
    "AIV_INPUT_CROSS_RANK_SYNC",
    "AIV_EXPORT_SYNC",
    "AIV_FINAL_CROSS_RANK_WAIT",
    "AIV_UNPERMUTE",
    "AIC_WAIT_INPUT_PREP",
]

DYNAMIC_NAMES = [
    "AIV_DISPATCH",
    "AIV_SWIGLU_WAIT",
    "AIV_SWIGLU",
    "AIV_COMBINE_WAIT",
    "AIV_COMBINE",
    "AIV_GMM1_PROLOGUE",
    "AIV_GMM2_PROLOGUE",
    "AIC_GMM1_WAIT",
    "AIC_GMM1",
    "AIC_GMM2_WAIT",
    "AIC_GMM2",
    "AIC_SHARED_GMM1",
    "AIV_SHARED_GMM1_PROLOGUE",
    "AIC_SHARED_GMM2",
    "AIV_SHARED_GMM2_PROLOGUE",
    "AIV_SHARED_SWIGLU",
    "AIC_GMM2_ISSUE",
    "AIC_GMM1_BEGIN",
    "AIC_GMM1_END",
    "AIC_GMM2_BEGIN",
    "AIC_GMM2_END",
    "AIC_GMM2_FIX_DRAIN",
    "AIC_GMM1_ISSUE",
    "PASSIVE_TRACE_SCHEMA_V1",
    "AIV_DISPATCH_ISSUE",
    "AIV_DISPATCH_SYNC",
    "AIV_SWIGLU_ISSUE",
    "AIV_SWIGLU_SYNC",
    "AIV_COMBINE_ISSUE",
    "AIV_SHARED_GMM2_WAIT",
    "AIV_SHARED_GMM2_WRITEBACK",
]

# W4 动态槽保存 tile/slice；其他路径保持原有区间协议。
MAX_DYNAMIC_ITER = 4096
N_CORE_COUNT = 96
CYCLE_TO_US = 1000.0

NO_WAVE = -1


@dataclass(frozen=True)
class TimerLayout:
    names: tuple[str, ...]
    counters_per_core: int
    timing_counters: int
    dynamic_iter_per_core: int
    metadata_offset: int
    metadata_size: int
    wave_id_offset: int
    wave_id_per_core: int
    total: int


def _layout(names):
    slots = len(FIXED_NAMES) + len(names) * MAX_DYNAMIC_ITER
    counters = (slots * 2 + 15) // 16 * 16
    timing = counters * N_CORE_COUNT
    iteration = (len(names) + 15) // 16 * 16
    metadata = timing + iteration * N_CORE_COUNT
    metadata_size = N_CORE_COUNT * len(names) * MAX_DYNAMIC_ITER * 2
    wave_id = metadata + metadata_size
    waves = (slots + 15) // 16 * 16
    return TimerLayout(
        tuple(names),
        counters,
        timing,
        iteration,
        metadata,
        metadata_size,
        wave_id,
        waves,
        wave_id + waves * N_CORE_COUNT,
    )


LAYOUT = _layout(DYNAMIC_NAMES)
LEGACY_LAYOUT = _layout(DYNAMIC_NAMES[:16])
COUNTERS_PER_CORE = LAYOUT.counters_per_core
N_TIMING_COUNTER = LAYOUT.timing_counters
DYNAMIC_ITER_PER_CORE = LAYOUT.dynamic_iter_per_core
TASK_METADATA_OFFSET = LAYOUT.metadata_offset
TASK_METADATA_SIZE = LAYOUT.metadata_size
WAVE_ID_OFFSET = LAYOUT.wave_id_offset
WAVE_ID_PER_CORE = LAYOUT.wave_id_per_core
TOTAL_BUFFER_SIZE = LAYOUT.total

# Optional intervals in the alignment padding. Do not extend FIXED_NAMES:
# it is also the first dynamic slot in both existing archive formats.
EARLY_REDUCE_SLOT = len(FIXED_NAMES) + len(DYNAMIC_NAMES) * MAX_DYNAMIC_ITER
TAIL_EVENTS = (("AIV_EARLY_REDUCE", EARLY_REDUCE_SLOT), ("AIV_COMBINE_RECYCLE", EARLY_REDUCE_SLOT + 1))
EARLY_REDUCED_ROWS = (EARLY_REDUCE_SLOT + len(TAIL_EVENTS)) * 2


def tail_events(raw, layout):
    """Old archives and calls without early reduction keep their original CSV columns."""
    if layout == LAYOUT and any(raw[core * COUNTERS_PER_CORE + EARLY_REDUCE_SLOT * 2] for core in range(N_CORE_COUNT)):
        return TAIL_EVENTS
    return ()


def layout_for_size(size):
    if size == LAYOUT.total:
        return LAYOUT
    if size == LEGACY_LAYOUT.total:
        return LEGACY_LAYOUT
    raise ValueError(f"Invalid W4A8 timer size {size}; expected {LAYOUT.total} or {LEGACY_LAYOUT.total} int64 values")


def task_metadata(raw, core_id, logical_index, layout=LAYOUT):
    """坐标直接来自设备，不根据 shape 或耗时猜测任务身份。"""
    if layout == LAYOUT and logical_index == EARLY_REDUCE_SLOT:
        rows = int(raw[core_id * layout.counters_per_core + EARLY_REDUCED_ROWS])
        if not 0 <= rows <= 1024:
            raise ValueError(f"invalid early reduction count: core={core_id}, rows={rows}")
        return {"early_reduced_rows": rows}
    dynamic_index = logical_index - len(FIXED_NAMES)
    if not 0 <= dynamic_index < len(layout.names) * MAX_DYNAMIC_ITER:
        return {}
    offset = layout.metadata_offset + (core_id * len(layout.names) * MAX_DYNAMIC_ITER + dynamic_index) * 2
    first, second = raw[offset : offset + 2]
    if first == second == 0:
        return {}
    mask = (1 << 32) - 1
    expert = ((first >> 32) & mask) - 1
    row_start = first & mask
    n_tile = ((second >> 32) & mask) - 1
    row_count = second & mask
    if expert < 0 or row_count == 0:
        raise ValueError(f"invalid task metadata: core={core_id}, slot={dynamic_index}")
    result = dict(
        expert_id=expert,
        row_start=row_start,
        row_count=row_count,
        m_tile=row_start // 256,
        granularity="tile" if n_tile >= 0 else "slice",
    )
    family = layout.names[dynamic_index // MAX_DYNAMIC_ITER]
    if "_SHARED_" in family:
        result["expert_kind"] = "shared"
    if n_tile >= 0:
        result.update(n_tile=n_tile, tile_id=dynamic_index % MAX_DYNAMIC_ITER)
    return result
