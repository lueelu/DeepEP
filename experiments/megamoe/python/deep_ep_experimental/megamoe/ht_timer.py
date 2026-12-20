"""Export the HT v11 timer after a separate diagnostic launch.

The native archive retains block tags, shared waits, reductions and MTE prefix
publications. The regular DeepEP file contains only compatible intervals.
All activity ends at the original producer timestamp, even when a later MTE
prefix publishes several blocks together.
"""

import gzip
import json

import numpy as np

from .timer.w4a8 import protocol as ep


# Native v11 wire layout (mega_moe_timer.hpp, mega_moe_timer_device.hpp).
_FIXED = (
    "KERNEL_TIMING", "AIV_METADATA", "AIC_METADATA_WAIT", "AIC_END_SYNC",
    "AIV_FINAL_CROSS_RANK_WAIT", "AIV_OUTPUT_SYNC", "AIV_FINAL_REDUCE_POLL",
)
_DYNAMIC = (
    "AIV_DISPATCH_WAIT", "AIV_DISPATCH_BLOCK", "AIV_DISPATCH_SYNC",
    "AIV_GMM1_PROLOGUE_ISSUE", "AIV_GMM2_PROLOGUE_ISSUE",
    "AIC_GMM1_WAIT", "AIC_GMM2_WAIT", "AIC_GMM1_ISSUE", "AIC_GMM2_ISSUE",
    "AIC_SHARED_GMM1_ISSUE", "AIC_SHARED_GMM2_ISSUE", "AIV_SWIGLU_TILE",
    "AIV_SHARED_SWIGLU_TILE", "AIV_COMBINE_WAIT", "AIV_SHARED_GMM2_WAIT",
    "AIV_COMBINE_BLOCK", "AIV_REDUCE_ISSUE", "AIV1_SCHED_POLL",
    "AIV_COMBINE_URMA_SEND", "AIV_COMBINE_CQE_WAIT",
    "AIV_COMBINE_MTE_PREFIX", "AIV_COMBINE_MTE_DRAIN",
)
_LANES = 96
_LIMIT = 8192
_STRIDE = ((len(_FIXED) + len(_DYNAMIC) * _LIMIT) * 2 + 15) // 16 * 16
_COUNTS = _STRIDE * _LANES
_TAGS = _COUNTS + _LANES * 32
_WORK = _TAGS + _LANES * 3 * 256
_OBS = _WORK + (_LANES // 3) * 4 * _LIMIT
_SIZE = _OBS + (_LANES // 3) * (3 + 2) * _LIMIT
# HT shared projections have ISSUE semantics, even though the EP shared
# slots have no suffix. There is no single unpermute event in this kernel.
_ALIAS = {
    "AIV_DISPATCH_BLOCK": "AIV_DISPATCH_ISSUE",
    "AIV_COMBINE_BLOCK": "AIV_COMBINE_ISSUE",
    "AIV_SWIGLU_TILE": "AIV_SWIGLU_ISSUE",
    "AIV_SHARED_SWIGLU_TILE": "AIV_SHARED_SWIGLU",
    "AIC_SHARED_GMM1_ISSUE": "AIC_SHARED_GMM1",
    "AIC_SHARED_GMM2_ISSUE": "AIC_SHARED_GMM2",
    "AIV_GMM1_PROLOGUE_ISSUE": "AIV_GMM1_PROLOGUE",
    "AIV_GMM2_PROLOGUE_ISSUE": "AIV_GMM2_PROLOGUE",
}


def _convert(raw):
    if raw.size != _SIZE or ep.N_CORE_COUNT != _LANES:
        raise ValueError("Unexpected HT timer size or lane count")
    dest = np.zeros(ep.TOTAL_BUFFER_SIZE, dtype="<i8")
    summary = dict(dispatch_rows=0, combine_rows=0, shared_gmm2_waits=0)
    for lane in range(_LANES):
        core, sub = divmod(lane, 3)
        src = raw[lane * _STRIDE:(lane + 1) * _STRIDE]
        if src[-1] != 11 or not 0 < src[0] <= src[1]:
            raise ValueError(f"Incomplete HT v11 kernel trace on lane {lane}")
        base = lane * ep.COUNTERS_PER_CORE
        for slot, name in enumerate(_FIXED):
            start, end = src[2 * slot:2 * slot + 2]
            if start == end == 0:
                continue
            if not src[0] <= start <= end <= src[1]:
                raise ValueError(f"Invalid {name} interval on HT lane {lane}")
            if name in ep.FIXED_NAMES:
                pos = base + 2 * ep.FIXED_NAMES.index(name)
                dest[pos:pos + 2] = start, end
        for kind, name in enumerate(_DYNAMIC):
            count = int(raw[_COUNTS + lane * 32 + kind])
            if not 0 <= count <= _LIMIT:
                raise ValueError(f"Invalid HT {name} count {count} on lane {lane}")
            if not count:
                continue
            begin = 2 * (len(_FIXED) + kind * _LIMIT)
            spans = src[begin:begin + 2 * count].reshape(-1, 2)
            if (np.any(spans[:, 0] < src[0]) or np.any(spans[:, 1] > src[1])
                    or np.any(spans[:, 0] > spans[:, 1])):
                raise ValueError(f"Invalid {name} intervals on HT lane {lane}")
            if name in ("AIC_GMM1_WAIT", "AIC_GMM2_WAIT"):
                pos = _OBS + (core * 3 + int(name == "AIC_GMM2_WAIT")) * _LIMIT
                tags = raw[pos:pos + count]
                if np.any(tags < 2):
                    raise ValueError(f"Missing {name} observation tags on HT lane {lane}")
                # The low bit distinguishes shared from routed activations.
                spans = spans[(tags & 1) == 0]
                if name == "AIC_GMM2_WAIT":
                    summary["shared_gmm2_waits"] += count - len(spans)
            elif name == "AIV_DISPATCH_SYNC":
                # EP can aggregate publications by ordinal when all producers
                # traverse the same ascending sequence of routed blocks.
                pos = _TAGS + (lane * 3 + 1) * 256
                n = min(count, 256)
                if not np.array_equal(raw[pos:pos + n], 2 * np.arange(1, n + 1)):
                    raise ValueError(f"Nonsequential HT dispatch publications on lane {lane}")
            elif name in ("AIV_DISPATCH_BLOCK", "AIV_COMBINE_BLOCK"):
                pull = name == "AIV_DISPATCH_BLOCK"
                pos = _WORK + (core * 4 + (0 if pull else 3)) * _LIMIT
                rows = (raw[pos:pos + count] >> 40) & 1023
                if np.any((rows < 1) | (rows > 256)):
                    raise ValueError(f"Invalid {name} row tags on HT lane {lane}")
                summary["dispatch_rows" if pull else "combine_rows"] += int(rows.sum())
            elif name == "AIV_GMM1_PROLOGUE_ISSUE" and sub == 2:
                # AIV1 reuses this slot for shared input expansion.
                continue

            target = _ALIAS.get(name, name)
            if target not in ep.DYNAMIC_NAMES:
                continue
            size = len(spans)
            if size > ep.MAX_DYNAMIC_ITER:
                raise ValueError(f"EP timer cannot represent {size} {target} events on lane {lane}")
            family = ep.DYNAMIC_NAMES.index(target)
            dest[ep.N_TIMING_COUNTER + lane * ep.DYNAMIC_ITER_PER_CORE + family] = size
            slot = len(ep.FIXED_NAMES) + family * ep.MAX_DYNAMIC_ITER
            dest[base + 2 * slot:base + 2 * (slot + size)] = spans.ravel()
            # HT tags describe pool blocks. They do not identify EP expert
            # coordinates or waves, so leave EP task metadata empty.
            wave = ep.WAVE_ID_OFFSET + lane * ep.WAVE_ID_PER_CORE + slot
            dest[wave:wave + size] = ep.NO_WAVE
    return dest, summary


def export_ht_timer(raw, directory, rank):
    """Save the native prefix losslessly, then adapt for existing EP readers."""
    native = raw[:_SIZE]
    stem = f"rank_{rank}_ht_v11"
    with gzip.open(directory / f"{stem}.bin.gz", "wb", compresslevel=1) as stream:
        stream.write(memoryview(native).cast("B"))
    converted, summary = _convert(native)
    (directory / f"{stem}.json").write_text(
        json.dumps(dict(rank=rank, version=11, **summary), indent=2), encoding="utf-8"
    )
    return converted
