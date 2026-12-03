# Copyright (c) 2026
"""Device-free protocol helpers for the opt38 A repair contract (R1-R22).

Only the Python standard library is required. These helpers are used by the
offline tests, the device driver and the formal timing tool.
"""

from __future__ import annotations

import json
import math

P = 32
R = 16
B = 32
H = 3584
K = 8
E = 384
L = 12
CORES = 56
EXPLICIT_UB_END = 237760
KERNEL_NAME = "dispatch_opt38a_jit"
PROTOCOL = "clock-sync-affine-per-topk-exp100-direct100-v1"
HISTORICAL_MEAN_US = 30.943801875
MAX_MODEL_AGE_SECS = 60.0
MAX_RELEASE_LATE_NS = 100_000
EXP_PROFILER_ENTRIES = ("Exp", "exp", "ExpV2", "aclnnExp", "aclnn_exp")


def paired_rank(rank: int) -> int:
    return (rank + R) % P


def host_base(rank: int) -> int:
    return rank // R * R


def opposite_base(rank: int) -> int:
    return (host_base(rank) + R) % P


def paired_source(rank: int) -> int:
    return opposite_base(rank) + rank % R


def dense_shards() -> list[tuple[int, int]]:
    bounds = [0, 14848, 29696, 44544, 59392, 74240, 89088, 103936, 118272]
    return [(bounds[i], bounds[i + 1]) for i in range(8)]


def publisher_targets(rank: int) -> list[int]:
    local = rank % R
    g, lane = local // 4, local % 4
    h = host_base(rank)
    targets = [h + 4 * g + (lane + w) % 4 for w in range(4)]
    targets += [h + 4 * ((g + w) % 4) + lane for w in (1, 2, 3)]
    return targets


def owner_sources(rank: int) -> list[int]:
    local = rank % R
    g, lane = local // 4, local % 4
    h = host_base(rank)
    b = opposite_base(rank)
    out = []
    for w in range(6):
        group = (g + 1 + w // 2) % 4
        host = h if w % 2 == 0 else b
        out.append(host + 4 * group + lane)
    return out


def role_tables() -> dict:
    """Return each core's primary data objects for the O04 coverage checks."""
    senders = {}
    for core in range(22, 37):
        w = core - 22
        local = [flat for flat in range(32) if flat % 15 == w]
        paired = [flat - 32 for flat in range(32, 64) if flat % 15 == w]
        senders[core] = (local, paired)
    local_outputs = {core: (core - 22) for core in range(22, 37)}
    local_outputs[37] = 15
    remote_outputs = {core: (core - 38) for core in range(38, 54)}
    local_meta = {core: (core - 38) for core in range(38, 54)}
    remote_meta = {core: core - 1 for core in range(1, 9)}
    remote_meta.update({core: 8 + core - 9 for core in range(9, 13)})
    remote_meta.update({16: 12, 18: 13, 20: 14, 55: 15})
    return {
        "senders": senders,
        "local_outputs": local_outputs,
        "remote_outputs": remote_outputs,
        "local_meta": local_meta,
        "remote_meta": remote_meta,
        "local_publishers": {core: core - 49 for core in range(49, 56)},
        "paired_publishers": {core: core - 9 for core in range(9, 16)},
        "owners": {core: core - 16 for core in range(16, 22)},
    }


def sample_offsets(sample: int) -> dict:
    if not 0 <= sample <= 112:
        raise ValueError("sample must be in [0,112]")
    return {
        "T": (16 << 20) + 67584 * sample,
        "V": (128 << 20) + 118272 * sample,
        "F": (256 << 20) + (32 << 20) * sample,
    }


def lifecycle_plan(correctness: int = 3, warmup: int = 10, measured: int = 100) -> list[dict]:
    if min(correctness, warmup, measured) < 0:
        raise ValueError("counts must be non-negative")
    total = correctness + warmup + measured
    if total > 113:
        raise ValueError("opt38 A supports at most 113 fresh samples per batch")
    plan = []
    for index in range(total):
        if index < correctness:
            phase = "correctness"
        elif index < correctness + warmup:
            phase = "warmup"
        else:
            phase = "formal"
        plan.append({"index": index, "phase": phase})
    return plan


def ub_policy_decision(reported, explicit_end: int, policy: str) -> dict:
    if policy not in ("strict", "reference"):
        raise ValueError("ub policy must be strict or reference")
    valid_number = isinstance(reported, int) and not isinstance(reported, bool) and reported > 0
    proven = bool(valid_number and reported >= explicit_end)
    strict_allowed = proven
    reference_allowed = valid_number
    if not valid_number:
        status = "UB_QUERY_INVALID"
    elif policy == "strict" and not strict_allowed:
        status = "UB_VALIDATION_PENDING"
    else:
        status = "OK"
    return {
        "reported_ub_bytes": reported,
        "launch_ub_bytes": reported if valid_number else 0,
        "explicit_ub_end": explicit_end,
        "policy": policy,
        "strict_allowed": strict_allowed,
        "reference_allowed": reference_allowed,
        "status": status,
    }


def clock_deadline_local(l0: int, r0: int, alpha_num: int, alpha_den: int, ref_deadline: int) -> int:
    """L(T) = L0 + ceil((T - R0) * alpha_den / alpha_num), integer only."""
    if alpha_num <= 0 or alpha_den <= 0:
        raise ValueError("invalid affine rate")
    delta = ref_deadline - r0
    return l0 + (delta * alpha_den + alpha_num - 1) // alpha_num if delta >= 0 else \
        l0 - ((-delta) * alpha_den // alpha_num)


def tail50_summary(durations_by_rank: dict[int, list[float]]) -> dict:
    if len(durations_by_rank) != P:
        raise ValueError("tail50 summary requires all 32 ranks")
    per_rank = {}
    pooled = []
    for rank in range(P):
        values = list(durations_by_rank[rank])
        if len(values) < 50:
            raise ValueError(f"rank {rank} has fewer than 50 formal samples")
        tail = values[50:100]
        per_rank[rank] = sum(tail) / len(tail)
        pooled.extend(tail)
    ordered = sorted(pooled)
    n = len(ordered)

    def percentile(p):
        index = max(0, min(n - 1, int(math.ceil(p * n)) - 1))
        return ordered[index]

    mean = sum(pooled) / n
    return {
        "samples": n,
        "mean_us": mean,
        "min_us": ordered[0],
        "max_us": ordered[-1],
        "p50_us": percentile(0.50),
        "p95_us": percentile(0.95),
        "p99_us": percentile(0.99),
        "per_rank_mean_us": per_rank,
        "difference_us": mean - HISTORICAL_MEAN_US,
        "relative_difference_pct": (mean - HISTORICAL_MEAN_US) / HISTORICAL_MEAN_US * 100.0,
    }


def parse_profile_events(events: list[dict], kernel_name: str = KERNEL_NAME,
                         expected: int = 100) -> dict:
    """Strictly select formal Dispatch device tasks from chrome-trace events.

    Events must carry a duration and a unit; unknown units are rejected rather
    than guessed. Duplicate or missing tasks fail the batch.
    """
    selected = []
    for event in events:
        name = event.get("name") or ""
        if kernel_name not in name:
            continue
        if event.get("cat") not in ("Kernel", "kernel", "NPU", "npu", None):
            continue
        duration = event.get("dur")
        if not isinstance(duration, (int, float)):
            raise ValueError(f"event {name} has no numeric duration")
        unit = event.get("dur_unit") or event.get("unit") or "us"
        if unit not in ("us", "ns"):
            raise ValueError(f"event {name} has unknown duration unit {unit!r}")
        value = float(duration)
        if unit == "ns":
            value /= 1000.0
        selected.append({"name": name, "us": value, "ts": event.get("ts"), "rank": event.get("rank")})
    if len(selected) != expected:
        raise ValueError(f"expected {expected} {kernel_name} tasks, found {len(selected)}")
    keys = [item["ts"] for item in selected if item["ts"] is not None]
    if len(keys) == len(selected) and len(set(keys)) != len(keys):
        raise ValueError("duplicate Dispatch task timestamps")
    return {"count": len(selected), "durations_us": [item["us"] for item in selected]}


def classify_profile_task(name: str) -> str | None:
    lowered = name.lower()
    if "clock_wait_table" in lowered:
        return "wait"
    if KERNEL_NAME in name:
        return "dispatch"
    if "expand" in lowered or "export" in lowered:
        return None
    if "exp" in lowered:
        return "exp"
    return None


def validate_profile_timeline(events: list[dict], ranks: list[int]) -> list[str]:
    """Validate one profiled batch per rank: 100 Exp, 100 wait, 100 Dispatch.

    Exp must finish before the first wait, every wait must end before its own
    Dispatch starts, and every Dispatch must end before the next wait starts.
    Events without a finite positive duration are rejected, never skipped.
    """
    errors = []
    groups = {rank: {"exp": [], "wait": [], "dispatch": []} for rank in ranks}
    for event in events:
        kind = classify_profile_task(str(event.get("name", "")))
        if kind is None:
            continue
        rank = event.get("rank")
        if rank not in groups:
            errors.append(f"unknown rank {rank} for task {event.get('name')!r}")
            continue
        start, duration = event.get("start_us"), event.get("duration_us")
        if start is None or duration is None:
            errors.append(f"{kind} on rank {rank} has no start/duration")
            continue
        try:
            value = float(duration)
            start = float(start)
        except (TypeError, ValueError):
            errors.append(f"{kind} on rank {rank} has non-numeric start/duration")
            continue
        if not math.isfinite(value) or value <= 0 or not math.isfinite(start):
            errors.append(f"{kind} on rank {rank} has invalid start/duration")
            continue
        groups[rank][kind].append((start, value))
    for rank in ranks:
        per_rank = groups[rank]
        counts = {kind: len(items) for kind, items in per_rank.items()}
        for kind, count in counts.items():
            if count != 100:
                errors.append(f"rank {rank}: {count} {kind} tasks, expected 100")
        if any(count != 100 for count in counts.values()):
            continue
        exps = sorted(per_rank["exp"])
        waits = sorted(per_rank["wait"])
        dispatches = sorted(per_rank["dispatch"])
        if max(start + duration for start, duration in exps) > waits[0][0]:
            errors.append(f"rank {rank}: Exp100 is not complete before the first wait")
        for index, (start, duration) in enumerate(waits):
            dispatch_start, dispatch_duration = dispatches[index]
            if start + duration > dispatch_start:
                errors.append(f"rank {rank}: wait {index} ends after its Dispatch starts")
            next_start = waits[index + 1][0] if index + 1 < len(waits) else math.inf
            if dispatch_start + dispatch_duration > next_start:
                errors.append(f"rank {rank}: Dispatch {index} ends after the next wait starts")
    return errors


def clock_model_rejection(model_age_secs: float, residual_ns, limit_ns, holdout_ok: bool,
                          age_limit_secs: float = MAX_MODEL_AGE_SECS) -> list[str]:
    """Reject a clock model before it can produce a formal deadline table."""
    errors = []
    if not math.isfinite(model_age_secs) or model_age_secs > age_limit_secs:
        errors.append(f"model age {model_age_secs}s exceeds {age_limit_secs}s")
    if residual_ns is None or limit_ns is None:
        errors.append("reanchor residual is unavailable")
    elif abs(residual_ns) > limit_ns:
        errors.append(f"reanchor residual {residual_ns} exceeds {limit_ns}")
    if not holdout_ok:
        errors.append("holdout prediction was rejected")
    return errors


def formal_gate(prepared: bool, waits: int, dispatches: int, outputs_all: bool,
                skipped: bool = False, exception: str | None = None) -> dict:
    """Three-state formal gate: PASSED only with complete prepared evidence."""
    if exception:
        return {"status": "EXCEPTION", "detail": exception}
    if skipped:
        return {"status": "FORMAL_GATE_FAILED", "detail": "clock wait skipped"}
    if not prepared:
        return {"status": "FORMAL_GATE_FAILED", "detail": "prepared evidence missing"}
    if waits != 100:
        return {"status": "FORMAL_GATE_FAILED", "detail": f"waits={waits}"}
    if dispatches != 100:
        return {"status": "FORMAL_GATE_FAILED", "detail": f"dispatches={dispatches}"}
    if not outputs_all:
        return {"status": "OUTPUT_FAILURE", "detail": "113-sample verification failed"}
    return {"status": "PASSED", "detail": ""}


def validate_wait_records(records, deadlines, tag: int, cores: int = 56,
                          max_late_ns: int = MAX_RELEASE_LATE_NS) -> list[str]:
    """Validate int64[100][cores][16] records: the four leading words are
    enter, release, batch and core; every core must enter before its deadline,
    release at or after it, and release no later than the admitted bound."""
    errors = []
    if len(records) != len(deadlines):
        return ["deadline/record count mismatch"]
    for iteration, slots in enumerate(records):
        if len(slots) != cores:
            errors.append(f"iteration {iteration}: core count {len(slots)}")
            continue
        deadline = deadlines[iteration]
        for core, slot in enumerate(slots):
            enter, release, batch, owner = int(slot[0]), int(slot[1]), int(slot[2]), int(slot[3])
            if batch != tag:
                errors.append(f"{iteration}/{core}: batch {batch} != {tag}")
            if owner != core:
                errors.append(f"{iteration}/{core}: owner {owner}")
            if enter <= 0:
                errors.append(f"{iteration}/{core}: enter {enter} <= 0")
            if release < enter:
                errors.append(f"{iteration}/{core}: release {release} < enter {enter}")
            if enter >= deadline:
                errors.append(f"{iteration}/{core}: late enter {enter} >= {deadline}")
            if release < deadline:
                errors.append(f"{iteration}/{core}: early release {release} < {deadline}")
            if release - deadline > max_late_ns:
                errors.append(f"{iteration}/{core}: late release {release - deadline} > {max_late_ns} ns")
    return errors


def stop_exchange(ok_by_rank: dict[int, bool]) -> dict:
    """All-rank stop handshake: any stop makes every rank stop; none is pass."""
    stopped = [rank for rank, ok in ok_by_rank.items() if not ok]
    return {
        "stopped": bool(stopped),
        "stopped_ranks": stopped,
        "status": "STOP" if stopped else "PASS",
    }


REQUIRED_EVIDENCE = (
    "outputs_checked", "payload_checked", "tables_checked", "totals_checked",
    "mirror_checked", "paired_dense_checked", "all_113_outputs_checked",
    "consumption_checked", "wait_records_checked", "direct100_sequence_checked",
    "exp100_checked", "clock_model_checked",
)


def evidence_missing(evidence: dict) -> list[str]:
    return [name for name in REQUIRED_EVIDENCE if not evidence.get(name, False)]


def error_state(outputs_ok: bool, chain_ok: bool, runtime_ok: bool = True) -> str:
    if not runtime_ok:
        return "RUNTIME_FAILURE"
    if not outputs_ok:
        return "OUTPUT_FAILURE"
    if not chain_ok:
        return "CONSUMPTION_FAILURE"
    return "OK"


def inclusive_scan_reference(values: list[int]) -> list[int]:
    total = 0
    out = []
    for value in values:
        total += value
        out.append(total)
    return out


def prefix_reference(counts_by_source: list[list[int]], source: int) -> dict:
    totals = [sum(counts_by_source[s][a] for s in range(32)) for a in range(12)]
    before = [sum(counts_by_source[s][a] for s in range(source)) for a in range(12)]
    base = [sum(totals[:a]) for a in range(12)]
    return {"total": totals, "before": before, "base": base}


def group_reference(ids: list[int], source: int) -> dict:
    masks, counts, first = [], [], []
    for token in range(32):
        remote = [k for k in range(8)
                  if (ids[token * 8 + k] // 12) // 16 != source // 16]
        masks.append(sum(1 << k for k in remote))
        counts.append(len(remote))
        first.append(remote[0] if len(remote) > 1 else 0)
    return {"masks": masks, "counts": counts, "firstK": first}


def route_q_reference(ids: list[int]) -> list[int]:
    """Exact occurrence index for every route of one source (general definition)."""
    seen = {}
    out = []
    for expert in ids:
        q = seen.get(expert, 0)
        out.append(q)
        seen[expert] = q + 1
    return out


def compact_positions(ids: list[int], lo: int, hi: int) -> list[int]:
    """Stable flatten positions selected by [lo, hi), in original order."""
    return [index for index, expert in enumerate(ids) if lo <= expert < hi]


UB_REGIONS_SENDER = {
    "ids": (0, 1024),
    "weights": (1024, 2048),
    "frames": (2048, 14336),
    "sender_ids": (16384, 17408),
    "witness": (32768, 36864),
    "counts": (40960, 43008),
    "prefix_total": (45056, 45184),
    "base": (49152, 49216),
    "packed": (49280, 49344),
    "totals": (49408, 49504),
    "selected": (50176, 51200),
    "lengths": (51200, 51328),
    "count_record": (51456, 51520),
    "jobs": (51840, 53888),
    "identities": (54016, 62208),
    "packets": (65536, 196608),
    "local_type": (196608, 204800),
    "local_dest": (204800, 212992),
    "local_relay": (212992, 237568),
    "local_hist": (237568, 237632),
    "local_packed": (237632, 237696),
    "local_rows": (237696, 237760),
}

UB_REGIONS_META = {
    "ids_weights": (0, 2048),
    "seen": (6144, 6208),
    "selected": (8192, 9216),
    "lengths": (9216, 9344),
    "rows": (12288, 12352),
    "hist_acc": (12288, 12544),
    "hist_dense": (12544, 13312),
    "quiet": (24576, 24704),
    "packed": (32768, 32832),
    "counts": (40960, 43008),
    "type": (49152, 86016),
    "dest": (86016, 122880),
    "relay": (122880, 147456),
}


def regions_disjoint(regions: dict[str, tuple[int, int]]) -> list[str]:
    names = sorted(regions, key=lambda name: regions[name][0])
    overlaps = []
    for i in range(1, len(names)):
        left = regions[names[i - 1]]
        right = regions[names[i]]
        if right[0] < left[1]:
            overlaps.append(f"{names[i - 1]}:{left} overlaps {names[i]}:{right}")
    return overlaps


def load_events(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    if isinstance(data, dict):
        data = data.get("traceEvents", [])
    if not isinstance(data, list):
        raise ValueError("profile must contain a traceEvents list")
    return data
