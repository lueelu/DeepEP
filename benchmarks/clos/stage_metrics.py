"""CPU-only V1/V2 bandwidth accounting; decimal GB, never wire bytes."""

import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

L2_CACHE_FLUSH_BYTES = 256_000_000
L2_FLUSH_RANGE = "deepep_benchmark_l2_flush"
PROFILE_SAMPLE_RANGE = "deepep_benchmark_sample/"
PROFILE_GUARD_ITERS = 2


class ProfileSamples:
    """Device event boundaries, linked to explicit sample IDs by profiler flows.

    Keep events alive until export finishes. Host annotation timestamps must
    never be used as device execution boundaries (their clocks can differ).
    """

    def __init__(self, torch):
        self.torch = torch
        self.events = []

    def __call__(self, sample, invoke):
        def mark(edge):
            event = self.torch.npu.Event()
            self.events.append(event)
            with self.torch.autograd.profiler.record_function(f"{PROFILE_SAMPLE_RANGE}{sample}/{edge}"):
                event.record()

        mark("start")
        invoke()  # includes the public API's completion wait on the caller stream
        mark("end")


class L2CacheFlush:
    def __init__(self, torch, buffer, enabled):
        self.torch = torch
        self.buffer = buffer
        self.enabled = enabled
        if enabled:
            self.stream = torch.npu.Stream()
            with torch.npu.stream(self.stream):
                self.cache = torch.empty(L2_CACHE_FLUSH_BYTES // 4, dtype=torch.int32, device="npu")

    def __call__(self):
        if not self.enabled:
            return
        # Finish the preceding invocation before eviction. The host wait also
        # separates calls; the parser identifies zero_ using profiler flows,
        # not by treating this Host annotation as a device execution interval.
        self.stream.wait_stream(self.torch.npu.current_stream())
        self.stream.wait_stream(self.buffer.get_comm_stream())
        self.stream.synchronize()
        with self.torch.autograd.profiler.record_function(L2_FLUSH_RANGE):
            with self.torch.npu.stream(self.stream):
                self.cache.zero_()
            self.stream.synchronize()


def prepare_v2_sample(buffer, flush_cache):
    """Finish eviction, then rendezvous on the Buffer's existing stream.

    L2CacheFlush completes eviction before returning. The blocking device
    barrier orders both caller/communication streams before sample markers;
    runtime.barrier() instead creates and destroys an ACL stream per call.
    """
    flush_cache()
    buffer.barrier(use_comm_stream=True, with_cpu_sync=True)


STAGES = {
    "dispatch_layout_kernel": "layout",
    "dispatch_layout_simt_kernel": "layout",
    "notify_dispatch_kernel": "notify",
    "cached_notify_dispatch_kernel": "notify",
    "cached_notify_combine_kernel": "notify",
    "direct_dispatch_udma_kernel": "comm",
    "direct_combine_udma_comm_kernel": "comm",
    "direct_combine_udma_comm_indexed_kernel": "comm",
    "direct_combine_udma_early_kernel": "early_submit",
    "direct_combine_udma_remaining_kernel": "comm",
    "direct_combine_udma_reduce_kernel": "reduce",
    "direct_combine_udma_reduce_indexed_kernel": "reduce",
    "direct_combine_udma_kernel": "fused_combine",
    "direct_combine_udma_indexed_kernel": "fused_combine",
    "permute_kernel": "permute",
    "unpermute_kernel": "unpermute",
}
LIMITS = [
    "New captures use two guard iterations on each side and fixed sample IDs linked to caller-stream "
    "device events. Guards and event markers are excluded from kernel timing. Missing measured stages "
    "remain errors. Legacy captures retain strict whole-window validation.",
    "official_logical_bytes follows the DeepEP-Ascend test numerator: all rank-deduplicated receive "
    "rows including self; dispatch/cached use x+scales+full top-k indices/weights, combine uses BF16 x only. "
    "This is logical accounting, not actual wire bytes. Matching the numerator does not match timing boundaries.",
    "Remote application bytes exclude self, count rank-deduplicated payload and actual field writes. "
    "They are not NIC/wire bytes: packet headers, ACK/retries and SHMEM collective control traffic are unmeasured.",
    "comm_us is the complete communication kernel, including local work, synchronization, "
    "metadata and (dispatch) GM output copy; it is not an isolated NIC transfer timer.",
    "device_sum_us sums all API device kernels. device_span_us includes gaps between those kernels; "
    "caller_us is measured separately without profiler and includes host submission/event waits.",
    "combine_stage_us = unpermute_us + comm_us; excludes notify and final reduce. "
    "It is reported separately from comm_us and full API time.",
    "For early single-source combine, comm_us is early_submit_us + late_comm_us. "
    "The NIC can progress during unpermute; comm_us alone is not the full transfer interval. "
    "Use combine_stage_us for unpermute plus communication, or combine_stage_span_us including kernel gaps.",
    "Algorithm bytes = T*K*H*element_bytes, including invalid top-k slots. "
    "valid_algorithm_bytes excludes invalid slots. Combine payload is always BF16.",
    "L2 eviction mode is recorded in flush_l2_cache/l2_flush_bytes. When enabled, eviction precedes "
    "each full API call and is excluded from all API timing fields; internal stages are not flushed. "
    "This is cache eviction by memory writes, not a hardware invalidation guarantee. "
    "Repeated fixed routing/input, caller allocation, independent GM outputs. "
    "A bandwidth comparison also requires matching routing, caching, hardware and library versions.",
]
V1_LIMITS = [s for s in LIMITS if not s.startswith("For early single-source")] + [
    "V1 uses public Buffer APIs: fresh dispatch includes get_dispatch_layout; expanded "
    "dispatch adds Buffer.permute; expanded combine adds unweighted Buffer.unpermute. "
    "Top-k weights are returned metadata (expanded_values), not payload multipliers.",
    "V1 communication bandwidth uses comm_us. combine_with_reduce_us adds unpermute, "
    "communication and reduction, excluding notify. For legacy fused captures the "
    "combined kernel is reported in fused_combine_us and the separate timers are unavailable.",
]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def file_identity(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return dict(path=str(path.resolve()), size=path.stat().st_size, sha256=h.hexdigest())


def route_counts(routes_by_rank, experts_per_rank):
    """Independent directed matrices: [source][destination], before device use."""
    world = len(routes_by_rank)
    rows, slots, valid = [], [], []
    for routes in routes_by_rank:
        counts, selections, valid_slots = [0] * world, [0] * world, 0
        for token in routes:
            peers = set()
            for expert in token:
                if expert == -1:
                    continue
                if not 0 <= expert < world * experts_per_rank:
                    raise ValueError(f"invalid expert {expert}")
                peer = expert // experts_per_rank
                selections[peer] += 1
                valid_slots += 1
                peers.add(peer)
            for peer in peers:
                counts[peer] += 1
        rows.append(counts)
        slots.append(selections)
        valid.append(valid_slots)
    return dict(rows=rows, slots=slots, valid_slots=valid)


BANDWIDTH_OPERATORS = (
    "dispatch",
    "cached-dispatch",
    "cached-dispatch-weighted",
    "combine_unweighted",
    "combine_weighted",
)


def byte_ledger(counts, rank, *, tokens, hidden, topk, dtype, idx_bytes, op, channel_metadata=False):
    """Matches peer sender WQE lengths and sparse SIMT stores, not padded HBM strides."""
    if dtype not in ("bf16", "fp8") or idx_bytes not in (4, 8):
        raise ValueError("unsupported byte-accounting contract")
    if op not in BANDWIDTH_OPERATORS:
        raise ValueError(op)
    world = len(counts["rows"])
    combine = op.startswith("combine")
    tx = [counts["rows"][p][rank] for p in range(world)] if combine else counts["rows"][rank]
    rx = counts["rows"][rank] if combine else [counts["rows"][p][rank] for p in range(world)]
    remote_rows = sum(tx) - tx[rank]
    element_bytes = 2 if combine or dtype == "bf16" else 1
    payload = remote_rows * hidden * element_bytes
    scales = remote_rows * ((hidden + 127) // 128) * 4 if not combine and dtype == "fp8" else 0
    fresh = op == "dispatch"
    remote_slots = sum(counts["slots"][rank]) - counts["slots"][rank][rank]
    # The channel sender transfers full K-wide rows even when the cached
    # caller omits the receive index output (the destination is then SHMEM).
    # Sparse SIMT scatter writes only the slots owned by each remote rank.
    metadata_slots = remote_rows * topk if channel_metadata else remote_slots
    send_routes = fresh or op == "cached-dispatch-weighted"
    src = remote_rows * 4 if fresh else 0
    idx = metadata_slots * idx_bytes if send_routes else 0
    weights = remote_rows * topk * 4 if op == "combine_weighted" else metadata_slots * 4 if send_routes else 0
    # Peer scheduling publishes one uint64 SO marker per non-self peer, even if empty.
    markers = (world - 1) * 8
    # DeepEP-Ascend tests/ep/test_ep.py uses handle num_recv_tokens INCLUDING self.
    # Cached dispatch deliberately keeps the same logical numerator as fresh,
    # including for the payload-only cached measurement.
    logical_rows = sum(counts["rows"][p][rank] for p in range(world))
    logical_row_size = (
        hidden * 2
        if combine
        else hidden * element_bytes + (((hidden + 127) // 128) * 4 if dtype == "fp8" else 0) + topk * (idx_bytes + 4)
    )
    return dict(
        remote_tx_rows=remote_rows,
        remote_rx_rows=sum(rx) - rx[rank],
        self_rows=tx[rank],
        remote_x_bytes=payload,
        remote_scale_bytes=scales,
        remote_src_idx_bytes=src,
        remote_topk_idx_bytes=idx,
        remote_weight_bytes=weights,
        remote_so_bytes=markers,
        remote_payload_bytes=payload + scales,
        remote_application_bytes=payload + scales + src + idx + weights + markers,
        official_logical_rows=logical_rows,
        official_logical_bytes_per_row=logical_row_size,
        official_logical_bytes=logical_rows * logical_row_size,
        algorithm_bytes=tokens * topk * hidden * element_bytes,
        valid_algorithm_bytes=counts["valid_slots"][rank] * hidden * element_bytes,
        wire_bytes=None,
    )


def _profile_events(trace):
    if isinstance(trace, list):
        return trace
    events = json.loads(Path(trace).read_text(encoding="utf-8"), parse_float=Decimal)
    if isinstance(events, dict):
        events = events.get("traceEvents", [])
    # CANN can mirror record_function ranges onto runtime and device tracks.
    # When a Host track exists, only its annotations identify calls.
    if any(e.get("cat") == "cpu_op" and e.get("name", "").startswith(PROFILE_SAMPLE_RANGE) for e in events):
        return [
            e
            for e in events
            if e.get("cat") == "cpu_op"
            or not (e.get("name") == L2_FLUSH_RANGE or e.get("name", "").startswith(PROFILE_SAMPLE_RANGE))
        ]
    return events


def select_profile_samples(
    rows, trace, iterations, device, *, allow_shmem_barrier=False, allow_elastic_barrier=False, allow_v1_barrier=False
):
    """Select fixed IDs 0..N-1 using caller-stream device events, not row count.

    Guards may be clipped by capture boundaries. A missing marker/kernel in a
    measured sample is still an error; never independently shift rank samples.
    """
    events = _profile_events(trace)
    annotations, starts, ends, tasks = {}, [], {}, {}
    for event in events:
        name, phase = event.get("name", ""), event.get("ph")
        if phase == "X" and name.startswith(PROFILE_SAMPLE_RANGE):
            try:
                sample, edge = name[len(PROFILE_SAMPLE_RANGE) :].split("/")
                sample = int(sample)
            except ValueError as exc:
                raise ValueError("invalid profile sample marker") from exc
            if edge not in ("start", "end"):
                raise ValueError("invalid profile sample edge")
            if not -PROFILE_GUARD_ITERS <= sample < iterations + PROFILE_GUARD_ITERS:
                raise ValueError("profile sample ID out of range")
            if 0 <= sample < iterations:
                key = (sample, edge)
                if key in annotations:
                    raise ValueError("duplicate profile sample marker")
                annotations[key] = event
        if phase == "X":
            tasks.setdefault((event.get("pid"), event.get("tid"), Decimal(str(event["ts"]))), []).append(event)
        if name == "torch_to_npu":
            key = (event.get("cat"), str(event.get("id")))
            if phase == "s":
                starts.append((key, event))
            elif phase == "f":
                ends.setdefault(key, []).append(event)
    expected = {(i, edge) for i in range(iterations) for edge in ("start", "end")}
    if set(annotations) != expected:
        raise ValueError("missing profile sample markers; refusing to shift samples")
    points = {}
    for key, annotation in annotations.items():
        begin = Decimal(str(annotation["ts"]))
        duration = Decimal(str(annotation["dur"]))
        if not begin.is_finite() or not duration.is_finite() or duration <= 0:
            raise ValueError("invalid sample annotation time")
        links = [
            flow
            for flow, source in starts
            if source.get("pid") == annotation.get("pid")
            and source.get("tid") == annotation.get("tid")
            and begin <= Decimal(str(source["ts"])) < begin + duration
        ]
        if len(links) != 1 or len(ends.get(links[0], [])) != 1:
            raise ValueError(f"missing/ambiguous profile sample event flow: {key}")
        target = ends[links[0]][0]
        timestamp = Decimal(str(target["ts"]))
        linked = tasks.get((target.get("pid"), target.get("tid"), timestamp), [])
        records = [e for e in linked if e.get("name") == "EVENT RECORD"]
        if len(records) != 1 or not timestamp.is_finite():
            raise ValueError(f"profile sample marker is not a device EVENT RECORD: {key}")
        points[key] = (timestamp, target.get("pid"), target.get("tid"))
    intervals, host_ranges = [], []
    for i in range(iterations):
        a, b = points[i, "start"], points[i, "end"]
        if a[1:] != b[1:] or (i and a[1:] != points[0, "start"][1:]) or a[0] >= b[0]:
            raise ValueError("invalid profile sample device interval/stream")
        if intervals and intervals[-1][1] > a[0]:
            raise ValueError("overlapping profile samples")
        intervals.append((a[0], b[0]))
        first, last = annotations[i, "start"], annotations[i, "end"]
        if (first.get("pid"), first.get("tid")) != (last.get("pid"), last.get("tid")):
            raise ValueError("profile sample Host thread changed")
        host_ranges.append(
            (
                Decimal(str(first["ts"])),
                Decimal(str(last["ts"])) + Decimal(str(last["dur"])),
                first.get("pid"),
                first.get("tid"),
            )
        )
    selected = []
    for row in rows:
        begin, duration = Decimal(row["Start Time(us)"].strip()), Decimal(row["Duration(us)"])
        if not begin.is_finite() or not duration.is_finite() or duration <= 0:
            raise ValueError("invalid kernel timestamp/duration")
        overlap = [i for i, (a, b) in enumerate(intervals) if begin < b and begin + duration > a]
        if not overlap:
            if begin < intervals[0][0] or begin >= intervals[-1][1]:
                continue  # explicitly outside the fixed measured interval
            # Only benchmark alignment in a gap is excluded. The same kernel
            # names can appear in actual API work within a measured sample.
            name = row["Name"]
            one_block = str(row.get("Block Num", "")).strip() == "1"
            if (
                (
                    (allow_shmem_barrier and name == "_Z24barrier_on_stream_kernelim")
                    or (allow_elastic_barrier and name == "cached_notify_combine_kernel" and one_block)
                    or (
                        (allow_v1_barrier or allow_elastic_barrier)
                        and name == "deepep_instance_sync_kernel"
                        and one_block
                    )
                )
                and str(row["Device_id"]).strip() == str(device)
                and str(row["Step Id"]).strip() == "1"
            ):
                continue
            raise ValueError("unassigned kernel between measured samples")
        if len(overlap) != 1:
            raise ValueError("kernel spans profile samples")
        a, b = intervals[overlap[0]]
        if begin < a or begin + duration > b or str(row["Device_id"]).strip() != str(device):
            raise ValueError("kernel crosses sample boundary or has wrong device")
        selected.append(row)
    return selected, intervals, host_ranges, len(rows) - len(selected)


def split_cache_flush(rows, trace, iterations, device, *, sample_host_ranges=None, before_samples=False):
    """Follow torch_to_npu flows from annotated Host calls to device kernels.

    Host annotations are not device execution intervals. Match flow endpoints
    to trace tasks, then use device-side name/start time to identify CSV rows.
    An API's own zero_ is retained even when it has the same kernel name.
    """
    events = _profile_events(trace)
    annotations = []
    tasks, flow_starts, flow_ends = {}, [], {}
    for event in events:
        if event.get("name") == L2_FLUSH_RANGE and event.get("ph") == "X":
            start, duration = Decimal(str(event["ts"])), Decimal(str(event["dur"]))
            if not start.is_finite() or not duration.is_finite() or duration <= 0:
                raise ValueError("invalid L2 flush annotation timestamp")
            entry = (start, start + duration, event.get("pid"), event.get("tid"))
            if (
                before_samples
                or sample_host_ranges is None
                or any(
                    pid == entry[2] and tid == entry[3] and a <= start and start + duration <= b
                    for a, b, pid, tid in sample_host_ranges
                )
            ):
                annotations.append(entry)
        if event.get("ph") == "X":
            key = (event.get("pid"), event.get("tid"), Decimal(str(event["ts"])))
            tasks.setdefault(key, []).append(event)
        if event.get("name") == "torch_to_npu":
            key = (event.get("cat"), str(event.get("id")))
            if event.get("ph") == "s":
                flow_starts.append((key, event))
            elif event.get("ph") == "f":
                flow_ends.setdefault(key, []).append(event)
    annotations.sort(key=lambda a: a[0])
    if before_samples:
        if sample_host_ranges is None:
            raise ValueError("pre-sample L2 flush requires sample markers")
        ends = [
            e
            for e in events
            if e.get("ph") == "X" and e.get("name", "").startswith(PROFILE_SAMPLE_RANGE) and e["name"].endswith("/end")
        ]
        selected = []
        for i, (start, _, pid, tid) in enumerate(sample_host_ranges):
            previous_ends = [
                Decimal(str(event["ts"])) + Decimal(str(event["dur"]))
                for event in ends
                if (event.get("pid"), event.get("tid")) == (pid, tid)
                and Decimal(str(event["ts"])) + Decimal(str(event["dur"])) <= start
            ]
            lower = max(previous_ends, default=Decimal("-Infinity"))
            candidates = [
                entry
                for entry in annotations
                if entry[2:] == (pid, tid)
                and entry[1] <= start
                and entry[0] >= lower
                and (i == 0 or entry[0] >= sample_host_ranges[i - 1][1])
            ]
            # Warmup/guard flushes may precede sample zero. Later samples must
            # have exactly one flush since the preceding measured call ended.
            if not candidates or (i > 0 and len(candidates) != 1):
                raise ValueError("missing/ambiguous pre-sample L2 flush")
            selected.append(candidates[-1])
        annotations = selected
    if len(annotations) != iterations or any(a[1] > b[0] for a, b in zip(annotations, annotations[1:])):
        raise ValueError("expected one nonoverlapping L2 flush annotation per iteration; check profiler trace export")

    row_indices = {}
    for index, row in enumerate(rows):
        start, duration = Decimal(row["Start Time(us)"].strip()), Decimal(row["Duration(us)"])
        if not start.is_finite() or not duration.is_finite() or duration <= 0:
            raise ValueError("invalid kernel timestamp/duration")
        row_indices.setdefault((row["Name"], start), []).append(index)

    ownership = {}
    for key, source in flow_starts:
        source_time = Decimal(str(source["ts"]))
        owners = [
            i
            for i, (a, b, pid, tid) in enumerate(annotations)
            if source.get("pid") == pid and source.get("tid") == tid and a <= source_time < b
        ]
        if not owners:
            continue
        destinations = flow_ends.get(key, [])
        if len(owners) != 1 or len(destinations) != 1:
            raise ValueError(f"missing/ambiguous L2 torch_to_npu flow: {key}")
        destination = destinations[0]
        device_start = Decimal(str(destination["ts"]))
        linked = tasks.get((destination.get("pid"), destination.get("tid"), device_start), [])
        if not linked:
            raise ValueError(f"L2 flow endpoint has no device task: {key}")
        for task in linked:
            matches = row_indices.get((task["name"], device_start), [])
            if not matches:
                if str(task.get("args", {}).get("Task Type", "")).startswith("KERNEL"):
                    raise ValueError(f"L2 device kernel missing from CSV: {task['name']} at {device_start}")
                continue  # e.g. EVENT RECORD; not a kernel_details entry
            if len(matches) != 1:
                raise ValueError("ambiguous L2 kernel CSV identity")
            index = matches[0]
            if rows[index]["Name"] in STAGES:
                raise ValueError("L2 flush flow points to an API stage")
            if index in ownership and ownership[index] != owners[0]:
                raise ValueError("device kernel belongs to multiple L2 flush calls")
            ownership[index] = owners[0]

    kept, excluded = [], [[] for _ in annotations]
    for index, row in enumerate(rows):
        if index not in ownership:
            kept.append(row)
            continue
        if str(row["Device_id"]).strip() != str(device) or str(row["Step Id"]).strip() != "1":
            raise ValueError("unexpected device or step in L2 flush")
        excluded[ownership[index]].append(
            dict(name=row["Name"], start_us=row["Start Time(us)"].strip(), duration_us=row["Duration(us)"])
        )
    if any(not group for group in excluded):
        raise ValueError("L2 flush has no linked device kernels; check torch_to_npu flows in trace export")
    # Sample boundaries must also use device timestamps, never Host ranges.
    intervals = [
        (
            min(Decimal(r["start_us"]) for r in group),
            max(Decimal(r["start_us"]) + Decimal(r["duration_us"]) for r in group),
        )
        for group in excluded
    ]
    return kept, intervals, excluded


def parse_profile(
    root,
    op,
    expanded,
    iterations,
    device,
    aiv,
    *,
    api="v2",
    flush_l2_cache=False,
    sample_markers=False,
    all_rank_sync_each_iteration=False,
    notify_aiv=0,
    permute_aiv=0,
    unpermute_aiv=0,
    combine_aiv=None,
    reduce_aiv=0,
):
    """A list of ops denotes equal consecutive blocks with their own guards."""
    if api not in ("v1", "v2") or iterations <= 0:
        raise ValueError("invalid API or iteration count")
    grouped = isinstance(op, (list, tuple))
    ops = list(op) if grouped else [op]
    if grouped and (not ops or not sample_markers):
        raise ValueError("grouped profiles require operators and explicit sample IDs")
    guard = PROFILE_GUARD_ITERS if grouped else 0
    measured = iterations
    iterations = len(ops) * (measured + 2 * guard)
    root = Path(root)
    csvs = list(root.rglob("kernel_details.csv"))
    traces = list(root.rglob("trace_view.json"))
    infos = list(root.rglob("profiler_info*.json"))
    if len(csvs) != 1 or len(traces) != 1 or len(infos) != 1:
        raise ValueError(f"{root}: expected one kernel CSV, trace and profiler_info")
    artifacts = [file_identity(p) for p in csvs + traces + infos]
    if any(p["size"] == 0 for p in artifacts):
        raise ValueError("empty profiler artifact")
    with csvs[0].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda r: Decimal(r["Start Time(us)"].strip()))
    sample_intervals, sample_host_ranges, discarded = [], None, 0
    flush_intervals, flush_kernels = [], []
    trace = _profile_events(traces[0]) if sample_markers or flush_l2_cache else None
    if all_rank_sync_each_iteration and not sample_markers:
        raise ValueError("all-rank pre-sample synchronization requires sample markers")
    if all_rank_sync_each_iteration and flush_l2_cache:
        # Both APIs evict before the blocking rank rendezvous and start
        # marker. Identify those flushes by Host flows before selecting kernels.
        _, _, host_ranges, _ = select_profile_samples([], trace, iterations, device)
        rows, flush_intervals, flush_kernels = split_cache_flush(
            rows, trace, iterations, device, sample_host_ranges=host_ranges, before_samples=True
        )
    if sample_markers:
        has_combine = any(key.startswith("combine") for key in ops)
        rows, sample_intervals, sample_host_ranges, discarded = select_profile_samples(
            rows,
            trace,
            iterations,
            device,
            allow_shmem_barrier=has_combine or all_rank_sync_each_iteration,
            allow_elastic_barrier=all_rank_sync_each_iteration,
            allow_v1_barrier=api == "v1" and has_combine,
        )
    if flush_l2_cache and not all_rank_sync_each_iteration:
        rows, flush_intervals, flush_kernels = split_cache_flush(
            rows, trace, iterations, device, sample_host_ranges=sample_host_ranges
        )
    results = []
    for index, operation in enumerate(ops):
        start = index * (measured + 2 * guard) + guard
        span = slice(start, start + measured)
        intervals = sample_intervals[span]
        block = rows
        if grouped:
            block = [r for r in rows if intervals[0][0] <= Decimal(r["Start Time(us)"].strip()) < intervals[-1][1]]
        results.append(
            _validate_block(
                root,
                operation,
                expanded,
                measured,
                device,
                aiv,
                api,
                notify_aiv,
                permute_aiv,
                unpermute_aiv,
                combine_aiv,
                reduce_aiv,
                block,
                artifacts,
                intervals,
                flush_intervals[span],
                flush_kernels[span],
                discarded,
                all_rank_sync_each_iteration,
            )
        )
        if grouped:
            results[-1]["sampling"]["capture_sample_offset"] = start
    return results if grouped else results[0]


def _validate_block(
    root,
    op,
    expanded,
    iterations,
    device,
    aiv,
    api,
    notify_aiv,
    permute_aiv,
    unpermute_aiv,
    combine_aiv,
    reduce_aiv,
    rows,
    artifacts,
    sample_intervals,
    flush_intervals,
    flush_kernels,
    discarded,
    all_rank_sync_each_iteration,
):
    sample_markers = bool(sample_intervals)
    flush_l2_cache = bool(flush_intervals)
    combine = op.startswith("combine")
    counts = Counter(r["Name"] for r in rows)
    # Pre-split V1 bundles have no combine_aiv field. Never silently accept
    # a stale fused binary from a new run, even when stage counts are equal.
    fused = (
        api == "v1"
        and combine
        and bool(counts["direct_combine_udma_kernel"] or counts["direct_combine_udma_indexed_kernel"])
    )
    if fused and (combine_aiv is not None or reduce_aiv):
        raise ValueError("expected separate V1 communication and reduction kernels")
    comm_aiv = (combine_aiv or aiv) if combine else aiv
    layout = "dispatch_layout_simt_kernel" if counts["dispatch_layout_simt_kernel"] else "dispatch_layout_kernel"
    if api == "v1" and op == "dispatch" and all_rank_sync_each_iteration and not counts["dispatch_layout_simt_kernel"]:
        raise ValueError("expected SIMT layout in current V1 captures")
    early = bool(counts["direct_combine_udma_early_kernel"] or counts["direct_combine_udma_remaining_kernel"])
    if early and not (combine and expanded and api == "v2"):
        raise ValueError("early single-source stages require expanded combine")
    # Token scheduling uses separate indexed binaries. Preserve the real
    # profiler names and reject a mixed compact/indexed pair.
    indexed = counts["direct_combine_udma_comm_indexed_kernel"] or (
        early and counts["direct_combine_udma_reduce_indexed_kernel"]
    )
    comm = "direct_combine_udma_comm_indexed_kernel" if indexed else "direct_combine_udma_comm_kernel"
    reduce = "direct_combine_udma_reduce_indexed_kernel" if indexed else "direct_combine_udma_reduce_kernel"
    main = ("direct_combine_udma_remaining_kernel" if early else comm) if combine else "direct_dispatch_udma_kernel"
    if fused:
        main = (
            "direct_combine_udma_indexed_kernel"
            if counts["direct_combine_udma_indexed_kernel"]
            else "direct_combine_udma_kernel"
        )
    required = [main]
    # Current benchmarks always enable the separate combine entry rendezvous.
    combine_notify = ["cached_notify_combine_kernel"] if combine else []
    required += (
        combine_notify + ([] if fused else [reduce])
        if combine
        else [layout, "notify_dispatch_kernel"]
        if op == "dispatch"
        else ["cached_notify_dispatch_kernel"]
    )
    if expanded:
        required.append("unpermute_kernel" if combine else "permute_kernel")
    if early:
        required.append("direct_combine_udma_early_kernel")
        if counts[comm]:
            raise ValueError("mixed serial and early communication stages")
    if any(counts[n] != iterations for n in required):
        raise ValueError(f"{root}: unexpected kernel counts {counts}; required {required}")
    if any(name in STAGES and name not in required for name in counts):
        raise ValueError(f"unexpected known stage for {api}/{op}: {counts}")
    forbidden = (
        ["permute_kernel", "dispatch_layout_kernel", "notify_dispatch_kernel"]
        if combine
        else ["unpermute_kernel", "direct_combine_udma_reduce_kernel"]
    )
    forbidden += (
        [
            "direct_combine_udma_comm_kernel",
            "direct_combine_udma_reduce_kernel",
            "direct_combine_udma_early_kernel",
            "direct_combine_udma_remaining_kernel",
        ]
        if fused
        else ["direct_combine_udma_kernel", "direct_combine_udma_indexed_kernel"]
    )
    if not expanded:
        forbidden += ["unpermute_kernel", "permute_kernel"]
    if op.startswith("cached-dispatch"):
        forbidden += ["dispatch_layout_kernel", "notify_dispatch_kernel"]
    if any(counts[n] for n in forbidden):
        raise ValueError(f"unexpected stages: {counts}")
    if not rows or len(rows) % iterations:
        raise ValueError("incomplete profiler iteration")
    width = len(rows) // iterations
    sequence = [r["Name"] for r in rows[:width]]
    if any([r["Name"] for r in rows[i * width : (i + 1) * width]] != sequence for i in range(iterations)):
        raise ValueError("kernel sequence changed between iterations; cannot assign samples")
    if combine and not fused and sequence.index(main) >= sequence.index(reduce):
        raise ValueError("reduce precedes communication")
    if expanded and (
        (combine and sequence.index("unpermute_kernel") >= sequence.index(main))
        or (not combine and sequence.index(main) >= sequence.index("permute_kernel"))
    ):
        raise ValueError("local stage order mismatch")
    if early and not (
        sequence.index("cached_notify_combine_kernel")
        < sequence.index("direct_combine_udma_early_kernel")
        < sequence.index("unpermute_kernel")
    ):
        raise ValueError("early send must follow initialization and precede unpermute")
    notify = (
        "cached_notify_combine_kernel"
        if combine
        else ("notify_dispatch_kernel" if op == "dispatch" else "cached_notify_dispatch_kernel")
    )
    if notify in sequence and sequence.index(notify) >= sequence.index(main):
        raise ValueError("communication precedes notify")
    if op == "dispatch" and sequence.index(layout) >= sequence.index(notify):
        raise ValueError("notify precedes layout")
    samples = []
    kernels = []
    for i in range(iterations):
        chunk = rows[i * width : (i + 1) * width]
        if sample_markers:
            a, b = sample_intervals[i]
            if any(
                Decimal(r["Start Time(us)"].strip()) < a
                or Decimal(r["Start Time(us)"].strip()) + Decimal(r["Duration(us)"]) > b
                for r in chunk
            ):
                raise ValueError("kernel sequence does not match explicit sample ID")
        if flush_l2_cache:
            begin = Decimal(chunk[0]["Start Time(us)"].strip())
            end = max(Decimal(r["Start Time(us)"].strip()) + Decimal(r["Duration(us)"]) for r in chunk)
            if begin < flush_intervals[i][1] or (i + 1 < iterations and end > flush_intervals[i + 1][0]):
                raise ValueError("API sample is not between consecutive L2 flushes")
        times = {
            name + "_us": Decimal(0)
            for name in (
                "layout",
                "notify",
                "early_submit",
                "comm",
                "permute",
                "unpermute",
                "reduce",
                "fused_combine",
                "other",
            )
        }
        for ordinal, row in enumerate(chunk):
            if str(row["Device_id"]).strip() != str(device) or str(row["Step Id"]).strip() != "1":
                raise ValueError("unexpected device or profiler step")
            name = row["Name"]
            duration = Decimal(row["Duration(us)"])
            if not duration.is_finite() or duration <= 0:
                raise ValueError("nonpositive/nonfinite kernel duration")
            if not Decimal(row["Start Time(us)"].strip()).is_finite():
                raise ValueError("nonfinite kernel timestamp")
            if name in ("notify_dispatch_kernel", "cached_dispatch_plan_kernel"):
                if int(row["Block Num"]) != (notify_aiv or aiv):
                    raise ValueError("unexpected notify/plan AIV count")
            if name in ("permute_kernel", "unpermute_kernel"):
                local_aiv = permute_aiv if name == "permute_kernel" else unpermute_aiv
                if int(row["Block Num"]) != (local_aiv or aiv):
                    raise ValueError("unexpected permute/unpermute AIV count")
            if (
                STAGES.get(name) in ("early_submit", "comm", "reduce", "fused_combine")
                or name
                in ("cached_notify_combine_kernel", "cached_notify_dispatch_kernel", "dispatch_layout_simt_kernel")
            ) and int(row["Block Num"]) != ((reduce_aiv or aiv) if STAGES.get(name) == "reduce" else comm_aiv):
                raise ValueError("unexpected launch AIV count")
            times[STAGES.get(name, "other") + "_us"] += duration
            kernels.append(
                dict(
                    sample=i,
                    ordinal=ordinal,
                    name=name,
                    stage=STAGES.get(name, "other"),
                    start_us=row["Start Time(us)"].strip(),
                    duration_us=str(duration),
                    device=device,
                    block_num=row["Block Num"],
                )
            )
        times["device_sum_us"] = sum(times.values())
        times["late_comm_us"] = times["comm_us"]
        times["comm_us"] += times["early_submit_us"]
        starts = [Decimal(r["Start Time(us)"].strip()) for r in chunk]
        ends = [s + Decimal(r["Duration(us)"]) for s, r in zip(starts, chunk)]
        times["device_span_us"] = max(ends) - min(starts)
        times["combine_stage_us"] = times["unpermute_us"] + times["comm_us"] if combine else None
        stage_rows = [r for r in chunk if STAGES.get(r["Name"]) in ("early_submit", "unpermute", "comm")]
        times["combine_stage_span_us"] = (
            (
                max(Decimal(r["Start Time(us)"]) + Decimal(r["Duration(us)"]) for r in stage_rows)
                - min(Decimal(r["Start Time(us)"]) for r in stage_rows)
            )
            if combine and not fused
            else None
        )
        times["combine_with_reduce_us"] = times["unpermute_us"] + times["fused_combine_us"] if fused else None
        if api == "v1" and combine and not fused:
            times["combine_with_reduce_us"] = times["combine_stage_us"] + times["reduce_us"]
            times["fused_combine_us"] = None
        if fused:
            for key in ("comm_us", "late_comm_us", "reduce_us", "combine_stage_us", "combine_stage_span_us"):
                times[key] = None
        samples.append(dict(sample=i, **{k: None if v is None else str(v) for k, v in times.items()}))
    result = dict(
        samples=samples,
        artifacts=artifacts,
        kernel_sequence=sequence,
        kernels=kernels,
        l2_flush_kernels=flush_kernels,
        unseparated_stages=["comm", "reduce"] if fused else [],
        absent_stages=[
            k
            for k in ("layout", "permute", "unpermute", "reduce")
            if not (fused and k == "reduce") and not any(STAGES.get(n) == k for n in sequence)
        ],
    )
    if sample_markers:
        result["sampling"] = dict(
            mode="device_event_markers_v1",
            sample_ids=list(range(iterations)),
            guard_iterations_per_side=PROFILE_GUARD_ITERS,
            excluded_boundary_kernels=discarded,
            device_intervals_us=[[str(a), str(b)] for a, b in sample_intervals],
            all_rank_sync_each_iteration=all_rank_sync_each_iteration,
        )
    return result


def write_csv(path, rows):
    if not rows:
        raise ValueError("refusing to publish an empty result table")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(records):
    """Rank-local and job-wide effective throughput, never average(rank GB/s)."""
    output = []
    for op in records[0]["operators"]:
        local = []
        for record in records:
            data = record["operators"][op]
            samples = data["profile"]["samples"]
            n = len(samples)
            row = dict(
                rank=record["rank"], op=op, metadata_pack_storage=data.get("metadata_pack_storage"), **data["bytes"]
            )
            for key in samples[0]:
                if key != "sample":
                    row[key] = None if samples[0][key] is None else float(sum(Decimal(s[key]) for s in samples) / n)
            row["caller_us"] = sum(data["caller_us"]) / len(data["caller_us"])
            row["remote_payload_GBps"] = bandwidth(row["remote_payload_bytes"], row["comm_us"])
            row["remote_application_GBps"] = bandwidth(row["remote_application_bytes"], row["comm_us"])
            row["official_logical_GBps"] = bandwidth(row["official_logical_bytes"], row["comm_us"])
            row["logical_fused_combine_GBps"] = bandwidth(row["official_logical_bytes"], row["fused_combine_us"])
            row["logical_combine_with_reduce_GBps"] = bandwidth(
                row["official_logical_bytes"], row["combine_with_reduce_us"]
            )
            row["remote_payload_fused_combine_GBps"] = bandwidth(row["remote_payload_bytes"], row["fused_combine_us"])
            row["official_logical_combine_stage_GBps"] = (
                None
                if row["combine_stage_us"] is None
                else row["official_logical_bytes"] / row["combine_stage_us"] / 1000
            )
            row["algorithm_device_sum_GBps"] = row["algorithm_bytes"] / row["device_sum_us"] / 1000
            row["algorithm_device_span_GBps"] = row["algorithm_bytes"] / row["device_span_us"] / 1000
            row["algorithm_caller_GBps"] = row["algorithm_bytes"] / row["caller_us"] / 1000
            output.append(row)
            local.append(row)
        # Lockstep sample number, max-rank elapsed per operation. No cross-host clock subtraction.
        storage = {row["metadata_pack_storage"] for row in local}
        job = dict(rank="all", op=op, metadata_pack_storage=storage.pop() if len(storage) == 1 else "mixed")
        job["official_logical_rows"] = sum(r["official_logical_rows"] for r in local)
        for key in local[0]:
            if key.endswith("_bytes") and key != "wire_bytes":
                job[key] = sum(r[key] for r in local)
        for key in (
            "layout_us",
            "notify_us",
            "early_submit_us",
            "late_comm_us",
            "comm_us",
            "permute_us",
            "unpermute_us",
            "reduce_us",
            "fused_combine_us",
            "combine_with_reduce_us",
            "other_us",
            "device_sum_us",
            "device_span_us",
            "combine_stage_us",
            "combine_stage_span_us",
        ):
            if local[0][key] is None:
                job[key] = None
                continue
            groups = [r["operators"][op]["profile"]["samples"] for r in records]
            job[key] = float(
                sum(max(Decimal(g[i][key]) for g in groups) for i in range(len(groups[0]))) / len(groups[0])
            )
        groups = [r["operators"][op]["caller_us"] for r in records]
        job["caller_us"] = sum(max(g[i] for g in groups) for i in range(len(groups[0]))) / len(groups[0])
        for numerator, denominator, label in [
            ("official_logical_bytes", "comm_us", "official_logical_GBps"),
            ("remote_payload_bytes", "comm_us", "remote_payload_GBps"),
            ("remote_application_bytes", "comm_us", "remote_application_GBps"),
            ("official_logical_bytes", "fused_combine_us", "logical_fused_combine_GBps"),
            ("official_logical_bytes", "combine_with_reduce_us", "logical_combine_with_reduce_GBps"),
            ("remote_payload_bytes", "fused_combine_us", "remote_payload_fused_combine_GBps"),
            ("algorithm_bytes", "device_sum_us", "algorithm_device_sum_GBps"),
            ("algorithm_bytes", "device_span_us", "algorithm_device_span_GBps"),
            ("algorithm_bytes", "caller_us", "algorithm_caller_GBps"),
        ]:
            job[label] = bandwidth(job[numerator], job[denominator])
        job["official_logical_combine_stage_GBps"] = (
            None if job["combine_stage_us"] is None else job["official_logical_bytes"] / job["combine_stage_us"] / 1000
        )
        output.append(job)
    return output


def bandwidth(byte_count, microseconds):
    """An absent/fused-away timer has no independently measured bandwidth."""
    return None if microseconds is None or microseconds == 0 else byte_count / microseconds / 1000
