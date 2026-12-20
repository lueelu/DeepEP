# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Aligned eager batches and device-kernel measurements."""

import csv
import math
from pathlib import Path
import statistics


# 用于对齐各 rank 测试排队的默认前置计算，不在算子/计时区间内。
DEFAULT_ALIGNMENT = dict(rows=100000, cols=30000, repeats=20)


def alignment_config(config):
    value = dict(config.get("alignment", DEFAULT_ALIGNMENT))
    if set(value) != set(DEFAULT_ALIGNMENT) or any(type(n) is not int or n < 1 for n in value.values()):
        raise ValueError("alignment requires positive integer rows, cols, repeats")
    return value


def enqueue_batch(call, torch, prefix, alignment, iterations, timer=None):
    """No host barriers, synchronize, or D2H between collective launches."""
    for _ in range(alignment["repeats"]):
        torch.exp(prefix, out=prefix)
    for iteration in range(iterations):
        # 所有 rank 排入同样次数；只在最后一轮、选中的 rank 上打点。
        call(timer if iteration + 1 == iterations else None)


def read_kernel_samples(directory, iterations):
    """Read only this rank/case's fresh profiler export; never subtract device clocks."""
    samples = []
    paths = sorted(Path(directory).rglob("kernel_details*.csv"))
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            for index, row in enumerate(reader):
                row = {key.strip(): value for key, value in row.items() if key is not None}
                name = " ".join(row.get(key, "") for key in ("Name", "Type", "Kernel Name"))
                # The clock kernels can include the deepep::megamoe namespace in profiler exports.
                canonical = name.replace("_", "").lower()
                if "megamoe" not in canonical or "epclockexchange" in canonical or "epclockrelease" in canonical:
                    continue
                try:
                    start, duration = (float(row[key]) for key in ("Start Time(us)", "Duration(us)"))
                except (KeyError, ValueError) as error:
                    raise ValueError(f"Invalid MegaMoE profiler row {path}:{index + 2}: {row}") from error
                if not math.isfinite(start) or not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"Nonfinite/nonpositive MegaMoE timing: {path}:{index + 2}")
                samples.append(
                    dict(
                        start_us=start,
                        duration_us=duration,
                        name=name,
                        stream_id=row.get("Stream ID"),
                        device_id=row.get("Device_id"),
                        file=str(path),
                        row=index + 2,
                    )
                )
    samples.sort(key=lambda sample: sample["start_us"])
    keys = [(s["device_id"], s["stream_id"], s["start_us"]) for s in samples]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate MegaMoE kernel samples under {directory}; refuse misaligned rounds")
    if len(samples) != iterations:
        raise ValueError(
            f"{directory}: expected {iterations} MegaMoE kernels, found {len(samples)} "
            f"in {len(paths)} kernel_details CSV files; inspect the raw profiler export"
        )
    return samples


def summarize_rounds(per_rank, ranks_per_node=None):
    """Aggregate only the last ceil(formal rounds / 2) samples."""
    if not per_rank or not per_rank[0] or any(len(row) != len(per_rank[0]) for row in per_rank):
        raise ValueError("Missing ranks or mismatched profiling rounds")
    if any(not 0 < value < float("inf") for row in per_rank for value in row):
        raise ValueError("Non-finite/nonpositive timing sample")
    # Validate the complete capture before selection; malformed early samples
    # must not silently pass. Raw kernel_samples.json keeps every formal round.
    recorded_rounds = len(per_rank[0])
    first_selected_iteration = recorded_rounds // 2
    per_rank = [row[first_selected_iteration:] for row in per_rank]
    minimum = [min(values) for values in zip(*per_rank)]
    maximum = [max(values) for values in zip(*per_rank)]
    report = dict(
        metric="megamoe_kernel_duration_us",
        aggregation="mean_of_per_round_min_rank",
        iteration_selection="tail_half_ceil",
        recorded_rounds=recorded_rounds,
        first_selected_iteration=first_selected_iteration,
        rounds=len(minimum),
        mean_us=statistics.mean(minimum),
        median_us=statistics.median(minimum),
        min_us=min(minimum),
        max_us=max(minimum),
        rank_max_mean_us=statistics.mean(maximum),
        rank_min_rounds_us=minimum,
        rank_max_rounds_us=maximum,
        per_rank_rounds_us=per_rank,
        timer_pass=False,
        scope="all_ep_ranks",
    )
    if ranks_per_node is not None:
        if ranks_per_node < 1 or len(per_rank) % ranks_per_node:
            raise ValueError("ranks_per_node must divide the sampled world size")
        report["per_node"] = [
            dict(
                node=node,
                rank_start=offset,
                mean_us=statistics.mean(min(values) for values in zip(*per_rank[offset : offset + ranks_per_node])),
            )
            for node, offset in enumerate(range(0, len(per_rank), ranks_per_node))
        ]
    return report


def collect_profile(call, group, torch, config, prefix, directory, bs, *, clock=None):
    import torch_npu

    profiler = torch_npu.profiler
    experimental = profiler._ExperimentalConfig(
        export_type=profiler.ExportType.Text,
        aic_metrics=profiler.AiCMetrics.PipeUtilization,
        profiler_level=profiler.ProfilerLevel.Level1,
        l2_cache=False,
        data_simplification=False,
    )
    align = aligned_forward(call, torch, torch.distributed.group.WORLD, clock.device, clock=clock) if clock else None
    releases = []
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(directory)),
        profile_memory=True,
        with_stack=False,
        with_flops=False,
        with_modules=False,
        experimental_config=experimental,
    ) as prof:
        # The default path keeps the eager batch queued without host barriers.
        torch.npu.synchronize()
        group.barrier(f"profiler ready BS={bs}")
        if align is None:
            enqueue_batch(call, torch, prefix, config["alignment"], config["iters"])
        else:
            releases = [align(None) for _ in range(config["iters"])]
        torch.npu.synchronize()
        print(f"[PROFILE] BS={bs} batch complete; exporting {directory}", flush=True)
        prof.step()
    samples = read_kernel_samples(directory, config["iters"])
    for sample, release in zip(samples, releases):
        sample["clock_alignment"] = release
    return samples


def aligned_forward(call, torch, device_group, device, *, clock=None):
    """Apply the same cold-cache and device alignment to native profiling and trace export."""
    import ctypes

    flush = ctypes.CDLL("libascendcl.so").aclrtDeviceL2CacheFlush
    flush.argtypes = [ctypes.c_void_p]
    flush.restype = ctypes.c_int
    token = torch.zeros(1, dtype=torch.float32, device=device)

    def invoke(timer):
        torch.npu.synchronize()
        status = flush(None)
        if status:
            raise RuntimeError(f"aclrtDeviceL2CacheFlush failed with status {status}")
        torch.npu._sleep(20_000_000)
        # The profiler barrier and the forward preamble each perform a device collective.
        torch.distributed.all_reduce(token, group=device_group)
        torch.distributed.all_reduce(token, group=device_group)
        if clock is not None:
            return clock.invoke(call, timer)
        call(timer)

    return invoke


def measure_timer_pair(call, timer, torch, device_group, directory, *, warmups=10, rounds=30, clock=None):
    """Return native kernel durations in off/on/on/off order, aligned on device."""
    import torch_npu

    if timer is None or warmups < 1 or rounds < 1:
        raise ValueError("paired profiling requires a timer and positive warmup/sample counts")
    profiler = torch_npu.profiler
    phases = (False, True, True, False)
    aligned_call = aligned_forward(call, torch, device_group, timer.device, clock=clock)
    releases = []
    # Prime JIT, HCCL and both template paths outside the profiler.
    for enabled in (False, True):
        aligned_call(timer if enabled else None)
    torch.npu.synchronize()
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        on_trace_ready=profiler.tensorboard_trace_handler(str(directory)),
        experimental_config=profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level0,
            aic_metrics=profiler.AiCMetrics.AiCoreNone,
            export_type=profiler.ExportType.Text,
        ),
    ):
        for enabled in phases:
            for _ in range(warmups + rounds):
                releases.append(aligned_call(timer if enabled else None))
        torch.npu.synchronize()
    width = warmups + rounds
    samples = read_kernel_samples(directory, len(phases) * width)
    blocks = []
    for i, enabled in enumerate(phases):
        selected = slice(i * width + warmups, (i + 1) * width)
        block = dict(timer=enabled, duration_us=[s["duration_us"] for s in samples[selected]])
        if clock is not None:
            block["clock_alignment"] = releases[selected]
        blocks.append(block)
    return blocks


def summarize_timer_pair(ranks):
    """First take the slowest rank in each launch, then compute quantiles."""
    expected = [False, True, True, False]
    if not ranks or any([b["timer"] for b in rank] != expected for rank in ranks):
        raise ValueError("missing or unexpected timer phases")
    count = len(ranks[0][0]["duration_us"])
    if not count or any(len(b["duration_us"]) != count for rank in ranks for b in rank):
        raise ValueError("mismatched timer sample counts")
    modes = {False: [], True: []}
    calibrated = any("clock_alignment" in block for rank in ranks for block in rank)
    if calibrated:
        from .clock_align import calibrated_bases

        if any(len(b.get("clock_alignment", ())) != count for rank in ranks for b in rank):
            raise ValueError("Incomplete clock alignment for paired timer")
        for phase in range(len(expected)):
            for iteration in range(count):
                calibrated_bases({i: rank[phase]["clock_alignment"][iteration] for i, rank in enumerate(ranks)})
    for i, mode in enumerate(expected):
        for values in zip(*(rank[i]["duration_us"] for rank in ranks)):
            if any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError("invalid duration")
            modes[mode].append(max(values))
    def quantiles(values):
        ordered = sorted(values)
        def percentile(p):
            index = (len(ordered) - 1) * p
            a = math.floor(index)
            return ordered[a] + (index - a) * (ordered[math.ceil(index)] - ordered[a])
        return {k: percentile(p) for k, p in (("p50_us", .50), ("p95_us", .95), ("p99_us", .99))}
    off, on = (quantiles(modes[m]) for m in (False, True))
    return dict(ranks=len(ranks), samples_per_mode=2 * count, timer0=off, timer1=on, clock_align=calibrated,
                overhead_pct=100 * (on["p50_us"] / off["p50_us"] - 1))
