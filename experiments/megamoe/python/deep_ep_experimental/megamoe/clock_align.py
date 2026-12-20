"""Calibrate Ascend 950 MTE ranks to rank zero before a benchmark launch."""

from .timer.w4a8.protocol import CYCLE_TO_US


def estimate_offset(rows):
    """Return rank-zero minus local cycles and a half-RTT uncertainty bound."""
    candidates = []
    for start, received, replied, end in rows:
        if min(start, received, replied, end) <= 0 or replied < received:
            continue
        rtt = (end - start) - (replied - received)
        if rtt >= 0:
            candidates.append((rtt, (received - start) + (replied - end)))
    # A zero tail indicates an interrupted probe even if enough early samples arrived.
    if not rows or min(rows[-1]) <= 0 or 4 * len(candidates) < 3 * len(rows):
        return None
    rtt, twice_offset = min(candidates, key=lambda item: item[0])
    offset = twice_offset // 2 if twice_offset >= 0 else -((-twice_offset) // 2)
    return offset, (rtt + 1) // 2


def release_target(models, lead_us):
    failed = [rank for rank, (ok, cycle) in enumerate(models) if not ok or cycle <= 0]
    if failed:
        raise RuntimeError(f"Clock calibration failed on ranks {failed}")
    tick = 1000 * int(CYCLE_TO_US)
    return ((models[0][1] + lead_us * int(CYCLE_TO_US) + tick - 1) // tick) * tick


def release_skew(observed, target):
    missed = [rank for rank, (start, end) in enumerate(observed) if not 0 < start < target <= end]
    if missed:
        raise RuntimeError(f"Clock release deadline missed on ranks {missed}")
    released = [end for _, end in observed]
    return max(released) - min(released)


def calibrated_bases(records):
    """Convert a single common release target to local raw-timer origins."""
    references = set()
    bases = {}
    for rank, record in records.items():
        ref = record["reference_cycle"]
        if (record["rank"] != rank or record["cycles_per_us"] != CYCLE_TO_US
                or not 0 < record["entered_cycle"] < ref <= record["release_cycle"]
                or record["error_bound_cycles"] < 0 or record["release_skew_cycles"] < 0):
            raise ValueError(f"Invalid clock alignment for rank {rank}")
        references.add(ref)
        bases[rank] = ref - record["offset_cycles"]
    if len(references) != 1:
        raise ValueError("Clock references differ across ranks")
    return bases


class ClockAlign:
    def __init__(self, torch, group, buffer, lead_us):
        if not 1000 <= lead_us <= 10_000_000:
            raise ValueError("clock-align lead must be in [1000, 10000000] us")
        if (group.size(), group.rank()) != (buffer.group.size(), buffer.group.rank()):
            raise ValueError("HCCL and MTE rank mappings differ")
        self.torch, self.group, self.buffer, self.lead_us = torch, group, buffer, lead_us
        self.device = buffer.x.device
        self._plan()

    def _plan(self):
        plan = self.buffer._plan
        if plan is None or plan.backend_name != "mte" or not hasattr(plan, "_clock_sample"):
            raise RuntimeError("Clock alignment requires a prepared MTE plan and a rebuilt MegaMoE wheel")
        return plan

    def _gather(self, pair):
        torch = self.torch
        src = torch.tensor(pair, dtype=torch.int64, device=self.device)
        dst = torch.empty(self.group.size() * 2, dtype=torch.int64, device=self.device)
        torch.distributed.all_gather_into_tensor(dst, src, group=self.group)
        return dst.view(-1, 2).cpu().tolist()

    def invoke(self, call, timer):
        plan = self._plan()
        plan._clock_sample(True)
        self.torch.npu.current_stream().synchronize()
        self.torch.distributed.barrier(group=self.group)
        fit = estimate_offset(plan._clock_sample(False).cpu().tolist())
        local_cycle = int(plan._clock_wait(0)[1].item())
        target = release_target(self._gather((int(fit is not None), local_cycle)), self.lead_us)
        offset, bound = fit
        # Forward's private stream waits on the caller stream. Enqueue the release
        # before forward and do not read the timestamps until the call is submitted.
        stamps = plan._clock_wait(target - offset)
        call(timer)
        entered, released = (int(value) + offset for value in stamps.cpu().tolist())
        skew = release_skew(self._gather((entered, released)), target)
        return dict(rank=self.group.rank(), reference_cycle=target, offset_cycles=offset,
                    error_bound_cycles=bound, entered_cycle=entered, release_cycle=released,
                    release_skew_cycles=skew, cycles_per_us=int(CYCLE_TO_US))
