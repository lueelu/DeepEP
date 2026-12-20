"""EP64 Hybrid bit assignments shared by validation and performance experiments."""

from enum import IntFlag


class Hybrid(IntFlag):
    LEADING = 1
    PROGRESS = 2
    WINDOW = 4
    TRIPLE = 8
    SPLIT = 16
    PREFETCH_G1 = 32
    PREFETCH_G2 = 64
    INTERLEAVE = 128
    PREFIX = 256
    SHARED_SCAN = 512
    SEVEN_SPLIT = 1024
    SKIP_EMPTY = 2048
    QUIET_OVERLAP = 4096
    PREWEIGHTED = 8192


ALL = sum(int(bit) for bit in Hybrid)


def effective_schedule(mask, routed, experts, bs, early):
    """Mirror SelectHybridFeatures and the leading-group dependency in the native plan."""
    allowed = Hybrid.LEADING if bs <= 256 else Hybrid.PROGRESS
    if routed == "a4w4":
        if bs == 32:
            allowed |= Hybrid.SKIP_EMPTY
        if bs > 256 and early:
            allowed |= Hybrid.QUIET_OVERLAP
    elif routed == "a8w4":
        if bs <= 256:
            allowed |= Hybrid.INTERLEAVE | Hybrid.PREFIX
        else:
            allowed |= Hybrid.PREFETCH_G1 | Hybrid.PREFETCH_G2
        if bs == 1024:
            allowed |= Hybrid.TRIPLE | Hybrid.SPLIT
            if early:
                allowed |= Hybrid.WINDOW
            if experts == 448:
                allowed |= Hybrid.SHARED_SCAN
        if bs == 512 and experts == 448:
            allowed |= Hybrid.SEVEN_SPLIT
    else:
        raise ValueError(f"Unsupported Hybrid route {routed}")
    if bs > 256:
        allowed |= Hybrid.PREWEIGHTED
    enabled = mask & allowed
    if enabled & Hybrid.INTERLEAVE:
        enabled |= Hybrid.LEADING
    return int(enabled)
