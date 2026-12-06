# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Replayable AllToAll MatMul cases covering tails and reusable window rings."""

from dataclasses import asdict, dataclass

ALLTOALL_MATMUL = "alltoall_matmul"


@dataclass(frozen=True)
class AllToAllMatmulCase:
    dtype: str = "bf16"
    m: int = 529
    n: int = 512
    k: int = 2048
    ep_size: int = 8
    group_size: int = 16
    window_rows: int = 512
    ring_slots: int = 4
    seed: int = 20260920
    operator: str = ALLTOALL_MATMUL
    scenario: dict | None = None

    def __post_init__(self):
        if self.operator != ALLTOALL_MATMUL or self.dtype not in ("bf16", "mxfp8"):
            raise ValueError("invalid AllToAll MatMul operator or dtype")
        if self.ep_size not in (2, 4, 8, 16, 32) or self.group_size not in (1, 2, 4, 8, 16):
            raise ValueError("invalid AllToAll MatMul rank/group size")
        if self.ep_size > self.group_size and self.ep_size != 2 * self.group_size:
            raise ValueError("AllToAll MatMul supports one group or two full rank groups")

    @property
    def case_id(self):
        return (
            f"a2a-{self.dtype}-m{self.m}-n{self.n}-k{self.k}-ep{self.ep_size}"
            f"-g{self.group_size}-w{self.window_rows}-s{self.ring_slots}"
        )

    def record(self):
        return {"case_id": self.case_id, **asdict(self)}


def alltoall_matmul_cases(seed, ep_size, group_size):
    return [
        AllToAllMatmulCase(
            dtype,
            m,
            n,
            ep_size * local_k,
            ep_size,
            group_size,
            window,
            slots,
            seed,
            scenario={"category": "alltoall_matmul_ring"},
        )
        for dtype in ("bf16", "mxfp8")
        for m, n, local_k, window, slots in (
            (17, 128, 64, 256, 2),
            (529, 512, 256, 512, 4),
            (1057, 528, 128, 256, 2),
        )
    ]
