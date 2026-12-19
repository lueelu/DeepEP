"""Full-CLOS host scheduling. Core counts remain operation inputs."""

import logging
from dataclasses import dataclass, field, replace
from functools import lru_cache

from .config import Config, _MAX_NUM_AIV, _MAX_UDMA_PEER_RANKS

_NARROW_HIDDEN = 2048


@lru_cache(maxsize=128)
def _warn_ignored(name, supplied, effective):
    logging.getLogger(__name__).warning(
        "UDMA auto policy: ignoring explicit %s=%s; constructor fallback %s=%s. "
        "The effective launch plan also depends on shape and communication cores. "
        "Set udma_auto_policy=False to enable manual tuning.",
        name,
        supplied,
        name,
        effective,
    )


def _check_override(name, supplied, effective, rank):
    if rank == 0 and supplied is not None and supplied != effective:
        _warn_ignored(name, repr(supplied), repr(effective))


def validate_manual_options(
    schedule,
    dispatch_order,
    combine_order,
    ranks_per_group,
    peers_per_group_per_worker,
    workers,
    qps,
    peers=None,
    wqes=None,
    *,
    operation_config=False,
):
    """Require all knobs used by this schedule; V1 P/WQE live in Config."""
    required = {"udma_schedule": schedule}
    if schedule in (None, "peer"):
        required.update(
            udma_dispatch_peer_order=dispatch_order,
            udma_combine_peer_order=combine_order,
            udma_workers_per_peer=workers,
            udma_qps_per_worker=qps,
        )
        if not operation_config:
            required["udma_peers_per_worker"] = peers
    if not operation_config:
        required["udma_wqes_per_visit"] = wqes
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise ValueError("manual UDMA policy requires explicit parameters: " + ", ".join(missing))


def validate_manual_config(config, schedule, dispatch_order, combine_order):
    required = ["udma_wqes_per_visit"]
    if schedule == "peer":
        required.append("udma_peers_per_worker")
    flags = {"udma_wqes_per_visit": "_udma_wqes_explicit", "udma_peers_per_worker": "_udma_peers_explicit"}
    missing = [name for name in required if config is None or not getattr(config, flags[name], False)]
    if missing:
        raise ValueError("manual UDMA policy requires explicit Config parameters: " + ", ".join(missing))


@dataclass(frozen=True)
class UdmaPolicy:
    world_size: int
    peers_per_worker: int
    workers_per_peer: int
    qps_per_worker: int
    wqes_per_visit: int
    version: str = "clos-v11"
    ranks_per_group: int = field(init=False)
    peer_order: int = 0
    self_copy: int = 2  # 1: spare AIVs; 2: after submit; legacy 0 aliases 2.
    weight_mode: int = 0  # 0: legacy; 1: UDMA; 2: SIMT when spare AIVs exist.

    def __post_init__(self):
        # The native rank-plan ABI requires a fixed divisor of EP.
        object.__setattr__(self, "ranks_per_group", _logical_group(self.world_size))
        # Historical profiles/manual callers may still supply 0. Never report
        # or submit a copy-before-send plan, including the fixed EP128 profile.
        if self.peer_order != 0:
            raise ValueError("only rank peer order is supported")
        if self.self_copy == 0:
            object.__setattr__(self, "self_copy", 2)

    @property
    def send_workers(self):
        return ((self.world_size - 2) // self.peers_per_worker + 1) * self.workers_per_peer

    def signature(self):
        return (
            self.version,
            self.world_size,
            self.peers_per_worker,
            self.workers_per_peer,
            self.qps_per_worker,
            self.wqes_per_visit,
            self.ranks_per_group,
            self.reservation_spec(),
        )

    @lru_cache(maxsize=128)
    def reservation_spec(self):
        """Reserve every reachable rank mapping once across both hidden ranges."""
        mappings = set()
        for cores in range(8, _MAX_NUM_AIV + 1, 2):
            try:
                self.for_num_aiv(cores)
            except ValueError:
                continue  # This EP cannot launch at this core budget.
            # EP8/16 dispatch and EP8 unweighted combine depend on hidden.
            # Weighted combine always uses the wide-row mapping.
            for hidden in (_NARROW_HIDDEN, _NARROW_HIDDEN + 1):
                for operation in ("dispatch", "combine"):
                    plan = self.for_launch(cores, hidden * 2, operation, element_bytes=2)
                    mappings.add((plan.peer_order, plan.peers_per_worker, plan.workers_per_peer, plan.qps_per_worker))
        return ";".join(f"rank:{p}:{w}:{q}" for _, p, w, q in sorted(mappings))

    def validate_num_aiv(self, num_aiv):
        """Check the supplied count without changing it or the selected schedule."""
        if isinstance(num_aiv, bool) or not isinstance(num_aiv, int):
            raise TypeError("num_aiv/num_sms must be an integer")
        if num_aiv != 0 and (num_aiv < 8 or num_aiv % 2 or num_aiv > _MAX_NUM_AIV):
            raise ValueError(f"num_aiv/num_sms must be zero or an even communication count from 8 to {_MAX_NUM_AIV}")
        effective = 32 if num_aiv == 0 else num_aiv
        if self.send_workers > effective or self.send_workers * self.qps_per_worker > 32:
            raise ValueError(
                f"UDMA policy requires {self.send_workers} sending AIVs and "
                f"{self.send_workers * self.qps_per_worker} QP slots; got {effective} AIVs "
                "with a 32-QP budget. Increase the operation core count or use manual tuning."
            )

    @lru_cache(maxsize=512, typed=True)
    def for_num_aiv(self, num_aiv):
        """Fit ownership without mutating resources or another handle's plan.

        Grow rank P to fit the communication budget. Every candidate must fit
        the reserved mapping union; unsupported budgets fail before launch.
        """
        if isinstance(num_aiv, bool) or not isinstance(num_aiv, int):
            raise TypeError("num_aiv/num_sms must be an integer")
        if num_aiv != 0 and (num_aiv < 8 or num_aiv % 2 or num_aiv > _MAX_NUM_AIV):
            raise ValueError(f"num_aiv/num_sms must be zero or an even communication count from 8 to {_MAX_NUM_AIV}")
        budget = min(32 // self.qps_per_worker, 32 if num_aiv == 0 else num_aiv)
        policy = self
        # EP512 splits each P64 group directly into four P16 groups. Keep
        # intermediate launch sizes on eight senders so P32 needs no reservation.
        eight_senders = (self.world_size in (128, 256) and budget < 16) or (self.world_size == 512 and budget < 32)
        if eight_senders and self.workers_per_peer == self.qps_per_worker == 1:
            policy = replace(self, peer_order=0, peers_per_worker=self.world_size // 8, wqes_per_visit=32)
        max_peers = 64 if self.world_size > 256 and self.workers_per_peer == self.qps_per_worker == 1 else 32
        while policy.send_workers > budget and policy.peers_per_worker < max_peers:
            policy = replace(policy, peers_per_worker=policy.peers_per_worker * 2)
        policy.validate_num_aiv(num_aiv)
        return policy

    def native_plan(self):
        """Versioned, per-launch value. No mutation of Buffer or SHMEM state."""
        return [
            1,
            self.peer_order,
            self.ranks_per_group,
            self.peers_per_worker,
            self.workers_per_peer,
            self.qps_per_worker,
            self.wqes_per_visit,
            self.self_copy,
            self.weight_mode,
        ]

    @lru_cache(maxsize=1024, typed=True)
    def for_launch(self, num_aiv, row_bytes, operation, *, element_bytes=2, bf16=None, expanded=False, v2=True):
        """Select rank ownership by EP and communication budget, independently of routing.

        element_bytes distinguishes FP8 from 16-bit payloads at the EP8/16 hidden
        boundary. The legacy bf16 and expanded keywords do not select a profile.
        """
        if operation not in ("dispatch", "combine", "weighted"):
            raise ValueError("unknown UDMA operation")
        if isinstance(row_bytes, bool) or not isinstance(row_bytes, int) or row_bytes <= 0:
            raise ValueError("payload row bytes must be a positive integer")
        if isinstance(element_bytes, bool) or not isinstance(element_bytes, int) or element_bytes <= 0:
            raise ValueError("payload element bytes must be a positive integer")
        base = self.for_num_aiv(num_aiv)
        cores = min(num_aiv or 32, 32)
        tier = 8 if cores < 32 else 32
        ep = self.world_size
        if operation == "dispatch":
            profile = _DISPATCH_PROFILES.get((ep, cores)) or _DISPATCH_PROFILES.get((ep, tier))
        else:
            profile = _COMBINE_PROFILES.get((ep, tier))
        if profile is None:
            # Other EP sizes grow P only to fit the sender/QP budget. EP128
            # and EP256 retain the 16-sender tier from 16 AIVs onwards.
            p, w, q = base.peers_per_worker, base.workers_per_peer, base.qps_per_worker
            visit = 16 if ep in (128, 256) and cores >= 16 else 32
        else:
            p, w, q, visit = profile
        narrow = row_bytes <= _NARROW_HIDDEN * element_bytes
        narrow_ep8 = ep == 8 and narrow
        if narrow_ep8 and tier == 32 and operation != "weighted":
            # Fourteen payload senders for narrow dispatch and unweighted
            # combine. Keep each operation's visit size and weighted W1 plan.
            w = 2
        if ep == 16 and narrow and operation == "dispatch":
            if tier == 32:
                p = 2  # Split 15 peers across 16 senders at W2, retaining visit16.
            else:
                visit = 32  # Keep eight P2/W1 senders and submit larger batches.
        # With seven senders on eight AIVs only one helper would send all
        # legacy V1 weights. Post them via UDMA alongside the payload instead.
        udma_weights = operation == "weighted" and (v2 or (narrow_ep8 and cores == 8))
        plan = replace(
            base,
            peers_per_worker=p,
            workers_per_peer=w,
            qps_per_worker=q,
            wqes_per_visit=visit,
            self_copy=2,
            weight_mode=int(udma_weights),
        )
        if operation == "combine" and ep not in (128, 256):
            # Preserve EP4's eight-AIV budget even though rank order skips self.
            copy_budget = 8 if ep == 4 else plan.send_workers
            if cores >= 2 * copy_budget:
                plan = replace(plan, self_copy=1)
        plan.validate_num_aiv(num_aiv)
        return plan

    def config(self, num_aiv=0):
        policy = self.for_num_aiv(num_aiv)
        return Config(num_aiv, udma_peers_per_worker=policy.peers_per_worker, udma_wqes_per_visit=policy.wqes_per_visit)

    def resolve_config(self, config, default_num_aiv, *, rank=0):
        from ..._config import Config as PublicConfig

        if config is None:
            return self.config(default_num_aiv)
        if isinstance(config, PublicConfig):
            config = config._impl
        if not isinstance(config, Config):
            raise TypeError("config must be a Config")
        policy = self.for_num_aiv(config.num_aiv)
        for name, flag, effective in (
            ("udma_peers_per_worker", "_udma_peers_explicit", policy.peers_per_worker),
            ("udma_wqes_per_visit", "_udma_wqes_explicit", policy.wqes_per_visit),
        ):
            if getattr(config, flag, True):
                _check_override(name, getattr(config, name), effective, rank)
        return Config(
            config.num_aiv,
            config.num_max_nvl_chunked_send_tokens,
            config.num_max_nvl_chunked_recv_tokens,
            config.num_max_rdma_chunked_send_tokens,
            config.num_max_rdma_chunked_recv_tokens,
            udma_peers_per_worker=policy.peers_per_worker,
            udma_wqes_per_visit=policy.wqes_per_visit,
        )


def resolve_udma_policy(
    enabled,
    world_size,
    transport,
    schedule,
    dispatch_order,
    combine_order,
    ranks_per_group,
    peers_per_group_per_worker,
    workers=None,
    qps=None,
    peers=None,
    wqes=None,
    *,
    rank=0,
    operation_config=False,
):
    """Auto is authoritative. Manual mode requires its relevant inputs."""
    if any(order not in (None, "rank") for order in (dispatch_order, combine_order)):
        raise ValueError("only rank peer order is supported")
    if peers_per_group_per_worker is not None:
        raise ValueError("udma_peers_per_group_per_worker is no longer supported")
    if not isinstance(enabled, bool):
        raise TypeError("udma_auto_policy must be a bool")
    # Native transport='auto' currently selects MTE, not UDMA.
    if transport != "udma":
        return None
    if not enabled:
        validate_manual_options(
            schedule,
            dispatch_order,
            combine_order,
            ranks_per_group,
            peers_per_group_per_worker,
            workers,
            qps,
            peers,
            wqes,
            operation_config=operation_config,
        )
        return None
    if isinstance(world_size, bool) or not isinstance(world_size, int) or not 2 <= world_size <= _MAX_UDMA_PEER_RANKS:
        raise ValueError(f"automatic UDMA policy requires EP between 2 and {_MAX_UDMA_PEER_RANKS}")
    w, q = (2 if world_size <= 8 else 1), 1
    p, visit = (1, 8) if world_size <= 16 else (4, 32)
    if world_size in (128, 256):
        p, visit = world_size // 16, 16
    while ((world_size - 2) // p + 1) * w * q > 32 and p < 32:
        p *= 2
    if ((world_size - 2) // p + 1) * w * q > 32:
        raise ValueError("automatic UDMA policy cannot fit the 32-QP budget with P<=32")
    policy = UdmaPolicy(world_size, p, w, q, visit)
    for name, supplied, effective in (
        ("udma_schedule", schedule, "peer"),
        ("udma_dispatch_peer_order", dispatch_order, "rank"),
        ("udma_combine_peer_order", combine_order, "rank"),
        ("udma_ranks_per_group", ranks_per_group, policy.ranks_per_group),
        ("udma_peers_per_group_per_worker", peers_per_group_per_worker, None),
        ("udma_workers_per_peer", workers, w),
        ("udma_qps_per_worker", qps, q),
        ("udma_peers_per_worker", peers, p),
        ("udma_wqes_per_visit", wqes, visit),
    ):
        _check_override(name, supplied, effective, rank)
    return policy


def _logical_group(world):
    return next((g for g in (16, 8, 4, 2) if world % g == 0), world)


# (EP, communication AIV tier) -> rank P, W, Q, visit.
# Extra AIVs may assist local work without changing peer or queue ownership.
_DISPATCH_PROFILES = {
    (4, 8): (1, 1, 2, 32),
    (4, 32): (1, 2, 1, 32),
    (8, 8): (2, 2, 1, 32),
    # At 12 AIVs, give each remote rank one sender and leave five helpers.
    (8, 12): (1, 1, 1, 32),
    (8, 32): (1, 1, 1, 16),
    (16, 8): (2, 1, 1, 16),
    (16, 32): (4, 2, 1, 16),
    (32, 8): (4, 1, 1, 32),
    (32, 32): (4, 1, 1, 32),
    (64, 8): (8, 1, 1, 32),
    (64, 32): (8, 1, 1, 32),
}
_COMBINE_PROFILES = {
    (4, 8): (1, 2, 1, 32),
    (4, 32): (1, 2, 1, 32),
    (8, 8): (1, 1, 1, 32),
    (8, 32): (1, 1, 1, 32),
    (16, 8): (2, 1, 1, 8),
    (16, 32): (2, 1, 1, 8),
    (32, 8): (4, 1, 1, 32),
    (32, 32): (4, 1, 1, 32),
    (64, 8): (8, 1, 1, 32),
    (64, 32): (4, 1, 1, 32),
}
