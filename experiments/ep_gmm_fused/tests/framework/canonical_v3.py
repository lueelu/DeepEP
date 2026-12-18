"""Explicit opt-in for the fixed-route V3 benchmark. No public operator dispatch."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import cache
import hashlib
import importlib
import json
from pathlib import Path
import random

from .cases import CaseSpec


SCENARIO = {"category": "canonical_v3"}
_schedule = ContextVar("canonical_v3_schedule", default=None)


def enabled(case):
    return (case.scenario or {}).get("category") == SCENARIO["category"]


def cases(world):
    if world not in (64, 128):
        raise ValueError("canonical V3 needs EP64 or EP128")
    for op in ("alltoallv_gmm", "gmm_alltoallv"):
        for width in (3072, 6144):
            k, n = (3584, width) if op == "alltoallv_gmm" else (width, 3584)
            yield CaseSpec(operator=op, ep_size=world, local_experts=896 // world, m=65536, k=k, n=n,
                           preallocate=True, seed=20261127, scenario=dict(SCENARIO))


def validate_route(case, table):
    import numpy as np

    p, g = case.ep_size, case.local_experts
    forward = case.operator == "alltoallv_gmm"
    shape = (case.k, case.n) if forward else (case.n, case.k)
    if (p not in (64, 128) or p*g != 896 or case.m != 65536 or case.scenario != SCENARIO
            or case.operator not in ("alltoallv_gmm", "gmm_alltoallv") or case.expected_error
            or shape[0] != 3584 or shape[1] not in (3072, 6144) or case.export or not case.preallocate
            or case.route_device != "npu" or case.route != "balanced"):
        raise ValueError("unsupported V3 case")
    q, rem = divmod(case.m, p*g)
    expected = q + (np.arange(p*g) < rem)
    if table.shape != (p, p*g) or not np.all(table == expected):
        raise ValueError("V3 requires identical counts from all sources with the remainder on the first experts")


def seed(case):
    # EP128 entries are starting points. Keep them out of the public default table.
    fwd = case.operator == "alltoallv_gmm"
    m0 = 256 if fwd or case.k == 6144 else 128
    profile = dict(m0=m0, n0=256, k0=256, stage_rows=m0, workspace_stages=2, self_copy_cores=1)
    if fwd:
        if case.n == 3072 and case.ep_size == 64:
            profile["stage_rows"] = 512
        profile.update(comm_block_m=128 if case.n == 3072 else 64, m_split=1, export_core_count=0,
                       local_copy_tile_rows=8 if case.n == 3072 else 4)
    else:
        profile.update(comm_interval=1, local_copy_tile_rows=1 if case.k == 3072 else 2)
    return profile


def compatible(case, t):
    if (t["n0"] != 256 or t["k0"] != 256 or t["m0"] not in (128, 256)
            or t["workspace_stages"] != 2 or t["self_copy_cores"] != 1):
        return False
    if case.operator == "alltoallv_gmm":
        return (t["comm_block_m"] in (32, 64, 128) and t["local_copy_tile_rows"] in (2, 4, 8, 16)
                and t["stage_rows"] > 0 and t["m_split"] == 1 and t["export_core_count"] == 0)
    return (t["stage_rows"] == t["m0"] and t["comm_interval"] == 1
            and t["local_copy_tile_rows"] in (1, 2, 4, 8))


def candidates(case, universe, limit):
    anchor = seed(case)
    if anchor not in universe:
        raise ValueError("the V3 seed did not pass the native tiling constraints")
    # The fixed forward kernel indexes whole experts, bypassing the generic
    # stage scheduler. Keep the measured seed first, including its stage_rows.
    unique = {}
    for t in [anchor, *universe]:
        if compatible(case, t):
            key = tuple(sorted((k, v) for k, v in t.items()
                               if k != "stage_rows" or case.operator != "alltoallv_gmm"))
            unique.setdefault(key, t)
    count = len(unique)
    rest = list(unique.values())[1:]
    if count > limit:
        random.Random(case.seed).shuffle(rest)
    return [anchor, *rest[:limit - 1]], count


@cache
def build_identity(package):
    """Hash the loaded extension once per worker, never a directory glob."""
    folder = Path(package.__file__).resolve().parent
    info = json.loads((folder / "_build_info.json").read_bytes())
    extension = Path(importlib.import_module(package.__name__ + "._C").__file__).resolve()
    if extension.parent != folder or info.get("canonical_v3") is not True:
        raise RuntimeError("expected the installed canonical V3 extension")
    with extension.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def tuning_schedule(profiles, args):
    """Include the search in the worker's existing per-case agreement."""
    token = _schedule.set(dict(profiles=profiles, limit=args.candidates, top=args.top,
                               iterations=args.iterations, repeats=args.repeats, peak=args.peak_tflops))
    try:
        yield
    finally:
        _schedule.reset(token)


def agree(torch, device, payload, error=None):
    """Exchange fixed-size decisions even if local validation failed."""
    dist = torch.distributed
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    target = "cpu" if dist.get_backend() == "gloo" else device
    entry = torch.tensor([int(error is None), *hashlib.sha256(data).digest()], dtype=torch.int32, device=target)
    peers = [torch.empty_like(entry) for _ in range(dist.get_world_size())]
    dist.all_gather(peers, entry)
    if error is not None or not all(torch.equal(item, entry) for item in peers):
        raise RuntimeError(error or "inconsistent V3 case, build or tuning schedule across ranks")


def bind(case, rank, package, torch, device, table, x, w, local, glob, out):
    """Validate the full CPU oracle and agree once, outside timed callbacks."""
    dist = torch.distributed
    tiles = importlib.import_module(package.__name__ + "._tiling")
    config = package.get_udma_config()
    fwd = case.operator == "alltoallv_gmm"
    op = tiles.ALL_TO_ALLV if fwd else tiles.GROUPED_MATMUL
    p, g = case.ep_size, case.local_experts
    received = int(table[:, rank*g:(rank+1)*g].sum())
    profile = case.tiling if case.tiling is not None else seed(case)
    error = None
    identity = None
    schedule = _schedule.get()

    def wire(values):
        normalized = tiles.validate_tiling(op, values, m=x.shape[0], k=case.k, n=case.n,
                                           world_size=p, aic_cores=32, workspace_bytes=config.workspace_data_bytes)
        if not compatible(case, normalized):
            raise ValueError("unsupported V3 tiling")
        return [normalized[key] for key in tiles.TILING_FIELDS[op]]

    try:
        validate_route(case, table)
        ops = torch.ops.deep_ep_ep_gmm_fused
        if not hasattr(ops, "_uniform_forward_out") or not hasattr(ops, "_canonical_reverse_out"):
            raise RuntimeError("rebuild with DEEPEP_EP_GMM_V3=ON")
        native = ops._uniform_forward_out if fwd else ops._canonical_reverse_out
        identity = build_identity(package)
        if (dist.get_world_size() != p or config.world_size != p or config.rank != rank or dist.get_rank() != rank
                or config.ranks_per_node != 8 or config.workspace_data_bytes != 512 << 20
                or config.pipeline_chunks not in (-1, 2)
                or torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num != 32):
            raise ValueError("V3 requires one full 32-AIC EP world, 8 ranks/node, 512 MiB and two pipeline chunks")
        if (tuple(x.shape) != (case.m if fwd else received, case.k)
                or tuple(out.shape) != (received if fwd else case.m, case.n) or not out.is_contiguous()):
            raise ValueError("V3 input/output rows or strides do not match this rank")
        args = wire(profile)
        if schedule is not None:
            for candidate in schedule["profiles"]:
                wire(candidate)
    except (RuntimeError, ValueError, TypeError, AttributeError, ImportError, OSError, KeyError) as exc:
        error = str(exc)

    # Match even on unsupported builds. No rank may silently use the generic
    # protocol while another rank has already entered a fixed-layout kernel.
    agree(torch, device, [replace(case, tiling=profile).record(), config.pipeline_chunks,
                          identity, tiles.TILING_FIELDS[op], schedule], error)

    def select(profile):
        nonlocal args
        args = wire(seed(case) if profile is None else profile)

    def call():
        if fwd:
            return native(x, w, local, glob, p, p*g, received, out, args)
        return native(x, w, local, glob, out, args)

    call.set_tiling = select
    call.extension_sha256 = identity
    return call
