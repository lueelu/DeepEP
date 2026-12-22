# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

"""MegaMoE backend dispatch policy (Roofline-calibrated EP/shape/BS selection with automatic MTE fallback)."""

from __future__ import annotations

import math
import os

# Maximum per-rank BS supported by URMA symmetric layouts.
URMA_MAX_BS: int = 16384


def get_backend_override() -> str | None:
    raw = os.environ.get("DEEPEP_MEGAMOE_BACKEND", "").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("urma", "mte"):
        return raw
    raise ValueError("DEEPEP_MEGAMOE_BACKEND must be auto, urma, or mte")


def _product_board_id() -> int | None:
    try:
        from deep_ep._machine import board_id, physical_device

        return board_id(physical_device())
    except Exception:
        return None


def _board_supports_udma() -> bool:
    product = _product_board_id()
    # 0x6C is PCIe-only (mesh_pcie) without UDMA; POD/UBX boards support MTE+UDMA.
    return product != 0x6C


def _is_ubx_board() -> bool:
    # Board 0x44 identifies the UBX product; its implementation always uses URMA
    # (matching feat/roce-support), unless explicitly overridden or shape-unsupported.
    return _product_board_id() == 0x44


def urma_min_bs(world: int, intermediate: int, topk: int, num_shared_experts: int = 0) -> int | None:
    """Roofline-calibrated minimum per-rank BS where URMA outperforms MTE.

    Communication-to-compute ratio scales inversely with effective intermediate width
    I_eff = I * (1 + 0.15 * S). URMA amortizes its fixed route/pack/CV overhead once
    total routed tokens (BS * K) reach:
      - EP4: 4.0 * I_eff
      - EP8: 4.0 * I_eff * max(1.0, I_eff / 1792.0) ** 3

    Returns None for EP sizes without a calibrated performance crossover (e.g. EP16),
    which stay on MTE unless MTE cannot support the shape or exceeds its 1 GiB SHMEM limit.
    """
    if world not in (4, 8) or intermediate <= 0 or topk <= 0 or num_shared_experts < 0:
        return None
    i_eff = float(intermediate) * (1.0 + 0.15 * float(num_shared_experts))
    scale = 1.0 if world == 4 else max(1.0, i_eff / 1792.0) ** 3
    return math.ceil(4.0 * i_eff * scale / float(topk))


def urma_config_supported(
    ext,
    world: int,
    num_experts: int,
    max_tokens: int,
    topk: int,
    hidden: int,
    intermediate: int,
    mma_type: str,
    num_shared_experts: int,
) -> bool:
    if not hasattr(ext, "urma_shape_supported"):
        return False
    if mma_type != "fp8xfp4":
        return False
    if num_experts % world != 0:
        return False
    return bool(
        ext.urma_shape_supported(
            world,
            num_experts // world,
            max_tokens,
            topk,
            hidden,
            intermediate,
            True,
            num_shared_experts,
        )
    )


def mte_config_supported(
    world: int,
    num_experts: int,
    max_tokens: int,
    topk: int,
    hidden: int,
    intermediate: int,
    mma_type: str,
    num_shared_experts: int,
) -> bool:
    if mma_type not in ("fp8xfp4", "fp8xfp8"):
        return False
    if not (2 <= world <= 128 and 1 <= max_tokens <= 65536 and 1 <= topk <= 32):
        return False
    if num_experts % world != 0 or not (1 <= num_experts // world <= 128):
        return False
    if not (1024 <= hidden <= 8192 and hidden % 64 == 0):
        return False
    if not (256 <= intermediate <= 4096 and intermediate % 128 == 0):
        return False
    if not (0 <= num_shared_experts <= 8) or (num_shared_experts > 0 and mma_type != "fp8xfp4"):
        return False
    return True


def select_session_backend(
    ext,
    world: int,
    num_experts: int,
    max_tokens: int,
    topk: int,
    hidden: int,
    intermediate: int,
    mma_type: str,
    num_shared_experts: int,
) -> str:
    """Decide whether SymmBuffer initializes a URMA-capable session ('urma') or pure MTE ('mte')."""
    override = get_backend_override()
    if override == "mte":
        return "mte"
    if not urma_config_supported(
        ext, world, num_experts, max_tokens, topk, hidden, intermediate, mma_type, num_shared_experts
    ):
        return "mte"
    if not _board_supports_udma():
        return "mte"
    if override == "urma" or _is_ubx_board():
        return "urma"
    min_bs = urma_min_bs(world, intermediate, topk, num_shared_experts)
    if min_bs is not None and min_bs <= URMA_MAX_BS and max_tokens >= min_bs:
        return "urma"
    # If MTE cannot run this shape (e.g. intermediate > 4096, hidden < 1024, or >1GiB SHMEM) while URMA can, use URMA.
    if not mte_config_supported(
        world, num_experts, max_tokens, topk, hidden, intermediate, mma_type, num_shared_experts
    ):
        return "urma"
    if hasattr(ext, "buffer_size"):
        try:
            ext.buffer_size(world, num_experts // world, max_tokens, topk, hidden, False)
        except RuntimeError:
            return "urma"
    return "mte"


def select_call_backend(
    sym_buffer,
    bs: int,
    *,
    shared_dtype=None,
    compute_replay: bool = False,
) -> str:
    """Select 'urma' or 'mte' for a specific BS/call, falling back to 'mte' when unsupported."""
    if not getattr(sym_buffer, "_urma_capable", False):
        return "mte"
    if compute_replay:
        return "mte"
    import torch

    # Shared A8W4 (uint8 packed FP4) is unsupported on URMA -> automatic fallback to MTE.
    if shared_dtype is not None and shared_dtype == torch.uint8:
        return "mte"
    override = get_backend_override()
    if override == "mte":
        return "mte"
    if not getattr(sym_buffer, "_mte_capable", True):
        return "urma"
    mte_max = getattr(sym_buffer, "_mte_max_tokens", None)
    if mte_max is not None and bs > mte_max:
        return "urma"
    if override == "urma":
        return "urma"
    if _is_ubx_board():
        return "urma" if bs <= URMA_MAX_BS else "mte"
    world = sym_buffer.group.size()
    min_bs = urma_min_bs(
        world,
        getattr(sym_buffer, "intermediate_hidden", 0),
        getattr(sym_buffer, "num_topk", 0),
        getattr(sym_buffer, "num_shared_experts", 0),
    )
    if min_bs is None or min_bs > URMA_MAX_BS:
        return "mte"
    # Under variable_token_counts, ranks have independent local BS values and cannot do
    # a host collective on the hot/graph path; decide uniformly from buffer capacity.
    effective_bs = sym_buffer.num_max_tokens_per_rank if sym_buffer.variable_token_counts else bs
    if min_bs <= effective_bs <= URMA_MAX_BS:
        return "urma"
    return "mte"
