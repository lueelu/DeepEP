# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

"""Prepared per-expert TensorList weights with device pointer tables for MTE and URMA."""

from __future__ import annotations

from functools import wraps
from threading import RLock

from . import api


class WeightHandle:
    """Handle to one projection (L1 or L2) of a PreparedWeights owner."""

    def __init__(self, owner: PreparedWeights, index: int):
        self.owner = owner
        self.index = index


def _format_class(tensor):
    import torch_npu

    fmt = torch_npu.get_npu_format(tensor)
    return 2 if fmt in (0, 2) or (fmt == 30 and tensor.is_contiguous()) else fmt


def _fp4_cast(weight, fmt):
    import torch
    import torch_npu

    return torch_npu.npu_format_cast(
        weight, fmt, customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2
    )


def _expert_group(value):
    """Return a list of (weight, scale) pairs if `value` is a TensorList, else None."""
    sequences = (list, tuple)
    if isinstance(value, list):
        if not value:
            raise ValueError("Supply a nonempty list of expert weight entries")
        if all(isinstance(item, sequences) and len(item) == 2 for item in value):
            return list(value)
        # Allow a list of bare BF16 shared expert tensors [sw_0] without scales.
        import torch

        if all(isinstance(item, torch.Tensor) for item in value):
            return [(item, None) for item in value]
        raise ValueError("Supply a nonempty list of expert (weight, scale) pairs")
    if isinstance(value, tuple) and len(value) == 2:
        weights, scales = value
        if isinstance(weights, list) or isinstance(scales, list):
            if scales is None and isinstance(weights, list) and weights:
                return [(w, None) for w in weights]
            if (
                not isinstance(weights, sequences)
                or not isinstance(scales, sequences)
                or not weights
                or len(weights) != len(scales)
            ):
                raise ValueError("Supply nonempty parallel weight and scale sequences of equal length")
            return list(zip(weights, scales))
    return None


def _outside_capture(device):
    npu = api.npu_api()
    with npu.device(device):
        if getattr(npu, "is_current_stream_capturing", lambda: False)():
            raise RuntimeError("Expert weight preparation and updates require execution outside graph capture")


def _mutation(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            _outside_capture(self._device)
            return method(self, *args, **kwargs)

    return wrapped


def _normalize_single_entry(pair, shared: bool):
    import torch

    w, s = pair
    if not isinstance(w, torch.Tensor) or w.device.type != "npu":
        raise TypeError("Expert weight entries must be NPU torch.Tensor objects")
    if w.ndim == 2:
        w3 = w.unsqueeze(0)
    elif w.ndim == 3 and w.shape[0] == 1:
        w3 = w
    else:
        raise ValueError("TensorList entries require 2D [N, K] or [1, N, K] per-expert tensors")
    if w.dtype == torch.bfloat16:
        if not shared or s is not None:
            raise ValueError("BF16 TensorList entries are supported only for shared experts without scales")
        return w3.contiguous(), None
    if not isinstance(s, torch.Tensor) or s.device != w.device:
        raise TypeError("Quantized expert entries require (weight, scale) tensors on the same NPU")
    if w3.dtype == torch.int8:
        w3 = w3.view(torch.uint8)
    if w3.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise TypeError("Quantized expert weights must be packed FP4 int8/uint8 or FP8 E4M3")
    k = w3.shape[-1] * (2 if w3.dtype == torch.uint8 else 1)
    if k % 64 != 0:
        raise ValueError("Expert K dimension must be divisible by 64")
    expected_scale = (1, w3.shape[1], k // 64, 2)
    if s.ndim == 2 and s.dtype in (torch.int16, torch.int32):
        s = s.unsqueeze(0)
    elif s.ndim == 3 and s.dtype not in (torch.int16, torch.int32):
        s = s.unsqueeze(0)
    if s.dtype in (torch.int16, torch.int32):
        pack = 64 if s.dtype == torch.int16 else 128
        if k % pack != 0 or tuple(s.shape) != (1, w3.shape[1], k // pack):
            raise ValueError(f"Invalid packed scale shape {tuple(s.shape)}")
        s = s.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu).reshape(expected_scale)
    elif s.dtype == torch.uint8:
        s = s.contiguous().view(torch.float8_e8m0fnu).reshape(expected_scale)
    if s.dtype != torch.float8_e8m0fnu or tuple(s.shape) != expected_scale:
        raise ValueError(f"Expected E8M0 scale shape {expected_scale}, got {tuple(s.shape)} ({s.dtype})")
    return w3, s.contiguous()


def _prepare_single_expert_record(l1_entry, l2_entry, *, shared: bool, input_layout: str):
    """Build per-expert layouts:
    Returns dict mapping mode -> ((w1, s1), (w2, s2)):
      - 'tiled': MTE optimized layout (tiled FP4 NZ + blocked scales, or A8W8/shared layout)
      - 'fused': URMA / MTE legacy small-BS layout ([gate128, up128] standard NZ)
      - 'planar': MTE legacy large-BS layout ([gate | up] standard NZ)
    """
    import torch
    import torch_npu

    w1, s1 = _normalize_single_entry(l1_entry, shared)
    w2, s2 = _normalize_single_entry(l2_entry, shared)
    if w1.dtype != w2.dtype:
        raise TypeError("L1 and L2 expert weights must have the same dtype")
    if w1.dtype == torch.bfloat16:
        pair = ((w1, None), (w2, None))
        return {"tiled": pair, "fused": pair, "planar": pair}

    if input_layout != "nd":
        raise ValueError("input_layout currently supports 'nd' raw weights")
    if _format_class(w1) != 2 or _format_class(w2) != 2:
        raise ValueError("Prepare TensorList from raw ND weights (format 2)")

    def cast_single_fp4_nz(t3):
        # Cast 2D physical tensor so each expert owns an independent zero-offset NZ storage.
        phys = t3[0].contiguous()
        if phys.storage_offset():
            phys = phys.clone()
        nz2 = _fp4_cast(phys, 29)
        view3 = nz2.unsqueeze(0)
        view3._megamoe_nz_owner = nz2
        api._check_fp4_weight_format(nz2, "expert FP4 weight")
        return view3

    if shared:
        if w1.dtype == torch.uint8:
            sw1 = cast_single_fp4_nz(w1)
            sw2 = cast_single_fp4_nz(w2)
        else:
            phys1 = w1[0].contiguous()
            phys2 = w2[0].contiguous()
            nz1 = torch_npu.npu_format_cast(phys1, 29)
            nz2 = torch_npu.npu_format_cast(phys2, 29)
            api._check_shared_fp8_weight_format(nz1, "shared_l1_weights")
            api._check_shared_fp8_weight_format(nz2, "shared_l2_weights")
            sw1 = nz1.unsqueeze(0)
            sw2 = nz2.unsqueeze(0)
            sw1._megamoe_nz_owner = nz1
            sw2._megamoe_nz_owner = nz2
        pair = ((sw1, s1.clone()), (sw2, s2.clone()))
        return {"tiled": pair, "fused": pair, "planar": pair}

    if w1.dtype == torch.float8_e4m3fn:
        pair = ((w1.contiguous(), s1.clone()), (w2.contiguous(), s2.clone()))
        return {"tiled": pair, "fused": pair, "planar": pair}

    # Routed FP4 (uint8): prepare planar NZ, fused standard NZ (URMA / legacy<=256), and tiled NZ (MTE optimized).
    if w1.shape[1] % 256 != 0:
        raise ValueError("Routed FP4 GMM1 requires 2*intermediate divisible by 256")
    with torch.inference_mode(False):
        planar_w1 = cast_single_fp4_nz(w1)
        planar_s1 = s1.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
        std_w2 = cast_single_fp4_nz(w2)
        std_s2 = s2.view(torch.uint8).clone().view(torch.float8_e8m0fnu)

        interleaved_w1_nd = api._interleave_gate_up_128(w1)
        interleaved_s1_nd = api._interleave_gate_up_128(s1.view(torch.uint8)).view(torch.float8_e8m0fnu)
        fused_w1 = cast_single_fp4_nz(interleaved_w1_nd)
        fused_s1 = interleaved_s1_nd.view(torch.uint8).clone().view(torch.float8_e8m0fnu)

        if w2.shape[1] % 256 == 0:
            tiled_w1 = cast_single_fp4_nz(api._tilepack_fp4_for_nz_cast(interleaved_w1_nd))
            tiled_s1 = api._pack_weight_scale_blocks(interleaved_s1_nd)
            tiled_w2 = cast_single_fp4_nz(api._tilepack_fp4_for_nz_cast(w2))
            tiled_s2 = api._pack_weight_scale_blocks(s2)
            tiled_pair = ((tiled_w1, tiled_s1), (tiled_w2, tiled_s2))
        else:
            tiled_pair = ((fused_w1, fused_s1), (std_w2, std_s2))

    return {
        "tiled": tiled_pair,
        "fused": ((fused_w1, fused_s1), (std_w2, std_s2)),
        "planar": ((planar_w1, planar_s1), (std_w2, std_s2)),
    }


class PreparedWeights:
    """Owns prepared expert weights (TensorList or continuous) and pre-uploaded [4, E] device pointer tables."""

    def __init__(self, l1_weights, l2_weights, *, shared: bool = False, input_layout: str = "nd"):
        import torch

        g1, g2 = _expert_group(l1_weights), _expert_group(l2_weights)
        if (g1 is None) != (g2 is None):
            raise ValueError("Both L1 and L2 must be TensorLists or both must be continuous tensors")
        self.shared = bool(shared)
        self.list_mode = g1 is not None

        if self.list_mode:
            if len(g1) != len(g2):
                raise ValueError("L1 and L2 TensorLists must have the same expert count")
            first_w = g1[0][0]
            if not isinstance(first_w, torch.Tensor) or first_w.device.type != "npu":
                raise ValueError("Expert weights require NPU tensors")
            self._device = first_w.device
            _outside_capture(self._device)
            self._lock = RLock()
            self._records = [
                _prepare_single_expert_record(e1, e2, shared=self.shared, input_layout=input_layout)
                for e1, e2 in zip(g1, g2)
            ]
            self.count = len(self._records)
            self.tiled = (
                not self.shared
                and self._records[0]["tiled"][0][0].dtype == torch.uint8
                and self._records[0]["tiled"][1][0].shape[1] % 256 == 0
            )
            self.is_bf16 = self._records[0]["tiled"][0][0].dtype == torch.bfloat16
            self._tables = {}
            self._publish_tables()
            self._remember_storage()
        else:
            first_w = l1_weights[0] if isinstance(l1_weights, tuple) else l1_weights
            if not isinstance(first_w, torch.Tensor) or first_w.device.type != "npu":
                raise ValueError("Expert weights require NPU tensors")
            self._device = first_w.device
            _outside_capture(self._device)
            self._lock = RLock()
            tl1, tl2 = api.transform_weights_for_mega_moe(l1_weights, l2_weights, shared=self.shared)
            self._continuous = (tl1, tl2)
            w1 = tl1[0]
            self.count = 1 if w1.ndim == 2 else w1.shape[0]
            self.tiled = isinstance(tl1, api._RoutedWeightPair) and tl1.tiled
            self.is_bf16 = w1.dtype == torch.bfloat16
            self._tables = {}
            self.storage_bases = {
                t.untyped_storage().data_ptr()
                for pair in (tl1, tl2)
                for t in (pair.tensors() if isinstance(pair, api._RoutedWeightPair) else pair)
                if t is not None
            }

        self.l1 = WeightHandle(self, 0)
        self.l2 = WeightHandle(self, 1)

    def _remember_storage(self):
        bases = set()
        ptrs = []
        for rec in self._records:
            for mode in ("tiled", "fused", "planar"):
                for pair in rec[mode]:
                    for t in pair:
                        if t is not None:
                            owner = getattr(t, "_megamoe_nz_owner", t)
                            bases.add(owner.untyped_storage().data_ptr())
                            ptrs.append((owner.untyped_storage().data_ptr(), t.data_ptr(), t._version))
        self.storage_bases = bases
        self._snapshot = tuple(ptrs)

    def check_versions(self):
        if not self.list_mode:
            return True
        ptrs = []
        for rec in self._records:
            for mode in ("tiled", "fused", "planar"):
                for pair in rec[mode]:
                    for t in pair:
                        if t is not None:
                            owner = getattr(t, "_megamoe_nz_owner", t)
                            ptrs.append((owner.untyped_storage().data_ptr(), t.data_ptr(), t._version))
        if tuple(ptrs) != self._snapshot:
            raise ValueError("Prepared TensorList weights were modified or rebound in-place; prepare again")
        return True

    def _publish_tables(self):
        import torch

        if self.is_bf16:
            # S1 BF16 shared expert has count == 1 and no scales; passed directly without pointer table.
            return
        for mode in ("tiled", "fused", "planar"):
            rows = [
                [rec[mode][0][0].data_ptr() for rec in self._records],
                [rec[mode][1][0].data_ptr() for rec in self._records],
                [rec[mode][0][1].data_ptr() for rec in self._records],
                [rec[mode][1][1].data_ptr() for rec in self._records],
            ]
            host = torch.tensor(rows, dtype=torch.int64, device="cpu")
            if mode not in self._tables:
                self._tables[mode] = torch.empty((4, self.count), dtype=torch.int64, device=self._device)
            self._tables[mode].copy_(host)
        api.npu_api().current_stream(self._device).synchronize()

    @_mutation
    def update_experts(self, indices, l1_list, l2_list, *, input_layout: str = "nd"):
        if not self.list_mode:
            raise ValueError("update_experts requires a TensorList owner")
        g1, g2 = _expert_group(l1_list), _expert_group(l2_list)
        if g1 is None or g2 is None or len(g1) != len(g2) or len(g1) != len(indices):
            raise ValueError("Supply matching expert index and (weight, scale) lists")
        for idx, e1, e2 in zip(indices, g1, g2):
            if not (0 <= idx < self.count):
                raise ValueError(f"Expert index {idx} out of range [0, {self.count})")
            self._records[idx] = _prepare_single_expert_record(e1, e2, shared=self.shared, input_layout=input_layout)
        self._publish_tables()
        self._remember_storage()

    def select_for_call(self, mode: str):
        """Return (pair1, pair2, table_or_None) for mode in ('tiled', 'fused', 'planar')."""
        self.check_versions()
        if not self.list_mode:
            tl1, tl2 = self._continuous
            if isinstance(tl1, api._RoutedWeightPair):
                if mode == "tiled" and tl1.tiled:
                    return tl1.select(True), tl2.select(True), None
                stream = api.npu_api().current_stream(self._device)
                capturing = api.SymmBuffer._stream_is_capturing()
                p1 = tl1.select_legacy(mode == "fused", stream, capturing=capturing)
                p2 = tl2.select_legacy(True, stream, capturing=capturing) if tl2.tiled else tl2.select(True)
                return p1, p2, None
            return tl1, tl2, None
        pair1, pair2 = self._records[0][mode]
        if self.is_bf16:
            if self.count != 1:
                raise ValueError("BF16 shared expert TensorList supports at most 1 shared expert")
            return pair1, pair2, None
        return pair1, pair2, self._tables[mode]


def prepare_weights_for_mega_moe(
    l1_weights,
    l2_weights,
    *,
    shared: bool = False,
    input_layout: str = "nd",
) -> PreparedWeights:
    return PreparedWeights(l1_weights, l2_weights, shared=shared, input_layout=input_layout)
