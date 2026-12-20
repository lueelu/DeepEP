# Copyright (c) 2026, Lu Lu
"""Static EP8 MTE layout for native FP4 routed and FP8 shared projections."""

from __future__ import annotations

# Byte offsets in the EP8 E384 S1 HT workspace with capacity 1024.
# TopK reserves eight bytes per entry. DeepEP uses the first half as int32.
HT_LAYOUT = dict(
    capacity=465567744,
    combine=67257344,
    combine_bytes=2 * 1024 * 6 * 5120 * 2,
    x=222529024,
    x_sf=227771904,
    topk_idx=227935744,
    topk_weights=227984896,
    x_fp4=461743616,
    x_fp4_sf=464365056,
)


def _pack(weight, scales, gate_up):
    """Build NZ with 32-byte K strips and [N-block, K/64, 256] scale pairs."""
    import torch

    experts, n, width = weight.shape
    w = weight.view(torch.uint8)
    sf = scales.view(torch.int16).reshape(experts, n, -1)
    if gate_up:
        # Each 256-column issue consumes its own 128 gate and 128 up channels.
        w = w.reshape(experts, 2, n // 256, 128, width).transpose(1, 2).contiguous()
        sf = sf.reshape(experts, 2, n // 256, 128, -1).transpose(1, 2).contiguous()
    w = w.reshape(experts, n // 256, 256, width // 32, 32).transpose(2, 3).contiguous()
    # Native FP4 consumes unmodified E8M0 exponents.
    sf = sf.reshape(experts, n // 256, 256, -1).transpose(2, 3).contiguous()
    return w, sf


class HtA4:
    """Own the packed weights and borrow an aligned subwindow from the MTE session."""

    def __init__(self, owner, ext, address):
        import torch

        layout = HT_LAYOUT
        self.rank = owner._runtime.rank
        self.ext = ext
        self.buffer, self.offsets = ext.ht_a4_init(owner.x, address, layout["capacity"], self.rank)
        self.buffer.zero_()
        self.buffer.narrow(0, layout["combine"], layout["combine_bytes"]).fill_(255)
        self.counts = torch.empty(48, dtype=torch.int32, device=owner._device)
        self.sources = None
        self.packed = None

        def view(key, dtype, width):
            raw = self.buffer.narrow(0, layout[key], 1024 * width * dtype.itemsize)
            return raw.view(dtype).reshape(1024, width)

        # Inputs are populated directly by the caller, including both sets of scales.
        owner.x = view("x", torch.float8_e4m3fn, 5120)
        owner.x_sf = view("x_sf", torch.float8_e8m0fnu, 160)
        owner.x_fp4 = view("x_fp4", torch.uint8, 2560)
        owner.x_fp4_sf = view("x_fp4_sf", torch.float8_e8m0fnu, 160)
        owner.topk_idx = view("topk_idx", torch.int32, 6)
        owner.topk_weights = view("topk_weights", torch.float32, 6)
        self.inputs = self._inputs(owner)

    @staticmethod
    def _inputs(owner):
        return owner.x, owner.x_sf, owner.x_fp4, owner.x_fp4_sf, owner.topk_idx, owner.topk_weights

    def forward(self, owner, bs, weights, out, timer, clamp, capturing):
        if any(a is not b for a, b in zip(self.inputs, self._inputs(owner))):
            raise ValueError("Populate the HT input views in place")
        versions = tuple(None if t.is_inference() else t._version for t in weights)
        if (self.sources is None or self.versions != versions or
                any(a is not b for a, b in zip(weights, self.sources))):
            if capturing:
                raise RuntimeError("Prepare the HT weights with a warmup call before capture")
            # The first warmup runs on the same stream as later forwards.
            # Keep the source identities alive to prevent address reuse hits.
            self.packed = [t for i in (0, 2, 4, 6)
                           for t in _pack(weights[i], weights[i + 1], i in (0, 4))]
            self.sources = weights
            self.versions = versions
        self.ext.ht_a4_forward(self.buffer, self.offsets, self.rank, bs, self.packed, out,
                               self.counts, timer, clamp)
        return out, self.counts
