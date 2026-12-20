# Copyright (c) 2026, Lu Lu
"""EP64 low-latency input views and packed weights for A8W4 and native A4W4."""

from __future__ import annotations


# Checked by the C++ static assertions in mega_moe_ht/mega_moe.hpp.
# Both precisions reserve 1024 rows, including when the public capacity is smaller.
# E448 has an extra local expert and a larger routing metadata table.
LL_LAYOUTS = {
    384: dict(
        capacity=478150656, combine=67257344, combine_bytes=2 * 1024 * 6 * 5120 * 2,
        x=229298176, x_sf=234541056, topk_idx=234704896, topk_weights=234754048,
        x_fp4=473931776, x_fp4_sf=476553216,
    ),
    448: dict(
        capacity=482344960, combine=67257344, combine_bytes=2 * 1024 * 6 * 5120 * 2,
        x=234019328, x_sf=239262208, topk_idx=239426048, topk_weights=239475200,
        x_fp4=478654976, x_fp4_sf=481276416,
    ),
}


def _pack_routed(tiled_nd, scale):
    """Translate DeepEP K512 tiles and blocked E8M0 pairs to the LL weight stream."""
    import torch

    from .api import _untile_fp4_weight

    # Both LL prologues consume K32 strips of 16 packed bytes. The BS32
    # interleaving affects only the AIV's UB staging, not the GM weight order.
    # Gate and up are already interleaved in the prepared tiled L1 projection.
    weight = _untile_fp4_weight(tiled_nd)
    experts, n, width = weight.shape
    w = weight.reshape(experts, n // 256, 256, width // 16, 16).transpose(2, 3).contiguous()

    # The LL AIV expands to E4M3 divided by 64. Compensate the two E8M0
    # bytes independently, including exponent zero. Preserve the NaN code.
    raw = scale.view(torch.uint8)
    special = raw == 255
    if not ((raw <= 248) | special).all().item():
        raise ValueError("LL FP4 weight scale exponents must be in 0..248 or 255")
    sf = torch.where(special, raw, raw + 6).contiguous().view(torch.int16)
    return w, sf.reshape(experts, n // 256, width // 32, 256)


def _pack_weights(weights, device, local_experts, native_a4):
    import torch

    from .ht_a4 import _pack

    if not native_a4:
        import torch_npu

    # A4W4 receives both projections as planar ND. A8W4 receives tagged
    # tiled routed weights and planar shared weights in NZ storage.
    packed = []
    for idx, (n, k) in enumerate(((4608, 5120), (5120, 2304)) * 2):
        weight, scale = weights[2 * idx : 2 * idx + 2]
        routed = idx < 2
        experts = local_experts if routed else 1
        width = k // 2 if routed else k
        if (weight.device != device or weight.dtype != (torch.uint8 if routed else torch.float8_e4m3fn)
                or tuple(weight.shape) != (experts, n, width)):
            raise ValueError(f"LL expected {'FP4' if routed else 'FP8'} weights [{experts},{n},{width}] on {device}")
        if (scale.device != device or scale.dtype != torch.float8_e8m0fnu or not scale.is_contiguous()
                or tuple(scale.shape) != (experts, n, k // 64, 2)):
            raise ValueError(f"LL expected contiguous E8M0 scales [{experts},{n},{k // 64},2] on {device}")
        if native_a4:
            # Native FP4 consumes K64 strips (32 bytes) and unmodified E8M0.
            packed.extend(_pack(weight, scale, idx in (0, 2)))
        else:
            nd = torch_npu.npu_format_cast(weight, 2)
            packed.extend(_pack_routed(nd, scale) if routed else _pack(nd, scale, idx == 2))
    return packed


def _group_and_hosts(owner):
    import torch.distributed as dist

    from deep_ep._runtime import _host_boot_id
    from deep_ep._store import StoreGroup

    if not dist.is_initialized():
        raise RuntimeError("Initialize an EP64 HCCL ProcessGroup before constructing an LL buffer")
    store = isinstance(owner.group, StoreGroup)
    group = dist.group.WORLD if store else owner.group
    if dist.get_world_size(group) != 64 or owner.group.size() != 64:
        raise ValueError("LL requires a 64-rank HCCL group matching the buffer")
    local = (dist.get_rank(group), _host_boot_id())
    if store:
        peers = owner.group.all_gather(local, "LL HCCL rank and host mapping")
    else:
        peers = [None] * 64
        dist.all_gather_object(peers, local, group=group)
    if any(rank != i or not host for i, (rank, host) in enumerate(peers)):
        raise ValueError("LL requires matching HCCL ranks and a valid Linux boot ID on every host")
    hosts = {}
    rank_hosts = [hosts.setdefault(host, len(hosts)) for _, host in peers]
    return group, rank_hosts


class LlA8:
    """Own a registered LL window, its peer channels and the warmup weight cache."""

    def __init__(self, owner, ext):
        import torch
        import torch.distributed as dist

        from .validation import collective_check

        if (owner.num_experts not in LL_LAYOUTS or owner.mma_type not in ("fp8xfp4", "fp4xfp4")
                or (owner.num_shared_experts, owner.hidden, owner.intermediate_hidden, owner.num_topk)
                != (1, 5120, 2304, 6)
                or not 1 <= owner.num_max_tokens_per_rank <= 1024 or owner.variable_token_counts
                or not owner.route_weight_before_quant):
            raise ValueError("LL requires fixed EP64 A8W4/A4W4 E384/448 S1 H5120 I2304 TopK6 with capacity <=1024")

        layout = LL_LAYOUTS[owner.num_experts]
        self.native_a4 = owner.mma_type == "fp4xfp4"
        self.local_experts = owner.num_experts // 64
        group, rank_hosts = _group_and_hosts(owner)
        rank = owner._runtime.rank
        comm = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        self.ext = ext
        self.transport = ext.LlTransport(comm, rank, layout["capacity"], rank_hosts)
        self.sources = self.packed = None
        error = None
        try:
            buffer = self.transport.buffer
            # Registration zeroes the control region. Set only the two BF16
            # sentinel banks, before any other rank may post a remote store.
            buffer.narrow(0, layout["combine"], layout["combine_bytes"]).fill_(255)
            self.counts = torch.empty(self.local_experts, dtype=torch.int32, device=owner._device)

            def view(key, dtype, width):
                rows = owner.num_max_tokens_per_rank
                raw = buffer.narrow(0, layout[key], rows * width * dtype.itemsize)
                return raw.view(dtype).reshape(rows, width)

            owner.x = view("x", torch.float8_e4m3fn, 5120)
            owner.x_sf = view("x_sf", torch.float8_e8m0fnu, 160)
            if self.native_a4:
                # Shared experts still read the independent MXFP8 activation.
                owner.x_fp4 = view("x_fp4", torch.uint8, 2560)
                owner.x_fp4_sf = view("x_fp4_sf", torch.float8_e8m0fnu, 160)
            # LL reserves eight bytes per index but reads compact int32 IDs.
            owner.topk_idx = view("topk_idx", torch.int32, 6)
            owner.topk_weights = view("topk_weights", torch.float32, 6)
            self.inputs = self._inputs(owner)
            torch.npu.synchronize(owner._device)
        except Exception as failure:
            error = str(failure) or type(failure).__name__
        collective_check(owner.group, "initialize EP64 LL workspace", error)
        dist.barrier(group=group)

    def _inputs(self, owner):
        common = owner.x, owner.x_sf, owner.topk_idx, owner.topk_weights
        return common + (owner.x_fp4, owner.x_fp4_sf) if self.native_a4 else common

    def forward(self, owner, bs, weights, out, timer, clamp, capturing, *, return_counts=False):
        import torch

        if any(a is not b for a, b in zip(self.inputs, self._inputs(owner))):
            raise ValueError("Populate the LL input views in place")
        if not 1 <= bs <= owner.num_max_tokens_per_rank:
            raise ValueError("LL batch size exceeds the registered input views")
        if out is None:
            out = torch.empty((bs, 5120), dtype=torch.bfloat16, device=owner._device)
        versions = tuple(None if t.is_inference() else t._version for t in weights)
        if (self.sources is None or self.versions != versions or
                any(a is not b for a, b in zip(weights, self.sources))):
            if capturing:
                raise RuntimeError("Prepare LL weights with a warmup call before capture")
            self.packed = _pack_weights(weights, owner._device, self.local_experts, self.native_a4)
            self.sources = weights
            self.versions = versions
        # Explicit forwards return an owned result. The in-place API may
        # reuse scratch because it consumes counts on this stream before reuse.
        counts = torch.empty_like(self.counts) if return_counts else self.counts
        self.ext.ll_a8_forward(self.transport, bs, self.packed, out, counts, timer, clamp, self.native_a4)
        return out, counts
