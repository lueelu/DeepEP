# Adapted from DeepGEMM-Ascend-public 2b14c07, deep_gemm/mega/inference.py
# and tests/test_mega_mhc.py.
#
# MIT License
#
# Copyright (c) 2026 DeepSeek
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Zero-copy MegaMHC destinations and an eager Torch shifted-mHC implementation.

Pass **buffer.mhc_outputs(T) to a compatible fused producer or to mega_mhc
below. The Torch path launches multiple operations and uses temporary tensors.
All writes run on the caller's current stream. Submit the subsequent MegaMoE
forward on the same stream, or order the streams explicitly.
"""


def _check(name, tensor, shape, dtype, device, *, column=False):
    if getattr(tensor, "dtype", None) != dtype or tensor.device != device or tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, dtype {dtype} and device {device}")
    if column:
        if tensor.stride(0) != 1 or tensor.stride(1) < shape[0] or tensor.stride(1) % 4:
            raise ValueError(f"{name} must be column-major with a padded leading dimension divisible by 4")
    elif not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _check_writes(outputs, inputs=()):
    """Reject overlapping destinations, allowing disjoint views of one allocation."""
    spans = []
    for writable, tensors in ((False, inputs), (True, outputs)):
        for t in tensors:
            if t is None or t.device.type == "meta" or not t.numel():
                continue
            start = t.data_ptr()
            end = start + t.element_size() * (1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride())))
            if writable and any(start < right and left < end for left, right in spans):
                raise ValueError("MegaMHC outputs must not overlap any inputs or other outputs")
            spans.append((start, end))


def mhc_outputs(buffer, num_tokens, *, use_a4=None):
    """Borrow row-major outputs for deep_gemm.mega_mhc or DeepEP's Torch producer.

    A4W4 supplies both FP4 and FP8 even for S0. Each int16 word aliases two
    consecutive E8M0 bytes. Retain the buffer until its consumers complete.
    """
    import torch

    buffer._check_ready()
    capacity, hidden = buffer.num_max_tokens_per_rank, buffer.hidden
    if type(num_tokens) is not int or not 0 <= num_tokens <= capacity:
        raise ValueError(f"num_tokens must be an integer in [0, {capacity}]")
    if buffer.mma_type not in ("fp4xfp4", "fp8xfp4", "fp8xfp8") or hidden % 64:
        raise ValueError("MegaMHC requires a quantized buffer and hidden divisible by 64")
    a4 = buffer.mma_type == "fp4xfp4"
    if use_a4 is not None and use_a4 is not a4:
        raise ValueError("use_a4 must match the buffer's activation precision")

    def rows(name, width, dtype):
        tensor = getattr(buffer, name)
        _check(name, tensor, (capacity, width), dtype, buffer._device)
        return tensor[:num_tokens]

    outputs = dict(
        y_fp8=rows("x", hidden, torch.float8_e4m3fn),
        y_fp8_routed_sf=rows("x_sf", hidden // 32, torch.float8_e8m0fnu).view(torch.int16),
        y_fp4=rows("x_fp4", hidden // 2, torch.uint8).view(torch.int8) if a4 else None,
        y_routed_sf=rows("x_fp4_sf", hidden // 32, torch.float8_e8m0fnu).view(torch.int16) if a4 else None,
    )
    _check_writes(outputs.values())
    return outputs


def _fp4(y):
    import torch

    if y.device.type == "npu":
        import torch_npu

        data, scale = torch_npu.npu_dynamic_mx_quant(
            y, dst_type=torch_npu.float4_e2m1fn_x2, block_size=32, scale_alg=2, dst_type_max=7.25
        )
        rows, hidden = y.shape
        return data.view(torch.int8).reshape(rows, hidden // 2), scale.contiguous().view(torch.int16).reshape(
            rows, hidden // 64
        )

    # Torch reference for CPU tests. Round E2M1 midpoint ties to even.
    blocks = y.float().reshape(y.shape[0], -1, 32)
    bits = (blocks.abs().amax(-1) * (1.0 / 7.25)).contiguous().view(torch.int32)
    sf = torch.where(bits < 2**23, 0, (bits + 2**23 - 1) // 2**23)
    inverse = ((254 - sf) * 2**23).view(torch.float32)
    values = (blocks * inverse.unsqueeze(-1)).reshape_as(y)
    mag = values.abs()
    cuts = mag.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    codes = torch.bucketize(mag, cuts).to(torch.uint8)
    codes += ((mag == 0.75) | (mag == 1.75) | (mag == 3.5)).to(torch.uint8)
    codes |= torch.signbit(values).to(torch.uint8) * 8
    packed = codes[:, ::2] | (codes[:, 1::2] * 16)
    return packed.view(torch.int8), sf.to(torch.uint8).view(torch.int16)


def _quantize(y, y_fp8, fp8_sf, y_fp4, fp4_sf):
    import torch

    if y_fp4 is not None:
        data, scales = _fp4(y)
        y_fp4.copy_(data)
        fp4_sf.copy_(scales)
    if y_fp8 is not None:
        blocks = y.float().reshape(y.shape[0], -1, 32)
        # ceil_pow2(max(peak, 1e-4) / 448), using the 1.75 significand
        # boundary directly. Integer floor division also works on torch_npu.
        bits = blocks.abs().amax(-1).clamp_min(1e-4).contiguous().view(torch.int32)
        sf = (bits + 0x001FFFFF) // 2**23 - 8
        inverse = ((254 - sf) * 2**23).view(torch.float32)
        data = (blocks * inverse.unsqueeze(-1)).reshape_as(y)
        y_fp8.copy_(data.to(torch.float8_e4m3fn))
        fp8_sf.copy_(sf.to(torch.uint8).view(torch.int16))


def quantize_mhc_input(buffer, y_bf16):
    """Fill buffered MX inputs from the same finite BF16 [T,H] normalized activation."""
    import torch

    if getattr(y_bf16, "ndim", None) != 2:
        raise ValueError("y_bf16 must have shape [T, H]")
    rows = y_bf16.shape[0]
    outputs = mhc_outputs(buffer, rows)
    _check("y_bf16", y_bf16, (rows, buffer.hidden), torch.bfloat16, buffer._device)
    _check_writes(outputs.values(), (y_bf16,))
    if rows:
        with torch.no_grad():
            _quantize(y_bf16, outputs["y_fp8"], outputs["y_fp8_routed_sf"], outputs["y_fp4"], outputs["y_routed_sf"])


def mega_mhc(
    x, residual, shifted_prev_mix, post_mix, comb_res_mix, fn, mix_scales, mix_bases,
    hc_mult, hc_norm_eps, hc_pre_eps, hc_post_scale, sinkhorn_eps, num_sinkhorn_iters,
    rmsnorm_weight, rmsnorm_eps, rmsnorm_scale,
    new_residual, new_prev_mix, new_post_mix, new_comb_res_mix,
    y_bf16=None, y_fp8=None, y_gemm_sf=None, y_routed_sf=None, y_shared_sf=None,
    shared_sf_block_m=0, y_fp4=None, y_fp8_gemm_sf=None, y_fp8_routed_sf=None,
):
    """Shifted four-way mHC, RMSNorm and optional MX quantization, in place.

    Eager inference for finite inputs. Matmuls use the current Torch precision
    policy. Uses DeepGEMM's argument order and row/column-major scale layouts.
    For normalized BF16 inputs alone, call quantize_mhc_input instead.
    """
    import torch

    if getattr(x, "ndim", None) != 2 or x.shape[1] <= 0 or x.shape[1] % 1024:
        raise ValueError("x must have shape [T, H] with positive H divisible by 1024")
    if hc_mult != 4 or type(num_sinkhorn_iters) is not int or num_sinkhorn_iters < 1:
        raise ValueError("hc_mult must be 4 and num_sinkhorn_iters must be a positive integer")
    if y_shared_sf is not None or shared_sf_block_m != 0:
        raise ValueError("Separate shared SF is unsupported, shared_sf_block_m must be zero")
    if y_bf16 is None and y_fp4 is None and y_fp8 is None:
        raise ValueError("Supply at least one of y_bf16, y_fp4 and y_fp8")
    rows, hidden = x.shape
    bf16, fp32 = torch.bfloat16, torch.float32
    for name, tensor, shape, dtype in (
        ("x", x, (rows, hidden), bf16),
        ("residual", residual, (rows, 4, hidden), bf16),
        ("shifted_prev_mix", shifted_prev_mix, (rows, 4, 1), fp32),
        ("post_mix", post_mix, (rows, 4, 1), fp32),
        ("comb_res_mix", comb_res_mix, (rows, 4, 4), fp32),
        ("fn", fn, (24, 4 * hidden), fp32),
        ("mix_scales", mix_scales, (3,), fp32),
        ("mix_bases", mix_bases, (24,), fp32),
        ("rmsnorm_weight", rmsnorm_weight, (hidden,), bf16),
        ("new_residual", new_residual, (rows, 4, hidden), bf16),
        ("new_prev_mix", new_prev_mix, (rows, 4, 1), fp32),
        ("new_post_mix", new_post_mix, (rows, 4, 1), fp32),
        ("new_comb_res_mix", new_comb_res_mix, (rows, 4, 4), fp32),
    ):
        _check(name, tensor, shape, dtype, x.device)
    if y_bf16 is not None:
        _check("y_bf16", y_bf16, (rows, hidden), bf16, x.device)

    def scales(name, data, width, dtype, row, col):
        if (row is not None) + (col is not None) != int(data is not None):
            raise ValueError(f"{name} requires exactly one matching scale tensor")
        if data is None:
            return None
        _check(name, data, (rows, width), dtype, x.device)
        sf = row if row is not None else col
        _check(f"{name} scale", sf, (rows, hidden // 64), torch.int16, x.device, column=row is None)
        return sf

    # Historical FP8-only producers use unqualified scale names.
    if y_fp8 is not None and y_fp4 is None and y_fp8_routed_sf is None and y_fp8_gemm_sf is None:
        y_fp8_routed_sf, y_fp8_gemm_sf = y_routed_sf, y_gemm_sf
        y_routed_sf = y_gemm_sf = None
    fp8_sf = scales("y_fp8", y_fp8, hidden, torch.float8_e4m3fn, y_fp8_routed_sf, y_fp8_gemm_sf)
    fp4_sf = scales("y_fp4", y_fp4, hidden // 2, torch.int8, y_routed_sf, y_gemm_sf)
    _check_writes(
        (new_residual, new_prev_mix, new_post_mix, new_comb_res_mix, y_bf16, y_fp8, y_fp4, fp8_sf, fp4_sf),
        (x, residual, shifted_prev_mix, post_mix, comb_res_mix, fn, mix_scales, mix_bases, rmsnorm_weight),
    )
    if not rows:
        return
    with torch.no_grad():
        updated = x.float().unsqueeze(1) * post_mix + comb_res_mix.transpose(1, 2) @ residual.float()
        new_residual.copy_(updated)
        del updated
        state = new_residual.float()
        # The incoming pre-mix applies to this layer. The projected pre-mix
        # belongs to the next layer and must never feed this RMSNorm.
        norm_input = (state * shifted_prev_mix).sum(1).bfloat16().float()
        logits = state.flatten(1) @ fn.T
        logits *= torch.rsqrt(state.square().mean((1, 2)) + hc_norm_eps).unsqueeze(1)
        del state
        gains = torch.cat((mix_scales[0].expand(4), mix_scales[1].expand(4), mix_scales[2].expand(16)))
        logits = logits * gains + mix_bases
        new_prev_mix.copy_((logits[:, :4].sigmoid() + hc_pre_eps).unsqueeze(2))
        new_post_mix.copy_((logits[:, 4:8].sigmoid() * hc_post_scale).unsqueeze(2))
        matrix = logits[:, 8:].reshape(rows, 4, 4).softmax(-1) + sinkhorn_eps
        matrix /= matrix.sum(-2, keepdim=True) + sinkhorn_eps
        for _ in range(num_sinkhorn_iters - 1):
            matrix /= matrix.sum(-1, keepdim=True) + sinkhorn_eps
            matrix /= matrix.sum(-2, keepdim=True) + sinkhorn_eps
        new_comb_res_mix.copy_(matrix)
        norm_input *= torch.rsqrt(norm_input.square().mean(1, keepdim=True) + rmsnorm_eps)
        normalized = (norm_input * (rmsnorm_weight.float() * rmsnorm_scale)).bfloat16()
        if y_bf16 is not None:
            y_bf16.copy_(normalized)
        _quantize(normalized, y_fp8, fp8_sf, y_fp4, fp4_sf)
