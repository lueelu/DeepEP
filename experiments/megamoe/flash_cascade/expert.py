# Adapted from mega_test 6bf1c8b, backend/flash_cascade.py.
"""Local Flash experts for a BF16-token HCCL cascade on Ascend A5.

Routed weights are raw ND packed E2M1, shared weights are ND E4M3. The two
projections store [2I,H] gate then up, and [H,I] down, with K halved for FP4.
Both use [N,K/64,2] E8M0 scales. No communication or fused MoE calls here.
"""

from typing import NamedTuple

import torch


class _A8W4Projection(NamedTuple):
    # Keep the expert dimension of the NZ storage even for one expert.
    data: torch.Tensor
    scale: torch.Tensor


def _projection(pair, *, shared):
    data, sf = pair
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    if sf.ndim == 4 and sf.shape[0] == 1:
        sf = sf[0]
    expected = torch.float8_e4m3fn if shared else torch.uint8
    if data.ndim != 2 or data.dtype != expected or not data.is_contiguous():
        raise ValueError(f"expected one contiguous ND {expected} projection")
    n, width = data.shape
    k = width if shared else width * 2
    if not n or not k or k % 64 or sf.shape != (n, k // 64, 2):
        raise ValueError("expected one pair of E8M0 bytes per 64 logical K channels")
    if sf.device != data.device or not sf.is_contiguous() or sf.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise ValueError("expected contiguous E8M0 scales on the weight device")
    # Ascend low-bit matmuls and format casts may interpret a contiguous
    # expert view as the base of its storage. Materialize nonzero offsets.
    if data.storage_offset():
        data = data.clone()
    if sf.storage_offset():
        sf = sf.view(torch.uint8).clone().view(sf.dtype)
    return data, sf


def _prepare_routed(pair, mode):
    if isinstance(pair, _A8W4Projection):
        if mode != "a8w4":
            raise ValueError("A8W4 NZ weights cannot be used for A4W4")
        return pair
    data, sf = _projection(pair, shared=False)
    if mode == "a4w4":
        return data, sf
    import torch_npu

    nz = torch_npu.npu_format_cast(
        data.unsqueeze(0), 29, customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2
    )
    return _A8W4Projection(nz, sf.view(torch.float8_e8m0fnu).unsqueeze(0))


def prepare_expert_weights(w1, w2, *, routed_mode="a8w4"):
    """Prepare a single routed expert once, outside the measured iterations."""
    if routed_mode not in ("a4w4", "a8w4"):
        raise ValueError("routed_mode must be a4w4 or a8w4")
    return _prepare_routed(w1, routed_mode), _prepare_routed(w2, routed_mode)


def _mxfp8(x):
    # Match DeepGEMM's ceil_pow2(max(amax, 1e-4) / 448). The default MX
    # quantizer can choose a different exponent. Keep post-SwiGLU values FP32.
    rows, k = x.shape
    blocks = x.float().reshape(rows, k // 32, 32)
    peak = blocks.abs().amax(-1).clamp_min(1e-4)
    bits = peak.contiguous().view(torch.int32)
    # 448 = 1.75 * 2**8. Carry only when the mantissa exceeds 0.75.
    exponent = (bits + 0x001FFFFF) // (1 << 23) - 8
    inverse = ((254 - exponent) * (1 << 23)).view(torch.float32)
    data = (blocks * inverse.unsqueeze(-1)).reshape(rows, k).to(torch.float8_e4m3fn)
    return data, exponent.to(torch.uint8).reshape(rows, k // 64, 2)


def _matmul(x, projection, counts, *, fp4):
    import torch_npu

    if fp4:
        data, scale = torch_npu.npu_dynamic_mx_quant(
            x, dst_type=torch_npu.float4_e2m1fn_x2, block_size=32, scale_alg=2, dst_type_max=7.25
        )
    else:
        data, scale = _mxfp8(x)
    weight, sf = projection
    if isinstance(projection, _A8W4Projection):
        # W4A8 uses the mixed-precision GMM antiquantization interface.
        return torch_npu.npu_grouped_matmul(
            x=[data],
            weight=[weight.transpose(1, 2)],
            antiquant_scale=[sf.transpose(1, 2)],
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            per_token_scale=[scale],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            group_list=counts,
            group_type=0,
            group_list_type=1,
            split_item=2,
            output_dtype=torch.bfloat16,
        )[0]

    attrs = {}
    if fp4:
        attrs = dict(x1_dtype=torch_npu.float4_e2m1fn_x2, x2_dtype=torch_npu.float4_e2m1fn_x2)
    # QuantMatmul infers transposition from strides. Do not make these
    # transposed views contiguous or transpose the paired E8M0 trailing axis.
    return torch_npu.npu_quant_matmul(
        data,
        weight.T,
        sf.view(torch.uint8).transpose(0, 1),
        pertoken_scale=scale,
        group_sizes=[1, 1, 32],
        output_dtype=torch.bfloat16,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        **attrs,
    )


def expert_forward(x, w1, w2, *, route_weight=None, routed_mode="a8w4"):
    """Compute one routed A4W4/A8W4 expert or one shared A8W8 expert.

    x is BF16 [rows,H]. A float32 [rows] route_weight selects routed
    execution. None selects shared execution, independent of routed_mode.
    The BF16 [rows,H] result already includes any route weighting.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.shape[1] or x.shape[1] % 64:
        raise ValueError("x must be BF16 [rows,H] with H divisible by 64")
    if routed_mode not in ("a4w4", "a8w4"):
        raise ValueError("routed_mode must be a4w4 or a8w4")
    rows, hidden = x.shape
    shared = route_weight is None
    if not shared and (
        route_weight.shape != (rows,) or route_weight.dtype != torch.float32 or route_weight.device != x.device
    ):
        raise ValueError("route_weight must be FP32 [rows] on the input device")
    if rows == 0:
        return torch.empty_like(x)
    if shared:
        first, second = _projection(w1, shared=True), _projection(w2, shared=True)
    else:
        first, second = prepare_expert_weights(w1, w2, routed_mode=routed_mode)
    factor = 1 if shared else 2
    intermediate = second[0].shape[-1] * factor
    if (
        first[0].shape[-2:] != (2 * intermediate, hidden // factor)
        or second[0].shape[-2] != hidden
        or first[0].device != x.device
        or second[0].device != x.device
    ):
        raise ValueError("expected [2I,H] gate/up and [H,I] down projections on the input device")
    fp4 = not shared and routed_mode == "a4w4"
    counts = torch.full((1,), rows, dtype=torch.int64, device=x.device) if not shared and not fp4 else None
    projected = _matmul(x.clone() if x.storage_offset() else x.contiguous(), first, counts, fp4=fp4)
    gate, up = projected.float().chunk(2, dim=-1)
    gate = gate.clamp(max=10.0)
    activated = gate / (1.0 + torch.exp((-gate).clamp(max=80.0))) * up.clamp(-10.0, 10.0)
    if not shared:
        activated *= route_weight[:, None]
    return _matmul(activated, second, counts, fp4=fp4)
