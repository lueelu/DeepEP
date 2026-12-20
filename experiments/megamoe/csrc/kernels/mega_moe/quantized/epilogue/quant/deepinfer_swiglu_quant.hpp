// Copyright (c) 2026, Lu Lu
// Modified by Jimsu7 2026

// DeepInfer compatibility: FP32 SwiGLU -> MXFP8 or MXFP4, without an intermediate BF16 rounding.
// Scale rounding follows DeepGEMM-Ascend simd/mega_moe.hpp (MIT), adapted to separate
// gate/up UB tiles and compact row-major SF. Scheduling and completion remain with the caller.
#ifndef DEEPEP_OPTIMIZED_MEGAMOE_DEEPINFER_SWIGLU_QUANT_HPP
#define DEEPEP_OPTIMIZED_MEGAMOE_DEEPINFER_SWIGLU_QUANT_HPP
#if defined(__DAV_C310__)
#include <c_api/asc_simd.h>

namespace MegaMoeOptimizedImpl {
// Evaluate L*tanh(x/L) in FP32 registers. The near-zero path preserves tiny BF16 inputs.
__simd_callee__ inline void soft_bound(vector_float& x, float limit, vector_bool active) {
    vector_float z, numerator, denominator, magnitude, threshold;
    vector_bool small;
    asc_abs(magnitude, x, active);
    asc_duplicate_scalar(threshold, limit * 0.0009765625f);
    asc_lt(small, magnitude, threshold, active);
    asc_mul_scalar(z, x, 2.0f / limit, active);
    // Beyond |x/L|=10 the FP32 result has already rounded to +/-limit.
    asc_min_scalar(z, z, 20.0f, active);
    asc_exp(z, z, active);
    asc_add_scalar(numerator, z, -1.0f, active);
    asc_add_scalar(denominator, z, 1.0f, active);
    asc_div(z, numerator, denominator, active);
    asc_mul_scalar(z, z, limit, active);
    asc_select(x, x, z, small);
}

__simd_callee__ __attribute__((always_inline)) inline void round_to_e2m1(vector_float& value, vector_bool active) {
    vector_float magnitude, bias, rounded;
    vector_uint32_t exponent, sign, mask;
    asc_abs(magnitude, value, active);
    asc_min_scalar(magnitude, magnitude, 6.0f, active);
    asc_max_scalar(bias, magnitude, 1.0f, active);
    asc_duplicate_scalar(mask, 0x7f800000u);
    asc_and(exponent, reinterpret_cast<vector_uint32_t&>(bias), mask, active);
    // At these biases FP32 spacing is 0.5, 1, or 2. Addition rounds
    // exactly to the nearest even E2M1 level, including transition ties.
    asc_add_scalar(reinterpret_cast<vector_uint32_t&>(bias), exponent, 22u << 23, active);
    asc_add(rounded, magnitude, bias, active);
    asc_sub(rounded, rounded, bias, active);
    asc_duplicate_scalar(mask, 0x80000000u);
    asc_and(sign, reinterpret_cast<vector_uint32_t&>(value), mask, active);
    asc_or(reinterpret_cast<vector_uint32_t&>(value),
           reinterpret_cast<vector_uint32_t&>(rounded), sign, active);
}

// A pair of adjacent E2M1 codes becomes one ND byte, low nibble first.
// The preceding VF writes one code per byte. Compact 128 lanes at a time.
__simd_vf__ inline void PackMxFp4Codes(__ubuf__ uint8_t* data, uint32_t count)
{
    const auto mask = asc_create_mask_b16(PAT_VL64);
    for (uint32_t i = 0; i < count; i += 128U) {
        vector_uint16_t pairs, high;
        asc_loadalign(pairs, reinterpret_cast<__ubuf__ uint16_t*>(data + i));
        asc_shiftright_scalar(high, pairs, 4, mask);
        asc_or(pairs, pairs, high, mask);
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(data + i / 2U), pairs, mask);
    }
}

template <bool Soft, bool ApplyRouteWeight, bool NativeFp4 = false>
__simd_vf__ inline void DeepInferSwiGluQuant(__ubuf__ bfloat16_t* gateInput, __ubuf__ bfloat16_t* upInput,
                                             __ubuf__ uint8_t* output, __ubuf__ int16_t* scales,
                                             __ubuf__ float* routeWeights, uint32_t rows, uint32_t columns,
                                             uint32_t inputStride, uint32_t outputStride, float clamp)
{
    const vector_bool groupMask = asc_create_mask_b32(PAT_VL32);
    const vector_bool pairMask = asc_create_mask_b32(PAT_VL64);
    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, 0);
    vector_int32_t arange;
    vector_uint32_t highGroup, exponentMask, invBias;
    asc_arange(arange, 0);
    asc_add_scalar(highGroup, reinterpret_cast<vector_uint32_t&>(arange), 32, groupMask);
    asc_duplicate_scalar(exponentMask, 0x7f800000u);
    asc_duplicate_scalar(invBias, 0x7f000000u);
    for (uint32_t row = 0; row < rows; ++row) {
        vector_float routeWeight;
        if constexpr (ApplyRouteWeight) {
            auto pointer = routeWeights + row * 8U + 7U;
            asc_loadalign_brc_postupdate(routeWeight, pointer, 1);
        }
        for (uint32_t col = 0; col < columns; col += 128U) {
            vector_bfloat16_t gateBf16, upBf16;
            vector_float gate[2], up[2], value[2];
            asc_loadalign(gateBf16, gateInput + row * inputStride + col);
            asc_loadalign(upBf16, upInput + row * inputStride + col);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[0]), reinterpret_cast<vector_bfloat16_t&>(gate[1]),
                      zero, gateBf16);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[0]), reinterpret_cast<vector_bfloat16_t&>(up[1]), zero,
                      upBf16);
#pragma unroll
            for (uint32_t pair = 0; pair < 2; ++pair) {
                if constexpr (Soft) {
                    soft_bound(gate[pair], -clamp, pairMask);
                    soft_bound(up[pair], -clamp, pairMask);
                } else {
                    asc_min_scalar(gate[pair], gate[pair], clamp, pairMask);
                    asc_min_scalar(up[pair], up[pair], clamp, pairMask);
                    asc_max_scalar(up[pair], up[pair], -clamp, pairMask);
                }
                asc_exp_sub(value[pair], reinterpret_cast<vector_float&>(zero), gate[pair], pairMask);
                asc_add_scalar(value[pair], value[pair], 1.0f, pairMask);
                asc_div(value[pair], gate[pair], value[pair], pairMask);
                asc_mul(value[pair], value[pair], up[pair], pairMask);
                if constexpr (Soft) {
                    vector_bfloat16_t rounded;
                    asc_float2bfloat16_rn(rounded, value[pair], pairMask, ASC_POSITION_EVEN);
                    asc_bfloat162float(value[pair], rounded, pairMask, ASC_POSITION_EVEN);
                }
                if constexpr (ApplyRouteWeight) asc_mul(value[pair], value[pair], routeWeight, pairMask);
                vector_uint32_t bits[2];
                asc_abs(reinterpret_cast<vector_float&>(bits[0]), value[pair], pairMask);
                asc_gather(bits[1], bits[0], highGroup);
#pragma unroll
                for (uint32_t group = 0; group < 2; ++group) {
                    asc_reduce_max(bits[group], bits[group], groupMask);
                    asc_duplicate(bits[group], bits[group], pairMask);
                }
                asc_select(bits[0], bits[0], bits[1], groupMask);
                vector_uint32_t invScale;
                if constexpr (NativeFp4) {
                    vector_bool finite;
                    // DynamicMxQuantV3 scaleAlg=2 uses the rounded FP32 reciprocal product.
                    vector_bool zero_peak, normal;
                    vector_uint32_t ratio, rounded, zero, nan_recip;
                    asc_lt_scalar(finite, bits[0], 0x7f800000u, pairMask);
                    asc_eq_scalar(zero_peak, bits[0], 0u, pairMask);
                    asc_mul_scalar(reinterpret_cast<vector_float&>(ratio), reinterpret_cast<vector_float&>(bits[0]),
                                   1.0f / 7.25f, pairMask);
                    asc_ge_scalar(normal, ratio, 0x00800000u, pairMask);
                    asc_add_scalar(rounded, ratio, 0x007fffffu, pairMask);
                    asc_and(rounded, rounded, exponentMask, pairMask);
                    asc_duplicate_scalar(zero, 0u);
                    asc_select(bits[0], rounded, zero, normal);
                    asc_select(bits[0], bits[0], exponentMask, finite);
                    asc_sub(invScale, invBias, bits[0], pairMask);
                    asc_duplicate_scalar(nan_recip, 0x7f810000u);
                    asc_select(invScale, invScale, nan_recip, finite);
                    asc_select(invScale, zero, invScale, zero_peak);
                    asc_mul(value[pair], value[pair], reinterpret_cast<vector_float&>(invScale), pairMask);
                    round_to_e2m1(value[pair], pairMask);
                    vector_float mag;
                    vector_uint32_t code, sign, one, zeroCode;
                    vector_bool half, is_zero;
                    asc_abs(mag, value[pair], pairMask);
                    asc_eq_scalar(half, mag, 0.5f, pairMask);
                    asc_eq_scalar(is_zero, mag, 0.0f, pairMask);
                    asc_shiftright_scalar(code, reinterpret_cast<vector_uint32_t&>(mag), 22, pairMask);
                    asc_add_scalar(code, code, uint32_t(-252), pairMask);
                    asc_duplicate_scalar(one, 1u);
                    asc_duplicate_scalar(zeroCode, 0u);
                    asc_select(code, one, code, half);
                    asc_select(code, zeroCode, code, is_zero);
                    asc_shiftright_scalar(sign, reinterpret_cast<vector_uint32_t&>(value[pair]), 31, pairMask);
                    asc_shiftleft_scalar(sign, sign, 3, pairMask);
                    asc_or(code, code, sign, pairMask);
                    asc_select(code, code, zeroCode, finite);
                    asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output + row * outputStride + col + pair * 64U), code, pairMask);
                } else {
                    // ceil_pow2(max(amax,1e-4)/448)，不能仅取BF16最大指数再减8。
                    asc_max_scalar(bits[0], bits[0], 0x38d1b717u, pairMask);
                    asc_add_scalar(bits[0], bits[0], 0x001fffffu, pairMask);
                    asc_and(bits[0], bits[0], exponentMask, pairMask);
                    asc_add_scalar(reinterpret_cast<vector_int32_t&>(bits[0]), reinterpret_cast<vector_int32_t&>(bits[0]),
                                   -0x04000000, pairMask);
                    asc_min_scalar(bits[0], bits[0], 0x7f000000u, pairMask);
                    asc_sub(invScale, invBias, bits[0], pairMask);
                    asc_mul(value[pair], value[pair], reinterpret_cast<vector_float&>(invScale), pairMask);
                    vector_fp8_e4m3fn_t quantized;
                    asc_float2e4m3_rn_sat(quantized, value[pair], pairMask, ASC_DISPERSE_FIRST_QUARTER);
                    asc_storealign_pack_quarter(
                        reinterpret_cast<__ubuf__ uint32_t*>(output + row * outputStride + col + pair * 64U),
                        reinterpret_cast<vector_uint32_t&>(quantized), pairMask);
                }
                asc_shiftright_scalar(bits[0], bits[0], 23, pairMask);
                asc_gather(bits[1], bits[0], highGroup);
                vector_uint8_t packed, unused;
                asc_intlv(packed, unused, reinterpret_cast<vector_uint8_t&>(bits[0]),
                          reinterpret_cast<vector_uint8_t&>(bits[1]));
                asc_storealign_1st(scales + row * (outputStride / 64U) + col / 64U + pair,
                                   reinterpret_cast<vector_int16_t&>(packed), 0);
            }
        }
    }
}
}  // namespace MegaMoeOptimizedImpl
#endif
#endif
