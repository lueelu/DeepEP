// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

#include <c_api/asc_simd.h>

#include <deep_ep/common/compiled.hpp>

// Shared Smooth INT8 numerics for the source (same-host packets) and the relay
// (BF16 entry packets): BF16 -> FP32 once, x * smooth[e], abs-max, alpha = 127 /
// max, d = 1 / alpha, then FP32 -> INT32 RINT -> FP16 -> INT8. Rows have positive
// abs-max and a positive, 128-aligned element count.
namespace deep_ep {
namespace quant {

constexpr float kInt8MaxValue = 127.0f;

// count is positive and divisible by 128; each iteration covers 64 FP32 lanes.
// Store products for later narrowing and reuse them in registers for abs-max.
__simd_vf__ inline void SmoothMulAbsMaxStore(__ubuf__ float* out, __ubuf__ float* work, __ubuf__ float* token,
                                             __ubuf__ float* smooth, uint32_t count)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    const uint32_t fullBlocks = count / 64U;
    vector_float total;
    asc_duplicate_scalar(total, 0.0f, all);
    for (uint32_t block = 0; block < fullBlocks; ++block) {
        vector_float input, coeff, product, absolute;
        asc_loadalign(input, token + block * 64U);
        asc_loadalign(coeff, smooth + block * 64U);
        asc_mul(product, input, coeff, all);
        asc_storealign(work + block * 64U, product, all);
        asc_abs(absolute, product, all);
        asc_max(total, total, absolute, all);
    }
    vector_float reduced;
    asc_reduce_max(reduced, total, all);
    asc_storealign(out, reduced, one);
}

__simd_vf__ inline void Bf16ToFp32(__ubuf__ float* out, __ubuf__ bfloat16_t* input, uint32_t count)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    for (uint32_t offset = 0U; offset < count; offset += 64U) {
        vector_bfloat16_t source;
        vector_float converted;
        asc_loadalign_unpack(source, input + offset);
        asc_bfloat162float(converted, source, all, ASC_POSITION_EVEN);
        asc_storealign(out + offset, converted, all);
    }
}

// BF16 -> unsmoothed FP32 once per token; every expert of that token reuses it.
__aicore__ inline void PrepareToken(__ubuf__ uint8_t* fp32, __ubuf__ uint8_t* bf16, uint32_t hidden)
{
    Bf16ToFp32(reinterpret_cast<__ubuf__ float*>(fp32), reinterpret_cast<__ubuf__ bfloat16_t*>(bf16), hidden);
    asc_sync_pipe(PIPE_V);
}

__simd_vf__ inline void QuantizeProductsToInt8(__ubuf__ int8_t* quantized_output, __ubuf__ float* product_buffer,
                                               float quantization_scale, uint32_t num_elements)
{
    const auto fp32_mask = asc_create_mask_b32(PAT_ALL);
    const auto fp16_mask = asc_create_mask_b16(PAT_ALL);
    uint32_t output_lanes = 64U;
    const auto output_mask = asc_update_mask_b16(output_lanes);
    for (uint32_t offset = 0U; offset < num_elements; offset += 64U) {
        vector_float values;
        vector_int32_t rounded;
        vector_half fp16_values;
        vector_int8_t int8_values;
        vector_uint16_t packed_values;

        asc_loadalign(values, product_buffer + offset);
        asc_mul_scalar(values, values, quantization_scale, fp32_mask);
        asc_float2int32_rn_sat(rounded, values, fp32_mask);

        // Preserve CANN 9.2's unit-dequant INT32 -> FP16 sequence.
        asc_int322float_rn(values, rounded, fp32_mask);
        asc_mul_scalar(values, values, 1.0f / 131072.0f, fp32_mask);
        asc_mul_scalar(values, values, 1.0f, fp32_mask);
        asc_mul_scalar(values, values, 131072.0f, fp32_mask);
        asc_float2half_rn(fp16_values, values, fp32_mask, ASC_POSITION_EVEN);
        asc_half2int8_rz_sat(int8_values, fp16_values, fp16_mask, ASC_POSITION_EVEN);

        // The two EVEN casts place INT8 in every fourth byte; pack to contiguous output.
        asc_pack_to_low(packed_values, reinterpret_cast<vector_uint32_t&>(int8_values));
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(quantized_output + offset), packed_values,
                            output_mask);
    }
}

// Returns the dequantization scale; the product abs-max is positive.
__aicore__ inline float quantize(__ubuf__ int8_t* quantized_output, __ubuf__ float* token_fp32,
                                 __ubuf__ float* smooth_coefficients, __ubuf__ float* product_buffer,
                                 __ubuf__ float* abs_max_buffer, uint32_t num_elements)
{
    SmoothMulAbsMaxStore(abs_max_buffer, product_buffer, token_fp32, smooth_coefficients, num_elements);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    const float maximum = abs_max_buffer[0];
    // Reference order: alpha = FP32(127 / max), d = FP32(1 / alpha).
    const float alpha = kInt8MaxValue / maximum;
    const float dequant = 1.0f / alpha;
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    QuantizeProductsToInt8(quantized_output, product_buffer, alpha, num_elements);
    return dequant;
}

// Store one FP32 dequant scale into the packed payload at `offset`.
__aicore__ inline void StoreScale(__ubuf__ uint8_t* payload, uint32_t offset, float value)
{
    *reinterpret_cast<__ubuf__ float*>(payload + offset) = value;
}

}  // namespace quant
}  // namespace deep_ep
