// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/ub.hpp>

// Shared Smooth INT8 numerics for the source (same-host packets) and the relay
// (BF16 entry packets): BF16 -> FP32 once, x * smooth[e], abs-max, alpha = 127 /
// max, d = 1 / alpha, then FP32 -> INT32 RINT -> FP16 -> INT8. A non-positive
// maximum yields q = 0, d = 0. LocalTensor views reuse the static UB map.
namespace deep_ep {
namespace llquant {

constexpr float kInt8MaxValue = 127.0f;

// The fused multiply + abs-max is the default production path. Set this to 0 to
// compile the equivalent two-pass path (multiply into work, then standalone
// abs-max) for numeric comparison; both keep the same product buffer and
// conversion chain.
#ifndef DEEPEP_LL_SMOOTH_MUL_ABSMAX_FUSED
#define DEEPEP_LL_SMOOTH_MUL_ABSMAX_FUSED 1
#endif

// Fused multiply + abs-max: each 64-lane block multiplies the FP32 token by the
// expert row, writes the product back to `work` (later narrows still read it)
// and accumulates |product| in registers; one horizontal reduction follows.
// Parameter order is fixed: scalar result slot, product work, unsmoothed FP32
// token, Smooth row, element count.
__simd_vf__ inline void SmoothMulAbsMaxStore(__ubuf__ float* out, __ubuf__ float* work, __ubuf__ float* token,
                                             __ubuf__ float* smooth, uint32_t count)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    const uint32_t fullBlocks = count / 64U;
    const uint32_t tail = count - fullBlocks * 64U;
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
    if (fullBlocks != 0U) {
        vector_float reduced;
        asc_reduce_max(reduced, total, all);
        if (tail != 0U) {
            vector_float input, coeff, product, absolute, tailReduced;
            uint32_t remaining = tail;
            const auto tailMask = asc_update_mask_b32(remaining);
            asc_loadalign(input, token + fullBlocks * 64U);
            asc_loadalign(coeff, smooth + fullBlocks * 64U);
            asc_mul(product, input, coeff, tailMask);
            asc_storealign(work + fullBlocks * 64U, product, tailMask);
            asc_abs(absolute, product, tailMask);
            asc_reduce_max(tailReduced, absolute, tailMask);
            asc_max(reduced, reduced, tailReduced, one);
        }
        asc_storealign(out, reduced, one);
    } else if (count != 0U) {
        vector_float input, coeff, product, absolute, tailReduced;
        uint32_t remaining = count;
        const auto tailMask = asc_update_mask_b32(remaining);
        asc_loadalign(input, token);
        asc_loadalign(coeff, smooth);
        asc_mul(product, input, coeff, tailMask);
        asc_storealign(work, product, tailMask);
        asc_abs(absolute, product, tailMask);
        asc_reduce_max(tailReduced, absolute, tailMask);
        asc_storealign(out, tailReduced, one);
    } else {
        asc_storealign(out, total, one);
    }
}

// Standalone abs-max over the FP32 product in `work`: full 64-lane blocks
// accumulate per-lane, one horizontal reduction follows, and a masked tail is
// reduced separately then merged. Used only when the fused path is disabled.
__simd_vf__ inline void AbsMaxStore(__ubuf__ float* out, __ubuf__ float* work, uint32_t count)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t oneWord = 1U;
    const auto one = asc_update_mask_b32(oneWord);
    const uint32_t fullBlocks = count / 64U;
    const uint32_t tail = count - fullBlocks * 64U;
    vector_float total;
    asc_duplicate_scalar(total, 0.0f, all);
    for (uint32_t block = 0; block < fullBlocks; ++block) {
        vector_float input, absolute;
        asc_loadalign(input, work + block * 64U);
        asc_abs(absolute, input, all);
        asc_max(total, total, absolute, all);
    }
    if (fullBlocks != 0U) {
        vector_float reduced;
        asc_reduce_max(reduced, total, all);
        if (tail != 0U) {
            vector_float input, absolute, tailReduced;
            uint32_t remaining = tail;
            const auto tailMask = asc_update_mask_b32(remaining);
            asc_loadalign(input, work + fullBlocks * 64U);
            asc_abs(absolute, input, tailMask);
            asc_reduce_max(tailReduced, absolute, tailMask);
            asc_max(reduced, reduced, tailReduced, one);
        }
        asc_storealign(out, reduced, one);
    } else if (count != 0U) {
        vector_float input, absolute, tailReduced;
        uint32_t remaining = count;
        const auto tailMask = asc_update_mask_b32(remaining);
        asc_loadalign(input, work);
        asc_abs(absolute, input, tailMask);
        asc_reduce_max(tailReduced, absolute, tailMask);
        asc_storealign(out, tailReduced, one);
    } else {
        asc_storealign(out, total, one);
    }
}

// View an existing static UB region as an AscendC tensor (no TPipe arena).
template <class T>
__aicore__ inline AscendC::LocalTensor<T> View(__ubuf__ uint8_t* address, uint32_t elements)
{
    return AscendC::LocalTensor<T>(AscendC::TPosition::VECCALC,
                                   static_cast<uint32_t>(reinterpret_cast<uint64_t>(address)), elements);
}

// BF16 -> unsmoothed FP32 once per token; every expert of that token reuses it.
__aicore__ inline void PrepareToken(__ubuf__ uint8_t* fp32, __ubuf__ uint8_t* bf16, uint32_t hidden)
{
    auto dst = View<float>(fp32, hidden);
    auto src = View<bfloat16_t>(bf16, hidden);
    AscendC::Cast(dst, src, AscendC::RoundMode::CAST_NONE, hidden);
    AscendC::PipeBarrier<PIPE_V>();
}

// Quantize one expert from the unsmoothed FP32 token. `work` holds FP32/INT32
// scratch, `half_buf` FP16 scratch and `scalar` a 32B result slot. Returns
// d = 1 / (127 / max), or 0 when max <= 0 (q is then zeroed).
__aicore__ inline float QuantizeExpert(__ubuf__ uint8_t* out, __ubuf__ uint8_t* fp32, __ubuf__ uint8_t* smooth,
                                       __ubuf__ uint8_t* work, __ubuf__ uint8_t* half_buf, __ubuf__ float* scalar,
                                       uint32_t hidden)
{
    auto work_f = View<float>(work, hidden);
    auto work_i32 = View<int32_t>(work, hidden);
    auto half_t = View<half>(half_buf, hidden);
    auto out_i8 = View<int8_t>(out, hidden);

#if DEEPEP_LL_SMOOTH_MUL_ABSMAX_FUSED
    SmoothMulAbsMaxStore(scalar, reinterpret_cast<__ubuf__ float*>(work), reinterpret_cast<__ubuf__ float*>(fp32),
                         reinterpret_cast<__ubuf__ float*>(smooth), hidden);
#else
    // Two-pass equivalent: multiply into the shared product buffer, wait for the
    // Vector multiply, then reduce |product| with the standalone helper.
    auto fp32_f = View<float>(fp32, hidden);
    auto smooth_f = View<float>(smooth, hidden);
    AscendC::Mul(work_f, fp32_f, smooth_f, static_cast<int32_t>(hidden));
    AscendC::PipeBarrier<PIPE_V>();
    AbsMaxStore(scalar, reinterpret_cast<__ubuf__ float*>(work), hidden);
#endif
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    const float maximum = scalar[0];
    if (!(maximum > 0.0f)) {
        // Defined edge: an all-zero row emits q=0 and d=0.
        ub::FillBytes(reinterpret_cast<__ubuf__ uint8_t*>(out), 0U, hidden);
        return 0.0f;
    }
    // Reference order: alpha = FP32(127 / max), d = FP32(1 / alpha).
    const float alpha = kInt8MaxValue / maximum;
    const float dequant = 1.0f / alpha;
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    AscendC::Muls(work_f, work_f, alpha, static_cast<int32_t>(hidden));
    AscendC::PipeBarrier<PIPE_V>();
    // Integer RINT in FP32, then an exact INT32 -> FP16 -> INT8 narrowing.
    AscendC::Cast(work_i32, work_f, AscendC::RoundMode::CAST_RINT, hidden);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetDeqScale(static_cast<half>(1.0f));
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(half_t, work_i32, AscendC::RoundMode::CAST_ROUND, hidden);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(out_i8, half_t, AscendC::RoundMode::CAST_TRUNC, hidden);
    return dequant;
}

// Store one FP32 dequant scale into the packed payload at `offset`.
__aicore__ inline void StoreScale(__ubuf__ uint8_t* payload, uint32_t offset, float value)
{
    *reinterpret_cast<__ubuf__ float*>(payload + offset) = value;
}

}  // namespace llquant
}  // namespace deep_ep
