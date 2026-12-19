// Copyright (c) 2026, Lu Lu
#ifndef MEGA_MOE_COMBINE_VF_H
#define MEGA_MOE_COMBINE_VF_H

#include "kernel_operator.h"
#ifdef DEEPEP_EP32_NATIVE
#include "kernels/mega_moe_common/common/mega_moe_peermem.hpp"
#endif

namespace MegaMoeImpl {

// Consume one ascending run without shifting by 32 for a full top-k mask.
__aicore__ inline uint32_t TakeSlotRun(uint32_t& bits, uint32_t& start, uint32_t limit = 32U)
{
    start = __builtin_ctz(bits);
    const uint32_t run = bits >> start;
    const uint32_t length = ~run ? __builtin_ctz(~run) : 32U;
    const uint32_t count = length < limit ? length : limit;
    bits &= ~((0xffffffffU >> (32U - count)) << start);
    return count;
}

constexpr AscendC::Reg::CastTrait GATEWAY_COMBINE_CAST_TO_FP32 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};

// Each selected row owns packets consecutive 32B tails in the snapshot. Holes
// retain their row positions but must never be read. Only lane zero of ready
// accumulates bits; no packet/row result crosses back to Scalar inside this VF.
__simd_vf__ inline void CheckGatewayCombinePacketsVF(__ubuf__ uint32_t* tails, __ubuf__ uint32_t* status,
                                                     uint32_t packets, uint32_t topK, uint32_t mask, uint32_t sequence)
{
    constexpr uint32_t lanes = AscendC::GetVecLen() / sizeof(uint32_t);
    auto full = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    uint32_t single = 1U;
    auto firstLane = AscendC::Reg::UpdateMask<uint32_t>(single);
    AscendC::Reg::RegTensor<uint32_t> values, staleLanes, total, one, bit, ready;
    AscendC::Reg::RegTensor<int32_t> indices;
    AscendC::Reg::Duplicate(one, 1U, full);
    AscendC::Reg::Duplicate(ready, 0U, full);
    for (uint32_t topk = 0U; topk < topK; ++topk) {
        const uint32_t rowBit = uint32_t{1} << topk;
        if ((mask & rowBit) == 0U) continue;
        AscendC::Reg::Duplicate(staleLanes, 0U, full);
        for (uint32_t packet = 0U; packet < packets; packet += lanes) {
            uint32_t remaining = packets - packet;
            auto active = AscendC::Reg::UpdateMask<uint32_t>(remaining);
            AscendC::Reg::Arange(indices, static_cast<int32_t>(packet));
            AscendC::Reg::Muls(indices, indices, 8, full);
            AscendC::Reg::Adds(indices, indices, 7, full);
            AscendC::Reg::Gather(values, tails + topk * packets * 8U,
                                 reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(indices), active);
            AscendC::Reg::MaskReg stale;
            AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::NE>(stale, values, sequence, active);
            AscendC::Reg::Add<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(staleLanes, staleLanes, one, stale);
        }
        AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(total, staleLanes, full);
        AscendC::Reg::MaskReg rowReady;
        AscendC::Reg::Compares<uint32_t, AscendC::CMPMODE::EQ>(rowReady, total, 0U, firstLane);
        AscendC::Reg::Duplicate(bit, rowBit, full);
        AscendC::Reg::Add<uint32_t, AscendC::Reg::MaskMergeMode::MERGING>(ready, ready, bit, rowReady);
    }
    AscendC::Reg::UnalignRegForStore store;
    AscendC::Reg::StoreUnAlign<uint32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(status, ready, store, 1U);
    AscendC::Reg::StoreUnAlignPost(status, store, 0);
}

// One expert row per VF preserves the existing input prefetch schedule and
// top-k order. Keep Mul and Add separate: contracting them into FMA or adding
// the first product to zero changes the original FP32 rounding/signed zero.
template <bool First>
__simd_vf__ inline void AccumulateGatewayCombineRowVF(__ubuf__ bfloat16_t* input, __ubuf__ float* sum,
                                                      __ubuf__ float* weight, uint32_t hidden)
{
    constexpr uint32_t lanes = AscendC::GetVecLen() / sizeof(float);
    AscendC::Reg::RegTensor<bfloat16_t> bf16;
    AscendC::Reg::RegTensor<float> value, scale, accumulated;
    AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(scale, weight);
    for (uint32_t offset = 0U; offset < hidden; offset += lanes) {
        uint32_t remaining = hidden - offset;
        auto active = AscendC::Reg::UpdateMask<float>(remaining);
        // Input/sum slots reserve a full final vector even for h % 64 == 32.
        AscendC::Reg::DataCopy<bfloat16_t, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(bf16, input + offset);
        AscendC::Reg::Cast<float, bfloat16_t, GATEWAY_COMBINE_CAST_TO_FP32>(value, bf16, active);
        AscendC::Reg::Mul(value, value, scale, active);
        if constexpr (!First) {
            AscendC::Reg::LoadAlign(accumulated, sum + offset);
            AscendC::Reg::Add(value, accumulated, value, active);
        }
        AscendC::Reg::StoreAlign(sum + offset, value, active);
    }
}

template <bool First>
__simd_callee__ inline void AddOutputRow(AscendC::Reg::RegTensor<float>& sum, __ubuf__ bfloat16_t* src,
                                         AscendC::Reg::RegTensor<float>& weight, AscendC::Reg::MaskReg& active)
{
    using namespace AscendC::Reg;
    RegTensor<bfloat16_t> raw;
    RegTensor<float> value;
    AscendC::Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, src);
    AscendC::Reg::Cast<float, bfloat16_t, GATEWAY_COMBINE_CAST_TO_FP32>(value, raw, active);
    if constexpr (First) Mul(sum, value, weight, active);
    else {
        Mul(value, value, weight, active);
        Add(sum, sum, value, active);
    }
}

constexpr AscendC::Reg::CastTrait FINAL_BF16 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

__simd_vf__ inline void OutputStripeVF(__ubuf__ bfloat16_t* rows, __ubuf__ float* weights, __ubuf__ float* remote,
                                       uint32_t mask, bool incoming, uint32_t top, uint32_t shared,
                                       uint32_t stride, uint32_t n)
{
    using namespace AscendC::Reg;
    auto active = CreateMask<float, MaskPattern::ALL>();
    for (uint32_t i = 0; i < n; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum, value, weight;
        RegTensor<bfloat16_t> raw;
        bool first = true;
        for (uint32_t k = 0; k < top; ++k) {
            if (!(mask & (1U << k))) continue;
            AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(weight, weights + k);
            if (first) AddOutputRow<true>(sum, rows + (1U + k) * stride + i, weight, active);
            else AddOutputRow<false>(sum, rows + (1U + k) * stride + i, weight, active);
            first = false;
        }
        if (incoming) {
            if (first) LoadAlign(sum, remote + i);
            else {
                LoadAlign(value, remote + i);
                Add(sum, sum, value, active);
            }
        } else if (first) Duplicate(sum, 0.0F, active);
        for (uint32_t e = 0; e < shared; ++e) {
            AscendC::Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, rows + (1U + top + e) * stride + i);
            AscendC::Reg::Cast<float, bfloat16_t, GATEWAY_COMBINE_CAST_TO_FP32>(value, raw, active);
            Add(sum, sum, value, active);
        }
        AscendC::Reg::Cast<bfloat16_t, float, FINAL_BF16>(raw, sum, active);
        AscendC::Reg::DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(rows + i, raw, active);
    }
}

// One to six adjacent contributions, with a live FP32 sum across gaps and DMA batches.
__simd_vf__ inline void GatewaySegmentVF(__ubuf__ bfloat16_t* input, __ubuf__ float* weights,
                                         __ubuf__ float* output, uint32_t rows, uint32_t stride,
                                         uint32_t hidden, bool first)
{
    using namespace AscendC::Reg;
    auto active = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> w0, w1, w2, w3, w4, w5;
    AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w0, weights);
    if (rows > 1) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w1, weights + 1);
    if (rows > 2) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w2, weights + 2);
    if (rows > 3) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w3, weights + 3);
    if (rows > 4) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w4, weights + 4);
    if (rows > 5) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w5, weights + 5);
    for (uint32_t i = 0; i < hidden; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum;
        if (first) AddOutputRow<true>(sum, input + i, w0, active);
        else {
            LoadAlign(sum, output + i);
            AddOutputRow<false>(sum, input + i, w0, active);
        }
        if (rows > 1) AddOutputRow<false>(sum, input + 1U * stride + i, w1, active);
        if (rows > 2) AddOutputRow<false>(sum, input + 2U * stride + i, w2, active);
        if (rows > 3) AddOutputRow<false>(sum, input + 3U * stride + i, w3, active);
        if (rows > 4) AddOutputRow<false>(sum, input + 4U * stride + i, w4, active);
        if (rows > 5) AddOutputRow<false>(sum, input + 5U * stride + i, w5, active);
        StoreAlign(output + i, sum, active);
    }
}

#ifdef DEEPEP_EP32_NATIVE
// Shared by gateway return and local unpermute. A scatter mask stays on the row-by-row path.
__aicore__ inline uint32_t ConsecutiveSlots(uint32_t mask, uint32_t& start)
{
    if (!mask) return 0;
    start = __builtin_ctz(mask);
    const uint32_t run = mask >> start;
    return (run & (run + 1U)) ? 0U : __builtin_popcount(run);
}

__simd_vf__ inline void SumConsecutiveVF(__ubuf__ bfloat16_t* input, __ubuf__ float* weights,
                                         __ubuf__ float* output, uint32_t rows, uint32_t stride)
{
    using namespace AscendC::Reg;
    auto active = CreateMask<float, MaskPattern::ALL>();
    for (uint32_t i = 0; i < NATIVE_H; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum, value, weight;
        RegTensor<bfloat16_t> raw;
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(weight, weights + r);
            AscendC::Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, input + r * stride + i);
            AscendC::Reg::Cast<float, bfloat16_t, GATEWAY_COMBINE_CAST_TO_FP32>(value, raw, active);
            if (!r) {
                Mul(sum, value, weight, active);
            } else {
                Mul(value, value, weight, active);
                Add(sum, sum, value, active);
            }
        }
        StoreAlign(output + i, sum, active);
    }
}
#ifdef DEEPEP_EP32_DIRECT96

// The DMA has removed packet tails and already applied the first selected slot.
template <uint32_t Rows, uint32_t Stride>
__simd_vf__ inline void DedicatedGatewaySumVF(__ubuf__ bfloat16_t* input, __ubuf__ float* weights,
                                              __ubuf__ float* output)
{
    static_assert(Rows >= 2U && Rows <= 6U && Stride == 5280U);
    using namespace AscendC::Reg;
    auto active = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> w0, w1, w2, w3, w4, w5;
    AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w0, weights);
    AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w1, weights + 1U);
    if constexpr (Rows > 2U) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w2, weights + 2U);
    if constexpr (Rows > 3U) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w3, weights + 3U);
    if constexpr (Rows > 4U) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w4, weights + 4U);
    if constexpr (Rows > 5U) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w5, weights + 5U);
    for (uint32_t i = 0; i < NATIVE_H; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum;
        AddOutputRow<true>(sum, input + i, w0, active);
        AddOutputRow<false>(sum, input + Stride + i, w1, active);
        if constexpr (Rows > 2U) AddOutputRow<false>(sum, input + 2U * Stride + i, w2, active);
        if constexpr (Rows > 3U) AddOutputRow<false>(sum, input + 3U * Stride + i, w3, active);
        if constexpr (Rows > 4U) AddOutputRow<false>(sum, input + 4U * Stride + i, w4, active);
        if constexpr (Rows > 5U) AddOutputRow<false>(sum, input + 5U * Stride + i, w5, active);
        StoreAlign(output + i, sum, active);
    }
}

// Negative Count retains the original sparse selection order. Only the selected VF runs.
template <int Count, bool Remote>
__simd_vf__ inline void FinishOutputVF(__ubuf__ bfloat16_t* rows, __ubuf__ float* weights,
                                      __ubuf__ float* remote, uint32_t start, uint32_t mask)
{
    using namespace AscendC::Reg;
    constexpr uint32_t h = 5120U;
    auto active = CreateMask<float, MaskPattern::ALL>();
    auto* input = rows + (start + 1U) * h;
    RegTensor<float> w0, w1, w2, w3, w4, w5;
    if constexpr (Count > 0) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w0, weights + start);
    if constexpr (Count > 1) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w1, weights + start + 1U);
    if constexpr (Count > 2) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w2, weights + start + 2U);
    if constexpr (Count > 3) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w3, weights + start + 3U);
    if constexpr (Count > 4) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w4, weights + start + 4U);
    if constexpr (Count > 5) AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w5, weights + start + 5U);
    for (uint32_t i = 0; i < h; i += AscendC::GetVecLen() / sizeof(float)) {
        RegTensor<float> sum, value;
        RegTensor<bfloat16_t> raw;
        if constexpr (Count < 0) {
            bool first = true;
            for (uint32_t k = 0; k < 6U; ++k) {
                if (!(mask & (1U << k))) continue;
                AscendC::Reg::DataCopy<float, LoadDist::DIST_BRC_B32>(w0, weights + k);
                if (first) AddOutputRow<true>(sum, input + k * h + i, w0, active);
                else AddOutputRow<false>(sum, input + k * h + i, w0, active);
                first = false;
            }
        }
        if constexpr (Count > 0) AddOutputRow<true>(sum, input + i, w0, active);
        if constexpr (Count > 1) AddOutputRow<false>(sum, input + h + i, w1, active);
        if constexpr (Count > 2) AddOutputRow<false>(sum, input + 2U * h + i, w2, active);
        if constexpr (Count > 3) AddOutputRow<false>(sum, input + 3U * h + i, w3, active);
        if constexpr (Count > 4) AddOutputRow<false>(sum, input + 4U * h + i, w4, active);
        if constexpr (Count > 5) AddOutputRow<false>(sum, input + 5U * h + i, w5, active);
        if constexpr (!Count && !Remote) Duplicate(sum, 0.0F, active);
        if constexpr (Remote) {
            if constexpr (!Count) LoadAlign(sum, remote + i);
            else {
                LoadAlign(value, remote + i);
                Add(sum, sum, value, active);
            }
        }
        AscendC::Reg::DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(raw, rows + 7U * h + i);
        AscendC::Reg::Cast<float, bfloat16_t, GATEWAY_COMBINE_CAST_TO_FP32>(value, raw, active);
        Add(sum, sum, value, active);
        AscendC::Reg::Cast<bfloat16_t, float, FINAL_BF16>(raw, sum, active);
        AscendC::Reg::DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>(rows + i, raw, active);
    }
}

template <bool Remote>
__aicore__ inline void FinishOutput(__ubuf__ bfloat16_t* rows, __ubuf__ float* weights,
                                    __ubuf__ float* remote, uint32_t mask)
{
    using namespace AscendC;
    mask &= 63U;
    const uint32_t start = mask ? __builtin_ctz(mask) : 0U;
    const uint32_t bits = mask >> start;
    // A single run is a low-bit prefix after shifting away the empty slots.
    switch (bits) {
        case 0: return asc_vf_call<FinishOutputVF<0, Remote>>(rows, weights, remote, start, mask);
        case 1: return asc_vf_call<FinishOutputVF<1, Remote>>(rows, weights, remote, start, mask);
        case 3: return asc_vf_call<FinishOutputVF<2, Remote>>(rows, weights, remote, start, mask);
        case 7: return asc_vf_call<FinishOutputVF<3, Remote>>(rows, weights, remote, start, mask);
        case 15: return asc_vf_call<FinishOutputVF<4, Remote>>(rows, weights, remote, start, mask);
        case 31: return asc_vf_call<FinishOutputVF<5, Remote>>(rows, weights, remote, start, mask);
        case 63:
            if constexpr (!Remote) return asc_vf_call<FinishOutputVF<6, false>>(rows, weights, remote, start, mask);
            break;
    }
    asc_vf_call<FinishOutputVF<-1, Remote>>(rows, weights, remote, 0U, mask);
}
#endif
#endif

}  // namespace MegaMoeImpl
#endif
