// Copyright (c) 2026, Lu Lu
#pragma once

#include <kernel_operator.h>
#include <c_api/reg_compute/reg_compute.h>
#include <ubx/kernels/combine_ep16_reduce.h>

namespace UbxCombine::Ep16Packed {

// For each 16-bit input keep the low byte and the sign. Encode the other seven
// bits as a two-bit dictionary index, using 11 for a literal. This is a bitwise
// transform for either input type, including signed zeros and NaN payloads.
constexpr uint32_t width = PayloadProbe::tileWidth;
constexpr uint32_t groups = width / 256U;
constexpr uint32_t planeBytes = width / 8U;
constexpr uint32_t framePayload = 504U;
// Keep scalar metadata out of the frame trailers so it is immediately
// readable even while the vector pipe restores the displaced payload.
constexpr uint32_t planeEnd = width + 3U * planeBytes;
constexpr uint32_t directoryBytes = 8U + groups * sizeof(uint32_t);
constexpr uint32_t dictionaryOffset = planeEnd % 512U + directoryBytes <= framePayload
                                          ? planeEnd : (planeEnd + 511U) / 512U * 512U;
constexpr uint32_t countsOffset = dictionaryOffset + 8U;
constexpr uint32_t literalOffset = dictionaryOffset + directoryBytes;

// The largest frame count always denotes an unpacked row, including ties.
constexpr uint32_t minFrames = (literalOffset + framePayload - 1U) / framePayload;
constexpr uint32_t maxFrames = (2U * width + framePayload - 1U) / framePayload;
constexpr uint32_t txStride = 9984U;
constexpr uint32_t sizeOffset = txStride - 32U;
static_assert(width % 256U == 0 && groups >= 1U && groups <= 16U);
static_assert(minFrames < maxFrames && maxFrames <= Ep16Layout::mailboxBlocks);
static_assert(literalOffset + width <= sizeOffset && maxFrames * 512U <= sizeOffset);

// Place {epoch low, epoch high | frame count} at the end of each frame.
// Move the displaced words immediately before the last marker, leaving
// exactly 504 bytes per frame for data.
__simd_callee__ inline void WriteMarkers(__ubuf__ uint8_t* packet, uint32_t epochLow,
                                         uint32_t epochTag, uint32_t frames)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    auto lane = asc_arange(int32_t(-6));
    const auto active = asc_lt_scalar(reinterpret_cast<vector_uint32_t&>(lane), 2U, all);
    const auto marker = asc_select(asc_duplicate_scalar(epochTag | frames), asc_duplicate_scalar(epochLow),
                                   asc_eq_scalar(lane, int32_t(1), all));
    auto* line = reinterpret_cast<__ubuf__ uint32_t*>(packet + 480U);
    if constexpr (minFrames == 1U) {
        if (frames == 1U) {
            asc_storealign(line, marker, active);
            return;
        }
    }

    asc_mem_bar(VST_VLD);
    auto* backup = reinterpret_cast<__ubuf__ uint32_t*>(packet + frames * framePayload);
    vector_store_unalign state;
    asc_squeeze_and_storeunalign_init();
    for (uint16_t i = 0; i < uint16_t(frames - 1U); ++i) {
        vector_uint32_t original, selected;
        asc_loadalign(original, line + i * 128U);
        asc_squeeze_and_storeunalign(backup, selected, state, original, active);
        asc_storealign(line + i * 128U, marker, active);
    }
    asc_squeeze_and_storeunalign_finalize(backup, state);
    asc_storealign(line + (frames - 1U) * 128U, marker, active);
}

// Sample the first two vector groups once. Bias the histogram so a chosen
// bin can be removed even if the row contains fewer than three distinct keys.
__simd_callee__ inline void SelectDictionary(__ubuf__ uint8_t* input, vector_uint8_t& a,
                                             vector_uint8_t& b, vector_uint8_t& c)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const auto bins = asc_create_mask_b16(PAT_ALL);
    const auto keyMask = asc_duplicate_scalar(uint8_t(127));
    const auto one = asc_duplicate_scalar(uint16_t(1));
    vector_uint16_t hist = one;
    for (uint16_t g = 0; g < (groups < 2U ? groups : 2U); ++g) {
        vector_uint8_t low, high;
        asc_loadalign_deintlv(low, high, input + g * 512U);
        asc_frequency_histogram_bin0(hist, asc_and(high, keyMask, bytes), bytes);
    }

    // The maximum bin index is in halfword 1 of the reduction result.
    auto lane = asc_arange(int16_t(0));
    const auto zero = asc_duplicate_scalar(uint16_t(0));
    auto first = asc_reduce_max(hist, bins);
    auto found = asc_eq(reinterpret_cast<vector_uint16_t&>(lane), asc_gather(first, one), bins);
    hist = asc_select(zero, hist, found);
    auto second = asc_reduce_max(hist, bins);
    found = asc_eq(reinterpret_cast<vector_uint16_t&>(lane), asc_gather(second, one), bins);
    hist = asc_select(zero, hist, found);
    auto third = asc_reduce_max(hist, bins);
    const auto index = asc_duplicate_scalar(uint8_t(2));
    a = asc_gather(reinterpret_cast<vector_uint8_t&>(first), index);
    b = asc_gather(reinterpret_cast<vector_uint8_t&>(second), index);
    c = asc_gather(reinterpret_cast<vector_uint8_t&>(third), index);
}

__simd_vf__ inline void PackTile(__ubuf__ uint8_t* input, __ubuf__ uint8_t* packet,
                                 uint32_t epochLow, uint32_t epochTag)
{
    const auto bytes = asc_create_mask_b8(PAT_ALL);
    vector_uint8_t a, b, c;
    SelectDictionary(input, a, b, c);
    const auto lane = asc_arange(int8_t(0));
    auto dictionary = asc_duplicate_scalar(uint8_t(0));
    dictionary = asc_select(a, dictionary, asc_eq_scalar(lane, int8_t(0), bytes));
    dictionary = asc_select(b, dictionary, asc_eq_scalar(lane, int8_t(1), bytes));
    dictionary = asc_select(c, dictionary, asc_eq_scalar(lane, int8_t(2), bytes));
    uint32_t dictBytes = 8U;
    asc_storealign(packet + dictionaryOffset, dictionary, asc_update_mask_b8(dictBytes));

    // The cumulative end per group allows each decode step to start the next
    // literal load without counting set bits in the current group.
    const auto keyMask = asc_duplicate_scalar(uint8_t(127));
    auto* counts = reinterpret_cast<__ubuf__ uint32_t*>(packet + countsOffset);
    auto* literals = packet + literalOffset;
    vector_store_unalign state;
    asc_squeeze_and_storeunalign_init();
    for (uint16_t g = 0; g < groups; ++g) {
        vector_uint8_t low, high, selected;
        asc_loadalign_deintlv(low, high, input + g * 512U);
        const auto key = asc_and(high, keyMask, bytes);
        const auto sign = asc_lt_scalar(reinterpret_cast<vector_int8_t&>(high), int8_t(0), bytes);
        const auto hitA = asc_eq(key, a, bytes);
        const auto hitB = asc_eq(key, b, bytes);
        const auto hitC = asc_eq(key, c, bytes);
        const auto escape = asc_not(asc_or(asc_or(hitA, hitB, bytes), hitC, bytes), bytes);
        asc_storealign(packet + 256U * g, low, bytes);
        auto* plane = packet + width + g * 32U;
        asc_storealign(plane, sign);
        asc_storealign(plane + planeBytes, asc_or(hitB, escape, bytes));
        asc_storealign(plane + 2U * planeBytes, asc_or(hitC, escape, bytes));
        asc_squeeze_and_storeunalign(literals, selected, state, key, escape);
        asc_storealign_squeeze_status(counts + g);
    }
    asc_squeeze_and_storeunalign_finalize(literals, state);
    asc_mem_bar(VST_LD);
    const uint32_t packed = (literalOffset + counts[groups - 1U] + framePayload - 1U) / framePayload;
    const uint32_t frames = packed < maxFrames ? packed : maxFrames;
    if (frames == maxFrames) {
        for (uint16_t i = 0; i < 2U * groups; ++i) {
            vector_uint8_t data;
            asc_loadalign(data, input + i * 256U);
            asc_storealign(packet + i * 256U, data, bytes);
        }
    }
    WriteMarkers(packet, epochLow, epochTag, frames);

    // Only the sender reads this scratch line, after the vector-to-scalar event.
    uint32_t one = 1U;
    asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(packet + sizeOffset),
                   asc_duplicate_scalar(frames), asc_update_mask_b32(one));
}

__aicore__ inline void BeginPacking(AscendC::LocalTensor<uint8_t> input,
                                    AscendC::LocalTensor<uint8_t> packet, uint64_t epoch)
{
    PackTile(reinterpret_cast<__ubuf__ uint8_t*>(input.GetPhyAddr()),
             reinterpret_cast<__ubuf__ uint8_t*>(packet.GetPhyAddr()), uint32_t(epoch), uint32_t(epoch >> 32U) << 5U);
}

__aicore__ inline uint32_t PackedSize(AscendC::LocalTensor<uint8_t> packet)
{
    return packet.ReinterpretCast<uint32_t>().GetValue(sizeOffset / sizeof(uint32_t));
}

// Scatter the saved words back to positions 126,127,254,255,... in the tile.
__simd_callee__ inline void RestorePayload(__ubuf__ uint8_t* packet, uint32_t frames)
{
    if constexpr (minFrames == 1U) {
        if (frames == 1U) return;
    }
    uint32_t words = (frames - 1U) * 2U;
    const auto active = asc_update_mask_b32(words);
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t saved, frame, offset, index;
    asc_load(saved, reinterpret_cast<__ubuf__ uint32_t*>(packet + frames * framePayload));
    auto sequence = asc_arange(int32_t(0));
    auto lane = reinterpret_cast<vector_uint32_t&>(sequence);
    asc_shiftright_scalar(frame, lane, int16_t(1), all);
    asc_mul_scalar(offset, frame, 126U, all);
    asc_add_scalar(index, lane, 126U, all);
    asc_add(index, index, offset, all);
    asc_scatter(reinterpret_cast<__ubuf__ uint32_t*>(packet), saved, index, active);
    asc_mem_bar(VST_VLD);
}

template<bool First, bool Unit>
__simd_callee__ inline void AddVector(__ubuf__ float* sum, Ep16Reduce::VectorElement input, vector_float weight)
{
    const auto halfs = asc_create_mask_b16(PAT_ALL);
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_float even, odd, x, y;
    if constexpr (First) {
        asc_duplicate_scalar(even, 0.0f, all);
        odd = even;
    } else {
        asc_loadalign_deintlv(even, odd, sum);
    }
#if DEEPEP_EP16_FP16
    asc_half2float(x, input, halfs, ASC_POSITION_EVEN);
    asc_half2float(y, input, halfs, ASC_POSITION_ODD);
#else
    asc_bfloat162float(x, input, halfs, ASC_POSITION_EVEN);
    asc_bfloat162float(y, input, halfs, ASC_POSITION_ODD);
#endif
    // Only the peer subtotal already includes its expert weights.
    if constexpr (!Unit) {
        asc_mul(x, x, weight, all);
        asc_mul(y, y, weight, all);
    }
    asc_add(even, even, x, all);
    asc_add(odd, odd, y, all);
    asc_storealign_intlv(reinterpret_cast<__ubuf__ uint32_t*>(sum),
                         reinterpret_cast<vector_uint32_t&>(even), reinterpret_cast<vector_uint32_t&>(odd));
}

template<bool First, bool Unit>
__simd_vf__ inline void UnpackAndAdd(__ubuf__ uint8_t* packet, __ubuf__ float* sum, float weight, uint32_t frames)
{
    RestorePayload(packet, frames);
    vector_float factor;
    asc_duplicate_scalar(factor, weight, asc_create_mask_b32(PAT_ALL));
    if (frames == maxFrames) {
        auto* raw = reinterpret_cast<__ubuf__ Ep16Reduce::Element*>(packet);
        for (uint16_t i = 0; i < 2U * groups; ++i) {
            Ep16Reduce::VectorElement input;
            asc_loadalign(input, raw + 128U * i);
            AddVector<First, Unit>(sum + 128U * i, input, factor);
        }
        return;
    }

    const auto bytes = asc_create_mask_b8(PAT_ALL);
    const uint32_t dictionary = reinterpret_cast<__ubuf__ uint32_t*>(packet + dictionaryOffset)[0];
    const auto a = asc_duplicate_scalar(uint8_t(dictionary));
    const auto b = asc_duplicate_scalar(uint8_t(dictionary >> 8U));
    const auto c = asc_duplicate_scalar(uint8_t(dictionary >> 16U));
    const auto signBit = asc_duplicate_scalar(uint8_t(128));
    const auto zero = asc_duplicate_scalar(uint8_t(0));
    auto* counts = reinterpret_cast<__ubuf__ uint32_t*>(packet + countsOffset);
    uint32_t start = 0;
    for (uint16_t g = 0; g < groups; ++g) {
        const uint32_t col = 256U * g;
        auto* plane = reinterpret_cast<__ubuf__ uint32_t*>(packet + width + 32U * g);
        vector_bool negative, bit0, bit1;
        asc_loadalign(negative, plane);
        asc_loadalign(bit0, plane + planeBytes / 4U);
        asc_loadalign(bit1, plane + planeBytes / 2U);
        const auto escape = asc_and(bit0, bit1, bytes);

        // A group can have at most 256 literals. Only the escape lanes use
        // bytes from this load, which fits in the padded UB receive slot.
        vector_uint8_t literals, indices, values, high, signs, low, left, right;
        asc_load(literals, packet + literalOffset + start);
        start = counts[g];
        asc_unsqueeze(indices, escape);
        asc_gather(values, literals, indices);
        asc_select(high, b, a, bit0);
        asc_select(high, c, high, bit1);
        asc_select(high, values, high, escape);
        asc_select(signs, signBit, zero, negative);
        asc_or(high, high, signs, bytes);
        asc_loadalign(low, packet + col);
        asc_intlv(left, right, low, high);
        AddVector<First, Unit>(sum + col, reinterpret_cast<Ep16Reduce::VectorElement&>(left), factor);
        AddVector<First, Unit>(sum + col + 128U, reinterpret_cast<Ep16Reduce::VectorElement&>(right), factor);
    }
}

template<bool First, bool Unit>
__aicore__ inline void Accumulate(AscendC::LocalTensor<uint8_t> input, AscendC::LocalTensor<float> sum,
                                  float weight, uint32_t frames)
{
    UnpackAndAdd<First, Unit>(reinterpret_cast<__ubuf__ uint8_t*>(input.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ float*>(sum.GetPhyAddr()), weight, frames);
}

}  // namespace UbxCombine::Ep16Packed
