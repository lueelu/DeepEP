// BF16 combine and RMSNorm adapted from DeepGEMM-Ascend simd/mega_moe.hpp (2b14c07).
// Copyright (c) 2026 DeepSeek. MIT License.
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions.
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#if defined(__DAV_C310__)
#include <c_api/asc_simd.h>

namespace MegaMoeOptimizedImpl {

// Route weights were applied before quantization. Accumulate the six rows in
// route order, with the optional shared row last. RMS uses the rounded BF16 row.
template <uint32_t Hidden>
__simd_vf__ inline void FlashRmsCombineVf(__ubuf__ bfloat16_t* inputs, uint32_t rows, __ubuf__ float* squareSum)
{
    static_assert(Hidden % 128U == 0U);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero;
    vector_float squares;
    asc_duplicate_scalar(zero, 0);
    asc_duplicate_scalar(squares, 0.0f);
    auto dst = inputs;
    for (uint32_t col = 0; col < Hidden; col += 128U) {
        auto src = inputs + col;
        vector_float lo, hi;
        asc_duplicate_scalar(lo, 0.0f);
        asc_duplicate_scalar(hi, 0.0f);
        for (uint32_t row = 0; row < rows; ++row) {
            vector_bfloat16_t value;
            vector_float a, b;
            asc_loadalign_postupdate(value, src, Hidden);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(a), reinterpret_cast<vector_bfloat16_t&>(b), zero, value);
            asc_add(lo, lo, a, mask32);
            asc_add(hi, hi, b, mask32);
        }
        vector_bfloat16_t roundedLo, roundedHi, packed, unused;
        asc_float2bfloat16_rn(roundedLo, lo, mask32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(roundedHi, hi, mask32, ASC_POSITION_EVEN);
        asc_deintlv(packed, unused, roundedLo, roundedHi);
        asc_storealign_postupdate(dst, packed, 128U, mask16);
        // Match the donor's ascending 64-channel accumulation order.
        asc_bfloat162float(lo, roundedLo, mask16, ASC_POSITION_EVEN);
        asc_bfloat162float(hi, roundedHi, mask16, ASC_POSITION_EVEN);
        asc_mul(lo, lo, lo, mask32);
        asc_add(squares, squares, lo, mask32);
        asc_mul(hi, hi, hi, mask32);
        asc_add(squares, squares, hi, mask32);
    }
    asc_storealign(squareSum, squares, mask32);
}

template <uint32_t Hidden>
__simd_vf__ inline void FlashRmsNormVf(__ubuf__ bfloat16_t* row, __ubuf__ bfloat16_t* weight,
                                       float eps, __ubuf__ float* squareSum)
{
    static_assert(Hidden % 128U == 0U);
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    vector_float inv, one;
    asc_loadalign(inv, squareSum);
    asc_reduce_sum(inv, inv, mask32);
    asc_duplicate(inv, inv, mask32);
    asc_mul_scalar(inv, inv, 1.0f / Hidden, mask32);
    asc_add_scalar(inv, inv, eps, mask32);
    asc_sqrt(inv, inv, mask32);
    asc_duplicate_scalar(one, 1.0f);
    asc_div(inv, one, inv, mask32);

    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, 0);
    for (uint32_t col = 0; col < Hidden; col += 128U) {
        vector_bfloat16_t data, scale, packed, unused;
        vector_float lo, hi, wLo, wHi;
        asc_loadalign(data, row + col);
        asc_loadalign(scale, weight + col);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(lo), reinterpret_cast<vector_bfloat16_t&>(hi), zero, data);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(wLo), reinterpret_cast<vector_bfloat16_t&>(wHi), zero, scale);
        asc_mul(lo, lo, inv, mask32);
        asc_mul(hi, hi, inv, mask32);
        asc_mul(lo, lo, wLo, mask32);
        asc_mul(hi, hi, wHi, mask32);
        asc_float2bfloat16_rn(data, lo, mask32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(scale, hi, mask32, ASC_POSITION_EVEN);
        asc_deintlv(packed, unused, data, scale);
        asc_storealign(row + col, packed, mask16);
    }
}

}  // namespace MegaMoeOptimizedImpl
#endif
