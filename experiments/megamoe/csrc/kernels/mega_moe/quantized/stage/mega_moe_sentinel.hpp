// Adapted from the BF16 combine checks in DeepGEMM-Ascend simd/mega_moe.hpp.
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

#include <cstdint>
#if defined(__DAV_C310__)
#include <c_api/asc_simd.h>
#endif

namespace MegaMoeOptimizedImpl {

constexpr uint16_t kCombineSentinelBf16 = 0xffffU;
constexpr uint32_t kCombineSentinelU32 = 0xffffffffU;

// Compare raw BF16 bits. A floating point NaN comparison cannot detect the reserved value.
constexpr bool CombineTilePending(const uint16_t* data, uint32_t elements)
{
    for (uint32_t i = 0; i < elements; ++i) {
        if (data[i] == kCombineSentinelBf16) return true;
    }
    return false;
}

#if defined(__DAV_C310__)
// Both lengths are whole vectors. The caller owns GM transfers and all pipeline events.
__simd_vf__ inline void FillCombineSentinel(__ubuf__ uint32_t* data, uint32_t words)
{
    constexpr uint32_t lanes = sizeof(vector_uint32_t) / sizeof(uint32_t);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t sentinel;
    asc_duplicate_scalar(sentinel, kCombineSentinelU32);
    auto dst = data;
    for (uint32_t i = 0U; i < words; i += lanes) {
        asc_storealign_postupdate(dst, sentinel, lanes, mask);
    }
}

// One snapshot only. Any missing BF16 lane invalidates the entire tile, even when
// its final packet has arrived. Reload from GM on retry before calling this VF again.
__simd_vf__ inline void CheckCombineTile(__ubuf__ bfloat16_t* data, uint32_t elements, __ubuf__ uint32_t* result)
{
    constexpr uint32_t lanes = sizeof(vector_uint16_t) / sizeof(uint16_t);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    auto src = reinterpret_cast<__ubuf__ uint16_t*>(data);
    vector_uint16_t even, odd;
    asc_duplicate_scalar(even, uint16_t{0});
    asc_duplicate_scalar(odd, uint16_t{0});
    uint32_t i = 0U;
    for (; i + lanes < elements; i += 2U * lanes) {
        vector_uint16_t a, b;
        asc_loadalign_postupdate(a, src, lanes);
        asc_loadalign_postupdate(b, src, lanes);
        asc_max(even, even, a, mask);
        asc_max(odd, odd, b, mask);
    }
    if (i < elements) {
        vector_uint16_t tail;
        asc_loadalign_postupdate(tail, src, lanes);
        asc_max(even, even, tail, mask);
    }
    asc_max(even, even, odd, mask);
    asc_reduce_max(even, even, mask);
    // Only the first half-word is defined after the reduction. Write the entire
    // status word, including its high half, so a previous failure cannot survive.
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t flag;
    asc_duplicate_scalar(flag, uint32_t{0xffff});
    asc_and(flag, reinterpret_cast<vector_uint32_t&>(even), flag, mask32);
    asc_add_scalar(flag, flag, 1U, mask32);
    asc_shiftright_scalar(flag, flag, 16, mask32);
    asc_storealign_1st(result, flag);
}
#endif

}  // namespace MegaMoeOptimizedImpl
