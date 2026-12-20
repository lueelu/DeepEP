// Copyright (c) 2026, Lu Lu
// Modified by Jimsu7 2026

// Copyright (c) 2026 DeepSeek. MIT License:
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_UNPERMUTE_FUSED_HPP
#define DEEPEP_OPTIMIZED_MEGA_MOE_UNPERMUTE_FUSED_HPP
#if defined(__DAV_C310__)
#include <c_api/asc_simd.h>

namespace MegaMoeOptimizedImpl {

// 与原Cast/Muls/Add一致：BF16精确展开，逐项FP32乘后再加，最后仅一次BF16舍入。
// For pre-weighted routes, add the widened BF16 rows in the same order.
template <bool HasSharedOutput = false, bool AlreadyWeighted = false>
__simd_vf__ inline void WeightedUnpermuteVf(__ubuf__ bfloat16_t* inputs, __ubuf__ float* weights, uint32_t topK,
                                            uint32_t channels)
{
    const auto mask16 = asc_create_mask_b16(PAT_ALL);
    const auto mask32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero;
    asc_duplicate_scalar(zero, 0);
    vector_uint32_t productSign;
    if constexpr (HasSharedOutput && !AlreadyWeighted) {
        asc_duplicate_scalar(productSign, uint32_t{0x80000000});
    }
    auto output = inputs;
    for (uint32_t channel = 0; channel < channels; channel += 128U) {
        vector_float sum0, sum1, firstScale;
        auto input = inputs + channel;
        auto weight = weights;
        // 首项剥离：仍以第一个乘积初始化，保持signed-zero/舍入语义；
        // 避免在每128列、每个expert内动态分支。调用方已保证topK非零。
        vector_bfloat16_t firstValue;
        asc_loadalign_postupdate(firstValue, input, channels);
        if constexpr (!AlreadyWeighted) asc_loadalign_brc_postupdate(firstScale, weight, 1);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sum0), reinterpret_cast<vector_bfloat16_t&>(sum1), zero,
                  firstValue);
        if constexpr (!AlreadyWeighted) {
            asc_mul(sum0, sum0, firstScale, mask32);
            asc_mul(sum1, sum1, firstScale, mask32);
        }
        for (uint32_t item = 1; item < topK; ++item) {
            vector_bfloat16_t value;
            vector_float low, high, scale;
            asc_loadalign_postupdate(value, input, channels);
            if constexpr (!AlreadyWeighted) asc_loadalign_brc_postupdate(scale, weight, 1);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(low), reinterpret_cast<vector_bfloat16_t&>(high), zero,
                      value);
            if constexpr (!AlreadyWeighted) {
                asc_mul(low, low, scale, mask32);
                asc_mul(high, high, scale, mask32);
            }
            if constexpr (HasSharedOutput && !AlreadyWeighted) {
                // 只翻转已舍入乘积的符号位，再减去它，等价于将该 FP32 乘积相加。
                // 中间的位运算阻止 BiSheng 将此路径的乘和加收缩为一次舍入的 VMULA。
                auto& lowBits = reinterpret_cast<vector_uint32_t&>(low);
                auto& highBits = reinterpret_cast<vector_uint32_t&>(high);
                asc_xor(lowBits, lowBits, productSign, mask32);
                asc_xor(highBits, highBits, productSign, mask32);
                asc_sub(sum0, sum0, low, mask32);
                asc_sub(sum1, sum1, high, mask32);
            } else {
                asc_add(sum0, sum0, low, mask32);
                asc_add(sum1, sum1, high, mask32);
            }
        }
        if constexpr (HasSharedOutput) {
            // input 已推进到本槽的共享行，按原顺序在 FP32 路由累加之后相加。
            vector_bfloat16_t sharedValue;
            vector_float sharedLow, sharedHigh;
            asc_loadalign(sharedValue, input);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sharedLow), reinterpret_cast<vector_bfloat16_t&>(sharedHigh),
                      zero, sharedValue);
            asc_add(sum0, sum0, sharedLow, mask32);
            asc_add(sum1, sum1, sharedHigh, mask32);
        }
        vector_bfloat16_t out0, out1, packed, unused;
        asc_float2bfloat16_rn(out0, sum0, mask32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(out1, sum1, mask32, ASC_POSITION_EVEN);
        asc_deintlv(packed, unused, out0, out1);
        // 只覆盖已读完的第一行当前chunk；不覆盖后续channel或其他输入。
        asc_storealign_postupdate(output, packed, 128U, mask16);
    }
}
}  // namespace MegaMoeOptimizedImpl
#endif
#endif
