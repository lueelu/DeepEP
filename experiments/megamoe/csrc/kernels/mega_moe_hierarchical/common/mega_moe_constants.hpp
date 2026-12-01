/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026

#ifndef MEGA_MOE_CONSTANTS_H
#define MEGA_MOE_CONSTANTS_H

#include <cstdint>
#include "mega_moe_shared_policy.hpp"

namespace HierarchicalMegaMoeImpl {

enum class MegaMoeActMode : uint8_t {
    SWIGLU = 0U,
    SITU = 1U,
    SWIGLU_STEP = 2U,
    SWIGLU_OAI = 3U,
    GELU = 4U,
};

enum class MegaMoeActSubMode : uint8_t {
    DEFAULT = 0U,
    LINEAR = 1U,
};

constexpr uint64_t M_VALUE = 0UL;
constexpr uint64_t N_VALUE = 1UL;
constexpr uint64_t K_VALUE = 2UL;
constexpr uint64_t ACTIVATION_FACTOR_VALUE = 3UL;
constexpr uint64_t IDX_A_OFFSET = 0UL;
constexpr uint64_t IDX_B_OFFSET = 1UL;
constexpr uint64_t IDX_A_SCALE_OFFSET = 2UL;
constexpr uint64_t IDX_B_SCALE_OFFSET = 3UL;
constexpr uint64_t IDX_C_OFFSET = 5UL;
constexpr uint64_t IDX_C_SCALE_OFFSET = 6UL;
constexpr uint64_t IDX_FLAG_OFFSET = 7UL;
constexpr uint64_t IDX_B2_OFFSET = 8UL;
constexpr uint64_t IDX_B2_SCALE_OFFSET = 9UL;
constexpr uint64_t IDX_Y2_OFFSET = 10UL;
constexpr uint64_t IDX_M_OFFSET = 11UL;
constexpr uint64_t IDX_GMM1_OFFSET = 12UL;
constexpr uint64_t IDX_GMM2_OFFSET = 13UL;

constexpr int32_t INT_CACHELINE = 16;
constexpr uint32_t RANK_SYNC_COUNTER_OFFSET_BYTES = 48U * 1024U;
constexpr uint32_t RANK_SYNC_COUNTER_SLOT_BYTES = 64U;
constexpr uint64_t INT32_PER_256B = 8U;
constexpr uint32_t BITS_PER_BYTE = 8U;
constexpr int32_t MXFP_DIVISOR_SIZE = 64;
constexpr int32_t MXFP_SCALE_GROUP_NUM = 32;
constexpr int32_t MXFP_MULTI_BASE_SIZE = 2;
constexpr int64_t ALIGN_32 = 32LL;
constexpr int64_t ALIGN_128 = 128LL;
constexpr int64_t ALIGN_256 = 256LL;
constexpr int64_t ALIGN_512 = 512LL;
constexpr uint32_t HCCL_MAX_RANK_SIZE = 1024U;
constexpr uint32_t DOUBLE_BUFFER = 2U;
constexpr uint32_t RANK_ID = 0U;
constexpr uint32_t TOKEN_ID = 1U;
constexpr uint32_t TOPK_INDEX = 2U;
constexpr uint32_t WEIGHT_INDEX = 3U;
constexpr uint32_t SYNC_EVENT_ID0 = 0;
constexpr uint32_t SYNC_EVENT_ID1 = 1;
constexpr uint32_t SYNC_EVENT_ID2 = 2;
constexpr uint32_t SYNC_EVENT_ID3 = 3;
constexpr uint32_t SYNC_EVENT_ID4 = 4;
constexpr uint32_t SYNC_EVENT_ID5 = 5;
constexpr int64_t GM_FLAG_POLL_BACKOFF_CYCLES = 200;
constexpr int64_t E5M2_QUANT = 3U;
constexpr int64_t OVERFLOW_MODE_CTRL = 60U;
constexpr uint8_t COMBINE_NO_QUANT = 0;
constexpr uint8_t MXFP8_E4M3_COMM_QUANT = 4;
constexpr uint32_t META_INFO_SIZE = 8U;
constexpr uint8_t GROUPED_MATMUL_MODE_GENERAL = 0U;
constexpr uint8_t GROUPED_MATMUL_MODE_A8W4 = 1U;
constexpr uint8_t GROUPED_MATMUL_MODE_A8W8_NZ = 2U;

constexpr uint32_t L1_TILE_M_256 = 256U;
constexpr uint32_t L1_TILE_M_128 = 128U;
constexpr uint32_t L1_TILE_N = 256U;
constexpr uint32_t L0_TILE_K = 128U;
constexpr uint32_t ACTIVATION_N_HALF = 2U;
constexpr uint32_t ACTIVATION_N_SINGLE = 1U;
#if defined(__NPU_DEVICE__)
__aicore__
#endif
inline constexpr uint32_t ActivationFactor(uint8_t actMode)
{
    return actMode == static_cast<uint8_t>(MegaMoeActMode::GELU) ? ACTIVATION_N_SINGLE : ACTIVATION_N_HALF;
}
// 路由 W4A8 GMM1：逻辑 gate/up 各 128 列，物理 GEMM 仍为 N256。
constexpr uint32_t GMM1_FUSED_TILE_N = L1_TILE_N / ACTIVATION_N_HALF;
// W4A8 的 host wave 预算和 device Dispatch 共用同一实际每卡 BS 边界。
constexpr uint32_t W4A8_SMALL_BATCH_MAX_TOKENS = 256U;

// GELU 提前加权的查表区：AIV1 的 M128 激活 epilogue 用 32KB 表替代 erf。
// 起始地址与 MTE 路径保持一致，紧跟 epilogue 静态 UB（132KB）之后；
// 动态阶段（Dispatch/SendMask/Unpermute）预算由 host 限制在该地址以下。
constexpr uint32_t MTE_GELU_LUT_UB_BEGIN = 136U * 1024U;
constexpr uint32_t MTE_GELU_LUT_WORD_CAPACITY = 8192U;
constexpr uint32_t MTE_GELU_LUT_KEY_COUNT = 1U << 16U;
constexpr uint32_t MTE_GELU_LUT_PAGE_SHIFT = 7U;
constexpr uint32_t MTE_GELU_LUT_PAGE_SIZE = 1U << MTE_GELU_LUT_PAGE_SHIFT;
// 与 stage/mega_moe_gmm2_combine.hpp 的 WAVE_COMBINE_UB_LIMIT 对齐：
// 查表区不得越过 Combine/GMM2 就绪区占用的高地址段。
static_assert(MTE_GELU_LUT_UB_BEGIN + MTE_GELU_LUT_WORD_CAPACITY * sizeof(uint32_t) <= 184U * 1024U);
}  // namespace HierarchicalMegaMoeImpl

#endif  // MEGA_MOE_CONSTANTS_H
