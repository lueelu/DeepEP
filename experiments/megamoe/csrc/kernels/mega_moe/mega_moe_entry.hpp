// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

// MegaMoE MTE device entry shared by the runtime DeepJIT source. The ordinary
// kernel keeps its original by-value parameter ABI; the SuperKernel entries
// read the same packed parameter block through MegaMoeArgs so both launches
// share one ABI, exactly like the LL dispatch entry.
#pragma once

#include <cstddef>
#include <cstdint>

#include "basic_api/kernel_basic_intf.h"
#if defined(DEEPEP_EP32_CUBE3510) || defined(DEEPEP_EP32_FIX3510) || \
    defined(DEEPEP_EP32_VEC3510) || defined(DEEPEP_EP32_MX3510)
#include "kernels/mega_moe_ep32/direct96/compact_3510.hpp"
#endif
#include "kernels/mega_moe_common/mega_moe_tiling.hpp"
#include "kernels/mega_moe_common/common/mega_moe_constants.hpp"

#if defined(__NPU_DEVICE__)
#include "mega_moe_wave_a8w4.hpp"
#include "mega_moe_wave_a8w8.hpp"
#endif

namespace MegaMoeEntry {

// Runtime argument block of the SuperKernel sub-entry. One field per explicit
// kernel parameter and in the same order, so the bind record and the ordinary
// launch share one ABI.
#ifdef DEEPEP_MEGAMOE_ROCE
static_assert(sizeof(MegaMoeTilingData) == 368U);
static_assert(offsetof(MegaMoeTilingData, weightLayout) == 53U && offsetof(MegaMoeTilingData, arena) == 232U);
#else
static_assert(sizeof(MegaMoeTilingData) == 224U);
#endif
struct MegaMoeArgs {
    __gm__ uint8_t* context;
    __gm__ uint8_t* x;
    __gm__ uint8_t* xScales;
    __gm__ uint8_t* topkIds;
    __gm__ uint8_t* topkWeights;
    __gm__ uint8_t* weight1;
    __gm__ uint8_t* weight2;
    __gm__ uint8_t* weightScales1;
    __gm__ uint8_t* weightScales2;
    __gm__ uint8_t* sharedWeight1;
    __gm__ uint8_t* sharedWeight2;
    __gm__ uint8_t* sharedWeightScales1;
    __gm__ uint8_t* sharedWeightScales2;
    __gm__ uint8_t* output;
    __gm__ uint8_t* expertTokenNums;
    __gm__ uint8_t* workspace;
    __gm__ uint8_t* timer;
#ifdef DEEPEP_EP32_DIRECT96
    Direct96Tiling tiling;
#else
    MegaMoeTilingData tiling;
#endif
    uint64_t ffts;
};
static_assert(sizeof(MegaMoeArgs) == 144U + sizeof(MegaMoeTilingData), "MegaMoE SuperKernel argument view must match the global ABI");
static_assert(offsetof(MegaMoeArgs, tiling) == 136U, "MegaMoE tiling slot offset");
static_assert(offsetof(MegaMoeArgs, ffts) == 136U + sizeof(MegaMoeTilingData), "MegaMoE ffts slot offset");

#if defined(__NPU_DEVICE__)
using namespace AscendC;

template <bool IsA8W4, bool FuseGateUp, bool EarlyWeights>
__aicore__ inline void MegaMoeBody(const MegaMoeArgs* args)
{
    InitSocState();
    util_set_ffts_config(args->ffts);
    constexpr int32_t kDispatchE4M3 = 4;
    // The wave keeps its own tiling copy: Init takes a mutable pointer while the
    // SuperKernel argument block is read-only.
    MegaMoeTilingData tiling = args->tiling;
#ifdef DEEPEP_EP32_NATIVE
    static_assert(IsA8W4 && FuseGateUp && !EarlyWeights);
    // The host supplies the full layout. Specialize arithmetic without changing B or arena strides.
    tiling.h = DEEPEP_EP32_NATIVE_H;
    tiling.hiddenDim = DEEPEP_EP32_NATIVE_I * 2U;
    tiling.moeExpertPerRank = DEEPEP_EP32_NATIVE_E;
    tiling.topK = DEEPEP_EP32_NATIVE_T;
    tiling.sharedExpertNum = DEEPEP_EP32_NATIVE_S;
    tiling.epWorldSize = 32U;
    tiling.dispatchRanksPerNode = 16U;
    tiling.aicNum = 28U;
    tiling.blockAivNum = 56U;
    tiling.sharedFp8 = tiling.bf16Decode = true;
#ifdef DEEPEP_EP32_BS96
    tiling.bs = 96U;
#endif
#endif
    if constexpr (IsA8W4) {
        MegaMoeImpl::MegaMoeA8W4Wave<bfloat16_t, bfloat16_t, float, fp4x2_e2m1_t, kDispatchE4M3,
                                     MegaMoeImpl::COMBINE_NO_QUANT, EarlyWeights, FuseGateUp>
            op;
        op.Init(args->context, args->x, args->topkIds, args->topkWeights, args->weight1, args->weight2, nullptr,
                args->weightScales1, args->weightScales2, args->xScales, args->sharedWeight1, args->sharedWeight2,
                args->sharedWeightScales1, args->sharedWeightScales2, args->output, args->expertTokenNums,
                args->workspace, &tiling, nullptr, args->timer);
        op.Process();
    } else {
        MegaMoeImpl::MegaMoeA8W8Wave<bfloat16_t, bfloat16_t, float, fp8_e4m3fn_t, kDispatchE4M3,
                                     MegaMoeImpl::COMBINE_NO_QUANT, EarlyWeights, false>
            op;
        op.Init(args->context, args->x, args->topkIds, args->topkWeights, args->weight1, args->weight2, nullptr,
                args->weightScales1, args->weightScales2, args->xScales, args->sharedWeight1, args->sharedWeight2,
                args->sharedWeightScales1, args->sharedWeightScales2, args->output, args->expertTokenNums,
                args->workspace, &tiling, nullptr);
        op.Process();
    }
}

template <bool IsA8W4, bool FuseGateUp, bool EarlyWeights, uint32_t kSkSlot>
__aicore__ inline void MegaMoeSk(const MegaMoeArgs* args, sk::SkSystemArgs* system_args)
{
    system_args->SkInit();
    MegaMoeBody<IsA8W4, FuseGateUp, EarlyWeights>(args);
}
#endif

}  // namespace MegaMoeEntry
