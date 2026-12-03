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

#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_TYPES_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_TYPES_H

#include "lib/std/tuple.h"
#include "tensor_api/tensor.h"
#include "../mega_moe_tiling.hpp"
#include "mega_moe_constants.hpp"
#include "mega_moe_workspace.hpp"
#include "mega_moe_wave_schedule.hpp"
#include "../mc2_common/mc2_moe_context.hpp"

class OptimizedAscendTimerDevice;

namespace MegaMoeOptimizedImpl {

using namespace AscendC;

using ProblemShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;

// GMM1/GMM2 逐专家遍历的公共状态。expertIdx 标识当前专家，globalTokenStartIndex 表示该专家
// 在本卡 MoE 专家紧凑 token 序列中的起始索引。
// N/K 使用 GMM1 约定，GMM2 在执行配置中转换；计算主循环的 M 保留完整专家行数。
// GMM1/GMM2 分别持有上下文，执行时只读，当前范围用 ExpertSlice 表达；独立 AIV1 可建立局部 slice 视图。
struct ExpertContext {
    ProblemShape problemShape;
    int64_t globalTokenStartIndex = 0;
    uint32_t expertIdx = 0U;
};

// GMM1/GMM2 执行期间共同维护的流水状态；引用成员将更新直接回写到调用方持有的状态。
struct GmmRuntimeState {
    uint32_t& startBlockIdx;
    int32_t& vecSetSyncCom;
    uint16_t& pingpongIdx;
};

using Mc2MoeContext = MegaMoeOptimizedComm::Mc2MoeContext;

struct GMMAddrInfo {
    GM_ADDR aGlobal;
    GM_ADDR bGlobal;
    GM_ADDR aScaleGlobal;
    GM_ADDR bScaleGlobal;
    GM_ADDR gmm1OutGlobal;
    GM_ADDR gmm2OutGlobal;
    GM_ADDR metaInfoGlobal;
    __gm__ int32_t* activationToGmm2Flag;
    __gm__ int32_t* dispatchToGmm1Flag;
    __gm__ int32_t* gmm2CombineSyncCounter;
    __gm__ int32_t* gmmToEpilogueFlag;
    __gm__ int32_t* sharedExpertGmm2TileCounter;
    // 仅 Wave 调试采集设置；其他调用保持空指针。
    OptimizedAscendTimerDevice* timer = nullptr;
    // 仅非量化、非prefetch的routed Wave启用；GM计数此时表示issued而非completed。
    bool gmm1AsyncCompletion = false;
    // 完整专家行数，不是当前wave/slice的M；0表示未知，缓存策略保持默认。
    uint32_t expertTokenCount = 0U;
};

// 保存 TensorList 入口地址，供按 expert 布局解析当前专家权重。
struct ExpertWeightTensorListAddrs {
    GM_ADDR weight1 = nullptr;
    GM_ADDR weightScales1 = nullptr;
    GM_ADDR weight2 = nullptr;
    GM_ADDR weightScales2 = nullptr;
};

struct Params {
    GM_ADDR aGmAddr;
    GM_ADDR inputScaleGmAddr = nullptr;  // 非空表示已经量化的 FP8 输入。
    GM_ADDR expertIdxGmAddr;
    GM_ADDR bGmAddr;
    GM_ADDR bScaleGmAddr;
    GM_ADDR b2GmAddr;
    GM_ADDR b2ScaleGmAddr;
    GM_ADDR sharedBGmAddr;
    GM_ADDR sharedBScaleGmAddr;
    GM_ADDR sharedB2GmAddr;
    GM_ADDR sharedB2ScaleGmAddr;
    GM_ADDR probsGmAddr;
    GM_ADDR y2GmAddr;
    GM_ADDR expertTokenNumsOutGmAddr;
    WorkspaceInfo workspaceInfo;
    PeermemInfo peermemInfo;
    MegaMoeOptimizedTilingData* tilingData;
};

enum class AddrUpdateMode : int32_t { GMM1, GMM2 };

struct BlockJobContext {
    uint32_t jobIndex;
    uint32_t totalJobs;
};

// Count/flag workspace 的物理分区；当前与 BlockJobContext 同值，但其编号由 workspace 生产者和消费者共同约定。
struct BlockWorkspaceContext {
    uint32_t blockIdx;
    uint32_t blockNum;
};

template <typename T>
struct PackedElementTraits {
    static constexpr uint32_t ELEMENTS_PER_BYTE = Std::IsSame<T, fp4x2_e2m1_t>::value ? 2U : 1U;
};

struct AivJobContext {
    uint32_t jobIndex;
    uint32_t totalJobs;
};

struct MoeStageCommonConfig {
    uint32_t rankId;
    uint32_t worldSize;
    uint32_t moeExpertPerRank;
    uint32_t sharedExpertNum;
    uint32_t tokenNum;
    uint32_t topK;
    uint32_t tokenHiddenDim;
    uint32_t gmm1OutputDim;
};

// GMM1/GMM2 共用的执行方式：当前 block 的任务分工、矩阵模板模式和专家权重布局。
struct GmmExecutionConfig {
    BlockJobContext blockJob;
    int32_t groupedMatmulMode;
    bool isPerExpertWeightTensor;
    bool isSharedPerExpertWeightTensor{false};
};

// 各流水阶段在同步 workspace 中为每个专家预留的 slot 数量。
struct MoeSyncWorkspaceLayout {
    int32_t dispatchFlagSlotCountPerExpert;
    int32_t activationFlagSlotCountPerExpert;
};

struct GroupSyncSlotLayout {
    uint32_t baseSlotCountPerGroup;
    uint32_t extraSlotGroupCount;
};

}  // namespace MegaMoeOptimizedImpl

#endif  // DEEPEP_OPTIMIZED_MEGA_MOE_TYPES_H
