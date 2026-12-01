// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

/*!
 * \file mega_moe_workspace.h
 * \brief
 */

#ifndef MEGA_MOE_WORKSPACE_H
#define MEGA_MOE_WORKSPACE_H

// peermem 窗口的布局与尺寸（含 HOST_DEVICE / GM_ADDR 宏与基础 include）。
#include "kernels/mega_moe_common/implementation_namespace.hpp"
#include "kernels/mega_moe_common/common/mega_moe_peermem.hpp"
#include "kernels/mega_moe_common/common/mega_moe_wave_window.hpp"

namespace DEEPEP_MEGAMOE_IMPL_NAMESPACE {

HOST_DEVICE bool MteA8W4LinearStorageEligible(const MegaMoeTilingData& tilingData)
{
    if (tilingData.topoType != TOPO_TYPE_MTE || tilingData.epWorldSize != 32U || tilingData.topK > 8U ||
        tilingData.groupedMatmulMode != GROUPED_MATMUL_MODE_A8W4 ||
        tilingData.combineQuantMode != COMBINE_NO_QUANT || tilingData.topkWeightsPrefetch != 0U ||
        tilingData.actMode != static_cast<uint8_t>(MegaMoeActMode::SWIGLU)) {
        return false;
    }

    // Original EP32 SwiGLU keeps logical rows resident so AIV1 can run
    // Dispatch, activation and Combine independently. Bound the per-row
    // allocation and retain the three-slot layout for high-fan-out workloads.
    constexpr uint64_t linearStorageBudgetBytes = 32ULL << 30;
    const uint64_t input = tilingData.h;
    const uint64_t activation = tilingData.hiddenDim / ACTIVATION_N_HALF;
    const uint64_t scale = (input + activation) / MXFP_SCALE_GROUP_NUM;
    const uint64_t bytesPerRow = input + activation + scale + 32U + 2U * (tilingData.hiddenDim + input);
    return static_cast<uint64_t>(tilingData.maxOutputSize) * bytesPerRow <= linearStorageBudgetBytes;
}

HOST_DEVICE uint32_t MteWorkspaceWindowSlots(const MegaMoeTilingData& tilingData)
{
    const bool unsupported = tilingData.topoType != TOPO_TYPE_MTE || tilingData.combineQuantMode != COMBINE_NO_QUANT;
    return WaveWindowSlotCount(!unsupported && !MteA8W4LinearStorageEligible(tilingData),
                               tilingData.groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4);
}

HOST_DEVICE bool MteGeluLinearWindowEligible(const MegaMoeTilingData& tilingData)
{
    const bool supportedWindow = (tilingData.epWorldSize == 32U && tilingData.bs <= 2048U) ||
        (tilingData.epWorldSize == 16U && tilingData.bs <= W4A8_SMALL_BATCH_MAX_TOKENS);
    return supportedWindow && tilingData.topoType == TOPO_TYPE_MTE &&
        tilingData.groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 && tilingData.combineQuantMode == COMBINE_NO_QUANT &&
        tilingData.sharedExpertNum == 0U && tilingData.topkWeightsPrefetch == 1U &&
        tilingData.actMode == static_cast<uint8_t>(MegaMoeActMode::GELU);
}

HOST_DEVICE uint64_t MteWorkspaceRowCapacity(const MegaMoeTilingData& tilingData)
{
    const auto ringRows = WaveWindowRowCapacity(tilingData.maxOutputSize, tilingData.mGroupsPerWave,
                                                MteWorkspaceWindowSlots(tilingData));
    // Balanced GELU windows can use linear storage and independent AIV1 scheduling.
    // The actual receive count still selects the original ring under skew.
    if (!MteGeluLinearWindowEligible(tilingData)) {
        return ringRows;
    }
    const auto balancedRows = static_cast<uint64_t>(tilingData.bs) * tilingData.topK;
    const auto linearRows = balancedRows < tilingData.maxOutputSize ? balancedRows : tilingData.maxOutputSize;
    return linearRows > ringRows ? linearRows : ringRows;
}

HOST_DEVICE bool MteWorkspaceWindowed(const MegaMoeTilingData& tilingData)
{
    return MteWorkspaceRowCapacity(tilingData) < tilingData.maxOutputSize;
}

HOST_DEVICE WaveRowMapping MteWaveRowMapping(const MegaMoeTilingData& tilingData, uint64_t waveId,
                                                    uint64_t logicalStart)
{
    return MakeWaveRowMapping(tilingData.maxOutputSize, MteWorkspaceRowCapacity(tilingData),
                              tilingData.mGroupsPerWave, MteWorkspaceWindowSlots(tilingData), waveId, logicalStart);
}

constexpr int64_t EXCEPTION_DUMP_REGION_SIZE = 60 * 1024LL;  // 异常dump区
constexpr int64_t SIZE_INT_8 = 1U;
constexpr int64_t SIZE_INT_32 = 4U;
constexpr int64_t SIZE_BF_16 = 2U;

HOST_DEVICE uint32_t MteTokenCombineRowBufferCount(const MegaMoeTilingData& t, bool linear)
{
    if (t.bs <= W4A8_SMALL_BATCH_MAX_TOKENS) {
        return WAVE_COMBINE_MAX_ROW_BUFFER_COUNT;
    }
    const auto rowBytes = Ops::Base::CeilAlign(uint64_t{t.h} * 2U, uint64_t{32});
    const auto ringEnd = WAVE_COMBINE_UB_BASE + WAVE_COMBINE_MAX_ROW_BUFFER_COUNT * rowBytes;
    return linear && MteGeluLinearWindowEligible(t) && ringEnd <= MTE_GELU_LUT_UB_BEGIN
        ? WAVE_COMBINE_MAX_ROW_BUFFER_COUNT : WAVE_COMBINE_PREFILL_ROW_BUFFER_COUNT;
}

// The table is loaded after quant/route/reset, and expires before Unpermute. Only the
// Dispatch rings, no-quant Combine and the M128 GELU epilogue reuse AIV1 UB in its lifetime.
HOST_DEVICE bool MteGeluLutFits(const MegaMoeTilingData& t, uint32_t ubBytes)
{
    if (t.topoType != TOPO_TYPE_MTE || t.groupedMatmulMode != GROUPED_MATMUL_MODE_A8W4 ||
        t.combineQuantMode != COMBINE_NO_QUANT || t.sharedExpertNum != 0 || t.topkWeightsPrefetch != 1 ||
        t.actMode != static_cast<uint8_t>(MegaMoeActMode::GELU)) return false;
    const auto& d = t.dispatchBufferConfig;
    const uint64_t prefix = Ops::Base::CeilAlign(uint64_t{t.epWorldSize} * t.moeExpertPerRank * 4, uint64_t{32});
    const uint64_t indices = Ops::Base::CeilAlign(static_cast<uint64_t>(d.routeItemsPerBatch) * 4, uint64_t{32});
    const uint64_t counts = Ops::Base::CeilAlign(uint64_t{t.moeExpertPerRank} * 4, uint64_t{32});
    const uint64_t dispatchEnd = prefix + indices + counts + static_cast<uint64_t>(d.bufferCount) *
        (static_cast<uint64_t>(d.copyBufferBytes) + INT32_PER_256B * sizeof(int32_t));
    const uint32_t slots = MteTokenCombineRowBufferCount(t, true);
    const uint64_t combineEnd = WAVE_COMBINE_UB_BASE + slots * Ops::Base::CeilAlign(uint64_t{t.h} * 2, uint64_t{32});
    constexpr uint64_t metadataEnd = META_INFO_TENSOR_ADDR + WAVE_COMBINE_META_INFO_TOKEN_CAPACITY *
                                      META_INFO_SIZE * sizeof(int32_t);
    return dispatchEnd <= MTE_GELU_LUT_UB_BEGIN && combineEnd <= MTE_GELU_LUT_UB_BEGIN && metadataEnd <= ubBytes;
}

struct WorkspaceInfo {
    GM_ADDR geluLutPtr{nullptr};
    GM_ADDR dispatchRevDataPtr;
    GM_ADDR dispatchRevScalePtr;
    GM_ADDR dispatchRevWeightsPtr{nullptr};
    GM_ADDR activationQuantDataPtr;
    GM_ADDR activationQuantScalePtr;
    GM_ADDR expertRevTokenNumsPtr;
    GM_ADDR metaInfoPtr;
    GM_ADDR flagActivationToGmm2Ptr;
    GM_ADDR flagDispatchToGmm1Ptr;
    GM_ADDR flagSendCntCalToUpdParamsPtr;
    GM_ADDR flagGmmToEpiloguePtr{nullptr};
#ifdef DEEPEP_MEGAMOE_ROCE
    GM_ADDR routedConsumedPtr{nullptr};
#endif
    GM_ADDR gmm2ReadyPtr{nullptr};
    GM_ADDR gmm2CombineSyncCounterPtr{nullptr};
    GM_ADDR cumsumInfoPtr{nullptr};
    GM_ADDR gmm1MmadResPtr{nullptr};
    GM_ADDR gmm2MmadResPtr{nullptr};
    GM_ADDR sharedExpertResultPtr{nullptr};
    GM_ADDR sharedExpertGmm1OutPtr{nullptr};
    GM_ADDR sharedExpertInputDataPtr{nullptr};
    GM_ADDR sharedExpertInputScalePtr{nullptr};
    GM_ADDR sharedExpertActivationDataPtr{nullptr};
    GM_ADDR sharedExpertActivationScalePtr{nullptr};
    GM_ADDR gmm1TileStatusPtr{nullptr};  // GMM1 tile 就绪状态位区（仅 prefetch 软同步分配）
    GM_ADDR sharedExpertGmm2TileCounterPtr{nullptr};

    GM_ADDR maskSlotPtr{nullptr};        // urma发送mask临时GM
    GM_ADDR dispatchL1CommPtr{nullptr};  // dispatch L1 communication workspace
    GM_ADDR dispatchCursorPtr{nullptr};  // dispatch cnt for each expert
    GM_ADDR dispatchDonePtr{nullptr};    // dispatch done
    GM_ADDR dispatchL2CommPtr{nullptr};  // dispatch l2 communication workspace

    // 连续 flag 通知区（自 flagActivationToGmm2Ptr 起）的 int32 元素总数。
    // 在分配处顺手记账，保证 ResetSyncStatus 的清零范围与分配范围恒同源。
    GM_ADDR flagTopkValidIndexSyncPtr{nullptr};
    GM_ADDR flagRoutedFfnDonePtr{nullptr};
    GM_ADDR flagSharedActivationDonePtr{nullptr};
    GM_ADDR flagSharedGmm1DonePtr{nullptr};
    int64_t flagResetElementCount{0};
    // prefetch 软同步 GMM1 tile 状态区的 int32 元素总数（未分配时为 0）。
    int64_t gmm1TileStatusElementCount{0};

    int64_t workspaceSize;
    HOST_DEVICE WorkspaceInfo() = default;
    HOST_DEVICE WorkspaceInfo(GM_ADDR base, const MegaMoeTilingData* tilingData, uint32_t serverNum = 1)
    {
        InitializeWorkspaceLayout(base, tilingData, serverNum);
    }

private:
    HOST_DEVICE void InitializeWorkspaceLayout(GM_ADDR base, const MegaMoeTilingData* tilingData, uint32_t serverNum)
    {
        geluLutPtr = tilingData->geluLutWords ? base : nullptr;
        workspaceSize = Ops::Base::CeilAlign(static_cast<int64_t>(tilingData->geluLutWords) * SIZE_INT_32, ALIGN_512);
        const int64_t rowCapacity = static_cast<int64_t>(MteWorkspaceRowCapacity(*tilingData));
        dispatchRevDataPtr = base + workspaceSize;
        workspaceSize += Ops::Base::CeilAlign(
            SIZE_INT_8 * rowCapacity * tilingData->h, ALIGN_512);
        dispatchRevScalePtr = base + workspaceSize;

        int64_t dispatchScaleElementsPerToken =
            Ops::Base::CeilDiv(static_cast<int64_t>(tilingData->h), static_cast<int64_t>(MXFP_DIVISOR_SIZE)) *
            MXFP_MULTI_BASE_SIZE;
        workspaceSize +=
            Ops::Base::CeilAlign(SIZE_INT_8 * rowCapacity * dispatchScaleElementsPerToken, ALIGN_512);

        if (tilingData->topkWeightsPrefetch == 1 && tilingData->topoType == TOPO_TYPE_URMA) {
            dispatchRevWeightsPtr = base + workspaceSize;
            uint32_t weightAlignBytes = Ops::Base::CeilAlign(static_cast<uint32_t>(tilingData->topK * sizeof(float)),
                                                             static_cast<uint32_t>(ALIGN_32));
            workspaceSize += Ops::Base::CeilAlign(
                static_cast<int64_t>(tilingData->maxOutputSize) * static_cast<int64_t>(weightAlignBytes), ALIGN_512);
        }

        activationQuantDataPtr = base + workspaceSize;
        workspaceSize += Ops::Base::CeilAlign(SIZE_INT_8 * rowCapacity * tilingData->hiddenDim /
                                                  ActivationFactor(tilingData->actMode),
                                              ALIGN_512);

        activationQuantScalePtr = base + workspaceSize;
        workspaceSize += Ops::Base::CeilAlign(
            SIZE_INT_8 * rowCapacity * tilingData->hiddenDim / ActivationFactor(tilingData->actMode) / MXFP_SCALE_GROUP_NUM,
            ALIGN_512);

        expertRevTokenNumsPtr = base + workspaceSize;
        int64_t expertMajorPaddedCountBytes =
            static_cast<int64_t>(tilingData->moeExpertPerRank) * ALIGN_32 * tilingData->aicNum;
        int64_t blockMajorCountStride = static_cast<int64_t>(
            Ops::Base::CeilAlign(tilingData->moeExpertPerRank, static_cast<uint32_t>(INT_CACHELINE)));
        int64_t blockMajorCountBytes =
            blockMajorCountStride * static_cast<int64_t>(sizeof(int32_t)) * tilingData->aicNum;
#ifdef DEEPEP_MEGAMOE_ROCE
        int64_t expertCountWorkspaceBytes =
            UsesMteLayout(tilingData->topoType) ? blockMajorCountBytes : expertMajorPaddedCountBytes;
#else
        int64_t expertCountWorkspaceBytes =
            tilingData->topoType == TOPO_TYPE_MTE ? blockMajorCountBytes : expertMajorPaddedCountBytes;
#endif
        workspaceSize += Ops::Base::CeilAlign(expertCountWorkspaceBytes, ALIGN_512);

        metaInfoPtr = base + workspaceSize;
        workspaceSize += Ops::Base::CeilAlign(rowCapacity * ALIGN_32, ALIGN_512);

        // 以下三组 flag 仅由 MoE 专家使用；共享专家路径不使用这些 flag。
#ifdef DEEPEP_MEGAMOE_ROCE
        const bool useMteWaveCombine = UsesMteLayout(tilingData->topoType);
#else
        const bool useMteWaveCombine = tilingData->topoType == TOPO_TYPE_MTE;
#endif
        int64_t maxWavesPerExpert =
            Ops::Base::CeilDiv(static_cast<int64_t>(tilingData->maxOutputSize), static_cast<int64_t>(L1_TILE_M_256));
        int64_t waveFlagSlotsPerExpert = maxWavesPerExpert * static_cast<int64_t>(INT_CACHELINE);
        // MTE GMM2 按 256-token M group 消费 activation；URMA 只使用每个专家的首槽。
#ifdef DEEPEP_MEGAMOE_ROCE
        int64_t activationFlagSlotsPerExpert =
            UsesMteLayout(tilingData->topoType) ? waveFlagSlotsPerExpert : static_cast<int64_t>(INT_CACHELINE);
#else
        int64_t activationFlagSlotsPerExpert =
            tilingData->topoType == TOPO_TYPE_MTE ? waveFlagSlotsPerExpert : static_cast<int64_t>(INT_CACHELINE);
#endif
        int64_t moeExpertCount = static_cast<int64_t>(tilingData->moeExpertPerRank);

        // 所有 Scalar 通知都放在同一段连续 workspace 中。每个逻辑槽独占一个 64B cache line，
        // 因而 ResetFlagList 可以按任务分区一次清理完整区域。
        int64_t flagRegionBeginOffset = workspaceSize;
        flagActivationToGmm2Ptr = base + workspaceSize;
        workspaceSize += SIZE_INT_32 * moeExpertCount * activationFlagSlotsPerExpert;
        flagDispatchToGmm1Ptr = base + workspaceSize;
        workspaceSize += SIZE_INT_32 * moeExpertCount * waveFlagSlotsPerExpert;

        // 每(expert, aiCore)单独占一个cache_line
        flagSendCntCalToUpdParamsPtr = base + workspaceSize;
        workspaceSize += SIZE_INT_32 * INT_CACHELINE * moeExpertCount * tilingData->aicNum;

        // 每个 AIC 的就绪序列与前面的 flag 连续存放，使 ResetFlagList 能用同一次 MTE reset 清理；
        // 每个序列独占一个 64B cache line。
        // W4 GMM1 activation 始终使用该序号；采用 tile Combine 的非量化路径也复用它。
        bool isW4Mode = tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 ||
                        tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4 ||
                        tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4_NZ;
#ifdef DEEPEP_MEGAMOE_ROCE
        if (isW4Mode || (UsesMteLayout(tilingData->topoType) && tilingData->combineQuantMode == COMBINE_NO_QUANT)) {
#else
        if (isW4Mode || (tilingData->topoType == TOPO_TYPE_MTE && tilingData->combineQuantMode == COMBINE_NO_QUANT)) {
#endif
            flagGmmToEpiloguePtr = base + workspaceSize;
            workspaceSize += static_cast<int64_t>(tilingData->aicNum) * INT_CACHELINE * SIZE_INT_32;
#ifdef DEEPEP_MEGAMOE_ROCE
            if (UseHierarchicalRoce(tilingData) && isW4Mode) {
                routedConsumedPtr = base + workspaceSize;
                workspaceSize += static_cast<int64_t>(tilingData->aicNum) * INT_CACHELINE * SIZE_INT_32;
            }
#endif
        }

#ifdef DEEPEP_MEGAMOE_ROCE
        if (UsesMteLayout(tilingData->topoType) &&
            (tilingData->combineQuantMode != COMBINE_NO_QUANT ||
             tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 || UseHierarchicalRoce(tilingData))) {
            // Full-row Combine (W4A8 or hierarchical W8A8) owns one counter per slice's first M-group.
#else
        if (tilingData->topoType == TOPO_TYPE_MTE && (tilingData->combineQuantMode != COMBINE_NO_QUANT ||
                                                      tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4)) {
            // A8W4 非量化 Combine：每个 slice 按首 M-group 独占一个 64B 计数槽。
#endif
            // 用最大 M-group 数预留地址，避免跨 wave 复用槽而让快核提前放行旧 slice。
            // 本区仍位于连续 flag reset 范围内，每次算子调用统一清零；量化路径布局不变。
            gmm2ReadyPtr = base + workspaceSize;
            int64_t readySlotsPerExpert = tilingData->combineQuantMode == COMBINE_NO_QUANT
                                              ? waveFlagSlotsPerExpert
                                              : static_cast<int64_t>(tilingData->aicNum) * INT_CACHELINE;
            workspaceSize += SIZE_INT_32 * moeExpertCount * readySlotsPerExpert;
        }

        if (tilingData->topoType == TOPO_TYPE_URMA) {
            gmm2CombineSyncCounterPtr = base + workspaceSize;
            workspaceSize += static_cast<int64_t>(tilingData->combineSyncSlotCountPerExpert) * moeExpertCount *
                             INT_CACHELINE * SIZE_INT_32;
        }

        // Shared expert GMM2 tile counter: tile 级 flag counter, 每 shared expert 一组 slot。
        // 纳入连续 flag 区以便 ResetFlagList 一次性清零。
        if (tilingData->sharedExpertNum > 0) {
            sharedExpertGmm2TileCounterPtr = base + workspaceSize;
            int64_t tokenGroupCount =
                Ops::Base::CeilDiv(static_cast<int64_t>(tilingData->bs), static_cast<int64_t>(L1_TILE_M_256));
            workspaceSize +=
                SIZE_INT_32 * tokenGroupCount * static_cast<int64_t>(tilingData->sharedExpertNum) * INT_CACHELINE;
        }
        if (useMteWaveCombine && tilingData->sharedExpertNum > 0 &&
            tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4) {
            // Independent protocols: input AIV1 subgroup, routed AIC completion, shared activation, shared AIC GMM1
            // completion.
            const int64_t coreFlagBytes = static_cast<int64_t>(tilingData->aicNum) * INT_CACHELINE * SIZE_INT_32;
            flagTopkValidIndexSyncPtr = base + workspaceSize;
            workspaceSize += coreFlagBytes;
            flagRoutedFfnDonePtr = base + workspaceSize;
            workspaceSize += coreFlagBytes;
            flagSharedActivationDonePtr = base + workspaceSize;
            workspaceSize += coreFlagBytes;
            flagSharedGmm1DonePtr = base + workspaceSize;
            workspaceSize += coreFlagBytes;
        }
        flagResetElementCount = (workspaceSize - flagRegionBeginOffset) / SIZE_INT_32;

        // A8W4 / Combine 量化路径的条件 workspace 分配。
        // 以下条件分配与 mega_moe.h 编译期守卫 (ENABLE_A8W4 / CombineQuantMode) 一致，
        // 由 TilingKey 保证同步。
        // W4 Wave-ahead Dispatch 与 layered A8W4 都会跨 Activation 保留 cumsum；Activation 会覆盖对应 UB，
        // 因此需要逐物理 block 的 GM 备份。A8W8 的 cumsum 常驻 AIV1 UB 并按 wave 连续推进，不需要该备份。
        cumsumInfoPtr = nullptr;
        gmm1MmadResPtr = nullptr;
        gmm2MmadResPtr = nullptr;
#ifdef DEEPEP_MEGAMOE_ROCE
        bool activationOverwritesDispatchCumsum =
            tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 ||
            (UsesMteLayout(tilingData->topoType) && (tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4 ||
                                                     tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4_NZ));
#else
        bool activationOverwritesDispatchCumsum =
            tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 ||
            (tilingData->topoType == TOPO_TYPE_MTE && (tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4 ||
                                                       tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A4W4_NZ));
#endif
        if (activationOverwritesDispatchCumsum) {
            // cumsumInfo：逐核备份 cumsum 状态，每核 moeExpertPerRank × epWorldSize 个 int32。
            cumsumInfoPtr = base + workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(static_cast<int64_t>(SIZE_INT_32 * tilingData->moeExpertPerRank *
                                                                       tilingData->epWorldSize),
                                                  ALIGN_32) *
                             tilingData->aicNum;
        }
        if (tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 || tilingData->topkWeightsPrefetch == 1) {
            // gmm1MmadRes：GMM1 matmul 输出，布局为 rowCapacity × hiddenDim 个 BF16。
            gmm1MmadResPtr = base + workspaceSize;
            workspaceSize += SIZE_BF_16 * rowCapacity * tilingData->hiddenDim;
        }
        // gmm2MmadRes：GMM2 matmul 输出，布局为 rowCapacity × h 个 BF16；
        // A8W4 GMM1 和 Combine 量化路径需要该区域。
        if (tilingData->groupedMatmulMode == GROUPED_MATMUL_MODE_A8W4 ||
            tilingData->combineQuantMode != COMBINE_NO_QUANT || tilingData->topoType == TOPO_TYPE_URMA ||
            useMteWaveCombine) {
            if (useMteWaveCombine) {
                workspaceSize = Ops::Base::CeilAlign(workspaceSize, static_cast<int64_t>(ALIGN_512));
            }
            gmm2MmadResPtr = base + workspaceSize;
            // MTE wave 路径只保留在途 wave；复用前由全角色 wave 屏障保证
            // 上一个同槽 wave 的 GMM2/Combine 已排空。
            int64_t gmm2OutputBytes = static_cast<int64_t>(SIZE_BF_16) * rowCapacity *
                                      static_cast<int64_t>(tilingData->h);
            workspaceSize += useMteWaveCombine ? Ops::Base::CeilAlign(gmm2OutputBytes, static_cast<int64_t>(ALIGN_512))
                                               : gmm2OutputBytes;
        }

        // GMM1 tile 状态位区（仅 prefetch 路径分配，用于 AIC→AIV 软同步）。
        // 每个 tile 状态和末尾 allDone 状态都独占一条 64B cache line。
        gmm1TileStatusPtr = nullptr;
        if (tilingData->topkWeightsPrefetch == 1) {
            gmm1TileStatusPtr = base + workspaceSize;
            int64_t statusSlots =
                static_cast<int64_t>(tilingData->moeExpertPerRank) * tilingData->maxTilesPerExpert + 1;
            gmm1TileStatusElementCount = statusSlots * INT_CACHELINE;
            int64_t statusBytes = SIZE_INT_32 * statusSlots * INT_CACHELINE;
            workspaceSize += Ops::Base::CeilAlign(statusBytes, ALIGN_512);
        }
        if (tilingData->topoType == TOPO_TYPE_URMA) {
            maskSlotPtr = base + workspaceSize;
            int64_t sendTotalNum = static_cast<int64_t>(tilingData->bs) * tilingData->topK;
            int64_t compareCount = Ops::Base::CeilAlign(sendTotalNum * (int64_t)sizeof(int32_t), (int64_t)ALIGN_256) /
                                   (int64_t)sizeof(int32_t);
            int64_t maskAlignSize = Ops::Base::CeilAlign(compareCount / 8, (int64_t)ALIGN_32);
            int64_t maskSlotSize = maskAlignSize + (int64_t)ALIGN_32;  // mask + 32B count

            workspaceSize += Ops::Base::CeilAlign(
                (int64_t)tilingData->moeExpertPerRank * tilingData->epWorldSize * maskSlotSize, (int64_t)ALIGN_512);

            dispatchL1CommPtr = base + workspaceSize;
            int64_t serverWorkspaceBytes =
                static_cast<int64_t>(ALIGN_32) + static_cast<int64_t>(tilingData->bs) * ALIGN_32;
            workspaceSize += Ops::Base::CeilAlign(static_cast<int64_t>(serverNum) * serverWorkspaceBytes,
                                                  static_cast<int64_t>(ALIGN_512));

            dispatchCursorPtr = base + workspaceSize;
            workspaceSize +=
                Ops::Base::CeilAlign(static_cast<int64_t>(serverNum * SIZE_INT_32), static_cast<int64_t>(ALIGN_512));

            dispatchDonePtr = base + workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(static_cast<int64_t>(tilingData->aicNum * SIZE_INT_32),
                                                  static_cast<int64_t>(ALIGN_512));

            dispatchL2CommPtr = base + workspaceSize;
            int64_t flagSnapshotBytes = static_cast<int64_t>(tilingData->bs) * static_cast<int64_t>(sizeof(uint64_t));
            int64_t dispatchL2ScratchBytes = Ops::Base::CeilAlign(flagSnapshotBytes, static_cast<int64_t>(ALIGN_512));
            workspaceSize += static_cast<int64_t>(tilingData->aicNum) * dispatchL2ScratchBytes;
        }

        // 共享专家 workspace buffer。
        if (tilingData->sharedExpertNum > 0) {
            // sharedExpertResult：共享专家 GMM2 输出 [sharedExpertNum × bs × h]。
            sharedExpertResultPtr = base + workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(
                SIZE_BF_16 * tilingData->bs * tilingData->sharedExpertNum * tilingData->h, ALIGN_512);
            // sharedExpertGmm1Out：共享专家 GMM1 输出 [sharedExpertNum × bs × hiddenDim]。
            sharedExpertGmm1OutPtr = base + workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(
                SIZE_BF_16 * tilingData->bs * tilingData->sharedExpertNum * tilingData->hiddenDim, ALIGN_512);
            // sharedExpertInputData：GMM1 输入数据 [bs × h]。
            sharedExpertInputDataPtr = base + workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(SIZE_INT_8 * tilingData->bs * tilingData->h, ALIGN_512);
            // sharedExpertInputScale：GMM1 输入 scale [bs × CeilDiv(h, 32) × 2]。
            sharedExpertInputScalePtr = base + workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(SIZE_INT_8 * tilingData->bs *
                                                      Ops::Base::CeilDiv(static_cast<uint32_t>(tilingData->h),
                                                                         static_cast<uint32_t>(MXFP_SCALE_GROUP_NUM)) *
                                                      MXFP_MULTI_BASE_SIZE,
                                                  ALIGN_512);
            // sharedExpertActivationData：SwiGLU 量化输出 [sharedExpertNum × bs × hiddenDim / 2] FP8。
            sharedExpertActivationDataPtr = base + workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(
                SIZE_INT_8 * tilingData->bs * tilingData->sharedExpertNum * tilingData->hiddenDim / ActivationFactor(tilingData->actMode),
                ALIGN_512);
            // sharedExpertActivationScale：SwiGLU scale [sharedExpertNum × bs × hiddenDim / 2 / 32]。
            sharedExpertActivationScalePtr = base + workspaceSize;
            workspaceSize += Ops::Base::CeilAlign(SIZE_INT_8 * tilingData->bs * tilingData->sharedExpertNum *
                                                      tilingData->hiddenDim / ActivationFactor(tilingData->actMode) / MXFP_SCALE_GROUP_NUM,
                                                  ALIGN_512);
        }
    }
};

}  // namespace DEEPEP_MEGAMOE_IMPL_NAMESPACE

#endif  // MEGA_MOE_WORKSPACE_H
