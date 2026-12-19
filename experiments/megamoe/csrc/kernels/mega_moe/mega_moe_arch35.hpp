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

/*!
 * \file mega_moe_arch35.h
 * \brief
 */

#ifndef MEGA_MOE_ARCH35_H
#define MEGA_MOE_ARCH35_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mc2_common/mc2_kernel_utils.hpp"
#include "kernel_operator_list_tensor_intf.h"
#include "kernels/mega_moe_common/common/mega_moe_types.hpp"
#include "kernels/mega_moe_common/common/mega_moe_workspace.hpp"
#include "kernels/mega_moe_common/common/mega_moe_utils.hpp"
#include "kernels/mega_moe_common/common/ascend_timer_v2_device.hpp"
#include "common/mega_moe_exception_dump_policy.hpp"
#include "epilogue/block_epilogue_activation_mx_quant.hpp"
#include "stage/mega_moe_token_quant.hpp"
#include "stage/mega_moe_send_mask.hpp"
#ifdef DEEPEP_MEGAMOE_ROCE
#include "kernels/mega_moe_ep32/stage/mega_moe_hierarchical_dispatch.hpp"
#endif
#include "stage/mega_moe_workspace_reset.hpp"
#include "stage/mega_moe_shared_expert_input.hpp"
#include "stage/mega_moe_token_dispatch.hpp"
#include "kernels/mega_moe_common/stage/mega_moe_gmm1_activation.hpp"
#include "stage/mega_moe_gmm2_combine.hpp"
#ifdef DEEPEP_MEGAMOE_ROCE
#include "kernels/mega_moe_ep32/stage/mega_moe_combine_pipeline.hpp"
#include "kernels/mega_moe_ep32/stage/mega_moe_hierarchical_combine.hpp"
#include "kernels/mega_moe_ep32/stage/mega_moe_hierarchical_reduce.hpp"
#endif
#include "stage/mega_moe_unpermute.hpp"
#include "mc2_common/quantize_functions.hpp"

namespace MegaMoeImpl {

using namespace AscendC;

// 预留：XType OutputType TopkWeightsType Weight1Type
#define TemplateMegaMoeTypeClass                                                                            \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode, \
        int32_t CombineQuantMode, bool TopkWeightsPrefetch
#define TemplateMegaMoeTypeFunc \
    XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode, TopkWeightsPrefetch

template <TemplateMegaMoeTypeClass>
class MegaMoe {
public:
    template <int32_t QM>
    struct QuantTraits {
        using OutType = fp8_e4m3fn_t;
    };
    template <>
    struct QuantTraits<E5M2_QUANT> {
        using OutType = fp8_e5m2_t;
    };
    template <>
    struct QuantTraits<E2M1_QUANT> {
        using OutType = fp4x2_e2m1_t;
    };
    using QuantOutType = typename QuantTraits<QuantMode>::OutType;
    using ActivationType =
        typename std::conditional<Std::IsSame<QuantOutType, fp4x2_e2m1_t>::value, uint8_t, QuantOutType>::type;
    using QuantScaleOutType = typename std::conditional<(QuantMode >= E5M2_QUANT), fp8_e8m0_t, float>::type;
    __aicore__ inline MegaMoe(){};
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1,
                                GM_ADDR weight2, GM_ADDR xActiveMask, GM_ADDR weightScales1, GM_ADDR weightScales2,
                                GM_ADDR scales, GM_ADDR sharedWeight1, GM_ADDR sharedWeight2,
                                GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
                                GM_ADDR expertTokenNumsOut, GM_ADDR workspaceGM, MegaMoeTilingData* tilingData,
                                GM_ADDR tilingGM, GM_ADDR timerGM = nullptr);

private:
    using SendMaskBufferConfig = MegaMoeSendMaskBufferConfig;
    using UnpermuteBufferConfig = MegaMoeUnpermuteBufferConfig;

    __aicore__ inline void InitRouted();
    __aicore__ inline void InitInputPrepareConfigs();
    __aicore__ inline void InitSyncWorkspaceConfigs(int32_t dispatchFlagSlotsPerExpert,
                                                    int32_t activationFlagSlotsPerExpert);
    __aicore__ inline void InitGmmConfigs();
    __aicore__ inline void InitTokenUnpermuteConfig();

#ifdef DEEPEP_MEGAMOE_ROCE
protected:
    __aicore__ inline uint32_t InitRailIdsScratch();
    __aicore__ inline void PackOrPostRailMetadata();
    __aicore__ inline void SendAndQuantBuffInit();
#else
protected:
    __aicore__ inline void SendAndQuantBuffInit();
#endif
    __aicore__ inline void DispatchBuffInit();
    __aicore__ inline void InitQuantTokenBufferConfig();
    __aicore__ inline UnpermuteBufferConfig InitTokenUnpermuteBuffers();
    __aicore__ inline void ProcessInputPreparationStage();
    template <bool SourceGmm1Fused, class RoutedKernel = decltype(nullptr)>
    __aicore__ inline void RunGmm2CombineForExpert(ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo,
                                                   uint32_t& startBlockIdx, uint32_t tokenStartIndexInExpert,
                                                   uint32_t sliceTokenCount,
                                                   WaveCombineBufferConfig& combineBufferConfig,
                                                   uint32_t& combineRowSequence, int32_t& pairwiseTileSequence,
                                                   bool isFinalCombine, bool reverseBlocks = false, RoutedKernel routed = nullptr);
    template <bool WaitForTokenCountReady>
    __aicore__ inline void PrepareGmmExpertState(ExpertLoopState& state, uint32_t expertIdx);
    __aicore__ inline void ProcessSharedExpertGmm1(int32_t& gmm1TileReadySequence);
    __aicore__ inline void ProcessSharedExpertGmm2();
#ifdef DEEPEP_MEGAMOE_ROCE
    __aicore__ inline void SharedFp8Projection(bool first, bool directInput);
    __aicore__ inline void SharedActivationTile(const ProblemShape& shape, GMMAddrInfo& addr, uint32_t tile);
#endif
    __aicore__ inline void ProcessSharedExpertActivation();
    __aicore__ inline void ProcessSharedExpertTail();
    struct SharedActivationCursor {
        uint32_t expert = 0U;
        uint32_t nextTile = 0U;
        uint32_t tileCount = 0U;
        bool gmm1Ready = false;
        bool done = false;
    };
#ifdef DEEPEP_MEGAMOE_ROCE
    __aicore__ inline bool TryRunSharedExpertActivation(SharedActivationCursor& cursor,
                                                        CrossExpertCombinePipeline* combinePipeline = nullptr);
#else
    __aicore__ inline bool TryRunSharedExpertActivation(SharedActivationCursor& cursor);
#endif
    template <typename Derived>
    __aicore__ inline void ProcessWave(Derived& derived);

    __gm__ Mc2MoeContext* mc2Context_{nullptr};
    Params params_{};
    ExpertWeightTensorListAddrs moeWeightTensorListAddrs_{};
    ExpertWeightTensorListAddrs sharedWeightTensorListAddrs_{};
    MoeStageCommonConfig commonConfig_{};
    GmmExecutionConfig gmmExecutionConfig_{};
    BlockWorkspaceContext countWorkspace_{};
#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
    static constexpr uint32_t COUNT_JOB = 2U * 20U + 1U;
#else
    static constexpr uint32_t COUNT_JOB = 0U;
#endif
    HostClosureCursor hostClosure_{};
    uint32_t confirmedPayloadLanes_ = 0U;
#if defined(DEEPEP_EP32_NATIVE) && defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    bool ackPosted_ = false;
#ifdef DEEPEP_EP32_DIRECT96
    bool readerSent_ = false;
    bool partialSent_ = false;
    __aicore__ inline bool ReleaseReaderPeer(bool finish = false)
    {
        if (readerSent_ || blockIdx_ >= Direct96::lanes || GetSubBlockIdx() != 1U) return true;
        RoceWaitState wait{};
        while (true) {
            const uint32_t observed = ReadGmByPassDCache(ReaderCounter(params_));
            if (observed == Direct96::queues) break;
            if (!finish) return false;
            RoceCheckWait(wait, rankId_, nullptr, RoceWaitKind::LocalReaders, Direct96::queues, observed,
                          nullptr, 0U, params_.tilingData->hierarchicalSequence);
        }
        const auto& mem = params_.peermemInfo;
        const uint64_t offset = mem.closurePtr - mem.rankSyncInWorldPtr +
                                (64U + rankId_ % 16U) * HIERARCHICAL_FLAG_BYTES;
        DataSyncBarrier<MemDsbT::DDR>();
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(g_winRankAddr_[rankId_ / 16U * 16U + blockIdx_] + offset),
                            static_cast<int32_t>(params_.tilingData->hierarchicalSequence));
        readerSent_ = true;
        return true;
    }

    // Called only by AIV1. Each owner releases one local peer, only QP1 can post the ACK.
    __aicore__ inline void ProgressReaderRelease()
    {
        if (ReleaseReaderPeer() && blockIdx_ == 0U && !ackPosted_) TryPostReaderAck();
    }

    __aicore__ inline void FinishReaderRelease()
    {
        ReleaseReaderPeer(true);
        if (blockIdx_ == 0U) FinishReaderAck();
    }
#endif
    __aicore__ inline void FinishReaderAck()
    {
        if (ackPosted_) return;
        RoceWaitState wait{};
        while (!TryPostReaderAck())
            RoceCheckWait(wait, HierarchicalGateway(rankId_), HierarchicalRoceScratch(params_),
                          RoceWaitKind::Commit, 0xffffU, confirmedPayloadLanes_, nullptr, 1U);
    }

    // QP1 owner only. Acquire even the empty-lane fences before releasing the peer's
    // input rows. This gives each 4 B fence a reader, including lanes with no routes.
    __aicore__ inline bool TryPostReaderAck()
    {
        if (ackPosted_) return true;
        if (confirmedPayloadLanes_ != 0xffffU) {
            // Either G26/G27 helper checks ALL lane tails before broadcasting to its eight
            // ranks. Our own gateway slot proves destination arrival, never SQ source reuse.
            auto* ready = reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.gatewayPayloadReadyPtr +
                                                          (rankId_ % 16U) * HIERARCHICAL_FLAG_BYTES);
            confirmedPayloadLanes_ = static_cast<uint32_t>(ReadGmByPassDCache(ready)) == params_.tilingData->hierarchicalSequence ?
                0xffffU : ProbePayloadLanes(commonConfig_, params_, confirmedPayloadLanes_);
        }
        if (!ProgressHostClosure(params_, rankId_, false, hostClosure_)) return false;
        if (confirmedPayloadLanes_ != 0xffffU) return false;
#if defined(DEEPEP_EP32_DIRECT96)
        // Reader closure includes the paired count prefix, hence the peer's next invocation.
        // It could only have started after consuming our previous ACK. QP1 alone posts it.
        auto* source = reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.combinePartialSendPtr -
                                                        HIERARCHICAL_FLAG_BYTES);
        // The independent ACK does not restart this invocation's idle CQ polling.
#else
        // HNS does not use NetPayloadCommit. The next write to this word (or any
        // partial source) follows paired metadata proving consumption of the old ACK and outputs.
        auto* source = HierarchicalPayloadCommit(params_, 0U);
#endif
        WriteGmByPassDCache(source, static_cast<int32_t>(params_.tilingData->hierarchicalSequence));
        DataSyncBarrier<MemDsbT::DDR>();
        RocePublishCommit(params_.peermemInfo.combineReduceCommitPtr, reinterpret_cast<GM_ADDR>(source),
                          HierarchicalGateway(rankId_), HierarchicalRoceScratch(params_), 1U);
        ackPosted_ = true;
        return true;
    }
#endif
    __aicore__ inline void ProgressGatewayHint(bool readersDone = false)
    {
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
        if constexpr (g_coreType == AIC) return;
#ifndef DEEPEP_EP32_DIRECT96
        if (readersDone && aivJob_.jobIndex == 1U &&
            UseInputEarlyClosure(params_.tilingData, params_.inputScaleGmAddr != nullptr))
#ifdef DEEPEP_EP32_NATIVE
            TryPostReaderAck();
#else
            ProgressHostClosure(params_, rankId_, false, hostClosure_);
#endif
#endif
        bool* partial = nullptr;
#ifdef DEEPEP_EP32_DIRECT96
        if (tokenDispatchScratch_.laneHints) partial = &partialSent_;
#endif
        if (UseHierarchicalRoce(params_.tilingData))
            FinishHierarchicalDispatch(aivJob_, commonConfig_, params_, &confirmedPayloadLanes_, partial);
#endif
    }
#endif
    MoeSyncWorkspaceLayout syncWorkspaceLayout_{};
    // 单次 reset 批量元素数（与 syncWorkspaceLayout_ 描述的清零区域配套）。
    int32_t resetBatchElementCount_ = 0;
    // 输入准备各 stage（quant/mask/reset/shared-prepare/unpermute）共用的逐 AIV 任务分工。
    AivJobContext aivJob_{};
    TokenDispatchConfig tokenDispatchConfig_;
#ifdef DEEPEP_EP32_NATIVE
    uint32_t forwardBase_ = 0;
#endif
    SendMaskConfig sendMaskConfig_;
    QuantProcessConfig quantProcessConfig_;
    QuantTokenBufferConfig quantTokenBufferConfig_;
    AivJobContext waveCombineJob_{};
    TokenUnpermuteConfig tokenUnpermuteConfig_;

    uint32_t k_ = 0;
    uint32_t rankId_ = 0;
    uint32_t worldSize_ = 0;
    uint32_t blockNum_ = GetBlockNum();
    uint32_t blockAivNum_ = GetBlockNum() * 2;
    uint32_t blockIdx_ = GetBlockIdx() / GetTaskRation();
    uint32_t aivCoreIdx_ = GetBlockIdx();
    uint16_t gmm2PingPongIdx_ = 0;
    // 主线 shared-expert 特性成员
    uint32_t sharedExpertNum_ = 0;
    SharedExpertPolicy sharedPolicy_{};
    bool decodeInputReady_ = false;
    uint32_t moeExpertPerRank_ = 0;
    uint32_t mGroupsPerWave_ = 1U;

    static constexpr uint32_t A_ELEMS_PER_BYTE = PackedElementTraits<QuantOutType>::ELEMENTS_PER_BYTE;
    static constexpr uint32_t B_ELEMS_PER_BYTE = PackedElementTraits<Weight1Type>::ELEMENTS_PER_BYTE;
    // ENABLE_A8W4: A8W8 路径（fp8 act + fp4 w1），GMM1 使用 A8W4 prologue（W4→W8 + MMAD）。
    static constexpr bool ENABLE_A8W4 =
        Std::IsSame<Weight1Type, fp4x2_e2m1_t>::value && Std::IsSame<QuantOutType, fp8_e4m3fn_t>::value;
    // ENABLE_A4W4: A4W4 路径（fp4 act + fp4 weight），GMM2 复用 A8W4 prologue。
    //             a4w4 场景下 GMM1 走 generic a4w4、GMM2 走 a8w4，避免两段都用 a4w4 导致精度损失过大。
    static constexpr bool ENABLE_A4W4 =
        Std::IsSame<Weight1Type, fp4x2_e2m1_t>::value && Std::IsSame<QuantOutType, fp4x2_e2m1_t>::value;
    static constexpr uint32_t GMM1_TILE_M = L1_TILE_M_256;
    static constexpr uint32_t EPILOGUE_TILE_M = TopkWeightsPrefetch ? L1_TILE_M_128 : L1_TILE_M_256;
    QuantProcessScratch<ActivationType> quantScratch_;
    SharedExpertPrepareScratch<ActivationType> sharedExpertPrepareScratch_;
    SendMaskScratch sendMaskScratch_;
    LocalTensor<int32_t> resetTensor_;

    // GMM2 走 A8W4 且 QuantMode 为 a4w4（E2M1）时，ActivationQuant 输出需提升为 fp8_e4m3fn_t。
    // 同时当 Weight2 非 fp4 但 QuantMode==E2M1 时（generic GMM2 路径），也需 promotion，
    // 否则会出现 A=QuantOutType(fp4) vs B=Weight1Type(fp8) 的类型不匹配。
    using ActivationQuantOutType =
        typename std::conditional<(QuantMode == E2M1_QUANT), fp8_e4m3fn_t, QuantOutType>::type;

    // ActivationQuant 输出的元素字节密度：fp4 时为 2elem/B，fp8 时为 1elem/B。
    static constexpr uint32_t C_ELEMS_PER_BYTE = PackedElementTraits<ActivationQuantOutType>::ELEMENTS_PER_BYTE;

    using BlockEpilogue = BlockEpilogueActivationMxQuant<ActivationQuantOutType, bfloat16_t, EPILOGUE_TILE_M, L1_TILE_N,
                                                         TopkWeightsPrefetch>;
    using SharedBlockEpilogue =
        BlockEpilogueActivationMxQuant<ActivationQuantOutType, bfloat16_t, L1_TILE_M_256, L1_TILE_N, false>;
    BlockEpilogue epilogueOp_;
    SharedBlockEpilogue sharedEpilogueOp_;
    TokenDispatchScratch<ActivationType> tokenDispatchScratch_;
    WaveCombineScratch waveCombineScratch_;
#ifdef DEEPEP_MEGAMOE_ROCE
    HierarchicalCombineProgress hierarchicalCombine_{};
#endif
    TokenUnpermuteScratch tokenUnpermuteScratch_;
    MegaMoeImpl::ExceptionDumpEngine exceptionDump_;
    AscendTimerDevice timer_;
    __gm__ MegaMoeImpl::GmmLoopCount* gmmLoopCount_{nullptr};
};

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitInputPrepareConfigs()
{
    aivJob_ = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_};
    quantProcessConfig_ =
        CreateQuantProcessConfig<ActivationType, QuantScaleOutType, TopkWeightsPrefetch, A_ELEMS_PER_BYTE>(k_, params_);
    sendMaskConfig_ = CreateSendMaskConfig(params_, sharedPolicy_.routeAiv1Only ? blockIdx_ : aivCoreIdx_);
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitSyncWorkspaceConfigs(int32_t dispatchFlagSlotsPerExpert,
                                                                                  int32_t activationFlagSlotsPerExpert)
{
#ifdef DEEPEP_MEGAMOE_ROCE
    countWorkspace_ = {.blockIdx = blockIdx_,
                       .blockNum = params_.tilingData->aicNum,
                       .shared = UseSharedRouteTable(params_.tilingData)};
#else
    countWorkspace_ = {.blockIdx = blockIdx_, .blockNum = params_.tilingData->aicNum};
#endif
    syncWorkspaceLayout_ = {.dispatchFlagSlotCountPerExpert = dispatchFlagSlotsPerExpert,
                            .activationFlagSlotCountPerExpert = activationFlagSlotsPerExpert,
                            .gmm1TileStatusCountPerExpert = params_.tilingData->maxTilesPerExpert};
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitGmmConfigs()
{
#ifdef DEEPEP_MEGAMOE_ROCE
    gmmExecutionConfig_ = {.blockJob = {.jobIndex = blockIdx_, .totalJobs = blockNum_},
                           .groupedMatmulMode = params_.tilingData->groupedMatmulMode,
                           .isPerExpertWeightTensor = params_.tilingData->isPerExpertWeightTensor,
                           .sharedWeightList = params_.tilingData->sharedWeightList};
#else
    gmmExecutionConfig_ = {.blockJob = {.jobIndex = blockIdx_, .totalJobs = blockNum_},
                           .groupedMatmulMode = params_.tilingData->groupedMatmulMode,
                           .isPerExpertWeightTensor = params_.tilingData->isPerExpertWeightTensor};
#endif
    waveCombineJob_ = {.jobIndex = blockIdx_, .totalJobs = blockNum_};
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitTokenUnpermuteConfig()
{
#ifdef DEEPEP_MEGAMOE_ROCE
    tokenUnpermuteConfig_ = {.job = {.jobIndex = UnpermuteJobIndex(params_.tilingData, aivCoreIdx_),
                                     .totalJobs = UnpermuteJobCount(params_.tilingData)},
                             .quantTokenSizeBytes = quantTokenBufferConfig_.quantTokenSizeBytes,
                             .fullTokenChunkJobCount = params_.tilingData->unpermuteFullTokenChunkCoreCount,
                             .fullTokenChunkConfig = params_.tilingData->unpermuteConfigForFullTokenChunk,
                             .tailTokenChunkConfig = params_.tilingData->unpermuteConfigForTailTokenChunk};
#else
    tokenUnpermuteConfig_ = {.job = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_},
                             .quantTokenSizeBytes = quantTokenBufferConfig_.quantTokenSizeBytes,
                             .fullTokenChunkJobCount = params_.tilingData->unpermuteFullTokenChunkCoreCount,
                             .fullTokenChunkConfig = params_.tilingData->unpermuteConfigForFullTokenChunk,
                             .tailTokenChunkConfig = params_.tilingData->unpermuteConfigForTailTokenChunk};
#endif
}

// ========================
// Init：初始化 & 偏移计算
// ========================
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::Init(
    GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2,
    GM_ADDR xActiveMask, GM_ADDR weightScales1, GM_ADDR weightScales2, GM_ADDR scales, GM_ADDR sharedWeight1,
    GM_ADDR sharedWeight2, GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
    GM_ADDR expertTokenNumsOut, GM_ADDR workspaceGM, MegaMoeTilingData* tilingData, GM_ADDR tilingGM, GM_ADDR timerGM)
{
    timer_.Init(timerGM);
    k_ = tilingData->h;
    worldSize_ = tilingData->epWorldSize;
    moeExpertPerRank_ = tilingData->moeExpertPerRank;
    sharedExpertNum_ = tilingData->sharedExpertNum;
#ifdef DEEPEP_MEGAMOE_ROCE
    sharedPolicy_ = SelectSharedExpertPolicy(ENABLE_A8W4, sharedExpertNum_, tilingData->bs, tilingData->sharedFp8);
#else
    sharedPolicy_ = SelectSharedExpertPolicy(ENABLE_A8W4, sharedExpertNum_, tilingData->bs);
#endif
    decodeInputReady_ = UseDecodeInputReady(ENABLE_A8W4, tilingData->bs);
    mGroupsPerWave_ = tilingData->mGroupsPerWave;
    gmm2PingPongIdx_ = 0;
    mc2Context_ = reinterpret_cast<__gm__ Mc2MoeContext*>(context);
    rankId_ = mc2Context_->epRankId;
    GM_ADDR dumpBase = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[rankId_]);
    GM_ADDR localBase = dumpBase + EXCEPTION_DUMP_REGION_SIZE;
    params_.aGmAddr = x;
    params_.inputScaleGmAddr = scales;
    params_.expertIdxGmAddr = topkIds;
    moeWeightTensorListAddrs_ = {
        .weight1 = weight1, .weightScales1 = weightScales1, .weight2 = weight2, .weightScales2 = weightScales2};

    if (sharedExpertNum_ > 0U) {
        sharedWeightTensorListAddrs_ = {.weight1 = sharedWeight1,
                                        .weightScales1 = sharedWeightScales1,
                                        .weight2 = sharedWeight2,
                                        .weightScales2 = sharedWeightScales2};
    }
    params_.y2GmAddr = yOut;
    params_.expertTokenNumsOutGmAddr = expertTokenNumsOut;
    params_.probsGmAddr = topkWeights;
    params_.workspaceInfo = WorkspaceInfo(workspaceGM, tilingData);
    params_.peermemInfo = PeermemInfo(localBase, tilingData, A_ELEMS_PER_BYTE);
    params_.tilingData = tilingData;
#ifdef DEEPEP_MEGAMOE_ROCE
    if constexpr (g_coreType == AIV) {
        if (UseHierarchicalRoce(tilingData)) {
            auto* count = reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.rankSyncInWorldPtr +
                                                            RANK_SYNC_COUNTER_OFFSET_BYTES +
                                                            aivCoreIdx_ * RANK_SYNC_COUNTER_SLOT_BYTES);
            const uint32_t previous = static_cast<uint32_t>(ReadGmByPassDCache(count));
            tilingData->hierarchicalSequence =
                NextDomainSequence(previous, tilingData->arena.domain, tilingData->arena.domainBits);
            if (tilingData->hierarchicalSequence == 0U) trap();
        }
    }
#endif

    commonConfig_ = {.rankId = rankId_,
                     .worldSize = worldSize_,
                     .moeExpertPerRank = moeExpertPerRank_,
                     .sharedExpertNum = sharedExpertNum_,
                     .tokenNum = tilingData->bs,
                     .topK = tilingData->topK,
                     .tokenHiddenDim = k_,
                     .gmm1OutputDim = tilingData->hiddenDim};
    InitInputPrepareConfigs();
#ifndef DEEPEP_EP32_NATIVE
    InitRouted();
#endif
#ifndef DEEPEP_EP32_DIRECT96
    InitTokenUnpermuteConfig();
#endif

#if !defined(ASCEND_DEEPEP_DISABLE_MEGA_MOE_EXCEPTION_DUMP)
    gmmLoopCount_ =
        MegaMoeImpl::RegisterMegaMoeExceptionDump(exceptionDump_, dumpBase, tilingGM, tilingData, params_.peermemInfo,
                                                  reinterpret_cast<GM_ADDR>(&mc2Context_->epRankId));
#else
    (void)dumpBase;
    (void)tilingGM;
    gmmLoopCount_ = nullptr;
#endif
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitRouted()
{
    auto* tilingData = params_.tilingData;
#ifdef DEEPEP_EP32_NATIVE
    if constexpr (g_coreType == AIV)
#endif
    {
        for (int i = 0; i < worldSize_; i++) {
#ifdef DEEPEP_MEGAMOE_ROCE
            GM_ADDR peerBase = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[i]);
            g_winRankAddr_[i] = peerBase == nullptr ? nullptr : peerBase + EXCEPTION_DUMP_REGION_SIZE;
#else
            g_winRankAddr_[i] = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[i]) + EXCEPTION_DUMP_REGION_SIZE;
#endif
        }
    }
#ifdef DEEPEP_EP32_N256
    constexpr uint32_t scaleTag = 2U;  // N256 weights start at row 4, the layout tag is row 6.
    moeWeightTensorListAddrs_.inlineScales = tilingData->weightLayout == 2U &&
        reinterpret_cast<__gm__ uint64_t*>(moeWeightTensorListAddrs_.weight1)[scaleTag * tilingData->moeExpertPerRank] == 1U;
#endif
    epilogueOp_.Init({.yGmAddr = params_.workspaceInfo.activationQuantDataPtr,
                      .yScaleGmAddr = params_.workspaceInfo.activationQuantScalePtr,
                      .clampLimit = tilingData->clampLimit,
                      .actMode = tilingData->actMode,
                      .actSubMode = tilingData->actSubMode,
                      .activationAlpha = tilingData->activationAlpha,
                      .activationBeta = tilingData->activationBeta});
    const int64_t maxOutput = static_cast<int64_t>(tilingData->maxOutputSize);
    const int64_t tileM = static_cast<int64_t>(GMM1_TILE_M);
    int32_t dispatchFlagSlotsPerExpert = static_cast<int32_t>(Ops::Base::CeilDiv(maxOutput, tileM)) * INT_CACHELINE;
    int32_t activationFlagSlotsPerExpert =
        static_cast<int32_t>(Ops::Base::CeilDiv(maxOutput, static_cast<int64_t>(L1_TILE_M_256))) * INT_CACHELINE;
    tokenDispatchConfig_ = CreateTokenDispatchConfig(params_, quantProcessConfig_);
    InitSyncWorkspaceConfigs(dispatchFlagSlotsPerExpert, activationFlagSlotsPerExpert);
    InitGmmConfigs();
    InitQuantTokenBufferConfig();
}

// 普通模板 Token Dispatch 使用的 UB/GM 视图。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::DispatchBuffInit()
{
    const TokenDispatchConfig& context = tokenDispatchConfig_;
    TokenDispatchScratch<ActivationType>& scratch = tokenDispatchScratch_;
#ifdef DEEPEP_EP32_DIRECT96
    scratch.laneHints = params_.tilingData->hierarchicalSequence && NativeSplitFirstWave(params_.tilingData);
#endif
    scratch.expertRevNumsGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.expertRevTokenNumsPtr));
    if constexpr (g_coreType == AIC) {
        return;
    }
#ifdef DEEPEP_MEGAMOE_ROCE
    if (GetSubBlockIdx() != 1U && !(countWorkspace_.shared && blockIdx_ == 0U)) {
#else
    if (GetSubBlockIdx() != 1U) {
#endif
        return;
    }

    const MegaMoeDispatchBufferConfig& bufferConfig = context.bufferConfig;
    scratch.revTokenElemCnt = commonConfig_.tokenHiddenDim / A_ELEMS_PER_BYTE;
    scratch.revScaleElemCnt = Ops::Base::CeilDiv(static_cast<int64_t>(commonConfig_.tokenHiddenDim),
                                                 static_cast<int64_t>(MXFP_DIVISOR_SIZE)) *
                              MXFP_MULTI_BASE_SIZE;
    uint32_t cumsumInfoTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(commonConfig_.worldSize * commonConfig_.moeExpertPerRank * sizeof(int32_t)),
        static_cast<int64_t>(ALIGN_32));
    if constexpr (ENABLE_A8W4 || ENABLE_A4W4) {
#ifdef DEEPEP_MEGAMOE_ROCE
        scratch.cumsumInfoGlobalTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
            params_.workspaceInfo.cumsumInfoPtr +
            static_cast<uint64_t>(cumsumInfoTensorSize) *
                (UseSharedRouteTable(params_.tilingData) ? 0U : countWorkspace_.blockIdx)));
#else
        scratch.cumsumInfoGlobalTensor.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.cumsumInfoPtr +
                                              static_cast<uint64_t>(cumsumInfoTensorSize) * countWorkspace_.blockIdx));
#endif
    }

    uint32_t cumsumInfoTensorAddr = 0U;
    scratch.cumsumInfoTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, cumsumInfoTensorAddr, cumsumInfoTensorSize / sizeof(int32_t));
    // compact route 已消除 mask 扫描，只保留一份接收 index batch。
    uint32_t validTopkIndexTensorAddr = cumsumInfoTensorAddr + cumsumInfoTensorSize;
    uint32_t validTopkIndexTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(bufferConfig.routeItemsPerBatch * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));
    scratch.validTopkIndexTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, validTopkIndexTensorAddr, validTopkIndexTensorSize / sizeof(int32_t));
    scratch.copyTmpBaseAddr = validTopkIndexTensorAddr + validTopkIndexTensorSize;
#ifdef DEEPEP_MEGAMOE_ROCE
    uint32_t copyTmpTotalSize = static_cast<uint32_t>(bufferConfig.bufferCount) * bufferConfig.copyBufferBytes;
#else
    uint32_t copyTmpTotalSize = static_cast<uint32_t>(bufferConfig.bufferCount) * context.quantTokenScaleAlignBytes;
#endif
    uint32_t expertTokenNumsOutTensorAddr = scratch.copyTmpBaseAddr + copyTmpTotalSize;
    uint32_t expertTokenNumsOutTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(commonConfig_.moeExpertPerRank * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));
    uint32_t countWords = expertTokenNumsOutTensorSize / sizeof(int32_t);
#ifdef DEEPEP_EP32_DIRECT96
    // The first metadata word is the summary until G20's single totals DMA retires.
    countWords = Direct96::summaryWord + 1U;
#endif
    scratch.expertTokenNumsOutTensor = LocalTensor<int32_t>(TPosition::VECCALC, expertTokenNumsOutTensorAddr, countWords);
    uint32_t metaInfoTensorAddr = expertTokenNumsOutTensorAddr + expertTokenNumsOutTensorSize;
    uint32_t metaInfoTensorSize = static_cast<uint32_t>(bufferConfig.bufferCount) * INT32_PER_256B * sizeof(int32_t);
    scratch.metaInfoTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, metaInfoTensorAddr, metaInfoTensorSize / sizeof(int32_t));
#ifdef DEEPEP_EP32_NATIVE
    // No retained MTE3 source may alias the reload, either receive slot or routed FIX.
    const uint32_t base = (metaInfoTensorAddr + metaInfoTensorSize + 511U) & ~511U;
    const uint32_t end = base + 512U + FORWARD_SLOTS * NATIVE_ROW;
    if (end <= ROUTED_UB_BASE && end <= params_.tilingData->roceScratchUbOffset) forwardBase_ = base;
#endif
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitQuantTokenBufferConfig()
{
    quantTokenBufferConfig_ = {.quantTokenSizeBytes = 0U};
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT && g_coreType == AIV) {
        quantTokenBufferConfig_ = CreateQuantTokenBufferConfig(k_);
    }
#ifdef DEEPEP_MEGAMOE_ROCE
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline uint32_t MegaMoe<TemplateMegaMoeTypeFunc>::InitRailIdsScratch()
{
    const uint32_t items = static_cast<uint32_t>(sendMaskConfig_.bufferConfig.routeItemsPerBatch);
    sendMaskScratch_.topkIdsTensor = LocalTensor<int32_t>(TPosition::VECCALC, 0, items);
    sendMaskScratch_.topkIndexTensor = LocalTensor<int32_t>(TPosition::VECCALC, items * sizeof(int32_t), items);
    return items * sizeof(int32_t);
}
#else
}
#endif

// ======================================================================================
// SendAndQuantBuffInit：单核 mask/reset/quant/shared-prepare 模块使用的 buffer 申请。
//   shared prepare 复用 quant 输出双 buffer；reset 封顶 DISPATCH_RESET_BATCH。
// ======================================================================================
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::SendAndQuantBuffInit()
{
    if constexpr (g_coreType == AIC) {
        return;
    }

    // 与 route batch 无关的固定占用
    uint64_t totalFlagInt32 = static_cast<uint64_t>(params_.workspaceInfo.flagResetElementCount);
    if constexpr (TopkWeightsPrefetch) {
        uint64_t statusElementCount = static_cast<uint64_t>(params_.workspaceInfo.gmm1TileStatusElementCount);
        totalFlagInt32 = totalFlagInt32 > statusElementCount ? totalFlagInt32 : statusElementCount;
    }
    uint32_t resetElementCountPerCore = Ops::Base::CeilDiv(totalFlagInt32, static_cast<uint64_t>(blockAivNum_));
    int32_t resetBatchElementCount = resetElementCountPerCore < static_cast<uint32_t>(DISPATCH_RESET_BATCH)
                                         ? static_cast<int32_t>(resetElementCountPerCore)
                                         : DISPATCH_RESET_BATCH;
    uint32_t resetTensorSize =
        Ops::Base::CeilAlign(static_cast<uint64_t>(resetBatchElementCount), static_cast<uint64_t>(INT32_PER_256B)) *
        sizeof(int32_t);

    uint32_t mxTempTensorSize = 2 * 1024;
    uint32_t xOutTensorSize = quantProcessConfig_.quantTokenScaleAlignBytes;
    uint32_t xInAlignSize = Ops::Base::CeilAlign(k_, static_cast<uint32_t>(ALIGN_128)) * sizeof(bfloat16_t);
    uint32_t routeCoreCount = sharedPolicy_.routeAiv1Only ? blockNum_ : blockAivNum_;
    uint32_t expertPerCoreMax = CalcSendMaskExpertCapacity(params_.tilingData, routeCoreCount);
    uint32_t sendCntAccSize =
        Ops::Base::CeilAlign(static_cast<int64_t>(expertPerCoreMax * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));

#ifdef DEEPEP_MEGAMOE_ROCE
    uint32_t resetAddrActual = 2U * InitRailIdsScratch();
#else
    // Prefill retains quotient/remainder assignment; decode reserves the maximum
    // relay expert range. Host SetSendMaskConfigs uses the same capacity helper.
    const SendMaskBufferConfig& bufferConfig = sendMaskConfig_.bufferConfig;
    int32_t routeItemsPerBatch = bufferConfig.routeItemsPerBatch;

    // 按既定顺序落地址。routeItemsPerBatch 按 256 个 item 对齐，因此两个 int32 tensor 均天然满足 256B 对齐。
    uint32_t topkIdsTensorAddr = 0;
    uint32_t topkIdsTensorSize = static_cast<uint32_t>(routeItemsPerBatch) * static_cast<uint32_t>(sizeof(int32_t));
    sendMaskScratch_.topkIdsTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, topkIdsTensorAddr, topkIdsTensorSize / sizeof(int32_t));

    uint32_t topkIndexTensorAddr = topkIdsTensorAddr + topkIdsTensorSize;
    sendMaskScratch_.topkIndexTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, topkIndexTensorAddr, topkIdsTensorSize / sizeof(int32_t));
    uint32_t resetAddrActual = topkIndexTensorAddr + topkIdsTensorSize;
#endif
    resetTensor_ = LocalTensor<int32_t>(TPosition::VECCALC, resetAddrActual, resetTensorSize / sizeof(int32_t));
#ifdef DEEPEP_EP32_DIRECT96
    if (DirectRouteSource(aivJob_.jobIndex) < 32U)
#endif
        Duplicate<int32_t>(resetTensor_, 0, (resetTensorSize / sizeof(int32_t)));
    resetBatchElementCount_ = resetBatchElementCount;

    uint32_t mxTempTensorAddr = resetAddrActual + resetTensorSize;
    quantScratch_.mxTempTensor =
        LocalTensor<uint16_t>(TPosition::VECCALC, mxTempTensorAddr, mxTempTensorSize / sizeof(uint16_t));

    uint32_t xOutTensorAddr1 = mxTempTensorAddr + mxTempTensorSize;
    quantScratch_.xOutTensor0 =
        LocalTensor<ActivationType>(TPosition::VECCALC, xOutTensorAddr1, xOutTensorSize / sizeof(ActivationType));
    uint32_t xOutTensorAddr2 = xOutTensorAddr1 + xOutTensorSize;
    quantScratch_.xOutTensor1 =
        LocalTensor<ActivationType>(TPosition::VECCALC, xOutTensorAddr2, xOutTensorSize / sizeof(ActivationType));
    if (sharedExpertNum_ > 0U) {
        sharedExpertPrepareScratch_.copyBuffer0 = quantScratch_.xOutTensor0;
        sharedExpertPrepareScratch_.copyBuffer1 = quantScratch_.xOutTensor1;
    }

    uint32_t xInAlignAddr1 = xOutTensorAddr2 + xOutTensorSize;
    quantScratch_.xInTensor0 =
        LocalTensor<bfloat16_t>(TPosition::VECCALC, xInAlignAddr1, xInAlignSize / sizeof(bfloat16_t));
    uint32_t xInAlignAddr2 = xInAlignAddr1 + xInAlignSize;
    quantScratch_.xInTensor1 =
        LocalTensor<bfloat16_t>(TPosition::VECCALC, xInAlignAddr2, xInAlignSize / sizeof(bfloat16_t));

    uint32_t routeRingAddr = xInAlignAddr2 + xInAlignSize;
#ifdef DEEPEP_EP32_DIRECT_INPUT
    quantScratch_.laneBuffer = mxTempTensorAddr;
#else
    const uint32_t clearBytes = routeRingAddr - mxTempTensorAddr;
    /*
     * h%64==32（scale 组数为奇数）时，量化链路存在三处"计算不覆盖、却进入定长通信记录或参与
     * 计算"的跨 launch UB 残留：xIn 尾部（进 ComputeMaxExp 尾块 mask 内 lane）、xOut 记录的
     * scale 偶数补齐槽（ComputeScale 掩码写不到）、mxTemp 的 halfScale 补偶槽（被
     * ComputeFp8Data 尾块 E2B 广播进乘法，0×NaN 仍为 NaN）。残留呈 NaN/大指数位型时整行
     * GMM 输出被污染为 NaN，最终 combine 输出成块清零（首轮 UB 干净故仅多轮调用时显形）。
     * 此处对 [mxTempTensorAddr, routeRingAddr) 连续 span（mxTemp/xOut0/xOut1/xIn0/xIn1 五段
     * 量化 scratch）一次性清零：span 边界取 routeRingAddr、与本函数的地址推进公式同源，
     * 中间插入新 buffer 时范围自动跟随；有效区随后每 token 均被完整覆写，残留位恒为良性 0。
     * h%64==0 时不存在上述缝隙，本清零不改变任何可观测行为。
     */
    LocalTensor<int16_t> quantScratchSpan(TPosition::VECCALC, mxTempTensorAddr, clearBytes / sizeof(int16_t));
    Duplicate<int16_t>(quantScratchSpan, 0, static_cast<int32_t>(clearBytes / sizeof(int16_t)));
#endif
    SyncFuncStatic<AscendC::HardEvent::V_MTE2, SYNC_EVENT_ID2>();
#ifdef DEEPEP_MEGAMOE_ROCE
    const auto& bufferConfig = sendMaskConfig_.bufferConfig;
#endif
    uint32_t routeRingBytes = static_cast<uint32_t>(bufferConfig.bufferCount) * bufferConfig.bufferBytes;
    sendMaskScratch_.routeRingTensor = LocalTensor<uint8_t>(TPosition::VECCALC, routeRingAddr, routeRingBytes);
    uint32_t sendCntAccAddr = routeRingAddr + routeRingBytes;
    sendMaskScratch_.sendCntAccTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, sendCntAccAddr, sendCntAccSize / sizeof(int32_t));
}

// 在普通模板内构造 Unpermute 使用的 UB 视图，并返回当前 AIV 对应的 buffer 配置。
template <TemplateMegaMoeTypeClass>
__aicore__ inline typename MegaMoe<TemplateMegaMoeTypeFunc>::UnpermuteBufferConfig
MegaMoe<TemplateMegaMoeTypeFunc>::InitTokenUnpermuteBuffers()
{
    return CreateTokenUnpermuteBuffers<TopkWeightsType, CombineQuantMode>(
        tokenUnpermuteConfig_, commonConfig_.tokenHiddenDim, tokenUnpermuteScratch_);
#ifdef DEEPEP_MEGAMOE_ROCE
}

// A shared FP8 GMM1 tile produces exactly one adjacent gate/up pair.
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::SharedFp8Projection(bool first, bool directInput)
{
    if constexpr (g_coreType == AIC) {
        using F = fp8_e4m3fn_t;
        using S = QuantScaleOutType;
        using Kernel = GmmKernel::Config<false, COMBINE_NO_QUANT, F, F, bfloat16_t, S, S>;
        const uint32_t m = commonConfig_.tokenNum;
        const uint32_t h = commonConfig_.tokenHiddenDim, n1 = commonConfig_.gmm1OutputDim;
        const uint32_t n = first ? n1 : h, k = first ? h : n1 / 2;
        const uint32_t scaleK = Ops::Base::CeilDiv(k, 64U) * 2U;
#ifdef DEEPEP_EP32_NATIVE
        const uint32_t tileN = first ? 192U : sharedPolicy_.gmm2TileN;
#else
        const uint32_t tileN = first ? 256U : sharedPolicy_.gmm2TileN;
#endif
        const uint32_t columns = Ops::Base::CeilDiv(n, tileN);
        typename Kernel::BlockMmad mm;
        ProblemShape shape{};
        Get<M_VALUE>(shape) = m;
        Get<N_VALUE>(shape) = n;
        Get<K_VALUE>(shape) = k;
        mm.Init(shape, {}, {}, false, false);
        auto& ws = params_.workspaceInfo;
        auto& weights = sharedWeightTensorListAddrs_;
        for (uint32_t expert = 0; expert < sharedExpertNum_; ++expert) {
            auto b =
                GetExpertWeightAddr<F>(first ? weights.weight1 : weights.weight2, params_.tilingData->sharedWeightList,
                                       expert, static_cast<uint64_t>(expert) * n * k);
            auto sb = GetExpertWeightAddr<S>(first ? weights.weightScales1 : weights.weightScales2,
                                             params_.tilingData->sharedWeightList, expert,
                                             static_cast<uint64_t>(expert) * n * scaleK);
            const uint64_t row = first ? 0U : static_cast<uint64_t>(expert) * m;
            auto a = first ? (directInput ? params_.aGmAddr : ws.sharedExpertInputDataPtr)
                           : ws.sharedExpertActivationDataPtr;
            auto sa = first ? (directInput ? params_.inputScaleGmAddr : ws.sharedExpertInputScalePtr)
                            : ws.sharedExpertActivationScalePtr;
            auto out = first ? ws.sharedExpertGmm1OutPtr : ws.sharedExpertResultPtr;
            const bool bypass = m <= GMM1_TILE_M && h == 5120U && n1 == 4608U;
            for (uint32_t tile = blockIdx_; tile < Ops::Base::CeilDiv(m, GMM1_TILE_M) * columns; tile += blockNum_) {
                const uint32_t r = tile / columns * GMM1_TILE_M, col = tile % columns * tileN;
                const uint32_t rows = ((m - r) < GMM1_TILE_M ? (m - r) : GMM1_TILE_M),
                               cols = ((n - col) < tileN ? (n - col) : tileN);
                mm.ComputeShared(a + (row + r) * k, b + static_cast<uint64_t>(col) * k, sa + (row + r) * scaleK,
                                 sb + static_cast<uint64_t>(col) * scaleK,
                                 out + ((static_cast<uint64_t>(expert) * m + r) * n + col) * sizeof(bfloat16_t), rows,
                                 cols, bypass);
                if (!first) {
                    auto* counts = reinterpret_cast<__gm__ int32_t*>(ws.sharedExpertGmm2TileCounterPtr) +
                                   expert * Ops::Base::CeilDiv(m, GMM1_TILE_M) * INT_CACHELINE;
                    NotifySharedExpertTileCompletion(r, counts);
                }
            }
        }
    }
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::SharedActivationTile(const ProblemShape& shape,
                                                                              GMMAddrInfo& addr, uint32_t tile)
{
    if (params_.tilingData->sharedFp8) {
        RunReadyGmm1ActivationTileA8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                                       GMM1_TILE_M, false, true>(
            sharedEpilogueOp_, shape, addr, gmmExecutionConfig_.blockJob, tile, 0U, AscendTimer::AIV_SHARED_SWIGLU);
    } else {
        RunReadyGmm1ActivationTileA8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                                       GMM1_TILE_M, false>(sharedEpilogueOp_, shape, addr, gmmExecutionConfig_.blockJob,
                                                           tile, 0U, AscendTimer::AIV_SHARED_SWIGLU);
    }
}
#else
}
#endif

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessSharedExpertGmm1(int32_t& gmm1TileReadySequence)
{
    if constexpr (ENABLE_A8W4 && g_coreType == AIV) {
        if (GetSubBlockIdx() != 0U) {
            return;
        }
    }
    if (gmmExecutionConfig_.blockJob.totalJobs == 0U ||
        gmmExecutionConfig_.blockJob.jobIndex >= gmmExecutionConfig_.blockJob.totalJobs) {
        return;
    }
    typename SharedBlockEpilogue::Params epilogueParams{
        .yGmAddr = params_.workspaceInfo.sharedExpertActivationDataPtr,
        .yScaleGmAddr = params_.workspaceInfo.sharedExpertActivationScalePtr,
        .clampLimit = params_.tilingData->clampLimit,
        .actMode = params_.tilingData->actMode,
        .actSubMode = params_.tilingData->actSubMode,
        .activationAlpha = params_.tilingData->activationAlpha,
        .activationBeta = params_.tilingData->activationBeta};
    sharedEpilogueOp_.Init(epilogueParams);

    ProblemShape problemShape;
    Get<M_VALUE>(problemShape) = commonConfig_.tokenNum;
    Get<N_VALUE>(problemShape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(problemShape) = commonConfig_.tokenHiddenDim;
    GMMAddrInfo gmmAddrInfo{};
    uint32_t startBlockIdx = 0U;
    int32_t vecSetSyncCom = 0;
    uint16_t pingpongIdx = 0U;
    GmmRuntimeState runtimeState{startBlockIdx, vecSetSyncCom, pingpongIdx};
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        UpdateSharedExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                           ENABLE_A8W4>(commonConfig_, gmmExecutionConfig_, params_.workspaceInfo,
                                                        sharedWeightTensorListAddrs_, sharedEpilogueOp_, gmmAddrInfo,
                                                        sharedExpertIdx);
        if constexpr (ENABLE_A8W4) {
            // Keep shared metadata and event counts separate from routed expert tiles.
            timer_.SetWave(AscendTimer::NO_WAVE);
            timer_.SetSlice(sharedExpertIdx, 0U, commonConfig_.tokenNum);
            gmmAddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
            // Shared activation uses its own completion protocol, never the routed tile sequence.
            gmmAddrInfo.gmmToEpilogueFlag = nullptr;
        }
        RunSharedExpertGmm1ActivationStage<QuantOutType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                           ENABLE_A8W4, GMM1_TILE_M>(
            commonConfig_, gmmExecutionConfig_, params_, sharedEpilogueOp_, gmmAddrInfo, problemShape, runtimeState,
            sharedExpertIdx, &gmm1TileReadySequence);
        if constexpr (ENABLE_A8W4) {
            timer_.ClearSlice();
        }
    }
    EndSync(runtimeState.vecSetSyncCom, runtimeState.pingpongIdx);
    if constexpr (ENABLE_A8W4 && CombineQuantMode == COMBINE_NO_QUANT && g_coreType == AIC) {
        // All shared outputs owned by this AIC are visible, including the zero-tile case.
        SyncFuncStatic<HardEvent::FIX_S, SYNC_EVENT_ID0>();
        WriteGmByPassDCache(
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagSharedGmm1DonePtr) + blockIdx_ * INT_CACHELINE,
            1);
    }
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessSharedExpertActivation()
{
    // Routed stages have reused UB: reconstruct activation scratch before consuming the stored shared GMM1 output.
    typename SharedBlockEpilogue::Params epilogueParams{
        .yGmAddr = params_.workspaceInfo.sharedExpertActivationDataPtr,
        .yScaleGmAddr = params_.workspaceInfo.sharedExpertActivationScalePtr,
        .clampLimit = params_.tilingData->clampLimit,
        .actMode = params_.tilingData->actMode,
        .actSubMode = params_.tilingData->actSubMode,
        .activationAlpha = params_.tilingData->activationAlpha,
        .activationBeta = params_.tilingData->activationBeta};
    sharedEpilogueOp_.Init(epilogueParams);
    ProblemShape shape;
    Get<M_VALUE>(shape) = commonConfig_.tokenNum;
    Get<N_VALUE>(shape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(shape) = commonConfig_.tokenHiddenDim;
#ifdef DEEPEP_MEGAMOE_ROCE
    const uint32_t tileCount =
        Ops::Base::CeilDiv(commonConfig_.tokenNum, GMM1_TILE_M) *
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF,
                           static_cast<uint32_t>(params_.tilingData->sharedFp8 ? GMM1_FUSED_TILE_N : L1_TILE_N));
#else
    const uint32_t tileCount =
        Ops::Base::CeilDiv(commonConfig_.tokenNum, GMM1_TILE_M) *
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(L1_TILE_N));
#endif
    GMMAddrInfo addr{};
    for (uint32_t expert = 0; expert < sharedExpertNum_; ++expert) {
        UpdateSharedExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                           ENABLE_A8W4>(commonConfig_, gmmExecutionConfig_, params_.workspaceInfo,
                                                        sharedWeightTensorListAddrs_, sharedEpilogueOp_, addr, expert);
        timer_.SetWave(AscendTimer::NO_WAVE);
        timer_.SetSlice(expert, 0U, commonConfig_.tokenNum);
        addr.timer = timer_.Enabled() ? &timer_ : nullptr;
        for (uint32_t tile = blockIdx_; tile < tileCount; tile += blockNum_) {
#ifdef DEEPEP_MEGAMOE_ROCE
            SharedActivationTile(shape, addr, tile);
#else
            RunReadyGmm1ActivationTileA8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                                           GMM1_TILE_M, false>(
                sharedEpilogueOp_, shape, addr, gmmExecutionConfig_.blockJob, tile, 0U, AscendTimer::AIV_SHARED_SWIGLU);
#endif
        }
        timer_.ClearSlice();
    }
}

#ifdef DEEPEP_MEGAMOE_ROCE
template <TemplateMegaMoeTypeClass>
__aicore__ inline bool MegaMoe<TemplateMegaMoeTypeFunc>::TryRunSharedExpertActivation(
    SharedActivationCursor& cursor, CrossExpertCombinePipeline* combinePipeline)
{
#else
template <TemplateMegaMoeTypeClass>
__aicore__ inline bool MegaMoe<TemplateMegaMoeTypeFunc>::TryRunSharedExpertActivation(SharedActivationCursor& cursor)
{
#endif
    if (cursor.done) {
        return false;
    }
    if (!cursor.gmm1Ready) {
        // Never block AIV1: routed activation/Dispatch/Combine must still make progress.
        auto* flags = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagSharedGmm1DonePtr);
        for (uint32_t core = 0U; core < blockNum_; ++core) {
            if (AscendC::ReadGmByPassDCache(flags + core * INT_CACHELINE) < 1) {
                return false;
            }
        }
        cursor.gmm1Ready = true;
        cursor.nextTile = blockIdx_;
#ifdef DEEPEP_MEGAMOE_ROCE
        cursor.tileCount =
            Ops::Base::CeilDiv(commonConfig_.tokenNum, GMM1_TILE_M) *
            Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF,
                               static_cast<uint32_t>(params_.tilingData->sharedFp8 ? GMM1_FUSED_TILE_N : L1_TILE_N));
#else
        cursor.tileCount =
            Ops::Base::CeilDiv(commonConfig_.tokenNum, GMM1_TILE_M) *
            Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(L1_TILE_N));
#endif
    }
#ifdef DEEPEP_MEGAMOE_ROCE
    // Failed readiness probes above leave consecutive Combine rows in flight.
    if (combinePipeline != nullptr) combinePipeline->Drain();
#endif
    if (cursor.nextTile < cursor.tileCount) {
        // AIV1 did not enter shared GMM1. Rebind its separate epilogue and shared GM views;
        // UB is reused sequentially by Dispatch, routed/shared activation and Combine.
        typename SharedBlockEpilogue::Params epilogueParams{
            .yGmAddr = params_.workspaceInfo.sharedExpertActivationDataPtr,
            .yScaleGmAddr = params_.workspaceInfo.sharedExpertActivationScalePtr,
            .clampLimit = params_.tilingData->clampLimit,
            .actMode = params_.tilingData->actMode,
            .actSubMode = params_.tilingData->actSubMode,
            .activationAlpha = params_.tilingData->activationAlpha,
            .activationBeta = params_.tilingData->activationBeta};
        sharedEpilogueOp_.Init(epilogueParams);
        ProblemShape shape;
        Get<M_VALUE>(shape) = commonConfig_.tokenNum;
        Get<N_VALUE>(shape) = commonConfig_.gmm1OutputDim;
        Get<K_VALUE>(shape) = commonConfig_.tokenHiddenDim;
        GMMAddrInfo addr{};
        UpdateSharedExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                           ENABLE_A8W4>(commonConfig_, gmmExecutionConfig_, params_.workspaceInfo,
                                                        sharedWeightTensorListAddrs_, sharedEpilogueOp_, addr,
                                                        cursor.expert);
        timer_.SetWave(AscendTimer::NO_WAVE);
        timer_.SetSlice(cursor.expert, 0U, commonConfig_.tokenNum);
        addr.timer = timer_.Enabled() ? &timer_ : nullptr;
#ifdef DEEPEP_MEGAMOE_ROCE
        SharedActivationTile(shape, addr, cursor.nextTile);
#else
        RunReadyGmm1ActivationTileA8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                                       GMM1_TILE_M, false>(sharedEpilogueOp_, shape, addr, gmmExecutionConfig_.blockJob,
                                                           cursor.nextTile, 0U, AscendTimer::AIV_SHARED_SWIGLU);
#endif
        timer_.ClearSlice();
        cursor.nextTile += blockNum_;
        if (cursor.nextTile >= cursor.tileCount) {
            ++cursor.expert;
            cursor.nextTile = blockIdx_;
        }
    } else {
        // This AIV1 owns no tile for any shared expert, but must publish its completion.
        cursor.expert = sharedExpertNum_;
    }
    if (cursor.expert >= sharedExpertNum_) {
        PipeBarrier<PIPE_ALL>();
        SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID0>();
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagSharedActivationDonePtr) +
                                blockIdx_ * INT_CACHELINE,
                            1);
        cursor.done = true;
    }
    // One tile at most; recheck higher-priority tasks before consuming the next tile.
    return true;
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessSharedExpertTail()
{
    if constexpr (ENABLE_A8W4) {
        const auto& workspace = params_.workspaceInfo;
        if constexpr (g_coreType == AIC) {
            // Includes the deferred final routed GMM2 wave and cores without any owned tiles.
            SyncFuncStatic<HardEvent::FIX_S, SYNC_EVENT_ID0>();
            if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
                WriteGmByPassDCache(
                    reinterpret_cast<__gm__ int32_t*>(workspace.flagRoutedFfnDonePtr) + blockIdx_ * INT_CACHELINE, 1);
            }
        } else {
            if (GetSubBlockIdx() != 0U) {
                return;  // AIV1 continues Combine independently.
            }
            if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
                WaitForAllCoreFlags(workspace.flagRoutedFfnDonePtr, blockNum_);
                PipeBarrier<PIPE_ALL>();
                ProcessSharedExpertActivation();
                // Both activation data and MX scales must be in GM before any shared GMM2 reader starts.
                PipeBarrier<PIPE_ALL>();
                SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID0>();
                WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(workspace.flagSharedActivationDonePtr) +
                                        blockIdx_ * INT_CACHELINE,
                                    1);
            }
        }
        if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
            WaitForAllCoreFlags(workspace.flagRoutedFfnDonePtr, blockNum_);
        }
        if constexpr (g_coreType == AIC || CombineQuantMode != COMBINE_NO_QUANT) {
            // Only AIC consumes shared activation, whose K tiles may come from any AIV1.
#ifdef DEEPEP_EP32_NATIVE
            // Every contributing AIV0 publishes after all shared experts and M tiles it owns.
            const uint32_t tiles = Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim, 256U);
#ifdef DEEPEP_EP32_BS96
            // A complete single-group E0 proves the same G00..17 prologues have already run.
            const auto rows = GetExpertTokenCountFromWorkspace(workspace.expertRevTokenNumsPtr, countWorkspace_,
                                                                commonConfig_.moeExpertPerRank, 0U);
            auto* e0 = reinterpret_cast<__gm__ int32_t*>(workspace.flagActivationToGmm2Ptr);
            if (!rows || rows > GMM1_TILE_M || ReadGmByPassDCache(e0) != 18)
#endif
                WaitForAllCoreFlags(workspace.flagSharedActivationDonePtr, tiles < blockNum_ ? tiles : blockNum_);
#else
            WaitForAllCoreFlags(workspace.flagSharedActivationDonePtr, blockNum_);
#endif
        }
        // Non-quantized AIV0 enters the weight prologue directly after the previous
        // prologue drains. Existing AIC/AIV0 credits protect L1 reuse without a GM gate.
        ProcessSharedExpertGmm2();
    }
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessSharedExpertGmm2()
{
#ifdef DEEPEP_MEGAMOE_ROCE
    if (params_.tilingData->sharedFp8) {
        SharedFp8Projection(false, false);
        return;
    }
#endif
    ProblemShape problemShape;
    Get<M_VALUE>(problemShape) = commonConfig_.tokenNum;
    Get<N_VALUE>(problemShape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(problemShape) = commonConfig_.tokenHiddenDim;
    uint32_t startBlockIdx = 0U;
    int32_t vecSetSyncCom = 0;
    GmmRuntimeState runtimeState{startBlockIdx, vecSetSyncCom, gmm2PingPongIdx_};
    GMMAddrInfo gmmAddrInfo{};
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        UpdateSharedExpertGmm2GlobalBuffer<ActivationQuantOutType, Weight1Type, QuantScaleOutType, GMM1_TILE_M>(
            commonConfig_, gmmExecutionConfig_, params_.workspaceInfo, sharedWeightTensorListAddrs_, gmmAddrInfo,
            sharedExpertIdx);
        if constexpr (ENABLE_A8W4) {
            timer_.SetWave(AscendTimer::NO_WAVE);
            timer_.SetSlice(sharedExpertIdx, 0U, commonConfig_.tokenNum);
            gmmAddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
        }
        RunGmm2ByMode<COMBINE_NO_QUANT, QuantOutType, ActivationQuantOutType, Weight1Type, QuantScaleOutType,
                      ENABLE_A8W4, ENABLE_A4W4, GMM1_TILE_M, false, true, false, false>(
            gmmExecutionConfig_, gmmAddrInfo, problemShape, runtimeState);
        if constexpr (ENABLE_A8W4) {
            timer_.ClearSlice();
        }
    }
}

// W4 基类统一执行原 A8W4/A4W4 的专家 GMM2/Combine；派生模板只提供当前专家 slice。
// A8W4 非量化路径在当前 slice 的完整行就绪后发送 token；其他模式保持原分工。
template <TemplateMegaMoeTypeClass>
template <bool SourceGmm1Fused, class RoutedKernel>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::RunGmm2CombineForExpert(
    ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo, uint32_t& startBlockIdx, uint32_t tokenStartIndexInExpert,
    uint32_t sliceTokenCount, WaveCombineBufferConfig& combineBufferConfig, uint32_t& combineRowSequence,
    int32_t& pairwiseTileSequence, bool isFinalCombine, bool reverseBlocks, RoutedKernel routed)
{
    constexpr bool tokenCombine = ENABLE_A8W4 && CombineQuantMode == COMBINE_NO_QUANT;
    constexpr bool pairwiseCombine = !tokenCombine && CombineQuantMode == COMBINE_NO_QUANT;
    uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(state.problemShape));
    uint32_t gmm2NTileCount = Ops::Base::CeilDiv(commonConfig_.tokenHiddenDim, static_cast<uint32_t>(L1_TILE_N));
    uint32_t problemTileCount = GetMGroupCountForRows(sliceTokenCount, GMM1_TILE_M) * gmm2NTileCount;
    if (!HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob, startBlockIdx, reverseBlocks)) {
        UpdateMoeExpertGmm2GlobalBuffer<Weight1Type, ActivationQuantOutType, QuantScaleOutType>(
            gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, gmmAddrInfo,
            state, tokenStartIndexInExpert);
#ifdef DEEPEP_EP32_N256
        gmmAddrInfo.BindActivationLayout(tokenStartIndexInExpert, sliceTokenCount,
                                         commonConfig_.gmm1OutputDim, commonConfig_.tokenHiddenDim);
#endif
        if constexpr (pairwiseCombine) {
            // 非量化 Combine 按 GMM2 tile 配对消费，需要为每个 AIC 配置独立完成标记。
            gmmAddrInfo.gmmToEpilogueFlag =
                reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagGmmToEpiloguePtr) +
                static_cast<uint64_t>(gmmExecutionConfig_.blockJob.jobIndex) * INT_CACHELINE;
        }
        gmmAddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
        ProblemShape sliceProblemShape = state.problemShape;
        Get<M_VALUE>(sliceProblemShape) = sliceTokenCount;
        int32_t* gmm2TileSequence = nullptr;
        if constexpr (pairwiseCombine) {
            gmm2TileSequence = &pairwiseTileSequence;
        }
        timer_.SetSlice(state.expertIdx, tokenStartIndexInExpert, sliceTokenCount);
        // 非量化路径保留逐 tile FIX 完成边界；其他路径保留原有 slice 完成边界。
        if constexpr (g_coreType == AIC && CombineQuantMode != COMBINE_NO_QUANT) {
            timer_.StartSpan(AscendTimer::AIC_GMM2);
        }
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 0U) {
                timer_.StartSpan(AscendTimer::AIV_GMM2_PROLOGUE);
            }
        }
        RunGmm2A8W4<ActivationQuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, GMM1_TILE_M,
                    TopkWeightsPrefetch, false, false, true, pairwiseCombine, tokenCombine, SourceGmm1Fused>(
            sliceProblemShape, gmmAddrInfo, startBlockIdx, gmmExecutionConfig_.blockJob, expertTokenCount,
            tokenStartIndexInExpert, &params_, gmm2TileSequence, reverseBlocks, routed);
        if constexpr (g_coreType == AIC && CombineQuantMode != COMBINE_NO_QUANT) {
            timer_.EndSpan(AscendTimer::AIC_GMM2);
        }
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 0U) {
                timer_.EndSpan(AscendTimer::AIV_GMM2_PROLOGUE);
            }
        }
        timer_.ClearSlice();
        if constexpr (tokenCombine && g_coreType == AIC) {
            // 只在“有 GEMM2 tile”的分支通知：一个实际生产核完成本 slice 的全部
            // tile 后加一。空核不通知；同一核有多个 tile 也只通知一次。
            // helper 等待 FIX 写出后再发布，避免 AIV1 读取尚未完成的 GEMM2 输出。
            NotifyTokenCombineSliceReady(params_, state.expertIdx, tokenStartIndexInExpert);
        }
    }

    if constexpr (tokenCombine) {
        // 发送行归属与 GEMM2 tile 分核独立：无配对计算 tile 的 AIV1 仍可能有行要发。
        // AIC 通知已在上方完成，这里的通用发送入口对 AIC 直接返回。
        RunTokenCombineSlice(commonConfig_, waveCombineJob_, params_, state, tokenStartIndexInExpert, sliceTokenCount,
                             timer_, waveCombineScratch_);
        return;
    }

    if constexpr (CombineQuantMode == COMBINE_NO_QUANT) {
        // AIV1 已在上述 GMM2 调用中消费当前 slice；无需在外部重建 scheduler。
        return;
    }

    // 量化 Combine 保持原 W4 语义：跨 WAVE 的专家必须等最后一个 slice 完成后再消费。
    if (tokenStartIndexInExpert + sliceTokenCount < expertTokenCount) {
        return;
    }

    NotifyWaveGmm2Ready(waveCombineJob_, params_, state.expertIdx);
    UpdateMoeExpertCombineGlobalBuffer(params_.workspaceInfo, gmmAddrInfo, state);
    if (isFinalCombine && !(ENABLE_A8W4 && sharedExpertNum_ > 0U)) {
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 0U) {
                // W4 prologue 完成后，末轮 AIV0 才能通过 MTE2 复用同一 UB 区域。
                SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID0>();
            }
        }
#ifdef DEEPEP_MEGAMOE_ROCE
        combineBufferConfig = PrepareFinalWaveCombineBuffers<CombineQuantMode>(
            commonConfig_, combineBufferConfig, waveCombineScratch_, UsePacketizedGatewayCombine(params_.tilingData));
#else
        combineBufferConfig =
            PrepareFinalWaveCombineBuffers<CombineQuantMode>(commonConfig_, combineBufferConfig, waveCombineScratch_);
#endif
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U) {
                timer_.StartSpan(AscendTimer::AIV_COMBINE);
            }
        }
        RunWaveCombineStage<CombineQuantMode, true>(commonConfig_, waveCombineJob_, combineBufferConfig,
                                                    waveCombineScratch_, params_, gmmAddrInfo, state, state.expertIdx,
                                                    combineRowSequence);
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U) {
                timer_.EndSpan(AscendTimer::AIV_COMBINE);
            }
        }
        return;
    }
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            timer_.StartSpan(AscendTimer::AIV_COMBINE);
        }
    }
    RunWaveCombineStage<CombineQuantMode>(commonConfig_, waveCombineJob_, combineBufferConfig, waveCombineScratch_,
                                          params_, gmmAddrInfo, state, state.expertIdx, combineRowSequence);
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            timer_.EndSpan(AscendTimer::AIV_COMBINE);
        }
    }
}

// 从 workspace 读取 token 数并准备 GMM 专家状态；GMM1 可按需先等待 token count ready。
template <TemplateMegaMoeTypeClass>
template <bool WaitForTokenCountReady>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::PrepareGmmExpertState(ExpertLoopState& state,
                                                                               uint32_t expertIdx)
{
    if constexpr (WaitForTokenCountReady) {
        if (GetSubBlockIdx() == 0U && !state.expertCountTableReady) {
#ifdef DEEPEP_EP32_NATIVE
            WaitUntilGmFlagEquals(ClosureSlot(params_, PLAN_FLAG_SLOTS), params_.tilingData->hierarchicalSequence);
#else
            WaitForMoeExpertTokenCountReady(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, countWorkspace_, 0U);
#endif
            state.expertCountTableReady = true;
        }
    }
    uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(
        params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank, expertIdx);
    UpdateExpertLoopState(state, expertIdx, expertTokenCount);
}

#ifdef DEEPEP_MEGAMOE_ROCE
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::PackOrPostRailMetadata()
{
    if (aivJob_.jobIndex == HierarchicalPackJob()) {
        if (params_.tilingData->bf16Decode) {
            PackBf16DecodeRailMetadata(commonConfig_, params_);
        } else {
            PackHierarchicalCombineWeights(commonConfig_, params_);
            SendTopkIdsToRailServer(commonConfig_, g_winRankAddr_, sendMaskConfig_, params_, sendMaskScratch_,
                                    HierarchicalHost(rankId_), aivJob_.jobIndex);
        }
        PublishHierarchicalLocalSignal(params_, HierarchicalSignal::LocalRailPacked);
#ifdef DEEPEP_EP32_DIRECT96
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID3>();
        SyncFuncStatic<HardEvent::S_V, SYNC_EVENT_ID3>();
    }
#else
    } else if (aivJob_.jobIndex == HierarchicalSendJob()) {
        PostHierarchicalDispatch(commonConfig_, params_, sendMaskConfig_);
    }
#endif
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessInputPreparationStage()
{
#else
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessInputPreparationStage()
{
#endif
    if constexpr (g_coreType == AIV) {
        timer_.Start(AscendTimer::AIV_INPUT_BUFFER_INIT);
    }
#ifdef DEEPEP_MEGAMOE_ROCE
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
#ifdef DEEPEP_EP32_NATIVE
    constexpr bool earlyMetadata = true;
#else
    const bool earlyMetadata = UseHierarchicalRoce(params_.tilingData) && params_.inputScaleGmAddr == nullptr;
#endif
#else
    constexpr bool earlyMetadata = false;
#endif
    if constexpr (g_coreType == AIV) {
#if defined(DEEPEP_EP32_NATIVE) && !defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
        if (GetSubBlockIdx() == 1U)
            RoceFinishOutstanding(HierarchicalGateway(rankId_), HierarchicalRoceScratch(params_), blockIdx_ + 1U);
#endif
#ifdef DEEPEP_EP32_DIRECT96
        if (NativeNoticeOwner(aivJob_.jobIndex, params_, rankId_))
            PostDirectNotice(commonConfig_, params_, sendMaskConfig_, aivJob_.jobIndex / 2U);
#endif
        if (earlyMetadata) {
            if (aivJob_.jobIndex == HierarchicalPackJob()) {
                InitRailIdsScratch();
                PublishHierarchicalLocalSignal(params_, HierarchicalSignal::Sequence);
            }
            PackOrPostRailMetadata();
        }
#ifdef DEEPEP_EP32_DIRECT96
        const uint32_t lane = HierarchicalDispatchLane(aivJob_.jobIndex);
        if (lane < Direct96::lanes) {
            // G00 has finished the rail DMA. Bind both ID views before the first lane DMA.
            InitRailIdsScratch();
            LoadLaneIds(params_, sendMaskScratch_, lane);
            asc_vf_call<ClassifyLaneVF>(reinterpret_cast<__ubuf__ uint32_t*>(sendMaskScratch_.topkIdsTensor.GetPhyAddr()),
                                        (1U - rankId_ / 16U) * 208U);
            if (lane == rankId_ % 16U) PostHierarchicalDispatch(commonConfig_, params_, sendMaskConfig_);
        }
#endif
    }
#endif
#ifdef DEEPEP_EP32_NATIVE
    InitRouted();  // No writes to the live rail, ID or payload buffers.
    DispatchBuffInit();
#endif
    SendAndQuantBuffInit();
#ifdef DEEPEP_MEGAMOE_ROCE
    if constexpr (g_coreType == AIV) {
        if (!earlyMetadata && UseHierarchicalRoce(params_.tilingData) && aivJob_.jobIndex == HierarchicalPackJob()) {
            // All eight senders may publish commits after the quant barrier,
            // independently of metadata packing. Never rewrite this source later.
            PublishHierarchicalLocalSignal(params_, HierarchicalSignal::Sequence);
        }
    }
#endif
    if constexpr (g_coreType == AIV) {
        timer_.End(AscendTimer::AIV_INPUT_BUFFER_INIT);
        timer_.Start(AscendTimer::AIV_QUANT);
    }
    auto quantJob = aivJob_;
#ifdef DEEPEP_MEGAMOE_ROCE
    if constexpr (g_coreType == AIV) {
        if (!earlyMetadata && UseHierarchicalRoce(params_.tilingData)) PackOrPostRailMetadata();
        if (earlyMetadata && params_.tilingData->bf16Decode && aivJob_.totalJobs > 2U
#ifdef DEEPEP_EP32_NATIVE
            && !quantScratch_.laneBuffer  // Independent posts require the sender to pack its own rows.
#endif
        ) {
            const uint32_t sender = HierarchicalSendJob(), spare = aivJob_.totalJobs - 2U;
            if ((aivJob_.jobIndex == sender || aivJob_.jobIndex == spare) &&
                TilingByJobContext(commonConfig_.tokenNum, spare, aivJob_.totalJobs, 1U).count == 0U) {
                quantJob.jobIndex = aivJob_.jobIndex == sender ? spare : sender;
            }
        }
    }
#endif
#ifdef DEEPEP_EP32_DIRECT96
    if constexpr (g_coreType == AIV) {
        const uint32_t lane = HierarchicalDispatchLane(quantJob.jobIndex);
        if (lane < Direct96::lanes)
            PackSenderLane(params_, lane, quantScratch_.laneBuffer, sendMaskScratch_.topkIdsTensor, rankId_);
    }
#else
    QuantizeLocalTokens<QuantMode, QuantOutType, ActivationType, TopkWeightsType, TopkWeightsPrefetch>(
        quantJob, commonConfig_, params_, quantProcessConfig_, quantScratch_);
#endif
#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
#ifdef DEEPEP_EP32_BF16_INPUT
    // The MX quantizer wrote dense rows, packets and optional shared input.
    // Shared Cube readers and route owners differ from the AIVs that produced those rows.
    if constexpr (g_coreType == AIV) PipeBarrier<PIPE_ALL>();
    SyncAll<false>();
    if (sharedExpertNum_) SharedFp8Projection(true, false);
#endif
    if constexpr (g_coreType == AIV) {
#ifndef DEEPEP_EP32_DIRECT96
        // The packer has already released LocalRailPacked. Do not wait for payload or workspace resets.
        if (NativeNoticeOwner(aivJob_.jobIndex, params_, rankId_)) {
            WaitHierarchicalLocalSignal(params_, HierarchicalSignal::LocalRailPacked);
            auto* full = LoadNativeRail(commonConfig_, params_, sendMaskConfig_, sendMaskScratch_);
            PostNativeNotice(commonConfig_, params_, sendMaskScratch_, full, aivJob_.jobIndex / 2U);
        }
#endif
        if (quantScratch_.laneBuffer) {
            const uint32_t lane = HierarchicalDispatchLane(aivJob_.jobIndex);
            auto* sync = params_.peermemInfo.rankSyncInWorldPtr;
#ifdef DEEPEP_EP32_DIRECT96
            const uint32_t source = DirectRouteSource(aivJob_.jobIndex);
            if (lane < Direct96::lanes) {
                // MTE3_S in PackSenderLane certifies all six rows, independently of SQ completion.
                WriteGmByPassDCache(ClosureSlot(params_, LANE_STAGED_SLOT + lane),
                                    static_cast<int32_t>(params_.tilingData->hierarchicalSequence));
            } else if (source < 32U) {
                ResetSyncStatus<TopkWeightsPrefetch>({source, 32U}, params_, resetBatchElementCount_, resetTensor_);
                SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
            }
            AdvanceInputEpochLocally(sync, aivJob_);
#else
            if (lane < 16U) {
                ResetSyncStatus<TopkWeightsPrefetch>({lane, 16U}, params_, resetBatchElementCount_, resetTensor_);
                SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
            }
            AdvanceInputEpochLocally(sync, aivJob_);
            if (lane < 16U) {
                // Metadata and this lane suffice for sparse notices, payload posts and local priority pushes.
                WaitHierarchicalLocalSignal(params_, HierarchicalSignal::LocalRailPacked);
            } else if (aivJob_.jobIndex == HierarchicalPackJob()) {
                // Local peers may pull any dense row as soon as the route broadcast is visible.
                const auto* t = params_.tilingData;
                for (uint32_t job = 1U; job < 32U; job += 2U) {
                    auto* counter = sync + RANK_SYNC_COUNTER_OFFSET_BYTES + job * RANK_SYNC_COUNTER_SLOT_BYTES;
                    RoceWaitFlagEquals(reinterpret_cast<__gm__ int32_t*>(counter),
                                       t->hierarchicalSequence >> t->arena.domainBits, rankId_, nullptr,
                                       RoceWaitKind::LocalReadiness);
                }
                PublishHierarchicalLocalSignal(params_, HierarchicalSignal::MetaReady);
                SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
            } else if (GetSubBlockIdx() == 0U || aivJob_.jobIndex == COUNT_JOB) {
                // Gate all local broadcasters and writers of reset workspace flags.
                WaitHierarchicalLocalSignal(params_, HierarchicalSignal::MetaReady);
            }
#endif
        } else {
            ResetSyncStatus<TopkWeightsPrefetch>(aivJob_, params_, resetBatchElementCount_, resetTensor_);
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
        }
    } else {
        // Each AIC owns its signal across graph replays. AIV counters advance twice per launch.
        auto* ready = ClosureSlot(params_, BF16_GMM1_READY_SLOT + blockIdx_);
        const auto& arena = params_.tilingData->arena;
        const uint32_t prev = ReadGmByPassDCache(ready);
        const uint32_t seq = NextDomainSequence(prev ? (prev >> arena.domainBits) + 1U : 0U,
                                                arena.domain, arena.domainBits);
        params_.tilingData->hierarchicalSequence = seq;
        SyncFuncStatic<HardEvent::FIX_S, SYNC_EVENT_ID0>();
        WriteGmByPassDCache(ready, static_cast<int32_t>(seq));
    }
#else
    if (params_.tilingData->bf16Decode) {
        // Only quant/packet stores precede this mixed barrier. Routing and count work can overlap GMM1.
        if constexpr (g_coreType == AIV) PipeBarrier<PIPE_ALL>();
        SyncAll<false>();
        if constexpr (g_coreType == AIC) {
            // The local packer published the device epoch before quant. The captured host epoch is stale on replay.
            const auto sequence = ReadGmByPassDCache(
                HierarchicalSignalAddress(params_.peermemInfo, HierarchicalSignal::Sequence));
            SharedFp8Projection(true, false);
            SyncFuncStatic<HardEvent::FIX_S, SYNC_EVENT_ID0>();
            WriteGmByPassDCache(ClosureSlot(params_, BF16_GMM1_READY_SLOT + blockIdx_), sequence);
        }
    } else if constexpr (g_coreType == AIV) {
#endif
#else
    if constexpr (g_coreType == AIV) {
#endif
#ifndef DEEPEP_EP32_NATIVE
        if (decodeInputReady_) {
            // Route/count owners differ from quant owners. Count readiness must
            // certify every local token/scale before any remote reader proceeds.
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
        }
    }
#endif
    if constexpr (g_coreType == AIV) {
        timer_.End(AscendTimer::AIV_QUANT);
    }
    if (!sharedPolicy_.routeAiv1Only) {
        if constexpr (g_coreType == AIV) {
            timer_.Start(AscendTimer::AIV_ROUTE_MASK);
        }
#ifdef DEEPEP_MEGAMOE_ROCE
        if (UseHierarchicalRoce(params_.tilingData)) {
            GatherAndPostHierarchicalDispatch(aivJob_, commonConfig_, params_, g_winRankAddr_, sendMaskConfig_,
                                              sendMaskScratch_);
        } else {
            GatherAndSendExpertCompactRoutes(aivJob_, commonConfig_, params_, g_winRankAddr_, sendMaskConfig_,
                                             sendMaskScratch_);
        }
#else
        GatherAndSendExpertCompactRoutes(aivJob_, commonConfig_, params_, g_winRankAddr_, sendMaskConfig_,
                                         sendMaskScratch_);
#endif
        if constexpr (g_coreType == AIV) {
            timer_.End(AscendTimer::AIV_ROUTE_MASK);
        }
    }
#ifndef DEEPEP_EP32_NATIVE
    if constexpr (g_coreType == AIV) {
        timer_.Start(AscendTimer::AIV_RESET);
    }
    ResetSyncStatus<TopkWeightsPrefetch>(aivJob_, params_, resetBatchElementCount_, resetTensor_);
    if constexpr (g_coreType == AIV) {
        timer_.End(AscendTimer::AIV_RESET);
    }
#endif
#ifdef DEEPEP_MEGAMOE_ROCE
    if constexpr (g_coreType == AIV) {
        if (countWorkspace_.shared && aivJob_.jobIndex == COUNT_JOB) {
#if defined(DEEPEP_EP32_NATIVE) && !defined(DEEPEP_EP32_DIRECT96)
            for (uint32_t i = 0; i < 4; ++i) WriteGmByPassDCache(ProducerCounter(params_, i), 0);
            DataSyncBarrier<MemDsbT::DDR>();
#endif
            PipeBarrier<PIPE_ALL>();
#ifndef DEEPEP_EP32_NATIVE
            DispatchBuffInit();
#endif
            PrepareMoeExpertTokenCountTable<true>(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
#ifdef DEEPEP_EP32_NATIVE
            static_assert(GMM1_TILE_M == 256U);
#endif
        }
    }
    if (sharedExpertNum_ > 0 && !params_.tilingData->bf16Decode &&
        !(params_.tilingData->sharedFp8 && params_.inputScaleGmAddr && commonConfig_.tokenNum <= 128U &&
          CombineQuantMode == COMBINE_NO_QUANT)) {
#else
    if (sharedExpertNum_ > 0) {
#endif
        PrepareSharedExpertInput<ActivationType, QuantScaleOutType, A_ELEMS_PER_BYTE>(
            aivJob_, commonConfig_, params_, quantProcessConfig_, sharedExpertPrepareScratch_);
    }
#ifdef DEEPEP_EP32_NATIVE
    if (decodeInputReady_ && !quantScratch_.laneBuffer) {
#else
    if (decodeInputReady_) {
#endif
        // Route records carry the first of the two local increments per invocation.
        AdvanceInputEpochLocally(params_.peermemInfo.rankSyncInWorldPtr, aivJob_);
    }
}

/*
 * 所有 MTE Wave 路径共用相同的阶段边界，派生类只负责 MoE 专家 Wave 的具体编排。
 */
template <TemplateMegaMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessWave(Derived& derived)
{
    timer_.Start(AscendTimer::KERNEL_TIMING);
    // Local to this invocation and core. Shared activation and StartE0 acquire the same count epoch.
    bool countEpochReady = false;
    // 保存入口时的溢出模式，计算期间关闭溢出检查。
    int64_t oriOverflowMode = GetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>();
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(0);

    // Decode: dual-AIV Quant/Route/reset; prefill shared: Route follows the public barrier.
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::INPUT_PREPARE);
#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_BF16_INPUT
    constexpr bool earlyShared = false;
#elif defined(DEEPEP_EP32_NATIVE)
    const bool earlyShared = sharedExpertNum_ != 0U;
#else
    const bool earlyShared = params_.tilingData->sharedFp8 && params_.inputScaleGmAddr != nullptr &&
                             commonConfig_.tokenNum <= 128U && CombineQuantMode == COMBINE_NO_QUANT;
#endif
    if (earlyShared) SharedFp8Projection(true, true);
#endif
    ProcessInputPreparationStage();
    if constexpr (g_coreType == AIV) {
        PipeBarrier<PIPE_ALL>();
    } else {
        timer_.Start(AscendTimer::AIC_WAIT_INPUT_PREP);
    }
#ifndef DEEPEP_EP32_NATIVE
    SyncAll<false>();  // AIC 等待 AIV 完成输入准备后再进入 GMM。
#endif
    if constexpr (g_coreType == AIC) {
        timer_.End(AscendTimer::AIC_WAIT_INPUT_PREP);
    }
#ifdef DEEPEP_MEGAMOE_ROCE
    if constexpr (g_coreType == AIV) {
        const auto& workspace = params_.workspaceInfo;
#ifndef DEEPEP_EP32_NATIVE
        if (countWorkspace_.shared && aivJob_.jobIndex == COUNT_JOB)
            WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(workspace.flagSendCntCalToUpdParamsPtr), 1);
#endif
        if constexpr (ENABLE_A8W4) {
#ifdef DEEPEP_EP32_NATIVE
            const auto tiles = Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim, 256U);
            if (sharedExpertNum_ && GetSubBlockIdx() == 0U && blockIdx_ < tiles) {
                // Intersect this worker's fused N256 ranges with actual N192 producers.
                for (uint32_t tile = blockIdx_; tile < tiles; tile += blockNum_) {
                    const uint32_t first = tile * 256U / 192U;
                    const uint32_t last = (tile * 256U + 255U) / 192U;
                    for (uint32_t i = first; i <= last; ++i)
                        WaitUntilGmFlagEquals(ClosureSlot(params_, BF16_GMM1_READY_SLOT + i % blockNum_),
                                              params_.tilingData->hierarchicalSequence);
                }
#else
            if (params_.tilingData->bf16Decode && GetSubBlockIdx() == 0U) {
                WaitUntilGmFlagEquals(ClosureSlot(params_, BF16_GMM1_READY_SLOT + blockIdx_),
                                      params_.tilingData->hierarchicalSequence);
#endif
                PipeBarrier<PIPE_ALL>();
                ProcessSharedExpertActivation();
                // Retire activation and scale stores before releasing GMM2, even for an empty tile range.
                PipeBarrier<PIPE_ALL>();
                SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID0>();
#ifdef DEEPEP_EP32_NATIVE
                // All 32 count releases include their reset shard. Only the flag needs this acquire.
                WaitUntilGmFlagEquals(ClosureSlot(params_, PLAN_FLAG_SLOTS), params_.tilingData->hierarchicalSequence);
                countEpochReady = true;
#endif
                WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(workspace.flagSharedActivationDonePtr) +
                                        blockIdx_ * INT_CACHELINE, 1);
            }
        }
    }

#ifdef DEEPEP_EP32_NATIVE
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            if constexpr (ENABLE_A8W4 && CombineQuantMode == COMBINE_NO_QUANT) {
                const bool direct = derived.CanStartE0();
                uint32_t pending = ForwardPriority(commonConfig_, params_, g_winRankAddr_, blockIdx_,
                                                   direct ? forwardBase_ : 0U);
                if (direct) {
                    derived.StartE0(pending);
                    countEpochReady = true;
                }
                // Forwarding uses MTE3->MTE2 events 3..5. E0 owns only events 0 and 1.
                ReleaseForwardRows(pending);
            } else
                ForwardPriority(commonConfig_, params_, g_winRankAddr_, blockIdx_);
        }
    }
#endif
    if (UseHierarchicalRoce(params_.tilingData)) {
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
        ProgressGatewayHint();
#else
        FinishHierarchicalDispatch(aivJob_, commonConfig_, params_);
#endif
    }
#endif

    int32_t gmm1TileReadySequence = 0;
#ifdef DEEPEP_MEGAMOE_ROCE
    if (sharedExpertNum_ > 0U && !params_.tilingData->bf16Decode) {
#else
    if (sharedExpertNum_ > 0U) {
#endif
        // Shared AIC/AIV0 start GMM1; AIV1 enters count/Dispatch (decode) or Route/handshake (prefill).
        exceptionDump_.UpdateStage(MegaMoeImpl::Stage::SHARED_EXPERT_GMM1);
#ifdef DEEPEP_MEGAMOE_ROCE
        if (params_.tilingData->sharedFp8) {
            if (!earlyShared) SharedFp8Projection(true, false);
            if constexpr (g_coreType == AIC) {
                SyncFuncStatic<HardEvent::FIX_S, SYNC_EVENT_ID0>();
                WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagSharedGmm1DonePtr) +
                                        blockIdx_ * INT_CACHELINE,
                                    1);
            }
        } else {
            ProcessSharedExpertGmm1(gmm1TileReadySequence);
        }
#else
        ProcessSharedExpertGmm1(gmm1TileReadySequence);
#endif
    }

    // Decode uses per-slot epoch/count readiness; prefill retains its rank handshake.
    if (!decodeInputReady_) {
        exceptionDump_.UpdateStage(MegaMoeImpl::Stage::CROSS_RANK_SYNC_INPUT);
    }
    if (sharedPolicy_.routeAiv1Only) {
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U) {
                const AivJobContext routeJob{blockIdx_, blockNum_};
                timer_.Start(AscendTimer::AIV_ROUTE_MASK);
                GatherAndSendExpertCompactRoutes(routeJob, commonConfig_, params_, g_winRankAddr_, sendMaskConfig_,
                                                 sendMaskScratch_);
                PipeBarrier<PIPE_ALL>();
                timer_.End(AscendTimer::AIV_ROUTE_MASK);
                timer_.Start(AscendTimer::AIV_INPUT_CROSS_RANK_SYNC);
                CrossRankSyncInWorldSize<true>(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, routeJob,
                                               aivCoreIdx_ - GetSubBlockIdx(),
                                               params_.workspaceInfo.flagTopkValidIndexSyncPtr);
                timer_.End(AscendTimer::AIV_INPUT_CROSS_RANK_SYNC);
            }
        }
    } else if (!decodeInputReady_) {
        if constexpr (g_coreType == AIV) {
            timer_.Start(AscendTimer::AIV_INPUT_CROSS_RANK_SYNC);
        }
        CrossRankSyncInWorldSize(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, aivJob_);
        if constexpr (g_coreType == AIV) {
            timer_.End(AscendTimer::AIV_INPUT_CROSS_RANK_SYNC);
        }
    }
    // 阶段 3：由派生类编排 MoE 专家的 Dispatch、GMM1/Activation 和 GMM2/Combine。
    if constexpr (ENABLE_A8W4) {
        derived.ProcessMoeExpertStages(gmm1TileReadySequence, countEpochReady);
    } else {
        derived.ProcessMoeExpertStages();
    }
#ifdef DEEPEP_EP32_DIRECT96
    // Both AIV roles have drained routed writes, including E12 on AIV0. Shared FP8 runs on AIC.
    if constexpr (g_coreType == AIV) PublishCoreClosure(params_, blockIdx_, true);
#endif
    if (ENABLE_A8W4 && sharedExpertNum_ > 0U) {
        // AIC/AIV0 enter the shared tail without waiting for AIV1's final Combine.
        ProcessSharedExpertTail();
    }
    if constexpr (g_coreType == AIV) {
#ifdef DEEPEP_MEGAMOE_ROCE
        const bool early = UseInputEarlyClosure(params_.tilingData, params_.inputScaleGmAddr != nullptr);
        if (early) {
#ifndef DEEPEP_EP32_DIRECT96
#ifdef DEEPEP_EP32_NATIVE
            PublishCoreClosure(params_, aivJob_.jobIndex, true);
#else
            if (GetSubBlockIdx() == 1U) PublishCoreClosure(params_, blockIdx_, true);
#endif
            if (aivJob_.jobIndex == 1U) {
#if defined(DEEPEP_EP32_NATIVE) && defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
                FinishReaderAck();
#else
                CloseHost(params_, rankId_, false, hostClosure_);
#endif
            }
#endif
#ifdef DEEPEP_EP32_NATIVE
            const uint32_t producerCoordinator = SeparateOutputOwner(params_.tilingData) ? 54U : 32U;
#else
            const uint32_t producerCoordinator =
                params_.tilingData->aicNum > 16U ? 32U : (UseAiv0CombineOwners(params_.tilingData) ? 3U : 0U);
#endif
            if (aivJob_.jobIndex == producerCoordinator) {
                CloseHost(params_, rankId_, true, hostClosure_);
#ifdef DEEPEP_EP32_DIRECT96
                CommitHostOutputEpoch(params_);
#endif
            }
        }
        if (IsHierarchicalCombineOwner(params_.tilingData, aivJob_.jobIndex)) {
            // Routed and shared producers have released their local L1/UB resources.
            // Finish this QP's reductions before export, including on BF16 AIV1 owners.
            PipeBarrier<PIPE_ALL>();
            DrainHierarchicalReducedCombine(commonConfig_, params_, hierarchicalCombine_,
                                            HierarchicalCombineLane(params_.tilingData, aivJob_.jobIndex),
                                            HierarchicalRoceScratch(params_));
#ifdef DEEPEP_EP32_DIRECT96
            // Idempotent fallback for owners that did not close in the priority loop.
            FinishReaderRelease();
            // Every notice owner's count release precedes PLAN_FLAG_SLOTS. Only the paired
            // AIV1 now touches this non-gateway CQ, after draining its own gateway queue.
            if (NativeNoticeOwner(2U * blockIdx_, params_, rankId_))
                RoceFinishOutstanding((1U - rankId_ / 16U) * 16U + blockIdx_,
                                      HierarchicalRoceScratch(params_), blockIdx_ + 1U);
#endif
#ifndef DEEPEP_EP32_NATIVE
            if (early) {
                const uint32_t lane = HierarchicalCombineLane(params_.tilingData, aivJob_.jobIndex);
                WaitUntilGmFlagEquals(ClosureSlot(params_, 96U), params_.tilingData->hierarchicalSequence);
                RocePublishCommit(params_.peermemInfo.combineReduceCommitPtr + lane * HIERARCHICAL_FLAG_BYTES,
                                  reinterpret_cast<GM_ADDR>(
                                      HierarchicalSignalAddress(params_.peermemInfo, HierarchicalSignal::Sequence)),
                                  HierarchicalGateway(rankId_), HierarchicalRoceScratch(params_), lane + 1U);
            }
#endif
        }
#endif
        timer_.Start(AscendTimer::AIV_EXPORT_SYNC);
        ExportCompactExpertTokenCounts(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
        PipeBarrier<PIPE_ALL>();
#ifdef DEEPEP_MEGAMOE_ROCE
        if (!early) SyncAll<true>();
#else
        SyncAll<true>();
#endif
        timer_.End(AscendTimer::AIV_EXPORT_SYNC);
    }
    if (sharedExpertNum_ > 0U && !ENABLE_A8W4) {
        // 阶段 4：可选的共享专家 GMM2，其结果由输出聚合阶段合并。
        exceptionDump_.UpdateStage(MegaMoeImpl::Stage::SHARED_EXPERT_GMM2);
        ProcessSharedExpertGmm2();
    }

    // 阶段 5：所有 rank 完成 Combine 结果发送后，AIV 执行输出聚合。
    if constexpr (g_coreType == AIV) {
        exceptionDump_.UpdateStage(MegaMoeImpl::Stage::CROSS_RANK_SYNC_OUTPUT);
        timer_.Start(AscendTimer::AIV_FINAL_CROSS_RANK_WAIT);
#ifdef DEEPEP_MEGAMOE_ROCE
        if (UseHierarchicalRoce(params_.tilingData)) {
            // The host barrier closes every local producer and Dispatch reader,
            // including ranks with no rows for this gateway. The reciprocal
            // commits then close the two-host buffer lifetime before reuse.
            const bool owner = IsHierarchicalCombineOwner(params_.tilingData, aivJob_.jobIndex);
            if (UseInputEarlyClosure(params_.tilingData, params_.inputScaleGmAddr != nullptr)) {
#ifndef DEEPEP_EP32_NATIVE
                if (!owner)
                    WaitUntilGmFlagEquals(ClosureSlot(params_, 97U), params_.tilingData->hierarchicalSequence);
                AdvanceInputEpochLocally(params_.peermemInfo.rankSyncInWorldPtr, aivJob_);
#endif
            } else {
                CrossRankSyncInHierarchicalHost(aivJob_, commonConfig_, params_);
            }
#ifndef DEEPEP_EP32_NATIVE
            if (owner) {
                auto* scratch = HierarchicalRoceScratch(params_);
                const uint32_t lane = HierarchicalCombineLane(params_.tilingData, aivJob_.jobIndex);
                const bool posted = UseInputEarlyClosure(params_.tilingData, params_.inputScaleGmAddr != nullptr);
                if (!posted)
                    DrainHierarchicalReducedCombine(commonConfig_, params_, hierarchicalCombine_, lane, scratch);
                auto* commit = reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.combineReduceCommitPtr +
                                                                 lane * HIERARCHICAL_FLAG_BYTES);
                // The generic path commits here. Early owners already posted, including empty lanes.
                if (!posted)
                    RocePublishCommit(reinterpret_cast<GM_ADDR>(commit),
                                      reinterpret_cast<GM_ADDR>(
                                          HierarchicalSignalAddress(params_.peermemInfo, HierarchicalSignal::Sequence)),
                                      HierarchicalGateway(rankId_), scratch, lane + 1U);
                RoceWaitCommit(commit, params_.tilingData->hierarchicalSequence, HierarchicalGateway(rankId_),
                               scratch, lane + 1U);
            }
#endif
            PipeBarrier<PIPE_ALL>();
            if (!(UseInputEarlyClosure(params_.tilingData, params_.inputScaleGmAddr != nullptr) && params_.tilingData->aicNum == 28))
                SyncAll<true>();
        } else {
            CrossRankSyncInWorldSize(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, aivJob_);
        }
#else
        CrossRankSyncInWorldSize(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, aivJob_);
#endif
        timer_.End(AscendTimer::AIV_FINAL_CROSS_RANK_WAIT);
        exceptionDump_.UpdateStage(MegaMoeImpl::Stage::UNPERMUTE);
#ifdef DEEPEP_MEGAMOE_ROCE
#ifndef DEEPEP_EP32_NATIVE
        if (IsHierarchicalCombineOwner(params_.tilingData, aivJob_.jobIndex)) {
            // The existing output barrier has released every consumer. Retire
            // outgoing sources while the other AIVs unpermute disjoint output
            // rows; kernel completion still waits for both groups of work.
            RoceFinishOutstanding(HierarchicalGateway(rankId_), HierarchicalRoceScratch(params_),
                                  HierarchicalCombineLane(params_.tilingData, aivJob_.jobIndex) + 1U);

        }
        else
#endif
        {
#ifdef DEEPEP_EP32_DIRECT96
            InitTokenUnpermuteConfig();
#endif
            MegaMoeUnpermuteBufferConfig unpermuteBufferConfig = InitTokenUnpermuteBuffers();
            timer_.Start(AscendTimer::AIV_UNPERMUTE);
            UnpermuteTokens<CombineQuantMode, TopkWeightsType, TopkWeightsPrefetch, GMM1_TILE_M>(
                tokenUnpermuteConfig_, commonConfig_, params_, tokenUnpermuteScratch_, unpermuteBufferConfig);
            timer_.End(AscendTimer::AIV_UNPERMUTE);
        }
#ifdef DEEPEP_EP32_NATIVE
#ifndef DEEPEP_EP32_DIRECT96
        // Local completion protects the next launch's payload, rail, ACK and partial source slots.
        if (GetSubBlockIdx() == 1U)
            NativeSqTicket(HierarchicalGateway(rankId_), blockIdx_ + 1U, HierarchicalRoceScratch(params_), 1U);
#endif
#ifndef DEEPEP_EP32_DIRECT96
        // Unpermute acquired only its row producers. Close the rank before source reuse.
        WaitUntilGmFlagEquals(ClosureSlot(params_, 97U), params_.tilingData->hierarchicalSequence);
        AdvanceInputEpochLocally(params_.peermemInfo.rankSyncInWorldPtr, aivJob_);
#endif
        // Direct96's coordinator closes the host and writes all slots before kernel exit.
        // No output worker reads a persistent counter again until the next launch.
        // AIV0 observes the paired reader ACK, AIV1 remains the sole QP1 poster and CQ owner.
        if (aivJob_.jobIndex == 0U)
            RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.combineReduceCommitPtr),
                           params_.tilingData->hierarchicalSequence, HierarchicalGateway(rankId_));
#endif
#else
        MegaMoeUnpermuteBufferConfig unpermuteBufferConfig = InitTokenUnpermuteBuffers();
        timer_.Start(AscendTimer::AIV_UNPERMUTE);
        UnpermuteTokens<CombineQuantMode, TopkWeightsType, TopkWeightsPrefetch, GMM1_TILE_M>(
            tokenUnpermuteConfig_, commonConfig_, params_, tokenUnpermuteScratch_, unpermuteBufferConfig);
        timer_.End(AscendTimer::AIV_UNPERMUTE);
#endif
    }

    // 恢复入口时的溢出模式。
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(oriOverflowMode);
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::COMPLETE);
    timer_.End(AscendTimer::KERNEL_TIMING);
    timer_.FlushDynamicCounts();
}

}  // namespace MegaMoeImpl
#undef TemplateMegaMoeTypeClass
#undef TemplateMegaMoeTypeFunc
#endif
