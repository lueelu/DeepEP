// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

/*!
 * \file mega_moe_wave_a8w8.h
 * \brief Native MX wave for A8W8 and packed ND A4W4 with independent A8W8 shared experts.
 */

#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_WAVE_A8W8_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_WAVE_A8W8_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "shmem.h"
#include "kernel_operator_list_tensor_intf.h"
#include "common/mega_moe_types.hpp"
#include "common/mega_moe_workspace.hpp"
#include "common/mega_moe_a4_mte_schedule.hpp"
#include "common/mega_moe_hybrid_schedule.hpp"
#include "common/mega_moe_utils.hpp"
#include "common/ascend_timer_v2_device.hpp"
#include "common/aiv1_async_events.hpp"
#include "common/mega_moe_exception_dump_policy.hpp"
#include "epilogue/block_epilogue_activation_mx_quant.hpp"
#include "stage/mega_moe_token_quant.hpp"
#include "stage/mega_moe_send_mask.hpp"
#include "stage/mega_moe_workspace_reset.hpp"
#include "stage/mega_moe_shared_expert_input.hpp"
#include "stage/mega_moe_token_dispatch.hpp"
#include "stage/mega_moe_gmm1_a8w8.hpp"
#include "stage/mega_moe_gmm2_a8w8.hpp"
#include "stage/mega_moe_peer_combine.hpp"
#include "stage/mega_moe_unpermute.hpp"
#include "../mc2_common/quantize_functions.hpp"

namespace MegaMoeOptimizedImpl {

using namespace AscendC;

// 预留：XType OutputType TopkWeightsType Weight1Type
#define TemplateMegaMoeA8W8WaveTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode
#define TemplateMegaMoeA8W8WaveTypeFunc XType, OutputType, TopkWeightsType, Weight1Type, QuantMode

template <TemplateMegaMoeA8W8WaveTypeClass>
class MegaMoeA8W8Wave {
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
    using QuantScaleOutType = typename std::conditional<(QuantMode >= E5M2_QUANT), fp8_e8m0_t, float>::type;
    // The transport addresses bytes, whereas CATLASS and the epilogue address logical elements.
    static constexpr bool A4W4 = QuantMode == E2M1_QUANT;
    static constexpr uint32_t A_ELEMS_PER_BYTE = PackedElementTraits<QuantOutType>::ELEMENTS_PER_BYTE;
    static_assert(!A4W4 || PackedElementTraits<Weight1Type>::ELEMENTS_PER_BYTE == 2U);
    using ActivationType = typename std::conditional<A4W4, uint8_t, QuantOutType>::type;
    using SharedType = typename std::conditional<A4W4, fp8_e4m3fn_t, QuantOutType>::type;
    __aicore__ inline MegaMoeA8W8Wave(){};
    __aicore__ inline void SetRmsNorm(GM_ADDR weight, float eps)
    {
        params_.rmsWeight = weight;
        params_.rmsEps = eps;
    }
    __aicore__ inline void Init(GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1,
                                GM_ADDR weight2, GM_ADDR xActiveMask, GM_ADDR weightScales1, GM_ADDR weightScales2,
                                GM_ADDR scales, GM_ADDR sharedWeight1, GM_ADDR sharedWeight2,
                                GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
                                GM_ADDR expertTokenNumsOut, GM_ADDR workspaceGM, MegaMoeOptimizedTilingData* tilingData,
                                GM_ADDR tilingGM, GM_ADDR sharedX = nullptr, GM_ADDR sharedScales = nullptr,
                                GM_ADDR timerGM = nullptr);
    __aicore__ inline void Process();

private:
    void* routedMmad_ = nullptr;
    __aicore__ inline bool UseEp8A4Pipeline() const
    {
        const auto& t = *params_.tilingData;
        return A4W4 && worldSize_ == 8U && moeExpertPerRank_ == 48U && sharedExpertNum_ == 1U &&
               t.topoType == TOPO_TYPE_MTE && !t.variableTokenCounts && t.bs > 0U && t.bs <= 1024U &&
               t.h == 5120U && t.hiddenDim == 4608U && t.topK == 6U &&
               (a4MteSchedule_ == 0U || a4MteSchedule_ == A4_MTE_SHARED_OVERLAP);
    }
    using SendMaskBufferConfig = MegaMoeSendMaskBufferConfig;
    using DispatchBufferConfig = MegaMoeDispatchBufferConfig;
    using CombineBufferConfig = WaveCombineBufferConfig;
    using UnpermuteBufferConfig = MegaMoeUnpermuteBufferConfig;
    __aicore__ inline void InitInputPrepareConfigs();
    __aicore__ inline void InitGmmConfigs(int32_t dispatchFlagSlotsPerExpert);
    __aicore__ inline void InitTokenUnpermuteConfig();
    __aicore__ inline void DispatchBuffInit();
    __aicore__ inline void SendAndQuantBuffInit();

    __aicore__ inline void ProcessSharedExpertGmm1();
    __aicore__ inline void ProcessMoeExpertStages();
    __aicore__ inline void ProcessSharedExpertGmm2();
    __aicore__ inline void ProcessGmmPipeline();
    __aicore__ inline bool UseRowCombine() const
    {
        return A4W4 && (peerRows_ || (a4MteSchedule_ & A4_MTE_FULL_ROWS) != 0U);
    }
    __aicore__ inline bool DeferPeerQuiet() const
    {
        // Uniform on all AIVs, including owners with no queue or no posted rows.
        return A4W4 && peerRows_ && HybridQuietOverlap(*params_.tilingData);
    }
    __aicore__ inline bool IsSameExpertTokenPosition(const ExpertTokenPosition& currentPosition,
                                                     const ExpertTokenPosition& targetPosition) const;
    __aicore__ inline ExpertTokenPosition DispatchNextWave(ExpertTokenPosition& dispatchPosition);
    __aicore__ inline ExpertTokenPosition ProcessGmm1Wave(ExpertTokenPosition& gmm1Cursor,
                                                          ExpertContext& gmm1ExpertContext, GMMAddrInfo& gmm1AddrInfo,
                                                          GmmRuntimeState& runtimeState);
    __aicore__ inline void AdvanceStartBlockIdxForSkippedGmm1(const ExpertTokenPosition& waveBeginPosition,
                                                              const ExpertTokenPosition& waveEndPosition);
    __aicore__ inline void ProcessGmm2Wave(ExpertTokenPosition& gmm2Cursor, const ExpertTokenPosition& waveEndPosition,
                                           ExpertContext& gmm2ExpertContext, GMMAddrInfo& gmm2AddrInfo,
                                           GmmRuntimeState& runtimeState, int32_t& gmm2TileSequence,
                                           ExpertTokenPosition& dispatchPosition, bool& hasPreparedWave,
                                           uint64_t waveId);

    __aicore__ inline UnpermuteBufferConfig InitTokenUnpermuteBuffers();

    __gm__ Mc2MoeContext* mc2Context_{nullptr};
    Params params_{};
    ExpertWeightTensorListAddrs moeWeightTensorListAddrs_{};
    ExpertWeightTensorListAddrs sharedWeightTensorListAddrs_{};
    MoeStageCommonConfig commonConfig_{};
    GmmExecutionConfig gmmExecutionConfig_{};
    BlockWorkspaceContext countWorkspace_{};
    MoeSyncWorkspaceLayout syncWorkspaceLayout_{};
    // 单次 reset 批量元素数（与 syncWorkspaceLayout_ 描述的清零区域配套）。
    int32_t resetBatchElementCount_ = 0;
    // 输入准备各 stage（quant/mask/reset/shared-prepare/unpermute）共用的逐 AIV 任务分工。
    AivJobContext aivJob_{};
    SendMaskConfig sendMaskConfig_;
    QuantProcessConfig quantProcessConfig_;
    TokenDispatchConfig tokenDispatchConfig_;
    // Wave Combine 的逻辑任务分工（block 粒度，AIV1 门控在函数内）。
    AivJobContext waveCombineJob_{};
    TokenUnpermuteConfig tokenUnpermuteConfig_;

    uint32_t k_ = 0;
    uint32_t rankId_ = 0;
    uint32_t worldSize_ = 0;
    uint32_t gmm1TilesPerMGroup_ = 1U;
    uint32_t gmm2TilesPerMGroup_ = 1U;
    uint32_t mGroupsPerWave_ = 1U;
    uint16_t gmm1PingPongIdx_ = 0;
    uint32_t startBlockIdx_ = 0;
    uint32_t blockNum_ = GetBlockNum();
    uint32_t blockAivNum_ = GetBlockNum() * 2;
    uint32_t blockIdx_ = GetBlockIdx() / GetTaskRation();
    uint32_t aivCoreIdx_ = GetBlockIdx();
    uint16_t gmm2PingPongIdx_ = 0;
    // 共享专家相关成员
    uint32_t sharedExpertNum_ = 0;
    uint32_t moeExpertPerRank_ = 0;

    static constexpr bool GMM1_INTERLEAVED = false;

    /*
     * AIV1 上 Dispatch 与 Combine 分阶段复用 UB，进入 Combine 前 Dispatch 的动态 ring 已经排空：
     *   [0, 64 KiB)       Dispatch 的 cumsum 等全流程常驻状态；MoE 流水结束后复用其中最多 36 KiB，
     *                     从 GM 恢复并压紧最多 1024 个专家的 token count；
     *   [64, 160 KiB)     非量化 Combine 的 6 个 BF16 row buffer（H 最大 8 KiB）；
     *                     量化 Combine 使用 2 个 [BF16 row | FP8 data + scale] 槽及共享量化 scratch；
     *   [160, 184 KiB)    空闲；
     *   [184, 187.5 KiB)  GMM2-ready 序号的 GM 搬入与逐 AIC lane 检查区；
     *   [187.5, 200 KiB)  空闲；
     *   [200, 248 KiB)    Combine 共用的 meta-info，共 1536 token * 8 int32；
     *   [248, 256 KiB)    硬件保留，不使用。
     */
    LocalTensor<int32_t> resetTensor_;
    QuantProcessScratch<ActivationType> quantProcessScratch_;
    SharedExpertPrepareScratch<ActivationType> sharedExpertPrepareScratch_;
    SendMaskScratch sendMaskScratch_;
    TokenDispatchScratch<ActivationType> tokenDispatchScratch_;
    WaveCombineScratch waveCombineScratch_;
    uint8_t a4MteSchedule_ = 0U;
    bool peerRows_ = false;
    uint32_t queueMask_ = 0U;
    uint32_t postedPeers_ = 0U;
    CombineBufferConfig peerBuffers_{};
    TokenUnpermuteScratch tokenUnpermuteScratch_;

    // Dispatch flags, GMM2 and the shared output counters all use 256-row groups.
    // Two 256x256 BF16 operands would consume the entire 256 KiB AIV0 UB, leaving
    // no room for route metadata and DeepGEMM scales. Issue GMM1 in 128-row tiles.
    static constexpr uint32_t WAVE_ROWS = L1_TILE_M_256;
    static constexpr uint32_t GMM1_TILE_M = A4W4 ? L1_TILE_M_128 : WAVE_ROWS;
    static constexpr uint32_t EPILOGUE_TILE_M = GMM1_TILE_M;
    static constexpr auto EPILOGUE_UB =
        Detail::BuildActivationMxQuantUbOffsets<bfloat16_t, EPILOGUE_TILE_M, L1_TILE_N, GMM1_INTERLEAVED>();
    static_assert(!A4W4 || EPILOGUE_UB.topkWeightOffsetBytes + EPILOGUE_UB.topkWeightElementCapacity * sizeof(float) +
                                   EPILOGUE_UB.scaleElementCapacity <= 256U * 1024U,
                  "Native FP4 gate/up, routing metadata and E8M0 scales must fit the AIV0 UB");

    using BlockEpilogue =
        BlockEpilogueActivationMxQuant<QuantOutType, bfloat16_t, EPILOGUE_TILE_M, L1_TILE_N, false, GMM1_INTERLEAVED>;
    using SharedBlockEpilogue =
        BlockEpilogueActivationMxQuant<SharedType, bfloat16_t, EPILOGUE_TILE_M, L1_TILE_N, false, GMM1_INTERLEAVED>;
    BlockEpilogue epilogueOp_;
    SharedBlockEpilogue sharedEpilogueOp_;
    OptimizedAscendTimerDevice timer_;
    MegaMoeOptimizedImpl::ExceptionDumpEngine exceptionDump_;
    __gm__ MegaMoeOptimizedImpl::GmmLoopCount* gmmLoopCount_{nullptr};
};

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::InitInputPrepareConfigs()
{
    aivJob_ = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_};
    quantProcessConfig_ = CreateQuantProcessConfig<ActivationType, QuantScaleOutType, false, A_ELEMS_PER_BYTE>(
        k_, params_);
    sendMaskConfig_ = CreateSendMaskConfig(params_, aivCoreIdx_);
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::InitGmmConfigs(
    int32_t dispatchFlagSlotsPerExpert)
{
    gmmExecutionConfig_ = {.blockJob = {.jobIndex = blockIdx_, .totalJobs = blockNum_},
                           .groupedMatmulMode = params_.tilingData->groupedMatmulMode,
                           .isPerExpertWeightTensor = params_.tilingData->isPerExpertWeightTensor,
                           .isSharedPerExpertWeightTensor = params_.tilingData->sharedWeightList};
    countWorkspace_ = {.blockIdx = blockIdx_, .blockNum = params_.tilingData->aicNum};
    syncWorkspaceLayout_ = {.dispatchFlagSlotCountPerExpert = dispatchFlagSlotsPerExpert,
                            .activationFlagSlotCountPerExpert = dispatchFlagSlotsPerExpert};
    waveCombineJob_ = {.jobIndex = blockIdx_, .totalJobs = blockNum_};
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::InitTokenUnpermuteConfig()
{
    uint32_t quantTokenSizeBytes = 0U;

    tokenUnpermuteConfig_ = {.job = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_},
                             .quantTokenSizeBytes = quantTokenSizeBytes,
                             .fullTokenChunkJobCount = params_.tilingData->unpermuteFullTokenChunkCoreCount,
                             .fullTokenChunkConfig = params_.tilingData->unpermuteConfigForFullTokenChunk,
                             .tailTokenChunkConfig = params_.tilingData->unpermuteConfigForTailTokenChunk};
}

// Init：初始化成员并计算地址偏移
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::Init(
    GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2,
    GM_ADDR xActiveMask, GM_ADDR weightScales1, GM_ADDR weightScales2, GM_ADDR scales, GM_ADDR sharedWeight1,
    GM_ADDR sharedWeight2, GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
    GM_ADDR expertTokenNumsOut, GM_ADDR workspaceGM, MegaMoeOptimizedTilingData* tilingData, GM_ADDR tilingGM,
    GM_ADDR sharedX, GM_ADDR sharedScales, GM_ADDR timerGM)
{
    timer_.Init(timerGM);
    k_ = tilingData->h;
    worldSize_ = tilingData->epWorldSize;
    moeExpertPerRank_ = tilingData->moeExpertPerRank;
    sharedExpertNum_ = tilingData->sharedExpertNum;
    if constexpr (A4W4) {
        a4MteSchedule_ = SelectA4MteSchedule(*tilingData);
        if (HybridLeading(*tilingData)) {
            // Reuse the leading-group and shared-activation protocols. The
            // row owner and UDMA queues continue to come from peerRows_.
            a4MteSchedule_ |= A4_MTE_LEADING_DISPATCH | A4_MTE_SHARED_OVERLAP;
        }
    }
    uint32_t gmm1SchedulerWidth = GMM1_INTERLEAVED ? tilingData->hiddenDim : tilingData->hiddenDim / ACTIVATION_N_HALF;
    gmm1TilesPerMGroup_ = Ops::Base::CeilDiv(gmm1SchedulerWidth, static_cast<uint32_t>(L1_TILE_N));
    gmm2TilesPerMGroup_ = Ops::Base::CeilDiv(k_, static_cast<uint32_t>(L1_TILE_N));
    mGroupsPerWave_ = tilingData->mGroupsPerWave == 0U ? 1U : tilingData->mGroupsPerWave;
    mc2Context_ = reinterpret_cast<__gm__ Mc2MoeContext*>(context);
    rankId_ = mc2Context_->epRankId;
    GM_ADDR dumpBase = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[rankId_]);
    for (int i = 0; i < worldSize_; i++) {
        g_winRankAddr_[i] = reinterpret_cast<GM_ADDR>(mc2Context_->epHcclBuffer_[i]) + EXCEPTION_DUMP_REGION_SIZE;
    }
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
    if constexpr (A4W4) {
        params_.workspaceInfo.sharedExpertInputDataPtr = sharedX;
        params_.workspaceInfo.sharedExpertInputScalePtr = sharedScales;
    }
    params_.peermemInfo = PeermemInfo(g_winRankAddr_[rankId_], tilingData, A_ELEMS_PER_BYTE);
    SelectCombineBank(params_.peermemInfo, tilingData, aivCoreIdx_);
    params_.tilingData = tilingData;
    epilogueOp_.Init({.yGmAddr = params_.workspaceInfo.activationQuantDataPtr,
                      .yScaleGmAddr = params_.workspaceInfo.activationQuantScalePtr,
                      .clampLimit = tilingData->clampLimit,
                      .actMode = tilingData->actMode,
                      .actSubMode = tilingData->actSubMode,
                      .activationAlpha = tilingData->activationAlpha,
                      .activationBeta = tilingData->activationBeta,
                      .routeWeightBeforeQuant = A4W4,
                      .deepInferQuant = A4W4});
    commonConfig_ = {.rankId = rankId_,
                     .worldSize = worldSize_,
                     .moeExpertPerRank = moeExpertPerRank_,
                     .sharedExpertNum = sharedExpertNum_,
                     .tokenNum = tilingData->bs,
                     .topK = tilingData->topK,
                     .tokenHiddenDim = k_,
                     .gmm1OutputDim = tilingData->hiddenDim};
    const int64_t maxOutput = static_cast<int64_t>(tilingData->maxOutputSize);
    const int64_t tileM = static_cast<int64_t>(WAVE_ROWS);
    int32_t dispatchFlagSlotsPerExpert = static_cast<int32_t>(Ops::Base::CeilDiv(maxOutput, tileM)) * INT_CACHELINE;
    InitInputPrepareConfigs();
    tokenDispatchConfig_ = CreateTokenDispatchConfig(params_, quantProcessConfig_);
    InitGmmConfigs(dispatchFlagSlotsPerExpert);
    InitTokenUnpermuteConfig();

#if !defined(ASCEND_DEEPEP_DISABLE_MEGA_MOE_EXCEPTION_DUMP)
    gmmLoopCount_ = MegaMoeOptimizedImpl::RegisterMegaMoeExceptionDump(
        exceptionDump_, dumpBase, tilingGM, tilingData, params_.peermemInfo,
        reinterpret_cast<GM_ADDR>(&mc2Context_->epRankId));
#else
    (void)dumpBase;
    (void)tilingGM;
    gmmLoopCount_ = nullptr;
#endif
}

// DispatchBuffInit：申请公共 SendCount 和 Token Dispatch 函数使用的 buffer。
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::DispatchBuffInit()
{
    DispatchBufferConfig bufferConfig{};
    if constexpr (g_coreType == AIC) {
        return;
    }

    tokenDispatchScratch_.revTokenElemCnt = k_ / A_ELEMS_PER_BYTE;
    tokenDispatchScratch_.revScaleElemCnt =
        Ops::Base::CeilDiv(static_cast<int64_t>(k_), static_cast<int64_t>(MXFP_DIVISOR_SIZE)) *
        MXFP_MULTI_BASE_SIZE;  // 输出 token-scale 元素数，紧密排列

    // 与 route batch 无关的固定占用
    uint32_t cumsumInfoTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(worldSize_ * moeExpertPerRank_ * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));
    // compact route 已消除 mask 扫描，只需一份接收 index batch。
    bufferConfig = params_.tilingData->dispatchBufferConfig;
    int32_t routeItemsPerBatch = bufferConfig.routeItemsPerBatch;

    // 按既定顺序落地址。Tensor 保存所有 [expert][source rank] count 的前缀和。
    // Tensor 大小：worldSize_ * moeExpertPerRank_ * sizeof(int32_t)，向上对齐至 32 字节；
    uint32_t cumsumInfoTensorAddr = 0U;
    tokenDispatchScratch_.cumsumInfoTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, cumsumInfoTensorAddr, cumsumInfoTensorSize / sizeof(int32_t));
    // Tensor 用途：接收 compact topkIndex 的当前 batch。
    uint32_t validTopkIndexTensorAddr = cumsumInfoTensorAddr + cumsumInfoTensorSize;
    uint32_t validTopkIndexTensorSize = Ops::Base::CeilAlign(static_cast<int64_t>(routeItemsPerBatch * sizeof(int32_t)),
                                                             static_cast<int64_t>(ALIGN_32));
    tokenDispatchScratch_.validTopkIndexTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, validTopkIndexTensorAddr, validTopkIndexTensorSize / sizeof(int32_t));
    // 路由批次 Tensor 后依次放置 copyTmp 环形缓冲区和 32B metaInfo 环形缓冲区。
    // Tensor 用途：DispatchExpertTokens 中的动态 dispatch 环形缓冲区，配合
    // EVENT_ID0..EVENT_ID(bufferCount-1) 形成软流水；
    // 只记基址：槽视图在热路径由 GetDispatchCopyBuffer 现场构造，
    // Tensor 大小：bufferConfig.bufferCount 块（主线自适应 UB 预算给出的 2~6），
    // 每块 tokenDispatchConfig_.quantTokenScaleAlignBytes；
    // 该值即 Init() 算好的 Align256(token) + Align32(scale) + optional Align32(weight)，与 host
    // CalcDispatchBufferConfig 的 copyBufferBytes 恒相等，故连续 ring 中每个槽位均保持 32B 对齐。
    tokenDispatchScratch_.copyTmpBaseAddr = validTopkIndexTensorAddr + validTopkIndexTensorSize;
    uint32_t copyTmpTotalSize =
        static_cast<uint32_t>(bufferConfig.bufferCount) * tokenDispatchConfig_.quantTokenScaleAlignBytes;
    uint32_t expertTokenNumsOutTensorAddr = tokenDispatchScratch_.copyTmpBaseAddr + copyTmpTotalSize;
    uint32_t expertTokenNumsOutTensorSize = Ops::Base::CeilAlign(
        static_cast<uint64_t>(moeExpertPerRank_ * sizeof(int32_t)), static_cast<uint64_t>(ALIGN_32));
    tokenDispatchScratch_.expertTokenNumsOutTensor = LocalTensor<int32_t>(
        TPosition::VECCALC, expertTokenNumsOutTensorAddr, expertTokenNumsOutTensorSize / sizeof(int32_t));
    // Tensor 用途：IssuePeerTokenCopies 中的 metaInfo 环形缓冲区，逐 token 即时写入 GM；
    // Tensor 大小：bufferCount * 32B，与 copyTmp 槽位和事件编号一一对应。
    uint32_t metaInfoTensorAddr = expertTokenNumsOutTensorAddr + expertTokenNumsOutTensorSize;
    uint32_t metaInfoReserveSize =
        static_cast<uint32_t>(bufferConfig.bufferCount) * static_cast<uint32_t>(INT32_PER_256B) * sizeof(int32_t);
    tokenDispatchScratch_.metaInfoTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, metaInfoTensorAddr, metaInfoReserveSize / sizeof(int32_t));
}

// SendAndQuantBuffInit：申请公共 mask、workspace reset 和 token quant 函数使用的 buffer。
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::SendAndQuantBuffInit()
{
    SendMaskBufferConfig bufferConfig{};
    if constexpr (g_coreType == AIC) {
        return;
    }

    // 与 route batch 无关的固定占用
    uint64_t totalFlagInt32 = static_cast<uint64_t>(params_.workspaceInfo.flagResetElementCount);
    uint32_t resetElementCountPerCore = Ops::Base::CeilDiv(totalFlagInt32, static_cast<uint64_t>(blockAivNum_));
    int32_t resetBatchElementCount = resetElementCountPerCore < static_cast<uint32_t>(DISPATCH_RESET_BATCH)
                                         ? static_cast<int32_t>(resetElementCountPerCore)
                                         : DISPATCH_RESET_BATCH;
    uint32_t resetTensorSize =
        Ops::Base::CeilAlign(static_cast<uint64_t>(resetBatchElementCount), static_cast<uint64_t>(INT32_PER_256B)) *
        sizeof(int32_t);

    uint32_t mxTempTensorSize = 2 * 1024;
    // 单个 xOutTensor 槽位与 dispatch 的 token-scale-weight 通信记录使用相同布局。
    uint32_t xOutTensorSize = quantProcessConfig_.quantTokenScaleAlignBytes;
    uint32_t xInAlignSize = Ops::Base::CeilAlign(k_, static_cast<uint32_t>(ALIGN_128)) * sizeof(bfloat16_t);
    uint32_t expertPerCoreMax = Ops::Base::CeilDiv(worldSize_ * moeExpertPerRank_, blockAivNum_);
    uint32_t sendCntAccSize =
        Ops::Base::CeilAlign(static_cast<int64_t>(expertPerCoreMax * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));

    // 必须与 host SetAdaptiveBufferConfigs 的 quotient/remainder 分核保持一致。
    bufferConfig = aivCoreIdx_ < params_.tilingData->sendMaskCoreCountWithExtraExpert
                       ? params_.tilingData->sendMaskConfigForCoreWithExtraExpert
                       : params_.tilingData->sendMaskConfigForCoreWithoutExtraExpert;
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
    resetTensor_ = LocalTensor<int32_t>(TPosition::VECCALC, resetAddrActual, resetTensorSize / sizeof(int32_t));
    Duplicate<int32_t>(resetTensor_, 0, (resetTensorSize / sizeof(int32_t)));

    uint32_t mxTempTensorAddr = resetAddrActual + resetTensorSize;
    quantProcessScratch_.mxTempTensor =
        LocalTensor<uint16_t>(TPosition::VECCALC, mxTempTensorAddr, mxTempTensorSize / sizeof(uint16_t));

    uint32_t xOutTensorAddr1 = mxTempTensorAddr + mxTempTensorSize;
    quantProcessScratch_.xOutTensor0 =
        LocalTensor<ActivationType>(TPosition::VECCALC, xOutTensorAddr1, xOutTensorSize / sizeof(ActivationType));
    uint32_t xOutTensorAddr2 = xOutTensorAddr1 + xOutTensorSize;
    quantProcessScratch_.xOutTensor1 =
        LocalTensor<ActivationType>(TPosition::VECCALC, xOutTensorAddr2, xOutTensorSize / sizeof(ActivationType));

    uint32_t xInAlignAddr1 = xOutTensorAddr2 + xOutTensorSize;
    quantProcessScratch_.xInTensor0 =
        LocalTensor<bfloat16_t>(TPosition::VECCALC, xInAlignAddr1, xInAlignSize / sizeof(bfloat16_t));
    uint32_t xInAlignAddr2 = xInAlignAddr1 + xInAlignSize;
    quantProcessScratch_.xInTensor1 =
        LocalTensor<bfloat16_t>(TPosition::VECCALC, xInAlignAddr2, xInAlignSize / sizeof(bfloat16_t));

    uint32_t routeRingAddr = xInAlignAddr2 + xInAlignSize;
    if constexpr (A4W4) {
        // Packed input bypasses BF16 quantization. Reuse its scratch for two complete batches.
        uint32_t rows = (routeRingAddr - mxTempTensorAddr) / (DOUBLE_BUFFER * xOutTensorSize);
        quantProcessScratch_.fp8PackRowsPerSlot = rows;
        quantProcessScratch_.fp8PackTensor = LocalTensor<uint8_t>(
            TPosition::VECCALC, mxTempTensorAddr, DOUBLE_BUFFER * rows * xOutTensorSize);
    }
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
    LocalTensor<int16_t> quantScratchSpan(TPosition::VECCALC, mxTempTensorAddr,
                                          (routeRingAddr - mxTempTensorAddr) / sizeof(int16_t));
    Duplicate<int16_t>(quantScratchSpan, 0, static_cast<int32_t>((routeRingAddr - mxTempTensorAddr) / sizeof(int16_t)));
    SyncFuncStatic<AscendC::HardEvent::V_MTE2, SYNC_EVENT_ID2>();
    uint32_t routeRingBytes = static_cast<uint32_t>(bufferConfig.bufferCount) * bufferConfig.bufferBytes;
    sendMaskScratch_.routeRingTensor = LocalTensor<uint8_t>(TPosition::VECCALC, routeRingAddr, routeRingBytes);
    uint32_t sendCntAccAddr = routeRingAddr + routeRingBytes;
    sendMaskScratch_.sendCntAccTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, sendCntAccAddr, sendCntAccSize / sizeof(int32_t));
    if (sharedExpertNum_ > 0U) {
        sharedExpertPrepareScratch_.copyBuffer0 = quantProcessScratch_.xOutTensor0;
        sharedExpertPrepareScratch_.copyBuffer1 = quantProcessScratch_.xOutTensor1;
    }
    resetBatchElementCount_ = resetBatchElementCount;
}

// 可选共享专家流程：依次执行共享专家 GMM1 与 SwiGLU，并在结束后重置 GMM 调度状态。
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessSharedExpertGmm1()
{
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
        .activationBeta = params_.tilingData->activationBeta,
        .deepInferQuant = A4W4};
    sharedEpilogueOp_.Init(epilogueParams);

    ProblemShape problemShape;
    Get<M_VALUE>(problemShape) = commonConfig_.tokenNum;
    Get<N_VALUE>(problemShape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(problemShape) = commonConfig_.tokenHiddenDim;
    GMMAddrInfo gmmAddrInfo{};
    int32_t vecSetSyncCom = 0;
    GmmRuntimeState runtimeState{startBlockIdx_, vecSetSyncCom, gmm1PingPongIdx_};
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        UpdateSharedExpertGmm1GlobalBuffer<SharedType, SharedType, SharedType, QuantScaleOutType, false>(
            commonConfig_, gmmExecutionConfig_, params_.workspaceInfo, sharedWeightTensorListAddrs_, sharedEpilogueOp_,
            gmmAddrInfo, sharedExpertIdx);
        gmmAddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
        timer_.SetSlice(sharedExpertIdx, 0U, commonConfig_.tokenNum);
        RunGmm1A8W8<SharedType, SharedType, QuantScaleOutType, GMM1_TILE_M, EPILOGUE_TILE_M, GMM1_INTERLEAVED,
                    true, true>(gmmExecutionConfig_, params_, sharedEpilogueOp_, gmmAddrInfo, problemShape,
                                sharedExpertIdx * commonConfig_.tokenNum, runtimeState, sharedExpertIdx, nullptr, true);
        timer_.ClearSlice();
    }
    EndSync<GMM1_INTERLEAVED>(runtimeState.vecSetSyncCom, runtimeState.pingpongIdx);
    gmm1PingPongIdx_ = 0;
    startBlockIdx_ = 0;  // 共享专家 GMM1 修改了 startBlockIdx_，重置后供 MoE 专家 GMM1 使用
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessSharedExpertGmm2()
{
    ProblemShape problemShape;
    Get<M_VALUE>(problemShape) = commonConfig_.tokenNum;
    Get<N_VALUE>(problemShape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(problemShape) = commonConfig_.tokenHiddenDim;
    int32_t vecSetSyncCom = 0;
    GmmRuntimeState runtimeState{startBlockIdx_, vecSetSyncCom, gmm2PingPongIdx_};
    GMMAddrInfo gmmAddrInfo{};
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        UpdateSharedExpertGmm2GlobalBuffer<SharedType, SharedType, QuantScaleOutType, WAVE_ROWS>(
            commonConfig_, gmmExecutionConfig_, params_.workspaceInfo, sharedWeightTensorListAddrs_, gmmAddrInfo,
            sharedExpertIdx);
        gmmAddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
        timer_.SetSlice(sharedExpertIdx, 0U, commonConfig_.tokenNum);
        RunGmm2A8W8<SharedType, QuantScaleOutType, GMM1_TILE_M, true, GMM1_INTERLEAVED, true>(
            gmmExecutionConfig_, gmmAddrInfo, problemShape, runtimeState, nullptr, true);
        timer_.ClearSlice();
    }
}

// Wave 模板主流程。
// 在 wave 模板内构造 Unpermute 使用的 UB 视图，并返回当前 AIV 对应的 buffer 配置。
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline typename MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::UnpermuteBufferConfig
MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::InitTokenUnpermuteBuffers()
{
    return CreateTokenUnpermuteBuffers<TopkWeightsType, COMBINE_NO_QUANT>(
        tokenUnpermuteConfig_, commonConfig_.tokenHiddenDim, tokenUnpermuteScratch_);
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline bool MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::IsSameExpertTokenPosition(
    const ExpertTokenPosition& currentPosition, const ExpertTokenPosition& targetPosition) const
{
    return currentPosition.expertIdx == targetPosition.expertIdx &&
           currentPosition.tokenIndexInExpert == targetPosition.tokenIndexInExpert;
}

// 规划并 Dispatch 紧接着的一个完整 WAVE，返回更新后的全局专家位置。
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline ExpertTokenPosition MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::DispatchNextWave(
    ExpertTokenPosition& dispatchPosition)
{
    ExpertTokenRange dispatchRange{dispatchPosition, dispatchPosition};
    ExpertTokenPosition plannedDispatchPosition = dispatchPosition;
    uint32_t dispatchWaveMGroupCount = 0U;
    ExpertTokenRange leading{};
    if constexpr (A4W4) {
        if (IssueA4LeadingGroup(a4MteSchedule_, dispatchPosition.globalTokenIndex, mGroupsPerWave_)) {
            // Give the first ready counter all AIV1 workers. A hot expert may
            // continue at row 256. Empty experts consume no dispatch budget.
            leading = PlanNextExpertTokenRangeInWave<WAVE_ROWS>(
                params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, moeExpertPerRank_, 1U,
                dispatchWaveMGroupCount, plannedDispatchPosition);
            plannedDispatchPosition = leading.end;
            dispatchRange = {leading.end, leading.end};
        }
    }
    while (plannedDispatchPosition.expertIdx < moeExpertPerRank_ && dispatchWaveMGroupCount < mGroupsPerWave_) {
        ExpertTokenRange nextDispatchRange = PlanNextExpertTokenRangeInWave<WAVE_ROWS>(
            params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, moeExpertPerRank_, mGroupsPerWave_,
            dispatchWaveMGroupCount, plannedDispatchPosition);
        plannedDispatchPosition = nextDispatchRange.end;
        dispatchRange.end = nextDispatchRange.end;
    }
    timer_.StartSpan(OptimizedAscendTimer::AIV_DISPATCH);
    if constexpr (A4W4) {
        if (leading.end.globalTokenIndex > leading.begin.globalTokenIndex) {
            DispatchTokenRange<ActivationType, QuantScaleOutType, WAVE_ROWS, false>(
                tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
                g_winRankAddr_, tokenDispatchScratch_, leading);
        }
    }
    DispatchTokenRange<ActivationType, QuantScaleOutType, WAVE_ROWS, false>(
        tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
        g_winRankAddr_, tokenDispatchScratch_, dispatchRange);
    timer_.EndSpan(OptimizedAscendTimer::AIV_DISPATCH);
    // 整 WAVE 的数据和 ready flag 发布完成后，再提交 Dispatch 进度。
    dispatchPosition = plannedDispatchPosition;
    return dispatchPosition;
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::AdvanceStartBlockIdxForSkippedGmm1(
    const ExpertTokenPosition& waveBeginPosition, const ExpertTokenPosition& waveEndPosition)
{
    if (IsSameExpertTokenPosition(waveBeginPosition, waveEndPosition) || gmmExecutionConfig_.blockJob.totalJobs == 0U) {
        return;
    }
    // AIV1 在 GMM1 时段执行 Dispatch，未进入 GMM1 scheduler。补上各 problem 的 tile 数，
    // 使后续 GMM2 与配对 AIC 从相同的 startBlockIdx 开始，不执行任何 GMM1 搬运。
    uint32_t lastExpertIdx =
        waveEndPosition.tokenIndexInExpert != 0U ? waveEndPosition.expertIdx : waveEndPosition.expertIdx - 1U;
    for (uint32_t expertIdx = waveBeginPosition.expertIdx; expertIdx <= lastExpertIdx && expertIdx < moeExpertPerRank_;
         ++expertIdx) {
        uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(params_.workspaceInfo.expertRevTokenNumsPtr,
                                                                     countWorkspace_, moeExpertPerRank_, expertIdx);
        uint32_t partBegin = expertIdx == waveBeginPosition.expertIdx ? waveBeginPosition.tokenIndexInExpert : 0U;
        uint32_t partEnd = (expertIdx == waveEndPosition.expertIdx && waveEndPosition.tokenIndexInExpert != 0U)
                               ? waveEndPosition.tokenIndexInExpert
                               : expertTokenCount;
        if (partEnd <= partBegin) {
            continue;
        }
        uint32_t problemMGroupCount = GetMGroupCountForRows(partEnd - partBegin, GMM1_TILE_M);
        uint32_t problemTileCount = problemMGroupCount * gmm1TilesPerMGroup_;
        startBlockIdx_ = (startBlockIdx_ + problemTileCount) % gmmExecutionConfig_.blockJob.totalJobs;
    }
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline ExpertTokenPosition MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessGmm1Wave(
    ExpertTokenPosition& gmm1Cursor, ExpertContext& gmm1ExpertContext, GMMAddrInfo& gmm1AddrInfo,
    GmmRuntimeState& runtimeState)
{
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            return gmm1Cursor;
        }
    }

    uint32_t processedMGroupCount = 0U;
    while (gmm1Cursor.expertIdx < moeExpertPerRank_ && processedMGroupCount < mGroupsPerWave_) {
        if (gmm1Cursor.tokenIndexInExpert == 0U) {
            uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(
                params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, moeExpertPerRank_, gmm1Cursor.expertIdx);
            UpdateExpertContext(gmm1ExpertContext, gmm1Cursor.expertIdx, expertTokenCount);
        }

        uint64_t expertRowCount = Get<M_VALUE>(gmm1ExpertContext.problemShape);
        if (expertRowCount == 0U || gmm1Cursor.tokenIndexInExpert >= expertRowCount) {
            ++gmm1Cursor.expertIdx;
            gmm1Cursor.tokenIndexInExpert = 0U;
            continue;
        }

        uint32_t remainingMGroupCount = mGroupsPerWave_ - processedMGroupCount;
        uint32_t waveEndTokenIndexInExpert = GetWaveEndRowOffsetInExpert(expertRowCount, gmm1Cursor.tokenIndexInExpert,
                                                                         remainingMGroupCount, WAVE_ROWS);
        uint32_t waveRowCount = waveEndTokenIndexInExpert - gmm1Cursor.tokenIndexInExpert;
        uint32_t problemMGroupCount = GetMGroupCountForRows(waveRowCount, WAVE_ROWS);
        bool skipGmm1Problem = false;
        if constexpr (g_coreType == AIC) {
            uint32_t problemTileCount = GetMGroupCountForRows(waveRowCount, GMM1_TILE_M) * gmm1TilesPerMGroup_;
            skipGmm1Problem = HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob,
                                                           runtimeState.startBlockIdx);
        }
        if (skipGmm1Problem) {
            processedMGroupCount += problemMGroupCount;
            gmm1Cursor.tokenIndexInExpert = waveEndTokenIndexInExpert;
            gmm1Cursor.globalTokenIndex += waveRowCount;
            if (gmm1Cursor.tokenIndexInExpert >= expertRowCount) {
                ++gmm1Cursor.expertIdx;
                gmm1Cursor.tokenIndexInExpert = 0U;
            }
            continue;
        }
        ProblemShape gmm1WaveProblemShape = gmm1ExpertContext.problemShape;
        Get<M_VALUE>(gmm1WaveProblemShape) = waveEndTokenIndexInExpert - gmm1Cursor.tokenIndexInExpert;
        UpdateMoeExpertGmm1GlobalBuffer<ActivationType, Weight1Type, QuantOutType, QuantScaleOutType,
                                        A_ELEMS_PER_BYTE, false>(
            gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, epilogueOp_,
            gmm1AddrInfo, gmm1ExpertContext, gmm1Cursor.tokenIndexInExpert, gmm1TilesPerMGroup_);
        /*
         * 只有该 problem 从第 0 行覆盖到专家尾，后续 Wave 才不会再次读取同一份 GMM1 权重。
         * 热点专家的任一 Wave problem 都为 false，即使本次不足 256 行也保留正常 L2 cache。
         */
        bool isWholeExpert =
            gmm1Cursor.tokenIndexInExpert == 0U && static_cast<uint64_t>(waveEndTokenIndexInExpert) == expertRowCount;
        uint32_t waveTokenStartIndex =
            static_cast<uint32_t>(gmm1ExpertContext.globalTokenStartIndex) + gmm1Cursor.tokenIndexInExpert;
        gmm1AddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
        timer_.SetSlice(gmm1Cursor.expertIdx, gmm1Cursor.tokenIndexInExpert, waveRowCount);
        RunGmm1A8W8<QuantOutType, QuantOutType, QuantScaleOutType, GMM1_TILE_M, EPILOGUE_TILE_M, GMM1_INTERLEAVED,
                    true>(gmmExecutionConfig_, params_, epilogueOp_, gmm1AddrInfo, gmm1WaveProblemShape,
                          waveTokenStartIndex, runtimeState, gmm1Cursor.expertIdx, routedMmad_, isWholeExpert);
        timer_.ClearSlice();

        processedMGroupCount += problemMGroupCount;
        gmm1Cursor.tokenIndexInExpert = waveEndTokenIndexInExpert;
        gmm1Cursor.globalTokenIndex += waveRowCount;
        if (gmm1Cursor.tokenIndexInExpert >= expertRowCount) {
            ++gmm1Cursor.expertIdx;
            gmm1Cursor.tokenIndexInExpert = 0U;
        }
    }
    return gmm1Cursor;
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessGmm2Wave(
    ExpertTokenPosition& gmm2Cursor, const ExpertTokenPosition& waveEndPosition, ExpertContext& gmm2ExpertContext,
    GMMAddrInfo& gmm2AddrInfo, GmmRuntimeState& runtimeState, int32_t& gmm2TileSequence,
    ExpertTokenPosition& dispatchPosition, bool& hasPreparedWave, uint64_t waveId)
{
    uint32_t rowSequence = 0U;
    while (!IsSameExpertTokenPosition(gmm2Cursor, waveEndPosition) && gmm2Cursor.expertIdx < moeExpertPerRank_) {
        if (gmm2Cursor.tokenIndexInExpert == 0U) {
            uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(
                params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, moeExpertPerRank_, gmm2Cursor.expertIdx);
            UpdateExpertContext(gmm2ExpertContext, gmm2Cursor.expertIdx, expertTokenCount);
        }

        uint64_t expertRowCount = Get<M_VALUE>(gmm2ExpertContext.problemShape);
        if (expertRowCount == 0U || gmm2Cursor.tokenIndexInExpert >= expertRowCount) {
            ++gmm2Cursor.expertIdx;
            gmm2Cursor.tokenIndexInExpert = 0U;
            continue;
        }

        uint32_t waveEndTokenIndexInExpert = static_cast<uint32_t>(expertRowCount);
        if (gmm2Cursor.expertIdx == waveEndPosition.expertIdx) {
            waveEndTokenIndexInExpert = waveEndPosition.tokenIndexInExpert;
        }
        uint32_t waveRowCount = waveEndTokenIndexInExpert - gmm2Cursor.tokenIndexInExpert;
        uint32_t problemMGroupCount = GetMGroupCountForRows(waveRowCount, WAVE_ROWS);
        bool skipGmm2Problem = false;
        if constexpr (g_coreType == AIC) {
            uint32_t problemTileCount = problemMGroupCount * gmm2TilesPerMGroup_;
            skipGmm2Problem = HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob,
                                                           runtimeState.startBlockIdx);
        }
        if (skipGmm2Problem) {
            gmm2Cursor.tokenIndexInExpert = waveEndTokenIndexInExpert;
            gmm2Cursor.globalTokenIndex += waveRowCount;
            if (gmm2Cursor.tokenIndexInExpert >= expertRowCount) {
                ++gmm2Cursor.expertIdx;
                gmm2Cursor.tokenIndexInExpert = 0U;
            }
            continue;
        }

        ProblemShape gmm2WaveProblemShape = gmm2ExpertContext.problemShape;
        Get<M_VALUE>(gmm2WaveProblemShape) = waveEndTokenIndexInExpert - gmm2Cursor.tokenIndexInExpert;
        UpdateMoeExpertGmm2GlobalBuffer<Weight1Type, QuantOutType, QuantScaleOutType>(
            gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, gmm2AddrInfo,
            gmm2ExpertContext, gmm2Cursor.tokenIndexInExpert);
        {
            gmm2AddrInfo.gmmToEpilogueFlag =
                reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagGmmToEpiloguePtr) +
                static_cast<uint64_t>(gmmExecutionConfig_.blockJob.jobIndex) * INT_CACHELINE;
        }
        // GMM2 与 GMM1 使用相同保护：只有完整专家 problem 才允许进一步判断是否绕过 L2。
        bool isWholeExpert =
            gmm2Cursor.tokenIndexInExpert == 0U && static_cast<uint64_t>(waveEndTokenIndexInExpert) == expertRowCount;
        int32_t* tileSequence = nullptr;
        {
            tileSequence = &gmm2TileSequence;
        }
        gmm2AddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
        timer_.SetSlice(gmm2Cursor.expertIdx, gmm2Cursor.tokenIndexInExpert, waveRowCount);
        if (UseRowCombine()) {
            // The tile consumer and full-row consumer are mutually exclusive.
            RunGmm2A8W8<QuantOutType, QuantScaleOutType, GMM1_TILE_M, false, GMM1_INTERLEAVED, true, false>(
                gmmExecutionConfig_, gmm2AddrInfo, gmm2WaveProblemShape, runtimeState, routedMmad_, isWholeExpert,
                gmm2Cursor.tokenIndexInExpert, &params_);
            if constexpr (g_coreType == AIC) {
                // Idle AICs already advanced and continued above. Each real producer
                // publishes exactly once after its last N tile has reached GM.
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
                NotifyTokenCombineSliceReady(params_, gmm2Cursor.expertIdx, gmm2Cursor.tokenIndexInExpert);
            } else if (GetSubBlockIdx() == 1U) {
                // All AIV1s dispatched this wave before entering GMM2. Only AIV0
                // owns SwiGLU, so waiting here cannot block the current slice.
                if (peerRows_) {
                    auto* ready = GetTokenCombineReadyCounter(params_, gmm2Cursor.expertIdx, gmm2Cursor.tokenIndexInExpert);
                    const auto required = static_cast<int32_t>(
                        GetTokenCombineProducerCount(commonConfig_, waveCombineJob_, waveRowCount));
                    if (HybridProgress(*params_.tilingData) &&
                        CanPrefetchWave(hasPreparedWave, dispatchPosition.expertIdx, moeExpertPerRank_) &&
                        AscendC::ReadGmByPassDCache(ready) < required) {
                        // Only local MTE slots alias a later Dispatch. UDMA reads
                        // immutable GM rows and is drained once after all waves.
                        if (rowSequence != 0U) {
                            DrainCombineRowBuffers(rowSequence, peerBuffers_.rowBufferCount, peerBuffers_.eventBase);
                        }
                        timer_.ClearSlice();
                        timer_.SetWave(static_cast<int64_t>(waveId + 1U));
                        DispatchNextWave(dispatchPosition);
                        hasPreparedWave = true;
                        timer_.SetWave(static_cast<int64_t>(waveId));
                        timer_.SetSlice(gmm2Cursor.expertIdx, gmm2Cursor.tokenIndexInExpert, waveRowCount);
                    }
                    // Keep every wave cursor and producer count intact. In
                    // BS32 decode the two real peer intervals decide whether
                    // this AIV1 needs to consume the counter at all.
                    const bool deferReady = HybridSkipEmpty(*params_.tilingData);
                    if (!deferReady) WaitFlashSliceReady(ready, required, timer_);
                    postedPeers_ |= SendFlashPeerSlice(
                        commonConfig_, params_, tokenDispatchScratch_.cumsumInfoTensor, waveCombineJob_.jobIndex,
                        queueMask_, gmm2Cursor.expertIdx, static_cast<uint32_t>(gmm2Cursor.globalTokenIndex),
                        waveRowCount, peerBuffers_, waveCombineScratch_, rowSequence, timer_,
                        deferReady ? ready : nullptr, required);
                } else {
                    // EP8/16/32 partition the rows before waiting, so workers
                    // without a row can proceed. Reuse both slots across slices.
                    RunTokenCombineSlice<false>(commonConfig_, waveCombineJob_, params_, gmm2ExpertContext,
                                                gmm2Cursor.tokenIndexInExpert, waveRowCount, timer_,
                                                waveCombineScratch_, &peerBuffers_, &rowSequence);
                }
            }
        } else {
            RunGmm2A8W8<QuantOutType, QuantScaleOutType, GMM1_TILE_M, false, GMM1_INTERLEAVED, true, true>(
                gmmExecutionConfig_, gmm2AddrInfo, gmm2WaveProblemShape, runtimeState, routedMmad_, isWholeExpert,
                gmm2Cursor.tokenIndexInExpert, &params_, tileSequence);
        }
        timer_.ClearSlice();

        gmm2Cursor.tokenIndexInExpert = waveEndTokenIndexInExpert;
        gmm2Cursor.globalTokenIndex += waveRowCount;
        if (gmm2Cursor.tokenIndexInExpert >= expertRowCount) {
            ++gmm2Cursor.expertIdx;
            gmm2Cursor.tokenIndexInExpert = 0U;
        }
    }
    if constexpr (A4W4 && g_coreType == AIV) {
        // Dispatch reuses the MTE events on the next wave. The UDMA source,
        // in contrast, is a distinct GM row valid through the end of this launch.
        if (rowSequence != 0U) {
            DrainCombineRowBuffers(rowSequence, peerBuffers_.rowBufferCount, peerBuffers_.eventBase);
        }
    }
}

/*
 * 按动态 WAVE 边界滚动执行 A8W8 MoE 流水。AIV1 启动时连续准备 W0/W1，稳态消费已准备 WAVE 的同时
 * Dispatch 下一 WAVE，始终保持一轮 lookahead。每次先规划完整 WAVE 的 [begin, end) 范围，再通过统一的
 * DispatchTokenRange 执行搬运和 ready 发布；GMM1、Activation、GMM2 与 Combine 复用同一 WAVE 终点。
 */
template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessMoeExpertStages()
{
    // GMM1/GMM2 交错流水只记录一次阶段入口，各 Wave 完成轮次由独立计数记录。
    exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::MOE_GMM1_ACTIVATION);
    uint64_t gmm1Count = 0U;
    uint64_t gmm2Count = 0U;
    tokenDispatchScratch_.expertRevNumsGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.expertRevTokenNumsPtr));
    DispatchBuffInit();
    if constexpr (A4W4) {
        // EP8/E448 has the largest local count table. With at most 1024
        // route indices, six FP4 records and their metadata fit below 64 KiB.
        constexpr uint32_t recordBytes = MakeMxDispatchRecord(5120U, 2U).quantTokenScaleAlignBytes;
        constexpr uint32_t dispatchEnd = (448U + 56U + 1024U) * sizeof(int32_t) +
            Aiv1AsyncEvents::DispatchSlots * (recordBytes + META_INFO_SIZE * sizeof(int32_t));
        static_assert(dispatchEnd <= WAVE_COMBINE_UB_BASE);
        static_assert(WAVE_COMBINE_UB_BASE + Aiv1AsyncEvents::CombineSlots * 5120U * sizeof(bfloat16_t) <=
                      WAVE_COMBINE_UB_LIMIT);
        // AIC and AIV must choose the same completion protocol from tiling alone.
        // An unavailable QP on AIV1 only changes the transport of that peer.
        peerRows_ = UseFlashPeerRows(*params_.tilingData, waveCombineJob_.totalJobs);
        if constexpr (g_coreType == AIV) {
            if (UseRowCombine() && GetSubBlockIdx() == 1U) {
                if (peerRows_) {
                    queueMask_ = FlashPeerQueueMask(rankId_, params_.tilingData->dispatchRanksPerNode,
                                                    waveCombineJob_.jobIndex);
                }
                peerBuffers_ = InitWaveCombineBuffers<false, Aiv1AsyncEvents::CombineSlots>(
                    commonConfig_, waveCombineScratch_);
                peerBuffers_.eventBase = Aiv1AsyncEvents::CombineBase;
            }
        }
    }

    PrepareMoeExpertTokenCountTable(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
    if constexpr (g_coreType == AIC) {
        // count 表是阶段级依赖；AIV0 在下方进入其逐专家准备前等待，AIV1 是表的生产者。
        WaitForMoeExpertTokenCountReady(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, countWorkspace_, 0U);
    }

    GMMAddrInfo gmm1AddrInfo{};
    GMMAddrInfo gmm2AddrInfo{};
    gmm2AddrInfo.a4TileEvents = UseEp8A4Pipeline() && !UseRowCombine();
    if (gmm2AddrInfo.a4TileEvents) A4Gmm2Completion::Init();
    GMMAddrInfo combineAddrInfo{};
    ExpertContext gmm1ExpertContext = CreateExpertContext(commonConfig_);
    ExpertContext gmm2ExpertContext = CreateExpertContext(commonConfig_);
    ExpertContext combineExpertContext = CreateExpertContext(commonConfig_);
    int32_t vecSetSyncCom = 0;
    int32_t gmm2TileSequence = 0;
    GmmRuntimeState gmm1RuntimeState{startBlockIdx_, vecSetSyncCom, gmm1PingPongIdx_};

    ExpertTokenPosition waveBeginPosition{};
    ExpertTokenPosition dispatchPosition{};
    ExpertTokenPosition gmm1Cursor{};
    ExpertTokenPosition gmm2Cursor{};
    bool hasPreparedWave = false;
    uint32_t combineBeginExpertIndex = 0U;

    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) {
            WaitForMoeExpertTokenCountReady(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, countWorkspace_, 0U);
        }
    }

    while (waveBeginPosition.expertIdx < moeExpertPerRank_) {
        timer_.SetWave(static_cast<int64_t>(gmm1Count));
        const uint32_t waveStartBlockIndex = startBlockIdx_;
        ExpertTokenPosition waveEndPosition =
            ProcessGmm1Wave(gmm1Cursor, gmm1ExpertContext, gmm1AddrInfo, gmm1RuntimeState);
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U) {
                waveEndPosition = hasPreparedWave ? dispatchPosition : DispatchNextWave(dispatchPosition);
                // In progress mode, decide whether to pull the next wave at
                // the first unfinished return. Never defer the current input.
                if (waveEndPosition.expertIdx < moeExpertPerRank_ && !(peerRows_ && HybridProgress(*params_.tilingData))) {
                    timer_.SetWave(static_cast<int64_t>(gmm1Count + 1U));
                    DispatchNextWave(dispatchPosition);
                    hasPreparedWave = true;
                } else {
                    hasPreparedWave = false;
                }
                {
                    AdvanceStartBlockIdxForSkippedGmm1(waveBeginPosition, waveEndPosition);
                }
            }
        }
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM1, ++gmm1Count);
        const uint32_t gmm1EndBlockIndex = startBlockIdx_;

        GmmRuntimeState gmm2RuntimeState{startBlockIdx_, vecSetSyncCom, gmm2PingPongIdx_};
        timer_.SetWave(static_cast<int64_t>(gmm2Count));
        ProcessGmm2Wave(gmm2Cursor, waveEndPosition, gmm2ExpertContext, gmm2AddrInfo, gmm2RuntimeState,
                        gmm2TileSequence, dispatchPosition, hasPreparedWave, gmm2Count);
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);

        const bool hasNextWave = waveEndPosition.expertIdx < moeExpertPerRank_;
        const bool fixedRoleResonance =
            startBlockIdx_ == waveStartBlockIndex && gmm1EndBlockIndex != waveStartBlockIndex;
        if (hasNextWave && fixedRoleResonance) {
            startBlockIdx_ = gmm1EndBlockIndex;
        }

        waveBeginPosition = waveEndPosition;
    }

    {
        EndSync<GMM1_INTERLEAVED>(vecSetSyncCom, gmm1PingPongIdx_);
    }
    if (gmm2AddrInfo.a4TileEvents) A4Gmm2Completion::Drain();
    gmm1PingPongIdx_ = 0;
    timer_.SetWave(OptimizedAscendTimer::NO_WAVE);
    if constexpr (A4W4 && g_coreType == AIV) {
        if (!DeferPeerQuiet() && postedPeers_ != 0U)
            QuietFlashPeerQueues(waveCombineJob_.jobIndex, postedPeers_, timer_);
    }
    ExportCompactExpertTokenCounts(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::ProcessGmmPipeline()
{
    const bool overlapShared = A4W4 && (a4MteSchedule_ & A4_MTE_SHARED_OVERLAP) != 0U;
    if (sharedExpertNum_ > 0 && !overlapShared) {
        exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::SHARED_EXPERT_GMM1);
        ProcessSharedExpertGmm1();
    }

    // 等待所有 rank 完成本轮输入准备，再读取远端 dispatch 数据。
    exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::CROSS_RANK_SYNC_INPUT);
    if constexpr (g_coreType == AIV) timer_.Start(OptimizedAscendTimer::AIV_INPUT_CROSS_RANK_SYNC);
    CrossRankSyncInWorldSize(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, aivJob_);
    if constexpr (g_coreType == AIV) timer_.End(OptimizedAscendTimer::AIV_INPUT_CROSS_RANK_SYNC);

    if (overlapShared) {
        // All AIVs have completed the input handshake. Start the AIC/AIV0
        // pair together, then let AIV1 publish counts and dispatch immediately.
        SyncAll<false>();
        if (GetSubBlockIdx() == 0U) {
            exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::SHARED_EXPERT_GMM1);
            ProcessSharedExpertGmm1();
            if constexpr (g_coreType == AIV) {
                // The old input barrier also drained these stores. Publish
                // after MTE3 on every AIV0, even when its tile set was empty.
                PipeBarrier<PIPE_ALL>();
                SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID0>();
                auto* done = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagSharedActivationDonePtr);
                WriteGmByPassDCache(done + blockIdx_ * INT_CACHELINE, 1);
            }
        }
    }

    // Dispatch、GMM1、SwiGLU、GMM2 与 Combine 使用同一 wave 边界滚动推进。
    if constexpr (A4W4 && g_coreType == AIC) {
        if (UseEp8A4Pipeline()) {
            // Both FP4 projections share the same L1/L0 slots and event IDs.
            // Update N/K on each projection and drain once before shared FP8.
            using Config = GmmKernel::Config<false, QuantOutType, QuantOutType, bfloat16_t,
                                             QuantScaleOutType, QuantScaleOutType, false, false,
                                             GMM1_INTERLEAVED, true>;
            GmmKernel::BlockMmadContext<typename Config::BlockMmad> routed;
            routedMmad_ = &routed;
            ProcessMoeExpertStages();
            routedMmad_ = nullptr;
        } else {
            ProcessMoeExpertStages();
        }
    } else {
        ProcessMoeExpertStages();
    }

    if constexpr (g_coreType == AIV) {
        // Always retire local UB users before reuse. Only the remote reads
        // of immutable routed GMM2 rows can outlive this point.
        PipeBarrier<PIPE_ALL>();
        if (!DeferPeerQuiet()) SyncAll<true>();
    }

    if (sharedExpertNum_ > 0) {
        exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::SHARED_EXPERT_GMM2);
        if constexpr (g_coreType == AIC) {
            // An empty routed wave gives no ordering between different
            // AIC/AIV0 pairs. All K slices must be visible to each consumer.
            if (overlapShared) {
                WaitForAllCoreFlags(params_.workspaceInfo.flagSharedActivationDonePtr, blockNum_);
            }
        }
        ProcessSharedExpertGmm2();
    }
}

template <TemplateMegaMoeA8W8WaveTypeClass>
__aicore__ inline void MegaMoeA8W8Wave<TemplateMegaMoeA8W8WaveTypeFunc>::Process()
{
    // 保存入口时的溢出模式，并初始化输入准备阶段使用的 UB。
    timer_.Start(OptimizedAscendTimer::KERNEL_TIMING);
    int64_t oriOverflowMode = GetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>();
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(0);
    if constexpr (g_coreType == AIV) timer_.Start(OptimizedAscendTimer::AIV_INPUT_BUFFER_INIT);
    SendAndQuantBuffInit();
    if constexpr (g_coreType == AIV) {
        timer_.End(OptimizedAscendTimer::AIV_INPUT_BUFFER_INIT);
        timer_.Start(OptimizedAscendTimer::AIV_QUANT);
    }

    // 阶段 1：AIV 完成本卡输入量化、路由 mask 推送和 flag 清零。
    exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::INPUT_PREPARE);
    QuantizeLocalTokens<QuantMode, QuantOutType, ActivationType, TopkWeightsType, false>(
        aivJob_, commonConfig_, params_, quantProcessConfig_, quantProcessScratch_);
    if constexpr (g_coreType == AIV) {
        timer_.End(OptimizedAscendTimer::AIV_QUANT);
        timer_.Start(OptimizedAscendTimer::AIV_ROUTE_MASK);
    }
    GatherAndSendExpertCompactRoutes(aivJob_, commonConfig_, params_, g_winRankAddr_, sendMaskConfig_,
                                     sendMaskScratch_);
    if constexpr (g_coreType == AIV) {
        timer_.End(OptimizedAscendTimer::AIV_ROUTE_MASK);
        timer_.Start(OptimizedAscendTimer::AIV_RESET);
    }
    ResetSyncStatus<false>(aivJob_, params_, resetBatchElementCount_, resetTensor_);
    if constexpr (g_coreType == AIV) timer_.End(OptimizedAscendTimer::AIV_RESET);
    if (!A4W4 && sharedExpertNum_ > 0) {
        // 可选：为共享专家拆分连续布局的输入数据与 scale。
        PrepareSharedExpertInput<ActivationType, QuantScaleOutType, 1U>(
            aivJob_, commonConfig_, params_, quantProcessConfig_, sharedExpertPrepareScratch_);
    } else {
        if constexpr (g_coreType == AIV) {
            PipeBarrier<PIPE_ALL>();
        }
    }
    if constexpr (g_coreType == AIC) timer_.Start(OptimizedAscendTimer::AIC_WAIT_INPUT_PREP);
    SyncAll<false>();  // AIC 等待 AIV 完成输入准备与 flag 清零后再进入计算
    if constexpr (g_coreType == AIC) timer_.End(OptimizedAscendTimer::AIC_WAIT_INPUT_PREP);

    ProcessGmmPipeline();

    // 阶段 3：等待所有 rank 的 Combine 发送完成，再执行本卡 Unpermute。
    if constexpr (g_coreType == AIV) {
        exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::CROSS_RANK_SYNC_OUTPUT);
        const bool traceReduce = timer_.Enabled() && params_.tilingData->earlyReduce != 0U;
        if (traceReduce) timer_.Start(OptimizedAscendTimer::AIV_EARLY_REDUCE);
        const auto completed = ReduceReadyPrefix(tokenUnpermuteConfig_, commonConfig_, params_);
        if (traceReduce) timer_.End(OptimizedAscendTimer::AIV_EARLY_REDUCE, completed.count);
        if (DeferPeerQuiet()) {
            // Only sentinel-checked work may run while writes are outstanding.
            // The original AIV1 owns both QPs. Output epoch senders are mapped
            // differently, so every AIV rendezvous must follow all owner quiets.
            if (postedPeers_ != 0U)
                QuietFlashPeerQueues(waveCombineJob_.jobIndex, postedPeers_, timer_);
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
        }
        timer_.Start(OptimizedAscendTimer::AIV_FINAL_CROSS_RANK_WAIT);
        CrossRankSyncInWorldSize(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, aivJob_);
        timer_.End(OptimizedAscendTimer::AIV_FINAL_CROSS_RANK_WAIT);
        exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::UNPERMUTE);
        timer_.Start(OptimizedAscendTimer::AIV_UNPERMUTE);
        UnpermuteBufferConfig unpermuteBufferConfig = InitTokenUnpermuteBuffers();
        UnpermuteTokens<COMBINE_NO_QUANT, TopkWeightsType, false, WAVE_ROWS>(
            tokenUnpermuteConfig_, commonConfig_, params_, tokenUnpermuteScratch_, unpermuteBufferConfig, completed);
        timer_.End(OptimizedAscendTimer::AIV_UNPERMUTE);
        if (traceReduce) timer_.Start(OptimizedAscendTimer::AIV_COMBINE_RECYCLE);
        RecycleCombineRows(tokenUnpermuteConfig_, commonConfig_, params_);
        if (traceReduce) timer_.End(OptimizedAscendTimer::AIV_COMBINE_RECYCLE);
    }
    // 恢复入口时保存的溢出模式。
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(oriOverflowMode);
    exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::COMPLETE);
    timer_.End(OptimizedAscendTimer::KERNEL_TIMING);
    timer_.FlushDynamicCounts();
}

#undef TemplateMegaMoeA8W8WaveTypeClass
#undef TemplateMegaMoeA8W8WaveTypeFunc

}  // namespace MegaMoeOptimizedImpl
#endif
