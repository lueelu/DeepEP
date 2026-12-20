// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

/*!
 * \file mega_moe_arch35.h
 * \brief MegaMoE 公共流水：输入准备 → 共享/路由专家计算 → 输出聚合。
 */

#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_ARCH35_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_ARCH35_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator_list_tensor_intf.h"
#include "common/mega_moe_types.hpp"
#include "common/mega_moe_aiv1_ub_layout.hpp"
#include "common/mega_moe_workspace.hpp"
#include "common/mega_moe_utils.hpp"
#include "common/ascend_timer_v2_device.hpp"
#include "common/mega_moe_exception_dump_policy.hpp"
#include "epilogue/block_epilogue_activation_mx_quant.hpp"
#include "stage/mega_moe_token_quant.hpp"
#include "stage/mega_moe_send_mask.hpp"
#include "stage/mega_moe_workspace_reset.hpp"
#include "stage/mega_moe_shared_expert_input.hpp"
#include "stage/mega_moe_token_dispatch.hpp"
#include "stage/mega_moe_gmm1_activation.hpp"
#include "stage/mega_moe_gmm2_combine.hpp"
#include "stage/mega_moe_unpermute.hpp"
#include "../mc2_common/quantize_functions.hpp"

namespace MegaMoeOptimizedImpl {

using namespace AscendC;

// 预留：XType OutputType TopkWeightsType Weight1Type
#define TemplateMegaMoeTypeClass \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode
#define TemplateMegaMoeTypeFunc XType, OutputType, TopkWeightsType, Weight1Type, QuantMode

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
    __aicore__ inline void SetComputeReplay(bool enabled)
    {
        computeReplay_ = enabled;
    }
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
                                GM_ADDR tilingGM, GM_ADDR timerGM = nullptr);

private:
    using SendMaskBufferConfig = MegaMoeSendMaskBufferConfig;
    using UnpermuteBufferConfig = MegaMoeUnpermuteBufferConfig;

    __aicore__ inline void InitInputPrepareConfigs();
    __aicore__ inline void InitSyncWorkspaceConfigs(int32_t dispatchFlagSlotsPerExpert,
                                                    int32_t activationFlagSlotsPerExpert);
    __aicore__ inline void InitGmmConfigs();
    __aicore__ inline void InitTokenUnpermuteConfig();

protected:
    bool computeReplay_ = false;
    bool ep8Prefill_ = false;
    uint32_t sharedDownStart_ = 0U;
    bool peerExport_ = false;
    bool dualQuiet_ = false;
    uint32_t observedProducers_ = 0U;
    __aicore__ inline void SendAndQuantBuffInit();
    __aicore__ inline void DispatchBuffInit();
    __aicore__ inline void InitQuantTokenBufferConfig();
    __aicore__ inline UnpermuteBufferConfig InitTokenUnpermuteBuffers();
    __aicore__ inline void ProcessInputPreparationStage();
    __aicore__ inline bool ReuseSharedInput() const
    {
        if (ep8Prefill_) return true;
        return ENABLE_A8W4 && params_.inputScaleGmAddr != nullptr && sharedExpertNum_ == 1U &&
               commonConfig_.worldSize == 64U && UseFlashA8W4Wave(*params_.tilingData);
    }
    __aicore__ inline void WaitForLocalInput();
    __aicore__ inline void ProcessInputRouteHandshake();
    __aicore__ inline void ProcessOutputStage();
    template <bool SourceGmm1Fused, typename WaveKernel>
    __aicore__ inline void RunGmm2CombineForExpert(const ExpertContext& expertContext, const ExpertSlice& slice,
                                                   GMMAddrInfo& gmmAddrInfo, uint32_t& startBlockIdx,
                                                   WaveKernel& gmm2WaveContext, bool reverseBlocks = true);

    __aicore__ inline void PrepareGmmExpertContext(ExpertContext& expertContext, uint32_t expertIdx);
    __aicore__ inline void ProcessSharedExpertGmm1(int32_t& gmm1TileReadySequence);
    __aicore__ inline void ProcessSharedExpertGmm2();

    __aicore__ inline void InitSharedActivation(ProblemShape& shape);
    __aicore__ inline void ProcessSharedExpertTail();
    struct SharedActivationCursor {
        uint32_t expert = 0U;
        uint32_t nextTile = 0U;
        uint32_t tileCount = 0U;
        bool sharedStorePending = false;
        bool nextRoutedCompletionCoversShared = false;
        uint32_t confirmed = 0U;
        bool gmm1Ready = false;
        bool done = false;
    };
    __aicore__ inline bool TryRunSharedExpertActivation(SharedActivationCursor& cursor, bool laterActivation = false);
    // Flags remain set until the next launch. Probe independent
    // producer lines in groups, resuming only at unconfirmed lines.
    __aicore__ inline bool SharedLinesReady(__gm__ int32_t* flags, uint32_t& confirmed)
    {
        while (confirmed + 4U <= blockNum_) {
            auto* base = flags + confirmed * INT_CACHELINE;
            const int32_t a = ReadGmByPassDCache(base);
            const int32_t b = ReadGmByPassDCache(base + INT_CACHELINE);
            const int32_t c = ReadGmByPassDCache(base + 2U * INT_CACHELINE);
            const int32_t d = ReadGmByPassDCache(base + 3U * INT_CACHELINE);
            if (a < 1 || b < 1 || c < 1 || d < 1) return false;
            confirmed += 4U;
        }
        while (confirmed < blockNum_) {
            if (ReadGmByPassDCache(flags + confirmed * INT_CACHELINE) < 1) return false;
            ++confirmed;
        }
        return true;
    }
    __aicore__ inline void PublishSharedStore(SharedActivationCursor& cursor)
    {
        WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagSharedActivationDonePtr) +
                                blockIdx_ * INT_CACHELINE, 1);
        cursor.done = true;
        cursor.sharedStorePending = false;
    }
    template <typename Derived>
    __aicore__ inline void ProcessWave(Derived& derived);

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
    TokenDispatchConfig tokenDispatchConfig_;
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
    // 输入策略在 Init 固定；真正的数据 ready 由 GM flag / 跨核事件保证。
    uint32_t sharedExpertNum_ = 0;
    InputPreparationMode inputMode_ = InputPreparationMode::AllAivRankBarrier;
    uint32_t moeExpertPerRank_ = 0;
    uint32_t mGroupsPerWave_ = 1U;

    static constexpr uint32_t A_ELEMS_PER_BYTE = PackedElementTraits<QuantOutType>::ELEMENTS_PER_BYTE;
    static constexpr uint32_t B_ELEMS_PER_BYTE = PackedElementTraits<Weight1Type>::ELEMENTS_PER_BYTE;
    // W4A8：FP8 activation + FP4 weight；AIV0 将权重转为 FP8，供 AIC MMAD 消费。
    static constexpr bool ENABLE_A8W4 =
        Std::IsSame<Weight1Type, fp4x2_e2m1_t>::value && Std::IsSame<QuantOutType, fp8_e4m3fn_t>::value;
    static_assert(ENABLE_A8W4, "This orchestration base is W4A8 only; A8W8 has its own implementation");
    using SharedWeightType = __fp8e4m3;  // 共享专家独立使用原生FP8，不继承路由FP4存储类型。
    static constexpr uint32_t GMM1_TILE_M = L1_TILE_M_256;
    // 只缩小激活私有工作区，不改变GMM tile或ready计数粒度。
    static constexpr uint32_t EPILOGUE_TILE_M = Aiv1ResidentUbLayout::ActivationRows;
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

    using BlockEpilogue =
        BlockEpilogueActivationMxQuant<ActivationQuantOutType, bfloat16_t, EPILOGUE_TILE_M, L1_TILE_N, false>;
    // 共享与路由激活串行复用同一激活区，不能覆盖常驻通信槽。
    using SharedBlockEpilogue = BlockEpilogue;
    static constexpr auto ACTIVATION_UB =
        Detail::BuildActivationMxQuantUbOffsets<bfloat16_t, EPILOGUE_TILE_M, L1_TILE_N, false>();
    static_assert(ACTIVATION_UB.secondInputOffsetBytes + ACTIVATION_UB.firstInputElementCapacity * sizeof(bfloat16_t) <=
                  Aiv1ResidentUbLayout::ActivationBytes);
    static_assert(ACTIVATION_UB.reciprocalScaleOffsetBytes + ACTIVATION_UB.scaleElementCapacity * sizeof(uint16_t) <=
                  Aiv1ResidentUbLayout::ActivationBytes);
    BlockEpilogue epilogueOp_;
    SharedBlockEpilogue sharedEpilogueOp_;
    TokenDispatchScratch<ActivationType> tokenDispatchScratch_;
    WaveCombineScratch waveCombineScratch_;
    WaveCombineBufferConfig waveCombineBuffers_{};
    TokenUnpermuteScratch tokenUnpermuteScratch_;
    MegaMoeOptimizedImpl::ExceptionDumpEngine exceptionDump_;
    OptimizedAscendTimerDevice timer_;
    __gm__ MegaMoeOptimizedImpl::GmmLoopCount* gmmLoopCount_{nullptr};
};

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitInputPrepareConfigs()
{
    aivJob_ = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_};
    quantProcessConfig_ =
        CreateQuantProcessConfig<ActivationType, QuantScaleOutType, false, A_ELEMS_PER_BYTE>(k_, params_);
    sendMaskConfig_ =
        CreateSendMaskConfig(params_, inputMode_ == InputPreparationMode::Aiv1RouteOverlap ? blockIdx_ : aivCoreIdx_);
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitSyncWorkspaceConfigs(int32_t dispatchFlagSlotsPerExpert,
                                                                                  int32_t activationFlagSlotsPerExpert)
{
    countWorkspace_ = {.blockIdx = blockIdx_, .blockNum = params_.tilingData->aicNum};
    syncWorkspaceLayout_ = {.dispatchFlagSlotCountPerExpert = dispatchFlagSlotsPerExpert,
                            .activationFlagSlotCountPerExpert = activationFlagSlotsPerExpert};
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitGmmConfigs()
{
    gmmExecutionConfig_ = {.blockJob = {.jobIndex = blockIdx_, .totalJobs = blockNum_},
                           .groupedMatmulMode = params_.tilingData->groupedMatmulMode,
                           .isPerExpertWeightTensor = params_.tilingData->isPerExpertWeightTensor,
                           .isSharedPerExpertWeightTensor = params_.tilingData->sharedWeightList};
    waveCombineJob_ = {.jobIndex = blockIdx_, .totalJobs = blockNum_};
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitTokenUnpermuteConfig()
{
    tokenUnpermuteConfig_ = {.job = {.jobIndex = aivCoreIdx_, .totalJobs = blockAivNum_},
                             .quantTokenSizeBytes = quantTokenBufferConfig_.quantTokenSizeBytes,
                             .fullTokenChunkJobCount = params_.tilingData->unpermuteFullTokenChunkCoreCount,
                             .fullTokenChunkConfig = params_.tilingData->unpermuteConfigForFullTokenChunk,
                             .tailTokenChunkConfig = params_.tilingData->unpermuteConfigForTailTokenChunk};
}

// Init：初始化 & 偏移计算
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::Init(
    GM_ADDR context, GM_ADDR x, GM_ADDR topkIds, GM_ADDR topkWeights, GM_ADDR weight1, GM_ADDR weight2,
    GM_ADDR xActiveMask, GM_ADDR weightScales1, GM_ADDR weightScales2, GM_ADDR scales, GM_ADDR sharedWeight1,
    GM_ADDR sharedWeight2, GM_ADDR sharedWeightScales1, GM_ADDR sharedWeightScales2, GM_ADDR yOut,
    GM_ADDR expertTokenNumsOut, GM_ADDR workspaceGM, MegaMoeOptimizedTilingData* tilingData, GM_ADDR tilingGM,
    GM_ADDR timerGM)
{
    timer_.Init(timerGM);
    k_ = tilingData->h;
    worldSize_ = tilingData->epWorldSize;
    moeExpertPerRank_ = tilingData->moeExpertPerRank;
    sharedExpertNum_ = tilingData->sharedExpertNum;
    inputMode_ = SelectInputPreparationMode(ENABLE_A8W4, MegaMoeCountEpoch::RouteSharedExperts(*tilingData), tilingData->bs,
                                            tilingData->variableTokenCounts != 0U);
    mGroupsPerWave_ = tilingData->mGroupsPerWave;
    gmm2PingPongIdx_ = 0;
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
                      .routeWeightBeforeQuant = tilingData->topkWeightsPrefetch != 0U,
                      .deepInferQuant = tilingData->topkWeightsPrefetch != 0U});
    commonConfig_ = {.rankId = rankId_,
                     .worldSize = worldSize_,
                     .moeExpertPerRank = moeExpertPerRank_,
                     .sharedExpertNum = sharedExpertNum_,
                     .tokenNum = tilingData->bs,
                     .topK = tilingData->topK,
                     .tokenHiddenDim = k_,
                     .gmm1OutputDim = tilingData->hiddenDim};
    const int64_t maxOutput = static_cast<int64_t>(tilingData->maxOutputSize);
    const int64_t tileM = static_cast<int64_t>(GMM1_TILE_M);
    int32_t dispatchFlagSlotsPerExpert = static_cast<int32_t>(Ops::Base::CeilDiv(maxOutput, tileM)) * INT_CACHELINE;
    int32_t activationFlagSlotsPerExpert =
        static_cast<int32_t>(Ops::Base::CeilDiv(maxOutput, static_cast<int64_t>(L1_TILE_M_256))) * INT_CACHELINE;
    InitInputPrepareConfigs();
    tokenDispatchConfig_ = CreateTokenDispatchConfig(params_, quantProcessConfig_);
    InitSyncWorkspaceConfigs(dispatchFlagSlotsPerExpert, activationFlagSlotsPerExpert);
    InitGmmConfigs();
    InitQuantTokenBufferConfig();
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

// 普通模板 Token Dispatch 使用的 UB/GM 视图。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::DispatchBuffInit()
{
    const TokenDispatchConfig& context = tokenDispatchConfig_;
    TokenDispatchScratch<ActivationType>& scratch = tokenDispatchScratch_;
    scratch.expertRevNumsGlobalTensor.SetGlobalBuffer(
        reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.expertRevTokenNumsPtr));
    if constexpr (g_coreType == AIC) {
        return;
    }
    if (GetSubBlockIdx() != 1U) {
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
    if constexpr (ENABLE_A8W4) {
        scratch.cumsumInfoGlobalTensor.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.cumsumInfoPtr +
                                              static_cast<uint64_t>(cumsumInfoTensorSize) * countWorkspace_.blockIdx));
    }

    const uint32_t combineSlots = Aiv1AsyncEvents::CombineSlots;
    const auto resident = MakeAiv1ResidentUbLayout(
        commonConfig_.tokenHiddenDim, commonConfig_.worldSize, commonConfig_.moeExpertPerRank,
        bufferConfig.routeItemsPerBatch, bufferConfig.bufferCount, context.quantTokenScaleAlignBytes, combineSlots,
        A_ELEMS_PER_BYTE, params_.tilingData->topkWeightsPrefetch != 0);
    uint32_t cumsumInfoTensorAddr = static_cast<uint32_t>(resident.dispatchBase);
    scratch.cumsumInfoTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, cumsumInfoTensorAddr, cumsumInfoTensorSize / sizeof(int32_t));
    // compact route 已消除 mask 扫描，只保留一份接收 index batch。
    uint32_t validTopkIndexTensorAddr = static_cast<uint32_t>(resident.routeIndicesBase);
    uint32_t validTopkIndexTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(bufferConfig.routeItemsPerBatch * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));
    scratch.validTopkIndexTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, validTopkIndexTensorAddr, validTopkIndexTensorSize / sizeof(int32_t));
    scratch.copyTmpBaseAddr = static_cast<uint32_t>(resident.dispatchCopyBase);
    uint32_t expertTokenNumsOutTensorAddr = static_cast<uint32_t>(resident.expertCountsBase);
    uint32_t expertTokenNumsOutTensorSize = Ops::Base::CeilAlign(
        static_cast<int64_t>(commonConfig_.moeExpertPerRank * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));
    scratch.expertTokenNumsOutTensor = LocalTensor<int32_t>(TPosition::VECCALC, expertTokenNumsOutTensorAddr,
                                                            expertTokenNumsOutTensorSize / sizeof(int32_t));
    uint32_t metaInfoTensorAddr = static_cast<uint32_t>(resident.dispatchMetaBase);
    uint32_t metaInfoTensorSize = static_cast<uint32_t>(bufferConfig.bufferCount) * INT32_PER_256B * sizeof(int32_t);
    scratch.metaInfoTensor =
        LocalTensor<int32_t>(TPosition::VECCALC, metaInfoTensorAddr, metaInfoTensorSize / sizeof(int32_t));
    // launcher先检查容量；此处只绑定一次。三阶段仍保留原生完成等待，不靠别的阶段覆盖UB。
    waveCombineBuffers_ = InitWaveCombineBuffers<false, Aiv1AsyncEvents::CombineSlots>(
        commonConfig_, waveCombineScratch_, resident.combineRowsBase, resident.combineMetaBase);
    waveCombineBuffers_.eventBase = Aiv1AsyncEvents::CombineBase;
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitQuantTokenBufferConfig()
{
    quantTokenBufferConfig_ = {.quantTokenSizeBytes = 0U};
}

// SendAndQuantBuffInit：单核 mask/reset/quant/shared-prepare 模块使用的 buffer 申请。
//   shared prepare 复用 quant 输出双 buffer；reset 封顶 DISPATCH_RESET_BATCH。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::SendAndQuantBuffInit()
{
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
    uint32_t xOutTensorSize = quantProcessConfig_.quantTokenScaleAlignBytes;
    uint32_t xInAlignSize = Ops::Base::CeilAlign(k_, static_cast<uint32_t>(ALIGN_128)) * sizeof(bfloat16_t);
    uint32_t routeCoreCount = inputMode_ == InputPreparationMode::Aiv1RouteOverlap ? blockNum_ : blockAivNum_;
    uint32_t expertPerCoreMax = CalcSendMaskExpertCapacity(params_.tilingData, routeCoreCount);
    uint32_t sendCntAccSize =
        Ops::Base::CeilAlign(static_cast<int64_t>(expertPerCoreMax * sizeof(int32_t)), static_cast<int64_t>(ALIGN_32));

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
    resetTensor_ = LocalTensor<int32_t>(TPosition::VECCALC, resetAddrActual, resetTensorSize / sizeof(int32_t));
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
    // FP8分支不使用mxTemp/xIn；只复用这五段，不能覆盖前面的reset零值或后面的route ring。
    // 同一span已在下方清零并等待V_MTE2，确保通信记录的padding保持良性零值。
    uint32_t fp8PackRows = (routeRingAddr - mxTempTensorAddr) / (DOUBLE_BUFFER * xOutTensorSize);
    quantScratch_.fp8PackRowsPerSlot = Min(fp8PackRows, 65535U);
    quantScratch_.fp8PackTensor = LocalTensor<uint8_t>(
        TPosition::VECCALC, mxTempTensorAddr, DOUBLE_BUFFER * quantScratch_.fp8PackRowsPerSlot * xOutTensorSize);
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
}

// 在普通模板内构造 Unpermute 使用的 UB 视图，并返回当前 AIV 对应的 buffer 配置。
template <TemplateMegaMoeTypeClass>
__aicore__ inline typename MegaMoe<TemplateMegaMoeTypeFunc>::UnpermuteBufferConfig
MegaMoe<TemplateMegaMoeTypeFunc>::InitTokenUnpermuteBuffers()
{
    return CreateTokenUnpermuteBuffers<TopkWeightsType, COMBINE_NO_QUANT>(
        tokenUnpermuteConfig_, commonConfig_.tokenHiddenDim, tokenUnpermuteScratch_);
}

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
    ProblemShape problemShape;
    InitSharedActivation(problemShape);
    GMMAddrInfo gmmAddrInfo{};
    uint32_t startBlockIdx = 0U;
    int32_t vecSetSyncCom = 0;
    uint16_t pingpongIdx = 0U;
    GmmRuntimeState runtimeState{startBlockIdx, vecSetSyncCom, pingpongIdx};
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        UpdateSharedExpertGmm1GlobalBuffer<ActivationType, SharedWeightType, ActivationQuantOutType, QuantScaleOutType,
                                           ENABLE_A8W4>(commonConfig_, gmmExecutionConfig_, params_.workspaceInfo,
                                                        sharedWeightTensorListAddrs_, sharedEpilogueOp_, gmmAddrInfo,
                                                        sharedExpertIdx);
        // Pre-quantized FP8 and paired E8M0 input rows already have the shared GEMM layout.
        // The shared expert does not consume the route weight stored in the outgoing record.
        if (ReuseSharedInput()) {
            gmmAddrInfo.aGlobal = params_.aGmAddr;
            gmmAddrInfo.aScaleGlobal = params_.inputScaleGmAddr;
        }
        if constexpr (ENABLE_A8W4) {
            // Keep shared metadata and event counts separate from routed expert tiles.
            timer_.SetWave(OptimizedAscendTimer::NO_WAVE);
            timer_.SetSlice(sharedExpertIdx, 0U, commonConfig_.tokenNum);
            gmmAddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
            // Shared activation uses its own completion protocol, never the routed tile sequence.
            gmmAddrInfo.gmmToEpilogueFlag = nullptr;
            gmmAddrInfo.ep8SharedPrefill = ep8Prefill_;
        }
        RunGmm1A8W4<QuantOutType, SharedWeightType, bfloat16_t, QuantScaleOutType, QuantScaleOutType, GMM1_TILE_M,
                    EPILOGUE_TILE_M, true>(sharedEpilogueOp_, params_, problemShape, gmmAddrInfo, startBlockIdx,
                                           gmm1TileReadySequence, gmmExecutionConfig_.blockJob,
                                           sharedExpertIdx * commonConfig_.tokenNum, sharedExpertIdx);
        if constexpr (ENABLE_A8W4) {
            timer_.ClearSlice();
        }
    }
    EndSync(runtimeState.vecSetSyncCom, runtimeState.pingpongIdx);
    if constexpr (ENABLE_A8W4 && g_coreType == AIC) {
        // All shared outputs owned by this AIC are visible, including the zero-tile case.
        SyncFuncStatic<HardEvent::FIX_S, SYNC_EVENT_ID0>();
        WriteGmByPassDCache(
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagSharedGmm1DonePtr) + blockIdx_ * INT_CACHELINE,
            1);
    }
}

// 共享与路由激活复用 UB 低地址区。切回共享时重新绑定独立的 GM 输出视图。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::InitSharedActivation(ProblemShape& shape)
{
    typename SharedBlockEpilogue::Params epilogueParams{
        .yGmAddr = params_.workspaceInfo.sharedExpertActivationDataPtr,
        .yScaleGmAddr = params_.workspaceInfo.sharedExpertActivationScalePtr,
        .clampLimit = params_.tilingData->clampLimit,
        .actMode = params_.tilingData->actMode,
        .actSubMode = params_.tilingData->actSubMode,
        .activationAlpha = params_.tilingData->activationAlpha,
        .activationBeta = params_.tilingData->activationBeta,
        .deepInferQuant = params_.tilingData->topkWeightsPrefetch != 0U};
    sharedEpilogueOp_.Init(epilogueParams);
    Get<M_VALUE>(shape) = commonConfig_.tokenNum;
    Get<N_VALUE>(shape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(shape) = commonConfig_.tokenHiddenDim;
}

// 非量化路径：AIV1 最多执行一个共享 tile。未 ready 立即返回，不能挡住路由专家的进展。
template <TemplateMegaMoeTypeClass>
__aicore__ inline bool MegaMoe<TemplateMegaMoeTypeFunc>::TryRunSharedExpertActivation(SharedActivationCursor& cursor, bool laterActivation)
{
    if (cursor.done) {
        return false;
    }
    if (!cursor.gmm1Ready) {
        // 共享 GMM1 采用逐 AIC 完成 flag，与 routed GMM1 的逐 tile 序号相互独立。
        auto* flags = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagSharedGmm1DonePtr);
        if (ep8Prefill_ || (commonConfig_.worldSize == 64U && commonConfig_.tokenNum > 512U &&
                            commonConfig_.moeExpertPerRank == 6U && UseFlashA8W4Wave(*params_.tilingData)) ||
            (params_.tilingData->hybridFeatures & HYBRID_SHARED_SCAN)) {
            if (!SharedLinesReady(flags, cursor.confirmed)) return false;
        } else {
        for (uint32_t core = 0U; core < blockNum_; ++core) {
            if (AscendC::ReadGmByPassDCache(flags + core * INT_CACHELINE) < 1) {
                return false;
            }
        }
        }
        cursor.gmm1Ready = true;
        cursor.nextTile = blockIdx_;
        cursor.tileCount =
            Ops::Base::CeilDiv(commonConfig_.tokenNum, GMM1_TILE_M) *
            Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(L1_TILE_N));
    }
    if (cursor.nextTile < cursor.tileCount) {
        ProblemShape shape;
        InitSharedActivation(shape);
        GMMAddrInfo addr{};
        UpdateSharedExpertGmm1GlobalBuffer<ActivationType, SharedWeightType, ActivationQuantOutType, QuantScaleOutType,
                                           ENABLE_A8W4>(commonConfig_, gmmExecutionConfig_, params_.workspaceInfo,
                                                        sharedWeightTensorListAddrs_, sharedEpilogueOp_, addr,
                                                        cursor.expert);
        timer_.SetWave(OptimizedAscendTimer::NO_WAVE);
        timer_.SetSlice(cursor.expert, 0U, commonConfig_.tokenNum);
        addr.timer = timer_.Enabled() ? &timer_ : nullptr;
        RunReadyGmm1ActivationTileA8W4<QuantOutType, SharedWeightType, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                                       GMM1_TILE_M>(sharedEpilogueOp_, shape, addr, gmmExecutionConfig_.blockJob,
                                                    cursor.nextTile, 0U, OptimizedAscendTimer::AIV_SHARED_SWIGLU, true);
        timer_.ClearSlice();
        cursor.nextTile += blockNum_;
        if (cursor.nextTile >= cursor.tileCount) {
            ++cursor.expert;
            cursor.nextTile = blockIdx_;
        }
    } else {
        // 本核没有 tile 也必须发布完成；否则共享 GMM2 会永久等待这个生产者。
        cursor.expert = sharedExpertNum_;
    }
    if (cursor.expert >= sharedExpertNum_) {
        if (laterActivation) {
            // The next routed activation on this AIV will enqueue its MTE3 completion
            // after these stores. A previously issued activation cannot serve as a fence.
            cursor.sharedStorePending = true;
        } else {
            PipeBarrier<PIPE_ALL>();
            SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID0>();
            PublishSharedStore(cursor);
        }
    }
    // 返回调度器，先重新检查优先级，再决定是否消费下一个共享 tile。
    return true;
}

// AIC 等共享 Activation 写完再读；非量化 AIV0 可先做权重 Prologue，L1 槽位仍由跨核事件保护。
// AIC/AIV0 处理共享 GMM2，AIV1 可以独立结束路由 Combine。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessSharedExpertTail()
{
    if constexpr (ENABLE_A8W4) {
        const auto& workspace = params_.workspaceInfo;
        if constexpr (g_coreType == AIC) {
            // Includes the deferred final routed GMM2 wave and cores without any owned tiles.
            SyncFuncStatic<HardEvent::FIX_S, SYNC_EVENT_ID0>();
        }

        if constexpr (g_coreType == AIC || COMBINE_NO_QUANT != COMBINE_NO_QUANT) {
            // Only AIC consumes shared activation, whose K tiles may come from any AIV1.
            if ((commonConfig_.worldSize == 64U && commonConfig_.tokenNum > 512U &&
                 commonConfig_.moeExpertPerRank == 6U && UseFlashA8W4Wave(*params_.tilingData)) ||
                (params_.tilingData->hybridFeatures & HYBRID_SHARED_SCAN)) {
            uint32_t confirmed = 0U;
            auto* slots = reinterpret_cast<__gm__ int32_t*>(workspace.flagSharedActivationDonePtr);
            if (!SharedLinesReady(slots, confirmed)) {
                WaitForAllCoreFlags(workspace.flagSharedActivationDonePtr + confirmed * INT_CACHELINE * sizeof(int32_t),
                                    blockNum_ - confirmed);
            }
            } else {
            WaitForAllCoreFlags(workspace.flagSharedActivationDonePtr, blockNum_);
            }
        }
        // Non-quantized AIV0 enters the weight prologue directly after the previous
        // prologue drains. Existing AIC/AIV0 credits protect L1 reuse without a GM gate.
        ProcessSharedExpertGmm2();
    }
}

template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessSharedExpertGmm2()
{
    ProblemShape problemShape;
    Get<M_VALUE>(problemShape) = commonConfig_.tokenNum;
    Get<N_VALUE>(problemShape) = commonConfig_.gmm1OutputDim;
    Get<K_VALUE>(problemShape) = commonConfig_.tokenHiddenDim;
    uint32_t startBlockIdx = sharedDownStart_;
    int32_t vecSetSyncCom = 0;
    GmmRuntimeState runtimeState{startBlockIdx, vecSetSyncCom, gmm2PingPongIdx_};
    GMMAddrInfo gmmAddrInfo{};
    // FIX publishes each shared tile directly to GM before the readiness counter advances.
    constexpr bool aivWriteback = false;
    for (uint32_t sharedExpertIdx = 0U; sharedExpertIdx < sharedExpertNum_; ++sharedExpertIdx) {
        UpdateSharedExpertGmm2GlobalBuffer<ActivationQuantOutType, SharedWeightType, QuantScaleOutType, GMM1_TILE_M>(
            commonConfig_, gmmExecutionConfig_, params_.workspaceInfo, sharedWeightTensorListAddrs_, gmmAddrInfo,
            sharedExpertIdx);
        if constexpr (ENABLE_A8W4) {
            timer_.SetWave(OptimizedAscendTimer::NO_WAVE);
            timer_.SetSlice(sharedExpertIdx, 0U, commonConfig_.tokenNum);
            gmmAddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
        }
        gmmAddrInfo.ep8SharedPrefill = ep8Prefill_;
        RunGmm2A8W4<ActivationQuantOutType, SharedWeightType, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                    GMM1_TILE_M, true, true, false, false, false, aivWriteback>(
            problemShape, gmmAddrInfo, startBlockIdx, gmmExecutionConfig_.blockJob, commonConfig_.tokenNum, 0U);
        if constexpr (ENABLE_A8W4) {
            timer_.ClearSlice();
        }
    }
}

// 仅绑定并提交本 slice；wave owner 在 FIX drain 后统一发布 Combine ready。
template <TemplateMegaMoeTypeClass>
template <bool SourceGmm1Fused, typename WaveKernel>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::RunGmm2CombineForExpert(
    const ExpertContext& expertContext, const ExpertSlice& slice, GMMAddrInfo& gmmAddrInfo, uint32_t& startBlockIdx,
    WaveKernel& gmm2WaveContext, bool reverseBlocks)
{
    const uint32_t nTiles = Ops::Base::CeilDiv(commonConfig_.tokenHiddenDim, uint32_t(L1_TILE_N));
    const uint32_t tileCount = GetMGroupCountForRows(slice.rowCount, GMM1_TILE_M) * nTiles;
    if (HandleWaveProblemWithoutWork(tileCount, gmmExecutionConfig_.blockJob, startBlockIdx, reverseBlocks)) return;

    UpdateMoeExpertGmm2GlobalBuffer<Weight1Type, ActivationQuantOutType, QuantScaleOutType>(
        gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, gmmAddrInfo,
        expertContext, slice.rowStartInExpert);
    gmmAddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
    ProblemShape shape = expertContext.problemShape;
    Get<M_VALUE>(shape) = slice.rowCount;
    timer_.SetSlice(slice.expertIdx, slice.rowStartInExpert, slice.rowCount);
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) timer_.StartSpan(OptimizedAscendTimer::AIV_GMM2_PROLOGUE);
    }
    RunGmm2A8W4<ActivationQuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, GMM1_TILE_M,
                false, true, false, true, SourceGmm1Fused>(
        shape, gmmAddrInfo, startBlockIdx, gmmExecutionConfig_.blockJob,
        static_cast<uint32_t>(Get<M_VALUE>(expertContext.problemShape)), slice.rowStartInExpert, &params_, nullptr,
        reverseBlocks, &gmm2WaveContext);
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) timer_.EndSpan(OptimizedAscendTimer::AIV_GMM2_PROLOGUE);
    }
    timer_.ClearSlice();
}

// 调用方先等待 count 表；这里只按专家顺序更新元数据，不移动 token 游标、不修改为 slice M。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::PrepareGmmExpertContext(ExpertContext& expertContext,
                                                                                 uint32_t expertIdx)
{
    uint32_t expertTokenCount = GetExpertTokenCountFromWorkspace(
        params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank, expertIdx);
    UpdateExpertContext(expertContext, expertIdx, expertTokenCount);
}

// AIV 准备通信输入、清理本轮局部 flag；重叠模式把路由发送留到公共屏障之后。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessInputPreparationStage()
{
    if constexpr (g_coreType == AIV) {
        timer_.Start(OptimizedAscendTimer::AIV_INPUT_BUFFER_INIT);
    }
    SendAndQuantBuffInit();
    if constexpr (g_coreType == AIV) {
        timer_.End(OptimizedAscendTimer::AIV_INPUT_BUFFER_INIT);
        timer_.Start(OptimizedAscendTimer::AIV_QUANT);
    }
    QuantizeLocalTokens<QuantMode, QuantOutType, ActivationType, TopkWeightsType, false>(
        aivJob_, commonConfig_, params_, quantProcessConfig_, quantScratch_);
    if constexpr (g_coreType == AIV) {
        if (inputMode_ == InputPreparationMode::CountEpoch && !FlashCompactPair(params_.tilingData)) {
            // 量化核与 count 发送核不一定相同：发布 count 前必须保证所有本地 token/scale 可读。
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
        }
    }
    if constexpr (g_coreType == AIV) {
        timer_.End(OptimizedAscendTimer::AIV_QUANT);
    }
    if (inputMode_ != InputPreparationMode::Aiv1RouteOverlap && !FlashCompactPair(params_.tilingData)) {
        if constexpr (g_coreType == AIV) {
            timer_.Start(OptimizedAscendTimer::AIV_ROUTE_MASK);
        }
        GatherAndSendExpertCompactRoutes(aivJob_, commonConfig_, params_, g_winRankAddr_, sendMaskConfig_,
                                         sendMaskScratch_);
        if constexpr (g_coreType == AIV) {
            timer_.End(OptimizedAscendTimer::AIV_ROUTE_MASK);
        }
    }
    if constexpr (g_coreType == AIV) {
        timer_.Start(OptimizedAscendTimer::AIV_RESET);
    }
    ResetSyncStatus<false>(aivJob_, params_, resetBatchElementCount_, resetTensor_);
    if constexpr (g_coreType == AIV) {
        timer_.End(OptimizedAscendTimer::AIV_RESET);
    }
    if (sharedExpertNum_ > 0 && !ReuseSharedInput()) {
        PrepareSharedExpertInput<ActivationType, QuantScaleOutType, A_ELEMS_PER_BYTE>(
            aivJob_, commonConfig_, params_, quantProcessConfig_, sharedExpertPrepareScratch_);
    }
    if constexpr (g_coreType == AIV && ENABLE_A8W4) {
        if (params_.tilingData->topoType == TOPO_TYPE_MTE && !params_.tilingData->variableTokenCounts &&
            params_.tilingData->numMaxTokensPerRank > SHARED_DECODE_MAX_BS) {
            MegaMoeCountEpoch::InvalidateInactiveCounts(aivJob_, params_, CalcMteExpertCountRankStride(moeExpertPerRank_));
        }
    }
    if (inputMode_ == InputPreparationMode::CountEpoch || UsePrefillCountEpoch(params_.tilingData)) {
        // Ordinary decode has already published old+1. AIV1 prefill and
        // compact-pair decode publish the advanced epoch after the barrier.
        AdvanceInputEpochLocally(params_.peermemInfo.rankSyncInWorldPtr, aivJob_);
    }
}

// 所有角色参加本卡公共屏障；只保证本地输入/flag 准备完成，不保证对端 count 到达。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::WaitForLocalInput()
{
    if constexpr (g_coreType == AIV) {
        PipeBarrier<PIPE_ALL>();
    } else {
        timer_.Start(OptimizedAscendTimer::AIC_WAIT_INPUT_PREP);
    }
    SyncAll<false>();  // AIC 等待 AIV 完成输入准备后再进入 GMM。
    if constexpr (g_coreType == AIC) {
        timer_.End(OptimizedAscendTimer::AIC_WAIT_INPUT_PREP);
    }
}

// 输入跨卡协议。CountEpoch 的逐槽检查在 count-table 阶段完成，不在这里等待。
// Aiv1RouteOverlap 只让 AIV1 做路由/握手；AIC/AIV0 同时执行共享 GMM1，不可插入全核屏障。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessInputRouteHandshake()
{
    if (inputMode_ == InputPreparationMode::CountEpoch) {
        return;
    }
    const bool prefillCountEpoch = UsePrefillCountEpoch(params_.tilingData);
    if (!prefillCountEpoch) {
        exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::CROSS_RANK_SYNC_INPUT);
    }
    if (inputMode_ == InputPreparationMode::Aiv1RouteOverlap) {
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U) {
                const AivJobContext routeJob{blockIdx_, blockNum_};
                timer_.Start(OptimizedAscendTimer::AIV_ROUTE_MASK);
                GatherAndSendExpertCompactRoutes(routeJob, commonConfig_, params_, g_winRankAddr_, sendMaskConfig_,
                                                 sendMaskScratch_);
                PipeBarrier<PIPE_ALL>();
                timer_.End(OptimizedAscendTimer::AIV_ROUTE_MASK);
                if (prefillCountEpoch) return;
                timer_.Start(OptimizedAscendTimer::AIV_INPUT_CROSS_RANK_SYNC);
                CrossRankSyncInWorldSize<true>(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, routeJob,
                                               aivCoreIdx_ - GetSubBlockIdx(),
                                               params_.workspaceInfo.flagTopkValidIndexSyncPtr);
                timer_.End(OptimizedAscendTimer::AIV_INPUT_CROSS_RANK_SYNC);
            }
        }
    } else {
        if constexpr (g_coreType == AIV) {
            timer_.Start(OptimizedAscendTimer::AIV_INPUT_CROSS_RANK_SYNC);
        }
        CrossRankSyncInWorldSize(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, aivJob_);
        if constexpr (g_coreType == AIV) {
            timer_.End(OptimizedAscendTimer::AIV_INPUT_CROSS_RANK_SYNC);
        }
    }
}

// 导出计数 → 本卡 AIV 同步 → 输出跨卡握手 → Unpermute。
// 输出握手不能被输入 CountEpoch 策略省略：源 rank 必须等远端 Combine 写回后才能聚合。
template <TemplateMegaMoeTypeClass>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessOutputStage()
{
    if constexpr (g_coreType == AIV) {
        timer_.Start(OptimizedAscendTimer::AIV_EXPORT_SYNC);
        // AIV1 alone consumes the incoming count table. A short or
        // empty route cannot prove a full sweep via FIX completions.
        // In that case observe the 32 persistent per-block count flags
        // before sending either notification. No synthetic ready flags.
        if (!dualQuiet_ && peerExport_ && GetSubBlockIdx() == 1U) {
            if (observedProducers_ < 32U) {
                for (uint32_t core = 0; core < blockNum_; ++core) {
                    const BlockWorkspaceContext producer{core, blockNum_};
                    WaitForMoeExpertTokenCountReady(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr,
                                                    producer, 0U);
                }
            }
            PipeBarrier<PIPE_ALL>();
            auto* epoch = reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.rankSyncInWorldPtr +
                RANK_SYNC_COUNTER_OFFSET_BYTES + static_cast<uint64_t>(aivJob_.jobIndex) * RANK_SYNC_COUNTER_SLOT_BYTES);
            const int32_t next = ReadGmByPassDCache(epoch) + 1;
            for (uint32_t bank = 0U; bank < 2U; ++bank) {
                const uint32_t dst = gmmExecutionConfig_.blockJob.jobIndex + bank * 32U;
                auto* slot = reinterpret_cast<__gm__ int32_t*>(g_winRankAddr_[dst]) + rankId_ * INT_CACHELINE;
                WriteGmByPassDCache(slot, next);
            }
        }
        ExportCompactExpertTokenCounts(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
        PipeBarrier<PIPE_ALL>();
        if (!peerExport_) SyncAll<true>();
        timer_.End(OptimizedAscendTimer::AIV_EXPORT_SYNC);
    }
    if (sharedExpertNum_ > 0U && !ENABLE_A8W4) {
        // 阶段 4：可选的共享专家 GMM2，其结果由输出聚合阶段合并。
        exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::SHARED_EXPERT_GMM2);
        ProcessSharedExpertGmm2();
    }

    // 阶段 5：所有 rank 完成 Combine 结果发送后，AIV 执行输出聚合。
    if constexpr (g_coreType == AIV) {
        exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::CROSS_RANK_SYNC_OUTPUT);
        const bool traceReduce = timer_.Enabled() && params_.tilingData->earlyReduce != 0U;
        if (traceReduce) timer_.Start(OptimizedAscendTimer::AIV_EARLY_REDUCE);
        const auto completed = ReduceReadyPrefix(tokenUnpermuteConfig_, commonConfig_, params_);
        if (traceReduce) timer_.End(OptimizedAscendTimer::AIV_EARLY_REDUCE, completed.count);
        timer_.Start(OptimizedAscendTimer::AIV_FINAL_CROSS_RANK_WAIT);
        if (peerExport_) {
            // Readers of epoch zero may still be active, so publish
            // no local counter until every local consumer is finished.
            auto* epoch = reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.rankSyncInWorldPtr +
                RANK_SYNC_COUNTER_OFFSET_BYTES + static_cast<uint64_t>(aivJob_.jobIndex) * RANK_SYNC_COUNTER_SLOT_BYTES);
            const int32_t next = ReadGmByPassDCache(epoch) + 1;
            auto* flags = reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.rankSyncInWorldPtr);
            GmSignalWaitBarrier(flags + aivJob_.jobIndex * INT_CACHELINE, next);
            PipeBarrier<PIPE_ALL>();
            SyncAll<true>();
            WriteGmByPassDCache(epoch, next);
        } else {
            CrossRankSyncInWorldSize(params_.peermemInfo.rankSyncInWorldPtr, rankId_, worldSize_, aivJob_);
        }
        timer_.End(OptimizedAscendTimer::AIV_FINAL_CROSS_RANK_WAIT);
        exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::UNPERMUTE);
        MegaMoeUnpermuteBufferConfig unpermuteBufferConfig = InitTokenUnpermuteBuffers();
        timer_.Start(OptimizedAscendTimer::AIV_UNPERMUTE);
        UnpermuteTokens<COMBINE_NO_QUANT, TopkWeightsType, false, GMM1_TILE_M>(
            tokenUnpermuteConfig_, commonConfig_, params_, tokenUnpermuteScratch_, unpermuteBufferConfig, completed);
        timer_.End(OptimizedAscendTimer::AIV_UNPERMUTE);
        if (traceReduce) timer_.Start(OptimizedAscendTimer::AIV_COMBINE_RECYCLE);
        RecycleCombineRows(tokenUnpermuteConfig_, commonConfig_, params_);
        if (traceReduce) timer_.End(OptimizedAscendTimer::AIV_COMBINE_RECYCLE);
    }
}

// 公共入口只组织阶段；每个阶段内部标注执行角色，源码顺序不是全核串行时间线。
template <TemplateMegaMoeTypeClass>
template <typename Derived>
__aicore__ inline void MegaMoe<TemplateMegaMoeTypeFunc>::ProcessWave(Derived& derived)
{
    timer_.Start(OptimizedAscendTimer::KERNEL_TIMING);
    int64_t oriOverflowMode = GetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>();
    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(0);

    if constexpr (ENABLE_A8W4) {
        if (computeReplay_) {
            // 只清计算握手 flag；Dispatch 数据、scale、专家计数均保留 priming 的真实值。
            // 不运行 MegaMoeOptimizedQuant/Route/跨卡握手；GMM 内部的 CV 和激活依赖仍完整保留。
            SendAndQuantBuffInit();
            if constexpr (g_coreType == AIV) {
                timer_.Start(OptimizedAscendTimer::AIV_RESET);
            }
            ResetSyncStatus<false>(aivJob_, params_, resetBatchElementCount_, resetTensor_);
            if constexpr (g_coreType == AIV) {
                PipeBarrier<PIPE_ALL>();
                timer_.End(OptimizedAscendTimer::AIV_RESET);
            }
            SyncAll<false>();
            int32_t readySequence = 0;
            derived.ProcessMoeExpertStages(readySequence);
            // 不做 Combine/Unpermute，仍排空本地计算后才结束 kernel。
            PipeBarrier<PIPE_ALL>();
            SyncAll<false>();
            SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(oriOverflowMode);
            exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::COMPLETE);
            timer_.End(OptimizedAscendTimer::KERNEL_TIMING);
            timer_.FlushDynamicCounts();
            return;
        }
    }

    exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::INPUT_PREPARE);
    ProcessInputPreparationStage();
    WaitForLocalInput();
    // Pack, reset and advance every physical counter before one common
    // barrier. Publish indices and the current epoch only afterwards.
    // Per-source arrival is still checked by every consuming AIV1.
    if (FlashCompactPair(params_.tilingData)) {
        if constexpr (g_coreType == AIV) {
            timer_.Start(OptimizedAscendTimer::AIV_ROUTE_MASK);
        }
        GatherAndSendExpertCompactRoutes(aivJob_, commonConfig_, params_, g_winRankAddr_, sendMaskConfig_,
                                         sendMaskScratch_);
        if constexpr (g_coreType == AIV) {
            timer_.End(OptimizedAscendTimer::AIV_ROUTE_MASK);
        }
    }


    int32_t gmm1TileReadySequence = 0;
    if (sharedExpertNum_ > 0U) {
        // W4：AIC/AIV0 做共享 GMM1；AIV1 提前返回，继续路由/Dispatch。
        exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::SHARED_EXPERT_GMM1);
        ProcessSharedExpertGmm1(gmm1TileReadySequence);
    }
    ProcessInputRouteHandshake();

    if constexpr (ENABLE_A8W4) {
        derived.ProcessMoeExpertStages(gmm1TileReadySequence);
    } else {
        derived.ProcessMoeExpertStages();
    }
    if (ENABLE_A8W4 && sharedExpertNum_ > 0U) {
        // AIC/AIV0 不等 AIV1 最后一笔 Combine，按共享激活 ready 进入共享 GMM2。
        ProcessSharedExpertTail();
    }
    if constexpr (ENABLE_A8W4) derived.RetireOwnQueue();
    ProcessOutputStage();
    if constexpr (ENABLE_A8W4) derived.FinishPeerSends();

    SetCtrlSpr<OVERFLOW_MODE_CTRL, OVERFLOW_MODE_CTRL>(oriOverflowMode);
    exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::COMPLETE);
    timer_.End(OptimizedAscendTimer::KERNEL_TIMING);
    timer_.FlushDynamicCounts();
}

}  // namespace MegaMoeOptimizedImpl
#undef TemplateMegaMoeTypeClass
#undef TemplateMegaMoeTypeFunc
#endif
