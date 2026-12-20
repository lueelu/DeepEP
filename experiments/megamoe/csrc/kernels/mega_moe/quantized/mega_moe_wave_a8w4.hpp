// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

/*!
 * \file mega_moe_wave_a8w4.h
 * \brief MegaMoe A8W4 动态 Wave 调度
 */

#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_WAVE_A8W4_H
#define DEEPEP_OPTIMIZED_MEGA_MOE_WAVE_A8W4_H

#include "common/mega_moe_utils.hpp"
#include "common/mega_moe_schedule_policy.hpp"
#include "common/gmm2_aiv_completion.hpp"
#include "mega_moe_arch35.hpp"
#include "stage/mega_moe_peer_combine.hpp"

namespace MegaMoeOptimizedImpl {

#define TemplateMegaMoeA8W4WaveTypeClass                                                                    \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode, \
        bool FuseGateUp
#define TemplateMegaMoeA8W4WaveTypeFunc XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, FuseGateUp

template <TemplateMegaMoeA8W4WaveTypeClass>
class MegaMoeA8W4Wave : public MegaMoe<XType, OutputType, TopkWeightsType, Weight1Type, QuantMode> {
private:
    using MegaMoeBase = MegaMoe<XType, OutputType, TopkWeightsType, Weight1Type, QuantMode>;
    friend MegaMoeBase;

public:
    using MegaMoeBase::Init;
    __aicore__ inline void Process();
    // On the peer path one AIV1 owns both QPs throughout the kernel.
    // Emit one completion marker per peer and retain the source windows
    // until FinishPeerSends. No other core touches either SQ or CQ.
    __aicore__ inline void RetireOwnQueue()
    {
#if ACLSHMEM_UDMA_SUPPORTED
        if constexpr (g_coreType == AIV) {
            if (!this->dualQuiet_ || GetSubBlockIdx() != 1U) return;
            if (this->observedProducers_ < 32U) {
                for (uint32_t c = 0; c < 32U; ++c) {
                    const BlockWorkspaceContext reader{c, 32U};
                    WaitForMoeExpertTokenCountReady(params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, reader, 0U);
                }
            }
            static_assert(RANK_SYNC_COUNTER_SLOT_BYTES >= 64U);
            auto* epoch = reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.rankSyncInWorldPtr +
                RANK_SYNC_COUNTER_OFFSET_BYTES + static_cast<uint64_t>(this->aivJob_.jobIndex) * RANK_SYNC_COUNTER_SLOT_BYTES);
            const int32_t next = ReadGmByPassDCache(epoch) + 1;
            auto* marker = epoch + 8U;
            WriteGmByPassDCache(marker, next);
            PipeBarrier<PIPE_ALL>();
            const uint32_t offset = commonConfig_.rankId * INT_CACHELINE;
            auto* signal = reinterpret_cast<__gm__ int32_t*>(params_.peermemInfo.rankSyncInWorldPtr) + offset;
            for (uint32_t bank = 0U; bank < 2U; ++bank) {
                const uint32_t peer = gmmExecutionConfig_.blockJob.jobIndex + 32U * bank;
                if ((postedPeers_ >> bank) & 1U) {
                    // SHMEM SO on QP 0 orders all prior RO writes to this peer.
                    aclshmemx_udma_qp_put_nbi<int32_t,PIPE_S,ACLSHMEMX_UDMA_OP_CONFIG_SO>(
                        signal,marker,nullptr,1U,peer,0U,0U);
                } else {
                    // Local MTE writes have been drained; empty peers still need a handshake.
                    WriteGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(g_winRankAddr_[peer]) + offset, next);
                }
            }
        }
#endif
    }

    __aicore__ inline void FinishPeerSends()
    {
#if ACLSHMEM_UDMA_SUPPORTED
        if constexpr (g_coreType == AIV) {
            if (!this->dualQuiet_ || GetSubBlockIdx() != 1U) return;
            QuietFlashPeerQueues(gmmExecutionConfig_.blockJob.jobIndex, postedPeers_, timer_);
        }
#endif
    }

private:
    using QuantOutType = typename MegaMoeBase::QuantOutType;
    using ActivationType = typename MegaMoeBase::ActivationType;
    using QuantScaleOutType = typename MegaMoeBase::QuantScaleOutType;
    using ActivationQuantOutType = typename MegaMoeBase::ActivationQuantOutType;

    static constexpr uint32_t A_ELEMS_PER_BYTE = MegaMoeBase::A_ELEMS_PER_BYTE;
    static constexpr uint32_t GMM1_TILE_M = MegaMoeBase::GMM1_TILE_M;
    static constexpr uint32_t EPILOGUE_TILE_M = MegaMoeBase::EPILOGUE_TILE_M;
    // 一个逻辑任务对应一对 gate/up；生产、SwiGLU 和 GMM2 ready 必须使用同一粒度。
    static constexpr uint32_t GMM1_TASK_N = FuseGateUp ? GMM1_FUSED_TILE_N : L1_TILE_N;
    static constexpr bool ASYNC_GMM1 = true;
    // 两层同向分核；执行、空任务判断与完成通知必须共用这个方向。
    bool reverseDown_ = false;
    DownPolicy downPolicy_ = DownPolicy::Whole;

    using Gmm1Config = GmmKernel::Config<true, QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType,
                                         QuantScaleOutType, false, false, false, true, FuseGateUp>;
    GmmKernel::CatlassGmm1<typename Gmm1Config::ProblemConfig> gmm1CatlassContext_;
    using Gmm2Config = GmmKernel::Config<true, ActivationQuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType,
                                         QuantScaleOutType, false, false, false, true, FuseGateUp>;
    GmmKernel::CatlassGmm2<typename Gmm2Config::ProblemConfig> gmm2WaveContext_;

    using MegaMoeBase::commonConfig_;
    using MegaMoeBase::computeReplay_;
    using MegaMoeBase::countWorkspace_;
    using MegaMoeBase::DispatchBuffInit;
    using MegaMoeBase::epilogueOp_;
    using MegaMoeBase::exceptionDump_;
    using MegaMoeBase::gmmExecutionConfig_;
    using MegaMoeBase::gmmLoopCount_;
    using MegaMoeBase::mGroupsPerWave_;
    using MegaMoeBase::moeWeightTensorListAddrs_;
    using MegaMoeBase::params_;
    using MegaMoeBase::RunGmm2CombineForExpert;
    using MegaMoeBase::syncWorkspaceLayout_;
    using MegaMoeBase::timer_;
    using MegaMoeBase::tokenDispatchConfig_;
    using MegaMoeBase::tokenDispatchScratch_;
    using MegaMoeBase::waveCombineBuffers_;
    using MegaMoeBase::waveCombineJob_;
    using MegaMoeBase::waveCombineScratch_;

    using SharedActivationCursor = typename MegaMoeBase::SharedActivationCursor;
    using MegaMoeBase::sharedExpertNum_;
    using MegaMoeBase::TryRunSharedExpertActivation;

    // 各任务流保留一个待办项，不分配随 BS 增长的任务队列。
    struct AivTaskCursor {
        ExpertTokenPosition position{};
        ExpertTokenRange slice{};
        uint64_t wave = 0U;
        uint32_t mGroups = 0U;
        uint32_t startBlockIdx = 0U;
        uint32_t nextTile = 0U;
        uint32_t tileCount = 0U;
    };
    enum class AivTaskKind {
        Activation,
        Combine,
    };
    using MegaMoeBase::ep8Prefill_;
    bool uniform128_ = false;
    bool ep8Dispatch_ = false;
    bool flashEp64_ = false;
    DispatchAsyncState dispatchAsync_{};
    __aicore__ inline void PublishDispatch(uint64_t waveId)
    {
        timer_.SetWave(static_cast<int64_t>(waveId));
        timer_.SetSlice(dispatchAsync_.expertIdx, dispatchAsync_.completed.localExpertRowBegin,
                        dispatchAsync_.completed.localExpertRowEnd - dispatchAsync_.completed.localExpertRowBegin);
        const int boundary = timer_.BeginBoundary(OptimizedAscendTimer::AIV_DISPATCH_SYNC);
        RetireDispatchReady<GMM1_TILE_M>(syncWorkspaceLayout_, params_, dispatchAsync_);
        timer_.EndBoundary(OptimizedAscendTimer::AIV_DISPATCH_SYNC, boundary);
        timer_.ClearSlice();
    }

    uint32_t combineRowSequence_ = 0U;
    // Reserve two positions of the first four-group wave on all
    // cursors. This only changes the split point, never the row origin,
    // GEMM owner, readiness count or credit accounting.
    __aicore__ inline uint32_t LeadGroupBias() const
    {
        return flashEp64_ && mGroupsPerWave_ == 4U && sharedExpertNum_ == 1U &&
            commonConfig_.tokenNum > 256U && commonConfig_.tokenNum <= 512U &&
            UseGmm2WaveLag(commonConfig_.tokenNum) && gmmExecutionConfig_.blockJob.totalJobs == 32U &&
            commonConfig_.moeExpertPerRank == 6U ? 2U : 0U;
    }
    uint32_t firstG1_ = 0U;
    uint32_t firstG2_ = 0U;

    // Continue round-robin allocation across phases, including each
    // expert's M tail. FIX consumers must start from the same offset.
    __aicore__ inline void AssignRoutedOrigins(uint32_t groups)
    {
        if (!flashEp64_ || sharedExpertNum_ != 1U || gmmExecutionConfig_.blockJob.totalJobs != 32U) return;
        const uint32_t bs = commonConfig_.tokenNum;
        downPolicy_ = SelectDownPolicy(*params_.tilingData);
        // With seven experts and two 256-row panels, reverse the down
        // owner order so its remainder avoids the shared projection's head.
        // Both the FIX producer and the completion cursor use this mapping.
        if (commonConfig_.moeExpertPerRank == 7U && bs > 256U && bs <= 512U) {
            reverseDown_ = true;
            return;
        }
        const auto policy = SelectSharedExpertPolicy(true, 1U, bs);
        const uint32_t cols = policy.useSmallBatchTiles ? commonConfig_.gmm1OutputDim
                                                        : commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF;
        const uint32_t sharedTiles = GetMGroupCountForRows(bs, GMM1_TILE_M) *
            Ops::Base::CeilDiv(cols, policy.gmm1TileN);
        firstG1_ = sharedTiles % 32U;
        if (bs > 256U) {
            groups = 0U;
            for (uint32_t i = 0; i < commonConfig_.moeExpertPerRank; ++i) {
                const uint32_t rows = GetExpertTokenCountFromWorkspace(
                    params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank, i);
                groups += GetMGroupCountForRows(rows, GMM1_TILE_M);
            }
        }
        firstG2_ = (sharedTiles + groups * (commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF / GMM1_TASK_N)) % 32U;
    }
#if ACLSHMEM_UDMA_SUPPORTED
    bool peerPut_ = false;
    uint32_t queueMask_ = 0U;
    uint32_t postedPeers_ = 0U;
#endif

    int32_t gmm2IssuedSequence_ = 0;
    __gm__ int32_t* activationReadyFlag_ = nullptr;
    bool activationPending_ = false;
    __aicore__ inline bool RetireActivation();
    // AIV1 retains the checked prefix for the entire launch. Use the
    // same capped expert ends as the GM count table consumed by AIC/AIV0.
    __aicore__ inline ExpertTokenRange PlanAivRange(uint32_t capacity, uint32_t& used, ExpertTokenPosition pos)
    {
        if (uniform128_) {
            auto end = pos;
            ++used;
            ++end.expertIdx;
            end.globalTokenIndex += 128U;
            return {pos, end};
        }
        if (!dispatchAsync_.ep8ResidentPrefix && (!flashEp64_ || commonConfig_.tokenNum > 256U)) {
            return PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
                params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank,
                capacity, used, pos);
        }
        while (pos.expertIdx < commonConfig_.moeExpertPerRank && used < capacity) {
            const uint32_t last = (pos.expertIdx + 1U) * commonConfig_.worldSize - 1U;
            const uint32_t rawEnd = static_cast<uint32_t>(tokenDispatchScratch_.cumsumInfoTensor.GetValue(last));
            const uint32_t limit = tokenDispatchConfig_.maxOutputSize;
            const uint32_t end = rawEnd < limit ? rawEnd : limit;
            if (end > pos.globalTokenIndex) {
                const auto begin = pos;
                const uint32_t rows = end - pos.globalTokenIndex + pos.tokenIndexInExpert;
                AdvanceExpertTokenPositionInWave<GMM1_TILE_M>(rows, capacity, used, pos);
                return {begin, pos};
            }
            ++pos.expertIdx;
            pos.tokenIndexInExpert = 0U;
        }
        return {pos, pos};
    }

    // Split medium batches and only the tail of large batches without changing GMM1 waves.
    // AIC, AIV0, FIX and Combine must use the same 256-aligned boundary.
    __aicore__ inline uint32_t DownRows(uint32_t expert, uint32_t rows) const
    {
        return ProjectionRows(downPolicy_, expert, commonConfig_.moeExpertPerRank, rows);
    }
    __aicore__ inline bool NextAivSlice(AivTaskCursor& cursor, AivTaskKind kind);
    __aicore__ inline bool TryRunReadyActivation(AivTaskCursor& cursor, int32_t& readySequence);
    __aicore__ inline bool TryRunReadyCombine(const AivTaskCursor& cursor);
    __aicore__ inline bool NextGmm2CompletionSlice(AivTaskCursor& cursor);
    __aicore__ inline bool TryReceiveGmm2Completion(const AivTaskCursor& cursor, int32_t& completedSequence);
    // First dispatch release only. A fused group has 18 N tiles at I=2304.
    // Keep enough groups for the 32 cubes, limiting outstanding input rows.
    __aicore__ inline uint32_t LeadingDispatchGroups() const
    {
        if (HybridLeading(*params_.tilingData)) return 1U;
        const uint32_t routes = commonConfig_.tokenNum * params_.tilingData->topK;
        if (routes == 0U || routes > 6U * GMM1_TILE_M ||
            commonConfig_.tokenHiddenDim != 5120U || params_.tilingData->hiddenDim != 4608U ||
            params_.tilingData->variableTokenCounts ||
            (commonConfig_.moeExpertPerRank != 6U && commonConfig_.moeExpertPerRank != 7U)) {
            return mGroupsPerWave_;
        }
        const uint32_t groups = routes <= 2U * GMM1_TILE_M ? 2U : 3U;
        return groups < mGroupsPerWave_ ? groups : mGroupsPerWave_;
    }
    __aicore__ inline void ProcessAiv1PriorityStages(int32_t& readySequence);
    __aicore__ inline bool HasWaveCapacity(const ExpertTokenPosition& position, uint32_t waveMGroupCount) const
    {
        return MegaMoeOptimizedImpl::HasWaveCapacity(position, commonConfig_.moeExpertPerRank, waveMGroupCount,
                                                     mGroupsPerWave_);
    }

    __aicore__ inline void RunGmm1ActivationForExpert(const ExpertContext& expertContext, const ExpertSlice& slice,
                                                      GMMAddrInfo& gmmAddrInfo, uint32_t& startBlockIdx,
                                                      int32_t& gmm1TileReadySequence, uint32_t gmm1TilesPerMGroup);
    __aicore__ inline void DispatchNextExpertSlice(ExpertTokenPosition& position, uint32_t& waveMGroupCount,
                                                   uint64_t waveId, bool stridedSmall = false);
    __aicore__ inline void RunGmm2CombineForWaveRange(const ExpertWaveRange& wave, ExpertContext& gmm2ExpertContext,
                                                      GMMAddrInfo& gmm2AddrInfo, uint32_t& startBlockIdx);
    __aicore__ inline void ProcessMoeExpertStages(int32_t& gmm1TileReadySequence);
    __aicore__ inline void ProcessGmmWaves(int32_t& gmm1TileReadySequence);

    __aicore__ inline void RunNextGmm1Slice(ExpertWaveRange& wave, uint32_t& usedMGroups,
                                            ExpertContext& gmm1ExpertContext, GMMAddrInfo& gmm1AddrInfo,
                                            uint32_t& startBlockIdx, int32_t& readySequence, uint64_t waveId);
    __aicore__ inline ExpertWaveRange RunGmm1Wave(ExpertTokenPosition& gmm1Cursor, ExpertContext& gmm1ExpertContext,
                                                  GMMAddrInfo& gmm1AddrInfo, uint32_t& startBlockIdx,
                                                  int32_t& readySequence, uint64_t waveId);
};

// 同一 slice：AIC 做 GMM1，AIV0 做权重 Prologue；AIV1 不从此入口执行激活。
// 现役非量化路径的 AIV1 由 ProcessAiv1PriorityStages 独立消费 GMM1 ready 序号。
// ExpertContext 只读地描述完整专家；slice 固定本次计算范围，不受下一任务游标推进影响。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunGmm1ActivationForExpert(
    const ExpertContext& expertContext, const ExpertSlice& slice, GMMAddrInfo& gmmAddrInfo, uint32_t& startBlockIdx,
    int32_t& gmm1TileReadySequence, uint32_t gmm1TilesPerMGroup)
{
    uint32_t problemTileCount = GetMGroupCountForRows(slice.rowCount, GMM1_TILE_M) * gmm1TilesPerMGroup;
    if (HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob, startBlockIdx)) {
        return;
    }
    UpdateMoeExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                    A_ELEMS_PER_BYTE, true>(
        gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, epilogueOp_,
        gmmAddrInfo, expertContext, slice.rowStartInExpert, gmm1TilesPerMGroup);
    gmmAddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
    gmmAddrInfo.gmm1AsyncCompletion = ASYNC_GMM1;
    gmmAddrInfo.prefetchWeightScale = FuseGateUp &&
        (ep8Prefill_ || (params_.tilingData->hybridFeatures & HYBRID_PREFETCH_G1));
    if (computeReplay_) {
        // 输入已在 priming 中完成；本次没有 Dispatch producer，不能等待其被清零的 flag。
        gmmAddrInfo.dispatchToGmm1Flag = nullptr;
    }
    ProblemShape sliceProblemShape = expertContext.problemShape;
    Get<M_VALUE>(sliceProblemShape) = slice.rowCount;
    timer_.SetSlice(slice.expertIdx, slice.rowStartInExpert, slice.rowCount);
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) {
            timer_.StartSpan(OptimizedAscendTimer::AIV_GMM1_PROLOGUE);
        }
    }
    RunGmm1A8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, GMM1_TILE_M,
                EPILOGUE_TILE_M, false, true, FuseGateUp>(
        epilogueOp_, params_, sliceProblemShape, gmmAddrInfo, startBlockIdx, gmm1TileReadySequence,
        gmmExecutionConfig_.blockJob, static_cast<uint32_t>(slice.globalRowStart), slice.expertIdx,
        &gmm1CatlassContext_);
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) {
            timer_.EndSpan(OptimizedAscendTimer::AIV_GMM1_PROLOGUE);
        }
    }
    timer_.ClearSlice();
}

// 只由 AIV1 调用。复用原有分片、分核和完成边界。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::DispatchNextExpertSlice(
    ExpertTokenPosition& position, uint32_t& waveMGroupCount, uint64_t waveId, bool stridedSmall)
{
    if (dispatchAsync_.pending) {
        PublishDispatch(waveId);
        return;
    }
    // Publish the leading M tile as soon as its own stores complete, while retaining
    // the full wave for compute and activation scheduling.
    // Cap the planner itself: one hot expert may otherwise consume the
    // entire wave before the leading-group limit below is consulted.
    const bool leading = flashEp64_ && sharedExpertNum_ == 1U && position.globalTokenIndex == 0 &&
        (commonConfig_.tokenNum > 256U || HybridLeading(*params_.tilingData));
    // Two 18-tile groups can occupy all 32 cubes. Return to activation
    // once after those two releases, then coalesce the remaining DMA.
    const bool second = SecondDispatchGroup(*params_.tilingData, waveId, waveMGroupCount);
    const uint32_t issueLimit = leading || second ? waveMGroupCount + 1U : mGroupsPerWave_;
    ExpertTokenRange range = PlanAivRange(issueLimit,
        waveMGroupCount, position);
    // Decode: partition one wave, not each tiny expert. The range helper still publishes
    // ready for each owned expert after its MTE3 completes. Other AIV1 work stays in wave order.
    if (flashEp64_ && commonConfig_.tokenNum <= 256U && sharedExpertNum_ == 1U) {
        const uint32_t target = second ? issueLimit :
            (position.globalTokenIndex == 0U ? LeadingDispatchGroups() : mGroupsPerWave_);
        while (range.end.expertIdx < commonConfig_.moeExpertPerRank && waveMGroupCount < target) {
            const auto next = PlanAivRange(mGroupsPerWave_, waveMGroupCount, range.end);
            range.end = next.end;
        }
        timer_.SetWave(static_cast<int64_t>(waveId));
        timer_.StartSpan(OptimizedAscendTimer::AIV_DISPATCH_ISSUE);
        DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, false>(
            tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
            g_winRankAddr_, tokenDispatchScratch_, range);
        timer_.EndSpan(OptimizedAscendTimer::AIV_DISPATCH_ISSUE);
        position = range.end;
        return;
    }
    if (range.end.globalTokenIndex > range.begin.globalTokenIndex) {
        const ExpertSlice slice{range.begin.expertIdx, range.begin.tokenIndexInExpert,
                                static_cast<uint32_t>(range.end.globalTokenIndex - range.begin.globalTokenIndex),
                                range.begin.globalTokenIndex};
        // Prefix与两种消费者的工作区互不重叠，保持本launch的UB快照，不再从GM恢复。
        timer_.SetWave(static_cast<int64_t>(waveId));
        timer_.StartSpan(OptimizedAscendTimer::AIV_DISPATCH_ISSUE);
        // AIC-balance使用独立GMM1/GMM2游标；只映射通信job，不能修改计算游标或物理核号。
        auto dispatchJob = gmmExecutionConfig_.blockJob;
        {
            if (dispatchJob.totalJobs != 0U && dispatchJob.jobIndex < dispatchJob.totalJobs) {
                // 只轮转搬运 owner，不改 peer 配额或 GMM/SwiGLU 共用的物理核编号。
                // 同 wave 的所有 slice 使用同一偏移；取调度器 waveId，不依赖 timer。
                uint32_t shift = static_cast<uint32_t>(waveId % dispatchJob.totalJobs);
                dispatchJob.jobIndex = dispatchJob.jobIndex >= shift
                                           ? dispatchJob.jobIndex - shift
                                           : dispatchJob.jobIndex + dispatchJob.totalJobs - shift;
            }
        }
        // 小batch每核仅几行，直接二分源rank，避免空peer配额扫描；索引供给由公共Dispatch叶子负责。
        // 只改变行排列，token metadata 随行写出；GMM 和 Combine 的 slice/ready 边界不变。
        if (stridedSmall) {
            DispatchStridedSmallExpertSlice<ActivationType, QuantScaleOutType, GMM1_TILE_M>(
                tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
                g_winRankAddr_, tokenDispatchScratch_, slice, dispatchAsync_);
        } else if (ep8Dispatch_ || commonConfig_.tokenNum <= W4A8_SMALL_BATCH_MAX_TOKENS || flashEp64_) {
            DispatchExpertSlice<ActivationType, QuantScaleOutType, GMM1_TILE_M, false>(
                tokenDispatchConfig_, commonConfig_, dispatchJob, syncWorkspaceLayout_, params_, g_winRankAddr_,
                tokenDispatchScratch_, slice, &dispatchAsync_);
        } else {
            DispatchExpertSlice<ActivationType, QuantScaleOutType, GMM1_TILE_M, false, true>(
                tokenDispatchConfig_, commonConfig_, dispatchJob, syncWorkspaceLayout_, params_, g_winRankAddr_,
                tokenDispatchScratch_, slice, &dispatchAsync_);
        }
        timer_.EndSpan(OptimizedAscendTimer::AIV_DISPATCH_ISSUE);
    }
    // 这里提交issue游标；completed范围另存dispatchAsync_，下次访问真实完成后才发布ready。
    position = range.end;
}

// 量化提交和就绪发布分开；只在已有MTE3完成边界观察，不增加全局屏障。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RetireActivation()
{
    if (!activationPending_) return false;
    timer_.SetWave(OptimizedAscendTimer::NO_WAVE);
    const int boundary = timer_.BeginBoundary(OptimizedAscendTimer::AIV_SWIGLU_SYNC);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(static_cast<TEventID>(Aiv1AsyncEvents::ActivationDone));
    if (activationReadyFlag_ != nullptr) AscendC::AtomicAdd(activationReadyFlag_, 1);
    activationPending_ = false;
    timer_.EndBoundary(OptimizedAscendTimer::AIV_SWIGLU_SYNC, boundary);
    return true;
}

// 惰性枚举原 Wave 的 slice；SwiGLU 只重放 AIC 的独立 GMM1 分核游标，
// 即使本核没有当前 slice 的 tile，也不能漏掉它对后续分核起点的影响。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::NextAivSlice(AivTaskCursor& cursor,
                                                                                      AivTaskKind kind)
{
    const bool activation = kind == AivTaskKind::Activation;
    const uint32_t gmm1N =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));
    const auto& job = gmmExecutionConfig_.blockJob;
    while (true) {
        if (!HasWaveCapacity(cursor.position, cursor.mGroups) && cursor.mGroups != 0U) {
            cursor.mGroups = 0U;
            ++cursor.wave;
            UpdateGmmLoopCount(gmmLoopCount_, activation ? LoopCountIndex::GMM1 : LoopCountIndex::GMM2, cursor.wave);
        }
        if (cursor.position.expertIdx >= commonConfig_.moeExpertPerRank) {
            return false;
        }
        const uint32_t previousGroups = cursor.mGroups;
        cursor.slice = PlanAivRange(mGroupsPerWave_, cursor.mGroups, cursor.position);
        const uint32_t planned = static_cast<uint32_t>(cursor.slice.end.globalTokenIndex -
                                                        cursor.slice.begin.globalTokenIndex);
        const uint32_t rows = activation ? planned : DownRows(cursor.slice.begin.expertIdx, planned);
        if (rows < planned) {
            cursor.slice.end = cursor.slice.begin;
            cursor.slice.end.tokenIndexInExpert += rows;
            cursor.slice.end.globalTokenIndex += rows;
            cursor.mGroups = previousGroups + rows / GMM1_TILE_M;
        }
        cursor.position = cursor.slice.end;
        if (rows == 0U) {
            continue;
        }
        if (!activation) {
            return true;
        }
        cursor.tileCount = GetMGroupCountForRows(rows, GMM1_TILE_M) * gmm1N;
        cursor.nextTile = (job.jobIndex + job.totalJobs - cursor.startBlockIdx) % job.totalJobs;
        cursor.startBlockIdx = (cursor.startBlockIdx + cursor.tileCount) % job.totalJobs;
        if (cursor.nextTile < cursor.tileCount) {
            return true;
        }
    }
}

// 只探测本核下一个GMM1 tile；异步模式的GM序号仅表示已提交，随后由MTE2等待真实FIX完成。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::TryRunReadyActivation(AivTaskCursor& cursor,
                                                                                               int32_t& readySequence)
{
    const auto& begin = cursor.slice.begin;
    {
        auto flag = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagGmmToEpiloguePtr) +
                    static_cast<uint64_t>(gmmExecutionConfig_.blockJob.jobIndex) * INT_CACHELINE;
        if (AscendC::ReadGmByPassDCache(flag) < readySequence + 1) {
            return false;
        }
    }

    uint32_t rows = static_cast<uint32_t>(cursor.slice.end.globalTokenIndex - begin.globalTokenIndex);
    ExpertContext expertContext = CreateExpertContext(commonConfig_);
    expertContext.expertIdx = begin.expertIdx;
    expertContext.globalTokenStartIndex = begin.globalTokenIndex - begin.tokenIndexInExpert;
    Get<M_VALUE>(expertContext.problemShape) = rows;
    GMMAddrInfo addr{};
    uint32_t tilesPerM =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));
    UpdateMoeExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                    A_ELEMS_PER_BYTE, true>(
        gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, epilogueOp_, addr,
        expertContext, begin.tokenIndexInExpert, tilesPerM);
    addr.timer = timer_.Enabled() ? &timer_ : nullptr;
    timer_.SetWave(static_cast<int64_t>(cursor.wave));
    timer_.SetSlice(begin.expertIdx, begin.tokenIndexInExpert, rows);
    if constexpr (ASYNC_GMM1) {
        // issued探测成功才排入等待，避免抢占AIV1后阻止尚未提交任务所需的Dispatch。
        Gmm1AsyncCompletion::WaitConsumer(readySequence);
    }
    activationReadyFlag_ = RunReadyGmm1ActivationTileA8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType,
                                                          QuantScaleOutType, GMM1_TILE_M, FuseGateUp>(
        epilogueOp_, expertContext.problemShape, addr, gmmExecutionConfig_.blockJob, cursor.nextTile,
        static_cast<uint32_t>(begin.globalTokenIndex), OptimizedAscendTimer::AIV_SWIGLU_ISSUE, true);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(static_cast<TEventID>(Aiv1AsyncEvents::ActivationDone));
    activationPending_ = true;
    timer_.ClearSlice();
    if constexpr (ASYNC_GMM1) {
        // 归还事件槽；输出GM独立寻址不复用，SwiGLU的读入/量化/写出均保持原依赖。
        Gmm1AsyncCompletion::ReleaseConsumer(readySequence);
    }
    {
        ++readySequence;
    }
    return true;
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::TryRunReadyCombine(const AivTaskCursor& cursor)
{
    const auto& begin = cursor.slice.begin;
    uint32_t rows = static_cast<uint32_t>(cursor.slice.end.globalTokenIndex - begin.globalTokenIndex);
#if ACLSHMEM_UDMA_SUPPORTED
    if (peerPut_) {
        auto ready = GetTokenCombineReadyCounter(params_, begin.expertIdx, begin.tokenIndexInExpert);
        if (AscendC::ReadGmByPassDCache(ready) <
            static_cast<int32_t>(GetTokenCombineProducerCount(commonConfig_, waveCombineJob_, rows))) return false;
        // Slices are consumed in order. For a short slice its number
        // of producers is exactly the advance of the round-robin cursor.
        this->observedProducers_ += GetTokenCombineProducerCount(commonConfig_, waveCombineJob_, rows);
        timer_.SetWave(static_cast<int64_t>(cursor.wave));
        timer_.SetSlice(begin.expertIdx, begin.tokenIndexInExpert, rows);
        postedPeers_ |= SendFlashPeerSlice(
            commonConfig_, params_, tokenDispatchScratch_.cumsumInfoTensor, waveCombineJob_.jobIndex, queueMask_,
            begin.expertIdx, static_cast<uint32_t>(begin.globalTokenIndex), rows, waveCombineBuffers_,
            waveCombineScratch_, combineRowSequence_, timer_);
        timer_.ClearSlice();
        return true;
    }
#endif
    // 只轮换当前 AIV1 的通信任务，不修改成员中的物理核编号。
    // 输入是 Combine 自己的逻辑 wave（cursor.wave），不是当前 Dispatch/GMM1 的进度；
    // GMM2 滞后一轮时，使用其他阶段的 wave 会把同一批输出分给错误的 owner。
    // GMM2计算核方向与通信owner轮换都不改变slice身份和实际生产核数量。
    auto combineJob = waveCombineJob_;
    if (combineJob.totalJobs != 0U && combineJob.jobIndex < combineJob.totalJobs) {
        uint32_t shift = static_cast<uint32_t>(cursor.wave % combineJob.totalJobs);
        // 与 Dispatch 相同：物理核 c 在 wave w 执行逻辑核 (c-w) mod 核数 的连续行任务。
        // 条件减法避免无符号下溢；先取模再转换，保证较大的 wave 编号也能正确轮换。
        combineJob.jobIndex = combineJob.jobIndex >= shift ? combineJob.jobIndex - shift
                                                           : combineJob.jobIndex + combineJob.totalJobs - shift;
    }
    // 本次只重映射完整任务，不新增 peer 分段。结合原有全局行前缀，等价首 owner 为
    // (sliceGlobalRowStart + cursor.wave) mod 核数；同 wave 跨专家的 slice 使用同一偏移。
    // 空任务判断必须使用轮换后的 owner，否则小 batch/尾片可能被错误跳过而漏发。
    WorkRange owned = GetWaveCombineOwnedRange(combineJob, rows, begin.globalTokenIndex);
    if (owned.count == 0U) {
        return true;
    }
    // 只读取当前 expert/slice 的计数；不同 slice 不共用槽，快核后续通知不能代偿慢核。
    // 没就绪就返回，让优先级调度器继续 SwiGLU/Dispatch，不能在探测函数里阻塞。
    auto ready = GetTokenCombineReadyCounter(params_, begin.expertIdx, begin.tokenIndexInExpert);
    if (AscendC::ReadGmByPassDCache(ready) <
        static_cast<int32_t>(GetTokenCombineProducerCount(commonConfig_, waveCombineJob_, rows))) {
        return false;
    }
    ExpertContext expertContext = CreateExpertContext(commonConfig_);
    expertContext.expertIdx = begin.expertIdx;
    expertContext.globalTokenStartIndex = begin.globalTokenIndex - begin.tokenIndexInExpert;
    timer_.SetWave(static_cast<int64_t>(cursor.wave));
    // 将就绪检查使用的同一份 job 传给实际发送，保证判定和发送的行范围一致。
    // 当前 slice 已检查就绪，模板 true 跳过发送入口内的重复等待。计数只增不减，
    // 到本次算子结束前不会重置，因此检查与发送之间无需再次轮询。
    // timer 仍记录物理核；完整行发送及 UB 排空规则保持原样。
    RunTokenCombineSlice<true>(commonConfig_, combineJob, params_, expertContext, begin.tokenIndexInExpert, rows,
                               timer_, waveCombineScratch_, &waveCombineBuffers_, &combineRowSequence_);
    return true;
}

// 完成流只枚举本核实际生产的 slice；空核也推进分核游标，避免消费不存在的 FULL。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::NextGmm2CompletionSlice(AivTaskCursor& cursor)
{
    const auto& job = gmmExecutionConfig_.blockJob;
    const uint32_t nTiles = Ops::Base::CeilDiv(commonConfig_.tokenHiddenDim, uint32_t(L1_TILE_N));
    while (NextAivSlice(cursor, AivTaskKind::Combine)) {
        const uint32_t rows =
            static_cast<uint32_t>(cursor.slice.end.globalTokenIndex - cursor.slice.begin.globalTokenIndex);
        const uint32_t tiles = GetMGroupCountForRows(rows, GMM1_TILE_M) * nTiles;
        const bool owns =
            GetGmmFirstOwnedTile(job.jobIndex, job.totalJobs, cursor.startBlockIdx, reverseDown_) < tiles;
        cursor.startBlockIdx = (cursor.startBlockIdx + tiles) % job.totalJobs;
        if (owns) return true;
    }
    return false;
}

// issued 只允许排入本 slice 的真实 FIX 等待；完成后仅为该 slice 贡献一次 ready。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::TryReceiveGmm2Completion(
    const AivTaskCursor& cursor, int32_t& completedSequence)
{
    const auto& job = gmmExecutionConfig_.blockJob;
    auto issued = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagGmm2IssuedPtr) +
                  static_cast<uint64_t>(job.jobIndex) * INT_CACHELINE;
    if (!Gmm2AivCompletion::IsIssued(issued, completedSequence + 1)) return false;
    const auto& begin = cursor.slice.begin;
    timer_.SetWave(static_cast<int64_t>(cursor.wave));
    timer_.SetSlice(begin.expertIdx, begin.tokenIndexInExpert,
                    cursor.slice.end.globalTokenIndex - begin.globalTokenIndex);
    {
        OptimizedAscendTimerWaitScope wait(timer_.Enabled() ? &timer_ : nullptr,
                                           OptimizedAscendTimer::AIV_COMBINE_WAIT);
        Gmm2AivCompletion::WaitConsumer();
    }
    NotifyTokenCombineSliceReady<true>(params_, begin.expertIdx, begin.tokenIndexInExpert);
    Gmm2AivCompletion::ReleaseConsumer();
    ++completedSequence;
    timer_.ClearSlice();
    return true;
}

// 三套UB常驻后，每轮推进一个就绪激活，再交替服务Dispatch/Combine。
// Combine未就绪时退回Dispatch；只有已提交完整Wave的FIX事件可以进入完成等待。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::ProcessAiv1PriorityStages(
    int32_t& readySequence)
{
#if ACLSHMEM_UDMA_SUPPORTED
    if (peerPut_) {
        queueMask_ = FlashPeerQueueMask(commonConfig_.rankId, params_.tilingData->dispatchRanksPerNode,
                                        waveCombineJob_.jobIndex);
    }
#endif
    ExpertTokenPosition dispatch{};
    if (computeReplay_) {
        dispatch.expertIdx = commonConfig_.moeExpertPerRank;
    }
    uint32_t dispatchGroups = LeadGroupBias();
    // Start the first transfer before walking the activation and completion queues.
    if (flashEp64_ && commonConfig_.tokenNum <= 256U && sharedExpertNum_ == 1U) {
        DispatchNextExpertSlice(dispatch, dispatchGroups, 0U);
        if (dispatchGroups == LeadingDispatchGroups() && dispatchGroups < mGroupsPerWave_ &&
            dispatch.expertIdx < commonConfig_.moeExpertPerRank) {
            DispatchNextExpertSlice(dispatch, dispatchGroups, 0U);
        }
    }
    // Launch the leading copy before walking unrelated consumer cursors.
    // Keep the existing pending descriptor and retire only after the stores.
    if (flashEp64_ && commonConfig_.tokenNum > 256U && sharedExpertNum_ == 1U) {
        DispatchNextExpertSlice(dispatch, dispatchGroups, 0U);
    }
    AivTaskCursor activation{}, combine{};
    activation.mGroups = combine.mGroups = LeadGroupBias();
    activation.startBlockIdx = firstG1_;
    bool hasActivation = NextAivSlice(activation, AivTaskKind::Activation);
    bool hasCombine = !computeReplay_ && NextAivSlice(combine, AivTaskKind::Combine);
    SharedActivationCursor shared{};
    shared.done = sharedExpertNum_ == 0U;
    AivTaskCursor completion{};
    completion.mGroups = LeadGroupBias();
    completion.startBlockIdx = firstG2_;
    bool hasCompletion = NextGmm2CompletionSlice(completion);
    int32_t completedSequence = 0;
    Gmm2AivCompletion::InitConsumer();
    if constexpr (ASYNC_GMM1) Gmm1AsyncCompletion::InitConsumer();
    // 一次初始化、逐块消费/归还，最后统一消费末个credit。初始化也覆盖零激活路径。
    Aiv1ActivationUb::Init();
    uint64_t dispatchWave = 0U;
    // Retire each leading MTE3 transfer before a potentially blocking FIX consumer.
    if (ep8Dispatch_) {
        while (dispatch.expertIdx < commonConfig_.moeExpertPerRank && dispatchGroups < mGroupsPerWave_) {
            DispatchNextExpertSlice(dispatch, dispatchGroups, dispatchWave);
            if (dispatchAsync_.pending) PublishDispatch(dispatchWave);
        }
    }
    const bool independent = ep8Dispatch_ || HybridProgress(*params_.tilingData);
    bool preferCombine = false;
    while (hasActivation || activationPending_ || hasCombine || !shared.done || dispatchAsync_.pending ||
           dispatch.expertIdx < commonConfig_.moeExpertPerRank || hasCompletion) {
        // DispatchDone is distinct from activation and the Combine ring.
        // Publish only after MTE3, before a FIX consumer can stall progress.
        if (independent && dispatchAsync_.pending) {
            PublishDispatch(dispatchWave);
        }
        bool progressed = RetireActivation();
        if (progressed && shared.nextRoutedCompletionCoversShared) {
            this->PublishSharedStore(shared);
            shared.nextRoutedCompletionCoversShared = false;
        }
        // Do not park a ready Dispatch behind a blocking FIX consumer.
        if (flashEp64_ && dispatchAsync_.pending && commonConfig_.tokenNum > 256U &&
            commonConfig_.tokenNum <= 512U && sharedExpertNum_ == 1U) {
            DispatchNextExpertSlice(dispatch, dispatchGroups, dispatchWave);
            progressed = true;
        }
        // 此时 AIC 已通过该 Wave 全部输入 ready；保留原激活/Dispatch/Combine 的轮转公平性。
        // FIX队列里排在该GMM2之前的GMM1必须已安排消费，避免Scalar等待FULL反过来堵住EMPTY归还。
        // 非lag先消费同wave；lag先消费下一wave。更后面的激活不属于该完成事件的前置依赖。
        const bool priorActivation =
            hasActivation &&
            activation.wave <= completion.wave + static_cast<uint64_t>(UseGmm2WaveLag(commonConfig_.tokenNum));
        if (hasCompletion && !priorActivation && TryReceiveGmm2Completion(completion, completedSequence)) {
            hasCompletion = NextGmm2CompletionSlice(completion);
            progressed = true;
        }
        if (hasActivation && TryRunReadyActivation(activation, readySequence)) {
            shared.nextRoutedCompletionCoversShared = shared.sharedStorePending;
            activation.nextTile += gmmExecutionConfig_.blockJob.totalJobs;
            if (activation.nextTile >= activation.tileCount) {
                hasActivation = NextAivSlice(activation, AivTaskKind::Activation);
            }
            progressed = true;
        }
        if (!shared.done && !shared.sharedStorePending &&
            TryRunSharedExpertActivation(shared, hasActivation && flashEp64_ &&
                commonConfig_.tokenNum > 256U && sharedExpertNum_ == 1U)) {
            progressed = true;
        }
        const bool hasDispatch = dispatchAsync_.pending || dispatch.expertIdx < commonConfig_.moeExpertPerRank;
        const bool combined = hasCombine && (preferCombine || !hasDispatch) && TryRunReadyCombine(combine);
        if (combined) {
            hasCombine = NextAivSlice(combine, AivTaskKind::Combine);
            preferCombine = false;
            progressed = true;
        }
        // One ready return and one dispatch step per turn. Keep activation
        // and FIX completion ahead of both, including when the last wave drains.
        if (hasDispatch && (independent || !combined)) {
            if (!dispatchAsync_.pending && dispatchGroups >= mGroupsPerWave_) {
                dispatchGroups = 0U;
                ++dispatchWave;
            }
            DispatchNextExpertSlice(dispatch, dispatchGroups, dispatchWave);
            preferCombine = true;
            progressed = true;
        }
        if (progressed) {
            continue;
        }
        // 没有可执行任务才退避；不能进入 Combine 的阻塞等待，否则可能挡住 GMM2 所需的 SwiGLU。
        int64_t start = AscendC::GetSystemCycle();
        while (AscendC::GetSystemCycle() - start < GM_FLAG_POLL_BACKOFF_CYCLES) {
        }
    }
    // 生命周期的唯一收尾。先前slice的ready已发布；不重置仍在飞行的cursor或复用事件。
    Aiv1ActivationUb::Finish();
    DrainDispatchCopyBuffers<ActivationType, QuantScaleOutType, false>(tokenDispatchConfig_, params_,
                                                                       tokenDispatchScratch_, dispatchAsync_.progress);
#if ACLSHMEM_UDMA_SUPPORTED
    if (!this->dualQuiet_) QuietFlashPeerQueues(waveCombineJob_.jobIndex, postedPeers_, timer_);
#endif
    DrainCombineRowBuffers(combineRowSequence_, waveCombineBuffers_.rowBufferCount, waveCombineBuffers_.eventBase);
    timer_.ClearSlice();
    timer_.SetWave(OptimizedAscendTimer::NO_WAVE);
}

// 消费一个已完成 Wave 的 GMM2/Combine（调度本体在基类 RunGmm2CombineForExpert）。
// Wave 在专家内结束时需包含该专家；在专家边界结束时，waveEndPosition 已指向下一专家。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunGmm2CombineForWaveRange(
    const ExpertWaveRange& wave, ExpertContext& gmm2ExpertContext, GMMAddrInfo& gmm2AddrInfo, uint32_t& startBlockIdx)
{
    const auto& waveBeginPosition = wave.begin;
    const auto& waveEndPosition = wave.end;
    uint32_t waveGmm2ExpertEndExclusive =
        waveEndPosition.expertIdx + (waveEndPosition.tokenIndexInExpert == 0U ? 0U : 1U);
    if constexpr (ASYNC_GMM1) {
        // AIC/AIV0 使用完全相同的 L1/L0/UB 布局；不排空、不重置槽号。
        gmm1CatlassContext_.HandoffTo(gmm2WaveContext_);
    }
    for (uint32_t expertIdx = waveBeginPosition.expertIdx; expertIdx < waveGmm2ExpertEndExclusive; ++expertIdx) {
        const bool startsAtExpertBoundary =
            expertIdx != waveBeginPosition.expertIdx || waveBeginPosition.tokenIndexInExpert == 0U;
        // WAVE 从专家起点开始时，准备该专家的 GMM2 状态；跨 WAVE slice 沿用已有状态。
        if (startsAtExpertBoundary) {
            if (uniform128_) UpdateExpertContext(gmm2ExpertContext, expertIdx, 128U);
            else this->PrepareGmmExpertContext(gmm2ExpertContext, expertIdx);
        }
        const uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm2ExpertContext.problemShape));
        const ExpertSlice original =
            GetExpertSliceInWave(wave, expertIdx, expertTokenCount, gmm2ExpertContext.globalTokenStartIndex);
        uint32_t offset = 0U;
        while (offset < original.rowCount) {
            const uint32_t left = original.rowCount - offset;
            const uint32_t count = DownRows(expertIdx, left);
            const ExpertSlice slice{expertIdx, original.rowStartInExpert + offset, count,
                                    original.globalRowStart + offset};
            offset += count;
            const auto& job = gmmExecutionConfig_.blockJob;
            const uint32_t tiles = GetMGroupCountForRows(slice.rowCount, GMM1_TILE_M) *
                                   Ops::Base::CeilDiv(commonConfig_.tokenHiddenDim, uint32_t(L1_TILE_N));
            const bool owns =
                GetGmmFirstOwnedTile(job.jobIndex, job.totalJobs, startBlockIdx, reverseDown_) < tiles;
            this->template RunGmm2CombineForExpert<FuseGateUp>(gmm2ExpertContext, slice, gmm2AddrInfo, startBlockIdx,
                                                               gmm2WaveContext_, reverseDown_);
            if constexpr (g_coreType == AIC) {
                if (owns) {
                    // FULL 排在本 slice 的全部 FIX 后、下一个 slice 的输出前；不排空到 Scalar。
                    auto issued = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagGmm2IssuedPtr) +
                                  static_cast<uint64_t>(job.jobIndex) * INT_CACHELINE;
                    Gmm2AivCompletion::PublishCompleted(issued, ++gmm2IssuedSequence_);
                }
            }
        }
    }

    if constexpr (ASYNC_GMM1) {
        gmm2WaveContext_.HandoffTo(gmm1CatlassContext_);
    }
}

// count 表由 AIV1 准备；计算侧只等待一次元数据发布，不增加全核屏障。
// 非量化 Combine 的 AIV1 独立推进；其余角色进入确定顺序的 GMM Wave 流水。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::ProcessMoeExpertStages(
    int32_t& gmm1TileReadySequence)
{
    // GMM1/GMM2 交错流水只记录一次阶段入口，各 Wave 完成轮次由独立计数记录。
    exceptionDump_.UpdateStage(MegaMoeOptimizedImpl::Stage::MOE_GMM1_ACTIVATION);
    DispatchBuffInit();
#if ACLSHMEM_UDMA_SUPPORTED
    if constexpr (g_coreType == AIV) {
        peerPut_ = !computeReplay_ && UseFlashPeerRows(*params_.tilingData, waveCombineJob_.totalJobs) &&
                   HasFlashPeerQueues();
        // S0 keeps the standard output handshake after every owner drains its
        // queues. S1 may overlap the final quiet with the existing SO protocol.
        this->peerExport_ = peerPut_ && sharedExpertNum_ == 1U;
    }
#endif
    uint32_t groupsMod32 = 0U;
    if (!computeReplay_) {
        const int32_t produced = PrepareMoeExpertTokenCountTable<false, true, GMM1_TILE_M>(
            commonConfig_, countWorkspace_, params_, tokenDispatchScratch_, ep8Prefill_);
        // Only AIV1 can return a nonzero publication. All external readers
        // still wait for the matching local table before using GM counts.
        const int32_t readyState = produced != 0 ? produced : WaitForMoeExpertTokenCountReady(
            params_.workspaceInfo.flagSendCntCalToUpdParamsPtr, countWorkspace_, 0U);
        uniform128_ = ep8Prefill_ && (readyState & EP8_UNIFORM_128) != 0;
        groupsMod32 = (static_cast<uint32_t>(readyState) >> 2U) & 31U;
        if (readyState == 1) {
            // 本rank无routed任务，不创建空wave和三个逐专家游标。
            // shared与跨卡输出握手仍必须执行；不能直接返回整个kernel。
            if constexpr (g_coreType == AIV) {
                if (GetSubBlockIdx() == 1U && sharedExpertNum_ > 0U) {
                    SharedActivationCursor shared{};
                    Aiv1ActivationUb::Init();
                    while (!shared.done) {
                        TryRunSharedExpertActivation(shared);
                    }
                    Aiv1ActivationUb::Finish();
                }
            }
            return;
        }
    }
    AssignRoutedOrigins(groupsMod32);
    if (ep8Prefill_) {
        // 4 x 18 shared tasks leave 8 owners ahead. 48 x 18 routed tasks fill complete rounds.
        firstG1_ = 8U;
        firstG2_ = firstG1_;
    }
#if ACLSHMEM_UDMA_SUPPORTED
    if constexpr (g_coreType == AIV) {
        // Both siblings follow the same nonempty local table. In this
        // branch SHMEM peers have distinct queues and one owner
        // retains both queues until after the final output stage.
        this->dualQuiet_ = this->peerExport_;
    }
#endif
    // routed调度统一走Wave；数据完成仍由各stage内部的真实依赖保证。
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            ProcessAiv1PriorityStages(gmm1TileReadySequence);
            return;
        }
    }
    ProcessGmmWaves(gmm1TileReadySequence);
}

// 只推进一个专家 slice。wave.end 是下一位置，slice 则固定本次计算的专家身份和范围。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunNextGmm1Slice(
    ExpertWaveRange& wave, uint32_t& usedMGroups, ExpertContext& gmm1ExpertContext, GMMAddrInfo& gmm1AddrInfo,
    uint32_t& startBlockIdx, int32_t& readySequence, uint64_t waveId)
{
    if (wave.end.tokenIndexInExpert == 0U) {
        if (uniform128_) UpdateExpertContext(gmm1ExpertContext, wave.end.expertIdx, 128U);
        else this->PrepareGmmExpertContext(gmm1ExpertContext, wave.end.expertIdx);
    }
    const uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm1ExpertContext.problemShape));
    const ExpertSlice slice =
        TakeNextExpertSliceInWave<GMM1_TILE_M>(expertTokenCount, mGroupsPerWave_, usedMGroups, wave.end);
    if (slice.rowCount != 0U) {
        wave.lastActiveExpert = slice.expertIdx;
        const uint32_t tilesPerMGroup =
            Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));
        timer_.SetWave(static_cast<int64_t>(waveId));
        RunGmm1ActivationForExpert(gmm1ExpertContext, slice, gmm1AddrInfo, startBlockIdx, readySequence,
                                   tilesPerMGroup);
    }
}

// 返回本 Wave 的固定边界，调用者用它立即执行 GMM2 或保存为 pendingWave。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline ExpertWaveRange MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunGmm1Wave(
    ExpertTokenPosition& gmm1Cursor, ExpertContext& gmm1ExpertContext, GMMAddrInfo& gmm1AddrInfo,
    uint32_t& startBlockIdx, int32_t& readySequence, uint64_t waveId)
{
    ExpertWaveRange wave{gmm1Cursor, gmm1Cursor, commonConfig_.moeExpertPerRank};

    uint32_t usedMGroups = waveId == 0U ? LeadGroupBias() : 0U;
    while (HasWaveCapacity(wave.end, usedMGroups)) {
        RunNextGmm1Slice(wave, usedMGroups, gmm1ExpertContext, gmm1AddrInfo, startBlockIdx, readySequence, waveId);
    }
    gmm1Cursor = wave.end;
    return wave;
}

// AIC/AIV0 同序推进 GMM1/Prologue、GMM2/Prologue；数据就绪仍由各 stage 内部的 flag 保证。
// 所有EP在BS>=384时滞后一波，最后补齐G2。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::ProcessGmmWaves(int32_t& gmm1TileReadySequence)
{
    uint64_t gmm1Count = 0U;
    uint64_t gmm2Count = 0U;

    // 完整专家元数据与本次 slice 分开：跨 Wave 复用专家状态，不把 slice 行数写回专家总行数。
    ExpertContext gmm1ExpertContext = CreateExpertContext(commonConfig_);
    ExpertContext gmm2ExpertContext = CreateExpertContext(commonConfig_);
    GMMAddrInfo gmm1AddrInfo{};
    GMMAddrInfo gmm2AddrInfo{};
    gmm2AddrInfo.prefetchWeightScale = ep8Prefill_ || (params_.tilingData->hybridFeatures & HYBRID_PREFETCH_G2);

    // 两阶段各自跨专家、跨 Wave 轮转。GMM1 从物理核 0 正向分配，
    // GMM2同向分配；完成发布使用同一个方向常量。
    uint32_t gmm1StartBlockIdx = firstG1_;
    uint32_t gmm2StartBlockIdx = firstG2_;

    // 小BS保留较早的下游启动；阈值按本卡实际BS，不按容量或专家接收行数判断。
    const bool gmm2LagActive = UseGmm2WaveLag(commonConfig_.tokenNum);
    ExpertWaveRange pendingWave{{}, {}, commonConfig_.moeExpertPerRank};

    // cursor 总是指向下一待规划位置；本次计算使用 TakeNextExpertSliceInWave 返回的固定 slice。
    ExpertTokenPosition gmm1Cursor{};
    while (gmm1Cursor.expertIdx < commonConfig_.moeExpertPerRank) {
        const ExpertWaveRange wave = RunGmm1Wave(gmm1Cursor, gmm1ExpertContext, gmm1AddrInfo, gmm1StartBlockIdx,
                                                 gmm1TileReadySequence, gmm1Count);
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM1, ++gmm1Count);
        // 非滞后路径消费当前 Wave；滞后路径从第二轮起消费上一 Wave，首轮只保存边界。
        if (!gmm2LagActive || gmm1Count > 1U) {
            const ExpertWaveRange& gmm2Wave = gmm2LagActive ? pendingWave : wave;
            timer_.SetWave(static_cast<int64_t>(gmm2Count));
            RunGmm2CombineForWaveRange(gmm2Wave, gmm2ExpertContext, gmm2AddrInfo, gmm2StartBlockIdx);
            UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
        }
        if (gmm2LagActive) {
            pendingWave = wave;
        }
    }
    // 计算侧补跑最后一个 Wave；非量化 AIV1 仍按自己的 ready 游标发送 Combine。
    if (gmm2Count < gmm1Count) {
        timer_.SetWave(static_cast<int64_t>(gmm2Count));
        RunGmm2CombineForWaveRange(pendingWave, gmm2ExpertContext, gmm2AddrInfo, gmm2StartBlockIdx);
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
    }
    if constexpr (ASYNC_GMM1) {
        // AIV1 已消费最后的 GMM2 完成事件后，才回收流水的物理资源。
        if constexpr (g_coreType == AIC) Gmm2AivCompletion::DrainProducer();
        gmm1CatlassContext_.End();
        if constexpr (g_coreType == AIC) Gmm1AsyncCompletion::DrainProducer();
    }
    // Keep the 20-column Flash shared down projection behind the last
    // routed tile. AIC and its AIV0 use the same final GMM2 cursor.
    if (flashEp64_ && !reverseDown_ && sharedExpertNum_ == 1U &&
        gmmExecutionConfig_.blockJob.totalJobs == 32U) {
        this->sharedDownStart_ = gmm2StartBlockIdx;
    }
    timer_.SetWave(OptimizedAscendTimer::NO_WAVE);
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::Process()
{
    // Keep both shared projections, the dispatch owner and all consumers on the same schedule.
    const auto bs = commonConfig_.tokenNum;
    const bool flash = !computeReplay_ && UseFlashA8W4Wave(*params_.tilingData);
    flashEp64_ = flash && commonConfig_.worldSize == 64U;
    ep8Dispatch_ = flash && FuseGateUp && params_.inputScaleGmAddr != nullptr &&
                   commonConfig_.worldSize == 8U && bs >= 32U && (bs & (bs - 1U)) == 0U &&
                   sharedExpertNum_ == 1U && gmmExecutionConfig_.blockJob.totalJobs == 32U;
    ep8Prefill_ = ep8Dispatch_ && bs == 1024U;
    // Only the AIV1 cursors reuse the current launch's capped prefix.
    // Replay has no count preparation and must keep reading the GM table.
    dispatchAsync_.ep8ResidentPrefix =
        ep8Dispatch_ || (!computeReplay_ && UseLocalSingleExpertDecode(params_.tilingData));
    this->ProcessWave(*this);
}

}  // namespace MegaMoeOptimizedImpl

#undef TemplateMegaMoeA8W4WaveTypeClass
#undef TemplateMegaMoeA8W4WaveTypeFunc

#endif
