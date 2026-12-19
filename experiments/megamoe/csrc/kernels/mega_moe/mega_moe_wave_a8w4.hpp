// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

/*!
 * \file mega_moe_wave_a8w4.h
 * \brief MegaMoe A8W4 动态 Wave 调度
 */

#ifndef MEGA_MOE_WAVE_A8W4_H
#define MEGA_MOE_WAVE_A8W4_H

#include "kernels/mega_moe_common/common/mega_moe_utils.hpp"
#include "mega_moe_arch35.hpp"
#ifdef DEEPEP_EP32_NATIVE
#include "kernels/mega_moe_ep32/direct96/layout.hpp"
#endif

namespace MegaMoeImpl {

#ifdef DEEPEP_EP32_NATIVE
// The cursor is global to a wave. Exchanges affect one physical core's current task only.
struct DecodeSchedule {
    uint32_t cores, up, down, groups;
    __aicore__ inline uint32_t Limit(uint32_t wave) const
    {
        const uint32_t first = (3U * cores + up - 1U) / up;
        return first + (wave == 1 && (first + 1U) * up <= 4U * cores);
    }
    __aicore__ inline uint32_t Width() const
    {
        return down > up && down + 2U * (down - up) <= cores ? down - up : 0U;
    }
    __aicore__ inline uint32_t Reverse(uint32_t wave, uint32_t count, uint32_t cursor, bool last) const
    {
        const uint32_t width = Width(), rem = count * down % cores;
        if (!wave) return count == Limit(wave) ? width : 0U;
        if (width && wave == 1 && count == Limit(wave)) return 0;
        const uint32_t correction = last && rem >= width && cursor >= width ? width : 0U;
        return (2U * cores - cursor - rem + correction) % cores;
    }
    __aicore__ inline uint32_t Exchange(uint32_t wave, uint32_t count, uint32_t index,
                                       uint32_t start, uint32_t core) const
    {
        const uint32_t w = Width();
        if (!w) return start;
        uint32_t lo = 0, hi = cores - down - w;
        if (count == Limit(wave)) {
            if (index != (wave ? count / 2U : count - 1U)) return start;
        } else {
            if (!wave || index) return start;
            const uint32_t r = count * down % cores, b = (2U * cores - start - r) % cores;
            if (r < w || b + w > cores) return start;
            if (b + r <= cores - w) {
                lo = b;
                hi = cores - w;
            } else if (b + r >= cores) {
                lo = b + r - cores;
                hi = b;
            } else return start;
        }
        if (lo + w > hi || hi + w > cores) return start;
        if (core - lo < w) return (start + hi - lo) % cores;
        if (core - hi < w) return (start + cores - hi + lo) % cores;
        return start;
    }
    __aicore__ inline bool BetweenIssues(uint32_t served) const
    {
        return cores && served < groups && served + 2U >= groups;
    }
    __aicore__ inline bool ShortPrefix(uint32_t done, uint32_t rows) const
    {
        return rows > 32U && rows <= 48U && done + (cores + down - 1U) / down > groups;
    }
    __aicore__ inline uint32_t FirstOwner(uint32_t done, uint32_t normal) const
    {
        if (groups - done >= (2U * cores + up - 1U) / up) return normal;
        const uint32_t offset = groups * up % cores, cap = cores > up ? cores - up : cores;
        return offset < cap ? offset : cap;
    }
};
#endif

#define TemplateMegaMoeA8W4WaveTypeClass                                                                    \
    typename XType, typename OutputType, typename TopkWeightsType, typename Weight1Type, int32_t QuantMode, \
        int32_t CombineQuantMode, bool TopkWeightsPrefetch, bool FuseGateUp
#define TemplateMegaMoeA8W4WaveTypeFunc \
    XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode, TopkWeightsPrefetch, FuseGateUp

template <TemplateMegaMoeA8W4WaveTypeClass>
class MegaMoeA8W4Wave : public MegaMoe<XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode,
                                       TopkWeightsPrefetch> {
private:
    using MegaMoeBase =
        MegaMoe<XType, OutputType, TopkWeightsType, Weight1Type, QuantMode, CombineQuantMode, TopkWeightsPrefetch>;
    friend MegaMoeBase;

public:
    using MegaMoeBase::Init;
    __aicore__ inline void Process();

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

    using Gmm1Config =
        GmmKernel::Config<true, 0, QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, false,
                          TopkWeightsPrefetch, false, false, false, true, FuseGateUp>;
    GmmKernel::CatlassGmm1<typename Gmm1Config::ProblemConfig> gmm1CatlassContext_;

    using MegaMoeBase::commonConfig_;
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
#ifdef DEEPEP_EP32_NATIVE
        uint32_t done = 0;
#endif
        uint32_t startBlockIdx = 0U;
        uint32_t nextTile = 0U;
        uint32_t tileCount = 0U;
    };
#ifdef DEEPEP_MEGAMOE_ROCE
    CrossExpertCombinePipeline combinePipeline_;
#endif
    __aicore__ inline auto RoutedPipeline()
    {
#ifdef DEEPEP_MEGAMOE_ROCE
        if constexpr (FuseGateUp && !TopkWeightsPrefetch && CombineQuantMode == COMBINE_NO_QUANT &&
                      std::is_same_v<QuantOutType, ActivationQuantOutType>) {
            return params_.tilingData->bf16Decode ? &gmm1CatlassContext_ : nullptr;
        } else
#endif
        {
            return nullptr;
        }
    }
#ifdef DEEPEP_MEGAMOE_ROCE
    __aicore__ inline __gm__ int32_t* RoutedConsumed()
    {
        return RoutedPipeline() == nullptr ? nullptr :
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.routedConsumedPtr) +
                gmmExecutionConfig_.blockJob.jobIndex * INT_CACHELINE;
    }
#endif
    __aicore__ inline uint32_t ExpertEnd() const
    {
#ifdef DEEPEP_EP32_NATIVE
        if (schedule_.cores) return activeEnd_;
#endif
        return commonConfig_.moeExpertPerRank;
    }
    __aicore__ inline bool NextAivSlice(AivTaskCursor& cursor, bool activation);
#ifdef DEEPEP_MEGAMOE_ROCE
    __aicore__ inline bool IsActivationReady(const AivTaskCursor& cursor, int32_t readySequence, bool* direct = nullptr);
    __aicore__ inline void RunReadyActivation(const AivTaskCursor& cursor, int32_t& readySequence, bool direct);
#else
    __aicore__ inline bool TryRunReadyActivation(const AivTaskCursor& cursor, int32_t& readySequence);
#endif
    __aicore__ inline bool TryRunReadyCombine(const AivTaskCursor& cursor, bool& issued);
    __aicore__ inline void ProcessAiv1PriorityStages(int32_t& readySequence);
#ifdef DEEPEP_EP32_NATIVE
    ExpertTokenPosition openingEnd_{};
    uint32_t openingGroups_ = 0U;

    __aicore__ inline bool CanStartE0() const
    {
        const auto& cfg = tokenDispatchConfig_.bufferConfig;
        return countWorkspace_.shared && NativeSplitFirstWave(params_.tilingData) &&
               (!commonConfig_.sharedExpertNum || this->sharedPolicy_.decode) &&
               gmmExecutionConfig_.blockJob.totalJobs == 28U && params_.workspaceInfo.metaInfoPtr &&
               params_.workspaceInfo.cumsumInfoPtr && cfg.bufferCount >= 1 && cfg.copyBufferBytes >= NATIVE_ROW;
    }

    // E0 uses pushed rows or a direct, per-row acquisition. No dependency on the gateway broadcast.
    __aicore__ inline void StartE0(uint32_t& pending)
    {
        WaitUntilGmFlagEquals(ClosureSlot(params_, PLAN_FLAG_SLOTS), params_.tilingData->hierarchicalSequence);
        if (countWorkspace_.blockIdx != 20U) {
            SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
            ReloadDispatchCumsumRange(commonConfig_, tokenDispatchScratch_, 0U, 4U);
        }
        // Only the first five prefixes are resident. Bound the opening by the shape's
        // first wave budget and stop before a clipped expert (the regular cursor resumes).
        constexpr uint32_t up = (2U * DEEPEP_EP32_NATIVE_I + 255U) / 256U;
        constexpr uint32_t groups = (3U * 28U + up - 1U) / up;
        constexpr uint32_t resident = DEEPEP_EP32_NATIVE_E < 5U ? DEEPEP_EP32_NATIVE_E : 5U;
        constexpr uint32_t limit = groups < resident ? groups : resident;
        const auto worker = gmmExecutionConfig_.blockJob.jobIndex;
        for (uint32_t expert = 0; expert < limit; ++expert) {
            const uint32_t begin = openingEnd_.globalTokenIndex;
            const uint32_t end = tokenDispatchScratch_.cumsumInfoTensor.GetValue((expert + 1U) * 32U - 1U);
            if (end == begin) {
                ++openingEnd_.expertIdx;
                continue;
            }
            if (end < begin || end > tokenDispatchConfig_.maxOutputSize || end - begin > GMM1_TILE_M) break;
            // Pushed pairs only use events 0 and 1. Pull or a larger batch may borrow 3..5.
            const uint32_t rows = end - begin;
            const uint32_t workers = expert && rows <= 52U ? 26U : 28U;
            if (pending && (expert >= 2U || rows > 2U * workers)) {
                ReleaseForwardRows(pending);
                pending = 0;
            }
            if (expert && worker >= 26U) this->ProgressGatewayHint();
            const auto owned = GetRotatedBalancedTokenRange(rows, worker, workers, begin);
            if (owned.count) {
                DispatchOwnedExpertRows<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch>(
                    tokenDispatchConfig_, commonConfig_, syncWorkspaceLayout_, params_, g_winRankAddr_,
                    tokenDispatchScratch_, expert, {begin, owned.start, owned.start + owned.count});
            }
            ++openingEnd_.expertIdx;
            openingEnd_.globalTokenIndex = end;
            ++openingGroups_;
        }
    }
#endif
#ifdef DEEPEP_MEGAMOE_ROCE
    __aicore__ inline bool IsPositionWithinWave(const ExpertTokenPosition& position, uint32_t waveMGroupCount,
                                                uint64_t wave = 0U) const
    {
        return position.expertIdx < ExpertEnd() && waveMGroupCount < WaveGroups(wave);
    }
    __aicore__ inline uint32_t WaveGroups(uint64_t wave) const
    {
#ifdef DEEPEP_EP32_NATIVE
        if (schedule_.cores) return schedule_.Limit(wave);
#endif
        return params_.tilingData->bf16Decode && mGroupsPerWave_ == 5U && wave == 1U ? 6U : mGroupsPerWave_;
    }

    __aicore__ inline uint32_t ReverseWaveStart(uint32_t gmm1Cursor, uint32_t actualGroups,
                                               uint32_t columns, uint32_t cores) const
    {
        const uint32_t end = (gmm1Cursor + actualGroups * columns) % cores;
        return (cores - end) % cores;
    }
#else
    __aicore__ inline bool IsPositionWithinWave(const ExpertTokenPosition& position, uint32_t waveMGroupCount) const
    {
        return position.expertIdx < ExpertEnd() && waveMGroupCount < mGroupsPerWave_;
    }
#endif

#ifdef DEEPEP_EP32_NATIVE
    DecodeSchedule schedule_{};
    uint32_t activeEnd_ = 0, waveGroups_ = 0, downDone_ = 0;
    __aicore__ inline bool OpeningPriority() const
    {
        return schedule_.cores == 28U && NativeSplitFirstWave(params_.tilingData) && combinePipeline_.Independent();
    }
    __aicore__ inline bool TakeLastCombine(uint32_t expert, uint32_t done, uint32_t rows)
    {
        const auto* t = params_.tilingData;
        return schedule_.cores == 28U && t->bf16Decode && expert + 1U == activeEnd_ && done == schedule_.groups && rows >= 28U && rows <= 56U &&
               t->hierarchicalSequence && UseEarlyClosure(t) && UseSharedRouteTable(t) &&
               params_.workspaceInfo.metaInfoPtr && params_.workspaceInfo.gmm2ReadyPtr && params_.workspaceInfo.routedConsumedPtr &&
               waveCombineJob_.totalJobs == 28U && RoutedPipeline() != nullptr;
    }


#endif
    __aicore__ inline void RunGmm1ActivationForExpert(ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo,
                                                      uint32_t& startBlockIdx, int32_t& gmm1TileReadySequence,
                                                      uint32_t tokenStartIndexInExpert, uint32_t sliceTokenCount,
                                                      uint32_t gmm1TilesPerMGroup);
    __aicore__ inline void DispatchNextExpertSlice(ExpertTokenPosition& position, uint32_t& waveMGroupCount,
                                                   uint64_t waveId);
    __aicore__ inline void RunGmm2CombineForWaveRange(const ExpertTokenPosition& waveBeginPosition,
                                                      const ExpertTokenPosition& waveEndPosition,
                                                      uint32_t waveLastActiveExpertIdx, ExpertLoopState& gmm2State,
                                                      GMMAddrInfo& gmm2AddrInfo, uint32_t& startBlockIdx,
                                                      WaveCombineBufferConfig& combineBufferConfig,
                                                      uint32_t& combineRowSequence, int32_t& gmm1TileReadySequence,
                                                      uint32_t wave = 0U);
    __aicore__ inline void ProcessMoeExpertStages(int32_t& gmm1TileReadySequence, bool countEpochReady);
};

// 更新当前专家切片的输入、输出及同步地址，并执行 GMM1 和 Activation。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunGmm1ActivationForExpert(
    ExpertLoopState& state, GMMAddrInfo& gmmAddrInfo, uint32_t& startBlockIdx, int32_t& gmm1TileReadySequence,
    uint32_t tokenStartIndexInExpert, uint32_t sliceTokenCount, uint32_t gmm1TilesPerMGroup)
{
    uint32_t problemTileCount = GetMGroupCountForRows(sliceTokenCount, GMM1_TILE_M) * gmm1TilesPerMGroup;
    if (HandleWaveProblemWithoutWork(problemTileCount, gmmExecutionConfig_.blockJob, startBlockIdx)) {
        return;
    }
    UpdateMoeExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                    A_ELEMS_PER_BYTE, true, TopkWeightsPrefetch>(
        gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, epilogueOp_,
        gmmAddrInfo, state, tokenStartIndexInExpert, gmm1TilesPerMGroup);
#ifdef DEEPEP_MEGAMOE_ROCE
    gmmAddrInfo.routedConsumed = RoutedConsumed();
#endif
    gmmAddrInfo.timer = timer_.Enabled() ? &timer_ : nullptr;
    ProblemShape sliceProblemShape = state.problemShape;
    Get<M_VALUE>(sliceProblemShape) = sliceTokenCount;
    timer_.SetSlice(state.expertIdx, tokenStartIndexInExpert, sliceTokenCount);
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) {
            timer_.StartSpan(AscendTimer::AIV_GMM1_PROLOGUE);
        }
    }
    RunGmm1A8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType, GMM1_TILE_M,
                EPILOGUE_TILE_M, TopkWeightsPrefetch, false, true, FuseGateUp>(
        epilogueOp_, params_, sliceProblemShape, gmmAddrInfo, startBlockIdx, gmm1TileReadySequence,
        gmmExecutionConfig_.blockJob, static_cast<uint32_t>(state.globalTokenStartIndex) + tokenStartIndexInExpert,
        state.expertIdx, &gmm1CatlassContext_);
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 0U) {
            timer_.EndSpan(AscendTimer::AIV_GMM1_PROLOGUE);
        }
    }
    timer_.ClearSlice();
}

// 只由 AIV1 调用。复用原有分片、分核和完成边界。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::DispatchNextExpertSlice(
    ExpertTokenPosition& position, uint32_t& waveMGroupCount, uint64_t waveId)
{
#ifdef DEEPEP_MEGAMOE_ROCE
    uint32_t endGroups = waveMGroupCount;
    const auto range = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(params_.workspaceInfo.expertRevTokenNumsPtr,
                                                                   countWorkspace_, commonConfig_.moeExpertPerRank,
                                                                   WaveGroups(waveId), endGroups, position);
#else
    ExpertTokenRange range = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
        params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank, mGroupsPerWave_,
        waveMGroupCount, position);
#endif
    if (range.end.globalTokenIndex > range.begin.globalTokenIndex) {
#ifndef DEEPEP_MEGAMOE_ROCE
        // SwiGLU/Combine 会复用 UB；从 GM 备份恢复本专家 prefix，不依赖上一阶段的 UB 内容。
        ReloadDispatchCumsumRange(commonConfig_, tokenDispatchScratch_, range.begin.expertIdx, range.begin.expertIdx);
        timer_.SetWave(static_cast<int64_t>(waveId));
        timer_.StartSpan(AscendTimer::AIV_DISPATCH);
#endif
        // AIC-balance使用独立GMM1/GMM2游标；只映射通信job，不能修改计算游标或物理核号。
        auto dispatchJob = gmmExecutionConfig_.blockJob;
        if constexpr (CombineQuantMode == COMBINE_NO_QUANT) {
            if (dispatchJob.totalJobs != 0U && dispatchJob.jobIndex < dispatchJob.totalJobs) {
                // 只轮转搬运 owner，不改 peer 配额或 GMM/SwiGLU 共用的物理核编号。
                // 同 wave 的所有 slice 使用同一偏移；取调度器 waveId，不依赖 timer。
                uint32_t shift = static_cast<uint32_t>(waveId % dispatchJob.totalJobs);
                dispatchJob.jobIndex = dispatchJob.jobIndex >= shift
                                           ? dispatchJob.jobIndex - shift
                                           : dispatchJob.jobIndex + dispatchJob.totalJobs - shift;
            }
        }
#ifdef DEEPEP_MEGAMOE_ROCE
        // Restrict only the Dispatch job. Rotate the selected physical group by
        // expert, in addition to the wave rotation above; AIC/activation ownership
        // and the complete-row readiness threshold must remain unchanged.
        if (UseHierarchicalRoce(params_.tilingData)) {
            this->ProgressGatewayHint();
#ifdef DEEPEP_EP32_NATIVE
            // Leave G26/G27 free to publish gateway notices. Rotate rows only within G00..G25.
            const auto& begin = range.begin;
            if (waveId == 0U && begin.expertIdx >= 1U && begin.expertIdx <= 4U &&
                begin.tokenIndexInExpert == 0U && range.end.expertIdx == begin.expertIdx + 1U &&
                range.end.tokenIndexInExpert == 0U && endGroups == waveMGroupCount + 1U &&
                range.end.globalTokenIndex - begin.globalTokenIndex <= 52U &&
                dispatchJob.totalJobs == 28U) {
                dispatchJob.totalJobs = 26U;
            }
#else
            const auto* t = params_.tilingData;
            const bool half = (t->bs == 32U || t->bs == 48U || t->bs == 64U || t->bs == 72U) && t->h == 3584U &&
                              t->hiddenDim == 2560U && t->moeExpertPerRank == 12U && t->topK == 8U &&
                              t->sharedExpertNum == 0U && t->epWorldSize == 32U &&
                              t->combineQuantMode == COMBINE_NO_QUANT;
            const uint32_t workers = half ? HIERARCHICAL_DISPATCH_WORKERS : dispatchJob.totalJobs;
            dispatchJob.jobIndex =
                GetDispatchSubsetJobIndex(dispatchJob.jobIndex, dispatchJob.totalJobs, workers, range.begin.expertIdx);
            dispatchJob.totalJobs = workers;
#endif
        }
#ifdef DEEPEP_EP32_NATIVE
        if (waveId != 0U || range.begin.expertIdx >= 5U || !OpeningPriority())
#endif
            ReloadDispatchCumsumRange(commonConfig_, tokenDispatchScratch_, range.begin.expertIdx, range.begin.expertIdx);
        timer_.SetWave(static_cast<int64_t>(waveId));
        timer_.StartSpan(AscendTimer::AIV_DISPATCH);
#endif
        // 小 batch 每核仅几行，直接二分源 rank，避免空 peer 的配额统计/扫描；索引预取仍保留。
        // 只改变行排列，token metadata 随行写出；GMM 和 Combine 的 slice/ready 边界不变。
#ifdef DEEPEP_EP32_NATIVE
        static_assert(W4A8_SMALL_BATCH_MAX_TOKENS >= 256U);
#else
        if (commonConfig_.tokenNum <= W4A8_SMALL_BATCH_MAX_TOKENS) {
#endif
            DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch>(
                tokenDispatchConfig_, commonConfig_, dispatchJob, syncWorkspaceLayout_, params_, g_winRankAddr_,
                tokenDispatchScratch_, range);
#ifndef DEEPEP_EP32_NATIVE
        } else {
            DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch, true>(
                tokenDispatchConfig_, commonConfig_, dispatchJob, syncWorkspaceLayout_, params_, g_winRankAddr_,
                tokenDispatchScratch_, range);
        }
#endif
        timer_.EndSpan(AscendTimer::AIV_DISPATCH);
    }
    // 数据和 ready flag 发布后才提交进度；空专家也要推进，避免重复或死循环。
    position = range.end;
#ifdef DEEPEP_MEGAMOE_ROCE
    waveMGroupCount = endGroups;
#endif
}

// 惰性枚举原 Wave 的 slice；SwiGLU 只重放 AIC 的独立 GMM1 分核游标，
// 即使本核没有当前 slice 的 tile，也不能漏掉它对后续分核起点的影响。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::NextAivSlice(AivTaskCursor& cursor,
                                                                                      bool activation)
{
    const uint32_t gmm1N =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));
    const auto& job = gmmExecutionConfig_.blockJob;
    while (true) {
#ifdef DEEPEP_MEGAMOE_ROCE
        if (!IsPositionWithinWave(cursor.position, cursor.mGroups, cursor.wave) && cursor.mGroups != 0U) {
#else
        if (!IsPositionWithinWave(cursor.position, cursor.mGroups) && cursor.mGroups != 0U) {
#endif
            cursor.mGroups = 0U;
            ++cursor.wave;
            UpdateGmmLoopCount(gmmLoopCount_, activation ? LoopCountIndex::GMM1 : LoopCountIndex::GMM2, cursor.wave);
        }
        if (cursor.position.expertIdx >= ExpertEnd()) {
            return false;
        }
#ifdef DEEPEP_MEGAMOE_ROCE
        cursor.slice = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(params_.workspaceInfo.expertRevTokenNumsPtr,
                                                                   countWorkspace_, commonConfig_.moeExpertPerRank,
                                                                   WaveGroups(cursor.wave), cursor.mGroups, cursor.position);
#else
        cursor.slice = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(params_.workspaceInfo.expertRevTokenNumsPtr,
                                                                   countWorkspace_, commonConfig_.moeExpertPerRank,
                                                                   mGroupsPerWave_, cursor.mGroups, cursor.position);
#endif
        cursor.position = cursor.slice.end;
        uint32_t rows = static_cast<uint32_t>(cursor.slice.end.globalTokenIndex - cursor.slice.begin.globalTokenIndex);
        if (rows == 0U) {
            continue;
        }
#ifdef DEEPEP_EP32_NATIVE
        cursor.done += GetMGroupCountForRows(rows, GMM1_TILE_M);
#endif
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

// 只探测本核下一个 GMM1 tile。AIC 按序发布，因此队首未就绪时，后续本核 tile 也不可能就绪。
#ifdef DEEPEP_MEGAMOE_ROCE
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::IsActivationReady(
    const AivTaskCursor& cursor, int32_t readySequence, bool* direct)
{
    const auto& begin = cursor.slice.begin;
    if constexpr (TopkWeightsPrefetch) {
        uint32_t tilesPerM =
            Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));
        uint64_t tileSlot = static_cast<uint64_t>(begin.expertIdx) * syncWorkspaceLayout_.gmm1TileStatusCountPerExpert +
                            static_cast<uint64_t>(begin.tokenIndexInExpert / GMM1_TILE_M) * tilesPerM + cursor.nextTile;
        auto flag =
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.gmm1TileStatusPtr) + tileSlot * INT_CACHELINE;
        if (AscendC::ReadGmByPassDCache(flag) != static_cast<int32_t>(begin.expertIdx + 1U)) {
            return false;
        }
    } else {
        auto flag = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagGmmToEpiloguePtr) +
                    static_cast<uint64_t>(gmmExecutionConfig_.blockJob.jobIndex) * INT_CACHELINE;
#ifdef DEEPEP_EP32_DIRECT96
        const uint64_t snapshot = AscendC::ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(flag));
        const uint32_t next = readySequence + 1;
        if (static_cast<uint32_t>(snapshot) < next) return false;
        // A later GM publication advances only the low word, preserving an outstanding UB tile.
        if (direct) *direct = (snapshot >> 32) == next;
#else
        if (AscendC::ReadGmByPassDCache(flag) < readySequence + 1) return false;
#endif
    }

    return true;
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunReadyActivation(
    const AivTaskCursor& cursor, int32_t& readySequence, bool direct)
{
    const auto& begin = cursor.slice.begin;
    uint32_t rows = static_cast<uint32_t>(cursor.slice.end.globalTokenIndex - begin.globalTokenIndex);
    ExpertLoopState state = CreateExpertLoopState(commonConfig_);
    state.expertIdx = begin.expertIdx;
    state.globalTokenStartIndex = begin.globalTokenIndex - begin.tokenIndexInExpert;
    Get<M_VALUE>(state.problemShape) = rows;
    GMMAddrInfo addr{};
    uint32_t tilesPerM =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));
    UpdateMoeExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                    A_ELEMS_PER_BYTE, true, TopkWeightsPrefetch>(
        gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, epilogueOp_, addr,
        state, begin.tokenIndexInExpert, tilesPerM);
#if defined(DEEPEP_EP32_NATIVE) && defined(DEEPEP_EP32_N256)
    addr.shortPrefix = schedule_.ShortPrefix(cursor.done, rows);
#endif
    addr.timer = timer_.Enabled() ? &timer_ : nullptr;
    auto consumed = RoutedConsumed();
#ifdef DEEPEP_EP32_DIRECT96
    direct = direct && consumed && rows <= ROUTED_UB_MAX_ROWS;
#else
    direct = consumed && AscendC::ReadGmByPassDCache(addr.gmmToEpilogueFlag + 1) == readySequence + 1;
#endif
#ifdef DEEPEP_EP32_NATIVE
    combinePipeline_.BeforeActivation(direct && rows <= ROUTED_UB_MAX_ROWS);
#else
    combinePipeline_.Drain();
#endif
    timer_.SetWave(static_cast<int64_t>(cursor.wave));
    timer_.SetSlice(begin.expertIdx, begin.tokenIndexInExpert, rows);
    RunReadyGmm1ActivationTileA8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                                   GMM1_TILE_M, TopkWeightsPrefetch, FuseGateUp>(
        epilogueOp_, state.problemShape, addr, gmmExecutionConfig_.blockJob, cursor.nextTile,
        static_cast<uint32_t>(begin.globalTokenIndex), AscendTimer::AIV_SWIGLU, params_.tilingData->bf16Decode, direct);
    timer_.ClearSlice();
    if constexpr (!TopkWeightsPrefetch) {
        ++readySequence;
        // The epilogue has retired both MTE3 output stores, including for GM fallback tiles.
        if (consumed) AscendC::WriteGmByPassDCache(consumed, readySequence);
    }
}
#else
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::TryRunReadyActivation(
    const AivTaskCursor& cursor, int32_t& readySequence)
{
    const auto& begin = cursor.slice.begin;
    if constexpr (TopkWeightsPrefetch) {
        uint32_t tilesPerM =
            Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));
        uint64_t tileSlot = static_cast<uint64_t>(begin.expertIdx) * syncWorkspaceLayout_.gmm1TileStatusCountPerExpert +
                            static_cast<uint64_t>(begin.tokenIndexInExpert / GMM1_TILE_M) * tilesPerM + cursor.nextTile;
        auto flag =
            reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.gmm1TileStatusPtr) + tileSlot * INT_CACHELINE;
        if (AscendC::ReadGmByPassDCache(flag) != static_cast<int32_t>(begin.expertIdx + 1U)) {
            return false;
        }
    } else {
        auto flag = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagGmmToEpiloguePtr) +
                    static_cast<uint64_t>(gmmExecutionConfig_.blockJob.jobIndex) * INT_CACHELINE;
        if (AscendC::ReadGmByPassDCache(flag) < readySequence + 1) {
            return false;
        }
    }

    uint32_t rows = static_cast<uint32_t>(cursor.slice.end.globalTokenIndex - begin.globalTokenIndex);
    ExpertLoopState state = CreateExpertLoopState(commonConfig_);
    state.expertIdx = begin.expertIdx;
    state.globalTokenStartIndex = begin.globalTokenIndex - begin.tokenIndexInExpert;
    Get<M_VALUE>(state.problemShape) = rows;
    GMMAddrInfo addr{};
    uint32_t tilesPerM =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));
    UpdateMoeExpertGmm1GlobalBuffer<ActivationType, Weight1Type, ActivationQuantOutType, QuantScaleOutType,
                                    A_ELEMS_PER_BYTE, true, TopkWeightsPrefetch>(
        gmmExecutionConfig_, syncWorkspaceLayout_, params_.workspaceInfo, moeWeightTensorListAddrs_, epilogueOp_, addr,
        state, begin.tokenIndexInExpert, tilesPerM);
    addr.timer = timer_.Enabled() ? &timer_ : nullptr;
    timer_.SetWave(static_cast<int64_t>(cursor.wave));
    timer_.SetSlice(begin.expertIdx, begin.tokenIndexInExpert, rows);
    RunReadyGmm1ActivationTileA8W4<QuantOutType, Weight1Type, bfloat16_t, QuantScaleOutType, QuantScaleOutType,
                                   GMM1_TILE_M, TopkWeightsPrefetch, FuseGateUp>(
        epilogueOp_, state.problemShape, addr, gmmExecutionConfig_.blockJob, cursor.nextTile,
        static_cast<uint32_t>(begin.globalTokenIndex));
    timer_.ClearSlice();
    if constexpr (!TopkWeightsPrefetch) {
        ++readySequence;
    }
    return true;
}
#endif

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline bool MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::TryRunReadyCombine(const AivTaskCursor& cursor, bool& issued)
{
    const auto& begin = cursor.slice.begin;
    uint32_t rows = static_cast<uint32_t>(cursor.slice.end.globalTokenIndex - begin.globalTokenIndex);
#ifdef DEEPEP_EP32_NATIVE
    if (TakeLastCombine(begin.expertIdx, cursor.done, rows)) return true;
#endif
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
#ifdef DEEPEP_MEGAMOE_ROCE
    int32_t step = 1;
#ifdef DEEPEP_EP32_NATIVE
    if (schedule_.cores == 28U && rows > 28U && rows <= 56U) {
        // Small-batch dispatch stores rows in ascending source rank. Start at the remote end.
        const uint32_t first = schedule_.FirstOwner(cursor.done, (begin.globalTokenIndex + cursor.wave) % 28U);
        const uint32_t logical = (waveCombineJob_.jobIndex + 28U - first) % 28U;
        const bool reverse = commonConfig_.rankId < 16U;
        owned = {reverse ? rows - 1U - logical : logical, 1U + (logical + 28U < rows)};
        step = reverse ? -28 : 28;
    }
#endif
#endif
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
#ifdef DEEPEP_MEGAMOE_ROCE
    timer_.SetWave(static_cast<int64_t>(cursor.wave));
#endif
    ExpertLoopState state = CreateExpertLoopState(commonConfig_);
    state.expertIdx = begin.expertIdx;
    state.globalTokenStartIndex = begin.globalTokenIndex - begin.tokenIndexInExpert;
#ifndef DEEPEP_MEGAMOE_ROCE
    timer_.SetWave(static_cast<int64_t>(cursor.wave));
#endif
    // 将就绪检查使用的同一份 job 传给实际发送，保证判定和发送的行范围一致。
    // 当前 slice 已检查就绪，模板 true 跳过发送入口内的重复等待。计数只增不减，
    // 到本次算子结束前不会重置，因此检查与发送之间无需再次轮询。
#ifdef DEEPEP_MEGAMOE_ROCE
    // QP8 retains the row ring across experts; MTE-only calls remain synchronous.
    if (combinePipeline_.Enabled(params_)) {
        combinePipeline_.IssueSlice(commonConfig_, params_, state, begin.tokenIndexInExpert, owned, step);
        issued = true;
    } else {
        RunTokenCombineSlice<true>(commonConfig_, combineJob, params_, state, begin.tokenIndexInExpert, rows, timer_,
                                   waveCombineScratch_, &owned);
    }
#else
    // timer 仍记录物理核；完整行发送及 UB 排空规则保持原样。
    RunTokenCombineSlice<true>(commonConfig_, combineJob, params_, state, begin.tokenIndexInExpert, rows, timer_,
                               waveCombineScratch_);
#endif
    return true;
}

// 非抢占式优先级：每完成一个 tile/slice 就重新检查 SwiGLU，不在未就绪任务内阻塞。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::ProcessAiv1PriorityStages(
    int32_t& readySequence)
{
    AivTaskCursor activation{}, combine{};
#ifdef DEEPEP_MEGAMOE_ROCE
    ExpertTokenPosition dispatch{};
    uint32_t dispatchGroups = 0U;
    uint64_t dispatchWave = 0U;
#ifdef DEEPEP_EP32_NATIVE
    // The first five prefixes stay live until activation can reuse this UB.
    if (openingEnd_.expertIdx || openingGroups_) {
        dispatch = openingEnd_;
        dispatchGroups = openingGroups_;
    } else {
#ifdef DEEPEP_EP32_DIRECT96
        // The shared epoch was acquired before reading the work summary, even for an empty opening.
        if (!countWorkspace_.shared)
            WaitUntilGmFlagEquals(ClosureSlot(params_, PLAN_FLAG_SLOTS), params_.tilingData->hierarchicalSequence);
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
#else
        WaitUntilGmFlagEquals(ClosureSlot(params_, PLAN_FLAG_SLOTS), params_.tilingData->hierarchicalSequence);
#endif
        ReloadDispatchCumsumRange(commonConfig_, tokenDispatchScratch_, 0U, 4U);
    }
    // Keep the prefix live through holes. Beyond E4 reload only the expert being dispatched.
    while (OpeningPriority() && dispatch.expertIdx < ExpertEnd() && dispatchGroups < WaveGroups(0U))
        DispatchNextExpertSlice(dispatch, dispatchGroups, dispatchWave);
#else
    if (!params_.tilingData->bf16Decode) DispatchNextExpertSlice(dispatch, dispatchGroups, dispatchWave);
#endif
    const bool early = UseInputEarlyClosure(params_.tilingData, params_.inputScaleGmAddr != nullptr);
    bool readersDone = dispatch.expertIdx >= ExpertEnd();
    if (early && readersDone) PublishCoreClosure(params_, countWorkspace_.blockIdx, false);
#endif
    bool hasActivation = NextAivSlice(activation, true);
    bool hasCombine = NextAivSlice(combine, false);
    SharedActivationCursor shared{};
#ifdef DEEPEP_MEGAMOE_ROCE
    shared.done = sharedExpertNum_ == 0U || params_.tilingData->bf16Decode;
#else
    shared.done = sharedExpertNum_ == 0U;
    ExpertTokenPosition dispatch{};
    uint32_t dispatchGroups = 0U;
    uint64_t dispatchWave = 0U;
#endif
#ifdef DEEPEP_EP32_DIRECT96
    bool returnUbAcquired = false;
#elif defined(DEEPEP_EP32_NATIVE)
    constexpr bool returnUbAcquired = true;
#endif
    while (hasActivation || hasCombine || !shared.done || dispatch.expertIdx < ExpertEnd()) {
#ifdef DEEPEP_MEGAMOE_ROCE
        bool direct = false;
        if (hasActivation && IsActivationReady(activation, readySequence, &direct)) {
            RunReadyActivation(activation, readySequence, direct);
#ifdef DEEPEP_EP32_DIRECT96
            // PrepareDirect96 fixes H5120/T6 and the packetized ring at [140,184) KiB.
            // Both FIX and GM tiles finish V -> MTE3 -> S and S -> MTE2 before credit release.
            static_assert(GATEWAY_DATA_BYTES == 480U && 4U * 22U * RAIL_PACKET_BYTES == 44U * 1024U);
            returnUbAcquired = !TopkWeightsPrefetch && shared.done;
#endif
#else
        if (hasActivation && TryRunReadyActivation(activation, readySequence)) {
#endif
            activation.nextTile += gmmExecutionConfig_.blockJob.totalJobs;
            if (activation.nextTile >= activation.tileCount) {
                hasActivation = NextAivSlice(activation, true);
            }
            continue;
        }
        if (dispatch.expertIdx < ExpertEnd()) {
#ifdef DEEPEP_MEGAMOE_ROCE
            if (dispatchGroups >= WaveGroups(dispatchWave)) {
#else
            if (dispatchGroups >= mGroupsPerWave_) {
#endif
                dispatchGroups = 0U;
                ++dispatchWave;
            }
#ifdef DEEPEP_MEGAMOE_ROCE
            combinePipeline_.Drain();
#ifdef DEEPEP_EP32_DIRECT96
            returnUbAcquired = false;
#endif
#endif
            DispatchNextExpertSlice(dispatch, dispatchGroups, dispatchWave);
#ifdef DEEPEP_MEGAMOE_ROCE
            if (early && !readersDone && dispatch.expertIdx >= ExpertEnd()) {
                PublishCoreClosure(params_, countWorkspace_.blockIdx, false);
                readersDone = true;
            }
#endif
            continue;
        }
#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_DIRECT96
        // A successful local issue can skip the idle poll for many turns. Try once before it.
        if (early && readersDone) this->ProgressReaderRelease();
#endif
        if (!shared.done && TryRunSharedExpertActivation(shared, &combinePipeline_)) {
#else
        if (!shared.done && TryRunSharedExpertActivation(shared)) {
#endif
#ifdef DEEPEP_EP32_DIRECT96
            returnUbAcquired = false;
#endif
            continue;
        }
#ifdef DEEPEP_EP32_DIRECT96
        // No completed routed tile since the last dispatch or shared use of low UB.
        if (!returnUbAcquired) {
            PipeBarrier<PIPE_ALL>();
            returnUbAcquired = true;
        }
#endif
        bool issued = false;
        if (hasCombine && TryRunReadyCombine(combine, issued)) {
#ifdef DEEPEP_EP32_NATIVE
            const uint32_t served = combine.done;
#endif
            hasCombine = NextAivSlice(combine, false);
#ifdef DEEPEP_EP32_NATIVE
            // Direct96 also advances past empty local stripes. They consume a slice, not a DMA slot.
#ifndef DEEPEP_EP32_DIRECT96
            if (!issued) continue;
#endif
            if (hasCombine && !hasActivation && shared.done && combinePipeline_.Independent() &&
                schedule_.BetweenIssues(served))
                TryProgressHierarchicalReducedCombine(commonConfig_, params_, this->hierarchicalCombine_,
                                                      waveCombineJob_.jobIndex, HierarchicalRoceScratch(params_), 1U, 4U);
#endif
            continue;
        }
#ifdef DEEPEP_MEGAMOE_ROCE

        this->ProgressGatewayHint(readersDone);
        if (!UseAiv0CombineOwners(params_.tilingData) &&
            IsHierarchicalCombineOwner(params_.tilingData, this->aivJob_.jobIndex)) {
            const uint32_t lane = HierarchicalCombineLane(params_.tilingData, this->aivJob_.jobIndex);
            auto& progress = this->hierarchicalCombine_;
            auto* scratch = HierarchicalRoceScratch(params_);
#ifdef DEEPEP_EP32_NATIVE
            if (!hasActivation || activation.wave >= 2U) {
                if (!combinePipeline_.Independent()) combinePipeline_.Drain();
                auto* flag = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.flagGmmToEpiloguePtr) +
                             gmmExecutionConfig_.blockJob.jobIndex * INT_CACHELINE;
                const auto result = TryProgressHierarchicalReducedCombine(commonConfig_, params_, progress, lane,
                                                                          scratch, 1U, 1U, hasActivation ? flag : nullptr,
                                                                          readySequence);
#ifdef DEEPEP_EP32_DIRECT96
                if (result == ReturnPosted) continue;
#else
                if (result != ReturnIdle) continue;
#endif
                if (!hasActivation && shared.done && progress.initialized &&
                    (progress.sentRows == progress.expectedRows || progress.missed >= progress.owned)) {
#ifdef DEEPEP_EP32_DIRECT96
                    if (progress.needsProgress) {
                        progress.missed = 0;
                        // A bounded CQ attempt consumes this idle turn, even with an empty prefix.
                        ProgressNativeCq(progress, HierarchicalGateway(commonConfig_.rankId), lane, scratch);
                        continue;
                    }
#else
                    const uint64_t now = AscendC::GetSystemCycle();
                    if (now - progress.lastPoll >= MEGAMOE_ROCE_PROGRESS_INTERVAL_CYCLES) {
                        progress.missed = 0;
                        progress.lastPoll = now;
                        if (RoceTryProgress(HierarchicalGateway(commonConfig_.rankId), scratch, lane + 1U)) continue;
                    }
#endif
                }
            }
#else
            combinePipeline_.Drain();
            if (TryProgressHierarchicalReducedCombine(commonConfig_, params_, progress, lane, scratch)) continue;
#endif
        }
#endif
        // 没有可执行任务才退避；不能进入 Combine 的阻塞等待，否则可能挡住 GMM2 所需的 SwiGLU。
        int64_t start = AscendC::GetSystemCycle();
        while (AscendC::GetSystemCycle() - start < GM_FLAG_POLL_BACKOFF_CYCLES) {
        }
    }
#ifdef DEEPEP_EP32_NATIVE
    auto& progress = this->hierarchicalCombine_;
    if (returnUbAcquired && OpeningPriority() && progress.initialized && progress.sentRows < progress.expectedRows)
        TryProgressHierarchicalReducedCombine(commonConfig_, params_, progress, waveCombineJob_.jobIndex,
                                              HierarchicalRoceScratch(params_), 2U, 4U);
#endif
#ifdef DEEPEP_MEGAMOE_ROCE
    combinePipeline_.Drain();
#ifdef DEEPEP_EP32_DIRECT96
    // Every reader publishes after dispatch, before any wait here. Input fences
    // precede the loop on their own SQ and never depend on outstanding returns.
    if (early && readersDone) this->FinishReaderRelease();
#endif
#endif
    timer_.ClearSlice();
    timer_.SetWave(AscendTimer::NO_WAVE);
}

// 消费一个已完成 Wave 的 GMM2/Combine（调度本体在基类 RunGmm2CombineForExpert）。
// Wave 在专家内结束时需包含该专家；在专家边界结束时，waveEndPosition 已指向下一专家。
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::RunGmm2CombineForWaveRange(
    const ExpertTokenPosition& waveBeginPosition, const ExpertTokenPosition& waveEndPosition,
    uint32_t waveLastActiveExpertIdx, ExpertLoopState& gmm2State, GMMAddrInfo& gmm2AddrInfo, uint32_t& startBlockIdx,
    WaveCombineBufferConfig& combineBufferConfig, uint32_t& combineRowSequence, int32_t& gmm1TileReadySequence,
    uint32_t wave)
{
#if defined(DEEPEP_EP32_NATIVE) && defined(DEEPEP_EP32_N256)
    uint32_t index = 0;
#endif
    uint32_t waveGmm2ExpertEndExclusive =
        waveEndPosition.expertIdx + (waveEndPosition.tokenIndexInExpert == 0U ? 0U : 1U);
    for (uint32_t expertIdx = waveBeginPosition.expertIdx; expertIdx < waveGmm2ExpertEndExclusive; ++expertIdx) {
        uint32_t sliceTokenStartIndexInExpert =
            expertIdx == waveBeginPosition.expertIdx ? waveBeginPosition.tokenIndexInExpert : 0U;
        // WAVE 从专家起点开始时，准备该专家的 GMM2 状态；跨 WAVE slice 沿用已有状态。
        if (sliceTokenStartIndexInExpert == 0U) {
            this->template PrepareGmmExpertState<false>(gmm2State, expertIdx);
        }
        uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm2State.problemShape));
        uint32_t sliceTokenEndIndexInExpert =
            expertIdx == waveEndPosition.expertIdx ? waveEndPosition.tokenIndexInExpert : expertTokenCount;
        uint32_t sliceTokenCount = sliceTokenEndIndexInExpert - sliceTokenStartIndexInExpert;
        if (sliceTokenCount != 0U) {
            bool isFinalCombine = waveEndPosition.expertIdx >= ExpertEnd() &&
                                  expertIdx == waveLastActiveExpertIdx &&
                                  sliceTokenEndIndexInExpert >= expertTokenCount;
#ifdef DEEPEP_EP32_NATIVE
            const uint32_t blocks = GetMGroupCountForRows(sliceTokenCount, GMM1_TILE_M);
            downDone_ += blocks;
#if defined(DEEPEP_EP32_NATIVE) && defined(DEEPEP_EP32_N256)
            gmm2AddrInfo.shortPrefix = schedule_.ShortPrefix(downDone_, sliceTokenCount);
#endif
#if defined(DEEPEP_EP32_NATIVE) && defined(DEEPEP_EP32_N256)
            const uint32_t canonical = startBlockIdx;
            const bool compact = schedule_.cores && blocks == 1 && sliceTokenCount > 32U && sliceTokenCount <= 48U;
            if (compact) startBlockIdx = schedule_.Exchange(wave, waveGroups_, index, canonical,
                                                            gmmExecutionConfig_.blockJob.jobIndex);
            index += blocks;
#endif
#endif
            this->template RunGmm2CombineForExpert<FuseGateUp>(
                gmm2State, gmm2AddrInfo, startBlockIdx, sliceTokenStartIndexInExpert, sliceTokenCount,
                combineBufferConfig, combineRowSequence, gmm1TileReadySequence, isFinalCombine, true, RoutedPipeline());
#if defined(DEEPEP_EP32_NATIVE) && defined(DEEPEP_EP32_N256)
            if (compact) startBlockIdx = (canonical + schedule_.down) % schedule_.cores;
#endif
#ifdef DEEPEP_EP32_NATIVE
            if constexpr (g_coreType == AIV) {
                // AIV1 stays in the nonblocking scheduler. Only AIV0 reaches this final prologue.
                if (TakeLastCombine(expertIdx, downDone_, sliceTokenCount)) {
                    gmm1CatlassContext_.End(true);
                    const auto job = waveCombineJob_;
                    WaitUntilGmFlagAtLeast(GetTokenCombineReadyCounter(params_, expertIdx, sliceTokenStartIndexInExpert),
                                           GetTokenCombineProducerCount(commonConfig_, job, sliceTokenCount));
                    int32_t step = 1;
                    WorkRange owned;
                    SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
                    if (UsePacketizedGatewayCombine(params_.tilingData)) {
                        const auto stripe = Direct96::LastStripe(job.jobIndex, wave, gmm2State.globalTokenStartIndex + sliceTokenStartIndexInExpert,
                                                                  sliceTokenCount, commonConfig_.rankId < 16U);
                        owned = {stripe.start, stripe.count};
                        step = stripe.step;
                    } else
                        owned = GetRotatedBalancedTokenRange(sliceTokenCount, job.jobIndex, job.totalJobs, wave);
                    combinePipeline_.IssueSlice(commonConfig_, params_, gmm2State, sliceTokenStartIndexInExpert, owned, step);
                    combinePipeline_.Drain();
                }
            }
#endif
        }
    }
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
        DrainCombineRowBuffers(combineRowSequence, combineBufferConfig.rowBufferCount);
    }
}

/*
 * 按 GMM1 调度负载将专家划分为动态 Wave。启动阶段先 Dispatch 第一个完整 Wave；稳态阶段由 AIV1
 * 按专家 slice 交替执行下一 Wave 的 Dispatch 和当前 Wave 的 Activation，同时 AIC/AIV0 执行当前 Wave 的 GMM1。
 * 整 Wave 与专家 slice 都向 DispatchTokenRange 传入显式 [begin, end) 范围。当前 Wave 完成后立即启动
 * GMM2/Combine，无需等待所有专家的 GMM1。
 * 大 bs 下 GMM2 滞后一拍：wave w 的 GMM2/Combine 延至 GMM1(w+1) 之后，用下一 Wave 的 GMM1
 * 覆盖 AIC 等激活的自旋（对齐 A8W8 的 gmm2LaggedTarget 设计；A8W4 的 AIV0 prologue 与
 * AIV1 combine 在 GMM2 调用内均有实活，故三角色整调用同序滞后）。
 * 非量化 token 路径的 AIV1 使用独立的就绪优先级循环；下面保留 AIC/AIV0 和量化路径的原顺序。
 */
template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::ProcessMoeExpertStages(
    int32_t& gmm1TileReadySequence, bool countEpochReady)
{
    // GMM1/GMM2 交错流水只记录一次阶段入口，各 Wave 完成轮次由独立计数记录。
    exceptionDump_.UpdateStage(MegaMoeImpl::Stage::MOE_GMM1_ACTIVATION);
    uint64_t gmm1Count = 0U;
    uint64_t gmm2Count = 0U;
#ifndef DEEPEP_EP32_NATIVE
    DispatchBuffInit();
#endif
#ifdef DEEPEP_MEGAMOE_ROCE
    if (!countWorkspace_.shared)
        PrepareMoeExpertTokenCountTable<true>(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
#else
    PrepareMoeExpertTokenCountTable<true>(commonConfig_, countWorkspace_, params_, tokenDispatchScratch_);
#endif
#ifdef DEEPEP_EP32_NATIVE
    if (countWorkspace_.shared) {
        auto* epoch = ClosureSlot(params_, PLAN_FLAG_SLOTS);
#ifdef DEEPEP_EP32_DIRECT96
        if (!countEpochReady) {
            const auto seq = static_cast<uint32_t>(params_.tilingData->hierarchicalSequence);
            while (static_cast<uint32_t>(AscendC::ReadGmByPassDCache(epoch)) != seq) {}
        }
        auto* totals = reinterpret_cast<__gm__ int32_t*>(params_.workspaceInfo.expertRevTokenNumsPtr);
        const uint32_t work = AscendC::ReadGmByPassDCache(totals + Direct96::summaryWord);
#else
        uint64_t published;
        do {
            published = AscendC::ReadGmByPassDCache(reinterpret_cast<__gm__ uint64_t*>(epoch));
        } while (static_cast<uint32_t>(published) != static_cast<uint32_t>(params_.tilingData->hierarchicalSequence));
        const uint32_t work = published >> 32;
#endif
        activeEnd_ = work & 255U;
        schedule_ = {gmmExecutionConfig_.blockJob.totalJobs, (commonConfig_.gmm1OutputDim + 255U) / 256U,
                     (commonConfig_.tokenHiddenDim + 255U) / 256U, work >> 8};
    }
#endif
    if constexpr (g_coreType == AIV && CombineQuantMode == COMBINE_NO_QUANT) {
        if (GetSubBlockIdx() == 1U) {
            ProcessAiv1PriorityStages(gmm1TileReadySequence);
            return;
        }
    }
    WaveCombineBufferConfig combineBufferConfig{};
    if constexpr (CombineQuantMode != COMBINE_NO_QUANT) {
#ifdef DEEPEP_MEGAMOE_ROCE
        combineBufferConfig = InitWaveCombineBuffers<CombineQuantMode>(commonConfig_, waveCombineScratch_,
                                                                       UsePacketizedGatewayCombine(params_.tilingData));
#else
        combineBufferConfig = InitWaveCombineBuffers<CombineQuantMode>(commonConfig_, waveCombineScratch_);
#endif
    }
    uint32_t combineRowSequence = 0U;

    ExpertLoopState gmm1State = CreateExpertLoopState(commonConfig_);
    ExpertLoopState gmm2State = CreateExpertLoopState(commonConfig_);
    GMMAddrInfo gmm1AddrInfo{};
    GMMAddrInfo gmm2AddrInfo{};

    // 两阶段各自跨专家、跨 Wave 轮转。GMM1 从物理核 0 正向分配，
    // GMM2 的逻辑核号反转，从物理核 blockNum-1 反向分配。
    uint32_t gmm1StartBlockIdx = 0U;
    uint32_t gmm2StartBlockIdx = 0U;

    const uint32_t gmm1TilesPerMGroup =
        Ops::Base::CeilDiv(commonConfig_.gmm1OutputDim / ACTIVATION_N_HALF, static_cast<uint32_t>(GMM1_TASK_N));

#ifdef DEEPEP_EP32_NATIVE
    // Native plans cover B <= 256. AIV1 has already returned through its priority loop.
    static_assert(CombineQuantMode == COMBINE_NO_QUANT);
#else
    ExpertTokenPosition dispatchPosition{};

    // GMM2 滞后一拍门控：与 A8W8 的 GMM2_LAG_MIN_TOKEN_NUM(4096) 同门槛；
    // 关闭态与现役"当前 Wave 完成后立即消费"逐字等价。
    const bool gmm2LagActive = commonConfig_.tokenNum >= 4096U;
    ExpertTokenPosition prevWaveBeginPosition{};
    ExpertTokenPosition prevWaveEndPosition{};
    uint32_t prevWaveLastActiveExpertIdx = commonConfig_.moeExpertPerRank;
    bool hasPendingGmm2Wave = false;

    // 启动阶段：GMM1 开始消费输入前，由 AIV1 先 Dispatch 第一个完整 Wave。
    if constexpr (g_coreType == AIV) {
        if (GetSubBlockIdx() == 1U) {
            ExpertTokenRange firstDispatchRange{dispatchPosition, dispatchPosition};
            ExpertTokenPosition plannedDispatchPosition = dispatchPosition;
            uint32_t firstDispatchWaveMGroupCount = 0U;
            while (IsPositionWithinWave(plannedDispatchPosition, firstDispatchWaveMGroupCount)) {
#ifdef DEEPEP_MEGAMOE_ROCE
                ExpertTokenRange nextDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
                    params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank,
                    WaveGroups(0), firstDispatchWaveMGroupCount, plannedDispatchPosition);
#else
                ExpertTokenRange nextDispatchRange = PlanNextExpertTokenRangeInWave<GMM1_TILE_M>(
                    params_.workspaceInfo.expertRevTokenNumsPtr, countWorkspace_, commonConfig_.moeExpertPerRank,
                    mGroupsPerWave_, firstDispatchWaveMGroupCount, plannedDispatchPosition);
#endif
                plannedDispatchPosition = nextDispatchRange.end;
                firstDispatchRange.end = nextDispatchRange.end;
            }
            // count-table 准备刚完成，UB prefix 仍有效；首 WAVE 无需从 GM 备份重复恢复。
            timer_.SetWave(0);
            timer_.StartSpan(AscendTimer::AIV_DISPATCH);
            DispatchTokenRange<ActivationType, QuantScaleOutType, GMM1_TILE_M, TopkWeightsPrefetch>(
                tokenDispatchConfig_, commonConfig_, gmmExecutionConfig_.blockJob, syncWorkspaceLayout_, params_,
                g_winRankAddr_, tokenDispatchScratch_, firstDispatchRange);
            timer_.EndSpan(AscendTimer::AIV_DISPATCH);
            // 首 WAVE 的全部数据和 ready flag 发布完成后，再提交 Dispatch 进度。
            dispatchPosition = plannedDispatchPosition;
        }
    }
#endif

    ExpertTokenPosition gmm1Position{};
    while (gmm1Position.expertIdx < ExpertEnd()) {
        ExpertTokenPosition waveBeginPosition = gmm1Position;
        ExpertTokenPosition waveEndPosition = gmm1Position;
        uint32_t currentWaveMGroupCount = 0U;
        uint32_t waveLastActiveExpertIdx = commonConfig_.moeExpertPerRank;
        bool currentWaveNeedsGmm1 = true;
#ifdef DEEPEP_EP32_NATIVE
        while (currentWaveNeedsGmm1) {
#else
        uint32_t nextDispatchWaveMGroupCount = 0U;
        bool nextWaveNeedsDispatch = false;
        if constexpr (g_coreType == AIV) {
            if (GetSubBlockIdx() == 1U) {
#ifdef DEEPEP_MEGAMOE_ROCE
                nextWaveNeedsDispatch = IsPositionWithinWave(dispatchPosition, nextDispatchWaveMGroupCount, gmm1Count + 1U);
#else
                nextWaveNeedsDispatch = IsPositionWithinWave(dispatchPosition, nextDispatchWaveMGroupCount);
#endif
            }
        }

        while (currentWaveNeedsGmm1 || nextWaveNeedsDispatch) {
            // AIV1 每轮先发送下一 Wave 的一个专家 slice，再处理当前 Wave 的一个专家 slice。
            if constexpr (g_coreType == AIV) {
                if (GetSubBlockIdx() == 1U && nextWaveNeedsDispatch) {
                    DispatchNextExpertSlice(dispatchPosition, nextDispatchWaveMGroupCount, gmm1Count + 1U);
#ifdef DEEPEP_MEGAMOE_ROCE
                    nextWaveNeedsDispatch = IsPositionWithinWave(dispatchPosition, nextDispatchWaveMGroupCount, gmm1Count + 1U);
#else
                    nextWaveNeedsDispatch = IsPositionWithinWave(dispatchPosition, nextDispatchWaveMGroupCount);
#endif
                }
            }
#endif
            if (currentWaveNeedsGmm1) {
                if (gmm1Position.tokenIndexInExpert == 0U) {
                    this->template PrepareGmmExpertState<true>(gmm1State, gmm1Position.expertIdx);
                }
                uint32_t expertTokenCount = static_cast<uint32_t>(Get<M_VALUE>(gmm1State.problemShape));
                uint32_t sliceTokenStartIndexInExpert = gmm1Position.tokenIndexInExpert;
#ifdef DEEPEP_MEGAMOE_ROCE
                uint32_t sliceTokenCount = AdvanceExpertTokenPositionInWave<GMM1_TILE_M>(
                    expertTokenCount, WaveGroups(gmm1Count), currentWaveMGroupCount, gmm1Position);
#else
                uint32_t sliceTokenCount = AdvanceExpertTokenPositionInWave<GMM1_TILE_M>(
                    expertTokenCount, mGroupsPerWave_, currentWaveMGroupCount, gmm1Position);
#endif

                if (sliceTokenCount != 0U) {
                    waveLastActiveExpertIdx = gmm1State.expertIdx;
                    timer_.SetWave(static_cast<int64_t>(gmm1Count));
                    RunGmm1ActivationForExpert(gmm1State, gmm1AddrInfo, gmm1StartBlockIdx, gmm1TileReadySequence,
                                               sliceTokenStartIndexInExpert, sliceTokenCount, gmm1TilesPerMGroup);
                }
                waveEndPosition = gmm1Position;
#ifdef DEEPEP_MEGAMOE_ROCE
                currentWaveNeedsGmm1 = IsPositionWithinWave(gmm1Position, currentWaveMGroupCount, gmm1Count);
#else
                currentWaveNeedsGmm1 = IsPositionWithinWave(gmm1Position, currentWaveMGroupCount);
#endif
            }
        }
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM1, ++gmm1Count);
#ifndef DEEPEP_EP32_NATIVE
        if (gmm2LagActive) {
            // 滞后一拍：本轮消费上一 Wave 的 GMM2/Combine；当前 Wave 边界缓存到下一轮。
            if (hasPendingGmm2Wave) {
                timer_.SetWave(static_cast<int64_t>(gmm2Count));
                RunGmm2CombineForWaveRange(prevWaveBeginPosition, prevWaveEndPosition, prevWaveLastActiveExpertIdx,
                                           gmm2State, gmm2AddrInfo, gmm2StartBlockIdx, combineBufferConfig,
                                           combineRowSequence, gmm1TileReadySequence);
                UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
            }
            prevWaveBeginPosition = waveBeginPosition;
            prevWaveEndPosition = waveEndPosition;
            prevWaveLastActiveExpertIdx = waveLastActiveExpertIdx;
            hasPendingGmm2Wave = true;
        } else
#endif
        {
            // 当前 Wave 完成后立即消费，使其 GMM2/Combine 与下一 Wave 的输入预取重叠。
            timer_.SetWave(static_cast<int64_t>(gmm2Count));
#ifdef DEEPEP_MEGAMOE_ROCE
#ifdef DEEPEP_EP32_NATIVE
            if (schedule_.cores) {
                waveGroups_ = currentWaveMGroupCount;
                gmm2StartBlockIdx = schedule_.Reverse(gmm2Count, waveGroups_, gmm1StartBlockIdx,
                                                       downDone_ + waveGroups_ == schedule_.groups);
            } else
#endif
            if (params_.tilingData->bf16Decode && mGroupsPerWave_ == 5U && gmm2Count > 0U) {
                const uint32_t columns = Ops::Base::CeilDiv(commonConfig_.tokenHiddenDim, static_cast<uint32_t>(L1_TILE_N));
                const uint32_t cores = gmmExecutionConfig_.blockJob.totalJobs;
                gmm2StartBlockIdx = ReverseWaveStart(gmm1StartBlockIdx, currentWaveMGroupCount, columns, cores);
            }
#endif
            RunGmm2CombineForWaveRange(waveBeginPosition, waveEndPosition, waveLastActiveExpertIdx, gmm2State,
                                       gmm2AddrInfo, gmm2StartBlockIdx, combineBufferConfig, combineRowSequence,
                                       gmm1TileReadySequence, static_cast<uint32_t>(gmm2Count));
            UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
        }
    }
#ifndef DEEPEP_EP32_NATIVE
    // 滞后流水收尾：三角色共同补跑最后一个 Wave 的 GMM2/Combine。
    if (hasPendingGmm2Wave) {
        timer_.SetWave(static_cast<int64_t>(gmm2Count));
        RunGmm2CombineForWaveRange(prevWaveBeginPosition, prevWaveEndPosition, prevWaveLastActiveExpertIdx, gmm2State,
                                   gmm2AddrInfo, gmm2StartBlockIdx, combineBufferConfig, combineRowSequence,
                                   gmm1TileReadySequence);
        UpdateGmmLoopCount(gmmLoopCount_, LoopCountIndex::GMM2, ++gmm2Count);
    }
#endif
#ifdef DEEPEP_EP32_DIRECT96
    gmm1CatlassContext_.End();  // A group may finish on a UB tile without a subsequent GMM2 FIX.
#elif defined(DEEPEP_MEGAMOE_ROCE)
    gmm1CatlassContext_.End(true);  // All routed GMM2 tiles have published after FIX.
#endif
    timer_.SetWave(AscendTimer::NO_WAVE);
}

template <TemplateMegaMoeA8W4WaveTypeClass>
__aicore__ inline void MegaMoeA8W4Wave<TemplateMegaMoeA8W4WaveTypeFunc>::Process()
{
    this->ProcessWave(*this);
}

}  // namespace MegaMoeImpl

#undef TemplateMegaMoeA8W4WaveTypeClass
#undef TemplateMegaMoeA8W4WaveTypeFunc

#endif
