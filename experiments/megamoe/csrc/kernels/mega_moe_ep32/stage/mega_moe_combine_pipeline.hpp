// Copyright (c) 2026, Lu Lu
#ifndef MEGA_MOE_COMBINE_PIPELINE_H
#define MEGA_MOE_COMBINE_PIPELINE_H

#include "kernels/mega_moe/stage/mega_moe_gmm2_combine.hpp"

namespace MegaMoeImpl {

// The metadata is consumed at issue. Only row bodies and their MTE3 credits survive a transition.
class CrossExpertCombinePipeline {
public:
    __aicore__ inline bool Enabled(const Params& params) const
    {
        return UseHierarchicalRoce(params.tilingData);
    }

    // The caller has acquired this slice's GMM2-ready counter. Ownership and
    // route metadata are identical to RunTokenCombineSlice<true>.
    __aicore__ inline void IssueSlice(const MoeStageCommonConfig& common, const Params& params,
                                      const ExpertLoopState& state, uint32_t rowStart, const WorkRange& owned,
                                      int32_t rowStep = 1)
    {
        if (!initialized_) {
            const uint32_t stride = CalcGatewayCombinePacketRowBytes(common.tokenHiddenDim);
#ifdef DEEPEP_EP32_NATIVE
            const uint32_t slots = NativeReturnSlots(stride);
#else
            const uint32_t slots = params.tilingData->bf16Decode && stride * 4U <=
                WAVE_COMBINE_UB_LIMIT - WAVE_COMBINE_UB_BASE ? 4U : 2U;
#endif
            mask_ = slots - 1U;
            buffers_ = slots == 4U ? InitWaveCombineBuffers<COMBINE_NO_QUANT, true, 4U>(common, scratch_, true)
                                    : InitWaveCombineBuffers<COMBINE_NO_QUANT, true, 2U>(common, scratch_, true);
#ifdef DEEPEP_EP32_NATIVE
            // Direct SwiGLU uses [128,136) KiB, MX scratch starts at 192 KiB, Cube at 208 KiB.
            const uint32_t bytes = slots * buffers_.slotStrideBytes;
            independent_ = bytes <= 44U * 1024U && UsePacketizedGatewayCombine(params.tilingData);
            if (independent_)
                scratch_.rowBufferTensor = LocalTensor<bfloat16_t>(TPosition::VECIN, 140U * 1024U, bytes / 2U);
#endif
            initialized_ = true;
        }
        GlobalTensor<bfloat16_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.gmm2MmadResPtr));
        const uint64_t offset = params.peermemInfo.combineSendPtr - params.peermemInfo.rankSyncInWorldPtr;
        for (uint32_t i = 0U; i < owned.count; ++i) {
            const uint32_t slot = nextSlot_;
            if (inFlight_ > mask_) RetireOldest();
            const int32_t localRow = static_cast<int32_t>(owned.start) + static_cast<int32_t>(i) * rowStep;
            const uint32_t row = rowStart + static_cast<uint32_t>(localRow);
            const uint64_t globalRow = static_cast<uint64_t>(state.globalTokenStartIndex) + row;
            // A reused slot has already retired its MTE3 completion, even across experts.
            auto send = [&](auto& route) __aicore__ {
                SendWaveCombineToken<COMBINE_NO_QUANT, false>(common, buffers_, scratch_, params, source, offset,
                                                              globalRow, route, slot);
            };
#ifdef DEEPEP_EP32_DIRECT96
            if (owned.count <= 2U && UsePacketizedGatewayCombine(params.tilingData)) {
                static_assert(META_INFO_SIZE == INT32_PER_256B && Direct96::returnWord < META_INFO_SIZE);
                auto* meta = reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr);
                uint32_t word = ReadGmByPassDCache(meta + globalRow * META_INFO_SIZE + Direct96::returnWord);
                send(word);
            } else
#endif
            {
                PreloadWaveCombineMetaInfo(params, scratch_, globalRow, 1U, 0U);
                send(scratch_.metaInfoTensor);
            }
            ++inFlight_;
            nextSlot_ = (slot + 1U) & mask_;
        }
    }

#ifdef DEEPEP_EP32_NATIVE
    __aicore__ inline bool Independent() const { return !inFlight_ || independent_; }

    __aicore__ inline void BeforeActivation(bool direct)
    {
        if (!direct || !independent_) Drain(!direct);
    }
#endif
    __aicore__ inline void Drain(bool gmActivation = false)
    {
        if (!inFlight_) return;
        while (inFlight_) RetireOldest();
#ifdef DEEPEP_EP32_NATIVE
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
        // The GM activation loads gate/up on MTE2 then waits MTE2_V before its first VF.
        // Direct FIX input has no such edge. Keep the explicit handoff for a shared ring.
#ifdef DEEPEP_EP32_DIRECT96
        if (!independent_)
#else
        if (!independent_ || !gmActivation)
#endif
            SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
#endif
        nextSlot_ = 0U;
    }

private:
    WaveCombineBufferConfig buffers_{};
    WaveCombineScratch scratch_{};
    bool initialized_ = false;
#ifdef DEEPEP_EP32_NATIVE
    bool independent_ = false;
#endif
    uint32_t mask_ = 0U, inFlight_ = 0U, nextSlot_ = 0U;

    __aicore__ inline void RetireOldest()
    {
        const uint32_t slot = (nextSlot_ - inFlight_) & mask_;
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
#ifndef DEEPEP_EP32_NATIVE
        // Observe completion on Scalar as well, before allowing V/Scalar to
        // overwrite stage UB. This orders through MTE2, not a global PIPE_ALL.
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
#endif
        --inFlight_;
    }
};

}  // namespace MegaMoeImpl
#endif
