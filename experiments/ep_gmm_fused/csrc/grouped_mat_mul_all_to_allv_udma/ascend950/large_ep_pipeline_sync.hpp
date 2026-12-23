/* Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#ifndef DEEPEP_LARGE_EP_PIPELINE_SYNC_HPP
#define DEEPEP_LARGE_EP_PIPELINE_SYNC_HPP
#include "large_ep_pipeline_launch.hpp"
#include "large_ep_lane_plan.hpp"
namespace deepep::ep_gmm_fused::LargeEpPipeline {
// Ready follows the two control flags. Complete follows the physical data ring.
struct SyncState {
    __gm__ int32_t* control;
    CATLASS_DEVICE explicit SyncState(GM_ADDR syncMmadFinish)
        : control(reinterpret_cast<__gm__ int32_t*>(syncMmadFinish))
    {
    }
    CATLASS_DEVICE __gm__ int32_t* Core(uint32_t core, uint32_t stage) const
    {
        return control + SignalLayout::CoreWord(core, stage);
    }
    CATLASS_DEVICE __gm__ int32_t* Ready(uint32_t stage) const
    {
        return control + SignalLayout::ReadyWord(stage);
    }
    CATLASS_DEVICE __gm__ int32_t* Complete(uint32_t slot) const
    {
        return control + SignalLayout::CompleteWord(slot);
    }
    CATLASS_DEVICE __gm__ int32_t* Overflow(uint32_t stage, uint32_t chunk) const
    {
        return control + SignalLayout::OverflowWord(stage, chunk);
    }
    // Mode4 4/5 target paired AIV0; stage releases use mode2 0/1.
    // CATLASS barriers8/9/10 and SyncAll<true> flag14 remain reserved.
    CATLASS_DEVICE static void PublishChunk(uint32_t stage)
    {
        AscendC::CrossCoreSetFlag<4, PIPE_FIX>(4 + stage);
    }
    CATLASS_DEVICE static void WaitChunk(uint32_t stage)
    {
        AscendC::CrossCoreWaitFlag<4, PIPE_S>(4 + stage);
    }
    CATLASS_DEVICE static void WaitReleased(uint32_t stage)
    {
        Catlass::Arch::CrossCoreFlag flag(stage);
        Catlass::Arch::CrossCoreWaitFlag(flag);
    }
    CATLASS_DEVICE static void Release(uint32_t stage)
    {
        Catlass::Arch::CrossCoreFlag flag(stage);
        Catlass::Arch::CrossCoreSetFlag<2, PIPE_MTE3>(flag);
    }
};
}  // namespace deepep::ep_gmm_fused::LargeEpPipeline
#endif
