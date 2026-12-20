// Copyright (c) 2026, Lu Lu
#ifndef DEEPEP_OPTIMIZED_MEGA_MOE_GMM2_AIV_COMPLETION_HPP
#define DEEPEP_OPTIMIZED_MEGA_MOE_GMM2_AIV_COMPLETION_HPP
#include "kernel_operator.h"
#include "../catlass_gmm/a8w4_k_plan.hpp"

namespace MegaMoeOptimizedImpl {
// 0/1 用于 routed GMM2，2/3 用于 shared 写回；权重和 GMM1 分别使用 4..11、12..15。
// 每个通道只有一份 credit，生产者在 FIX 队列中等待，消费者在 AIV1 发布。
template <unsigned Full, unsigned Empty>
struct Gmm2AivCompletionChannel {
    static constexpr unsigned MODE = 4U;
    static constexpr unsigned FULL = Full;
    static constexpr unsigned EMPTY = Empty;
    static constexpr unsigned AIV1 = 16U;
    static_assert(FULL != EMPTY && EMPTY < GmmKernel::A8W4BufferPlan::BFull);

    __aicore__ static inline void InitConsumer()
    {
        if constexpr (g_coreType == AscendC::AIV) {
            if (AscendC::GetSubBlockIdx() == 1U) AscendC::CrossCoreSetFlag<MODE, PIPE_S>(EMPTY);
        }
    }
    __aicore__ static inline void WaitProducerSlot()
    {
        if constexpr (g_coreType == AscendC::AIC) {
            AscendC::CrossCoreWaitFlag<MODE, PIPE_FIX>(AIV1 | EMPTY);
        }
    }
    __aicore__ static inline void PublishProducerSlot()
    {
        if constexpr (g_coreType == AscendC::AIC) {
            AscendC::CrossCoreSetFlag<MODE, PIPE_FIX>(AIV1 | FULL);
        }
    }
    __aicore__ static inline void PublishCompleted(__gm__ int32_t* issued, int32_t sequence)
    {
        if constexpr (g_coreType == AscendC::AIC) {
            // 只保护事件槽；此前全部 GM 写回均排在同一 FIX 队列中。
            WaitProducerSlot();
            PublishProducerSlot();
            // Scalar 只通知本核下一个有效 slice 的写回/事件已提交；它不是数据完成标记。
            AscendC::WriteGmByPassDCache(issued, sequence);
        }
    }
    __aicore__ static inline bool IsIssued(__gm__ int32_t* issued, int32_t sequence)
    {
        return AscendC::ReadGmByPassDCache(issued) >= sequence;
    }
    __aicore__ static inline void WaitConsumer()
    {
        if constexpr (g_coreType == AscendC::AIV) {
            // 路由路径先检查 issued；共享阶段按确定的 tile 顺序等待 FIX 交出 UB。
            if (AscendC::GetSubBlockIdx() == 1U) AscendC::CrossCoreWaitFlag<MODE, PIPE_S>(FULL);
        }
    }
    __aicore__ static inline void ReleaseConsumer()
    {
        if constexpr (g_coreType == AscendC::AIV) {
            if (AscendC::GetSubBlockIdx() == 1U) AscendC::CrossCoreSetFlag<MODE, PIPE_S>(EMPTY);
        }
    }
    __aicore__ static inline void DrainProducer()
    {
        if constexpr (g_coreType == AscendC::AIC) {
            // 退出时回收最后一份 credit；无任务的生产核也消耗配对的初始化 credit。
            WaitProducerSlot();
            AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
        }
    }
};
using Gmm2AivCompletion = Gmm2AivCompletionChannel<0U, 1U>;
using SharedGmm2AivCompletion = Gmm2AivCompletionChannel<2U, 3U>;

// The native FP4 wave has no concurrent shared GMM2. Alternate the two
// FIX event pairs across all experts, without restarting at a wave boundary.
struct A4Gmm2Completion {
    using First = Gmm2AivCompletionChannel<0U, 1U>;
    using Second = Gmm2AivCompletionChannel<2U, 3U>;
    __aicore__ static inline void Init()
    {
        First::InitConsumer();
        Second::InitConsumer();
    }
    __aicore__ static inline void Publish(int32_t index)
    {
        if ((index & 1) == 0) {
            First::WaitProducerSlot();
            First::PublishProducerSlot();
        } else {
            Second::WaitProducerSlot();
            Second::PublishProducerSlot();
        }
    }
    __aicore__ static inline void Consume(int32_t index)
    {
        // Credits protect only the event. Each GM slice has its own storage.
        if ((index & 1) == 0) {
            First::WaitConsumer();
            First::ReleaseConsumer();
        } else {
            Second::WaitConsumer();
            Second::ReleaseConsumer();
        }
    }
    __aicore__ static inline void Drain()
    {
        First::DrainProducer();
        Second::DrainProducer();
    }
};
}  // namespace MegaMoeOptimizedImpl
#endif
