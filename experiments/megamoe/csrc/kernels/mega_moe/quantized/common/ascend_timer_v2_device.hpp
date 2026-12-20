// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#ifndef DEEPEP_OPTIMIZED_ASCEND_DEEPEP_MEGA_MOE_ASCEND_TIMER_V2_DEVICE_H
#define DEEPEP_OPTIMIZED_ASCEND_DEEPEP_MEGA_MOE_ASCEND_TIMER_V2_DEVICE_H

#include "../../common/ascend_timer_v2.hpp"

namespace OptimizedAscendTimer = AscendTimer;

class OptimizedAscendTimerDevice {
    static constexpr int DynamicTraceGroups = 32;
    static constexpr bool TraceAiv0 = true;

public:
    __aicore__ inline void Init(GM_ADDR timerAddr)
    {
#ifdef DEEPEP_MEGAMOE_TIMER
        timerAddr_ = timerAddr;
#else
        timerAddr_ = nullptr;
        coreId_ = -1;
        return;
#endif
        if (timerAddr_ == nullptr) {
            coreId_ = -1;
            return;
        }
        waveId_ = activeWaveId_ = OptimizedAscendTimer::NO_WAVE;
        activeType_ = activeIndex_ = waitType_ = waitIndex_ = -1;
        expert_ = -1;
        tileActive_ = false;
        int blockId = AscendC::GetBlockIdx();
        int taskRatio = AscendC::GetTaskRation();
        if (taskRatio <= 0) {
            coreId_ = -1;
            return;
        }
        // A MIX_AIC_1_2 launch has one AIC and two AIV lanes per logical
        // group.  GetTaskRation() is engine-local: it is 1 on AIC and 2 on
        // AIV, so deriving the group width from it maps AIC block 1 to slot 2
        // (which the host decodes as group 0 / AIV1).  Keep the published
        // [AIC, AIV0, AIV1] layout independent of the current engine.
        constexpr int coresPerGroup = 3;
        if ASCEND_IS_AIV {
            int groupId = blockId / taskRatio;
            coreId_ = groupId * coresPerGroup + AscendC::GetSubBlockIdx() + 1;
        } else {
            coreId_ = blockId * coresPerGroup;
        }
        countersBase_ = coreId_ * OptimizedAscendTimer::N_TIMING_COUNTER_PER_CORE_ALIGN;
        wavesBase_ = OptimizedAscendTimer::WAVE_ID_OFFSET + coreId_ * OptimizedAscendTimer::WAVE_ID_PER_CORE_ALIGN;
        metadataBase_ = OptimizedAscendTimer::TASK_METADATA_OFFSET +
                        coreId_ * OptimizedAscendTimer::DYNAMIC_TYPE_COUNT * OptimizedAscendTimer::MAX_DYNAMIC_ITER * 2;
        for (int typeId = 0; typeId < OptimizedAscendTimer::DYNAMIC_TYPE_COUNT; ++typeId) {
            dynamicCounts_[typeId] = 0;
        }
    }

    __aicore__ inline bool Enabled() const
    {
        return timerAddr_ != nullptr && coreId_ >= 0 && coreId_ < OptimizedAscendTimer::N_CORE_COUNT;
    }

    __aicore__ inline bool DynamicEnabled() const
    {
        return Enabled() && coreId_ < DynamicTraceGroups * 3 && (TraceAiv0 || coreId_ % 3 != 1);
    }

    // 由调度层指定实际服务的 Wave，不能从本核任务序号反推。
    __aicore__ inline void SetWave(int64_t waveId)
    {
        if (Enabled()) {
            waveId_ = waveId;
        }
    }

    __aicore__ inline void SetSlice(int expert, uint32_t rowStart, uint32_t rows)
    {
        if (!Enabled()) {
            return;
        }
        expert_ = expert;
        sliceRow_ = rowStart;
        rowStart_ = rowStart;
        rows_ = rows;
        nTile_ = -1;
    }

    __aicore__ inline void ClearSlice()
    {
        if (Enabled()) {
            expert_ = -1;
        }
    }

    // 只观察 Scalar 推进；异步搬运的完成由算法原有依赖保证，timer 不排空流水。
    __aicore__ inline bool StartTile(OptimizedAscendTimer::DynamicTimingType type, uint32_t m, uint32_t n,
                                     uint32_t rows, uint32_t tileN = 256U)
    {
        if (!DynamicEnabled() || expert_ < 0) {
            return false;
        }
        tileActive_ = true;
        rowStart_ = sliceRow_ + m;
        rows_ = rows;
        // 完整 token 行没有 N tile；沿用 -1 元数据，解析端不把它误标为第 0 列块。
        // Use routed logical N128 or the selected shared N192/N224/N256 width.
        nTile_ = n == static_cast<uint32_t>(-1) ? -1 : static_cast<int>(n / tileN);
        activeType_ = static_cast<int>(type);
        activeWaveId_ = waveId_;
        tileStart_ = AscendC::GetSystemCycle();
        activeIndex_ = BeginRaw<false>(activeType_, tileStart_, activeWaveId_);
        return true;
    }

    __aicore__ inline void EndTile()
    {
        if (!Enabled() || !tileActive_) {
            return;
        }
        if (activeIndex_ >= 0) {
            const int64_t end = AscendC::GetSystemCycle();
            const int slot = DynamicTimingIndex(activeType_, activeIndex_);
            WriteStart(slot, tileStart_);
            WriteEnd(slot, end);
        }
        activeType_ = activeIndex_ = -1;
        tileActive_ = false;
    }

    __aicore__ inline void Start(OptimizedAscendTimer::FixedTiming type)
    {
        int timingId = static_cast<int>(type);
        if (!Enabled() || timingId < 0 || timingId >= OptimizedAscendTimer::FIXED_TIMING_COUNT) {
            return;
        }
        WriteWave(timingId, OptimizedAscendTimer::NO_WAVE);
        WriteStart(timingId, AscendC::GetSystemCycle());
    }

    __aicore__ inline void End(OptimizedAscendTimer::FixedTiming type)
    {
        int timingId = static_cast<int>(type);
        if (!Enabled() || timingId < 0 || timingId >= OptimizedAscendTimer::FIXED_TIMING_COUNT) {
            return;
        }
        WriteEnd(timingId, AscendC::GetSystemCycle());
    }

    __aicore__ inline void Start(OptimizedAscendTimer::TailTiming type)
    {
        if (!Enabled()) return;
        WriteWave(type, OptimizedAscendTimer::NO_WAVE);
        WriteStart(type, AscendC::GetSystemCycle());
    }

    __aicore__ inline void End(OptimizedAscendTimer::TailTiming type, uint32_t completedRows = 0U)
    {
        if (!Enabled()) return;
        WriteEnd(type, AscendC::GetSystemCycle());
        if (type == OptimizedAscendTimer::AIV_EARLY_REDUCE) {
            WriteValue(countersBase_ + OptimizedAscendTimer::EARLY_REDUCED_ROWS, completedRows);
        }
    }

    // 旁路观察已有生命周期边界，不改变活动tile状态，不增加任何流水同步。
    __aicore__ inline int BeginBoundary(OptimizedAscendTimer::DynamicTimingType type)
    {
        if (!DynamicEnabled()) {
            return -1;
        }
        return BeginRaw(static_cast<int>(type), AscendC::GetSystemCycle(), waveId_);
    }
    __aicore__ inline void EndBoundary(OptimizedAscendTimer::DynamicTimingType type, int index)
    {
        if (Enabled() && index >= 0) {
            EndRaw(static_cast<int>(type), index, AscendC::GetSystemCycle());
        }
    }

    // 每次 slice 独立记录；依赖等待会把当前执行段拆成真实的前后两段。
    __aicore__ inline void StartSpan(OptimizedAscendTimer::DynamicTimingType type)
    {
        if (!DynamicEnabled()) {
            return;
        }
        activeType_ = static_cast<int>(type);
        activeWaveId_ = waveId_;
        activeIndex_ = BeginRaw(activeType_, AscendC::GetSystemCycle(), activeWaveId_);
    }

    __aicore__ inline void EndSpan(OptimizedAscendTimer::DynamicTimingType type)
    {
        if (!Enabled() || activeType_ != static_cast<int>(type)) {
            return;
        }
        EndRaw(activeType_, activeIndex_, AscendC::GetSystemCycle());
        activeType_ = -1;
        activeIndex_ = -1;
    }

    __aicore__ inline bool BeginWait(OptimizedAscendTimer::DynamicTimingType type)
    {
        if (!Enabled() || activeType_ < 0 || waitType_ >= 0) {
            return false;
        }
        // GM flag 轮询已通过原有同步确认数据就绪；此处不新增 PIPE_ALL，
        // 避免把其他流水排空时间误计为数据依赖等待。
        int64_t cycle = AscendC::GetSystemCycle();
        waitType_ = static_cast<int>(type);
        if (tileActive_) {
            // 一个 tile 最多一次输入等待；无等待的 tile 在 WAIT 数组中保留空槽。
            waitIndex_ = activeIndex_;
            dynamicCounts_[waitType_] = dynamicCounts_[activeType_];
            if (waitIndex_ >= 0) {
                WriteMetadata(waitType_, waitIndex_);
                WriteWave(DynamicTimingIndex(waitType_, waitIndex_), activeWaveId_);
                WriteStart(DynamicTimingIndex(waitType_, waitIndex_), cycle);
            }
        } else {
            EndRaw(activeType_, activeIndex_, cycle);
            waitIndex_ = BeginRaw(waitType_, cycle, activeWaveId_);
        }
        return true;
    }

    __aicore__ inline void EndWait()
    {
        if (!Enabled() || waitType_ < 0) {
            return;
        }
        int64_t cycle = AscendC::GetSystemCycle();
        EndRaw(waitType_, waitIndex_, cycle);
        waitType_ = -1;
        waitIndex_ = -1;
        if (tileActive_) {
            // The tile starts when its input wait ends. Emit its pair at retirement.
            tileStart_ = cycle;
        } else {
            activeIndex_ = BeginRaw(activeType_, cycle, activeWaveId_);
        }
    }

    __aicore__ inline void FlushDynamicCounts()
    {
        if (!Enabled()) {
            return;
        }
        for (int typeId = 0; typeId < OptimizedAscendTimer::DYNAMIC_TYPE_COUNT; ++typeId) {
            int32_t index = OptimizedAscendTimer::N_TIMING_COUNTER +
                            coreId_ * OptimizedAscendTimer::DYNAMIC_ITER_PER_CORE_ALIGN + typeId;
            WriteValue(index, dynamicCounts_[typeId]);
        }
    }

private:
    GM_ADDR timerAddr_ = nullptr;
    int coreId_ = -1;
    int countersBase_;
    int wavesBase_;
    int metadataBase_;
    int64_t waveId_ = OptimizedAscendTimer::NO_WAVE;
    int64_t activeWaveId_ = OptimizedAscendTimer::NO_WAVE;
    int dynamicCounts_[OptimizedAscendTimer::DYNAMIC_TYPE_COUNT];
    int activeType_ = -1;
    int activeIndex_ = -1;
    int waitType_ = -1;
    int waitIndex_ = -1;
    bool tileActive_ = false;
    int64_t tileStart_;
    int expert_ = -1;
    int nTile_ = -1;
    uint32_t sliceRow_ = 0;
    uint32_t rowStart_ = 0;
    uint32_t rows_ = 0;

    __aicore__ inline void WriteMetadata(int typeId, int index)
    {
        if (expert_ < 0) {
            return;
        }
        const int offset = metadataBase_ + (typeId * OptimizedAscendTimer::MAX_DYNAMIC_ITER + index) * 2;
        WriteValue(offset, static_cast<int64_t>((static_cast<uint64_t>(expert_ + 1) << 32) | rowStart_));
        WriteValue(offset + 1, static_cast<int64_t>((static_cast<uint64_t>(nTile_ + 1) << 32) | rows_));
    }

    template <bool WriteInitialTime = true>
    __aicore__ inline int BeginRaw(int typeId, int64_t cycle, int64_t wave)
    {
        int index = dynamicCounts_[typeId]++;
        // 即使溢出也保留实际计数，主机必须报错，不能静默输出截断流水。
        if (index >= OptimizedAscendTimer::MAX_DYNAMIC_ITER) {
            return -1;
        }
        WriteMetadata(typeId, index);
        WriteWave(DynamicTimingIndex(typeId, index), wave);
        if constexpr (WriteInitialTime) WriteStart(DynamicTimingIndex(typeId, index), cycle);
        return index;
    }

    __aicore__ inline void EndRaw(int typeId, int index, int64_t cycle)
    {
        if (index >= 0) {
            WriteEnd(DynamicTimingIndex(typeId, index), cycle);
        }
    }

    __aicore__ inline int DynamicTimingIndex(int typeId, int taskIndex) const
    {
        return OptimizedAscendTimer::FIXED_TIMING_COUNT + typeId * OptimizedAscendTimer::MAX_DYNAMIC_ITER + taskIndex;
    }

    __aicore__ inline int32_t BufferIndex(int timingId) const
    {
        return countersBase_ + timingId * 2;
    }

    __aicore__ inline void WriteValue(int32_t index, int64_t value) const
    {
        AscendC::GlobalTensor<int64_t> timer;
        timer.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(timerAddr_));
        timer(index) = value;
    }

    __aicore__ inline void WriteWave(int timingId, int64_t waveId)
    {
        WriteValue(wavesBase_ + timingId, waveId);
    }

    __aicore__ inline void WriteStart(int timingId, int64_t cycle)
    {
        // Fixed IDs and dynamic slots have already been checked by the caller.
        WriteValue(BufferIndex(timingId), cycle);
    }

    __aicore__ inline void WriteEnd(int timingId, int64_t cycle)
    {
        // Fixed IDs and dynamic slots have already been checked by the caller.
        WriteValue(BufferIndex(timingId) + 1, cycle);
    }
};

class OptimizedAscendTimerTileScope {
public:
    __aicore__ inline OptimizedAscendTimerTileScope(OptimizedAscendTimerDevice* timer,
                                                    OptimizedAscendTimer::DynamicTimingType type, uint32_t m,
                                                    uint32_t n, uint32_t rows, uint32_t tileN = 256U)
        : timer_(timer != nullptr && timer->StartTile(type, m, n, rows, tileN) ? timer : nullptr)
    {
    }
    __aicore__ inline ~OptimizedAscendTimerTileScope()
    {
        if (timer_ != nullptr) {
            timer_->EndTile();
        }
    }

private:
    OptimizedAscendTimerDevice* timer_;
};

// Prologue 区间保留已有资源析构边界，但不额外强制异步流水完成。
// 声明在资源之前，使原有析构先于 EndSpan；导出为 ISSUE/观察区间。
class OptimizedAscendTimerSpanScope {
public:
    __aicore__ inline OptimizedAscendTimerSpanScope(OptimizedAscendTimerDevice* timer,
                                                    OptimizedAscendTimer::DynamicTimingType type)
        : timer_(timer), type_(type)
    {
        if (timer_ != nullptr) {
            timer_->StartSpan(type_);
        }
    }
    __aicore__ inline ~OptimizedAscendTimerSpanScope()
    {
        if (timer_ != nullptr) {
            timer_->EndSpan(type_);
        }
    }

private:
    OptimizedAscendTimerDevice* timer_;
    OptimizedAscendTimer::DynamicTimingType type_;
};

// 作用域只包围已有的依赖等待，不改变等待条件和 flag 发布顺序。
class OptimizedAscendTimerWaitScope {
public:
    __aicore__ inline OptimizedAscendTimerWaitScope(OptimizedAscendTimerDevice* timer,
                                                    OptimizedAscendTimer::DynamicTimingType type)
        : timer_(timer != nullptr && timer->BeginWait(type) ? timer : nullptr)
    {
    }
    __aicore__ inline ~OptimizedAscendTimerWaitScope()
    {
        if (timer_ != nullptr) {
            timer_->EndWait();
        }
    }

private:
    OptimizedAscendTimerDevice* timer_;
};

#endif  // DEEPEP_OPTIMIZED_ASCEND_DEEPEP_MEGA_MOE_ASCEND_TIMER_V2_DEVICE_H
