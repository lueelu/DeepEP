// Adapted from DeepGEMM-Ascend-public 2b14c07. Copyright (c) 2026 DeepSeek. MIT, see LICENSE.
#pragma once
#include <cstdint>
#include <c_api/asc_simd.h>
#include "mega_moe_timer.hpp"

namespace deepep_ht::mega_moe {
using namespace HtPipelineTiming;

template <bool Enabled>
class PipelineTimer {
    __gm__ int64_t* data_;
    uint32_t lane_;
    uint32_t counts_[DYNAMIC_TYPE_COUNT_ENUM]{};

    __aicore__ void write(uint32_t slot, bool end) {
        asc_store_dev(data_ + lane_ * COUNTERS_PER_CORE + 2 * slot + end,
                      static_cast<int64_t>(asc_get_system_cycle()));
    }

public:
    __aicore__ PipelineTimer(__gm__ int64_t* data, uint32_t lane) : data_(data), lane_(lane) {}
    __aicore__ void start(FixedTiming type) {
        if (data_ != nullptr and lane_ < N_CORE_COUNT and static_cast<uint32_t>(type) < FIXED_TIMING_COUNT)
            write(type, false);
    }
    __aicore__ void end(FixedTiming type) {
        if (data_ != nullptr and lane_ < N_CORE_COUNT and static_cast<uint32_t>(type) < FIXED_TIMING_COUNT)
            write(type, true);
    }
    __aicore__ uint32_t begin(DynamicTimingType type) {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT or static_cast<uint32_t>(type) >= DYNAMIC_TYPE_COUNT_ENUM)
            return MAX_DYNAMIC_ITER;
        const uint32_t index = counts_[type]++;
        if (index < MAX_DYNAMIC_ITER)
            write(FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER + index, false);
        return index;
    }
    __aicore__ void finish(DynamicTimingType type, uint32_t index) {
        if (data_ != nullptr and lane_ < N_CORE_COUNT and static_cast<uint32_t>(type) < DYNAMIC_TYPE_COUNT_ENUM and index < MAX_DYNAMIC_ITER)
            write(FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER + index, true);
    }
    __aicore__ void annotate(DynamicTimingType type, uint32_t index, uint32_t routed_tile) {
        const int family = type == AIV_DISPATCH_WAIT ? 0 : type == AIV_DISPATCH_SYNC ? 1 : type == AIC_GMM1_ISSUE ? 2 : -1;
        if (data_ != nullptr and lane_ < N_CORE_COUNT and index < MAX_TAGGED_ITER and family >= 0)
            asc_store_dev(data_ + N_TIMING_COUNT_END + lane_ * TAGS_PER_CORE + family * MAX_TAGGED_ITER + index,
                          (static_cast<int64_t>(routed_tile) + 1) * 2);
    }
    __aicore__ void observe_tag(DynamicTimingType type, uint32_t index, uint32_t block, bool shared = false) {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT or index >= MAX_DYNAMIC_ITER)
            return;
        const uint32_t family = type == AIC_GMM1_WAIT ? 0 : type == AIC_GMM2_WAIT ? 1 : 2;
        asc_store_dev(data_ + OBS_TAG_BASE + ((lane_ / 3) * 3 + family) * MAX_DYNAMIC_ITER + index,
                      ((static_cast<int64_t>(block) + 1) << 1) | static_cast<int64_t>(shared));
    }
    // One record per nonempty visit. A mixed M-block may be visited twice.
    __aicore__ void complete(DynamicTimingType type, int64_t start, uint32_t block, uint32_t rows,
                             uint32_t n = 0, uint32_t pass = 0, uint32_t pairs = 0) {
        const int64_t end = static_cast<int64_t>(asc_get_system_cycle());
        if (data_ == nullptr or lane_ >= N_CORE_COUNT or (lane_ % 3 != 2 and !(lane_ % 3 == 1 and (type == AIV_SWIGLU_TILE or type == AIV_SHARED_SWIGLU_TILE))) or rows == 0)
            return;
        const uint32_t index = counts_[type]++;
        if (index >= MAX_DYNAMIC_ITER)
            return;
        const uint32_t slot = FIXED_TIMING_COUNT + type * MAX_DYNAMIC_ITER + index;
        auto pair = data_ + lane_ * COUNTERS_PER_CORE + 2 * slot;
        asc_store_dev(pair, start);
        asc_store_dev(pair + 1, end);
        // Keep field widths and family order in sync with timer.py.
        const uint32_t family = type == AIV_DISPATCH_BLOCK ? 0 : type == AIV_SWIGLU_TILE ? 1 :
                                type == AIV_SHARED_SWIGLU_TILE ? 2 : 3;
        const int64_t tag = block | (int64_t{n} << 24) | (int64_t{rows} << 40) |
                            (int64_t{pass} << 50) | (int64_t{pairs} << 52);
        const uint32_t tag_base = lane_ % 3 == 1 ? AIV0_WORK_TAG_BASE + ((lane_ / 3) * 2 + family - 1) * MAX_DYNAMIC_ITER
                                                : WORK_TAG_BASE + (lane_ / 3) * WORK_TAGS_PER_CORE + family * MAX_DYNAMIC_ITER;
        asc_store_dev(data_ + tag_base + index, tag);
    }
    __aicore__ void flush() {
        if (data_ == nullptr or lane_ >= N_CORE_COUNT)
            return;
        for (uint32_t i = 0; i < DYNAMIC_TYPE_COUNT_ENUM; ++i)
            asc_store_dev(data_ + N_TIMING_COUNTER + lane_ * DYNAMIC_ITER_PER_CORE + i,
                          static_cast<int64_t>(counts_[i]));
        // 主机在 kernel/stream 完成后读取；不为 timer 额外 drain。
        asc_store_dev(data_ + lane_ * COUNTERS_PER_CORE + VERSION_OFFSET, int64_t{TIMER_PROTOCOL_VERSION});
    }
};

template <>
class PipelineTimer<false> {
public:
    __aicore__ PipelineTimer(__gm__ int64_t*, uint32_t) {}
    __aicore__ void start(FixedTiming) {}
    __aicore__ void end(FixedTiming) {}
    __aicore__ uint32_t begin(DynamicTimingType) { return 0; }
    __aicore__ void finish(DynamicTimingType, uint32_t) {}
    __aicore__ void annotate(DynamicTimingType, uint32_t, uint32_t) {}
    __aicore__ void observe_tag(DynamicTimingType, uint32_t, uint32_t, bool = false) {}
    __aicore__ void flush() {}
};

template <bool Enabled>
struct TimerScope {
    PipelineTimer<Enabled>& timer;
    DynamicTimingType type;
    uint32_t index;
    __aicore__ TimerScope(PipelineTimer<Enabled>& timer, DynamicTimingType type)
        : timer(timer), type(type), index(timer.begin(type)) {}
    __aicore__ ~TimerScope() { timer.finish(type, index); }
};
}
