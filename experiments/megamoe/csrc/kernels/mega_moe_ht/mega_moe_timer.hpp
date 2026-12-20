// Adapted from DeepGEMM-Ascend-public 2b14c07. Copyright (c) 2026 DeepSeek. MIT, see LICENSE.
#pragma once

namespace HtPipelineTiming {
// v10 observes native producer publications, consumer readiness and URMA checkpoints.
constexpr int TIMER_PROTOCOL_VERSION = 11;
enum FixedTiming {
    KERNEL_TIMING_IDX,
    AIV_METADATA,
    AIC_METADATA_WAIT,
    AIC_END_SYNC,
    AIV_FINAL_CROSS_RANK_WAIT,
    AIV_OUTPUT_SYNC,
    AIV_FINAL_REDUCE_POLL,
    FIXED_TIMING_COUNT
};
enum DynamicTimingType {
    AIV_DISPATCH_WAIT,
    AIV_DISPATCH_BLOCK,
    AIV_DISPATCH_SYNC,
    AIV_GMM1_PROLOGUE_ISSUE,
    AIV_GMM2_PROLOGUE_ISSUE,
    AIC_GMM1_WAIT,
    AIC_GMM2_WAIT,
    AIC_GMM1_ISSUE,
    AIC_GMM2_ISSUE,
    AIC_SHARED_GMM1_ISSUE,
    AIC_SHARED_GMM2_ISSUE,
    AIV_SWIGLU_TILE,
    AIV_SHARED_SWIGLU_TILE,
    AIV_COMBINE_WAIT,
    AIV_SHARED_GMM2_WAIT,
    AIV_COMBINE_BLOCK,
    AIV_REDUCE_ISSUE,
    AIV1_SCHED_POLL,
    AIV_COMBINE_URMA_SEND,
    AIV_COMBINE_CQE_WAIT,
    AIV_COMBINE_MTE_PREFIX,
    AIV_COMBINE_MTE_DRAIN,
    DYNAMIC_TYPE_COUNT_ENUM
};
// Reuse an AIV0-only event slot on AIV1, keeping the v8 timestamp layout.
constexpr auto AIV_SHARED_INPUT_EXPAND = AIV_GMM1_PROLOGUE_ISSUE;
// Per-lane, per-family capacity for tile/stage/row/chunk events. Keep actual
// counts on overflow so the host rejects partial traces (e.g. skewed routing).
constexpr int MAX_DYNAMIC_ITER = 8192;
constexpr int N_CORE_COUNT = 96;
constexpr int COUNTERS_PER_CORE =
    ((FIXED_TIMING_COUNT + DYNAMIC_TYPE_COUNT_ENUM * MAX_DYNAMIC_ITER) * 2 + 15) / 16 * 16;
constexpr int N_TIMING_COUNTER = COUNTERS_PER_CORE * N_CORE_COUNT;
constexpr int DYNAMIC_ITER_PER_CORE = (DYNAMIC_TYPE_COUNT_ENUM + 15) / 16 * 16;
constexpr int N_TIMING_COUNT_END = N_TIMING_COUNTER + N_CORE_COUNT * DYNAMIC_ITER_PER_CORE;
constexpr int MAX_TAGGED_ITER = 256;
constexpr int TAG_FAMILY_COUNT = 3;
constexpr int TAGS_PER_CORE = TAG_FAMILY_COUNT * MAX_TAGGED_ITER;
constexpr int WORK_TAG_BASE = N_TIMING_COUNT_END + N_CORE_COUNT * TAGS_PER_CORE;
constexpr int WORK_TAGS_PER_CORE = 4 * MAX_DYNAMIC_ITER;
constexpr int OBS_TAG_BASE = WORK_TAG_BASE + (N_CORE_COUNT / 3) * WORK_TAGS_PER_CORE;
// Two ready waits per AIC and one prefix publication per AIV1, indexed by core group.
constexpr int AIV0_WORK_TAG_BASE = OBS_TAG_BASE + (N_CORE_COUNT / 3) * 3 * MAX_DYNAMIC_ITER;
constexpr int TOTAL_BUFFER_SIZE = AIV0_WORK_TAG_BASE + (N_CORE_COUNT / 3) * 2 * MAX_DYNAMIC_ITER;
constexpr int VERSION_OFFSET = COUNTERS_PER_CORE - 1;
static_assert(VERSION_OFFSET >= (FIXED_TIMING_COUNT + DYNAMIC_TYPE_COUNT_ENUM * MAX_DYNAMIC_ITER) * 2);
}
