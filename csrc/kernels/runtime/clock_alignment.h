// Copyright (c) 2026, Lu Lu

#pragma once

#include <cstddef>
#include <cstdint>

#include "../launch.hpp"
#include "../dispatch/low_latency/common/ep_memory_server_dedup_count_layout.h"
#include "../combine/low_latency/ep_memory_server_dedup_buffer_layout.h"

namespace deepep {
namespace clock_alignment {

constexpr uint32_t kVersion = 1U;
constexpr uint32_t kSampleWords = 8U;
constexpr uint32_t kMaxSamples = 256U;
constexpr uint32_t kMaxWarmupSamples = 32U;
constexpr uint64_t kCyclesPerSecond = 1000000000ULL;

// Window 0 of each existing MTE mapping. Each rank has one cache-line
// slot per message direction, above Dispatch counts and Combine flags.
constexpr uint64_t kRegionOffset = 1536ULL * 1024U;
constexpr uint64_t kSlotBytes = 64U;
constexpr uint64_t kBankBytes = DispatchDedup::DISPATCH_DEDUP_MAX_RANK_SIZE * kSlotBytes;
constexpr uint64_t kRequestBase = kRegionOffset;
constexpr uint64_t kResponseBase = kRequestBase + kBankBytes;
constexpr uint64_t kTimestampBase = kResponseBase + kBankBytes;
constexpr uint64_t kRegionEnd = kTimestampBase + kBankBytes;
static_assert(kRegionOffset >= COMBINE_DEDUP_EP_SERVER_DEDUP_COMBINE_CONTROL_OFFSET +
                                   COMBINE_DEDUP_EP_SERVER_DEDUP_COMBINE_SERVER_READY_OFFSET + 64U * 512U,
              "clock slots must follow all Combine ready flags");
static_assert(kRegionEnd <= DispatchDedup::kEpServerDedupControlBytes &&
                  kRegionEnd <= COMBINE_DEDUP_EP_SERVER_DEDUP_SHARED_DATA_OFFSET,
              "clock controls must remain below both LL payloads");

enum class ClockState : uint64_t {
    Ready = 1U,
    Request = 2U,
    Response = 3U,
    Timestamp = 4U,
    Ack = 5U,
};

enum class SampleStatus : uint32_t {
    Success = 0U,
    InvalidTiming = 1U,
    Timeout = 2U,
    InvalidConfiguration = 3U,
};

// The Python reader unpacks word 6 as sequence (low) and status (high).
struct alignas(32) Sample {
    uint64_t t0 = 0U;
    uint64_t t1 = 0U;
    uint64_t t2 = 0U;
    uint64_t t3 = 0U;
    uint64_t roundTripCycles = 0U;
    int64_t offsetCycles = 0;
    uint32_t sequence = 0U;
    uint32_t status = uint32_t(SampleStatus::InvalidConfiguration);
    uint64_t reserved = 0U;
};
static_assert(offsetof(Sample, sequence) == 48U && offsetof(Sample, status) == 52U, "clock sample status ABI");
static_assert(sizeof(Sample) == kSampleWords * sizeof(uint64_t), "clock sample ABI changed");

}  // namespace clock_alignment
}  // namespace deepep

extern "C" {
DEEPEP_EXPORT void deepep_clock_sync_kernel_do(void* stream, uint8_t* comm_args, uint8_t* samples,
                                               uint32_t sample_count, uint32_t warmup_sample_count, uint64_t magic,
                                               uint64_t timeout_cycles, uint32_t instance_id, int rank, int world);
DEEPEP_EXPORT void deepep_clock_sleep_at_kernel_do(void* stream, uint64_t local_deadline, uint8_t* release_cycles);
}
