#pragma once

#include <cstdint>

namespace deepep::megamoe::clock {
constexpr uint32_t kSamples = 64;
constexpr uint32_t kWarmups = 8;
constexpr uint32_t kMaxRanks = 128;
constexpr uint32_t kMailboxBytes = 128;
constexpr uint32_t kScratchBytes = kMailboxBytes * (kMaxRanks + kWarmups + kSamples);
constexpr uint64_t kTimeout = 10'000'000'000ULL;
}  // namespace deepep::megamoe::clock

extern "C" void ep_clock_sample(void* stream, uint8_t* context, int64_t* rows, bool reset);
extern "C" void ep_clock_wait(void* stream, uint64_t deadline, int64_t* stamps);
