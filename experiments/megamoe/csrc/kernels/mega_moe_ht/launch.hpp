#pragma once
#include <cstdint>

struct HtA4Args {
    uint64_t output, counts;
    uint64_t w1, sf1, w2, sf2, sw1, ssf1, sw2, ssf2;
    uint64_t base, offsets, timer;
    uint32_t rank, bs;
    float clamp;
};

extern "C" void deepep_launch_ht_a4(void* stream, const HtA4Args& a);

// EP64 LL uses the same launch argument structure as the EP8
// entry. Channels are two lanes of 32 owner and 64 peer handles each.
// Rows points to 32 int32 counters written once per launch by AIV1.
// Experts is the global routed expert count, validated by the host binding.
extern "C" void deepep_launch_ll_a8(void* stream, const HtA4Args& a, uint64_t channels, uint64_t rows, uint32_t experts);
extern "C" void deepep_launch_ll_a4(void* stream, const HtA4Args& a, uint64_t channels, uint64_t rows, uint32_t experts);
