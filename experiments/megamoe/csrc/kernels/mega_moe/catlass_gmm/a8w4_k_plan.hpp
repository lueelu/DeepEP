// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
#ifndef MEGA_MOE_A8W4_K_PLAN_H
#define MEGA_MOE_A8W4_K_PLAN_H
#include <cstdint>
#include <type_traits>

namespace MegaMoeImpl::GmmKernel {
#ifdef DEEPEP_EP32_N256
struct CompactL1 {
    static constexpr uint32_t stages = 6;
    static __aicore__ constexpr uint32_t Budget(uint32_t arch)
    {
#ifdef DEEPEP_EP32_UB_BYTES
        if (arch > DEEPEP_EP32_UB_BYTES) return DEEPEP_EP32_UB_BYTES;
#endif
        return arch;
    }
    static __aicore__ constexpr uint32_t ExpandedSlots(uint32_t arch)
    {
        return Budget(arch) >= 248U * 1024U ? 2U : 1U;
    }
    static constexpr uint32_t a = 0, b = stages * 48U * 256U;
    static constexpr uint32_t sa = b + stages * 65536U, sb = sa + 2U * 8192U;
    static_assert(sb + 2U * 20480U == 512U * 1024U);
    static __aicore__ constexpr uint32_t Depth(uint32_t rows)
    {
        return !rows || rows > 128U ? 2U : rows <= 48U ? 6U : rows <= 96U ? 5U : 4U;
    }
    template <uint32_t Depth> struct Layout {
        static_assert(Depth >= 4 && Depth <= 6);
        static constexpr uint32_t stride = (Depth == 6 ? 48U : Depth == 5 ? 96U : 128U) * 256U;
        static constexpr uint32_t weights = Depth * stride;
        static_assert(weights + Depth * 65536U <= sa);
    };
    // AIV0 publishes on 2..7 (ordinary uses 6..7). Keep the context handoff separate.
    static constexpr uint16_t contextEnd = 1, ready = 2, free = 8, scaleFree = free + stages;
    static_assert(contextEnd < ready && ready + stages == free && scaleFree + 2 == 16);
    // One N256 task. Both roles carry data phase across tasks, MX banks advance independently.
    template <uint32_t Steps>
    static __aicore__ constexpr uint32_t Window()
    {
        static_assert(Steps && Steps <= 32);
        return Steps > 10 ? 10U : Steps;
    }
    template <uint32_t Steps, class Produce, class LoadWindow>
    static __aicore__ inline void Supply(Produce produce, LoadWindow loadWindow)
    {
        constexpr std::true_type yes{};
        constexpr std::false_type no{};
        // W4 stays two steps ahead. Scale storage changes owners only at the window boundary.
        if constexpr (Steps >= 3U && Steps % Window<Steps>() == 0U) {
            constexpr uint32_t window = Window<Steps>();
            // Keep one MX issue/decode site for both up-projection banks.
#pragma unroll 1
            for (uint32_t start = 0; start < Steps; start += window) {
                loadWindow(start, window);
                produce(start, yes, yes);
                const uint32_t end = start + window == Steps ? Steps - 2U : start + window;
                for (uint32_t i = start + 1U; i < end; ++i) produce(i, no, yes);
            }
            produce(Steps - 2U, no, no);
            produce(Steps - 1U, no, no);
            return;
        }
        for (uint32_t i = 0; i < Steps; ++i) {
            const bool refresh = i % Window<Steps>() == 0;
            if (refresh) {
                constexpr uint32_t window = Window<Steps>();
                loadWindow(i, Steps - i < window ? Steps - i : window);
            }
            if (i + 2U < Steps) {
                if (refresh) produce(i, yes, yes);
                else produce(i, no, yes);
            } else if (refresh) produce(i, yes, no);
            else produce(i, no, no);
        }
    }
};
#endif
// Shared by AIC and AIV0: B must use exactly the same K window on both cores.
struct A8W4KPlan {
    uint32_t ka;
    uint32_t kb;
};
__aicore__ constexpr inline A8W4KPlan MakeA8W4KPlan(uint32_t m, uint32_t n, bool allowDynamicB)
{
#ifdef DEEPEP_MEGAMOE_ROCE
    const uint32_t kb = allowDynamicB && m <= 128U && n <= 256U ? 512U : 256U;
#else
    const uint32_t kb = allowDynamicB && m <= 256U && n <= 128U ? 512U : 256U;
#endif
    const uint32_t alignedM = (m + 15U) / 16U * 16U;
    if (alignedM == 0U || m >= n) {
        return {kb, kb};
    }
    const uint32_t balancedDepth = (n + 2U * alignedM - 1U) / (2U * alignedM);
#ifdef DEEPEP_MEGAMOE_ROCE
    const uint32_t capacityDepth = (64U * 1024U) / (alignedM * kb);
#else
    const uint32_t capacityDepth = (128U * 1024U) / (alignedM * kb);
#endif
    const uint32_t depth = balancedDepth < capacityDepth ? balancedDepth : capacityDepth;
    return {depth * kb, kb};
}
}  // namespace MegaMoeImpl::GmmKernel
#endif
