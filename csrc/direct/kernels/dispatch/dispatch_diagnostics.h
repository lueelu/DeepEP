#pragma once

#include <cstdint>

#ifndef DEEPEP_CLOS_DEBUG
#define DEEPEP_CLOS_DEBUG 0
#endif

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__) || defined(__NPU_ARCH__)
#include "simt_api/device_warp_functions.h"
#include "utils/debug/asc_assert.h"
#include "utils/debug/asc_printf.h"
#endif

// Extra plan and prefix checks are compiled only in debug builds. Unconditional
// guards still trap in both builds, including WQE and output capacity checks.
#if DEEPEP_CLOS_DEBUG
#define DEEPEP_TRAP_LOG(...) AscendC::printf(__VA_ARGS__)

// Call inside the failing branch. In these 1-D VFs the lowest active lane
// reports this warp's failure, even when lane 0 did not fail. All failing
// lanes still trap. Keep format arguments inside the elected lane's branch.
#define DEEPEP_DISPATCH_SIMT_TRAP(fmt, ...)                                                        \
    do {                                                                                           \
        const uint32_t fault_mask = asc_activemask();                                              \
        const uint32_t lane_bit = 1U << (threadIdx.x & 31U);                                       \
        if ((fault_mask & (lane_bit - 1U)) == 0U) {                                                \
            __asc_simt_vf::printf("[CLOS_DISPATCH] tid=%u mask=0x%x " fmt "\n",                    \
                                  uint32_t(threadIdx.x), fault_mask, __VA_ARGS__);                 \
        }                                                                                          \
        __asc_simt_vf::__trap();                                                                   \
    } while (0)
#else
#define DEEPEP_TRAP_LOG(...) ((void)0)
#define DEEPEP_DISPATCH_SIMT_TRAP(...) __asc_simt_vf::__trap()
#endif
