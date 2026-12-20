// Ascend 950 benchmark only. Four-timestamp exchange adapted from DeepGEMM
// 2b14c07, using the prepared MTE peer table instead of a second runtime.
#include "clock_align.hpp"
#include "mc2_common/mc2_moe_context.hpp"
#include "basic_api/kernel_basic_intf.h"
#if defined(__NPU_DEVICE__)
#include <c_api/asc_simd.h>
#endif

#if !defined(ASCEND_DEEPEP_DISABLE_MEGA_MOE_EXCEPTION_DUMP)
#error "Clock mailboxes require the reserved MTE exception area to be unused"
#endif

namespace deepep::megamoe::clock {
#if defined(__NPU_DEVICE__)
struct alignas(kMailboxBytes) Mailbox {
    uint64_t ready, request;
};

struct alignas(kMailboxBytes) Reply {
    uint64_t received, replied;
};

struct Workspace {
    Mailbox box[kMaxRanks];
    Reply replies[kWarmups + kSamples];
};
static_assert(sizeof(Workspace) == kScratchBytes);

__aicore__ inline uint64_t Now()
{
    return static_cast<uint64_t>(asc_get_system_cycle());
}

__aicore__ inline uint64_t Poll(__gm__ uint64_t* ptr, uint64_t previous, uint64_t start)
{
    do {
        const uint64_t value = asc_load_dev(ptr);
        if (value > previous) return value;
    } while (Now() - start < kTimeout);
    return 0;
}
#endif

// One AIV per rank. Each peer owns one mailbox at rank 0 and one at its
// local address. A separate reset launch completes on all ranks before probing.
__global__ __mix__(0, 1) void ep_clock_exchange(__gm__ uint8_t* raw, __gm__ int64_t* rows, bool reset)
{
#if defined(__NPU_DEVICE__)
    asc_init();
    auto* ctx = reinterpret_cast<__gm__ Mc2Aclnn::Mc2MoeContext*>(raw);
    const uint32_t rank = asc_load_dev(&ctx->epRankId);
    const uint32_t world = asc_load_dev(&ctx->rankSizePerServer);
    if (world < 2 || world > kMaxRanks || rank >= world) return;
    auto* local = reinterpret_cast<__gm__ Workspace*>(asc_load_dev(&ctx->epHcclBuffer_[rank]));
    if (reset) {
        for (uint32_t i = 0; i < world; ++i) {
            asc_store_dev(&local->box[i].ready, uint64_t{0});
            asc_store_dev(&local->box[i].request, uint64_t{0});
        }
        for (uint32_t i = 0; i < kWarmups + kSamples; ++i) {
            asc_store_dev(&local->replies[i].received, uint64_t{0});
            asc_store_dev(&local->replies[i].replied, uint64_t{0});
        }
        return;
    }
    const uint64_t start = Now();
    // Sequence numbers identify requests. Independent reply slots also handle
    // equal clock readings and stores arriving out of order.
    for (uint32_t n = 0; n < kWarmups + kSamples; ++n) {
        uint64_t t0, t1, t2, t3;
        if (rank == 0) {
            for (uint32_t p = 1; p < world; ++p) {
                auto* peer = reinterpret_cast<__gm__ Workspace*>(asc_load_dev(&ctx->epHcclBuffer_[p]));
                asc_store_dev(&peer->box[p].ready, uint64_t{n + 1});
                if (!Poll(&local->box[p].request, n, start)) return;
                const auto arrived = Now();
                asc_store_dev(&peer->replies[n].received, arrived);
                asc_store_dev(&peer->replies[n].replied, Now());
            }
            t0 = t1 = t2 = t3 = Now();
        } else {
            auto* root = reinterpret_cast<__gm__ Workspace*>(asc_load_dev(&ctx->epHcclBuffer_[0]));
            if (!Poll(&local->box[rank].ready, n, start)) return;
            t0 = Now();
            asc_store_dev(&root->box[rank].request, uint64_t{n + 1});
            t2 = Poll(&local->replies[n].replied, 0, start);
            t3 = Now();
            t1 = Poll(&local->replies[n].received, 0, start);
            if (!t1 || !t2) return;
        }
        if (n >= kWarmups) {
            auto* dst = rows + 4 * (n - kWarmups);
            asc_store_dev(dst, static_cast<int64_t>(t0));
            asc_store_dev(dst + 1, static_cast<int64_t>(t1));
            asc_store_dev(dst + 2, static_cast<int64_t>(t2));
            asc_store_dev(dst + 3, static_cast<int64_t>(t3));
        }
    }
#endif
}

__global__ __mix__(0, 1) void ep_clock_release(uint64_t deadline, __gm__ int64_t* stamps)
{
#if defined(__NPU_DEVICE__)
    asc_init();
    const auto entered = Now();
    auto now = entered;
    if (deadline > entered && deadline - entered <= kTimeout) {
        while (now < deadline) now = Now();
    }
    asc_store_dev(stamps, static_cast<int64_t>(entered));
    asc_store_dev(stamps + 1, static_cast<int64_t>(now));
#endif
}
}  // namespace deepep::megamoe::clock

extern "C" __attribute__((visibility("default"))) void ep_clock_sample(void* stream, uint8_t* context,
                                                                     int64_t* rows, bool reset)
{
    deepep::megamoe::clock::ep_clock_exchange<<<1, nullptr, stream>>>(context, rows, reset);
}

extern "C" __attribute__((visibility("default"))) void ep_clock_wait(void* stream, uint64_t deadline, int64_t* stamps)
{
    deepep::megamoe::clock::ep_clock_release<<<1, nullptr, stream>>>(deadline, stamps);
}
