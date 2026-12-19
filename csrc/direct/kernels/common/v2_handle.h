#pragma once

#include "common/types.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_sync_functions.h"

namespace ascend_deepep {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
// U[s,d] is the number of distinct tokens sent from s to d. For the
// return d -> s both endpoints use B[s,d] = sum(U[s,j], j < d).
// RP is inclusive down the source dimension. Its adjacent rows recover U.
// Eight peers per owner keep different AIVs on separate 32-byte lines.
__simt_callee__ inline void BuildCombinePlan(
    const __gm__ int32_t* rp, const __gm__ int32_t* local_counts, const __gm__ int32_t* send_ends,
    __gm__ int32_t* plan, uint32_t rank, uint32_t world, uint32_t rank_stride, uint32_t channels,
    uint32_t core, uint32_t cores)
{
    const uint32_t lane = threadIdx.x % 32U, warp = threadIdx.x / 32U;
    for (uint32_t first = core * 8U; first < world; first += cores * 8U) {
        for (uint32_t peer = first + warp; peer < world && peer < first + 8U; peer += 4U) {
            // Both sums are bounded by the host-checked P * token_capacity.
            uint32_t tx = 0, rx = 0;
            for (uint32_t j = lane; j < rank; j += 32U) {
                const uint32_t index = peer * world + j;
                tx += rp[index] - (peer ? rp[index - world] : 0);
            }
            for (uint32_t j = lane; j < peer; j += 32U) rx += local_counts[j];
            for (uint32_t delta = 1; delta < 32U; delta *= 2U) {
                const uint32_t left_tx = asc_shfl_up(tx, delta, 32);
                const uint32_t left_rx = asc_shfl_up(rx, delta, 32);
                if (lane >= delta) {
                    tx += left_tx;
                    rx += left_rx;
                }
            }
            if (lane == 31U) plan[peer] = static_cast<int32_t>(tx);
            const uint32_t start = asc_shfl(rx, 31, 32);
            // Fold the receiver base into each original Dispatch channel start.
            // This table replaces the existing prefix copy in Reduce's UB.
            for (uint32_t ch = lane; ch < channels; ch += 32U) {
                const uint32_t i = peer * channels + ch;
                plan[rank_stride + i] = static_cast<int32_t>(start + (ch ? send_ends[i - 1U] : 0));
            }
        }
    }
}

// Notify's local join publishes all inputs. V1 peer dispatch needs only
// the return plan. V2 also publishes the public rank and expert prefixes.
__simt_vf__ __launch_bounds__(128) inline void DispatchHandleCountsVf(
    const __gm__ int32_t* ranks, const __gm__ int32_t* counts, __gm__ int32_t* rank_prefix,
    __gm__ int32_t* expert_prefix, uint32_t rank, uint32_t world, uint32_t experts, uint32_t alignment,
    const __gm__ int32_t* local_counts, const __gm__ int32_t* send_ends, __gm__ int32_t* plan,
    uint32_t plan_peers, uint32_t rank_stride, uint32_t channels, uint32_t core, uint32_t workers)
{
    const uint32_t tid = core * 128U + threadIdx.x;
    if (rank_prefix != nullptr) {
        for (uint32_t p = tid; p < world; p += workers * 128U)
            rank_prefix[p] = ranks[uint64_t(p) * world + rank];
    }
    if (expert_prefix != nullptr && tid == 0) {
        int32_t total = 0;
        for (uint32_t e = 0; e < experts; ++e) {
            total += (counts[e] + alignment - 1) / alignment * alignment;
            expert_prefix[e] = total;
        }
    }
    BuildCombinePlan(ranks, local_counts, send_ends, plan, rank, plan_peers, rank_stride, channels, core, workers);
    asc_threadfence();
}

__simt_vf__ __launch_bounds__(128) inline void V2HandleExpandedCountsVf(
    const __ubuf__ int32_t* offsets, const __ubuf__ int32_t* counts,
    __gm__ int32_t* prefix, uint32_t experts)
{
    for (uint32_t e = threadIdx.x; e < experts; e += 128)
        prefix[e] = offsets[e] + counts[e];
    asc_threadfence();
}
#endif
} // namespace ascend_deepep
