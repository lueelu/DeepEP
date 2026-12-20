// One physical AIV1 owns peer jobIndex and peer jobIndex + 32 across all waves.
#pragma once

#include "shmem.h"
#include "../common/mega_moe_peer_policy.hpp"
#include "mega_moe_gmm2_combine.hpp"

namespace MegaMoeOptimizedImpl {

#if ACLSHMEM_UDMA_SUPPORTED
inline constexpr aclshmemx_udma_op_config_t FlashPutDeferred{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t FlashPutRO{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};

__aicore__ inline bool HasFlashPeerQueues()
{
    if (aclshmemi_get_state() == nullptr) return false;
    auto* info = aclshmemi_udma_qp_info_fetch();
    return info != nullptr && info->qp_num == 1U;
}

__aicore__ inline void PutFlashPeerRows(const Params& params, WaveCombineScratch& scratch, uint32_t peer,
                                        FlashPeerRange range)
{
    constexpr uint32_t bytes = 5120U * sizeof(bfloat16_t);
    static_assert(FLASH_PEER_BATCH * 64U <= WAVE_COMBINE_META_INFO_TOKEN_CAPACITY * META_INFO_SIZE * sizeof(int32_t));
    // The scalar route reader leaves this UB area available for sixteen descriptors.
    auto ub = reinterpret_cast<__ubuf__ uint8_t*>(scratch.metaInfoTensor.GetPhyAddr());
    aclshmemx_submit_state_t batch{};
    for (uint32_t i = 0U; i < range.count; ++i) {
        const uint32_t row = range.first + i;
        auto ptr = reinterpret_cast<__gm__ int32_t*>(params.workspaceInfo.metaInfoPtr) +
                   static_cast<uint64_t>(row) * META_INFO_SIZE;
        const uint32_t tag = static_cast<uint32_t>(ReadGmByPassDCache(ptr + RANK_ID));
        const uint64_t flat = (tag >> 31U) ? (tag & 0xffffU) :
            CombineImpl::GetCombineDstRowIndex(CombineImpl::LoadGmCombineTokenRoute(params, row), params);
        auto dst = params.peermemInfo.combineSendPtr + flat * bytes;
        auto src = params.workspaceInfo.gmm2MmadResPtr + static_cast<uint64_t>(row) * bytes;
        if (range.count < 4U) {
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_S, FlashPutRO>(dst, src, nullptr, bytes, peer, 0U, 0U);
        } else if (SubmitFlashPeerBatch(i + 1U, range.count)) {
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, FlashPutRO>(
                dst, src, ub, bytes, peer, 0U, 4U, aclshmemx_submit_t(batch));
        } else {
            aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, FlashPutDeferred>(
                dst, src, ub, bytes, peer, 0U, 4U, aclshmemx_defer_t(batch));
        }
    }
}
#endif

// Check the two actual destinations once. An unavailable peer always uses MTE,
// including its completion notification. No sender changes transport mid-launch.
__aicore__ inline uint32_t FlashPeerQueueMask(uint32_t rank, uint32_t ranksPerNode, uint32_t job)
{
    uint32_t mask = 0U;
#if ACLSHMEM_UDMA_SUPPORTED
    if (!HasFlashPeerQueues()) return mask;
    auto* info = aclshmemi_udma_qp_info_fetch();
    for (uint32_t bank = 0U; bank < 2U; ++bank) {
        const uint32_t peer = job + 32U * bank;
        if (UseLocalCombine(rank, peer, ranksPerNode) ||
            (aclshmemi_get_state()->topo_list[peer] & ACLSHMEM_TRANSPORT_UDMA) == 0U) continue;
        const uint32_t slot = aclshmemi_udma_compute_slot(peer, static_cast<uint32_t>(-1));
        if (slot == static_cast<uint32_t>(-1)) continue;
        auto* ctx = aclshmemi_udma_get_qp_ctx(info, slot, 0U);
        if (ctx != nullptr && ctx->state_addr && ctx->buf_addr && ctx->depth >= FLASH_PEER_BATCH &&
            ctx->wqe_size == 64U) mask |= 1U << bank;
    }
#endif
    return mask;
}

__aicore__ inline void WaitFlashSliceReady(__gm__ int32_t* ready, int32_t required,
                                           OptimizedAscendTimerDevice& timer)
{
    OptimizedAscendTimerWaitScope wait(timer.Enabled() ? &timer : nullptr, OptimizedAscendTimer::AIV_COMBINE_WAIT);
    WaitUntilGmFlagAtLeast(ready, required);
}

// Dispatch is contiguous by [expert][source]. Only complete BF16 rows enter
// this function. A slice can start or finish in the middle of a peer range.
__aicore__ inline uint32_t SendFlashPeerSlice(const MoeStageCommonConfig& common, const Params& params,
                                              const LocalTensor<int32_t>& prefix, uint32_t job, uint32_t queueMask,
                                              uint32_t expert, uint32_t first, uint32_t rows,
                                              const WaveCombineBufferConfig& buffers, WaveCombineScratch& scratch,
                                              uint32_t& rowSequence, OptimizedAscendTimerDevice& timer,
                                              __gm__ int32_t* deferredReady = nullptr, int32_t required = 0)
{
    uint32_t posted = 0U;
    for (uint32_t bank = 0U; bank < 2U; ++bank) {
        const uint32_t peer = job + 32U * bank;
        const uint32_t idx = expert * 64U + peer;
        const uint32_t lo = idx == 0U ? 0U : static_cast<uint32_t>(prefix.GetValue(idx - 1U));
        const uint32_t hi = static_cast<uint32_t>(prefix.GetValue(idx));
        const auto range = ClipFlashPeerRows(lo, hi, first, first + rows);
        if (range.count == 0U) continue;
        // The dispatch prefix is already resident in this owner's UB. Only
        // the first nonempty peer needs the slice's FIX publication, even
        // if it falls back to MTE. Never read an output row before that wait.
        if (deferredReady != nullptr) {
            WaitFlashSliceReady(deferredReady, required, timer);
            deferredReady = nullptr;
        }
        const bool useQueue = (queueMask & (1U << bank)) != 0U;
        OptimizedAscendTimerTileScope span(
            timer.Enabled() ? &timer : nullptr,
            useQueue ? OptimizedAscendTimer::AIV_COMBINE_ISSUE : OptimizedAscendTimer::AIV_COMBINE,
            range.first - first, static_cast<uint32_t>(-1), range.count);
#if ACLSHMEM_UDMA_SUPPORTED
        if (useQueue) {
            PutFlashPeerRows(params, scratch, peer, range);
            posted |= 1U << bank;
            continue;
        }
#endif
        CombineWaveTokenRange(common, buffers, scratch, params, params.workspaceInfo.gmm2MmadResPtr,
                              range.first, range.count, range.first, rowSequence);
    }
    return posted;
}

__aicore__ inline void QuietFlashPeerQueues(uint32_t job, uint32_t posted, OptimizedAscendTimerDevice& timer)
{
#if ACLSHMEM_UDMA_SUPPORTED
    if (posted == 0U) return;
    timer.StartSpan(OptimizedAscendTimer::AIV_COMBINE_WAIT);
    for (uint32_t bank = 0U; bank < 2U; ++bank) {
        if ((posted >> bank) & 1U) aclshmemx_udma_qp_quiet(job + 32U * bank, 0U);
    }
    timer.EndSpan(OptimizedAscendTimer::AIV_COMBINE_WAIT);
#endif
}

}  // namespace MegaMoeOptimizedImpl
