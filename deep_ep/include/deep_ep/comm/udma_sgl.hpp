// Copyright (c) 2026, Lu Lu
// SHMEM UDMA 2-SGE WRITE + 1-SGE control WRITE batching over pinned SHMEM queue state.
// Reuses SHMEM's shared aclshmemi_udma_queue_state_t so serialized Dispatch and Combine
// invocations maintain coherent SQ/CQ cursors on the same Jetty bank.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UDMA_INLINE __aicore__ inline
#include <c_api/sync/sync.h>
#include <device/gm2gm/engine/shmem_device_udma.h>
#else
#define DEEPEP_UDMA_INLINE inline
#endif

namespace deep_ep {
namespace udma_sgl {

constexpr uint32_t kBbBytes = 64U;
constexpr uint32_t kSqeBytes = 48U;
constexpr uint32_t kSgeBytes = 16U;
constexpr uint32_t kWqe2SgeBytes = 128U;  // 48B SQE + 2*16B SGE = 80B -> 2 BBs
constexpr uint32_t kWqe1SgeBytes = 64U;   // 48B SQE + 1*16B SGE = 64B -> 1 BB
constexpr uint32_t kRemoteJettyType = 1U;
constexpr uint32_t kOpcodeWrite = 3U;  // aclshmemi_udma_opcode_t::UDMA_OP_WRITE

// Matches SHMEM aclshmemi_udma_build_flag: odr | (fence<<3) | (se<<4) | (cqe<<5).
constexpr uint32_t kOdrNo = 0U;  // ACLSHMEMX_UDMA_ODR_NO (0b000)
constexpr uint32_t kOdrRo = 5U;  // ACLSHMEMX_UDMA_ODR_RO (0b101)
constexpr uint32_t kOdrSo = 6U;  // ACLSHMEMX_UDMA_ODR_SO (0b110)
constexpr uint32_t kFlagCqeBit = 1U << 5U;

struct MemView {
    uint32_t token_value_valid;
    uint32_t target_hint;
    uint32_t tpn;
    uint32_t tid;
    uint32_t rmt_token_value;
    uint64_t rmt_eid_l;
    uint64_t rmt_eid_h;
    uint64_t remote_mr_base;
    uint64_t local_heap_base;
};

// Host-testable 2-SGE UDMA WRITE WQE encoder (writes 128B = 2 BBs to `dst64`).
template <typename QwordPtr>
DEEPEP_UDMA_INLINE void encode_write_2sge(QwordPtr dst64, const MemView& mem, uint64_t remote_offset,
                                          uint64_t sge0_offset, uint32_t sge0_bytes,
                                          uint64_t sge1_offset, uint32_t sge1_bytes,
                                          uint32_t odr, bool request_cqe)
{
    const uint32_t flag = (odr & 0x7U) | (request_cqe ? kFlagCqeBit : 0U);
    const uint32_t dw0 = (flag << 16U) | ((mem.token_value_valid & 1U) << 28U) | (kRemoteJettyType << 29U);
    const uint32_t dw1 = (mem.target_hint & 0xFFU) | (kOpcodeWrite << 8U);
    const uint32_t dw2 = (mem.tpn & 0xFFFFFFU) | (2U << 24U);
    const uint32_t dw3 = mem.tid & 0xFFFFFU;
    const uint32_t dw4 = mem.rmt_token_value;
    const uint32_t dw5 = 0U;
    dst64[0] = uint64_t(dw0) | (uint64_t(dw1) << 32U);
    dst64[1] = uint64_t(dw2) | (uint64_t(dw3) << 32U);
    dst64[2] = mem.rmt_eid_l;
    dst64[3] = mem.rmt_eid_h;
    dst64[4] = uint64_t(dw4) | (uint64_t(dw5) << 32U);
    dst64[5] = mem.remote_mr_base + remote_offset;
    // SGE 0 (offset 48..64)
    dst64[6] = uint64_t(sge0_bytes);
    dst64[7] = mem.local_heap_base + sge0_offset;
    // SGE 1 (offset 64..80)
    dst64[8] = uint64_t(sge1_bytes);
    dst64[9] = mem.local_heap_base + sge1_offset;
    // Zero-pad remainder of BB 1 (offset 80..128)
    for (uint32_t i = 10U; i < 16U; ++i) dst64[i] = 0ULL;
}

// Host-testable 1-SGE UDMA WRITE WQE encoder (writes 64B = 1 BB to `dst64`).
template <typename QwordPtr>
DEEPEP_UDMA_INLINE void encode_write_1sge(QwordPtr dst64, const MemView& mem, uint64_t remote_offset,
                                          uint64_t sge0_offset, uint32_t sge0_bytes,
                                          uint32_t odr, bool request_cqe)
{
    const uint32_t flag = (odr & 0x7U) | (request_cqe ? kFlagCqeBit : 0U);
    const uint32_t dw0 = (flag << 16U) | ((mem.token_value_valid & 1U) << 28U) | (kRemoteJettyType << 29U);
    const uint32_t dw1 = (mem.target_hint & 0xFFU) | (kOpcodeWrite << 8U);
    const uint32_t dw2 = (mem.tpn & 0xFFFFFFU) | (1U << 24U);
    const uint32_t dw3 = mem.tid & 0xFFFFFU;
    const uint32_t dw4 = mem.rmt_token_value;
    const uint32_t dw5 = 0U;
    dst64[0] = uint64_t(dw0) | (uint64_t(dw1) << 32U);
    dst64[1] = uint64_t(dw2) | (uint64_t(dw3) << 32U);
    dst64[2] = mem.rmt_eid_l;
    dst64[3] = mem.rmt_eid_h;
    dst64[4] = uint64_t(dw4) | (uint64_t(dw5) << 32U);
    dst64[5] = mem.remote_mr_base + remote_offset;
    dst64[6] = uint64_t(sge0_bytes);
    dst64[7] = mem.local_heap_base + sge0_offset;
}

#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)

static_assert(kOpcodeWrite == static_cast<uint32_t>(aclshmemi_udma_opcode_t::UDMA_OP_WRITE),
              "UDMA write opcode must match SHMEM enum");
static_assert(kOdrNo == ACLSHMEMX_UDMA_ODR_NO && kOdrRo == ACLSHMEMX_UDMA_ODR_RO && kOdrSo == ACLSHMEMX_UDMA_ODR_SO,
              "UDMA ODR encodings must match SHMEM constants");

struct QueueHandle {
    uint32_t slot = 0U;
    uint32_t qp_idx = 0U;
    uint32_t expected_cqe = 0U;
    bool submitted = false;
    MemView mem{};
    __gm__ aclshmemi_udma_wq_ctx_t* wq_ctx = nullptr;
};

__aicore__ inline QueueHandle bind_queue(uint32_t peer, uint32_t qp_idx)
{
    QueueHandle handle{};
    handle.slot = aclshmemi_udma_compute_slot(peer, static_cast<uint32_t>(-1));
    handle.qp_idx = qp_idx;
    auto* info = aclshmemi_udma_qp_info_fetch();
    auto* device_state = aclshmemi_get_state();
    handle.wq_ctx = aclshmemi_udma_get_qp_ctx(info, handle.slot, qp_idx);
    auto* rmt = aclshmemi_udma_get_mem_info(info, handle.slot, qp_idx);
    auto* eid = reinterpret_cast<__gm__ uint64_t*>(rmt->eid_addr);
    handle.mem = MemView{
        uint32_t(rmt->token_value_valid),
        uint32_t(rmt->target_hint),
        uint32_t(rmt->tpn),
        uint32_t(rmt->tid),
        uint32_t(rmt->rmt_token_value),
        eid[0],
        eid[1],
        rmt->addr,
        reinterpret_cast<uint64_t>(device_state->heap_base),
    };
    return handle;
}

// Submit `count` 2-SGE data writes indexed by `tokens[0..count-1]` (in UB, zero stack arrays)
// plus an optional trailing 1-SGE control write (e.g., group bitmap on slot 7). Flushes in chunks
// fitting `ub_capacity_bbs` BBs, requesting one CQE at the tail of each flushed chunk to match
// SHMEM's `aclshmemi_udma_flush_aggregate_wqes` cqe_cnt accounting (+1 per flush).
__aicore__ inline void submit_2sge_batch(QueueHandle& q, const __ubuf__ uint32_t* tokens, uint32_t count,
                                         uint64_t remote_base, uint64_t remote_stride, uint64_t sge0_base,
                                         uint64_t sge0_stride, uint32_t sge0_bytes, uint64_t sge1_base,
                                         uint64_t sge1_stride, uint32_t sge1_bytes, bool append_ctrl,
                                         uint64_t ctrl_remote_offset, uint64_t ctrl_local_offset, uint32_t ctrl_bytes,
                                         __ubuf__ uint8_t* ub_wqe_buf, uint32_t ub_capacity_bbs, uint32_t sync_id = 3U)
{
    if (!count && !append_ctrl) return;
    // Leave room for trailing 1-BB control write inside the final chunk.
    const uint32_t max_wrs_per_chunk = (ub_capacity_bbs >= 3U) ? ((ub_capacity_bbs - 1U) / 2U) : 1U;
    uint32_t sent = 0U;
    while (sent < count) {
        const uint32_t remaining = count - sent;
        const uint32_t chunk = remaining < max_wrs_per_chunk ? remaining : max_wrs_per_chunk;
        const bool is_final_chunk = (sent + chunk) == count;
        const bool attach_ctrl_here = is_final_chunk && append_ctrl;
        uint32_t bb = 0U;
        for (uint32_t i = 0U; i < chunk; ++i) {
            const uint32_t tok = tokens[sent + i];
            const bool last_wqe = ((i + 1U) == chunk) && !attach_ctrl_here;
            auto* dst = reinterpret_cast<__ubuf__ uint64_t*>(ub_wqe_buf + uint64_t(bb) * kBbBytes);
            encode_write_2sge(dst, q.mem, remote_base + uint64_t(tok) * remote_stride,
                              sge0_base + uint64_t(tok) * sge0_stride, sge0_bytes,
                              sge1_base + uint64_t(tok) * sge1_stride, sge1_bytes, kOdrRo, last_wqe);
            bb += 2U;
        }
        if (attach_ctrl_here) {
            auto* dst = reinterpret_cast<__ubuf__ uint64_t*>(ub_wqe_buf + uint64_t(bb) * kBbBytes);
            encode_write_1sge(dst, q.mem, ctrl_remote_offset, ctrl_local_offset, ctrl_bytes, kOdrRo, true);
            bb += 1U;
            append_ctrl = false;
        }
        asc_sync_notify(PIPE_S, PIPE_MTE3, static_cast<event_t>(sync_id));
        asc_sync_wait(PIPE_S, PIPE_MTE3, static_cast<event_t>(sync_id));
        aclshmemi_udma_flush_aggregate_wqes(ub_wqe_buf, q.wq_ctx, q.slot, q.qp_idx, sync_id, bb, kBbBytes);
        sent += chunk;
    }
    if (append_ctrl) {
        auto* dst = reinterpret_cast<__ubuf__ uint64_t*>(ub_wqe_buf);
        encode_write_1sge(dst, q.mem, ctrl_remote_offset, ctrl_local_offset, ctrl_bytes, kOdrRo, true);
        asc_sync_notify(PIPE_S, PIPE_MTE3, static_cast<event_t>(sync_id));
        asc_sync_wait(PIPE_S, PIPE_MTE3, static_cast<event_t>(sync_id));
        aclshmemi_udma_flush_aggregate_wqes(ub_wqe_buf, q.wq_ctx, q.slot, q.qp_idx, sync_id, 1U, kBbBytes);
    }
    auto* state = reinterpret_cast<__gm__ aclshmemi_udma_queue_state_t*>(q.wq_ctx->state_addr);
    q.expected_cqe = state->cqe_cnt;
    q.submitted = true;
}

__aicore__ inline void quiet(QueueHandle& q)
{
    if (!q.submitted) return;
    (void)aclshmemi_udma_poll_cq(q.slot, q.qp_idx, q.expected_cqe);
    q.submitted = false;
}

#endif  // __CCE_AICORE__

}  // namespace udma_sgl
}  // namespace deep_ep
#undef DEEPEP_UDMA_INLINE
