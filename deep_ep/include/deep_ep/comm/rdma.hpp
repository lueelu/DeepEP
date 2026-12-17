// Copyright (c) 2026, Lu Lu
// Borrow pinned SHMEM queue/MR metadata; publish and retire WRs through DeepEP's own state machine.
#pragma once

#include <deep_ep/comm/rdma_wire.hpp>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>
#include <kernel_operator.h>
#include <device/gm2gm/engine/shmemi_device_rdma.h>
#include <device/shmemi_device_common.h>

#if !defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
#error "DeepEP device RDMA requires the pinned HNS-1825 SDK"
#endif

namespace deep_ep {
namespace rdma {

constexpr uint32_t kScratchBytes = 512U;
constexpr uint64_t kStateTag = 0x44455052444d4131ULL;

namespace detail {

__aicore__ inline void flush(uint64_t address, uint32_t bytes)
{
    const uint64_t first = address & ~uint64_t(63U);
    const uint32_t lines = uint32_t(((address & 63U) + bytes + 63U) / 64U);
    for (uint32_t i = 0U; i < lines; ++i) {
        __asc_aicore::asc_dcci_single(reinterpret_cast<__gm__ uint32_t*>(first + uint64_t(i) * 64U));
    }
}

__aicore__ inline uint32_t read_u32(uint64_t address)
{
    flush(address, 4U);
    return *reinterpret_cast<__gm__ uint32_t*>(address);
}

__aicore__ inline void write_u32(uint64_t address, uint32_t value)
{
    *reinterpret_cast<__gm__ uint32_t*>(address) = value;
    flush(address, 4U);
}

// Raw-UB device IO: separates the multi-WQE staging buffer (`wqe_ub_`) from
// the 128B control/CQE scratch (`ctrl_ub_`: [0..64) CQE, [64..128) DB word),
// using pure c_api MTE/sync intrinsics so it coexists cleanly with dispatch_ep16
// without TPipe allocations.
class RawUbIo {
public:
    __aicore__ inline RawUbIo(__ubuf__ uint8_t* wqe_ub, __ubuf__ uint8_t* ctrl_ub)
        : wqe_ub_(wqe_ub), ctrl_ub_(ctrl_ub) {}

    __aicore__ inline void write_word(uint32_t offset, uint32_t value)
    {
        reinterpret_cast<__ubuf__ uint32_t*>(wqe_ub_)[offset / 4U] = value;
    }

    __aicore__ inline void invalidate_next(uint64_t address, uint8_t owner)
    {
        *reinterpret_cast<__gm__ uint8_t*>(address) = owner;
        flush(address, 1U);
    }

    __aicore__ inline void copy_sq(uint64_t address, uint32_t offset, uint32_t bytes)
    {
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID4);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID4);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(address), wqe_ub_ + offset, 1U, bytes,
                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, bytes, bytes);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID4);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID4);
        flush(address, bytes);
    }

    __aicore__ inline void store_pending(uint64_t address, Pending pending)
    {
        *reinterpret_cast<__gm__ uint64_t*>(address) =
            uint64_t(pending.sq_end) | (uint64_t(pending.wr_end) << 32U);
        flush(address, sizeof(Pending));
    }

    __aicore__ inline Pending load_pending(uint64_t address)
    {
        flush(address, sizeof(Pending));
        const uint64_t value = *reinterpret_cast<__gm__ uint64_t*>(address);
        return Pending{uint32_t(value), uint32_t(value >> 32U)};
    }

    __aicore__ inline void publish_sq(const Queue& queue, uint32_t head)
    {
        if (!queue.pi_on_chip) {
            reinterpret_cast<__ubuf__ uint32_t*>(ctrl_ub_ + 64U)[0] = be32(head);
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID4);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID4);
            asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(queue.sq_doorbell_record), ctrl_ub_ + 64U, 1U, 4U,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, 4U, 32U);
            asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID4);
            asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID4);
            flush(queue.sq_doorbell_record, 4U);
        }
        write_u32(queue.sq_head_address, head);
        const uint64_t doorbell = uint64_t(queue.qpn) | (1ULL << 20U) | (uint64_t(queue.cos) << 24U) | (21ULL << 27U) |
                                  (uint64_t((head >> 8U) & 255U) << 32U) | (uint64_t(queue.mtu_shift) << 50U) |
                                  (uint64_t(queue.gid_index) << 53U);
        const uint64_t address = queue.sq_doorbell + (queue.pi_on_chip ? uint64_t(head & 255U) * 8U : 0U);
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
        st_dev(doorbell, reinterpret_cast<__gm__ uint64_t*>(address), 0);
    }

    __aicore__ inline void read_cqe(uint64_t address)
    {
        flush(address, 64U);
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID4);
        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID4);
        asc_copy_gm2ub_align(ctrl_ub_, reinterpret_cast<__gm__ uint8_t*>(address), 1U, 64U, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 64U, 64U);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID4);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID4);
    }

    __aicore__ inline uint32_t cqe_word(uint32_t index) const
    {
        return reinterpret_cast<__ubuf__ uint32_t*>(ctrl_ub_)[index];
    }

    __aicore__ inline void publish_completion(const Queue& queue, uint32_t sq_tail, uint32_t cq_tail)
    {
        write_u32(queue.cq_tail_address, cq_tail);
        reinterpret_cast<__ubuf__ uint32_t*>(ctrl_ub_ + 64U)[0] = be32(cq_tail & 0xffffffU);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID4);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID4);
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(queue.cq_doorbell_record), ctrl_ub_ + 64U, 1U, 4U,
                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, 4U, 32U);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID4);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID4);
        flush(queue.cq_doorbell_record, 4U);
        write_u32(queue.sq_tail_address, sq_tail);
    }

private:
    __ubuf__ uint8_t* wqe_ub_;
    __ubuf__ uint8_t* ctrl_ub_;
};

__aicore__ inline QueueState load_state(uint64_t address)
{
    flush(address, sizeof(QueueState));
    const auto* source = reinterpret_cast<const __gm__ QueueState*>(address);
    QueueState state;
    state.sq_head = source->sq_head;
    state.sq_completed = source->sq_completed;
    state.wr_head = source->wr_head;
    state.wr_completed = source->wr_completed;
    state.cq_head = source->cq_head;
    state.cq_completed = source->cq_completed;
    state.error = source->error;
    state.syndrome = source->syndrome;
    for (uint32_t i = 0U; i < 4U; ++i) state.reserved[i] = source->reserved[i];
    return state;
}

__aicore__ inline void save_state(uint64_t address, const QueueState& state)
{
    auto* target = reinterpret_cast<__gm__ QueueState*>(address);
    target->sq_head = state.sq_head;
    target->sq_completed = state.sq_completed;
    target->wr_head = state.wr_head;
    target->wr_completed = state.wr_completed;
    target->cq_head = state.cq_head;
    target->cq_completed = state.cq_completed;
    target->error = state.error;
    target->syndrome = state.syndrome;
    for (uint32_t i = 0U; i < 4U; ++i) target->reserved[i] = state.reserved[i];
    flush(address, sizeof(QueueState));
}

}  // namespace detail

struct QueueContext {
    Queue queue{};
    QueueState state{};
    uint64_t state_address = 0U;
    bool bound = false;
};

// QP0 is reserved for SHMEM's control traffic. Application queues (qp_idx >= 1)
// are exclusively owned by one AIV core. region/remote_region are local symmetric
// pointers to the corresponding regions inside SHMEM's heap.
__aicore__ inline Status bind_queue(QueueContext& context, uint32_t peer, uint32_t qp_idx, __gm__ uint8_t* region,
                                    uint64_t region_bytes, __gm__ uint8_t* remote_region, uint64_t remote_bytes,
                                    uint64_t state_address, uint64_t pending_address, uint32_t gid_index,
                                    uint32_t pending_capacity = 64U, uint32_t max_sges = 4U)
{
    context.bound = false;
    const auto* info = reinterpret_cast<const __gm__ aclshmemi_rdma_info*>(aclshmemi_get_qp_info_address(0));
    const auto* shmem = aclshmemi_get_state();
    if (!info || !shmem || peer >= uint32_t(shmem->npes) || peer == uint32_t(shmem->mype) || !qp_idx ||
        qp_idx >= info->qp_num || !state_address || (state_address & 63U) || (pending_address & 7U))
        return Status::invalid;
    const uint64_t index = uint64_t(peer) * info->qp_num + qp_idx;
    const auto* sq = reinterpret_cast<const __gm__ aclshmemi_rdma_sq_ctx*>(info->sq_ptr) + index;
    const auto* cq = reinterpret_cast<const __gm__ aclshmemi_rdma_cq_ctx*>(info->scq_ptr) + index;
    const auto* regions = reinterpret_cast<const __gm__ aclshmemi_rdma_mem_info*>(info->mem_ptr);
    const uint64_t heap = reinterpret_cast<uint64_t>(shmem->heap_base);
    const uint64_t local = reinterpret_cast<uint64_t>(region);
    const uint64_t remote = reinterpret_cast<uint64_t>(remote_region);
    if (local < heap || remote < heap || !contains(shmem->heap_size, local - heap, region_bytes) ||
        !contains(regions[peer].size, remote - heap, remote_bytes))
        return Status::invalid;
    context.queue = Queue{sq->buf_addr,
                          cq->buf_addr,
                          sq->head_addr,
                          sq->tail_addr,
                          cq->tail_addr,
                          sq->db_addr,
                          sq->db_sw_addr,
                          cq->db_sw_addr,
                          pending_address,
                          local,
                          region_bytes,
                          regions[peer].addr + remote - heap,
                          remote_bytes,
                          sq->depth,
                          cq->depth,
                          cq->cqe_size ? cq->cqe_size : 64U,
                          pending_capacity,
                          sq->wqn,
                          regions[shmem->mype].lkey,
                          regions[peer].rkey,
                          max_sges,
                          sq->mtu_shift,
                          sq->db_cos,
                          ACLSHMEMI_HNS_1825_PI_ON_CHIP,
                          gid_index};
    const Status valid = validate_queue(context.queue);
    if (valid != Status::success) return valid;
    context.state_address = state_address;
    context.state = detail::load_state(state_address);
    auto& state = context.state;
    const uint32_t head = detail::read_u32(sq->head_addr);
    const uint32_t tail = detail::read_u32(sq->tail_addr);
    const uint32_t cq_tail = detail::read_u32(cq->tail_addr);
    if (!state.reserved[0]) {
        if (head != tail) return Status::protocol_error;
        state.sq_head = state.sq_completed = head;
        state.wr_head = state.wr_completed = head;
        state.cq_head = state.cq_completed = cq_tail;
        state.reserved[0] = kStateTag;
        state.reserved[1] = sq->wqn;
    } else if (state.reserved[0] != kStateTag || state.reserved[1] != sq->wqn || state.sq_head != head ||
               state.sq_completed != tail || state.cq_completed != cq_tail) {
        return Status::protocol_error;
    }
    detail::save_state(state_address, state);
    context.bound = (state.error == Status::success);
    return state.error;
}

__aicore__ inline Status post_batch_2sge(QueueContext& context, const __ubuf__ uint32_t* tokens, uint32_t count,
                                         uint64_t remote_base, uint64_t remote_stride, uint64_t sge0_base,
                                         uint64_t sge0_stride, uint32_t sge0_bytes, uint64_t sge1_base,
                                         uint64_t sge1_stride, uint32_t sge1_bytes, __ubuf__ uint8_t* wqe_ub,
                                         __ubuf__ uint8_t* ctrl_ub, uint32_t max_batch_wrs)
{
    if (!context.bound || !count) return Status::success;
    detail::RawUbIo io(wqe_ub, ctrl_ub);
    constexpr uint32_t kBlocksPerWr = 2U;  // 48B header + 2 * 16B SGE = 80B -> 2 BBs (128B)
    const uint32_t total_bytes = sge0_bytes + sge1_bytes;
    uint32_t sent = 0U;
    while (sent < count) {
        const uint32_t chunk = (count - sent) < max_batch_wrs ? (count - sent) : max_batch_wrs;
        const uint32_t blocks = chunk * kBlocksPerWr;
        // Reclaim space if the SQ or pending ring is full before posting.
        while (context.state.sq_head - context.state.sq_completed >= context.queue.sq_depth - blocks ||
               context.state.cq_head - context.state.cq_completed >= context.queue.pending_capacity) {
            const Status poll = poll_completion(context.queue, context.state, io);
            if (poll != Status::success && poll != Status::pending) {
                detail::save_state(context.state_address, context.state);
                return poll;
            }
        }
        uint32_t sq = context.state.sq_head;
        uint32_t wr = context.state.wr_head;
        for (uint32_t i = 0U; i < chunk; ++i) {
            const uint32_t tok = tokens[sent + i];
            const Sge sges[2] = {
                Sge{sge0_base + uint64_t(tok) * sge0_stride, sge0_bytes, 0U},
                Sge{sge1_base + uint64_t(tok) * sge1_stride, sge1_bytes, 0U},
            };
            encode_write(context.queue, io, i * kBlocksPerWr * kBlockBytes, sq, wr,
                         remote_base + uint64_t(tok) * remote_stride, sges, 2U, total_bytes, (i + 1U) == chunk);
            sq += kBlocksPerWr;
            ++wr;
        }
        const Status status = post_send_batch(context.queue, context.state, io, 0U, chunk, blocks);
        if (status != Status::success) {
            detail::save_state(context.state_address, context.state);
            return status;
        }
        sent += chunk;
    }
    detail::save_state(context.state_address, context.state);
    return Status::success;
}

__aicore__ inline Status quiet_raw(QueueContext& context, __ubuf__ uint8_t* wqe_ub, __ubuf__ uint8_t* ctrl_ub,
                                   uint32_t max_polls = 20000000U)
{
    if (!context.bound) return Status::success;
    detail::RawUbIo io(wqe_ub, ctrl_ub);
    const Status status = quiet(context.queue, context.state, io, max_polls);
    detail::save_state(context.state_address, context.state);
    return status;
}

}  // namespace rdma
}  // namespace deep_ep
