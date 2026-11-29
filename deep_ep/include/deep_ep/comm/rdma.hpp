// Copyright (c) 2026, Lu Lu
// Borrow pinned SHMEM queue/MR metadata; publish and retire WRs through DeepEP's own state machine.
#pragma once

#include <deep_ep/comm/rdma_wire.hpp>
#include <kernel_operator.h>
#include <device/gm2gm/engine/shmemi_device_rdma.h>
#include <device/shmemi_device_common.h>

#if !defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
#error "DeepEP device RDMA requires the pinned HNS-1825 SDK"
#endif

namespace deep_ep {
namespace rdma {

constexpr uint32_t kScratchBytes = 512;
constexpr uint64_t kStateTag = 0x44455052444d4131ULL;

namespace detail {
template <AscendC::HardEvent Event>
__aicore__ inline void sync()
{
    const auto id = GetTPipePtr()->FetchEventID(Event);
    AscendC::SetFlag<Event>(id);
    AscendC::WaitFlag<Event>(id);
}

__aicore__ inline void flush(uint64_t address, uint32_t bytes)
{
    const uint64_t first = address & ~uint64_t(63);
    const uint32_t lines = uint32_t(((address & 63U) + bytes + 63U) / 64U);
    for (uint32_t i = 0; i < lines; ++i) {
        AscendC::GlobalTensor<uint32_t> memory;
        memory.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(first + uint64_t(i) * 64), 16);
        AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(memory);
    }
}

__aicore__ inline uint32_t read_u32(uint64_t address)
{
    flush(address, 4);
    return *reinterpret_cast<__gm__ uint32_t*>(address);
}

__aicore__ inline void write_u32(uint64_t address, uint32_t value)
{
    *reinterpret_cast<__gm__ uint32_t*>(address) = value;
    flush(address, 4);
}

class DeviceIo {
public:
    __aicore__ explicit DeviceIo(const AscendC::LocalTensor<uint8_t>& scratch) : scratch_(scratch) {}

    __aicore__ inline void write_word(uint32_t offset, uint32_t value)
    {
        scratch_.ReinterpretCast<uint32_t>().SetValue(offset / 4, value);
    }
    __aicore__ inline void invalidate_next(uint64_t address, uint8_t owner)
    {
        *reinterpret_cast<__gm__ uint8_t*>(address) = owner;
        flush(address, 1);
    }
    __aicore__ inline void copy_sq(uint64_t address, uint32_t offset, uint32_t bytes)
    {
        AscendC::GlobalTensor<uint8_t> target;
        target.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), bytes);
        sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(target, scratch_[offset], AscendC::DataCopyExtParams{1, bytes, 0, 0, 0});
        sync<AscendC::HardEvent::MTE3_S>();
        flush(address, bytes);
    }
    __aicore__ inline void store_pending(uint64_t address, Pending pending)
    {
        *reinterpret_cast<__gm__ uint64_t*>(address) = uint64_t(pending.sq_end) | (uint64_t(pending.wr_end) << 32);
        flush(address, sizeof(Pending));
    }
    __aicore__ inline Pending load_pending(uint64_t address)
    {
        flush(address, sizeof(Pending));
        const uint64_t value = *reinterpret_cast<__gm__ uint64_t*>(address);
        return Pending{uint32_t(value), uint32_t(value >> 32)};
    }
    __aicore__ inline void publish_sq(const Queue& queue, uint32_t head)
    {
        if (!queue.pi_on_chip) {
            write_word(384, be32(head));
            copy_sq(queue.sq_doorbell_record, 384, 4);
        }
        write_u32(queue.sq_head_address, head);
        const uint64_t doorbell = uint64_t(queue.qpn) | (1ULL << 20) | (uint64_t(queue.cos) << 24) | (21ULL << 27) |
                                  (uint64_t((head >> 8) & 255U) << 32) | (uint64_t(queue.mtu_shift) << 50) |
                                  (uint64_t(queue.gid_index) << 53);
        const uint64_t address = queue.sq_doorbell + (queue.pi_on_chip ? uint64_t(head & 255U) * 8 : 0);
        sync<AscendC::HardEvent::MTE3_S>();
        st_dev(doorbell, reinterpret_cast<__gm__ uint64_t*>(address), 0);
    }
    __aicore__ inline void read_cqe(uint64_t address)
    {
        flush(address, 64);
        AscendC::GlobalTensor<uint8_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(address), 64);
        AscendC::DataCopyPad(scratch_[320], source, AscendC::DataCopyExtParams{1, 64, 0, 0, 0},
                             AscendC::DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        sync<AscendC::HardEvent::MTE2_S>();
    }
    __aicore__ inline uint32_t cqe_word(uint32_t index)
    {
        return scratch_[320].ReinterpretCast<uint32_t>().GetValue(index);
    }
    __aicore__ inline void publish_completion(const Queue& queue, uint32_t sq_tail, uint32_t cq_tail)
    {
        write_u32(queue.cq_tail_address, cq_tail);
        write_word(384, be32(cq_tail & 0xffffffU));
        copy_sq(queue.cq_doorbell_record, 384, 4);
        write_u32(queue.sq_tail_address, sq_tail);
    }

private:
    AscendC::LocalTensor<uint8_t> scratch_;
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
    for (uint32_t i = 0; i < 4; ++i) state.reserved[i] = source->reserved[i];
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
    for (uint32_t i = 0; i < 4; ++i) target->reserved[i] = state.reserved[i];
    flush(address, sizeof(QueueState));
}
}  // namespace detail

struct QueueContext {
    Queue queue;
    QueueState state;
    uint64_t state_address;
};

// Bind a normalized Host-owned queue/MR view. The caller exclusively owns the
// queue and initializes its persistent state to zero before its first use.
__aicore__ inline Status bind_queue(QueueContext& context, const Queue& queue, uint64_t state_address)
{
    const Status valid = validate_queue(queue);
    if (valid != Status::success || !state_address || (state_address & 63U)) return Status::invalid;
    context.queue = queue;
    context.state_address = state_address;
    context.state = detail::load_state(state_address);
    auto& state = context.state;
    if (!state.reserved[0]) {
        state.reserved[0] = kStateTag;
        state.reserved[1] = queue.qpn;
    } else if (state.reserved[0] != kStateTag || state.reserved[1] != queue.qpn) {
        return Status::protocol_error;
    }
    return state.error;
}

// QP0 is reserved for SHMEM's control traffic. Application queues are exclusively
// owned by this layer even after quiet: SDK writes use a single-WQEBB WR counter.
// region/remote_region are local symmetric pointers to the corresponding regions.
// gid_index must match the local GID selected for the QP's RoCE address family.
// The pinned SHMEM SQ context does not carry this doorbell field.
__aicore__ inline Status bind_queue(QueueContext& context, uint32_t peer, uint32_t qp_idx, __gm__ uint8_t* region,
                                    uint64_t region_bytes, __gm__ uint8_t* remote_region, uint64_t remote_bytes,
                                    uint64_t state_address, uint64_t pending_address, uint32_t gid_index,
                                    uint32_t pending_capacity = 64, uint32_t max_sges = 4)
{
    // Same metadata lookup as SHMEM's aclshmemi_qp_info_fetch, without importing
    // its public send/quiet implementation and unrelated backend definitions.
    const auto* info = reinterpret_cast<const __gm__ aclshmemi_rdma_info*>(aclshmemi_get_qp_info_address(0));
    const auto* shmem = aclshmemi_get_state();
    if (peer >= uint32_t(shmem->npes) || peer == uint32_t(shmem->mype) || !qp_idx || qp_idx >= info->qp_num ||
        !state_address || (state_address & 63U) || (pending_address & 7U))
        return Status::invalid;
    const uint64_t index = uint64_t(peer) * info->qp_num + qp_idx;
    const auto* sq = reinterpret_cast<const __gm__ aclshmemi_rdma_sq_ctx*>(info->sq_ptr) + index;
    const auto* cq = reinterpret_cast<const __gm__ aclshmemi_rdma_cq_ctx*>(info->scq_ptr) + index;
    const auto* regions = reinterpret_cast<const __gm__ aclshmemi_rdma_mem_info*>(info->mem_ptr);
    const uint64_t heap = reinterpret_cast<uint64_t>(shmem->heap_base);
    const uint64_t local = reinterpret_cast<uint64_t>(region), remote = reinterpret_cast<uint64_t>(remote_region);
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
                          cq->cqe_size ? cq->cqe_size : 64,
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
    const uint32_t head = detail::read_u32(sq->head_addr), tail = detail::read_u32(sq->tail_addr);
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
    return state.error;
}

__aicore__ inline Status post_send(QueueContext& context, uint64_t remote_offset, uint64_t local_offset, uint32_t bytes,
                                   const AscendC::LocalTensor<uint8_t>& scratch)
{
    detail::DeviceIo io(scratch);
    const Status result = post_send(context.queue, context.state, io, remote_offset, local_offset, bytes);
    detail::save_state(context.state_address, context.state);
    return result;
}

__aicore__ inline Status post_send_sgl(QueueContext& context, uint64_t remote_offset, const Sge* sges,
                                       uint32_t num_sges, const AscendC::LocalTensor<uint8_t>& scratch)
{
    detail::DeviceIo io(scratch);
    const Status result = post_send_sgl(context.queue, context.state, io, remote_offset, sges, num_sges);
    detail::save_state(context.state_address, context.state);
    return result;
}

__aicore__ inline Status poll_completion(QueueContext& context, const AscendC::LocalTensor<uint8_t>& scratch)
{
    detail::DeviceIo io(scratch);
    const Status result = poll_completion(context.queue, context.state, io);
    detail::save_state(context.state_address, context.state);
    return result;
}

__aicore__ inline Status quiet(QueueContext& context, const AscendC::LocalTensor<uint8_t>& scratch,
                               uint32_t max_polls = 10000000)
{
    detail::DeviceIo io(scratch);
    const Status result = quiet(context.queue, context.state, io, max_polls);
    detail::save_state(context.state_address, context.state);
    return result;
}

}  // namespace rdma
}  // namespace deep_ep
