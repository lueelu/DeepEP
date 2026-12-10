// Copyright (c) 2026, Lu Lu
// HNS-1825 WRITE encoding and completion accounting shared by device IO and CPU NIC tests.
// Wire layout follows CANN SHMEM b41a8fa and TileXR 0797410 (integration provenance: docs/plans/native-sgl-dispatch.md).
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_RDMA_INLINE __aicore__ inline
#else
#define DEEPEP_RDMA_INLINE inline
#endif

namespace deep_ep {
namespace rdma {

enum class Status : uint32_t { success, pending, invalid, no_space, timeout, completion_error, protocol_error };
constexpr uint32_t kBlockBytes = 64;
#ifndef DEEPEP_RDMA_MAX_SGE
#define DEEPEP_RDMA_MAX_SGE 16
#endif
constexpr uint32_t kMaxSges = DEEPEP_RDMA_MAX_SGE;
static_assert(kMaxSges >= 1 && kMaxSges <= 16, "P6 encoder scratch supports up to 16 SGEs");
constexpr uint32_t kMaxWqeBytes = 320;

struct Sge {
    uint64_t local_offset;
    uint32_t bytes;
    uint32_t reserved = 0;
};

// A region view borrows SHMEM's queue/MR resources and application-owned pending storage.
// Exactly one AIV may modify a physical queue. All source ranges survive until quiet.
struct Queue {
    uint64_t sq, cq;
    uint64_t sq_head_address, sq_tail_address, cq_tail_address;
    uint64_t sq_doorbell, sq_doorbell_record, cq_doorbell_record;
    uint64_t pending_address;
    uint64_t local_address, local_bytes, remote_address, remote_bytes;
    uint32_t sq_depth, cq_depth, cqe_bytes, pending_capacity;
    uint32_t qpn, local_key, remote_key, max_sges;
    uint32_t mtu_shift, cos, pi_on_chip, gid_index;
};

// bind_queue requires a 64-byte-aligned persistent GM address. The Scalar
// snapshot uses natural alignment without aligning its entire caller frame.
struct QueueState {
    uint32_t sq_head = 0;
    uint32_t sq_completed = 0;
    uint32_t wr_head = 0;
    uint32_t wr_completed = 0;
    uint32_t cq_head = 0;
    uint32_t cq_completed = 0;
    Status error = Status::success;
    uint32_t syndrome = 0;
    uint64_t reserved[4]{};
};

// One signaled CQE retires the WR and SQ-block boundaries of its complete batch.
struct Pending {
    uint32_t sq_end;
    uint32_t wr_end;
};
static_assert(sizeof(QueueState) == 64, "Persistent RDMA state ABI");
static_assert(offsetof(QueueState, reserved) == 32, "Persistent RDMA state counters ABI");
static_assert(sizeof(Pending) == 8, "Pending completion boundary ABI");

DEEPEP_RDMA_INLINE uint32_t be32(uint32_t value)
{
    return (value >> 24) | ((value >> 8) & 0xff00U) | ((value << 8) & 0xff0000U) | (value << 24);
}

DEEPEP_RDMA_INLINE bool power_of_two(uint32_t value)
{
    return value >= 2 && !(value & (value - 1));
}

DEEPEP_RDMA_INLINE uint32_t wqe_blocks(uint32_t count)
{
    return (48U + count * 16U + 63U) / 64U;
}

DEEPEP_RDMA_INLINE Status validate_queue(const Queue& queue)
{
    if (!queue.sq || !queue.cq || !queue.sq_head_address || !queue.sq_tail_address || !queue.cq_tail_address ||
        !queue.sq_doorbell || !queue.cq_doorbell_record || !queue.pending_address || !power_of_two(queue.sq_depth) ||
        !power_of_two(queue.cq_depth) || !power_of_two(queue.pending_capacity) || queue.cqe_bytes != 64 ||
        (!queue.pi_on_chip && !queue.sq_doorbell_record) || !queue.max_sges || queue.max_sges > kMaxSges ||
        queue.qpn > 0xfffffU || queue.gid_index > 127U)
        return Status::invalid;
    return Status::success;
}

DEEPEP_RDMA_INLINE bool contains(uint64_t capacity, uint64_t offset, uint64_t bytes)
{
    return bytes && offset <= capacity && bytes <= capacity - offset;
}

template <class IO>
DEEPEP_RDMA_INLINE void encode_write(const Queue& queue, IO& io, uint32_t scratch_offset, uint32_t sq_head,
                                     uint32_t wr_head, uint64_t remote_offset, const Sge* sges, uint32_t num_sges,
                                     uint32_t bytes, bool signaled)
{
    const uint32_t size = wqe_blocks(num_sges) * kBlockBytes;
    for (uint32_t i = 0; i < size; i += 4) io.write_word(scratch_offset + i, 0);
    const uint32_t owner = 0x40U | ((sq_head & queue.sq_depth) ? 0x80U : 0U);
    const uint32_t sequence = num_sges * 2U | ((wr_head & 3U) << 12);
    io.write_word(scratch_offset,
                  owner | ((signaled ? 0xa4U : 0x24U) << 8) | ((sequence >> 8) << 16) | ((sequence & 255U) << 24));
    io.write_word(scratch_offset + 4, be32(0x10000000U));
    io.write_word(scratch_offset + 16, be32(signaled ? 0x24000000U : 0x04000000U));
    io.write_word(scratch_offset + 20, be32(bytes));
    const uint64_t remote = queue.remote_address + remote_offset;
    io.write_word(scratch_offset + 32, be32(uint32_t(remote >> 32)));
    io.write_word(scratch_offset + 36, be32(uint32_t(remote)));
    io.write_word(scratch_offset + 40, be32(queue.remote_key));
    io.write_word(scratch_offset + 44, be32(queue.local_key & 0xffffff00U));
    for (uint32_t i = 0; i < num_sges; ++i) {
        const uint32_t offset = scratch_offset + 48 + i * 16;
        const uint64_t local = queue.local_address + sges[i].local_offset;
        io.write_word(offset, be32(uint32_t(local >> 32)));
        io.write_word(offset + 4, be32(uint32_t(local)));
        io.write_word(offset + 8, be32(sges[i].bytes));
        io.write_word(offset + 12, be32((queue.local_key & 0x3fffffffU) | (i + 1 == num_sges ? 0x80000000U : 0U)));
    }
}

// Publish one prepared, contiguous batch. The last WR requests the only CQE.
// SQ blocks, WRs and CQEs have separate counters; no SHMEM put/quiet helper may
// operate on this physical queue while this layer has outstanding work.
template <class IO>
DEEPEP_RDMA_INLINE Status post_send_batch(const Queue& queue, QueueState& state, IO& io, uint32_t scratch_offset,
                                          uint32_t wr_count, uint32_t blocks)
{
    if (state.error != Status::success) return state.error;
    if (!wr_count || blocks < wr_count || uint64_t(blocks) > uint64_t(wr_count) * wqe_blocks(queue.max_sges))
        return Status::invalid;
    if (blocks >= queue.sq_depth || state.sq_head - state.sq_completed >= queue.sq_depth - blocks ||
        state.cq_head - state.cq_completed >= queue.cq_depth ||
        state.cq_head - state.cq_completed >= queue.pending_capacity)
        return Status::no_space;
    const uint32_t next_head = state.sq_head + blocks;
    const uint32_t stop_slot = next_head & (queue.sq_depth - 1U);
    io.invalidate_next(queue.sq + uint64_t(stop_slot) * kBlockBytes, (next_head & queue.sq_depth) ? 0x7fU : 0xffU);
    const uint32_t slot = state.sq_head & (queue.sq_depth - 1U);
    // A NIC watching the previous stop may resume before the next doorbell.
    // Complete the body before making its first block valid.
    if (blocks > 1) {
        const uint32_t body_slot = (slot + 1U) & (queue.sq_depth - 1U);
        const uint32_t body_blocks = blocks - 1U;
        const uint32_t first = body_blocks < queue.sq_depth - body_slot ? body_blocks : queue.sq_depth - body_slot;
        io.copy_sq(queue.sq + uint64_t(body_slot) * kBlockBytes, scratch_offset + kBlockBytes, first * kBlockBytes);
        if (first != body_blocks)
            io.copy_sq(queue.sq, scratch_offset + (first + 1U) * kBlockBytes, (body_blocks - first) * kBlockBytes);
    }
    io.copy_sq(queue.sq + uint64_t(slot) * kBlockBytes, scratch_offset, kBlockBytes);
    const Pending pending{next_head, state.wr_head + wr_count};
    io.store_pending(queue.pending_address + uint64_t(state.cq_head & (queue.pending_capacity - 1U)) * sizeof(Pending),
                     pending);
    state.sq_head = next_head;
    state.wr_head = pending.wr_end;
    ++state.cq_head;
    io.publish_sq(queue, next_head);
    return Status::success;
}

template <class IO>
DEEPEP_RDMA_INLINE Status post_send_sgl(const Queue& queue, QueueState& state, IO& io, uint64_t remote_offset,
                                        const Sge* sges, uint32_t num_sges, uint32_t scratch_offset = 0)
{
    if (!sges || !num_sges || num_sges > queue.max_sges) return Status::invalid;
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < num_sges; ++i) {
        if (sges[i].reserved || sges[i].bytes >= 0x80000000U ||
            !contains(queue.local_bytes, sges[i].local_offset, sges[i].bytes))
            return Status::invalid;
        bytes += sges[i].bytes;
    }
    if (bytes >= 0x80000000ULL || !contains(queue.remote_bytes, remote_offset, bytes)) return Status::invalid;
    encode_write(queue, io, scratch_offset, state.sq_head, state.wr_head, remote_offset, sges, num_sges,
                 uint32_t(bytes), true);
    return post_send_batch(queue, state, io, scratch_offset, 1, wqe_blocks(num_sges));
}

template <class IO>
DEEPEP_RDMA_INLINE Status post_send(const Queue& queue, QueueState& state, IO& io, uint64_t remote_offset,
                                    uint64_t local_offset, uint32_t bytes, uint32_t scratch_offset = 0)
{
    const Sge sge{local_offset, bytes, 0};
    return post_send_sgl(queue, state, io, remote_offset, &sge, 1, scratch_offset);
}

// A nonblocking poll consumes one proven completion boundary, or returns pending.
// An error poisons the queue without claiming completion for its outstanding WRs.
template <class IO>
DEEPEP_RDMA_INLINE Status poll_completion(const Queue& queue, QueueState& state, IO& io)
{
    if (state.error != Status::success) return state.error;
    if (state.cq_completed == state.cq_head) return Status::success;
    const uint32_t slot = state.cq_completed & (queue.cq_depth - 1U);
    io.read_cqe(queue.cq + uint64_t(slot) * queue.cqe_bytes);
    const uint32_t identity = io.cqe_word(0), opcode = io.cqe_word(1) >> 27;
    if (opcode == 31U || (identity >> 31) != uint32_t((state.cq_completed & queue.cq_depth) != 0))
        return Status::pending;
    const uint32_t status = io.cqe_word(7);
    // The syndrome byte is meaningful only for an error CQE. HNS and
    // SHMEM identify that layout through opcode 0x1e, not its reserved bytes.
    if (opcode == 30U) {
        state.syndrome = status & 0xffU;
        return state.error = Status::completion_error;
    }
    const Pending pending = io.load_pending(
        queue.pending_address + uint64_t(state.cq_completed & (queue.pending_capacity - 1U)) * sizeof(Pending));
    if ((identity & 0xfffffU) != queue.qpn || (status >> 16) != ((pending.wr_end - 1U) & 0xffffU))
        return state.error = Status::protocol_error;
    state.sq_completed = pending.sq_end;
    state.wr_completed = pending.wr_end;
    ++state.cq_completed;
    io.publish_completion(queue, state.sq_completed, state.cq_completed);
    return Status::success;
}

template <class IO>
DEEPEP_RDMA_INLINE Status quiet(const Queue& queue, QueueState& state, IO& io, uint32_t max_polls)
{
    if (state.error != Status::success) return state.error;
    uint32_t polls = 0;
    while (state.cq_completed != state.cq_head) {
        if (polls++ == max_polls) return state.error = Status::timeout;
        const Status status = poll_completion(queue, state, io);
        if (status != Status::success && status != Status::pending) return status;
    }
    return Status::success;
}

}  // namespace rdma
}  // namespace deep_ep
#undef DEEPEP_RDMA_INLINE
