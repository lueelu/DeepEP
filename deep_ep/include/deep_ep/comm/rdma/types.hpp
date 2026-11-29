// Copyright (c) 2026, DeepEP contributors
#pragma once
#include <deep_ep/common/compiled.hpp>

#ifndef DEEPEP_RDMA_MAX_SGE
#define DEEPEP_RDMA_MAX_SGE 16
#endif

namespace deep_ep::rdma {
static_assert(DEEPEP_RDMA_MAX_SGE >= 1 && DEEPEP_RDMA_MAX_SGE <= 127,
              "HNS BDSL must fit the 8-bit field (two units per SGE)");
constexpr uint32_t kMaxSge = DEEPEP_RDMA_MAX_SGE;
constexpr uint32_t kPendingCapacity = 128U;
constexpr uint32_t kWqebbBytes = 64U;
constexpr uint32_t kMaxWqeBytes = ((48U + 16U * kMaxSge + 63U) / 64U) * 64U;
constexpr uint32_t kScratchBytes = kMaxWqeBytes + 64U;
constexpr uint64_t kQueueMagic = 0x4450455052444d31ULL;

enum class Status : uint32_t {
    Success = 0, Pending, InvalidArgument, Unsupported, Busy, Timeout,
    CompletionError, SequenceError, OwnershipError, Poisoned
};

// All offsets are relative to the registered regions in QueueView. No tensor
// layout, padding, staging, or receiver publication policy belongs in this API.
struct Sge { uint64_t offset; uint32_t bytes; };
struct Region { uint64_t address, bytes; uint32_t key; };
struct QueueView {
    uint64_t sq, cq, sqHead, sqTail, cqTail, sqDoorbell, sqRecord, cqRecord;
    uint32_t sqDepth, cqDepth, cqeBytes, qpn, maxSendWr, maxSendSge;
    uint8_t mtuShift, cos, sgidIndex;
    bool piOnChip;
    Region local, remote;
};
struct Ticket {
    uint64_t queue, wrEnd, sqEnd;
};
struct PendingWrite { uint64_t wrEnd, sqEnd; };

// Caller owns one zero-initialized persistent GM Storage per (peer, QP), for
// the lifetime of that QP. Never place it on the transient UB/kernel stack.
struct State {
    uint64_t magic, queue, cq;
    uint64_t sqProducer, sqCompleted, wrProducer, wrCompleted, cqConsumer;
    uint32_t error, syndrome;
};
struct alignas(64) Storage {
    State state;
    PendingWrite pending[kPendingCapacity];
};
struct Completion {
    bool ready;
    uint32_t opcode, syndrome, qpn;
    uint16_t sequence;
};
__aicore__ inline constexpr uint32_t WqeBlocks(uint32_t count) {
    return (48U + count * 16U + 63U) / 64U;
}
__aicore__ inline constexpr bool PowerOfTwo(uint32_t n) {
    return n && !(n & (n - 1U));
}
__aicore__ inline constexpr uint32_t BigEndian(uint32_t n) {
    return ((n & 255U) << 24U) | ((n & 0xff00U) << 8U) |
           ((n >> 8U) & 0xff00U) | (n >> 24U);
}
} // namespace deep_ep::rdma
