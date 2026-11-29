// Copyright (c) 2026, DeepEP contributors
#pragma once
#include <deep_ep/comm/rdma/types.hpp>

namespace deep_ep::rdma::probe {
constexpr uint64_t kDestination = 16384U;
constexpr uint32_t kMaxMessageBytes = kMaxSge * 17U + kMaxSge * (kMaxSge - 1U) / 2U;
constexpr uint32_t kSlotBytes = ((kMaxMessageBytes + 32U + 511U) / 512U) * 512U;
constexpr uint64_t kTimeoutCycles = 30ULL * 1000U * 1000U * 1000U;
struct ProbeResult {
    uint32_t status, stage, request, syndrome, sqDepth, cqDepth;
    uint64_t sqProducer, sqCompleted, wrProducer, wrCompleted;
    uint64_t diagnostic[16];
    uint32_t firstWqe[16];
};
__aicore__ inline uint32_t SgeCount(uint32_t request) {
    return request % 3U == 0U ? 1U : (request % 3U == 1U ? (kMaxSge > 1U ? 2U : 1U) : kMaxSge);
}
__aicore__ inline uint64_t SourceOffset(uint32_t segment) {
    return uint64_t(kMaxSge - 1U - segment) * 64U + 1U + segment % 3U;
}
__aicore__ inline uint32_t SegmentBytes(uint32_t segment) { return 17U + segment; }
__aicore__ inline uint8_t Pattern(uint32_t rank, uint64_t offset) {
    return uint8_t(rank * 71U + offset * 17U + offset / 64U);
}
} // namespace deep_ep::rdma::probe

extern "C" void deepep_rdma_sgl_probe_launch(void* stream, void* buffer, void* storage,
    void* result, uint32_t peer, uint32_t first, uint32_t count, uint32_t sgidIndex, uint32_t piOnChip);
