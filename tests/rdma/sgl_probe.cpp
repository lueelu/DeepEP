// Copyright (c) 2026, DeepEP contributors
#include "kernel_operator.h"
#include "shmem.h"
#include <deep_ep/comm/rdma/shmem.hpp>
#include "sgl_probe.hpp"

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void deepep_rdma_sgl_probe(
    uint64_t ffts, uint64_t buffer, uint64_t storage, uint64_t result,
    uint32_t peer, uint32_t first, uint32_t count, uint32_t sgidIndex, uint32_t piOnChip) {
    using namespace deep_ep::rdma;
    using namespace deep_ep::rdma::probe;
    AscendC::SetSyncBaseAddr(ffts);
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECOUT> scratchBuffer;
    pipe.InitBuffer(scratchBuffer, kScratchBytes);
    auto scratch = scratchBuffer.Get<uint8_t>();
    auto* out = reinterpret_cast<__gm__ ProbeResult*>(result);
    out->stage = 1U;
    QueueView view{};
    auto status = ShmemQueueView(peer, 0U, kMaxSge, kPendingCapacity, sgidIndex,
        piOnChip != 0U, view);
    out->status = uint32_t(status);
    if (status != Status::Success) return;
    out->sqDepth = view.sqDepth;
    out->cqDepth = view.cqDepth;
    out->diagnostic[0] = view.qpn;
    out->diagnostic[1] = view.cqeBytes;
    out->diagnostic[2] = view.local.address;
    out->diagnostic[3] = view.local.bytes;
    out->diagnostic[4] = view.remote.address;
    out->diagnostic[5] = view.remote.bytes;
    out->diagnostic[6] = buffer;
    out->diagnostic[7] = view.sqDoorbell;
    out->diagnostic[8] = view.sqRecord;
    out->diagnostic[9] = view.cqRecord;
    out->diagnostic[10] = view.local.key;
    out->diagnostic[11] = view.remote.key;
    Hns1825IO io(reinterpret_cast<__gm__ Storage*>(storage), scratch);
    Queue<Hns1825IO> queue(view, io);
    out->stage = 2U;
    status = queue.Open();
    const uint64_t address = buffer;
    if (address < view.local.address || address - view.local.address >= view.local.bytes) {
        status = Status::InvalidArgument;
    }
    const uint64_t base = address - view.local.address;
    for (uint32_t request = first; status == Status::Success && request < first + count; ++request) {
        out->stage = 3U;
        out->request = request;
        Sge segments[kMaxSge];
        const uint32_t n = SgeCount(request);
        for (uint32_t i = 0; i < n; ++i)
            segments[i] = {base + SourceOffset(i), SegmentBytes(i)};
        const uint64_t remote = base + kDestination + uint64_t(request) * kSlotBytes;
        Ticket ticket{};
        status = n == 1U ? queue.RdmaWrite(remote, segments[0].offset, segments[0].bytes, ticket) :
            queue.RdmaWriteWithMultiSge(remote, segments, n, ticket);
        if (status == Status::Busy) {
            status = queue.Quiet(kTimeoutCycles);
            if (status == Status::Success)
                status = queue.RdmaWriteWithMultiSge(remote, segments, n, ticket);
        }
        if (status == Status::Success && request % 7U == 0U) {
            out->stage = 4U;
            const uint64_t begin = io.Cycles();
            do {
                status = queue.PollCompletion(ticket);
                if (status != Status::Pending) break;
            } while (io.Cycles() - begin < kTimeoutCycles);
            if (status == Status::Pending) status = Status::Timeout;
        }
    }
    if (status == Status::Success) {
        out->stage = 5U;
        status = queue.Quiet(kTimeoutCycles);
    }
    const auto& state = queue.GetState();
    out->status = uint32_t(status);
    out->syndrome = state.syndrome;
    out->sqProducer = state.sqProducer;
    out->sqCompleted = state.sqCompleted;
    out->wrProducer = state.wrProducer;
    out->wrCompleted = state.wrCompleted;
    if (status != Status::Success && state.wrProducer != state.wrCompleted) {
        const auto cqe = io.ReadCompletion(view, state.cqConsumer);
        out->diagnostic[12] = cqe.opcode;
        out->diagnostic[13] = cqe.sequence;
        out->diagnostic[14] = cqe.qpn;
        out->diagnostic[15] = cqe.ready;
        for (uint32_t i = 0; i < 16U; ++i)
            out->firstWqe[i] = io.Read32(view.sq + i * 4U);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" void deepep_rdma_sgl_probe_launch(void* stream, void* buffer, void* storage,
        void* result, uint32_t peer, uint32_t first, uint32_t count, uint32_t sgidIndex, uint32_t piOnChip) {
    deepep_rdma_sgl_probe<<<1, nullptr, stream>>>(util_get_ffts_config(),
        reinterpret_cast<uint64_t>(buffer), reinterpret_cast<uint64_t>(storage),
        reinterpret_cast<uint64_t>(result), peer, first, count, sgidIndex, piOnChip);
}
