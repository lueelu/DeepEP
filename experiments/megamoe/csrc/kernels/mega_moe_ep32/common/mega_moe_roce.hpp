// Copyright (c) 2026, Lu Lu

#ifndef MEGA_MOE_ROCE_H
#define MEGA_MOE_ROCE_H

#include <cstdint>
#include "kernel_operator.h"
#include "shmem.h"
#include "mega_moe_roce_progress.hpp"

namespace MegaMoeImpl {

// QP0 belongs to SHMEM. For the paired peer, native AIV1 owns QP(group+1) across both phases:
// groups 0..15 send input and groups 0..27 return partials. Ordinary EP32
// retains its own dispatch and combine assignment.
// Non-paired HNS notices use the same index on distinct peers, owned by AIV0.
// Explicit qpIndex arguments refer to the caller's exclusive owner in this phase.
constexpr uint32_t MEGAMOE_ROCE_QP_INDEX = 1U;
constexpr uint32_t MEGAMOE_ROCE_EVENT_ID = 7U;
constexpr uint32_t MEGAMOE_ROCE_SCRATCH_BYTES = 256U;

// Match the pinned HNS backend's hardware clock conversion, including its host
// compilation pass. The supported Ascend950 path uses 1000 cycles/us.
#if defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
constexpr uint64_t MEGAMOE_ROCE_CYCLES_PER_US = 50U;
#else
constexpr uint64_t MEGAMOE_ROCE_CYCLES_PER_US = 1000U;
#endif
constexpr uint64_t MEGAMOE_ROCE_PROGRESS_INTERVAL_CYCLES = 1000U * MEGAMOE_ROCE_CYCLES_PER_US;
#ifdef DEEPEP_EP32_NATIVE
constexpr uint64_t MEGAMOE_ROCE_WAIT_SECONDS = 300;
#else
constexpr uint64_t MEGAMOE_ROCE_WAIT_SECONDS = 60;
#endif
constexpr uint64_t MEGAMOE_ROCE_WAIT_TIMEOUT_CYCLES =
    MEGAMOE_ROCE_WAIT_SECONDS * 1000000U * MEGAMOE_ROCE_CYCLES_PER_US;

__aicore__ inline uint32_t RoceTryProgress(uint32_t peer, __ubuf__ uint8_t* scratch,
                                           uint32_t qpIndex = MEGAMOE_ROCE_QP_INDEX)
{
    return RoceProgressReady(peer, qpIndex, scratch, MEGAMOE_ROCE_EVENT_ID);
}

struct RoceWaitState {
    uint64_t startCycle = 0U;
    uint64_t progressCycle = 0U;
    uint32_t checks = 0U;
    bool started = false;
};

// Numeric diagnostics avoid passing device string pointers through printf.
enum class RoceWaitKind : uint32_t {
    Commit = 0U,
    LocalReadiness = 1U,
    HostProducerBarrier = 2U,
    CombineRows = 3U,
    LocalReaders = 4U,
};

// Only failed waits call this helper. Sample the clock once per 64 attempts and
// poll ready CQEs at most once per millisecond; a successful receive adds no CQ
// DMA. A null scratch identifies a nonowner, which must never consume the CQ.
// Callers may reset the state after useful producer progress to bound inactivity.
__aicore__ inline void RoceCheckWait(RoceWaitState& state, uint32_t peer, __ubuf__ uint8_t* scratch, RoceWaitKind kind,
                                     uint32_t expected, uint32_t observed, __gm__ int32_t* flag = nullptr,
                                     uint32_t qpIndex = MEGAMOE_ROCE_QP_INDEX, uint32_t token = ~0U)
{
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825) && (defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__))
    if (!state.started) {
        state.startCycle = state.progressCycle = static_cast<uint64_t>(AscendC::GetSystemCycle());
        state.started = true;
        return;
    }
    if ((++state.checks & 63U) != 0U) {
        return;
    }
    const uint64_t now = static_cast<uint64_t>(AscendC::GetSystemCycle());
    if (scratch != nullptr && now - state.progressCycle >= MEGAMOE_ROCE_PROGRESS_INTERVAL_CYCLES) {
        RoceTryProgress(peer, scratch, qpIndex);
        state.progressCycle = now;
    }
    if (now - state.startCycle >= MEGAMOE_ROCE_WAIT_TIMEOUT_CYCLES) {
        if (flag != nullptr) {
            // The failed public SHMEM test above invalidated this flag's cache
            // line. Read its value only for diagnosis, not on the polling path.
            AscendC::GlobalTensor<int32_t> value;
            value.SetGlobalBuffer(flag);
            observed = static_cast<uint32_t>(value.GetValue(0));
        }
        if (kind == RoceWaitKind::LocalReaders)
            AscendC::printf("MegaMoE reader timeout: rank=%u epoch=%u expected=%u observed=%u\n",
                            peer, token, expected, observed);
        else if (token != ~0U)
            AscendC::printf("MegaMoE partial timeout: kind=%u peer=%u qp=unknown token=%u epoch=%u observed=%u\n",
                            static_cast<uint32_t>(kind), peer, token, expected, observed);
        else AscendC::printf("MegaMoE RoCE wait timeout: kind=%u peer=%u qp=%u expected=%u observed=%u\n",
                        static_cast<uint32_t>(kind), peer, qpIndex, expected, observed);
        trap();
    }
#else
    (void)state;
    (void)peer;
    (void)scratch;
    (void)kind;
    (void)expected;
    (void)observed;
    (void)flag;
    (void)qpIndex;
#endif
}

#ifdef DEEPEP_EP32_DIRECT96
// Stable until this invocation closes. Each DMA gathers one 32-byte sector per writer.
template <uint32_t Writers, uint16_t Stride, uint32_t Word>
__aicore__ inline void WaitDirectRecords(AscendC::LocalTensor<int32_t> snapshot,
                                         AscendC::GlobalTensor<int32_t> src, uint32_t seq)
{
    using namespace AscendC;
    RoceWaitState wait;
    for (;;) {
        DataCopy(snapshot, src, DataCopyParams{Writers, 1U, Stride - 1U, 0U});
        SetFlag<HardEvent::MTE2_S>(MEGAMOE_ROCE_EVENT_ID);
        WaitFlag<HardEvent::MTE2_S>(MEGAMOE_ROCE_EVENT_ID);
        uint32_t i = 0, observed = 0;
        for (; i < Writers; ++i) {
            observed = snapshot.GetValue(i * 8U + Word);
            if (observed != seq) break;
        }
        SetFlag<HardEvent::S_MTE2>(MEGAMOE_ROCE_EVENT_ID);
        WaitFlag<HardEvent::S_MTE2>(MEGAMOE_ROCE_EVENT_ID);
        if (i == Writers) return;
        RoceCheckWait(wait, i, nullptr, RoceWaitKind::LocalReadiness, seq, observed);
    }
}
#endif

__aicore__ inline void RoceWaitFlagEquals(__gm__ int32_t* flag, uint32_t sequence, uint32_t peer = 0U,
                                          __ubuf__ uint8_t* scratch = nullptr, RoceWaitKind kind = RoceWaitKind::Commit,
                                          uint32_t qpIndex = MEGAMOE_ROCE_QP_INDEX, uint32_t token = ~0U)
{
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825) && (defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__))
    RoceWaitState state;
    while (aclshmem_int32_test(flag, ACLSHMEM_CMP_EQ, static_cast<int32_t>(sequence)) == 0) {
        RoceCheckWait(state, peer, scratch, kind, sequence, 0U, flag, qpIndex, token);
    }
#else
    (void)peer;
    (void)scratch;
    (void)kind;
    (void)qpIndex;
    // The SDK host pass exposes a different four-argument test API. Keep its
    // compatible wait declaration here; only the device pass executes above.
    aclshmem_signal_wait_until(flag, ACLSHMEM_CMP_EQ, static_cast<int32_t>(sequence));
#endif
}

// Match the SDK device/host signal API split used by RoceWaitFlagEquals.
__aicore__ inline bool RoceTestFlagEquals(__gm__ int32_t* flag, uint32_t sequence)
{
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
    return aclshmem_int32_test(flag, ACLSHMEM_CMP_EQ, static_cast<int32_t>(sequence)) != 0;
#else
    aclshmem_signal_wait_until(flag, ACLSHMEM_CMP_EQ, static_cast<int32_t>(sequence));
    return true;
#endif
}

// Both operands are LOCAL symmetric-heap addresses, including the destination.
// SHMEM applies the destination PE translation. A mapped peer GM address is invalid here.
// Producers must drain their MTE3 writes before publishing readiness to this owner;
// scalar producers must write through to GM. The source stays immutable until Quiet.
// Scratch is private to this AIV, 32B-aligned, and at least 256B; no default SDK UB is used.
__aicore__ inline void RocePutBytes(GM_ADDR dstLocalSym, GM_ADDR srcLocalSym, uint32_t bytes, uint32_t peer,
                                    __ubuf__ uint8_t* scratch, uint32_t qpIndex = MEGAMOE_ROCE_QP_INDEX)
{
    if (bytes == 0U) {
        return;
    }
#if defined(ACLSHMEMI_RDMA_K_BACKEND_XSCALE) || defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    aclshmemx_roce_qp_put_nbi<uint8_t>(dstLocalSym, srcLocalSym, scratch, bytes, static_cast<int>(peer), qpIndex,
                                       MEGAMOE_ROCE_EVENT_ID);
#else
    // Host rejects this topology without a matching SDK; fail closed if that guard regresses.
    (void)dstLocalSym;
    (void)srcLocalSym;
    (void)peer;
    (void)scratch;
    (void)qpIndex;
    trap();
#endif
}

__aicore__ inline void RoceQuiet(uint32_t peer, __ubuf__ uint8_t* scratch, uint32_t qpIndex = MEGAMOE_ROCE_QP_INDEX)
{
#if defined(ACLSHMEMI_RDMA_K_BACKEND_XSCALE) || defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    aclshmemx_roce_qp_quiet<uint8_t>(peer, qpIndex, scratch, MEGAMOE_ROCE_EVENT_ID);
#else
    (void)peer;
    (void)scratch;
    (void)qpIndex;
    trap();
#endif
}

// HNS_1825 hardware puts SO on the final 2KiB fragment automatically. Its contract
// orders all preceding WQEs on this QP into remote GM before that fragment becomes
// visible; this 4B commit occupies a single fragment. No SHMEM SO bit is needed.
// Posting therefore publishes readiness without waiting for local completion.
// This hardware contract is not assumed for XSCALE, which retains both Quiets.
// HNS sources, including Sequence, stay immutable until RoceFinishOutstanding.
// Each sequence/commit owns a distinct 512B line; the receiver never clears an inbox.
__aicore__ inline void RocePublishCommit(GM_ADDR dstFlagLocalSym, GM_ADDR srcSeqLocalSym, uint32_t peer,
                                         __ubuf__ uint8_t* scratch,
                                         uint32_t qpIndex = MEGAMOE_ROCE_QP_INDEX)
{
#if !defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    RoceQuiet(peer, scratch, qpIndex);
#endif
    RocePutBytes(dstFlagLocalSym, srcSeqLocalSym, sizeof(uint32_t), peer, scratch, qpIndex);
#if !defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    RoceQuiet(peer, scratch, qpIndex);
#endif
}

// Each fixed QP owner calls this after the output-ready barrier, overlapping
// Unpermute on other AIVs, and completes it before kernel return.
// It closes the source/Sequence lifetime and retires all remaining SQ/CQ entries.
// The reciprocal receive commit does not replace this local completion boundary.
__aicore__ inline void RoceFinishOutstanding(uint32_t peer, __ubuf__ uint8_t* scratch,
                                             uint32_t qpIndex = MEGAMOE_ROCE_QP_INDEX)
{
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
    RoceQuiet(peer, scratch, qpIndex);
#else
    (void)peer;
    (void)scratch;
    (void)qpIndex;
#endif
}

#ifdef DEEPEP_EP32_NATIVE
// SQ tickets wrap modulo 2^32. A single AIV1 owns each paired QP in both phases.
__aicore__ inline uint32_t NativeSqTicket(uint32_t peer, uint32_t qp, __ubuf__ uint8_t* scratch, uint32_t slots)
{
#if defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825) && (defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__))
    auto* info = aclshmemi_qp_info_fetch();
    const uint64_t index = static_cast<uint64_t>(peer) * info->qp_num + qp;
    auto* sq = reinterpret_cast<__gm__ aclshmemi_rdma_sq_ctx*>(info->sq_ptr + index * sizeof(aclshmemi_rdma_sq_ctx));
    const uint32_t head = aclshmemi_hns_1825_read_u32_gm(sq->head_addr);
    if (head - aclshmemi_hns_1825_read_u32_gm(sq->tail_addr) >= slots) {
        RoceTryProgress(peer, scratch, qp);
        if (head - aclshmemi_hns_1825_read_u32_gm(sq->tail_addr) >= slots) RoceQuiet(peer, scratch, qp);
    }
    return head;
#else
    RoceQuiet(peer, scratch, qp);
    return 0U;
#endif
}
#endif

// Quiet alone is sender-side completion. Receivers wait for the ordered commit in
// GM through SHMEM's DCache-invalidating signal APIs, then order subsequent MTE2 loads
// after that scalar observation. Payload is only read through DMA, not scalar cache.
// This event does not flush a NIC: NIC -> GM visibility comes from the SHMEM ordered
// signal protocol. HNS metadata may use an embedded full-sequence marker in
// the last aligned 512B packet of a Write: packet visibility is indivisible and
// every packet in the final 2KiB fragment carries SO. Other backends must not
// infer completion from an ordinary MTE packet-tail flag.
__aicore__ inline void RoceWaitCommit(__gm__ int32_t* localFlag, uint32_t sequence,
                                      uint32_t peer = 0U, __ubuf__ uint8_t* scratch = nullptr,
                                      uint32_t qpIndex = MEGAMOE_ROCE_QP_INDEX, uint32_t token = ~0U)
{
    RoceWaitFlagEquals(localFlag, sequence, peer, scratch, RoceWaitKind::Commit, qpIndex, token);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(static_cast<AscendC::TEventID>(MEGAMOE_ROCE_EVENT_ID));
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(static_cast<AscendC::TEventID>(MEGAMOE_ROCE_EVENT_ID));
}

}  // namespace MegaMoeImpl

#endif  // MEGA_MOE_ROCE_H
