// Copyright (c) 2026, Lu Lu
#pragma once

#include <ubx/kernels/combine_pair8.h>
#ifdef DEEPEP_PAIR8_WAVE_MAILBOX
#include <ubx/kernels/combine_pair8_urma.h>
#endif

namespace UbxCombine::Pair8 {
// One 64-byte Dispatch vector per rank. Only the first 16 lanes are
// initialized. Keep the VF load and both reduction outputs in separate lines.
__simd_vf__ inline void LengthBounds(__ubuf__ uint32_t* table, __ubuf__ uint32_t* out)
{
    uint32_t n = 16U, one = 1U;
    const auto active = asc_update_mask_b32(n);
    const auto first = asc_update_mask_b32(one);
    vector_uint32_t values, low, high;
    asc_loadalign(values, table);
    asc_reduce_min(low, values, active);
    asc_reduce_max(high, values, active);
    asc_storealign(out, low, first);
    asc_storealign(out + 8U, high, first);
}

// Dispatch initializes only valid records. A fixed-size replay must clear
// the local suffix without probing uninitialized records on either plane.
__aicore__ inline void ZeroTail(GM_ADDR output, uint32_t first, uint32_t end)
{
    const uint32_t start = first + GetBlockIdx();
    if (start >= end) return;
    LocalTensor<uint16_t> zerosUb(TPosition::VECCALC, 0U, rowHidden);
    GlobalTensor<uint16_t> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
    Duplicate(zerosUb.ReinterpretCast<float>(), 0.0f, rowHidden / 2U);
    UbxTransport::Sync<HardEvent::V_MTE3>(7);
    for (uint32_t t = start; t < end; t += GetBlockNum())
        DataCopy(out[t * rowHidden], zerosUb, rowHidden);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void RunDevice(GM_ADDR comm, GM_ADDR expert, GM_ADDR destinations, GM_ADDR counts,
                                 GM_ADDR plan, GM_ADDR output, uint32_t experts, uint32_t bs,
                                 uint32_t rowLimit, uint32_t pitch, GM_ADDR lengths)
{
    GlobalTensor<uint32_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(lengths));
    LocalTensor<uint32_t> params(TPosition::VECCALC, 0U, 64U);
    LocalTensor<uint32_t> bounds(TPosition::VECCALC, 256U, 16U);
    DataCopy(params, src, 16U);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID7);

    // Stage the independent entry reads in disjoint UB lines before waiting.
    // Local counters have independent lifetimes. Only the selected one is written.
    const auto* args = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
    const uint32_t rank = args->rank, core = GetBlockIdx();
    const auto local = args->peerMems[rank];
    Kernel::PrefetchBank(local, core);
    bool needsRows = core < senders;
#ifdef DEEPEP_PAIR8_WAVE_MAILBOX
    LocalTensor<uint64_t> epoch(TPosition::VECCALC, 352U, 4U);
    // Every rank running the wave protocol has own >= low > compactTokenLimit / 2
    // and bs >= own. A small physical output can still receive rows from a long peer.
    if (bs > Pair8Layout::compactTokenLimit / 2U) {
        Pair8Urma::Kernel::PrefetchEpoch(epoch, local, rank, core);
        needsRows = needsRows || (core >= 10U && core < 42U);
    }
#endif
    LocalTensor<int32_t> last(TPosition::VECCALC, 320U, 8U);
    if (needsRows) {
        GlobalTensor<int32_t> prefix;
        prefix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts));
        DataCopyPad(last, prefix[experts - 1U], {1U, 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
    }
    // The vector pipe depends only on the first copy. The other reads
    // can still be in flight while it reduces all 16 source lengths.
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
    LengthBounds(reinterpret_cast<__ubuf__ uint32_t*>(params.GetPhyAddr()),
                 reinterpret_cast<__ubuf__ uint32_t*>(bounds.GetPhyAddr()));
    UbxTransport::Sync<HardEvent::MTE2_S>(7);
    const uint32_t own = params.GetValue(rank), peer = params.GetValue(rank ^ 8U);
    const uint32_t rows = needsRows ? uint32_t(last.GetValue(0U)) : 0U;
    UbxTransport::Sync<HardEvent::V_S>(7);
    const uint32_t low = bounds.GetValue(0U), high = bounds.GetValue(8U);
    if (high > pitch || own > bs) {
        Trap();
        return;
    }
#ifdef DEEPEP_PAIR8_URMA_STRIPE
    constexpr bool fullArena = true;
#else
    constexpr bool fullArena = false;
#endif
    const auto schedule = Pair8Layout::MakeSchedule(own, peer, low, high, fullArena);
#ifdef DEEPEP_PAIR8_WAVE_MAILBOX
    if (schedule.waveMailbox) {
        const uint64_t previousEpoch = epoch.GetValue(0U);
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        Pair8Urma::Kernel wave(previousEpoch, rows);
        wave.Run(comm, expert, destinations, plan, output, own, peer, high, rowLimit, pitch);
    } else
#endif
    {
        UbxTransport::Sync<HardEvent::S_MTE2>(7);
        Kernel compact(schedule, rows);
        compact.Run(comm, expert, destinations, plan, output, own, rowLimit, peer, pitch);
    }
    if (bs > own) ZeroTail(output, own, bs);
}
}  // namespace UbxCombine::Pair8
