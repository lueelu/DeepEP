// Copyright (c) 2026, Lu Lu
#pragma once

#include <ubx/kernels/combine_pair8.h>
#ifdef DEEPEP_PAIR8_WAVE_MAILBOX
#include <ubx/kernels/combine_pair8_urma.h>
#endif

namespace UbxCombine::Pair8 {
// If the caller kept a padded output shape, the prefix through the global
// maximum has ordinary plans (including zero masks). No plan exists beyond it.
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
    // One replay-local snapshot per AIV. Fetch only four words, even when
    // the tensor is a view ending at the end of an allocation.
    GlobalTensor<uint32_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(lengths));
    LocalTensor<uint32_t> params(TPosition::VECCALC, 0U, 8U);
    DataCopyPad(params, src, {1U, 16U, 0U, 0U, 0U}, {false, 0U, 0U, 0});
    UbxTransport::Sync<HardEvent::MTE2_S>(7);
    const uint32_t peer = params.GetValue(0), stride = params.GetValue(1);
    const uint32_t low = params.GetValue(2), high = params.GetValue(3);
    if (stride != pitch || high > pitch || low > peer || peer > high || bs < low) {
        Trap();
        return;
    }
    // Both kernels reuse the snapshot's UB space, starting with an MTE2 read.
    UbxTransport::Sync<HardEvent::S_MTE2>(7);
    const uint32_t own = bs < high ? bs : high;
#ifdef DEEPEP_PAIR8_URMA_STRIPE
    constexpr bool fullArena = true;
#else
    constexpr bool fullArena = false;
#endif
    const auto schedule = Pair8Layout::MakeSchedule(own, peer, low, high, fullArena);
#ifdef DEEPEP_PAIR8_WAVE_MAILBOX
    if (schedule.waveMailbox) {
        Pair8Urma::Kernel wave;
        wave.Run(comm, expert, destinations, counts, plan, output, experts, high, rowLimit, pitch);
    } else
#endif
    {
        Kernel compact(schedule);
        compact.Run(comm, expert, destinations, counts, plan, output, experts, own, rowLimit, peer, pitch);
    }
    if (bs > high) ZeroTail(output, high, bs);
}
}  // namespace UbxCombine::Pair8
