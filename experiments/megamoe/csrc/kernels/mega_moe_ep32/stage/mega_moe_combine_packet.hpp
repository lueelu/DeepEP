// Copyright (c) 2026, Lu Lu
#ifndef MEGA_MOE_COMBINE_PACKET_H
#define MEGA_MOE_COMBINE_PACKET_H

#include "kernels/mega_moe_common/common/mega_moe_peermem.hpp"

namespace MegaMoeImpl {
using namespace AscendC;

// Treat BF16 pairs as raw uint32 words; no numerical conversion. Full packets
// acquire their marker through MTE2 padding. Only the short final packet needs
// a local scalar stamp, after MTE2 has finished touching its final 32B block.
// The caller owns a drained row slot and retires MTE3 before reusing that slot.
__aicore__ inline void PackGatewayCombineRow(LocalTensor<uint32_t> packed, GlobalTensor<uint32_t> source,
                                             uint32_t rowBytes, uint32_t sequence, TEventID event)
{
#ifdef DEEPEP_EP32_NATIVE
    constexpr uint32_t full = 2U * NATIVE_H / DISPATCH_PACKET_DATA;
    constexpr uint32_t tail = 2U * NATIVE_H % DISPATCH_PACKET_DATA;
    DataCopy(packed, source, DataCopyParams{full, 15U, 0U, 1U});
    if constexpr (tail) DataCopy(packed[full * RAIL_PACKET_WORDS], source[full * 120U], tail / 4U);
    // Fill all trailer sectors from in-row bytes plus one epoch word, including the short tail.
    DataCopyPad(packed[120U], source, DataCopyExtParams{full + (tail != 0U), 28U, 0U, 15U, 0U},
                DataCopyPadExtParams<uint32_t>{true, 0U, 1U, sequence});
    SetFlag<HardEvent::MTE2_MTE3>(event);
    WaitFlag<HardEvent::MTE2_MTE3>(event);
#else
    constexpr uint32_t dataBytes = RAIL_PACKET_DATA_WORDS * sizeof(uint32_t);
    const uint32_t full = rowBytes / dataBytes;
    const uint32_t tail = rowBytes % dataBytes;
    if (full != 0U) {
        DataCopyPad<uint32_t, PaddingMode::Normal>(packed, source, {static_cast<uint16_t>(full), dataBytes, 0U, 0U, 0U},
                                                   {true, 0U, 1U, sequence});
    }
    if (tail != 0U) {
        DataCopyPad(packed[full * RAIL_PACKET_WORDS], source[full * RAIL_PACKET_DATA_WORDS], {1U, tail, 0U, 0U, 0U},
                    {false, 0U, 0U, 0U});
        SetFlag<HardEvent::MTE2_S>(event);
        WaitFlag<HardEvent::MTE2_S>(event);
        // Unused tail payload is ignored by the consumer, including any dummy
        // padding. Never read past the producer's actual BF16 source row.
        packed.SetValue(full * RAIL_PACKET_WORDS + RAIL_PACKET_DATA_WORDS, sequence);
        SetFlag<HardEvent::S_MTE3>(event);
        WaitFlag<HardEvent::S_MTE3>(event);
        // MTE2 -> S -> MTE3 already orders the full row and the final stamp.
        return;
    }
    SetFlag<HardEvent::MTE2_MTE3>(event);
    WaitFlag<HardEvent::MTE2_MTE3>(event);
#endif
}

// Compact MTE2 skips each marker, producing consecutive BF16 values. Its final
// block also copies unused tail bytes; the input slot reserves a full packet-row
// stride, while Cast/reduction consume exactly hidden elements.
__aicore__ inline void LoadGatewayCombineRow(LocalTensor<bfloat16_t> input, GlobalTensor<bfloat16_t> rows, uint64_t row,
                                             uint32_t hidden, uint32_t count = 1U)
{
    const uint32_t rowBytes = CalcGatewayCombinePacketRowBytes(hidden);
    GlobalTensor<uint32_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(rows.GetPhyAddr(0U)) +
                           row * (rowBytes / sizeof(uint32_t)));
#ifdef DEEPEP_EP32_NATIVE
    // Packet and UB slots are 32-byte aligned. Skip each tail, including the last.
    static_assert(RAIL_PACKET_BYTES == 512U && GATEWAY_DATA_BYTES == 480U);
    DataCopy(input.template ReinterpretCast<uint32_t>(), source,
             DataCopyParams{static_cast<uint16_t>(count * (rowBytes / RAIL_PACKET_BYTES)), 15U, 1U, 0U});
#else
    DataCopyPad<uint32_t, PaddingMode::Compact>(input.template ReinterpretCast<uint32_t>(), source,
                                                {static_cast<uint16_t>(count * rowBytes / RAIL_PACKET_BYTES),
                                                 GATEWAY_DATA_BYTES, RAIL_PACKET_BYTES - GATEWAY_DATA_BYTES, 0U, 0U},
                                                {false, 0U, 0U, 0U});
#endif
}
}  // namespace MegaMoeImpl
#endif
