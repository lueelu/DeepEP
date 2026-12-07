// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <ubx/kernels/ll_transport.h>
#include <ubx/kernels/combine_group4_metadata.h>

namespace UbxCombine {
// Each AIV owns disjoint, 32B-aligned strips. Read only valid rows and only
// read owner weights on rows where Dispatch initialized them.
__aicore__ inline void DecodeGroup4Rows(AscendC::LocalTensor<uint32_t> ub, GM_ADDR raw, GM_ADDR snapshots,
                                       GM_ADDR scratch, uint32_t stride, uint32_t rows, uint32_t rank, uint32_t bs)
{
    using namespace AscendC;
    constexpr uint32_t tile = 32U;
    GlobalTensor<uint32_t> meta, weights, output;
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(raw));
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(snapshots));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(scratch));
    auto types = ub[tile * 8U], dest = types[tile], relay = dest[3U * tile], coeff = relay[16U * tile];
    const uint32_t cores = GetBlockNum(), core = GetBlockIdx();
    // Eight-row blocks keep even the narrow type table DMA-aligned.
    const uint32_t blocks = (rows + 7U) / 8U;
    const uint32_t first = 8U * (blocks * core / cores);
    const uint32_t bound = 8U * (blocks * (core + 1U) / cores);
    const uint32_t end = bound < rows ? bound : rows;
    for (uint32_t begin = first; begin < end; begin += tile) {
        const uint32_t n = end - begin < tile ? end - begin : tile;
        DataCopy(ub, meta[8U * begin], 8U * n);
        UbxTransport::Sync<HardEvent::MTE2_S>(7U);
        for (uint32_t i = 0U; i < n; ++i) {
            const uint32_t word = ub.GetValue(8U * i + 5U);
            const auto row = Group4Row(rank, bs, ub.GetValue(8U * i), ub.GetValue(8U * i + 1U),
                                       ub.GetValue(8U * i + 2U), word);
            if (!row.kind) { Trap(); return; }
            types.SetValue(i, row.kind);
            dest.SetValue(3U * i, row.destination);
            dest.SetValue(3U * i + 1U, row.tokenOrOwner);
            dest.SetValue(3U * i + 2U, row.slot);
            if (row.kind != 2U) continue;
            // The partial kernel reads only the member count and ordered weight words.
            DataCopy(coeff[8U * i], weights[8U * (begin + i)], 8U);
        }
        UbxTransport::Sync<HardEvent::MTE2_S>(7U);
        for (uint32_t i = 0U; i < n; ++i) {
            if (types.GetValue(i) != 2U) continue;
            const uint32_t mask = ub.GetValue(8U * i + 5U) & 255U;
            for (uint32_t j = 0U; j < 16U; ++j) relay.SetValue(i * 16U + j, 0U);
            uint32_t count = 0U;
            for (uint32_t k = 0U; k < 8U; ++k)
                if (mask & (1U << k)) relay.SetValue(i * 16U + 2U * count++ + 1U, coeff.GetValue(i * 8U + k));
            relay.SetValue(i * 16U, count - 1U);
        }
        UbxTransport::Sync<HardEvent::S_MTE3>(7U);
        DataCopyPad(output[begin], types, {1U, n * 4U, 0U, 0U, 0U});
        DataCopyPad(output[stride + 3U * begin], dest, {1U, n * 12U, 0U, 0U, 0U});
        for (uint32_t i = 0U; i < n; ++i)
            if (types.GetValue(i) == 2U)
                DataCopy(output[4U * stride + (begin + i) * 16U], relay[i * 16U], 16U);
        UbxTransport::Sync<HardEvent::MTE3_S>(7U);
        UbxTransport::Sync<HardEvent::MTE3_MTE2>(7U);
    }
    // All consumers include other AIVs' rows. Empty senders participate.
    SyncAll<true>();
}
}  // namespace UbxCombine
