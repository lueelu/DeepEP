// Copyright (c) 2026, Lu Lu
#pragma once

#include <ubx/kernels/ll_transport.h>
#include <ubx/kernels/ep_memory_server_dedup_buffer_layout.h>
#include <deep_ep/common/compiled.hpp>
#include <c_api/defs/defs.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_broadcast.h>
#include <c_api/reg_compute/compute/reg_compare.h>
#include <c_api/reg_compute/compute/reg_index.h>
#include <c_api/reg_compute/compute/reg_logic.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/compute/reg_permute_sel.h>
#include <c_api/reg_compute/compute/reg_reduce.h>
#include <c_api/reg_compute/gather/ub_gather.h>
#include <c_api/reg_compute/scatter/ub_scatter.h>
#include <c_api/reg_compute/store/storealign.h>

namespace UbxCombine::PayloadProbe {
constexpr uint32_t fragmentBytes = 512, payloadBytes = 2U * DEEPEP_EP16_COMPACT_MEMBERS;
constexpr uint32_t fragments = payloadBytes / fragmentBytes;
static_assert(payloadBytes % fragmentBytes == 0U && fragments <= 16U);
constexpr uint32_t witness = 480, samples = fragments + 1;
// Keep Dispatch's existing padded GM slot pitch and both bank boundaries.
constexpr uint32_t blocksPerSlot = (payloadBytes + witness - 1U) / witness;
constexpr uint32_t stride = blocksPerSlot * fragmentBytes;
static_assert(samples <= blocksPerSlot);
constexpr uint32_t escapeReady = 1U << fragments;
constexpr uint32_t footer = payloadBytes + witness;
// Group4 DispatchBank::Fits bounds Dispatch and the legacy Combine reservation
// to the lower half of each bank. A growing shape must never interpret retired
// Dispatch payload as ready. This upper slice belongs to the same SHMEM allocation.
constexpr uint64_t bankOffset = deep_ep::kEpServerDedupWindowBytes / 2U;
static_assert(bankOffset + COMBINE_DEDUP_EP_SERVER_DEDUP_SHARED_DATA_OFFSET + 17ULL * 512 * 8 * stride
              <= deep_ep::kEpServerDedupWindowUsableBytes);


// A zeroed SHMEM stripe is empty. Encode only a zero witness as 1. A row
// containing either 0 or 1 also publishes a 32-byte record with the bitmap of
// original zeros. Thus even all-zero rows and arbitrary NaN payloads round-trip.
__simd_vf__ inline void Encode(__ubuf__ uint32_t* first, __ubuf__ uint32_t* record)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t n = fragments, headerWords = 8, firstWord = 1;
    const auto active = asc_update_mask_b32(n);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, ones, zeros, bits, zeroBits, special, sum, hasEscape, value, header;
    asc_duplicate_scalar(ones, 1U, all);
    asc_duplicate_scalar(zeros, 0U, all);
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(7), all);
    auto probes = asc_gather(first, index, active);
    const auto empty = asc_eq_scalar(probes, 0U, active);
    asc_scatter(first, ones, index, empty);
    asc_shiftleft(bits, ones, lane, active);
    asc_select(zeroBits, bits, zeros, empty);
    asc_reduce_sum(sum, zeroBits, active);
    asc_duplicate_scalar(special, 0U, all);
    asc_duplicate_scalar_merge(special, escapeReady, asc_lt_scalar(probes, 2U, active));
    asc_reduce_max(hasEscape, special, active);
    asc_or(value, sum, hasEscape, all);
    asc_select(header, value, zeros, asc_update_mask_b32(firstWord));
    asc_storealign(record, header, asc_update_mask_b32(headerWords));
}

__simd_vf__ inline void Missing(__ubuf__ uint32_t* out, __ubuf__ uint32_t* snapshot, uint32_t slots)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t n = fragments, firstWord = 1;
    const auto active = asc_update_mask_b32(n);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, recordIndex, missing, sum;
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(3), all);
    asc_duplicate_scalar(recordIndex, fragments * 8U, all);
    asc_duplicate_scalar(missing, 0U, all);
    for (; slots; slots >>= 1U, snapshot += blocksPerSlot * 8U) {
        if (!(slots & 1U)) continue;
        auto words = asc_gather(snapshot, index, active);
        auto record = asc_gather(snapshot, recordIndex, active);
        const auto waiting = asc_and(asc_eq_scalar(words, 1U, active), asc_eq_scalar(record, 0U, active), active);
        asc_duplicate_scalar_merge(missing, 1U, asc_or(waiting, asc_eq_scalar(words, 0U, active), active));
    }
    asc_reduce_sum(sum, missing, all);
    asc_storealign(out, sum, asc_update_mask_b32(firstWord));
}

__simd_vf__ inline void RestoreZeros(__ubuf__ uint32_t* first, uint32_t mask)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t n = fragments;
    const auto active = asc_update_mask_b32(n);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t ones, zeros, index, bits, bitmap;
    asc_duplicate_scalar(ones, 1U, all);
    asc_duplicate_scalar(zeros, 0U, all);
    asc_duplicate_scalar(bitmap, mask, all);
    asc_shiftleft(bits, ones, lane, active);
    asc_and(bits, bits, bitmap, active);
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(7), all);
    asc_scatter(first, zeros, index, asc_ne_scalar(bits, 0U, active));
}

// The caller owns the lane and has made its payload visible to Vector.
__aicore__ inline void Put(const __gm__ UbxDispatch::CommArgs* args, uint32_t peer, uint64_t offset,
                           AscendC::LocalTensor<uint8_t> packet)
{
    using namespace AscendC;
    offset += bankOffset;
    UbxTransport::Check(args, peer, offset, stride);
    if (!args->peerMems[peer]) {
        Trap();
        return;
    }
    auto record = packet[payloadBytes].ReinterpretCast<uint32_t>();
    Encode(reinterpret_cast<__ubuf__ uint32_t*>(packet[witness].GetPhyAddr()),
           reinterpret_cast<__ubuf__ uint32_t*>(record.GetPhyAddr()));
    UbxTransport::Sync<HardEvent::V_S>(7U);
    const bool escaped = record.GetValue(0U) != 0U;
    UbxTransport::Sync<HardEvent::S_MTE3>(7U);
    auto dst = UbxTransport::Tensor(args->peerMems[peer] + offset, true);
    DataCopy(dst, packet, payloadBytes);
    if (escaped) DataCopy(dst[footer], packet[payloadBytes], 32U);
}

__aicore__ inline void CopyAndPut(const __gm__ UbxDispatch::CommArgs* args, uint32_t peer, uint64_t offset,
                                  AscendC::LocalTensor<uint8_t> packet, AscendC::GlobalTensor<uint16_t> source,
                                  uint32_t lane)
{
    AscendC::DataCopy(packet.ReinterpretCast<uint16_t>(), source, payloadBytes / 2U);
    UbxTransport::Sync<AscendC::HardEvent::MTE2_V>(lane);
    Put(args, peer, offset, packet);
}

__aicore__ inline bool Ready(AscendC::LocalTensor<float> flags, AscendC::LocalTensor<float> sum,
                             AscendC::GlobalTensor<float> firstProbe, uint32_t rows, uint32_t slots)
{
    using namespace AscendC;
    DataCopy(flags, firstProbe, {uint16_t(rows * blocksPerSlot), 1U, 15U, 0U});
    UbxTransport::Sync<HardEvent::MTE2_V>(7U);
    Missing(reinterpret_cast<__ubuf__ uint32_t*>(sum.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(flags.GetPhyAddr()), slots);
    UbxTransport::Sync<HardEvent::V_S>(7U);
    return sum.ReinterpretCast<uint32_t>().GetValue(0U) == 0U;
}

__aicore__ inline void Load(AscendC::LocalTensor<uint16_t> input, AscendC::GlobalTensor<uint8_t> src,
                            AscendC::LocalTensor<float> snapshot, uint32_t row, AscendC::LocalTensor<float> zeros)
{
    using namespace AscendC;
    auto data = input.ReinterpretCast<uint8_t>();
    const auto bitmap = snapshot.ReinterpretCast<uint32_t>().GetValue((row * blocksPerSlot + fragments) * 8U);
    DataCopy(data, src, payloadBytes);
    // Read the complete row before resetting its probes. A racing reset would
    // overwrite real BF16 data. Only escaped zero words need a Vector repair.
    UbxTransport::Sync<HardEvent::MTE2_MTE3>(7U);
    DataCopyPad(src[witness], zeros.ReinterpretCast<uint8_t>(), {uint16_t(samples), 32U, 0U, 480U, 0U});
    if (bitmap & (escapeReady - 1U)) {
        UbxTransport::Sync<HardEvent::MTE2_V>(7U);
        RestoreZeros(reinterpret_cast<__ubuf__ uint32_t*>(data[witness].GetPhyAddr()), bitmap);
        PipeBarrier<PIPE_V>();
    }
}
}  // namespace UbxCombine::PayloadProbe
