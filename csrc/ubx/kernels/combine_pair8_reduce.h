// Copyright (c) 2026, Lu Lu
#pragma once
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/sync/sync.h>
#include <ubx/kernels/combine_payload_probe.h>

namespace UbxCombine::Pair8Reduce {

#if DEEPEP_PAIR8_FP16
using Element = half;
using VectorElement = vector_half;
#else
using Element = bfloat16_t;
using VectorElement = vector_bfloat16_t;
#endif

__simd_callee__ inline void ToFloat(vector_float& out, VectorElement in, vector_bool mask)
{
#if DEEPEP_PAIR8_FP16
    asc_half2float(out, in, mask, ASC_POSITION_EVEN);
#else
    asc_bfloat162float(out, in, mask, ASC_POSITION_EVEN);
#endif
}

// One VF per snapshot. A vector lane represents one TopK slot. In each lane,
// a zero witness, or an escaped witness with no recovery record, blocks the row.
__simd_vf__ inline void ReadyRows(__ubuf__ uint32_t* result, __ubuf__ uint32_t* snapshot, uint32_t rows)
{
    using namespace PayloadProbe;
    const auto live = asc_update_mask_b32(rows);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t offsets, ones, bits, sum;
    asc_mul_scalar(offsets, reinterpret_cast<vector_uint32_t&>(lane), uint32_t(blocksPerSlot * 8U), live);
    auto records = asc_gather(snapshot + footerBlock * 8U, offsets, live);
    const auto noRecord = asc_eq_scalar(records, 0U, live);
    vector_uint32_t blocked;
    asc_duplicate_scalar(blocked, 0U, live);
    for (uint16_t f = 0; f < fragments; ++f) {
        auto w = asc_gather(snapshot + uint32_t(f) * 8U, offsets, live);
        auto missing = asc_or(asc_eq_scalar(w, 0U, live), asc_and(asc_eq_scalar(w, 1U, live), noRecord, live), live);
        asc_duplicate_scalar_merge(blocked, 1U, missing);
    }
    const auto missingRow = asc_ne_scalar(blocked, 0U, live);
    asc_duplicate_scalar(ones, 1U, live);
    asc_shiftleft(bits, ones, lane, live);
    asc_duplicate_scalar_merge(bits, 0U, missingRow);
    asc_reduce_sum(sum, bits, live);
    uint32_t one = 1U;
    asc_storealign(result, sum, asc_update_mask_b32(one));
}

// With a two-slot queue, both rows are resident. Preserve the original FP32
// addition order, including the subtotal calculated before these two rows.
__simd_vf__ inline void AddTwo(__ubuf__ float* accum, __ubuf__ Element* a, __ubuf__ Element* b,
                               float wa, float wb)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    for (uint16_t i = 0; i < PayloadProbe::tileWidth / 64; ++i) {
        const uint32_t offset = uint32_t(i) * 64U;
        VectorElement av, bv;
        vector_float sum, x, y, wx, wy, first, total;
        asc_loadalign(sum, accum + offset);
        asc_loadalign_unpack(av, a + offset);
        asc_loadalign_unpack(bv, b + offset);
        ToFloat(x, av, all);
        ToFloat(y, bv, all);
        asc_mul_scalar(wx, x, wa, all);
        asc_mul_scalar(wy, y, wb, all);
        asc_add(first, sum, wx, all);
        asc_add(total, first, wy, all);
        asc_storealign(accum + offset, total, all);
    }
}

class RowQueue {
    uint32_t used_ = 0;
public:
    __aicore__ inline uint32_t Acquire() {
        const uint32_t lane = used_ & 1U;
        if (used_ >= 2) asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane));
        ++used_;
        return lane;
    }
    __aicore__ inline void Loaded(uint32_t lane) {
        asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
    }
    __aicore__ inline void WaitLoaded(uint32_t lane) {
        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
    }
    __aicore__ inline void Release(uint32_t lane) {
        asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane));
    }
    __aicore__ inline void Drain() {
        for (uint32_t lane = 0; lane < 2 && lane < used_; ++lane)
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane));
        used_ = 0;
    }
};
}  // namespace UbxCombine::Pair8Reduce
