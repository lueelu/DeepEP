// Copyright (c) 2026, Lu Lu
// Field-mask and register endian conversion approach follows TileXR's
// ep_ubx_rdma_send.h Encode@48ab0bbf69672ef7faa673c4a6bbfad90f375b31;
// wire bytes remain DeepEP rdma_wire.hpp's four-SGE ABI.
#pragma once
#include <deep_ep/comm/rdma_wire.hpp>
#include <kernel_operator.h>

namespace deep_ep::rdma {
// Two four-SGE WRs occupy one 64-lane register. Invalid tail lanes are masked,
// including task gathers, so an odd final WR never reads the next task.
__aicore__ inline void encode_four_sge_batch(
    const Queue& q, const QueueState& state, const AscendC::LocalTensor<uint8_t>& scratch,
    const AscendC::LocalTensor<uint32_t>& tasks, uint32_t first_task, uint32_t count,
    uint32_t stage_offset, uint32_t stage_stride, uint64_t remote_offset, uint32_t token_stride,
    uint32_t hidden, uint32_t scales, uint32_t weights, uint32_t scale_band,
    uint32_t weight_band, uint32_t flag_band)
{
    const uint64_t local = q.local_address + stage_offset, remote = q.remote_address + remote_offset;
    auto* out = reinterpret_cast<__ubuf__ uint32_t*>(scratch.GetPhyAddr());
    auto* task = reinterpret_cast<__ubuf__ uint32_t*>(tasks.GetPhyAddr());
    __VEC_SCOPE__ {
        namespace R = AscendC::Reg;
        auto all = R::CreateMask<uint32_t>();
        R::MaskReg match, valid, carry, tail;
        R::RegTensor<int32_t> signed_lane;
        R::RegTensor<uint32_t> lane, wr, word, mask, index, token, n, zero, one,
            value, words, offset, lo, hi, band, descriptor, column, t0, t1, header;
        R::Arange(signed_lane, 0); lane = reinterpret_cast<R::RegTensor<uint32_t>&>(signed_lane);
        R::ShiftRights(wr, lane, int16_t(5), all);
        R::Duplicate(mask, 31U); R::And(word, lane, mask, all);
        R::Compares<uint32_t, AscendC::CMPMODE::LT>(valid, wr, count, all);
        R::Compares<uint32_t, AscendC::CMPMODE::EQ>(tail, wr, count-1U, all);
        R::Muls(index, wr, 2U, all); R::Adds(index, index, first_task*2U, all);
        R::Duplicate(token, 0U); R::Duplicate(n, 0U);
        R::DataCopyGather(token, task, index, valid);
        R::Adds(index, index, 1U, all); R::DataCopyGather(n, task, index, valid);
        R::Duplicate(zero, 0U); R::Duplicate(one, 1U); R::Duplicate(words, 0U);
#define EP_WQE_FIELD(COLUMN, REG) \
        R::Compares<uint32_t, AscendC::CMPMODE::EQ>(match, word, uint32_t(COLUMN), all); \
        R::Select(words, REG, words, match)
#define EP_WQE_CONSTANT(COLUMN, VALUE) \
        R::Duplicate(value, uint32_t(VALUE)); EP_WQE_FIELD(COLUMN, value)
        // Build host-order words and convert the complete WQE list together.
        R::Muls(value, wr, 2U, all); R::Adds(value, value, state.sq_head, all);
        R::Duplicate(mask, q.sq_depth); R::And(value, value, mask, all);
        R::Compares<uint32_t, AscendC::CMPMODE::NE>(match, value, 0U, all);
        R::Duplicate(t0, 0xc0U); R::Duplicate(t1, 0x40U); R::Select(header, t0, t1, match);
        R::ShiftLefts(header, header, int16_t(24), all);
        R::Duplicate(t0, 0xa40000U); R::Duplicate(t1, 0x240000U); R::Select(value, t0, t1, tail);
        R::Or(header, header, value, all);
        R::Adds(value, wr, state.wr_head, all); R::Duplicate(mask, 3U); R::And(value, value, mask, all);
        R::ShiftLefts(value, value, int16_t(12), all); R::Adds(value, value, 8U, all);
        R::Or(header, header, value, all); EP_WQE_FIELD(0, header);
        EP_WQE_CONSTANT(1, 0x10000000U);
        R::Duplicate(t0, 0x24000000U); R::Duplicate(t1, 0x04000000U);
        R::Select(value, t0, t1, tail); EP_WQE_FIELD(4, value);
        R::Muls(value, n, hidden+scales+weights, all); R::Adds(value, value, 32U, all); EP_WQE_FIELD(5, value);
        R::Muls(offset, token, token_stride, all); R::Adds(lo, offset, uint32_t(remote), all);
        R::Compare<uint32_t, AscendC::CMPMODE::LT>(carry, lo, offset, all);
        R::Select(value, one, zero, carry); R::Adds(hi, value, uint32_t(remote>>32), all);
        EP_WQE_FIELD(8, hi); EP_WQE_FIELD(9, lo);
        EP_WQE_CONSTANT(10, q.remote_key); EP_WQE_CONSTANT(11, q.local_key & 0xffffff00U);
        // All four SGE addresses and lengths are computed in parallel.
        R::Adds(descriptor, word, uint32_t(-12), all); R::ShiftRights(descriptor, descriptor, int16_t(2), all);
        R::Duplicate(band, 0U);
        R::Compares<uint32_t, AscendC::CMPMODE::EQ>(match, descriptor, 1U, all); R::Duplicate(value, scale_band); R::Select(band, value, band, match);
        R::Compares<uint32_t, AscendC::CMPMODE::EQ>(match, descriptor, 2U, all); R::Duplicate(value, weight_band); R::Select(band, value, band, match);
        R::Compares<uint32_t, AscendC::CMPMODE::EQ>(match, descriptor, 3U, all); R::Duplicate(value, flag_band); R::Select(band, value, band, match);
        R::Muls(offset, wr, stage_stride, all); R::Add(offset, offset, band, all);
        R::Adds(lo, offset, uint32_t(local), all); R::Compare<uint32_t, AscendC::CMPMODE::LT>(carry, lo, offset, all);
        R::Select(value, one, zero, carry); R::Adds(hi, value, uint32_t(local>>32), all);
        R::Muls(t0, n, hidden, all);
        R::Compares<uint32_t, AscendC::CMPMODE::EQ>(match, descriptor, 1U, all); R::Muls(value, n, scales, all); R::Select(t0, value, t0, match);
        R::Compares<uint32_t, AscendC::CMPMODE::EQ>(match, descriptor, 2U, all); R::Muls(value, n, weights, all); R::Select(t0, value, t0, match);
        R::Compares<uint32_t, AscendC::CMPMODE::EQ>(match, descriptor, 3U, all); R::Duplicate(value, 32U); R::Select(t0, value, t0, match);
        R::Duplicate(t1, q.local_key & 0x3fffffffU); R::Duplicate(value, (q.local_key & 0x3fffffffU)|0x80000000U); R::Select(t1, value, t1, match);
        for(uint16_t sge=0; sge<4; ++sge) {
            EP_WQE_FIELD(12U+sge*4U, hi); EP_WQE_FIELD(13U+sge*4U, lo);
            EP_WQE_FIELD(14U+sge*4U, t0); EP_WQE_FIELD(15U+sge*4U, t1);
        }
        R::ShiftRights(t0, words, int16_t(8), all); R::Duplicate(mask, 0x00ff00ffU); R::And(t0, t0, mask, all);
        R::ShiftLefts(t1, words, int16_t(8), all); R::Duplicate(mask, 0xff00ff00U); R::And(t1, t1, mask, all);
        R::Or(words, t0, t1, all); R::ShiftRights(t0, words, int16_t(16), all); R::ShiftLefts(t1, words, int16_t(16), all); R::Or(words, t0, t1, all);
        R::Compares<uint32_t, AscendC::CMPMODE::LT>(valid, lane, count*32U, all);
        R::DataCopy(out, words, valid);
#undef EP_WQE_CONSTANT
#undef EP_WQE_FIELD
    }
    AscendC::PipeBarrier<PIPE_V>();
}
}
