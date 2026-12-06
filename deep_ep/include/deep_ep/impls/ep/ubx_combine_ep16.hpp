// EP16 MTE Combine top-level device entry (24 Endpoint + 32 Transit + 16-rank completion barrier).
#pragma once
#include <cstddef>
#include <cstdint>
#include <kernel_operator.h>
#include <shmem.h>
#include <deep_ep/common/exception.hpp>
#include <kernels/common/core_context.h>
#include <deep_ep/impls/ep/ubx_combine_ep16_endpoint.hpp>
#include <deep_ep/impls/ep/ubx_combine_ep16_transit.hpp>

namespace deep_ep::ubx_combine_ep16 {

struct CombineEp16Args {
    __gm__ uint8_t* expert_out;
    __gm__ uint8_t* send_counts;
    __gm__ uint8_t* ubx_row_meta;
    __gm__ uint8_t* ubx_source_plan;
    __gm__ uint8_t* ubx_pair_plan;
    __gm__ uint8_t* y_out;
    __gm__ uint8_t* peer_ptrs;
    int32_t rank_idx;
    int32_t num_tokens;
    int32_t capacity_rows;
    int32_t reserved0;
    int64_t peer_mem_bytes;
    int64_t ffts_val;
};
EP_STATIC_ASSERT(sizeof(CombineEp16Args) == 88U, "CombineEp16Args ABI size");
EP_STATIC_ASSERT(offsetof(CombineEp16Args, rank_idx) == 56U, "CombineEp16Args rank offset");
EP_STATIC_ASSERT(offsetof(CombineEp16Args, peer_mem_bytes) == 72U, "CombineEp16Args peer_mem_bytes offset");
EP_STATIC_ASSERT(offsetof(CombineEp16Args, ffts_val) == 80U, "CombineEp16Args ffts_val offset");

template <uint32_t kMode, uint32_t kNumUbBytes>
__aicore__ inline void combine_ep16_body(
    __gm__ uint8_t* expert_out,
    __gm__ uint8_t* send_counts,
    __gm__ uint8_t* ubx_row_meta,
    __gm__ uint8_t* ubx_source_plan,
    __gm__ uint8_t* ubx_pair_plan,
    __gm__ uint8_t* y_out,
    __gm__ uint8_t* peer_ptrs,
    const int32_t rank_idx,
    const int32_t num_tokens,
    const int32_t capacity_rows,
    const int32_t reserved0,
    const int64_t peer_mem_bytes,
    const int64_t ffts_val,
    CoreContext core) {
    (void)reserved0;
    EP_STATIC_ASSERT(kMode <= kModePairBf16, "Unsupported EP16 Combine mode");
    EP_STATIC_ASSERT(EndpointUbLayout::bytes + u16::kVectorEpochBytes <= kNumUbBytes, "Endpoint UB exceeds hardware");
    EP_STATIC_ASSERT(TransitUbLayout::bytes + u16::kVectorEpochBytes <= kNumUbBytes, "Transit UB exceeds hardware");

    EP_DEVICE_ASSERT(rank_idx >= 0 && uint32_t(rank_idx) < kRanks);
    EP_DEVICE_ASSERT(core.count == kCores && core.index < kCores);
    EP_DEVICE_ASSERT(num_tokens == 32 || num_tokens == 64 || num_tokens == 128);
    EP_DEVICE_ASSERT(capacity_rows > 0);
    EP_DEVICE_ASSERT(uint64_t(peer_mem_bytes) >= 2U * ubx::kWindowBytes);
    EP_DEVICE_ASSERT(send_counts != nullptr && ubx_row_meta != nullptr &&
                     ubx_source_plan != nullptr && ubx_pair_plan != nullptr &&
                     y_out != nullptr && peer_ptrs != nullptr);

    util_set_ffts_config(uint64_t(ffts_val));

    CombineContext ctx{};
    ctx.peer_bases = reinterpret_cast<const __gm__ uint64_t*>(peer_ptrs);
    ctx.expert_out = expert_out;
    ctx.send_counts = send_counts;
    ctx.ubx_row_meta = ubx_row_meta;
    ctx.ubx_source_plan = ubx_source_plan;
    ctx.ubx_pair_plan = ubx_pair_plan;
    ctx.y_out = y_out;
    ctx.rank = uint32_t(rank_idx);
    ctx.bs = uint32_t(num_tokens);
    ctx.capacity_rows = uint32_t(capacity_rows);
    ctx.core = core.index;
    ctx.cores = core.count;

    const bool isEndpoint = core.index < kEndpointCores;
    const uint32_t ubBytes = isEndpoint ? EndpointUbLayout::bytes : TransitUbLayout::bytes;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, ubBytes + u16::kVectorEpochBytes);
    const auto w = buffer.Get<uint8_t>();

    u16::VectorEpoch epoch(w[ubBytes]);
    const uint64_t local = ctx.peer_bases[ctx.rank];
    const uint64_t stateAddr = local + CoreStateOffset(core.index);
    epoch.Begin(stateAddr);
    epoch.Prepare();
    u16::Sync<AscendC::HardEvent::V_S>();

    const uint32_t prevGen = w[ubBytes].ReinterpretCast<uint32_t>().GetValue(0U);
    EP_DEVICE_ASSERT(prevGen != UINT32_MAX);
    const uint32_t nextGen = prevGen + 1U;
    const CombineBankLayout mem(nextGen & 1U);

    if constexpr (kDeferredCredit) {
        AcquireBankCredit(ctx, mem, nextGen,
            w[isEndpoint ? EndpointUbLayout::flagSample : TransitUbLayout::flagSample],
            w[isEndpoint ? EndpointUbLayout::flagMask : TransitUbLayout::flagMask]);
    }
    if (isEndpoint) {
        RunEndpoint<kMode>(ctx, mem, w, epoch);
    } else {
        RunTransit<kMode>(ctx, mem, w, epoch);
    }
    if constexpr (kDeferredCredit) epoch.Join();
    RankCompletionBarrier(
        ctx, mem,
        w[isEndpoint ? EndpointUbLayout::flagSample : TransitUbLayout::flagSample],
        w[isEndpoint ? EndpointUbLayout::flagMask : TransitUbLayout::flagMask],
        epoch);

    if constexpr (!kDeferredCredit) epoch.Join();
    CopyOutGm(stateAddr, epoch.Values().ReinterpretCast<uint8_t>(), 32U);
    u16::Sync<AscendC::HardEvent::MTE3_S>();
    epoch.Release();
}

}  // namespace deep_ep::ubx_combine_ep16
