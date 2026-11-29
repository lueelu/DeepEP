// Copyright (c) 2026, Lu Lu
#pragma once

#include <kernel_operator.h>
#include <deep_ep/common/math.hpp>
#include <deep_ep/comm/transport.hpp>
#include <deep_ep/layout/ep/workspace.hpp>

// Shared by Dispatch JIT and Combine AOT. Keep the bank-control helper
// independent of vector-register Dispatch implementations.
namespace deep_ep {
// Each core owns one local 512B magic slot. Retire scratch before UB0 is reused.
__aicore__ inline uint32_t RotateDispatchServerDedupMagic(const comm::TransportView& view, uint32_t core)
{
    auto* state = reinterpret_cast<__ubuf__ uint32_t*>(uint64_t(0U));
    auto* slot = view.local_ptr() + uint64_t(core) * kEpServerDedupMagicStride;
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(state), reinterpret_cast<__gm__ uint8_t*>(slot), 1U, 32U, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U + 0U, math::align(32U, 32U) + 0U);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const uint32_t magic = state[0] ? 0U : 1U;
    state[0] = magic;
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(slot), reinterpret_cast<__ubuf__ uint8_t*>(state), 1U, 32U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U + 0U, math::align(32U, 32U) + 0U);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return magic;
}
}  // namespace deep_ep
