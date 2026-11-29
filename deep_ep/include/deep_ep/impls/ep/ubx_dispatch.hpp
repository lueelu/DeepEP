// Copyright (c) 2026, Lu Lu
// UBX dual landing / replicate4 / adjacent pairing adapted from TileXR commit
// 443c0696. The original SHMEM Session owns all buffers and QPs. This initial
// dispatch-only migration intentionally does not produce Combine metadata.
#pragma once

#include <deep_ep/layout/ep/ubx_dispatch.hpp>

namespace deep_ep::ubx_dispatch {
__aicore__ inline void Read(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes) {
    asc_copy_gm2ub_align(dst, src, 1U, bytes, 0U, 0U, false,
        asc_load_l2_cache_mode::NOTALLOC_CLEAN, bytes, math::align(bytes, 32U));
    count_ub::Sync<PIPE_MTE2, PIPE_S>();
}
__aicore__ inline void Write(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t bytes) {
    asc_copy_ub2gm_align(dst, src, 1U, bytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN,
        bytes, math::align(bytes, 32U));
    count_ub::Sync<PIPE_MTE3, PIPE_S>();
}
__aicore__ inline void Flag(__ubuf__ uint8_t* scratch, uint32_t epoch) {
    ub::FillWords(reinterpret_cast<__ubuf__ uint32_t*>(scratch), epoch, 8U);
    count_ub::Sync<PIPE_V, PIPE_MTE3>();
}
__aicore__ inline void Wait(__gm__ uint8_t* address, __ubuf__ uint8_t* scratch, uint32_t epoch) {
    auto* words = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
    for (;;) {
        Read(scratch, address, 32U);
        bool ready = true;
        for (uint32_t i = 0U; i < 8U; ++i) ready = ready && words[i] == epoch;
        if (ready) return;
    }
}
__aicore__ inline void Send(const DispatchContext& ctx, const ubx::Workspace& mem, uint32_t peer,
                            uint64_t destination, uint64_t source, uint32_t bytes,
                            __ubuf__ uint8_t* scratch) {
    EP_DEVICE_ASSERT(peer < mem.ranks && destination <= mem.bytes && bytes <= mem.bytes - destination);
    EP_DEVICE_ASSERT(source <= mem.bytes && bytes <= mem.bytes - source);
    if (ctx.view.remote_write(peer)) {
        comm::Put(ctx.view, peer, comm::RemoteAddress(ctx.view, peer, destination),
            ctx.view.local_ptr() + source, bytes, scratch);
        comm::Quiet(peer, scratch);
    } else {
        // Only control records take this branch; route/payload local copies use
        // their already resident UB image rather than bounce through GM again.
        EP_DEVICE_ASSERT(bytes <= 32U);
        Read(scratch, ctx.view.local_ptr() + source, bytes);
        count_ub::Sync<PIPE_S, PIPE_MTE3>();
        Write(ctx.view.peer_ptr(peer) + destination, scratch, bytes);
    }
}

// Two ordinary-round rendezvous: all route publications are complete
// before payloads, and all consumers are finished before the next launch can
// reuse a bank. Each peer/core owns a separate 512 B record. Control generation
// parity is independent of the bank magic, which Combine also advances.
__aicore__ inline void Join(DispatchContext& ctx, const ubx::Workspace& mem,
                            uint32_t phase, __ubuf__ uint8_t* scratch) {
    const uint32_t epoch = ctx.ubx_epoch;
    auto local = ctx.view.local_ptr();
    Flag(scratch, epoch);
    Write(local + mem.Control(epoch, phase, ctx.core.index), scratch, 32U);
    if (ctx.core.index == 0U) {
        for (uint32_t core = 0U; core < ctx.core.count; ++core)
            Wait(local + mem.Control(epoch, phase, core), scratch, epoch);
        const uint64_t source = mem.Control(epoch, phase, mem.cores + mem.ranks + 1U);
        Flag(scratch, epoch);
        Write(local + source, scratch, 32U);
        for (uint32_t peer = 0U; peer < mem.ranks; ++peer)
            Send(ctx, mem, peer, mem.Control(epoch, phase, mem.cores + ctx.view.rank), source, 32U, scratch);
        for (uint32_t peer = 0U; peer < mem.ranks; ++peer)
            Wait(local + mem.Control(epoch, phase, mem.cores + peer), scratch, epoch);
        Flag(scratch, epoch);
        Write(local + mem.Control(epoch, phase, mem.cores + mem.ranks), scratch, 32U);
    } else {
        Wait(local + mem.Control(epoch, phase, mem.cores + mem.ranks), scratch, epoch);
    }
}

template <class Layout>
__aicore__ inline __ubuf__ uint8_t* Scratch(__ubuf__ Layout* ub) {
    // The RDMA path uses this existing 256+ byte UB region only as scratch.
    return ub->workspace.phases.count.work;
}

template <class Layout>
__aicore__ inline void PublishRoutes(DispatchContext& ctx, __ubuf__ Layout* ub,
                                    const ubx::Workspace& mem) {
    constexpr uint32_t senders = Layout::kNumVecCores / 2U;
    const uint32_t bank = uint32_t(ctx.window_offset / kEpServerDedupWindowBytes);
    const uint32_t routeBytes = ctx.num_tokens * Layout::kNumTopk * 4U;
    auto* routes = reinterpret_cast<__ubuf__ uint8_t*>(ub->workspace.routes);
    auto* scratch = Scratch(ub);
    Read(routes, ctx.expert_ids, routeBytes);
    const uint64_t tx = mem.RouteTx(bank, ctx.core.index);
    auto* header = reinterpret_cast<__ubuf__ uint32_t*>(scratch);
    for (uint32_t i = 0U; i < 8U; ++i) header[i] = 0U;
    header[0] = ctx.num_tokens;
    count_ub::Sync<PIPE_S, PIPE_MTE3>();
    Write(ctx.view.local_ptr() + tx, scratch, 32U);
    Write(ctx.view.local_ptr() + tx + ubx::kRouteData, routes, routeBytes);
    Flag(scratch, ctx.ubx_epoch);
    Write(ctx.view.local_ptr() + tx + ubx::kRouteFlag, scratch, 32U);
    for (uint32_t task = ctx.core.index; task < mem.ranks / 4U; task += senders) {
        const uint32_t peer = ubx::RoutePeer(ctx.view.rank, task / 4U, task % 4U);
        const uint64_t dst = mem.Route(bank, ctx.view.rank);
        if (ctx.view.remote_write(peer)) {
            Send(ctx, mem, peer, dst, tx, routeBytes + 32U, scratch);
            Send(ctx, mem, peer, dst + ubx::kRouteFlag, tx + ubx::kRouteFlag, 32U, scratch);
        } else {
            // SDK may have borrowed scratch, so restore the route header/flag.
            for (uint32_t i = 0U; i < 8U; ++i) header[i] = 0U;
            header[0] = ctx.num_tokens;
            count_ub::Sync<PIPE_S, PIPE_MTE3>();
            Write(ctx.view.peer_ptr(peer) + dst, scratch, 32U);
            Write(ctx.view.peer_ptr(peer) + dst + ubx::kRouteData, routes, routeBytes);
            Flag(scratch, ctx.ubx_epoch);
            Write(ctx.view.peer_ptr(peer) + dst + ubx::kRouteFlag, scratch, 32U);
        }
    }
}

template <class Layout>
__aicore__ inline uint32_t LoadRoutes(DispatchContext& ctx, __ubuf__ Layout* ub,
                                     const ubx::Workspace& mem, uint32_t source) {
    const uint32_t bank = uint32_t(ctx.window_offset / kEpServerDedupWindowBytes);
    const uint32_t peer = ubx::RoutePeer(source, ctx.view.rank / 16U, ctx.view.rank % 16U / 4U);
    auto* route = ctx.view.peer_ptr(peer) + mem.Route(bank, source);
    auto* scratch = Scratch(ub);
    Wait(route + ubx::kRouteFlag, scratch, ctx.ubx_epoch);
    Read(scratch, route, 32U);
    const uint32_t tokens = reinterpret_cast<__ubuf__ uint32_t*>(scratch)[0U];
    EP_DEVICE_ASSERT(tokens > 0U && tokens <= Layout::kNumMaxTokensPerRank);
    Read(reinterpret_cast<__ubuf__ uint8_t*>(ub->workspace.routes), route + ubx::kRouteData,
         tokens * Layout::kNumTopk * 4U);
    return tokens;
}

// Adapt UBX CountSource / dense receiver planning to the LL output ABI. Each
// receiver owns disjoint source rows; only receiver0 assembles the prefix.
// All planning exchanges are local GM writes after replicate4 route delivery.
template <class Layout>
__aicore__ inline void PlanCounts(DispatchContext& ctx, __ubuf__ Layout* ub,
                                 const ubx::Workspace& mem) {
    constexpr uint32_t ranks = Layout::kNumRanks;
    constexpr uint32_t receivers = Layout::kNumVecCores / 2U;
    constexpr uint32_t localExperts = Layout::kNumExperts / ranks;
    static_assert(ubx::kRouteData + ranks * ubx::Align(localExperts * 4U, 32U) <= ubx::kRouteFlag,
                  "local source counts fit the receiver-owned route slot");
    static_assert(localExperts * 4U <= sizeof(ub->workspace.phases.count.histogram),
                  "source histogram fits existing UB scratch");
    const uint32_t receiver = ctx.core.index - receivers;
    const uint32_t bank = uint32_t(ctx.window_offset / kEpServerDedupWindowBytes);
    auto* local = ctx.view.local_ptr();
    auto* scratch = Scratch(ub);
    auto* counts = reinterpret_cast<__ubuf__ uint32_t*>(ub->workspace.phases.count.histogram);
    for (uint32_t source = receiver; source < ranks; source += receivers) {
        const uint32_t tokens = LoadRoutes(ctx, ub, mem, source);
        ubx::CountSource(ub->workspace.routes, tokens, Layout::kNumTopk, ctx.view.rank, localExperts, counts);
        count_ub::Sync<PIPE_S, PIPE_MTE3>();
        Write(local + mem.PlanCount(bank, source, localExperts),
              reinterpret_cast<__ubuf__ uint8_t*>(counts), localExperts * 4U);
    }
    // Empty source assignments also participate in the local planning barrier.
    Flag(scratch, ctx.ubx_epoch);
    Write(local + mem.PlanCountsReady(bank, receiver), scratch, 32U);
    ctx.profile->Mark<11>();
    if (receiver == 0U) {
        for (uint32_t r = 0U; r < receivers; ++r)
            Wait(local + mem.PlanCountsReady(bank, r), scratch, ctx.ubx_epoch);
        ctx.profile->Mark<12>();
        auto* prefix = ub->workspace.phases.count.dense;
        auto* totals = ub->workspace.phases.count.expert_counts;
        for (uint32_t source = 0U; source < ranks; ++source) {
            Read(reinterpret_cast<__ubuf__ uint8_t*>(counts),
                 local + mem.PlanCount(bank, source, localExperts), localExperts * 4U);
            for (uint32_t e = 0U; e < localExperts; ++e) prefix[e * ranks + source] = counts[e];
        }
        ubx::BuildPrefix(prefix, totals, ranks, localExperts);
        ctx.profile->Mark<13>();
        count_ub::Sync<PIPE_S, PIPE_MTE3>();
        Write(ctx.send_counts, reinterpret_cast<__ubuf__ uint8_t*>(prefix), Layout::kNumExperts * 4U);
        Write(ctx.expert_token_nums, reinterpret_cast<__ubuf__ uint8_t*>(totals), localExperts * 8U);
        Flag(scratch, ctx.ubx_epoch);
        Write(local + mem.PlanPrefixReady(bank), scratch, 32U);
    }
    ctx.profile->Mark<14>();
    Wait(local + mem.PlanPrefixReady(bank), scratch, ctx.ubx_epoch);
    ctx.profile->Mark<15>();
}

template <class Layout>
__aicore__ inline void LoadInput(DispatchContext& ctx, __ubuf__ Layout* ub, uint32_t token) {
    constexpr auto data = Layout::layout_t::kData;
    constexpr uint32_t bytes = Layout::kNumHiddenElems * (Layout::kPrequantizedMode ? 1U : 2U);
    auto* payload = ub->buffers.sender.hidden[0];
    Read(payload, ctx.x + uint64_t(token) * bytes, bytes);
    if constexpr (Layout::kPrequantizedMode)
        Read(payload + data.quantCount, ctx.input_scales + uint64_t(token) * data.scaleBytes,
             uint32_t(data.scaleBytes));
}

__simd_vf__ inline void PacketEpoch(__ubuf__ uint8_t* wire, uint32_t blocks, uint32_t epoch) {
    vector_uint32_t value;
    asc_duplicate_scalar(value, epoch, asc_create_mask_b32(PAT_ALL));
    for (uint32_t b = 0U; b < blocks; ++b) {
        uint32_t words = 8U;
        asc_storealign(reinterpret_cast<__ubuf__ uint32_t*>(wire + b * 512U + 480U),
            value, asc_update_mask_b32(words));
    }
}

template <class Layout>
__aicore__ inline void Deliver(DispatchContext& ctx, __ubuf__ Layout* ub, uint32_t source,
                              uint32_t token, uint32_t host, uint32_t group, bool restrictGroup) {
    constexpr auto data = Layout::layout_t::kData;
    constexpr uint32_t localExperts = Layout::kNumExperts / Layout::kNumRanks;
    constexpr uint32_t topk = Layout::kNumTopk;
    auto* routes = ub->workspace.routes;
    auto* wire = ub->buffers.sender.wire;
    count_ub::Sync<PIPE_MTE2, PIPE_V>();
    ub::PackPayload(wire, ub->buffers.sender.hidden[0], uint32_t(data.blockCount));
    PacketEpoch(wire, uint32_t(data.blockCount), ctx.ubx_epoch);
    count_ub::Sync<PIPE_V, PIPE_MTE3>();
    for (uint32_t k = 0U; k < topk; ++k) {
        const uint32_t expert = uint32_t(routes[token * topk + k]), peer = expert / localExperts;
        if (peer / 16U != host || (restrictGroup && peer % 16U / 8U != group)) continue;
        uint32_t q = 0U;
        for (uint32_t previous = 0U; previous < token * topk + k; ++previous)
            q += uint32_t(routes[previous]) == expert;
        const uint64_t offset = ctx.window_offset + DispatchServerDedupDispatchOffset(data, source, peer,
            expert % localExperts, q, Layout::kNumRanks, localExperts, Layout::kNumMaxTokensPerRank);
        comm::Check(ctx.view, peer, offset, data.tokenStride);
        auto* dst = ctx.view.peer_ptr(peer) + offset;
        // Publish complete data before flags; no assumption about a single
        // multi-block MTE write becoming visible atomically at the peer.
        asc_copy_ub2gm_align(dst, wire, uint32_t(data.blockCount), 480U,
            asc_store_l2_cache_mode::NOTALLOC_CLEAN, 512U, 512U);
        count_ub::Sync<PIPE_MTE3, PIPE_S>();
        asc_copy_ub2gm_align(dst + 480U, wire + 480U, uint32_t(data.blockCount), 32U,
            asc_store_l2_cache_mode::NOTALLOC_CLEAN, 512U, 512U);
        count_ub::Sync<PIPE_MTE3, PIPE_S>();
    }
}

template <class Layout>
__aicore__ inline void SendPayloads(DispatchContext& ctx, __ubuf__ Layout* ub,
                                   const ubx::Workspace& mem) {
    constexpr auto data = Layout::layout_t::kData;
    constexpr uint32_t compactBytes = uint32_t(data.headerPayloadOffset);
    constexpr uint32_t senders = Layout::kNumVecCores / 2U;
    constexpr uint32_t localExperts = Layout::kNumExperts / Layout::kNumRanks;
    static_assert(2ULL * compactBytes + 32U <= ubx::kTokenReserve - 32U,
                  "single/double packet and fixed commit fit one reserved token slot");
    const uint32_t bank = uint32_t(ctx.window_offset / kEpServerDedupWindowBytes);
    const uint32_t ownHost = ctx.view.rank / 16U;
    auto* scratch = Scratch(ub);
    auto* routes = ub->workspace.routes;
    Read(reinterpret_cast<__ubuf__ uint8_t*>(routes), ctx.expert_ids,
         ctx.num_tokens * Layout::kNumTopk * 4U);
    for (uint32_t token = ctx.core.index; token < ctx.num_tokens; token += senders) {
        LoadInput(ctx, ub, token);
        Deliver(ctx, ub, ctx.view.rank, token, ownHost, 0U, false);
    }
    for (uint32_t host = 0U; host < mem.ranks / 16U; ++host) {
        if (host == ownHost) continue;
        for (uint32_t group = 0U; group < 2U; ++group) {
            uint32_t cursor = 0U, ordinal = 0U;
            while (cursor < ctx.num_tokens) {
                const auto pair = ubx::NextPair(routes, cursor, ctx.num_tokens, Layout::kNumTopk,
                                                localExperts, host, group);
                if (!pair.count) break;
                if (ordinal++ % senders != ctx.core.index) continue;
                const uint64_t tx = mem.Pack(bank, ctx.view.rank, host, group, pair.first);
                for (uint32_t i = 0U; i < pair.count; ++i) {
                    LoadInput(ctx, ub, i ? pair.second : pair.first);
                    count_ub::Sync<PIPE_S, PIPE_MTE3>();
                    Write(ctx.view.local_ptr() + tx + uint64_t(i) * compactBytes,
                          ub->buffers.sender.hidden[0], compactBytes);
                }
                const uint32_t bodyBytes = pair.count * compactBytes;
                Flag(scratch, ctx.ubx_epoch);
                Write(ctx.view.local_ptr() + tx + bodyBytes, scratch, 32U);
                Write(ctx.view.local_ptr() + tx + ubx::kTokenReserve - 32U, scratch, 32U);
                const uint32_t peer = ubx::LandingPeer(ctx.view.rank, host, group);
                const uint64_t dst = mem.Landing(bank, ctx.view.rank, host, pair.first);
                Send(ctx, mem, peer, dst, tx, bodyBytes + 32U, scratch);
                // A stable commit address cannot alias old payload when a
                // single packet becomes a double packet or H/dtype changes.
                Send(ctx, mem, peer, dst + ubx::kTokenReserve - 32U,
                     tx + ubx::kTokenReserve - 32U, 32U, scratch);
            }
        }
    }
}

template <class Layout>
__aicore__ inline void Relay(DispatchContext& ctx, __ubuf__ Layout* ub, const ubx::Workspace& mem) {
    constexpr uint32_t receivers = Layout::kNumVecCores / 2U;
    constexpr uint32_t localExperts = Layout::kNumExperts / Layout::kNumRanks;
    constexpr uint32_t compactBytes = uint32_t(Layout::layout_t::kData.headerPayloadOffset);
    const uint32_t bank = uint32_t(ctx.window_offset / kEpServerDedupWindowBytes);
    const uint32_t host = ctx.view.rank / 16U, group = ctx.view.rank % 16U / 8U;
    const uint32_t receiver = ctx.core.index - receivers;
    auto* scratch = Scratch(ub);
    auto* routes = ub->workspace.routes;
    uint32_t owner = 0U;
    for (uint32_t source = 0U; source < mem.ranks; ++source) {
        if (source / 16U == host || source % 8U != ctx.view.rank % 8U) continue;
        if (owner++ % receivers != receiver) continue;
        const uint32_t tokens = LoadRoutes(ctx, ub, mem, source);
        uint32_t cursor = 0U;
        while (cursor < tokens) {
            const auto pair = ubx::NextPair(routes, cursor, tokens, Layout::kNumTopk, localExperts, host, group);
            if (!pair.count) break;
            auto* packet = ctx.view.local_ptr() + mem.Landing(bank, source, host, pair.first);
            Wait(packet + ubx::kTokenReserve - 32U, scratch, ctx.ubx_epoch);
            Wait(packet + uint64_t(pair.count) * compactBytes, scratch, ctx.ubx_epoch);
            for (uint32_t i = 0U; i < pair.count; ++i) {
                Read(ub->buffers.sender.hidden[0], packet + uint64_t(i) * compactBytes, compactBytes);
                Deliver(ctx, ub, source, i ? pair.second : pair.first, host, group, true);
            }
        }
    }
}

template <class Layout>
__aicore__ inline void Run(DispatchContext& ctx, __ubuf__ Layout* ub) {
    static_assert(Layout::kNumMaxTokensPerRank <= ubx::kMaxTokens && Layout::kNumTopk <= ubx::kMaxTopk,
                  "UBX reservation covers the LL admission bounds");
    const ubx::Workspace mem(ctx.view.num_ranks, ctx.core.count);
    constexpr uint32_t senders = Layout::kNumVecCores / 2U;
    auto* scratch = Scratch(ub);
    Read(scratch, ctx.view.local_ptr() + uint64_t(ctx.core.index) * 512U + ubx::kEpochOffset, 32U);
    ctx.ubx_epoch = ubx::NextEpoch(reinterpret_cast<__ubuf__ uint32_t*>(scratch)[0U]);

    ctx.profile->Mark<4>(); ctx.profile->Mark<5>(); ctx.profile->Mark<6>();
    ctx.profile->Mark<7>();
    if (ctx.core.index < senders) {
        ctx.profile->Mark<8>();
        PublishRoutes(ctx, ub, mem);
    }
    Join(ctx, mem, 0U, scratch);

    if (ctx.core.index < senders) {
        SendPayloads(ctx, ub, mem);
        ctx.profile->Mark<9>();
    } else {
        ctx.profile->Mark<10>();
        PlanCounts(ctx, ub, mem);
        ctx.profile->Mark<16>(); ctx.profile->Mark<17>();
        ctx.profile->Mark<18>();
        Relay(ctx, ub, mem);
        ReceiverPhaseState receiver;
        RecvStage<Layout>(ctx, ub, receiver);
        ctx.profile->Mark<19>();
    }
    ctx.profile->Mark<20>();
    asc_sync_pipe(PIPE_ALL);
    Join(ctx, mem, 1U, scratch);
    // Initial version deliberately skips zero without a wrap-time buffer clear.
    Flag(scratch, ctx.ubx_epoch);
    Write(ctx.view.local_ptr() + uint64_t(ctx.core.index) * 512U + ubx::kEpochOffset, scratch, 32U);
    ctx.profile->Mark<21>();
}
}  // namespace deep_ep::ubx_dispatch
