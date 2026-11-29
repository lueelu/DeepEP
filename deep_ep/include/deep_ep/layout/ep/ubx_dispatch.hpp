// Copyright (c) 2026, Lu Lu
// UBX dual-landing dispatch: shared Host/device allocation and routing arithmetic.
// Algorithm source: TileXR dispatch-release (443c0696), sender_plan/vector_packet_shape.
#pragma once

#include <cstdint>

#include <deep_ep/common/compiled.hpp>

namespace deep_ep::ubx {
constexpr uint32_t kRanksPerHost = 16U;
constexpr uint32_t kPayloadGroupRanks = 8U;
constexpr uint32_t kMaxTokens = 256U;
constexpr uint32_t kMaxTopk = 32U;
constexpr uint32_t kMaxCores = 64U;
constexpr uint64_t kTokenReserve = 256ULL * 1024U;
constexpr uint64_t kAlignment = 2ULL * 1024U * 1024U;
constexpr uint64_t kOriginalBytes = 8ULL << 30U;
constexpr uint64_t kRouteStride = 33ULL * 1024U;
constexpr uint64_t kFlagBytes = 32U;
constexpr uint64_t kRouteFlag = kRouteStride - kFlagBytes;
constexpr uint64_t kRouteData = 32U;
constexpr uint64_t kEpochOffset = 32U;
__aicore__ constexpr uint64_t Align(uint64_t n, uint64_t alignment = kAlignment) {
    return (n + alignment - 1U) / alignment * alignment;
}
__aicore__ constexpr uint32_t NextEpoch(uint32_t previous) {
    return previous == UINT32_MAX ? 1U : previous + 1U;
}
__aicore__ constexpr uint32_t LandingPeer(uint32_t source, uint32_t host, uint32_t group) {
    return host * kRanksPerHost + group * kPayloadGroupRanks + source % kPayloadGroupRanks;
}
__aicore__ constexpr uint32_t RoutePeer(uint32_t source, uint32_t host, uint32_t replica) {
    return host * kRanksPerHost + replica * 4U + source % 4U;
}
__aicore__ constexpr uint32_t OtherHost(uint32_t host, uint32_t own) {
    return host < own ? host : host - 1U;
}

// Extra space belongs to the original SHMEM allocation. Original window/staging
// offsets never change; full-round packets are not recycled within a dispatch.
struct Workspace {
    uint32_t ranks, cores;
    uint64_t pack, landing, routes, controls;
    uint64_t packetBankBytes, routeBankBytes, controlPhaseBytes, bytes;

    __aicore__ constexpr Workspace(uint32_t p, uint32_t c) : ranks(p), cores(c), pack(0), landing(0), routes(0),
        controls(0), packetBankBytes(0), routeBankBytes(0), controlPhaseBytes(0), bytes(0) {
        const uint32_t remoteHosts = p > kRanksPerHost ? p / kRanksPerHost - 1U : 0U;
        const uint64_t oldStage = remoteHosts ? Align(uint64_t(c) * 128U * 1024U) : 0U;
        pack = kOriginalBytes + kAlignment + oldStage;
        packetBankBytes = Align(uint64_t(remoteHosts) * 2U * kMaxTokens * kTokenReserve);
        landing = pack + 2U * packetBankBytes;
        routes = landing + 2U * packetBankBytes;
        routeBankBytes = Align(uint64_t(p + c) * kRouteStride);
        controls = routes + 2U * routeBankBytes;
        // Per core arrival, per peer arrival, local release, registered publish source.
        controlPhaseBytes = Align(uint64_t(c + p + 2U) * 512U, 512U);
        bytes = Align(controls + 4U * controlPhaseBytes);
    }
    __aicore__ constexpr uint64_t Pack(uint32_t bank, uint32_t source, uint32_t host,
                            uint32_t group, uint32_t firstToken) const {
        return pack + bank * packetBankBytes +
            (uint64_t(OtherHost(host, source / 16U)) * 2U + group) * kMaxTokens * kTokenReserve +
            uint64_t(firstToken) * kTokenReserve;
    }
    __aicore__ constexpr uint64_t Landing(uint32_t bank, uint32_t source, uint32_t destinationHost,
                               uint32_t firstToken) const {
        const uint32_t lane = source % 16U / 8U;
        return landing + bank * packetBankBytes +
            (uint64_t(OtherHost(source / 16U, destinationHost)) * 2U + lane) * kMaxTokens * kTokenReserve +
            uint64_t(firstToken) * kTokenReserve;
    }
    __aicore__ constexpr uint64_t Route(uint32_t bank, uint32_t source) const {
        return routes + bank * routeBankBytes + uint64_t(source) * kRouteStride;
    }
    __aicore__ constexpr uint64_t RouteTx(uint32_t bank, uint32_t core) const {
        return Route(bank, ranks + core);
    }
    // Only sender cores publish routes. Receiver RouteTx slots hold the local
    // source-count matrix and epoch flags; they never carry RDMA Count frames.
    __aicore__ constexpr uint64_t PlanCount(uint32_t bank, uint32_t source, uint32_t localExperts) const {
        return RouteTx(bank, cores / 2U) + kRouteData + uint64_t(source) * Align(localExperts * 4U, 32U);
    }
    __aicore__ constexpr uint64_t PlanCountsReady(uint32_t bank, uint32_t receiver) const {
        return RouteTx(bank, cores / 2U + receiver) + kRouteFlag;
    }
    __aicore__ constexpr uint64_t PlanPrefixReady(uint32_t bank) const {
        return RouteTx(bank, cores / 2U);
    }
    __aicore__ constexpr uint64_t Control(uint32_t epoch, uint32_t phase, uint32_t record) const {
        return controls + ((epoch % 2U) * 2U + phase) * controlPhaseBytes + uint64_t(record) * 512U;
    }
};

// UBX receiver planning: derive this destination's histogram from one source's
// replicated route table, including all top-k entries rather than packed pairs.
template <class Routes, class Counts>
__aicore__ inline void CountSource(const Routes& routes, uint32_t tokens, uint32_t topk,
                                  uint32_t rank, uint32_t localExperts, Counts counts) {
    for (uint32_t e = 0U; e < localExperts; ++e) counts[e] = 0U;
    const uint32_t first = rank * localExperts;
    for (uint32_t i = 0U; i < tokens * topk; ++i) {
        const uint32_t expert = uint32_t(routes[i]);
        if (expert >= first && expert - first < localExperts) ++counts[expert - first];
    }
}

// Convert the expert-major/source-minor histogram to the original LL output
// contract: inclusive global prefix plus non-cumulative int64 expert totals.
template <class Counts, class Totals>
__aicore__ inline void BuildPrefix(Counts counts, Totals totals, uint32_t ranks, uint32_t localExperts) {
    uint32_t rows = 0U;
    for (uint32_t expert = 0U; expert < localExperts; ++expert) {
        const uint32_t begin = rows;
        for (uint32_t source = 0U; source < ranks; ++source) {
            const uint32_t index = expert * ranks + source;
            rows += counts[index];
            counts[index] = rows;
        }
        totals[expert] = int64_t(rows - begin);
    }
}

// Pair adjacent source tokens in each contiguous hit run, as in TileXR. A miss
// ends a run; packets never join tokens across a hole in the hit mask.
struct Pair { uint32_t first, second, count; };
template <class Routes>
__aicore__ inline bool Hits(const Routes& routes, uint32_t token, uint32_t topk,
                 uint32_t localExperts, uint32_t host, uint32_t group) {
    for (uint32_t k = 0; k < topk; ++k) {
        const uint32_t rank = uint32_t(routes[token * topk + k]) / localExperts;
        if (rank / 16U == host && rank % 16U / 8U == group) return true;
    }
    return false;
}
template <class Routes>
__aicore__ inline Pair NextPair(const Routes& routes, uint32_t& cursor, uint32_t tokens,
                     uint32_t topk, uint32_t localExperts, uint32_t host, uint32_t group) {
    while (cursor < tokens && !Hits(routes, cursor, topk, localExperts, host, group)) ++cursor;
    if (cursor == tokens) return {0U, 0U, 0U};
    Pair pair{cursor++, 0U, 1U};
    if (cursor < tokens && Hits(routes, cursor, topk, localExperts, host, group)) {
        pair.second = cursor++;
        pair.count = 2U;
    }
    return pair;
}
}  // namespace deep_ep::ubx
