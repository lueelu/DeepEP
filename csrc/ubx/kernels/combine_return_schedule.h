// Copyright (c) 2026, Lu Lu

#pragma once
#include <ubx/kernels/ep_server_order.h>
#include <ubx/kernels/ll_group_policy.h>

namespace UbxCombine {
#if defined(__CCE__) && defined(__CCE_IS_AICORE__)
#define COMBINE_RETURN_INLINE __aicore__ inline
#else
#define COMBINE_RETURN_INLINE inline
#endif
// Preserve the tested half-order traversal and per-core task ownership.
template <uint32_t Group>
COMBINE_RETURN_INLINE uint32_t CombineReturnServer(uint32_t servers, uint32_t own, uint32_t ordinal)
{
    return EpServerOrder::ServerDedupHalfOrder(servers, own, ordinal);
}

template <uint32_t Group, bool RemoteFirst>
COMBINE_RETURN_INLINE uint32_t CombineDirectServer(uint32_t servers, uint32_t own, uint32_t visit)
{
    if constexpr (RemoteFirst) {
        const uint32_t split = servers / 2U;
        const uint32_t ownLength = own < split ? split : servers - split;
        const uint32_t ownStep = (ownLength - 1U) * (servers >= 16U ? 2U : 1U);
        visit = visit + 1U == servers ? ownStep : visit + uint32_t(visit >= ownStep);
    }
    return CombineReturnServer<Group>(servers, own, visit);
}

// Single-host hierarchical PUT. Leave the existing multi-host order intact.
COMBINE_RETURN_INLINE constexpr bool CombineSplitLocal(uint32_t group, uint32_t world, bool dedup)
{
    return group == 4U && world == 16U && dedup;
}

// Keep the original burst boundary for the overlapped DIRECT scan. Only a
// complete queue that fits one burst can release the extra FM packet lanes.
COMBINE_RETURN_INLINE constexpr uint32_t CombineMemberRing(uint32_t active, uint32_t owned, bool whole)
{
    return whole && owned == active && active > 2U ? 2U : active;
}

COMBINE_RETURN_INLINE constexpr uint32_t CombineFmCores(uint32_t senders)
{
    return senders - senders / 4U;
}

COMBINE_RETURN_INLINE uint32_t CombineLocalDirectGroup(uint32_t own, uint32_t visit, bool clos)
{
    // In the four-group half order, step 1 is always the local group.
    return clos ? CombineReturnServer<4U>(4U, own, visit + uint32_t(visit >= 1U)) : own;
}

COMBINE_RETURN_INLINE constexpr uint32_t CombineLocalFinalIndex(uint32_t core, uint32_t senders, uint32_t receivers)
{
    // Reducers in reverse physical order, followed by the Clos senders.
    return core >= senders ? senders + receivers - 1U - core
                           : receivers + core - CombineFmCores(senders);
}

#undef COMBINE_RETURN_INLINE
}  // namespace UbxCombine
