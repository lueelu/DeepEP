/* Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#pragma once

#include <cstdint>
#include "catlass/catlass.hpp"
#include "catccos/comm/tile/udma_striped_peer.hpp"

namespace deepep::ep_gmm_fused::LargeEpPipeline {

// The stage completion credit must follow both explicit QPs and local MTE work.
struct CompleteTerminalGet {
    __gm__ int32_t* complete;

    CATLASS_DEVICE void operator()(uint32_t peer) const
    {
        Catccos::Comm::Tile::FinishStripedPeer(peer);
        aclshmemx_mte_quiet();
        aclshmemx_signal_op(complete, 1, ACLSHMEM_SIGNAL_ADD, peer);
    }
};

// One AIV owns all queues in its peer list. A terminal GET may remain in flight
// only while that same AIV tries the next cross-node peer. There is at most one
// deferred completion; a second posted peer retires it before any third post.
class TerminalGetPair {
public:
    CATLASS_DEVICE explicit TerminalGetPair(uint32_t peerLimit)
        : pendingPeer_(peerLimit), peerLimit_(peerLimit)
    {
    }

    CATLASS_DEVICE bool HasPending() const { return pendingPeer_ != peerLimit_; }

    CATLASS_DEVICE int32_t ReadinessTarget(uint32_t active, int32_t wanted) const
    {
        // A producer may need our pending ACK to reuse a stage. Never block on
        // another producer while withholding it, even if only one cursor remains.
        return active == 1 && !HasPending() ? wanted : 0;
    }

    template <class Complete>
    CATLASS_DEVICE void Drain(Complete const& complete)
    {
        if (HasPending()) {
            complete(pendingPeer_);
            pendingPeer_ = peerLimit_;
        }
    }

    // Called only after a nonempty cross-node GET has been posted. true means
    // its cursor is terminal and its sole ACK has moved to Drain().
    template <class Complete>
    CATLASS_DEVICE bool AfterPost(uint32_t peer, bool terminal, bool nextCrossPeerHasInput,
                                 Complete const& complete)
    {
        if (HasPending()) {
            Drain(complete);
        } else if (terminal && nextCrossPeerHasInput) {
            pendingPeer_ = peer;
            return true;
        }
        return false;
    }

private:
    uint32_t pendingPeer_;
    uint32_t peerLimit_;
};

}  // namespace deepep::ep_gmm_fused::LargeEpPipeline
