/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See csrc/catccos_overlay/LICENSE.
 */
#pragma once

namespace deepep::ep_gmm_fused {

// For a given peer, place complete expert slices in order. If a slice does
// not fit the current tail, begin a new round; split only slices larger than
// a full round. Empty experts never advance the round. Keeping count and free
// rows separately avoids padding a uint32_t total beyond the real row count.
struct PeerRowRounds {
    CATLASS_DEVICE static bool Enabled(uint32_t unit)
    {
        return unit == 1U;
    }

    CATLASS_DEVICE static uint32_t Unit(bool aggregate, uint32_t rows, uint32_t block)
    {
        // Always count valid rows in the large-EP aggregate path. A
        // destination may own fewer storage rows than a compute block.
        (void)rows;
        return aggregate ? 1U : block;
    }

    CATLASS_DEVICE static void Append(uint32_t rows, uint32_t capacity, uint32_t& rounds, uint32_t& freeRows)
    {
        if (rows <= freeRows) {
            freeRows -= rows;
        } else if (rows <= capacity) {
            ++rounds;
            freeRows = capacity - rows;
        } else {
            const uint32_t full = (rows - 1U) / capacity;
            rounds += full + 1U;
            freeRows = capacity - (rows - full * capacity);
        }
    }
};

}  // namespace deepep::ep_gmm_fused
