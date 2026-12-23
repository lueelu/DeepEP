/* Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#pragma once

#include <cstdint>
#include "catlass/catlass.hpp"

namespace deepep::ep_gmm_fused::LargeEpPipeline {

// Private to one AIC and one contiguous expert run. Keep the first peer of
// the previous tile, since different column tiles can share its row range.
struct PeerOutputCursor {
    uint32_t peer;
    uint32_t offset;

    template <class Run>
    CATLASS_HOST_DEVICE PeerOutputCursor(const Run& run, bool descending)
        : peer(descending ? run.end : run.begin), offset(descending ? run.rows : 0U)
    {
    }

    template <bool Direct, class Run, class Cache>
    CATLASS_HOST_DEVICE void Seek(const Run& run, const Cache& cache, uint32_t row)
    {
        // Only a full run with verified equal positive peer lengths has a
        // nonzero stride. Keep each peer's actual offset within the stage.
        if constexpr (Direct) {
            if (run.uniformRows != 0U) {
                const uint32_t skip = row / run.uniformRows;
                peer = run.begin + skip;
                offset = skip * run.uniformRows;
                return;
            }
        }
        // The early high-rank half of the last chunk visits tiles backwards.
        // Empty peers consume no row but advance the peer index in either direction.
        while (offset > row && peer > run.begin) {
            --peer;
            offset -= cache.tokens[peer];
        }
        while (peer < run.end && row - offset >= cache.tokens[peer]) {
            offset += cache.tokens[peer];
            ++peer;
        }
    }
};

}  // namespace deepep::ep_gmm_fused::LargeEpPipeline
