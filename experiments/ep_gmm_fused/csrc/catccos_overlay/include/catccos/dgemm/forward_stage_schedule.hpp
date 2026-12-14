/* Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#ifndef CATCCOS_DGEMM_FORWARD_STAGE_SCHEDULE_HPP
#define CATCCOS_DGEMM_FORWARD_STAGE_SCHEDULE_HPP

#include <cstdint>
#include "catlass/catlass.hpp"

namespace Catccos::DGemm {

// Physical slot capacity is unchanged. Only the first logical transfer may be
// shorter; AIC, AIV, counters and source remapping must share this window.
struct ForwardStageWindow {
    uint32_t slotRows;
    uint32_t firstRows;

    CATLASS_HOST_DEVICE ForwardStageWindow(uint32_t slot, uint32_t first = 0)
        : slotRows(slot), firstRows(first == 0 ? slot : first) {}

    CATLASS_HOST_DEVICE uint32_t Start(uint32_t round) const
    {
        return round == 0 ? 0 : firstRows + (round - 1) * slotRows;
    }
    CATLASS_HOST_DEVICE uint32_t Rows(uint32_t round) const
    {
        return round == 0 ? firstRows : slotRows;
    }
    CATLASS_HOST_DEVICE uint32_t Count(uint32_t total) const
    {
        return total == 0 ? 0 : (total <= firstRows ? 1 : 2 + (total - firstRows - 1) / slotRows);
    }
};

// Keep the V006 combination bounded: a half-tile startup plus a slot-1
// prepost, only for two-slot, one-M-tile stages. Other geometries keep their
// original windows. Export has a second reader and is excluded by the caller.
CATLASS_HOST_DEVICE inline uint32_t ForwardFirstStageRows(
    uint32_t slotRows, uint32_t tileRows, uint32_t stages, bool enabled)
{
    const uint32_t half = slotRows / 2;
    return enabled && stages == 2 && slotRows == tileRows && half >= 16 && half % 16 == 0
               ? half : slotRows;
}

// Sequential expert fragments for one source rank. The tables remain in GM;
// only this 16-byte cursor stays local. Clear the previous active entries before
// publishing the next fragments, so consumers never see stale token counts.
struct ForwardActiveCursor {
    uint32_t expert{0};
    uint32_t consumed{0};
    uint32_t previousBegin{0};
    uint32_t previousEnd{0};

    template <class Sink>
    CATLASS_DEVICE void Update(Sink& sink, uint32_t experts, uint32_t rows)
    {
        for (uint32_t e = previousBegin; e < previousEnd; ++e) sink.Clear(e);
        previousBegin = expert;
        uint32_t offset = 0;
        while (expert < experts && offset < rows) {
            const uint32_t count = sink.Count(expert);
            if (consumed == count) {
                ++expert;
                consumed = 0;
                continue;
            }
            const uint32_t available = count - consumed;
            const uint32_t remaining = rows - offset;
            const uint32_t take = available < remaining ? available : remaining;
            sink.Emit(expert, consumed, offset, take);
            consumed += take;
            offset += take;
            if (consumed == count) {
                ++expert;
                consumed = 0;
            }
        }
        previousEnd = expert + (consumed != 0);
    }
};

}  // namespace Catccos::DGemm
#endif
