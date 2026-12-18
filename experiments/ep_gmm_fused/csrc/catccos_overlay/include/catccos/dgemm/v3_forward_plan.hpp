// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once
#if defined(DEEPEP_EP_GMM_V3)

#include <cstdint>
#ifndef CATLASS_HOST_DEVICE
#include "catlass/catlass.hpp"
#endif

namespace Catccos::DGemm {

// Private V3 route. Every source contributes 74 rows to global experts
// [0,128), then 73 to the remaining experts. The caller checks the full
// routing matrix before selecting this protocol collectively.
struct V3ForwardPlan {
    uint32_t ranks, rank, experts;
    static constexpr uint32_t kHead = 4;
    static constexpr uint32_t kNode = 8;
    static constexpr uint32_t kCores = 32;

    CATLASS_HOST_DEVICE static uint32_t Prefix(uint32_t globalExpert)
    {
        return 73U * globalExpert + (globalExpert < 128U ? globalExpert : 128U);
    }
    CATLASS_HOST_DEVICE uint32_t P(uint32_t dest, uint32_t e) const
    {
        return Prefix(dest * experts + e) - Prefix(dest * experts);
    }
    CATLASS_HOST_DEVICE uint32_t OutputRows() const { return ranks * P(rank, experts); }
    CATLASS_HOST_DEVICE uint32_t Batches() const { return kHead + (experts - kHead + 1U) / 2U; }
    CATLASS_HOST_DEVICE uint32_t At(uint32_t b) const
    {
        // G7 ends with a single E6 after the E4/E5 pair.
        const uint32_t e = b <= kHead ? b : kHead + (b - kHead) * 2U;
        return e < experts ? e : experts;
    }
    CATLASS_HOST_DEVICE uint32_t Releases() const { return Batches() + 1U; }
    CATLASS_HOST_DEVICE bool Supported(uint32_t m, uint32_t k, uint32_t n, uint32_t width,
                                       uint32_t cores, uint32_t vectors, uint64_t bytes) const
    {
        if (!((ranks == 64 && experts == 14) || (ranks == 128 && experts == 7)) ||
            rank >= ranks || m != 65536 || k != 3584 || (n != 3072 && n != 6144) ||
            width != kNode || cores != kCores || vectors != 2U * kCores) return false;
        // All ranks use the same bound even if they receive fewer rows.
        return uint64_t(ranks) * P(0, experts) * k * 2ULL <= bytes && Releases() * 32U <= 4096U;
    }
    CATLASS_HOST_DEVICE static uint32_t Sequence(uint32_t batch, uint32_t group)
    {
        return batch == 0 ? group : batch + 1U;
    }
    CATLASS_HOST_DEVICE uint32_t SignalIndex(uint32_t batch, uint32_t dest) const
    {
        return Sequence(batch, batch == 0 && rank / kNode != dest / kNode ? 1U : 0U);
    }
    CATLASS_HOST_DEVICE uint32_t Expected(uint32_t seq) const
    {
        // One notification covers all four local segments. Remote segments
        // arrive separately. Every later batch includes all sources.
        return seq == 0 ? kNode : (seq <= kHead ? ranks - kNode : ranks);
    }
    CATLASS_HOST_DEVICE bool Fence(uint32_t seq) const
    {
        return (seq + 1U) % 8U == 0 && seq + 1U < Releases();
    }
    CATLASS_HOST_DEVICE uint32_t Address(uint32_t dest, uint32_t src, uint32_t b, uint32_t e) const
    {
        const uint32_t begin = P(dest, At(b));
        const uint32_t width = P(dest, At(b + 1U)) - begin;
        return ranks * begin + src * width + (P(dest, e) - begin);
    }
    CATLASS_HOST_DEVICE uint32_t PerSource(uint32_t e) const { return P(rank, e + 1U) - P(rank, e); }
    CATLASS_HOST_DEVICE uint32_t Frontier(uint32_t e, uint32_t tile) const
    {
        return e < kHead ? kNode * PerSource(e) / tile * tile : 0U;
    }

    // Rotate only the first four experts to consume local sources first.
    // Scatter each result back into canonical expert/source order.
    template <class Span>
    CATLASS_HOST_DEVICE uint32_t Map(Span* spans, uint32_t b, uint32_t e, uint32_t first, uint32_t rows) const
    {
        const uint32_t r = PerSource(e);
        const uint32_t origin = b < kHead ? rank / kNode * kNode : 0U;
        const uint32_t base = ranks * P(rank, e);
        const uint32_t step = P(rank, At(b + 1U)) - P(rank, At(b));
        const uint32_t start = Address(rank, 0, b, e);
        uint32_t count = 0;
        while (rows != 0) {
            const uint32_t src = (origin + first / r) % ranks;
            const uint32_t offset = first % r;
            const uint32_t extent = step == r ? (ranks - src) * r - offset : r - offset;
            const uint32_t take = rows < extent ? rows : extent;
            spans[count++] = {take, start + src * step + offset, base + src * r + offset};
            first += take;
            rows -= take;
        }
        return count;
    }
};

// D ownership: one AIV0 per local destination, including the MTE self
// copy. All 32 AIV1s own disjoint sets of cross-node QP pairs.
struct V3ForwardLane {
    uint32_t rank, first, count;
    bool cross;

    CATLASS_HOST_DEVICE V3ForwardLane(const V3ForwardPlan& plan, uint32_t core, uint32_t sub)
        : rank(plan.rank), first(0), count(0), cross(sub == 1)
    {
        constexpr uint32_t cores = V3ForwardPlan::kCores, width = V3ForwardPlan::kNode;
        if (core >= cores || sub > 1U) return;
        if (cross) {
            first = width + core;
            count = 1U + (plan.ranks - first - 1U) / cores;
            return;
        }
        const uint32_t self = rank % cores;
        if (core == self) {
            first = rank;
            count = 1;
        } else if (core != 0) {
            const uint32_t slot = core - 1U - (self != 0 && core > self);
            if (slot < width - 1U) {
                const uint32_t local = rank / width * width + slot;
                first = local + (local >= rank);
                count = 1;
            }
        }
    }
    CATLASS_HOST_DEVICE uint32_t Peer(uint32_t i) const
    {
        return cross ? rank ^ (first + i * V3ForwardPlan::kCores) : first;
    }
};

struct V3TileCursor {
    uint32_t row, column, rowsStep, columnsStep, nTiles;
    CATLASS_HOST_DEVICE V3TileCursor(uint32_t task, uint32_t cores, uint32_t n)
        : row(task / n), column(task % n), rowsStep(cores / n), columnsStep(cores % n), nTiles(n) {}
    CATLASS_HOST_DEVICE void Next()
    {
        column += columnsStep;
        row += rowsStep;
        if (column >= nTiles) {
            column -= nTiles;
            ++row;
        }
    }
};
}  // namespace Catccos::DGemm
#endif  // DEEPEP_EP_GMM_V3
