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

// A shared, route-derived bound is computed once while preparing the input.
// Never infer a collective geometry from per-rank token totals. Capacity is
// expressed in physical BF16 rows, independently of GEMM M0 and the G ring.
struct ForwardResident {
    uint32_t ranks{0}, groups{0}, width{0}, peak{0}, depth{0};
    uint32_t head{0}, batch{1}, quotient{0}, residue{0};

    CATLASS_HOST_DEVICE bool Enabled() const { return depth != 0; }
    CATLASS_HOST_DEVICE bool Full() const { return depth != 0 && depth == groups; }
    CATLASS_HOST_DEVICE bool Closed() const { return quotient != 0; }
    CATLASS_HOST_DEVICE uint32_t Prefix(uint32_t e) const
    {
        return quotient * e + (e < residue ? e : residue);
    }

    // Only the large, non-export, packed-K path receives a plan. Cold or
    // unsupported routes keep the existing segmented, generation-safe kernel.
    CATLASS_HOST_DEVICE static ForwardResident Make(
        uint32_t ranks, uint32_t groups, uint32_t width, uint32_t m, uint32_t k,
        uint32_t peak, bool canonical, uint64_t bytes, uint32_t stages,
        uint32_t stageRows, bool canPreview)
    {
        ForwardResident p{};
        if (ranks <= width || !width || ranks % width || groups < 2 || !k || k % 16 ||
            !peak || peak > m || peak > stageRows || stages < 2) return p;
        const uint64_t rows = bytes / (2ULL * k);
        const uint64_t fit = rows / ranks / peak;
        if (fit < 2) return p;
        p.depth = fit < groups ? static_cast<uint32_t>(fit) : groups;
        if (uint64_t(p.depth) * ranks * peak > 0x7fffffffULL) return ForwardResident{};
        p.ranks = ranks;
        p.groups = groups;
        p.width = width;
        p.peak = peak;
        // The first cohort can be sent as a single local stripe even as
        // remote peers send its experts singly. The remaining batches are
        // pairs when the candidate's transfer budget covers the pair.
        const uint32_t requested = stages == 2 ? 0U : (stages == 3 ? 2U : 4U);
        if (canPreview) p.head = requested < groups ? requested : groups;
        if (!p.Full() && p.head > 1) p.head = 1;
        if (p.Full() && stageRows / peak >= 2) p.batch = 2;
        if (canonical) {
            const uint32_t total = ranks * groups;
            p.quotient = m / total;
            p.residue = m % total;
            if (p.quotient + uint32_t(p.residue != 0) > peak) return ForwardResident{};
        }
        return p;
    }

    CATLASS_HOST_DEVICE uint32_t MaxRows() const
    {
        return peak * (head > batch ? head : batch);
    }

    CATLASS_HOST_DEVICE uint32_t Rounds() const
    {
        return head + (groups - head + batch - 1) / batch;
    }
    CATLASS_HOST_DEVICE uint32_t First(uint32_t round) const
    {
        return round < head ? round : head + (round - head) * batch;
    }
    CATLASS_HOST_DEVICE uint32_t Last(uint32_t round) const
    {
        const uint32_t end = First(round + 1);
        return end < groups ? end : groups;
    }
    CATLASS_HOST_DEVICE bool Local(uint32_t src, uint32_t dest) const
    {
        return src / width == dest / width;
    }
    CATLASS_HOST_DEVICE uint32_t Slot(uint32_t round) const
    {
        return Full() ? First(round) : round % depth;
    }
    CATLASS_HOST_DEVICE uint32_t Stride(uint32_t round) const
    {
        return peak * (round < head ? head : Last(round) - First(round));
    }
    // 'before' is the true row prefix *inside* this batch or head stripe.
    // Every source gets the same bound; actual rows can be uneven or absent.
    CATLASS_HOST_DEVICE uint32_t Address(uint32_t src, uint32_t round, uint32_t before) const
    {
        const uint32_t slot = round < head ? 0 : Slot(round);
        return slot * ranks * peak + src * Stride(round) + before;
    }


    // Packing relies on validated global canonical counts. Keep the old
    // batch base and capacity. Only the distance between peers changes.
    CATLASS_HOST_DEVICE bool PackForward(uint32_t n, uint32_t k) const
    {
        return Closed() && batch == 1 && n <= k;
    }
    CATLASS_HOST_DEVICE uint32_t PackedSingle(uint32_t round, uint32_t src, uint32_t rows) const
    {
        return Slot(round) * ranks * peak + src * rows;
    }

    // The first stripe reserves head * peak rows for each peer. Place
    // remote peers in expert order first. Local peers keep a single MTE
    // stripe per source at the end. Both regions retain the original cap.
    CATLASS_HOST_DEVICE uint32_t PackedRemote(uint32_t round, uint32_t ordinal, uint32_t rows) const
    {
        return round * (ranks - width) * peak + ordinal * rows;
    }
    CATLASS_HOST_DEVICE uint32_t PackedLocal(uint32_t lane, uint32_t before) const
    {
        return ((ranks - width) + lane) * head * peak + before;
    }


    static constexpr uint32_t PreviewLead = 2U;
    static constexpr uint32_t PreviewLimit = 4U;
    static constexpr uint32_t PreviewPitch = 8U;  // int32 words per counter line
    static_assert((PreviewLimit + 2U) * PreviewPitch * sizeof(int32_t) <= 4096U,
                  "preview counters must fit the symmetric control tail");

    CATLASS_HOST_DEVICE bool CanSegment(uint32_t n, uint32_t k, uint32_t tile) const
    {
        return Full() && head != 0 && width > 1U && PackForward(n, k) &&
               tile != 0 && uint64_t(width) * quotient >= tile;
    }

    CATLASS_HOST_DEVICE void PlanSegments(uint32_t n, uint32_t k, uint32_t tile, uint32_t stages)
    {
        if (!CanSegment(n, k, tile) || stages < 2) return;
        // The existing LOCAL_FLAG is separate from steady-state flags. Keep
        // at most four releases, including when the producer outruns the AIC.
        const uint32_t limit = stages < PreviewLimit ? stages : PreviewLimit;
        const uint32_t wanted = PreviewLead + (limit - 1U) * 2U;
        head = wanted < depth ? wanted : depth;
    }

    CATLASS_HOST_DEVICE uint32_t PreviewCount(bool early, uint32_t n, uint32_t k, uint32_t tile) const
    {
        if (!early) return 0U;
        if (!CanSegment(n, k, tile) || head <= PreviewLead) return 1U;
        return 1U + (head - PreviewLead + 1U) / 2U;
    }
    CATLASS_HOST_DEVICE uint32_t PreviewBegin(uint32_t phase) const
    {
        if (!phase) return 0U;
        const uint32_t begin = PreviewLead + (phase - 1U) * 2U;
        // Move one expert's worth of work from the first release to the
        // last. Only shift interior boundaries of a complete release set.
        // PreviewEnd still clamps the last boundary to the actual stripe.
        constexpr uint32_t shorter = PreviewLead + (PreviewLimit - 2U) * 2U;
        return begin - uint32_t(head > shorter && phase < PreviewLimit);
    }
    CATLASS_HOST_DEVICE uint32_t PreviewEnd(uint32_t phase) const
    {
        const uint32_t end = PreviewBegin(phase + 1U);
        return end < head ? end : head;
    }

    // Eight outstanding releases use at most four increments per local
    // hardware flag. A partial ring retires before that bound if required.
    CATLASS_HOST_DEVICE uint32_t Lag(uint32_t fallback) const
    {
        if (!Enabled()) return fallback;
        return Full() || depth > 8 ? 8U : depth;
    }

    CATLASS_HOST_DEVICE uint32_t PostCredit(uint32_t round, uint32_t slots, uint32_t flags) const
    {
        if (Full()) return 0;
        const uint32_t physical = Enabled() ? depth : slots;
        return round < physical ? 0U : round - physical + Lag(flags) + 1;
    }
};

// G experiments change neither the physical slot pitch nor its generation.
// A receiver may choose arithmetic addressing locally. A cut, in contrast,
// depends only on one directed edge's counts and the shared slot capacity.
struct ForwardGPolicy {
    static constexpr bool Whole = true;
    static constexpr bool TailPost = true;
    static constexpr bool AdaptiveHead = false;
    static constexpr bool Spread = true;
    static constexpr bool Continuous = true;

    CATLASS_HOST_DEVICE static bool Defer(uint32_t used, uint32_t n, uint32_t pitch)
    {
        return used != 0 && n <= pitch && n > pitch - used;
    }

    // The synthetic gaps at the end of a batch are never copied. Use 64-bit
    // offsets even when the unpadded source fits in uint32.
    CATLASS_HOST_DEVICE static uint64_t Place(uint64_t end, uint32_t n, uint32_t pitch)
    {
        const uint32_t used = static_cast<uint32_t>(end % pitch);
        return Defer(used, n, pitch) ? end + pitch - used : end;
    }

    CATLASS_HOST_DEVICE static uint32_t Rounds(uint64_t end, uint32_t pitch)
    {
        return end ? static_cast<uint32_t>(1 + (end - 1) / pitch) : 0;
    }

    CATLASS_HOST_DEVICE static bool PreviewWave(uint32_t rows, uint32_t width, uint32_t tile,
                                                uint32_t nTiles, uint32_t cores)
    {
        return uint64_t(rows) * width / tile * nTiles >= cores;
    }
};

// The communication path needs one cursor per peer, independent of expert
// count or number of rounds. A prepost and its real send share the same cut.
struct ForwardBatchCursor {
    uint32_t expert{0}, consumed{0};

    template <bool Send, class Shape>
    CATLASS_DEVICE uint32_t Next(const Shape& shape, uint32_t peer, uint32_t pitch)
    {
        uint32_t used = 0;
        while (used < pitch && expert < shape.localExpertNum()) {
            const uint32_t n = Send ? shape.localTokensPerExpert(peer, expert)
                                    : shape.globalTokensPerLocalExpert(peer, expert);
            const uint32_t left = n - consumed;
            if (ForwardGPolicy::Defer(used, left, pitch)) break;
            const uint32_t take = left < pitch - used ? left : pitch - used;
            used += take;
            if (take == left) {
                ++expert;
                consumed = 0;
            } else {
                consumed += take;
            }
        }
        return used;
    }
};

struct ForwardTxCursor {
    ForwardBatchCursor edge;
    uint32_t next{0}, offset{0}, rows{0};

    template <class Shape>
    CATLASS_DEVICE void Seek(const Shape& shape, uint32_t peer, uint32_t pitch, uint32_t round)
    {
        // Production sends move monotonically. Seeking back is also safe
        // for an optional probe of a different round.
        if (next > round + 1) {
            next = offset = rows = edge.expert = edge.consumed = 0;
        }
        while (next <= round) {
            offset += rows;
            rows = edge.Next<true>(shape, peer, pitch);
            next = rows == 0 ? round + 1 : next + 1;
        }
    }
};

struct ForwardRowRange {
    uint32_t start, rows;
};

// Each AIC gets the same number of full tiles as the rotating strided
// scheduler. Transpose only that full rectangle, so consecutive M tiles in
// its range reuse one weight view. The partial row keeps its old owners.
struct ForwardTileRun {
    uint32_t row, column, height, count, left;
    CATLASS_HOST_DEVICE ForwardTileRun(uint32_t task, uint32_t stride, uint32_t mTiles, uint32_t nTiles)
        : row(0), column(0), height(mTiles)
    {
        const uint32_t tasks = mTiles * nTiles;
        const uint32_t base = tasks / stride;
        const uint32_t extra = tasks % stride;
        count = left = base + uint32_t(task < extra);
        if (count) {
            const uint32_t start = base * task + (task < extra ? task : extra);
            row = start % mTiles;
            column = start / mTiles;
        }
    }

    CATLASS_HOST_DEVICE uint32_t Length() const
    {
        return left < height - row ? left : height - row;
    }

    CATLASS_HOST_DEVICE void Next()
    {
        left -= Length();
        row = 0;
        ++column;
    }
};


// One short opening panel per expert, then uninterrupted column-major
// M runs. Keep each core's original count and rotating remainder cursor.
struct ForwardOpeningRun : ForwardTileRun {
    static constexpr uint32_t Width = 4U;
    static constexpr uint32_t RowsPerCore = 2U;
    uint32_t cut{0}, first{0}, suffix{0}, pitch{0};

    CATLASS_HOST_DEVICE ForwardOpeningRun(uint32_t task, uint32_t cores, uint32_t mTiles,
                                         uint32_t nTiles, bool enable)
        : ForwardTileRun(task, cores, mTiles, nTiles)
    {
        if (!enable || !left || cores % Width || nTiles < Width) return;
        const uint32_t lanes = cores / Width;
        if (mTiles <= lanes * RowsPerCore) return;
        cut = lanes * RowsPerCore;
        first = RowsPerCore;
        // Original linear start minus the opening rows of preceding workers.
        suffix = column * mTiles + row - task * RowsPerCore;
        row = (task % lanes) * RowsPerCore;
        // RetuneSpan. Align opening columns to the N groups of the suffix.
        pitch = nTiles / Width;
        column = (task / lanes) * pitch;
    }

    CATLASS_HOST_DEVICE uint32_t Length() const
    {
        return first ? first : ForwardTileRun::Length();
    }

    CATLASS_HOST_DEVICE void Next()
    {
        if (first) {
            left -= first;
            first = 0U;
            if (!left) return;
            // Each group has one shortened leading column. Any remainder
            // columns after Width groups retain their original full height.
            const uint32_t stride = pitch * height - cut;
            const uint32_t bucket = suffix / stride;
            const uint32_t group = bucket < Width ? bucket : Width;
            const uint32_t offset = suffix - group * stride + (group < Width ? cut : 0U);
            column = group * pitch + offset / height;
            row = offset % height;
            // Reuse suffix for the next shortened column, zero if none.
            suffix = group + 1U < Width ? (group + 1U) * pitch : 0U;
        } else {
            left -= ForwardTileRun::Length();
            ++column;
            row = 0U;
            if (column == suffix) {
                row = cut;
                suffix = suffix + pitch < Width * pitch ? suffix + pitch : 0U;
            }
        }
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

// AIV0 separates same-node work from each AIV1's cross-node queues.
// The fallback receives the existing owner/stride and keeps its ownership checks.
struct ForwardAbLane {
    uint32_t size, self, first, stride, width;
    bool split, local;

    CATLASS_HOST_DEVICE static bool Enabled(uint32_t ranks, uint32_t width, uint32_t cores, uint32_t selfWorkers)
    {
        return width && ranks > width && ranks % width == 0 && cores > width && selfWorkers == 1;
    }

    CATLASS_HOST_DEVICE ForwardAbLane(uint32_t ranks, uint32_t rank, uint32_t cores, uint32_t group,
                                     uint32_t sub, uint32_t node, bool enable, uint32_t fallbackFirst,
                                     uint32_t fallbackStride)
        : size(ranks), self(rank), first(fallbackFirst), stride(fallbackStride),
          width(node), split(enable), local(sub == 0)
    {
        if (!split) return;
        if (!local) {
            first = width + group;
            stride = cores;
            return;
        }
        // Keep the self worker at its original group. Leave the root free
        // unless it already owns self; distribute the remaining local peers.
        const uint32_t owner = self % cores;
        stride = size;
        first = size;
        if (group == owner) first = rank;
        else if (group != 0) {
            const uint32_t idx = group - 1 - (owner != 0 && group > owner);
            if (idx < width - 1) {
                const uint32_t peer = self / width * width + idx;
                first = peer + (peer >= self);
            }
        }
    }

    // Reserve the root, self copy and all local peer owners. The remaining
    // subcore-0 workers join the striped senders for the entire invocation.
    // Both the normal send loop and its prepost walk this same permutation.
    CATLASS_HOST_DEVICE void SpreadCrossNode(uint32_t cores, uint32_t group, bool enable)
    {
        if (!enable || !split || cores <= width + 1 || size - width <= cores) return;
        const uint32_t owner = self % cores;
        const uint32_t extra = cores - width - static_cast<uint32_t>(owner != 0);
        if (local) {
            if (first != size || group == 0) return;
            const uint32_t available = group - width - static_cast<uint32_t>(owner && group > owner);
            first = width + cores + available;
            local = false;
        }
        stride = cores + extra;
    }

    CATLASS_HOST_DEVICE uint32_t Peer(uint32_t position) const
    {
        if (position >= size) return size;
        if (!split || local) return position;
        if ((size & (size - 1)) == 0 && (width & (width - 1)) == 0) return self ^ position;
        return (self / width * width + position) % size;
    }
};

// Credit for logical round t is t+1. Reusing slot r%slots requires
// retirement of r-slots, observed at t = r-slots+stages.
CATLASS_HOST_DEVICE inline uint32_t ForwardDataCredit(uint32_t round, uint32_t slots, uint32_t stages = 2)
{
    return round < slots ? 0 : round - slots + stages + 1;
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
