/* Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#pragma once

#include "large_ep_lane_plan.hpp"

namespace deepep::ep_gmm_fused::LargeEpPipeline {

// Preserve the number of blocks and contiguous row coverage. For a large M
// tile, use a mix of M and M-32 when the actual run can be tiled exactly.
// Otherwise the original balanced q/q+1 partition avoids a short last block.
struct RunPartition {
    uint32_t blocks, small, extra, step;

    CATLASS_HOST_DEVICE RunPartition(uint32_t rows, uint32_t m0, bool align)
        : blocks(1 + (rows - 1) / m0), small(rows / blocks), extra(rows - small * blocks), step(1)
    {
        if (align && m0 >= 256 && (rows % 32) == 0 && small >= m0 - 32) {
            small = m0 - 32;
            step = 32;
            extra = (rows - small * blocks) / step;
        }
    }
    CATLASS_HOST_DEVICE uint32_t Start(uint32_t block) const
    {
        return block * small + (block < extra ? block : extra) * step;
    }
    CATLASS_HOST_DEVICE uint32_t Height(uint32_t block) const
    {
        return small + (block < extra ? step : 0);
    }
    CATLASS_HOST_DEVICE uint32_t BlockAt(uint32_t row) const
    {
        const uint32_t boundary = (small + step) * extra;
        return row < boundary ? row / (small + step) : extra + (row - boundary) / small;
    }
    // Include the straddling block in the first release. The cut is the sum
    // of actual rows assigned to the lower destination ranks, not rows/2.
    CATLASS_HOST_DEVICE uint32_t EarlyBlocks(uint32_t cut, uint32_t rows, bool descending) const
    {
        if (cut == 0 || cut >= rows) return blocks;
        return descending ? blocks - BlockAt(cut) : BlockAt(cut - 1) + 1;
    }
};

// Keep each core's original count and rotate ownership exactly as before.
// A band is [begin,end) in execution order. With T=q*C+r, the first r
// residues need q+1 tasks. Give those cores the short end of the band.
// The remaining C-r cores process its tall end, q tasks each.
struct WeightedStripe {
    uint32_t first, limit, stride, carry;

    CATLASS_HOST_DEVICE WeightedStripe(uint32_t begin, uint32_t end, uint32_t task,
                                       uint32_t cores, bool descending, bool enabled)
        : first(task), limit(end), stride(cores), carry(0U)
    {
        const uint32_t count = end - begin;
        if (!enabled || count <= cores) return;
        const uint32_t q = count / cores;
        const uint32_t r = count - q * cores;
        if (r == 0U) return;
        const uint32_t residue = task - begin;
        const uint32_t light = cores - r;
        const uint32_t middle = descending ? end - q * light : begin + q * light;
        if (residue < r) {
            first = (descending ? begin : middle) + residue;
            limit = descending ? middle : end;
            stride = r;
            carry = end + light + residue;
        } else {
            first = (descending ? middle : begin) + (residue - r);
            limit = descending ? end : middle;
            stride = light;
            carry = end + (residue - r);
        }
    }

    CATLASS_HOST_DEVICE uint32_t Next(uint32_t task, uint32_t cores) const
    {
        return stride == cores ? task : carry;
    }
};

// Private per-round state. The producer word is monotonic within a stage.
// Skip later local waits only after actually observing this round's final
// sequence, never a different round, an overflow counter or a partial mark.
struct RoundReadyMask {
    uint32_t finalSequence;
    uint32_t ready{0U};

    CATLASS_HOST_DEVICE RoundReadyMask(bool allow, uint32_t cores, uint32_t count, uint32_t last)
        : finalSequence(allow && cores > 0U && cores <= SignalLayout::kInlineCores && cores <= 32U &&
                        count > 1U && last <= 0x7fffffffU ? last : 0U) {}

    CATLASS_HOST_DEVICE bool Seen(uint32_t core) const
    {
        return core < 32U && (ready & (1U << core)) != 0U;
    }
    CATLASS_HOST_DEVICE void Observe(uint32_t core, int32_t value)
    {
        if (core < 32U && value > 0 && static_cast<uint32_t>(value) == finalSequence)
            ready |= 1U << core;
    }
};

// One sender chooses a trailing set of physical rounds. For any r in
// this suffix r+slots >= loops. Its local rows may be written late; no
// later write credit can require the delayed local reader's ACK.
struct LocalTail {
    static constexpr uint32_t kLimit = 7U;
    static constexpr uint32_t kMaxExperts = 64U;
    struct Cut {
        uint32_t longs{0}, shorts{0}, row{0};
        bool active{false};
        CATLASS_HOST_DEVICE uint32_t Start(const RunPartition& p, uint32_t block) const
        {
            if (!active) return p.Start(block);
            const uint32_t tall = p.small + p.step;
            const uint32_t after = row + tall + p.small;
            if (block < p.extra)
                return block < longs ? block * tall : after + (block - longs) * tall;
            const uint32_t s = block - p.extra;
            return s < shorts ? longs * tall + s * p.small
                              : after + (p.extra - longs) * tall + (s - shorts) * p.small;
        }
    };
    struct Slice {
        uint32_t expert, round, base, row, pitch, small, tall, tag;
    };
    Slice work[kLimit]{};
    uint32_t count{0};

    CATLASS_HOST_DEVICE static bool Protocol(uint32_t ranks, uint32_t cores, uint32_t width,
                                             uint32_t self, uint32_t experts, uint32_t slots,
                                             uint32_t m0, uint32_t pitch)
    {
        // All predicates here are collective-wide. Exactly one local peer
        // (including self) per affected AIV0. No overflow counters in use.
        return cores > 1U && cores <= SignalLayout::kInlineCores && ranks > cores &&
               width > 1U && cores >= width && ranks % width == 0U && self == 1U &&
               experts > 2U && experts <= kMaxExperts && slots > 2U && m0 >= 256U && pitch < m0;
    }
    CATLASS_HOST_DEVICE static uint32_t Middle(uint32_t first, uint32_t end)
    {
        return first + (end - first + 1U) / 2U;
    }
    CATLASS_HOST_DEVICE static uint32_t Window(bool allow, uint32_t loops, uint32_t experts,
                                               uint32_t slots, uint32_t cores, uint32_t nTiles)
    {
        if (!allow || !nTiles || loops != experts || loops <= 2U) return 0U;
        const uint32_t cap = loops - 1U < slots ? loops - 1U : slots;
        // Target five waves of delayed column tasks. This is a tuning
        // heuristic, never a capacity assumption. Each successful reservation
        // contributes two row blocks times nTiles. Avoid 2*nTiles overflow.
        const uint32_t waves = 5U * cores;
        const uint32_t want = nTiles >= waves ? 2U : (waves + nTiles) / (2U * nTiles);
        const uint32_t bounded = want < 2U ? 2U : (want > kLimit ? kLimit : want);
        return cap < bounded ? cap : bounded;
    }
    // Reorder the original block heights, never add or split a block.
    // Pick one tall and one short block strictly within this node's rows.
    CATLASS_HOST_DEVICE Cut Reserve(RunPartition& p, uint32_t expert, uint32_t round,
                                   uint32_t base, uint32_t pitch, uint32_t rank, uint32_t width)
    {
        Cut cut;
        if (count >= kLimit || (count && work[count - 1U].round == round) ||
            !pitch || p.step != 32U || p.extra == 0U || p.extra >= p.blocks ||
            p.blocks <= 2U) return cut;
        const uint32_t tall = p.small + p.step;
        const uint32_t span = tall + p.small;
        const uint32_t first = rank / width * width * pitch;
        const uint32_t size = width * pitch;
        if (span > size) return cut;
        const uint32_t last = first + size - span;
        const uint32_t longs = p.extra - 1U;
        const uint32_t shorts = p.blocks - p.extra - 1U;
        // At b preceding blocks the prefix is b*small + nLong*step.
        for (uint32_t b = first / tall; b <= last / p.small && b <= longs + shorts; ++b) {
            const uint32_t minimum = b > shorts ? b - shorts : 0U;
            const uint32_t gap = first > b * p.small ? first - b * p.small : 0U;
            const uint32_t lower = gap / p.step + static_cast<uint32_t>(gap % p.step != 0U);
            const uint32_t l = minimum > lower ? minimum : lower;
            if (l > b || l > longs || l > (last - b * p.small) / p.step) continue;
            cut.longs = l;
            cut.shorts = b - l;
            cut.row = b * p.small + l * p.step;
            cut.active = true;
            p.extra = longs;
            p.blocks -= 2U;
            work[count++] = Slice{expert, round, base, cut.row, pitch, p.small, tall, p.blocks};
            break;
        }
        return cut;
    }
};

// Every rank reserves the same sequence stride. Remote peers may finish on
// different rounds, so only the producer needs to know its last local round.
struct TailReady {
    uint32_t chunks;
    bool enabled;
    CATLASS_HOST_DEVICE TailReady(uint32_t count, bool allow) : chunks(count), enabled(allow) {}
    CATLASS_HOST_DEVICE bool Split(uint32_t round, uint32_t loops) const
    {
        // Outgoing length is discovered during round zero.
        return enabled && round != 0 && round + 1 == loops;
    }
    CATLASS_HOST_DEVICE uint32_t Base(uint32_t round) const
    {
        return round * (chunks + static_cast<uint32_t>(enabled));
    }
    CATLASS_HOST_DEVICE uint32_t Sequence(uint32_t round, uint32_t index, bool split) const
    {
        return Base(round) + index + 1 + static_cast<uint32_t>(enabled && !split && index + 1 == chunks);
    }
    CATLASS_HOST_DEVICE bool Late(uint32_t source, uint32_t destination, uint32_t ranks) const
    {
        return enabled && (source & 1U) != static_cast<uint32_t>(destination >= ranks / 2);
    }
    CATLASS_HOST_DEVICE uint32_t Wanted(uint32_t base, uint32_t chunk, bool late) const
    {
        return base + chunk + 1 + static_cast<uint32_t>(late && chunk + 1 == chunks);
    }
    CATLASS_HOST_DEVICE uint32_t Prefix(uint32_t base, uint32_t ready, bool late) const
    {
        const uint32_t seen = ready - base;
        if (late && seen == chunks) return chunks - 1;
        return seen < chunks ? seen : chunks;
    }
};

// Always use two control credits. With a spare physical slot the AIC may
// compute r+2 before the local join of r. Its first publication still waits
// for release(r). This also gates the first write of r+3, so the coordinator
// must have drained old readers of Slot(r+3) before that release.
struct DataRing {
    uint32_t slots;
    bool overlap;
    CATLASS_HOST_DEVICE explicit DataRing(uint32_t count, bool aggregate = false)
        : slots(count), overlap(aggregate && count > SignalLayout::kStages) {}
    // Both trailing rounds have no remaining paired-AIC release. Their
    // data and ready words are in different slots. Always join at kernel end.
    CATLASS_HOST_DEVICE bool NeedsJoin(bool permit, uint32_t round, uint32_t loops) const
    {
        return !permit || slots < SignalLayout::kStages || round + SignalLayout::kStages != loops;
    }

    CATLASS_HOST_DEVICE uint32_t WriteLead() const
    {
        return SignalLayout::kStages + static_cast<uint32_t>(overlap);
    }
    CATLASS_HOST_DEVICE uint32_t Slot(uint32_t round) const
    {
        if (round < slots) return round;
        return slots == 2 ? (round & 1U) : round % slots;
    }
    CATLASS_HOST_DEVICE uint32_t ReuseSlot(uint32_t round) const
    {
        return round + WriteLead() < slots ? slots : Slot(round + WriteLead());
    }
};

}  // namespace deepep::ep_gmm_fused::LargeEpPipeline
