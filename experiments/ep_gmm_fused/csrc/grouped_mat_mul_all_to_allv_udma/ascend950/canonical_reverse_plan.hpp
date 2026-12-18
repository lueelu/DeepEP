/* Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#pragma once
#if defined(DEEPEP_EP_GMM_V3)
#include <cstdint>

namespace deepep::ep_gmm_fused::LargeEpPipeline {

// Private worker contract: every source uses the same canonical counts. No
// routed tensor is inspected on the timed path. Only the validated worker may
// call this path; the public operators keep their variable-routing scheduler.
struct CanonicalReversePlan {
    static constexpr uint32_t kExperts = 896;
    static constexpr uint32_t kRows = 65536;
    static constexpr uint32_t kColumns = 3584;
    static constexpr uint32_t kCores = 32;
    static constexpr uint32_t kChunks = 2;
    static constexpr uint32_t kSlots = 2;
    static constexpr uint32_t kPitch = 80;
    static constexpr uint32_t kWidth = kRows / kExperts;
    static constexpr uint32_t kExtra = kRows % kExperts;
    static constexpr uint64_t kBytes = uint64_t{kExperts} * kPitch * kColumns * sizeof(uint16_t);
    static_assert(kPitch >= kWidth + 1 && kBytes == (490ULL << 20));

    uint32_t ranks;
    uint32_t rounds;

    CATLASS_HOST_DEVICE explicit CanonicalReversePlan(uint32_t world)
        : ranks(world), rounds(world ? kExperts / world : 0) {}

    static bool SupportedTiling(uint32_t m0, uint32_t n0, uint32_t k0, uint32_t stageRows, uint32_t slots,
                                uint32_t interval, uint32_t selfCores, uint32_t copyRows)
    {
        return (m0 == 128 || m0 == 256) && n0 == 256 && k0 == 256 && stageRows == m0 && slots == kSlots &&
               interval == 1 && selfCores == 1 && (copyRows == 1 || copyRows == 2 || copyRows == 4 || copyRows == 8);
    }
    bool Supported(uint32_t source, uint32_t localExperts, uint64_t inputRows, uint64_t outputRows,
                   uint32_t k, uint32_t n, uint32_t cores, uint32_t perNode, uint32_t chunks, uint64_t bytes) const
    {
        return (ranks == 64 || ranks == 128) && source < ranks && localExperts == rounds &&
               inputRows == Input(source, rounds) && outputRows == kRows && (k == 3072 || k == 6144) &&
               n == kColumns && cores == kCores && perNode == 8 && chunks == kChunks &&
               bytes == (512ULL << 20) && kBytes <= bytes;
    }

    CATLASS_HOST_DEVICE static uint32_t Prefix(uint32_t expert)
    {
        return expert * kWidth + (expert < kExtra ? expert : kExtra);
    }
    CATLASS_HOST_DEVICE uint32_t Width(uint32_t source, uint32_t round) const
    {
        return kWidth + static_cast<uint32_t>(source * rounds + round < kExtra);
    }
    CATLASS_HOST_DEVICE uint32_t Input(uint32_t source, uint32_t round) const
    {
        const uint32_t first = source * rounds;
        return ranks * (Prefix(first + round) - Prefix(first));
    }
    CATLASS_HOST_DEVICE uint32_t Output(uint32_t source, uint32_t round) const
    {
        return Prefix(source * rounds + round);
    }
    CATLASS_HOST_DEVICE uint32_t StageRow(uint32_t round, uint32_t destination) const
    {
        return (round * ranks + destination) * kPitch;
    }
    template <class Output>
    CATLASS_HOST_DEVICE static void Segment(Output& output, uint32_t width, uint32_t row, uint32_t end)
    {
        output.segmentCount = 0;
        uint32_t peer = row / width;
        for (uint32_t pos = row; pos < end; ++peer) {
            const uint32_t limit = (peer + 1) * width;
            const uint32_t next = end < limit ? end : limit;
            auto& segment = output.segments[output.segmentCount++];
            segment.sourceRow = pos - row;
            segment.targetRow = peer * kPitch + pos - peer * width;
            segment.rows = next - pos;
            pos = next;
        }
    }
    CATLASS_HOST_DEVICE uint32_t Chunk(uint32_t round) const
    {
        return round / ((rounds + kChunks - 1) / kChunks);
    }
    CATLASS_HOST_DEVICE uint32_t Publications(uint32_t round) const
    {
        return kChunks + static_cast<uint32_t>(round + 1 == rounds);
    }
    // Reserve three sequence numbers per round. A complete publication on
    // nonterminal rounds skips the half-ready value; newer Ready also suffices.
    CATLASS_HOST_DEVICE int32_t Sequence(uint32_t round, uint32_t index) const
    {
        const uint32_t skip = (round + 1 < rounds && index + 1 == kChunks);
        return static_cast<int32_t>(round * (kChunks + 1) + index + 1 + skip);
    }
    CATLASS_HOST_DEVICE int32_t Wanted(uint32_t source, uint32_t destination, uint32_t round) const
    {
        const bool late = (source & 1U) != static_cast<uint32_t>(destination >= ranks / 2);
        const uint32_t extra = (round + 1 == rounds && late);
        return Sequence(round, Chunk(round) + extra);
    }
    CATLASS_HOST_DEVICE uint32_t Readers(uint32_t slot) const
    {
        // Odd G7 has four even rounds and three odd rounds.
        return ((rounds + kSlots - 1 - slot) / kSlots) * ranks;
    }
};

// Keep the original task count. All block heights are M0 or M0-32, including
// the one straddling the destination split. The two passes partition blocks.
template <uint32_t M0>
struct CanonicalReverseTiles {
    static_assert(M0 == 128 || M0 == 256);
    static constexpr uint32_t kShort = M0 - 32;
    uint32_t blocks;
    uint32_t full;

    CATLASS_HOST_DEVICE explicit CanonicalReverseTiles(uint32_t rows)
        : blocks((rows + M0 - 1) / M0), full((rows - kShort * blocks) / 32) {}
    CATLASS_HOST_DEVICE uint32_t Row(uint32_t block) const
    {
        return kShort * block + 32 * (block < full ? block : full);
    }
    CATLASS_HOST_DEVICE uint32_t FirstBlocks(bool descending) const
    {
        const uint32_t lastRow = Row(blocks) / 2 - static_cast<uint32_t>(!descending);
        const uint32_t block = lastRow < M0 * full ? lastRow / M0 : full + (lastRow - M0 * full) / kShort;
        return descending ? blocks - block : block + 1;
    }
};
}  // namespace deepep::ep_gmm_fused::LargeEpPipeline
#endif
