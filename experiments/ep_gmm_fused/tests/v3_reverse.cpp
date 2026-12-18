// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Standalone C++17 host test for the device plan. No ACL or accelerator required.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <vector>

#ifndef DEEPEP_EP_GMM_V3
#define DEEPEP_EP_GMM_V3 1
#endif
#ifndef CATLASS_HOST_DEVICE
#define CATLASS_HOST_DEVICE
#endif
#include "../csrc/grouped_mat_mul_all_to_allv_udma/ascend950/canonical_reverse_plan.hpp"

using namespace deepep::ep_gmm_fused::LargeEpPipeline;
using Plan = CanonicalReversePlan;

struct Output {
    struct Segment {
        uint32_t sourceRow, targetRow, rows;
    };
    uint32_t segmentCount;
    std::array<Segment, 5> segments;
};

template <uint32_t M0>
static void CheckBlocks(const Plan& plan, uint32_t rank, uint32_t round, uint32_t width)
{
    const uint32_t rows = width * plan.ranks;
    const CanonicalReverseTiles<M0> tiles(rows);
    assert(tiles.blocks == (rows + M0 - 1) / M0);
    const bool tail = round + 1 == plan.rounds;
    const bool reverse = tail && rank % 2 == 1;
    const uint32_t first = tiles.FirstBlocks(reverse);
    const uint32_t boundary = reverse ? tiles.blocks - first : first;
    assert(first > 0 && first < tiles.blocks);
    if (reverse) {
        assert(tiles.Row(boundary) <= rows / 2 && tiles.Row(boundary + 1) > rows / 2);
    } else {
        assert(tiles.Row(boundary - 1) < rows / 2 && tiles.Row(boundary) >= rows / 2);
    }
    std::vector<uint32_t> written(plan.ranks);
    for (uint32_t task = 0; task < tiles.blocks; ++task) {
        const uint32_t block = reverse ? tiles.blocks - task - 1 : task;
        const uint32_t begin = tiles.Row(block);
        const uint32_t end = tiles.Row(block + 1);
        assert(end <= rows && begin % 32 == 0 && (end - begin == M0 || end - begin == M0 - 32));
        Output output{};
        Plan::Segment(output, width, begin, end);
        assert(output.segmentCount > 0 && output.segmentCount <= output.segments.size());
        uint32_t cursor = begin;
        for (uint32_t i = 0; i < output.segmentCount; ++i) {
            const auto& seg = output.segments[i];
            const uint32_t peer = cursor / width;
            assert(seg.sourceRow == cursor - begin && seg.rows > 0);
            assert(seg.targetRow == peer * 80 + cursor % width);
            assert(cursor % width + seg.rows <= width);
            written.at(peer) += seg.rows;
            cursor += seg.rows;
        }
        assert(cursor == end);
        if (tail && task + 1 == first) {
            // Crossing tiles can cover extra rows, but visibility remains half-only.
            for (uint32_t peer = 0; peer < plan.ranks; ++peer) {
                const bool early = (rank % 2 == peer / (plan.ranks / 2));
                if (early) assert(written[peer] == width);
                assert(plan.Wanted(rank, peer, round) == static_cast<int32_t>(3 * round + (early ? 2 : 3)));
            }
        }
    }
    for (uint32_t count : written) assert(count == width);
}

static void Check(uint32_t world)
{
    const Plan plan(world);
    assert(plan.rounds == (world == 64 ? 14U : 7U));
    assert(plan.Readers(0) == (world == 64 ? 448U : 512U));
    assert(plan.Readers(1) == (world == 64 ? 448U : 384U));
    uint32_t output = 0;
    for (uint32_t rank = 0; rank < world; ++rank) {
        uint32_t input = 0, previous = 0;
        uint32_t credits[2] = {}, acks[2] = {};
        for (uint32_t r = 0; r < plan.rounds; ++r) {
            const uint32_t width = 73 + (rank * plan.rounds + r < 128);
            assert(plan.Width(rank, r) == width);
            assert(plan.Input(rank, r) == input && plan.Output(rank, r) == output);
            input += width * world;
            output += width;
            const uint32_t chunk = r < (plan.rounds + 1) / 2 ? 0 : 1;
            assert(plan.Chunk(r) == chunk);
            assert(plan.Publications(r) == (r + 1 == plan.rounds ? 3U : 2U));
            for (uint32_t j = 0; j < plan.Publications(r); ++j) {
                const auto sequence = static_cast<uint32_t>(plan.Sequence(r, j));
                assert(sequence > previous);
                previous = sequence;
            }
            assert(previous == 3 * (r + 1));
            if (r >= 2) {
                assert(credits[r % 2] == 1);
                --credits[r % 2];
            }
            for (uint32_t d = 0; d < world; ++d) {
                assert(plan.StageRow(r, d) == (world * r + d) * 80);
                const uint64_t end = uint64_t{plan.StageRow(r, d) + width} * 3584 * 2;
                assert(end <= Plan::kBytes && Plan::kBytes <= (512ULL << 20));
                if (r + 1 < plan.rounds) {
                    assert(plan.Wanted(rank, d, r) == static_cast<int32_t>(3 * r + (chunk == 0 ? 1 : 3)));
                }
                ++acks[r % 2];
            }
            CheckBlocks<128>(plan, rank, r, width);
            CheckBlocks<256>(plan, rank, r, width);
            if (r + 2 < plan.rounds) ++credits[r % 2];
        }
        assert(plan.Input(rank, plan.rounds) == input);
        const uint64_t workspace = 512ULL << 20;
        for (uint32_t k : {3072U, 6144U}) {
            auto supported = [&](uint32_t rows, uint32_t out, uint32_t cores, uint32_t nodes, uint64_t bytes) {
                return plan.Supported(rank, plan.rounds, rows, out, k, 3584, cores, nodes, 2, bytes);
            };
            assert(supported(input, 65536, 32, 8, workspace));
            assert(!supported(input - 1, 65536, 32, 8, workspace));
            assert(!supported(input, 65535, 32, 8, workspace));
            assert(!supported(input, 65536, 33, 8, workspace));
            assert(!supported(input, 65536, 32, 16, workspace));
            assert(!supported(input, 65536, 32, 8, Plan::kBytes - 1));
            assert(!supported(input, 65536, 32, 8, 2 * workspace));
        }
        for (uint32_t slot : {0U, 1U}) assert(credits[slot] == 0 && acks[slot] == plan.Readers(slot));
    }
    assert(output == 65536);
}

int main()
{
    for (uint32_t m : {128U, 256U}) {
        for (uint32_t copy : {1U, 2U, 4U, 8U}) assert(Plan::SupportedTiling(m,256,256,m,2,1,1,copy));
        assert(!Plan::SupportedTiling(m,128,256,m,2,1,1,4));
        assert(!Plan::SupportedTiling(m,256,256,m,3,1,1,4));
        assert(!Plan::SupportedTiling(m,256,256,2*m,2,1,1,4));
        assert(!Plan::SupportedTiling(m,256,256,m,2,1,2,4));
        assert(!Plan::SupportedTiling(m,256,256,m,2,1,1,16));
    }
    Check(64);
    Check(128);
    std::cout << "PASS V3 reverse EP64/EP128 compact segments, aligned halves, publications and ACKs\n";
}
