// Host-only oracle for the production reverse schedules. No device ordering is simulated.
#include "large_ep_chunk_schedule.hpp"
#include "peer_aggregate_round_schedule.hpp"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using namespace deepep::ep_gmm_fused;
using Shape = Catccos::DGemm::AllToAllVAllGatherProblemShape;

struct Slice {
    uint32_t start;
    uint32_t rows;
};

uint32_t Blocks(uint32_t rows, uint32_t block)
{
    return (rows + block - 1) / block;
}

// Independent interval intersection; do not reuse the scheduler's mutable cursors.
Slice Expected(uint32_t before, uint32_t tokens, uint32_t round, uint32_t capacity, uint32_t block)
{
    const auto begin = std::max(before, round * capacity);
    const auto end = std::min(before + Blocks(tokens, block), (round + 1) * capacity);
    if (begin >= end) return {0, 0};
    const auto start = (begin - before) * block;
    return {start, std::min((end - begin) * block, tokens - start)};
}

void CheckRuns(const PeerAggregate::RoundSchedule<128>& scheduler, uint32_t peers, uint32_t expectedRows)
{
    uint32_t rows = 0;
    // Exercise bounded peer ranges, including a final range shorter than seven.
    for (uint32_t begin = 0; begin < peers; begin += 7) {
        const auto limit = std::min(peers, begin + 7);
        auto cursor = begin;
        while (cursor < limit) {
            const auto run = scheduler.NextContiguousRun(cursor, limit);
            assert(run.begin >= cursor && run.end > cursor && run.end <= limit);
            uint32_t sum = 0;
            for (auto peer = run.begin; peer < run.end; ++peer) {
                const auto count = scheduler.expertCache.tokens[peer];
                if (count) assert(scheduler.expertCache.outputOffset[peer] == run.inputOffset + sum);
                sum += count;
            }
            assert(sum == run.rows);
            rows += sum;
            cursor = run.end;
        }
    }
    assert(rows == expectedRows);
}

void CheckAggregate(const Shape& shape, uint32_t capacity, uint32_t block, uint32_t loops)
{
    PeerAggregate::RoundSchedule<128> scheduler(shape, capacity, block);
    std::vector<uint32_t> expertBase(shape.experts);
    uint32_t sourceRows = 0;
    for (uint32_t expert = 0; expert < shape.experts; ++expert) {
        expertBase[expert] = sourceRows;
        for (uint32_t peer = 0; peer < shape.peers; ++peer) {
            sourceRows += shape.globalTokensPerLocalExpert(peer * shape.experts + expert);
        }
    }
    uint32_t emitted = 0;
    for (uint32_t round = 0; round < loops; ++round) {
        assert(scheduler.HasRound(round));
        scheduler.UpdateCommContext(round);
        std::vector<uint32_t> stageRows(shape.peers), priorGroups(shape.peers);
        const auto first = scheduler.FirstExpert();
        for (uint32_t expert = 0; expert < shape.experts; ++expert) {
            auto source = expertBase[expert];
            const bool visited = expert >= first && scheduler.HasExpert(expert);
            if (visited) scheduler.UpdateLocalExpertContext(expert);
            uint32_t expectedRows = 0;
            for (uint32_t peer = 0; peer < shape.peers; ++peer) {
                const auto tokens = shape.globalTokensPerLocalExpert(peer * shape.experts + expert);
                const auto slice = Expected(priorGroups[peer], tokens, round, capacity, block);
                if (visited) {
                    assert(scheduler.expertCache.tokens[peer] == slice.rows);
                    assert(scheduler.expertCache.rowOffset[peer] == stageRows[peer]);
                    if (slice.rows) assert(scheduler.expertCache.outputOffset[peer] == source + slice.start);
                } else {
                    assert(slice.rows == 0);
                }
                stageRows[peer] += slice.rows;
                source += tokens;
                priorGroups[peer] += Blocks(tokens, block);
                expectedRows += slice.rows;
            }
            if (visited) CheckRuns(scheduler, shape.peers, expectedRows);
            emitted += expectedRows;
        }
        scheduler.FinishCommContext();
    }
    assert(!scheduler.HasRound(loops));
    assert(emitted == sourceRows);
}

void CheckCursor(const Shape& shape, uint32_t capacity, uint32_t block, uint32_t chunks,
                 const LargeEpPipeline::ChunkCommSchedule<128>& schedule, uint32_t peer, bool coalesce)
{
    auto cursor = schedule.MakePeerCursor(peer);
    uint32_t base = 0, total = 0, groups = 0;
    for (uint32_t index = 0; index < peer * shape.experts; ++index) base += shape.localTokensPerExpert(index);
    for (uint32_t expert = 0; expert < shape.experts; ++expert) {
        const auto tokens = shape.localTokensPerExpert(peer * shape.experts + expert);
        total += tokens;
        groups += Blocks(tokens, block);
    }
    assert(schedule.InputRowOffset(peer) == base && schedule.InputGroups(peer) == groups);
    uint32_t consumed = 0;
    for (uint32_t round = 0; round < schedule.GetControlLoops(); ++round) {
        cursor.BeginRound(round);
        assert(cursor.GetRound() == round && cursor.GetChunkCount() == chunks);
        assert(cursor.HasInput() == schedule.HasPeerInput(peer, round));
        uint32_t stage = 0, steps = 0;
        while (cursor.HasInput()) {
            assert(++steps <= chunks);
            const auto next = cursor.NextNonEmptyChunk(shape);
            assert(next < chunks);
            assert(cursor.AdvanceThroughChunk(next, shape).rows == 0);  // No ready data yet.
            const auto end = coalesce ? chunks + 1 : next + 1;          // Clamp overlong ready prefixes.
            const auto transfer = cursor.AdvanceThroughChunk(end, shape);
            uint32_t prior = 0, expectedRows = 0;
            const auto expertEnd = std::min(shape.experts, end * Blocks(shape.experts, chunks));
            for (uint32_t expert = 0; expert < shape.experts; ++expert) {
                const auto tokens = shape.localTokensPerExpert(peer * shape.experts + expert);
                const auto slice = Expected(prior, tokens, round, capacity, block);
                if (expert < expertEnd) expectedRows += slice.rows;
                prior += Blocks(tokens, block);
            }
            assert(transfer.stageRow == stage && transfer.outputRow == base + consumed);
            assert(transfer.rows == expectedRows - stage);
            stage += transfer.rows;
            consumed += transfer.rows;
            assert(cursor.GetStageRows() == stage && cursor.GetConsumedRows() == consumed);
            const auto duplicate = cursor.AdvanceThroughChunk(end, shape);
            assert(duplicate.rows == 0 && duplicate.stageRow == stage && duplicate.outputRow == base + consumed);
        }
        assert(cursor.NextNonEmptyChunk(shape) == chunks);
    }
    assert(consumed == total);  // Every real row is transferred once, without padded tails.
}

void CheckCase(const Shape& shape, uint32_t capacity, uint32_t block, uint32_t chunks)
{
    std::vector<uint32_t> outgoing(shape.peers);
    uint32_t maxGroups = 0;
    for (uint32_t peer = 0; peer < shape.peers; ++peer) {
        uint32_t incoming = 0;
        for (uint32_t expert = 0; expert < shape.experts; ++expert) {
            const auto index = peer * shape.experts + expert;
            incoming += Blocks(shape.localTokensPerExpert(index), block);
            outgoing[peer] += Blocks(shape.globalTokensPerLocalExpert(index), block);
        }
        maxGroups = std::max(maxGroups, std::max(incoming, outgoing[peer]));
    }
    const auto loops = std::max(1U, Blocks(maxGroups, capacity));
    CheckAggregate(shape, capacity, block, loops);
    LargeEpPipeline::ChunkCommSchedule<128> schedule(shape, capacity, chunks, block);
    assert(schedule.GetControlLoops() == loops && schedule.GetCommLoops() == Blocks(maxGroups, capacity));
    for (uint32_t peer = 0; peer < shape.peers; ++peer) {
        CheckCursor(shape, capacity, block, chunks, schedule, peer, false);
        CheckCursor(shape, capacity, block, chunks, schedule, peer, true);
    }
    for (uint32_t round = 0; round <= loops; ++round) {
        uint32_t readers = 0;
        for (const auto count : outgoing) readers += round * capacity < count;
        assert(schedule.GetExpectedReaders(round) == readers);
    }
}

int main()
{
    // Empty bands, exact capacity followed by empty experts, partial expert rounds and tails.
    for (const auto block : {128U, 256U}) {
        const std::vector<uint32_t> sparse{0, block, 0, 2 * block + 1, 0, 1, 0, block - 1, 0, 0};
        const std::vector<uint32_t> empty(sparse.size(), 0);
        for (const auto capacity : {1U, 2U, 3U, 8U}) {
            for (const auto chunks : {1U, 2U, 4U}) {
                for (const auto* input : {&empty, &sparse}) {
                    for (const auto* output : {&empty, &sparse}) {
                        CheckCase(Shape{2, 5, input, output}, capacity, block, chunks);
                    }
                }
            }
        }
    }
    std::mt19937 generator(20261210);
    for (uint32_t trial = 0; trial < 3000; ++trial) {
        const uint32_t peers = 1 + generator() % 128, experts = 1 + generator() % 64;
        const uint32_t block = generator() % 2 ? 128 : 256;
        const uint32_t capacity = 1 + generator() % 12, chunks = 1U << (generator() % 3);
        std::vector<uint32_t> input(peers * experts), output(input.size());
        const auto count = [&]() -> uint32_t {
            return trial % 11 == 0 || generator() % 3 == 0 ? 0U : generator() % (4 * block + 1);
        };
        std::generate(input.begin(), input.end(), count);
        std::generate(output.begin(), output.end(), count);
        CheckCase(Shape{peers, experts, &input, &output}, capacity, block, chunks);
    }
    std::cout << "PASS: boundary cases and 3000 deterministic randomized scheduler cases\n";
}
