// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// CPU-only check of the actual V3 plan used by AIC and AIV. No CANN headers.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#ifndef DEEPEP_EP_GMM_V3
#define DEEPEP_EP_GMM_V3
#endif
#ifndef CATLASS_HOST_DEVICE
#define CATLASS_HOST_DEVICE
#endif
#include "../csrc/catccos_overlay/include/catccos/dgemm/v3_forward_plan.hpp"

using namespace Catccos::DGemm;

struct Span {
    uint32_t rows, inputRow, outputRow;
};

static void CheckGeometry(const V3ForwardPlan& p)
{
    const uint64_t required = 66304ULL * 7168;
    assert(p.Supported(65536, 3584, 3072, 8, 32, 64, required));
    assert(p.Supported(65536, 3584, 6144, 8, 32, 64, 512ULL << 20));
    assert(!p.Supported(65536, 3584, 3072, 8, 32, 64, required - 1));
    assert(!p.Supported(131072, 3584, 3072, 8, 32, 64, required));
    assert(!p.Supported(65536, 3584, 3072, 8, 32, 32, required));
    assert(!p.Supported(65536, 3584, 3072, 4, 32, 64, required));
    assert(!p.Supported(65536, 4096, 3072, 8, 32, 64, required));
    assert(!p.Supported(65536, 3584, 2048, 8, 32, 64, required));
    const V3ForwardPlan wrong{p.ranks, p.rank, p.experts + 1};
    assert(!wrong.Supported(65536, 3584, 3072, 8, 32, 64, required));
    assert(p.Prefix(896) == 65536);
    const std::vector<uint32_t> edges = p.ranks == 64 ? std::vector<uint32_t>{0,1,2,3,4,6,8,10,12,14}
                                                       : std::vector<uint32_t>{0,1,2,3,4,6,7};
    assert(p.Releases() == edges.size() && p.Batches() + 1 == edges.size());
    for (uint32_t i = 0; i < edges.size(); ++i) {
        assert(p.At(i) == edges[i]);
        assert(p.Fence(i) == (p.ranks == 64 && i == 7));
    }
}

static void CheckSenders(const V3ForwardPlan& p)
{
    std::vector<unsigned> owners(p.ranks);
    unsigned cross = 0, local = 0, self = 0, puts = 0, rows = 0;
    for (unsigned core = 0; core < 32; ++core) {
        for (unsigned sub = 0; sub < 2; ++sub) {
            const V3ForwardLane lane{p, core, sub};
            assert(lane.count <= (sub == 0 ? 1U : p.ranks / 32U));
            for (unsigned i = 0; i < lane.count; ++i) {
                const uint32_t dest = lane.Peer(i);
                assert(dest < p.ranks && owners[dest]++ == 0);
                assert((dest / 8 != p.rank / 8) == (sub == 1));
                if (sub == 1) {
                    assert(dest == (p.rank ^ (8U + core + 32U * i)));
                    ++cross;
                    puts += p.Batches();
                } else if (dest == p.rank) {
                    assert(core == p.rank % 32);
                    ++self;
                } else {
                    assert(core != 0);
                    ++local;
                }
                for (uint32_t b = 0; b < p.Batches(); ++b) {
                    const uint32_t e = dest * p.experts;
                    rows += p.Prefix(e + p.At(b + 1)) - p.Prefix(e + p.At(b));
                }
            }
        }
    }
    assert(self == 1 && local == 7 && cross == p.ranks - 8 && rows == 65536);
    assert(puts == (p.ranks == 64 ? 504U : 720U));
}

// Write identity tags into an emulated destination. Derive the reference
// expert boundaries directly from global expert numbers, independently of P().
static void CheckReceiver(const V3ForwardPlan& p)
{
    const unsigned size = p.OutputRows();
    std::vector<int> staged(size, -1), ready(size, -1);
    std::vector<unsigned> signals(p.Releases());
    unsigned base = 0;
    for (unsigned b = 0; b < p.Batches(); ++b) {
        for (unsigned source = 0; source < p.ranks; ++source) {
            const V3ForwardPlan sender{p.ranks, source, p.experts};
            const bool local = source / 8 == p.rank / 8;
            const unsigned release = sender.SignalIndex(local && b < 4 ? 0 : b, p.rank);
            assert(release == (local && b < 4 ? 0 : b + 1));
            if (!local || b == 0 || b >= 4) ++signals[release];
            unsigned pos = sender.Address(p.rank, source, b, p.At(b)), output = base;
            for (unsigned e = p.At(b); e < p.At(b + 1); ++e) {
                const unsigned count = 73 + (p.rank * p.experts + e < 128);
                assert(pos == sender.Address(p.rank, source, b, e));
                for (unsigned j = 0; j < count; ++j, ++pos) {
                    assert(pos < size && staged[pos] == -1);
                    staged[pos] = static_cast<int>(output + source * count + j);
                    ready[pos] = static_cast<int>(release);
                }
                output += count * p.ranks;
            }
            if (source + 1 == p.ranks) base = output;
        }
    }
    assert(base == size);
    unsigned total = 0;
    for (unsigned seq = 0; seq < p.Releases(); ++seq) {
        assert(signals[seq] == p.Expected(seq));
        total += signals[seq];
    }
    assert(total == (p.ranks == 64 ? 552U : 744U));

    for (const uint32_t m0 : {128U, 256U}) {
        std::vector<unsigned char> seen(size);
        for (unsigned seq = 0; seq < p.Releases(); ++seq) {
            const unsigned batch = seq ? seq - 1 : 0;
            for (unsigned e = p.At(batch); e < (seq ? p.At(batch + 1) : 4U); ++e) {
                const unsigned head = p.Frontier(e, m0);
                assert(head == (e < 4 ? 512U : 0U));
                const unsigned end = seq ? p.ranks * p.PerSource(e) : head;
                for (unsigned row = seq ? head : 0U; row < end; row += m0) {
                    std::array<Span, 128> spans{};
                    const unsigned count = std::min(m0, end - row);
                    const unsigned parts = p.Map(spans.data(), seq ? batch : e, e, row, count);
                    unsigned covered = 0;
                    for (unsigned i = 0; i < parts; ++i) {
                        const Span& s = spans[i];
                        assert(s.rows && s.inputRow + s.rows <= size && s.outputRow + s.rows <= size);
                        for (unsigned j = 0; j < s.rows; ++j) {
                            assert(ready[s.inputRow + j] <= static_cast<int>(seq));
                            assert(staged[s.inputRow + j] == static_cast<int>(s.outputRow + j));
                            assert(!seen[s.outputRow + j]++);
                        }
                        covered += s.rows;
                    }
                    assert(covered == count);
                }
            }
        }
        assert(std::count(seen.begin(), seen.end(), 1) == static_cast<int>(size));
        for (const uint32_t nTiles : {12U, 24U}) {
            std::array<uint32_t, 32> next{};
            for (unsigned c = 0; c < 32; ++c) next[c] = c;
            for (unsigned seq = 0; seq < p.Releases(); ++seq) {
                const unsigned b = seq ? seq - 1 : 0;
                for (unsigned e = p.At(b); e < (seq ? p.At(b + 1) : 4U); ++e) {
                    const unsigned h = p.Frontier(e, m0);
                    const unsigned rows = seq ? p.PerSource(e) * p.ranks - h : h;
                    const unsigned tasks = ((rows + m0 - 1) / m0) * nTiles;
                    std::vector<unsigned char> issued(tasks);
                    for (unsigned& t : next) {
                        V3TileCursor cursor(t, 32, nTiles);
                        for (; t < tasks; t += 32, cursor.Next()) {
                            assert(cursor.column < nTiles && cursor.row * nTiles + cursor.column == t);
                            assert(!issued[t]++);
                        }
                        t -= tasks;
                    }
                    assert(std::count(issued.begin(), issued.end(), 1) == static_cast<int>(tasks));
                }
            }
        }
    }
}

int main()
{
    for (const unsigned ranks : {64U, 128U}) {
        for (unsigned rank = 0; rank < ranks; ++rank) {
            const V3ForwardPlan plan{ranks, rank, 896U / ranks};
            CheckGeometry(plan);
            CheckSenders(plan);
            CheckReceiver(plan);
        }
        std::printf("EP%u V3 forward: %u ranks passed, M0=128/256 N=3072/6144\n", ranks, ranks);
    }
}
