# Copyright (c) 2026, Lu Lu
"""Host checks of the shared UBX routing and symmetric-memory arithmetic.

These compile the production helpers, not the Ascend kernel or SHMEM transport.
"""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_ubx_banks_routing_and_epoch(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("Requires a C++17 compiler")
    source = tmp_path / "ubx.cpp"
    source.write_text(r"""
#include <deep_ep/layout/ep/ubx_dispatch.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <map>
#include <random>
#include <set>
#include <utility>
#include <vector>
using namespace deep_ep::ubx;

int main() {
    static_assert(NextEpoch(0) == 1);
    static_assert(NextEpoch(0xfffffffeU) == 0xffffffffU);
    static_assert(NextEpoch(0xffffffffU) == 1);
    static_assert(NextEpoch(1) == 2);
    static_assert(kEpochOffset >= 32 && kEpochOffset + 32 <= 512);
    static_assert(kRouteData + kMaxTokens * kMaxTopk * 4 <= kRouteFlag);
    for (unsigned p : {16, 32, 64, 128, 256}) {
        for (unsigned cores = 16; cores <= 64; cores += 2) {
            const Workspace m(p, cores);
            assert(m.pack >= (8ULL << 30) + kAlignment);
            assert(m.landing == m.pack + 2 * m.packetBankBytes);
            assert(m.routes == m.landing + 2 * m.packetBankBytes);
            const auto routeEnd = m.routes + 2 * m.routeBankBytes;
            const auto maxPeerBias = uint64_t(p - 1) * 1024;
            assert(m.bytes % kAlignment == 0 && m.bytes >= routeEnd + maxPeerBias);
            if (p == 16) assert(m.packetBankBytes == 0);
            for (unsigned bank = 0; bank != 2; ++bank) {
                for (unsigned s = 0; s < p; ++s) {
                    assert(m.Route(bank, s) + kRouteStride <= m.routes + (bank + 1) * m.routeBankBytes);
                    // All four route replicas remain inside their 4-rank group.
                    for (unsigned h = 0; h < p / 16; ++h)
                        for (unsigned replica = 0; replica < 4; ++replica) {
                            const auto peer = RoutePeer(s, h, replica);
                            assert(peer / 16 == h && peer % 16 / 4 == replica && peer % 4 == s % 4);
                        }
                }
                assert(m.RouteTx(bank, 0) >= m.Route(bank, p - 1) + kRouteStride);
                assert(m.RouteTx(bank, cores - 1) + kRouteStride <= m.routes + (bank + 1) * m.routeBankBytes);
                assert(m.RouteTx(bank, cores - 1) + kRouteStride + maxPeerBias <= m.bytes);
                // Receiver planning uses only receiver-owned route TX slots.
                for (unsigned local : {1U, 3U, 1024U / p}) {
                    assert(m.PlanPrefixReady(bank) >= m.RouteTx(bank, cores / 2 - 1) + kRouteStride);
                    assert(m.PlanCount(bank, 0, local) >= m.PlanPrefixReady(bank) + 32);
                    for (unsigned s = 0; s < p; ++s) {
                        const auto address = m.PlanCount(bank, s, local);
                        assert(address % 32 == 0);
                        assert(address + local * 4 <= m.PlanCount(bank, s + 1, local));
                    }
                    assert(m.PlanCount(bank, p, local) <= m.PlanCountsReady(bank, 0));
                    for (unsigned receiver = 0; receiver < cores / 2; ++receiver)
                        assert(m.PlanCountsReady(bank, receiver) + 32 <=
                               m.RouteTx(bank, cores / 2 + receiver) + kRouteStride);
                }
                // Reserve disjoint whole-token intervals at each physical rank.
                std::map<unsigned, std::vector<std::pair<uint64_t, uint64_t>>> received;
                for (unsigned s = 0; s < p; ++s) {
                    std::vector<std::pair<uint64_t, uint64_t>> sent;
                    for (unsigned h = 0; h < p / 16; ++h) {
                        if (h == s / 16) continue;
                        for (unsigned g = 0; g < 2; ++g) {
                            auto begin = m.Pack(bank, s, h, g, 0);
                            auto end = m.Pack(bank, s, h, g, 255) + kTokenReserve;
                            assert(begin >= m.pack + bank * m.packetBankBytes);
                            assert(end <= m.pack + (bank + 1) * m.packetBankBytes);
                            sent.emplace_back(begin, end);
                            const auto peer = LandingPeer(s, h, g);
                            assert(peer / 16 == h && peer % 16 / 8 == g && peer % 8 == s % 8);
                            begin = m.Landing(bank, s, h, 0);
                            end = m.Landing(bank, s, h, 255) + kTokenReserve;
                            assert(begin >= m.landing + bank * m.packetBankBytes);
                            assert(end <= m.landing + (bank + 1) * m.packetBankBytes);
                            received[peer].emplace_back(begin, end);
                        }
                    }
                    std::sort(sent.begin(), sent.end());
                    for (unsigned i = 1; i < sent.size(); ++i) assert(sent[i - 1].second <= sent[i].first);
                }
                for (auto& entry : received) {
                    auto& slots = entry.second;
                    std::sort(slots.begin(), slots.end());
                    for (unsigned i = 1; i < slots.size(); ++i) assert(slots[i - 1].second <= slots[i].first);
                }
            }
            std::set<uint64_t> records;
            for (unsigned bank = 0; bank < 2; ++bank) {
                assert(records.insert(m.PlanPrefixReady(bank)).second);
                for (unsigned receiver = 0; receiver < cores / 2; ++receiver) {
                    const auto address = m.PlanCountsReady(bank, receiver);
                    assert(address + 32 + maxPeerBias <= m.bytes);
                    assert(records.insert(address).second);
                }
            }
        }
    }
    // Exhaust every hit pattern up to 9 tokens. Pairing may not cross a miss.
    for (unsigned n = 1; n <= 9; ++n) {
        for (unsigned mask = 0; mask < (1U << n); ++mask) {
            std::vector<int> routes(n);
            for (unsigned t = 0; t < n; ++t) routes[t] = (mask & (1U << t)) ? 16 : 0;
            unsigned cursor = 0, seen = 0;
            while (cursor < n) {
                const auto pair = NextPair(routes, cursor, n, 1, 1, 1, 0);
                if (!pair.count) break;
                assert(mask & (1U << pair.first));
                assert(!(seen & (1U << pair.first)));
                seen |= 1U << pair.first;
                const bool adjacent = pair.first + 1 < n && (mask & (1U << (pair.first + 1)));
                assert(pair.count == (adjacent ? 2U : 1U));
                if (pair.count == 2) {
                    assert(pair.second == pair.first + 1);
                    seen |= 1U << pair.second;
                }
            }
            assert(seen == mask);
        }
    }
    // Multi-host/top-k routing: exactly one transported copy per hit token/group,
    // including duplicated hits in a group.
    std::mt19937 rng(29);
    for (unsigned p : {16, 32, 64, 128, 256})
        for (unsigned topk : {1, 8, 16, 32}) {
            constexpr unsigned n = 256, local = 4;
            std::vector<int> routes(n * topk);
            for (auto& expert : routes) expert = int(rng() % (p * local));
            for (unsigned h = 0; h < p / 16; ++h)
                for (unsigned g = 0; g < 2; ++g) {
                    std::array<unsigned, n> copies{};
                    unsigned cursor = 0;
                    while (cursor < n) {
                        const auto pair = NextPair(routes, cursor, n, topk, local, h, g);
                        if (!pair.count) break;
                        ++copies[pair.first];
                        if (pair.count == 2) ++copies[pair.second];
                    }
                    for (unsigned t = 0; t < n; ++t) {
                        bool hit = false;
                        for (unsigned k = 0; k < topk; ++k) {
                            const unsigned e = unsigned(routes[t * topk + k]);
                            hit |= e >= (h * 16 + g * 8) * local && e < (h * 16 + g * 8 + 8) * local;
                        }
                        assert(copies[t] == unsigned(hit));
                    }
                }
        }
}
""")
    binary = tmp_path / "ubx"
    include = Path(__file__).resolve().parents[2] / "deep_ep" / "include"
    subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-I", str(include), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_ubx_route_counts_match_ll_output_order(tmp_path):
    """Compare native planning helpers with independently sorted received rows."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("Requires a C++17 compiler")
    source = tmp_path / "counts.cpp"
    source.write_text(r"""
#include <deep_ep/layout/ep/ubx_dispatch.hpp>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <random>
#include <tuple>
#include <vector>
using namespace deep_ep::ubx;
int main() {
    std::mt19937 rng(20261129);
    for (unsigned ranks : {16U, 32U, 64U, 128U, 256U})
    for (unsigned local : {1U, 3U, 1024U / ranks})
    for (unsigned cores : {16U, 56U, 64U})
    for (unsigned topk : {1U, 8U, 32U}) {
        const Workspace mem(ranks, cores);
        // Reuse the storage across changed routes/lengths and both banks.
        std::vector<uint32_t> gm(mem.routeBankBytes / 4U, 0xdeadbeefU);
        std::vector<uint32_t> counts(local + 2U, 0xabcdef01U);
        std::vector<uint32_t> prefix(ranks * local + 2U, 0xabcdef01U);
        std::vector<int64_t> totals(local + 2U, -7);
        for (unsigned round = 0; round < 3; ++round) {
            const unsigned rank = round == 0 ? 0U : (round == 1 ? ranks / 2U : ranks - 1U);
            const unsigned bank = round % 2;
            std::vector<std::vector<int32_t>> routes(ranks);
            std::vector<std::tuple<unsigned, unsigned, unsigned>> rows;
            for (unsigned s = 0; s < ranks; ++s) {
                // B<M, odd tails, maximum B and unequal B across source ranks.
                const unsigned n = s % 4 == 0 ? 256U : (s % 4 == 1 ? 32U : (s % 4 == 2 ? 7U : 1U));
                routes[s].resize(n * topk);
                for (unsigned i = 0; i < n * topk; ++i) {
                    // General routes, hotspot, then a destination with no rows.
                    const int32_t expert = round == 0 ? int32_t(rng() % (ranks * local)) :
                        (round == 1 ? int32_t(rank * local + (i % local)) : int32_t(i % local));
                    routes[s][i] = i % 19 == 0 ? -1 : expert;
                    if (routes[s][i] >= 0 && unsigned(routes[s][i]) / local == rank)
                        rows.emplace_back(unsigned(routes[s][i]) % local, s, i);
                }
            }
            // Execute source ownership out of order; receivers without sources
            // still have distinct ready slots (checked in the layout test).
            std::vector<unsigned> owners(ranks, 0);
            for (unsigned r = cores / 2; r-- > 0;)
                for (unsigned s = r; s < ranks; s += cores / 2) {
                    ++owners[s];
                    CountSource(routes[s], unsigned(routes[s].size()) / topk, topk, rank, local, counts.data() + 1);
                    const auto offset = (mem.PlanCount(bank, s, local) - mem.RouteTx(bank, cores / 2)) / 4;
                    std::copy_n(counts.data() + 1, local, gm.data() + offset);
                }
            for (auto ownersForSource : owners) assert(ownersForSource == 1);
            for (unsigned s = 0; s < ranks; ++s) {
                const auto offset = (mem.PlanCount(bank, s, local) - mem.RouteTx(bank, cores / 2)) / 4;
                for (unsigned e = 0; e < local; ++e) prefix[1 + e * ranks + s] = gm[offset + e];
            }
            BuildPrefix(prefix.data() + 1, totals.data() + 1, ranks, local);
            std::sort(rows.begin(), rows.end());
            size_t next = 0;
            for (unsigned e = 0; e < local; ++e) {
                const auto begin = next;
                for (unsigned s = 0; s < ranks; ++s) {
                    while (next < rows.size() && std::get<0>(rows[next]) == e && std::get<1>(rows[next]) == s) ++next;
                    assert(prefix[1 + e * ranks + s] == next);
                }
                assert(totals[1 + e] == int64_t(next - begin));
            }
            assert(next == rows.size());
            assert(counts.front() == 0xabcdef01U && counts.back() == 0xabcdef01U);
            assert(prefix.front() == 0xabcdef01U && prefix.back() == 0xabcdef01U);
            assert(totals.front() == -7 && totals.back() == -7);
        }
    }
}
""")
    binary = tmp_path / "counts"
    include = Path(__file__).resolve().parents[2] / "deep_ep" / "include"
    subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-I", str(include), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
