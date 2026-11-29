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
            assert(m.controls == m.routes + 2 * m.routeBankBytes);
            assert(m.bytes % kAlignment == 0 && m.bytes >= m.controls + 4 * m.controlPhaseBytes);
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
                assert(m.RouteTx(bank, cores - 1) + kRouteStride <= m.controls);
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
            for (unsigned epoch : {1, 2})
                for (unsigned phase = 0; phase < 2; ++phase)
                    for (unsigned record = 0; record < cores + p + 2; ++record) {
                        const auto address = m.Control(epoch, phase, record);
                        assert(address >= m.controls && address + 512 <= m.bytes);
                        assert(records.insert(address).second);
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
