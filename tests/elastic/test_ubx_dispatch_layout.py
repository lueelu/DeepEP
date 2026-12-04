# Copyright (c) 2026, Lu Lu
"""Compile production UBX EP32 layout helpers; no CANN or transport simulation."""
from pathlib import Path
import shutil
import subprocess

import pytest


def _run_cpp(tmp_path, body):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("Requires a C++17 compiler")
    source = tmp_path / "ubx.cpp"
    source.write_text(r"""
#include <deep_ep/layout/ep/ubx_dispatch.hpp>
#include <algorithm>
#include <cassert>
#include <set>
#include <utility>
#include <vector>
using namespace deep_ep::ubx;
namespace native = deep_ep::ubx_native;
""" + body)
    binary = tmp_path / "ubx"
    include = Path(__file__).resolve().parents[2] / "deep_ep" / "include"
    subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-I", str(include), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_ubx_native_banks_routes_and_admission(tmp_path):
    _run_cpp(tmp_path, r"""
int main() {
    static_assert(NextEpoch(0U) == 1U && NextEpoch(1U) == 2U);
    static_assert(NextEpoch(0xfffffffeU) == 0xffffffffU && NextEpoch(0xffffffffU) == 1U);
    static_assert(kEpochOffset >= 32U && kEpochOffset + 32U <= 512U);
    static_assert(native::kRelaySlotBytes == 3776U && native::kLocalSlotBytes == 4096U);
    const Workspace workspace(32U, 56U);
    const uint64_t stageBegin = kOriginalBytes + kAlignment;
    assert(workspace.bytes >= stageBegin + 56U * deep_ep::rdma::kCoreBytes);
    for (unsigned bs : {32U, 64U, 128U}) {
        assert(Supported(32U, 56U, bs, 3584U, 8U, 384U, true));
        const BankLayout first(bs), second(bs, 1U);
        for (unsigned bank : {0U, 1U}) {
            const BankLayout m(bs, bank);
            const uint64_t base = uint64_t(bank) * kWindowBytes;
            assert(m.landing >= base + 32768U);
            assert(m.landing + 4ULL * bs * native::kRelaySlotBytes <= m.recv);
            assert(m.recv + native::LocalRecvBytes(bs) <= m.localRoutes);
            assert(m.localRoutes + native::LocalRouteCopyBytes(bs) <= m.routes);
            assert(m.routes + 4ULL * native::RouteRoundBytes(bs) <= m.plan);
            assert(m.plan + native::kDispatchPlanBytes <= m.descriptor);
            assert(m.descriptor + sizeof(native::DispatchOutputSegment) <= m.end);
            assert(m.end <= base + kWindowBytes && m.end <= stageBegin);
            // UBX indexes expert/source/original token, not LL expert ordinal q.
            for (unsigned expert = 0U; expert < 12U; ++expert)
                for (unsigned source = 0U; source < 32U; ++source) {
                    const uint64_t begin = native::LocalSlotOffset(expert, source, 0U, bs);
                    const uint64_t end = native::LocalSlotOffset(expert, source, bs-1U, bs) + 4096U;
                    assert(begin == (uint64_t(expert) * 32U + source) * bs * 4096U);
                    assert(end - begin == uint64_t(bs) * 4096U);
                    assert(m.recv + end <= m.localRoutes);
                }
            // Each source-group region keeps both host slices.
            for (unsigned group : {0U, 1U}) for (unsigned host : {0U, 1U}) {
                const unsigned source = host * 16U + group * 8U;
                const uint64_t start = m.Landing(source);
                assert(start == m.landing + (group * 2ULL + host) * bs * 3776U);
                assert(m.Landing(source, bs-1U) + 3776U == start + bs * 3776ULL);
            }
            std::set<std::pair<unsigned, uint64_t>> incoming;
            for (unsigned source = 0U; source < 16U; ++source) {
                assert(m.LocalRoute(source) == m.localRoutes +
                       uint64_t(source) * native::LocalRouteCopySlotBytes(bs));
                for (unsigned replica = 0U; replica < 4U; ++replica) {
                    const unsigned peer = replica * 4U + source % 4U;
                    assert(peer / 4U == replica);
                    assert(m.RouteRx(source) == m.RouteTx(source / 4U) + native::RouteIncomingOffset(bs));
                    assert(m.RouteRx(source) + native::RouteSlotBytes(bs) <= m.plan);
                    assert(incoming.emplace(peer, m.RouteRx(source)).second);
                }
            }
        }
        assert(first.end <= second.landing);
        assert(second.recv - first.recv == kWindowBytes);
        assert(second.plan - first.plan == kWindowBytes);
        assert(second.RouteRx(15U) - first.RouteRx(15U) == kWindowBytes);
    }
    for (unsigned ranks : {16U, 32U, 64U, 128U, 256U})
        for (unsigned cores : {16U, 28U, 56U, 64U})
            for (unsigned bs : {0U, 1U, 32U, 48U, 64U, 72U, 96U, 128U, 256U})
                assert(Supported(ranks, cores, bs, 3584U, 8U, 384U, true) ==
                       ((ranks == 16U || ranks == 32U) && cores == 56U && (bs == 32U || bs == 64U || bs == 128U)));
    assert(!Supported(32U, 56U, 32U, 4096U, 8U, 384U, true));
    assert(!Supported(32U, 56U, 32U, 3584U, 4U, 384U, true));
    assert(!Supported(32U, 56U, 32U, 3584U, 8U, 256U, true));
    assert(!Supported(32U, 56U, 32U, 3584U, 8U, 384U, false));
}
""")


def test_ubx_native_packet_intervals_and_task_ownership(tmp_path):
    _run_cpp(tmp_path, r"""
int main() {
    // Independent small-mask pairing oracle exercises production address/ownership.
    const BankLayout m(32U);
    for (unsigned mask = 0U; mask < (1U << 12U); ++mask) {
        std::vector<std::pair<unsigned, unsigned>> pairs;
        for (unsigned t = 0U; t < 12U;) {
            if (!(mask & (1U << t))) { ++t; continue; }
            const unsigned count = t+1U < 12U && (mask & (1U << (t+1U))) ? 2U : 1U;
            pairs.emplace_back(t, count); t += count;
        }
        unsigned seen = 0U, assigned = 0U;
        uint64_t previousEnd = m.Landing(16U);
        for (unsigned core = 0U; core < native::kPayloadGroupSenders; ++core) {
            const auto owned = native::OwnedTasks(unsigned(pairs.size()), core);
            assert(owned.first == assigned);
            for (unsigned i = owned.first; i < owned.first + owned.count; ++i) {
                const auto [token, count] = pairs[i];
                const uint64_t start = m.Landing(16U, token);
                const uint64_t bytes = uint64_t(count) * native::kPayloadBytes + 32U;
                assert(start >= previousEnd && bytes <= uint64_t(count) * native::kRelaySlotBytes);
                assert(start + bytes <= m.Landing(16U, token + count));
                for (unsigned j = 0U; j < count; ++j) {
                    assert(!(seen & (1U << (token+j)))); seen |= 1U << (token+j);
                }
                previousEnd = start + bytes;
            }
            assigned += owned.count;
        }
        assert(assigned == pairs.size() && seen == mask);
    }
    for (unsigned tasks = 0U; tasks <= native::kMaxTasks; ++tasks) {
        unsigned cursor = 0U, minimum = native::kMaxTasks, maximum = 0U;
        for (unsigned core = 0U; core < native::kPayloadGroupSenders; ++core) {
            const auto part = native::OwnedTasks(tasks, core);
            assert(part.first == cursor); cursor += part.count;
            minimum = std::min(minimum, part.count); maximum = std::max(maximum, part.count);
        }
        assert(cursor == tasks && maximum - minimum <= 1U);
    }
}
""")


def test_sgl_registered_bands_preserve_native_packet(tmp_path):
    _run_cpp(tmp_path, r"""
int main() {
    const unsigned offsets[] = {0U, SglPacketLayout::scales,
        SglPacketLayout::weights, SglPacketLayout::flag};
    for (unsigned n : {1U, 2U}) {
        const unsigned lengths[] = {n*3584U, n*128U, n*32U, 32U};
        std::vector<unsigned char> stage(SglPacketLayout::stride, 0xcd), gathered;
        for (unsigned band=0; band<4; ++band) {
            assert(offsets[band]+lengths[band] <= SglPacketLayout::stride);
            if (band<3) assert(offsets[band]+lengths[band] <= offsets[band+1]);
            for (unsigned i=0; i<lengths[band]; ++i)
                stage[offsets[band]+i] = (band*71U+i*13U)%251U;
            gathered.insert(gathered.end(), stage.begin()+offsets[band],
                            stage.begin()+offsets[band]+lengths[band]);
        }
        assert(gathered.size()==n*native::kPayloadBytes+32U);
        unsigned cursor=0;
        for (unsigned band=0; band<4; ++band)
            for (unsigned i=0; i<lengths[band]; ++i)
                assert(gathered[cursor++]==(band*71U+i*13U)%251U);
    }
    assert(native::kMaxOwnedTasks*SglPacketLayout::stride<=deep_ep::rdma::kCoreBytes);
    const uint64_t control=QueueControlOffset(56U);
    assert(control>=56ULL*deep_ep::rdma::kCoreBytes);
    for(unsigned core=0; core<56; ++core) {
        const uint64_t state=512U+core*kQueueStateStride;
        assert(state%64U==0U);
        assert(state+64U+64U*8U<=512U+(core+1U)*kQueueStateStride);
        assert(state+64U+64U*8U<=kQueueControlBytes);
    }
    assert(Workspace(32U,56U).bytes==kOriginalBytes+kAlignment+control+kQueueControlBytes);
}
""")
