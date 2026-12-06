"""CPU verification of M1 Dispatch combine metadata against an independent route oracle.

Exercises the production zero_combine_meta.h helpers, actual RunZeroSender<true>
with delayed DMA + direct-only S_MTE3 guard, ValidateZeroRelayHeader, and
ProduceZeroCountsWithCombineMeta count-frame pair_mask/source_plan generation.
"""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _compile_and_run(tmp_path: Path, name: str, code: str) -> None:
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17 compiler")
    src = tmp_path / f"{name}.cpp"
    exe = tmp_path / name
    src.write_text(code, encoding="utf-8")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-fno-strict-aliasing",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(ROOT / "deep_ep/include"),
            "-I",
            str(ROOT / "tests/elastic/fixtures"),
            str(src),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_combine_metadata_full_route_oracle(tmp_path):
    sender = (ROOT / "deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_zero_send.hpp").read_text()
    begin = sender.index("template<class Routes,class Counts>\n__aicore__ inline bool BuildZeroTokenHeader")
    end = sender.index("\ntemplate<bool kEmitCombineMeta=false,class Trace>", begin)
    planner = sender[begin:end]

    code = (
        r'''
#include "ep16_zero_cpu.hpp"
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <cmath>
#include <cstring>
#include <map>

struct Words {
    uint32_t* p;
    uint32_t GetValue(uint32_t i) const { return p[i]; }
    void SetValue(uint32_t i, uint32_t v) const { p[i] = v; }
};
struct BytesOut {
    uint8_t* p;
    uint8_t GetValue(uint32_t i) const { return p[i]; }
    void SetValue(uint32_t i, uint8_t v) const { p[i] = v; }
};
'''
        + planner
        + r'''

static uint32_t FloatBits(float f) {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    return u;
}

int main() {
    // 1. Validate PackIdentityTrailer handles invalid IDs without uint16 truncation (e.g. 65536, -1, 384).
    {
        std::array<uint32_t, 12 * 8> badRoutes{};
        badRoutes.fill(0xFFFFFFFFU);
        const uint32_t sample[8] = {0U, 383U, 384U, 65536U, 0xFFFFFFFFU, 7U, 100000U, 24U};
        for (uint32_t k = 0U; k < 8U; ++k) badRoutes[11U * 8U + k] = sample[k];
        Words r{badRoutes.data()};
        u::zero::IdentityTrailer tr{};
        u::zero::PackIdentityTrailer(r, 5U, 11U, tr);
        assert(tr.token_id == 11U && tr.source_rank == 5U && tr.version == 1U && tr.reserved == 0U);
        assert(tr.expert_id[0] == 0U && tr.expert_id[1] == 383U);
        assert(tr.expert_id[2] == u::zero::kInvalidExpertId);
        assert(tr.expert_id[3] == u::zero::kInvalidExpertId);
        assert(tr.expert_id[4] == u::zero::kInvalidExpertId);
        assert(tr.expert_id[5] == 7U);
        assert(tr.expert_id[6] == u::zero::kInvalidExpertId);
        assert(tr.expert_id[7] == 24U);
    }

    // 2. Validate ValidateZeroRelayHeader with and without IdentityTrailer at [4032, 4064).
    {
        std::array<uint32_t, 24> tail{};
        tail[0] = 1U;
        tail[1] = u::zero::Descriptor(32U, u::zero::TwoHopTargetRank(0U, 0U), 3U, 0U, 0U);
        // Non-zero identity trailer in words 16..23 ([4032, 4064)).
        tail[16] = 17U;
        tail[22] = 1U;
        Words h{tail.data()};
        assert(!ValidateZeroRelayHeader(h, 32U, 0U, false));
        assert(ValidateZeroRelayHeader(h, 32U, 0U, true));
        // Corrupting reserved [4004, 4032) word 15 must still fail even with trailer enabled.
        tail[15] = 1U;
        assert(!ValidateZeroRelayHeader(h, 32U, 0U, true));
    }

    // 3. Full 16-rank oracle across BS32/64/128 and 6 route patterns:
    //    mode 0: all invalid; mode 1: concentrated on rank 15; mode 2: all TwoHop;
    //    mode 3: paired-rank local + TwoHop; mode 4: multiple experts on same rank; mode 5: pseudo-random.
    std::mt19937 rng(20261206U);
    for (uint32_t bs : {32U, 64U, 128U}) {
        for (uint32_t mode = 0U; mode < 6U; ++mode) {
            struct OracleRow {
                uint32_t source, token, k, weightBits, expert;
            };
            std::array<std::array<std::vector<OracleRow>, 24>, 16> oracle;
            std::array<std::map<uint32_t, std::array<uint8_t, 4096>>, 16> wireRecv;
            std::array<std::array<uint32_t, 2048>, 16> countSnap{};
            std::array<std::vector<uint32_t>, 16> sourcePlans;
            std::array<std::vector<uint8_t>, 16> sentPairMasks;

            for (uint32_t s = 0U; s < 16U; ++s) {
                std::vector<uint32_t> routes(bs * 8U, 0xFFFFFFFFU);
                std::vector<uint32_t> weights(bs * 8U, 0U);
                for (uint32_t t = 0U; t < bs; ++t) {
                    std::array<uint32_t, 8> picked{};
                    picked.fill(0xFFFFFFFFU);
                    for (uint32_t k = 0U; k < 8U; ++k) {
                        float w = ((s + t + k) % 3U == 0U ? -0.125f : 0.25f) * float(k + 1U) / float(t + 1U);
                        if (mode == 5U && (t + k) % 11U == 0U) w = 0.0f;
                        weights[t * 8U + k] = FloatBits(w);
                        if (mode == 0U) continue;
                        uint32_t e = 0xFFFFFFFFU;
                        if (mode == 1U) {
                            if (k == 0U) e = 15U * 24U + 23U;
                        } else if (mode == 2U) {
                            e = u::zero::TwoHopTargetRank(s, k % 6U) * 24U + k;
                        } else if (mode == 3U) {
                            uint32_t dst = (k < 2U) ? (s ^ 2U) : u::zero::TwoHopTargetRank(s, (k - 2U) % 6U);
                            e = dst * 24U + k;
                        } else if (mode == 4U) {
                            // 4 experts on paired rank + 4 experts on self rank.
                            uint32_t dst = (k < 4U) ? (s ^ 2U) : s;
                            e = dst * 24U + (t + k) % 24U;
                        } else {
                            if (rng() % 9U == 0U) continue;
                            for (uint32_t tries = 0U; tries < 32U; ++tries) {
                                uint32_t cand = rng() % 384U;
                                bool dup = false;
                                for (uint32_t j = 0U; j < k; ++j) if (picked[j] == cand) dup = true;
                                if (!dup) { e = cand; break; }
                            }
                        }
                        if (e < 384U) {
                            picked[k] = e;
                            routes[t * 8U + k] = e;
                            oracle[e / 24U][e % 24U].push_back({s, t, k, weights[t * 8U + k], e});
                        }
                    }
                }

                // Produce source_plan & pair_mask using production BuildCombinePlans.
                sourcePlans[s].assign(bs, 0U);
                sentPairMasks[s].assign(bs, 0U);
                Words rW{routes.data()}, spW{sourcePlans[s].data()};
                BytesOut pmW{sentPairMasks[s].data()};
                u::zero::BuildCombinePlans(rW, bs, s, spW, pmW);

                // Verify source_plan & pair_mask independently against routes.
                for (uint32_t t = 0U; t < bs; ++t) {
                    uint32_t expValid = 0U, expPair = 0U;
                    for (uint32_t k = 0U; k < 8U; ++k) {
                        uint32_t e = routes[t * 8U + k];
                        if (e >= 384U) continue;
                        expValid |= (1U << k);
                        uint32_t dst = e / 24U;
                        if (dst == (s ^ 2U) || u::zero::TwoHop(s, dst)) expPair |= (1U << k);
                    }
                    assert(sourcePlans[s][t] == (expValid | (expPair << 8U)));
                    assert(sentPairMasks[s][t] == uint8_t(expPair));
                }

                // Build 4096 B packets with weights[8] at 3936 and IdentityTrailer at 4032.
                uint32_t seen[384]{};
                Words hW{seen};
                for (uint32_t t = 0U; t < bs; ++t) {
                    uint32_t header[9], direct[8], directCount = 0U;
                    assert(BuildZeroTokenHeader(rW, hW, bs, s, t, header, direct, directCount));
                    if (!header[0] && !directCount) continue;
                    std::array<uint8_t, 4096> pkt{};
                    std::memcpy(pkt.data() + 3936U, &weights[t * 8U], 32U);
                    if (header[0]) std::memcpy(pkt.data() + u::zero::kHeaderPhysical, header, 36U);
                    u::zero::IdentityTrailer tr{};
                    u::zero::PackIdentityTrailer(rW, s, t, tr);
                    std::memcpy(pkt.data() + u::zero::kIdentityTrailerPhysical, &tr, 32U);
                    for (uint32_t i = 0U; i < directCount + header[0]; ++i) {
                        uint32_t desc = (i < directCount) ? direct[i] : header[1U + i - directCount];
                        uint32_t dst = desc & 15U;
                        uint32_t slot = desc >> 4U;
                        uint32_t localE = (slot / bs) / 16U;
                        assert(wireRecv[dst].emplace(slot, pkt).second);
                        ++countSnap[dst][s * 128U + localE];
                    }
                }
            }

            // Receiver side: strip 8x32 B flags to 3840 B UB payload and decode RowMeta.
            for (uint32_t d = 0U; d < 16U; ++d) {
                std::array<uint32_t, 384> prefix{};
                auto asBytes = [](auto& x) { return AscendC::LocalTensor<uint8_t>{reinterpret_cast<uint8_t*>(x.data())}; };
                AscendC::MicroAPI::readStart = countSnap[d].data();
                AscendC::MicroAPI::readWords = 2048U;
                u::SmallCountPrefix384(asBytes(countSnap[d]), asBytes(prefix));
                const uint32_t total = prefix[383U];

                std::vector<OracleRow> flatOracle;
                for (uint32_t e = 0U; e < 24U; ++e) {
                    for (uint32_t s = 0U; s < 16U; ++s) {
                        for (const auto& row : oracle[d][e]) {
                            if (row.source == s) flatOracle.push_back(row);
                        }
                    }
                }
                assert(total == flatOracle.size());

                std::vector<u::zero::RowMeta> decoded(total);
                for (uint32_t core = 0U; core < 32U; ++core) {
                    u::ZeroReceiverRange range(total, core);
                    std::array<uint32_t, 512> tasks{};
                    AscendC::MicroAPI::readStart = prefix.data();
                    AscendC::MicroAPI::readWords = 384U;
                    u::SmallReceiveTasks384(asBytes(prefix), asBytes(tasks), range.begin, range.tasks, bs);
                    for (uint32_t i = 0U; i < range.tasks; ++i) {
                        const uint32_t denseRow = range.begin + i;
                        const auto& wire = wireRecv[d].at(tasks[i]);
                        // Simulate ReceiverDeviceIo::Load stripping 8 x 32 B flags into 3840 B contiguous UB.
                        std::array<uint8_t, 3840> stripped{};
                        for (uint32_t f = 0U; f < 8U; ++f) {
                            std::memcpy(stripped.data() + f * 480U, wire.data() + f * 512U, 480U);
                        }
                        u::zero::IdentityTrailer tr{};
                        uint32_t wBits[8]{};
                        std::memcpy(&tr, stripped.data() + u::zero::kIdentityTrailerUbOffset, 32U);
                        std::memcpy(wBits, stripped.data() + u::zero::kWeightsUbOffset, 32U);
                        assert(u::zero::DecodeRowMeta(d, bs, tasks[i], tr, wBits, decoded[denseRow]));
                    }
                }

                for (uint32_t r = 0U; r < total; ++r) {
                    assert(decoded[r].source_rank == flatOracle[r].source);
                    assert(decoded[r].token_id == flatOracle[r].token);
                    assert(decoded[r].topk_slot == flatOracle[r].k);
                    assert(decoded[r].weight_bits == flatOracle[r].weightBits);
                    assert(decoded[r].expert_id == flatOracle[r].expert);
                    assert(decoded[r].reserved[0] == 0U && decoded[r].reserved[1] == 0U && decoded[r].reserved[2] == 0U);
                }
            }
        }
    }
    return 0;
}
'''
    )
    _compile_and_run(tmp_path, "combine_meta_oracle", code)


def test_actual_zero_sender_emits_identity_and_syncs_direct_only(tmp_path):
    """Run actual RunZeroSender<true> with delayed DMA and verify direct-only S_MTE3."""
    header = (ROOT / "deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_zero_send.hpp").read_text()
    production = header[header.index("namespace deep_ep::ubx_dispatch_ep16 {"):]

    code = (
        r'''
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <deep_ep/impls/ep/ubx_ep16/local_sender_engine.h>
#include <array>
#include <cassert>
#include <cstring>
#include <functional>
#include <map>
#include <vector>
#define __aicore__
#define __gm__
#define PIPE_V 0
#define __ubuf__
#define __VEC_SCOPE__ if(true)
#define EP_DEVICE_ASSERT(x) assert(x)
#define DEEPEP_EP16_ZERO_DEBUG_VALIDATE 1
namespace ep = deep_ep::ubx_ep16;
namespace model {
struct Copy { uint64_t dst; const uint8_t* src; unsigned size; };
std::map<uint64_t, std::vector<uint8_t>> gm;
std::vector<Copy> output;
std::vector<std::function<void()>> input;
bool scalarPublished = true;
uint8_t* payloadBegin = nullptr;
void Flush() {
    for (auto c : output) gm[c.dst] = std::vector<uint8_t>(c.src, c.src + c.size);
    output.clear();
}
void Load() {
    for (auto& f : input) f();
    input.clear();
}
}
namespace AscendC {
enum class CMPMODE { LT, GE };
namespace MicroAPI {
template<class T> struct RegTensor { T v[256]{}; };
struct MaskReg { bool v[256]{}; };
enum class HistogramsBinType { BIN0 };
enum class HistogramsType { FREQUENCY };
template<class T> MaskReg CreateMask() { MaskReg m; for (unsigned i = 0; i < 256 / sizeof(T); ++i) m.v[i] = true; return m; }
template<class T> MaskReg UpdateMask(uint32_t& n) { MaskReg m; for (unsigned i = 0; i < n; ++i) m.v[i] = true; return m; }
template<class T, class V> void Arange(RegTensor<T>& d, V n) { for (unsigned i = 0; i < 256 / sizeof(T); ++i) d.v[i] = n + i; }
template<class T, class V> void Duplicate(RegTensor<T>& d, V n) { for (auto& x : d.v) x = T(n); }
template<class T> void DataCopy(RegTensor<T>& d, const T* p) { for (unsigned i = 0; i < 256 / sizeof(T); ++i) d.v[i] = p[i]; }
template<class T> void DataCopy(T* p, const RegTensor<T>& d, MaskReg m) { for (unsigned i = 0; i < 256 / sizeof(T); ++i) if (m.v[i]) p[i] = d.v[i]; }
template<class T, CMPMODE C, class V> void Compares(MaskReg& out, const RegTensor<T>& a, V b, MaskReg m) {
    for (unsigned i = 0; i < 256; ++i) out.v[i] = m.v[i] && (C == CMPMODE::LT ? a.v[i] < T(b) : a.v[i] >= T(b));
}
inline void And(MaskReg& out, MaskReg a, MaskReg b, MaskReg m) { for (unsigned i = 0; i < 256; ++i) out.v[i] = m.v[i] && a.v[i] && b.v[i]; }
template<class T, class V> void Adds(RegTensor<T>& d, const RegTensor<T>& a, V b, MaskReg m) { for (unsigned i = 0; i < 256; ++i) if (m.v[i]) d.v[i] = a.v[i] + T(b); }
template<class T> void Select(RegTensor<T>& d, RegTensor<T> a, RegTensor<T> b, MaskReg m) { for (unsigned i = 0; i < 256 / sizeof(T); ++i) d.v[i] = m.v[i] ? a.v[i] : b.v[i]; }
template<class D, class S> void Pack(RegTensor<D>& d, const RegTensor<S>& s) { for (unsigned i = 0; i < 256 / sizeof(S); ++i) d.v[i] = D(s.v[i]); }
template<class D, class S> void UnPack(RegTensor<D>& d, const RegTensor<S>& s) { for (unsigned i = 0; i < 256 / sizeof(D); ++i) d.v[i] = D(s.v[i]); }
template<class I, class O, HistogramsBinType, HistogramsType> void Histograms(RegTensor<O>& out, const RegTensor<I>& in, MaskReg m) {
    for (unsigned i = 0; i < 256 / sizeof(I); ++i) if (m.v[i] && in.v[i] < 128) ++out.v[in.v[i]];
}
}
enum class HardEvent { MTE2_S, V_S, S_MTE3, S_V };
template<int> void PipeBarrier() {}
template<class T> struct LocalTensor {
    T* p;
    T* GetPhyAddr() const { return p; }
    LocalTensor operator[](unsigned n) const { return {p + n}; }
    template<class U> LocalTensor<U> ReinterpretCast() const { return {reinterpret_cast<U*>(p)}; }
    T GetValue(unsigned i) const { T v; std::memcpy(&v, p + i, sizeof(T)); return v; }
    void SetValue(unsigned i, T v) const {
        auto* b = reinterpret_cast<uint8_t*>(p + i);
        if (model::payloadBegin && b >= model::payloadBegin && b < model::payloadBegin + 8 * 4096) {
            model::scalarPublished = false;
        }
        std::memcpy(p + i, &v, sizeof(T));
    }
};
}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch { uint32_t value; };
template<AscendC::HardEvent E> void Sync() {
    if constexpr (E == AscendC::HardEvent::S_MTE3) model::scalarPublished = true;
}
}
namespace deep_ep::ubx_dispatch_ep16 {
namespace u = deep_ep::ubx_ep16;
struct Trace { void Mark(int) {} };
void ReadGm(uint64_t addr, AscendC::LocalTensor<uint8_t> dst, unsigned n) {
    auto it = model::gm.find(addr);
    if (it != model::gm.end()) std::memcpy(dst.p, it->second.data(), n);
    else std::memcpy(dst.p, reinterpret_cast<void*>(addr), n);
}
void CopyInGm(uint64_t addr, AscendC::LocalTensor<uint8_t> dst, unsigned n) {
    model::input.push_back([=]() { std::memcpy(dst.p, model::gm.at(addr).data(), n); });
}
void CopyOutGm(uint64_t addr, AscendC::LocalTensor<uint8_t> src, unsigned n) {
    // Assert S_MTE3 published scalar IdentityTrailer even on direct-only tokens!
    assert(model::scalarPublished);
    model::output.push_back({addr, src.p, n});
}
bool TryLocalRoute(uint64_t, unsigned, AscendC::LocalTensor<uint8_t>, u::VectorEpoch&) { return false; }
void WaitLocalRoute(uint64_t, unsigned, AscendC::LocalTensor<uint8_t>, u::VectorEpoch&) {}
struct LocalSenderIo {
    AscendC::LocalTensor<uint8_t> w, tokens;
    const u::ZeroBankLayout* mem;
    u::VectorEpoch* epoch;
    void BeginTokens() {}
    void InitializeToken(unsigned off) {
        std::memset(w.p + off + 3968U, 0, 96U);
        for (unsigned f = 0; f < 8; ++f) {
            for (unsigned i = 0; i < 8; ++i) {
                std::memcpy(w.p + off + f * 512U + 480U + i * 4U, &epoch->value, 4U);
            }
        }
    }
    void Acquire(unsigned) { model::Flush(); }
    void TokenInitReady(unsigned) {}
    void ReadTokenBlocks(uint64_t src, unsigned off, uint16_t blocks, unsigned bytes, unsigned dstStride, uint8_t pad) {
        model::input.push_back([=]() {
            const auto* s = reinterpret_cast<const uint8_t*>(src);
            for (unsigned b = 0; b < blocks; ++b) {
                std::memcpy(w.p + off + b * (bytes + dstStride * 32U), s + b * bytes, bytes);
                if (pad) std::memset(w.p + off + b * (bytes + dstStride * 32U) + bytes, 0, pad);
            }
        });
    }
    void TokenLoaded(unsigned) {}
    void WaitLoad(unsigned) { model::Load(); }
    void Record(unsigned) { model::Flush(); }
    void FinishTokenLoads() { model::Load(); }
    void FinishTokenWrites() { model::Flush(); }
};
}
'''
        + production
        + r'''
int main() {
    constexpr uint32_t bs = 32U;
    std::array<uint64_t, 16> bases{};
    for (uint32_t r = 0; r < 16; ++r) bases[r] = (uint64_t(r + 1U) << 40U);
    // Token 0: direct-only (self rank 0, paired rank 2); Token 1: two-hop (rank 6).
    std::vector<uint32_t> routes(bs * 8U, 0xFFFFFFFFU);
    routes[0] = 0U * 24U + 5U;    // direct self
    routes[1] = 2U * 24U + 3U;    // direct paired
    routes[8] = 6U * 24U + 11U;   // two-hop from rank 0
    std::vector<uint8_t> hidden(bs * 3584U, 0x33);
    std::vector<uint8_t> scales(bs * 112U, 0x44);
    std::vector<uint32_t> weights(bs * 8U, 0x3F800000U);

    ep::ZeroBankLayout mem(bs, 0U);
    // Seed empty paired bitmap at countRecv[2] + 96 so relay loop exits cleanly.
    const uint64_t cf = bases[0] + mem.countRecv + 2U * 512U;
    model::gm[cf + 96U] = std::vector<uint8_t>(32U, 0U);

    std::vector<uint8_t> ub(ep::kLocalWorkspaceBytes, 0U);
    model::payloadBegin = ub.data() + ep::kLocalTokenOffset;
    ep::VectorEpoch epoch{7U};
    ep::LocalSenderLaunchArgs args{
        reinterpret_cast<uint64_t>(routes.data()),
        reinterpret_cast<uint64_t>(hidden.data()),
        reinterpret_cast<uint64_t>(scales.data()),
        reinterpret_cast<uint64_t>(weights.data()),
        reinterpret_cast<uint64_t>(bases.data()),
        0U, bs};
    deep_ep::ubx_dispatch_ep16::Trace trace;
    deep_ep::ubx_dispatch_ep16::RunZeroSender<true>(args, 0U, mem, {ub.data()}, epoch, trace);

    // Verify direct-only token 0 landed on rank 0 slot and carries IdentityTrailer at 4032.
    const uint32_t slot0 = ep::zero::Slot(bs, 5U, 0U, 0U);
    const auto& pkt0 = model::gm.at(bases[0] + mem.recv + uint64_t(slot0) * 4096U);
    ep::zero::IdentityTrailer tr0{};
    std::memcpy(&tr0, pkt0.data() + ep::zero::kIdentityTrailerPhysical, 32U);
    assert(tr0.token_id == 0U && tr0.source_rank == 0U && tr0.version == 1U);
    assert(tr0.expert_id[0] == 5U && tr0.expert_id[1] == 2U * 24U + 3U && tr0.expert_id[2] == 0xFFFFU);

    // Verify two-hop token 1 landed in paired mirror[1] with both RelayHeader and IdentityTrailer.
    const auto& pkt1 = model::gm.at(bases[2] + mem.mirror + 1U * 4096U);
    ep::zero::IdentityTrailer tr1{};
    std::memcpy(&tr1, pkt1.data() + ep::zero::kIdentityTrailerPhysical, 32U);
    assert(tr1.token_id == 1U && tr1.source_rank == 0U && tr1.version == 1U);
    assert(tr1.expert_id[0] == 6U * 24U + 11U && tr1.expert_id[1] == 0xFFFFU);
    return 0;
}
'''
    )
    _compile_and_run(tmp_path, "zero_sender_combine_meta", code)


def test_actual_vector_combine_plans(tmp_path):
    """Verify BuildCombinePlansVector matches scalar BuildCombinePlans bit-for-bit across all ranks/BS/modes."""
    path = ROOT / "deep_ep/include/deep_ep/impls/ep/ubx_ep16"
    vsa = (path / "vector_send_addresses.h").read_text()
    helper = vsa[vsa.index("__simd_callee__ inline void RelayExpertRank"):vsa.index("// recv偏移")]
    zbm = (path / "zero_bitmap.h").read_text()
    production = (
        "namespace deep_ep::ubx_ep16 { constexpr unsigned kExpertsPerRank=24;\n"
        + helper
        + "}\n"
        + zbm[zbm.index("namespace deep_ep::ubx_ep16 {"):]
    )
    code = (
        r'''
#define __aicore__
#define __simd_callee__
#define __ubuf__
#define __VEC_SCOPE__ if(true)
#define PIPE_V 0
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <deep_ep/impls/ep/ubx_ep16/zero_combine_meta.h>
namespace AscendC {
enum class CMPMODE{LT,GE,NE};
template<int>void PipeBarrier(){}
template<class T>struct LocalTensor{T* p;T* GetPhyAddr()const{return p;}
 LocalTensor operator[](unsigned i)const{return {p+i};}
 template<class Q>LocalTensor<Q>ReinterpretCast()const{return {reinterpret_cast<Q*>(p)};}
 T GetValue(unsigned i)const{T x;std::memcpy(&x,p+i,sizeof(T));return x;}
 void SetValue(unsigned i,T x)const{std::memcpy(p+i,&x,sizeof(T));}
};
namespace MicroAPI {
template<class T>struct RegTensor{T v[64]{};};
struct MaskReg{bool v[64]{};};
template<class T>MaskReg CreateMask(){MaskReg m;for(auto& x:m.v)x=true;return m;}
template<class T,class V>void Arange(RegTensor<T>& d,V n){for(unsigned i=0;i<64;++i)d.v[i]=n+i;}
template<class T,class V>void Duplicate(RegTensor<T>& d,V n){for(auto& x:d.v)x=T(n);}
template<class T>void Duplicate(RegTensor<T>& d,RegTensor<T> n,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=n.v[0];}
template<class T>void DataCopy(RegTensor<T>& d,const T* p){std::memcpy(d.v,p,256);}
template<class T,CMPMODE C,class V>void Compares(MaskReg& d,RegTensor<T> a,V b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]&&(C==CMPMODE::LT?a.v[i]<T(b):C==CMPMODE::GE?a.v[i]>=T(b):a.v[i]!=T(b));}
void And(MaskReg& d,MaskReg a,MaskReg b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]&&a.v[i]&&b.v[i];}
#define BINARY(NAME,OP) template<class T>void NAME(RegTensor<T>& d,RegTensor<T> a,RegTensor<T> b,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i] OP b.v[i];}
BINARY(And,&) BINARY(Or,|) BINARY(Mul,*)
#define SCALAR(NAME,OP) template<class T,class V>void NAME(RegTensor<T>& d,RegTensor<T> a,V b,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i] OP b;}
SCALAR(Adds,+) SCALAR(ShiftRights,>>) SCALAR(ShiftLefts,<<)
template<class T,class V>void Muls(RegTensor<T>& d,RegTensor<T> a,V b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]?a.v[i]*b:T(0);}
template<class T>void Select(RegTensor<T>& d,RegTensor<T> a,RegTensor<T> b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]?a.v[i]:b.v[i];}
template<class T>void Gather(RegTensor<T>& d,RegTensor<T> a,RegTensor<uint32_t> ix){for(unsigned i=0;i<64;++i){assert(ix.v[i]<64);d.v[i]=a.v[ix.v[i]];}}
template<class T>void ReduceSum(RegTensor<T>& d,RegTensor<T> a,MaskReg m){T s=0;for(unsigned i=0;i<64;++i)if(m.v[i])s+=a.v[i];d.v[0]=s;}
template<class T>void DataCopyScatter(T* p,RegTensor<T> a,RegTensor<uint32_t> ix,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i]){assert(ix.v[i]<128);p[ix.v[i]]=a.v[i];}}
}}
'''
        + production
        + r'''
int main() {
    namespace z = deep_ep::ubx_ep16::zero;
    for (unsigned rank = 0; rank < 16; ++rank) {
        for (unsigned bs : {32U, 64U, 128U}) {
            for (unsigned mode = 0; mode < 7; ++mode) {
                std::array<uint32_t, 1024> routes;
                routes.fill(~0U);
                for (unsigned t = 0; t < bs; ++t) {
                    for (unsigned k = 0; k < 8; ++k) {
                        unsigned e = ~0U;
                        if (mode == 1) e = (t * 29 + k * 47 + rank * 11) % 384;
                        if (mode == 2) e = (t + k) % 2 ? 384U : 0xffffffffU;
                        if (mode == 3) e = (rank ^ 2U) * 24U + k;
                        if (mode == 4) e = (rank ^ 3U) * 24U + k;
                        if (mode == 5) e = (((rank / 4 + 1) % 4) * 4 + ((rank ^ 2) & 2) + (k % 2)) * 24 + k;
                        if (mode == 6) e = (t * 131 + k * 13 + rank * 7) % 512;
                        routes[t * 8 + k] = e;
                    }
                }
                std::array<uint32_t, 136> spVec{};
                spVec.fill(0xa5a5a5a5U);
                std::array<uint8_t, 160> pmVec{};
                pmVec.fill(0x5aU);
                deep_ep::ubx_ep16::BuildCombinePlansVector(
                    {reinterpret_cast<uint8_t*>(routes.data())},
                    bs, rank,
                    {reinterpret_cast<uint8_t*>(spVec.data() + 4)},
                    {pmVec.data() + 16});

                std::array<uint32_t, 128> spRef{};
                std::array<uint8_t, 128> pmRef{};
                AscendC::LocalTensor<uint32_t> rView{routes.data()};
                AscendC::LocalTensor<uint32_t> spView{spRef.data()};
                AscendC::LocalTensor<uint8_t> pmView{pmRef.data()};
                z::BuildCombinePlans(rView, bs, rank, spView, pmView);

                for (unsigned i = 0; i < 4; ++i) assert(spVec[i] == 0xa5a5a5a5U);
                for (unsigned i = bs; i < 132; ++i) assert(spVec[4 + i] == 0xa5a5a5a5U);
                for (unsigned i = 0; i < 16; ++i) assert(pmVec[i] == 0x5aU);
                for (unsigned i = bs; i < 144; ++i) assert(pmVec[16 + i] == 0x5aU);
                for (unsigned t = 0; t < bs; ++t) {
                    assert(spVec[4 + t] == spRef[t]);
                    assert(pmVec[16 + t] == pmRef[t]);
                }
            }
        }
    }
    return 0;
}
'''
    )
    _compile_and_run(tmp_path, "vector_combine_plans", code)
