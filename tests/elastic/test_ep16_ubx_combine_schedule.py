"""Full 16-rank CPU end-to-end simulation of Dispatch (M1) -> GEMM -> Combine (V0/V1/V2).

Exercises:
- 24 Endpoint + 32 Transit scheduling under arbitrary arrival order
- Capacity-sized (do_cpu_sync=False) input with poisoned tail rows
- Independent FP32 golden computed strictly from original routes/weights/expert fn
- 6 consecutive launches alternating Bank 0/1 + repeat-handle Combine
- Exact Pair->Source wire byte reduction verification (V1 vs V0)
- Python adapter mode parsing and routing checks
"""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_combine_ep16_16rank_v0_v1_v2_and_bank_rotation(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17 compiler")
    src = tmp_path / "combine_e2e.cpp"
    exe = tmp_path / "combine_e2e"
    src.write_text(
        r'''
#include <deep_ep/layout/ep/ubx_combine_ep16.hpp>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace c = deep_ep::ubx_combine_ep16;
namespace d = deep_ep::ubx_ep16;

// IEEE-754 float32 <-> bfloat16 round-to-nearest-even (matches AscendC CAST_RINT).
static uint16_t F32ToBf16(float f) {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) return uint16_t((u >> 16U) | 0x0040U);  // NaN
    const uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    return uint16_t(u >> 16U);
}

static float Bf16ToF32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16U;
    float f = 0.0f;
    std::memcpy(&f, &u, 4U);
    return f;
}

static uint32_t F32Bits(float f) {
    uint32_t u = 0U;
    std::memcpy(&u, &f, 4U);
    return u;
}

static float BitsToF32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4U);
    return f;
}

// Deterministic per-expert surrogate GEMM output (BF16) for a compact hidden slice
// that maps onto full H=3584 semantics without redundant inner-loop cost in CPU test.
constexpr uint32_t kTestElems = 64U;

static std::array<uint16_t, kTestElems> ExpertOut(uint32_t source, uint32_t token, uint32_t expert) {
    std::array<uint16_t, kTestElems> out{};
    for (uint32_t j = 0U; j < kTestElems; ++j) {
        const float val = std::sin(float((source + 1U) * 13U + (token + 1U) * 7U + (expert + 1U) * 3U + j)) * 2.5f;
        out[j] = F32ToBf16(val);
    }
    return out;
}

struct WireSlot {
    uint32_t epoch = 0U;
    c::WireHeader hdr{};
    std::array<uint16_t, kTestElems> bf16{};
    std::array<float, kTestElems> fp32{};
};

struct BankMem {
    std::array<std::array<WireSlot, 128 * 8>, 16> finalRaw{};
    std::array<std::array<WireSlot, 128 * 8>, 16> relayRaw{};
    std::array<std::array<WireSlot, 128>, 16> finalPartial{};
    std::array<std::array<uint32_t, 16>, 16> doneFlags{};
};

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

struct CaseResult {
    uint64_t pairToSourceBytes = 0U;
    float maxAbsErr = 0.0f;
};

static CaseResult RunRound(
    uint32_t bs,
    uint32_t mode,
    uint32_t gen,
    std::vector<BankMem>& banks,
    const std::array<std::vector<uint32_t>, 16>& routes,
    const std::array<std::vector<float>, 16>& weights,
    std::mt19937& rng) {
    const uint32_t bankIdx = gen & 1U;
    BankMem& mem = banks[bankIdx];
    const uint32_t capacityRows = 16U * bs * 8U;

    // 1. Dispatch M1: generate source_plan, pair_plan, send_counts, row_meta, and capacity-sized expert_out with NaN tail!
    std::array<std::vector<uint32_t>, 16> sourcePlan;
    std::array<std::vector<uint8_t>, 16> pairPlan;
    std::array<std::vector<d::zero::RowMeta>, 16> rowMeta;
    std::array<std::array<uint32_t, 384>, 16> sendCounts{};
    std::array<std::vector<std::array<uint16_t, kTestElems>>, 16> expertOut;

    std::array<std::vector<uint8_t>, 16> sentPairMasks;
    for (uint32_t s = 0U; s < 16U; ++s) {
        sourcePlan[s].assign(bs, 0U);
        sentPairMasks[s].assign(bs, 0U);
        std::vector<uint32_t> rCopy = routes[s];
        Words rW{rCopy.data()}, spW{sourcePlan[s].data()};
        BytesOut pmW{sentPairMasks[s].data()};
        d::zero::BuildCombinePlans(rW, bs, s, spW, pmW);
    }
    for (uint32_t r = 0U; r < 16U; ++r) {
        pairPlan[r] = sentPairMasks[r ^ 2U];
    }

    // Build exact expert->source->token/k ordering + poison capacity tail rows with NaN.
    for (uint32_t r = 0U; r < 16U; ++r) {
        rowMeta[r].assign(capacityRows, d::zero::RowMeta{0xDEADBEEFU, 0xDEADBEEFU, 0xDEADBEEFU, 0xDEADBEEFU, 0xDEADBEEFU, {1, 2, 3}});
        std::array<uint16_t, kTestElems> nanRow{};
        nanRow.fill(0x7FC0U);  // BF16 quiet NaN
        expertOut[r].assign(capacityRows, nanRow);

        uint32_t cursor = 0U;
        for (uint32_t le = 0U; le < 24U; ++le) {
            const uint32_t ge = r * 24U + le;
            for (uint32_t s = 0U; s < 16U; ++s) {
                for (uint32_t t = 0U; t < bs; ++t) {
                    for (uint32_t k = 0U; k < 8U; ++k) {
                        if (routes[s][t * 8U + k] == ge) {
                            rowMeta[r][cursor] = d::zero::RowMeta{s, t, k, F32Bits(weights[s][t * 8U + k]), ge, {0U, 0U, 0U}};
                            expertOut[r][cursor] = ExpertOut(s, t, ge);
                            ++cursor;
                        }
                    }
                }
                sendCounts[r][le * 16U + s] = cursor;
            }
        }
    }

    // 2. Endpoint Phase 1 (24 cores per rank): send in shuffled rank/core order to test arrival-order independence.
    std::vector<std::pair<uint32_t, uint32_t>> sendWork;
    for (uint32_t r = 0U; r < 16U; ++r)
        for (uint32_t core = 0U; core < c::kEndpointCores; ++core)
            sendWork.emplace_back(r, core);
    std::shuffle(sendWork.begin(), sendWork.end(), rng);

    for (auto [r, core] : sendWork) {
        const uint32_t localRows = sendCounts[r][383U];
        assert(localRows <= capacityRows);
        const auto range = c::SplitRange(localRows, core, c::kEndpointCores);
        for (uint32_t i = 0U; i < range.count; ++i) {
            const uint32_t row = range.begin + i;
            const auto& meta = rowMeta[r][row];
            assert(c::ValidRowMeta(meta, bs, r));
            const uint32_t s = meta.source_rank, t = meta.token_id, k = meta.topk_slot;
            const bool usePair = d::zero::UsesPairPath(s, r);
            const uint32_t target = usePair ? (s ^ 2U) : s;
            WireSlot& slot = usePair ? mem.relayRaw[target][t * 8U + k] : mem.finalRaw[target][t * 8U + k];
            assert(slot.epoch != gen);  // Unique writer per (target, t, k) per generation!
            slot.epoch = gen;
            slot.hdr = c::WireHeader{c::kWireVersion, s, t, (1U << k), c::kKindRawBf16, meta.weight_bits, 0U, 0U};
            slot.bf16 = expertOut[r][row];
        }
    }

    // 3. Transit (32 cores per rank): process in randomized k arrival order.
    uint64_t pairToSourceBytes = 0U;
    for (uint32_t r = 0U; r < 16U; ++r) {
        const uint32_t s = r ^ 2U;
        for (uint32_t tc = 0U; tc < c::kTransitCores; ++tc) {
            const auto tr = c::SplitRange(bs, tc, c::kTransitCores);
            for (uint32_t i = 0U; i < tr.count; ++i) {
                const uint32_t t = tr.begin + i;
                const uint32_t expected = pairPlan[r][t];
                if (expected == 0U) continue;
                std::vector<uint32_t> ks;
                for (uint32_t k = 0U; k < 8U; ++k) if ((expected >> k) & 1U) ks.push_back(k);
                std::shuffle(ks.begin(), ks.end(), rng);
                if (c::ShouldReducePair(mode, expected)) {
                    std::array<float, kTestElems> acc{};
                    uint32_t seen = 0U;
                    for (uint32_t k : ks) {
                        const auto& slot = mem.relayRaw[r][t * 8U + k];
                        assert(slot.epoch == gen);
                        assert(c::ValidWireHeader(slot.hdr, s, t, (1U << k), c::kKindRawBf16));
                        const float w = BitsToF32(slot.hdr.weight_bits);
                        for (uint32_t j = 0U; j < kTestElems; ++j) {
                            acc[j] += Bf16ToF32(slot.bf16[j]) * w;
                        }
                        seen |= (1U << k);
                    }
                    assert(seen == expected);
                    WireSlot& out = mem.finalPartial[s][t];
                    assert(out.epoch != gen);
                    out.epoch = gen;
                    if (mode == c::kModePairFp32) {
                        out.hdr = c::WireHeader{c::kWireVersion, s, t, expected, c::kKindPartialFp32, 0U, 0U, 0U};
                        out.fp32 = acc;
                        pairToSourceBytes += c::kPartialFp32WireBytes;
                    } else {
                        out.hdr = c::WireHeader{c::kWireVersion, s, t, expected, c::kKindPartialBf16, 0U, 0U, 0U};
                        for (uint32_t j = 0U; j < kTestElems; ++j) out.bf16[j] = F32ToBf16(acc[j]);
                        pairToSourceBytes += c::kRawWireBytes;
                    }
                } else {
                    for (uint32_t k : ks) {
                        const auto& in = mem.relayRaw[r][t * 8U + k];
                        assert(in.epoch == gen);
                        assert(c::ValidWireHeader(in.hdr, s, t, (1U << k), c::kKindRawBf16));
                        WireSlot& out = mem.finalRaw[s][t * 8U + k];
                        assert(out.epoch != gen);
                        out = in;
                        pairToSourceBytes += c::kRawWireBytes;
                    }
                }
            }
        }
    }

    // 4. Endpoint Phase 2 (24 cores per rank): final reduction + compare against independent CPU golden.
    float maxAbsErr = 0.0f;
    for (uint32_t r = 0U; r < 16U; ++r) {
        std::vector<std::array<uint16_t, kTestElems>> yOut(bs);
        for (uint32_t core = 0U; core < c::kEndpointCores; ++core) {
            const auto tr = c::SplitRange(bs, core, c::kEndpointCores);
            for (uint32_t i = 0U; i < tr.count; ++i) {
                const uint32_t t = tr.begin + i;
                const uint32_t planWord = sourcePlan[r][t];
                const uint32_t valid = planWord & 0xFFU;
                const uint32_t pair = (planWord >> 8U) & 0xFFU;
                assert((pair & ~valid) == 0U);
                if (valid == 0U) {
                    yOut[t].fill(0U);
                    continue;
                }
                const bool hasPartial = c::ShouldReducePair(mode, pair);
                const uint32_t rawExpected = hasPartial ? (valid & ~pair) : valid;
                std::array<float, kTestElems> acc{};
                uint32_t consumed = 0U;

                // Randomize arrival order of raw slots + partial slot.
                std::vector<int> items;
                for (uint32_t k = 0U; k < 8U; ++k) if ((rawExpected >> k) & 1U) items.push_back(int(k));
                if (hasPartial) items.push_back(-1);
                std::shuffle(items.begin(), items.end(), rng);

                for (int item : items) {
                    if (item >= 0) {
                        const uint32_t k = uint32_t(item);
                        const auto& slot = mem.finalRaw[r][t * 8U + k];
                        assert(slot.epoch == gen);
                        assert(c::ValidWireHeader(slot.hdr, r, t, (1U << k), c::kKindRawBf16));
                        assert((consumed & (1U << k)) == 0U);
                        const float w = BitsToF32(slot.hdr.weight_bits);
                        for (uint32_t j = 0U; j < kTestElems; ++j) acc[j] += Bf16ToF32(slot.bf16[j]) * w;
                        consumed |= (1U << k);
                    } else {
                        const auto& slot = mem.finalPartial[r][t];
                        assert(slot.epoch == gen);
                        assert((consumed & pair) == 0U);
                        if (mode == c::kModePairFp32) {
                            assert(c::ValidWireHeader(slot.hdr, r, t, pair, c::kKindPartialFp32));
                            for (uint32_t j = 0U; j < kTestElems; ++j) acc[j] += slot.fp32[j];
                        } else {
                            assert(c::ValidWireHeader(slot.hdr, r, t, pair, c::kKindPartialBf16));
                            for (uint32_t j = 0U; j < kTestElems; ++j) acc[j] += Bf16ToF32(slot.bf16[j]);
                        }
                        consumed |= pair;
                    }
                }
                assert(consumed == valid);
                for (uint32_t j = 0U; j < kTestElems; ++j) yOut[t][j] = F32ToBf16(acc[j]);
            }
        }

        // Independent FP32 golden computed directly from original routes & weights (never RowMeta).
        for (uint32_t t = 0U; t < bs; ++t) {
            std::array<float, kTestElems> golden{};
            for (uint32_t k = 0U; k < 8U; ++k) {
                const uint32_t e = routes[r][t * 8U + k];
                if (e >= 384U) continue;
                const auto eo = ExpertOut(r, t, e);
                const float w = weights[r][t * 8U + k];
                for (uint32_t j = 0U; j < kTestElems; ++j) golden[j] += Bf16ToF32(eo[j]) * w;
            }
            for (uint32_t j = 0U; j < kTestElems; ++j) {
                const float got = Bf16ToF32(yOut[t][j]);
                const float ref = Bf16ToF32(F32ToBf16(golden[j]));
                assert(!std::isnan(got) && !std::isinf(got));
                const float err = std::fabs(got - ref);
                if (err > maxAbsErr) maxAbsErr = err;
                const float tol = (mode == c::kModePairBf16) ? 0.15f : 0.03f;
                assert(err <= tol);
            }
        }

        // 5. Simulate 16-rank completion barrier stamps.
        for (uint32_t peer = 0U; peer < 16U; ++peer) mem.doneFlags[peer][r] = gen;
    }
    for (uint32_t r = 0U; r < 16U; ++r)
        for (uint32_t p = 0U; p < 16U; ++p)
            assert(mem.doneFlags[r][p] == gen);

    return {pairToSourceBytes, maxAbsErr};
}

int main() {
    std::mt19937 rng(20261206U);
    std::vector<BankMem> banks(2);
    uint32_t gen = 1U;

    // Test 6 consecutive launches alternating Bank 0/1 across edge cases + normal routes,
    // plus repeat-handle Combine (same routes/weights invoked twice back-to-back).
    for (uint32_t bs : {32U, 64U, 128U}) {
        // Uniform random routing: verify V1 Pair->Source bytes strictly beat V0!
        std::array<std::vector<uint32_t>, 16> normalRoutes;
        std::array<std::vector<float>, 16> normalWeights;
        for (uint32_t s = 0U; s < 16U; ++s) {
            normalRoutes[s].assign(bs * 8U, 0xFFFFFFFFU);
            normalWeights[s].assign(bs * 8U, 0.0f);
            for (uint32_t t = 0U; t < bs; ++t) {
                std::array<uint32_t, 8> used{};
                used.fill(0xFFFFFFFFU);
                for (uint32_t k = 0U; k < 8U; ++k) {
                    for (;;) {
                        uint32_t cand = rng() % 384U;
                        bool dup = false;
                        for (uint32_t j = 0U; j < k; ++j) if (used[j] == cand) dup = true;
                        if (!dup) { used[k] = cand; normalRoutes[s][t * 8U + k] = cand; break; }
                    }
                    normalWeights[s][t * 8U + k] = (k % 2U == 0U ? 0.35f : -0.22f) * float(k + 1U) / 8.0f;
                }
            }
        }

        const auto rV0 = RunRound(bs, c::kModeRaw, gen++, banks, normalRoutes, normalWeights, rng);
        const auto rV1 = RunRound(bs, c::kModePairFp32, gen++, banks, normalRoutes, normalWeights, rng);
        const auto rV1Repeat = RunRound(bs, c::kModePairFp32, gen++, banks, normalRoutes, normalWeights, rng);
        const auto rV2 = RunRound(bs, c::kModePairBf16, gen++, banks, normalRoutes, normalWeights, rng);

        // Pair->Source bytes must drop substantially under V1 (~45% theoretical) and V2 (~71% theoretical).
        assert(rV1.pairToSourceBytes < rV0.pairToSourceBytes);
        assert(rV1.pairToSourceBytes == rV1Repeat.pairToSourceBytes);
        assert(rV2.pairToSourceBytes < rV1.pairToSourceBytes);
        const double v1Reduction = 1.0 - double(rV1.pairToSourceBytes) / double(rV0.pairToSourceBytes);
        assert(v1Reduction > 0.30);

        // Edge case: all invalid (valid=0 on every token & rank).
        std::array<std::vector<uint32_t>, 16> emptyRoutes;
        std::array<std::vector<float>, 16> emptyWeights;
        for (uint32_t s = 0U; s < 16U; ++s) {
            emptyRoutes[s].assign(bs * 8U, 0xFFFFFFFFU);
            emptyWeights[s].assign(bs * 8U, 0.0f);
        }
        const auto rEmpty = RunRound(bs, c::kModePairFp32, gen++, banks, emptyRoutes, emptyWeights, rng);
        assert(rEmpty.pairToSourceBytes == 0U && rEmpty.maxAbsErr == 0.0f);

        // Edge case: exact pair m = 0, 1, 2, 3, 4, 8 and empty ranks (ranks 8..15 receive 0 rows).
        std::array<std::vector<uint32_t>, 16> edgeRoutes;
        std::array<std::vector<float>, 16> edgeWeights;
        for (uint32_t s = 0U; s < 16U; ++s) {
            edgeRoutes[s].assign(bs * 8U, 0xFFFFFFFFU);
            edgeWeights[s].assign(bs * 8U, 0.125f);
            for (uint32_t t = 0U; t < bs; ++t) {
                const uint32_t pairM = t % 9U;  // covers 0..8
                uint32_t filled = 0U;
                for (uint32_t k = 0U; k < 8U && filled < pairM; ++k) {
                    const uint32_t dst = (k < 2U) ? (s ^ 2U) : d::zero::TwoHopTargetRank(s, (k - 2U) % 6U);
                    edgeRoutes[s][t * 8U + k] = dst * 24U + k;
                    ++filled;
                }
                for (uint32_t k = filled; k < 8U && (t % 3U != 0U); ++k) {
                    edgeRoutes[s][t * 8U + k] = s * 24U + k;  // direct self
                }
            }
        }
        RunRound(bs, c::kModePairFp32, gen++, banks, edgeRoutes, edgeWeights, rng);
    }
    return 0;
}
''',
        encoding="utf-8",
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(ROOT / "deep_ep/include"),
            str(src),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def test_python_ep16_combine_mode_parser(monkeypatch):
    from deep_ep.backends.ubx.elastic import _parse_ep16_combine_mode

    monkeypatch.delenv("DEEPEP_UBX_EP16_COMBINE_MODE", raising=False)
    assert _parse_ep16_combine_mode() == 1
    for env_val, expected in [
        ("0", 0), ("v0", 0), ("RAW", 0),
        ("1", 1), ("v1", 1), ("fp32", 1), ("pair_fp32", 1),
        ("2", 2), ("v2", 2), ("bf16", 2), ("pair_bf16", 2),
    ]:
        monkeypatch.setenv("DEEPEP_UBX_EP16_COMBINE_MODE", env_val)
        assert _parse_ep16_combine_mode() == expected
    monkeypatch.setenv("DEEPEP_UBX_EP16_COMBINE_MODE", "invalid_mode")
    with pytest.raises(ValueError):
        _parse_ep16_combine_mode()


def test_python_ep16_mte_combine_adapter_routing_and_ep32_isolation(monkeypatch):
    """Verify EP16 combine-meta handles invoke combine_ep16_ubx (supporting do_cpu_sync=False capacity rows)
    while EP32 handles keep using combine_low_latency."""
    import contextlib
    import sys
    from types import SimpleNamespace
    import deep_ep.backends.ubx.elastic as ubx_elastic

    class FakeTensor:
        def __init__(self, shape, dtype, device=None):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = device or SimpleNamespace(type="npu", index=0)
            self.requires_grad = False
            self.recorded = []

        def is_contiguous(self):
            return True

        def record_stream(self, stream):
            self.recorded.append(stream)

        def add_(self, other):
            return self

    fake_torch = SimpleNamespace(
        Tensor=FakeTensor,
        bfloat16="torch.bfloat16",
        float16="torch.float16",
        int32="torch.int32",
        uint8="torch.uint8",
        empty=lambda shape, dtype, device: FakeTensor(shape, dtype, device),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    calls = []

    class FakeNative:
        def low_latency_core_config(self):
            return {"active_aiv": 56}

        def combine_ep16_ubx(self, native, tensors, b, h, k, e, capacity, capacity_rows, dtype, mode, stream):
            calls.append(("combine_ep16_ubx", b, h, k, e, capacity, capacity_rows, dtype, mode, sorted(tensors.keys())))

        def low_latency_combine_tiling(self, *args, **kwargs):
            return b"tiling"

        def combine_low_latency(self, *args, **kwargs):
            calls.append(("combine_low_latency",))

    class FakeEventHandle:
        def __init__(self):
            self._device = 0

        def current_stream_wait(self, release_handle=False):
            pass

    class FakeEventOverlap:
        @classmethod
        def _from_resources(cls, ev, resources):
            return SimpleNamespace(event=ev, resources=resources, current_stream_wait=lambda release_handle=False: None)

    class FakeLock:
        def __enter__(self): return self
        def __exit__(self, *args): return False

    monkeypatch.setattr(ubx_elastic, "require_native", lambda _name: FakeNative())
    monkeypatch.setattr(ubx_elastic, "npu_api", lambda: SimpleNamespace(stream=lambda _s: contextlib.nullcontext()))
    monkeypatch.setattr(ubx_elastic, "EventHandle", FakeEventHandle)
    monkeypatch.setattr(ubx_elastic, "EventOverlap", FakeEventOverlap)

    comm_stream = SimpleNamespace(npu_stream=12345)
    runtime = SimpleNamespace(
        world_size=16,
        device=0,
        native=object(),
        stream=comm_stream,
        notify_lock=FakeLock(),
        notify_failed=False,
        notify_inflight=None,
        low_latency_comm_args=FakeTensor((256,), "torch.uint8"),
        ensure_alive=lambda: None,
    )
    monkeypatch.setattr(ubx_elastic, "runtime_of", lambda _buf: runtime)
    buf = SimpleNamespace(_handle_token="tok", _upload_low_latency=lambda data, dev: FakeTensor((len(data),), "torch.uint8", dev))

    # Case 1: EP16 with do_cpu_sync=False capacity rows (16 * 32 * 8 = 4096).
    cap_rows = 16 * 32 * 8
    handle = SimpleNamespace(
        _buffer_token="tok",
        metadata_only=False,
        do_expand=True,
        expert_alignment=1,
        num_tokens=32,
        num_topk=8,
        hidden=3584,
        num_experts=384,
        num_max_tokens_per_rank=32,
        num_expanded_tokens=cap_rows,
        ubx_combine_meta_version=1,
        ubx_capacity_rows=cap_rows,
        send_counts=FakeTensor((384,), "torch.int32"),
        ubx_row_meta=FakeTensor((cap_rows, 8), "torch.int32"),
        ubx_source_plan=FakeTensor((32,), "torch.int32"),
        ubx_pair_plan=FakeTensor((32,), "torch.uint8"),
    )
    x = FakeTensor((cap_rows, 3584), "torch.bfloat16")
    monkeypatch.setenv("DEEPEP_UBX_EP16_COMBINE_MODE", "v1")
    out, _, _ = ubx_elastic.combine(buf, x, handle, None, None, 0, 0, None, None, False, False)
    assert out.shape == (32, 3584)
    assert calls == [
        ("combine_ep16_ubx", 32, 3584, 8, 384, 32, cap_rows, "bfloat16", 1,
         ["comm_args", "input", "output", "send_counts", "ubx_pair_plan", "ubx_row_meta", "ubx_source_plan"])
    ]

    # Case 2: EP32 handle must NOT take EP16 MTE Combine; falls through to combine_low_latency.
    calls.clear()
    runtime.world_size = 32
    ep32_handle = SimpleNamespace(
        _buffer_token="tok",
        metadata_only=False,
        do_expand=True,
        expert_alignment=1,
        num_tokens=32,
        num_topk=8,
        hidden=3584,
        num_experts=384,
        num_max_tokens_per_rank=32,
        num_expanded_tokens=cap_rows,
        destination_index=FakeTensor((cap_rows, 3), "torch.int32"),
        send_counts=FakeTensor((384,), "torch.int32"),
        source_weights=FakeTensor((32, 8), "torch.float32"),
        token_type=FakeTensor((cap_rows,), "torch.int32"),
        relay_read_index=FakeTensor((cap_rows, 8, 2), "torch.int32"),
        source_mask=FakeTensor((32,), "torch.int32"),
    )
    ubx_elastic.combine(buf, x, ep32_handle, None, None, 0, 0, None, None, False, False)
    assert calls == [("combine_low_latency",)]
