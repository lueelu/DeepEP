"""CPU verification of EP16 UBX Combine layout, data-first wire format, and flag masks."""

from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_combine_ep16_layout_wire_and_flag_masks(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17 compiler")
    src = tmp_path / "combine_wire.cpp"
    exe = tmp_path / "combine_wire"
    src.write_text(
        r'''
#include <deep_ep/layout/ep/ubx_combine_ep16.hpp>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

namespace c = deep_ep::ubx_combine_ep16;
namespace d = deep_ep::ubx_ep16;

int main() {
    // 1. Bank separation and bounds against Dispatch EP16 ZeroBankLayout & EP32 BankLayout.
    constexpr c::CombineBankLayout b0(0U), b1(1U);
    static_assert(d::ZeroBankLayout(128U, 0U).end <= c::kCombineStateBase);
    static_assert(c::CoreStateOffset(55U) + 512U <= b0.finalRaw);
    static_assert(b0.end < deep_ep::ubx::kWindowBytes);
    static_assert(b1.finalRaw >= deep_ep::ubx::kWindowBytes + c::kCombineBankBase);
    static_assert(b1.end < 2U * deep_ep::ubx::kWindowBytes);
    // Non-overlapping slot ranges within a bank.
    assert(b0.FinalRawOffset(127U, 7U) + c::kRawWireBytes <= b0.relayRaw);
    assert(b0.RelayRawOffset(127U, 7U) + c::kRawWireBytes <= b0.finalPartial);
    assert(b0.FinalPartialOffset(127U) + c::kPartialFp32WireBytes <= b0.doneFlags);
    assert(b0.DoneFlagOffset(15U) + 512U <= b0.end);

    // 2. Data-first 15-fragment raw wire round-trip (pack -> strip flags -> verify data & tail header).
    {
        std::array<uint8_t, c::kRawDataBytes> rawData{};
        for (uint32_t i = 0U; i < rawData.size(); ++i) rawData[i] = uint8_t((i * 17U + 5U) & 0xFFU);
        c::WireHeader hdr{c::kWireVersion, 3U, 77U, (1U << 5U), c::kKindRawBf16, 0x3F000000U, 0U, 0U};
        std::array<uint8_t, c::kRawWireBytes> wire{};
        const uint32_t epoch = 42U;
        // Pack like LoadExpertRowIntoRawWireSlot + WriteWireHeader + InitRawWireSlotFlags.
        for (uint32_t f = 0U; f < c::kRawFullFragments; ++f) {
            std::memcpy(wire.data() + f * 512U, rawData.data() + f * 480U, 480U);
        }
        std::memcpy(wire.data() + c::kRawFullFragments * 512U,
                    rawData.data() + c::kRawFullFragments * 480U, c::kRawTailDataBytes);
        std::memcpy(wire.data() + c::kRawHeaderPhysical, &hdr, 32U);
        for (uint32_t f = 0U; f < c::kRawFragments; ++f) {
            for (uint32_t w = 0U; w < 8U; ++w) {
                std::memcpy(wire.data() + f * 512U + 480U + w * 4U, &epoch, 4U);
            }
        }
        // Strip flags like LoadStrippedRawPayload.
        std::array<uint8_t, c::kRawPayloadBytes> stripped{};
        for (uint32_t f = 0U; f < c::kRawFragments; ++f) {
            std::memcpy(stripped.data() + f * 480U, wire.data() + f * 512U, 480U);
        }
        assert(std::memcmp(stripped.data(), rawData.data(), c::kRawDataBytes) == 0);
        c::WireHeader outHdr{};
        std::memcpy(&outHdr, stripped.data() + c::kRawHeaderUbOffset, 32U);
        assert(c::ValidWireHeader(outHdr, 3U, 77U, (1U << 5U), c::kKindRawBf16));
        assert(outHdr.weight_bits == 0x3F000000U);
        assert(!c::ValidWireHeader(outHdr, 4U, 77U, (1U << 5U), c::kKindRawBf16));
        assert(!c::ValidWireHeader(outHdr, 3U, 77U, (1U << 5U), c::kKindPartialFp32));
    }

    // 3. Data-first 30-fragment FP32 partial wire round-trip.
    {
        std::array<uint8_t, c::kPartialFp32DataBytes> fp32Data{};
        for (uint32_t i = 0U; i < fp32Data.size(); ++i) fp32Data[i] = uint8_t((i * 29U + 11U) & 0xFFU);
        c::WireHeader hdr{c::kWireVersion, 9U, 127U, 0x3DU, c::kKindPartialFp32, 0U, 0U, 0U};
        std::array<uint8_t, c::kPartialFp32WireBytes> wire{};
        for (uint32_t f = 0U; f < c::kPartialFp32FullFragments; ++f) {
            std::memcpy(wire.data() + f * 512U, fp32Data.data() + f * 480U, 480U);
        }
        std::memcpy(wire.data() + c::kPartialFp32FullFragments * 512U,
                    fp32Data.data() + c::kPartialFp32FullFragments * 480U, c::kPartialFp32TailDataBytes);
        std::memcpy(wire.data() + c::kPartialFp32HeaderPhysical, &hdr, 32U);
        std::array<uint8_t, c::kPartialFp32PayloadBytes> stripped{};
        for (uint32_t f = 0U; f < c::kPartialFp32Fragments; ++f) {
            std::memcpy(stripped.data() + f * 480U, wire.data() + f * 512U, 480U);
        }
        assert(std::memcmp(stripped.data(), fp32Data.data(), c::kPartialFp32DataBytes) == 0);
        c::WireHeader outHdr{};
        std::memcpy(&outHdr, stripped.data() + c::kPartialFp32HeaderUbOffset, 32U);
        assert(c::ValidWireHeader(outHdr, 9U, 127U, 0x3DU, c::kKindPartialFp32));
        // Non-zero weight_bits on PARTIAL_FP32 must fail validation.
        outHdr.weight_bits = 1U;
        assert(!c::ValidWireHeader(outHdr, 9U, 127U, 0x3DU, c::kKindPartialFp32));
    }

    // 4. Tail-masked exact flag checks (120 bits for raw, 240 bits for partial FP32).
    {
        // All 120 bits set, tail bits 120..127 either 0 or 1 -> must pass.
        assert(c::RawFlagMaskAllReady(UINT64_MAX, (1ULL << 56U) - 1ULL));
        assert(c::RawFlagMaskAllReady(UINT64_MAX, UINT64_MAX));
        // Clearing ANY single bit in 0..119 must fail.
        for (uint32_t bit = 0U; bit < 120U; ++bit) {
            uint64_t w0 = UINT64_MAX, w1 = (1ULL << 56U) - 1ULL;
            if (bit < 64U) w0 &= ~(1ULL << bit);
            else w1 &= ~(1ULL << (bit - 64U));
            assert(!c::RawFlagMaskAllReady(w0, w1));
        }
        // All 240 bits set, tail bits 240..255 either 0 or 1 -> must pass.
        assert(c::PartialFp32FlagMaskAllReady(UINT64_MAX, UINT64_MAX, UINT64_MAX, (1ULL << 48U) - 1ULL));
        assert(c::PartialFp32FlagMaskAllReady(UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX));
        // Clearing ANY single bit in 0..239 must fail.
        for (uint32_t bit = 0U; bit < 240U; ++bit) {
            uint64_t w[4] = {UINT64_MAX, UINT64_MAX, UINT64_MAX, (1ULL << 48U) - 1ULL};
            w[bit / 64U] &= ~(1ULL << (bit % 64U));
            assert(!c::PartialFp32FlagMaskAllReady(w[0], w[1], w[2], w[3]));
        }
    }

    // 5. ShouldReducePair thresholds across m = 0..8 and modes V0/V1/V2.
    for (uint32_t m = 0U; m <= 8U; ++m) {
        const uint32_t mask = (m == 8U) ? 0xFFU : ((1U << m) - 1U);
        assert(c::Popcount8(mask) == m);
        assert(!c::ShouldReducePair(c::kModeRaw, mask));
        assert(c::ShouldReducePair(c::kModePairFp32, mask) == (m >= 3U));
        assert(c::ShouldReducePair(c::kModePairBf16, mask) == (m >= 2U));
    }

    // 6. SplitRange partitions every element once and only once.
    for (uint32_t workers : {c::kEndpointCores, c::kTransitCores}) {
        for (uint32_t total : {0U, 1U, 23U, 24U, 32U, 64U, 128U, 1025U, 16384U}) {
            uint32_t cursor = 0U;
            for (uint32_t w = 0U; w < workers; ++w) {
                auto r = c::SplitRange(total, w, workers);
                assert(r.begin == cursor);
                cursor += r.count;
            }
            assert(cursor == total);
        }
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
