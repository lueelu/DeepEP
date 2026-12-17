# Copyright (c) 2026, Lu Lu
# Modified by ryan_li 2026

"""CPU checks for the LL device ST launcher, reference and measurement contract."""

import csv
import importlib.util
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("ll_st", Path(__file__).with_name("test_ep_low_latency.py"))
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


def test_launch_identities():
    args = st.make_parser().parse_args(["--num-nodes", "2", "--node-rank", "1"])
    assert st.launch_config(args, {}) == (16, 8, None)
    assert st.launch_config(args, {"WORLD_SIZE": "4", "RANK": "2"}) == (32, 16, None)
    assert st.launch_config(args, {"WORLD_SIZE": "16", "RANK": "9", "LOCAL_RANK": "1"}) == (16, 9, 1)
    with pytest.raises(ValueError, match="torchrun"):
        st.launch_config(args, {"LOCAL_RANK": "0"})


@pytest.mark.parametrize(
    "world,argv",
    [
        (8, []),
        (16, ["--num-max-tokens-per-rank", "513"]),
        (16, ["--num-tokens", "513"]),
        (16, ["--num-tokens", "32", "--num-max-tokens-per-rank", "16"]),
        (16, ["--num-sms", "64"]),
        (16, ["--num-qps", "2"]),
        (16, ["--num-bytes", str(2 << 20)]),
        (16, ["--num-bytes", str(10 << 30)]),
    ],
)
def test_reject_ht_cases(world, argv):
    with pytest.raises(ValueError):
        st.validate_args(st.make_parser().parse_args(argv), world)


def test_ll_capacity_boundary_and_defaults():
    args = st.make_parser().parse_args(["--num-tokens", "8", "--num-max-tokens-per-rank", "255"])
    assert st.validate_args(args, 16) == 255
    assert not args.skip_check and not args.skip_perf_test and args.repeat_combine >= 2
    assert st.validate_args(st.make_parser().parse_args([]), 16) == 512
    for b in (257, 511, 512):
        args = st.make_parser().parse_args(["--num-tokens", str(b)])
        assert st.validate_args(args, 16) == 512


def test_ep16_layout_capacity_and_token_addresses(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "ep16_storage.cpp"
    source.write_text(r"""
#include <cassert>
#include <cstring>
#include <initializer_list>
#include <type_traits>
#include <utility>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>

template <unsigned H, unsigned E, deep_ep::layout::InputMode Mode>
void check_capacity() {
    using L = deep_ep::layout::DispatchLayout<H, 512, E, 8, Mode>;
    static_assert(L::kCapacity == deep_ep::kEp16MaxTokens);
    constexpr auto recordCount = (L::kCapacity + deep_ep::kPlanTokens - 1) / deep_ep::kPlanTokens;
    static_assert(recordCount == 74 && recordCount * 512 == deep_ep::kPlanAreaBytes);
    static_assert(deep_ep::layout::kPair8PlanInbox + deep_ep::kPlanAreaBytes +
                  deep_ep::kEp16MaxPeerBiasBytes <= deep_ep::kEp16DispatchBankBytes);
    static_assert(L::kMaxTasks >= (L::kCapacity * L::kNumRanks + deep_ep::kReceiverCount - 1U) /
                                     deep_ep::kReceiverCount);
    static_assert(sizeof(typename L::DispatchUBLayout) <= 192U * 1024U);
    static_assert(deep_ep::kEp16DispatchBanks == 3U);
    static_assert(deep_ep::kEp16DispatchBankBytes == 256ULL << 20U);
    for (unsigned bank : {0U, 1U, 2U}) {
        const auto& mem = L::kBanks[bank];
        assert(mem.Fits(bank));
        assert(mem.recv == uint64_t(bank) * deep_ep::kEp16DispatchBankBytes + (2U << 20U));
        assert(mem.recv < mem.mirror);
        assert(mem.mirror < mem.staged_payload && mem.staged_payload < mem.urma_controls);
        assert(mem.urma_controls < mem.rdma_controls && mem.rdma_controls < mem.bitmap_recv);
        assert(mem.bitmap_recv < mem.bitmap_src && mem.bitmap_src < mem.stage_done);
        assert(mem.stage_done < mem.count_recv && mem.count_recv < mem.count_relay);
        assert(mem.count_relay + deep_ep::kCountRelayFrames * 512U == deep_ep::layout::Ep16PlanInbox(bank, 0U));
        assert(mem.end == mem.count_relay + deep_ep::kCountRelayFrames * 512U + deep_ep::kPlanAreaBytes);
    }
}

template <unsigned H, unsigned M, unsigned E, unsigned K, deep_ep::layout::InputMode Mode>
void check() {
    using L = deep_ep::layout::DispatchLayout<H, M, E, K, Mode>;
    using UB = typename L::DispatchUBLayout;
    using Sender = typename L::SenderUB;
    using Receiver = typename L::ReceiverUBLayout;
    using Counts = decltype(std::declval<Receiver>().staging.counts);
    static_assert(std::is_standard_layout_v<UB>);
    static_assert(sizeof(UB) == deep_ep::layout::WorkspaceBytes(H, M, E, K, Mode));
    static_assert(sizeof(UB) <= 192U * 1024U);
    static_assert(offsetof(UB, bitmap) >= sizeof(Sender));
    static_assert(offsetof(UB, bitmap) >= sizeof(Receiver));
    static_assert(offsetof(Sender, work) % 256U == 0U);
    static_assert(offsetof(Receiver, prefix) % 256U == 0U);
    static_assert(offsetof(Receiver, probe_results) % 256U == 0U);
    static_assert(offsetof(Receiver, row_meta) % 32U == 0U);
    static_assert(L::kBanks[0].mirror - L::kBanks[0].recv ==
                  uint64_t(16U) * deep_ep::kEp16MaxTokens * deep_ep::layout::kEp16MaxSlotBytes);
    static_assert(uint64_t(16U) * M * L::kTokenGmStride <= L::kBanks[0].mirror - L::kBanks[0].recv);
    static_assert(L::kBanks[1].end - L::kBanks[0].end == deep_ep::kEp16DispatchBankBytes);
    static_assert(sizeof(deep_ep::layout::CountFrame::counts) / sizeof(uint32_t) == 64U);
    static_assert(offsetof(deep_ep::layout::CountFrame, counts) == 0U);
    static_assert(offsetof(deep_ep::layout::CountFrame, card_tokens) == 320U);
    static_assert(offsetof(deep_ep::layout::CountFrame, num_tokens) == 324U);
    static_assert(offsetof(deep_ep::layout::CountFrame, card_bitmap) == 256U);
    static_assert(offsetof(deep_ep::layout::CountFrame, reserved) == 328U);
    static_assert((deep_ep::kEp16MaxTokens << deep_ep::kEp16CountTokenShift) !=
                  deep_ep::kEp16TokenSentinel);
    static_assert(deep_ep::kEp16MaxTokens * 8U <= deep_ep::kEp16CountValueMask);
    static_assert(sizeof(deep_ep::layout::CountFrame::card_bitmap) * 8U >= M);
    static_assert(M * K < L::Wire::kInvalidExpertOrdinal);
    static_assert(L::kMaxTasks == (M * L::kNumRanks + deep_ep::kReceiverCount - 1U) /
                                     deep_ep::kReceiverCount);
    static_assert(sizeof(Receiver::pending) / sizeof(uint32_t) >= L::kMaxTasks);
    static_assert(sizeof(L::SenderStateUB::seen) / sizeof(uint32_t) >= E);
    static_assert(offsetof(Counts, frame) == L::kRouteWords * sizeof(uint32_t));
    constexpr uint64_t scale_bytes = Mode == deep_ep::layout::InputMode::Fp8 ? ((H + 127U) / 128U) * 4U : 4U;
    constexpr uint64_t aligned_scales = deep_ep::math::align<uint64_t>(scale_bytes, 32U);
    constexpr uint64_t payload = H + aligned_scales;
    constexpr uint64_t packet = payload + deep_ep::layout::kControlBytes;
    constexpr uint64_t slot = deep_ep::math::align<uint64_t>(packet + 32U, 512U);
    static_assert(L::kPayloadBytes == payload && L::kTokenWireBytes == packet && L::kSlotBytes == slot);
    static_assert(L::kTokenGmStride == slot && L::kTokenUbStride == slot);
    static_assert(L::kUrmaOffset == slot - packet && L::kUrmaOffset >= 32U && L::kUrmaOffset <= 512U);
    static_assert(L::kRdmaOffset == 0U && L::kRdmaFlagOffset == packet - 32U);
    static_assert(L::kRdmaFlagOffset + 32U <= L::kSlotBytes - 32U);
    static_assert(sizeof(Receiver::row_meta[0][0]) == 32U);
    static_assert(L::get_token_probe_offset(0U) >= L::kUrmaOffset);
    static_assert(L::get_token_probe_offset(L::kTokenProbeCount - 1U) == L::kSlotBytes - 32U);

    UB storage;
    deep_ep::layout::UbTokenBuffer<L> tokens(storage.workspace.sender.work.phase.active.tokens[0], 1U, deep_ep::kRelaySlots);
    for (unsigned slot_idx = 0; slot_idx < deep_ep::kRelaySlots; ++slot_idx) {
        const auto token = tokens.get_token_buffer(slot_idx);
        auto* base = storage.workspace.sender.work.phase.active.tokens[slot_idx];
        assert(token.get_num_bytes() == L::kSlotBytes);
        assert(token.get_base_ptr() == base);
        assert(token.get_urma_ptr() == base + L::kUrmaOffset);
        assert(token.get_rdma_ptr() == base);
        assert(token.get_hidden_ptr(false) == base + L::kUrmaOffset);
        assert(token.get_hidden_ptr(true) == base);
        assert(token.get_sf_ptr(false) == base + L::kUrmaOffset + H);
        assert(token.get_sf_ptr(true) == base + H);
        assert(reinterpret_cast<uint8_t*>(token.get_control_ptr(false)) == base + L::kUrmaOffset + payload);
        assert(reinterpret_cast<uint8_t*>(token.get_control_ptr(true)) == base + payload);
        assert(uintptr_t(base) % 32U == 0U);
        for (unsigned probe = 0; probe < L::kTokenProbeCount; ++probe) {
            const auto offset = L::get_token_probe_offset(probe);
            assert(offset % 512U == 480U);
            assert(offset >= L::kUrmaOffset && offset + 32U <= L::kSlotBytes);
            if (probe) assert(offset == L::get_token_probe_offset(probe - 1U) + 512U);
            assert(token.get_probe_ptr(probe) == base + offset);
        }
    }
    auto* peer = reinterpret_cast<uint8_t*>(uintptr_t(8ULL << 30U));
    for (unsigned bank : {0U, 1U, 2U}) {
        const auto& mem = L::kBanks[bank];
        const auto recv = mem.get_recv_buffer(peer);
        const auto mirror = mem.get_mirror_buffer(peer);
        assert(uintptr_t(recv.get_buffer_end_ptr()) <= uintptr_t(peer) + mem.mirror);
        assert(uintptr_t(recv.get_buffer_end_ptr()) ==
               uintptr_t(peer) + mem.recv + uint64_t(16U) * M * L::kTokenGmStride);
        assert(uintptr_t(mirror.get_buffer_end_ptr()) <= uintptr_t(peer) + mem.staged_payload);
        for (unsigned q = 0U; q < M; ++q) {
            for (unsigned row : {0U, 15U}) {
                assert(uintptr_t(recv.get_token_buffer(row, q).get_base_ptr()) ==
                       uintptr_t(peer) + mem.recv + (uint64_t(row) * M + q) * L::kTokenGmStride);
                assert(uintptr_t(recv.get_token_buffer(row, q).get_base_ptr()) % 512U == 0U);
            }
        }
        assert(uintptr_t(mem.get_count_recv_ptr(peer, 15U)) ==
               uintptr_t(peer) + mem.count_recv + 15U * 512U);
        assert(uintptr_t(mem.get_count_relay_ptr(peer, 7U)) ==
               uintptr_t(peer) + mem.count_relay + 7U * 512U);
        assert(uintptr_t(mem.get_plan_ptr(peer, 73U)) ==
               uintptr_t(peer) + deep_ep::layout::Ep16PlanInbox(bank, 73U));
    }
}

template <unsigned H, unsigned M, unsigned E, unsigned K>
void modes() {
    check<H, M, E, K, deep_ep::layout::InputMode::Fp8>();
    check<H, M, E, K, deep_ep::layout::InputMode::SharedSmoothInt8>();
}
template <unsigned H, unsigned M, unsigned E, unsigned... Ks>
void all_topk(std::integer_sequence<unsigned, Ks...>) {
    (modes<H, M, E, Ks + 1U>(), ...);
}
int main() {
    check_capacity<4096, 640, deep_ep::layout::InputMode::SharedSmoothInt8>();
    check_capacity<3840, 384, deep_ep::layout::InputMode::SharedSmoothInt8>();
    check_capacity<3584, 384, deep_ep::layout::InputMode::SharedSmoothInt8>();
    check_capacity<4096, 640, deep_ep::layout::InputMode::Fp8>();
    check_capacity<3840, 384, deep_ep::layout::InputMode::Fp8>();
    check_capacity<3584, 384, deep_ep::layout::InputMode::Fp8>();
    check_capacity<8192, 1024, deep_ep::layout::InputMode::Fp8>();
    check_capacity<8192, 1024, deep_ep::layout::InputMode::SharedSmoothInt8>();
    modes<32, 1, 16, 1>();
    modes<256, 32, 128, 8>();
    modes<448, 257, 128, 8>();
    modes<480, 32, 128, 8>();
    modes<512, 32, 128, 8>();  // 96 B valid tail -> 128 B.
    modes<544, 32, 128, 8>();  // Exactly 128 B.
    modes<576, 32, 128, 8>();  // 160 B valid tail -> 512 B.
    modes<992, 257, 384, 8>();
    modes<3584, 512, 384, 8>();
    modes<3840, 257, 384, 7>();
    modes<4096, 256, 384, 8>();
    modes<4096, 512, 640, 8>();
    modes<8160, 511, 1024, 1>();
    modes<8192, 512, 1024, 8>();
    all_topk<32, 1, 16>(std::make_integer_sequence<unsigned, 8>{});
    all_topk<3584, 512, 384>(std::make_integer_sequence<unsigned, 8>{});
    all_topk<3840, 257, 384>(std::make_integer_sequence<unsigned, 8>{});
    all_topk<4096, 512, 640>(std::make_integer_sequence<unsigned, 8>{});
    all_topk<8192, 511, 1024>(std::make_integer_sequence<unsigned, 8>{});
}
""")
    binary = tmp_path / "ep16_storage"
    result = subprocess.run([
        compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
        "-I" + str(Path(st.__file__).resolve().parents[2] / "deep_ep/include"),
        str(source), "-o", str(binary),
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    subprocess.run([str(binary)], check=True)

@pytest.mark.parametrize("hidden", [256, 3840, 4096])
def test_ep16_gm_partition_and_urma_addresses(tmp_path, hidden):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    root = Path(st.__file__).resolve().parents[2]
    urma = (root / "csrc/ubx/kernels/combine_pair8_urma.h").read_text()
    constants = urma[urma.index("constexpr uint32_t kHidden"):urma.index("#if defined(__CCE_AICORE__)")]
    addresses = urma[urma.index("    __aicore__ static constexpr uint64_t DirectOff"):
                     urma.index("    __aicore__ inline void WaitCredit")]
    source = tmp_path / "ep16_gm_partition.cpp"
    source.write_text(
        "#include <cassert>\n#include <algorithm>\n#include <initializer_list>\n"
        "#include <utility>\n#include <vector>\n"
        "#include <ubx/kernels/combine_pair8_layout.h>\n"
        f"#define DEEPEP_PAIR8_ROW_HIDDEN {hidden}U\n"
        "namespace UbxCombine::PayloadProbe {\n"
        "constexpr uint32_t tileWidth = Pair8Layout::TileWidth(DEEPEP_PAIR8_ROW_HIDDEN);\n}\n"
        "namespace UbxCombine::Pair8Urma {\n" + constants +
        "\nstruct AddressView {\n" + addresses + "\n};\n}\n" + r"""
int main() {
    using namespace deep_ep;
    namespace Mem = UbxCombine::Pair8Layout;
    namespace U = UbxCombine::Pair8Urma;
    using A = U::AddressView;
    constexpr uint64_t mib = 1ULL << 20U;
    static_assert(kEp16DispatchBankBytes == 256U * mib);
    static_assert(kEp16CombineMemBase == 1024U * mib);
    static_assert(kEp16CombineMemBankBytes == 3326U * mib);
    static_assert(U::kUrmaBase == 7676U * mib);
    static_assert(U::kUrmaBase + kEp16CombineUrmaBytes == 8188U * mib);
    static_assert(kEp16FlagTailBytes == 4U * mib);
    static_assert(layout::kEp16MaxSlotBytes == 8704U);
    static_assert(U::kUrmaBatch <= U::kMaxMatched);
    static_assert(U::kScanChunkRows <= U::kScanMaxPerReducer);
    static_assert(U::kUbBytes <= 192U * 1024U);
    for (uint32_t m = 1U; m <= 512U; ++m)
        for (uint32_t global = 0U; global < 16U * m; ++global) {
            const uint32_t source = (global * (((1U << 24U) + m - 1U) / m)) >> 24U;
            assert(source == global / m && global - source * m == global % m);
        }
    for (uint32_t h = 32U; h <= 8192U; h += 32U) {
        assert(Mem::Tiles(h) <= 2U && Mem::TileWidth(h) <= 4096U);
        assert(Mem::PacketBytes(Mem::TileWidth(h)) <= Mem::mailboxBytes);
        for (uint32_t m = 1U; m <= 512U; ++m) {
            for (uint32_t k = 1U; k <= 8U; ++k) {
                for (auto mode : {layout::InputMode::Fp8, layout::InputMode::SharedSmoothInt8}) {
                    const layout::TokenLayout<> token(h, mode);
                    for (uint32_t b : {0U, 1U, 2U}) {
                        const layout::DispatchGMLayout bank(b);
                        assert(bank.Fits(b) && !bank.Fits(3U));
                        assert(bank.recv + uint64_t(16U) * m * token.get_gm_stride() <= bank.mirror);
                        assert(bank.mirror + uint64_t(m) * token.get_gm_stride() <= bank.staged_payload);
                        assert(layout::Ep16PlanInbox(b, 0U) == bank.count_relay + kCountRelayFrames * 512U);
                        assert(layout::Ep16PlanInbox(b, 73U) + 512U == bank.end);
                        assert(bank.end + kEp16MaxPeerBiasBytes <= (b + 1ULL) * kEp16DispatchBankBytes);
                    }
                }
            }
        }
    }
    for (uint32_t rank = 0U; rank < 16U; ++rank) {
        const uint64_t bias = uint64_t(rank) * 1024U;
        for (uint32_t core = 0U; core < 56U; ++core) {
            assert(Mem::CounterOffset(core) + bias >= kEp16CombineMemBase);
            assert(Mem::CounterOffset(core) + bias + 32U <= Mem::BankOffset(0U));
        }
        for (uint32_t b : {0U, 1U}) {
            const uint64_t limit = kEp16CombineMemBase + (b + 1ULL) * kEp16CombineMemBankBytes;
            assert(Mem::BankOffset(b) + bias + 2U * kPair8ShapeStripe <= limit);
            for (uint32_t tile : {0U, 1U}) {
                const uint64_t begin = Mem::BankOffset(b) + bias + tile * kPair8ShapeStripe;
                const uint64_t end = begin + uint64_t(Mem::rowsPerStripe) * Mem::mailboxBytes;
                assert(end <= begin + kPair8ShapeStripe);
            }
        }
    }
    using Range = std::pair<uint64_t, uint64_t>;
    auto disjoint = [](std::vector<Range> ranges, uint64_t lo, uint64_t hi) {
        std::sort(ranges.begin(), ranges.end());
        for (const auto& r : ranges) {
            assert(lo <= r.first && r.first < r.second && r.second <= hi);
            lo = r.second;
        }
    };
    std::vector<Range> data, control, scans;
    for (uint32_t b : {0U, 1U}) {
        data.push_back({A::DirectOff(b, 0U, 0U), A::DirectOff(b, 511U, 7U) + U::kRowBytes});
        data.push_back({A::RelayOff(b, 0U, 0U), A::RelayOff(b, 511U, 7U) + U::kRowBytes});
        data.push_back({A::StageOff(b, 0U), A::StageOff(b, 511U) + U::kRowBytes});
        data.push_back({A::RetOff(b, 0U), A::RetOff(b, 511U) + U::kRowBytes});
        data.push_back({A::ExpertStageOff(b, 0U, 0U),
                        A::ExpertStageOff(b, 6U, 2047U) + U::kRowBytes});
    }
    // Credit banks are interleaved by peer, so check their full shared region.
    control.push_back({A::EpochOff(0U), A::EpochOff(55U) + U::kLine});
    control.push_back({A::EpochSrcOff(0U), A::EpochSrcOff(55U) + U::kLine});
    control.push_back({A::CreditOff(0U, 0U), A::CreditOff(15U, 1U) + U::kLine});
    control.push_back({A::ConsumerDoneOff(0U, 0U), A::ConsumerDoneOff(1U, 55U) + U::kLine});
    control.push_back({A::WaveRelayOff(0U, 0U, 0U), A::WaveRelayOff(1U, 15U, 7U) + U::kLine});
    control.push_back({A::WaveDirectOff(0U, 0U, 0U), A::WaveDirectOff(1U, 15U, 7U) + U::kLine});
    control.push_back({A::WaveStage1Off(0U, 0U), A::WaveStage1Off(1U, 7U) + U::kLine});
    control.push_back({A::PartialDoneOff(0U, 0U, 0U), A::PartialDoneOff(1U, 31U, 7U) + U::kLine});
    control.push_back({A::PartialWaveReadyOff(0U, 0U), A::PartialWaveReadyOff(1U, 7U) + U::kLine});
    control.push_back({A::WaveRelayReadyOff(0U, 0U, 0U), A::WaveRelayReadyOff(1U, 7U, 15U) + U::kLine});
    control.push_back({A::WaveFinalReadyOff(0U, 0U, 0U), A::WaveFinalReadyOff(1U, 7U, 15U) + U::kLine});
    control.push_back({A::StageReadyOff(0U, 0U, 0U), A::StageReadyOff(1U, 6U, 15U) + U::kLine});
    control.push_back({A::ScanMetaOff(0U, 0U), A::ScanMetaOff(1U, 31U) + 64U});
    control.push_back({A::StageW0ProgOff(0U, 0U), A::StageW0ProgOff(1U, 6U) + U::kLine});
    disjoint(data, 0U, U::kControlOffset);
    disjoint(control, U::kControlOffset, U::kScanDataOffset);
    for (uint32_t b : {0U, 1U}) {
        scans.push_back({A::ScanDataOff(b, 0U, 0U),
                         A::ScanDataOff(b, 15U, 31U) + 2048U * sizeof(uint32_t)});
        scans.push_back({A::ScanCompactOff(b, 0U, 0U),
                         A::ScanCompactOff(b, 15U, 31U) + 32U * sizeof(uint32_t)});
    }
    disjoint(scans, U::kScanDataOffset, kEp16CombineUrmaBytes);
    assert(A::ScanCompactOff(1U, 15U, 31U) + 128U == 492U * mib + 128U * 1024U);
    assert(U::kUrmaBase + A::ScanCompactOff(1U, 15U, 31U) + 128U <
           kEpServerDedupPeerBytes - kEp16FlagTailBytes);
}
""")
    binary = tmp_path / "ep16_gm_partition"
    result = subprocess.run([
        compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
        "-I" + str(root / "deep_ep/include"), "-I" + str(root / "csrc"),
        str(source), "-o", str(binary),
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    subprocess.run([str(binary)], check=True)

def test_unique_routes_and_expanded_counts():
    routes = st.make_routes(16, 8, 8, 128, 42)
    assert all(len(set(row)) == 8 for rows in routes for row in rows)
    assert sum(len(rows) for rank in range(16) for rows in st.expert_entries(routes, 128, 16, rank)) == 16 * 8 * 8


def test_kernel_csv_contract(tmp_path):
    path = tmp_path / "kernel_details.csv"
    path.write_text(
        "Op Name,Task Duration(us),Start Time(us)\ncombine_server_dedup_kernel,4,20\ncombine_server_dedup_kernel,2,10\ncombine_server_dedup_kernel_v1,99,1\nHcomAllGather,99,1\n"
    )
    assert st.kernel_durations(tmp_path, "combine_server_dedup_kernel", 2) == [2, 4]
    with pytest.raises(ValueError, match="expected 3"):
        st.kernel_durations(tmp_path, "combine_server_dedup_kernel", 3)
    path.write_text("Name,Duration(us)\ncombine_server_dedup_kernel,nan\n")
    with pytest.raises(ValueError, match="Invalid kernel duration"):
        st.kernel_durations(tmp_path, "combine_server_dedup_kernel", 1)


def test_dispatch_profiler_entries_and_stable_tail(tmp_path):
    entry = st.DISPATCH_LOGICAL_NAME
    # Reverse CSV order to check timestamp ordering before last-50 selection.
    rows = [f"void {entry}(),{i},{i}" for i in range(100, 0, -1)]
    rows += [f"{name},999,0" for name in (
        "dispatch_server_dedup_kernel_bf16_g8",
        "dispatch_server_dedup_kernel_unknown_g4",
        "dispatch_server_dedup_kernel_bf16_g4_suffix",
        "dispatch_server_dedup_kernel_suffix",
        "prefix_dispatch_server_dedup_kernel_bf16_g4",
        "combine_server_dedup_kernel",
        "HcomAllReduce",
    )]
    (tmp_path / "kernel_details.csv").write_text(
        "Name,Duration(us),Start Time(us)\n" + "\n".join(rows))
    samples = st.kernel_durations(tmp_path, "dispatch_server_dedup_kernel", 100)
    assert samples == list(range(1, 101))
    result = st.summarize_kernel([samples], "dispatch_server_dedup_kernel", 50)
    assert result["ranks"][0]["samples"] == 50
    assert result["ranks"][0]["mean_us"] == 75.5
    with pytest.raises(ValueError, match="expected 101"):
        st.kernel_durations(tmp_path, "dispatch_server_dedup_kernel", 101)


@pytest.mark.parametrize("second", [
    "dispatch_server_dedup_kernel [task=2]",
    "void dispatch_server_dedup_kernel()",
])
def test_dispatch_profiler_rejects_different_task_names(tmp_path, second):
    (tmp_path / "kernel_details.csv").write_text(
        "Name,Duration(us)\ndispatch_server_dedup_kernel,2\n"
        f"{second},3\n")
    with pytest.raises(ValueError, match="Mixed dispatch profiler task names"):
        st.kernel_durations(tmp_path, "dispatch_server_dedup_kernel", 2)


def test_tail_stats_and_reports(tmp_path):
    perf = st.summarize_kernel([[100, 2, 4], [1, 4, 8]], "dispatch_server_dedup_kernel", 2)
    assert perf["slowest_rank"] == 1 and perf["max_rank_mean_kernel_us"] == 6
    assert perf["ranks"][0]["samples"] == 2 and perf["ranks"][0]["kernel_us"] == [100, 2, 4]
    result = {"case_id": 0, "config": {"B": 8}, "route": "normal", "dispatch": perf}
    st.write_reports(tmp_path, {"results": [result]})
    assert json.loads((tmp_path / "summary.json").read_text())["results"] == [result]
    with (tmp_path / "ranks.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and rows[1]["mean_us"] == "6"


def test_json_config_and_cli_override(tmp_path):
    with socket.socket() as listener:
        listener.bind(("", 0))
        port = listener.getsockname()[1]
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "hosts": ["host0", "host1"],
                "loops": 7,
                "shmem_port": port,
                "matrix": {"num_tokens": [8, 16], "do_cpu_sync": [False, True]},
            }
        )
    )
    args = st.parse_args(["--config", str(path), "--num-tokens", "32"])
    assert args.num_iters == 7 and args.master_addr == "host0" and args.num_nodes == 2
    assert args.shmem_ip_port == f"tcp://host0:{port}"
    assert len(list(st.matrix_cases(args))) == 2 and args.num_tokens == 32
    result = subprocess.run(
        [sys.executable, st.__file__, "--config", str(path), "--plan"], capture_output=True, text=True, check=True
    )
    assert json.loads(result.stdout)["case_count"] == 4
    path.write_text('{"matrix": {"bogus": [1]}}')
    with pytest.raises(ValueError, match="matrix supports only"):
        st.parse_args(["--config", str(path)])


def test_help_without_device_import():
    result = subprocess.run([sys.executable, st.__file__, "--help"], capture_output=True, text=True, check=True)
    assert "--skip-perf-test" in result.stdout and "--without-buffer-group" in result.stdout


def test_cartesian_product_covers_all_axes_and_scalar_cases():
    args = st.make_parser().parse_args([
        "--num-tokens", "8", "16", "--dtype", "bf16", "fp8",
        "--num-experts", "64", "128", "--hidden", "4096", "7168",
        "--num-topk", "4", "8", "--do-cpu-sync", "0", "1",
    ])
    cases = list(st.matrix_cases(args))
    assert len(cases) == 64
    assert len({tuple(getattr(case, key) for key in st.MATRIX_FIELDS) for case in cases}) == 64
    assert st.validate_args(args, 16) == 512
    assert all(st.validate_args(case, 16) == 512 for case in cases)
    assert cases[0].num_tokens == 8 and cases[-1].num_tokens == 16
    assert cases[0].do_cpu_sync == 0 and cases[1].do_cpu_sync == 1
    assert isinstance(args.num_tokens, list)  # Expansion must not mutate parser input.
    assert args.num_max_tokens_per_rank == 512


@pytest.mark.parametrize(
    "extra,capacities",
    [
        ([], [512, 512, 512]),
        (["--num-max-tokens-per-rank", "256"], [256, 256, 256]),
        (["--fresh-buffer-per-case"], [512, 512, 512]),
    ],
)
def test_batch_sweep_capacity_matches_native_preflight(extra, capacities):
    args = st.parse_args(["--num-tokens", "64", "1", "128", *extra])
    cases = list(st.matrix_cases(args))
    dispatch, combine = [], []
    native = SimpleNamespace(
        low_latency_layout=lambda *shape: dispatch.append(shape) or {},
        low_latency_combine_tiling=lambda *shape: combine.append(shape),
    )
    st.validate_native_cases(native, cases, 16)
    assert [st.validate_args(case, 16) for case in cases] == capacities
    assert [shape[1] for shape in dispatch] == capacities
    assert [shape[1] for shape in combine] == [64, 1, 128]
    assert [shape[-1] for shape in combine] == capacities


@pytest.mark.parametrize("fresh", [False, True])
def test_worker_batch_sweep_buffer_and_control_lifecycle(monkeypatch, tmp_path, fresh):
    from contextlib import nullcontext
    from unittest.mock import Mock

    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DEEPEP_LL_BACKEND", "rdma")
    control = SimpleNamespace(close=Mock(), abort=Mock())
    store_factory = Mock(return_value=control)
    dist = SimpleNamespace()
    torch = SimpleNamespace(
        distributed=dist, npu=SimpleNamespace(set_device=Mock()),
        set_num_threads=Mock(), no_grad=nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "deep_ep._store", SimpleNamespace(
        StoreGroup=SimpleNamespace(from_env=store_factory),
    ))
    native = SimpleNamespace(
        dispatch_low_latency=Mock(),
        low_latency_core_config=lambda: {"active_aiv": 56},
        low_latency_implementation="ndr-hns1825",
        low_latency_rdma_enabled=True,
        low_latency_ranks_per_group=4,
        low_latency_core_protocol="test",
        low_latency_layout=lambda *shape: {},
        low_latency_combine_tiling=lambda *shape: None,
    )
    monkeypatch.setitem(sys.modules, "deep_ep._native", SimpleNamespace(require_native=lambda _: native))
    buffers, calls = [], []

    def create_buffer(**kwargs):
        buffer = SimpleNamespace(destroy=Mock(), capacity=kwargs["num_max_tokens_per_rank"])
        assert kwargs["group"] is control
        buffers.append(buffer)
        return buffer

    installed = SimpleNamespace(__file__="/installed/deep_ep/__init__.py", ElasticBuffer=create_buffer)
    monkeypatch.setattr(st.runpy, "run_path", lambda _: {"_import_installed_deep_ep": lambda: installed})
    monkeypatch.setattr(st, "host_gather", lambda args, value, phase: [value] * 16)
    monkeypatch.setattr(st, "agree_check", lambda check, args, rank: check())

    def run_case(buffer, args, rank, world, m, mode):
        assert buffer.capacity == m
        calls.append((buffer, args.num_tokens, m))
        return {"config": st.case_config(args, m), "route": mode, "correctness": "passed", "backend": "ll"}

    monkeypatch.setattr(st, "run_case", run_case)
    args = st.parse_args([
        "--num-processes", "16", "--num-tokens", "64", "1", "128",
        "--output-dir", str(tmp_path), "--run-name", "batch-sweep", "--skip-perf-test",
        *(["--fresh-buffer-per-case"] if fresh else []),
    ])
    st.worker(0, args)
    store_factory.assert_called_once()
    control.close.assert_called_once()
    control.abort.assert_not_called()
    assert len(buffers) == (3 if fresh else 1)
    assert [b for _, b, _ in calls] == [64, 1, 128]
    assert [m for _, _, m in calls] == [512] * 3
    assert all(buffer is buffers[index if fresh else 0] for index, (buffer, _, _) in enumerate(calls))
    for buffer in buffers:
        buffer.destroy.assert_called_once()


def test_matrix_dedup_and_invalid_member():
    args = st.make_parser().parse_args(["--num-tokens", "8", "8", "16"])
    assert [case.num_tokens for case in st.matrix_cases(args)] == [8, 16]
    args = st.make_parser().parse_args(["--num-tokens", "8", "513"])
    with pytest.raises(ValueError, match="Unsupported LL combination"):
        st.validate_args(args, 16)


def test_native_preflight_dispatch_and_combine():
    calls = []
    native = SimpleNamespace(
        low_latency_layout=lambda *shape: {} if shape[2] == 4096 else None,
        low_latency_combine_tiling=lambda *shape: calls.append(shape),
    )
    args = st.make_parser().parse_args(["--dtype", "fp8", "--hidden", "4096", "7168"])
    with pytest.raises(ValueError, match="dispatch layout rejected"):
        st.validate_native_cases(native, list(st.matrix_cases(args)), 16)
    assert calls == [(16, 16, 4096, 8, 128, "bfloat16", 512)]
    native.low_latency_layout = lambda *shape: {}

    def reject_combine(*shape):
        raise ValueError("combine UB exceeded")

    native.low_latency_combine_tiling = reject_combine
    with pytest.raises(ValueError, match="combine UB exceeded"):
        st.validate_native_cases(native, list(st.matrix_cases(args)), 16)


def test_case_progress_identifies_failure(tmp_path):
    args = st.parse_args(["--num-tokens", "16", "--do-cpu-sync", "0"])
    args.case_id = 7
    args.run_directory = str(tmp_path)
    st.record_case_progress(args, 3, 16, "normal", "combine.profile")
    st.record_case_progress(args, 3, 16, "normal", "failed", RuntimeError("device failure"))
    path = tmp_path / "case_00007/normal/progress_rank_003.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]["case_id"] == 7 and rows[-1]["rank"] == 3
    assert rows[-1]["failed_phase"] == "combine.profile"
    assert rows[-1]["config"]["do_cpu_sync"] is False
    assert rows[-1]["error"] == "RuntimeError: device failure"


def test_case_result_omits_raw_samples_without_changing_statistics():
    result = {"case_id": 1}
    for operation in ("dispatch", "combine"):
        result[operation] = st.summarize_kernel([[2, 4], [4, 8]], operation, 0)
    summary = st.case_result_summary(result)
    for operation in ("dispatch", "combine"):
        assert all("kernel_us" not in row for row in summary[operation]["ranks"])
        assert result[operation]["ranks"][0]["kernel_us"] == [2, 4]
        assert summary[operation]["max_rank_mean_kernel_us"] == 6
        assert summary[operation]["ranks"][0]["mean_us"] == 3


def test_explicit_endpoints_required():
    with socket.socket() as listener:
        listener.bind(("", 0))
        port = str(listener.getsockname()[1])
    args = st.parse_args([])
    assert args.master_addr is None and args.master_port is None and args.shmem_ip_port is None
    with pytest.raises(ValueError, match="Explicit"):
        st.configure_endpoints(args, {})
    with pytest.raises(ValueError, match="Explicit"):
        st.configure_endpoints(args, {"MASTER_ADDR": "host0", "MASTER_PORT": port})
    env = {"MASTER_ADDR": "host0", "MASTER_PORT": port, "DEEPEP_SHMEM_ENDPOINT": f"tcp://host0:{port}"}
    st.configure_endpoints(args, env)
    explicit = st.parse_args(["--master-addr", "host1", "--master-port", port, "--shmem-port", port])
    st.configure_endpoints(explicit, env)
    assert env == {"MASTER_ADDR": "host1", "MASTER_PORT": port, "DEEPEP_SHMEM_ENDPOINT": f"tcp://host1:{port}"}
    explicit.master_port = 0
    with pytest.raises(ValueError, match="Invalid master_port"):
        st.configure_endpoints(explicit, {})


def test_json_fp8_scale_matrix_covers_sync_modes(tmp_path):
    config = tmp_path / "fp8.json"
    config.write_text(
        json.dumps(
            {
                "num_nodes": 2,
                "matrix": {
                    "dtype": ["fp8"],
                    "fp8_scale_dtype": ["int32", "float32"],
                    "do_cpu_sync": [0, 1],
                },
            }
        )
    )
    args = st.parse_args(["--config", str(config)])
    cases = list(st.matrix_cases(args))
    assert {(case.fp8_scale_dtype, case.do_cpu_sync) for case in cases} == {
        (scale, sync) for scale in ("int32", "float32") for sync in (0, 1)
    }
    assert all(
        st.case_config(case, st.validate_args(case, 16))["fp8_scale_dtype"] == case.fp8_scale_dtype for case in cases
    )


@pytest.mark.parametrize("iterations", [1, 40, 41, 100, 101])
def test_exp_prefix_stays_fixed_independent_of_operator_iterations(iterations):
    args = st.parse_args(["--num-iters", str(iterations)])
    assert (args.delay_exp_before, args.delay_exp_after) == (100, 0)
    st.validate_args(args, 16)


def test_delay_defaults_honor_json_and_explicit_overrides(tmp_path):
    path = tmp_path / "delay.json"
    path.write_text(json.dumps({"loops": 100, "delay_exp_before": 100}))
    args = st.parse_args(["--config", str(path)])
    assert (args.delay_exp_before, args.delay_exp_after) == (100, 0)
    st.validate_args(args, 16)
    args = st.parse_args(["--config", str(path), "--num-iters", "80", "--delay-exp-after", "7"])
    assert (args.delay_exp_before, args.delay_exp_after) == (100, 7)
    with pytest.raises(ValueError, match="Reference profiler requires"):
        st.validate_args(args, 16)


@pytest.mark.parametrize('count', [200, 0, 1, 99, 101])
def test_cannot_change_the_fixed_exp100_prefix(count):
    args = st.parse_args(['--delay-exp-before', str(count)])
    with pytest.raises(ValueError, match='fixed batch'):
        st.validate_args(args, 16)


def _wait_rows(iterations, cores, stride, table, batch_tag=1):
    return [
        [[table[index] - 1_000, table[index] + 10, batch_tag, core] + [0] * (stride - 4)
         for core in range(cores)]
        for index in range(iterations)
    ]


def test_wait_record_evidence_needs_a_128_byte_slot():
    table = [10 ** 6 * (index + 1) for index in range(4)]
    rows = _wait_rows(4, 3, 16, table)
    evidence = st.validate_wait_records(rows, iterations=4, cores=3, words=4, stride_words=16,
                                        batch_tag=1, table=table, rank=0, label="replay")
    assert len(evidence["local_release"]) == 4 and evidence["core_skew"] == [0, 0, 0, 0]

    narrow = [[slot[:4] for slot in node] for node in rows]
    with pytest.raises(RuntimeError, match="slot width"):
        st.validate_wait_records(narrow, iterations=4, cores=3, words=4, stride_words=16,
                                 batch_tag=1, table=table, rank=0, label="replay")

    for node, core, word, value, error in [
        (2, 1, 0, -1, "no wait record"),
        (1, 2, 3, 1, "not this call"),
        (1, 0, 1, table[1] - 5, "released early"),
        (0, 0, 0, table[0] + 5, "entered after its deadline"),
    ]:
        invalid = _wait_rows(4, 3, 16, table)
        invalid[node][core][word] = value
        with pytest.raises(RuntimeError, match=error):
            st.validate_wait_records(invalid, iterations=4, cores=3, words=4, stride_words=16,
                                     batch_tag=1, table=table, rank=0, label="replay")

    # The capture pass has no deadlines yet, so it only proves completeness.
    st.validate_wait_records(_wait_rows(4, 3, 16, table), iterations=4, cores=3, words=4,
                             stride_words=16, batch_tag=1, table=None, rank=0, label="capture")


def test_wait_table_contract_rejects_the_previous_abi():
    native = SimpleNamespace(
        low_latency_clock_wait_record_words=4,
        low_latency_clock_wait_record_fields=["enter", "release", "batch", "core"],
        low_latency_clock_wait_schema=2,
        low_latency_clock_wait_record_stride_words=16,
        low_latency_clock_wait_record_stride_bytes=128,
        low_latency_clock_wait_record_alignment_bytes=128,
        low_latency_clock_wait_arg_bytes=40,
        low_latency_clock_cycles_per_second=1_000_000_000,
        low_latency_clock_wait_table=lambda: None,
    )
    assert st.clock_wait_table_contract(native) == (4, 16)
    native.low_latency_clock_wait_schema = 1
    native.low_latency_clock_wait_record_stride_words = 4
    native.low_latency_clock_wait_record_stride_bytes = 32
    native.low_latency_clock_wait_record_alignment_bytes = 32
    with pytest.raises(RuntimeError, match="schema 2"):
        st.clock_wait_table_contract(native)


def test_reference_base_is_ahead_of_every_rank():
    models = [
        {"rank": 0, "l0": 1_000, "r0": 1_000, "alpha_num": 1, "alpha_den": 1,
         "windows": [{"l": 1_000, "r": 1_000}]},
        {"rank": 1, "l0": 900, "r0": 1_200, "alpha_num": 1, "alpha_den": 1,
         "windows": [{"l": 1_100, "r": 1_400}]},
    ]
    assert st.reference_base(models, 200_000) == 1_400 + 200_000 * 1000


def test_graph_calibration_arguments_are_bounded():
    base = ["--clock-align", "--clock-align-mode", "graph", "--dispatch-only", "--do-cpu-sync", "0",
            "--num-processes", "16"]
    assert st.validate_args(st.parse_args(base), 16) == 512
    for extra in (["--clock-align-calibration-windows", "0"],
                  ["--clock-align-calibration-gap-secs", "-1"],
                  ["--clock-align-model-max-age-secs", "0"]):
        with pytest.raises(ValueError):
            st.validate_args(st.parse_args(base + extra), 16)


def _profiler_csv(path, rows):
    path.write_text("Name,Duration(us),Start Time(us)\n" + "\n".join(rows))


def test_profiler_admits_both_aot_and_jit_dispatch_names(tmp_path):
    for name in ("dispatch_server_dedup_kernel", "dispatch_jit"):
        rows = []
        for index in range(100):
            rows.append(f"clock_wait_table,1,{index * 200}")
            rows.append(f"{name},{index + 2},{index * 200 + 1}")
        _profiler_csv(tmp_path / "kernel_details.csv", rows)
        expected = list(range(2, 102))
        assert st.kernel_durations(tmp_path, st.DISPATCH_LOGICAL_NAME, 100) == expected
        assert st.graph_replay_perf(tmp_path, 100, "dispatch") == expected
        records = st.profiler_kernel_records(tmp_path, st.DISPATCH_PROFILER_ENTRIES)
        dispatches = [row for row in records if row["logical"] == st.DISPATCH_LOGICAL_NAME]
        assert dispatches[0]["entry"] == name and dispatches[0]["name"] == name
        assert dispatches[0]["source"].endswith("kernel_details.csv")


def test_profiler_rejects_wrong_counts_wait_gaps_and_extra_tasks(tmp_path):
    path = tmp_path / "kernel_details.csv"
    pairs = [(f"clock_wait_table,1,{i * 200}", f"dispatch_jit,40,{i * 200 + 1}") for i in range(100)]

    near = [f"clock_wait_table_v1,1,{i * 200}" for i in range(100)]
    near += [f"dispatch_jit_suffix,40,{i * 200 + 1}" for i in range(100)]
    for rows, count, error in [
        ([row for pair in pairs[:99] for row in pair], 100, "expected 100"),
        ([pair[1] for pair in pairs], 100, "0 waits"),
        (["clock_wait_table,1,0", "clock_wait_table,1,10",
          "dispatch_jit,40,20", "dispatch_jit,40,30"], 2, "alternate"),
        (near, 100, "expected 100"),
    ]:
        _profiler_csv(path, rows)
        with pytest.raises(ValueError, match=error):
            st.graph_replay_perf(tmp_path, count, "dispatch")

    _profiler_csv(path, [row for pair in pairs for row in pair] * 2)
    with pytest.raises(ValueError, match="expected 100"):
        st.kernel_durations(tmp_path, st.DISPATCH_LOGICAL_NAME, 100)


def test_peer_budget_takes_the_worst_two_of_one_iteration():
    payloads = [dict(rank=0, error_ns=[4], release=[10]), dict(rank=1, error_ns=[1000], release=[20])]
    summary = st.check_submit_budget(payloads, 2, 1, None, "test", 0)
    assert summary["global_max_error_ns"] == 1000
    assert summary["pair_error_bounds_ns"] == [1004]
    assert summary["pair_error_bound_ns_max"] == 1004
    assert summary["accuracy_status"] == "reported_only"

    swapped = [dict(rank=0, error_ns=[1000], release=[10]), dict(rank=1, error_ns=[4], release=[20])]
    assert st.check_submit_budget(swapped, 2, 1, None, "test", 0)["pair_error_bounds_ns"] == [1004]

    two = [dict(rank=0, error_ns=[4, 1000], release=[1, 2]),
           dict(rank=1, error_ns=[1000, 4], release=[3, 4])]
    summary = st.check_submit_budget(two, 2, 2, None, "test", 0)
    assert summary["pair_error_bounds_ns"] == [1004, 1004]
    assert summary["pair_error_bound_ns_max"] == 1004

    single = st.check_submit_budget([dict(rank=0, error_ns=[7], release=[1])], 1, 1, None, "test", 0)
    assert single["pair_error_bounds_ns"] == [0] and single["global_max_error_ns"] == 7


def test_peer_budget_rejects_bad_payloads_and_threshold_breaches():
    good = [dict(rank=0, error_ns=[4], release=[10]), dict(rank=1, error_ns=[1000], release=[20])]
    with pytest.raises(RuntimeError, match="2 ranks"):
        st.check_submit_budget(good[:1], 2, 1, None, "test", 0)
    with pytest.raises(RuntimeError, match="rank order"):
        st.check_submit_budget([dict(rank=1), dict(rank=0)], 2, 1, None, "test", 0)
    with pytest.raises(RuntimeError, match="length"):
        st.check_submit_budget([dict(rank=0, error_ns=[4, 5]), dict(rank=1, error_ns=[1])],
                               2, 1, None, "test", 0)
    with pytest.raises(RuntimeError, match="invalid"):
        st.check_submit_budget([dict(rank=0, error_ns=[-4]), dict(rank=1, error_ns=[1])],
                               2, 1, None, "test", 0)
    with pytest.raises(RuntimeError, match="exceeds"):
        st.check_submit_budget(good, 2, 1, 1000, "test", 0, replay_id=2)


def _fake_windows(rank, count=3):
    base = 10 ** 12
    span = 5 * 10 ** 9
    return [dict(window=index, rank=rank, l=base + index * span, r=base + index * span,
                 error_cycles=9_000, round_trip_cycles=18_000, sequence=0,
                 valid_samples=64, rejected_samples=0) for index in range(count)]


def test_model_admission_names_the_failing_phase():
    models = [st.ll_clock_model.fit_model(_fake_windows(rank), rank) for rank in range(2)]
    st.validate_clock_models(models, 2, "reanchor", 1, 2)
    models[1] = dict(rank=1)
    with pytest.raises(RuntimeError, match=r"phase=reanchor rank=1 replay=2.*missing"):
        st.validate_clock_models(models, 2, "reanchor", 1, 2)


def test_capture_records_are_only_written_by_the_probe_replay():
    table = [10 ** 6 * (index + 1) for index in range(2)]
    records = [[[-1] * 16 for _ in range(2)] for _ in range(2)]

    def clear():
        for node in records:
            for slot in node:
                slot[:] = [-1] * 16

    def replay():
        for index, node in enumerate(records):
            for core, slot in enumerate(node):
                slot[0] = table[index] - 1000
                slot[1] = table[index] + 10
                slot[2] = 1
                slot[3] = core

    st.assert_records_untouched(records, 0, "capture")
    probe = st.probe_capture_records(clear, replay, lambda: records, iterations=2, cores=2,
                                     words=4, stride_words=16, batch_tag=1, rank=0)
    assert len(probe["local_release"]) == 2

    def missing():
        replay()
        records[1][1][0] = -1

    with pytest.raises(RuntimeError, match="probe_replay"):
        st.probe_capture_records(clear, missing, lambda: records, iterations=2, cores=2,
                                 words=4, stride_words=16, batch_tag=1, rank=0)

    written = [[[-1] * 16 for _ in range(2)] for _ in range(2)]
    written[0][0][0] = 5
    with pytest.raises(RuntimeError, match="already has a record"):
        st.assert_records_untouched(written, 0, "capture")


def test_graph_output_checks_every_node_against_the_route():
    entries = [[(0, 0), (0, 1), (1, 0), (1, 1)], [(2, 0)]]
    # Two local experts times three source ranks: statuses are expert-major and
    # cumulative, which is neither the per-expert count nor a padded row count.
    expected = [2, 4, 4, 4, 4, 5]
    assert st.expected_send_counts(entries, 3) == expected

    def output(values):
        counts = SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: list(values)))
        return (None, None, None, SimpleNamespace(send_counts=counts), None)

    captured = [output(expected) for _ in range(3)]
    st.verify_graph_outputs(captured, expected, None, 0, 0)

    stale = [output(expected), output([-1] * len(expected))]
    with pytest.raises(AssertionError, match="replay 1 node 1"):
        st.verify_graph_outputs(stale, expected, None, 0, 1)

    mixed = [output(expected), output([2, 4, 4, 4, 4, 4]), output(expected)]
    with pytest.raises(AssertionError, match="node 1 count output differs at 5"):
        st.verify_graph_outputs(mixed, expected, None, 0, 0)


def test_profiler_replays_inside_the_active_step(tmp_path, monkeypatch):
    events = []
    state = {"action": "none", "now": 0, "deadline": None}

    class FakeProfile:
        def __enter__(self):
            state["now"] += 3  # startup can exceed the two-second replay lead
            state["action"] = "active"
            events.append("start_trace")
            return self

        def __exit__(self, *exc):
            events.append("finalize")
            state["action"] = "none"
            return False

        def step(self):
            events.append(f"step:{state['action']}")
            if state["action"] == "active":
                state["action"] = "none"

    class FakeGraph:
        def replay(self):
            events.append(f"replay:{state['action']}")
            if state["deadline"] is not None:
                assert state["deadline"] > state["now"]

    class FakeStreamContext:
        def __enter__(self):
            events.append("stream_enter")
            return None

        def __exit__(self, *exc):
            return False

    fake_torch = SimpleNamespace(npu=SimpleNamespace(
        stream=lambda stream: FakeStreamContext(),
        synchronize=lambda: events.append("synchronize")))
    fake_npu = SimpleNamespace(profiler=SimpleNamespace(
        profile=lambda **kwargs: FakeProfile(),
        schedule=lambda **kwargs: None,
        tensorboard_trace_handler=lambda path: None,
        _ExperimentalConfig=lambda **kwargs: None,
        AiCMetrics=SimpleNamespace(PipeUtilization=None),
        ProfilerLevel=SimpleNamespace(Level1=None),
        ExportType=SimpleNamespace(Text=None)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch_npu", fake_npu)
    monkeypatch.setattr(st, "graph_replay_perf", lambda *args: ["extracted"])

    assert st.replay_with_profile(FakeGraph(), object(), tmp_path / "profile", 100, "dispatch") == ["extracted"]
    assert events == ["start_trace", "stream_enter", "replay:active", "synchronize",
                      "step:active", "finalize"]

    windows = _fake_windows(0)
    model = st.ll_clock_model.fit_model(windows, 0)
    initial_cycle = windows[-1]["l"]
    args = SimpleNamespace(clock_align_model_max_age_secs=600, clock_align_calibration_windows=3)

    def fresh_window(*args):
        events.append("anchor")
        cycle = initial_cycle + state["now"] * 1_000_000_000
        return dict(windows[-1], window=3, l=cycle, r=cycle, error_cycles=0, round_trip_cycles=0)

    def gather(args, payload, key):
        events.append("ready" if ".graph.ready." in key else "anchor_gather")
        return [payload]

    monkeypatch.setattr(st, "clock_window", fresh_window)
    monkeypatch.setattr(st, "host_gather", gather)

    def prepare():
        assert state["action"] == "active"
        # Choosing a base after startup still fails if its device anchor is old.
        stale = st.reference_base([model], 2_000_000)
        assert stale < initial_cycle + state["now"] * 1_000_000_000
        fresh, models, raw, reanchor = st.refresh_graph_clock_model({}, args, "dispatch", 0, model, 1, 0)
        assert raw is None and reanchor["accepted"] and fresh["l0"] > model["l0"]
        state["deadline"] = (st.reference_base(models, 2_000_000) - initial_cycle) / 1_000_000_000
        events.append("prepare_deadline")

    events.clear()
    assert st.replay_with_profile(
        FakeGraph(), object(), tmp_path / "prepared", 100, "dispatch", prepare=prepare
    ) == ["extracted"]
    assert events == ["start_trace", "ready", "anchor", "anchor_gather", "prepare_deadline", "stream_enter", "replay:active",
                      "synchronize", "step:active", "finalize"]

    events.clear()
    state["action"] = "none"
    state["deadline"] = None
    with FakeProfile():
        FakeProfile().step()
        FakeGraph().replay()
    assert "replay:none" in events


def test_ep16_urma_rdma_topology_and_wire(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    source = tmp_path / "ep16_urma_rdma_wire.cpp"
    source.write_text(r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <vector>
#include <deep_ep/comm/rdma_wire.hpp>
#include <deep_ep/comm/udma_sgl.hpp>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <deep_ep/layout/ep/ep16_rdma_state.hpp>

using namespace deep_ep;

struct FakeRdmaIo {
    std::vector<uint8_t> sq;
    std::vector<uint8_t> cq;
    std::vector<uint8_t> scratch;
    std::vector<rdma::Pending> pending;
    uint32_t published_head = 0, published_sq_tail = 0, published_cq_tail = 0;
    uint32_t doorbells = 0;
    uint64_t sq_base = 0x100000ULL, cq_base = 0x200000ULL, pending_base = 0x300000ULL;

    FakeRdmaIo(uint32_t sq_depth, uint32_t cq_depth, uint32_t pend_cap)
        : sq(sq_depth * 64U, 0), cq(cq_depth * 64U, 0xffU), scratch(8192U, 0), pending(pend_cap) {}

    void write_word(uint32_t offset, uint32_t value) {
        std::memcpy(scratch.data() + offset, &value, 4U);
    }
    void invalidate_next(uint64_t address, uint8_t owner) {
        sq[address - sq_base] = owner;
    }
    void copy_sq(uint64_t address, uint32_t offset, uint32_t bytes) {
        std::memcpy(sq.data() + (address - sq_base), scratch.data() + offset, bytes);
    }
    void store_pending(uint64_t address, rdma::Pending p) {
        pending[(address - pending_base) / sizeof(rdma::Pending)] = p;
    }
    rdma::Pending load_pending(uint64_t address) {
        return pending[(address - pending_base) / sizeof(rdma::Pending)];
    }
    void publish_sq(const rdma::Queue&, uint32_t head) {
        published_head = head;
        ++doorbells;
    }
    uint32_t cqe_cache[16]{};
    void read_cqe(uint64_t address) {
        std::memcpy(cqe_cache, cq.data() + (address - cq_base), 64U);
    }
    uint32_t cqe_word(uint32_t index) const { return cqe_cache[index]; }
    void publish_completion(const rdma::Queue&, uint32_t sq_tail, uint32_t cq_tail) {
        published_sq_tail = sq_tail;
        published_cq_tail = cq_tail;
    }
    void inject_cqe(const rdma::Queue& q, uint32_t cq_idx, uint32_t wr_end, uint32_t opcode = 0U) {
        const uint32_t slot = cq_idx & (q.cq_depth - 1U);
        uint32_t words[16]{};
        const uint32_t owner = (cq_idx & q.cq_depth) ? 1U : 0U;
        words[0] = (owner << 31U) | (q.qpn & 0xfffffU);
        words[1] = opcode << 27U;
        words[7] = ((wr_end - 1U) & 0xffffU) << 16U;
        std::memcpy(cq.data() + slot * 64U, words, 64U);
    }
};

int main() {
    // 1. Verify 2x8P URMA peer coverage and 28-Jetty disjoint ownership across all 16 ranks.
    for (uint32_t rank = 0U; rank < 16U; ++rank) {
        std::set<uint32_t> urma_peers;
        for (uint32_t slot = 0U; slot < 8U; ++slot) {
            const uint32_t p = ep16_rdma::UrmaPeer(rank, slot);
            assert(p < 16U && p != rank);
            urma_peers.insert(p);
            if (slot < 3U) {
                assert((rank >> 2U) == (p >> 2U));  // same 4P Mesh
            } else if (slot < 7U) {
                assert(ep16_rdma::SameZone(rank, p) && (rank >> 2U) != (p >> 2U));  // other 4P same-zone CLOS
            } else {
                assert(p == ep16_rdma::PairedRank(rank));  // paired cross-zone CLOS
            }
        }
        assert(urma_peers.size() == 8U);

        // Track physical SHMEM Jetties owned by each URMA AIV core:
        // Same-4P Mesh -> distinct (peer, qp); Cross-4P CLOS -> shared (0xFFFF, qp).
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> jetty_owner;
        for (uint32_t g = 0U; g < 4U; ++g) {
            for (uint32_t lane = 0U; lane < 4U; ++lane) {
                const uint32_t core = g * 8U + lane;
                assert(is_urma_sender(core) && !is_rdma_sender(core));
                for (uint32_t s = 0U; s < 2U; ++s) {
                    const uint32_t slot = lane * 2U + s;
                    const uint32_t peer = ep16_rdma::UrmaPeer(rank, slot);
                    const uint32_t qp = ep16_rdma::UrmaQpIndex(g, slot);
                    const bool is_mesh = (rank >> 2U) == (peer >> 2U);
                    assert(is_mesh ? qp < 4U : qp < 16U);
                    const auto key = std::make_pair(is_mesh ? peer : 0xFFFFU, qp);
                    auto it = jetty_owner.find(key);
                    if (it != jetty_owner.end()) {
                        // Only the exact same AIV core may share a CLOS Jetty sequentially (lane 2 slots 4&5).
                        assert(it->second == core);
                    } else {
                        jetty_owner[key] = core;
                    }
                }
            }
        }
        assert(jetty_owner.size() == 28U);  // 12 Mesh + 16 CLOS < 32/UDIE
    }

    // 2. Verify 32-QP RDMA cross-zone coverage, disjoint ownership, and QP0 exclusion.
    for (uint32_t rank = 0U; rank < 16U; ++rank) {
        std::set<std::pair<uint32_t, uint32_t>> rdma_queues;
        for (uint32_t g = 0U; g < 4U; ++g) {
            const uint32_t qp = ep16_rdma::RdmaQpIndex(g);
            assert(qp >= 1U && qp < ep16_rdma::kRoceQpsPerPeer);  // QP0 reserved by SHMEM
            for (uint32_t r = 0U; r < 4U; ++r) {
                const uint32_t core = g * 8U + 4U + r;
                assert(is_rdma_sender(core) && !is_urma_sender(core));
                for (uint32_t i = 0U; i < 2U; ++i) {
                    const uint32_t peer = ep16_rdma::RdmaPeer(rank, r * 2U + i);
                    assert(!ep16_rdma::SameZone(rank, peer));
                    assert(rdma_queues.insert({peer, qp}).second);
                }
            }
        }
        assert(rdma_queues.size() == 32U);
    }

    // 3. Verify TileXR deterministic 13% candidate selection formula.
    uint32_t selected = 0U;
    for (uint32_t n = 0U; n < 512U; ++n) {
        const bool s = ep16_rdma::SelectCandidate(n, 13U);
        const bool expected = ((n + 1U) * 13U) / 100U != (n * 13U) / 100U;
        assert(s == expected);
        selected += uint32_t(s);
    }
    assert(selected == (512U * 13U) / 100U);  // 66 out of 512
    for (uint32_t n = 0U; n < 512U; ++n) assert(!ep16_rdma::SelectCandidate(n, 0U));
    for (uint32_t n = 0U; n < 512U; ++n) assert(ep16_rdma::SelectCandidate(n, 100U));

    // 4. Verify 2-SGE and 1-SGE UDMA WQE wire encoding.
    udma_sgl::MemView mv{1U, 3U, 0x1234U, 0x5678U, 0x9abcU, 0x11223344ULL, 0x55667788ULL, 0x40000000ULL, 0x80000000ULL};
    uint64_t wqe2[16]{};
    udma_sgl::encode_write_2sge(wqe2, mv, 0x1000ULL, 0x2000ULL, 3712U, 0x3000ULL, 96U, udma_sgl::kOdrRo, true);
    assert(((wqe2[0] >> 16U) & 0x3fU) == (udma_sgl::kOdrRo | udma_sgl::kFlagCqeBit));
    assert(((wqe2[0] >> 40U) & 0xffU) == 3U);  // UDMA_OP_WRITE == 3
    assert(udma_sgl::kOdrRo == 5U && udma_sgl::kOdrSo == 6U);
    assert(((wqe2[1] >> 24U) & 0xffU) == 2U);  // sge_num == 2
    assert(wqe2[5] == mv.remote_mr_base + 0x1000ULL);
    assert(wqe2[6] == 3712ULL && wqe2[7] == mv.local_heap_base + 0x2000ULL);
    assert(wqe2[8] == 96ULL && wqe2[9] == mv.local_heap_base + 0x3000ULL);
    for (uint32_t i = 10U; i < 16U; ++i) assert(wqe2[i] == 0ULL);

    uint64_t wqe1[8]{};
    udma_sgl::encode_write_1sge(wqe1, mv, 0x5000ULL, 0x6000ULL, 64U, udma_sgl::kOdrRo, false);
    assert(((wqe1[0] >> 16U) & 0x3fU) == udma_sgl::kOdrRo);
    assert(((wqe1[1] >> 24U) & 0xffU) == 1U);  // sge_num == 1
    assert(wqe1[6] == 64ULL && wqe1[7] == mv.local_heap_base + 0x6000ULL);

    // 5. Verify HNS-1825 2-SGE batch submit, SQ ring wrap, and tail-only CQE completion.
    FakeRdmaIo io(16U, 16U, 16U);
    rdma::Queue q{io.sq_base, io.cq_base, 1U, 2U, 3U, 4U, 5U, 6U, io.pending_base,
                  0x80000000ULL, 1ULL << 30U, 0x90000000ULL, 1ULL << 30U,
                  16U, 16U, 64U, 16U, 0x42U, 0x11111100U, 0x22222200U, 4U, 4U, 7U, 1U, 3U};
    assert(rdma::validate_queue(q) == rdma::Status::success);
    rdma::QueueState st{};
    for (uint32_t round = 0U; round < 6U; ++round) {
        const uint32_t batch = 5U;  // 5 * 2 = 10 BBs -> wraps 16-BB SQ ring across rounds!
        uint32_t sq = st.sq_head, wr = st.wr_head;
        for (uint32_t i = 0U; i < batch; ++i) {
            const rdma::Sge sges[2] = {{0x1000ULL + i * 3712ULL, 3712U, 0U}, {0x90000ULL + i * 96ULL, 96U, 0U}};
            rdma::encode_write(q, io, i * 128U, sq, wr, i * 4096ULL, sges, 2U, 3808U, (i + 1U) == batch);
            sq += 2U;
            ++wr;
        }
        assert(rdma::post_send_batch(q, st, io, 0U, batch, batch * 2U) == rdma::Status::success);
        assert(io.doorbells == round + 1U);
        assert(rdma::poll_completion(q, st, io) == rdma::Status::pending);
        io.inject_cqe(q, round, st.wr_head);
        assert(rdma::quiet(q, st, io, 8U) == rdma::Status::success);
        assert(st.sq_completed == st.sq_head && st.wr_completed == st.wr_head && st.cq_completed == st.cq_head);
    }
    return 0;
}
""")
    binary = tmp_path / "ep16_urma_rdma_wire"
    result = subprocess.run([
        compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
        "-I" + str(Path(st.__file__).resolve().parents[2] / "deep_ep/include"),
        str(source), "-o", str(binary),
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    subprocess.run([str(binary)], check=True)
