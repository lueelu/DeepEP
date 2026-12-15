// Copyright (c) 2026, Lu Lu
// EP16 2x8P URMA + RDMA (13% cross-zone offload) + MEM 2nd-hop Dispatch layout.
// Preserves the 3-bank [0, 1 GiB) arena, Bank 0 phase/clock prefix, and Pair8 Combine contract.
#pragma once
#include <cstdint>
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/layout/ep/ep16_rdma_state.hpp>

namespace deep_ep {

constexpr uint32_t kEp16MaxTokens = 512U;
constexpr uint64_t kPair8ShapeStripe = 96ULL << 20U;
constexpr uint32_t kPlanTokens = 7U, kPlanRecordBytes = 64U;
constexpr uint64_t kPlanAreaBytes = ((kEp16MaxTokens + kPlanTokens - 1U) / kPlanTokens) * 512U;
constexpr uint32_t kPair8HandleTag = 0x50325831U;

// EP16 owns disjoint Dispatch, MEM Combine, URMA and final flag regions.
// URMA already contains its own ping-pong banks; only MEM's remainder is split.
constexpr uint64_t kEp16DispatchBytes = 1ULL << 30U;
constexpr uint32_t kEp16DispatchBanks = 3U;
constexpr uint64_t kEp16DispatchBankBytes = 256ULL << 20U;
static_assert(kEp16DispatchBanks * kEp16DispatchBankBytes < kEp16DispatchBytes);
constexpr uint64_t kEp16CombineUrmaBytes = 512ULL << 20U;
constexpr uint64_t kEp16FlagTailBytes = DISPATCH_DEDUP_FLAG_BUFF_BYTES;
constexpr uint64_t kEp16CombineUrmaBase =
    kEpServerDedupPeerBytes - kEp16FlagTailBytes - kEp16CombineUrmaBytes;
constexpr uint64_t kEp16CombineMemBase = kEp16DispatchBytes;
constexpr uint64_t kEp16CombineMemBankBytes = (kEp16CombineUrmaBase - kEp16CombineMemBase) / 2U;
constexpr uint64_t kEp16MaxPeerBiasBytes = (kNumMaxRanksPerGroup - 1ULL) * 1024U;
static_assert(kEp16CombineMemBase + 2U * kEp16CombineMemBankBytes == kEp16CombineUrmaBase);
static_assert(kEp16CombineUrmaBase + kEp16CombineUrmaBytes + kEp16FlagTailBytes == kEpServerDedupPeerBytes);

constexpr uint32_t kLocalBatchTokens = 8U, kReceiverSlots = 8U, kReceiverBanks = 2U;
constexpr uint32_t kRelaySlots = 8U;
constexpr uint32_t kEp16TokenSentinel = 0x7F807FFFU;  // BF16/FP8 NaN and symmetric INT8's reserved -128.
constexpr uint32_t kEp16WireEpochTag = 0x80000000U;
constexpr uint32_t kEp16CountTokenShift = 16U, kEp16CountValueMask = 0xFFFFU;
static_assert(kEp16MaxTokens * 8U <= kEp16CountValueMask);
static_assert((kEp16TokenSentinel >> kEp16CountTokenShift) > kEp16MaxTokens);
static_assert((kEp16TokenSentinel & kEp16WireEpochTag) == 0U, "WireEpoch bit 31 never collides with sentinel");

// 56-AIV TileXR EP16 full-operator core partition:
// - Cores 0..31: 4 token groups x (4 URMA sender/relay + 4 RDMA sender) = 16 URMA + 16 RDMA
// - Cores 32..55: 24 receivers (32..47 also publish 16 CountFrames; 48..55 forward 8 cross-zone CountFrames)
constexpr uint32_t kEp16SenderGroups = 4U;
constexpr uint32_t kEp16UrmaPerGroup = 4U;
constexpr uint32_t kEp16RdmaPerGroup = 4U;
constexpr uint32_t kEp16SendersPerGroup = kEp16UrmaPerGroup + kEp16RdmaPerGroup;
constexpr uint32_t kSenderCount = kEp16SenderGroups * kEp16UrmaPerGroup;  // 16 URMA senders (also MEM 2nd-hop relay)
constexpr uint32_t kRelayCount = kEp16SenderGroups * kEp16RdmaPerGroup;   // 16 RDMA senders
constexpr uint32_t kTotalSenders = kSenderCount + kRelayCount;            // 32 senders
constexpr uint32_t kReceiverCount = 24U;                                  // 24 receivers
constexpr uint32_t kReceiverBegin = kTotalSenders;                        // 32
constexpr uint32_t kCountProducerEnd = kReceiverBegin + 16U;              // 48
constexpr uint32_t kCountRelayEnd = kCountProducerEnd + 8U;               // 56
constexpr uint32_t kCountRelayFrames = 8U;
constexpr uint32_t kEp16CountFramesTotal = 16U + kCountRelayFrames;       // 24 (16 recv + 8 relay)
constexpr uint32_t kRelayPairedRankBit = 8U;                              // 2x8P paired rank = rank ^ 8
static_assert(kSenderCount + kRelayCount + kReceiverCount == 56U);
static_assert(kCountRelayEnd == 56U);

// Each core owns a separate 512 B GM slot in Bank 0 prefix for its monotonic round epoch.
constexpr uint32_t kEp16PhaseOffset = 32U, kEp16PhaseStride = 512U;
static_assert(kEp16PhaseOffset + sizeof(uint32_t) <= kEp16PhaseStride);
static_assert(kEp16PhaseOffset + uint64_t(kTotalSenders + kReceiverCount) * kEp16PhaseStride <=
              kEpServerDedupControlBytes);

__aicore__ inline constexpr uint32_t Ep16NextBank(uint32_t bank) {
    return bank + 1U == kEp16DispatchBanks ? 0U : bank + 1U;
}

__aicore__ inline constexpr uint32_t Ep16PreviousBank(uint32_t bank) {
    return bank == 0U ? kEp16DispatchBanks - 1U : bank - 1U;
}

__aicore__ inline constexpr uint32_t Ep16WireEpoch(uint32_t epoch) {
    return (epoch & 0x7FFFFFFFU) | kEp16WireEpochTag;
}

__aicore__ inline constexpr bool is_sender(uint32_t core) {
    return core < kTotalSenders;
}

__aicore__ inline constexpr bool is_urma_sender(uint32_t core) {
    return core < kTotalSenders && (core & 7U) < kEp16UrmaPerGroup;
}

__aicore__ inline constexpr bool is_rdma_sender(uint32_t core) {
    return core < kTotalSenders && (core & 7U) >= kEp16UrmaPerGroup;
}

__aicore__ inline constexpr uint32_t Ep16SenderGroup(uint32_t core) {
    return core >> 3U;
}

__aicore__ inline constexpr uint32_t Ep16SenderLane(uint32_t core) {
    return core & 7U;
}

__aicore__ inline constexpr uint32_t Ep16UrmaWorkerIndex(uint32_t core) {
    return Ep16SenderGroup(core) * kEp16UrmaPerGroup + (core & 3U);
}

__aicore__ inline constexpr uint32_t Ep16RdmaWorkerIndex(uint32_t core) {
    return Ep16SenderGroup(core) * kEp16RdmaPerGroup + ((core & 7U) - kEp16UrmaPerGroup);
}

namespace layout {

enum class InputMode : uint32_t { Fp8 = 1U, SharedSmoothInt8 = 2U };

constexpr uint32_t kControlBytes = 96U;
constexpr uint32_t kBitmapFrameBytes = 64U;
constexpr uint32_t kStageFlagBytes = 32U;

__aicore__ inline constexpr uint32_t ceil_log2(uint32_t n) {
    uint32_t bits = 0U;
    for (uint32_t v = n - 1U; v; v >>= 1U) ++bits;
    return bits;
}

// 96B second-SGE control record appended to every 2-SGE URMA/RDMA write:
// - [0..15]:  expert_id[8] (uint16_t, 0xFFFF if invalid)
// - [16..31]: expert_ordinal[8] (uint16_t, per-(expert, src) dense ordinal)
// - [32..63]: global_id (src*M + token), duplicate_cards, relay_targets, reserved[5]
// - [64..95]: arrival trailer replicated x8: token_id for URMA/MEM, WireEpoch for RDMA
struct alignas(32) RoutingControl {
    uint16_t expert_id[8];
    uint16_t expert_ordinal[8];
    uint32_t global_id;
    uint32_t duplicate_cards;
    uint32_t relay_targets;
    uint32_t reserved[5];
    uint32_t trailer[8];
};
static_assert(sizeof(RoutingControl) == kControlBytes);
static_assert(offsetof(RoutingControl, expert_ordinal) == 16U);
static_assert(offsetof(RoutingControl, global_id) == 32U);
static_assert(offsetof(RoutingControl, duplicate_cards) == 36U);
static_assert(offsetof(RoutingControl, relay_targets) == 40U);
static_assert(offsetof(RoutingControl, trailer) == 64U);

// 64B group mirror bitmap frame sent on slot 7 (URMA 1-SGE WRITE to rank^8):
// - [0..15]:  4 x uint32_t bitmask covering up to 128 tokens in the group
// - [16..31]: token_first, token_count, reserved[2]
// - [32..63]: WireEpoch replicated x8
struct alignas(32) MirrorBitmapFrame {
    uint32_t bits[4];
    uint32_t token_first;
    uint32_t token_count;
    uint32_t reserved[2];
    uint32_t epoch[8];
};
static_assert(sizeof(MirrorBitmapFrame) == kBitmapFrameBytes);
static_assert(offsetof(MirrorBitmapFrame, epoch) == 32U);

// Unified generalized packet & receive-slot geometry:
// - payload_bytes = hidden_bytes + aligned_sf_bytes (e.g., H=3584 FP8 -> 3584 + 128 = 3712 B)
// - packet_bytes  = payload_bytes + 96 (e.g., H=3584 FP8 -> 3808 B)
// - slot_bytes    = align(packet_bytes + 32, 512) (H=3584 FP8 -> 4096 B; H=8192 FP8 -> 8704 B)
// - URMA / MEM writes [urma_offset, slot_bytes), where urma_offset = slot_bytes - packet_bytes (288 B @ H=3584).
//   Every 512B fragment tail probe (p*512 + 480) for p >= urma_first_probe sits inside [urma_offset, slot_bytes),
//   with the last probe at slot_bytes - 32 overwritten by token_id x 8.
// - RDMA writes [0, packet_bytes), ending with WireEpoch x 8 at rdma_flag_offset = packet_bytes - 32.
//   Since urma_offset >= 32, rdma_flag_offset <= slot_bytes - 64 < slot_bytes - 32 (strictly disjoint!).
template <bool Sampled = false>
struct TokenLayout {
    uint64_t num_hidden_bytes, num_sf_bytes;
    uint64_t aligned_sf_bytes, payload_bytes, packet_bytes, slot_bytes;
    uint64_t urma_offset, rdma_offset, rdma_flag_offset;
    uint64_t urma_first_probe, payload_probes, physical_probes, probe_count;
    uint64_t metadata_offset, metadata_bytes, sample_bytes;
    uint8_t* base;

    __aicore__ inline constexpr TokenLayout(uint32_t h, InputMode mode, uint8_t* ptr = nullptr)
        : num_hidden_bytes(h),
          num_sf_bytes(mode == InputMode::Fp8 ? (static_cast<uint64_t>(h) + 127U) / 128U * 4U
                                              : (mode == InputMode::SharedSmoothInt8 ? 4U : 0U)),
          aligned_sf_bytes(math::align<uint64_t>(num_sf_bytes, 32U)),
          payload_bytes(num_hidden_bytes + aligned_sf_bytes),
          packet_bytes(payload_bytes + kControlBytes),
          slot_bytes(math::align<uint64_t>(packet_bytes + 32U, 512U)),
          urma_offset(slot_bytes - packet_bytes),
          rdma_offset(0U),
          rdma_flag_offset(packet_bytes - 32U),
          urma_first_probe(urma_offset <= 480U ? 0U : 1U),
          payload_probes(slot_bytes / 512U - urma_first_probe),
          physical_probes(payload_probes),
          probe_count(payload_probes),
          metadata_offset(h),
          metadata_bytes(aligned_sf_bytes + kControlBytes),
          sample_bytes(payload_probes * 32U + metadata_bytes),
          base(ptr) {}

    __aicore__ inline constexpr uint32_t get_num_bytes() const {
        return static_cast<uint32_t>(Sampled ? sample_bytes : slot_bytes);
    }
    __aicore__ inline constexpr uint32_t get_valid_bytes() const {
        return static_cast<uint32_t>(packet_bytes);
    }
    __aicore__ inline constexpr uint32_t get_gm_stride() const {
        return static_cast<uint32_t>(slot_bytes);
    }
    __aicore__ inline constexpr uint32_t get_probe_offset(uint32_t probe) const {
        return static_cast<uint32_t>((urma_first_probe + probe) * 512U + 480U);
    }
    __aicore__ inline constexpr uint32_t get_sample_probe_offset(uint32_t probe) const {
        return probe * 32U;
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_base_ptr() const {
        return math::advance_ptr<T>(base, 0);
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_urma_ptr() const {
        return math::advance_ptr<T>(base, urma_offset);
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_rdma_ptr() const {
        return math::advance_ptr<T>(base, rdma_offset);
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_hidden_ptr(bool is_rdma = false) const {
        static_assert(!Sampled, "probe samples do not contain the hidden payload");
        return math::advance_ptr<T>(base, is_rdma ? rdma_offset : urma_offset);
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_sf_ptr(bool is_rdma = false) const {
        return math::advance_ptr<T>(base, (is_rdma ? rdma_offset : urma_offset) + num_hidden_bytes);
    }
    template <typename T = RoutingControl>
    __aicore__ inline T* get_control_ptr(bool is_rdma = false) const {
        return math::advance_ptr<T>(base, (is_rdma ? rdma_offset : urma_offset) + payload_bytes);
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_probe_ptr(uint32_t probe) const {
        return math::advance_ptr<T>(base, Sampled ? get_sample_probe_offset(probe) : get_probe_offset(probe));
    }
};

constexpr uint64_t kEp16MaxPayloadBytes = TokenLayout<>(8192U, InputMode::Fp8).payload_bytes;  // 8448 B
constexpr uint64_t kEp16MaxSlotBytes = TokenLayout<>(8192U, InputMode::Fp8).get_gm_stride();   // 8704 B
static_assert(kEp16MaxSlotBytes == 8704U, "Max EP16 slot remains 8704 B");
static_assert(TokenLayout<>(3584U, InputMode::Fp8).payload_bytes == 3712U, "H=3584 FP8 matches TileXR 3712B payload");
static_assert(TokenLayout<>(3584U, InputMode::Fp8).packet_bytes == 3808U, "H=3584 FP8 matches TileXR 3808B packet");
static_assert(TokenLayout<>(3584U, InputMode::Fp8).slot_bytes == 4096U, "H=3584 FP8 matches TileXR 4096B slot");
static_assert(TokenLayout<>(3584U, InputMode::Fp8).urma_offset == 288U, "H=3584 FP8 matches TileXR +288B URMA offset");
static_assert(TokenLayout<>(3584U, InputMode::Fp8).rdma_flag_offset == 3776U, "H=3584 FP8 matches TileXR +3776B RDMA flag");
static_assert(TokenLayout<>(3584U, InputMode::Fp8).payload_probes == 8U, "H=3584 FP8 has 8 512B fragment probes");

// Fixed maximum reservations per bank keep all unbiased offsets stable across shapes
// on the same Session, fitting cleanly inside 3 x 256 MiB < 1 GiB.
struct DispatchGMLayout {
    uint64_t recv;
    uint64_t mirror;
    uint64_t staged_payload;
    uint64_t urma_controls;
    uint64_t rdma_controls;
    uint64_t bitmap_recv;
    uint64_t bitmap_src;
    uint64_t stage_done;
    uint64_t count_recv;
    uint64_t count_relay;
    uint64_t plan_inbox;
    uint64_t end;

    __aicore__ inline constexpr DispatchGMLayout(uint32_t bank, uint32_t ranks = 16U)
        : recv(uint64_t(bank) * kEp16DispatchBankBytes + kEpServerDedupControlBytes),
          mirror(recv + uint64_t(ranks) * kEp16MaxTokens * kEp16MaxSlotBytes),
          staged_payload(math::align<uint64_t>(mirror + uint64_t(kEp16MaxTokens) * kEp16MaxSlotBytes, 4096U)),
          urma_controls(math::align<uint64_t>(staged_payload + uint64_t(kEp16MaxTokens) * kEp16MaxPayloadBytes, 4096U)),
          rdma_controls(math::align<uint64_t>(urma_controls + uint64_t(kEp16MaxTokens) * kControlBytes, 4096U)),
          bitmap_recv(math::align<uint64_t>(rdma_controls + uint64_t(kEp16MaxTokens) * kControlBytes, 512U)),
          bitmap_src(bitmap_recv + uint64_t(kEp16SenderGroups) * kBitmapFrameBytes),
          stage_done(math::align<uint64_t>(bitmap_src + uint64_t(kEp16SenderGroups) * kBitmapFrameBytes, 512U)),
          count_recv(math::align<uint64_t>(stage_done + uint64_t(kTotalSenders) * kStageFlagBytes, 512U)),
          count_relay(count_recv + uint64_t(ranks) * 512U),
          plan_inbox(count_relay + uint64_t(kCountRelayFrames) * 512U),
          end(plan_inbox + kPlanAreaBytes) {}

    __aicore__ inline constexpr bool Fits(uint32_t bank) const {
        return bank < kEp16DispatchBanks &&
               end + kEp16MaxPeerBiasBytes <= uint64_t(bank + 1U) * kEp16DispatchBankBytes;
    }
};

constexpr uint64_t kPair8PlanInbox = DispatchGMLayout(0U).plan_inbox;
static_assert(DispatchGMLayout(0U).Fits(0U) && DispatchGMLayout(1U).Fits(1U) && DispatchGMLayout(2U).Fits(2U));

__aicore__ inline constexpr uint64_t Ep16PlanInbox(uint32_t bank, uint32_t block) {
    return DispatchGMLayout(bank).plan_inbox + uint64_t(block) * 512U;
}

// CountFrame stays byte-for-byte compatible with upstream EP16 prefix/bitmap vector helpers.
struct alignas(32) CountFrame {
    // counts[0] packs source BS in its high 16 bits. The low 16 bits
    // retain expert zero's count, keeping all expert counts aligned.
    uint32_t counts[64];
    uint32_t card_bitmap[16];
    uint32_t card_tokens;
    uint32_t num_tokens;
    uint32_t reserved[46];
};
static_assert(sizeof(CountFrame) == 512U && offsetof(CountFrame, counts) == 0U &&
              offsetof(CountFrame, card_bitmap) == 256U &&
              offsetof(CountFrame, card_tokens) == 320U &&
              offsetof(CountFrame, num_tokens) == 324U &&
              offsetof(CountFrame, reserved) == 328U);

template <uint32_t NumRanks>
struct alignas(256) CountPollUBLayout {
    uint32_t flags[NumRanks][8];
    uint32_t result[64];
};

template <uint32_t Hidden, uint32_t PayloadStride, uint32_t SlotStride, InputMode Mode>
struct SenderWorkUnion;

template <uint32_t Hidden, uint32_t PayloadStride, uint32_t SlotStride>
struct alignas(256) SenderWorkUnion<Hidden, PayloadStride, SlotStride, InputMode::Fp8> {
    union {
        struct alignas(256) {
            uint8_t payload[2][PayloadStride];
        } stage;
        struct alignas(256) {
            uint8_t wqe_buf[65U * 64U];
            uint8_t rdma_ctrl[128U];
            alignas(256) uint8_t tokens[kRelaySlots][SlotStride];
            uint32_t relay_tasks[math::align<uint64_t>(uint64_t(kEp16MaxTokens) * 4U, 256U) / 4U];
            uint32_t probe_results[kRelaySlots][8];
            uint8_t plans[5][512];
            CountPollUBLayout<16U> count_poll;
        } active;
    } phase;
};

template <uint32_t Hidden, uint32_t PayloadStride, uint32_t SlotStride>
struct alignas(256) SenderWorkUnion<Hidden, PayloadStride, SlotStride, InputMode::SharedSmoothInt8> {
    union {
        struct alignas(256) {
            float smooth[math::align<uint64_t>(uint64_t(Hidden) * 4U, 256U) / 4U];
            // uint16_t keeps this layout available to the host without CANN's BF16 type.
            uint16_t input[2][math::align<uint64_t>(uint64_t(Hidden) * 2U, 256U) / 2U];
            float products[math::align<uint64_t>(uint64_t(Hidden) * 4U, 256U) / 4U];
            float scalar[64];
            uint8_t payload[2][PayloadStride];
        } stage;
        struct alignas(256) {
            uint8_t wqe_buf[65U * 64U];
            uint8_t rdma_ctrl[128U];
            alignas(256) uint8_t tokens[kRelaySlots][SlotStride];
            uint32_t relay_tasks[math::align<uint64_t>(uint64_t(kEp16MaxTokens) * 4U, 256U) / 4U];
            uint32_t probe_results[kRelaySlots][8];
            uint8_t plans[5][512];
            CountPollUBLayout<16U> count_poll;
        } active;
    } phase;
};

template <uint32_t NumRanks = 16U>
__aicore__ inline constexpr uint64_t WorkspaceBytes(uint32_t hidden, uint32_t capacity, uint32_t experts, uint32_t topk,
                                                    InputMode mode);

template <class L, uint32_t Stride>
struct BufferLayout {
    void* base;
    uint32_t rows, tokens_per_row;

    __aicore__ inline BufferLayout(void* ptr, uint32_t num_rows, uint32_t tokens)
        : base(ptr), rows(num_rows), tokens_per_row(tokens) {}
    __aicore__ inline uint64_t get_num_bytes() const {
        return static_cast<uint64_t>(rows) * tokens_per_row * Stride;
    }
    __aicore__ inline void* get_buffer_end_ptr() const { return math::advance_ptr<void>(base, get_num_bytes()); }
    __aicore__ inline TokenLayout<> get_token_buffer(uint64_t slot) const {
        return TokenLayout<>(L::kHiddenElems, L::kInputMode, math::advance_ptr<uint8_t>(base, slot * Stride));
    }
    __aicore__ inline TokenLayout<> get_token_buffer(uint32_t row, uint32_t token) const {
        return get_token_buffer(static_cast<uint64_t>(row) * tokens_per_row + token);
    }
};

template <class L>
using GmTokenBuffer = BufferLayout<L, L::kTokenGmStride>;
template <class L>
using UbTokenBuffer = BufferLayout<L, L::kTokenUbStride>;

template <class L>
struct EPWorkspaceLayout : DispatchGMLayout {
    __aicore__ inline constexpr EPWorkspaceLayout(uint32_t bank) : DispatchGMLayout(bank, L::kNumRanks) {}

    __aicore__ inline GmTokenBuffer<L> get_recv_buffer(__gm__ uint8_t* peer) const {
        return GmTokenBuffer<L>(math::advance_ptr<void>(peer, recv), L::kNumRanks, L::kCapacity);
    }
    __aicore__ inline GmTokenBuffer<L> get_mirror_buffer(__gm__ uint8_t* peer) const {
        return GmTokenBuffer<L>(math::advance_ptr<void>(peer, mirror), 1U, L::kCapacity);
    }
    __aicore__ inline uint64_t get_recv_slot_offset(uint32_t source, uint32_t token) const {
        return recv + (static_cast<uint64_t>(source) * L::kCapacity + token) * L::kTokenGmStride;
    }
    __aicore__ inline uint64_t get_mirror_slot_offset(uint32_t token) const {
        return mirror + static_cast<uint64_t>(token) * L::kTokenGmStride;
    }
    __aicore__ inline uint64_t get_staged_payload_offset(uint32_t token) const {
        return staged_payload + static_cast<uint64_t>(token) * L::kPayloadBytes;
    }
    __aicore__ inline __gm__ uint8_t* get_staged_payload_ptr(__gm__ uint8_t* peer, uint32_t token) const {
        return math::advance_ptr<__gm__ uint8_t>(peer, get_staged_payload_offset(token));
    }
    __aicore__ inline uint64_t get_urma_control_offset(uint32_t token) const {
        return urma_controls + static_cast<uint64_t>(token) * kControlBytes;
    }
    __aicore__ inline __gm__ RoutingControl* get_urma_control_ptr(__gm__ uint8_t* peer, uint32_t token) const {
        return math::advance_ptr<__gm__ RoutingControl>(peer, get_urma_control_offset(token));
    }
    __aicore__ inline uint64_t get_rdma_control_offset(uint32_t token) const {
        return rdma_controls + static_cast<uint64_t>(token) * kControlBytes;
    }
    __aicore__ inline __gm__ RoutingControl* get_rdma_control_ptr(__gm__ uint8_t* peer, uint32_t token) const {
        return math::advance_ptr<__gm__ RoutingControl>(peer, get_rdma_control_offset(token));
    }
    __aicore__ inline uint64_t get_bitmap_recv_offset(uint32_t group) const {
        return bitmap_recv + static_cast<uint64_t>(group) * kBitmapFrameBytes;
    }
    __aicore__ inline __gm__ MirrorBitmapFrame* get_bitmap_recv_ptr(__gm__ uint8_t* peer, uint32_t group) const {
        return math::advance_ptr<__gm__ MirrorBitmapFrame>(peer, get_bitmap_recv_offset(group));
    }
    __aicore__ inline uint64_t get_bitmap_src_offset(uint32_t group) const {
        return bitmap_src + static_cast<uint64_t>(group) * kBitmapFrameBytes;
    }
    __aicore__ inline __gm__ MirrorBitmapFrame* get_bitmap_src_ptr(__gm__ uint8_t* peer, uint32_t group) const {
        return math::advance_ptr<__gm__ MirrorBitmapFrame>(peer, get_bitmap_src_offset(group));
    }
    __aicore__ inline __gm__ uint32_t* get_stage_done_ptr(__gm__ uint8_t* peer, uint32_t group, uint32_t lane) const {
        return math::advance_ptr<__gm__ uint32_t>(
            peer, stage_done + (static_cast<uint64_t>(group) * kEp16SendersPerGroup + lane) * kStageFlagBytes);
    }
    __aicore__ inline __gm__ CountFrame* get_count_recv_ptr(__gm__ uint8_t* peer, uint32_t source = 0U) const {
        return math::advance_ptr<__gm__ CountFrame>(peer, count_recv + static_cast<uint64_t>(source) * 512U);
    }
    __aicore__ inline __gm__ CountFrame* get_count_relay_ptr(__gm__ uint8_t* peer, uint32_t index) const {
        return math::advance_ptr<__gm__ CountFrame>(peer, count_relay + static_cast<uint64_t>(index) * 512U);
    }
    __aicore__ inline __gm__ uint8_t* get_plan_ptr(__gm__ uint8_t* peer, uint32_t block) const {
        return math::advance_ptr<__gm__ uint8_t>(peer, plan_inbox + static_cast<uint64_t>(block) * 512U);
    }
};

template <uint32_t HiddenElems, uint32_t Capacity, uint32_t Experts, uint32_t Topk, InputMode Mode,
          uint32_t NumRanks = 16U, uint32_t NumVecCores = 56U>
struct DispatchLayout {
    static_assert(HiddenElems > 0U && HiddenElems <= 8192U && HiddenElems % 32U == 0U);
    static_assert(NumRanks == 16U, "EP16 uses 16 ranks");
    static_assert(NumVecCores == kSenderCount + kRelayCount + kReceiverCount,
                  "EP16 core partition requires 16 URMA, 16 RDMA, and 24 receiver cores");
    static_assert(Experts >= NumRanks && Experts <= 1024U && Experts % NumRanks == 0U);
    static_assert(Topk > 0U && Topk <= 8U && Topk <= Experts);
    static_assert(Capacity > 0U && Capacity <= kEp16MaxTokens);
    static_assert(Capacity * Topk < 0xFFFFU, "expert ordinals leave the invalid value reserved");

    static constexpr uint32_t kHiddenElems = HiddenElems;
    static constexpr uint32_t kCapacity = Capacity;
    static constexpr uint32_t kNumRanks = NumRanks;
    static constexpr uint32_t kNumVecCores = NumVecCores;
    static constexpr uint32_t kNumExperts = Experts;
    static constexpr uint32_t kExpertsPerRank = Experts / NumRanks;
    static constexpr uint32_t kTopK = Topk;
    static constexpr bool kPair8 = true;
    static constexpr InputMode kInputMode = Mode;
    static constexpr TokenLayout<> kTokenLayout{HiddenElems, Mode};
    static constexpr uint32_t kHiddenBytes = uint32_t(kTokenLayout.num_hidden_bytes);
    static constexpr uint32_t kScaleBytes = static_cast<uint32_t>(kTokenLayout.num_sf_bytes);
    static constexpr uint32_t kAlignedScaleBytes = static_cast<uint32_t>(kTokenLayout.aligned_sf_bytes);
    static constexpr uint32_t kPayloadBytes = static_cast<uint32_t>(kTokenLayout.payload_bytes);
    static constexpr uint32_t kPayloadUbStride = static_cast<uint32_t>(math::align<uint64_t>(kPayloadBytes, 256U));
    static constexpr uint32_t kScalesOffset = HiddenElems;
    static constexpr uint32_t kWeightBytes = Topk * 4U;
    static constexpr uint32_t kLocalFragmentBytes = 512U;
    static constexpr uint32_t kTokenProbeCount = uint32_t(kTokenLayout.probe_count);
    static constexpr uint32_t kPayloadProbeCount = uint32_t(kTokenLayout.payload_probes);
    static constexpr uint32_t kUrmaOffset = static_cast<uint32_t>(kTokenLayout.urma_offset);
    static constexpr uint32_t kRdmaOffset = static_cast<uint32_t>(kTokenLayout.rdma_offset);
    static constexpr uint32_t kRdmaFlagOffset = static_cast<uint32_t>(kTokenLayout.rdma_flag_offset);
    static constexpr uint32_t kUrmaFirstProbe = static_cast<uint32_t>(kTokenLayout.urma_first_probe);
    static constexpr uint32_t kTokenWireBytes = static_cast<uint32_t>(kTokenLayout.packet_bytes);
    static constexpr uint32_t kSlotBytes = static_cast<uint32_t>(kTokenLayout.slot_bytes);
    static constexpr uint16_t kProbeWordShift = 7U;
    static constexpr uint32_t kTokenValidBytes = static_cast<uint32_t>(kTokenLayout.packet_bytes);
    static constexpr uint32_t kTokenGmStride = kTokenLayout.get_gm_stride();
    static_assert(kTokenGmStride <= kEp16MaxSlotBytes, "EP16 packet fits the fixed GM reservation");
    static constexpr uint32_t kTokenUbStride = kSlotBytes;

    __aicore__ inline static constexpr uint32_t get_token_probe_offset(uint32_t probe) {
        return kTokenLayout.get_probe_offset(probe);
    }

    struct Wire {
        static constexpr uint16_t kInvalidExpertId = 0xFFFFU;
        static constexpr uint16_t kInvalidExpertOrdinal = 0xFFFFU;
        static constexpr uint32_t kExpertIdInPacket = kPayloadBytes;
        static constexpr uint32_t kExpertOrdinalInPacket = kPayloadBytes + 16U;
        static constexpr uint32_t kGlobalIdInPacket = kPayloadBytes + 32U;
        static constexpr uint32_t kTrailerInPacket = kPayloadBytes + 64U;

        __aicore__ inline static constexpr bool is_two_hop(uint32_t source, uint32_t target) {
            return !ep16_rdma::SameZone(source, target);
        }
    };

    static_assert(sizeof(CountFrame::counts) / sizeof(uint32_t) >= kExpertsPerRank);
    static_assert(sizeof(CountFrame::card_bitmap) * 8U >= Capacity);
    static_assert(kUrmaOffset >= 32U && kUrmaOffset <= 512U && kUrmaOffset % 32U == 0U);
    static_assert(kRdmaFlagOffset + 32U <= kSlotBytes - 32U, "RDMA epoch flag never overlaps URMA tail probe");
    static_assert(get_token_probe_offset(0U) >= kUrmaOffset, "first URMA probe inside URMA write range");
    static_assert(get_token_probe_offset(kTokenProbeCount - 1U) == kSlotBytes - 32U,
                  "last URMA probe is slot tail");
    static_assert(kTokenGmStride >= kTokenWireBytes && kTokenGmStride % 512U == 0U, "GM token base alignment");
    static_assert(kTokenWireBytes % 32U == 0U, "token DMA alignment");
    static_assert(kTokenUbStride >= kSlotBytes && kTokenUbStride % 32U == 0U, "UB token DMA alignment");
    static_assert(kTokenProbeCount <= 64U, "sentinel probes fit one vector");

    static constexpr uint32_t kRouteWords = uint32_t(math::align<uint64_t>(uint64_t(Capacity) * Topk * 4U, 256U) / 4U);
    static constexpr uint32_t kMaxTasks = (Capacity * NumRanks + kReceiverCount - 1U) / kReceiverCount;
    static constexpr uint32_t kPlanPublishFrames = math::ceil_div(math::ceil_div(Capacity, kPlanTokens), NumRanks);
    using CountPollUB = CountPollUBLayout<NumRanks>;

    struct alignas(256) SenderStateUB {
        uint32_t routes[kRouteWords];
        uint32_t seen[math::align<uint64_t>(uint64_t(Experts) * 4U, 256U) / 4U];
        uint32_t selected[math::align<uint64_t>(uint64_t(Capacity) * 4U, 256U) / 4U];
        RoutingControl ctrl_out[2][2];
        MirrorBitmapFrame bitmap_out;
        MirrorBitmapFrame bitmap_in;
        uint32_t stage_flags[kEp16SendersPerGroup][8];
        uint32_t poll_result[64];
    };

    struct alignas(256) SenderUB {
        SenderStateUB state;
        SenderWorkUnion<HiddenElems, kPayloadUbStride, kTokenUbStride, Mode> work;
    };

    struct alignas(256) ReceiverUBLayout {
        union {
            struct alignas(256) {
                uint32_t routes[kRouteWords];
                CountFrame frame;
            } counts;
            CountFrame received_counts[NumRanks];
            uint8_t tokens[kReceiverBanks * kReceiverSlots][kTokenUbStride];
        } staging;
        uint32_t prefix[math::align<uint64_t>(uint64_t(Experts) * 4U, 256U) / 4U];
        uint32_t probe_results[kReceiverSlots][8];
        struct {
            CountPollUB count;
        } control;
        int64_t totals[math::align<uint64_t>(uint64_t(kExpertsPerRank) * 8U, 256U) / 8U];
        uint32_t source_prefix[64];
        uint32_t pending[math::align<uint64_t>(uint64_t(kMaxTasks) * 4U, 256U) / 4U];
        // ready[slot][0] = is_rdma (0: URMA/MEM at +kUrmaOffset, 1: RDMA at +0, 2: self at +0)
        // ready[slot][1] = batch index i in [0, sampled)
        uint32_t ready[kReceiverSlots][8];
        uint32_t row_meta[kReceiverBanks * kReceiverSlots][Topk][8];
        uint32_t row_keys[kReceiverBanks * kReceiverSlots][8];
        uint32_t stage_flags[kTotalSenders][8];
    };

    struct alignas(256) DispatchUBLayout {
        union {
            SenderUB sender;
            ReceiverUBLayout receiver;
            uint32_t init_pattern[2048];
        } workspace;
        alignas(256) uint32_t bitmap[16];
        uint32_t reset_pattern[kTokenProbeCount][8];
    };

    static_assert(offsetof(ReceiverUBLayout, prefix) >= kReceiverBanks * kReceiverSlots * kTokenUbStride,
                  "payload loads do not overwrite row bases");

    inline static constexpr EPWorkspaceLayout<DispatchLayout> kBanks[kEp16DispatchBanks]{{0U}, {1U}, {2U}};
};

template <uint32_t NumRanks>
__aicore__ inline constexpr uint64_t WorkspaceBytes(uint32_t hidden, uint32_t capacity, uint32_t experts, uint32_t topk,
                                                    InputMode mode) {
    const TokenLayout<> token(hidden, mode);
    const uint64_t slot_stride = token.slot_bytes;
    const uint64_t payload_stride = math::align<uint64_t>(token.payload_bytes, 256U);
    const uint64_t routes = math::align<uint64_t>(uint64_t(capacity) * topk * 4U, 256U);
    const uint64_t seen = math::align<uint64_t>(uint64_t(experts) * 4U, 256U);
    const uint64_t selected = math::align<uint64_t>(uint64_t(capacity) * 4U, 256U);
    const uint64_t sender_state = math::align<uint64_t>(
        routes + seen + selected + 4U * sizeof(RoutingControl) + 2U * sizeof(MirrorBitmapFrame) +
            kEp16SendersPerGroup * 32U + 256U,
        256U);
    const uint64_t stage_bytes =
        mode == InputMode::SharedSmoothInt8
            ? math::align<uint64_t>(2U * math::align<uint64_t>(uint64_t(hidden) * 4U, 256U) +
                                        2U * math::align<uint64_t>(uint64_t(hidden) * 2U, 256U) + 256U +
                                        2U * payload_stride,
                                    256U)
            : math::align<uint64_t>(2U * payload_stride, 256U);
    const uint64_t active_bytes = math::align<uint64_t>(
        math::align<uint64_t>(65U * 64U + 128U, 256U) + kRelaySlots * slot_stride +
            math::align<uint64_t>(uint64_t(kEp16MaxTokens) * 4U, 256U) + kRelaySlots * 32U + 5U * 512U +
            sizeof(CountPollUBLayout<16U>),
        256U);
    const uint64_t sender = sender_state + math::max(stage_bytes, active_bytes);

    const uint64_t count_publish = math::align<uint64_t>(routes + sizeof(CountFrame), 256U);
    const uint64_t staging = math::max(math::max(count_publish, uint64_t(NumRanks) * sizeof(CountFrame)),
                                       uint64_t(kReceiverBanks * kReceiverSlots) * slot_stride);
    const uint64_t max_tasks = (uint64_t(capacity) * NumRanks + kReceiverCount - 1U) / kReceiverCount;
    const uint64_t receiver = math::align<uint64_t>(
        staging + seen + kReceiverSlots * 32U + sizeof(CountPollUBLayout<NumRanks>) +
            math::align<uint64_t>(uint64_t(experts / NumRanks) * 8U, 256U) + 256U +
            math::align<uint64_t>(max_tasks * 4U, 256U) + kReceiverSlots * 32U +
            kReceiverBanks * kReceiverSlots * topk * 32U + kReceiverBanks * kReceiverSlots * 32U +
            kTotalSenders * 32U,
        256U);
    const uint64_t reset = token.probe_count * 32U;
    return math::max(math::max(sender, receiver), uint64_t(8192U)) + math::align<uint64_t>(64U + reset, 256U);
}

}  // namespace layout
}  // namespace deep_ep
