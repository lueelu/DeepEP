#pragma once
#include <cstdint>
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>

namespace deep_ep {

enum class Ep16InputMode : uint32_t { Fp8 = 1U, SharedSmoothInt8 = 2U };

__aicore__ inline constexpr uint64_t Align(uint64_t n, uint64_t a = 512U) {
    return (n + a - 1U) / a * a;
}

__aicore__ inline constexpr uint32_t ceil_log2(uint32_t n) {
    uint32_t bits = 0U;
    for (uint32_t v = n - 1U; v; v >>= 1U) ++bits;
    return bits;
}

__aicore__ inline constexpr bool Ep16Pair8Shape(uint32_t hidden, uint32_t topk) {
    return topk == 8U && (hidden == 3840U || hidden == 4096U);
}

constexpr uint32_t kEp16MaxTokens = 512U;
constexpr uint64_t kPair8ShapeStripe = 96ULL << 20U;
constexpr uint32_t kPlanTokens = 7U, kPlanRecordBytes = 64U;
constexpr uint64_t kPlanAreaBytes = ((kEp16MaxTokens + kPlanTokens - 1U) / kPlanTokens) * 512U;
constexpr uint32_t kPair8HandleTag = 0x50325831U;

struct PacketLayout {
    uint64_t hidden, scale_bytes, header_bytes, identity_bytes, header_offset, scales_offset,
        slot_bytes, fragments, trailer_offset, metadata_bytes, sample_bytes;

    __aicore__ inline constexpr PacketLayout(uint32_t h, uint32_t, Ep16InputMode mode)
        : hidden(h),
          scale_bytes(mode == Ep16InputMode::Fp8 ? (static_cast<uint64_t>(h) + 127U) / 128U * 4U
                                                 : (mode == Ep16InputMode::SharedSmoothInt8 ? 4U : 0U)),
          header_bytes(64U),
          identity_bytes(32U),
          // The metadata block starts with a bounded relay count, never an arbitrary scale.
          header_offset(Align(hidden)),
          scales_offset(header_offset + header_bytes),
          // Keep separate tokens on distinct 256 B boundaries for partial writes.
          slot_bytes(Align(Align(scales_offset + scale_bytes, 32U) + identity_bytes, 256U)),
          fragments((slot_bytes + 511U) / 512U),
          trailer_offset(slot_bytes - identity_bytes),
          metadata_bytes(slot_bytes - header_offset),
          // Payload chunks contribute 32 B probes; sample the final chunk in full.
          sample_bytes((fragments - 1U) * 32U + metadata_bytes) {}
};

constexpr uint32_t kLocalBatchTokens = 8U, kReceiverSlots = 8U, kReceiverBanks = 2U;

// EP16 owns disjoint Dispatch, MEM Combine, URMA and final flag regions.
// URMA already contains its own ping-pong banks; only MEM's remainder is split.
constexpr uint64_t kEp16DispatchBytes = 1ULL << 30U;
constexpr uint64_t kEp16DispatchBankBytes = kEp16DispatchBytes / 2U;
constexpr uint64_t kEp16CombineUrmaBytes = 512ULL << 20U;
constexpr uint64_t kEp16FlagTailBytes = DISPATCH_DEDUP_FLAG_BUFF_BYTES;
constexpr uint64_t kEp16CombineUrmaBase =
    kEpServerDedupPeerBytes - kEp16FlagTailBytes - kEp16CombineUrmaBytes;
constexpr uint64_t kEp16CombineMemBase = kEp16DispatchBytes;
constexpr uint64_t kEp16CombineMemBankBytes = (kEp16CombineUrmaBase - kEp16CombineMemBase) / 2U;
constexpr uint64_t kEp16MaxPeerBiasBytes = (kNumMaxRanksPerGroup - 1ULL) * 1024U;
constexpr uint64_t kEp16MaxSlotBytes = PacketLayout(8192U, 8U, Ep16InputMode::Fp8).slot_bytes;
constexpr uint64_t kPair8PlanInbox = kEpServerDedupControlBytes +
    (kNumMaxRanksPerGroup + 1ULL) * kEp16MaxTokens * kEp16MaxSlotBytes + 22ULL * 512U;
static_assert(kPair8PlanInbox + kPlanAreaBytes + kEp16MaxPeerBiasBytes <= kEp16DispatchBankBytes);
static_assert(kEp16CombineMemBase + 2U * kEp16CombineMemBankBytes == kEp16CombineUrmaBase);
static_assert(kEp16CombineUrmaBase + kEp16CombineUrmaBytes + kEp16FlagTailBytes == kEpServerDedupPeerBytes);

__aicore__ inline constexpr uint64_t Ep16PlanInbox(uint32_t epoch, uint32_t block) {
    return uint64_t(epoch & 1U) * kEp16DispatchBankBytes + kPair8PlanInbox + uint64_t(block) * 512U;
}

constexpr uint32_t kEpochOffset = 32U;
constexpr uint32_t kEp16TokenSentinel = 0x7F807FFFU;  // BF16/FP8 NaN and symmetric INT8's reserved -128.
constexpr uint32_t kSenderCount = 12U, kRelayCount = 12U, kReceiverCount = 32U;
constexpr uint32_t kReceiverBegin = kSenderCount + kRelayCount;
constexpr uint32_t kCountProducerEnd = kSenderCount + 16U, kCountRelayEnd = kCountProducerEnd + 6U;
static_assert(kCountProducerEnd - kSenderCount == 16U);
constexpr uint32_t kRelayPairedRankBit = 2U;

__aicore__ inline constexpr bool is_sender(uint32_t core) {
    return core < kSenderCount;
}

struct Ep16RankCount {
    uint32_t value;
};

struct DispatchBank {
    uint64_t recv, mirror;
    union {
        uint64_t count_recv;
        uint64_t countRecv;
    };
    union {
        uint64_t count_relay;
        uint64_t countRelay;
    };
    uint64_t end;

    // Fixed maximum reservations keep data, count and plan addresses stable
    // when H/M/K change on the same Session.
    __aicore__ inline constexpr DispatchBank(Ep16RankCount ranks, uint32_t, uint32_t, uint32_t,
                                             uint32_t bank, uint32_t, Ep16InputMode)
        : recv(uint64_t(bank) * kEp16DispatchBankBytes + kEpServerDedupControlBytes),
          mirror(recv + uint64_t(ranks.value) * kEp16MaxTokens * kEp16MaxSlotBytes),
          count_recv(mirror + uint64_t(kEp16MaxTokens) * kEp16MaxSlotBytes),
          count_relay(count_recv + uint64_t(ranks.value) * 512U),
          end(count_relay + 6U * 512U + kPlanAreaBytes) {}

    __aicore__ inline constexpr DispatchBank(uint32_t capacity, uint32_t hidden, uint32_t topk, uint32_t bank,
                                             uint32_t experts, Ep16InputMode mode)
        : DispatchBank(Ep16RankCount{16U}, capacity, hidden, topk, bank, experts, mode) {}

    // Preserve the upstream Host layout constructor; runtime BS does not alter
    // the fixed-capacity Dispatch banks.
    __aicore__ inline constexpr DispatchBank(uint32_t, uint32_t capacity, uint32_t hidden, uint32_t topk,
                                             uint32_t bank, uint32_t experts, Ep16InputMode mode)
        : DispatchBank(capacity, hidden, topk, bank, experts, mode) {}

    __aicore__ inline constexpr bool Fits(uint32_t bank) const {
        return bank < 2U &&
            end + kEp16MaxPeerBiasBytes <= uint64_t(bank + 1U) * kEp16DispatchBankBytes;
    }
};

// These are storage types, not offset tables. The count frame is shared by GM
// and UB; token payloads and compact probe samples have separate address views.
struct alignas(32) Ep16CountFrame {
    uint32_t counts[80];
    uint32_t card_bitmap[16];
    uint32_t reserved[16];
    uint32_t card_tokens[8];
    uint32_t epoch[8];
};
static_assert(sizeof(Ep16CountFrame) == 512U && offsetof(Ep16CountFrame, card_bitmap) == 320U &&
              offsetof(Ep16CountFrame, reserved) == 384U &&
              offsetof(Ep16CountFrame, card_tokens) == 448U &&
              offsetof(Ep16CountFrame, epoch) == 480U);

template <uint32_t NumRanks>
struct alignas(256) Ep16CountPollUB {
    uint32_t flags[NumRanks][8];
    uint32_t result[64];
};

struct Ep16EpochUB {
    uint32_t input[8];
    uint32_t values[64];
};
static_assert(sizeof(Ep16EpochUB) == 288U);

struct alignas(32) Ep16RowMetadataUB {
    uint32_t destination[8];
};
static_assert(sizeof(Ep16RowMetadataUB) == 32U);

template <typename State, uint32_t Hidden, uint32_t Stride, Ep16InputMode Mode>
struct Ep16SenderUBLayout;

template <typename State, uint32_t Hidden, uint32_t Stride>
struct alignas(256) Ep16SenderUBLayout<State, Hidden, Stride, Ep16InputMode::Fp8> {
    State state;
    uint8_t tokens[kLocalBatchTokens][Stride];
};

template <typename State, uint32_t Hidden, uint32_t Stride>
struct alignas(256) Ep16SenderUBLayout<State, Hidden, Stride, Ep16InputMode::SharedSmoothInt8> {
    State state;
    float smooth[Align(uint64_t(Hidden) * 4U, 256U) / 4U];
    // uint16_t keeps this layout available to the host without CANN's BF16 type.
    uint16_t input[Align(uint64_t(Hidden) * 2U, 256U) / 2U];
    union {
        float fp32[Align(uint64_t(Hidden) * 4U, 256U) / 4U];
        float products[Align(uint64_t(Hidden) * 4U, 256U) / 4U];
    };
    float scalar[64];
    // Quantization writes directly into the acquired token slot.
    uint8_t tokens[kLocalBatchTokens][Stride];
};

template <uint32_t NumRanks = 16U>
__aicore__ inline constexpr uint64_t WorkspaceBytes(uint32_t hidden, uint32_t capacity, uint32_t experts, uint32_t topk,
                                                    Ep16InputMode mode) {
    // Host admission mirrors the sizes of the actual arrays below. No host
    // consumer needs UB member offsets.
    const PacketLayout packet(hidden, topk, mode);
    const uint64_t routes = Align(uint64_t(capacity) * topk * 4U, 256U);
    const uint64_t sample = Align(packet.sample_bytes, 256U);
    const uint64_t poll = math::max(sample + 256U, uint64_t(sizeof(Ep16CountPollUB<NumRanks>)));
    const uint64_t reset = packet.fragments * 32U;
    const uint64_t sender_state = Align(routes + Align(uint64_t(experts) * 4U, 256U) + 256U + reset, 256U) + poll;
    const uint64_t quantization =
        mode == Ep16InputMode::SharedSmoothInt8
            ? 2U * Align(uint64_t(hidden) * 4U, 256U) + Align(uint64_t(hidden) * 2U, 256U) + 256U
            : 0U;
    const uint64_t sender = sender_state + quantization + kLocalBatchTokens * packet.slot_bytes;
    const uint64_t count_publish = Align(routes + 512U, 256U);
    const uint64_t staging = math::max(math::max(count_publish, uint64_t(NumRanks) * 512U),
                                      uint64_t(kReceiverBanks * kReceiverSlots) * packet.slot_bytes);
    const uint64_t receiver =
        Align(staging + Align(uint64_t(experts) * 4U, 256U) +
                  kReceiverSlots * sample + 256U +
                  math::max(uint64_t(sizeof(Ep16CountPollUB<NumRanks>)), Align(reset, 256U)) +
                  Align(uint64_t(experts / 16U) * 8U, 256U) + 512U +
                  Align(uint64_t((capacity * NumRanks + kReceiverCount - 1U) / kReceiverCount) * 4U, 256U) +
                  kReceiverBanks * kReceiverSlots * topk * sizeof(Ep16RowMetadataUB) +
                  kReceiverBanks * kReceiverSlots * 32U,
              256U);
    return math::max(math::max(sender, receiver), uint64_t(8192U)) + Align(sizeof(Ep16EpochUB), 256U);
}

template <uint32_t HiddenElems, uint32_t Capacity, uint32_t Experts, uint32_t Topk, Ep16InputMode Mode,
          uint32_t NumRanks = 16U, uint32_t NumVecCores = 56U>
struct Ep16Layout {
    static_assert(HiddenElems > 0U && HiddenElems <= 8192U && HiddenElems % 32U == 0U);
    static_assert(NumRanks == 16U, "EP16 uses 16 ranks");
    static_assert(NumVecCores == kSenderCount + kRelayCount + kReceiverCount,
                  "EP16 core partition requires 12 send, 12 relay, and 32 receiver cores");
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
    static constexpr Ep16InputMode kInputMode = Mode;
    static constexpr PacketLayout kPacket{HiddenElems, Topk, Mode};
    static constexpr uint32_t kHiddenBytes = uint32_t(kPacket.hidden);
    static constexpr uint32_t kScaleBytes = static_cast<uint32_t>(kPacket.scale_bytes);
    static constexpr uint32_t kScalesOffset = static_cast<uint32_t>(kPacket.scales_offset);
    static constexpr uint32_t kWeightBytes = Topk * 4U;
    static constexpr uint32_t kLocalFragmentBytes = 512U;
    static constexpr uint32_t kLocalFragments = uint32_t(kPacket.fragments);
    // The EP16 512 B visibility contract also covers the final short chunk.
    static constexpr uint32_t kTokenProbeCount = kLocalFragments;
    static constexpr uint32_t kLocalSlotBytes = static_cast<uint32_t>(kPacket.slot_bytes);
    static constexpr uint32_t kSlotBytes = kLocalSlotBytes;
    static_assert(kSlotBytes <= kEp16MaxSlotBytes, "EP16 packet fits the fixed GM reservation");
    static constexpr uint32_t kTokenUbStride = uint32_t(Align(kSlotBytes, 256U));
    static constexpr uint32_t kSampledMetadataOffset = (kLocalFragments - 1U) * 32U;
    static constexpr uint32_t kSampledMetadataBytes = static_cast<uint32_t>(kPacket.metadata_bytes);
    static constexpr uint32_t kTokenSampleBytes = static_cast<uint32_t>(kPacket.sample_bytes);
    static constexpr uint32_t kTokenPayloadReadBytes = kScaleBytes > 0U ? kScalesOffset + kScaleBytes : kHiddenBytes;
    __aicore__ inline static constexpr uint32_t get_token_probe_offset(uint32_t probe) {
        return probe * kLocalFragmentBytes;
    }
    struct Wire {
        static constexpr uint32_t kIdentityVersion = 1U;
        static constexpr uint16_t kInvalidExpertId = 0xFFFFU;
        static constexpr uint16_t kInvalidExpertOrdinal = 0xFFFFU;
        static constexpr uint32_t kExpertOrdinalPhysical = static_cast<uint32_t>(kPacket.header_offset) + 48U;
        static constexpr uint32_t kExpertOrdinalBytes = 8U * sizeof(uint16_t);
        static constexpr uint32_t kIdentityTrailerPhysical = static_cast<uint32_t>(kPacket.trailer_offset);
        static constexpr uint32_t kIdentityTrailerBytes = static_cast<uint32_t>(kPacket.identity_bytes);
        static constexpr uint32_t kIdentityExpertWords = 4U;
        static constexpr uint32_t kIdentitySourceWord = 1U + kIdentityExpertWords;
        static constexpr uint32_t kIdentityVersionWord = kIdentitySourceWord + 1U;
        static constexpr uint32_t kIdentityDuplicateCardsWord = kIdentityVersionWord + 1U;

        static constexpr uint32_t kMirrorBitmapBytes = 64U;
        static constexpr uint32_t kMirrorBitmapOffset = uint32_t(Align(kExpertsPerRank * 4U, 32U));

        struct alignas(32) IdentityTrailer {
            uint32_t token_id;
            uint16_t expert_id[8];
            uint32_t source_rank;
            uint32_t version;
            uint32_t duplicate_cards;
        };

        struct RelayHeader {
            uint32_t count, targets[Topk];
        };

        __aicore__ inline static constexpr bool is_two_hop(uint32_t source, uint32_t target) {
            return ((source ^ target) & 2U) != 0U && source / 4U != target / 4U;
        }

        __aicore__ inline static constexpr uint32_t get_two_hop_target_rank(uint32_t source, uint32_t index) {
            const uint32_t group = source / 4U, g = index / 2U;
            return ((g + uint32_t(g >= group)) << 2U) | ((source ^ 2U) & 2U) | (index & 1U);
        }

        __aicore__ inline static constexpr uint32_t get_relay_index(uint32_t source, uint32_t target) {
            const uint32_t source_group = source / 4U, target_group = target / 4U;
            return (target_group - static_cast<uint32_t>(target_group > source_group)) * 2U + (target & 1U);
        }

        __aicore__ inline static constexpr uint32_t get_slot(uint32_t source, uint32_t token) {
            return source * Capacity + token;
        }

        __aicore__ inline static constexpr uint32_t get_descriptor(uint32_t target, uint32_t source, uint32_t token) {
            return (get_slot(source, token) << 4U) | target;
        }
    };

    static_assert(Wire::kMirrorBitmapOffset + Wire::kMirrorBitmapBytes <=
                  offsetof(Ep16CountFrame, card_bitmap));
    static_assert(sizeof(Ep16CountFrame::card_bitmap) * 8U >= Capacity);
    static_assert(sizeof(typename Wire::IdentityTrailer) == Wire::kIdentityTrailerBytes);
    static_assert(sizeof(typename Wire::RelayHeader) == (Topk + 1U) * 4U);
    static_assert(kPacket.header_offset + sizeof(typename Wire::RelayHeader) <= Wire::kExpertOrdinalPhysical);
    static_assert(Wire::kExpertOrdinalPhysical + Wire::kExpertOrdinalBytes <=
                  kPacket.header_offset + kPacket.header_bytes);
    static_assert(Wire::kIdentityTrailerPhysical % 32U == 0U &&
                  Wire::kIdentityTrailerPhysical + Wire::kIdentityTrailerBytes == kSlotBytes);
    static_assert(kHiddenBytes <= kPacket.header_offset && kPacket.header_offset % 512U == 0U);
    static_assert(kPacket.header_offset + kPacket.header_bytes <= kScalesOffset);
    static_assert(Align(kScalesOffset + kScaleBytes, 32U) <= Wire::kIdentityTrailerPhysical);
    static_assert(kSlotBytes % 32U == 0U, "token DMA alignment");
    static_assert(kTokenUbStride >= kSlotBytes && kTokenUbStride % 256U == 0U,
                  "Vector token storage stays aligned independently of the compact wire");
    static_assert(kSampledMetadataBytes >= 32U && kSampledMetadataBytes <= 512U, "one possibly short metadata block");
    static_assert(static_cast<uint64_t>(get_token_probe_offset(kTokenProbeCount - 1U)) + 32U <= kSlotBytes,
                  "the last probe stays inside its token slot");
    static_assert(get_token_probe_offset(kTokenProbeCount - 1U) == kPacket.header_offset,
                  "the final chunk probe is the bounded relay header");
    static_assert(kTokenProbeCount <= 64U, "sentinel probes fit one vector");
    static_assert(kTokenProbeCount * 32U <= kTokenSampleBytes,
                  "compact probes include the first word of the metadata sample");
    static_assert(kTokenPayloadReadBytes >= kHiddenBytes && Align(kTokenPayloadReadBytes, 32U) <= kTokenUbStride,
                  "one padded hidden/scale load stays inside its UB slot");

    template <typename Byte, bool Sampled = false>
    struct TokenLayout {
        Byte* base;

        __aicore__ inline explicit TokenLayout(Byte* ptr) : base(ptr) {}
        __aicore__ inline static constexpr uint32_t get_num_bytes() { return Sampled ? kTokenSampleBytes : kSlotBytes; }
        template <typename T = Byte>
        __aicore__ inline T* get_base_ptr() const {
            return math::advance_ptr<T>(base, 0);
        }
        template <typename T = Byte>
        __aicore__ inline T* get_hidden_ptr() const {
            static_assert(!Sampled, "probe samples do not contain the hidden payload");
            return get_base_ptr<T>();
        }
        template <typename T = Byte>
        __aicore__ inline T* get_header_ptr() const {
            return math::advance_ptr<T>(base, get_metadata_offset(static_cast<uint32_t>(kPacket.header_offset)));
        }
        template <typename T = Byte>
        __aicore__ inline T* get_expert_ordinals_ptr() const {
            return math::advance_ptr<T>(base, get_metadata_offset(Wire::kExpertOrdinalPhysical));
        }
        template <typename T = Byte>
        __aicore__ inline T* get_scales_ptr() const {
            return math::advance_ptr<T>(base, get_metadata_offset(kScalesOffset));
        }
        template <typename T = Byte>
        __aicore__ inline T* get_identity_ptr() const {
            return math::advance_ptr<T>(base, get_metadata_offset(Wire::kIdentityTrailerPhysical));
        }
        template <typename T = Byte>
        __aicore__ inline T* get_probe_ptr(uint32_t probe) const {
            return math::advance_ptr<T>(base, Sampled ? probe * 32U : get_token_probe_offset(probe));
        }

    private:
        __aicore__ inline static constexpr uint32_t get_metadata_offset(uint32_t wire_offset) {
            return Sampled ? kSampledMetadataOffset + wire_offset - static_cast<uint32_t>(kPacket.header_offset)
                           : wire_offset;
        }
    };

    template <typename Byte>
    struct BufferLayout {
        Byte* base;
        uint32_t rows, tokens_per_row;

        __aicore__ inline BufferLayout(Byte* ptr, uint32_t num_rows, uint32_t tokens)
            : base(ptr), rows(num_rows), tokens_per_row(tokens) {}
        __aicore__ inline uint64_t get_num_bytes() const {
            return static_cast<uint64_t>(rows) * tokens_per_row * kSlotBytes;
        }
        __aicore__ inline Byte* get_buffer_end_ptr() const { return math::advance_ptr<Byte>(base, get_num_bytes()); }
        __aicore__ inline TokenLayout<Byte> get_token(uint64_t slot) const {
            return TokenLayout<Byte>(math::advance_ptr<Byte>(base, slot * kSlotBytes));
        }
        __aicore__ inline TokenLayout<Byte> get_token(uint32_t row, uint32_t token) const {
            return get_token(static_cast<uint64_t>(row) * tokens_per_row + token);
        }
    };

    using GMToken = TokenLayout<__gm__ uint8_t>;
    using UBToken = TokenLayout<__ubuf__ uint8_t>;
    using UBSample = TokenLayout<__ubuf__ uint8_t, true>;
    using GMBuffer = BufferLayout<__gm__ uint8_t>;
    using UBBuffer = BufferLayout<__ubuf__ uint8_t>;
    static constexpr uint32_t kRouteWords = uint32_t(Align(uint64_t(Capacity) * Topk * 4U, 256U) / 4U);
    static constexpr uint32_t kSampleStride = uint32_t(Align(kTokenSampleBytes, 256U));
    static constexpr uint32_t kMaxTasks = (Capacity * NumRanks + kReceiverCount - 1U) / kReceiverCount;
    using CountPollUB = Ep16CountPollUB<NumRanks>;

    struct alignas(256) CountUB {
        uint32_t routes[kRouteWords];
        Ep16CountFrame frame;
    };
    struct alignas(256) TokenPollUB {
        uint8_t sample[kSampleStride];
        uint32_t result[64];
    };
    struct alignas(256) SenderStateUB {
        uint32_t routes[kRouteWords];
        uint32_t seen[Align(uint64_t(Experts) * 4U, 256U) / 4U];
        uint32_t mirror_bitmap[64];
        uint32_t reset_pattern[kTokenProbeCount][8];
        union {
            CountPollUB count;
            TokenPollUB token;
        } poll;
    };
    using SenderUB = Ep16SenderUBLayout<SenderStateUB, HiddenElems, kTokenUbStride, Mode>;

    using RowMetaUB = Ep16RowMetadataUB;
    struct alignas(256) ReceiverUB {
        // Count production/forwarding finishes before prefix construction;
        // the count snapshot is retired before any payload slot is loaded.
        union {
            CountUB counts;
            Ep16CountFrame received_counts[NumRanks];
            uint8_t tokens[kReceiverBanks * kReceiverSlots][kTokenUbStride];
        } staging;
        uint32_t prefix[Align(uint64_t(Experts) * 4U, 256U) / 4U];
        alignas(256) uint8_t samples[kReceiverSlots][kSampleStride];
        uint32_t probe_results[kReceiverSlots][8];
        union {
            CountPollUB count;
            uint32_t reset_pattern[kTokenProbeCount][8];
        } control;
        int64_t totals[Align(uint64_t(kExpertsPerRank) * 8U, 256U) / 8U];
        uint32_t source_prefix[64];
        uint32_t pending[Align(uint64_t(kMaxTasks) * 4U, 256U) / 4U];
        // Absolute GM slot and sample index; each record has its own 32 B stride.
        uint32_t ready[kReceiverSlots][8];
        RowMetaUB row_meta[kReceiverBanks * kReceiverSlots][Topk];
        uint32_t row_keys[kReceiverBanks * kReceiverSlots][8];
    };
    struct alignas(256) UBLayout {
        union {
            SenderUB sender;
            ReceiverUB receiver;
            uint32_t init_pattern[2048];
        } workspace;
        Ep16EpochUB epoch;
    };
    static_assert(sizeof(UBLayout) == WorkspaceBytes<NumRanks>(HiddenElems, Capacity, Experts, Topk, Mode),
                  "host admission and actual UB storage agree");
    static_assert(kTokenUbStride == kSlotBytes, "UB buffer views use the current wire stride");
    static_assert(kSampledMetadataOffset + kSampledMetadataBytes <= kSampleStride);
    static_assert(sizeof(RowMetaUB) == 32U);
    static_assert(offsetof(ReceiverUB, samples) >= kReceiverBanks * kReceiverSlots * kTokenUbStride,
                  "payload loads do not overwrite Scalar metadata samples");

    struct BankLayout : DispatchBank {
        __aicore__ inline constexpr BankLayout(uint32_t bank)
            : DispatchBank(Ep16RankCount{NumRanks}, Capacity, HiddenElems, Topk, bank, Experts, Mode) {}

        __aicore__ inline GMBuffer get_recv_buffer(__gm__ uint8_t* peer) const {
            return GMBuffer(math::advance_ptr<__gm__ uint8_t>(peer, recv), NumRanks, Capacity);
        }
        __aicore__ inline GMBuffer get_mirror_buffer(__gm__ uint8_t* peer) const {
            return GMBuffer(math::advance_ptr<__gm__ uint8_t>(peer, mirror), 1U, Capacity);
        }
        __aicore__ inline __gm__ Ep16CountFrame* get_count_recv_ptr(__gm__ uint8_t* peer, uint32_t source = 0U) const {
            return math::advance_ptr<__gm__ Ep16CountFrame>(peer, count_recv + static_cast<uint64_t>(source) * 512U);
        }
        __aicore__ inline __gm__ Ep16CountFrame* get_count_relay_ptr(__gm__ uint8_t* peer, uint32_t index) const {
            return math::advance_ptr<__gm__ Ep16CountFrame>(peer, count_relay + static_cast<uint64_t>(index) * 512U);
        }
    };

    inline static constexpr BankLayout kBanks[2]{{0U}, {1U}};
};

}  // namespace deep_ep
