#pragma once
#include <cstdint>
#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>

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
constexpr uint32_t kEp16TokenSentinel = 0x7F807FFFU;  // BF16/FP8 NaN and symmetric INT8's reserved -128.
constexpr uint32_t kEp16CountTokenShift = 16U, kEp16CountValueMask = 0xFFFFU;
static_assert(kEp16MaxTokens * 8U <= kEp16CountValueMask);
static_assert((kEp16TokenSentinel >> kEp16CountTokenShift) > kEp16MaxTokens);
constexpr uint32_t kSenderCount = 12U, kRelayCount = 12U, kReceiverCount = 32U;
constexpr uint32_t kReceiverBegin = kSenderCount + kRelayCount;
constexpr uint32_t kCountProducerEnd = kSenderCount + 16U, kCountRelayEnd = kCountProducerEnd + 6U;
static_assert(kCountProducerEnd - kSenderCount == 16U);
constexpr uint32_t kRelayPairedRankBit = 2U;

// Each core owns a separate 512 B GM slot for its Scalar bank state.
// This selects addresses only; count/plan/token readiness never compares it.
constexpr uint32_t kEp16PhaseOffset = 32U, kEp16PhaseStride = 512U;
static_assert(kEp16PhaseOffset + sizeof(uint32_t) <= kEp16PhaseStride);
static_assert(kEp16PhaseOffset + uint64_t(kSenderCount + kRelayCount + kReceiverCount) * kEp16PhaseStride <=
              kEpServerDedupControlBytes);

__aicore__ inline constexpr uint32_t Ep16NextBank(uint32_t bank) {
    return bank + 1U == kEp16DispatchBanks ? 0U : bank + 1U;
}

__aicore__ inline constexpr uint32_t Ep16PreviousBank(uint32_t bank) {
    return bank == 0U ? kEp16DispatchBanks - 1U : bank - 1U;
}

__aicore__ inline constexpr bool is_sender(uint32_t core) {
    return core < kSenderCount;
}

namespace layout {

enum class InputMode : uint32_t { Fp8 = 1U, SharedSmoothInt8 = 2U };

__aicore__ inline constexpr uint32_t ceil_log2(uint32_t n) {
    uint32_t bits = 0U;
    for (uint32_t v = n - 1U; v; v >>= 1U) ++bits;
    return bits;
}

template <bool Sampled = false>
struct TokenLayout {
    uint64_t num_hidden_bytes, num_sf_bytes;
    uint64_t aligned_sf_bytes, metadata_offset, payload_probes, physical_probes, probe_count, metadata_bytes, sample_bytes;
    uint8_t* base;

    __aicore__ inline constexpr TokenLayout(uint32_t h, InputMode mode, uint8_t* ptr = nullptr)
        : num_hidden_bytes(h),
          num_sf_bytes(mode == InputMode::Fp8 ? (static_cast<uint64_t>(h) + 127U) / 128U * 4U
                                              : (mode == InputMode::SharedSmoothInt8 ? 4U : 0U)),
          aligned_sf_bytes(math::align<uint64_t>(num_sf_bytes, 32U)),
          metadata_offset(h),
          payload_probes((get_full_num_bytes() + 511U) / 512U),
          physical_probes((get_full_num_bytes() + 511U) / 512U),
          probe_count(physical_probes),
          metadata_bytes(aligned_sf_bytes + 64U),
          sample_bytes(payload_probes * 32U + metadata_bytes),
          base(ptr) {}

    __aicore__ inline constexpr uint32_t get_num_bytes() const {
        const uint64_t full = get_full_num_bytes();
        const uint64_t tail = full % 512U;
        return static_cast<uint32_t>(Sampled ? sample_bytes :
            full - tail + (tail == 0U ? 0U : (tail <= 128U ? 128U : 512U)));
    }
    __aicore__ inline constexpr uint32_t get_valid_bytes() const {
        return static_cast<uint32_t>(get_full_num_bytes());
    }
    __aicore__ inline constexpr uint32_t get_gm_stride() const {
        return static_cast<uint32_t>(math::align<uint64_t>(get_full_num_bytes(), 512U));
    }
    __aicore__ inline constexpr uint32_t get_probe_offset(uint32_t probe) const {
        return probe * 512U;
    }
    __aicore__ inline constexpr uint32_t get_sample_probe_offset(uint32_t probe) const {
        return probe * 32U;
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_base_ptr() const {
        return math::advance_ptr<T>(base, 0);
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_hidden_ptr() const {
        static_assert(!Sampled, "probe samples do not contain the hidden payload");
        return get_base_ptr<T>();
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_metadata_ptr() const {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_expert_ids_ptr() const {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset + aligned_sf_bytes));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_expert_ordinals_ptr() const {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset + aligned_sf_bytes + 16U));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_sf_ptr() const {
        return get_metadata_ptr<T>();
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_global_id_ptr() const {
        return math::advance_ptr<T>(base, get_metadata_offset(metadata_offset + aligned_sf_bytes + 32U));
    }
    template <typename T = uint8_t>
    __aicore__ inline T* get_probe_ptr(uint32_t probe) const {
        return math::advance_ptr<T>(base, Sampled ? get_sample_probe_offset(probe) : get_probe_offset(probe));
    }

private:
    __aicore__ inline constexpr uint64_t get_full_num_bytes() const {
        return num_hidden_bytes + aligned_sf_bytes + 64U;
    }

    __aicore__ inline constexpr uint64_t get_metadata_offset(uint64_t wire_offset) const {
        return Sampled ? payload_probes * 32U + wire_offset - metadata_offset : wire_offset;
    }
};

constexpr uint64_t kEp16MaxSlotBytes = TokenLayout<>(8192U, InputMode::Fp8).get_gm_stride();
constexpr uint64_t kPair8PlanInbox = kEpServerDedupControlBytes +
    (kNumMaxRanksPerGroup + 1ULL) * kEp16MaxTokens * kEp16MaxSlotBytes + 22ULL * 512U;
static_assert(kPair8PlanInbox + kPlanAreaBytes + kEp16MaxPeerBiasBytes <= kEp16DispatchBankBytes);

__aicore__ inline constexpr uint64_t Ep16PlanInbox(uint32_t bank, uint32_t block) {
    return uint64_t(bank) * kEp16DispatchBankBytes + kPair8PlanInbox + uint64_t(block) * 512U;
}

struct DispatchGMLayout {
    uint64_t recv, mirror, count_recv, count_relay, end;

    // Fixed maximum reservations keep data, count and plan addresses stable
    // when H/M/K change on the same Session.
    __aicore__ inline constexpr DispatchGMLayout(uint32_t bank, uint32_t ranks = 16U)
        : recv(uint64_t(bank) * kEp16DispatchBankBytes + kEpServerDedupControlBytes),
          mirror(recv + uint64_t(ranks) * kEp16MaxTokens * kEp16MaxSlotBytes),
          count_recv(mirror + uint64_t(kEp16MaxTokens) * kEp16MaxSlotBytes),
          count_relay(count_recv + uint64_t(ranks) * 512U),
          end(count_relay + 6U * 512U + kPlanAreaBytes) {}

    __aicore__ inline constexpr bool Fits(uint32_t bank) const {
        return bank < kEp16DispatchBanks &&
            end + kEp16MaxPeerBiasBytes <= uint64_t(bank + 1U) * kEp16DispatchBankBytes;
    }
};

// These are storage types, not offset tables. The count frame is shared by GM
// and UB; token payloads and compact probe samples have separate address views.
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

template <typename State, uint32_t Hidden, uint32_t Stride, InputMode Mode>
struct UBLayoutWithBuffer;

template <typename State, uint32_t Hidden, uint32_t Stride>
struct alignas(256) UBLayoutWithBuffer<State, Hidden, Stride, InputMode::Fp8> {
    State state;
    uint8_t tokens[kLocalBatchTokens][Stride];
};

template <typename State, uint32_t Hidden, uint32_t Stride>
struct alignas(256) UBLayoutWithBuffer<State, Hidden, Stride, InputMode::SharedSmoothInt8> {
    State state;
    float smooth[math::align<uint64_t>(uint64_t(Hidden) * 4U, 256U) / 4U];
    // uint16_t keeps this layout available to the host without CANN's BF16 type.
    uint16_t input[2][math::align<uint64_t>(uint64_t(Hidden) * 2U, 256U) / 2U];
    float products[math::align<uint64_t>(uint64_t(Hidden) * 4U, 256U) / 4U];
    float scalar[64];
    // Quantization writes directly into the acquired token slot.
    uint8_t tokens[kLocalBatchTokens][Stride];
};

template <uint32_t NumRanks = 16U>
__aicore__ inline constexpr uint64_t WorkspaceBytes(uint32_t hidden, uint32_t capacity, uint32_t experts, uint32_t topk,
                                                    InputMode mode) {
    // Host admission mirrors the sizes of the actual arrays below. No host
    // consumer needs UB member offsets.
    const TokenLayout<> token(hidden, mode);
    const uint64_t routes = math::align<uint64_t>(uint64_t(capacity) * topk * 4U, 256U);
    const uint64_t poll = 256U;
    const uint64_t reset = token.probe_count * 32U;
    const uint64_t sender_state =
        routes + math::align<uint64_t>(uint64_t(experts) * 4U, 256U) + poll;
    const uint64_t quantization =
        mode == InputMode::SharedSmoothInt8
            ? 2U * math::align<uint64_t>(uint64_t(hidden) * 4U, 256U) +
                  2U * math::align<uint64_t>(uint64_t(hidden) * 2U, 256U) + 256U
            : 0U;
    const uint64_t sender = sender_state + quantization + kLocalBatchTokens * token.get_num_bytes();
    const uint64_t plan_frames = math::ceil_div(math::ceil_div(capacity, kPlanTokens), NumRanks);
    const uint64_t count_publish = math::align<uint64_t>(routes + 512U + plan_frames * 512U, 256U);
    const uint64_t staging = math::max(math::max(count_publish, uint64_t(NumRanks) * 512U),
                                      uint64_t(kReceiverBanks * kReceiverSlots) * token.get_num_bytes());
    const uint64_t receiver =
        math::align<uint64_t>(staging + math::align<uint64_t>(uint64_t(experts) * 4U, 256U) +
                  256U +
                  uint64_t(sizeof(CountPollUBLayout<NumRanks>)) +
                  math::align<uint64_t>(uint64_t(experts / 16U) * 8U, 256U) + 512U +
                  math::align<uint64_t>(
                      uint64_t((capacity * NumRanks + kReceiverCount - 1U) / kReceiverCount) * 4U, 256U) +
                  kReceiverBanks * kReceiverSlots * topk * 32U +
                  kReceiverBanks * kReceiverSlots * 32U,
              256U);
    return math::max(math::max(sender, receiver), uint64_t(8192U)) + math::align<uint64_t>(64U + reset, 256U);
}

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
        return TokenLayout<>(L::kHiddenElems, L::kInputMode,
                             math::advance_ptr<uint8_t>(base, slot * Stride));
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
    __aicore__ inline __gm__ CountFrame* get_count_recv_ptr(__gm__ uint8_t* peer, uint32_t source = 0U) const {
        return math::advance_ptr<__gm__ CountFrame>(peer, count_recv + static_cast<uint64_t>(source) * 512U);
    }
    __aicore__ inline __gm__ CountFrame* get_count_relay_ptr(__gm__ uint8_t* peer, uint32_t index) const {
        return math::advance_ptr<__gm__ CountFrame>(peer, count_relay + static_cast<uint64_t>(index) * 512U);
    }
    __aicore__ inline __gm__ uint8_t* get_plan_ptr(__gm__ uint8_t* peer, uint32_t block) const {
        return math::advance_ptr<__gm__ uint8_t>(peer, count_relay + 6ULL * 512U + uint64_t(block) * 512U);
    }
};

template <uint32_t HiddenElems, uint32_t Capacity, uint32_t Experts, uint32_t Topk, InputMode Mode,
          uint32_t NumRanks = 16U, uint32_t NumVecCores = 56U>
struct DispatchLayout {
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
    static constexpr InputMode kInputMode = Mode;
    static constexpr TokenLayout<> kTokenLayout{HiddenElems, Mode};
    static constexpr uint32_t kHiddenBytes = uint32_t(kTokenLayout.num_hidden_bytes);
    static constexpr uint32_t kScaleBytes = static_cast<uint32_t>(kTokenLayout.num_sf_bytes);
    static constexpr uint32_t kScalesOffset = HiddenElems;
    static constexpr uint32_t kWeightBytes = Topk * 4U;
    static constexpr uint32_t kLocalFragmentBytes = 512U;
    static constexpr uint32_t kLocalFragments = uint32_t(kTokenLayout.physical_probes);
    // Every transmitted 512 B packet, including the padded 128 B tail,
    // uses its first 32 B as data-as-flag. Padding follows all valid bytes.
    static constexpr uint32_t kTokenProbeCount = uint32_t(kTokenLayout.probe_count);
    static constexpr uint32_t kPayloadProbeCount = uint32_t(kTokenLayout.payload_probes);
    static constexpr uint32_t kTokenWireBytes = kTokenLayout.get_num_bytes();
    static constexpr uint32_t kSlotBytes = kTokenWireBytes;
    static constexpr uint16_t kProbeWordShift = 7U;
    static constexpr uint32_t kTokenValidBytes = kTokenLayout.get_valid_bytes();
    static constexpr uint32_t kTokenGmStride = kTokenLayout.get_gm_stride();
    static_assert(kTokenGmStride <= kEp16MaxSlotBytes, "EP16 packet fits the fixed GM reservation");
    static constexpr uint32_t kTokenUbStride = kTokenWireBytes;
    static constexpr uint32_t kSampledMetadataOffset = kPayloadProbeCount * 32U;
    static constexpr uint32_t kSampledMetadataBytes = static_cast<uint32_t>(kTokenLayout.metadata_bytes);
    static constexpr uint32_t kTokenSampleBytes = static_cast<uint32_t>(kTokenLayout.sample_bytes);
    static constexpr uint32_t kTokenPayloadReadBytes = kScaleBytes > 0U ? kScalesOffset + kScaleBytes : kHiddenBytes;
    __aicore__ inline static constexpr uint32_t get_token_probe_offset(uint32_t probe) {
        return kTokenLayout.get_probe_offset(probe);
    }
    struct Wire {
        static constexpr uint16_t kInvalidExpertId = 0xFFFFU;
        static constexpr uint16_t kInvalidExpertOrdinal = 0xFFFFU;
        static constexpr uint32_t kExpertIdPhysical = HiddenElems + uint32_t(kTokenLayout.aligned_sf_bytes);
        static constexpr uint32_t kExpertOrdinalPhysical = kExpertIdPhysical + 16U;
        static constexpr uint32_t kExpertOrdinalBytes = 8U * sizeof(uint16_t);
        static constexpr uint32_t kGlobalIdPhysical = kExpertIdPhysical + 32U;
        struct alignas(32) RoutingIdentity {
            uint16_t expert_id[8];
            uint16_t expert_ordinal[8];
            uint32_t global_id;
            uint32_t reserved[7];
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
    };

    static_assert(sizeof(CountFrame::counts) / sizeof(uint32_t) >= kExpertsPerRank);
    static_assert(sizeof(CountFrame::card_bitmap) * 8U >= Capacity);
    static_assert(sizeof(typename Wire::RoutingIdentity) == 64U);
    static_assert(Wire::kGlobalIdPhysical % 32U == 0U && Wire::kGlobalIdPhysical + 32U == kTokenValidBytes);
    static_assert(kTokenGmStride >= kTokenWireBytes && kTokenGmStride % 512U == 0U, "GM token base alignment");
    static_assert(kTokenWireBytes % 32U == 0U, "token DMA alignment");
    static_assert(kTokenUbStride >= kTokenWireBytes && kTokenUbStride % 32U == 0U, "UB token DMA alignment");
    static_assert(kSampledMetadataBytes >= 32U && kSampledMetadataBytes <= 512U, "one possibly short metadata block");
    static_assert(static_cast<uint64_t>(get_token_probe_offset(kTokenProbeCount - 1U)) + 32U <= kTokenWireBytes,
                  "the last probe stays inside its token slot");
    static_assert(kTokenProbeCount <= 64U, "sentinel probes fit one vector");
    static_assert(kTokenLayout.get_sample_probe_offset(kTokenProbeCount - 1U) + 32U <= kTokenSampleBytes);
    static_assert(kTokenPayloadReadBytes >= kHiddenBytes &&
                  math::align<uint64_t>(kTokenPayloadReadBytes, 32U) <= kTokenUbStride,
                  "one padded hidden/scale load stays inside its UB slot");

    static constexpr uint32_t kRouteWords = uint32_t(math::align<uint64_t>(uint64_t(Capacity) * Topk * 4U, 256U) / 4U);
    static constexpr uint32_t kSampleStride = uint32_t(math::align<uint64_t>(kTokenSampleBytes, 256U));
    static constexpr uint32_t kMaxTasks = (Capacity * NumRanks + kReceiverCount - 1U) / kReceiverCount;
    static constexpr uint32_t kPlanPublishFrames =
        math::ceil_div(math::ceil_div(Capacity, kPlanTokens), NumRanks);
    using CountPollUB = CountPollUBLayout<NumRanks>;

    struct alignas(256) SenderUBLayout {
        uint32_t routes[kRouteWords];
        uint32_t seen[math::align<uint64_t>(uint64_t(Experts) * 4U, 256U) / 4U];
        struct alignas(256) {
            uint32_t result[64];
        } poll;
    };
    using SenderUB = UBLayoutWithBuffer<SenderUBLayout, HiddenElems, kTokenUbStride, Mode>;

    struct alignas(256) ReceiverUBLayout {
        // Count production/forwarding finishes before prefix construction;
        // the count snapshot is retired before any payload slot is loaded.
        union {
            struct alignas(256) {
                uint32_t routes[kRouteWords];
                CountFrame frame;
                uint8_t plans[kPlanPublishFrames][512];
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
        // Ready snapshot row index at word 1; ready[0][0] holds the number of output keys.
        uint32_t ready[kReceiverSlots][8];
        uint32_t row_meta[kReceiverBanks * kReceiverSlots][Topk][8];
        uint32_t row_keys[kReceiverBanks][kReceiverSlots * 8U];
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
    static_assert(sizeof(DispatchUBLayout) == WorkspaceBytes<NumRanks>(HiddenElems, Capacity, Experts, Topk, Mode),
                  "host admission and actual UB storage agree");
    static_assert(kTokenUbStride == kTokenWireBytes, "UB buffer views use the compact wire stride");
    static_assert(kSampledMetadataOffset + kSampledMetadataBytes <= kSampleStride);
    static_assert(offsetof(ReceiverUBLayout, prefix) >= kReceiverBanks * kReceiverSlots * kTokenUbStride,
                  "payload loads do not overwrite row bases");

    inline static constexpr EPWorkspaceLayout<DispatchLayout> kBanks[kEp16DispatchBanks]{{0U}, {1U}, {2U}};
};

}  // namespace layout
}  // namespace deep_ep
