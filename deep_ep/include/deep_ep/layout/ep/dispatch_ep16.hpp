#pragma once
#include <cstdint>
#include <deep_ep/common/compiled.hpp>

namespace deep_ep {

enum class Ep16InputMode : uint32_t { Fp8 = 1U, SharedSmoothInt8 = 2U };

__aicore__ inline constexpr uint64_t Align(uint64_t n, uint64_t a = 512U)
{
    return (n + a - 1U) / a * a;
}

__aicore__ inline constexpr uint32_t CeilLog2(uint32_t n)
{
    uint32_t bits = 0U;
    for (uint32_t v = n - 1U; v; v >>= 1U) ++bits;
    return bits;
}

__aicore__ inline constexpr bool Ep16Pair8Shape(uint32_t hidden, uint32_t topk)
{
    return topk == 8U && (hidden == 3840U || hidden == 4096U);
}

constexpr uint32_t kEp16MaxTokens = 512U;
constexpr uint64_t kPair8ShapeStripe = 96ULL << 20U;

// Seven aligned 64-byte plans and an epoch fit in one atomic 512-byte frame.
constexpr uint32_t kPlanTokens = 7U, kPlanRecordBytes = 64U;
constexpr uint64_t kPlanAreaBytes = ((kEp16MaxTokens + kPlanTokens - 1U) / kPlanTokens) * 512U;
constexpr uint32_t kPair8HandleTag = 0x50325831U;

struct PacketLayout {
    uint64_t hidden, scaleBytes, headerBytes, identityBytes, headerOffset, scalesOffset,
        weightsOffset, slotBytes, fragments, trailerOffset, metadataBytes, sampleBytes;

    __aicore__ inline constexpr PacketLayout(uint32_t h, uint32_t topk, Ep16InputMode mode)
        : hidden(h),
          scaleBytes(mode == Ep16InputMode::Fp8 ? (uint64_t(h) + 127U) / 128U * 4U :
                     (mode == Ep16InputMode::SharedSmoothInt8 ? 4U : 0U)),
          headerBytes(64U),
          identityBytes(32U),
          // The metadata block starts with a bounded relay count, never an arbitrary scale.
          headerOffset(Align(hidden)),
          scalesOffset(headerOffset + headerBytes),
          weightsOffset(Align(scalesOffset + scaleBytes, 32U)),
          // Keep separate tokens on distinct 256 B boundaries for partial writes.
          slotBytes(Align(weightsOffset + (Ep16Pair8Shape(h, topk) ? 0U : Align(uint64_t(topk) * 4U, 32U)) + identityBytes, 256U)),
          fragments((slotBytes + 511U) / 512U),
          trailerOffset(slotBytes - identityBytes),
          metadataBytes(slotBytes - headerOffset),
          // Payload chunks contribute 32 B probes; sample the final chunk in full.
          sampleBytes((fragments - 1U) * 32U + metadataBytes)
    {
    }
};

struct SenderMemory {
    uint64_t counts, bitmap, scratch, smooth, input, fp32, products, quantized, scalar, tokens, bytes;

    __aicore__ inline constexpr SenderMemory(uint32_t hidden, uint32_t capacity, uint32_t experts,
                                              uint32_t topk, Ep16InputMode mode)
        : counts(Align(uint64_t(capacity) * topk * 4U, 256U) > 4096U ?
                 Align(uint64_t(capacity) * topk * 4U, 256U) : 4096U),
          bitmap(counts + Align(uint64_t(experts) * 4U, 256U)),
          scratch(bitmap + 2048U),
          smooth(scratch + 17408U),
          input(smooth + (mode == Ep16InputMode::SharedSmoothInt8 ? Align(uint64_t(hidden) * 4U, 256U) : 0U)),
          fp32(input + (mode == Ep16InputMode::SharedSmoothInt8 ? Align(uint64_t(hidden) * 2U, 256U) : 0U)),
          products(fp32),
          quantized(products + (mode == Ep16InputMode::SharedSmoothInt8 ? Align(uint64_t(hidden) * 4U, 256U) : 0U)),
          scalar(quantized + (mode == Ep16InputMode::SharedSmoothInt8 ? Align(hidden, 256U) : 0U)),
          tokens(scalar + (mode == Ep16InputMode::SharedSmoothInt8 ? 256U : 0U)),
          bytes(tokens + 8U * Align(PacketLayout(hidden, topk, mode).slotBytes, 256U))
    {
    }
};

constexpr uint32_t kLocalBatchTokens = 8U, kReceiverSlots = 8U, kReceiverGroups = 8U, kReceiverLoadChannels = 8U;

struct LocalSenderLaunchArgs {
    uint64_t expertIds, hidden, scales, weights, recvBases;
    uint32_t rank, bs;
};

constexpr uint64_t kWindowBytes = 4ULL << 30U;
// Fixed mailbox outside all Dispatch payloads and both Combine shape stripes.
constexpr uint64_t kPair8PlanInbox = kWindowBytes / 2U + 2U * kPair8ShapeStripe;
static_assert(kPair8PlanInbox + kPlanAreaBytes <= kEpServerDedupWindowUsableBytes);
constexpr uint64_t kGroup4StateOffset = (2ULL << 30U) - (1ULL << 20U);
constexpr uint32_t kEpochOffset = 32U;
// Core 0's otherwise unused prefix holds layout-change arrival/initialization records.
constexpr uint32_t kTokenInitArrivalOffset = 64U, kTokenInitReadyOffset = 96U;
static_assert(kTokenInitArrivalOffset >= kEpochOffset + 32U && kTokenInitReadyOffset + 32U <= 512U);
constexpr uint32_t kEp16TokenSentinel = 0x7F807FFFU; // BF16/FP8 NaN and symmetric INT8's reserved -128.
constexpr uint32_t kSenderCount = 24U, kReceiverCount = 32U;
constexpr uint32_t kCountProducerEnd = 40U, kCountRelayEnd = 46U, kCores = 56U;
constexpr uint32_t kRanks = 16U, kRanksPerServer = 16U, kRelayPairedRankBit = 2U;

__aicore__ inline constexpr bool IsSender(uint32_t core)
{
    return core < kSenderCount;
}

struct Ep16Segment {
    uint32_t first, count;
};

__aicore__ inline constexpr Ep16Segment Ep16TokenSegment(uint32_t bs, uint32_t worker)
{
    const uint32_t each = bs / kSenderCount, extra = bs % kSenderCount;
    return {worker * each + (worker < extra ? worker : extra), each + uint32_t(worker < extra ? 1U : 0U)};
}

struct DispatchBank {
    uint64_t finalBegin, finalEnd, memberEnd, recv, mirror, countRecv, countRelay, end;

    __aicore__ inline constexpr DispatchBank(uint32_t bs, uint32_t capacity, uint32_t hidden, uint32_t topk,
                                              uint32_t bank, uint32_t experts, Ep16InputMode mode)
        : finalBegin(uint64_t(bank) * kWindowBytes + (2ULL << 20U)),
          finalEnd(finalBegin + uint64_t(capacity) * topk * ((uint64_t(hidden) * 2U + 479U) / 480U) * 512U),
          memberEnd(finalEnd + 16ULL * capacity * topk * ((uint64_t(hidden) * 2U + 479U) / 480U) * 512U),
          recv(Align(memberEnd)),
          mirror(recv + uint64_t(experts) * bs * PacketLayout(hidden, topk, mode).slotBytes),
          countRecv(Align(mirror + uint64_t(bs) * PacketLayout(hidden, topk, mode).slotBytes)),
          countRelay(countRecv + 16U * 512U),
          end(countRelay + 6U * 512U)
    {
    }

    __aicore__ inline constexpr bool Fits(uint32_t bank) const
    {
        return end <= uint64_t(bank) * kWindowBytes + kGroup4StateOffset;
    }
};

struct ReceiverMemory {
    uint64_t maxTasks, taskBytes, prefix, prefixBytes, flags, flagStride, maskStride, mask, flagWords, flagMask,
        control, totals, rowMeta, rowMetaStride, bytes;

    __aicore__ inline constexpr ReceiverMemory(uint32_t hidden, uint32_t capacity, uint32_t experts,
                                                uint32_t topk, Ep16InputMode mode)
        : maxTasks((16ULL * capacity * (topk < experts / 16U ? topk : experts / 16U) + 31U) / 32U > 512U ?
                   512U : (16ULL * capacity * (topk < experts / 16U ? topk : experts / 16U) + 31U) / 32U),
          taskBytes(Align(maxTasks * 4U, 256U)),
          prefix(Align(PacketLayout(hidden, topk, mode).slotBytes, 256U) * 8U > 32768U ?
                 Align(PacketLayout(hidden, topk, mode).slotBytes, 256U) * 8U : 32768U),
          prefixBytes(Align(uint64_t(experts) * 4U, 256U)),
          flags(prefix + prefixBytes + 3U * taskBytes),
          flagStride(Align(PacketLayout(hidden, topk, mode).sampleBytes, 256U)),
          maskStride(PacketLayout(hidden, topk, mode).fragments == 8U ? 8U : Align(flagStride / 32U, 32U)),
          mask(flags + 8U * flagStride),
          flagWords(mask + (8U * maskStride < 64U ? 64U : 8U * maskStride)),
          flagMask(flagWords + 256U),
          control(flagMask + 704U),
          totals(control + 1024U),
          rowMeta(totals + Align(uint64_t(experts / 16U) * 8U, 256U)),
          rowMetaStride(Ep16Pair8Shape(hidden, topk) ? 32U : 64U + Align(uint64_t(topk) * 8U, 32U)),
          bytes(Align(rowMeta + 8U * rowMetaStride + 4096U, 4096U))
    {
    }
};

__aicore__ inline constexpr uint64_t WorkspaceBytes(uint32_t hidden, uint32_t capacity, uint32_t experts,
                                                      uint32_t topk, Ep16InputMode mode)
{
    const uint64_t sender = SenderMemory(hidden, capacity, experts, topk, mode).bytes;
    const uint64_t receiver = ReceiverMemory(hidden, capacity, experts, topk, mode).bytes;
    return (sender > receiver ? sender : receiver) + 288U;
}

template <uint32_t HiddenElems, uint32_t Capacity, uint32_t Experts, uint32_t Topk, Ep16InputMode Mode>
struct Ep16Layout {
    static_assert(HiddenElems > 0U && HiddenElems <= 8192U && HiddenElems % 32U == 0U);
    static_assert(Experts >= kRanks && Experts <= 1024U && Experts % kRanks == 0U);
    static_assert(Topk > 0U && Topk <= 8U && Topk <= Experts);
    static_assert(Capacity > 0U && Capacity <= kEp16MaxTokens);

    static constexpr bool kPair8 = Ep16Pair8Shape(HiddenElems, Topk);
    static constexpr uint32_t kHiddenElems = HiddenElems;
    static constexpr uint32_t kCapacity = Capacity;
    static constexpr uint32_t kNumExperts = Experts;
    static constexpr uint32_t kExpertsPerRank = Experts / kRanks;
    static constexpr uint32_t kTopK = Topk;
    static constexpr Ep16InputMode kInputMode = Mode;
    static constexpr PacketLayout kPacket{HiddenElems, Topk, Mode};
    static constexpr uint32_t kHiddenBytes = uint32_t(kPacket.hidden);
    static constexpr uint32_t kScaleBytes = uint32_t(kPacket.scaleBytes);
    static constexpr uint32_t kScalesUbOffset = uint32_t(kPacket.scalesOffset);
    static constexpr uint32_t kWeightBytes = Topk * 4U;
    static constexpr uint32_t kWeightOffset = uint32_t(kPacket.weightsOffset);
    static constexpr uint32_t kLocalFragmentBytes = 512U;
    static constexpr uint32_t kLocalFragments = uint32_t(kPacket.fragments);
    // The EP16 512 B visibility contract also covers the final short chunk.
    static constexpr uint32_t kTokenProbeCount = kLocalFragments;
    static constexpr uint32_t kLocalSlotBytes = uint32_t(kPacket.slotBytes);
    static constexpr uint32_t kSlotBytes = kLocalSlotBytes;
    static constexpr uint32_t kTokenUbStride = uint32_t(Align(kSlotBytes, 256U));
    static constexpr uint32_t kSampledMetadataOffset = (kLocalFragments - 1U) * 32U;
    static constexpr uint32_t kSampledMetadataBytes = uint32_t(kPacket.metadataBytes);
    static constexpr uint32_t kTokenSampleBytes = uint32_t(kPacket.sampleBytes);
    static constexpr uint32_t kTokenPayloadReadBytes =
        kScaleBytes > 0U ? kScalesUbOffset + kScaleBytes : kHiddenBytes;
    __aicore__ inline static constexpr uint32_t TokenProbeOffset(uint32_t probe)
    {
        return probe * kLocalFragmentBytes;
    }
    static constexpr SenderMemory kSenderMemory{HiddenElems, Capacity, Experts, Topk, Mode};
    static constexpr uint32_t kLocalIndexOffset = uint32_t(kSenderMemory.scratch);
    static constexpr uint32_t kLocalTokenOffset = uint32_t(kSenderMemory.tokens);
    static constexpr uint32_t kLocalWorkspaceBytes = uint32_t(kSenderMemory.bytes);

    struct Wire {
        static constexpr uint32_t kIdentityVersion = 1U;
        static constexpr uint16_t kInvalidExpertId = 0xFFFFU;
        static constexpr uint32_t kNumExpertsTotal = Experts;
        static constexpr uint32_t kExpertsPerRankEp16 = Experts / kRanks;
        static constexpr uint32_t kTopKEp16 = Topk;
        static constexpr uint32_t kIdentityTrailerPhysical = uint32_t(kPacket.trailerOffset);
        static constexpr uint32_t kIdentityTrailerBytes = uint32_t(kPacket.identityBytes);
        static constexpr uint32_t kIdentityExpertWords = 4U;
        static constexpr uint32_t kIdentitySourceWord = 1U + kIdentityExpertWords;
        static constexpr uint32_t kIdentityVersionWord = kIdentitySourceWord + 1U;

        static constexpr uint32_t kWeightsUbOffset = kWeightOffset;
        static constexpr uint32_t kIdentityTrailerUbOffset = kIdentityTrailerPhysical;
        static constexpr uint32_t kMirrorBitmapBytes = 64U;
        static constexpr uint32_t kMirrorBitmapOffset = uint32_t(Align(kExpertsPerRank * 4U, 32U));

        struct alignas(32) IdentityTrailer {
            uint32_t token_id;
            uint16_t expert_id[8];
            uint32_t source_rank;
            uint32_t version;
            uint32_t reserved;
        };

        struct RelayHeader {
            uint32_t count, targets[Topk];
        };

        __aicore__ inline static constexpr bool TwoHop(uint32_t source, uint32_t target)
        {
            return ((source ^ target) & 2U) != 0U && source / 4U != target / 4U;
        }

        __aicore__ inline static constexpr uint32_t TwoHopTargetRank(uint32_t source, uint32_t index)
        {
            const uint32_t group = source / 4U, g = index / 2U;
            return ((g + uint32_t(g >= group)) << 2U) | ((source ^ 2U) & 2U) | (index & 1U);
        }

        __aicore__ inline static constexpr uint32_t RelayIndex(uint32_t source, uint32_t target)
        {
            const uint32_t sourceGroup = source / 4U, targetGroup = target / 4U;
            return (targetGroup - uint32_t(targetGroup > sourceGroup)) * 2U + (target & 1U);
        }

        __aicore__ inline static constexpr uint32_t Slot(uint32_t bs, uint32_t expert, uint32_t source, uint32_t q)
        {
            return (expert * 16U + source) * bs + q;
        }

        __aicore__ inline static constexpr uint32_t Descriptor(uint32_t bs, uint32_t target, uint32_t expert,
                                                                 uint32_t source, uint32_t q)
        {
            return (Slot(bs, expert, source, q) << 4U) | target;
        }
    };

    static_assert(Wire::kMirrorBitmapOffset + Wire::kMirrorBitmapBytes <= 480U);
    static_assert(sizeof(typename Wire::IdentityTrailer) == Wire::kIdentityTrailerBytes);
    static_assert(sizeof(typename Wire::RelayHeader) == (Topk + 1U) * 4U);
    static_assert(Wire::kIdentityTrailerPhysical % 32U == 0U &&
                  Wire::kIdentityTrailerPhysical + Wire::kIdentityTrailerBytes == kSlotBytes);
    static_assert(kHiddenBytes <= kPacket.headerOffset && kPacket.headerOffset % 512U == 0U);
    static_assert(kPacket.headerOffset + kPacket.headerBytes <= kScalesUbOffset);
    static_assert(kScalesUbOffset + kScaleBytes <= kWeightOffset);
    static_assert(kWeightOffset + (kPair8 ? 0U : Align(kWeightBytes, 32U)) <= Wire::kIdentityTrailerPhysical);
    static_assert(kSlotBytes % 32U == 0U, "token DMA alignment");
    static_assert(kTokenUbStride >= kSlotBytes && kTokenUbStride % 256U == 0U,
                  "Vector token storage stays aligned independently of the compact wire");
    static_assert(kSampledMetadataBytes >= 32U && kSampledMetadataBytes <= 512U,
                  "one possibly short metadata block");
    static_assert(uint64_t(TokenProbeOffset(kTokenProbeCount - 1U)) + 32U <= kSlotBytes,
                  "the last probe stays inside its token slot");
    static_assert(TokenProbeOffset(kTokenProbeCount - 1U) == kPacket.headerOffset,
                  "the final chunk probe is the bounded relay header");
    static_assert(kTokenProbeCount <= 64U, "sentinel probes fit one vector");
    static_assert(kTokenProbeCount * 32U <= kTokenSampleBytes,
                  "compact probes include the first word of the metadata sample");
    static_assert(kTokenPayloadReadBytes >= kHiddenBytes &&
                  Align(kTokenPayloadReadBytes, 32U) <= kTokenUbStride,
                  "one padded hidden/scale load stays inside its UB slot");

    struct ReceiverWorkspace {
        static constexpr ReceiverMemory memory{HiddenElems, Capacity, Experts, Topk, Mode};
        static constexpr uint32_t prefix = uint32_t(memory.prefix);
        static constexpr uint32_t taskSlots = prefix + uint32_t(memory.prefixBytes);
        static constexpr uint32_t pending = taskSlots + uint32_t(memory.taskBytes);
        static constexpr uint32_t nextPending = pending + uint32_t(memory.taskBytes);
        static constexpr uint32_t flags = uint32_t(memory.flags);
        static constexpr uint32_t flagStride = uint32_t(memory.flagStride);
        static constexpr uint32_t sampledMetadataOffset = kSampledMetadataOffset;
        static constexpr uint32_t sampledMetadataBytes = kSampledMetadataBytes;
        static constexpr uint32_t sampledWeightsOffset =
            sampledMetadataOffset + kWeightOffset - uint32_t(kPacket.headerOffset);
        static constexpr uint32_t sampledIdentityOffset =
            sampledMetadataOffset + Wire::kIdentityTrailerPhysical - uint32_t(kPacket.headerOffset);
        static constexpr uint32_t maskStride = uint32_t(memory.maskStride);
        static constexpr uint32_t mask = uint32_t(memory.mask);
        static constexpr uint32_t flagWords = uint32_t(memory.flagWords);
        static constexpr uint32_t flagMask = uint32_t(memory.flagMask);
        static constexpr uint32_t control = uint32_t(memory.control);
        static constexpr uint32_t totals = uint32_t(memory.totals);
        static constexpr uint32_t rowMeta = uint32_t(memory.rowMeta);
        static constexpr uint32_t rowMetaStride = uint32_t(memory.rowMetaStride);
        static constexpr uint32_t bytes = uint32_t(memory.bytes);
        static constexpr uint32_t maxTasks = uint32_t(memory.maxTasks);
    };

    static_assert(!kPair8 || kSenderMemory.counts + 512U <= ReceiverWorkspace::bytes,
                  "count producers need one complete UB frame for pair plans");
    static_assert(ReceiverWorkspace::totals + kExpertsPerRank * 8U <= ReceiverWorkspace::rowMeta);
    static_assert(ReceiverWorkspace::sampledMetadataOffset + ReceiverWorkspace::sampledMetadataBytes <=
                  ReceiverWorkspace::flagStride, "the full metadata sample fits each probe row");
    static_assert(kPair8 || ReceiverWorkspace::sampledWeightsOffset + Align(kWeightBytes, 32U) <=
                  ReceiverWorkspace::sampledIdentityOffset, "sampled weights precede identity");
    static_assert(ReceiverWorkspace::sampledIdentityOffset + Wire::kIdentityTrailerBytes ==
                  kTokenSampleBytes, "sampled identity ends at the full metadata tail");
    static_assert(ReceiverWorkspace::flags >= kReceiverSlots * kTokenUbStride,
                  "payload loads do not overwrite Scalar's metadata samples");
    static_assert(ReceiverWorkspace::flags + kReceiverSlots * ReceiverWorkspace::flagStride <=
                  ReceiverWorkspace::flagWords, "probe results do not overwrite metadata samples");
    static_assert(ReceiverWorkspace::rowMeta % 32U == 0U);
    static_assert(ReceiverWorkspace::rowMeta + kReceiverSlots * ReceiverWorkspace::rowMetaStride <=
                  ReceiverWorkspace::bytes);

    struct BankLayout : DispatchBank {
        uint32_t bs;

        __aicore__ inline constexpr BankLayout(uint32_t tokens, uint32_t bank)
            : DispatchBank(tokens, Capacity, HiddenElems, Topk, bank, Experts, Mode), bs(tokens)
        {
        }
    };

    __aicore__ inline static constexpr uint64_t TokenLayoutId(uint32_t bs)
    {
        // Invalidate buffers initialized with the previous multi-probe metadata protocol.
        return 0xDAF6000000000000ULL | uint64_t(HiddenElems / 32U - 1U) |
               (uint64_t(Capacity - 1U) << 8U) | (uint64_t(Experts / 16U - 1U) << 17U) |
               (uint64_t(Topk - 1U) << 23U) | (uint64_t(bs - 1U) << 26U) |
               (uint64_t(Mode == Ep16InputMode::SharedSmoothInt8) << 35U);
    }
};

}  // namespace deep_ep
