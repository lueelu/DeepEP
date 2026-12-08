// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205 and 443c0696.
#pragma once
#include <cstdint>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define EP16_LAYOUT_INLINE __aicore__ inline
#else
#define EP16_LAYOUT_INLINE inline
#endif
namespace deep_ep::ep16_dispatch {

// JIT 按实际 hidden 专门化；packet 不改变 Group4 v1 的 handle 编码。
#ifndef DEEPEP_EP16_HIDDEN_BYTES
#define DEEPEP_EP16_HIDDEN_BYTES 3584U
#endif
#ifndef DEEPEP_EP16_CAPACITY
#define DEEPEP_EP16_CAPACITY 128U
#endif
EP16_LAYOUT_INLINE constexpr uint64_t Align(uint64_t n, uint64_t a = 512U)
{
    return (n + a - 1U) / a * a;
}
struct PacketLayout {
    uint64_t hidden, scaleBytes, scalesOffset, weightsOffset, fragments, slotBytes, headerOffset, trailerOffset;
    EP16_LAYOUT_INLINE constexpr explicit PacketLayout(uint32_t h)
        : hidden(h),
          scaleBytes((uint64_t(h) + 127U) / 128U * 4U),
          scalesOffset(Align(h, 32U)),
          weightsOffset(Align(scalesOffset + scaleBytes, 32U)),
          fragments((weightsOffset + 32U + 96U + 479U) / 480U),
          slotBytes(fragments * 512U),
          headerOffset(slotBytes - 128U),
          trailerOffset(slotBytes - 64U)
    {
    }
};
constexpr PacketLayout kPacket(DEEPEP_EP16_HIDDEN_BYTES);
constexpr uint32_t kCapacity = DEEPEP_EP16_CAPACITY;
constexpr uint32_t kRanks = 16U, kRanksPerServer = 16U, kExpertsPerRank = 24U, kTopK = 8U;
constexpr uint32_t kHiddenBytes = kPacket.hidden, kScaleBytes = kPacket.scaleBytes,
                   kScalesUbOffset = kPacket.scalesOffset;
constexpr uint32_t kWeightBytes = 32U, kFlagBytes = 32U, kWeightOffset = kPacket.weightsOffset;
constexpr uint32_t kFlagOffset = kPacket.slotBytes - 32U;
constexpr uint32_t kZeroPaddingBytes =
    kFlagOffset - ((kWeightOffset + 32U) / 480U * 512U + (kWeightOffset + 32U) % 480U);
constexpr uint32_t kLocalFragmentBytes = 512U, kLocalFragmentPayloadBytes = 480U, kLocalFragments = kPacket.fragments;
constexpr uint32_t kLocalSlotBytes = kPacket.slotBytes, kSlotBytes = kLocalSlotBytes;
struct SenderMemory {
    uint64_t counts, bitmap, scratch, tokens, bytes;
    EP16_LAYOUT_INLINE constexpr SenderMemory(uint32_t hidden, uint32_t capacity)
        : counts(Align(uint64_t(capacity) * 32U, 256U) > 4096U ? Align(uint64_t(capacity) * 32U, 256U) : 4096U),
          bitmap(counts + 2048U),
          scratch(bitmap + 2048U),
          tokens(scratch + 17408U),
          bytes(tokens + 8U * PacketLayout(hidden).slotBytes)
    {
    }
};
constexpr SenderMemory kSenderMemory(kHiddenBytes, kCapacity);
constexpr uint32_t kLocalIndexOffset = kSenderMemory.scratch, kLocalTokenOffset = kSenderMemory.tokens,
                   kLocalBatchTokens = 8U, kLocalWorkspaceBytes = kSenderMemory.bytes;
constexpr uint32_t kReceiverSlots = 8U, kReceiverGroups = 8U, kReceiverLoadChannels = 8U;
// 输入使用绝对GM地址；recvBases指向本server的16项peer-memory基址表，不按物理设备号推算。
struct LocalSenderLaunchArgs {
    // Input is this rank's BS x 8 routing tensor.
    // DeepEP stores hidden, scales and weights in separate tensors.
    uint64_t expertIds, hidden, scales, weights, recvBases;
    uint32_t rank, bs;
};

EP16_LAYOUT_INLINE constexpr uint32_t LocalPayloadOffset(uint32_t logicalOffset)
{
    return logicalOffset / kLocalFragmentPayloadBytes * kLocalFragmentBytes +
           logicalOffset % kLocalFragmentPayloadBytes;
}
EP16_LAYOUT_INLINE uint32_t LocalFragmentFlagOffset(uint32_t fragment)
{
    return fragment * kLocalFragmentBytes + kLocalFragmentPayloadBytes;
}

namespace wire {

constexpr uint32_t kCombineMetaVersion = 1U;
constexpr uint16_t kInvalidExpertId = 0xFFFFU;
constexpr uint32_t kNumExpertsTotal = 384U;
constexpr uint32_t kExpertsPerRankEp16 = 24U;
constexpr uint32_t kTopKEp16 = 8U;

// 最后一个 fragment 的末尾依次保留 relay header、identity 和 epoch。
constexpr uint32_t kIdentityTrailerPhysical = kPacket.trailerOffset;
constexpr uint32_t kIdentityTrailerBytes = 32U;
constexpr uint32_t kWeightsUbOffset = kWeightOffset;
constexpr uint32_t kIdentityTrailerUbOffset = kLocalFragments * 480U - 32U;

// Count frame keeps 24 u32 expert counts at [0,96), a 512-bit mirror
// bitmap at [96,160), and the complete epoch at [480,512).
constexpr uint32_t kMirrorBitmapBytes = 64U;

struct alignas(32) IdentityTrailer {
    uint32_t token_id;
    uint16_t expert_id[8];  // kInvalidExpertId (0xFFFF) when invalid
    uint32_t source_rank;
    uint32_t version;
    uint32_t reserved;
};
static_assert(sizeof(IdentityTrailer) == 32U, "IdentityTrailer must be 32 bytes");

}  // namespace wire

constexpr uint64_t kWindowBytes = 4ULL << 30U;
constexpr uint64_t kGroup4StateOffset = (2ULL << 30U) - (1ULL << 20U);
constexpr uint32_t kEpochOffset = 32U;
// 每个 bank 先保留原 PUT1 最终收件区和所有 rank 的成员区；capacity 决定保留长度。
// Group4 消费端的 +2GiB 收件区及其前方状态区不属于 Dispatch，禁止覆盖。
struct DispatchBank {
    uint64_t finalBegin, finalEnd, memberEnd, recv, mirror, countRecv, countRelay, end;
    EP16_LAYOUT_INLINE constexpr DispatchBank(uint32_t bs, uint32_t capacity, uint32_t hidden, uint32_t topk,
                                              uint32_t bank = 0U)
        : finalBegin(uint64_t(bank) * kWindowBytes + (2ULL << 20U)),
          finalEnd(finalBegin + uint64_t(capacity) * topk * ((uint64_t(hidden) * 2U + 479U) / 480U) * 512U),
          memberEnd(finalEnd + 16ULL * capacity * topk * ((uint64_t(hidden) * 2U + 479U) / 480U) * 512U),
          recv(Align(memberEnd)),
          mirror(recv + 384ULL * bs * PacketLayout(hidden).slotBytes),
          countRecv(mirror + uint64_t(bs) * PacketLayout(hidden).slotBytes),
          countRelay(countRecv + 16U * 512U),
          end(countRelay + 6U * 512U)
    {
    }
    EP16_LAYOUT_INLINE constexpr bool Fits(uint32_t bank) const
    {
        return end <= uint64_t(bank) * kWindowBytes + kGroup4StateOffset;
    }
};

constexpr uint32_t kSenderCount = 24U, kReceiverCount = 32U;
constexpr uint32_t kCountProducerEnd = 40U, kCountRelayEnd = 46U, kCores = 56U;
EP16_LAYOUT_INLINE constexpr bool IsSender(uint32_t core)
{
    return core < kSenderCount;
}
constexpr uint32_t kRelayPairedRankBit = 2U;
struct Ep16Segment {
    uint32_t first, count;
};
EP16_LAYOUT_INLINE constexpr Ep16Segment Ep16TokenSegment(uint32_t bs, uint32_t worker)
{
    const uint32_t each = bs / kSenderCount, extra = bs % kSenderCount;
    return {worker * each + (worker < extra ? worker : extra), each + uint32_t(worker < extra)};
}
// Same AB region reads the source; the other region reads its paired rank.
// 按实际 BS 分配专家包，容量决定前方 Combine 保留区。
struct BankLayout : DispatchBank {
    uint32_t bs;
    EP16_LAYOUT_INLINE constexpr BankLayout(uint32_t tokens, uint32_t bank, uint32_t capacity)
        : DispatchBank(tokens, capacity, kHiddenBytes, kTopK, bank), bs(tokens)
    {
    }
};

namespace wire {
EP16_LAYOUT_INLINE constexpr bool TwoHop(uint32_t source, uint32_t target)
{
    return ((source ^ target) & 2U) != 0U && source / 4U != target / 4U;
}
EP16_LAYOUT_INLINE constexpr uint32_t TwoHopTargetRank(uint32_t source, uint32_t index)
{
    const uint32_t group = source / 4U, g = index / 2U;
    return ((g + uint32_t(g >= group)) << 2U) | ((source ^ 2U) & 2U) | (index & 1U);
}
EP16_LAYOUT_INLINE constexpr uint32_t RelayIndex(uint32_t source, uint32_t target)
{
    const uint32_t sourceGroup = source / 4U, targetGroup = target / 4U;
    return (targetGroup - uint32_t(targetGroup > sourceGroup)) * 2U + (target & 1U);
}
EP16_LAYOUT_INLINE constexpr uint32_t Slot(uint32_t bs, uint32_t expert, uint32_t source, uint32_t q)
{
    return (expert * 16U + source) * bs + q;
}
EP16_LAYOUT_INLINE constexpr uint32_t Descriptor(uint32_t bs, uint32_t target, uint32_t expert, uint32_t source,
                                                 uint32_t q)
{
    return (Slot(bs, expert, source, q) << 4U) | target;
}
struct RelayHeader {
    uint32_t count, targets[8];
};
static_assert(sizeof(RelayHeader) == 36U, "zero relay header wire bytes");
constexpr uint32_t kHeaderPhysical = kPacket.headerOffset;
static_assert(kHeaderPhysical + sizeof(RelayHeader) <= kIdentityTrailerPhysical,
              "relay header and identity trailer disjoint");
static_assert(kIdentityTrailerPhysical % 32U == 0U && kIdentityTrailerPhysical + kIdentityTrailerBytes == kFlagOffset,
              "identity trailer sits cleanly before the final epoch flag");
static_assert(LocalPayloadOffset(kWeightOffset) + kWeightBytes <= kHeaderPhysical,
              "router weights and relay metadata are disjoint");
static_assert((kIdentityTrailerPhysical / kLocalFragmentBytes) * kLocalFragmentPayloadBytes +
                      (kIdentityTrailerPhysical % kLocalFragmentBytes) ==
                  kIdentityTrailerUbOffset,
              "identity trailer stripped UB offset");
}  // namespace wire

struct ReceiverMemory {
    uint64_t maxTasks, taskBytes, prefix, flags, flagStride, maskStride, mask, flagWords, flagMask, control, totals,
        tokenTypes, destIndex, relayStaging, bytes;
    EP16_LAYOUT_INLINE constexpr explicit ReceiverMemory(uint32_t hidden, uint32_t capacity = 128U)
        : maxTasks(capacity * 4ULL > 512U ? capacity * 4ULL : 512U),
          taskBytes(maxTasks * 4U),
          prefix(PacketLayout(hidden).slotBytes * 8U > 32768U ? PacketLayout(hidden).slotBytes * 8U : 32768U),
          flags(prefix + 1536U + 3U * taskBytes),
          flagStride(Align(PacketLayout(hidden).fragments * 32U, 256U)),
          maskStride(PacketLayout(hidden).fragments == 8U ? 8U : Align(flagStride / 32U, 32U)),
          mask(flags + 8U * flagStride),
          flagWords(mask + (8U * maskStride < 64U ? 64U : 8U * maskStride)),
          flagMask(flagWords + 256U),
          control(flagMask + 704U),
          totals(control + 1024U),
          tokenTypes(totals + 512U),
          destIndex(tokenTypes + Align(maxTasks * 4U, 32U)),
          relayStaging(destIndex + Align(maxTasks * 12U, 32U)),
          bytes(Align(relayStaging + 1024U + 4096U, 4096U))
    {
    }
};
EP16_LAYOUT_INLINE constexpr uint64_t WorkspaceBytes(uint32_t hidden, uint32_t capacity = 128U)
{
    const uint64_t sender = SenderMemory(hidden, capacity).bytes;
    const uint64_t receiver = ReceiverMemory(hidden, capacity).bytes;
    return (sender > receiver ? sender : receiver) + 288U;
}
struct ReceiverWorkspace {
    static constexpr ReceiverMemory memory{kHiddenBytes, kCapacity};
    static constexpr uint32_t prefix = memory.prefix, taskSlots = prefix + 1536U,
                              pending = taskSlots + memory.taskBytes, nextPending = pending + memory.taskBytes,
                              flags = memory.flags, flagStride = memory.flagStride, maskStride = memory.maskStride,
                              mask = memory.mask, flagWords = memory.flagWords, flagMask = memory.flagMask,
                              control = memory.control, totals = memory.totals, tokenTypes = memory.tokenTypes,
                              destIndex = memory.destIndex, relayStaging = memory.relayStaging,
                              bytes = memory.bytes, maxTasks = memory.maxTasks;
};
static_assert(ReceiverWorkspace::totals + 24U * 8U <= ReceiverWorkspace::tokenTypes);
static_assert(ReceiverWorkspace::tokenTypes % 32U == 0U && ReceiverWorkspace::destIndex % 32U == 0U);
static_assert(ReceiverWorkspace::relayStaging % 32U == 0U);
static_assert(ReceiverWorkspace::relayStaging + 1024U <= ReceiverWorkspace::bytes);

}  // namespace deep_ep::ep16_dispatch
#undef EP16_LAYOUT_INLINE
