// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/*
 * 功能：定义阶段一任务表 ABI、EP32 路由去重/相邻合包及第一跳紧凑SGE地址计算。
 * 调用关系：dispatch.cpp 的跨服务器发送流程调用；CPU 测试使用同一份算法。
 * Purpose: Define stage-one task ABI, EP32 routing/adjacent packing and compact relay SGE addressing.
 * Calls: Shared by the sender kernel and CPU tests; no CANN runtime dependency.
 */
#ifndef DEEPEP_UBX_NATIVE_SENDER_PLAN_H
#define DEEPEP_UBX_NATIVE_SENDER_PLAN_H
#include <deep_ep/impls/ep/ubx_native/topology.h>

#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_NATIVE_PLAN_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_NATIVE_PLAN_INLINE inline
#endif

namespace deep_ep { namespace ubx_native {
constexpr uint32_t kServers = ActiveTopology::servers, kRanksPerServer = 16U, kExpertsPerRank = ActiveTopology::experts;
constexpr uint32_t kTopK = 8U, kRemoteGroups = ActiveTopology::remoteGroups, kSendersPerGroup = ActiveTopology::sendersPerGroup, kMaxBs = 128U;
constexpr uint32_t kHiddenBytes = 3584U, kScaleBytes = 112U, kWeightBytes = 32U, kFlagBytes = 32U;
constexpr uint32_t kScalePaddingBytes = 16U;
constexpr uint32_t kPaddedScaleBytes = kScaleBytes + kScalePaddingBytes;
// 第一跳relay保留紧凑字段，第二跳UB/recv才插入每片Flag；两种槽步长不得混用。
constexpr uint32_t kFragmentBytes = 512U, kFragmentPayloadBytes = 480U, kFragments = 8U;
constexpr uint32_t kPayloadSges = 4U;
constexpr uint32_t kZeroPaddingBytes = 96U;
constexpr uint32_t kWeightOffset = kHiddenBytes + kPaddedScaleBytes;
constexpr uint32_t kPayloadBytes = kWeightOffset + kWeightBytes;
constexpr uint32_t kRelayFlagOffset = kPayloadBytes, kRelaySlotBytes = kPayloadBytes + kFlagBytes;
constexpr uint32_t kDoubleRelayFlagOffset = 2U * kPayloadBytes;
constexpr uint32_t kDoubleRelayBytes = kDoubleRelayFlagOffset + kFlagBytes;
constexpr uint32_t kPayloadSqBlocks = 2U;
constexpr uint32_t kRelayPacketKindShift = 8U, kRelayTailMask = (1U << kRelayPacketKindShift) - 1U;
constexpr uint32_t kRelaySingle = 0U, kRelayDoubleFirst = 1U, kRelayDoubleSecond = 2U;
constexpr uint32_t kFlagOffset = kFragments * kFragmentBytes - kFlagBytes;
constexpr uint32_t kSlotBytes = kFragments * kFragmentBytes;
constexpr uint32_t kActiveSenderCores = kRemoteGroups * kSendersPerGroup;
constexpr uint32_t kPayloadRankGroups = 2U;
constexpr uint32_t kPayloadGroupRanks = kRanksPerServer / kPayloadRankGroups;
constexpr uint32_t kPayloadGroupSenders = kActiveSenderCores / kPayloadRankGroups;
constexpr uint32_t kMaxTasks = (kMaxBs + 1U) / 2U;
constexpr uint32_t kMaxOwnedTasks = (kMaxTasks + kPayloadGroupSenders - 1U) / kPayloadGroupSenders;

struct SendTask { uint32_t first_source_token; uint32_t token_count; };
// Token Flag仅为32 B到达标记；有效全0xFF，复位全0，不携带合包数。
struct TokenFlag { uint8_t bytes[kFlagBytes]; };
static_assert(sizeof(SendTask) == 8U && sizeof(TokenFlag) == 32U, "task ABI");
static_assert(kPayloadBytes == 3744U && kFlagOffset == 4064U && kSlotBytes == 4096U, "fragmented token slot");
static_assert(kRelaySlotBytes == 3776U && kDoubleRelayBytes == 7520U, "compact payload packet ABI");
static_assert(kPayloadRankGroups * kMaxBs - 1U <= kRelayTailMask, "relay tail slot fits the packet descriptor");

// 所有偏移均相对于已注册MR；源数组分别紧凑存储，不要求组成连续token块。
// epochFlags 为 16 个发送核分别预留 32 B。所有源数据保留到 CQ 完成。
struct SourceLayout {
    uint64_t hidden, scales, weights; // scales 每 token 占 128 B，调用方将末 16 B 置零。
    uint64_t epochFlags, reserved, remoteRelay; // reserved 保留启动参数的字段偏移。
};
struct SenderConfig { uint32_t rank, bs; SourceLayout layout; };
struct SenderLaunchArgs {
    // EP32 expertIds仅指向本rank的BS×8个uint32_t，读取时不叠加rank偏移。
    uint64_t expertIds, qpViews;
    SenderConfig config;
};
static_assert(sizeof(SenderLaunchArgs) == 72U, "host/device launch ABI");

DEEPEP_UBX_NATIVE_PLAN_INLINE uint32_t RemoteServer(uint32_t rank, uint32_t group) {
    const uint32_t local = rank / kRanksPerServer;
    return group < local ? group : group + 1U;
}
DEEPEP_UBX_NATIVE_PLAN_INLINE uint32_t PayloadGroup(uint32_t rank) {
    return rank % kRanksPerServer / kPayloadGroupRanks;
}
DEEPEP_UBX_NATIVE_PLAN_INLINE uint32_t PayloadPeerLane(uint32_t rank, uint32_t group) {
    return rank % kPayloadGroupRanks + group * kPayloadGroupRanks;
}
// 完整表按任务条数连续均分，余数分给前面的核；每个核独立算表，无GM同步。
struct TaskRange { uint32_t first, count; };
DEEPEP_UBX_NATIVE_PLAN_INLINE TaskRange OwnedTasks(uint32_t taskCount, uint32_t owner) {
    const uint32_t n = taskCount / kPayloadGroupSenders, remainder = taskCount % kPayloadGroupSenders;
    return {owner * n + (owner < remainder ? owner : remainder), n + uint32_t(owner < remainder)};
}

}} // namespace deep_ep::ubx_native
#undef DEEPEP_UBX_NATIVE_PLAN_INLINE
#endif
