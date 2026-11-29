// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：阶段三中转的启动 ABI、固定 UB 分区和轻量/诊断打点；全部地址由 Host 显式传入。 */
#ifndef DEEPEP_UBX_NATIVE_RELAY_PLAN_H
#define DEEPEP_UBX_NATIVE_RELAY_PLAN_H
#include <deep_ep/impls/ep/ubx_native/local_sender_plan.h>
namespace deep_ep { namespace ubx_native {
constexpr uint32_t kRelayCores = 16U, kRelaySlots = 8U;
constexpr uint32_t kRelayDeliveriesPerSource = kMaxBs * kTopK / kRelayCores;
constexpr uint32_t kRelayMaxDeliveries = kPayloadRankGroups * kRelayDeliveriesPerSource;
struct RelayTokenTrace {
    uint64_t slot, tail, detected, loadBegin, loadDone, issueBegin, issueEnd, deliveries;
};
constexpr uint32_t kRelayTokenOffset = 0U, kRelayRoutesOffset = kRelaySlots * kSlotBytes;
constexpr uint32_t kRelayPositionsOffset = kRelayRoutesOffset + kPayloadRankGroups * kMaxBs * kTopK * 4U;
constexpr uint32_t kRelayTailsOffset = kRelayPositionsOffset + kPayloadRankGroups * kMaxBs * kTopK * 4U;
constexpr uint32_t kRelayScratchOffset = kRelayTailsOffset + kPayloadRankGroups * kMaxBs * 4U;
constexpr uint32_t kRelayScratchBytes = kRelayMaxDeliveries * sizeof(RelayTokenTrace) + 512U;
constexpr uint32_t kRelayDirectoryOffset = kRelayScratchOffset + kRelayScratchBytes;
constexpr uint32_t kRelayTargetsOffset = kRelayDirectoryOffset + kRelayMaxDeliveries * 16U;
constexpr uint32_t kRelayActiveOffset = kRelayTargetsOffset + kRelayMaxDeliveries * 4U;
constexpr uint32_t kRelayControlOffset = kRelayActiveOffset + kRelayMaxDeliveries * 4U;
constexpr uint32_t kRelayWorkspaceBytes = kRelayControlOffset + 5120U;
constexpr uint32_t kRelayPeerOffset = kRelayControlOffset;
constexpr uint32_t kRelayFlagsOffset = kRelayControlOffset + 384U;
constexpr uint32_t kRelayMaskOffset = kRelayFlagsOffset + 2048U;
constexpr uint32_t kRelayReadyOffset = kRelayMaskOffset + 128U;
constexpr uint32_t kRelayIndexOffset = kRelayReadyOffset + 256U;
constexpr uint32_t kRelaySelectedOffset = kRelayIndexOffset + 768U;
constexpr uint32_t kRelayBatchOffset = kRelaySelectedOffset + 768U;
constexpr uint32_t kRelaySummaryOffset = kRelayBatchOffset + 256U;
// planning复用尚未开始采样的区域，机内发送的MTE3可继续读取前32 KiB的槽。
constexpr uint32_t kRelayPlanIndices=kRelayFlagsOffset;
constexpr uint32_t kRelaySourceSlots=kRelayPlanIndices;
// 执行描述复用已读完的路由区。
constexpr uint32_t kRelaySendTargets=kRelayRoutesOffset;
constexpr uint32_t kRelayLoadAddresses=kRelaySendTargets+kRelayMaxDeliveries*8U;
constexpr uint32_t kRelayFlagAddresses=kRelayLoadAddresses+kRelayMaxDeliveries*8U;
static_assert(kRelayFlagAddresses+kRelayMaxDeliveries*8U<=kRelayPositionsOffset,"relay descriptors fit dead routes");
static_assert(kRelayPlanIndices+kMaxBs*kTopK*sizeof(uint32_t)<=kRelayWorkspaceBytes,"relay planning index scratch");
static_assert(kRelaySourceSlots+kRelayMaxDeliveries*4U<=kRelayWorkspaceBytes,"relay source slot scratch");
// 诊断和片Flag常量仅在规划结束后复用向量临时区，与正在发送的token区不重叠。
constexpr uint32_t kRelayFlagIndices = kRelayScratchOffset + kRelayMaxDeliveries * sizeof(RelayTokenTrace);
constexpr uint32_t kRelayFlagValues = kRelayFlagIndices + 256U;
static_assert(kRelayFlagValues + 256U <= kRelayScratchOffset + kRelayScratchBytes, "relay flag vectors fit dead scratch");
struct alignas(32) RelayProfile {
    uint64_t schema, status, enter, planDone, watchBegin, firstDetected, lastDetected;
    uint64_t firstIssue, lastIssue, end;
    uint64_t totalDeliveries, ownedDeliveries, tokens, packets, scans, reuses;
    uint64_t issueTicks, loadTicks, reuseTicks, detailCount, workspaceBytes, syncTicks;
};
static_assert(sizeof(RelayProfile) == 192U && sizeof(RelayTokenTrace) == 64U, "relay profile ABI");
static_assert(kRelaySummaryOffset + sizeof(RelayProfile) + 32U <= kRelayWorkspaceBytes, "control workspace fits");
static_assert(kRelayWorkspaceBytes <= 192U * 1024U, "per-core relay UB budget");
struct RelayLaunchArgs {
    // EP32仅消费同步后的UB路由，不提供全局GM路由输入字段。
    uint64_t relayBuffer, recvBases, coreStatus;
    uint64_t profiles, tokenTraces, armed;
    uint64_t upperSourceBuffer; // 两个基址各指向对应源组的首 token。
    uint32_t rank, bs, detail;
};
static_assert(sizeof(RelayLaunchArgs) == 72U, "EP32 relay launch ABI");
// 中转任务正常完成后返回0，不提供轮询预算退出。
}}
#endif
