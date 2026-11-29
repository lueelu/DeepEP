// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：阶段二按token任务量蛇形分核、分片布局与UB预算；各核独立规划。 */
#ifndef DEEPEP_UBX_NATIVE_LOCAL_SENDER_PLAN_H
#define DEEPEP_UBX_NATIVE_LOCAL_SENDER_PLAN_H
#include <deep_ep/impls/ep/ubx_native/sender_plan.h>

#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_NATIVE_LOCAL_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_NATIVE_LOCAL_INLINE inline
#endif

namespace deep_ep { namespace ubx_native {
constexpr uint32_t kLocalCores = 8U, kLocalMaxBs = 256U;
// server内每个目标一次搬出4096 B；槽内仍按512 B分片，每片480 B数据与32 B Flag，尾部补零。
// 第一跳relay为3776 B紧凑槽；本地MTE与中转输出共用4096 B接收槽。
constexpr uint32_t kLocalFragmentBytes = kFragmentBytes, kLocalFragmentPayloadBytes = kFragmentPayloadBytes;
constexpr uint32_t kLocalFragments = (kPayloadBytes + kLocalFragmentPayloadBytes - 1U) / kLocalFragmentPayloadBytes;
constexpr uint32_t kLocalSlotBytes = kLocalFragments * kLocalFragmentBytes;
// 路由8 KiB；5个统计向量和9个分桶各1 KiB；本核任务表至多256项。
constexpr uint32_t kLocalMaxRoutes = kLocalMaxBs * kTopK;
constexpr uint32_t kLocalRouteOffset = 0U, kLocalIndexOffset = kLocalMaxRoutes * 4U;
constexpr uint32_t kLocalVectorBytes = kLocalMaxBs * 4U;
constexpr uint32_t kLocalBucketOffset = kLocalIndexOffset + 5U * kLocalVectorBytes;
constexpr uint32_t kLocalTaskOffset = kLocalBucketOffset + 9U * kLocalVectorBytes;
constexpr uint32_t kLocalMaskOffset = 24U * 1024U;
constexpr uint32_t kLocalMaskBytes = kLocalMaxRoutes / 8U;
constexpr uint32_t kLocalPeerBases = kLocalMaskOffset + 2U * kLocalMaskBytes;
constexpr uint32_t kLocalTokenOffset = 25U * 1024U, kLocalBatchTokens = 8U;
constexpr uint32_t kLocalWorkspaceBytes = kLocalTokenOffset + kLocalBatchTokens * kLocalSlotBytes;
// 描述复用死去的分桶/索引，任务源序号占用原任务表后的空闲1 KiB。
constexpr uint32_t kLocalTaskTokenOrdinal=kLocalTaskOffset+kLocalMaxBs*4U;
constexpr uint32_t kLocalSendTargets=kLocalIndexOffset;
constexpr uint32_t kLocalSendBuffers=kLocalSendTargets+kLocalMaxBs*8U;
static_assert(kLocalTaskTokenOrdinal+kLocalMaxBs*4U<=kLocalMaskOffset,"local ordinal bounds");
static_assert(kLocalSendBuffers+kLocalMaxBs*4U<=kLocalBucketOffset,"local descriptor bounds");

// 输入使用绝对GM地址；recvBases指向本server的16项peer-memory基址表，不按物理设备号推算。
struct LocalSenderLaunchArgs {
    // EP32与remote sender共享本rank的BS×8路由输入，不接收全局数组。
    // LL scales contain 112 B/token; source fixtures may use a padded 128 B stride.
    uint64_t expertIds, hidden, scales, weights, recvBases;
    uint32_t rank, bs;
    uint32_t scaleStride = kPaddedScaleBytes;
};
struct SenderWithLocalLaunchArgs { SenderLaunchArgs remote; LocalSenderLaunchArgs local; };
static_assert(sizeof(LocalSenderLaunchArgs) == 56U && sizeof(SenderWithLocalLaunchArgs) == 128U, "internal sender adapter layout");
static_assert(kLocalFragments == 8U && kLocalSlotBytes == 4096U, "local fragmented token ABI");
static_assert(kLocalTaskOffset + kLocalMaxBs / kLocalCores * kTopK * 4U <= kLocalMaskOffset, "local task bounds");
static_assert(kLocalPeerBases + kRanksPerServer * 8U <= kLocalTokenOffset, "local plan/token separation");
static_assert(kLocalWorkspaceBytes == 57U * 1024U, "local sender UB budget");

DEEPEP_UBX_NATIVE_LOCAL_INLINE bool ValidLocalConfig(uint32_t rank, uint32_t bs) {
    return rank < kRanks && (bs == 32U || bs == 64U || bs == 128U || bs == 256U);
}
// 排序后每8个token一行，偶数行正向、奇数行反向；零任务占位不读取payload。
DEEPEP_UBX_NATIVE_LOCAL_INLINE uint32_t LocalSnakePosition(uint32_t row, uint32_t core) {
    return row * kLocalCores + (row % 2U == 0U ? core : kLocalCores - 1U - core);
}
DEEPEP_UBX_NATIVE_LOCAL_INLINE uint64_t LocalRecvBytes(uint32_t bs) {
    return uint64_t(kExpertsPerRank) * kRanks * bs * kLocalSlotBytes;
}
DEEPEP_UBX_NATIVE_LOCAL_INLINE uint64_t LocalSlotOffset(uint32_t expert, uint32_t source, uint32_t token, uint32_t bs) {
    return ((uint64_t(expert) * kRanks + source) * bs + token) * kLocalSlotBytes;
}
// 输入逻辑payload仍为hidden/scales/padding/weights；物理布局在每480 B后插入片Flag。
DEEPEP_UBX_NATIVE_LOCAL_INLINE uint32_t LocalPayloadOffset(uint32_t logicalOffset) {
    return logicalOffset / kLocalFragmentPayloadBytes * kLocalFragmentBytes + logicalOffset % kLocalFragmentPayloadBytes;
}
DEEPEP_UBX_NATIVE_LOCAL_INLINE uint32_t LocalFragmentFlagOffset(uint32_t fragment) {
    return fragment * kLocalFragmentBytes + kLocalFragmentPayloadBytes;
}
}} // namespace deep_ep::ubx_native
#undef DEEPEP_UBX_NATIVE_LOCAL_INLINE
#endif
