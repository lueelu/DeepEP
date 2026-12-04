// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205.
/* 功能：阶段四接收ABI、独立专家任务、4096 B自描述输出与分时UB分区；地址与容量由Host预分配。 */
#ifndef DEEPEP_UBX_EP16_RECEIVER_PLAN_H
#define DEEPEP_UBX_EP16_RECEIVER_PLAN_H
#include <deep_ep/impls/ep/ubx_ep16/local_sender_plan.h>
namespace deep_ep::ubx_ep16 {
constexpr uint32_t kReceiverCores=16U, kReceiverSlots=8U;
constexpr uint32_t kDispatchOutputSegments=1U;
// 生产/打点共用槽数：248 KiB可用UB先扣除56 KiB事件、288 B轮次模板和352 B参数快照。
// 真实类型大小及事件容量在完整入口static_assert中再次核对，防止预算与封套漂移。
constexpr uint32_t kReceiverWorkspaceBudget=(248U-56U)*1024U-288U-352U;
// 目录仅由本核UB中的Vector/Scalar访问，四个uint32字段紧排为16 B，无逐条MTE对齐空洞。
constexpr uint32_t kReceiverRecordWords=4U, kReceiverRecordBytes=16U, kReceiverRecordShift=4U;
// 每批最多4条任务；8个槽分别搬出并独立等待复用。
constexpr uint32_t kReceiverBatchRows=4U, kReceiverSlotsPerGroup=1U, kReceiverGroups=kReceiverSlots/kReceiverSlotsPerGroup;
// 输入通知按实际token数轮转；短批仍只消费实际行数对应的事件。
constexpr uint32_t kReceiverLoadChannels=8U;
constexpr uint32_t kReceiverIdentityOffset=3744U, kReceiverIdentityBytes=16U;
constexpr uint32_t kReceiverRowBytes=4096U, kReceiverSampleCopies=8U;
constexpr uint32_t kReceiverFlagWords=64U*kReceiverSampleCopies;
constexpr uint32_t kReceiverCompareBytes=kReceiverFlagWords/8U;
constexpr uint32_t kReceiverMaxBs=kServers==1U?kLocalMaxBs:kMaxBs;
constexpr uint32_t kReceiverPlanScratchBytes=kServers*ActiveTopology::prefixWidth*4U+
    kReceiverMaxBs*kTopK*4U;
static_assert(kReceiverFlagWords*4U<=kReceiverPlanScratchBytes,"flag samples fit in reused planning scratch");
constexpr uint32_t kReceiverSamplingScratchBytes=kReceiverCompareBytes*5U+32U;
// 按本次BS的两源最坏任务数分配待办表及目录，已就绪列表只需容纳一批。
// 元数据按需分配，payload固定8个4096 B流水槽；两源路由先分时使用payload区。
struct ReceiverUbLayout {
    uint32_t capacity,metadataBytes,tokenSlots,pending,nextPending,ready,flags,mask,flagWords,flagMask;
    uint32_t directory,control,bytes;
    // 规划临时区与payload flag采样区分时复用；目录完成后才开始采样payload。
    uint32_t work,slots;
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
    __aicore__
#endif
    constexpr explicit ReceiverUbLayout(uint32_t bs,uint32_t sources=kServers)
        : capacity(sources*bs*ActiveTopology::maxHits),
          metadataBytes(capacity*(2U*4U+kReceiverRecordBytes)+kReceiverSampleCopies*4U+
              kReceiverPlanScratchBytes+kReceiverSamplingScratchBytes+32U),
          tokenSlots(kReceiverSlots),pending(tokenSlots*kSlotBytes),
          nextPending(pending+capacity*4U),ready(nextPending+capacity*4U),
          flags(ready+kReceiverSampleCopies*4U),mask(flags+kReceiverPlanScratchBytes),
          flagWords(mask+kReceiverCompareBytes),flagMask(flagWords+kReceiverCompareBytes*4U),
          directory(flagMask+32U),control(directory+capacity*kReceiverRecordBytes),bytes(control+32U),
          work(flags),
          slots(work+kServers*ActiveTopology::prefixWidth*4U) {}
};
// 最大值只用于编译期预算和CPU测试容量；设备InitBuffer使用当前BS的layout.bytes。
constexpr uint32_t kReceiverWorkspaceBytes=ReceiverUbLayout(kReceiverMaxBs).bytes;
constexpr uint32_t kReceiverMaxSlots=ReceiverUbLayout(32U).tokenSlots;
static_assert(ReceiverUbLayout(32U).bytes<=kReceiverWorkspaceBudget &&
    ReceiverUbLayout(64U).bytes<=kReceiverWorkspaceBudget &&
    ReceiverUbLayout(kReceiverMaxBs).bytes<=kReceiverWorkspaceBudget,"receiver workspace budget");
static_assert(kServers*kReceiverMaxBs*kTopK*4U<=ReceiverUbLayout(kReceiverMaxBs).pending,"paired routes before payload reuse");
static_assert(ReceiverUbLayout(kReceiverMaxBs).slots+kReceiverMaxBs*kTopK*4U<=ReceiverUbLayout(kReceiverMaxBs).mask,"planning/flag scratch reuse bounds");
// 完整入口每个AIV处理一个全局源，独立接收入口仍使用同lane的两个源。
struct ReceiverSources {
    uint32_t first, count, segment;
};
// 每核独占32 B描述符，避免写回时触碰相邻核；仅在Dispatch完成后消费。
struct alignas(32) OutputSegment {
    uint64_t begin,end,reserved[2]; // [begin,end)为有效记录，空段begin==end。
};
constexpr uint32_t kOutputSegmentBytes=sizeof(OutputSegment);
static_assert(sizeof(OutputSegment)==32U,"independent output descriptor");
// 完整入口返回一个按专家及全局源rank密排的区间，前缀单位为输出行。
struct alignas(32) DispatchOutputSegment {
    uint64_t begin,end;
    uint32_t expertPrefix[kExpertsPerRank+1U],reserved[kExpertsPerRank==24U?3U:7U];
};
static_assert(sizeof(DispatchOutputSegment)==(kExpertsPerRank==24U?128U:96U),"dense output descriptor");
constexpr uint32_t kDenseStatsStride=ActiveTopology::prefixWidth;
constexpr uint32_t kDenseCountBytes=kRanksPerServer*kDenseStatsStride*4U;
constexpr uint32_t kDenseCountReady=kDenseCountBytes;
constexpr uint32_t kDenseCountReadyBytes=kRanksPerServer*32U;
constexpr uint32_t kDensePrefixes=kDenseCountReady+kDenseCountReadyBytes;
constexpr uint32_t kDensePrefixBytes=kDenseCountBytes;
constexpr uint32_t kDenseGroupPlanBytes=kDensePrefixes+kDensePrefixBytes;
constexpr uint32_t kDenseGroupBasesBytes=kDenseStatsStride*4U;
constexpr uint32_t kDenseGroupBases=32U+kServers*kDenseGroupPlanBytes;
constexpr uint32_t kDenseGlobalReady=kDenseGroupBases+kServers*kDenseGroupBasesBytes;
constexpr uint32_t kDispatchPlanBytes=kDenseGlobalReady+32U;
// 完整入口的capacityRows是整个buffer的容量；独立入口使用每核容量。
struct ReceiverLaunchArgs {
    uint64_t recvBuffer,output,outputSegments,coreStatus;
    uint32_t capacityRows,rank,bs;
    uint64_t planWorkspace; // Host首次初始化整块为0；开头32 B保存已完成epoch。
};
static_assert(sizeof(ReceiverLaunchArgs)==56U,"EP32 receiver ABI");
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
__aicore__
#endif
constexpr uint32_t ReceiverSegmentRows(uint32_t bs) { return kServers*bs*ActiveTopology::maxHits; }
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
__aicore__
#endif
constexpr uint32_t DispatchSegmentRows(uint32_t bs) { return kRanks*bs*ActiveTopology::maxHits; }
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
__aicore__
#endif
inline uint64_t ReceiverSegmentBegin(const ReceiverLaunchArgs& a,uint32_t core) {
    return a.output+uint64_t(core)*a.capacityRows*kReceiverRowBytes;
}
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
__aicore__
#endif
inline uint32_t ReceiverPlanBytes(uint32_t /*bs*/) { return 32U; }
// 工作区以32 B已完成轮次开头，Host首次初始化为0。
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
__aicore__
#endif
inline uint64_t ReceiverEpochAddress(const ReceiverLaunchArgs& a) {
    return a.planWorkspace+ReceiverPlanBytes(a.bs)-32U;
}
}
#endif
