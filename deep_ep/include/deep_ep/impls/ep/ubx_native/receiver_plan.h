// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：阶段四接收ABI、独立专家任务、4096 B自描述输出与分时UB分区；地址与容量由Host预分配。 */
#ifndef DEEPEP_UBX_NATIVE_RECEIVER_PLAN_H
#define DEEPEP_UBX_NATIVE_RECEIVER_PLAN_H
#include <deep_ep/impls/ep/ubx_native/local_sender_plan.h>
namespace deep_ep { namespace ubx_native {
constexpr uint32_t kReceiverCores=16U, kReceiverSlots=16U;
constexpr uint32_t kDispatchOutputSegments=1U;
// 生产/打点共用槽数：248 KiB可用UB先扣除56 KiB事件、288 B轮次模板和352 B参数快照。
// 真实类型大小及事件容量在完整入口static_assert中再次核对，防止预算与封套漂移。
constexpr uint32_t kReceiverWorkspaceBudget=(248U-56U)*1024U-288U-352U;
// 目录仅由本核UB中的Vector/Scalar访问，四个uint32字段紧排为16 B，无逐条MTE对齐空洞。
constexpr uint32_t kReceiverRecordWords=4U, kReceiverRecordBytes=16U, kReceiverRecordShift=4U;
// 每4槽连续搬出，短批也独占整组，避免下一组跨越UB环尾；身份追加在原payload之后。
constexpr uint32_t kReceiverBatchRows=4U, kReceiverGroups=kReceiverSlots/kReceiverBatchRows;
// 输入通知按实际token数轮转；短批仍只消费实际行数对应的事件。
constexpr uint32_t kReceiverLoadChannels=8U;
constexpr uint32_t kReceiverIdentityOffset=3744U, kReceiverIdentityBytes=16U;
constexpr uint32_t kReceiverRowBytes=4096U, kReceiverSampleCopies=32U;
// 两级比较依次需要256 B mask、1024 B展开字、32 B二次mask和128 B采样结果。
constexpr uint32_t kReceiverSamplingScratchBytes=256U+1024U+32U+kReceiverSampleCopies*4U;
// 按本次BS的两源最坏任务数分配四张表和目录；不再按BS128固定预留。
// 元数据按需分配，payload固定16个4096 B流水槽；两源路由先分时使用payload区。
struct ReceiverUbLayout {
    uint32_t capacity,metadataBytes,tokenSlots,pending,nextPending,ready,state,flags,mask,flagWords,flagMask,copyReady;
    uint32_t directory,control,bytes;
    // 规划临时区与payload flag采样区分时复用；目录完成后才开始采样payload。
    uint32_t work,slots;
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
    __aicore__
#endif
    constexpr explicit ReceiverUbLayout(uint32_t bs,uint32_t sources=kServers)
        : capacity(sources*bs*ActiveTopology::maxHits),
          metadataBytes(capacity*(4U*4U+kReceiverRecordBytes)+kReceiverSampleCopies*256U+kReceiverSamplingScratchBytes+32U),
          tokenSlots(kReceiverSlots),pending(tokenSlots*kSlotBytes),
          nextPending(pending+capacity*4U),ready(nextPending+capacity*4U),state(ready+capacity*4U),
          flags(state+capacity*4U),mask(flags+kReceiverSampleCopies*256U),
          flagWords(mask+256U),flagMask(flagWords+1024U),copyReady(flagMask+32U),
          directory(copyReady+kReceiverSampleCopies*4U),control(directory+capacity*kReceiverRecordBytes),bytes(control+32U),
          work(flags),
          slots(work+kServers*ActiveTopology::prefixWidth*4U) {}
};
// 最大值只用于编译期预算和CPU测试容量；设备InitBuffer使用当前BS的layout.bytes。
constexpr uint32_t kReceiverWorkspaceBytes=ReceiverUbLayout(kMaxBs).bytes;
constexpr uint32_t kReceiverMaxSlots=ReceiverUbLayout(32U).tokenSlots;
static_assert(ReceiverUbLayout(32U).bytes<=kReceiverWorkspaceBudget &&
    ReceiverUbLayout(64U).bytes<=kReceiverWorkspaceBudget &&
    ReceiverUbLayout(128U).bytes<=kReceiverWorkspaceBudget,"receiver workspace budget");
static_assert(kServers*kMaxBs*kTopK*4U<=ReceiverUbLayout(kMaxBs).pending,"paired routes before payload reuse");
static_assert(ReceiverUbLayout(kMaxBs).slots+kMaxBs*kTopK*4U<=ReceiverUbLayout(kMaxBs).mask,"planning/flag scratch reuse bounds");
static_assert(kServers*kMaxBs*ActiveTopology::maxHits/8U<=256U,"maximum pending comparison mask bounds");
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
    uint32_t expertPrefix[kExpertsPerRank+1U],reserved[7];
};
static_assert(sizeof(DispatchOutputSegment)==96U,"dense output descriptor");
constexpr uint32_t kDenseStatsStride=16U;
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
}}
#endif
