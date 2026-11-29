// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：测试专用打点ABI与默认空记录器；生产入口使用空记录器，不读取硬件计数器。 */
#ifndef DEEPEP_UBX_NATIVE_SENDER_PROFILE_H
#define DEEPEP_UBX_NATIVE_SENDER_PROFILE_H
#include <stdint.h>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_NATIVE_PROFILE_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_NATIVE_PROFILE_INLINE inline
#endif
namespace deep_ep { namespace ubx_native {
// 本地Generate记录向量任务规划；TaskRead记录完整路由/peer表，BatchRead及PayloadIssue为分批累计。
// 保留原字段编号，历史任务表版捕获仍按旧语义解析。
enum ProfileStage : uint32_t {
    ProfileGenerate, ProfilePublish, ProfileReady, ProfileTaskRead,
    ProfileBatchRead, ProfilePayloadIssue, ProfilePayloadWait,
    ProfileFlagIssue, ProfileFlagWait, ProfileSge, ProfileWqe, ProfileCqe,
    ProfileReadyClear, ProfileFirstFlag, ProfileStageCount
};
// 本地路径的真实时间边界：路由开始/完成、UB准备完成、指令下发完成。
enum ProfilePoint : uint32_t {
    ProfileLocalBegin, ProfileLocalRoutesEnd, ProfileLocalPrepared, ProfileLocalIssued, ProfilePointCount
};
// 测试事件存UB，不在发送循环中写GM；字段按event/token/route/fragment打包，便于逐任务还原。
namespace profile {
constexpr uint32_t kEventCapacity = 4736U, kEventBytes = 16U;
static_assert(kEventCapacity >= 16U * 8U * (4U + 8U * 4U) + 2U, "BS128/8-core local detail capacity");
enum Event : uint32_t {
    CoreBegin = 1, CoreEnd = 2, RouteBegin = 10, RouteEnd = 11,
    PlanBegin = 12, PlanEnd = 13, PrepareBegin = 32, PrepareEnd = 33,
    SubmitBegin = 34, SubmitEnd = 35, WaitBegin = 38, WaitEnd = 39,
    LocalPlanBegin = 60, LocalPlanEnd = 61,
    LocalPayloadBegin = 62, LocalPayloadEnd = 63,
    LocalIssueBegin = 64, LocalIssueEnd = 65,
    LocalRouteBegin = 200, LocalRouteEnd = 201,
    LocalAddressBegin = 202, LocalAddressEnd = 203,
    LocalSyncBegin = 204, LocalSyncEnd = 205,
    LocalCopyBegin = 206, LocalCopyEnd = 207,
    RoundSyncBegin = 1000, RoundSyncEnd = 1001,
    ReuseBegin = 1002, ReuseEnd = 1003,
    WatchBegin = 1004, WatchEnd = 1005,
    // 接收规划的分段事件始终保留；不使用200..999逐token detail过滤区间。
    ReceiverPlanSetupBegin = 1100, ReceiverPlanSetupEnd = 1101,
    ReceiverRouteReadBegin = 1102, ReceiverRouteReadEnd = 1103,
    ReceiverEncodeBegin = 1104, ReceiverEncodeEnd = 1105,
    ReceiverLocalPrefixBegin = 1106, ReceiverLocalPrefixEnd = 1107,
    ReceiverDirectoryBuildBegin = 1108, ReceiverDirectoryBuildEnd = 1109,
    ReceiverPublishBegin = 1110, ReceiverPublishEnd = 1111,
    ReceiverReadyPublishBegin = 1112, ReceiverReadyPublishEnd = 1113,
    ReceiverReadyWaitBegin = 1114, ReceiverReadyWaitEnd = 1115,
    ReceiverStatsReadBegin = 1116, ReceiverStatsReadEnd = 1117,
    ReceiverStatsPrefixBegin = 1118, ReceiverStatsPrefixEnd = 1119,
    ReceiverDirectoryExchangeBegin = 1120, ReceiverDirectoryExchangeEnd = 1121,
    ReceiverDirectoryReadBegin = 1122, ReceiverDirectoryReadEnd = 1123,
    ReceiverRowAdjustBegin = 1124, ReceiverRowAdjustEnd = 1125,
    ReceiverStateInitBegin = 1126, ReceiverStateInitEnd = 1127,
    ReceiverClearZeroBegin = 1128, ReceiverClearZeroEnd = 1129,
    ReceiverClearIssueBegin = 1130, ReceiverClearIssueEnd = 1131,
    ReceiverClearDrainBegin = 1132, ReceiverClearDrainEnd = 1133,
    // 接收就绪是本核观察到完整Flag的时刻；搬入/输出均记录Scalar下发，最终WaitEnd才确认排空。
    ReceiverFirstDataReady = 1140, ReceiverLoadIssued = 1141, ReceiverPayloadsIssued = 1142,
    ReceiverMovePlanBegin = 1144, ReceiverMovePlanEnd = 1145,
    // QP预取嵌入planning；Finish包括剩余MTE2等待、状态校验及pending恢复，不是纯网络等待。
    QpPrefetchBegin = 1230, QpPrefetchEnd = 1231,
    QpRestoreFinishBegin = 1232, QpRestoreFinishEnd = 1233,
    // 直发/relay的send_issue内部诊断；完整入口保留，生产空记录器不下发打点指令。
    SendAddressWaitBegin = 1300, SendAddressWaitEnd = 1301,
    SendDependencyBegin = 1302, SendDependencyEnd = 1303,
    SendFragmentsBegin = 1304, SendFragmentsEnd = 1305,
    SendFragmentAddressBegin = 1306, SendFragmentAddressEnd = 1307,
    SendMte3Begin = 1308, SendMte3End = 1309,
    SendDescriptorBegin = 1310, SendDescriptorEnd = 1311,
    // 整槽提交使用独立事件号，导出器可同时解释历史512 B与当前4096 B搬运。
    SendTokenMte3Begin = 1312, SendTokenMte3End = 1313,
    // 8槽流水的轮末Scalar MTE3_S确认；独立编号避免把历史relay复用事件当作排空。
    PayloadDrainBegin = 1314, PayloadDrainEnd = 1315,
    // 中转watch诊断：Scalar下发与V_S真实等待分别记录，不新增消费者流水汇合。
    RelayWatchArmBegin = 1400, RelayWatchArmEnd = 1401,
    RelayWatchActiveBegin = 1402, RelayWatchActiveEnd = 1403,
    RelayWatchActiveWaitBegin = 1404, RelayWatchActiveWaitEnd = 1405,
    RelayWatchSlotsBegin = 1406, RelayWatchSlotsEnd = 1407,
    RelayWatchSampleSetupBegin = 1408, RelayWatchSampleSetupEnd = 1409,
    RelayWatchSampleBegin = 1410, RelayWatchSampleEnd = 1411,
    RelayWatchFilterBegin = 1412, RelayWatchFilterEnd = 1413,
    RelayWatchReadyWaitBegin = 1414, RelayWatchReadyWaitEnd = 1415,
    RelayWatchLoadBatchBegin = 1416, RelayWatchLoadBatchEnd = 1417,
    RelayWatchForwardBatchBegin = 1418, RelayWatchForwardBatchEnd = 1419,
    RelayWatchTaskReadBegin = 1420, RelayWatchTaskReadEnd = 1421,
    RelayWatchHandoffBegin = 1422, RelayWatchHandoffEnd = 1423,
    RelayWatchRecordBegin = 1424, RelayWatchRecordEnd = 1425,
    // 路由同步只在末轮记录；观察时刻均来自Scalar，不推断NIC实际写入时刻。
    RouteSyncBegin = 1500, RouteSyncEnd = 1501,
    RouteLocalPrefetchBegin = 1502, RouteLocalPrefetchIssued = 1503,
    RouteLocalPrefetchConfirmed = 1504,
    RoutePeerFlagWaitBegin = 1506, RoutePeerFlagWaitEnd = 1507,
    RoutePeerFlagObserved = 1508,
    RouteNotifyBegin = 1510, RouteNotifyEnd = 1511,
    RouteNotifyWaitBegin = 1512, RouteNotifyWaitEnd = 1513,
    RouteAllPeersReady = 1514,
    RouteRemoteLoadBegin = 1516, RouteRemoteLoadEnd = 1517,
    RouteSendBegin = 1518, RouteSendEnd = 1519,
    // 末轮接收规划同步：本核计数完成到输出起点可用；前缀/尾发布事件仅解码历史trace。
    ReceiverInfoSyncBegin = 1520, ReceiverInfoSyncEnd = 1521,
    ReceiverPrefixPublishBegin = 1522, ReceiverPrefixPublishEnd = 1523,
    // 尾位置数据完成后才发布本轮ready；新事件号不改变历史前缀trace语义。
    ReceiverTailPublishBegin = 1524, ReceiverTailPublishEnd = 1525,
    // 历史计数发布/读取事件保持编号，仅供旧trace解码；当前独立段不产生。
    ReceiverCountPublishBegin = 1526, ReceiverCountPublishEnd = 1527,
    ReceiverCountReadBegin = 1528, ReceiverCountReadEnd = 1529,
    // 本核payload排空后发布首尾地址，窗口包含描述符MTE3完成等待。
    ReceiverSegmentPublishBegin = 1530, ReceiverSegmentPublishEnd = 1531,
    LocalRoutePublishBegin = 1540, LocalRoutePublishEnd = 1541,
    LocalRouteReceiveBegin = 1542, LocalRouteReceiveEnd = 1543,
    ReceiverDrainBegin = 1544, ReceiverDrainEnd = 1545,
    LocalSenderDrainBegin = 1546, LocalSenderDrainEnd = 1547
};
}
struct alignas(32) SenderProfileRecord {
    uint64_t start, end, status, active;
    uint64_t ticks[ProfileStageCount];
    uint64_t points[ProfilePointCount];
    uint64_t eventCount, eventDropped;
};
static_assert(sizeof(SenderProfileRecord) == 192U, "profile record ABI");
struct NoSenderProfile {
    template <class Event> DEEPEP_UBX_NATIVE_PROFILE_INLINE void Mark(Event, uint32_t = 0U, uint32_t = 0U, uint32_t = 0U) const {}
    template <class Event> DEEPEP_UBX_NATIVE_PROFILE_INLINE void MarkAt(uint64_t, Event, uint32_t = 0U, uint32_t = 0U, uint32_t = 0U) const {}
    DEEPEP_UBX_NATIVE_PROFILE_INLINE uint64_t Now() const { return 0U; }
    DEEPEP_UBX_NATIVE_PROFILE_INLINE void Add(ProfileStage, uint64_t) const {}
    DEEPEP_UBX_NATIVE_PROFILE_INLINE void First(ProfileStage) const {}
    DEEPEP_UBX_NATIVE_PROFILE_INLINE void Point(ProfilePoint, uint64_t) const {}
};
}}
#undef DEEPEP_UBX_NATIVE_PROFILE_INLINE
#endif
