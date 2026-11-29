// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：EP32路由复制契约；Host建立每目标组独立QP，每组四卡按来源余数分摊入站路由。 */
#ifndef DEEPEP_UBX_NATIVE_ROUTE_SYNC_H
#define DEEPEP_UBX_NATIVE_ROUTE_SYNC_H
#include <deep_ep/impls/ep/ubx_native/topology.h>
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_NATIVE_ROUTE_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_NATIVE_ROUTE_INLINE inline
#endif
namespace deep_ep { namespace ubx_native {
constexpr uint32_t kRoutePeers=16U;
constexpr uint32_t kRouteGroupSize=4U;
constexpr uint32_t kRouteGroups=kRoutePeers/kRouteGroupSize;
constexpr uint32_t kRouteFlagBytes=32U;
// localBases 索引本机的 uint32_t 路由。remoteBases 按源 lane 索引本组卡的 uint16_t 跨机路由槽。
// 每个目标组持有独立路由MR。
// routeBytes是单个MR覆盖的有效路由区字节数。roundOffset是当前轮在该区内的偏移。
// qpView和remoteOffsets按目标组0..3索引。Host与kernel须配套编译。
struct RouteSyncArgs {
    uint64_t localBases,remoteBases,routeBytes;
    uint64_t qpView,roundOffset,remoteOffsets;
};
static_assert(sizeof(RouteSyncArgs)==48U,"EP32 replicated-route synchronization ABI");
DEEPEP_UBX_NATIVE_ROUTE_INLINE constexpr uint32_t LocalRouteBytes(uint32_t bs) { return bs*8U*4U; }
// 同机复制槽按源lane索引，目标写地址由Host预先计算。
struct LocalRouteCopyArgs {
    uint64_t targets, incoming;
};
constexpr uint32_t kLocalRouteFragmentBytes=512U, kLocalRouteFragmentDataBytes=480U;
DEEPEP_UBX_NATIVE_ROUTE_INLINE constexpr uint32_t LocalRouteFragmentCount(uint32_t bs) {
    return (LocalRouteBytes(bs)+kLocalRouteFragmentDataBytes-1U)/kLocalRouteFragmentDataBytes;
}
DEEPEP_UBX_NATIVE_ROUTE_INLINE constexpr uint32_t LocalRouteCopySlotBytes(uint32_t bs) {
    return LocalRouteFragmentCount(bs)*kLocalRouteFragmentBytes;
}
DEEPEP_UBX_NATIVE_ROUTE_INLINE constexpr uint32_t LocalRouteCopyBytes(uint32_t bs) {
    return kRoutePeers*LocalRouteCopySlotBytes(bs);
}
DEEPEP_UBX_NATIVE_ROUTE_INLINE constexpr uint32_t LocalRouteTailBytes(uint32_t bs) {
    return LocalRouteBytes(bs)-(LocalRouteFragmentCount(bs)-1U)*kLocalRouteFragmentDataBytes;
}
DEEPEP_UBX_NATIVE_ROUTE_INLINE uint32_t GlobalRouteBytes(uint32_t bs) { return 32U*LocalRouteBytes(bs); }
// 跨机正文使用 uint16_t 专家 ID，0xffff 表示无效项。
constexpr uint16_t kInvalidRdmaExpert = UINT16_MAX;
static_assert(kRanks*ActiveTopology::experts<=kInvalidRdmaExpert,"route expert ID width");
DEEPEP_UBX_NATIVE_ROUTE_INLINE constexpr uint32_t RdmaRouteBytes(uint32_t bs) { return bs*8U*sizeof(uint16_t); }
DEEPEP_UBX_NATIVE_ROUTE_INLINE constexpr uint32_t RouteFlagOffset(uint32_t bs) { return RdmaRouteBytes(bs); }
DEEPEP_UBX_NATIVE_ROUTE_INLINE constexpr uint32_t RouteSlotBytes(uint32_t bs) { return RouteFlagOffset(bs)+kRouteFlagBytes; }
DEEPEP_UBX_NATIVE_ROUTE_INLINE uint32_t RouteIncomingOffset(uint32_t bs) {
    return RouteSlotBytes(bs);
}
// 每个组的独立路由区每轮由一份正文及尾片、一个入站槽组成。
DEEPEP_UBX_NATIVE_ROUTE_INLINE uint32_t RouteRoundBytes(uint32_t bs) {
    return RouteIncomingOffset(bs)+RouteSlotBytes(bs);
}
}}
#undef DEEPEP_UBX_NATIVE_ROUTE_INLINE
#endif
