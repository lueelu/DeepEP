// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205.
// EP16 local route copies use one fragmented slot per source rank.
#ifndef DEEPEP_UBX_EP16_ROUTE_SYNC_H
#define DEEPEP_UBX_EP16_ROUTE_SYNC_H
#include "deep_ep/impls/ep/ubx_ep16/topology.h"
#if defined(__CCE_AICORE__) || defined(__CCE__) || defined(__NPU_ARCH__)
#define DEEPEP_UBX_EP16_ROUTE_INLINE __aicore__ inline
#else
#define DEEPEP_UBX_EP16_ROUTE_INLINE inline
#endif
namespace deep_ep::ubx_ep16 {
constexpr uint32_t kRoutePeers=16U;
DEEPEP_UBX_EP16_ROUTE_INLINE constexpr uint32_t LocalRouteBytes(uint32_t bs) { return bs*8U*4U; }
constexpr uint32_t kLocalRouteFragmentBytes=512U, kLocalRouteFragmentDataBytes=480U;
DEEPEP_UBX_EP16_ROUTE_INLINE constexpr uint32_t LocalRouteFragmentCount(uint32_t bs) {
    return (LocalRouteBytes(bs)+kLocalRouteFragmentDataBytes-1U)/kLocalRouteFragmentDataBytes;
}
DEEPEP_UBX_EP16_ROUTE_INLINE constexpr uint32_t LocalRouteCopySlotBytes(uint32_t bs) {
    return LocalRouteFragmentCount(bs)*kLocalRouteFragmentBytes;
}
DEEPEP_UBX_EP16_ROUTE_INLINE constexpr uint32_t LocalRouteCopyBytes(uint32_t bs) {
    return kRoutePeers*LocalRouteCopySlotBytes(bs);
}
DEEPEP_UBX_EP16_ROUTE_INLINE constexpr uint32_t LocalRouteTailBytes(uint32_t bs) {
    return LocalRouteBytes(bs)-(LocalRouteFragmentCount(bs)-1U)*kLocalRouteFragmentDataBytes;
}
}
#undef DEEPEP_UBX_EP16_ROUTE_INLINE
#endif
