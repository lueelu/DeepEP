// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：Host与设备共同使用的固定EP32拓扑，两台server各16个rank。 */
#ifndef DEEPEP_UBX_NATIVE_TOPOLOGY_H
#define DEEPEP_UBX_NATIVE_TOPOLOGY_H
#include <cstdint>
namespace deep_ep { namespace ubx_native {
struct ActiveTopology {
    static constexpr uint32_t ranks=32U, servers=2U, experts=12U;
    static constexpr uint32_t remoteGroups=1U, sendersPerGroup=16U;
    static constexpr uint32_t maxHits=8U, prefixWidth=16U;
};
constexpr uint32_t kRanks=ActiveTopology::ranks;
}}
#endif
