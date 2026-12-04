// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205.
// EP16 local payload constants; no RDMA packet or queue layout is imported.
#pragma once
#include <deep_ep/impls/ep/ubx_ep16/topology.h>
namespace deep_ep::ubx_ep16 {
constexpr uint32_t kServers=ActiveTopology::servers, kRanksPerServer=16U;
constexpr uint32_t kExpertsPerRank=ActiveTopology::experts, kTopK=8U, kMaxBs=128U;
constexpr uint32_t kHiddenBytes=3584U, kScaleBytes=112U, kWeightBytes=32U, kFlagBytes=32U;
constexpr uint32_t kScalePaddingBytes=16U, kPaddedScaleBytes=kScaleBytes+kScalePaddingBytes;
constexpr uint32_t kFragmentBytes=512U, kFragmentPayloadBytes=480U, kFragments=8U;
constexpr uint32_t kZeroPaddingBytes=96U;
constexpr uint32_t kWeightOffset=kHiddenBytes+kPaddedScaleBytes;
constexpr uint32_t kPayloadBytes=kWeightOffset+kWeightBytes;
constexpr uint32_t kFlagOffset=kFragments*kFragmentBytes-kFlagBytes;
constexpr uint32_t kSlotBytes=kFragments*kFragmentBytes;
}
