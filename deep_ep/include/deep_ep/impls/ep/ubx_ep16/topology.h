// Adapted from LingquLab/TileXR f9efd4f05974ec3c86724f263d32ca4d1f979205.
#pragma once
#include <cstdint>
namespace deep_ep::ubx_ep16 {
struct ActiveTopology {
    static constexpr uint32_t ranks=16U, servers=1U, experts=24U;
    static constexpr uint32_t maxHits=8U, prefixWidth=32U;
};
constexpr uint32_t kRanks=ActiveTopology::ranks;
}
