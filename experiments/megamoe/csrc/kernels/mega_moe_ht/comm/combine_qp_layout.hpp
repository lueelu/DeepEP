// Adapted from DeepGEMM-Ascend-public 2b14c07. Copyright (c) 2026 DeepSeek. MIT, see LICENSE.
#pragma once

#include "../common.hpp"

namespace deepep_ht::urma {

constexpr uint32_t kCombineNumLanes = 2;

__aicore__ constexpr uint32_t combine_num_lanes(uint32_t num_ranks) {
    return num_ranks == 32 or num_ranks == 64 ? kCombineNumLanes : 1;
}

// Lane 1 uses the 2-port endpoint; lane 0 uses the 6-port endpoint.
__aicore__ constexpr uint32_t combine_lane(uint32_t core, uint32_t rank, uint32_t num_ranks) {
    return combine_num_lanes(num_ranks) == kCombineNumLanes and core % 4 == rank % 4 ? 1 : 0;
}

// Every lane retains the original [owner SQs][peer-rank channels] layout.
__aicore__ constexpr uint32_t combine_lane_table_offset(uint32_t lane, uint32_t num_owners, uint32_t num_ranks) {
    return lane * (num_owners + num_ranks);
}

} // namespace deepep_ht::urma
