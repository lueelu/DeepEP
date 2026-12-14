/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#ifndef DEEPEP_EP_GMM_FUSED_LARGE_EP_PROFILES_HPP
#define DEEPEP_EP_GMM_FUSED_LARGE_EP_PROFILES_HPP

#include <cstdint>

namespace deepep::ep_gmm_fused::LargeEpProfiles {

// BF16 Event finalists with two workspace slots. Keep the search keys in
// sync with _tiling.py. The reverse input row count is rank-local.
struct Profile {
    uint32_t worldSize;
    uint32_t k;
    uint32_t n;
    uint32_t m0;
    uint32_t stageRows;
    uint32_t localCopyTileRows;
    uint32_t commBlockM;  // Forward only.
};

constexpr Profile kForward[] = {
    {64, 3584, 3072, 128, 128, 4, 32},
    {64, 3584, 6144, 256, 256, 16, 128},
    {128, 3584, 3072, 128, 128, 2, 128},
    {128, 3584, 6144, 256, 256, 4, 32},
};
constexpr Profile kReverse[] = {
    {64, 3072, 3584, 128, 128, 4, 0},
    {64, 6144, 3584, 128, 128, 1, 0},
    {128, 3072, 3584, 128, 256, 4, 0},
    {128, 6144, 3584, 256, 256, 4, 0},
};

template <unsigned N>
constexpr const Profile* Find(const Profile (&profiles)[N], uint32_t worldSize, uint32_t ranksPerNode,
                              uint32_t expertNum, uint32_t k, uint32_t n, uint32_t columns, uint64_t dataBytes)
{
    if (ranksPerNode != 8 || expertNum != 896) {
        return nullptr;
    }
    for (const auto& p : profiles) {
        if (p.worldSize == worldSize && p.k == k && p.n == n &&
            2ULL * p.stageRows * worldSize * columns * sizeof(uint16_t) <= dataBytes) {
            return &p;
        }
    }
    return nullptr;
}

}  // namespace deepep::ep_gmm_fused::LargeEpProfiles
#endif
