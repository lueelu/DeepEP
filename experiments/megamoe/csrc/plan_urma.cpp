// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#include "plan_urma.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include <acl/acl.h>
#include "check.hpp"
#include "jit/mega_moe_jit.hpp"
#include "shmem.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "tiling/platform/platform_ascendc.h"
#include "urma_dual_path.hpp"
#include "kernels/mega_moe_urma/common/mega_moe_route_plan.hpp"

namespace deepep::megamoe {
namespace {

using MegaMoeUrma::Config;
constexpr uint64_t kAlignment = 512;

constexpr uint64_t Align(uint64_t bytes, uint64_t alignment = kAlignment)
{
    return (bytes + alignment - 1U) / alignment * alignment;
}

uint64_t Address(const torch::Tensor& tensor)
{
    return reinterpret_cast<uint64_t>(tensor.data_ptr());
}

enum class AutoToggle : int { Off = 0, On = 1, Auto = 2 };

AutoToggle ParseAutoToggleEnv(const char* name, AutoToggle default_val)
{
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') return default_val;
    if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "off") == 0 || std::strcmp(raw, "OFF") == 0) {
        return AutoToggle::Off;
    }
    if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "on") == 0 || std::strcmp(raw, "ON") == 0) {
        return AutoToggle::On;
    }
    if (std::strcmp(raw, "auto") == 0 || std::strcmp(raw, "AUTO") == 0) {
        return AutoToggle::Auto;
    }
    TORCH_CHECK(false, name, " must be 0, 1, or auto; got '", raw, "'");
}

int64_t ParsePositiveIntEnv(const char* name, int64_t default_val)
{
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') return default_val;
    char* end = nullptr;
    const long long val = std::strtoll(raw, &end, 10);
    TORCH_CHECK(end != raw && *end == '\0' && val > 0, name, " must be a positive integer; got '", raw, "'");
    return static_cast<int64_t>(val);
}

uint32_t ResolveZeroPackMode(int64_t bs, int64_t topk, bool use_direct_urma)
{
    if (!use_direct_urma) return 0U;
    const AutoToggle toggle = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_ZERO_PACK", AutoToggle::Auto);
    const char* raw_max_bs = std::getenv("DEEPEP_MEGAMOE_URMA_ZERO_PACK_MAX_BS");
    const bool within_budget = (raw_max_bs != nullptr && *raw_max_bs != '\0')
                                   ? (bs <= ParsePositiveIntEnv("DEEPEP_MEGAMOE_URMA_ZERO_PACK_MAX_BS", 2048))
                                   : (bs * topk <= 12288);
    const bool enable = (toggle == AutoToggle::On) || (toggle == AutoToggle::Auto && within_budget);
    if (!enable) return 0U;
    const AutoToggle multi_sge = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_SCALE_MULTI_SGE", AutoToggle::Off);
    return (multi_sge == AutoToggle::On) ? 2U : 1U;
}

uint32_t ResolveZeroReorderMode(int64_t bs, int64_t topk, bool use_direct_urma)
{
    if (!use_direct_urma) return 0U;
    const AutoToggle toggle = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_ZERO_REORDER", AutoToggle::Auto);
    const char* raw_max_bs = std::getenv("DEEPEP_MEGAMOE_URMA_ZERO_REORDER_MAX_BS");
    const bool within_budget = (raw_max_bs != nullptr && *raw_max_bs != '\0')
                                   ? (bs <= ParsePositiveIntEnv("DEEPEP_MEGAMOE_URMA_ZERO_REORDER_MAX_BS", 2048))
                                   : (bs * topk <= 12288);
    const bool enable = (toggle == AutoToggle::On) || (toggle == AutoToggle::Auto && within_budget);
    return enable ? 1U : 0U;
}

bool ZeroReorderPossible(bool use_direct_urma)
{
    if (!use_direct_urma) return false;
    return ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_ZERO_REORDER", AutoToggle::Auto) != AutoToggle::Off;
}

uint32_t ResolveZeroPackFlags()
{
    const char* raw = std::getenv("DEEPEP_MEGAMOE_URMA_ZERO_PACK_FLAGS");
    uint32_t flags = 0U;
    if (raw == nullptr || *raw == '\0') {
        // Default: MTE3 tiny payloads (<= 128 KiB/QP). On FullMesh (CLOS=0, 1 QP/peer),
        // 64-thread SIMT 64B WQEs + local gathered xScale WQE strictly beat scalar Multi-SGE
        // and blocking remote MTE3 xScale across BS=128..1024; CLOS=1 (4 QPs/peer) retains
        // Multi-SGE + direct MTE3 xScale unless overridden via env.
        constexpr uint32_t kDefaultMteMaxUnits64k = 2U;  // 128 KiB per QP slice
        bool use_clos = false;
        try {
            use_clos = UseClosDirectUrma();
        } catch (...) {
            use_clos = false;
        }
        flags = MegaMoeUrma::kZeroPackFlagRelaxSharedHead | MegaMoeUrma::kZeroPackFlagSmallBsDualQp |
                MegaMoeUrma::kZeroPackFlagWave12 | MegaMoeUrma::kZeroPackFlagContiguousWave |
                MegaMoeUrma::kZeroPackFlagDeferSharedFix |
                (kDefaultMteMaxUnits64k << MegaMoeUrma::kZeroPackMteMaxShift);
        if (use_clos) {
            flags |= MegaMoeUrma::kZeroPackFlagMultiSgeToken | MegaMoeUrma::kZeroPackFlagMteScale;
        } else {
            flags |= MegaMoeUrma::kZeroPackFlagDispatch2CvDb;
        }
    } else {
        char* end = nullptr;
        const unsigned long val = std::strtoul(raw, &end, 0);
        TORCH_CHECK(end != raw && *end == '\0', "DEEPEP_MEGAMOE_URMA_ZERO_PACK_FLAGS must be an integer; got '", raw,
                    "'");
        flags = static_cast<uint32_t>(val);
    }
    const AutoToggle msge_tok = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_MULTI_SGE_TOKEN", AutoToggle::Auto);
    if (msge_tok == AutoToggle::Off) {
        flags &= ~MegaMoeUrma::kZeroPackFlagMultiSgeToken;
    } else if (msge_tok == AutoToggle::On) {
        flags |= MegaMoeUrma::kZeroPackFlagMultiSgeToken;
    }
    const AutoToggle mte_scale = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_MTE_SCALE", AutoToggle::Auto);
    if (mte_scale == AutoToggle::Off) {
        flags &= ~MegaMoeUrma::kZeroPackFlagMteScale;
    } else if (mte_scale == AutoToggle::On) {
        flags |= MegaMoeUrma::kZeroPackFlagMteScale;
    }
    const AutoToggle mte_mesh = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_MTE_MESH_QP", AutoToggle::Auto);
    if (mte_mesh == AutoToggle::Off) {
        flags &= ~MegaMoeUrma::kZeroPackFlagMteMeshQp;
    } else if (mte_mesh == AutoToggle::On) {
        flags |= MegaMoeUrma::kZeroPackFlagMteMeshQp;
    }
    const AutoToggle wide_gmm2 = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_WIDE_GMM2", AutoToggle::Auto);
    if (wide_gmm2 == AutoToggle::Off) {
        flags &= ~MegaMoeUrma::kZeroPackFlagWideGmm2;
    } else if (wide_gmm2 == AutoToggle::On) {
        flags |= MegaMoeUrma::kZeroPackFlagWideGmm2;
    }
    const AutoToggle no_late_prered = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_NO_LATE_PREREDUCE", AutoToggle::Auto);
    if (no_late_prered == AutoToggle::Off) {
        flags &= ~MegaMoeUrma::kZeroPackFlagNoLatePreReduce;
    } else if (no_late_prered == AutoToggle::On) {
        flags |= MegaMoeUrma::kZeroPackFlagNoLatePreReduce;
    }
    const AutoToggle defer_sh_fix = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_DEFER_SHARED_FIX", AutoToggle::Auto);
    if (defer_sh_fix == AutoToggle::Off) {
        flags &= ~MegaMoeUrma::kZeroPackFlagDeferSharedFix;
    } else if (defer_sh_fix == AutoToggle::On) {
        flags |= MegaMoeUrma::kZeroPackFlagDeferSharedFix;
    }
    const AutoToggle disp_2cv = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_DISP_2CV_DB", AutoToggle::Auto);
    if (disp_2cv == AutoToggle::Off) {
        flags &= ~MegaMoeUrma::kZeroPackFlagDispatch2CvDb;
    } else if (disp_2cv == AutoToggle::On) {
        flags |= MegaMoeUrma::kZeroPackFlagDispatch2CvDb;
    }
    const AutoToggle comb_128 = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_COMBINE_128", AutoToggle::Auto);
    if (comb_128 == AutoToggle::Off) {
        flags &= ~MegaMoeUrma::kZeroPackFlagCombine128;
    } else if (comb_128 == AutoToggle::On) {
        flags |= MegaMoeUrma::kZeroPackFlagCombine128;
    }
    if (const char* raw_wg = std::getenv("DEEPEP_MEGAMOE_URMA_WAVE_GROUPS"); raw_wg != nullptr && *raw_wg != '\0') {
        const int64_t wg = ParsePositiveIntEnv("DEEPEP_MEGAMOE_URMA_WAVE_GROUPS", 8);
        TORCH_CHECK(wg >= 1 && wg <= static_cast<int64_t>(MegaMoeUrma::kZeroPackWaveMask),
                    "DEEPEP_MEGAMOE_URMA_WAVE_GROUPS must be in [1, 31]; got ", wg);
        flags = (flags & ~(MegaMoeUrma::kZeroPackWaveMask << MegaMoeUrma::kZeroPackWaveShift)) |
                (static_cast<uint32_t>(wg) << MegaMoeUrma::kZeroPackWaveShift);
    }
    if (const char* raw_mte_kb = std::getenv("DEEPEP_MEGAMOE_URMA_MTE_MAX_KB");
        raw_mte_kb != nullptr && *raw_mte_kb != '\0') {
        char* end = nullptr;
        const long kb = std::strtol(raw_mte_kb, &end, 10);
        TORCH_CHECK(end != raw_mte_kb && *end == '\0' && kb >= 0,
                    "DEEPEP_MEGAMOE_URMA_MTE_MAX_KB must be a non-negative integer; got '", raw_mte_kb, "'");
        const uint32_t units =
            (kb == 0) ? 0U : static_cast<uint32_t>(std::min<long>((kb + 63L) / 64L, MegaMoeUrma::kZeroPackMteMaxMask));
        flags = (flags & ~(MegaMoeUrma::kZeroPackMteMaxMask << MegaMoeUrma::kZeroPackMteMaxShift)) |
                (units << MegaMoeUrma::kZeroPackMteMaxShift);
    }
    return flags;
}

uint32_t SelectCv(int64_t world, int64_t max_tokens, bool variable_token_counts)
{
    if (world == 16) {
        if (variable_token_counts) return 128U;
        return max_tokens <= 2560 ? 128U : 256U;
    }
    const AutoToggle zp = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_ZERO_PACK", AutoToggle::Auto);
    const AutoToggle zr = ParseAutoToggleEnv("DEEPEP_MEGAMOE_URMA_ZERO_REORDER", AutoToggle::Auto);
    const bool small_bs_opt = (zp != AutoToggle::Off) || (zr != AutoToggle::Off);
    if (small_bs_opt && max_tokens <= 1024) {
        const int64_t small_cv = ParsePositiveIntEnv("DEEPEP_MEGAMOE_URMA_SMALL_BS_CV", 128);
        TORCH_CHECK(small_cv == 128 || small_cv == 256,
                    "DEEPEP_MEGAMOE_URMA_SMALL_BS_CV must be 128 or 256; got ", small_cv);
        return static_cast<uint32_t>(small_cv);
    }
    return 256U;
}

Config UrmaLayout(int64_t world, int64_t max_tokens, int64_t topk, int64_t hidden, int64_t max_recv_rows,
                  int64_t cv_rows, uint32_t topk_weights_type)
{
    TORCH_CHECK((world == 4 || world == 8 || world == 16) && max_tokens > 0 &&
                    max_tokens <= MegaMoeUrma::kMaxTokensPerRank && topk >= 1 && topk <= 8 && hidden >= 256 &&
                    hidden <= 8192 && hidden % 256 == 0,
                "MegaMoE URMA requires EP4/EP8/EP16, H256..8192 aligned256, K1..8 and max_tokens in [1,16384]");
    TORCH_CHECK(max_recv_rows == world * max_tokens * topk,
                "Device routing requires worst-case receive capacity world*max_tokens*topk");
    Config config{};
    config.world = static_cast<uint32_t>(world);
    config.hidden = static_cast<uint32_t>(hidden);
    config.topk = static_cast<uint32_t>(topk);
    config.cvRows = static_cast<uint32_t>(cv_rows);
    config.topkWeightsType = topk_weights_type;
    config.dispatchScaleStride = topk_weights_type ? AlignUp<uint32_t>(static_cast<uint32_t>(hidden / 32), 32U) + 32U
                                                   : static_cast<uint32_t>(hidden / 32);
    config.maxPeerChunks = static_cast<uint32_t>((max_tokens * topk + cv_rows - 1) / cv_rows);
    config.sourceRowCapacity = static_cast<uint64_t>(max_tokens) * topk;
    config.receiveXOffset = 0;
    config.receiveScaleOffset = Align(static_cast<uint64_t>(max_recv_rows) * hidden);
    config.returnYOffset =
        Align(config.receiveScaleOffset + static_cast<uint64_t>(max_recv_rows) * config.dispatchScaleStride);
    config.dispatchReadyOffset = Align(config.returnYOffset + static_cast<uint64_t>(max_tokens) * topk * hidden * 2);
    config.combineReadyOffset =
        Align(config.dispatchReadyOffset +
              static_cast<uint64_t>(world) * ((max_tokens * topk + 127) / 128) * MegaMoeUrma::kFlagBytes);
    config.barrierOffset =
        Align(config.combineReadyOffset +
              static_cast<uint64_t>(world) * ((max_tokens * topk + 127) / 128) * MegaMoeUrma::kFlagBytes);
    config.routeInboxOffset = Align(config.barrierOffset + 4ULL * world * MegaMoeUrma::kFlagBytes);
    config.routeEntryOffset = Align(config.routeInboxOffset + world * MegaMoeUrma::kRouteMailboxBytes);
    config.routeReadyOffset = config.routeEntryOffset + world * MegaMoeUrma::kFlagBytes;
    config.epochOffset = config.routeReadyOffset + world * MegaMoeUrma::kFlagBytes;
    // Reserve 3 persistent local slots in URMA symmetric memory:
    //   +0: device-side monotonic epoch (uint64_t)
    //   +1: decoupledBf16 AIV route sync1 (int32_t, isolated from MTE shared workspace)
    //   +2: decoupledBf16 AIV route sync2 (int32_t, isolated from MTE shared workspace)
    config.symmetricBytes = Align(config.epochOffset + 3ULL * MegaMoeUrma::kFlagBytes, 2ULL << 20);
    return config;
}

uint64_t BuildUrmaWorkspaceLayout(MegaMoeUrma::Arguments& args, uint64_t& shared_bf16_x_addr, uint64_t base,
                                  int64_t world, int64_t rank, int64_t intermediate, int64_t topk, int64_t max_tokens,
                                  int64_t hidden, int64_t shared_experts, int64_t shared_intermediate,
                                  int64_t local_experts, uint32_t topk_weights_type, const PlatformInfo& platform,
                                  bool use_direct_urma)
{
    // Reserve packReady capacity for cv=128 so small-BS cvRows=128 never overflows packReady.
    const int64_t workspace_cv = 128;
    const int64_t max_recv_rows = world * max_tokens * topk;
    const int64_t num_experts = world * local_experts;
    const Config layout = UrmaLayout(world, max_tokens, topk, hidden, max_recv_rows, workspace_cv, topk_weights_type);
    const uint64_t expanded_rows = static_cast<uint64_t>(max_tokens) * topk;
    const uint64_t groups = MegaMoeUrma::RouteGroupCapacity(max_recv_rows, static_cast<uint32_t>(local_experts));
    constexpr uint32_t kActRingGroups = 64U;
    constexpr uint32_t kGmm2RingCvs = 16U;
    const bool use_act_ring =
        static_cast<uint64_t>(max_recv_rows) > static_cast<uint64_t>(kActRingGroups) * MegaMoeUrma::kComputeTileM;
    const bool use_gmm2_ring =
        use_direct_urma && (world > 1) &&
        (static_cast<uint64_t>(max_recv_rows) > static_cast<uint64_t>(world - 1) * kGmm2RingCvs * 256ULL);
    args.activationRingGroups = use_act_ring ? kActRingGroups : 0U;
    args.gmm2RingCvs = use_gmm2_ring ? kGmm2RingCvs : 0U;
    const uint64_t act_rows = use_act_ring ? (static_cast<uint64_t>(kActRingGroups) * MegaMoeUrma::kComputeTileM)
                                           : static_cast<uint64_t>(max_recv_rows);
    const uint64_t chunks = static_cast<uint64_t>(world) * layout.maxPeerChunks;
    // Zero-Reorder writes expert-major contiguous rows into gmm2Output[0..receiveRows),
    // so never alias metadata inside gmm2Output's self-hole when Zero-Reorder is possible.
    const bool zero_reorder_possible = ZeroReorderPossible(use_direct_urma);
    const uint64_t hole_bytes =
        (!use_gmm2_ring && !zero_reorder_possible) ? (expanded_rows * static_cast<uint64_t>(hidden) * 2ULL) : 0ULL;
    const uint64_t gmm2_capacity_rows =
        use_gmm2_ring ? (static_cast<uint64_t>(world - 1) * kGmm2RingCvs * 256ULL)
                      : static_cast<uint64_t>(max_recv_rows);
    args.gmm2CapacityRows = zero_reorder_possible ? static_cast<uint32_t>(gmm2_capacity_rows) : 0U;
    uint64_t hole_used = 0;
    uint64_t offset = 0;
    std::vector<std::pair<uint64_t*, uint64_t>> regions;
    std::vector<std::pair<uint64_t*, uint64_t>> hole_regions;
    regions.reserve(48);
    hole_regions.reserve(24);
    auto reserve = [&](uint64_t& slot, uint64_t bytes) {
        regions.emplace_back(&slot, offset);
        offset += Align(std::max<uint64_t>(bytes, kAlignment));
    };
    auto reserve_reusable = [&](uint64_t& slot, uint64_t bytes) {
        const uint64_t aligned = Align(std::max<uint64_t>(bytes, kAlignment));
        if (hole_bytes > 0 && bytes > 0 && hole_used + aligned <= hole_bytes) {
            hole_regions.emplace_back(&slot, hole_used);
            hole_used += aligned;
        } else {
            regions.emplace_back(&slot, offset);
            offset += aligned;
        }
    };

    const uint64_t gmm2_out_bytes =
        use_gmm2_ring
            ? (static_cast<uint64_t>(world - 1) * kGmm2RingCvs * 256ULL * static_cast<uint64_t>(hidden) * 2ULL)
            : (static_cast<uint64_t>(max_recv_rows) * static_cast<uint64_t>(hidden) * 2ULL);
    reserve(args.gmm2Output, gmm2_out_bytes);
    if (use_gmm2_ring) {
        reserve(args.gmm2SlotFree, static_cast<uint64_t>(MegaMoeUrma::kWorld) * kGmm2RingCvs * MegaMoeUrma::kFlagBytes);
    } else {
        args.gmm2SlotFree = 0;
    }
    reserve_reusable(args.expandedX, expanded_rows * static_cast<uint64_t>(hidden));
    reserve_reusable(args.expandedScale, expanded_rows * layout.dispatchScaleStride);
    reserve_reusable(args.expertRoutes, static_cast<uint64_t>(num_experts) * expanded_rows * sizeof(int32_t));
    if (shared_experts > 0) {
        const uint64_t si = static_cast<uint64_t>(shared_intermediate);
        const uint64_t shared_groups = (static_cast<uint64_t>(max_tokens) + 255U) / 256U;
        const uint64_t shared_m128_groups = (static_cast<uint64_t>(max_tokens) + 127U) / 128U;
        reserve_reusable(args.sharedOutput, static_cast<uint64_t>(max_tokens) * static_cast<uint64_t>(hidden) * 2ULL);
        reserve_reusable(args.sharedGmm1, static_cast<uint64_t>(max_tokens) * si * 4ULL);
        // Allocate 2 bytes per element so both FP8 (1B) and BF16 (2B) shared activations fit.
        reserve_reusable(args.sharedActivation, static_cast<uint64_t>(max_tokens) * si * 2ULL);
        reserve_reusable(args.sharedActivationScale, static_cast<uint64_t>(max_tokens) * (si / 32ULL));
        // Fused Reduce+SharedAdd only uses per-M256-group completion flags at the head of sharedRoutedOutput.
        reserve_reusable(args.sharedRoutedOutput, shared_groups * MegaMoeUrma::kFlagBytes);
        reserve_reusable(args.sharedGmm1Done, shared_m128_groups * (si / 256ULL) * MegaMoeUrma::kFlagBytes);
        reserve_reusable(args.sharedActivationDone, shared_groups * MegaMoeUrma::kFlagBytes);
    }
    reserve_reusable(args.quantX, static_cast<uint64_t>(max_tokens) * static_cast<uint64_t>(hidden));
    reserve_reusable(args.quantXScale, static_cast<uint64_t>(max_tokens) * (static_cast<uint64_t>(hidden) / 32ULL));
    reserve_reusable(args.gatheredInputScale, act_rows * (static_cast<uint64_t>(hidden) / 32ULL));
    reserve(args.gatheredRouteWeights, topk_weights_type ? act_rows * 32ULL : 0ULL);
    reserve(args.gmm1Output, 0);
    reserve(args.activation, act_rows * static_cast<uint64_t>(intermediate));
    reserve_reusable(args.activationScale, act_rows * (static_cast<uint64_t>(intermediate) / 32ULL));
    reserve(args.fragments, 0);
    reserve(args.segments, 0);
    reserve_reusable(args.computeBatches, groups * sizeof(MegaMoeUrma::ComputeBatch));
    reserve_reusable(args.computeTasks, 2ULL * groups * sizeof(MegaMoeUrma::ComputeBatchTask));
    reserve(args.chunkGroupIndices, 0);
    reserve(args.sendChunks, 0);
    reserve(args.recvChunks, 0);
    reserve(args.packRounds, 0);
    reserve_reusable(args.packReady, chunks * MegaMoeUrma::kFlagBytes);
    reserve(args.gmm1Done, 0);
    reserve_reusable(args.inputScaleDone, groups * MegaMoeUrma::kFlagBytes);
    reserve_reusable(args.activationDone, groups * MegaMoeUrma::kFlagBytes);
    reserve_reusable(args.gmm2Done, groups * MegaMoeUrma::kFlagBytes);
    reserve_reusable(args.order, expanded_rows * sizeof(int32_t));
    reserve_reusable(args.reduceIndex, expanded_rows * sizeof(int64_t));
    reserve(args.reduceDependencies, 0);
    reserve_reusable(args.routeCounts, static_cast<uint64_t>(num_experts) * sizeof(int64_t));
    reserve_reusable(args.routeOffsets, static_cast<uint64_t>(num_experts + 1) * sizeof(int64_t));
    reserve_reusable(args.routeHistogram, static_cast<uint64_t>(num_experts) * sizeof(uint32_t));
    reserve_reusable(args.routeInfo, Align(sizeof(MegaMoeUrma::DeviceRouteInfo)));
    reserve_reusable(args.routeConfig, Align(sizeof(Config)));
    reserve(args.gmm2Contiguous, 0);
    reserve(args.peerReorderRanges, 0);
    reserve(args.peerReorderSpans, 0);
    reserve(args.localFlags,
            (shared_experts ? MegaMoeUrma::SharedLocalFlagCount(platform.aic) : 32U) * MegaMoeUrma::kFlagBytes);
    const uint64_t direct_epoch_bytes = static_cast<uint64_t>(platform.aic) * 8ULL * MegaMoeUrma::kFlagBytes;
    reserve(args.directUrmaEpoch, direct_epoch_bytes);
    reserve(args.gmmIssued, platform.aic * MegaMoeUrma::kFlagBytes);
    reserve(args.systemWorkspace, platform.system_workspace + (2ULL << 20));
    args.gmm2MatmulDone = 0;

    for (const auto& [slot, region_offset] : regions) {
        *slot = base + region_offset;
    }
    if (hole_bytes > 0) {
        const uint64_t hole_base = args.gmm2Output + static_cast<uint64_t>(rank) * hole_bytes;
        for (const auto& [slot, region_offset] : hole_regions) {
            *slot = hole_base + region_offset;
        }
    }
    if (shared_experts > 0) {
        // Disjoint temporal reuse: shared_bf16_x is only read by SharedGmm1 (before RunCubeAndPrologue),
        // whereas sharedOutput is only written by SharedGmm2 (after RunCubeAndPrologue).
        shared_bf16_x_addr = args.sharedOutput;
    } else {
        shared_bf16_x_addr = 0;
    }
    return offset;
}

int64_t DefaultReservedSharedIntermediate(int64_t intermediate, int64_t shared_intermediate)
{
    return shared_intermediate > 0 ? shared_intermediate : intermediate;
}

}  // namespace

bool urma_shape_supported(int64_t world, int64_t local_experts, int64_t max_tokens, int64_t topk, int64_t hidden,
                          int64_t intermediate, bool is_a8w4, int64_t shared_experts)
{
    if (!is_a8w4) return false;
    if (world != 4 && world != 8 && world != 16) return false;
    if (max_tokens < 1 || max_tokens > static_cast<int64_t>(MegaMoeUrma::kMaxTokensPerRank)) return false;
    if (topk < 1 || topk > 8) return false;
    if (local_experts < 1 || local_experts > static_cast<int64_t>(MegaMoeUrma::kMaxLocalExperts)) return false;
    if (world * local_experts > static_cast<int64_t>(MegaMoeUrma::kExperts) || topk > world * local_experts) {
        return false;
    }
    if (hidden < 256 || hidden > 8192 || hidden % 256 != 0) return false;
    if (intermediate < 256 || intermediate > 16384 || intermediate % 256 != 0) return false;
    if (shared_experts < 0 || shared_experts > 1) return false;
    return true;
}

int64_t urma_buffer_size(int64_t world, int64_t local_experts, int64_t max_tokens, int64_t topk, int64_t hidden,
                         bool route_weight_before_quant)
{
    TORCH_CHECK((world == 4 || world == 8 || world == 16) && max_tokens >= 1 &&
                    max_tokens <= static_cast<int64_t>(MegaMoeUrma::kMaxTokensPerRank) && topk >= 1 && topk <= 8,
                "Invalid URMA EP, capacity or TopK");
    TORCH_CHECK(local_experts >= 1 && local_experts <= 128 && topk <= world * local_experts &&
                    world * local_experts <= static_cast<int64_t>(MegaMoeUrma::kExperts),
                "Invalid URMA expert count");
    const uint32_t weights_type = route_weight_before_quant ? 1U : 0U;
    return static_cast<int64_t>(
        UrmaLayout(world, max_tokens, topk, hidden, world * max_tokens * topk, 128, weights_type).symmetricBytes);
}

bool is_pod_direct_urma_machine(int64_t world, int64_t ranks_per_node)
{
    if (world > 8 || (ranks_per_node > 0 && world > 0 && ranks_per_node < world)) return false;
    bool use_clos = false;
    try {
        use_clos = UseClosDirectUrma();
    } catch (...) {
        return false;
    }
    int32_t local_id = -1;
    EndpointDesc clos_desc{};
    EndpointDescInit(&clos_desc, 1U);
    std::unordered_map<int32_t, EndpointDesc> mesh_descs;
    if (!DirectUrmaContext::ProbeLocalPodTopology(use_clos, local_id, clos_desc, mesh_descs)) return false;
    if (!use_clos && world > 1 && static_cast<size_t>(world) > mesh_descs.size() + 1U) return false;
    return true;
}

int64_t urma_workspace_bytes(int64_t world, int64_t intermediate, int64_t topk, int64_t max_tokens, int64_t hidden,
                             int64_t shared_experts, int64_t shared_intermediate, int64_t local_experts,
                             bool route_weight_before_quant, const PlatformInfo& platform, bool use_direct_urma)
{
    MegaMoeUrma::Arguments dummy{};
    uint64_t bf16_x = 0;
    const int64_t reserved_si =
        shared_experts > 0 ? DefaultReservedSharedIntermediate(intermediate, shared_intermediate) : 0;
    const uint64_t bytes = BuildUrmaWorkspaceLayout(dummy, bf16_x, 0, world, 0, intermediate, topk, max_tokens, hidden,
                                                    shared_experts, reserved_si, local_experts,
                                                    route_weight_before_quant ? 1U : 0U, platform, use_direct_urma);
    TORCH_CHECK(bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), "URMA workspace size overflow");
    return static_cast<int64_t>(bytes);
}

torch::Tensor allocate_urma_timer(const torch::Tensor& example)
{
#ifndef DEEPEP_MEGAMOE_TIMER
    TORCH_CHECK(false, "Rebuild with DEEPEP_MEGAMOE_TIMER=ON before allocating timer");
#endif
    CheckTensor(example, 2, "timer example");
    const uint32_t aic = GetPlatformInfo().aic;
    const int64_t elements = int64_t{MegaMoeUrma::TimerCores(aic)} *
                                 (MegaMoeUrma::kTraceHeaderElements +
                                  int64_t{MegaMoeUrma::kTraceMaxCapacity} * MegaMoeUrma::kTraceRecordElements) +
                             static_cast<int64_t>(MegaMoeUrma::TimerElements(aic));
    return torch::zeros({elements}, example.options().dtype(torch::kInt64));
}

UrmaPlan::UrmaPlan(torch::Tensor example, int64_t bs, int64_t intermediate, int64_t topk, int64_t local_experts,
                   int64_t world, int64_t max_tokens, int64_t shared_experts, int64_t shared_intermediate,
                   uint64_t ffts, uint64_t symmetric_address, int64_t symmetric_bytes, bool route_weight_before_quant,
                   bool variable_token_counts, c10::optional<torch::Tensor> workspace_hint)
    : ffts_(ffts),
      symmetric_address_(symmetric_address),
      bs_(bs),
      hidden_(example.size(1)),
      intermediate_(intermediate),
      reserved_shared_intermediate_(
          shared_experts > 0 ? DefaultReservedSharedIntermediate(intermediate, shared_intermediate) : 0),
      topk_(topk),
      local_experts_(local_experts),
      world_(world),
      max_tokens_(max_tokens),
      shared_experts_(shared_experts),
      topk_weights_type_(route_weight_before_quant ? 1U : 0U),
      variable_token_counts_(variable_token_counts)
{
    CheckTensor(example, 2, "plan input");
    TORCH_CHECK(bs > 0 && bs <= max_tokens, "URMA BS outside allocated capacity");
    TORCH_CHECK(
        urma_shape_supported(world, local_experts, max_tokens, topk, hidden_, intermediate, true, shared_experts),
        "Unsupported URMA plan configuration");
    const int64_t required =
        urma_buffer_size(world, local_experts, max_tokens, topk, hidden_, route_weight_before_quant);
    TORCH_CHECK(symmetric_address != 0 && symmetric_bytes >= required, "URMA symmetric buffer needs ", required,
                " bytes, got ", symmetric_bytes);

    platform_ = GetPlatformInfo();
    const uint32_t min_aic = std::max<uint32_t>(static_cast<uint32_t>(world) + 1U, MegaMoeUrma::kMinAic);
    TORCH_CHECK(platform_.aic >= min_aic && platform_.aic <= MegaMoeUrma::kMaxAic &&
                    platform_.aiv == 2U * platform_.aic && platform_.ub >= MegaMoeUrma::kRequiredUbBytes,
                "URMA requires ", min_aic, "..", MegaMoeUrma::kMaxAic,
                " AIC with 1:2 AIV mix and 248 KiB usable UB, got ", platform_.aic, " AIC / ", platform_.aiv, " AIV");
    auto* device_platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    platform_.block_dim = device_platform->CalcTschBlockDim(platform_.aiv, platform_.aic, platform_.aiv);
    TORCH_CHECK(aclshmem_n_pes() == world, "MegaMoE URMA plan does not match its SHMEM runtime");
    rank_ = aclshmem_my_pe();
    TORCH_CHECK(rank_ >= 0 && rank_ < world, "Invalid SHMEM rank: ", rank_);

    if (workspace_hint.has_value()) {
        CheckTensor(*workspace_hint, 1, "workspace_hint");
        TORCH_CHECK(workspace_hint->device() == example.device() && workspace_hint->scalar_type() == torch::kUInt8,
                    "workspace_hint must be uint8 on the plan device");
    }

    direct_urma_channels_ = GetOrCreateDirectUrmaChannels(static_cast<uint32_t>(rank_), static_cast<uint32_t>(world_),
                                                          symmetric_address_, static_cast<uint64_t>(symmetric_bytes));
    direct_urma_acquired_ = true;
    try {
        const int64_t needed_bytes = urma_workspace_bytes(
            world, intermediate, topk, max_tokens, hidden_, shared_experts, reserved_shared_intermediate_,
            local_experts, route_weight_before_quant, platform_, direct_urma_channels_ != 0U);
        const bool reused_hint = workspace_hint.has_value() && workspace_hint->numel() >= needed_bytes;
        workspace_ =
            reused_hint ? *workspace_hint : torch::empty({needed_bytes}, example.options().dtype(torch::kUInt8));

        bind_workspace_regions(shared_experts > 0 ? reserved_shared_intermediate_ : 0);
        if (!reused_hint && base_args_.directUrmaEpoch != 0) {
            const uint64_t direct_epoch_bytes = static_cast<uint64_t>(platform_.aic) * 8ULL * MegaMoeUrma::kFlagBytes;
            const auto stream = c10_npu::getCurrentNPUStream();
            ASCEND_DEEPEP_CHECK_ACL(aclrtMemsetAsync(reinterpret_cast<void*>(base_args_.directUrmaEpoch),
                                                     direct_epoch_bytes, 0, direct_epoch_bytes, stream.stream()));
        }
    } catch (...) {
        release_direct_channels();
        throw;
    }
}

void UrmaPlan::release_direct_channels() noexcept
{
    if (!direct_urma_acquired_) return;
    direct_urma_acquired_ = false;
    if (symmetric_address_ != 0 && world_ > 1) {
        ReleaseDirectUrmaChannels(static_cast<uint32_t>(world_), symmetric_address_);
    }
}

UrmaPlan::~UrmaPlan()
{
    release_direct_channels();
}

void UrmaPlan::bind_workspace_regions(int64_t shared_intermediate)
{
    TORCH_CHECK(shared_intermediate <= reserved_shared_intermediate_, "Shared intermediate hidden ",
                shared_intermediate, " exceeds reserved workspace capacity ", reserved_shared_intermediate_);
    BuildUrmaWorkspaceLayout(base_args_, shared_bf16_x_addr_, Address(workspace_), world_, rank_, intermediate_, topk_,
                             max_tokens_, hidden_, shared_experts_,
                             shared_experts_ > 0 ? reserved_shared_intermediate_ : 0, local_experts_,
                             topk_weights_type_, platform_, direct_urma_channels_ != 0U);
    // Select CV from (world_, max_tokens_) and keep maxPeerChunks anchored to
    // max_tokens_ (from UrmaLayout) so cross-rank dispatchReady/combineReady flag
    // strides and cvRows always match when ranks run with different active BS values.
    const int64_t cv_rows = SelectCv(world_, max_tokens_, variable_token_counts_);
    const int64_t max_recv_rows = world_ * max_tokens_ * topk_;
    base_args_.config = UrmaLayout(world_, max_tokens_, topk_, hidden_, max_recv_rows, cv_rows, topk_weights_type_);
    base_args_.config.bs = static_cast<uint32_t>(bs_);
    base_args_.config.intermediate = static_cast<uint32_t>(intermediate_);
    base_args_.config.localExperts = static_cast<uint32_t>(local_experts_);
    base_args_.config.rank = static_cast<uint32_t>(rank_);
    base_args_.config.gmm1AheadMGroups = 12U;
    base_args_.config.cubeCores = platform_.aic;
    base_args_.config.vectorCores = platform_.aiv;
    base_args_.sharedExperts = static_cast<uint32_t>(shared_experts_);
    base_args_.sharedIntermediate = shared_experts_ > 0 ? static_cast<uint32_t>(shared_intermediate) : 0U;
    base_args_.symmetric = symmetric_address_;
    base_args_.ffts = ffts_;
    base_args_.directUrmaChannels = direct_urma_channels_;
    base_args_.zeroPackMode = ResolveZeroPackMode(bs_, topk_, direct_urma_channels_ != 0U);
    base_args_.zeroReorderMode = ResolveZeroReorderMode(bs_, topk_, direct_urma_channels_ != 0U);
    base_args_.zeroPackFlags = ResolveZeroPackFlags();
}

void UrmaPlan::warmup_jit(uint32_t shared_mode)
{
    Config cfg = base_args_.config;
    cfg.sharedMode = shared_experts_ > 0 ? shared_mode : 0U;
    warmup_mega_moe_urma_jit(cfg, shared_experts_ > 0);
}

std::tuple<torch::Tensor, torch::Tensor> UrmaPlan::forward(
    torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
    c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
    c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
    c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> out,
    c10::optional<double> activation_clamp, c10::optional<torch::Tensor> routed_table,
    c10::optional<torch::Tensor> shared_table, bool shared_is_nz)
{
    TORCH_CHECK(!activation_clamp.has_value() || (std::isfinite(*activation_clamp) && *activation_clamp > 0.0 &&
                                                  *activation_clamp <= std::numeric_limits<float>::max()),
                "activation_clamp must be None or finite positive FP32");
    CheckTensor(x, 2, "x");
    CheckTensor(topk_ids, 2, "topk_ids");
    CheckTensor(topk_weights, 2, "topk_weights");
    CheckTensor(weight1, 3, "weight1");
    CheckTensor(weight2, 3, "weight2");
    CheckTensor(weight_scales1, 4, "weight_scales1");
    CheckTensor(weight_scales2, 4, "weight_scales2");

    const bool prequantized = x_scales.has_value();
    TORCH_CHECK(x.scalar_type() == (prequantized ? c10::ScalarType::Float8_e4m3fn : torch::kBFloat16),
                "x must be BF16, or FP8 E4M3 with E8M0 scales");
    if (prequantized) {
        CheckTensor(*x_scales, 2, "x_scales");
        TORCH_CHECK(x_scales->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                        x_scales->sizes() == torch::IntArrayRef({x.size(0), hidden_ / 32}),
                    "x_scales must be E8M0 [BS, H/32]");
    }
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 || topk_ids.scalar_type() == torch::kInt64,
                "URMA topk_ids must be int32 or int64");
    TORCH_CHECK(topk_weights.scalar_type() == torch::kFloat32, "topk_weights must be float32");
    TORCH_CHECK(weight1.scalar_type() == torch::kUInt8 && weight2.scalar_type() == torch::kUInt8,
                "URMA routed weights must be packed E2M1 uint8");
    TORCH_CHECK(weight_scales1.scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                    weight_scales2.scalar_type() == c10::ScalarType::Float8_e8m0fnu,
                "URMA routed weight scales must be FP8 E8M0");

    for (const auto* tensor : {&topk_ids, &topk_weights, &weight1, &weight2, &weight_scales1, &weight_scales2}) {
        TORCH_CHECK(tensor->device() == x.device(), "MegaMoE tensors must be on the same NPU");
    }
    for (const auto* tensor : {&x_scales, &timer, &out, &routed_table, &shared_table}) {
        TORCH_CHECK(!tensor->has_value() || tensor->value().device() == x.device(),
                    "optional MegaMoE tensors must be on the same NPU");
    }

    const int64_t bs = x.size(0);
    TORCH_CHECK(x.device() == workspace_.device() && bs == bs_ && x.size(1) == hidden_ &&
                    topk_ids.sizes() == torch::IntArrayRef({bs, topk_}) &&
                    topk_weights.sizes() == torch::IntArrayRef({bs, topk_}),
                "Input/routing shapes differ from the prepared URMA plan");
    const int64_t stored_experts = routed_table.has_value() ? 1 : local_experts_;
    TORCH_CHECK(
        weight1.sizes() == torch::IntArrayRef({stored_experts, intermediate_ * 2, hidden_ / 2}) &&
            weight2.sizes() == torch::IntArrayRef({stored_experts, hidden_, intermediate_ / 2}) &&
            weight_scales1.sizes() == torch::IntArrayRef({stored_experts, intermediate_ * 2, hidden_ / 64, 2}) &&
            weight_scales2.sizes() == torch::IntArrayRef({stored_experts, hidden_, intermediate_ / 64, 2}),
        "Invalid URMA routed weight or scale shapes");

    const bool has_shared = shared_weight1.has_value();
    TORCH_CHECK(shared_weight2.has_value() == has_shared, "Supply both shared weight tensors or neither");
    TORCH_CHECK((has_shared ? 1 : 0) == shared_experts_, "Shared expert presence differs from prepared URMA plan");
    bool shared_is_bf16 = false;
    int64_t shared_i = 0;
    if (has_shared) {
        CheckTensor(*shared_weight1, 3, "shared_weight1");
        CheckTensor(*shared_weight2, 3, "shared_weight2");
        TORCH_CHECK(shared_weight1->device() == x.device() && shared_weight2->device() == x.device(),
                    "Shared weights must be on the same NPU as x");
        const auto sdtype = shared_weight1->scalar_type();
        shared_is_bf16 = sdtype == torch::kBFloat16;
        const bool shared_is_fp8 = sdtype == c10::ScalarType::Float8_e4m3fn;
        TORCH_CHECK((shared_is_bf16 || shared_is_fp8) && shared_weight2->scalar_type() == sdtype,
                    "URMA shared weights must be both FP8 E4M3 or both BF16");
        const int64_t stored_shared = shared_table.has_value() ? 1 : shared_experts_;
        shared_i = shared_weight1->size(1) / 2;
        TORCH_CHECK(shared_i >= 256 && shared_i <= 16384 && shared_i % 256 == 0,
                    "URMA shared intermediate hidden must be in [256, 16384] aligned to 256");
        TORCH_CHECK(shared_weight1->sizes() == torch::IntArrayRef({stored_shared, shared_i * 2, hidden_}) &&
                        shared_weight2->sizes() == torch::IntArrayRef({stored_shared, hidden_, shared_i}),
                    "Invalid URMA shared weight shapes");
        if (shared_is_bf16) {
            TORCH_CHECK(!shared_weight_scales1.has_value() && !shared_weight_scales2.has_value() &&
                            !shared_table.has_value() && !shared_is_nz,
                        "URMA BF16 shared weights do not take scales, NZ format, or address tables");
        } else {
            TORCH_CHECK(shared_weight_scales1.has_value() && shared_weight_scales2.has_value(),
                        "URMA FP8 shared weights require E8M0 scale tensors");
            CheckTensor(*shared_weight_scales1, 4, "shared_weight_scales1");
            CheckTensor(*shared_weight_scales2, 4, "shared_weight_scales2");
            TORCH_CHECK(
                shared_weight_scales1->device() == x.device() && shared_weight_scales2->device() == x.device() &&
                    shared_weight_scales1->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                    shared_weight_scales2->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                    shared_weight_scales1->sizes() ==
                        torch::IntArrayRef({stored_shared, shared_i * 2, hidden_ / 64, 2}) &&
                    shared_weight_scales2->sizes() == torch::IntArrayRef({stored_shared, hidden_, shared_i / 64, 2}),
                "Invalid URMA shared weight scales");
        }
        if (shared_i != static_cast<int64_t>(base_args_.sharedIntermediate)) {
            if (shared_i > reserved_shared_intermediate_) {
                TORCH_CHECK(c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                            "Prime or prepare URMA plan with the target shared_intermediate before graph capture");
                reserved_shared_intermediate_ = shared_i;
                const int64_t needed_bytes = urma_workspace_bytes(
                    world_, intermediate_, topk_, max_tokens_, hidden_, shared_experts_, reserved_shared_intermediate_,
                    local_experts_, topk_weights_type_ != 0U, platform_, direct_urma_channels_ != 0U);
                if (workspace_.numel() < needed_bytes) {
                    workspace_ = torch::empty({needed_bytes}, x.options().dtype(torch::kUInt8));
                }
            }
            bind_workspace_regions(shared_i);
        }
    } else {
        TORCH_CHECK(!shared_table.has_value(), "shared_table requires shared weights");
    }

    uint64_t trace_capacity = 0;
    if (timer.has_value()) {
#ifndef DEEPEP_MEGAMOE_TIMER
        TORCH_CHECK(false, "Rebuild with DEEPEP_MEGAMOE_TIMER=ON before passing timer");
#endif
        CheckTensor(*timer, 1, "timer");
        TORCH_CHECK(timer->scalar_type() == torch::kInt64, "timer must be int64");
        const int64_t row_elements =
            int64_t{MegaMoeUrma::TimerCores(platform_.aic)} * MegaMoeUrma::kTraceRecordElements;
        const int64_t trace_elements = timer->numel() - static_cast<int64_t>(MegaMoeUrma::TimerElements(platform_.aic));
        TORCH_CHECK(Address(*timer) % 128U == 0 && trace_elements % row_elements == 0 &&
                        trace_elements >= 2 * row_elements &&
                        trace_elements <= (int64_t{MegaMoeUrma::kTraceMaxCapacity} + 1) * row_elements,
                    "Invalid URMA fine trace allocation");
        trace_capacity = static_cast<uint64_t>(trace_elements / row_elements - 1);
    }

    torch::Tensor y = out.has_value() ? *out : torch::empty(x.sizes(), x.options().dtype(torch::kBFloat16));
    CheckTensor(y, 2, "out");
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16 && y.sizes() == x.sizes(), "out must be BF16 [BS, H]");
    torch::Tensor expert_tokens = torch::empty({local_experts_}, x.options().dtype(torch::kInt32));

    const auto stream = c10_npu::getCurrentNPUStream();
    if (timer.has_value()) {
        ASCEND_DEEPEP_CHECK_ACL(
            aclrtMemsetAsync(timer->data_ptr(), timer->nbytes(), 0, timer->nbytes(), stream.stream()));
    }

    MegaMoeUrma::Arguments args = base_args_;
    args.config.epoch = 0;  // Device derives epoch monotonically from symmetric epochOffset (ACLGraph-safe).
    args.config.inputIsBf16 = prequantized ? 0U : 1U;
    args.config.sharedMode = has_shared ? (shared_is_bf16 ? 1U : (shared_is_nz ? 2U : 0U)) : 0U;
    args.config.isPerExpertWeightTensor = routed_table.has_value() ? 1U : 0U;
    args.config.sharedWeightList = shared_table.has_value() ? 1U : 0U;
    args.activationClamp =
        activation_clamp.has_value() ? static_cast<float>(*activation_clamp) : std::numeric_limits<float>::max();

    if (prequantized) {
        args.x = Address(x);
        args.xScale = Address(*x_scales);
        args.rawBf16X = shared_is_bf16 ? shared_bf16_x_addr_ : 0;
    } else {
        args.rawBf16X = Address(x);
        args.x = args.quantX;
        args.xScale = args.quantXScale;
    }
    args.topkIds = Address(topk_ids);
    args.topkIdBytes = static_cast<uint32_t>(topk_ids.element_size());
    args.weights = Address(topk_weights);
    args.output = Address(y);
    args.expertCountsOutput = Address(expert_tokens);

    if (routed_table.has_value()) {
        CheckTensor(*routed_table, 2, "routed_table");
        TORCH_CHECK(routed_table->scalar_type() == torch::kInt64 &&
                        routed_table->sizes() == torch::IntArrayRef({4, local_experts_}),
                    "Invalid routed expert address table");
        const auto* rows = routed_table->data_ptr<int64_t>();
        args.weight1 = reinterpret_cast<uint64_t>(rows);
        args.weight2 = reinterpret_cast<uint64_t>(rows + local_experts_);
        args.weightScale1 = reinterpret_cast<uint64_t>(rows + 2 * local_experts_);
        args.weightScale2 = reinterpret_cast<uint64_t>(rows + 3 * local_experts_);
    } else {
        args.weight1 = Address(weight1);
        args.weight2 = Address(weight2);
        args.weightScale1 = Address(weight_scales1);
        args.weightScale2 = Address(weight_scales2);
    }

    if (has_shared) {
        if (shared_table.has_value()) {
            CheckTensor(*shared_table, 2, "shared_table");
            TORCH_CHECK(shared_table->scalar_type() == torch::kInt64 &&
                            shared_table->sizes() == torch::IntArrayRef({4, shared_experts_}),
                        "Invalid shared expert address table");
            const auto* rows = shared_table->data_ptr<int64_t>();
            args.sharedWeight1 = reinterpret_cast<uint64_t>(rows);
            args.sharedWeight2 = reinterpret_cast<uint64_t>(rows + shared_experts_);
            args.sharedScale1 = reinterpret_cast<uint64_t>(rows + 2 * shared_experts_);
            args.sharedScale2 = reinterpret_cast<uint64_t>(rows + 3 * shared_experts_);
        } else {
            args.sharedWeight1 = Address(*shared_weight1);
            args.sharedWeight2 = Address(*shared_weight2);
            args.sharedScale1 = shared_weight_scales1.has_value() ? Address(*shared_weight_scales1) : 0;
            args.sharedScale2 = shared_weight_scales2.has_value() ? Address(*shared_weight_scales2) : 0;
        }
    } else {
        args.sharedWeight1 = args.sharedWeight2 = args.sharedScale1 = args.sharedScale2 = 0;
    }

    args.timer = timer.has_value() ? Address(*timer) : 0;
    args.trace = timer.has_value() ? args.timer + MegaMoeUrma::TimerElements(platform_.aic) * sizeof(uint64_t) : 0;
    args.traceCapacity = trace_capacity;
    args.coarseTrace = 0;

    launch_mega_moe_urma_jit(platform_.block_dim, platform_.ub, stream.stream(), &args);

    auto record = [&](const torch::Tensor& t) {
        if (t.defined()) c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
    };
    for (const auto* t : {&x, &topk_ids, &topk_weights, &weight1, &weight2, &weight_scales1, &weight_scales2, &y,
                          &expert_tokens, &workspace_}) {
        record(*t);
    }
    for (const auto* t : {&x_scales, &timer, &shared_weight1, &shared_weight2, &shared_weight_scales1,
                          &shared_weight_scales2, &routed_table, &shared_table}) {
        if (t->has_value()) record(t->value());
    }
    return {y, expert_tokens};
}

}  // namespace deepep::megamoe
