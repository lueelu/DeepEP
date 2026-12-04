// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#include "plan_urma.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include <acl/acl.h>
#include "check.hpp"
#include "jit/mega_moe_jit.hpp"
#include "shmem.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "tiling/platform/platform_ascendc.h"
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

uint32_t SelectCv(int64_t world, int64_t bs, bool variable_token_counts)
{
    if (variable_token_counts) {
        return world == 16 ? 128U : 256U;
    }
    return world == 16 && bs <= 2560 ? 128U : 256U;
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
    config.dispatchScaleStride =
        topk_weights_type ? AlignUp<uint32_t>(static_cast<uint32_t>(hidden / 32), 32U) + 32U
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
                                  int64_t world, int64_t intermediate, int64_t topk, int64_t max_tokens, int64_t hidden,
                                  int64_t shared_experts, int64_t shared_intermediate, int64_t local_experts,
                                  uint32_t topk_weights_type, const PlatformInfo& platform)
{
    const int64_t workspace_cv = world == 16 ? 128 : 256;
    const int64_t max_recv_rows = world * max_tokens * topk;
    const int64_t num_experts = world * local_experts;
    const Config layout = UrmaLayout(world, max_tokens, topk, hidden, max_recv_rows, workspace_cv, topk_weights_type);
    const uint64_t expanded_rows = static_cast<uint64_t>(max_tokens) * topk;
    const uint64_t groups = MegaMoeUrma::RouteGroupCapacity(max_recv_rows, static_cast<uint32_t>(local_experts));
    const uint64_t chunks = static_cast<uint64_t>(world) * layout.maxPeerChunks;

    uint64_t offset = 0;
    auto reserve = [&](uint64_t& slot, uint64_t bytes) {
        slot = base + offset;
        offset += Align(std::max<uint64_t>(bytes, kAlignment));
    };

    if (shared_experts > 0) {
        const uint64_t si = static_cast<uint64_t>(shared_intermediate);
        const uint64_t shared_groups = (static_cast<uint64_t>(max_tokens) + 255U) / 256U;
        reserve(args.sharedGmm1, static_cast<uint64_t>(max_tokens) * si * 4U);
        reserve(args.sharedActivation, static_cast<uint64_t>(max_tokens) * si * 2U);
        reserve(args.sharedActivationScale, static_cast<uint64_t>(max_tokens) * (si / 32U));
        reserve(args.sharedOutput, static_cast<uint64_t>(max_tokens) * hidden * 2U);
        reserve(args.sharedRoutedOutput, static_cast<uint64_t>(max_tokens) * hidden * 4U);
        reserve(shared_bf16_x_addr, static_cast<uint64_t>(max_tokens) * hidden * 2U);
        reserve(args.sharedGmm1Done, shared_groups * (si / 256U) * MegaMoeUrma::kFlagBytes);
        reserve(args.sharedActivationDone, shared_groups * MegaMoeUrma::kFlagBytes);
    } else {
        shared_bf16_x_addr = 0;
    }
    reserve(args.expandedX, expanded_rows * hidden);
    reserve(args.expandedScale, expanded_rows * layout.dispatchScaleStride);
    reserve(args.gatheredInputScale, static_cast<uint64_t>(max_recv_rows) * (hidden / 32U));
    reserve(args.gatheredRouteWeights, topk_weights_type ? static_cast<uint64_t>(max_recv_rows) * 32U : 0U);
    reserve(args.gmm1Output, 0);
    reserve(args.activation, static_cast<uint64_t>(max_recv_rows) * intermediate);
    reserve(args.activationScale, static_cast<uint64_t>(max_recv_rows) * (intermediate / 32U));
    reserve(args.gmm2Output, static_cast<uint64_t>(max_recv_rows) * hidden * 2U);
    reserve(args.fragments, 0);
    reserve(args.segments, 0);
    reserve(args.computeBatches, groups * sizeof(MegaMoeUrma::ComputeBatch));
    reserve(args.computeTasks, 2U * groups * sizeof(MegaMoeUrma::ComputeBatchTask));
    reserve(args.chunkGroupIndices, 0);
    reserve(args.sendChunks, 0);
    reserve(args.recvChunks, 0);
    reserve(args.packRounds, 0);
    reserve(args.packReady, chunks * MegaMoeUrma::kFlagBytes);
    reserve(args.gmm1Done, 0);
    reserve(args.inputScaleDone, groups * MegaMoeUrma::kFlagBytes);
    reserve(args.activationDone, groups * MegaMoeUrma::kFlagBytes);
    reserve(args.gmm2Done, groups * MegaMoeUrma::kFlagBytes);
    reserve(args.order, 0);
    reserve(args.reduceIndex, expanded_rows * sizeof(int64_t));
    reserve(args.reduceDependencies, 0);
    reserve(args.expertRoutes, static_cast<uint64_t>(num_experts) * expanded_rows * sizeof(int32_t));
    reserve(args.routeCounts, static_cast<uint64_t>(num_experts) * sizeof(int64_t));
    reserve(args.routeOffsets, static_cast<uint64_t>(num_experts + 1) * sizeof(int64_t));
    reserve(args.routeHistogram, static_cast<uint64_t>(num_experts) * sizeof(uint32_t));
    reserve(args.routeInfo, Align(sizeof(MegaMoeUrma::DeviceRouteInfo)));
    reserve(args.routeConfig, Align(sizeof(Config)));
    reserve(args.gmm2Contiguous, 0);
    reserve(args.peerReorderRanges, 0);
    reserve(args.peerReorderSpans, 0);
    reserve(args.quantX, static_cast<uint64_t>(max_tokens) * hidden);
    reserve(args.quantXScale, static_cast<uint64_t>(max_tokens) * (hidden / 32U));
    reserve(args.localFlags,
            (shared_experts ? MegaMoeUrma::SharedLocalFlagCount(platform.aic) : 16U) * MegaMoeUrma::kFlagBytes);
    reserve(args.gmmIssued, platform.aic * MegaMoeUrma::kFlagBytes);
    reserve(args.systemWorkspace, platform.system_workspace + (2ULL << 20));
    args.gmm2MatmulDone = 0;
    return offset;
}

int64_t DefaultReservedSharedIntermediate(int64_t intermediate, int64_t shared_intermediate)
{
    if (shared_intermediate > 0) return shared_intermediate;
    return std::min<int64_t>(16384, std::max<int64_t>(intermediate * 2, 4096));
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

int64_t urma_workspace_bytes(int64_t world, int64_t intermediate, int64_t topk, int64_t max_tokens, int64_t hidden,
                             int64_t shared_experts, int64_t shared_intermediate, int64_t local_experts,
                             bool route_weight_before_quant, const PlatformInfo& platform)
{
    MegaMoeUrma::Arguments dummy{};
    uint64_t bf16_x = 0;
    const int64_t reserved_si =
        shared_experts > 0 ? DefaultReservedSharedIntermediate(intermediate, shared_intermediate) : 0;
    const uint64_t bytes =
        BuildUrmaWorkspaceLayout(dummy, bf16_x, 0, world, intermediate, topk, max_tokens, hidden, shared_experts,
                                 reserved_si, local_experts, route_weight_before_quant ? 1U : 0U, platform);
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
    TORCH_CHECK(urma_shape_supported(world, local_experts, max_tokens, topk, hidden_, intermediate, true,
                                     shared_experts),
                "Unsupported URMA plan configuration");
    const int64_t required = urma_buffer_size(world, local_experts, max_tokens, topk, hidden_, route_weight_before_quant);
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

    const int64_t needed_bytes = urma_workspace_bytes(world, intermediate, topk, max_tokens, hidden_, shared_experts,
                                                      reserved_shared_intermediate_, local_experts,
                                                      route_weight_before_quant, platform_);
    if (workspace_hint.has_value()) {
        CheckTensor(*workspace_hint, 1, "workspace_hint");
        TORCH_CHECK(workspace_hint->device() == example.device() && workspace_hint->scalar_type() == torch::kUInt8,
                    "workspace_hint must be uint8 on the plan device");
    }
    workspace_ = (workspace_hint.has_value() && workspace_hint->numel() >= needed_bytes)
                     ? *workspace_hint
                     : torch::empty({needed_bytes}, example.options().dtype(torch::kUInt8));

    bind_workspace_regions(shared_experts > 0 ? intermediate : 0);
}

void UrmaPlan::bind_workspace_regions(int64_t shared_intermediate)
{
    TORCH_CHECK(shared_intermediate <= reserved_shared_intermediate_,
                "Shared intermediate hidden ", shared_intermediate, " exceeds reserved workspace capacity ",
                reserved_shared_intermediate_);
    BuildUrmaWorkspaceLayout(base_args_, shared_bf16_x_addr_, Address(workspace_), world_, intermediate_, topk_,
                             max_tokens_, hidden_, shared_experts_,
                             shared_experts_ > 0 ? shared_intermediate : 0, local_experts_, topk_weights_type_,
                             platform_);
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
    TORCH_CHECK(weight1.sizes() == torch::IntArrayRef({stored_experts, intermediate_ * 2, hidden_ / 2}) &&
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
            TORCH_CHECK(shared_weight_scales1->device() == x.device() && shared_weight_scales2->device() == x.device() &&
                            shared_weight_scales1->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                            shared_weight_scales2->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                            shared_weight_scales1->sizes() ==
                                torch::IntArrayRef({stored_shared, shared_i * 2, hidden_ / 64, 2}) &&
                            shared_weight_scales2->sizes() ==
                                torch::IntArrayRef({stored_shared, hidden_, shared_i / 64, 2}),
                        "Invalid URMA shared weight scales");
        }
        if (shared_i != static_cast<int64_t>(base_args_.sharedIntermediate)) {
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
        const int64_t trace_elements =
            timer->numel() - static_cast<int64_t>(MegaMoeUrma::TimerElements(platform_.aic));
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
    args.activationClamp = activation_clamp.has_value() ? static_cast<float>(*activation_clamp)
                                                        : std::numeric_limits<float>::max();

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
    args.trace = timer.has_value()
                     ? args.timer + MegaMoeUrma::TimerElements(platform_.aic) * sizeof(uint64_t)
                     : 0;
    args.traceCapacity = trace_capacity;
    args.coarseTrace = 0;

    launch_mega_moe_urma_jit(platform_.block_dim, platform_.ub, stream.stream(), &args);

    auto record = [&](const torch::Tensor& t) {
        if (t.defined()) c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
    };
    for (const auto* t :
         {&x, &topk_ids, &topk_weights, &weight1, &weight2, &weight_scales1, &weight_scales2, &y, &expert_tokens,
          &workspace_}) {
        record(*t);
    }
    for (const auto* t : {&x_scales, &timer, &shared_weight1, &shared_weight2, &shared_weight_scales1,
                          &shared_weight_scales2, &routed_table, &shared_table}) {
        if (t->has_value()) record(t->value());
    }
    return {y, expert_tokens};
}

}  // namespace deepep::megamoe
