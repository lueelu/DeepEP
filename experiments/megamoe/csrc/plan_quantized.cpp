// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "plan.hpp"
#include "plan_optimized.hpp"
#include "plan_urma.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include <acl/acl.h>
#include "check.hpp"
#include "shmem.h"
#include "csrc/runtime/session.hpp"
#include "csrc/kernels/common/mega_moe_wave_math.hpp"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_workspace.hpp"
#include "kernels/mega_moe/mc2_common/mc2_moe_context.hpp"
#include "plan_quantized_buffers.hpp"
#include "kernels/mega_moe/clock_align.hpp"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace deepep::megamoe {
namespace {

// Raw launches allocate the kernel-visible WorkspaceInfo regions,
// the AscendC system workspace, and a 50 MiB reserve.
constexpr int64_t kReservedWorkspaceBytes = 50LL * 1024LL * 1024LL;

int64_t LegacyBufferSize(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden)
{
    TORCH_CHECK(world >= 2 && world <= 128 && experts >= 1 && experts <= 128 && tokens >= 1 && tokens <= 65536 &&
                    topk >= 1 && topk <= 32 && topk <= world * experts && hidden >= 1024 && hidden <= 8192 &&
                    hidden % 64 == 0,
                "Invalid buffer shape");
    // The buffer outlives BS/weight-mode changes, so reserve the decode rail/count layout.
    const MegaMoeImpl::PeermemSizeParams params{
        tokens, topk, hidden, experts, world, 2, 1, false, false, MegaMoeImpl::TOPO_TYPE_MTE};
    return AlignUp<int64_t>(MegaMoeImpl::EXCEPTION_DUMP_REGION_SIZE + MegaMoeImpl::CalcPeermemLeastSize(params),
                            2LL << 20);
}

uint32_t DispatchCopyBytes(const MegaMoeTilingData& t)
{
    const uint32_t token = AlignUp(t.h, uint32_t{256});
    const uint32_t scale = AlignUp(CeilDiv(t.h, uint32_t{32}), uint32_t{32});
    return token + scale;
}

uint64_t HostFlagElements(const MegaMoeTilingData& t)
{
    const uint64_t waves = CeilDiv<uint64_t>(t.maxOutputSize, 256U);
    const uint64_t wave_slots = waves * MegaMoeImpl::INT_CACHELINE;
    uint64_t count = static_cast<uint64_t>(t.moeExpertPerRank) *
                     (wave_slots + wave_slots + static_cast<uint64_t>(MegaMoeImpl::INT_CACHELINE) * t.aicNum);
    const bool is_w4 = t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4 ||
                       t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A4W4 ||
                       t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A4W4_NZ;
    if (is_w4 || (t.topoType == MegaMoeImpl::TOPO_TYPE_MTE && t.combineQuantMode == MegaMoeImpl::COMBINE_NO_QUANT)) {
        // Pairwise GMM2/combine publishes one sequence per AIC.
        count += static_cast<uint64_t>(t.aicNum) * MegaMoeImpl::INT_CACHELINE;
    }
    if (t.topoType == MegaMoeImpl::TOPO_TYPE_MTE && (t.combineQuantMode != MegaMoeImpl::COMBINE_NO_QUANT ||
                                                     t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4)) {
        // Match WorkspaceInfo: the atomic A8W4 path owns one counter per M-group,
        // while quantized Combine retains one ready slot per AIC.
        const uint64_t ready_slots_per_expert = t.combineQuantMode == MegaMoeImpl::COMBINE_NO_QUANT
                                                    ? wave_slots
                                                    : static_cast<uint64_t>(t.aicNum) * MegaMoeImpl::INT_CACHELINE;
        count += static_cast<uint64_t>(t.moeExpertPerRank) * ready_slots_per_expert;
    }
    if (t.topoType == MegaMoeImpl::TOPO_TYPE_MTE && t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4 &&
        t.combineQuantMode == MegaMoeImpl::COMBINE_NO_QUANT && t.sharedExpertNum == 0U) {
        count += static_cast<uint64_t>(t.aicNum) * MegaMoeImpl::INT_CACHELINE;
    }
    if (t.sharedExpertNum > 0U) {
        count += CeilDiv<uint64_t>(t.bs, 256U) * t.sharedExpertNum * MegaMoeImpl::INT_CACHELINE;
    }
    if (MegaMoeCountEpoch::RouteSharedExperts(t) && t.topoType == MegaMoeImpl::TOPO_TYPE_MTE &&
        t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4) {
        count += 4ULL * t.aicNum * MegaMoeImpl::INT_CACHELINE;
    }
    return count + uint64_t(t.scratchWaveSlots) * MegaMoeImpl::INT_CACHELINE;
}

void SetSendMaskConfigs(MegaMoeTilingData& t, uint32_t ub)
{
    const uint32_t reset_per_core =
        static_cast<uint32_t>(CeilDiv(HostFlagElements(t), static_cast<uint64_t>(t.blockAivNum)));
    const uint32_t reset_count = std::min(reset_per_core, static_cast<uint32_t>(DISPATCH_RESET_BATCH));
    const uint32_t reset_bytes = AlignUp(reset_count, uint32_t{MegaMoeImpl::INT32_PER_256B}) * 4U;
    const uint32_t quant_out = AlignUp(t.h, 256U) + AlignUp(CeilDiv(t.h, 32U), 32U);
    const uint32_t quant_in = AlignUp(t.h, 128U) * 2U;
    const auto sharedPolicy = MegaMoeImpl::SelectSharedExpertPolicy(
        t.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4, MegaMoeCountEpoch::RouteSharedExperts(t), t.bs);
    const uint32_t route_cores = sharedPolicy.routeAiv1Only ? t.aicNum : t.blockAivNum;
    const uint32_t max_experts = MegaMoeImpl::CalcSendMaskExpertCapacity(&t, route_cores);
    const uint32_t accumulator = AlignUp(max_experts * 4U, 32U);
    const uint32_t fixed = reset_bytes + 2048U + 2U * quant_out + 2U * quant_in + accumulator;
    const uint32_t experts = t.epWorldSize * t.moeExpertPerRank;
    const uint32_t base = experts / route_cores;
    t.sendMaskCoreCountWithExtraExpert = experts % route_cores;
    const bool rail = MegaMoeImpl::UseDecodeRailRouting(&t);
    t.sendMaskConfigForCoreWithExtraExpert =
        quantized_buffers::SendMaskConfig<MegaMoeSendMaskBufferConfig>(t, fixed, rail ? max_experts : base + 1U, ub);
    t.sendMaskConfigForCoreWithoutExtraExpert =
        quantized_buffers::SendMaskConfig<MegaMoeSendMaskBufferConfig>(t, fixed, rail ? max_experts : base, ub);
}

MegaMoeTilingData MakeTiling(int64_t bs, int64_t h, int64_t hidden_dim, int64_t topk, int64_t local_experts,
                             int64_t world, int64_t max_tokens, bool is_a8w4, int64_t shared_experts,
                             const PlatformInfo& p, uint32_t external_shared_experts = 0)
{
    MegaMoeTilingData t{};
    t.moeExpertPerRank = static_cast<uint32_t>(local_experts);
    t.bs = static_cast<uint32_t>(bs);
    t.h = static_cast<uint32_t>(h);
    t.hiddenDim = static_cast<uint32_t>(hidden_dim);
    t.epWorldSize = static_cast<uint32_t>(world);
    t.blockNumPerEP = std::max(1U, p.aic / t.epWorldSize);
    t.numMaxTokensPerRank = static_cast<uint32_t>(max_tokens == 0 ? bs : max_tokens);
    t.maxOutputSize = InferenceMaxRecvTokens(t.numMaxTokensPerRank, t.epWorldSize, topk, local_experts);
    t.topK = static_cast<uint32_t>(topk);
    t.aicNum = p.aic;
    t.blockAivNum = p.aiv;
    t.combineQuantMode = MegaMoeImpl::COMBINE_NO_QUANT;
    t.clampLimit = std::numeric_limits<float>::max();
    t.groupedMatmulMode = is_a8w4 ? MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4 : MegaMoeImpl::GROUPED_MATMUL_MODE_GENERAL;
    t.topoType = MegaMoeImpl::TOPO_TYPE_MTE;
    t.sharedExpertNum = static_cast<uint32_t>(shared_experts);
    t.externalSharedExperts = static_cast<uint8_t>(external_shared_experts);
    t.combineSyncSlotCountPerExpert = 0;
    t.topkWeightsPrefetch = 0;
    t.maxTilesPerExpert = 0;
    t.actMode = static_cast<uint8_t>(MegaMoeImpl::MegaMoeActMode::SWIGLU);
    t.actSubMode = static_cast<uint8_t>(MegaMoeImpl::MegaMoeActSubMode::DEFAULT);
    t.activationAlpha = 1.0F;
    t.activationBeta = 1.0F;
    // 按本次每卡 BS 选择，不用预分配容量；小 batch 缩短 wave，较早释放 GMM2。
    if (is_a8w4 && t.bs <= MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS) {
        const uint64_t gmm1_tasks_per_m_group =
            CeilDiv<uint64_t>(t.hiddenDim / MegaMoeImpl::ACTIVATION_N_HALF, MegaMoeImpl::GMM1_FUSED_TILE_N);
        t.mGroupsPerWave = MegaMoeImpl::WaveGroups(p.aic, gmm1_tasks_per_m_group, 1U, 2U, false);
    } else {
        // 大 batch 和 A8W8 的预算包括 GMM2 的最低任务量约束。
        const uint64_t gmm1_tiles = CeilDiv<uint64_t>(t.hiddenDim, 256U);
        const uint64_t gmm2_tiles = CeilDiv<uint64_t>(t.h, 256U);
        t.mGroupsPerWave = MegaMoeImpl::WaveGroups(p.aic, gmm1_tiles, gmm2_tiles, 4U);
    }
    // Routed MTE Combine returns the slot after all send lanes finish the Wave.
    if (is_a8w4 && shared_experts == 0 &&
        MegaMoeImpl::WaveScratchRows(t.maxOutputSize, t.mGroupsPerWave * MegaMoeImpl::L1_TILE_M_256) <
            t.maxOutputSize) {
        t.scratchWaveSlots = MegaMoeImpl::kWaveScratchSlots;
    }
    t.isPerExpertWeightTensor = false;
    t.dispatchBufferConfig =
        quantized_buffers::DispatchConfig<MegaMoeDispatchBufferConfig>(t, DispatchCopyBytes(t), p.ub);
    SetSendMaskConfigs(t, p.ub);
    quantized_buffers::SetUnpermuteConfigs<MegaMoeUnpermuteBufferConfig>(t, p.ub);
    return t;
}

}  // namespace

uint32_t InferenceMaxRecvTokens(uint32_t max_tokens, uint32_t world, uint32_t topk, uint32_t local_experts)
{
    // Each source token can select each local expert at most once.
    const uint64_t rows = uint64_t(max_tokens) * world * std::min(topk, local_experts);
    TORCH_CHECK(rows <= UINT32_MAX, "Inference receive capacity exceeds 32-bit tiling");
    return static_cast<uint32_t>(rows);
}

void FillPeerAddresses(uint64_t* addresses, void* window, int64_t world)
{
    for (int64_t peer = 0; peer < world; ++peer) {
        void* address = aclshmem_ptr(window, static_cast<int32_t>(peer));
        TORCH_CHECK(address != nullptr, "MegaMoE cannot resolve SHMEM peer ", peer);
        addresses[peer] = reinterpret_cast<uint64_t>(address);
    }
}

Plan::~Plan() = default;

torch::Tensor Plan::clock_sample(bool reset) const
{
    static_assert(clock::kScratchBytes <= MegaMoeImpl::EXCEPTION_DUMP_REGION_SIZE);
    TORCH_CHECK(!urma_plan_ && !local_buffer_.defined() && !compute_replay_ && context_.defined() &&
                    tiling_.epWorldSize >= 2 && tiling_.epWorldSize <= clock::kMaxRanks,
                "Clock calibration requires a live distributed MTE plan");
    auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(context_.device() == stream.unwrap().device(), "Clock calibration device mismatch");
    // Incomplete exchanges leave zero rows so all peers can fail collectively.
    auto rows = torch::zeros({clock::kSamples, 4}, context_.options().dtype(torch::kInt64));
    ep_clock_sample(stream.stream(), context_.data_ptr<uint8_t>(), rows.data_ptr<int64_t>(), reset);
    return rows;
}

torch::Tensor Plan::clock_wait(int64_t deadline) const
{
    auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(context_.defined() && context_.device() == stream.unwrap().device() && deadline >= 0,
                "Clock release requires a local MTE context and non-negative deadline");
    auto stamps = torch::empty({2}, context_.options().dtype(torch::kInt64));
    ep_clock_wait(stream.stream(), static_cast<uint64_t>(deadline), stamps.data_ptr<int64_t>());
    return stamps;
}

void Plan::warmup_jit(uint32_t shared_mode)
{
    if (urma_plan_) {
        urma_plan_->warmup_jit(shared_mode);
    }
}

void Plan::release_urma_channels() noexcept
{
    if (urma_plan_) {
        urma_plan_->release_direct_channels();
    }
}

Plan::Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world,
           int64_t max_tokens, bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node, uint64_t ffts,
           uint64_t symmetric_address, int64_t symmetric_bytes, int64_t local_rank, bool route_weight_before_quant,
           bool variable_token_counts, c10::optional<torch::Tensor> workspace_hint, const std::string& backend,
           c10::optional<torch::Tensor> context_hint, int64_t shared_intermediate, bool is_a4w4, bool peer_put, bool early_reduce,
           uint32_t wave_groups, uint32_t dispatch_slots, uint32_t external_shared_experts, uint32_t a4_mte_schedule, uint32_t hybrid_schedule)
    : backend_name_(backend), ffts_(ffts)
{
    TORCH_CHECK(backend == "mte" || backend == "urma", "Unknown MegaMoE backend: ", backend);
    CheckTensor(example, 2, "plan input");
    TORCH_CHECK(!external_shared_experts || (external_shared_experts <= 8 && shared_experts == 0 && is_a8w4 &&
                                            !is_a4w4 && backend == "mte" && local_rank < 0),
                "External shared experts require a routed-only MTE A8W4 kernel");
    is_a4w4_ = is_a4w4;
    const bool flash_plan = is_a8w4 && backend == "mte" && route_weight_before_quant && !variable_token_counts &&
                            local_rank < 0 && topk == 6 && example.size(1) == 5120 && intermediate == 2304 &&
                            max_tokens <= 1024 && shared_experts <= 1 && IsFlashExpertPartition(world, experts);
    TORCH_CHECK(!(early_reduce || wave_groups || dispatch_slots) || flash_plan,
                "Tuning requires a fixed-length Flash plan with evenly sharded E384/448");
    TORCH_CHECK(!hybrid_schedule || (flash_plan && peer_put && shared_experts == 1 && world == 64 && ranks_per_node == 8),
                "Hybrid schedule requires an EP64 S1 Flash plan and dedicated peer queues");
    TORCH_CHECK(!a4_mte_schedule || (flash_plan && is_a4w4 && !peer_put),
                "a4_mte_schedule requires a fixed-length Flash A4W4 MTE plan");
    TORCH_CHECK(!is_a4w4 || flash_plan,
                "Native A4W4 requires H5120 I2304 K6 E384/448 evenly sharded, S0/1, fixed BS <= 1024");
    if (backend == "urma") {
        TORCH_CHECK(local_rank == -1, "URMA does not support local compute replay");
        urma_plan_ =
            std::make_unique<UrmaPlan>(example, example.size(0), intermediate, topk, experts, world, max_tokens,
                                       shared_experts, shared_intermediate, ffts, symmetric_address, symmetric_bytes,
                                       route_weight_before_quant, variable_token_counts, workspace_hint);
        workspace_ = urma_plan_->workspace_tensor();
        return;
    }
    TORCH_CHECK(example.size(0) > 0 && example.size(0) <= max_tokens && max_tokens <= 65536,
                "Plan BS must be in [1, max_tokens], max_tokens <= 65536");
    TORCH_CHECK(intermediate >= 256 && intermediate <= 4096 && intermediate % 128 == 0,
                "Plan intermediate_hidden must be divisible by 128, in [256,4096]");
    TORCH_CHECK(shared_experts >= 0 && shared_experts <= 8 && (is_a8w4 || shared_experts == 0),
                "Plan shared experts require W4A8, with count in [0,8]");
    TORCH_CHECK(ranks_per_node == 0 || (ranks_per_node > 0 && ranks_per_node <= world && world % ranks_per_node == 0),
                "Plan ranks_per_node must divide EP");
    const auto optimized_required = OptimizedBufferSize(world, experts, max_tokens, topk, example.size(1), is_a4w4, early_reduce);
    const auto required = is_a4w4 ? optimized_required : LegacyBufferSize(world, experts, max_tokens, topk, example.size(1));
    TORCH_CHECK(local_rank >= -1 && local_rank < world, "Local rank must be -1 or a valid virtual EP rank");
    TORCH_CHECK(local_rank == -1 || (is_a8w4 && shared_experts == 0),
                "Local compute requires W4A8 and no shared experts");
    TORCH_CHECK(local_rank < 0 || !route_weight_before_quant, "Local compute does not support pre-quant routing");
    TORCH_CHECK(!route_weight_before_quant || (is_a8w4 && topk <= MegaMoeImpl::META_INFO_SIZE),
                "pre-quant routing requires A8W4 and topK<=8");
    TORCH_CHECK(!variable_token_counts || is_a8w4, "variable_token_counts requires A8W4");
    requires_optimized_ = local_rank >= 0 || route_weight_before_quant || variable_token_counts;
    const bool optimized_shape = !is_a8w4 || example.size(1) % 256 == 0;
    TORCH_CHECK(!requires_optimized_ || optimized_shape, "This MegaMoE mode requires a supported optimized shape");
    if (local_rank >= 0) {
        symmetric_bytes = std::max(required, optimized_required);
        local_buffer_ = torch::zeros({symmetric_bytes}, example.options().dtype(torch::kUInt8));
        symmetric_address = reinterpret_cast<uint64_t>(local_buffer_.data_ptr());
    }
    TORCH_CHECK(symmetric_address != 0 && symmetric_bytes >= required, "MegaMoE symmetric buffer needs ", required,
                " bytes, got ", symmetric_bytes);
    platform_ = GetPlatformInfo();
    tiling_ = MakeTiling(example.size(0), example.size(1), intermediate * 2, topk, experts, world, max_tokens, is_a8w4,
                         shared_experts, platform_, external_shared_experts);
    tiling_.dispatchRanksPerNode = static_cast<uint32_t>(ranks_per_node);
    static_assert(sizeof(MegaMoeTilingData) == 224, "MegaMoE tiling ABI changed");
    const MegaMoeImpl::WorkspaceInfo info(nullptr, &tiling_);
    int64_t workspace_bytes = info.workspaceSize;
    if (optimized_shape && symmetric_bytes >= optimized_required) {
        auto optimized = MakeOptimizedPlan(
            tiling_.bs, tiling_.h, tiling_.hiddenDim, tiling_.topK, tiling_.moeExpertPerRank, tiling_.epWorldSize,
            tiling_.numMaxTokensPerRank, tiling_.maxOutputSize, is_a8w4, tiling_.sharedExpertNum,
            tiling_.dispatchRanksPerNode, platform_, route_weight_before_quant, variable_token_counts, is_a4w4, peer_put, early_reduce,
            wave_groups, dispatch_slots, external_shared_experts, a4_mte_schedule, hybrid_schedule);
        workspace_bytes = is_a4w4 ? optimized.workspace_bytes : std::max(workspace_bytes, optimized.workspace_bytes);
        optimized_tiling_ = std::move(optimized.tiling);
        hybrid_schedule_ = hybrid_schedule;
    }
    TORCH_CHECK(!requires_optimized_ || optimized_available(),
                "This MegaMoE mode requires a symmetric buffer sized for the optimized kernel");
    const int64_t reserve = static_cast<int64_t>(platform_.system_workspace) + kReservedWorkspaceBytes;
    TORCH_CHECK(workspace_bytes >= 0 && workspace_bytes <= std::numeric_limits<int64_t>::max() - reserve,
                "MegaMoE workspace size overflow");
    const int64_t bytes = workspace_bytes + reserve;
    if (workspace_hint.has_value()) {
        CheckTensor(*workspace_hint, 1, "workspace_hint");
        TORCH_CHECK(workspace_hint->device() == example.device() && workspace_hint->scalar_type() == torch::kUInt8,
                    "workspace_hint must be uint8 on the plan device");
    }
    workspace_ = workspace_hint.has_value() && workspace_hint->numel() >= bytes
                     ? *workspace_hint
                     : torch::empty({bytes}, example.options().dtype(torch::kUInt8));
    if (context_hint.has_value() && context_hint->defined() && local_rank < 0) {
        CheckTensor(*context_hint, 1, "context_hint");
        TORCH_CHECK(context_hint->device() == example.device() && context_hint->scalar_type() == torch::kUInt8 &&
                        context_hint->numel() == static_cast<int64_t>(sizeof(Mc2Aclnn::Mc2MoeContext)),
                    "context_hint must be a valid Mc2MoeContext tensor on the plan device");
        context_ = *context_hint;
        return;
    }
    context_ = torch::empty({static_cast<int64_t>(sizeof(Mc2Aclnn::Mc2MoeContext))}, workspace_.options());

    // peer 地址和 context 只在准备阶段解析，不在每次 forward 中重新分配、同步拷贝。
    Mc2Aclnn::Mc2MoeContext context{};
    const int rank = local_rank >= 0 ? static_cast<int>(local_rank) : aclshmem_my_pe();
    TORCH_CHECK(rank >= 0 && rank < world && world <= Mc2Aclnn::HCCL_MAX_RANK_SIZE, "Invalid SHMEM rank/world: ", rank,
                "/", world);
    context.epRankId = static_cast<uint32_t>(rank);
    context.rankSizePerServer = static_cast<uint32_t>(world);
    if (local_rank >= 0) {
        std::fill_n(context.epHcclBuffer_, world, symmetric_address);
    } else {
        FillPeerAddresses(context.epHcclBuffer_, reinterpret_cast<void*>(symmetric_address), world);
    }
    auto host_tensor = torch::from_blob(&context, {static_cast<int64_t>(sizeof(context))},
                                        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    context_.copy_(host_tensor, /*non_blocking=*/false);
}

int64_t buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                    bool require_optimized, const std::string& backend, bool route_weight_before_quant, bool is_a4w4, bool early_reduce)
{
    TORCH_CHECK(backend == "mte" || backend == "urma", "Unknown MegaMoE backend: ", backend);
    if (backend == "urma") {
        return urma_buffer_size(world, experts, tokens, topk, hidden, route_weight_before_quant);
    }
    if (is_a4w4 || early_reduce) {
        const auto bytes = OptimizedBufferSize(world, experts, tokens, topk, hidden, is_a4w4, early_reduce);
        TORCH_CHECK(bytes <= Session::kMegaMoeCapacityLimit, "Flash SHMEM exceeds session capacity");
        return bytes;
    }
    const auto legacy_bytes = LegacyBufferSize(world, experts, tokens, topk, hidden);
    const auto limit = Session::kMegaMoeCapacityLimit;
    TORCH_CHECK(legacy_bytes <= limit, "MegaMoE legacy SHMEM needs ", legacy_bytes, " bytes, limit is ", limit);
    const auto optimized_bytes = OptimizedBufferSize(world, experts, tokens, topk, hidden);
    if (optimized_bytes <= limit) {
        return std::max(legacy_bytes, optimized_bytes);
    }
    TORCH_CHECK(!require_optimized, "MegaMoE optimized SHMEM needs ", optimized_bytes, " bytes, limit is ", limit);
    return legacy_bytes;
}

int64_t max_workspace_bytes(int64_t hidden, int64_t intermediate, int64_t topk, int64_t experts, int64_t world,
                            int64_t max_tokens, bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node,
                            bool route_weight_before_quant, bool variable_token_counts, bool include_urma,
                            int64_t shared_intermediate, bool include_mte, bool is_a4w4, uint32_t a4_mte_schedule, uint32_t hybrid_schedule)
{
    const PlatformInfo platform = GetPlatformInfo();
    int64_t max_bytes = 0;
    const bool mte_supported = hidden >= 1024 && hidden <= 8192 && hidden % 64 == 0 && intermediate >= 256 &&
                               intermediate <= 4096 && intermediate % 128 == 0 && shared_experts >= 0 &&
                               shared_experts <= 8 && max_tokens <= 65536;
    if (include_mte && mte_supported) {
        MegaMoeTilingData tiling = MakeTiling(max_tokens, hidden, intermediate * 2, topk, experts, world, max_tokens,
                                              is_a8w4, shared_experts, platform);
        tiling.dispatchRanksPerNode = static_cast<uint32_t>(ranks_per_node);
        const MegaMoeImpl::WorkspaceInfo info(nullptr, &tiling);
        int64_t mte_ws = info.workspaceSize;
        if (!is_a8w4 || hidden % 256 == 0) {
            auto optimized = MakeOptimizedPlan(
                tiling.bs, tiling.h, tiling.hiddenDim, tiling.topK, tiling.moeExpertPerRank, tiling.epWorldSize,
                tiling.numMaxTokensPerRank, tiling.maxOutputSize, is_a8w4, tiling.sharedExpertNum,
                tiling.dispatchRanksPerNode, platform, route_weight_before_quant, variable_token_counts, is_a4w4,
                hybrid_schedule != 0, false, 0, 0, 0, a4_mte_schedule, hybrid_schedule);
            mte_ws = is_a4w4 ? optimized.workspace_bytes : std::max(mte_ws, optimized.workspace_bytes);
        }
        const int64_t reserve = static_cast<int64_t>(platform.system_workspace) + kReservedWorkspaceBytes;
        max_bytes = std::max(max_bytes, mte_ws + reserve);
    }
    if (include_urma &&
        urma_shape_supported(world, experts, max_tokens, topk, hidden, intermediate, is_a8w4, shared_experts)) {
        max_bytes =
            std::max(max_bytes, urma_workspace_bytes(world, intermediate, topk, max_tokens, hidden, shared_experts,
                                                     shared_intermediate, experts, route_weight_before_quant, platform,
                                                     is_pod_direct_urma_machine(world, ranks_per_node)));
    }
    return max_bytes;
}

torch::Tensor allocate_timer(torch::Tensor example, const std::string& backend)
{
#ifndef DEEPEP_MEGAMOE_TIMER
    TORCH_CHECK(false, "Rebuild with DEEPEP_MEGAMOE_TIMER=ON before allocating timer");
#endif
    CheckTensor(example, 2, "timer example");
    TORCH_CHECK(backend == "mte" || backend == "urma", "Unknown MegaMoE timer backend: ", backend);
    if (backend == "urma") {
        return allocate_urma_timer(example);
    }
    return torch::zeros({AscendTimer::TOTAL_BUFFER_SIZE}, example.options().dtype(torch::kInt64));
}

}  // namespace deepep::megamoe
