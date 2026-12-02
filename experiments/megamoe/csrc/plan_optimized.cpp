// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "plan_optimized.hpp"
#include "plan.hpp"

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

#include <acl/acl.h>
#include "check.hpp"
#include "csrc/kernels/common/mega_moe_wave_math.hpp"
#include "kernels/mega_moe/quantized/mega_moe_optimized_tiling.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_schedule_policy.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_workspace.hpp"
#include "plan_quantized_buffers.hpp"

namespace deepep::megamoe {
namespace {

namespace optimized = MegaMoeOptimizedImpl;

uint32_t DispatchCopyBytes(const MegaMoeOptimizedTilingData& t)
{
    // The optimized communication record reserves 32 bytes for route weights.
    return AlignUp(t.h, 256U) + AlignUp(CeilDiv(t.h, 32U), 32U) + 32U;
}

void SetSendMaskConfigs(MegaMoeOptimizedTilingData& t, uint64_t flag_elements, uint32_t ub)
{
    const uint32_t reset_per_core = static_cast<uint32_t>(CeilDiv(flag_elements, t.blockAivNum));
    const uint32_t reset_count =
        std::min(reset_per_core, static_cast<uint32_t>(MegaMoeOptimized::DISPATCH_RESET_BATCH));
    const uint32_t reset_bytes = AlignUp(reset_count, uint32_t{optimized::INT32_PER_256B}) * 4U;
    const uint32_t quant_out = DispatchCopyBytes(t);
    const uint32_t quant_in = AlignUp(t.h, 128U) * 2U;
    const auto input_mode =
        optimized::SelectInputPreparationMode(t.groupedMatmulMode == optimized::GROUPED_MATMUL_MODE_A8W4,
                                              t.sharedExpertNum, t.bs, t.variableTokenCounts != 0U);
    const uint32_t route_cores =
        input_mode == optimized::InputPreparationMode::Aiv1RouteOverlap ? t.aicNum : t.blockAivNum;
    const uint32_t max_experts = optimized::CalcSendMaskExpertCapacity(&t, route_cores);
    const uint32_t accumulator = AlignUp(max_experts * 4U, 32U);
    const uint32_t fixed = reset_bytes + 2048U + 2U * quant_out + 2U * quant_in + accumulator;
    const uint32_t experts = t.epWorldSize * t.moeExpertPerRank;
    const uint32_t base = experts / route_cores;
    const bool rail = optimized::UseDecodeRailRouting(&t);
    t.sendMaskCoreCountWithExtraExpert = experts % route_cores;
    using Config = MegaMoeOptimized::MegaMoeSendMaskBufferConfig;
    t.sendMaskConfigForCoreWithExtraExpert =
        quantized_buffers::SendMaskConfig<Config>(t, fixed, rail ? max_experts : base + 1U, ub);
    t.sendMaskConfigForCoreWithoutExtraExpert =
        quantized_buffers::SendMaskConfig<Config>(t, fixed, rail ? max_experts : base, ub);
}

}  // namespace

OptimizedPlan MakeOptimizedPlan(uint32_t bs, uint32_t h, uint32_t hidden_dim, uint32_t topk, uint32_t local_experts,
                                uint32_t world, uint32_t max_tokens, uint32_t max_recv, bool is_a8w4,
                                uint32_t shared_experts, uint32_t ranks_per_node, const PlatformInfo& platform,
                                bool route_weight_before_quant, bool variable_token_counts, bool enable_wave_ring)
{
    static_assert(sizeof(MegaMoeOptimizedTilingData) == 224, "Optimized MegaMoE tiling ABI changed");
    auto tiling = std::make_shared<MegaMoeOptimizedTilingData>();
    auto& t = *tiling;
    t.moeExpertPerRank = local_experts;
    t.bs = bs;
    t.h = h;
    t.hiddenDim = hidden_dim;
    t.epWorldSize = world;
    t.blockNumPerEP = std::max(1U, platform.aic / world);
    t.maxOutputSize = max_recv;
    t.topK = topk;
    t.aicNum = platform.aic;
    t.blockAivNum = platform.aiv;
    t.combineQuantMode = optimized::COMBINE_NO_QUANT;
    t.clampLimit = std::numeric_limits<float>::max();
    t.groupedMatmulMode = is_a8w4 ? optimized::GROUPED_MATMUL_MODE_A8W4 : optimized::GROUPED_MATMUL_MODE_GENERAL;
    t.topoType = optimized::TOPO_TYPE_MTE;
    t.sharedExpertNum = shared_experts;
    t.topkWeightsPrefetch = route_weight_before_quant ? 1 : 0;
    t.actMode = static_cast<uint8_t>(optimized::MegaMoeActMode::SWIGLU);
    t.actSubMode = static_cast<uint8_t>(optimized::MegaMoeActSubMode::DEFAULT);
    t.activationAlpha = 1.0F;
    t.activationBeta = 1.0F;
    t.mGroupsPerWave = optimized::CalcWaveMGroupsPerWave(is_a8w4, bs, hidden_dim, h, platform.aic);
    const uint32_t rows_per_wave = t.mGroupsPerWave * optimized::L1_TILE_M_256;
    if (enable_wave_ring && is_a8w4 && bs > optimized::W4A8_SMALL_BATCH_MAX_TOKENS &&
        MegaMoeImpl::WaveScratchRows(max_recv, rows_per_wave) < max_recv) {
        t.scratchWaveSlots = MegaMoeImpl::kWaveScratchSlots;
    }
    t.numMaxTokensPerRank = max_tokens;
    t.dispatchRanksPerNode = ranks_per_node;
    t.variableTokenCounts = variable_token_counts ? 1U : 0U;
    t.dispatchBufferConfig = quantized_buffers::DispatchConfig<MegaMoeOptimized::MegaMoeDispatchBufferConfig>(
        t, DispatchCopyBytes(t), platform.ub);
    const optimized::WorkspaceInfo layout(nullptr, &t);
    SetSendMaskConfigs(t, layout.flagResetElementCount, platform.ub);
    quantized_buffers::SetUnpermuteConfigs<MegaMoeOptimized::MegaMoeUnpermuteBufferConfig>(t, platform.ub);
    return {std::move(tiling), layout.workspaceSize};
}

int64_t OptimizedBufferSize(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden)
{
    const optimized::PeermemSizeParams params{tokens, topk, hidden, experts, world, 2, 1, true};
    return AlignUp<int64_t>(optimized::EXCEPTION_DUMP_REGION_SIZE + optimized::CalcPeermemLeastSize(params), 2LL << 20);
}

void Plan::enable_compute_replay()
{
    TORCH_CHECK(optimized_available() && tiling_.groupedMatmulMode == optimized::GROUPED_MATMUL_MODE_A8W4 &&
                    tiling_.sharedExpertNum == 0,
                "Compute replay requires the optimized W4A8 kernel with no shared experts");
    TORCH_CHECK(optimized_tiling_->scratchWaveSlots == 0, "Compute replay requires the full routed workspace");
    TORCH_CHECK(replay_counts_.defined(), "Compute replay requires a complete priming forward first");
    ASCEND_DEEPEP_CHECK_ACL(aclrtSynchronizeDevice());
    compute_replay_ = true;
}

void Plan::disable_compute_replay()
{
    compute_replay_ = false;
    replay_counts_ = torch::Tensor();
}

void Plan::prepare_local_compute(torch::Tensor data, torch::Tensor scales, torch::Tensor counts)
{
    TORCH_CHECK(local_buffer_.defined(), "prepare_local_compute requires a local-only Plan");
    CheckTensor(data, 2, "local dispatched data");
    CheckTensor(scales, 2, "local dispatched scales");
    TORCH_CHECK(data.device() == workspace_.device() && scales.device() == workspace_.device(),
                "Local input must be on the Plan device");
    TORCH_CHECK(data.element_size() == 1 && scales.element_size() == 1 && data.size(1) == tiling_.h &&
                    scales.size(0) == data.size(0) && scales.size(1) == tiling_.h / 32 &&
                    data.size(0) <= tiling_.maxOutputSize,
                "Local input must be packed E4M3 [rows,H] and E8M0 [rows,H/32] within workspace capacity");
    TORCH_CHECK(counts.defined() && counts.device().is_cpu() && counts.scalar_type() == torch::kInt32 &&
                    counts.dim() == 1 && counts.is_contiguous() && counts.numel() == tiling_.moeExpertPerRank,
                "Local counts must be contiguous CPU int32 [local_experts]");
    int64_t rows = 0;
    const auto* count_data = counts.data_ptr<int32_t>();
    for (int64_t expert = 0; expert < counts.numel(); ++expert) {
        TORCH_CHECK(count_data[expert] >= 0, "Negative local expert count: expert=", expert);
        rows += count_data[expert];
    }
    TORCH_CHECK(rows > 0 && rows == data.size(0), "Local counts sum must match nonempty dispatched rows");
    ASCEND_DEEPEP_CHECK_ACL(aclrtSynchronizeDevice());
    compute_replay_ = false;
    replay_counts_ = torch::Tensor();
    local_rows_ = 0;

    const optimized::WorkspaceInfo info(static_cast<uint8_t*>(workspace_.data_ptr()), optimized_tiling_.get());
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpy(info.dispatchRevDataPtr, data.nbytes(), data.data_ptr(), data.nbytes(),
                                        ACL_MEMCPY_DEVICE_TO_DEVICE));
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpy(info.dispatchRevScalePtr, scales.nbytes(), scales.data_ptr(), scales.nbytes(),
                                        ACL_MEMCPY_DEVICE_TO_DEVICE));

    // The MTE count table gives each AIC a copy of all local expert counts.
    const int64_t stride = AlignUp<int64_t>(counts.numel(), optimized::INT_CACHELINE);
    std::vector<int32_t> block_counts(platform_.aic * stride, 0);
    for (uint32_t block = 0; block < platform_.aic; ++block) {
        std::copy_n(count_data, counts.numel(), block_counts.data() + block * stride);
    }
    const size_t bytes = block_counts.size() * sizeof(int32_t);
    ASCEND_DEEPEP_CHECK_ACL(
        aclrtMemcpy(info.expertRevTokenNumsPtr, bytes, block_counts.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    // BF16 0xffff is NaN, so incomplete GMM2 output cannot look like a successful replay.
    const size_t output_bytes = rows * static_cast<int64_t>(tiling_.h) * sizeof(uint16_t);
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemset(info.gmm2MmadResPtr, output_bytes, 0xff, output_bytes));
    replay_counts_ = counts.to(workspace_.device());
    local_rows_ = rows;
    compute_replay_ = true;
}

torch::Tensor Plan::local_compute_output()
{
    TORCH_CHECK(local_buffer_.defined() && compute_replay_, "Local compute not prepared");
    auto result =
        torch::empty({local_rows_, static_cast<int64_t>(tiling_.h)}, workspace_.options().dtype(torch::kBFloat16));
    ASCEND_DEEPEP_CHECK_ACL(aclrtSynchronizeDevice());
    const optimized::WorkspaceInfo info(static_cast<uint8_t*>(workspace_.data_ptr()), optimized_tiling_.get());
    ASCEND_DEEPEP_CHECK_ACL(aclrtMemcpy(result.data_ptr(), result.nbytes(), info.gmm2MmadResPtr, result.nbytes(),
                                        ACL_MEMCPY_DEVICE_TO_DEVICE));
    return result;
}

}  // namespace deepep::megamoe
