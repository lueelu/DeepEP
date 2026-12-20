// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "plan.hpp"
#include "plan_urma.hpp"

#include <cmath>
#include <limits>

#include <ATen/MemoryOverlap.h>
#include "kernel_launch.hpp"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe/common/mega_moe_bf16_layout.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/quantized/mega_moe_optimized_launch.hpp"
#include "kernels/mega_moe/quantized/mega_moe_optimized_tiling.hpp"

namespace deepep::megamoe {

std::tuple<torch::Tensor, torch::Tensor> Plan::forward(
    torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
    c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
    c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
    c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> out, bool use_optimized,
    c10::optional<double> activation_clamp, c10::optional<torch::Tensor> routed_table,
    c10::optional<torch::Tensor> shared_table, bool shared_is_nz, c10::optional<torch::Tensor> x_fp4,
    c10::optional<torch::Tensor> x_fp4_sf, c10::optional<torch::Tensor> rms_weight, double rms_eps)
{
    if (rms_weight) {
        TORCH_CHECK(use_optimized && optimized_tiling_ && optimized_tiling_->topkWeightsPrefetch &&
                        !optimized_tiling_->variableTokenCounts && !compute_replay_ && tiling_.h == 5120 &&
                        tiling_.topK == 6 && tiling_.sharedExpertNum <= 1,
                    "Fused RMSNorm requires the DeepGEMM Flash output path");
        CheckTensor(*rms_weight, 1, "rms_weight");
        TORCH_CHECK(rms_weight->device() == x.device() && rms_weight->size(0) == 5120 &&
                        rms_weight->scalar_type() == torch::kBFloat16 && std::isfinite(rms_eps) &&
                        rms_eps >= std::numeric_limits<float>::min() && rms_eps <= std::numeric_limits<float>::max(),
                    "RMSNorm requires BF16 [5120] and positive finite FP32 epsilon");
    }
    TORCH_CHECK(x_fp4.has_value() == is_a4w4_ && x_fp4_sf.has_value() == is_a4w4_,
                "Packed activation and scale must match the plan precision");
    if (urma_plan_) {
        last_launched_backend_ = "urma";
        return urma_plan_->forward(std::move(x), std::move(x_scales), std::move(topk_ids), std::move(topk_weights),
                                   std::move(weight1), std::move(weight2), std::move(weight_scales1),
                                   std::move(weight_scales2), std::move(timer), std::move(shared_weight1),
                                   std::move(shared_weight2), std::move(shared_weight_scales1),
                                   std::move(shared_weight_scales2), std::move(out), std::move(activation_clamp),
                                   std::move(routed_table), std::move(shared_table), shared_is_nz);
    }
    TORCH_CHECK(!activation_clamp.has_value() || (std::isfinite(*activation_clamp) && *activation_clamp != 0.0 &&
                                                  std::abs(*activation_clamp) <= std::numeric_limits<float>::max()),
                "encoded activation clamp must be finite nonzero FP32");
    TORCH_CHECK(use_optimized || (!requires_optimized_ && !activation_clamp.has_value() && !compute_replay_),
                "The requested MegaMoE mode requires the optimized kernel");
    TORCH_CHECK(!local_buffer_.defined() || compute_replay_,
                "Local compute requires prepare_local_compute before forward; communication is forbidden");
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
                        x_scales->sizes() == torch::IntArrayRef({x.size(0), CeilDiv(x.size(1), int64_t{32})}),
                    "x_scales must be E8M0 [BS, H/32]");
    }
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32, "topk_ids must be int32");
    TORCH_CHECK(topk_weights.scalar_type() == torch::kFloat32, "topk_weights must be float32");
    const bool is_a8w4 = weight1.scalar_type() == torch::kUInt8;
    if (timer.has_value()) {
#ifndef DEEPEP_MEGAMOE_TIMER
        TORCH_CHECK(false, "Rebuild with DEEPEP_MEGAMOE_TIMER=ON before passing timer");
#endif
        TORCH_CHECK(is_a8w4, "MegaMoE timer is supported only by the A8W4 wave kernel");
        CheckTensor(*timer, 1, "timer");
        TORCH_CHECK(timer->scalar_type() == torch::kInt64, "timer must be int64");
        TORCH_CHECK(timer->numel() == AscendTimer::TOTAL_BUFFER_SIZE, "timer must contain exactly ",
                    AscendTimer::TOTAL_BUFFER_SIZE, " int64 values");
    }
    TORCH_CHECK(weight2.scalar_type() == weight1.scalar_type(), "weight1 and weight2 must use the same dtype");
    TORCH_CHECK(is_a8w4 || weight1.scalar_type() == c10::ScalarType::Float8_e4m3fn,
                "weight1/weight2 must be packed E2M1 uint8 (A8W4) or FP8 E4M3 (A8W8)");
    TORCH_CHECK(weight_scales1.scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                    weight_scales2.scalar_type() == c10::ScalarType::Float8_e8m0fnu,
                "weight scales must be FP8 E8M0 tensors");
    for (const auto* tensor : {&topk_ids, &topk_weights, &weight1, &weight2, &weight_scales1, &weight_scales2}) {
        TORCH_CHECK(tensor->device() == x.device(), "MegaMoE tensors must be on the same NPU");
    }
    for (const auto* tensor : {&x_scales, &timer, &out, &routed_table, &shared_table}) {
        TORCH_CHECK(!tensor->has_value() || tensor->value().device() == x.device(),
                    "optional MegaMoE tensors must be on the same NPU");
    }
    if (routed_table.has_value()) {
        CheckTensor(*routed_table, 2, "routed_table");
        TORCH_CHECK(routed_table->scalar_type() == torch::kInt64 && routed_table->size(0) == 4 &&
                        routed_table->size(1) == tiling_.moeExpertPerRank,
                    "routed_table must be int64 [4, local_experts]");
    }
    const int64_t bs = x.size(0), h = x.size(1), topk = topk_ids.size(1);
    const int64_t experts = routed_table.has_value() ? routed_table->size(1) : weight1.size(0);
    const int64_t stored_experts = routed_table.has_value() ? 1 : experts;
    const int64_t hidden = weight1.size(1);
    TORCH_CHECK(weight1.size(0) == stored_experts, "weight1 leading dimension does not match routed_table mode");
    TORCH_CHECK(bs > 0 && h >= 1024 && h <= 8192 && h % 32 == 0, "invalid x shape for A5 MegaMoE");
    TORCH_CHECK(topk >= 1 && topk <= 32 && topk_ids.sizes() == topk_weights.sizes() && topk_ids.size(0) == bs,
                "top-k tensors must have matching [bs, topk] shapes");
    TORCH_CHECK(hidden >= 512 && hidden <= 8192 && hidden % 256 == 0, "invalid weight1 hiddenDim");
    const int64_t weight1_last = is_a8w4 ? h / 2 : h;
    const int64_t weight2_last = is_a8w4 ? hidden / 4 : hidden / 2;
    TORCH_CHECK(weight1.size(2) == weight1_last,
                is_a8w4 ? "packed A8W4 weight1 shape must be [local_experts, hiddenDim, h/2]"
                        : "A8W8 weight1 shape must be [local_experts, hiddenDim, h]");
    TORCH_CHECK(weight2.sizes() == torch::IntArrayRef({stored_experts, h, weight2_last}),
                is_a8w4 ? "packed A8W4 weight2 shape must be [local_experts, h, hiddenDim/4]"
                        : "A8W8 weight2 shape must be [local_experts, h, hiddenDim/2]");
    TORCH_CHECK(weight_scales1.sizes() == torch::IntArrayRef({stored_experts, hidden, CeilDiv(h, int64_t{64}), 2}),
                "weight_scales1 shape must be [local_experts, hiddenDim, ceil(h/64), 2]");
    TORCH_CHECK(weight_scales2.sizes() == torch::IntArrayRef({stored_experts, h, CeilDiv(hidden / 2, int64_t{64}), 2}),
                "weight_scales2 shape must be [local_experts, h, ceil(hiddenDim/2/64), 2]");
    TORCH_CHECK(x.device() == workspace_.device() && bs == tiling_.bs && h == tiling_.h &&
                    hidden == tiling_.hiddenDim && topk == tiling_.topK && experts == tiling_.moeExpertPerRank &&
                    is_a8w4 == (tiling_.groupedMatmulMode == MegaMoeImpl::GROUPED_MATMUL_MODE_A8W4),
                "Input/device/weights differ from the prepared plan");

    if (is_a4w4_) {
        TORCH_CHECK(use_optimized && prequantized && !routed_table && !shared_table && !shared_is_nz &&
                        !compute_replay_ && (!activation_clamp || *activation_clamp > 0.0),
                    "A4W4 requires native ND weights, independent input scales and hard clamp");
        CheckTensor(*x_fp4, 2, "x_fp4");
        CheckTensor(*x_fp4_sf, 2, "x_fp4_sf");
        TORCH_CHECK(x_fp4->device() == x.device() && x_fp4_sf->device() == x.device() &&
                        x_fp4->scalar_type() == torch::kUInt8 && x_fp4->sizes() == torch::IntArrayRef({bs, h / 2}) &&
                        x_fp4_sf->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                        x_fp4_sf->sizes() == torch::IntArrayRef({bs, h / 32}),
                    "A4W4 needs packed uint8 [BS,H/2] and E8M0 [BS,H/32] on the plan device");
    }
    const bool has_shared = shared_weight1.has_value();
    TORCH_CHECK(shared_weight2.has_value() == has_shared && shared_weight_scales1.has_value() == has_shared &&
                    shared_weight_scales2.has_value() == has_shared,
                "all four shared weight and scale tensors must be supplied together");
    TORCH_CHECK(!shared_table.has_value() || has_shared, "shared_table requires shared weights");
    int64_t shared_experts = 0;
    bool shared_weight_fp8 = false;
    if (has_shared) {
        TORCH_CHECK(is_a8w4, "shared experts currently require A8W4 weights");
        CheckTensor(*shared_weight1, 3, "shared_weight1");
        CheckTensor(*shared_weight2, 3, "shared_weight2");
        CheckTensor(*shared_weight_scales1, 4, "shared_weight_scales1");
        CheckTensor(*shared_weight_scales2, 4, "shared_weight_scales2");
        if (shared_table.has_value()) {
            CheckTensor(*shared_table, 2, "shared_table");
            TORCH_CHECK(shared_table->scalar_type() == torch::kInt64 && shared_table->size(0) == 4 &&
                            shared_table->size(1) == tiling_.sharedExpertNum,
                        "shared_table must be int64 [4, shared_experts]");
            shared_experts = shared_table->size(1);
        } else {
            shared_experts = shared_weight1->size(0);
        }
        const int64_t stored_shared = shared_table.has_value() ? 1 : shared_experts;
        TORCH_CHECK(shared_experts > 0 && shared_experts <= std::numeric_limits<uint32_t>::max(),
                    "shared expert count must be positive and fit uint32");
        for (const auto* tensor :
             {&*shared_weight1, &*shared_weight2, &*shared_weight_scales1, &*shared_weight_scales2}) {
            TORCH_CHECK(tensor->device() == x.device(), "shared tensors must be on the same device as x");
        }
        const auto shared_dtype = shared_weight1->scalar_type();
        shared_weight_fp8 = shared_dtype == c10::ScalarType::Float8_e4m3fn;
        TORCH_CHECK(
            (shared_dtype == torch::kUInt8 || shared_weight_fp8) && shared_weight2->scalar_type() == shared_dtype,
            "shared weights must use the same dtype, packed E2M1 uint8 or FP8 E4M3 NZ storage");
        TORCH_CHECK(shared_weight_scales1->scalar_type() == c10::ScalarType::Float8_e8m0fnu &&
                        shared_weight_scales2->scalar_type() == c10::ScalarType::Float8_e8m0fnu,
                    "shared weight scales must be FP8 E8M0");
        const int64_t packing = shared_weight_fp8 ? 1 : 2;
        TORCH_CHECK(shared_weight1->sizes() == torch::IntArrayRef({stored_shared, hidden, h / packing}) &&
                        shared_weight2->sizes() == torch::IntArrayRef({stored_shared, h, (hidden / 2) / packing}),
                    "shared weights must match routed H and hiddenDim with the selected packing");
        TORCH_CHECK(
            shared_weight_scales1->sizes() == torch::IntArrayRef({stored_shared, hidden, CeilDiv(h, int64_t{64}), 2}) &&
                shared_weight_scales2->sizes() ==
                    torch::IntArrayRef({stored_shared, h, CeilDiv(hidden / 2, int64_t{64}), 2}),
            "shared scales must match [S, N, ceil(K/64), 2] for each shared weight");
    }

    TORCH_CHECK(shared_experts == tiling_.sharedExpertNum, "Shared experts differ from the prepared plan");
    if (use_optimized) {
        TORCH_CHECK(optimized_available(), "The optimized MegaMoE kernel is unavailable for this plan");
        TORCH_CHECK(!has_shared || shared_weight_fp8, "The optimized MegaMoE kernel requires FP8 shared weights");
    }
    torch::Tensor y = out.has_value() ? *out : torch::empty(x.sizes(), x.options().dtype(torch::kBFloat16));
    CheckTensor(y, 2, "out");
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16 && y.sizes() == x.sizes(), "out must be BF16 [BS, H]");
    torch::Tensor expert_tokens =
        compute_replay_ ? replay_counts_ : torch::empty({experts}, x.options().dtype(torch::kInt32));

    const auto stream = c10_npu::getCurrentNPUStream();
    auto ptr = [](const torch::Tensor& tensor) { return static_cast<uint8_t*>(tensor.data_ptr()); };
    auto opt = [&](const c10::optional<torch::Tensor>& tensor) { return tensor ? ptr(*tensor) : nullptr; };
    last_launched_backend_ = use_optimized ? "mte_optimized" : "mte_legacy";
    const auto* tiling = use_optimized ? reinterpret_cast<const uint8_t*>(optimized_tiling_.get())
                                       : reinterpret_cast<const uint8_t*>(&tiling_);
    MegaMoeTilingData local_legacy_tiling;
    MegaMoeOptimizedTilingData local_opt_tiling;
    if (use_optimized && (activation_clamp || routed_table || shared_table)) {
        local_opt_tiling = *optimized_tiling_;
        if (activation_clamp) local_opt_tiling.clampLimit = static_cast<float>(*activation_clamp);
        local_opt_tiling.isPerExpertWeightTensor = routed_table.has_value();
        local_opt_tiling.sharedWeightList = shared_table.has_value();
        tiling = reinterpret_cast<const uint8_t*>(&local_opt_tiling);
    } else if (!use_optimized && (routed_table || shared_table)) {
        local_legacy_tiling = tiling_;
        local_legacy_tiling.isPerExpertWeightTensor = routed_table.has_value();
        local_legacy_tiling.sharedWeightList = shared_table.has_value();
        tiling = reinterpret_cast<const uint8_t*>(&local_legacy_tiling);
    }
    uint8_t* w1_ptr = ptr(weight1);
    uint8_t* w2_ptr = ptr(weight2);
    uint8_t* s1_ptr = ptr(weight_scales1);
    uint8_t* s2_ptr = ptr(weight_scales2);
    if (routed_table.has_value()) {
        auto* rows = routed_table->data_ptr<int64_t>();
        w1_ptr = reinterpret_cast<uint8_t*>(rows);
        w2_ptr = reinterpret_cast<uint8_t*>(rows + experts);
        s1_ptr = reinterpret_cast<uint8_t*>(rows + 2 * experts);
        s2_ptr = reinterpret_cast<uint8_t*>(rows + 3 * experts);
    }
    uint8_t* sw1_ptr = opt(shared_weight1);
    uint8_t* sw2_ptr = opt(shared_weight2);
    uint8_t* ss1_ptr = opt(shared_weight_scales1);
    uint8_t* ss2_ptr = opt(shared_weight_scales2);
    if (shared_table.has_value()) {
        auto* rows = shared_table->data_ptr<int64_t>();
        sw1_ptr = reinterpret_cast<uint8_t*>(rows);
        sw2_ptr = reinterpret_cast<uint8_t*>(rows + shared_experts);
        ss1_ptr = reinterpret_cast<uint8_t*>(rows + 2 * shared_experts);
        ss2_ptr = reinterpret_cast<uint8_t*>(rows + 3 * shared_experts);
    }
    const bool launch_flag = use_optimized ? compute_replay_ : shared_weight_fp8;
    if (use_optimized) {
        mega_moe_optimized_kernel_do(
            platform_.block_dim, platform_.ub, stream.stream(), is_a8w4, ptr(context_), ptr(x), opt(x_scales),
            ptr(topk_ids), ptr(topk_weights), w1_ptr, w2_ptr, s1_ptr, s2_ptr, sw1_ptr, sw2_ptr, ss1_ptr, ss2_ptr, ptr(y),
            ptr(expert_tokens), ptr(workspace_), opt(timer), tiling, ffts_, launch_flag, opt(x_fp4), opt(x_fp4_sf),
            opt(rms_weight), static_cast<float>(rms_eps));
    } else {
        mega_moe_kernel_do(platform_.block_dim, platform_.ub, stream.stream(), is_a8w4, ptr(context_), ptr(x), opt(x_scales),
           ptr(topk_ids), ptr(topk_weights), w1_ptr, w2_ptr, s1_ptr, s2_ptr, sw1_ptr, sw2_ptr, ss1_ptr, ss2_ptr, ptr(y),
           ptr(expert_tokens), ptr(workspace_), opt(timer), tiling, ffts_, launch_flag);
    }
    // The direct kernel launch bypasses the PyTorch dispatcher; record that
    // every argument remains live until the current NPU stream reaches it.
    for (const auto* tensor : {&x, &topk_ids, &topk_weights, &weight1, &weight2, &weight_scales1, &weight_scales2,
                               &workspace_, &context_, &y, &expert_tokens}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    for (const auto* opt_tensor : {&timer, &routed_table, &shared_table, &x_fp4, &x_fp4_sf, &rms_weight}) {
        if (opt_tensor->has_value()) {
            c10_npu::NPUCachingAllocator::recordStream(opt_tensor->value().storage().data_ptr(), stream);
        }
    }
    if (has_shared) {
        for (const auto* tensor :
             {&*shared_weight1, &*shared_weight2, &*shared_weight_scales1, &*shared_weight_scales2}) {
            c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
        }
    }
    if (x_scales) {
        c10_npu::NPUCachingAllocator::recordStream(x_scales->storage().data_ptr(), stream);
    }
    if (local_buffer_.defined()) {
        c10_npu::NPUCachingAllocator::recordStream(local_buffer_.storage().data_ptr(), stream);
    }
    if (use_optimized && is_a8w4 && !is_a4w4_ && !has_shared) {
        replay_counts_ = expert_tokens;
    } else {
        replay_counts_ = torch::Tensor();
    }
    return {y, expert_tokens};
}

}  // namespace deepep::megamoe

namespace deepep::megamoe::bf16 {
namespace {

torch::Tensor AllocateTrainingSavedState(const MegaMoeBF16Impl::TrainingSavedStateLayout& savedStateLayout,
                                         const torch::Tensor& like)
{
    // The compact ordinary-BF16 layout begins at cumsumOffset=0. Embedded
    // layouts still skip their ptrA payload here. Keep only
    // the metadata/control portion zero-initialized; gate/up planes are written
    // by every valid forward tile.
    const uint64_t initOffset = savedStateLayout.cumsumOffset;
    const uint64_t initBytes = savedStateLayout.legacyBytes - initOffset;
    TORCH_CHECK(savedStateLayout.ptrAOffset <= initOffset && initOffset <= savedStateLayout.legacyBytes &&
                    savedStateLayout.legacyBytes <= savedStateLayout.totalBytes &&
                    savedStateLayout.totalBytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "invalid MegaMoe BF16 training saved-state initialization range");

    auto savedState =
        torch::empty({static_cast<int64_t>(savedStateLayout.totalBytes)}, like.options().dtype(torch::kUInt8));
    savedState.narrow(0, static_cast<int64_t>(initOffset), static_cast<int64_t>(initBytes)).zero_();
    return savedState;
}

}  // namespace

ForwardResult BF16Plan::forward(torch::Tensor out, torch::Tensor x, torch::Tensor topkIds, torch::Tensor topkWeights,
                                torch::Tensor weight1, torch::Tensor weight2, int64_t maxRecvTokens,
                                double activationBeta1, const std::string& save_gmm1_output, bool captureTimer,
                                bool saveDispatchedX, const std::string& activation, double activationBeta2)
{
    TORCH_CHECK(address_ != 0, "training operator has been closed");
    TORCH_CHECK(out.defined(), "y must be a defined output tensor");
    const torch::Tensor timer =
        captureTimer ? AllocateTimer(x, topkWeights, weight1, weight2, maxRecvTokens, 0, save_gmm1_output)
                     : torch::Tensor();
    auto context = Context(x);
    CheckTensor(x, 2, "x");
    CheckTensor(topkIds, 2, "topk_ids");
    CheckTensor(topkWeights, 2, "topk_weights");
    CheckTensor(weight1, 3, "weight1");
    CheckTensor(weight2, 3, "weight2");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(topkIds.scalar_type() == torch::kInt32, "topk_ids must be int32");
    const auto topkWeightType = TopkWeightType(topkWeights.scalar_type());
    const auto topkWeightBytes = MegaMoeBF16Impl::TopkWeightBytes(topkWeightType);
    TORCH_CHECK(weight1.scalar_type() == torch::kBFloat16, "weight1 must be bfloat16");
    TORCH_CHECK(weight2.scalar_type() == torch::kBFloat16, "weight2 must be bfloat16");
    TORCH_CHECK(topkWeights.sizes() == topkIds.sizes(), "topk_weights shape must match topk_ids");
    TORCH_CHECK(x.size(0) == topkIds.size(0), "x and topk_ids must have the same token count");

    CheckTensor(out, 2, "y");
    TORCH_CHECK(out.scalar_type() == x.scalar_type() && out.device() == x.device() && out.sizes() == x.sizes(),
                "y must have the same BF16 shape and NPU device as x");
    at::assert_no_internal_overlap(out);
    for (const auto* input : {&context, &x, &topkIds, &topkWeights, &weight1, &weight2}) {
        at::assert_no_overlap(out, *input);
    }

    const int64_t m = x.size(0);
    const int64_t k = x.size(1);
    const int64_t topk = topkIds.size(1);
    const int64_t expertPerRank = weight1.size(0);
    const auto weightLayout = ResolveWeightLayout(weight1, weight2, k);
    const int64_t n = weightLayout.n;
    const auto tiling = TilingForCall(m, k, n, topk, expertPerRank, maxRecvTokens, activationBeta1,
                                      weight_before_gmm2_ ? save_gmm1_output : "none", topkWeightType,
                                      weightLayout.transW, activation, activationBeta2);

    const auto savedStateLayout = MakeSavedStateLayout(tiling, k, n, maxRecvTokens);
    const MegaMoeBF16Impl::DispatchOutputLayout dispatchOutputLayout(k, maxRecvTokens, topkWeightBytes);
    // Both unpermute implementations overwrite every output token row once.
    // ExpertTokenNumCopyOut likewise writes all local-expert entries, so these
    // returned tensors do not need a device-wide pre-clear.
    auto expertTokenNums = torch::empty({expertPerRank}, topkIds.options().dtype(torch::kInt32));
    // Inference uses only the working route indices and prefixes up to this offset.
    auto routingState = weight_before_gmm2_
                            ? AllocateTrainingSavedState(savedStateLayout, x)
                            : torch::zeros({static_cast<int64_t>(savedStateLayout.savedTokenCountsOffset)},
                                           x.options().dtype(torch::kUInt8));
    torch::Tensor dispatchOutput;
    if (weight_before_gmm2_ && saveDispatchedX) {
        dispatchOutput =
            torch::empty({static_cast<int64_t>(dispatchOutputLayout.totalBytes)}, x.options().dtype(torch::kUInt8));
    }
    ClearWindowControl();

    const auto stream = c10_npu::getCurrentNPUStream();
    auto ptr = [](const torch::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    const uint32_t block_dim = platform_.aic;
    if (timer.defined()) {
        mega_moe_bf16_forward_timer_kernel_do(block_dim, stream.stream(), ptr(context), ptr(x), ptr(topkIds),
                                              ptr(topkWeights), ptr(weight1), ptr(weight2), ptr(out),
                                              ptr(expertTokenNums), ptr(routingState),
                                              dispatchOutput.defined() ? ptr(dispatchOutput) : nullptr, ptr(workspace_),
                                              reinterpret_cast<const uint8_t*>(&tiling), ffts_addr_, ptr(timer));
    } else {
        mega_moe_bf16_forward_kernel_do(block_dim, stream.stream(), ptr(context), ptr(x), ptr(topkIds),
                                        ptr(topkWeights), ptr(weight1), ptr(weight2), ptr(out), ptr(expertTokenNums),
                                        ptr(routingState), dispatchOutput.defined() ? ptr(dispatchOutput) : nullptr,
                                        ptr(workspace_), reinterpret_cast<const uint8_t*>(&tiling), ffts_addr_);
    }
    // The remaining outputs and scratch were allocated on the kernel stream.
    for (const auto* tensor : {&x, &topkIds, &topkWeights, &weight1, &weight2, &out}) {
        c10_npu::NPUCachingAllocator::recordStream(tensor->storage().data_ptr(), stream);
    }
    if (stream.unwrap() != context_stream_) {
        c10_npu::NPUCachingAllocator::recordStream(context.storage().data_ptr(), stream);
    }
    if (stream.unwrap() != workspace_stream_) {
        c10_npu::NPUCachingAllocator::recordStream(workspace_.storage().data_ptr(), stream);
    }
    if (weight_before_gmm2_) {
        RememberAllocation(routingState);
        if (dispatchOutput.defined()) RememberAllocation(dispatchOutput);
    }
    return {out, expertTokenNums, weight_before_gmm2_ ? routingState : torch::Tensor(), dispatchOutput, timer};
}

}  // namespace deepep::megamoe::bf16
