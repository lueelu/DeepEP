#pragma once

#include <cstdint>

#include <torch/extension.h>

#include "common/types.h"

namespace ascend_deepep::trace {
class KernelTrace;
}

void LaunchDispatchLayoutKernel(torch::Tensor topk_idx, torch::Tensor num_tokens_per_rank,
                                torch::Tensor num_tokens_per_expert, torch::Tensor is_token_in_rank,
                                const ascend_deepep::DispatchLayoutTilingData& tiling, torch::Tensor scratch_buffer,
                                uint64_t ffts_addr, bool simt_layout = false);

void LaunchNotifyDispatchKernel(torch::Tensor num_tokens_per_rank, torch::Tensor num_tokens_per_expert,
                                torch::Tensor is_token_in_rank, torch::Tensor rank_prefix_matrix,
                                torch::Tensor channel_prefix_matrix, torch::Tensor recv_channel_prefix_matrix,
                                torch::Tensor num_recv_tokens, torch::Tensor num_recv_tokens_per_expert,
                                const c10::optional<torch::Tensor>& dispatch_plan, torch::Tensor send_head,
                                const ascend_deepep::DispatchTilingData& tiling, void* symmetric_buffer,
                                uint64_t ffts_addr, ascend_deepep::trace::KernelTrace* trace_sink);

void LaunchCachedNotifyDispatchKernel(const ascend_deepep::DispatchTilingData& tiling, uint64_t ffts_addr,
                                      ascend_deepep::trace::KernelTrace* trace_sink);

void LaunchCachedDispatchPlanKernel(torch::Tensor routes, torch::Tensor plan, torch::Tensor send_head,
                                    const ascend_deepep::DispatchTilingData& tiling, uint64_t ffts_addr);

void LaunchDispatchKernel(
    torch::Tensor x, const c10::optional<torch::Tensor>& x_scales, const c10::optional<torch::Tensor>& topk_idx,
    const c10::optional<torch::Tensor>& topk_weights, const c10::optional<torch::Tensor>& num_tokens_per_rank,
    torch::Tensor is_token_in_rank, const c10::optional<torch::Tensor>& num_tokens_per_expert, torch::Tensor recv_x,
    const c10::optional<torch::Tensor>& recv_x_scales, const c10::optional<torch::Tensor>& recv_topk_idx,
    const c10::optional<torch::Tensor>& recv_topk_weights, torch::Tensor rank_prefix_matrix,
    torch::Tensor channel_prefix_matrix, torch::Tensor recv_channel_prefix_matrix, torch::Tensor recv_src_idx,
    torch::Tensor send_head, const c10::optional<torch::Tensor>& dispatch_plan,
    const ascend_deepep::DispatchTilingData& tiling, void* symmetric_buffer, uint64_t ffts_addr, bool use_udma,
    ascend_deepep::trace::KernelTrace* trace_sink);

enum class CombinePhase { Fused, Communication, Reduction, EarlySingles, Remaining, Pipeline };

void LaunchCombineKernel(torch::Tensor x, const c10::optional<torch::Tensor>& topk_weights,
                         const c10::optional<torch::Tensor>& bias_0, const c10::optional<torch::Tensor>& bias_1,
                         torch::Tensor src_idx, torch::Tensor rank_prefix_matrix, torch::Tensor channel_prefix_matrix,
                         torch::Tensor send_head, torch::Tensor recv_x,
                         const c10::optional<torch::Tensor>& recv_topk_weights,
                         const ascend_deepep::CombineTilingData& tiling, void* symmetric_buffer, uint64_t ffts_addr,
                         bool use_udma, CombinePhase phase, bool separate_notify,
                         ascend_deepep::trace::KernelTrace* trace_sink);

void LaunchPermuteKernel(torch::Tensor x, const c10::optional<torch::Tensor>& x_scales,
                         const c10::optional<torch::Tensor>& topk_idx, const c10::optional<torch::Tensor>& topk_weights,
                         torch::Tensor expanded_x, const c10::optional<torch::Tensor>& expanded_x_scales,
                         const c10::optional<torch::Tensor>& expanded_topk_weights, torch::Tensor expert_offsets,
                         torch::Tensor actual_expert_counts, torch::Tensor recv_to_expanded_idx,
                         torch::Tensor scratch_buffer, const ascend_deepep::PermuteTilingData& tiling,
                         uint64_t ffts_addr);

void LaunchUnpermuteKernel(torch::Tensor x, const c10::optional<torch::Tensor>& topk_weights,
                           const c10::optional<torch::Tensor>& expanded_values, torch::Tensor recv_to_expanded_idx,
                           torch::Tensor unpermuted_x, const c10::optional<torch::Tensor>& unpermuted_values,
                           const ascend_deepep::UnpermuteTilingData& tiling, uint64_t ffts_addr);

void LaunchElasticBarrierKernel(int64_t block_dim, uint64_t ffts_addr, uint32_t instance_id);
