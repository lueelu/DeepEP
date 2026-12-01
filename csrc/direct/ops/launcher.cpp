#include "launcher.h"
#include "runtime/fault_trace.hpp"

#include <acl/acl.h>
#include <cstdlib>
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "common/launch.h"

namespace {

aclrtStream GetCurrentAclStream()
{
    return c10_npu::getCurrentNPUStream().stream();
}

uint8_t* BytePtr(void* ptr)
{
    return static_cast<uint8_t*>(ptr);
}

uint8_t* OptionalTensorPtr(const c10::optional<torch::Tensor>& tensor)
{
    return tensor.has_value() ? BytePtr(tensor->data_ptr()) : nullptr;
}

void RecordTensor(deepep::fault::Launch& launch, const char* name, const torch::Tensor& tensor)
{
    if (!launch.config.address || !tensor.defined()) return;
    // Bounds describe the allocation, not numel()*element_size(): views can
    // have offsets/strides and access a larger extent than their logical size.
    const auto storage = tensor.storage();
    launch.Region(name, storage.data_ptr().get(), storage.nbytes());
}

void RecordTensor(deepep::fault::Launch& launch, const char* name,
                  const c10::optional<torch::Tensor>& tensor)
{
    if (tensor.has_value()) RecordTensor(launch, name, *tensor);
}

}  // namespace

void LaunchDispatchLayoutKernel(torch::Tensor topk_idx, torch::Tensor num_tokens_per_rank,
                                torch::Tensor num_tokens_per_expert, torch::Tensor is_token_in_rank,
                                const ascend_deepep::DispatchLayoutTilingData& tiling, torch::Tensor scratch_buffer,
                                uint64_t ffts_addr, bool simt_layout)
{
    aclrtStream stream = GetCurrentAclStream();
    auto launch = simt_layout ? &dispatch_layout_simt_kernel_do : &dispatch_layout_kernel_do;
    launch(tiling.block_dim, stream, BytePtr(topk_idx.data_ptr()), BytePtr(scratch_buffer.data_ptr()),
           BytePtr(num_tokens_per_rank.data_ptr()), BytePtr(num_tokens_per_expert.data_ptr()),
           BytePtr(is_token_in_rank.data_ptr()),
           reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::DispatchLayoutTilingData*>(&tiling)), ffts_addr);
}

void LaunchNotifyDispatchKernel(torch::Tensor num_tokens_per_rank, torch::Tensor num_tokens_per_expert,
                                torch::Tensor is_token_in_rank, torch::Tensor rank_prefix_matrix,
                                torch::Tensor channel_prefix_matrix, torch::Tensor recv_channel_prefix_matrix,
                                torch::Tensor num_recv_tokens, torch::Tensor num_recv_tokens_per_expert,
                                const c10::optional<torch::Tensor>& dispatch_plan, torch::Tensor send_head,
                                const ascend_deepep::DispatchTilingData& input_tiling, void* symmetric_buffer,
                                uint64_t ffts_addr)
{
    TORCH_CHECK(!std::getenv("DEEPEP_FAULT_TRACE_DIR") ||
                    c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                "fault tracing requires eager execution");
    auto tiling = input_tiling;
    deepep::fault::Launch fault_launch(tiling.instance_id, tiling.rank, tiling.block_dim,
        GetCurrentAclStream(), "LaunchNotifyDispatchKernel");
    tiling.fault_trace = fault_launch.config;
    deepep_fault_shape(fault_launch.config, tiling.world_size, tiling.num_tokens, tiling.hidden,
                       tiling.num_topk, tiling.num_channels);

    RecordTensor(fault_launch, "num_tokens_per_rank", num_tokens_per_rank);
    RecordTensor(fault_launch, "num_tokens_per_expert", num_tokens_per_expert);
    RecordTensor(fault_launch, "is_token_in_rank", is_token_in_rank);
    RecordTensor(fault_launch, "rank_prefix_matrix", rank_prefix_matrix);
    RecordTensor(fault_launch, "channel_prefix_matrix", channel_prefix_matrix);
    RecordTensor(fault_launch, "recv_channel_prefix_matrix", recv_channel_prefix_matrix);
    RecordTensor(fault_launch, "num_recv_tokens", num_recv_tokens);
    RecordTensor(fault_launch, "num_recv_tokens_per_expert", num_recv_tokens_per_expert);
    RecordTensor(fault_launch, "dispatch_plan", dispatch_plan);
    RecordTensor(fault_launch, "send_head", send_head);
    deepep_fault_tiling(fault_launch.config, &tiling, sizeof(tiling));

    TORCH_CHECK(symmetric_buffer != nullptr, "symmetric_buffer must not be null");

    aclrtStream stream = GetCurrentAclStream();
    notify_dispatch_plan_kernel_do(
        tiling.block_dim, stream, BytePtr(num_tokens_per_rank.data_ptr()), BytePtr(num_tokens_per_expert.data_ptr()),
        BytePtr(is_token_in_rank.data_ptr()), BytePtr(symmetric_buffer), BytePtr(rank_prefix_matrix.data_ptr()),
        BytePtr(channel_prefix_matrix.data_ptr()), BytePtr(recv_channel_prefix_matrix.data_ptr()),
        BytePtr(num_recv_tokens.data_ptr()), BytePtr(num_recv_tokens_per_expert.data_ptr()),
        OptionalTensorPtr(dispatch_plan), BytePtr(send_head.data_ptr()),
        reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::DispatchTilingData*>(&tiling)), ffts_addr);
}

void LaunchCachedNotifyDispatchKernel(const ascend_deepep::DispatchTilingData& input_tiling, uint64_t ffts_addr)
{
    TORCH_CHECK(!std::getenv("DEEPEP_FAULT_TRACE_DIR") ||
                    c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                "fault tracing requires eager execution");
    auto tiling = input_tiling;
    deepep::fault::Launch fault_launch(tiling.instance_id, tiling.rank, tiling.block_dim,
        GetCurrentAclStream(), "LaunchCachedNotifyDispatchKernel");
    tiling.fault_trace = fault_launch.config;
    deepep_fault_shape(fault_launch.config, tiling.world_size, tiling.num_tokens, tiling.hidden,
                       tiling.num_topk, tiling.num_channels);

    deepep_fault_tiling(fault_launch.config, &tiling, sizeof(tiling));

    aclrtStream stream = GetCurrentAclStream();
    cached_notify_dispatch_kernel_do(
        tiling.block_dim, stream, reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::DispatchTilingData*>(&tiling)),
        ffts_addr);
}

void LaunchCachedDispatchPlanKernel(torch::Tensor routes, torch::Tensor plan, torch::Tensor send_head,
                                    const ascend_deepep::DispatchTilingData& input_tiling, uint64_t ffts_addr)
{
    TORCH_CHECK(!std::getenv("DEEPEP_FAULT_TRACE_DIR") ||
                    c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                "fault tracing requires eager execution");
    auto tiling = input_tiling;
    deepep::fault::Launch fault_launch(tiling.instance_id, tiling.rank, tiling.block_dim,
        GetCurrentAclStream(), "LaunchCachedDispatchPlanKernel");
    tiling.fault_trace = fault_launch.config;
    deepep_fault_shape(fault_launch.config, tiling.world_size, tiling.num_tokens, tiling.hidden,
                       tiling.num_topk, tiling.num_channels);

    RecordTensor(fault_launch, "routes", routes);
    RecordTensor(fault_launch, "plan", plan);
    RecordTensor(fault_launch, "send_head", send_head);
    deepep_fault_tiling(fault_launch.config, &tiling, sizeof(tiling));

    cached_dispatch_plan_kernel_do(
        tiling.block_dim, GetCurrentAclStream(), BytePtr(routes.data_ptr()), BytePtr(plan.data_ptr()),
        send_head.numel() ? BytePtr(send_head.data_ptr()) : nullptr,
        reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::DispatchTilingData*>(&tiling)), ffts_addr);
}

void LaunchDispatchKernel(
    torch::Tensor x, const c10::optional<torch::Tensor>& x_scales, const c10::optional<torch::Tensor>& topk_idx,
    const c10::optional<torch::Tensor>& topk_weights, const c10::optional<torch::Tensor>& num_tokens_per_rank,
    torch::Tensor is_token_in_rank, const c10::optional<torch::Tensor>& num_tokens_per_expert, torch::Tensor recv_x,
    const c10::optional<torch::Tensor>& recv_x_scales, const c10::optional<torch::Tensor>& recv_topk_idx,
    const c10::optional<torch::Tensor>& recv_topk_weights, torch::Tensor rank_prefix_matrix,
    torch::Tensor channel_prefix_matrix, torch::Tensor recv_channel_prefix_matrix, torch::Tensor recv_src_idx,
    torch::Tensor send_head, const c10::optional<torch::Tensor>& dispatch_plan,
    const ascend_deepep::DispatchTilingData& input_tiling, void* symmetric_buffer, uint64_t ffts_addr, bool use_udma)
{
    TORCH_CHECK(!std::getenv("DEEPEP_FAULT_TRACE_DIR") ||
                    c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                "fault tracing requires eager execution");
    auto tiling = input_tiling;
    deepep::fault::Launch fault_launch(tiling.instance_id, tiling.rank, tiling.block_dim,
        GetCurrentAclStream(), "LaunchDispatchKernel");
    tiling.fault_trace = fault_launch.config;
    deepep_fault_shape(fault_launch.config, tiling.world_size, tiling.num_tokens, tiling.hidden,
                       tiling.num_topk, tiling.num_channels);

    RecordTensor(fault_launch, "x", x);
    RecordTensor(fault_launch, "x_scales", x_scales);
    RecordTensor(fault_launch, "topk_idx", topk_idx);
    RecordTensor(fault_launch, "topk_weights", topk_weights);
    RecordTensor(fault_launch, "num_tokens_per_rank", num_tokens_per_rank);
    RecordTensor(fault_launch, "is_token_in_rank", is_token_in_rank);
    RecordTensor(fault_launch, "num_tokens_per_expert", num_tokens_per_expert);
    RecordTensor(fault_launch, "recv_x", recv_x);
    RecordTensor(fault_launch, "recv_x_scales", recv_x_scales);
    RecordTensor(fault_launch, "recv_topk_idx", recv_topk_idx);
    RecordTensor(fault_launch, "recv_topk_weights", recv_topk_weights);
    RecordTensor(fault_launch, "rank_prefix_matrix", rank_prefix_matrix);
    RecordTensor(fault_launch, "channel_prefix_matrix", channel_prefix_matrix);
    RecordTensor(fault_launch, "recv_channel_prefix_matrix", recv_channel_prefix_matrix);
    RecordTensor(fault_launch, "recv_src_idx", recv_src_idx);
    RecordTensor(fault_launch, "send_head", send_head);
    RecordTensor(fault_launch, "dispatch_plan", dispatch_plan);
    deepep_fault_tiling(fault_launch.config, &tiling, sizeof(tiling));

    TORCH_CHECK(symmetric_buffer != nullptr, "symmetric_buffer must not be null");

    aclrtStream stream = GetCurrentAclStream();
    if (use_udma) {
        direct_dispatch_udma_plan_kernel_do(
            tiling.block_dim, stream, BytePtr(x.data_ptr()), OptionalTensorPtr(x_scales), OptionalTensorPtr(topk_idx),
            OptionalTensorPtr(topk_weights), OptionalTensorPtr(num_tokens_per_rank),
            BytePtr(is_token_in_rank.data_ptr()), OptionalTensorPtr(num_tokens_per_expert), BytePtr(symmetric_buffer),
            BytePtr(recv_x.data_ptr()), OptionalTensorPtr(recv_x_scales), OptionalTensorPtr(recv_topk_idx),
            OptionalTensorPtr(recv_topk_weights), BytePtr(rank_prefix_matrix.data_ptr()),
            BytePtr(channel_prefix_matrix.data_ptr()), BytePtr(recv_channel_prefix_matrix.data_ptr()),
            BytePtr(recv_src_idx.data_ptr()), BytePtr(send_head.data_ptr()), OptionalTensorPtr(dispatch_plan),
            reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::DispatchTilingData*>(&tiling)), ffts_addr);
    } else {
        direct_dispatch_kernel_do(
            tiling.block_dim, stream, BytePtr(x.data_ptr()), OptionalTensorPtr(x_scales), OptionalTensorPtr(topk_idx),
            OptionalTensorPtr(topk_weights), OptionalTensorPtr(num_tokens_per_rank),
            BytePtr(is_token_in_rank.data_ptr()), OptionalTensorPtr(num_tokens_per_expert), BytePtr(symmetric_buffer),
            BytePtr(recv_x.data_ptr()), OptionalTensorPtr(recv_x_scales), OptionalTensorPtr(recv_topk_idx),
            OptionalTensorPtr(recv_topk_weights), BytePtr(rank_prefix_matrix.data_ptr()),
            BytePtr(channel_prefix_matrix.data_ptr()), BytePtr(recv_channel_prefix_matrix.data_ptr()),
            BytePtr(recv_src_idx.data_ptr()), BytePtr(send_head.data_ptr()),
            reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::DispatchTilingData*>(&tiling)), ffts_addr);
    }
}

void LaunchCombineKernel(torch::Tensor x, const c10::optional<torch::Tensor>& topk_weights,
                         const c10::optional<torch::Tensor>& bias_0, const c10::optional<torch::Tensor>& bias_1,
                         torch::Tensor src_idx, torch::Tensor rank_prefix_matrix, torch::Tensor channel_prefix_matrix,
                         torch::Tensor send_head, torch::Tensor recv_x,
                         const c10::optional<torch::Tensor>& recv_topk_weights,
                         const ascend_deepep::CombineTilingData& input_tiling, void* symmetric_buffer, uint64_t ffts_addr,
                         bool use_udma, CombinePhase phase, bool separate_notify)
{
    TORCH_CHECK(!std::getenv("DEEPEP_FAULT_TRACE_DIR") ||
                    c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                "fault tracing requires eager execution");
    auto tiling = input_tiling;
    deepep::fault::Launch fault_launch(tiling.instance_id, tiling.rank, tiling.block_dim,
        GetCurrentAclStream(), "LaunchCombineKernel");
    tiling.fault_trace = fault_launch.config;
    deepep_fault_shape(fault_launch.config, tiling.world_size, tiling.num_tokens, tiling.hidden,
                       tiling.num_topk, tiling.num_channels);

    RecordTensor(fault_launch, "x", x);
    RecordTensor(fault_launch, "topk_weights", topk_weights);
    RecordTensor(fault_launch, "bias_0", bias_0);
    RecordTensor(fault_launch, "bias_1", bias_1);
    RecordTensor(fault_launch, "src_idx", src_idx);
    RecordTensor(fault_launch, "rank_prefix_matrix", rank_prefix_matrix);
    RecordTensor(fault_launch, "channel_prefix_matrix", channel_prefix_matrix);
    RecordTensor(fault_launch, "send_head", send_head);
    RecordTensor(fault_launch, "recv_x", recv_x);
    RecordTensor(fault_launch, "recv_topk_weights", recv_topk_weights);
    deepep_fault_tiling(fault_launch.config, &tiling, sizeof(tiling));

    TORCH_CHECK(symmetric_buffer != nullptr, "symmetric_buffer must not be null");

    aclrtStream stream = GetCurrentAclStream();
    // The Buffer fixes this all-rank/all-AIV rendezvous at initialization.
    // Begin retains its control-header reset and synchronization either way.
    const bool has_udma_begin =
        use_udma && (phase == CombinePhase::Fused || phase == CombinePhase::Communication) && !separate_notify;
    if (!has_udma_begin && phase != CombinePhase::Reduction && phase != CombinePhase::Remaining) {
        cached_notify_combine_trace_kernel_do(tiling.block_dim, stream, ffts_addr, tiling.instance_id, tiling.fault_trace);
    }
    auto* combine_kernel_do = use_udma ? &direct_combine_udma_kernel_do : &direct_combine_kernel_do;
    if (phase == CombinePhase::Communication) {
        combine_kernel_do = use_udma ? &direct_combine_udma_comm_kernel_do : &direct_combine_comm_kernel_do;
    } else if (phase == CombinePhase::Reduction) {
        combine_kernel_do = use_udma ? &direct_combine_udma_reduce_kernel_do : &direct_combine_reduce_kernel_do;
    } else if (phase == CombinePhase::Pipeline) {
        TORCH_CHECK(use_udma, "aggregate pipeline requires UDMA");
        combine_kernel_do = &direct_combine_udma_pipeline_kernel_do;
    } else if (phase == CombinePhase::EarlySingles) {
        TORCH_CHECK(use_udma, "early single-source combine requires UDMA");
        combine_kernel_do = &direct_combine_udma_early_kernel_do;
    } else if (phase == CombinePhase::Remaining) {
        TORCH_CHECK(use_udma, "early single-source combine requires UDMA");
        combine_kernel_do = &direct_combine_udma_remaining_kernel_do;
    }
    // Communication retains every original completion wait. Reduction reads
    // the same SHMEM slots on the same stream after the optional event wait.
    auto launch = [&](auto* kernel_do) {
        kernel_do(tiling.block_dim, stream, BytePtr(x.data_ptr()), OptionalTensorPtr(topk_weights),
                  OptionalTensorPtr(bias_0), OptionalTensorPtr(bias_1), BytePtr(src_idx.data_ptr()),
                  BytePtr(rank_prefix_matrix.data_ptr()), BytePtr(channel_prefix_matrix.data_ptr()),
                  BytePtr(send_head.data_ptr()), BytePtr(symmetric_buffer), BytePtr(recv_x.data_ptr()),
                  OptionalTensorPtr(recv_topk_weights),
                  reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::CombineTilingData*>(&tiling)), ffts_addr);
    };
    launch(combine_kernel_do);
}

void LaunchExpandKernel(torch::Tensor x, const c10::optional<torch::Tensor>& x_scales,
                        const c10::optional<torch::Tensor>& topk_idx, const c10::optional<torch::Tensor>& topk_weights,
                        torch::Tensor expanded_x, const c10::optional<torch::Tensor>& expanded_x_scales,
                        const c10::optional<torch::Tensor>& expanded_topk_weights, torch::Tensor expert_offsets,
                        torch::Tensor actual_expert_counts, torch::Tensor recv_to_expanded_idx,
                        torch::Tensor scratch_buffer, const ascend_deepep::ExpandTilingData& tiling, uint64_t ffts_addr)
{
    aclrtStream stream = GetCurrentAclStream();
    expand_kernel_do(tiling.block_dim, stream, BytePtr(x.data_ptr()), OptionalTensorPtr(x_scales),
                     OptionalTensorPtr(topk_idx), OptionalTensorPtr(topk_weights), BytePtr(expanded_x.data_ptr()),
                     OptionalTensorPtr(expanded_x_scales), OptionalTensorPtr(expanded_topk_weights),
                     BytePtr(expert_offsets.data_ptr()), BytePtr(actual_expert_counts.data_ptr()),
                     BytePtr(recv_to_expanded_idx.data_ptr()), BytePtr(scratch_buffer.data_ptr()),
                     reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::ExpandTilingData*>(&tiling)), ffts_addr);
}

void LaunchAggregateKernel(torch::Tensor x, const c10::optional<torch::Tensor>& topk_weights,
                           const c10::optional<torch::Tensor>& expanded_values, torch::Tensor recv_to_expanded_idx,
                           torch::Tensor aggregated_x, const c10::optional<torch::Tensor>& aggregated_values,
                           const ascend_deepep::AggregateTilingData& tiling, uint64_t ffts_addr)
{
    aclrtStream stream = GetCurrentAclStream();
    aggregate_kernel_do(tiling.block_dim, stream, BytePtr(x.data_ptr()), OptionalTensorPtr(topk_weights),
                        OptionalTensorPtr(expanded_values), BytePtr(recv_to_expanded_idx.data_ptr()),
                        BytePtr(aggregated_x.data_ptr()), OptionalTensorPtr(aggregated_values),
                        reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::AggregateTilingData*>(&tiling)),
                        ffts_addr);
}

void LaunchElasticBarrierKernel(int64_t block_dim, uint64_t ffts_addr, uint32_t instance_id)
{
    TORCH_CHECK(block_dim > 0, "elastic barrier block_dim must be positive");
    cached_notify_combine_kernel_do(static_cast<uint32_t>(block_dim), GetCurrentAclStream(), ffts_addr, instance_id);
}
