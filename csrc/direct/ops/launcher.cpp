#include "launcher.h"

#include <acl/acl.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include "common/notify_address_checks.h"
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
                                const ascend_deepep::DispatchTilingData& tiling, void* symmetric_buffer,
                                uint64_t ffts_addr, uint64_t symmetric_buffer_bytes)
{
    TORCH_CHECK(symmetric_buffer != nullptr, "symmetric_buffer must not be null");

    using namespace ascend_deepep::notify_check;
    Config checks{};
    const char* enabled = std::getenv("DEEPEP_NOTIFY_ADDRESS_CHECK");
    TORCH_CHECK(!enabled || std::strcmp(enabled, "0") == 0 || std::strcmp(enabled, "1") == 0,
                "DEEPEP_NOTIFY_ADDRESS_CHECK must be 0 or 1");
    if (enabled && std::strcmp(enabled, "1") == 0) {
        static std::atomic<uint64_t> sequence{0};
        checks.enabled = 1;
        checks.rank = tiling.rank;
        checks.instance = tiling.instance_id;
        checks.world = tiling.world_size;
        checks.call = ++sequence;
        checks.notify_offset = tiling.notify_workspace_offset;
        checks.allocation = {reinterpret_cast<uint64_t>(symmetric_buffer), symmetric_buffer_bytes};
        auto require = [&](bool valid, const char* field, uint64_t address, uint64_t bytes, Range allowed) {
            TORCH_CHECK(valid, "DEEPEP_NOTIFY_ADDRESS_ERROR host rank=", checks.rank,
                        " instance=", checks.instance, " call=", checks.call, " field=", field,
                        " address=", address, " bytes=", bytes,
                        " base=", allowed.base, " capacity=", allowed.bytes);
        };
        uint64_t notify_base = 0;
        require(Add(checks.allocation.base, checks.notify_offset, notify_base) &&
                    tiling.recv_channel_prefix_offset >= checks.notify_offset,
                "notify_offset", checks.notify_offset, 0, checks.allocation);
        checks.regions[Workspace] = {notify_base, tiling.recv_channel_prefix_offset - checks.notify_offset};
        require(notify_base % 32 == 0 && Contains(checks.allocation, notify_base, checks.regions[Workspace].bytes),
                "notify_workspace", notify_base, checks.regions[Workspace].bytes, checks.allocation);
        require(tiling.world_size && tiling.rank < tiling.world_size && tiling.num_channels &&
                    tiling.block_dim == tiling.num_channels &&
                    uint64_t(tiling.num_tokens) * tiling.world_size <= INT32_MAX &&
                    tiling.rank_stride >= tiling.world_size && tiling.rank_stride % 8 == 0 &&
                    tiling.expert_stride >= tiling.num_experts && tiling.expert_stride % 8 == 0 &&
                    tiling.channel_stride >= tiling.num_channels && tiling.channel_stride % 8 == 0 &&
                    tiling.num_experts % tiling.world_size == 0 &&
                    tiling.num_local_experts == tiling.num_experts / tiling.world_size,
                "notify_shape", 0, 0, {});
        // Check the same signed-int32 offset domain used by the kernel before
        // casting or forming any pointer. All products are widened first.
        uint64_t prefix = uint64_t(tiling.world_size) * tiling.world_size;
        uint64_t channels = uint64_t(tiling.world_size) * tiling.channel_stride;
        uint64_t scratch = uint64_t(tiling.num_channels) * tiling.rank_stride;
        uint64_t elems = 0, required = 0;
        const bool layout_valid = Add(prefix, channels, elems) && Add(elems, tiling.rank_stride, elems) &&
                    Add(elems, tiling.expert_stride, elems) && Add(elems, scratch, elems) &&
                    elems <= INT32_MAX && Mul(elems, sizeof(int32_t), required) &&
                    Contains(checks.regions[Workspace], notify_base, required);
        require(layout_valid, "notify_layout", notify_base, required, checks.regions[Workspace]);
        auto tensor = [&](Region region, const char* name, const torch::Tensor& value, uint64_t needed) {
            const auto storage = value.storage();
            Range allocation{reinterpret_cast<uint64_t>(storage.data_ptr().get()), storage.nbytes()};
            const uint64_t base = reinterpret_cast<uint64_t>(value.data_ptr());
            require((base || !needed) && Contains(allocation, base, needed), name, base, needed, allocation);
            // Respect each contiguous view's logical extent as well as storage.
            require(value.is_contiguous() && needed <= value.nbytes(), name, base, needed, allocation);
            checks.regions[region] = {base, value.nbytes()};
        };
        tensor(RankCounts, "rank_counts", num_tokens_per_rank, uint64_t(tiling.world_size) * 4);
        tensor(ExpertCounts, "expert_counts", num_tokens_per_expert, uint64_t(tiling.num_experts) * 4);
        tensor(Routes, "routes", is_token_in_rank, uint64_t(tiling.num_tokens) * tiling.world_size);
        tensor(RankPrefix, "rank_prefix", rank_prefix_matrix, prefix * 4);
        tensor(ChannelPrefix, "channel_prefix", channel_prefix_matrix, uint64_t(tiling.world_size) * tiling.num_channels * 4);
        tensor(RecvChannelPrefix, "recv_channel_prefix", recv_channel_prefix_matrix, uint64_t(tiling.world_size) * tiling.num_channels * 4);
        tensor(RecvTotal, "recv_total", num_recv_tokens, 4);
        tensor(RecvExperts, "recv_experts", num_recv_tokens_per_expert, uint64_t(tiling.num_local_experts) * 4);
        // PrepareNotifyHostCounts allocated exactly this count before launch.
        // This describes its contract; it does not validate device registration.
        if (tiling.notify_host_counts)
            checks.regions[HostCounts] = {tiling.notify_host_counts, (uint64_t(tiling.num_local_experts) + 1) * 4};
    }

    aclrtStream stream = GetCurrentAclStream();
    if (checks.enabled) {
        notify_dispatch_checked_kernel_do(
            tiling.block_dim, stream, BytePtr(num_tokens_per_rank.data_ptr()), BytePtr(num_tokens_per_expert.data_ptr()),
            BytePtr(is_token_in_rank.data_ptr()), BytePtr(symmetric_buffer), BytePtr(rank_prefix_matrix.data_ptr()),
            BytePtr(channel_prefix_matrix.data_ptr()), BytePtr(recv_channel_prefix_matrix.data_ptr()),
            BytePtr(num_recv_tokens.data_ptr()), BytePtr(num_recv_tokens_per_expert.data_ptr()),
            OptionalTensorPtr(dispatch_plan), BytePtr(send_head.data_ptr()),
            reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::DispatchTilingData*>(&tiling)), ffts_addr, &checks);
    } else {
        notify_dispatch_plan_kernel_do(
            tiling.block_dim, stream, BytePtr(num_tokens_per_rank.data_ptr()), BytePtr(num_tokens_per_expert.data_ptr()),
            BytePtr(is_token_in_rank.data_ptr()), BytePtr(symmetric_buffer), BytePtr(rank_prefix_matrix.data_ptr()),
            BytePtr(channel_prefix_matrix.data_ptr()), BytePtr(recv_channel_prefix_matrix.data_ptr()),
            BytePtr(num_recv_tokens.data_ptr()), BytePtr(num_recv_tokens_per_expert.data_ptr()),
            OptionalTensorPtr(dispatch_plan), BytePtr(send_head.data_ptr()),
            reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::DispatchTilingData*>(&tiling)), ffts_addr);
    }
}

void LaunchCachedNotifyDispatchKernel(const ascend_deepep::DispatchTilingData& tiling, uint64_t ffts_addr)
{
    aclrtStream stream = GetCurrentAclStream();
    cached_notify_dispatch_kernel_do(
        tiling.block_dim, stream, reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::DispatchTilingData*>(&tiling)),
        ffts_addr);
}

void LaunchCachedDispatchPlanKernel(torch::Tensor routes, torch::Tensor plan, torch::Tensor send_head,
                                    const ascend_deepep::DispatchTilingData& tiling, uint64_t ffts_addr)
{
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
    const ascend_deepep::DispatchTilingData& tiling, void* symmetric_buffer, uint64_t ffts_addr, bool use_udma)
{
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
                         const ascend_deepep::CombineTilingData& tiling, void* symmetric_buffer, uint64_t ffts_addr,
                         bool use_udma, CombinePhase phase, bool separate_notify)
{
    TORCH_CHECK(symmetric_buffer != nullptr, "symmetric_buffer must not be null");

    aclrtStream stream = GetCurrentAclStream();
    // The Buffer fixes this all-rank/all-AIV rendezvous at initialization.
    // Begin retains its control-header reset and synchronization either way.
    const bool has_udma_begin =
        use_udma && (phase == CombinePhase::Fused || phase == CombinePhase::Communication) && !separate_notify;
    if (!has_udma_begin && phase != CombinePhase::Reduction && phase != CombinePhase::Remaining) {
        cached_notify_combine_kernel_do(tiling.block_dim, stream, ffts_addr, tiling.instance_id);
    }
    auto* combine_kernel_do = use_udma ? &direct_combine_udma_kernel_do : &direct_combine_kernel_do;
    if (phase == CombinePhase::Communication) {
        combine_kernel_do = use_udma ? &direct_combine_udma_comm_kernel_do : &direct_combine_comm_kernel_do;
    } else if (phase == CombinePhase::Reduction) {
        combine_kernel_do = use_udma ? &direct_combine_udma_reduce_kernel_do : &direct_combine_reduce_kernel_do;
    } else if (phase == CombinePhase::Pipeline) {
        TORCH_CHECK(use_udma, "unpermute pipeline requires UDMA");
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

void LaunchPermuteKernel(torch::Tensor x, const c10::optional<torch::Tensor>& x_scales,
                         const c10::optional<torch::Tensor>& topk_idx, const c10::optional<torch::Tensor>& topk_weights,
                         torch::Tensor expanded_x, const c10::optional<torch::Tensor>& expanded_x_scales,
                         const c10::optional<torch::Tensor>& expanded_topk_weights, torch::Tensor expert_offsets,
                         torch::Tensor actual_expert_counts, torch::Tensor recv_to_expanded_idx,
                         torch::Tensor scratch_buffer, const ascend_deepep::PermuteTilingData& tiling,
                         uint64_t ffts_addr)
{
    aclrtStream stream = GetCurrentAclStream();
    permute_kernel_do(tiling.block_dim, stream, BytePtr(x.data_ptr()), OptionalTensorPtr(x_scales),
                      OptionalTensorPtr(topk_idx), OptionalTensorPtr(topk_weights), BytePtr(expanded_x.data_ptr()),
                      OptionalTensorPtr(expanded_x_scales), OptionalTensorPtr(expanded_topk_weights),
                      BytePtr(expert_offsets.data_ptr()), BytePtr(actual_expert_counts.data_ptr()),
                      BytePtr(recv_to_expanded_idx.data_ptr()), BytePtr(scratch_buffer.data_ptr()),
                      reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::PermuteTilingData*>(&tiling)), ffts_addr);
}

void LaunchUnpermuteKernel(torch::Tensor x, const c10::optional<torch::Tensor>& topk_weights,
                           const c10::optional<torch::Tensor>& expanded_values, torch::Tensor recv_to_expanded_idx,
                           torch::Tensor unpermuted_x, const c10::optional<torch::Tensor>& unpermuted_values,
                           const ascend_deepep::UnpermuteTilingData& tiling, uint64_t ffts_addr)
{
    aclrtStream stream = GetCurrentAclStream();
    unpermute_kernel_do(tiling.block_dim, stream, BytePtr(x.data_ptr()), OptionalTensorPtr(topk_weights),
                        OptionalTensorPtr(expanded_values), BytePtr(recv_to_expanded_idx.data_ptr()),
                        BytePtr(unpermuted_x.data_ptr()), OptionalTensorPtr(unpermuted_values),
                        reinterpret_cast<uint8_t*>(const_cast<ascend_deepep::UnpermuteTilingData*>(&tiling)),
                        ffts_addr);
}

void LaunchElasticBarrierKernel(int64_t block_dim, uint64_t ffts_addr, uint32_t instance_id)
{
    TORCH_CHECK(block_dim > 0, "elastic barrier block_dim must be positive");
    cached_notify_combine_kernel_do(static_cast<uint32_t>(block_dim), GetCurrentAclStream(), ffts_addr, instance_id);
}
