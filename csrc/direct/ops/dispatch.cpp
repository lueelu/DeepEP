#include "ops/dispatch.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include "common/types.h"
#include "common/fused_layout.h"
#include "common/simt_layout.h"
#include "common/platform.h"
#include "common/udma_schedule.h"
#include "ops/launcher.h"
#include "ops/stream_allocator.h"
#include "ops/dispatch_host_timing.h"
#include "ops/dispatch_device_timing.h"
#include "ops/dispatch_channel_metadata.h"
#include "common/dispatch_channel_metadata.h"
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"
#include "runtime/kernel_trace.h"
#include "runtime/shmem_instance.h"

namespace {

constexpr int64_t kDispatchLayoutUbBytes = ascend_deepep::platform::kKernelUbBytes;
constexpr int64_t kDispatchLayoutReduceBufferCount = 2;
constexpr int64_t kDispatchLayoutMaxReduceCols =
    kDispatchLayoutUbBytes / kDispatchLayoutReduceBufferCount / sizeof(int32_t);
constexpr int64_t kDispatchLayoutMaxRanks = 1024;
constexpr int64_t kDispatchLayoutAlignElems = 8;
constexpr int64_t kDeepEpLayoutExpertsPerWorker = 4;
constexpr int64_t kDeepEpLayoutRanksPerWorker = 8;
constexpr int64_t kMaxDispatchAiv = ascend_deepep::platform::kMaxNumAiv;
constexpr int64_t kDispatchWorkspaceAlignment = 32;
constexpr int64_t kNotifyWorkspaceAlignment = 512;
// Keep both Notify outputs aligned while copying their shared storage once.
constexpr int64_t kNotifyExpertCountsOffset = kDispatchWorkspaceAlignment / sizeof(int32_t);
constexpr int64_t kDispatchStageBytes = ascend_deepep::platform::kDispatchStageBytes;
constexpr int64_t kMaxDispatchTopk = 128;
constexpr int64_t kDispatchUdmaCompletionSignalBytes = ascend_deepep::udma::kSignalBytes;
constexpr auto kTopkIdxScalarType = c10::CppTypeToScalarType<ascend_deepep::topk_idx_t>::value;

struct DispatchWorkspaceLayout {
    int64_t recv_channel_prefix_offset;
    int64_t x_buffer_offset;
    int64_t src_idx_buffer_offset;
    int64_t topk_idx_buffer_offset;
    int64_t topk_weights_buffer_offset;
    int64_t x_scales_buffer_offset;
    int64_t x_scales_input_buffer_offset;
    int64_t packed_indices_offset;
    int64_t packed_weights_offset;
    int64_t packed_end_offset;
    int64_t udma_completion_signal_offset;
    int64_t total_bytes;
};

// One allocation per fresh UDMA handle. Offsets are int32 elements, with padding
// between tensors only so every kernel still sees dense rows and aligned bases.
struct DispatchRouteLayout {
    int64_t channel_prefix_offset;
    int64_t recv_channel_prefix_offset;
    int64_t head_offset;
    int64_t plan_offset;
    int64_t combine_plan_offset;
    int64_t notify_offset;
    int64_t elements;
};

struct PackedChannelLayout {
    int64_t weights_offset;
    int64_t bytes;
};

int64_t CheckedMulInt64(int64_t lhs, int64_t rhs, const char* name)
{
    TORCH_CHECK(lhs >= 0 && rhs >= 0, name, " dimensions must be nonnegative");
    TORCH_CHECK(lhs == 0 || rhs <= std::numeric_limits<int64_t>::max() / lhs, name, " size overflows int64");
    return lhs * rhs;
}

int64_t CheckedAddInt64(int64_t lhs, int64_t rhs, const char* name)
{
    TORCH_CHECK(lhs >= 0 && rhs >= 0, name, " values must be nonnegative");
    TORCH_CHECK(lhs <= std::numeric_limits<int64_t>::max() - rhs, name, " size overflows int64");
    return lhs + rhs;
}

int64_t AlignUpInt64(int64_t value, int64_t alignment)
{
    const auto remainder = value % alignment;
    return remainder ? CheckedAddInt64(value, alignment - remainder, "aligned size") : value;
}

int64_t AppendWorkspaceRegion(int64_t cursor, int64_t bytes, const char* name)
{
    TORCH_CHECK(bytes >= 0, name, " size must be nonnegative");
    TORCH_CHECK(cursor <= std::numeric_limits<int64_t>::max() - bytes, name, " workspace size overflows int64");
    return AlignUpInt64(cursor + bytes, kDispatchWorkspaceAlignment);
}

DispatchRouteLayout MakeDispatchRouteLayout(int64_t ranks, int64_t channels, int64_t tokens, int64_t plan_elements,
                                            int64_t combine_elements, int64_t notify_elements)
{
    const auto next = [](int64_t offset, int64_t count) {
        return AlignUpInt64(CheckedAddInt64(offset, count, "dispatch routes"), kDispatchLayoutAlignElems);
    };
    const auto prefix_elements = CheckedMulInt64(ranks, channels, "channel prefix");
    DispatchRouteLayout layout{};
    layout.channel_prefix_offset = next(0, CheckedMulInt64(ranks, ranks, "rank prefix"));
    layout.recv_channel_prefix_offset = next(layout.channel_prefix_offset, prefix_elements);
    layout.head_offset = next(layout.recv_channel_prefix_offset, prefix_elements);
    layout.plan_offset = next(layout.head_offset, CheckedMulInt64(tokens, ranks, "send head"));
    layout.combine_plan_offset = next(layout.plan_offset, plan_elements);
    layout.notify_offset = next(layout.combine_plan_offset, combine_elements);
    layout.elements = CheckedAddInt64(layout.notify_offset, notify_elements, "dispatch routes");
    (void)CheckedMulInt64(layout.elements, sizeof(int32_t), "dispatch route bytes");
    return layout;
}

PackedChannelLayout MakePackedChannelLayout(int64_t plan_elements, int64_t topk, bool has_weights)
{
    const auto elements = CheckedMulInt64(plan_elements, topk, "metadata elements");
    const auto index_bytes = CheckedMulInt64(elements, sizeof(ascend_deepep::topk_idx_t), "packed indices");
    if (!has_weights) return {0, index_bytes};
    const auto weights_offset = AlignUpInt64(index_bytes, kDispatchWorkspaceAlignment);
    const auto weight_bytes = CheckedMulInt64(elements, sizeof(float), "packed weights");
    return {weights_offset, CheckedAddInt64(weights_offset, weight_bytes, "packed metadata")};
}

DispatchWorkspaceLayout MakeDispatchWorkspaceLayout(int64_t base_offset, int64_t world_size, int64_t num_channels,
                                                    int64_t recv_buffer_tokens, int64_t hidden_bytes, int64_t num_topk,
                                                    bool has_topk_idx, bool has_topk_weights, int64_t scale_row_bytes,
                                                    int64_t scale_input_buffer_bytes, bool use_udma,
                                                    int64_t cached_pack_capacity, std::size_t workspace_bytes)
{
    DispatchWorkspaceLayout layout{};
    int64_t cursor = base_offset;

    // Reserved for layout compatibility; Notify now writes the prefix
    // directly to owned GM.
    layout.recv_channel_prefix_offset = cursor;
    const int64_t channel_prefix_row_bytes =
        CheckedMulInt64(num_channels, static_cast<int64_t>(sizeof(int32_t)), "recv_channel_prefix row");
    cursor = AppendWorkspaceRegion(cursor, CheckedMulInt64(world_size, channel_prefix_row_bytes, "recv_channel_prefix"),
                                   "recv_channel_prefix");

    layout.x_buffer_offset = cursor;
    // UDMA writes to the output tensor published in the dispatch mailbox.
    if (!use_udma) {
        cursor = AppendWorkspaceRegion(cursor, CheckedMulInt64(recv_buffer_tokens, hidden_bytes, "dispatch x buffer"),
                                       "dispatch x buffer");
    }

    layout.src_idx_buffer_offset = cursor;
    // Source indices use the same compact receive slots as x. Global-memory
    // addresses may be unaligned; only the temporary UB slices are aligned.
    cursor = AppendWorkspaceRegion(
        cursor,
        CheckedMulInt64(recv_buffer_tokens, static_cast<int64_t>(sizeof(int32_t)), "dispatch source-index buffer"),
        "dispatch source-index buffer");

    layout.topk_idx_buffer_offset = cursor;
    const int64_t topk_idx_row_bytes =
        CheckedMulInt64(num_topk, static_cast<int64_t>(sizeof(ascend_deepep::topk_idx_t)), "dispatch top-k index row");
    if (has_topk_idx) {
        cursor = AppendWorkspaceRegion(
            cursor, CheckedMulInt64(recv_buffer_tokens, topk_idx_row_bytes, "dispatch top-k index buffer"),
            "dispatch top-k index buffer");
    }

    layout.topk_weights_buffer_offset = cursor;
    const int64_t topk_weights_row_bytes = CheckedMulInt64(num_topk, sizeof(float), "dispatch top-k weight row");
    if (has_topk_weights) {
        cursor = AppendWorkspaceRegion(
            cursor, CheckedMulInt64(recv_buffer_tokens, topk_weights_row_bytes, "dispatch top-k weight buffer"),
            "dispatch top-k weight buffer");
    }

    layout.x_scales_buffer_offset = cursor;
    if (scale_row_bytes > 0) {
        cursor =
            AppendWorkspaceRegion(cursor, CheckedMulInt64(recv_buffer_tokens, scale_row_bytes, "dispatch scale buffer"),
                                  "dispatch scale buffer");
    }

    layout.x_scales_input_buffer_offset = cursor;
    if (scale_input_buffer_bytes > 0) {
        cursor = AppendWorkspaceRegion(cursor, scale_input_buffer_bytes, "dispatch input scale staging buffer");
    }

    // UDMA markers live in the fixed header, outside notify and all payloads.
    // Their location must not change with shape, weights, or operator kind.
    layout.udma_completion_signal_offset = use_udma ? 0 : cursor;
    TORCH_CHECK(workspace_bytes <= static_cast<std::size_t>(std::numeric_limits<int64_t>::max()) &&
                    static_cast<std::size_t>(cursor) <= workspace_bytes,
                "dispatch requires ", cursor, " bytes of symmetric workspace, but Buffer provides ", workspace_bytes,
                " bytes");
    layout.total_bytes = cursor - base_offset;
    if (!cached_pack_capacity) return layout;

    // Local send sources grow down from the aligned end. Each (peer, channel)
    // owns a disjoint segment until sender.Quiet() in the dispatch kernel.
    // Each channel rounds its token slice up to eight rows, even when T < channels.
    const auto padded_tokens = AlignUpInt64(cached_pack_capacity, num_channels * kDispatchLayoutAlignElems);
    const auto packed_rows = CheckedMulInt64(world_size, padded_tokens, "cached metadata rows");
    const auto index_bytes = CheckedMulInt64(packed_rows, topk_idx_row_bytes, "cached packed indices");
    const auto weight_bytes = CheckedMulInt64(packed_rows, topk_weights_row_bytes, "cached packed weights");
    cursor = AppendWorkspaceRegion(cursor, index_bytes, "cached packed indices");
    cursor = AppendWorkspaceRegion(cursor, weight_bytes, "cached packed weights");
    TORCH_CHECK(static_cast<std::size_t>(cursor) <= workspace_bytes, "cached dispatch with weight packing requires ",
                cursor, " bytes of symmetric workspace, but Buffer provides ", workspace_bytes,
                " bytes. Use ElasticBuffer.get_buffer_size_hint() to size the Buffer.");
    layout.packed_end_offset = static_cast<int64_t>(workspace_bytes - workspace_bytes % kDispatchWorkspaceAlignment);
    layout.packed_weights_offset = layout.packed_end_offset - weight_bytes;
    layout.packed_indices_offset = layout.packed_weights_offset - index_bytes;
    layout.total_bytes = cursor - base_offset;
    return layout;
}

void CheckNpuContiguous(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, name, " must be an NPU tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

// A caller can wrap part of the SHMEM allocation as a tensor. Check its
// visible byte range, including strided FP8 scales, before using the tail.
bool OverlapsPackedMetadata(const torch::Tensor& tensor, uintptr_t begin, uintptr_t end)
{
    if (!tensor.numel()) return false;
    const auto addr = reinterpret_cast<uintptr_t>(tensor.data_ptr());
    if (addr >= end) return false;
    if (addr >= begin) return true;
    if (tensor.is_contiguous()) return tensor.nbytes() > begin - addr;
    if (tensor.storage().nbytes() <= begin - addr) return false;
    uint64_t elements = 1;
    for (int64_t d = 0; d < tensor.dim(); ++d) elements += (tensor.size(d) - 1) * tensor.stride(d);
    return elements * tensor.element_size() > begin - addr;
}

void CheckOptionalNpuContiguous(const c10::optional<torch::Tensor>& tensor, const char* name)
{
    if (tensor.has_value()) {
        CheckNpuContiguous(*tensor, name);
    }
}

void CheckOptionalNpu(const c10::optional<torch::Tensor>& tensor, const char* name)
{
    if (tensor.has_value()) {
        TORCH_CHECK(tensor->device().type() == c10::DeviceType::PrivateUse1, name, " must be an NPU tensor");
    }
}

int64_t ResolveNumAiv(int64_t num_aiv)
{
    TORCH_CHECK(num_aiv >= 0, "num_aiv must be greater than or equal to zero");
    const int64_t resolved = num_aiv == 0 ? 32 : num_aiv;
    TORCH_CHECK(resolved % 2 == 0, "num_aiv must be even");
    TORCH_CHECK(resolved <= kMaxDispatchAiv, "num_aiv must not exceed ", kMaxDispatchAiv, ", got ", resolved);
    return resolved;
}

}  // namespace

namespace ascend_deepep::ops {

static uint64_t SnapshotAddress(const torch::Tensor& indices, const c10::optional<torch::Tensor>& snapshot)
{
    if (!snapshot.has_value()) return 0;
    CheckNpuContiguous(*snapshot, "topk_snapshot");
    TORCH_CHECK(snapshot->device() == indices.device() && snapshot->scalar_type() == indices.scalar_type() &&
                    snapshot->sizes() == indices.sizes() && !snapshot->is_alias_of(indices),
                "topk_snapshot must be independent storage matching topk_idx");
    return reinterpret_cast<uint64_t>(snapshot->data_ptr());
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>, torch::Tensor, torch::Tensor> GetDispatchLayout(
    torch::Tensor topk_idx, int64_t num_experts, int rank, int world_size, int num_device_aiv, uint64_t ffts_addr,
    c10::optional<int64_t> allocation_stream_id, bool allocate_only, int64_t simt_num_aiv,
    c10::optional<torch::Tensor> topk_snapshot)
{
    StreamAllocator allocator(allocation_stream_id);
    allocator.Record({topk_idx, topk_snapshot});
    CheckNpuContiguous(topk_idx, "topk_idx");
    TORCH_CHECK(topk_idx.dim() == 2, "topk_idx must have shape [num_tokens, num_topk]");
    TORCH_CHECK(topk_idx.scalar_type() == kTopkIdxScalarType, "topk_idx must have dtype deep_ep.topk_idx_t");
    TORCH_CHECK(num_experts > 0, "num_experts must be greater than zero");
    TORCH_CHECK(world_size > 0, "world_size must be greater than zero");
    TORCH_CHECK(num_experts % world_size == 0, "num_experts must be divisible by world_size");
    TORCH_CHECK(world_size <= kDispatchLayoutMaxRanks, "get_dispatch_layout currently supports at most ",
                kDispatchLayoutMaxRanks, " ranks, got ", world_size);

    const int64_t num_tokens = topk_idx.size(0);
    const int64_t num_topk = topk_idx.size(1);
    TORCH_CHECK(num_tokens <= std::numeric_limits<int32_t>::max(),
                "num_tokens must fit int32 for dispatch layout tiling");
    TORCH_CHECK(num_topk <= std::numeric_limits<int32_t>::max(), "num_topk must fit int32 for dispatch layout tiling");
    TORCH_CHECK(num_experts <= std::numeric_limits<int32_t>::max(),
                "num_experts must fit int32 for dispatch layout tiling");
    TORCH_CHECK(world_size <= std::numeric_limits<uint32_t>::max(),
                "world_size must fit uint32 for dispatch layout tiling");

    TORCH_CHECK(num_device_aiv >= 2, "dispatch layout requires at least 2 device AIV cores");
    // Match DeepEP V1's layout launch scale, then cap it because this kernel
    // uses full-core SyncAll and cannot be scheduled in multiple waves.
    const int64_t layout_parallelism =
        (num_experts + kDeepEpLayoutExpertsPerWorker - 1) / kDeepEpLayoutExpertsPerWorker +
        (world_size + kDeepEpLayoutRanksPerWorker - 1) / kDeepEpLayoutRanksPerWorker;
    uint32_t block_dim = static_cast<uint32_t>(std::min<int64_t>(std::min<int64_t>(num_device_aiv, kMaxDispatchAiv),
                                                                 std::max<int64_t>(2, layout_parallelism)));
    TORCH_CHECK(simt_num_aiv >= 0, "SIMT layout cores must not be negative");
    if (simt_num_aiv) {
        TORCH_CHECK(!allocate_only, "SIMT layout requires an independent launch");
        TORCH_CHECK(simt_num_aiv == ResolveNumAiv(simt_num_aiv) && simt_num_aiv <= num_device_aiv,
                    "SIMT layout cores exceed device capacity");
        TORCH_CHECK(
            CheckedMulInt64(num_tokens, num_topk, "layout histogram bound") <= std::numeric_limits<int32_t>::max(),
            "layout histogram exceeds int32 capacity");
        const auto ub = ascend_deepep::MakeSimtLayoutUbPlan(world_size, num_experts, num_topk,
                                                            sizeof(ascend_deepep::topk_idx_t), kDispatchLayoutUbBytes);
        TORCH_CHECK(ub.tile != 0, "SIMT layout shape exceeds UB capacity");
        block_dim = static_cast<uint32_t>(simt_num_aiv);
    }
    const int64_t rank_stride = AlignUpInt64(world_size, kDispatchLayoutAlignElems);
    const int64_t expert_stride = AlignUpInt64(num_experts, kDispatchLayoutAlignElems);
    const int64_t is_token_in_rank_ub_bytes = AlignUpInt64(world_size, 32);
    const int64_t snapshot_ub_bytes =
        topk_snapshot.has_value() && !simt_num_aiv
            ? AlignUpInt64(CheckedMulInt64(num_topk, sizeof(ascend_deepep::topk_idx_t), "snapshot row"), 32)
            : 0;
    const int64_t count_ub_bytes =
        (rank_stride + expert_stride) * sizeof(int32_t) + is_token_in_rank_ub_bytes + snapshot_ub_bytes;
    const int64_t reduce_ub_bytes = kDispatchLayoutReduceBufferCount * kDispatchLayoutMaxReduceCols * sizeof(int32_t);
    TORCH_CHECK(std::max(count_ub_bytes, reduce_ub_bytes) <= kDispatchLayoutUbBytes,
                "dispatch layout UB workspace is too small: need ", std::max(count_ub_bytes, reduce_ub_bytes),
                " bytes, limit is ", kDispatchLayoutUbBytes, " bytes");

    auto int_options = topk_idx.options().dtype(torch::kInt32);
    auto bool_options = topk_idx.options().dtype(torch::kBool);

    // Both Layout entry points overwrite the padded counts. Keep the returned
    // vectors dense, and keep the membership mask independent of their lifetime.
    torch::Tensor count_storage, is_token_in_rank;
    const auto count_elements = rank_stride + expert_stride;
    allocator.EmptyBatch(
        {{&count_storage, {count_elements}, int_options}, {&is_token_in_rank, {num_tokens, world_size}, bool_options}});
    auto num_tokens_per_rank = count_storage.narrow(0, 0, world_size);
    auto num_tokens_per_expert = count_storage.narrow(0, rank_stride, num_experts);
    if (allocate_only) return {num_tokens_per_rank, c10::nullopt, num_tokens_per_expert, is_token_in_rank};

    auto scratch_buffer = allocator.EmptyOnExecutionStream({block_dim * count_elements}, int_options);
    ascend_deepep::DispatchLayoutTilingData tiling{};
    tiling.topk_snapshot = SnapshotAddress(topk_idx, topk_snapshot);
    tiling.rank = static_cast<uint32_t>(rank);
    tiling.world_size = static_cast<uint32_t>(world_size);
    tiling.num_tokens = static_cast<uint32_t>(num_tokens);
    tiling.num_topk = static_cast<uint32_t>(num_topk);
    tiling.num_experts = static_cast<uint32_t>(num_experts);
    tiling.block_dim = block_dim;
    tiling.rank_stride = static_cast<uint32_t>(rank_stride);
    tiling.expert_stride = static_cast<uint32_t>(expert_stride);

    LaunchDispatchLayoutKernel(topk_idx, num_tokens_per_rank, num_tokens_per_expert, is_token_in_rank, tiling,
                               scratch_buffer, ffts_addr, simt_num_aiv != 0);

    return {num_tokens_per_rank, c10::nullopt, num_tokens_per_expert, is_token_in_rank};
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>,
           std::vector<int64_t>, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           c10::optional<torch::Tensor>>
Dispatch(torch::Tensor x, c10::optional<torch::Tensor> x_scales, c10::optional<torch::Tensor> topk_idx,
         c10::optional<torch::Tensor> topk_weights, c10::optional<torch::Tensor> num_tokens_per_rank,
         torch::Tensor is_token_in_rank, c10::optional<torch::Tensor> num_tokens_per_expert,
         int64_t cached_num_recv_tokens, c10::optional<torch::Tensor> cached_rank_prefix_matrix,
         c10::optional<torch::Tensor> cached_channel_prefix_matrix, int64_t expert_alignment, int64_t num_worst_tokens,
         int64_t num_aiv, int64_t num_max_nvl_chunked_send_tokens, int64_t num_max_nvl_chunked_recv_tokens, int rank,
         int world_size, std::size_t symmetric_buffer_bytes, std::size_t& notify_workspace_bytes,
         bool symmetric_workspace_active, bool use_udma, ShmemInstance& shmem, void* symmetric_buffer,
         c10::optional<int64_t> allocation_stream_id, c10::optional<int64_t> num_max_tokens_per_rank,
         int64_t udma_peers_per_worker, int64_t udma_wqes_per_visit, c10::optional<torch::Tensor> cached_dispatch_plan,
         std::vector<torch::Tensor>* public_handle, bool defer_public_expert_prefix, void* dispatch_output_control,
         const std::vector<int64_t>& launch_plan, c10::optional<torch::Tensor> cached_send_head,
         bool allow_omit_topk_output, bool layout_inputs_prepared, int64_t notify_num_aiv,
         trace::KernelTrace* trace_sink, c10::optional<torch::Tensor>* v1_combine_plan,
         c10::optional<torch::Tensor> topk_snapshot)
{
    DispatchHostTiming host_timing;
    trace::HostDispatchProbe probe(rank,
                                   cached_rank_prefix_matrix.has_value() || cached_channel_prefix_matrix.has_value());
    using ProbePoint = trace::DispatchProbePoint;
    const auto udma_launch =
        shmem.ResolveLaunch(launch_plan, false, udma_peers_per_worker, udma_wqes_per_visit, num_aiv);
    udma_peers_per_worker = udma_launch.peers;
    udma_wqes_per_visit = udma_launch.visit;
    StreamAllocator allocator(allocation_stream_id);
    TORCH_CHECK(!use_udma || dispatch_output_control != nullptr,
                "UDMA dispatch requires its Buffer-owned output address control");
    allocator.Record({x, x_scales, topk_weights, cached_rank_prefix_matrix, cached_channel_prefix_matrix,
                      cached_dispatch_plan, cached_send_head, topk_snapshot});
    // Only the composed Host entry can prove these inputs were prepared and
    // protected by GetDispatchLayout on this execution stream. General/cached
    // inputs retain unconditional protection regardless of allocation settings.
    if (!layout_inputs_prepared) {
        allocator.Record({topk_idx, num_tokens_per_rank, is_token_in_rank, num_tokens_per_expert});
    }
    CheckNpuContiguous(x, "x");
    CheckNpuContiguous(is_token_in_rank, "is_token_in_rank");
    CheckOptionalNpu(x_scales, "x_scales");
    CheckOptionalNpuContiguous(topk_idx, "topk_idx");
    CheckOptionalNpuContiguous(topk_weights, "topk_weights");
    CheckOptionalNpuContiguous(num_tokens_per_rank, "num_tokens_per_rank");
    CheckOptionalNpuContiguous(num_tokens_per_expert, "num_tokens_per_expert");
    CheckOptionalNpuContiguous(cached_rank_prefix_matrix, "cached_rank_prefix_matrix");
    CheckOptionalNpuContiguous(cached_channel_prefix_matrix, "cached_channel_prefix_matrix");
    CheckOptionalNpuContiguous(cached_dispatch_plan, "cached_dispatch_plan");
    CheckOptionalNpuContiguous(cached_send_head, "cached_send_head");

    TORCH_CHECK(world_size > 0, "world_size must be greater than zero");
    TORCH_CHECK(world_size <= kDispatchLayoutMaxRanks, "intranode dispatch currently supports at most ",
                kDispatchLayoutMaxRanks, " ranks, got ", world_size);
    TORCH_CHECK(rank >= 0 && rank < world_size, "rank must be in [0, world_size)");
    TORCH_CHECK(x.dim() == 2, "x must have shape [num_tokens, hidden]");
    TORCH_CHECK(is_token_in_rank.dim() == 2, "is_token_in_rank must have shape [num_tokens, num_ranks]");
    TORCH_CHECK(is_token_in_rank.scalar_type() == torch::kBool, "is_token_in_rank must be bool");
    TORCH_CHECK(is_token_in_rank.size(0) == x.size(0), "is_token_in_rank and x must have the same num_tokens");
    TORCH_CHECK(is_token_in_rank.size(1) == world_size, "is_token_in_rank second dim must equal world_size");
    TORCH_CHECK(expert_alignment > 0, "expert_alignment must be greater than zero");
    TORCH_CHECK(expert_alignment <= std::numeric_limits<int32_t>::max(), "expert_alignment must fit int32");
    TORCH_CHECK(num_worst_tokens >= 0, "num_worst_tokens must be greater than or equal to zero");
    TORCH_CHECK(num_worst_tokens <= std::numeric_limits<int32_t>::max(), "num_worst_tokens must fit int32");
    TORCH_CHECK(cached_num_recv_tokens >= 0, "cached_num_recv_tokens must be greater than or equal to zero");
    TORCH_CHECK(cached_num_recv_tokens <= std::numeric_limits<int32_t>::max(), "cached_num_recv_tokens must fit int32");
    TORCH_CHECK(num_max_nvl_chunked_send_tokens > 0, "num_max_nvl_chunked_send_tokens must be greater than zero");
    TORCH_CHECK(num_max_nvl_chunked_recv_tokens > 0, "num_max_nvl_chunked_recv_tokens must be greater than zero");
    TORCH_CHECK(num_max_nvl_chunked_send_tokens < num_max_nvl_chunked_recv_tokens,
                "num_max_nvl_chunked_send_tokens must be smaller than num_max_nvl_chunked_recv_tokens");

    const bool cached_mode = cached_rank_prefix_matrix.has_value() || cached_channel_prefix_matrix.has_value();
    const bool fused_layout = !cached_mode && public_handle != nullptr && shmem.FusedLayoutNotify();
    TORCH_CHECK(!fused_layout || (use_udma && topk_idx.has_value()), "fused layout requires fresh V2 UDMA dispatch");
    const auto enabled_option = [](const char* name, bool default_value = false) {
        const char* value = std::getenv(name);
        TORCH_CHECK(!value || std::strcmp(value, "0") == 0 || std::strcmp(value, "1") == 0, name, " must be 0 or 1");
        return value ? std::strcmp(value, "1") == 0 : default_value;
    };
    const bool direct_metadata = enabled_option("DEEPEP_CLOS_DISPATCH_METADATA_DIRECT", true);
    const bool omit_topk_output = use_udma && cached_mode && topk_weights.has_value() && allow_omit_topk_output &&
                                  enabled_option("DEEPEP_CLOS_CACHED_OMIT_TOPK_OUTPUT", true);
    const bool metadata_src_256 = enabled_option("DEEPEP_CLOS_DISPATCH_SRC_IDX_256");
    const bool metadata_topk_256 = enabled_option("DEEPEP_CLOS_DISPATCH_TOPK_256");
    TORCH_CHECK(use_udma || !(metadata_src_256 || metadata_topk_256),
                "dispatch metadata thread overrides require UDMA");
    const bool host_prep = fused_layout && enabled_option("DEEPEP_CLOS_NOTIFY_HOST_PREP");
    const bool deferred_plan = fused_layout && enabled_option("DEEPEP_CLOS_NOTIFY_DEFER_PLAN");
    host_timing.Value(Fused, fused_layout);
    host_timing.Value(HostPrep, host_prep);
    host_timing.Value(DeferredPlan, deferred_plan);
    TORCH_CHECK(cached_rank_prefix_matrix.has_value() == cached_channel_prefix_matrix.has_value(),
                "cached rank/channel prefix matrices must be passed together");
    if (!cached_mode) {
        TORCH_CHECK(num_tokens_per_rank.has_value(), "num_tokens_per_rank is required for non-cached dispatch");
        TORCH_CHECK(num_tokens_per_expert.has_value(), "num_tokens_per_expert is required for non-cached dispatch");
        TORCH_CHECK(num_tokens_per_rank->dim() == 1, "num_tokens_per_rank must be one-dimensional");
        TORCH_CHECK(num_tokens_per_rank->numel() == world_size, "num_tokens_per_rank length must equal world_size");
        TORCH_CHECK(num_tokens_per_rank->scalar_type() == torch::kInt32, "num_tokens_per_rank must be int32");
        TORCH_CHECK(num_tokens_per_expert->dim() == 1, "num_tokens_per_expert must be one-dimensional");
        TORCH_CHECK(num_tokens_per_expert->numel() % world_size == 0,
                    "num_tokens_per_expert length must be divisible by world_size");
        TORCH_CHECK(num_tokens_per_expert->scalar_type() == torch::kInt32, "num_tokens_per_expert must be int32");
    }
    if (topk_idx.has_value()) {
        TORCH_CHECK(topk_idx->dim() == 2, "topk_idx must have shape [num_tokens, num_topk]");
        TORCH_CHECK(topk_idx->size(0) == x.size(0), "topk_idx and x must have the same num_tokens");
        TORCH_CHECK(topk_idx->scalar_type() == kTopkIdxScalarType, "topk_idx must have dtype deep_ep.topk_idx_t");
    }
    if (topk_weights.has_value()) {
        TORCH_CHECK(topk_idx.has_value(), "topk_weights requires topk_idx");
        TORCH_CHECK(topk_weights->sizes() == topk_idx->sizes(), "topk_weights shape must match topk_idx");
        TORCH_CHECK(topk_weights->scalar_type() == torch::kFloat32, "topk_weights must be float32");
    }

    const int64_t num_tokens = x.size(0);
    const int64_t token_capacity = num_max_tokens_per_rank.value_or(num_tokens);
    TORCH_CHECK(token_capacity > 0 && num_tokens <= token_capacity,
                "dispatch requires a positive common capacity >= local token count");
    // NPU tensors/allocator already established the context. The non-initializing
    // inline wrapper references a private symbol in torch_npu 2.7.1.post10.
    const bool capturing = c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None;
    TORCH_CHECK(!capturing || cached_mode || num_worst_tokens > 0, "NPU graph dispatch requires num_worst_tokens > 0");
    const int64_t hidden = x.size(1);
    const int64_t num_topk = topk_idx.has_value() ? topk_idx->size(1) : 0;
    const int64_t x_element_bytes = static_cast<int64_t>(x.element_size());
    const int64_t hidden_bytes = CheckedMulInt64(hidden, x_element_bytes, "dispatch hidden row");
    TORCH_CHECK(hidden_bytes > 0, "dispatch hidden row must not be empty");
    TORCH_CHECK(hidden_bytes <= kDispatchStageBytes, "one dispatch token row requires ", hidden_bytes,
                " UB bytes, but the dispatch staging area provides ", kDispatchStageBytes, " bytes");
    TORCH_CHECK(num_topk <= kMaxDispatchTopk, "num_topk must not exceed ", kMaxDispatchTopk,
                " for the dispatch UB layout");

    // Default packing is limited to the supported peer-UDMA path. Legacy
    // handles without a saved plan/head can still rebuild their cached plan.
    const bool peer_dispatch = use_udma && !shmem.TokenSchedule();
    const bool can_pack_channels = peer_dispatch && ascend_deepep::SupportsChannelMetadata(world_size, num_topk);
    const bool cached_weight_pack =
        cached_mode && topk_weights.has_value() &&
        enabled_option("DEEPEP_CLOS_CACHED_WEIGHT_PACK",
                       can_pack_channels && cached_dispatch_plan.has_value() && cached_send_head.has_value());
    if (cached_weight_pack) {
        TORCH_CHECK(
            use_udma && !shmem.TokenSchedule() && cached_dispatch_plan.has_value() && cached_send_head.has_value(),
            "cached weight packing requires peer UDMA and handle-owned plan/send_head");
        TORCH_CHECK(cached_send_head->scalar_type() == torch::kInt32 && cached_send_head->dim() == 2 &&
                        cached_send_head->size(0) == x.size(0) && cached_send_head->size(1) == world_size,
                    "cached send_head must be int32 [num_tokens, world_size]");
    }

    int64_t num_scales = 0;
    int64_t scale_element_bytes = 0;
    int64_t scale_row_bytes = 0;
    int64_t scale_token_stride = 0;
    int64_t scale_hidden_stride = 0;
    bool needs_x_scales_pack = false;
    if (x_scales.has_value()) {
        TORCH_CHECK(x.element_size() == 1, "x must use a one-byte dtype when x_scales is provided");
        TORCH_CHECK(x_scales->scalar_type() == torch::kFloat32 || x_scales->scalar_type() == torch::kInt32,
                    "x_scales must be float32 or int32");
        TORCH_CHECK(x_scales->dim() == 2, "x_scales must have shape [num_tokens, scale_cols]");
        TORCH_CHECK(x_scales->size(0) == num_tokens, "x_scales and x must have the same num_tokens");
        num_scales = x_scales->size(1);
        scale_element_bytes = static_cast<int64_t>(x_scales->element_size());
        scale_token_stride = x_scales->stride(0);
        scale_hidden_stride = x_scales->stride(1);
        TORCH_CHECK(scale_token_stride >= 0 && scale_hidden_stride >= 0, "x_scales strides must be nonnegative");
        needs_x_scales_pack = num_scales > 0 && !x_scales->is_contiguous();
        scale_row_bytes = CheckedMulInt64(num_scales, scale_element_bytes, "dispatch scale row");
        TORCH_CHECK(scale_row_bytes <= kDispatchStageBytes, "one dispatch scale row requires ", scale_row_bytes,
                    " UB bytes, but the dispatch staging area provides ", kDispatchStageBytes, " bytes");
    }

    const int64_t resolved_num_aiv = ResolveNumAiv(num_aiv);
    TORCH_CHECK(resolved_num_aiv >= 8, "communication num_aiv must be at least 8");
    TORCH_CHECK(notify_num_aiv >= 0, "notify_num_aiv must be nonnegative");
    const int64_t num_channels = notify_num_aiv ? ResolveNumAiv(notify_num_aiv) : resolved_num_aiv;
    TORCH_CHECK(num_channels >= 8, "notify_num_aiv must be at least 8");
    TORCH_CHECK(num_channels == resolved_num_aiv || (use_udma && !shmem.TokenSchedule()),
                "independent notify cores require ordinary UDMA peer dispatch");
    if (use_udma) {
        TORCH_CHECK(shmem.SharedJetty(), "UDMA requires a shared-Jetty Buffer runtime");
        TORCH_CHECK(udma_peers_per_worker > 0 && udma_peers_per_worker <= ascend_deepep::udma::kMaxRankPeers &&
                        ascend_deepep::udma::ValidPeers(udma_peers_per_worker),
                    "udma_peers_per_worker must be 1, 2, 4, 8, 16, 32 or 64");
        TORCH_CHECK(udma_launch.order == ascend_deepep::udma::kRankOrder, "only rank peer order is supported");
        TORCH_CHECK(udma_wqes_per_visit == 4 || udma_wqes_per_visit == 8 || udma_wqes_per_visit == 16 ||
                        udma_wqes_per_visit == 32 || udma_wqes_per_visit == 64 || udma_wqes_per_visit == 128,
                    "udma_wqes_per_visit must be 4, 8, 16, 32, 64 or 128");
        const int64_t workers =
            shmem.TokenSchedule()
                ? ascend_deepep::udma::TokenWorkers(static_cast<uint32_t>(resolved_num_aiv))
                : udma_launch.workers * ascend_deepep::udma::Workers(world_size, udma_peers_per_worker,
                                                                     udma_launch.order, udma_launch.group);
        TORCH_CHECK(workers <= resolved_num_aiv && workers * udma_launch.qps <= ascend_deepep::udma::kQpCount,
                    "UDMA peer grouping exceeds the AIV or 32-QP pool budget");
    }
    const int64_t num_experts = num_tokens_per_expert.has_value() ? num_tokens_per_expert->numel() : 0;
    TORCH_CHECK(cached_mode || num_experts > 0, "num_tokens_per_expert must not be empty");
    TORCH_CHECK(num_tokens <= std::numeric_limits<int32_t>::max(), "num_tokens must fit int32 dispatch tiling");
    TORCH_CHECK(hidden <= std::numeric_limits<int32_t>::max(), "hidden must fit int32 dispatch tiling");
    TORCH_CHECK(num_topk <= std::numeric_limits<int32_t>::max(), "num_topk must fit int32 dispatch tiling");
    TORCH_CHECK(num_scales <= std::numeric_limits<uint32_t>::max(), "num_scales must fit uint32 dispatch tiling");
    TORCH_CHECK(x_element_bytes <= std::numeric_limits<uint32_t>::max(),
                "x element size must fit uint32 dispatch tiling");
    TORCH_CHECK(scale_element_bytes <= std::numeric_limits<uint32_t>::max(),
                "scale element size must fit uint32 dispatch tiling");
    TORCH_CHECK(num_experts <= std::numeric_limits<int32_t>::max(), "num_experts must fit int32 dispatch tiling");
    TORCH_CHECK(token_capacity <= std::numeric_limits<int32_t>::max() / world_size,
                "token capacity * world_size must fit int32 receive counters");
    const int64_t num_local_experts = num_experts > 0 ? num_experts / world_size : 0;
    const int64_t rank_stride = AlignUpInt64(world_size, kDispatchLayoutAlignElems);
    const int64_t expert_stride = AlignUpInt64(num_experts, kDispatchLayoutAlignElems);
    const int64_t channel_stride = AlignUpInt64(num_channels, kDispatchLayoutAlignElems);
    const int64_t local_expert_stride = AlignUpInt64(num_local_experts, kDispatchLayoutAlignElems);
    const int64_t recv_buffer_tokens = CheckedMulInt64(token_capacity, world_size, "dispatch receive capacity");
    // Fixed-size output skips the host receive-count readback. A smaller
    // allocation can truncate payload/src_idx while the handle still contains
    // full routing counts, causing combine to read beyond those tensors.
    // Until a device overflow protocol is provided, require the proven bound
    // before issuing even the notify collective. Cached dispatch reuses an
    // already validated handle and its original exact or padded receive size.
    TORCH_CHECK(cached_mode || num_worst_tokens == 0 || num_worst_tokens == recv_buffer_tokens,
                "fixed dispatch output requires num_worst_tokens == world_size * "
                "num_max_tokens_per_rank (or local T when capacity is None); "
                "smaller capacities are unsafe without receive-count readback");
    const int64_t persistent_notify_elems = world_size * static_cast<int64_t>(world_size) + world_size * channel_stride;
    const int64_t normal_notify_elems =
        persistent_notify_elems + rank_stride + expert_stride + num_channels * rank_stride;
    const int64_t required_notify_bytes =
        (cached_mode ? persistent_notify_elems : normal_notify_elems) * static_cast<int64_t>(sizeof(int32_t));
    // Keep the fixed UDMA control header separate from notify and payload.
    const int64_t control_bytes =
        use_udma ? CheckedMulInt64(world_size, kDispatchUdmaCompletionSignalBytes, "UDMA control header") : 0;
    // Padding notify to 512 bytes also aligns the following payload base.
    const int64_t required_aligned_notify_bytes = AlignUpInt64(required_notify_bytes, kNotifyWorkspaceAlignment);
    TORCH_CHECK(notify_workspace_bytes <= static_cast<std::size_t>(std::numeric_limits<int64_t>::max()),
                "Buffer notify workspace reservation exceeds int64");
    const int64_t previous_notify_workspace_bytes = static_cast<int64_t>(notify_workspace_bytes);
    const int64_t reserved_notify_workspace_bytes =
        std::max(previous_notify_workspace_bytes, required_aligned_notify_bytes);
    const DispatchWorkspaceLayout dispatch_workspace = MakeDispatchWorkspaceLayout(
        CheckedAddInt64(control_bytes, reserved_notify_workspace_bytes, "dispatch workspace base"), world_size,
        num_channels, recv_buffer_tokens, hidden_bytes, num_topk, topk_idx.has_value(), topk_weights.has_value(),
        scale_row_bytes,
        CheckedMulInt64(
            // Reserve from capacity, including ranks with T=0.
            token_capacity, scale_row_bytes, "dispatch input scale staging buffer"),
        use_udma, cached_weight_pack ? token_capacity : 0, symmetric_buffer_bytes);
    TORCH_CHECK(dispatch_workspace.recv_channel_prefix_offset % kNotifyWorkspaceAlignment == 0,
                "dispatch workspace must start at a 512-byte aligned offset");
    notify_workspace_bytes = static_cast<std::size_t>(reserved_notify_workspace_bytes);

    auto int_options = is_token_in_rank.options().dtype(torch::kInt32);
    torch::Tensor rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, send_head;
    if (cached_mode) {
        rank_prefix_matrix = *cached_rank_prefix_matrix;
        channel_prefix_matrix = *cached_channel_prefix_matrix;
    }
    if (cached_weight_pack) send_head = *cached_send_head;

    // Size the plan and packed sources before entering the allocation stream.
    c10::optional<torch::Tensor> dispatch_plan;
    int64_t plan_stride = 0, plan_elements = 0;
    TORCH_CHECK(!cached_dispatch_plan.has_value() || (use_udma && cached_mode),
                "dispatch plan is only valid for cached UDMA dispatch");
    if (use_udma) {
        const int64_t length = CheckedAddInt64(num_tokens, num_channels - 1, "plan channel length") / num_channels;
        plan_stride = AlignUpInt64(length, 8);
        plan_elements =
            CheckedMulInt64(CheckedMulInt64(world_size, num_channels, "plan segments"), plan_stride, "plan elements");
        (void)CheckedMulInt64(plan_elements, sizeof(int32_t), "plan bytes");
        if (cached_dispatch_plan.has_value()) {
            const auto& plan = *cached_dispatch_plan;
            TORCH_CHECK(plan.scalar_type() == torch::kInt32 && plan.dim() == 3 && plan.size(0) == world_size &&
                            plan.size(1) == num_channels && plan.size(2) == plan_stride,
                        "cached dispatch plan must be int32 [world_size, num_channels, aligned channel tokens]");
        }
        if (cached_dispatch_plan.has_value() && (!topk_idx.has_value() || cached_weight_pack)) {
            dispatch_plan = cached_dispatch_plan;
        }
    }
    const bool fresh_udma = use_udma && !cached_mode;
    const bool rebuild_cached_plan = cached_mode && use_udma && !dispatch_plan.has_value();
    const bool build_combine_plan = peer_dispatch && !cached_mode && num_topk > 0 && (public_handle || v1_combine_plan);
    const auto combine_elements =
        build_combine_plan ? CheckedAddInt64(rank_stride, CheckedMulInt64(world_size, num_channels, "combine channels"),
                                             "combine plan")
                           : 0;
    // The first two count regions must stay adjacent for the Host fallback.
    // Append the V2 prefixes after them, leaving the final vector unpadded.
    const auto count_elements = kNotifyExpertCountsOffset + local_expert_stride;
    const auto notify_elements = count_elements + (public_handle ? rank_stride + num_local_experts : 0);
    const auto routes = fresh_udma ? MakeDispatchRouteLayout(world_size, num_channels, num_tokens, plan_elements,
                                                             combine_elements, notify_elements)
                                   : DispatchRouteLayout{};

    if (public_handle != nullptr) {
        TORCH_CHECK(!cached_mode && topk_idx.has_value(), "public handle is fresh-dispatch only");
        TORCH_CHECK(!peer_dispatch || num_topk > 0, "V2 peer dispatch requires a positive route width");
        const int64_t max_expert_slots = CheckedAddInt64(
            CheckedMulInt64(recv_buffer_tokens, num_topk, "V2 expert slots"),
            CheckedMulInt64(num_local_experts, expert_alignment - 1, "V2 expert padding"), "V2 aligned expert slots");
        TORCH_CHECK(max_expert_slots <= std::numeric_limits<int32_t>::max(), "V2 expert prefix bound exceeds int32");
        public_handle->assign(3, torch::Tensor());
    }
    ascend_deepep::DispatchTilingData tiling{};
    if (topk_snapshot.has_value()) {
        TORCH_CHECK(fused_layout, "only fused Notify can produce a snapshot during dispatch");
        tiling.topk_snapshot = SnapshotAddress(*topk_idx, topk_snapshot);
    }
    const bool metadata_double_buffer = enabled_option("DEEPEP_CLOS_NOTIFY_METADATA_DOUBLE_BUFFER", true);
    const bool fresh_channel_metadata =
        enabled_option("DEEPEP_CLOS_DISPATCH_CHANNEL_METADATA", can_pack_channels && !capturing) && !cached_mode;
    const bool channel_metadata = fresh_channel_metadata || cached_weight_pack;
    tiling.cached_weight_pack = cached_weight_pack;
    tiling.cached_metadata_head = cached_weight_pack ? reinterpret_cast<uint64_t>(send_head.data_ptr()) : 0;
    tiling.metadata_direct_output = channel_metadata && direct_metadata;
    tiling.omit_topk_output = omit_topk_output;
    LastDispatchMetadataOptions() =
        uint32_t(cached_weight_pack) | (tiling.metadata_direct_output << 1U) | (uint32_t(omit_topk_output) << 2U);
    LastDispatchChannelMetadata() = false;
    LastDispatchChannelMetadataTileTokens() = 0;
    PackedChannelLayout packed{};
    const auto workspace_base = reinterpret_cast<uintptr_t>(symmetric_buffer);
    if (channel_metadata) {
        TORCH_CHECK(can_pack_channels && topk_idx.has_value(),
                    "channel metadata requires peer-scheduled UDMA dispatch with a supported EP and top-k width");
        TORCH_CHECK(!capturing || cached_weight_pack, "fresh channel metadata does not support graph capture");
        const char* tile_option = std::getenv("DEEPEP_CLOS_NOTIFY_METADATA_TILE_TOKENS");
        uint32_t requested_tile = 0;
        if (tile_option && *tile_option) {
            TORCH_CHECK(std::strcmp(tile_option, "0") == 0 || std::strcmp(tile_option, "32") == 0 ||
                            std::strcmp(tile_option, "64") == 0 || std::strcmp(tile_option, "128") == 0 ||
                            std::strcmp(tile_option, "256") == 0,
                        "DEEPEP_CLOS_NOTIFY_METADATA_TILE_TOKENS must be 0(auto), 32, 64, 128 or 256");
            requested_tile = static_cast<uint32_t>(std::atoi(tile_option));
        }
        const uint32_t peer_capacity = ascend_deepep::udma::RankPeerCapacity(udma_launch.peers);
        const auto scratch_offset = ascend_deepep::udma::DispatchMetadataScratchOffset(peer_capacity, udma_launch.qps,
                                                                                       world_size, num_channels);
        const auto budget = ascend_deepep::ChannelMetadataTileBudget(
            ascend_deepep::platform::kKernelUbBytes, scratch_offset, peer_capacity, metadata_double_buffer);
        const auto metadata_tile = ascend_deepep::SelectChannelMetadataTile(requested_tile, peer_capacity, num_topk,
                                                                            sizeof(ascend_deepep::topk_idx_t),
                                                                            topk_weights.has_value(), budget);
        tiling.channel_metadata_double_buffer = metadata_double_buffer;
        TORCH_CHECK(metadata_tile.tokens, "requested channel metadata tile exceeds private sender UB");
        tiling.channel_metadata_tile_tokens = metadata_tile.tokens;
        LastDispatchChannelMetadataTileTokens() = metadata_tile.tokens;
        const int64_t length = CheckedAddInt64(num_tokens, num_channels - 1, "metadata channel length") / num_channels;
        const int64_t row_bytes = CheckedMulInt64(num_topk, sizeof(ascend_deepep::topk_idx_t), "metadata index row");
        TORCH_CHECK(CheckedMulInt64(length, row_bytes, "metadata channel WQE bytes") <= UINT32_MAX,
                    "channel metadata exceeds WQE byte-count capacity");
        if (cached_weight_pack) {
            TORCH_CHECK(symmetric_buffer != nullptr, "cached weight packing requires a symmetric workspace");
            tiling.packed_channel_indices = workspace_base + dispatch_workspace.packed_indices_offset;
            tiling.packed_channel_weights = workspace_base + dispatch_workspace.packed_weights_offset;
            const auto packed_end = workspace_base + dispatch_workspace.packed_end_offset;
            const auto check_input = [&](const torch::Tensor& input) {
                TORCH_CHECK(!OverlapsPackedMetadata(input, tiling.packed_channel_indices, packed_end),
                            "cached dispatch input overlaps its packed SHMEM metadata");
            };
            check_input(x);
            check_input(is_token_in_rank);
            for (const auto* input : {&x_scales, &topk_idx, &topk_weights, &cached_rank_prefix_matrix,
                                      &cached_channel_prefix_matrix, &cached_dispatch_plan, &cached_send_head}) {
                if (input->has_value()) check_input(**input);
            }
        } else {
            packed = MakePackedChannelLayout(plan_elements, num_topk, topk_weights.has_value());
        }
        tiling.channel_metadata = 1;
        tiling.notify_topk_idx = reinterpret_cast<uint64_t>(topk_idx->data_ptr());
        tiling.notify_topk_weights =
            topk_weights.has_value() ? reinterpret_cast<uint64_t>(topk_weights->data_ptr()) : 0;
    }

    // Keep the transient send sources out of the handle. Record each new storage
    // once, before creating views. Cached inputs were recorded on entry.
    torch::Tensor route_storage, packed_storage;
    torch::Tensor notify_counts, notify_num_recv_tokens, notify_num_recv_tokens_per_expert;
    const auto index_options = topk_idx ? topk_idx->options() : torch::TensorOptions{};
    const auto weight_options = topk_weights ? topk_weights->options() : torch::TensorOptions{};
    const bool fresh_mte = !use_udma && !cached_mode;
    const bool empty_head = cached_mode && !(use_udma && topk_idx.has_value());
    allocator.EmptyBatch({
        // MTE keeps its original matrices and shares only the small Notify block.
        {cached_mode ? nullptr : &route_storage, {fresh_udma ? routes.elements : notify_elements}, int_options},
        {fresh_mte ? &rank_prefix_matrix : nullptr, {world_size, world_size}, int_options},
        {fresh_mte ? &channel_prefix_matrix : nullptr, {world_size, num_channels}, int_options},
        {fresh_udma ? nullptr : &recv_channel_prefix_matrix,
         cached_mode ? at::IntArrayRef{0} : at::IntArrayRef{world_size, num_channels}, int_options},
        {fresh_udma || cached_weight_pack ? nullptr : &send_head,
         empty_head ? at::IntArrayRef{0} : at::IntArrayRef{num_tokens, world_size}, int_options},
        {rebuild_cached_plan ? &dispatch_plan.emplace() : nullptr,
         {world_size, num_channels, plan_stride},
         int_options},
    });
    if (fresh_channel_metadata) {
        // Notify produces these send sources and Dispatch drains them on the same stream.
        packed_storage = allocator.EmptyOnExecutionStream({packed.bytes}, int_options.dtype(torch::kUInt8));
    }
    if (fresh_udma) {
        // One view per field, including when Notify uses a different AIV count from Dispatch.
        const auto matrix = [&](int64_t offset, int64_t rows, int64_t cols) {
            return route_storage.as_strided({rows, cols}, {cols, 1}, offset);
        };
        rank_prefix_matrix = matrix(0, world_size, world_size);
        channel_prefix_matrix = matrix(routes.channel_prefix_offset, world_size, num_channels);
        recv_channel_prefix_matrix = matrix(routes.recv_channel_prefix_offset, world_size, num_channels);
        send_head = matrix(routes.head_offset, num_tokens, world_size);
        // Match empty([ranks, channels, 0]) strides on ranks with no local tokens.
        const auto pitch = std::max<int64_t>(plan_stride, 1);
        dispatch_plan = route_storage.as_strided({world_size, num_channels, plan_stride},
                                                 {num_channels * pitch, pitch, 1}, routes.plan_offset);
    } else if (fresh_mte) {
        // Initialization must run on the execution stream after the allocation guard exits.
        send_head.fill_(-1);
    }
    TORCH_CHECK(rank_prefix_matrix.dim() == 2 && rank_prefix_matrix.size(0) == world_size &&
                    rank_prefix_matrix.size(1) == world_size,
                "rank_prefix_matrix must have shape [world_size, world_size]");
    TORCH_CHECK(channel_prefix_matrix.dim() == 2 && channel_prefix_matrix.size(0) == world_size &&
                    channel_prefix_matrix.size(1) == num_channels,
                "channel_prefix_matrix must have shape [world_size, num_channels]");
    TORCH_CHECK(rank_prefix_matrix.scalar_type() == torch::kInt32, "rank_prefix_matrix must be int32");
    TORCH_CHECK(channel_prefix_matrix.scalar_type() == torch::kInt32, "channel_prefix_matrix must be int32");

    if (!cached_mode) {
        // Keep notify_counts.cpu() limited to counts, including stride padding.
        notify_counts = route_storage.narrow(0, routes.notify_offset, count_elements);
        notify_num_recv_tokens = notify_counts.narrow(0, 0, 1);
        notify_num_recv_tokens_per_expert = notify_counts.narrow(0, kNotifyExpertCountsOffset, local_expert_stride);
        if (public_handle) {
            const auto prefix_offset = routes.notify_offset + count_elements;
            (*public_handle)[0] = route_storage.narrow(0, prefix_offset, world_size);
            (*public_handle)[1] = route_storage.narrow(0, prefix_offset + rank_stride, num_local_experts);
            (*public_handle)[2] = notify_num_recv_tokens_per_expert.narrow(0, 0, num_local_experts);
        }
    }
    if (fresh_channel_metadata) {
        tiling.packed_channel_indices = reinterpret_cast<uint64_t>(packed_storage.data_ptr());
        if (topk_weights) tiling.packed_channel_weights = tiling.packed_channel_indices + packed.weights_offset;
    }
    LastDispatchChannelMetadata() = channel_metadata;
    tiling.metadata_src_threads = metadata_src_256 ? 256U : 128U;
    tiling.metadata_src_lanes = metadata_src_256 && world_size <= 8 ? 32U : 16U;
    tiling.metadata_topk_threads = metadata_topk_256 ? 256U : 128U;
    // Keep the old experiment variable as a fallback for existing runners.
    const bool cached_channel =
        enabled_option("DEEPEP_CLOS_CACHED_CHANNEL", enabled_option("DEEPEP_CLOS_CACHED_CHANNEL_EP16", true));
    const bool device_timing = enabled_option("DEEPEP_CLOS_DISPATCH_DEVICE_TIMING");
    TORCH_CHECK(use_udma || !device_timing, "dispatch diagnostics require UDMA");
    tiling.cached_channel = use_udma && cached_channel;
    DispatchDeviceTimingSlot().reset();
    if (device_timing) {
        TORCH_CHECK(!shmem.TokenSchedule(), "dispatch device timing requires peer scheduling");
        auto trace = allocator.Empty({resolved_num_aiv, 64}, x.options().dtype(torch::kInt64));
        tiling.dispatch_device_trace = reinterpret_cast<uint64_t>(trace.data_ptr());
        DispatchDeviceTimingSlot() = trace;
    }
    c10::optional<torch::Tensor> fused_partials;
    if (fused_layout) {
        TORCH_CHECK(num_topk > 0 && num_experts > 0 &&
                        uint64_t(expert_stride) * sizeof(int32_t) <= ascend_deepep::kFusedHistogramBytes,
                    "fused layout expert histogram exceeds UB capacity");
        // Fused Layout produces and consumes these partials within Notify.
        fused_partials = allocator.EmptyOnExecutionStream({num_channels, expert_stride}, int_options);
        tiling.fused_layout_notify = 1;
        tiling.notify_defer_plan = deferred_plan;
        tiling.notify_topk_idx = reinterpret_cast<uint64_t>(topk_idx->data_ptr());
        tiling.notify_expert_partials = reinterpret_cast<uint64_t>(fused_partials->data_ptr());
    }
    tiling.instance_id = shmem.InstanceId();
    if (use_udma) tiling.npu_timeout_cycles = shmem.NpuTimeoutCycles();
    if (public_handle != nullptr) {
        tiling.v2_rank_prefix = reinterpret_cast<uint64_t>((*public_handle)[0].data_ptr());
        tiling.handle_workers = 1;
        if (!defer_public_expert_prefix) {
            tiling.v2_expert_prefix = reinterpret_cast<uint64_t>((*public_handle)[1].data_ptr());
        }
    }
    // Both APIs retain this table with the fresh handle, outside SHMEM. Cached
    // dispatch still needs the original, unmodified rank and channel prefixes.
    if (build_combine_plan) {
        auto plan = route_storage.narrow(0, routes.combine_plan_offset, combine_elements);
        tiling.combine_plan = reinterpret_cast<uint64_t>(plan.data_ptr());
        tiling.combine_plan_peers = static_cast<uint32_t>(world_size);
        tiling.handle_workers = static_cast<uint32_t>(std::min<int64_t>(num_channels, rank_stride / 8));
        if (public_handle) {
            public_handle->push_back(std::move(plan));
        } else {
            *v1_combine_plan = std::move(plan);
        }
    }
    tiling.rank = static_cast<uint32_t>(rank);
    tiling.world_size = static_cast<uint32_t>(world_size);
    tiling.num_tokens = static_cast<uint32_t>(num_tokens);
    tiling.hidden = static_cast<uint32_t>(hidden);
    tiling.num_topk = static_cast<uint32_t>(num_topk);
    tiling.num_experts = static_cast<uint32_t>(num_experts);
    tiling.num_max_tokens_per_rank = static_cast<uint32_t>(recv_buffer_tokens);
    tiling.expert_alignment = static_cast<uint32_t>(expert_alignment);
    tiling.block_dim = static_cast<uint32_t>(resolved_num_aiv);
    tiling.has_topk_weights = topk_weights.has_value() ? 1U : 0U;
    tiling.has_x_scales = x_scales.has_value() ? 1U : 0U;
    tiling.cached_mode = cached_mode ? 1U : 0U;
    tiling.num_channels = static_cast<uint32_t>(num_channels);
    tiling.udma_peer_order = shmem.DevicePeerOrder();
    tiling.udma_ranks_per_group = udma_launch.group;
    tiling.udma_workers_per_peer = udma_launch.workers;
    tiling.udma_qps_per_worker = udma_launch.qps;
    tiling.udma_peers_per_worker = static_cast<uint32_t>(udma_peers_per_worker);
    tiling.udma_wqes_per_visit = static_cast<uint32_t>(udma_wqes_per_visit);
    LastDispatchLaunch() = {udma_launch.order,          tiling.udma_peers_per_worker, tiling.udma_workers_per_peer,
                            tiling.udma_qps_per_worker, tiling.udma_wqes_per_visit,   tiling.block_dim,
                            tiling.cached_channel};
    tiling.udma_token_schedule = use_udma && shmem.TokenSchedule();
    // Sending AIVs never copy self before submitting payload. The old overlap
    // environment variable can no longer restore that ordering.
    const bool skip_topk_init = enabled_option("DEEPEP_CLOS_DISPATCH_SKIP_TOPK_INIT", true);
    tiling.dispatch_skip_topk_init = peer_dispatch && channel_metadata && skip_topk_init;
    const uint32_t metadata_first =
        peer_dispatch ? ascend_deepep::udma::MetadataFirst(world_size, udma_peers_per_worker, resolved_num_aiv,
                                                           udma_launch.order, udma_launch.group, udma_launch.workers)
                      : resolved_num_aiv;
    // Local copy can reuse released WQE staging after final publication if the
    // private suffix cannot hold a row; UB pressure must not select copy-first.
    tiling.dispatch_self_after_submit = peer_dispatch && ascend_deepep::udma::DispatchSelfAfterSubmit(
                                                             metadata_first, resolved_num_aiv, !launch_plan.empty());
    LastDispatchOverlapOptions() = tiling.dispatch_self_after_submit | (tiling.dispatch_skip_topk_init << 2U) |
                                   (tiling.channel_metadata_double_buffer << 3U);

    tiling.rank_stride = static_cast<uint32_t>(rank_stride);
    tiling.expert_stride = static_cast<uint32_t>(expert_stride);
    tiling.channel_stride = static_cast<uint32_t>(channel_stride);
    tiling.num_local_experts = static_cast<uint32_t>(num_local_experts);
    tiling.x_element_bytes = static_cast<uint32_t>(x_element_bytes);
    tiling.scale_element_bytes = static_cast<uint32_t>(scale_element_bytes);
    tiling.num_scales = static_cast<uint32_t>(num_scales);
    tiling.needs_x_scales_pack = needs_x_scales_pack ? 1U : 0U;
    tiling.scale_token_stride = static_cast<uint64_t>(scale_token_stride);
    tiling.scale_hidden_stride = static_cast<uint64_t>(scale_hidden_stride);
    tiling.needs_notify_entry_barrier = (symmetric_workspace_active || capturing) ? 1U : 0U;
    tiling.notify_workspace_offset = static_cast<uint64_t>(control_bytes);
    tiling.recv_channel_prefix_offset = static_cast<uint64_t>(dispatch_workspace.recv_channel_prefix_offset);
    tiling.x_buffer_offset = static_cast<uint64_t>(dispatch_workspace.x_buffer_offset);
    tiling.src_idx_buffer_offset = static_cast<uint64_t>(dispatch_workspace.src_idx_buffer_offset);
    tiling.topk_idx_buffer_offset = static_cast<uint64_t>(dispatch_workspace.topk_idx_buffer_offset);
    tiling.topk_weights_buffer_offset = static_cast<uint64_t>(dispatch_workspace.topk_weights_buffer_offset);
    tiling.x_scales_buffer_offset = static_cast<uint64_t>(dispatch_workspace.x_scales_buffer_offset);
    tiling.x_scales_input_buffer_offset = static_cast<uint64_t>(dispatch_workspace.x_scales_input_buffer_offset);
    tiling.udma_completion_signal_offset = static_cast<uint64_t>(dispatch_workspace.udma_completion_signal_offset);
    tiling.udma_output_control = use_udma ? reinterpret_cast<uint64_t>(dispatch_output_control) : 0;
    tiling.dispatch_workspace_bytes = static_cast<uint64_t>(dispatch_workspace.total_bytes);
    // Owned mailbox outputs leave the symmetric receive-scale region unused.
    // Reuse it as immutable peer-ordered send staging on either SHMEM page size.
    // The individual row limits were checked above. Payload and scales do
    // not share a single transfer or require a combined UB allocation.
    bool packed_scales = peer_dispatch && x_scales.has_value() && num_tokens > 0 && num_scales > 0 &&
                         x_element_bytes == 1 && scale_element_bytes == sizeof(uint32_t) && !capturing &&
                         symmetric_buffer != nullptr &&
                         num_tokens <= std::numeric_limits<uint32_t>::max() / scale_row_bytes;
    if (packed_scales) {
        // Workspace-backed inputs may alias this otherwise unused region.
        for (const auto& input :
             {c10::optional<torch::Tensor>(x), x_scales, topk_idx, topk_weights, num_tokens_per_rank,
              c10::optional<torch::Tensor>(is_token_in_rank), num_tokens_per_expert, cached_rank_prefix_matrix,
              cached_channel_prefix_matrix, cached_dispatch_plan, cached_send_head}) {
            if (!input.has_value() || input->numel() == 0) continue;
            const auto address = reinterpret_cast<uintptr_t>(input->data_ptr());
            if (address >= workspace_base && address - workspace_base < symmetric_buffer_bytes) {
                packed_scales = false;
                break;
            }
        }
    }
    if (packed_scales) {
        const int64_t peer_bytes = CheckedMulInt64(num_tokens, scale_row_bytes, "packed peer scale bytes");
        const int64_t bytes = CheckedMulInt64(world_size, peer_bytes, "packed scale bytes");
        TORCH_CHECK(bytes <= CheckedMulInt64(recv_buffer_tokens, scale_row_bytes, "scale staging capacity"),
                    "Packed scales exceed symmetric scale capacity");
        tiling.packed_peer_scales = workspace_base + dispatch_workspace.x_scales_buffer_offset;
        // Self scales go straight to owned output; their unused packed interval
        // holds one cache-isolated flag per AIV when helper cores are available.
        const uint64_t self = tiling.packed_peer_scales + uint64_t(rank) * uint64_t(peer_bytes);
        const uint64_t padding = (512U - self % 512U) % 512U;
        const uint64_t flag_bytes = uint64_t(resolved_num_aiv) * 512U;
        if (metadata_first && metadata_first < resolved_num_aiv && padding <= uint64_t(peer_bytes) &&
            flag_bytes <= uint64_t(peer_bytes) - padding)
            tiling.packed_scale_ready = self + padding;
    }

    const char* host_poll = std::getenv("DEEPEP_CLOS_NOTIFY_HOST_POLL");
    if (!cached_mode && num_worst_tokens == 0 && !capturing && use_udma &&
        (!host_poll || std::strcmp(host_poll, "1") == 0)) {
        tiling.notify_host_counts = reinterpret_cast<uint64_t>(shmem.PrepareNotifyHostCounts(1 + num_local_experts));
    }
    if (tiling.notify_host_counts) {
        tiling.notify_probe_slot = probe.NotifyAddress();
        tiling.notify_probe_seq = probe.NotifySequence();
    }
    host_timing.Value(MappedCounts, tiling.notify_host_counts != 0);
    // One notify/plan AIV owns each logical channel. Dispatch still launches
    // block_dim communication AIVs and consumes every channel in this layout.
    auto notify_tiling = tiling;
    notify_tiling.block_dim = static_cast<uint32_t>(num_channels);
    host_timing.Mark(NotifySubmitBegin);
    probe.Mark(ProbePoint::NotifyBegin);
    auto* active_trace = !capturing && use_udma ? trace_sink : nullptr;
    if (cached_mode) {
        LaunchCachedNotifyDispatchKernel(tiling, shmem.FftsAddr(), active_trace);
        if (rebuild_cached_plan)
            LaunchCachedDispatchPlanKernel(is_token_in_rank, *dispatch_plan, send_head, notify_tiling,
                                           shmem.FftsAddr());
    } else {
        LaunchNotifyDispatchKernel(*num_tokens_per_rank, *num_tokens_per_expert, is_token_in_rank, rank_prefix_matrix,
                                   channel_prefix_matrix, recv_channel_prefix_matrix, notify_num_recv_tokens,
                                   notify_num_recv_tokens_per_expert, dispatch_plan, send_head, notify_tiling,
                                   symmetric_buffer, shmem.FftsAddr(), active_trace);
    }
    probe.Mark(ProbePoint::NotifyEnd);
    host_timing.Mark(NotifySubmitted);
    host_timing.Mark(CountWaitBegin);
    int64_t num_recv_tokens = 0;
    std::vector<int64_t> num_recv_tokens_per_expert_list;
    if (cached_mode) {
        probe.SetWaitPath(4);
        num_recv_tokens = cached_num_recv_tokens;
    } else if (num_worst_tokens > 0) {
        probe.SetWaitPath(3);
        num_recv_tokens = num_worst_tokens;
    } else {
        // Mapped publication waits for counts only; the fallback copies both
        // count arrays once after Notify. Fixed-capacity/cached skip both paths.
        torch::Tensor recv_counts_cpu;
        std::vector<int32_t> published_counts;
        const int32_t* recv_counts;
        probe.SetWaitPath(tiling.notify_host_counts ? 1 : 2);
        probe.Mark(ProbePoint::WaitBegin);
        if (tiling.notify_host_counts) {
            published_counts = shmem.WaitNotifyHostCounts(1 + num_local_experts, host_timing.TotalSlot());
            recv_counts = published_counts.data();
        } else {
            recv_counts_cpu = notify_counts.cpu();
            host_timing.Mark(TotalObserved);
            recv_counts = recv_counts_cpu.data_ptr<int32_t>();
        }
        probe.Mark(ProbePoint::WaitEnd);
        host_timing.Mark(CountsObserved);
        num_recv_tokens = static_cast<int64_t>(recv_counts[0]);
        TORCH_CHECK(num_recv_tokens >= 0, "notify_dispatch returned a negative receive count");

        const int32_t* recv_expert_counts = recv_counts + (tiling.notify_host_counts ? 1 : kNotifyExpertCountsOffset);
        num_recv_tokens_per_expert_list.reserve(static_cast<std::size_t>(num_local_experts));
        // The notify kernel returns raw counts; the public list is aligned here.
        for (int64_t expert = 0; expert < num_local_experts; ++expert) {
            const int64_t raw_count = static_cast<int64_t>(recv_expert_counts[expert]);
            TORCH_CHECK(raw_count >= 0, "notify_dispatch returned a negative expert receive count");
            num_recv_tokens_per_expert_list.push_back(
                expert_alignment == 1 ? raw_count : AlignUpInt64(raw_count, expert_alignment));
        }
    }

    TORCH_CHECK(num_recv_tokens <= std::numeric_limits<uint32_t>::max(),
                "num_recv_tokens must fit uint32 dispatch tiling");
    TORCH_CHECK(num_recv_tokens <= recv_buffer_tokens, "dispatch output requires ", num_recv_tokens,
                " token slots, but the symmetric workspace reserves ", recv_buffer_tokens);
    tiling.num_output_tokens = static_cast<uint32_t>(num_recv_tokens);

    probe.Mark(ProbePoint::OutputsBegin);
    torch::Tensor recv_x, recv_src_idx;
    c10::optional<torch::Tensor> recv_x_scales, recv_topk_idx, recv_topk_weights;
    const auto scale_options = x_scales ? x_scales->options() : torch::TensorOptions{};
    const bool return_topk = topk_idx.has_value() && !omit_topk_output;
    allocator.EmptyBatch({
        {&recv_x, {num_recv_tokens, hidden}, x.options()},
        {x_scales ? &recv_x_scales.emplace() : nullptr, {num_recv_tokens, num_scales}, scale_options},
        {return_topk ? &recv_topk_idx.emplace() : nullptr, {num_recv_tokens, num_topk}, index_options},
        {topk_weights ? &recv_topk_weights.emplace() : nullptr, {num_recv_tokens, num_topk}, weight_options},
        {&recv_src_idx, {cached_mode ? 0 : num_recv_tokens}, int_options},
    });
    if (tiling.channel_metadata) {
        tiling.metadata_src_output = cached_mode ? 0 : reinterpret_cast<uint64_t>(recv_src_idx.data_ptr());
        tiling.metadata_topk_output =
            recv_topk_idx.has_value() ? reinterpret_cast<uint64_t>(recv_topk_idx->data_ptr()) : 0;
        tiling.metadata_weight_output =
            recv_topk_weights.has_value() ? reinterpret_cast<uint64_t>(recv_topk_weights->data_ptr()) : 0;
    }
    probe.Mark(ProbePoint::OutputsEnd);
    host_timing.Mark(OutputReady);
    host_timing.Mark(CommSubmitBegin);
    probe.Mark(ProbePoint::DispatchBegin);
    LaunchDispatchKernel(x, x_scales, topk_idx, topk_weights, num_tokens_per_rank, is_token_in_rank,
                         num_tokens_per_expert, recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights,
                         rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, send_head,
                         dispatch_plan, tiling, symmetric_buffer, shmem.FftsAddr(), use_udma, active_trace);
    probe.Mark(ProbePoint::DispatchEnd);
    host_timing.Mark(CommSubmitted);
    host_timing.Finish();
    probe.Finish();
    return {recv_x,
            recv_x_scales,
            recv_topk_idx,
            recv_topk_weights,
            num_recv_tokens_per_expert_list,
            rank_prefix_matrix,
            channel_prefix_matrix,
            recv_channel_prefix_matrix,
            recv_src_idx,
            send_head,
            dispatch_plan};
}

}  // namespace ascend_deepep::ops
