#include "ops/combine.h"
#include "ops/dispatch_device_timing.h"
#include "runtime/kernel_trace.h"
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <algorithm>

#include "common/types.h"
#include "common/platform.h"
#include "common/udma_schedule.h"
#include "ops/launcher.h"
#include "runtime/buffer_runtime.h"
#include "ops/stream_allocator.h"
#include "runtime/shmem_instance.h"

namespace {

uint32_t ParseCombinePayloadMaxRows(const char* value, uint64_t payload_row_bytes)
{
    if (!value) return payload_row_bytes <= 8192U ? 4U : (payload_row_bytes < 32768U ? 2U : 1U);
    uint32_t rows = 0;
    TORCH_CHECK(*value, "DEEPEP_CLOS_COMBINE_PAYLOAD_MAX_ROWS must be an integer in [1, 32]");
    for (const char* p = value; *p; ++p) {
        TORCH_CHECK(*p >= '0' && *p <= '9', "DEEPEP_CLOS_COMBINE_PAYLOAD_MAX_ROWS must be an integer in [1, 32]");
        rows = rows * 10U + uint32_t(*p - '0');
        TORCH_CHECK(rows <= 32U, "DEEPEP_CLOS_COMBINE_PAYLOAD_MAX_ROWS must be in [1, 32]");
    }
    TORCH_CHECK(rows >= 1U, "DEEPEP_CLOS_COMBINE_PAYLOAD_MAX_ROWS must be in [1, 32]");
    return rows;
}

constexpr int64_t kMaxCombineAiv = ascend_deepep::platform::kMaxNumAiv;
constexpr int64_t kMaxCombineTopk = 128;
constexpr int64_t kCombineUbBytes = ascend_deepep::platform::kKernelUbBytes;
constexpr int64_t kCombineAlignmentBytes = 32;
constexpr int64_t kCombineWorkspaceBaseAlignment = 512;
constexpr int64_t kCombineUdmaCompletionSignalBytes = ascend_deepep::udma::kSignalBytes;
constexpr int64_t kCombineUdmaWqeScratchBytes = ascend_deepep::udma::kBatchWqes * ascend_deepep::udma::kWqeBytes;
constexpr uint32_t kCombineDtypeBfloat16 = 0;
constexpr uint32_t kCombineDtypeFloat16 = 1;

struct CombineWorkspaceLayout {
    int64_t token_capacity;
    int64_t x_row_stride;
    int64_t topk_weights_row_stride;
    int64_t x_buffer_offset;
    int64_t topk_weights_buffer_offset;
    int64_t udma_completion_signal_offset;
    int64_t total_bytes;
    int64_t end_offset;
};

int64_t AlignUpInt64(int64_t value, int64_t alignment)
{
    TORCH_CHECK(value >= 0, "combine alignment input must be nonnegative");
    TORCH_CHECK(alignment > 0, "combine alignment must be positive");
    TORCH_CHECK(value <= std::numeric_limits<int64_t>::max() - alignment + 1, "combine alignment overflow");
    return (value + alignment - 1) / alignment * alignment;
}

int64_t CheckedMulInt64(int64_t lhs, int64_t rhs, const char* name)
{
    TORCH_CHECK(lhs >= 0 && rhs >= 0, name, " factors must be nonnegative");
    TORCH_CHECK(lhs == 0 || rhs <= std::numeric_limits<int64_t>::max() / lhs, name, " size overflow");
    return lhs * rhs;
}

CombineWorkspaceLayout MakeCombineWorkspaceLayout(int64_t base_offset, int64_t return_ranks, int64_t num_tokens,
                                                  int64_t hidden_bytes, int64_t topk_weights_row_bytes, bool use_udma,
                                                  int64_t symmetric_buffer_bytes)
{
    TORCH_CHECK(base_offset >= 0 && base_offset <= symmetric_buffer_bytes,
                "combine workspace base must be within the symmetric buffer");
    TORCH_CHECK(base_offset % kCombineWorkspaceBaseAlignment == 0, "combine workspace base must be 512-byte aligned");
    TORCH_CHECK(num_tokens > 0, "combine workspace requires at least one original token");
    const int64_t x_row_stride = AlignUpInt64(hidden_bytes, kCombineAlignmentBytes);
    const int64_t topk_weights_row_stride =
        topk_weights_row_bytes > 0 ? AlignUpInt64(topk_weights_row_bytes, kCombineAlignmentBytes) : 0;
    const int64_t bytes_per_rank_token = x_row_stride + topk_weights_row_stride;
    TORCH_CHECK(bytes_per_rank_token > 0, "combine workspace requires a nonempty token row");

    const int64_t token_capacity = num_tokens;

    const int64_t total_slots = CheckedMulInt64(return_ranks, token_capacity, "combine workspace slots");
    const int64_t x_buffer_bytes = CheckedMulInt64(total_slots, x_row_stride, "combine x workspace");
    const int64_t topk_weights_buffer_bytes =
        CheckedMulInt64(total_slots, topk_weights_row_stride, "combine top-k weights workspace");
    TORCH_CHECK(x_buffer_bytes <= std::numeric_limits<int64_t>::max() - topk_weights_buffer_bytes,
                "combine workspace size overflow");
    const int64_t payload_bytes = x_buffer_bytes + topk_weights_buffer_bytes;
    TORCH_CHECK(base_offset <= std::numeric_limits<int64_t>::max() - payload_bytes,
                "combine workspace end offset overflows int64");
    const int64_t payload_end = base_offset + payload_bytes;
    // Same fixed marker header as dispatch; resetting it cannot overwrite
    // a slower rank's previous payload/notify workspace.
    const int64_t udma_completion_signal_offset = use_udma ? 0 : payload_end;
    const int64_t end_offset = payload_end;
    return {token_capacity,
            x_row_stride,
            topk_weights_row_stride,
            base_offset,
            base_offset + x_buffer_bytes,
            udma_completion_signal_offset,
            end_offset - base_offset,
            end_offset};
}

void CheckNpuContiguous(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, name, " must be an NPU tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void CheckOptionalNpuContiguous(const c10::optional<torch::Tensor>& tensor, const char* name)
{
    if (tensor.has_value()) {
        CheckNpuContiguous(*tensor, name);
    }
}

int64_t ResolveNumAiv(int64_t num_aiv)
{
    TORCH_CHECK(num_aiv >= 0, "num_aiv must be greater than or equal to zero");
    const int64_t resolved = num_aiv == 0 ? 32 : num_aiv;
    TORCH_CHECK(resolved % 2 == 0, "num_aiv must be even");
    TORCH_CHECK(resolved <= kMaxCombineAiv, "num_aiv must not exceed ", kMaxCombineAiv, ", got ", resolved);
    return resolved;
}

}  // namespace

namespace ascend_deepep::ops {

CombineEpilogue::CombineEpilogue(std::function<CombineResult()> launch)
    : launch_(std::move(launch)),
      stream_id_(c10_npu::getCurrentNPUStream().id()),
      device_index_(c10_npu::getCurrentNPUStream().device_index())
{
}

void CombineEpilogue::SetOwner(c10::intrusive_ptr<runtime::BufferRuntime> owner)
{
    owner_ = std::move(owner);
}

CombineResult CombineEpilogue::Run()
{
    TORCH_CHECK(!consumed_, "combine epilogue has already been consumed");
    TORCH_CHECK(owner_ && owner_->IsInitialized(), "combine epilogue Buffer is destroyed");
    const auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK(stream.device_index() == device_index_ && stream.id() == stream_id_,
                "combine epilogue must run on its original device and communication stream");
    consumed_ = true;  // A failed launch must not be silently retried.
    return launch_();
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> Combine(
    torch::Tensor x, c10::optional<torch::Tensor> topk_weights, c10::optional<torch::Tensor> bias_0,
    c10::optional<torch::Tensor> bias_1, torch::Tensor src_idx, torch::Tensor rank_prefix_matrix,
    torch::Tensor channel_prefix_matrix, torch::Tensor send_head, int64_t num_aiv,
    int64_t num_max_nvl_chunked_send_tokens, int64_t num_max_nvl_chunked_recv_tokens, int rank, int world_size,
    std::size_t symmetric_buffer_bytes, std::size_t notify_workspace_bytes, bool use_udma, ShmemInstance& shmem,
    void* symmetric_buffer, c10::optional<int64_t> allocation_stream_id, c10::optional<int64_t> num_max_tokens_per_rank,
    int64_t udma_peers_per_worker, int64_t udma_wqes_per_visit, c10::intrusive_ptr<CombineEpilogue>* epilogue,
    c10::optional<torch::Tensor> expanded_x, c10::optional<torch::Tensor> single_source_slots,
    std::function<void()> unpermute, c10::optional<torch::Tensor> pipeline_mapping,
    c10::optional<torch::Tensor> pipeline_values, int64_t pipeline_chunk_tokens, int64_t reduce_num_aiv,
    const std::vector<int64_t>& launch_plan, c10::optional<torch::Tensor> send_channel_prefix_matrix,
    trace::KernelTrace* trace_sink, c10::optional<torch::Tensor> combine_plan, int64_t route_topk)
{
    const auto udma_launch =
        shmem.ResolveLaunch(launch_plan, true, udma_peers_per_worker, udma_wqes_per_visit, num_aiv);
    udma_peers_per_worker = udma_launch.peers;
    udma_wqes_per_visit = udma_launch.visit;
    StreamAllocator allocator(allocation_stream_id);
    allocator.Record({x, topk_weights, bias_0, bias_1, src_idx, rank_prefix_matrix, channel_prefix_matrix, send_head,
                      expanded_x, single_source_slots, send_channel_prefix_matrix, combine_plan});
    CheckNpuContiguous(x, "x");
    CheckNpuContiguous(src_idx, "src_idx");
    CheckNpuContiguous(rank_prefix_matrix, "rank_prefix_matrix");
    CheckNpuContiguous(channel_prefix_matrix, "channel_prefix_matrix");
    CheckNpuContiguous(send_head, "send_head");
    CheckOptionalNpuContiguous(topk_weights, "topk_weights");
    CheckOptionalNpuContiguous(bias_0, "bias_0");
    CheckOptionalNpuContiguous(bias_1, "bias_1");

    TORCH_CHECK(world_size > 0, "world_size must be greater than zero");
    TORCH_CHECK(rank >= 0 && rank < world_size, "rank must be in [0, world_size)");
    TORCH_CHECK(x.dim() == 2, "x must have shape [num_recv_tokens, hidden]");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 || x.scalar_type() == torch::kFloat16,
                "x must be bfloat16 or float16");
    TORCH_CHECK(src_idx.dim() == 1, "src_idx must have shape [num_recv_tokens]");
    TORCH_CHECK(src_idx.scalar_type() == torch::kInt32, "src_idx must be int32");
    TORCH_CHECK(src_idx.size(0) == x.size(0), "src_idx and x must have the same num_recv_tokens");
    TORCH_CHECK(rank_prefix_matrix.dim() == 2, "rank_prefix_matrix must have shape [num_ranks, num_ranks]");
    TORCH_CHECK(channel_prefix_matrix.dim() == 2, "channel_prefix_matrix must have shape [num_ranks, num_channels]");
    TORCH_CHECK(send_head.dim() == 2, "send_head must have shape [num_tokens, num_ranks]");
    TORCH_CHECK(rank_prefix_matrix.scalar_type() == torch::kInt32, "rank_prefix_matrix must be int32");
    TORCH_CHECK(channel_prefix_matrix.scalar_type() == torch::kInt32, "channel_prefix_matrix must be int32");
    TORCH_CHECK(send_head.scalar_type() == torch::kInt32, "send_head must be int32");
    TORCH_CHECK(rank_prefix_matrix.size(0) == world_size, "rank_prefix_matrix first dim must equal world_size");
    TORCH_CHECK(rank_prefix_matrix.size(1) == world_size, "rank_prefix_matrix second dim must equal world_size");
    TORCH_CHECK(channel_prefix_matrix.size(0) == world_size, "channel_prefix_matrix first dim must equal world_size");
    TORCH_CHECK(send_head.size(1) == world_size, "send_head second dim must equal world_size");
    TORCH_CHECK(num_max_nvl_chunked_send_tokens > 0, "num_max_nvl_chunked_send_tokens must be greater than zero");
    TORCH_CHECK(num_max_nvl_chunked_recv_tokens > 0, "num_max_nvl_chunked_recv_tokens must be greater than zero");
    TORCH_CHECK(num_max_nvl_chunked_send_tokens < num_max_nvl_chunked_recv_tokens,
                "num_max_nvl_chunked_send_tokens must be smaller than num_max_nvl_chunked_recv_tokens");

    const int64_t resolved_num_aiv = ResolveNumAiv(num_aiv);
    TORCH_CHECK(resolved_num_aiv >= 8, "communication num_aiv must be at least 8");
    const int64_t num_channels = channel_prefix_matrix.size(1);
    TORCH_CHECK(num_channels > 0 && num_channels <= kMaxCombineAiv && num_channels % 2 == 0,
                "invalid dispatch channel count");
    TORCH_CHECK(reduce_num_aiv >= 0, "reduce_num_aiv must be nonnegative");
    const int64_t reduce_aivs = reduce_num_aiv == 0 ? resolved_num_aiv : ResolveNumAiv(reduce_num_aiv);
    TORCH_CHECK(use_udma || (resolved_num_aiv == num_channels && reduce_aivs == num_channels),
                "independent combine/reduce core counts require UDMA");
    TORCH_CHECK(epilogue || reduce_aivs == resolved_num_aiv, "independent reduction cores require split combine");
    TORCH_CHECK(!pipeline_chunk_tokens || resolved_num_aiv == num_channels,
                "unpermute pipeline requires combine cores to match dispatch channels");
    if (use_udma) {
        TORCH_CHECK(shmem.SharedJetty(), "UDMA requires a shared-Jetty Buffer runtime");
        TORCH_CHECK(udma_peers_per_worker > 0 && udma_peers_per_worker <= ascend_deepep::udma::kMaxRankPeers &&
                        ascend_deepep::udma::ValidPeers(udma_peers_per_worker),
                    "udma_peers_per_worker must be 1, 2, 4, 8, 16 or 32");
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

    const int64_t num_tokens = send_head.size(0);
    const int64_t token_capacity = num_max_tokens_per_rank.value_or(num_tokens);
    TORCH_CHECK(token_capacity > 0 && num_tokens <= token_capacity,
                "combine requires a positive common capacity >= local token count");
    const int64_t num_recv_tokens = x.size(0);
    const int64_t hidden = x.size(1);
    const int64_t x_element_bytes = x.element_size();
    const int64_t hidden_bytes = CheckedMulInt64(hidden, x_element_bytes, "combine hidden row");
    TORCH_CHECK(hidden_bytes > 0, "combine hidden row must not be empty");
    const int64_t communication_ub_bytes = kCombineUbBytes - (use_udma ? kCombineUdmaWqeScratchBytes : 0);
    TORCH_CHECK(AlignUpInt64(hidden_bytes, kCombineAlignmentBytes) <= communication_ub_bytes,
                "one combine token row requires ", hidden_bytes,
                " bytes plus alignment, but the combine staging area provides ", communication_ub_bytes, " bytes");
    // The ordinary UDMA V2 epilogue writes every original token, including
    // tokens with no contributors. Its UB accumulators remain zero-initialized;
    // no previous output contents are read. Other paths retain their allocation.
    const bool overwrite_output =
        use_udma && epilogue && !unpermute && !pipeline_chunk_tokens && !shmem.TokenSchedule();
    auto recv_x = overwrite_output ? allocator.Empty({num_tokens, hidden}, x.options())
                                   : allocator.Zeros({num_tokens, hidden}, x.options());

    c10::optional<torch::Tensor> recv_topk_weights = c10::nullopt;
    int64_t num_topk = 0;
    if (topk_weights.has_value()) {
        TORCH_CHECK(topk_weights->dim() == 2, "topk_weights must have shape [num_tokens, num_topk]");
        TORCH_CHECK(topk_weights->scalar_type() == torch::kFloat32, "topk_weights must be float32");
        TORCH_CHECK(topk_weights->size(0) == num_recv_tokens, "topk_weights and x must have the same num_recv_tokens");
        num_topk = topk_weights->size(1);
        TORCH_CHECK(num_topk > 0, "topk_weights second dim must be greater than zero");
        TORCH_CHECK(num_topk <= kMaxCombineTopk, "num_topk must not exceed ", kMaxCombineTopk,
                    " for the combine UB layout");
        recv_topk_weights = overwrite_output ? allocator.Empty({num_tokens, num_topk}, topk_weights->options())
                                             : allocator.Zeros({num_tokens, num_topk}, topk_weights->options());
    }
    if (bias_0.has_value()) {
        TORCH_CHECK(bias_0->dim() == 2 && bias_0->size(0) == num_tokens && bias_0->size(1) == hidden,
                    "bias_0 must have shape [num_tokens, hidden]");
        TORCH_CHECK(bias_0->scalar_type() == x.scalar_type(), "bias_0 must have the same dtype as x");
    }
    if (bias_1.has_value()) {
        TORCH_CHECK(bias_1->dim() == 2 && bias_1->size(0) == num_tokens && bias_1->size(1) == hidden,
                    "bias_1 must have shape [num_tokens, hidden]");
        TORCH_CHECK(bias_1->scalar_type() == x.scalar_type(), "bias_1 must have the same dtype as x");
    }

    TORCH_CHECK(num_tokens <= std::numeric_limits<int32_t>::max(), "num_tokens must fit int32 combine indexing");
    TORCH_CHECK(num_recv_tokens <= std::numeric_limits<int32_t>::max(),
                "num_recv_tokens must fit int32 combine indexing");
    TORCH_CHECK(hidden <= std::numeric_limits<int32_t>::max(), "hidden must fit int32 combine indexing");

    const int64_t topk_weights_row_bytes =
        CheckedMulInt64(num_topk, static_cast<int64_t>(sizeof(float)), "combine top-k weights row");
    TORCH_CHECK(notify_workspace_bytes <= static_cast<std::size_t>(std::numeric_limits<int64_t>::max()),
                "Buffer notify workspace reservation exceeds int64");
    const int64_t control_bytes =
        use_udma ? CheckedMulInt64(world_size, kCombineUdmaCompletionSignalBytes, "UDMA control header") : 0;
    TORCH_CHECK(static_cast<int64_t>(notify_workspace_bytes) <= std::numeric_limits<int64_t>::max() - control_bytes,
                "combine workspace base overflows int64");
    const int64_t workspace_base_offset = control_bytes + static_cast<int64_t>(notify_workspace_bytes);
    // The original Top-K belongs to the route even when weights are absent.
    // Legacy callers (route_topk == 0), MTE and token scheduling retain P slots.
    TORCH_CHECK(route_topk >= 0 && route_topk <= kMaxCombineTopk, "invalid dispatch route width");
    const bool compact = use_udma && epilogue && !shmem.TokenSchedule() && route_topk > 0 && route_topk < world_size;
    TORCH_CHECK(compact == combine_plan.has_value(), "combine return plan does not match the dispatch route");
    const int64_t return_ranks = compact ? route_topk : world_size;
    const int64_t rank_stride = AlignUpInt64(world_size, 8);
    if (compact) {
        TORCH_CHECK(!unpermute && !pipeline_chunk_tokens && !expanded_x.has_value(),
                    "compact Combine requires materialized peer rows");
        TORCH_CHECK(!topk_weights || num_topk == route_topk, "combine weights must match the dispatch route width");
        CheckNpuContiguous(*combine_plan, "combine_plan");
        TORCH_CHECK(combine_plan->scalar_type() == torch::kInt32 && combine_plan->device() == x.device() &&
                        combine_plan->dim() == 1 && combine_plan->numel() == rank_stride + world_size * num_channels,
                    "invalid compact Combine return plan");
        TORCH_CHECK(CheckedMulInt64(world_size, token_capacity, "combine route bound") <=
                        std::numeric_limits<int32_t>::max(),
                    "combine route offsets must fit int32");
    }
    const CombineWorkspaceLayout workspace = MakeCombineWorkspaceLayout(
        workspace_base_offset, return_ranks, token_capacity, hidden_bytes,
        topk_weights.has_value() ? topk_weights_row_bytes : 0, use_udma, static_cast<int64_t>(symmetric_buffer_bytes));
    TORCH_CHECK(num_tokens <= workspace.token_capacity, "combine requires capacity for ", num_tokens,
                " original tokens per rank, but the symmetric workspace only provides ", workspace.token_capacity);
    TORCH_CHECK(workspace.token_capacity <= std::numeric_limits<uint32_t>::max(),
                "combine token capacity must fit uint32 tiling");
    TORCH_CHECK(workspace.end_offset <= static_cast<int64_t>(symmetric_buffer_bytes),
                "combine workspace exceeds the symmetric buffer");
    TORCH_CHECK(expanded_x.has_value() == single_source_slots.has_value(),
                "both single-source combine inputs must be provided");
    TORCH_CHECK(!unpermute || (expanded_x.has_value() && use_udma && epilogue != nullptr),
                "early single-source combine requires expanded UDMA inputs and an epilogue");
    ascend_deepep::CombineTilingData tiling{};
    CombineDeviceTimingSlot().reset();
    c10::optional<torch::Tensor> combine_trace;
    const char* trace_option = std::getenv("DEEPEP_CLOS_COMBINE_DEVICE_TIMING");
    TORCH_CHECK(!trace_option || std::strcmp(trace_option, "0") == 0 || std::strcmp(trace_option, "1") == 0,
                "DEEPEP_CLOS_COMBINE_DEVICE_TIMING must be 0 or 1");
    if (trace_option && std::strcmp(trace_option, "1") == 0) {
        TORCH_CHECK(use_udma && epilogue && !shmem.TokenSchedule() && !unpermute && !pipeline_chunk_tokens &&
                        !expanded_x.has_value(),
                    "combine device timing requires ordinary peer-scheduled split UDMA combine");
        TORCH_CHECK(c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                    "combine device timing does not support graph capture");
        combine_trace = allocator.Empty({resolved_num_aiv, 64}, x.options().dtype(torch::kInt64));
        tiling.combine_device_trace = reinterpret_cast<uint64_t>(combine_trace->data_ptr());
        CombineDeviceTimingSlot() = combine_trace;
    }
    tiling.instance_id = shmem.InstanceId();
    if (use_udma) tiling.npu_timeout_cycles = shmem.NpuTimeoutCycles();
    if (expanded_x.has_value()) {
        TORCH_CHECK(use_udma && epilogue != nullptr, "single-source combine requires the UDMA V2 path");
        CheckNpuContiguous(*expanded_x, "expanded_x");
        CheckNpuContiguous(*single_source_slots, "single_source_slots");
        TORCH_CHECK(expanded_x->device() == x.device() && expanded_x->scalar_type() == x.scalar_type() &&
                        expanded_x->dim() == 2 && expanded_x->size(1) == hidden &&
                        expanded_x->size(0) <= std::numeric_limits<int32_t>::max(),
                    "invalid expanded source");
        TORCH_CHECK(single_source_slots->device() == x.device() &&
                        single_source_slots->scalar_type() == torch::kInt32 && single_source_slots->dim() == 1 &&
                        single_source_slots->size(0) == num_recv_tokens,
                    "invalid single-source slots");
        tiling.expanded_x = reinterpret_cast<uint64_t>(expanded_x->data_ptr());
        tiling.single_source_slots = reinterpret_cast<uint64_t>(single_source_slots->data_ptr());
        tiling.num_expanded_tokens = static_cast<uint32_t>(expanded_x->size(0));
    }
    tiling.rank = static_cast<uint32_t>(rank);
    tiling.world_size = static_cast<uint32_t>(world_size);
    tiling.num_tokens = static_cast<uint32_t>(num_tokens);
    tiling.num_recv_tokens = static_cast<uint32_t>(num_recv_tokens);
    tiling.hidden = static_cast<uint32_t>(hidden);
    tiling.num_topk = static_cast<uint32_t>(num_topk);
    tiling.block_dim = static_cast<uint32_t>(resolved_num_aiv);
    tiling.num_channels = static_cast<uint32_t>(num_channels);
    tiling.udma_peer_order = udma_launch.order;
    tiling.udma_ranks_per_group = udma_launch.group;
    tiling.udma_workers_per_peer = udma_launch.workers;
    tiling.udma_qps_per_worker = udma_launch.qps;
    tiling.udma_peers_per_worker = static_cast<uint32_t>(udma_peers_per_worker);
    tiling.udma_wqes_per_visit = static_cast<uint32_t>(udma_wqes_per_visit);
    tiling.udma_token_schedule = use_udma && shmem.TokenSchedule();
    // Serial unpermute materializes every self row; remote single-source rows
    // may still read expanded_x through the sender's existing slot mapping.
    // Every sending AIV posts before its self copy, including fused/remaining
    // and token paths. Legacy mode 0 and the old AFTER_SUBMIT=0 cannot opt out.
    tiling.udma_self_copy_after_submit = use_udma;
    if (use_udma && epilogue && !tiling.udma_token_schedule && !unpermute && !pipeline_chunk_tokens) {
        const char* overlap = std::getenv("DEEPEP_CLOS_COMBINE_PARALLEL_SELF_COPY");
        const bool use_spare_aivs = udma_launch.self_copy >= 0 ? udma_launch.self_copy == 1
                                                               : overlap && overlap[0] == '1' && overlap[1] == '\0';
        // After-submit retains each AIV's self-copy channels, including weights.
        // Spare-AIV self-copy is still unweighted-only: weighted peers already
        // use spare AIVs for SIMT stores and must keep their original ownership.
        if (use_spare_aivs && !topk_weights) {
            tiling.udma_self_copy_first_aiv = ascend_deepep::udma::MetadataFirst(
                tiling.world_size, tiling.udma_peers_per_worker, tiling.block_dim, tiling.udma_peer_order,
                tiling.udma_ranks_per_group, tiling.udma_workers_per_peer);
        }
    }
    tiling.udma_weight_mode = udma_launch.weight_mode;
    tiling.has_topk_weights = topk_weights.has_value() ? 1U : 0U;
    tiling.has_bias_0 = bias_0.has_value() ? 1U : 0U;
    tiling.has_bias_1 = bias_1.has_value() ? 1U : 0U;
    tiling.x_dtype = x.scalar_type() == torch::kBFloat16 ? kCombineDtypeBfloat16 : kCombineDtypeFloat16;
    tiling.x_element_bytes = static_cast<uint32_t>(x_element_bytes);
    tiling.token_capacity = static_cast<uint32_t>(workspace.token_capacity);
    if (compact) {
        tiling.combine_return_slots = static_cast<uint32_t>(return_ranks * token_capacity);
        tiling.combine_tx_bases = reinterpret_cast<uint64_t>(combine_plan->data_ptr());
    }
    tiling.x_row_stride = static_cast<uint32_t>(workspace.x_row_stride);
    tiling.topk_weights_row_stride = static_cast<uint32_t>(workspace.topk_weights_row_stride);
    // The ordinary split path owns a fully materialized, contiguous input
    // through its reduction epilogue. Local rows need no SHMEM staging.
    // Early single-source, pipeline and token schedules retain their copies.
    tiling.combine_direct_self = use_udma && epilogue && !tiling.udma_token_schedule && !unpermute &&
                                 !pipeline_chunk_tokens && !expanded_x.has_value();
    // Legacy staging controls never re-enable a copy on the direct-self path.
    // For staging, only the local reader uses compact dispatch row order.
    const char* compact_self = std::getenv("DEEPEP_CLOS_COMBINE_COMPACT_SELF");
    TORCH_CHECK(!compact_self || std::strcmp(compact_self, "0") == 0 || std::strcmp(compact_self, "1") == 0,
                "DEEPEP_CLOS_COMBINE_COMPACT_SELF must be 0 or 1");
    const bool compact_self_enabled = !compact_self || std::strcmp(compact_self, "1") == 0;
    tiling.compact_self_rows =
        compact_self_enabled && !tiling.combine_direct_self && use_udma && epilogue && !tiling.udma_token_schedule &&
        !unpermute && !pipeline_chunk_tokens && !expanded_x.has_value() && x.scalar_type() == torch::kBFloat16 &&
        workspace.x_row_stride == hidden_bytes &&
        (!topk_weights.has_value() || workspace.topk_weights_row_stride == topk_weights_row_bytes);
    const char* wqe_fast = std::getenv("DEEPEP_CLOS_COMBINE_WQE_FAST");
    TORCH_CHECK(!wqe_fast || std::strcmp(wqe_fast, "0") == 0 || std::strcmp(wqe_fast, "1") == 0,
                "DEEPEP_CLOS_COMBINE_WQE_FAST must be 0 or 1");
    tiling.combine_wqe_fast = wqe_fast && std::strcmp(wqe_fast, "1") == 0 && use_udma && epilogue &&
                              !tiling.udma_token_schedule && !unpermute && !pipeline_chunk_tokens &&
                              !expanded_x.has_value();
    const uint32_t payload_max_rows = ParseCombinePayloadMaxRows(std::getenv("DEEPEP_CLOS_COMBINE_PAYLOAD_MAX_ROWS"),
                                                                 static_cast<uint64_t>(hidden_bytes));
    tiling.combine_payload_max_rows = use_udma && epilogue && !tiling.udma_token_schedule && !unpermute &&
                                              !pipeline_chunk_tokens && !expanded_x.has_value() &&
                                              workspace.x_row_stride == hidden_bytes &&
                                              send_channel_prefix_matrix.has_value()
                                          ? payload_max_rows
                                          : 1U;
    const char* self_db = std::getenv("DEEPEP_CLOS_COMBINE_SELF_DOUBLE_BUFFER");
    TORCH_CHECK(!self_db || std::strcmp(self_db, "0") == 0 || std::strcmp(self_db, "1") == 0,
                "DEEPEP_CLOS_COMBINE_SELF_DOUBLE_BUFFER must be 0 or 1");
    tiling.combine_self_double_buffer = self_db && std::strcmp(self_db, "1") == 0 && tiling.compact_self_rows;
    const char* compact_weights = std::getenv("DEEPEP_CLOS_COMBINE_COMPACT_WEIGHTS");
    TORCH_CHECK(!compact_weights || std::strcmp(compact_weights, "0") == 0 || std::strcmp(compact_weights, "1") == 0,
                "DEEPEP_CLOS_COMBINE_COMPACT_WEIGHTS must be 0 or 1");
    const bool compact_weights_enabled = !compact_weights || std::strcmp(compact_weights, "1") == 0;
    // V2 supplies the original send prefixes. Older native callers without
    // that mapping retain their token-addressed weight layout.
    // Fixed token-addressed weights cannot be used inside a compact buffer.
    tiling.combine_compact_weights = (compact || compact_weights_enabled) && send_channel_prefix_matrix.has_value() &&
                                     topk_weights.has_value() && use_udma && epilogue && !tiling.udma_token_schedule &&
                                     !unpermute && !pipeline_chunk_tokens && !expanded_x.has_value();
    // Mixed legacy weight descriptors still require token-addressed rows.
    if (topk_weights.has_value() && !tiling.combine_compact_weights) tiling.combine_payload_max_rows = 1U;
    if (compact || tiling.combine_compact_weights || tiling.combine_payload_max_rows > 1U) {
        TORCH_CHECK(send_channel_prefix_matrix.has_value(),
                    "compact combine requires the original dispatch send channel prefixes");
        CheckNpuContiguous(*send_channel_prefix_matrix, "send_channel_prefix_matrix");
        TORCH_CHECK(send_channel_prefix_matrix->scalar_type() == torch::kInt32 &&
                        send_channel_prefix_matrix->sizes() == channel_prefix_matrix.sizes() &&
                        send_channel_prefix_matrix->device() == x.device(),
                    "send channel prefixes must be int32 [world_size, dispatch_channels] on the input device");
        // Weight-only reduction reuses UB after payload reduction has drained:
        // 2 * 512 B vectors, aligned prefix table, then 16 token rows of heads.
        const int64_t prefix_bytes = CheckedMulInt64(
            CheckedMulInt64(world_size, num_channels, "combine weight prefixes"), 4, "combine weight prefix bytes");
        const int64_t head_bytes = CheckedMulInt64(world_size, 16 * 4, "combine weight head tile");
        TORCH_CHECK(1024 + AlignUpInt64(prefix_bytes, 32) + head_bytes <= platform::kKernelUbBytes,
                    "compact combine weight metadata exceeds UB capacity");
        TORCH_CHECK(AlignUpInt64(prefix_bytes, 32) + 14 * 64 <= platform::kKernelUbBytes,
                    "compact combine payload metadata exceeds UB capacity");
        tiling.combine_send_channel_prefix = compact
            ? tiling.combine_tx_bases + rank_stride * sizeof(int32_t)
            : reinterpret_cast<uint64_t>(send_channel_prefix_matrix->data_ptr());
        // Retain the padded workspace reservation; the dense view fits inside
        // it, so changing this mode never reallocates the symmetric Buffer.
        if (tiling.combine_compact_weights)
            tiling.topk_weights_row_stride = static_cast<uint32_t>(topk_weights_row_bytes);
    }
    tiling.x_buffer_offset = static_cast<uint64_t>(workspace.x_buffer_offset);
    tiling.topk_weights_buffer_offset = static_cast<uint64_t>(workspace.topk_weights_buffer_offset);
    tiling.udma_completion_signal_offset = static_cast<uint64_t>(workspace.udma_completion_signal_offset);
    tiling.combine_workspace_bytes = static_cast<uint64_t>(workspace.total_bytes);

    c10::optional<torch::Tensor> pipeline_ready;
    if (pipeline_chunk_tokens) {
        TORCH_CHECK(udma_launch.qps == 1, "unpermute pipeline requires one QP per worker");
        TORCH_CHECK(use_udma && epilogue && !unpermute && pipeline_mapping.has_value() && expanded_x.has_value(),
                    "invalid unpermute pipeline mode");
        TORCH_CHECK(!shmem.TokenSchedule() || (resolved_num_aiv == 32 && world_size <= 8),
                    "self-send unpermute pipeline requires 32 AIV and EP <= 8");
        TORCH_CHECK(pipeline_chunk_tokens == 32 || pipeline_chunk_tokens == 64, "invalid pipeline chunk size");
        TORCH_CHECK(resolved_num_aiv == 32 || resolved_num_aiv == 64, "pipeline requires 32/64 AIV");
        TORCH_CHECK(shmem.TokenSchedule() ||
                        udma_launch.workers * ascend_deepep::udma::Workers(world_size, udma_peers_per_worker,
                                                                           udma_launch.order, udma_launch.group) <
                            resolved_num_aiv,
                    "unpermute pipeline needs at least one producer core");
        TORCH_CHECK(num_recv_tokens <= std::numeric_limits<int32_t>::max() - 64,
                    "pipeline receive rows exceed signed device range");
        CheckNpuContiguous(*pipeline_mapping, "pipeline_mapping");
        TORCH_CHECK(pipeline_mapping->scalar_type() == torch::kInt32 && pipeline_mapping->dim() == 2 &&
                        pipeline_mapping->size(0) == num_recv_tokens && pipeline_mapping->size(1) > 0 &&
                        pipeline_mapping->size(1) <= 128,
                    "invalid unpermute pipeline mapping");
        TORCH_CHECK(pipeline_values.has_value() == topk_weights.has_value(), "pipeline values mismatch");
        if (!shmem.TokenSchedule()) {
            const int64_t chunks = (num_recv_tokens + pipeline_chunk_tokens - 1) / pipeline_chunk_tokens;
            const int64_t ready_bytes = CheckedMulInt64(std::max<int64_t>(chunks, 1), 512, "pipeline ready bytes");
            pipeline_ready = allocator.Empty({(ready_bytes + 511) / 8}, x.options().dtype(torch::kInt64));
        }
        allocator.Record({pipeline_mapping, pipeline_values, pipeline_ready});
        tiling.pipeline_mapping = reinterpret_cast<uint64_t>(pipeline_mapping->data_ptr());
        tiling.pipeline_values = pipeline_values ? reinterpret_cast<uint64_t>(pipeline_values->data_ptr()) : 0;
        tiling.pipeline_ready =
            pipeline_ready ? (reinterpret_cast<uint64_t>(pipeline_ready->data_ptr()) + 511U) / 512U * 512U : 0;
        tiling.pipeline_chunk_tokens = static_cast<uint32_t>(pipeline_chunk_tokens);
        tiling.pipeline_topk = static_cast<uint32_t>(pipeline_mapping->size(1));
    }
    const auto ffts_addr = shmem.FftsAddr();
    LastCombinePayloadMaxRows() = tiling.combine_payload_max_rows;
    LastCombineWqeFast() = tiling.combine_wqe_fast;
    LastCombineLaunch() = {tiling.udma_peer_order,
                           tiling.udma_peers_per_worker,
                           tiling.udma_workers_per_peer,
                           tiling.udma_qps_per_worker,
                           tiling.udma_wqes_per_visit,
                           tiling.block_dim,
                           static_cast<uint32_t>(reduce_aivs),
                           tiling.combine_compact_weights,
                           tiling.combine_direct_self};
    const bool separate_notify = shmem.CombineNotify();
    if (trace_sink && (!use_udma || c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None)) {
        trace_sink = nullptr;
    }
    // Capture the prepared tensors/tiling by value once; no recomputation or
    // allocation between communication and reduction, and no host synchronize.
    const auto trace_metadata = trace_sink ? trace::CurrentTraceMetadata() : trace::TraceMetadataSnapshot{};
    auto launch = [=](CombinePhase phase) {
        (void)combine_trace;
        // Explicit odr-use retains GM source owners, not just tiling addresses.
        (void)expanded_x;
        (void)single_source_slots;
        (void)pipeline_mapping;
        (void)pipeline_values;
        (void)pipeline_ready;
        (void)send_channel_prefix_matrix;
        (void)combine_plan;
        auto phase_tiling = tiling;
        auto* phase_trace_sink = trace_sink;
        auto phase_trace_metadata = trace_metadata;
        if (phase == CombinePhase::Reduction) {
            phase_tiling.block_dim = static_cast<uint32_t>(reduce_aivs);
            // An eager begin may be followed by reduction on a captured stream.
            if (phase_trace_sink && c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None) {
                phase_trace_sink = nullptr;
                phase_trace_metadata.reset();
            }
        }
        trace::ScopedTraceMetadata trace_scope(std::move(phase_trace_metadata));
        LaunchCombineKernel(x, topk_weights, bias_0, bias_1, src_idx, rank_prefix_matrix, channel_prefix_matrix,
                            send_head, recv_x, recv_topk_weights, phase_tiling, symmetric_buffer, ffts_addr, use_udma,
                            phase, separate_notify, phase_trace_sink);

        return CombineResult{recv_x, recv_topk_weights};
    };
    if (epilogue != nullptr) {
        *epilogue = c10::make_intrusive<CombineEpilogue>([launch] { return launch(CombinePhase::Reduction); });
        if (pipeline_chunk_tokens) {
            launch(CombinePhase::Pipeline);
        } else if (unpermute) {
            launch(CombinePhase::EarlySingles);
            unpermute();
            launch(CombinePhase::Remaining);
        } else {
            launch(CombinePhase::Communication);
        }
    } else {
        launch(CombinePhase::Fused);
    }

    return {recv_x, recv_topk_weights};
}

}  // namespace ascend_deepep::ops
