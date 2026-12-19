#pragma once

#include <cstdint>

#ifndef EP_NUM_TOPK_IDX_BITS
#define EP_NUM_TOPK_IDX_BITS 64
#endif

namespace ascend_deepep {

template <int kNumBits>
struct int_with_bits;

template <>
struct int_with_bits<8> {
    using type = int8_t;
};

template <>
struct int_with_bits<16> {
    using type = int16_t;
};

template <>
struct int_with_bits<32> {
    using type = int32_t;
};

template <>
struct int_with_bits<64> {
    using type = int64_t;
};

using topk_idx_t = int_with_bits<EP_NUM_TOPK_IDX_BITS>::type;

// Ascend950 GetSystemCycle() uses a 1 GHz system counter.
inline constexpr uint64_t kNpuSystemCyclesPerUs = 1000;
inline constexpr uint64_t kNpuSystemCyclesPerSecond = 1000000 * kNpuSystemCyclesPerUs;
inline constexpr uint32_t kDefaultNpuTimeoutSeconds = 10;

struct alignas(8) DispatchLayoutTilingData {
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_tokens;
    uint32_t num_topk;
    uint32_t num_experts;
    uint32_t block_dim;
    uint32_t rank_stride;
    uint32_t expert_stride;
};

struct alignas(8) DispatchTilingData {
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_tokens;
    uint32_t hidden;
    uint32_t num_topk;
    uint32_t num_experts;
    uint32_t num_max_tokens_per_rank;
    uint32_t expert_alignment;
    uint32_t block_dim;  // Actual launch AIVs; notify/plan launches use num_channels.
    uint32_t has_topk_weights;
    uint32_t has_x_scales;
    uint32_t cached_mode;
    uint32_t num_channels;
    uint32_t rank_stride;
    uint32_t expert_stride;
    uint32_t channel_stride;
    uint32_t num_local_experts;
    uint32_t x_element_bytes;
    uint32_t scale_element_bytes;
    uint32_t num_scales;
    uint32_t num_output_tokens;
    uint32_t needs_notify_entry_barrier;
    uint32_t needs_x_scales_pack;
    uint32_t reserved;
    uint64_t scale_token_stride;
    uint64_t scale_hidden_stride;
    uint64_t notify_workspace_offset;
    uint64_t recv_channel_prefix_offset;
    uint64_t x_buffer_offset;
    uint64_t src_idx_buffer_offset;
    uint64_t topk_idx_buffer_offset;
    uint64_t topk_weights_buffer_offset;
    uint64_t x_scales_buffer_offset;
    uint64_t x_scales_input_buffer_offset;
    uint64_t udma_completion_signal_offset;
    uint64_t dispatch_workspace_bytes;
    uint32_t udma_peer_order;
    uint32_t udma_ranks_per_group;
    uint32_t udma_peers_per_worker;
    uint32_t udma_wqes_per_visit;
    uint32_t udma_token_schedule;
    uint32_t udma_workers_per_peer = 1;
    uint32_t udma_qps_per_worker = 1;
    // Fresh V2 handle outputs; zero for V1 and cached dispatch.
    uint64_t v2_rank_prefix;
    uint64_t v2_expert_prefix;
    uint64_t v2_src_metadata;
    uint64_t v2_dst_slots;
    // Buffer-owned symmetric address mailbox; never part of a cached handle.
    uint64_t udma_output_control;
    // Reserved symmetric scale staging, owned until dispatch completion.
    uint64_t packed_peer_scales = 0;
    // Cache-isolated local producer flags in the unused self-peer interval.
    uint64_t packed_scale_ready = 0;
    // Optional pinned-host count+1 slots. Never used by cached/graph dispatch.
    uint64_t notify_host_counts = 0;
    uint32_t instance_id = 0;
    // Optional fused layout input and per-channel expert-count scratch.
    uint32_t fused_layout_notify = 0; // Independent of the pointer for zero-token ranks.
    uint32_t notify_defer_plan = 0;
    uint32_t metadata_src_threads = 128;
    uint32_t metadata_src_lanes = 16;
    uint32_t metadata_topk_threads = 128;
    uint32_t cached_channel = 0;
    uint64_t dispatch_device_trace = 0;
    uint64_t notify_topk_idx = 0;
    uint64_t notify_expert_partials = 0;
    uint32_t channel_metadata = 0;
    uint32_t channel_metadata_tile_tokens = 32;
    uint32_t dispatch_self_after_submit = 0;
    uint32_t dispatch_early_slots = 0;
    uint32_t dispatch_skip_topk_init = 0;
    uint32_t channel_metadata_double_buffer = 0;
    uint32_t cached_weight_pack = 0;
    uint32_t metadata_direct_output = 0;
    uint32_t omit_topk_output = 0;
    uint64_t cached_metadata_head = 0;
    uint64_t metadata_src_output = 0;
    uint64_t metadata_weight_output = 0;
    uint64_t metadata_topk_output = 0;
    uint64_t notify_topk_weights = 0;
    uint64_t packed_channel_indices = 0;
    uint64_t packed_channel_weights = 0;
    uint64_t npu_timeout_cycles = kDefaultNpuTimeoutSeconds * kNpuSystemCyclesPerSecond;
    uint64_t kernel_trace_slot = 0;
    uint64_t kernel_trace_seq = 0;
    // Diagnostic-only core-0 publication; separate from production trace slots.
    uint64_t notify_probe_slot = 0;
    uint64_t notify_probe_seq = 0;
    // Owned by the dispatch handle. Padded TX bases, then absolute RX channel starts.
    uint64_t combine_plan = 0;
    uint32_t handle_workers = 0;
    uint32_t combine_plan_peers = 0;
};

struct alignas(8) CombineTilingData {
    uint64_t combine_device_trace = 0;
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_tokens;
    uint32_t num_recv_tokens;
    uint32_t hidden;
    uint32_t num_topk;
    uint32_t block_dim;     // Actual AIVs for this communication/reduction launch.
    uint32_t num_channels;  // Logical channels retained from the dispatch handle.
    uint32_t has_topk_weights;
    uint32_t has_bias_0;
    uint32_t has_bias_1;
    uint32_t x_dtype;
    uint32_t x_element_bytes;
    uint32_t token_capacity;
    uint32_t x_row_stride;
    uint32_t topk_weights_row_stride;
    uint64_t x_buffer_offset;
    uint64_t topk_weights_buffer_offset;
    uint64_t udma_completion_signal_offset;
    uint64_t combine_workspace_bytes;
    uint32_t udma_peer_order;
    uint32_t udma_ranks_per_group;
    uint32_t udma_peers_per_worker;
    uint32_t udma_wqes_per_visit;
    uint32_t udma_token_schedule;
    uint32_t num_expanded_tokens;
    uint64_t expanded_x;
    uint64_t single_source_slots;
    uint64_t pipeline_mapping;
    uint64_t pipeline_values;
    uint64_t pipeline_ready;
    uint32_t pipeline_chunk_tokens;
    uint32_t pipeline_topk;
    uint32_t udma_workers_per_peer = 1;
    uint32_t udma_qps_per_worker = 1;
    uint32_t udma_self_copy_first_aiv = 0;
    uint32_t udma_self_copy_after_submit = 0;
    uint32_t compact_self_rows = 0; // Applies to both communication and reduction.
    uint32_t udma_weight_mode = 0;  // 0 legacy, 1 UDMA, 2 SIMT if spare AIVs exist.
    uint32_t instance_id = 0;
    uint64_t npu_timeout_cycles = kDefaultNpuTimeoutSeconds * kNpuSystemCyclesPerSecond;
    uint32_t combine_wqe_fast = 0;
    uint32_t combine_payload_max_rows = 1; // WQE row limit, independent of the compact return layout.
    uint32_t combine_self_double_buffer = 0;
    // Ordinary peer-schedule weights use dispatch row order.
    uint32_t combine_compact_weights = 0;
    uint64_t combine_send_channel_prefix = 0;
    // Ordinary peer reduction reads this rank's contribution from the input.
    // Internal eligibility, not a user-selectable scheduling policy.
    uint32_t combine_direct_self = 0;
    uint32_t combine_return_slots = 0; // Absolute upper bound for compact WQE destinations.
    uint64_t combine_tx_bases = 0;
    uint64_t kernel_trace_slot = 0;
    uint64_t kernel_trace_seq = 0;
};

struct alignas(8) PermuteTilingData {
    uint32_t num_recv_tokens;
    uint32_t hidden;
    uint32_t num_topk;
    uint32_t num_local_experts;
    uint32_t num_expanded_tokens;
    uint32_t expert_alignment;
    uint32_t block_dim;
    uint32_t cached_mode;
    uint32_t has_topk_weights;
    uint32_t has_x_scales;
    uint32_t x_element_bytes;
    uint32_t scale_element_bytes;
    uint32_t num_scales;
    uint64_t v2_expert_prefix;
    uint64_t v2_src_metadata;
    uint64_t single_source_slots;
};

struct alignas(8) UnpermuteTilingData {
    uint32_t num_recv_tokens;
    uint32_t num_expanded_tokens;
    uint32_t hidden;
    uint32_t num_topk;
    uint32_t block_dim;
    uint32_t has_topk_weights;
    uint32_t has_expanded_values;
    uint32_t x_dtype;
    uint32_t x_element_bytes;
    uint32_t rank;
    uint32_t world_size;
    uint64_t single_source_slots;
    uint64_t rank_prefix_matrix;
};

}  // namespace ascend_deepep
