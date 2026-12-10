#pragma once

#include <cstdint>

#if defined(__GNUC__)
#define ASCEND_DEEPEP_EXPORT __attribute__((visibility("default")))
#else
#define ASCEND_DEEPEP_EXPORT
#endif

// Ascend950 accepts the dynamic UB byte count as the second launch argument.
// On dav-c220 (Ascend 910C), that argument is a stream-mode descriptor.
#if ASCEND_DEEPEP_ARCH == 3510
#define ASCEND_DEEPEP_KERNEL_LAUNCH_UB(bytes) (bytes)
#elif ASCEND_DEEPEP_ARCH == 2201
#define ASCEND_DEEPEP_KERNEL_LAUNCH_UB(bytes) nullptr
#else
#error "Unsupported ASCEND_DEEPEP_ARCH for ascend-deepep kernel launch"
#endif

extern "C" {

ASCEND_DEEPEP_EXPORT void dispatch_layout_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* topk_idx,
    uint8_t* scratch_buffer,
    uint8_t* num_tokens_per_rank,
    uint8_t* num_tokens_per_expert,
    uint8_t* is_token_in_rank,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void dispatch_layout_simt_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* topk_idx, uint8_t* scratch_buffer, uint8_t* num_tokens_per_rank,
    uint8_t* num_tokens_per_expert, uint8_t* is_token_in_rank, uint8_t* tiling_host, uint64_t ffts_addr);

// A distinct symbol prevents the old Notify ABI from accepting the new output argument.
ASCEND_DEEPEP_EXPORT void notify_dispatch_plan_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* num_tokens_per_rank,
    uint8_t* num_tokens_per_expert,
    uint8_t* is_token_in_rank,
    uint8_t* symmetric_buffer,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* recv_channel_prefix_matrix,
    uint8_t* num_recv_tokens,
    uint8_t* num_recv_tokens_per_expert,
    uint8_t* dispatch_plan,
    uint8_t* send_head,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

// Diagnostic-only entry: fails symbol resolution with an older device library.
ASCEND_DEEPEP_EXPORT void notify_dispatch_checked_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* num_tokens_per_rank,
    uint8_t* num_tokens_per_expert,
    uint8_t* is_token_in_rank,
    uint8_t* symmetric_buffer,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* recv_channel_prefix_matrix,
    uint8_t* num_recv_tokens,
    uint8_t* num_recv_tokens_per_expert,
    uint8_t* dispatch_plan,
    uint8_t* send_head,
    uint8_t* tiling_host,
    uint64_t ffts_addr, const void* checks_host);

ASCEND_DEEPEP_EXPORT void cached_dispatch_plan_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* routes, uint8_t* plan,
    uint8_t* head, uint8_t* tiling_host, uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void cached_notify_dispatch_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* tiling_host, uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void direct_dispatch_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* x_scales,
    uint8_t* topk_idx,
    uint8_t* topk_weights,
    uint8_t* num_tokens_per_rank,
    uint8_t* is_token_in_rank,
    uint8_t* num_tokens_per_expert,
    uint8_t* symmetric_buffer,
    uint8_t* recv_x,
    uint8_t* recv_x_scales,
    uint8_t* recv_topk_idx,
    uint8_t* recv_topk_weights,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* recv_channel_prefix_matrix,
    uint8_t* recv_src_idx,
    uint8_t* send_head,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void direct_dispatch_udma_plan_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* x_scales,
    uint8_t* topk_idx,
    uint8_t* topk_weights,
    uint8_t* num_tokens_per_rank,
    uint8_t* is_token_in_rank,
    uint8_t* num_tokens_per_expert,
    uint8_t* symmetric_buffer,
    uint8_t* recv_x,
    uint8_t* recv_x_scales,
    uint8_t* recv_topk_idx,
    uint8_t* recv_topk_weights,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* recv_channel_prefix_matrix,
    uint8_t* recv_src_idx,
    uint8_t* send_head,
    uint8_t* dispatch_plan,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void cached_notify_combine_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint64_t ffts_addr, uint32_t instance_id);

ASCEND_DEEPEP_EXPORT void direct_combine_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* topk_weights,
    uint8_t* bias_0,
    uint8_t* bias_1,
    uint8_t* src_idx,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* send_head,
    uint8_t* symmetric_buffer,
    uint8_t* recv_x,
    uint8_t* recv_topk_weights,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void direct_combine_comm_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* topk_weights,
    uint8_t* bias_0,
    uint8_t* bias_1,
    uint8_t* src_idx,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* send_head,
    uint8_t* symmetric_buffer,
    uint8_t* recv_x,
    uint8_t* recv_topk_weights,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void direct_combine_reduce_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* topk_weights,
    uint8_t* bias_0,
    uint8_t* bias_1,
    uint8_t* src_idx,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* send_head,
    uint8_t* symmetric_buffer,
    uint8_t* recv_x,
    uint8_t* recv_topk_weights,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void direct_combine_udma_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* topk_weights,
    uint8_t* bias_0,
    uint8_t* bias_1,
    uint8_t* src_idx,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* send_head,
    uint8_t* symmetric_buffer,
    uint8_t* recv_x,
    uint8_t* recv_topk_weights,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void direct_combine_udma_comm_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* topk_weights,
    uint8_t* bias_0,
    uint8_t* bias_1,
    uint8_t* src_idx,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* send_head,
    uint8_t* symmetric_buffer,
    uint8_t* recv_x,
    uint8_t* recv_topk_weights,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void direct_combine_udma_early_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* topk_weights,
    uint8_t* bias_0,
    uint8_t* bias_1,
    uint8_t* src_idx,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* send_head,
    uint8_t* symmetric_buffer,
    uint8_t* recv_x,
    uint8_t* recv_topk_weights,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void direct_combine_udma_pipeline_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* topk_weights,
    uint8_t* bias_0,
    uint8_t* bias_1,
    uint8_t* src_idx,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* send_head,
    uint8_t* symmetric_buffer,
    uint8_t* recv_x,
    uint8_t* recv_topk_weights,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void direct_combine_udma_remaining_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* topk_weights,
    uint8_t* bias_0,
    uint8_t* bias_1,
    uint8_t* src_idx,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* send_head,
    uint8_t* symmetric_buffer,
    uint8_t* recv_x,
    uint8_t* recv_topk_weights,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void direct_combine_udma_reduce_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* topk_weights,
    uint8_t* bias_0,
    uint8_t* bias_1,
    uint8_t* src_idx,
    uint8_t* rank_prefix_matrix,
    uint8_t* channel_prefix_matrix,
    uint8_t* send_head,
    uint8_t* symmetric_buffer,
    uint8_t* recv_x,
    uint8_t* recv_topk_weights,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void permute_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* x_scales,
    uint8_t* topk_idx,
    uint8_t* topk_weights,
    uint8_t* expanded_x,
    uint8_t* expanded_x_scales,
    uint8_t* expanded_topk_weights,
    uint8_t* expert_offsets,
    uint8_t* actual_expert_counts,
    uint8_t* recv_to_expanded_idx,
    uint8_t* scratch_buffer,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

ASCEND_DEEPEP_EXPORT void unpermute_kernel_do(
    uint32_t block_dim,
    void* stream,
    uint8_t* x,
    uint8_t* topk_weights,
    uint8_t* expanded_values,
    uint8_t* recv_to_expanded_idx,
    uint8_t* unpermuted_x,
    uint8_t* unpermuted_values,
    uint8_t* tiling_host,
    uint64_t ffts_addr);

}  // extern "C"
