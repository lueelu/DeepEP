#pragma once

#include "kernels/dispatch/dispatch_device_trace.h"
#include "kernels/dispatch/dispatch_diagnostics.h"
#include "kernels/dispatch/dispatch_scale_pack.h"
#include "kernels/common/v2_handle.h"
#include "common/platform.h"
#include "device_simt/shmem_device_simt_instance.h"

#include "kernels/common/udma_shared_sender.h"
#include "kernels/dispatch/channel_metadata.h"
#include "common/types.h"
#include "simt_api/device_sync_functions.h"

namespace ascend_deepep::udma {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
template <class Resource>
__aicore__ inline void CopySelfChannelMetadata(Resource& resource, GM_ADDR plan, GM_ADDR workspace,
    const DispatchTilingData& td, uint32_t channel, uint32_t row, uint32_t count, uint32_t stride, uint32_t scratch_offset = 0)
{
    if (!count) return;
    if (row > td.num_output_tokens || count > td.num_output_tokens - row) {
        DEEPEP_TRAP_LOG("[CLOS_DISPATCH] stage=self_metadata rank=%u channel=%u row=%u count=%u capacity=%u\n",
                        td.rank, channel, row, count, td.num_output_tokens);
        trap(); return;
    }
    const uint64_t base = reinterpret_cast<uint64_t>(workspace);
    const uint64_t src = td.metadata_direct_output ? td.metadata_src_output : base + td.src_idx_buffer_offset;
    const uint64_t weights = td.metadata_weight_output;
    // Omitted top-k stays in the internal consumer region; direct top-k uses
    // the final tensor shared with the handle builder. Weight
    // always uses its final tensor; src uses it when all-source direct mode is
    // enabled. No local packed-GM write/read round trip in either mode.
    ascend_deepep::PackPeerChannelMetadata(resource, plan, td, td.rank, channel, count, stride,
        (td.metadata_direct_output && !td.omit_topk_output ? td.metadata_topk_output : base + td.topk_idx_buffer_offset) +
            uint64_t(row) * td.num_topk * sizeof(topk_idx_t),
        td.has_topk_weights ? weights + uint64_t(row) * td.num_topk * sizeof(float) : 0,
        td.cached_mode ? 0 : src + uint64_t(row) * sizeof(int32_t), scratch_offset);
}

// Notify already chose the stable ordinal. Metadata workers only publish it.
template <uint32_t Threads, uint32_t Lanes>
__simt_vf__ __launch_bounds__(Threads) inline void DispatchSourceIndicesVf(
    const __gm__ int32_t* plan, const __gm__ int32_t* ranks, const __gm__ int32_t* channels, __gm__ uint8_t* workspace,
    uint64_t src_offset, uint32_t rank, uint32_t world, uint32_t channel_count, uint32_t channel, uint32_t stride,
#if DEEPEP_CLOS_DEBUG
    uint32_t capacity,
#endif
    uint32_t instance_id)
{
    simt::aclshmemx_instance_ctx_set(instance_id);
    static_assert((Threads == 128 && Lanes == 16) ||
                  (Threads == 256 && (Lanes == 16 || Lanes == 32)));
    constexpr uint32_t lanes = Lanes;
    for (uint32_t peer = threadIdx.x / lanes; peer < world; peer += Threads / lanes) {
        const uint32_t previous = channel ? channels[uint64_t(peer) * channel_count + channel - 1] : 0;
        const uint32_t last = channels[uint64_t(peer) * channel_count + channel];
        const uint32_t rank_base = rank ? ranks[uint64_t(rank - 1) * world + peer] : 0;
#if DEEPEP_CLOS_DEBUG
        if (last < previous || last - previous > stride || uint64_t(rank_base) + last > capacity) {
            DEEPEP_DISPATCH_SIMT_TRAP("stage=src_indices rank=%u peer=%u channel=%u previous=%u last=%u "
                                      "stride=%u base=%u capacity=%u",
                                      rank, peer, channel, previous, last, stride, rank_base, capacity);
            return;
        }
#endif
        const int32_t count = static_cast<int32_t>(last - previous);
        const uint32_t base = rank_base + previous;
        const uint64_t offset = (uint64_t(peer) * channel_count + channel) * stride;
        for (int32_t i = static_cast<int32_t>(threadIdx.x % lanes); i < count; i += lanes)
            simt::aclshmem_int32_p(
                reinterpret_cast<__gm__ int32_t*>(workspace + src_offset) + base + i, plan[offset + i], peer);
    }
    asc_threadfence();
}

// One VF thread per (token, top-k) slot. Notify precomputes the ordinal in
// send_head. Only the destination that owns the expert is written; destination
// rows are initialized to -1/0 so unwritten slots stay invalid.
template <uint32_t Threads>
__simt_vf__ __launch_bounds__(Threads) inline void DispatchTopkScatterSimtVf(
    __gm__ ascend_deepep::topk_idx_t* topk_idx, __gm__ float* topk_weights, __gm__ uint8_t* symmetric_buffer,
    const __gm__ int32_t* send_head, const __gm__ int32_t* rank_prefix, const __gm__ int32_t* channel_prefix,
    int32_t rank, int32_t num_channels, int32_t channel, int32_t token_begin, int32_t tile_tokens, int32_t num_topk,
    int32_t world_size, int32_t experts_per_rank, uint64_t topk_idx_buffer_offset, uint64_t topk_weights_buffer_offset,
    uint32_t topk_idx_row_stride, uint32_t topk_weights_row_stride, uint32_t scatter_topk_weights,
#if DEEPEP_CLOS_DEBUG
    uint32_t capacity,
#endif
    uint32_t instance_id)
{
    static_assert(Threads == 128 || Threads == 256);
    simt::aclshmemx_instance_ctx_set(instance_id);
    const uint32_t thread_index = static_cast<uint32_t>(threadIdx.x);
    const uint64_t route_count = static_cast<uint64_t>(tile_tokens) * num_topk;
    for (uint64_t route = thread_index; route < route_count; route += Threads) {
        const int32_t local_token = static_cast<int32_t>(route / num_topk);
        const int32_t topk = static_cast<int32_t>(route % num_topk);
        const int32_t token = token_begin + local_token;
        const ascend_deepep::topk_idx_t expert = topk_idx[static_cast<uint64_t>(token) * num_topk + topk];
        if (expert < static_cast<ascend_deepep::topk_idx_t>(0)) {
            continue;
        }
        const int32_t dst_rank = static_cast<int32_t>(expert) / experts_per_rank;
        if (dst_rank < 0 || dst_rank >= world_size) {
            continue;
        }
        const int32_t ordinal = send_head[static_cast<uint64_t>(token) * world_size + dst_rank];
        if (ordinal < 0) {
            continue;
        }
        const uint32_t rank_base = rank ? rank_prefix[uint64_t(rank - 1) * world_size + dst_rank] : 0;
        const uint64_t column = uint64_t(dst_rank) * num_channels + channel;
        const uint32_t previous = channel ? channel_prefix[column - 1] : 0;
#if DEEPEP_CLOS_DEBUG
        const uint32_t last = channel_prefix[column];
        if (previous > last || uint32_t(ordinal) >= last - previous || uint64_t(rank_base) + last > capacity) {
            DEEPEP_DISPATCH_SIMT_TRAP("stage=topk_scatter rank=%d peer=%d channel=%d token=%d slot=%d "
                                      "ordinal=%d previous=%u last=%u base=%u capacity=%u",
                                      rank, dst_rank, channel, token, topk, ordinal, previous, last, rank_base, capacity);
            return;
        }
#endif
        const uint64_t recv_position = uint64_t(rank_base) + previous + uint32_t(ordinal);
        const ascend_deepep::topk_idx_t local_expert =
            expert - static_cast<ascend_deepep::topk_idx_t>(dst_rank * experts_per_rank);
        __gm__ ascend_deepep::topk_idx_t* remote_topk_idx = reinterpret_cast<__gm__ ascend_deepep::topk_idx_t*>(
            symmetric_buffer + topk_idx_buffer_offset + static_cast<uint64_t>(recv_position) * topk_idx_row_stride);
        if constexpr (sizeof(ascend_deepep::topk_idx_t) == sizeof(int64_t)) {
            simt::aclshmem_int64_p(
                reinterpret_cast<__gm__ int64_t*>(remote_topk_idx) + topk, static_cast<int64_t>(local_expert),
                dst_rank);
        } else {
            simt::aclshmem_int32_p(
                reinterpret_cast<__gm__ int32_t*>(remote_topk_idx) + topk, static_cast<int32_t>(local_expert),
                dst_rank);
        }
        if (scatter_topk_weights != 0U) {
            simt::aclshmem_float_p(
                reinterpret_cast<__gm__ float*>(
                    symmetric_buffer + topk_weights_buffer_offset +
                    static_cast<uint64_t>(recv_position) * topk_weights_row_stride) +
                    topk,
                topk_weights[static_cast<uint64_t>(token) * num_topk + topk], dst_rank);
        }
    }
    asc_threadfence();
}

// Sparse scatter only writes hit slots. Clear the valid destination rows on each
// invocation (including cached calls with top-k), before Begin's rank collective.
template <class Resource>
__aicore__ inline void InitializeDispatchTopk(
    Resource& resource, GM_ADDR workspace, const DispatchTilingData& td, uint32_t rows, uint32_t core, uint32_t cores)
{
    const uint32_t extra = rows % cores;
    const uint32_t count = rows / cores + uint32_t(core < extra);
    const uint32_t begin = core * (rows / cores) + (core < extra ? core : extra);
    if (count == 0 || td.num_topk == 0)
        return;
    constexpr uint32_t fill_bytes = 32 * 1024;
    auto fill = resource.template GetBufferByByte<uint8_t>(0);
    auto fill_int32 = resource.template GetBufferByByte<int32_t>(0);
    AscendC::GlobalTensor<uint8_t> local;
    local.SetGlobalBuffer(workspace);
    for (uint32_t field = 0; field < (td.has_topk_weights ? 2U : 1U); ++field) {
        const uint32_t element_bytes = field == 0 ? sizeof(topk_idx_t) : sizeof(float);
        const uint64_t row_bytes = uint64_t(td.num_topk) * element_bytes;
        const uint64_t base = field == 1 && td.metadata_direct_output ? td.metadata_weight_output :
            reinterpret_cast<uint64_t>(workspace) + (field == 0 ? td.topk_idx_buffer_offset : td.topk_weights_buffer_offset);
        const uint64_t target = field == 0 && td.metadata_direct_output && !td.omit_topk_output
            ? td.metadata_topk_output : base;
        local.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(target));
        const uint64_t offset = uint64_t(begin) * row_bytes;
        AscendC::Duplicate(fill_int32, int32_t(field == 0 ? -1 : 0), fill_bytes / sizeof(int32_t));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
        const uint64_t bytes = uint64_t(count) * row_bytes;
        for (uint64_t copied = 0; copied < bytes; copied += fill_bytes) {
            const uint32_t chunk = bytes - copied < fill_bytes ? uint32_t(bytes - copied) : fill_bytes;
            AscendC::DataCopyExtParams copy{1, chunk, 0, 0, 0};
            AscendC::DataCopyPad(local[offset + copied], fill, copy);
        }
        // MTE3 readers must finish before V changes -1 bytes to zero weights,
        // or Begin reuses the same UB for marker reset.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
}

// A whole channel belongs to one helper or, in post-submit mode, one of
// all participating AIVs. No collective belongs inside this helper.
template <class Resource, class Trace>
__aicore__ inline void DispatchMetadata(
    Resource& resource, GM_ADDR x, GM_ADDR scales, GM_ADDR topk_idx, GM_ADDR topk_weights, GM_ADDR plan,
    GM_ADDR rank_prefix, GM_ADDR channel_prefix, GM_ADDR workspace, GM_ADDR send_head, const DispatchTilingData& td,
    uint32_t core, uint32_t cores, uint32_t stage_bytes, GM_ADDR recv_x, GM_ADDR recv_scales, Trace& trace,
    bool copy_self = true, bool publish_metadata = true, uint32_t scratch_offset = 0)
{
    const uint32_t first = td.dispatch_self_after_submit ? 0U :
        (td.udma_token_schedule ? TokenWorkers(cores) :
         MetadataFirst(td.world_size, td.udma_peers_per_worker, cores, td.udma_peer_order,
                       td.udma_ranks_per_group, td.udma_workers_per_peer));
    if (core < first)
        return;
    const uint32_t worker = core - first;
    const uint32_t workers = cores - first;
    const bool build_handle = td.cached_mode == 0;
    const uint32_t world = td.world_size;
    const uint32_t channel_tokens = (td.num_tokens + td.num_channels - 1) / td.num_channels;
    const uint32_t plan_stride = (channel_tokens + 7U) / 8U * 8U;
    auto staging_ub = resource.template GetBufferByByte<uint8_t>(scratch_offset);
    auto* rank_ptr = reinterpret_cast<__gm__ int32_t*>(rank_prefix);
    auto* channel_ptr = reinterpret_cast<__gm__ int32_t*>(channel_prefix);
    AscendC::GlobalTensor<int32_t> ranks, channels, plan_gm;
    AscendC::GlobalTensor<uint8_t> x_gm, scales_gm, output_x, output_scales;
    ranks.SetGlobalBuffer(rank_ptr);
    channels.SetGlobalBuffer(channel_ptr);
    plan_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(plan));
    x_gm.SetGlobalBuffer(x);
    scales_gm.SetGlobalBuffer(scales);
    output_x.SetGlobalBuffer(td.udma_output_control ? recv_x : workspace + td.x_buffer_offset);
    output_scales.SetGlobalBuffer(td.udma_output_control ? recv_scales : workspace + td.x_scales_buffer_offset);
    AscendC::DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};

    const uint32_t x_bytes = td.hidden * td.x_element_bytes;
    const uint32_t scale_bytes = td.num_scales * td.scale_element_bytes;
    const uint32_t largest = x_bytes > scale_bytes ? x_bytes : scale_bytes;
    const uint32_t stride = (largest + 31U) / 32U * 32U;
    const uint32_t slot_mask = stride * 2U <= stage_bytes ? 1U : 0U;
    const uint32_t experts_per_rank = td.num_experts / world;
    for (uint32_t ch = worker; ch < td.num_channels; ch += workers) {
        const uint64_t channel_begin = uint64_t(ch) * channel_tokens;
        const uint32_t begin = channel_begin < td.num_tokens ? uint32_t(channel_begin) : td.num_tokens;
        const uint32_t end = begin + channel_tokens < td.num_tokens ? begin + channel_tokens : td.num_tokens;
        if (publish_metadata && build_handle && !td.channel_metadata) {
            const uint64_t started = trace.Now();
            if (td.metadata_src_threads == 256 && td.metadata_src_lanes == 32) {
                asc_vf_call<DispatchSourceIndicesVf<256, 32>>(
                    dim3(256), reinterpret_cast<__gm__ int32_t*>(plan), rank_ptr, channel_ptr,
                    workspace, td.src_idx_buffer_offset, td.rank, world, td.num_channels, ch, plan_stride,
#if DEEPEP_CLOS_DEBUG
                    td.num_max_tokens_per_rank,
#endif
                    td.instance_id);
            } else if (td.metadata_src_threads == 256) {
                asc_vf_call<DispatchSourceIndicesVf<256, 16>>(
                    dim3(256), reinterpret_cast<__gm__ int32_t*>(plan), rank_ptr, channel_ptr,
                    workspace, td.src_idx_buffer_offset, td.rank, world, td.num_channels, ch, plan_stride,
#if DEEPEP_CLOS_DEBUG
                    td.num_max_tokens_per_rank,
#endif
                    td.instance_id);
            } else {
                asc_vf_call<DispatchSourceIndicesVf<128, 16>>(
                    dim3(128), reinterpret_cast<__gm__ int32_t*>(plan), rank_ptr, channel_ptr,
                    workspace, td.src_idx_buffer_offset, td.rank, world, td.num_channels, ch, plan_stride,
#if DEEPEP_CLOS_DEBUG
                    td.num_max_tokens_per_rank,
#endif
                    td.instance_id);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
            trace.Add(DispatchDeviceTrace::SrcCycles, started);
        }
        if (publish_metadata && td.num_topk && experts_per_rank && !td.channel_metadata) {
            const uint64_t started = trace.Now();
            if (td.metadata_topk_threads == 256) {
                asc_vf_call<DispatchTopkScatterSimtVf<256>>(
                    dim3(256), reinterpret_cast<__gm__ topk_idx_t*>(topk_idx),
                    reinterpret_cast<__gm__ float*>(topk_weights), workspace, reinterpret_cast<__gm__ int32_t*>(send_head),
                    rank_ptr, channel_ptr, int32_t(td.rank), int32_t(td.num_channels), int32_t(ch), int32_t(begin),
                    int32_t(end - begin), int32_t(td.num_topk), int32_t(world), int32_t(experts_per_rank),
                    td.topk_idx_buffer_offset, td.topk_weights_buffer_offset, td.num_topk * uint32_t(sizeof(topk_idx_t)),
                    td.num_topk * uint32_t(sizeof(float)), td.has_topk_weights,
#if DEEPEP_CLOS_DEBUG
                    td.num_max_tokens_per_rank,
#endif
                    td.instance_id);
            } else {
                asc_vf_call<DispatchTopkScatterSimtVf<128>>(
                    dim3(128), reinterpret_cast<__gm__ topk_idx_t*>(topk_idx),
                    reinterpret_cast<__gm__ float*>(topk_weights), workspace, reinterpret_cast<__gm__ int32_t*>(send_head),
                    rank_ptr, channel_ptr, int32_t(td.rank), int32_t(td.num_channels), int32_t(ch), int32_t(begin),
                    int32_t(end - begin), int32_t(td.num_topk), int32_t(world), int32_t(experts_per_rank),
                    td.topk_idx_buffer_offset, td.topk_weights_buffer_offset, td.num_topk * uint32_t(sizeof(topk_idx_t)),
                    td.num_topk * uint32_t(sizeof(float)), td.has_topk_weights,
#if DEEPEP_CLOS_DEBUG
                    td.num_max_tokens_per_rank,
#endif
                    td.instance_id);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
            trace.Add(DispatchDeviceTrace::TopkCycles, started);
        }

        if (!copy_self) continue;
        const uint64_t self_started = trace.Now();
        // Metadata stores are issued before self-copy. Keep self rows in list
        // order and drain BOTH ping-pong slots before the next channel.
        const uint32_t rank_base = td.rank ? ranks.GetValue((td.rank - 1) * world + td.rank) : 0;
        const uint32_t previous = ch ? channels.GetValue(td.rank * td.num_channels + ch - 1) : 0;
        const uint32_t last = channels.GetValue(td.rank * td.num_channels + ch);
        uint32_t row = rank_base + previous;
        const uint32_t count = last - previous;
#if DEEPEP_CLOS_DEBUG
        const uint32_t capacity = td.udma_output_control ? td.num_output_tokens : td.num_max_tokens_per_rank;
        if (!ValidDispatchChannel(begin, end, previous, last, rank_base, capacity)) {
            DEEPEP_TRAP_LOG("[CLOS_DISPATCH] stage=self_prefix rank=%u core=%u channel=%u begin=%u end=%u "
                            "previous=%u last=%u base=%u capacity=%u\n",
                            td.rank, core, ch, begin, end, previous, last, rank_base, capacity);
            trap();
            return;
        }
#else
        if (td.udma_output_control && (row > td.num_output_tokens || count > td.num_output_tokens - row)) {
            trap();
            return;
        }
#endif
        uint32_t slot = 0;
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        const bool gather_self_scales = td.packed_peer_scales && td.needs_x_scales_pack;
        if (td.channel_metadata)
            CopySelfChannelMetadata(resource, plan, workspace, td, ch, row, count, plan_stride, scratch_offset);
        const uint64_t list_base = (uint64_t(td.rank) * td.num_channels + ch) * plan_stride;
        if (gather_self_scales && count) {
            asc_vf_call<CopyDispatchSelfScalesVf>(dim3(kDispatchScalePackThreads),
                reinterpret_cast<const __gm__ uint32_t*>(scales),
                reinterpret_cast<__gm__ uint32_t*>(recv_scales) + uint64_t(row) * td.num_scales,
                reinterpret_cast<const __gm__ int32_t*>(plan) + list_base, count, td.num_tokens, td.num_scales,
                td.scale_token_stride, td.scale_hidden_stride);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t token = plan_gm.GetValue(list_base + i);
#if DEEPEP_CLOS_DEBUG
            if (token < begin || token >= end) {
                DEEPEP_TRAP_LOG("[CLOS_DISPATCH] stage=self_payload rank=%u core=%u channel=%u index=%u "
                                "token=%d begin=%u end=%u\n",
                                td.rank, core, ch, i, int32_t(token), begin, end);
                trap();
                return;
            }
#endif
            const auto x_event = slot == 0 ? EVENT_ID0 : EVENT_ID1;
            auto staging = staging_ub[slot * stride];
            AscendC::DataCopyExtParams copy{1, x_bytes, 0, 0, 0};
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(x_event);
            AscendC::DataCopyPad(staging, x_gm[uint64_t(token) * x_bytes], copy, pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(x_event);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(x_event);
            AscendC::DataCopyPad(output_x[uint64_t(row) * x_bytes], staging, copy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(x_event);
            slot = (slot + 1) & slot_mask;
            if (td.has_x_scales && scale_bytes && !gather_self_scales) {
                const auto event = slot == 0 ? EVENT_ID0 : EVENT_ID1;
                staging = staging_ub[slot * stride];
                AscendC::DataCopyExtParams scale_copy{1, scale_bytes, 0, 0, 0};
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event);
                AscendC::DataCopyPad(staging, scales_gm[uint64_t(token) * scale_bytes], scale_copy, pad);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(event);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(event);
                AscendC::DataCopyPad(
                    output_scales[uint64_t(row) * scale_bytes], staging, scale_copy);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event);
                slot = (slot + 1) & slot_mask;
            }
            ++row;
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        // Drain MTE3 readers before any later V writer reuses staging UB.
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID6);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
        trace.SelfDone(self_started);
    }
}
// Prefer private UB after submission; once final WQEs release staging, a large
// row may reuse full UB. GM payload sources stay immutable until Quiet.
template <class Resource, class Trace>
struct DispatchOverlapWork {
    Resource& resource;
    Trace& trace;
    // GM_ADDR expands to a pointer declaration, not a pointer typedef.
    GM_ADDR x;
    GM_ADDR scales;
    GM_ADDR topk;
    GM_ADDR weights;
    GM_ADDR plan;
    GM_ADDR ranks;
    GM_ADDR channels;
    GM_ADDR workspace;
    GM_ADDR head;
    GM_ADDR recv_x;
    GM_ADDR recv_scales;
    const DispatchTilingData& td;
    uint32_t core, cores;

    __aicore__ void BeforePublish(uint32_t scratch_offset)
    {
        if (td.dispatch_self_after_submit) {
            DispatchMetadata(resource, x, scales, topk, weights, plan, ranks, channels,
                workspace, head, td, core, cores, platform::kKernelUbBytes - scratch_offset,
                recv_x, recv_scales, trace, false, true, scratch_offset);
            trace.Mark(Trace::MetadataDone);
        }
    }

    __aicore__ void operator()(uint32_t scratch_offset)
    {
        if (td.dispatch_self_after_submit) {
            const uint32_t payload_bytes = td.hidden * td.x_element_bytes;
            const uint32_t scale_bytes = td.num_scales * td.scale_element_bytes;
            const uint32_t row_bytes = payload_bytes > scale_bytes ? payload_bytes : scale_bytes;
            if (platform::kKernelUbBytes - scratch_offset < 32U * 1024U ||
                row_bytes > platform::kKernelUbBytes - scratch_offset) {
                // Publish has consumed every descriptor/header. Quiet only uses
                // retained queue state. Drain MTE3 before reusing the full UB;
                // UDMA still reads immutable GM sources asynchronously.
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                scratch_offset = 0;
            }
            DispatchMetadata(resource, x, scales, topk, weights, plan, ranks, channels,
                workspace, head, td, core, cores, platform::kKernelUbBytes - scratch_offset,
                recv_x, recv_scales, trace, true, false, scratch_offset);
        }
        if (td.dispatch_early_slots && td.v2_dst_slots) {
            const uint64_t started = trace.Now();
            asc_vf_call<V2HandleSlotsVf>(dim3(128), reinterpret_cast<__gm__ topk_idx_t*>(topk),
                reinterpret_cast<__gm__ int32_t*>(head), reinterpret_cast<__gm__ int32_t*>(channels),
                reinterpret_cast<__gm__ int32_t*>(td.v2_dst_slots), td.rank, td.world_size,
                td.num_max_tokens_per_rank / td.world_size, td.num_local_experts,
                td.num_topk, td.num_tokens, td.num_channels, core, cores);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
            trace.Add(Trace::SlotsCycles, started);
        }
    }
};
#endif
} // namespace ascend_deepep::udma
