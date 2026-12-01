#pragma once
#include "kernels/common/fault_trace.h"

#include "common/platform.h"
#include "common/types.h"
#include "common/udma_schedule.h"
#include "kernel_operator.h"
#include "shmem.h"

namespace ascend_deepep::udma {
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
// Both fields have dense row strides (checked on the host). GM endpoints may
// have element alignment; the UB tile is 32-byte aligned. Drain both MTEs
// before giving the shared scratch back to the sender.
template <class Resource>
__aicore__ inline void CopySelfField(Resource& resource, GM_ADDR source, GM_ADDR destination, uint64_t bytes,
                                    bool double_buffer = false)
{
    constexpr uint32_t tile = 64U * 1024U;
    constexpr uint32_t offset = kBatchWqes * kWqeBytes;
    // Sender has published all WQEs before entering this function. Keep its
    // 2 KiB WQE/final-signal scratch intact; the old span/index area is dead.
    // Two aligned 64 KiB slots end at byte 133120, below the kernel UB budget.
    static_assert(offset + 2U * tile <= platform::kKernelUbBytes);
    auto scratch = resource.template GetBufferByByte<uint8_t>(offset);
    AscendC::GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(source);
    output.SetGlobalBuffer(destination);
    if (double_buffer) {
        bool pending[2] = {false, false};
        uint32_t slot = 0;
        for (uint64_t i = 0; i < bytes; i += tile) {
            const auto event = slot == 0 ? EVENT_ID0 : EVENT_ID1;
            // Only wait for a real previous store, including zero/one-tile tails.
            if (pending[slot]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event);
            const uint32_t n = bytes - i < tile ? uint32_t(bytes - i) : tile;
            AscendC::DataCopyExtParams copy{1, n, 0, 0, 0};
            auto buffer = scratch[slot * tile];
            AscendC::DataCopyPad(buffer, input[i], copy, AscendC::DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(event);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(event);
            AscendC::DataCopyPad(output[i], buffer, copy);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event);
            pending[slot] = true;
            slot ^= 1U;
        }
        if (pending[0]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        if (pending[1]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        return;
    }
    for (uint64_t i = 0; i < bytes; i += tile) {
        const uint32_t n = bytes - i < tile ? uint32_t(bytes - i) : tile;
        AscendC::DataCopyExtParams copy{1, n, 0, 0, 0};
        AscendC::DataCopyPad(scratch, input[i], copy, AscendC::DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(output[i], scratch, copy);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
}

template <class Resource>
__aicore__ inline void CopyCompactSelf(Resource& resource, GM_ADDR x, GM_ADDR weights,
    GM_ADDR rank_prefix, GM_ADDR workspace, const CombineTilingData& td, uint32_t core)
{
    deepep::fault::DeviceTrace fault(td.fault_trace);
    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::Enter);
    const uint32_t first = td.udma_self_copy_first_aiv;
    if (core < first) return;
    AscendC::GlobalTensor<int32_t> ranks;
    ranks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rank_prefix));
    const uint32_t base = td.rank ? ranks.GetValue((td.rank - 1) * td.world_size + td.rank) : 0U;
    const uint32_t rows = fault.Read(DEEPEP_FAULT_SITE, ranks, td.rank * td.world_size + td.rank) - base;
    const uint32_t workers = td.block_dim - first;
    const uint32_t begin = uint64_t(rows) * (core - first) / workers;
    const uint32_t end = uint64_t(rows) * (core - first + 1) / workers;
    const uint64_t src = base + begin, dst = uint64_t(td.rank) * td.token_capacity + begin;
    CopySelfField(resource, x + src * td.x_row_stride, workspace + td.x_buffer_offset + dst * td.x_row_stride,
                  uint64_t(end - begin) * td.x_row_stride, td.combine_self_double_buffer != 0);
    if (td.has_topk_weights)
        CopySelfField(resource, weights + src * td.topk_weights_row_stride,
                      workspace + td.topk_weights_buffer_offset + dst * td.topk_weights_row_stride,
                      uint64_t(end - begin) * td.topk_weights_row_stride, td.combine_self_double_buffer != 0);

    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::Exit);
}

template <class Resource>
__aicore__ inline void CombineSelfCopy(
    Resource& resource, GM_ADDR x, GM_ADDR topk_weights, GM_ADDR src_idx, GM_ADDR rank_prefix,
    GM_ADDR channel_prefix, GM_ADDR symmetric_buffer, const CombineTilingData& tiling, int32_t core_idx)
{
    deepep::fault::DeviceTrace fault(tiling.fault_trace);
    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::Enter);
    if (tiling.compact_self_rows) {
        CopyCompactSelf(resource, x, topk_weights, rank_prefix, symmetric_buffer, tiling, core_idx);
        return;
    }
    constexpr uint32_t kCombineUbBytes = platform::kKernelUbBytes;
    constexpr uint32_t kCombineAlignmentBytes = 32;
    constexpr int32_t kCombineSrcIdxTileElements = 4096;
    constexpr uint32_t communication_ub_offset = kBatchWqes * kWqeBytes;
    static_assert(kCombineSrcIdxTileElements * sizeof(int32_t) % kCombineAlignmentBytes == 0);
    static_assert(communication_ub_offset < kCombineUbBytes);
    const int32_t rank = tiling.rank;
    const int32_t world_size = tiling.world_size;
    const int32_t num_channels = tiling.num_channels;
    const int32_t num_topk = tiling.num_topk;
    const int32_t token_capacity = tiling.token_capacity;
    const uint32_t hidden_bytes = tiling.hidden * tiling.x_element_bytes;
    const uint32_t topk_weights_row_bytes = tiling.num_topk * sizeof(float);
    AscendC::GlobalTensor<uint8_t> x_bytes_gm;
    AscendC::GlobalTensor<float> topk_weights_gm;
    AscendC::GlobalTensor<int32_t> src_idx_gm, rank_prefix_gm, channel_prefix_gm;
    x_bytes_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
    src_idx_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src_idx));
    rank_prefix_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rank_prefix));
    channel_prefix_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(channel_prefix));
    if (tiling.has_topk_weights != 0)
        topk_weights_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_weights));
    auto staging_ub = resource.template GetBufferByByte<uint8_t>(communication_ub_offset);
    AscendC::DataCopyPadExtParams<uint8_t> uint8_pad_params{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> int32_pad_params{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> float_pad_params{false, 0, 0, 0};

    uint32_t staging_row_bytes = hidden_bytes;
    staging_row_bytes = topk_weights_row_bytes > staging_row_bytes ? topk_weights_row_bytes : staging_row_bytes;
    const uint32_t staging_stride = (staging_row_bytes + kCombineAlignmentBytes - 1U) / kCombineAlignmentBytes * kCombineAlignmentBytes;
    // With top-k, hidden uses slot 0 and weights use slot 1. Without top-k,
    // keep hidden on one slot so a full-row remote store completes before the
    // same slot is refilled; peer rotation still distributes traffic.
    const int32_t staging_buffer_num =
        tiling.has_topk_weights != 0 && communication_ub_offset + staging_stride * 2U <= kCombineUbBytes ? 2 : 1;
    const int32_t staging_buffer_mask = staging_buffer_num - 1;
    // The send-only src_idx tile starts after staging. Reduction reuses this
    // UB later, after all sends and the cross-rank barrier have completed.
    const uint32_t staging_bytes = staging_stride * static_cast<uint32_t>(staging_buffer_num);
    const uint32_t src_idx_available_bytes = kCombineUbBytes - communication_ub_offset - staging_bytes;
    const int32_t aligned_index_elements =
        static_cast<int32_t>(src_idx_available_bytes / kCombineAlignmentBytes * (kCombineAlignmentBytes / sizeof(int32_t)));
    const int32_t src_idx_buffer_elements = aligned_index_elements < kCombineSrcIdxTileElements
                                                ? aligned_index_elements : kCombineSrcIdxTileElements;
    const uint32_t src_idx_ub_offset = src_idx_buffer_elements > 0 ? communication_ub_offset + staging_bytes : 0;
    AscendC::LocalTensor<int32_t> src_idx_ub = resource.template GetBufferByByte<int32_t>(src_idx_ub_offset);
    int32_t staging_buffer_idx = 0;
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    // With spare AIVs, assign every self-copy channel to a non-sending AIV.
    // Slots remain indexed by (returning rank, original token). Logical channels
    // are visited exactly once even when launch cores differ from dispatch.
    const int32_t first_copy_aiv = tiling.udma_self_copy_first_aiv;
    const int32_t copy_aivs = static_cast<int32_t>(tiling.block_dim) - first_copy_aiv;
    const int32_t first_channel = core_idx < first_copy_aiv ? num_channels : core_idx - first_copy_aiv;
    const int32_t channel_stride = copy_aivs;
    const int32_t source_rank = rank;
    const int32_t source_rank_base =
        source_rank > 0 ? rank_prefix_gm.GetValue((source_rank - 1) * world_size + rank) : 0;
    const int32_t source_rank_end = fault.Read(DEEPEP_FAULT_SITE, rank_prefix_gm, source_rank * world_size + rank);
    const int32_t source_rank_tokens = source_rank_end - source_rank_base;
    __gm__ uint8_t* remote_shmem_base = static_cast<__gm__ uint8_t*>(
        aclshmem_ptr(reinterpret_cast<__gm__ uint8_t*>(symmetric_buffer), source_rank));
    AscendC::GlobalTensor<uint8_t> remote_shmem_gm;
    remote_shmem_gm.SetGlobalBuffer(remote_shmem_base);

    for (int32_t channel = first_channel; channel < num_channels; channel += channel_stride) {
        const int32_t channel_begin = fault.Read(DEEPEP_FAULT_SITE, channel_prefix_gm, source_rank * num_channels + channel);
        const int32_t channel_end = channel + 1 < num_channels
                                        ? fault.Read(DEEPEP_FAULT_SITE, channel_prefix_gm, source_rank * num_channels + channel + 1)
                                        : source_rank_tokens;
        for (int32_t source_token_tile_begin = channel_begin; source_token_tile_begin < channel_end;) {
            const int32_t recv_token_tile_begin = source_rank_base + source_token_tile_begin;
            const int32_t aligned_recv_token_tile_begin = recv_token_tile_begin / 8 * 8;
            const int32_t src_idx_leading_elements = recv_token_tile_begin - aligned_recv_token_tile_begin;
            const int32_t remaining = channel_end - source_token_tile_begin;
            const int32_t available = src_idx_buffer_elements - src_idx_leading_elements;
            const int32_t source_token_tile_count =
                src_idx_buffer_elements > 0 ? (available < remaining ? available : remaining) : 1;
            if (src_idx_buffer_elements > 0) {
                const int32_t src_idx_copy_elements = src_idx_leading_elements + source_token_tile_count;
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                {
                    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyEnter);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyReturned);
                }
                AscendC::DataCopyExtParams src_idx_copy_params(
                    1, static_cast<uint32_t>(src_idx_copy_elements) * sizeof(int32_t), 0, 0, 0);
                fault.CopyPad(DEEPEP_FAULT_SITE,
                    src_idx_ub, src_idx_gm[aligned_recv_token_tile_begin], src_idx_copy_params, int32_pad_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                {
                    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyEnter);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyReturned);
                }
            }

            for (int32_t source_token_tile_idx = 0; source_token_tile_idx < source_token_tile_count;
                 ++source_token_tile_idx) {
                const int32_t recv_token = recv_token_tile_begin + source_token_tile_idx;
                const int32_t source_token = src_idx_buffer_elements > 0 ?
                                                 fault.Read(DEEPEP_FAULT_SITE, src_idx_ub, src_idx_leading_elements + source_token_tile_idx) :
                                                 fault.Read(DEEPEP_FAULT_SITE, src_idx_gm, recv_token);
                const uint64_t remote_slot = static_cast<uint64_t>(rank) * token_capacity + source_token;

                const auto x_event_id = staging_buffer_idx == 0 ? EVENT_ID0 : EVENT_ID1;
                AscendC::LocalTensor<uint8_t> x_staging_ub = staging_ub[staging_buffer_idx * staging_stride];
                AscendC::DataCopyExtParams x_copy_params(1, hidden_bytes, 0, 0, 0);
                {
                    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyEnter);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(x_event_id);
                    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyReturned);
                }
                fault.CopyPad(DEEPEP_FAULT_SITE,
                    x_staging_ub, x_bytes_gm[static_cast<uint64_t>(recv_token) * hidden_bytes], x_copy_params,
                    uint8_pad_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(x_event_id);
                {
                    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyEnter);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(x_event_id);
                    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyReturned);
                }
                fault.CopyPad(DEEPEP_FAULT_SITE,
                    remote_shmem_gm[tiling.x_buffer_offset + remote_slot * tiling.x_row_stride], x_staging_ub,
                    x_copy_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(x_event_id);
                staging_buffer_idx = (staging_buffer_idx + 1) & staging_buffer_mask;

                if (tiling.has_topk_weights != 0 && !tiling.combine_compact_weights) {
                    const auto weight_event_id = staging_buffer_idx == 0 ? EVENT_ID0 : EVENT_ID1;
                    AscendC::LocalTensor<uint8_t> weight_staging_ub = staging_ub[staging_buffer_idx * staging_stride];
                    AscendC::LocalTensor<float> weight_staging_float_ub = weight_staging_ub.ReinterpretCast<float>();
                    AscendC::DataCopyExtParams weight_copy_params(1, topk_weights_row_bytes, 0, 0, 0);
                    {
                        fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyEnter);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(weight_event_id);
                        fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyReturned);
                    }
                    fault.CopyPad(DEEPEP_FAULT_SITE,
                        weight_staging_float_ub, topk_weights_gm[recv_token * num_topk], weight_copy_params,
                        float_pad_params);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(weight_event_id);
                    {
                        fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyEnter);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(weight_event_id);
                        fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyReturned);
                    }
                    fault.CopyPad(DEEPEP_FAULT_SITE,
                        remote_shmem_gm
                            [tiling.topk_weights_buffer_offset + remote_slot * tiling.topk_weights_row_stride],
                        weight_staging_ub, weight_copy_params);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(weight_event_id);
                    staging_buffer_idx = (staging_buffer_idx + 1) & staging_buffer_mask;
                }
            }
            source_token_tile_begin += source_token_tile_count;
        }
    }

    // Drain local writes before entering the completion path.
    {
        fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyEnter);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyReturned);
    }
    {
        fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyEnter);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyReturned);
    }
    // Also order a subsequent sender's scalar stores to the reused UB.
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
    {
        fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyEnter);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        fault.Record(DEEPEP_FAULT_SITE, deepep::fault::DependencyReturned);
    }
    if (tiling.combine_compact_weights && core_idx >= first_copy_aiv) {
        // The payload fallback may scatter rows, but weights always use the
        // dense contributor layout, including unaligned top-k row widths.
        const uint32_t worker = core_idx - first_copy_aiv;
        const uint32_t begin = uint64_t(source_rank_tokens) * worker / copy_aivs;
        const uint32_t end = uint64_t(source_rank_tokens) * (worker + 1U) / copy_aivs;
        const uint64_t src = uint64_t(source_rank_base) + begin;
        const uint64_t dst = uint64_t(rank) * token_capacity + begin;
        CopySelfField(resource, topk_weights + src * topk_weights_row_bytes,
                      symmetric_buffer + tiling.topk_weights_buffer_offset + dst * topk_weights_row_bytes,
                      uint64_t(end - begin) * topk_weights_row_bytes);
    }

    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::Exit);
}
#endif
} // namespace ascend_deepep::udma
