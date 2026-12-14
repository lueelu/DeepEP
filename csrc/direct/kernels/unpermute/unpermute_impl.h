#pragma once
#include <cstdint>

#include "kernels/common/ub_workspace.h"
#include "kernel_operator.h"
#include "simt_api/device_sync_functions.h"

#include "common/launch.h"
#include "common/types.h"

using namespace AscendC;

namespace ascend_deepep::unpermute {

constexpr uint32_t kUnpermuteUbBytes = static_cast<uint32_t>(ascend_deepep::platform::kKernelUbBytes);
constexpr uint32_t kUnpermuteAlignmentBytes = 32;
constexpr uint32_t kUnpermuteMaxTopk = 128;
constexpr uint32_t kUnpermuteDtypeBfloat16 = 0;
constexpr uint32_t kUnpermuteDtypeFloat16 = 1;

constexpr uint32_t UnpermuteAlignUp32(uint32_t value)
{
    return (value + kUnpermuteAlignmentBytes - 1U) / kUnpermuteAlignmentBytes * kUnpermuteAlignmentBytes;
}

template <uint32_t ReservedUbBytes = 0>
struct UnpermuteUbLayout {
    static_assert(ReservedUbBytes % 32 == 0 && ReservedUbBytes + 4608 < kUnpermuteUbBytes);
    static constexpr uint32_t kUnpermuteMappingOffset = ReservedUbBytes;
    static constexpr uint32_t kUnpermuteMappingBytes = 4096;
    static constexpr uint32_t kUnpermuteRouteWeightOffset = UnpermuteAlignUp32(kUnpermuteMappingOffset + kUnpermuteMappingBytes);
    static constexpr uint32_t kUnpermuteRouteWeightBytes = UnpermuteAlignUp32(kUnpermuteMaxTopk * sizeof(float));
    static constexpr uint32_t kUnpermuteComputeOffset =
        UnpermuteAlignUp32(kUnpermuteRouteWeightOffset + kUnpermuteRouteWeightBytes);
    // Two 16-bit input slots, one FP32 temporary, one FP32 accumulator, and one
    // 16-bit output slot consume 14 bytes per element.
    static constexpr uint32_t kUnpermuteChunkElements = (kUnpermuteUbBytes - kUnpermuteComputeOffset) / (14U * 64U) * 64U;
    static constexpr uint32_t kUnpermuteInputBufferBytes = kUnpermuteChunkElements * sizeof(bfloat16_t);
    static constexpr uint32_t kUnpermuteInputOffset = kUnpermuteComputeOffset;
    static constexpr uint32_t kUnpermuteTemporaryOffset = kUnpermuteInputOffset + 2U * kUnpermuteInputBufferBytes;
    static constexpr uint32_t kUnpermuteFloatBufferBytes = kUnpermuteChunkElements * sizeof(float);
    static constexpr uint32_t kUnpermuteAccumulatorOffset = kUnpermuteTemporaryOffset + kUnpermuteFloatBufferBytes;
    static constexpr uint32_t kUnpermuteOutputOffset = kUnpermuteAccumulatorOffset + kUnpermuteFloatBufferBytes;

    static_assert(kUnpermuteChunkElements > 0);
    static_assert(kUnpermuteChunkElements % 64U == 0);
    static_assert(kUnpermuteOutputOffset + kUnpermuteInputBufferBytes <= kUnpermuteUbBytes);
    static_assert(kUnpermuteMappingBytes >= kUnpermuteMaxTopk * sizeof(int32_t));

};

// Each (token, route) output belongs to one thread. These values are returned
// independently of x; they are not the optional weights used in x reduction.
__simt_vf__ __launch_bounds__(128) inline void UnpermuteValuesSimtVf(
    __gm__ int32_t* mapping, __gm__ float* values, __gm__ float* output, int32_t token_begin, int32_t token_end,
    int32_t num_topk)
{
    const int64_t begin = static_cast<int64_t>(token_begin) * num_topk;
    const int64_t end = static_cast<int64_t>(token_end) * num_topk;
    for (int64_t route = begin + static_cast<int64_t>(threadIdx.x); route < end; route += 128) {
        const int32_t slot = mapping[route];
        output[route] = slot < 0 ? 0.0F : values[slot];
    }
    asc_threadfence();
}

__aicore__ inline int32_t UnpermuteMin(int32_t lhs, int32_t rhs)
{
    return lhs < rhs ? lhs : rhs;
}

__aicore__ inline int32_t UnpermuteAlignUpElements(int32_t value, int32_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

template <typename T, uint32_t ReservedUbBytes = 0, class Resource>
__aicore__ inline void UnpermuteRange(
    Resource& resource, GM_ADDR x, GM_ADDR topk_weights, GM_ADDR expanded_values, GM_ADDR recv_to_expanded_idx, GM_ADDR unpermuted_x,
    GM_ADDR unpermuted_values, const ascend_deepep::UnpermuteTilingData& tiling, int32_t token_begin, int32_t token_end)
{
    using Ub = UnpermuteUbLayout<ReservedUbBytes>;
    const int32_t num_recv_tokens = static_cast<int32_t>(tiling.num_recv_tokens);
    const int32_t num_topk = static_cast<int32_t>(tiling.num_topk);
    const int32_t hidden = static_cast<int32_t>(tiling.hidden);

    AscendC::LocalTensor<int32_t> mapping_tile_ub =
        resource.template GetBufferByByte<int32_t>(Ub::kUnpermuteMappingOffset);
    AscendC::LocalTensor<float> route_weight_ub =
        resource.template GetBufferByByte<float>(Ub::kUnpermuteRouteWeightOffset);
    AscendC::LocalTensor<uint8_t> input_bytes_ub =
        resource.template GetBufferByByte<uint8_t>(Ub::kUnpermuteInputOffset);
    AscendC::LocalTensor<float> temporary_ub =
        resource.template GetBufferByByte<float>(Ub::kUnpermuteTemporaryOffset);
    AscendC::LocalTensor<float> accumulator_ub =
        resource.template GetBufferByByte<float>(Ub::kUnpermuteAccumulatorOffset);
    AscendC::LocalTensor<uint8_t> output_bytes_ub =
        resource.template GetBufferByByte<uint8_t>(Ub::kUnpermuteOutputOffset);
    AscendC::LocalTensor<T> output_ub = output_bytes_ub.ReinterpretCast<T>();

    AscendC::GlobalTensor<uint8_t> x_bytes_gm;
    AscendC::GlobalTensor<float> topk_weights_gm;
    AscendC::GlobalTensor<int32_t> mapping_gm;
    AscendC::GlobalTensor<uint8_t> unpermuted_x_bytes_gm;
    x_bytes_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
    topk_weights_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_weights));
    mapping_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(recv_to_expanded_idx));
    unpermuted_x_bytes_gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(unpermuted_x));

    AscendC::DataCopyPadExtParams<uint8_t> uint8_pad_params{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> int32_pad_params{false, 0, 0, 0};
    const uint32_t mapping_row_bytes = static_cast<uint32_t>(num_topk) * sizeof(int32_t);
    const int32_t mapping_tile_tokens = static_cast<int32_t>(Ub::kUnpermuteMappingBytes / mapping_row_bytes);
    const uint32_t x_row_bytes = static_cast<uint32_t>(hidden) * tiling.x_element_bytes;

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);

    AscendC::GlobalTensor<int32_t> single_slots_gm;
    int32_t self_begin = 0, self_end = 0;
    if (tiling.single_source_slots) {
        single_slots_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tiling.single_source_slots));
        AscendC::GlobalTensor<int32_t> prefix_gm;
        prefix_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tiling.rank_prefix_matrix));
        self_begin = tiling.rank ? prefix_gm.GetValue((tiling.rank - 1) * tiling.world_size + tiling.rank) : 0;
        self_end = prefix_gm.GetValue(tiling.rank * tiling.world_size + tiling.rank);
    }
    int32_t input_buffer_idx = 0;
    // A token row belongs to exactly one AIV, so all of its local expert
    // contributors can be reduced without atomics or inter-core barriers.
    for (int32_t tile_begin = token_begin; tile_begin < token_end; tile_begin += mapping_tile_tokens) {
        const int32_t tile_end = UnpermuteMin(tile_begin + mapping_tile_tokens, token_end);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
        AscendC::DataCopyExtParams mapping_copy_params(
            1, static_cast<uint32_t>(tile_end - tile_begin) * mapping_row_bytes, 0, 0, 0);
        AscendC::DataCopyPad(
            mapping_tile_ub, mapping_gm[static_cast<uint64_t>(tile_begin) * num_topk], mapping_copy_params,
            int32_pad_params);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);

        for (int32_t token = tile_begin; token < tile_end; ++token) {
            if (tiling.single_source_slots && (token < self_begin || token >= self_end)) {
                const int32_t slot = single_slots_gm.GetValue(token);
                if (slot >= 0) {
                    if (static_cast<uint32_t>(slot) >= tiling.num_expanded_tokens) trap();
                    // Only private UDMA combine may leave this row unwritten.
                    // Its sender reads the original expert output instead.
                    continue;
                }
            }
            auto mapping_ub = mapping_tile_ub[(token - tile_begin) * num_topk];
            int32_t valid_routes = 0;
            int32_t single_slot = -1;
            for (int32_t k = 0; k < num_topk; ++k) {
                const int32_t slot = mapping_ub.GetValue(k);
                if (slot >= 0) {
                    ++valid_routes;
                    single_slot = slot;
                }
            }
            const bool single_unweighted = valid_routes == 1 && tiling.has_topk_weights == 0;

            if (single_unweighted) {
                // A single unweighted contributor is an identity operation.
                // Preserve its bits (including -0 and NaN payloads) without
                // round-tripping through FP32. Reuse input slot 0 only after
                // its previous V reader, then protect every DMA store/load.
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
                for (int32_t hidden_begin = 0; hidden_begin < hidden;
                     hidden_begin += static_cast<int32_t>(Ub::kUnpermuteChunkElements)) {
                    const int32_t count =
                        UnpermuteMin(static_cast<int32_t>(Ub::kUnpermuteChunkElements), hidden - hidden_begin);
                    const uint64_t offset = static_cast<uint64_t>(hidden_begin) * tiling.x_element_bytes;
                    AscendC::DataCopyExtParams copy_params(
                        1, static_cast<uint32_t>(count) * tiling.x_element_bytes, 0, 0, 0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
                    AscendC::DataCopyPad(input_bytes_ub,
                        x_bytes_gm[static_cast<uint64_t>(single_slot) * x_row_bytes + offset],
                        copy_params, uint8_pad_params);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID4);
                    AscendC::DataCopyPad(
                        unpermuted_x_bytes_gm[static_cast<uint64_t>(token) * x_row_bytes + offset],
                        input_bytes_ub, copy_params);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID4);
                // Return to the ordinary input-slot credit only after MTE3
                // has stopped reading it, including later V reuse of the UB.
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                continue;
            }

            if (valid_routes != 0 && tiling.has_topk_weights != 0) {
                for (int32_t k = 0; k < num_topk; ++k) {
                    const int32_t expanded_slot = mapping_ub.GetValue(k);
                    route_weight_ub.SetValue(k, expanded_slot < 0 ? 0.0F : topk_weights_gm.GetValue(expanded_slot));
                }
            }

            for (int32_t hidden_begin = 0; hidden_begin < hidden;
                 hidden_begin += static_cast<int32_t>(Ub::kUnpermuteChunkElements)) {
                const int32_t hidden_count =
                    UnpermuteMin(static_cast<int32_t>(Ub::kUnpermuteChunkElements), hidden - hidden_begin);
                const int32_t aligned_hidden_count = UnpermuteAlignUpElements(hidden_count, 16);
                const uint32_t hidden_chunk_bytes = static_cast<uint32_t>(hidden_count) * tiling.x_element_bytes;

                if (valid_routes != 0) {
                    AscendC::Duplicate(accumulator_ub, 0.0F, aligned_hidden_count);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                for (int32_t k = 0; valid_routes != 0 && k < num_topk; ++k) {
                    const int32_t expanded_slot = mapping_ub.GetValue(k);
                    if (expanded_slot < 0) {
                        continue;
                    }

                    const auto input_event_id = input_buffer_idx == 0 ? EVENT_ID0 : EVENT_ID1;
                    AscendC::LocalTensor<uint8_t> current_input_bytes_ub =
                        input_bytes_ub[input_buffer_idx * Ub::kUnpermuteInputBufferBytes];
                    AscendC::LocalTensor<T> current_input_ub = current_input_bytes_ub.ReinterpretCast<T>();
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(input_event_id);
                    AscendC::DataCopyExtParams input_copy_params(1, hidden_chunk_bytes, 0, 0, 0);
                    AscendC::DataCopyPad(
                        current_input_bytes_ub,
                        x_bytes_gm
                            [static_cast<uint64_t>(expanded_slot) * x_row_bytes +
                             static_cast<uint64_t>(hidden_begin) * tiling.x_element_bytes],
                        input_copy_params, uint8_pad_params);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(input_event_id);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(input_event_id);
                    AscendC::Cast(temporary_ub, current_input_ub, AscendC::RoundMode::CAST_NONE, aligned_hidden_count);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (tiling.has_topk_weights != 0) {
                        AscendC::Muls(temporary_ub, temporary_ub, route_weight_ub.GetValue(k), aligned_hidden_count);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Add(accumulator_ub, accumulator_ub, temporary_ub, aligned_hidden_count);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(input_event_id);
                    input_buffer_idx = (input_buffer_idx + 1) & 1;
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                if (valid_routes == 0) {
                    // FP16 and BF16 share the all-zero representation of +0.
                    AscendC::Duplicate(output_bytes_ub.ReinterpretCast<half>(), half{0}, aligned_hidden_count);
                } else {
                    AscendC::Cast(output_ub, accumulator_ub, AscendC::RoundMode::CAST_RINT, aligned_hidden_count);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::DataCopyExtParams output_copy_params(1, hidden_chunk_bytes, 0, 0, 0);
                AscendC::DataCopyPad(
                    unpermuted_x_bytes_gm
                        [static_cast<uint64_t>(token) * x_row_bytes +
                         static_cast<uint64_t>(hidden_begin) * tiling.x_element_bytes],
                    output_bytes_ub, output_copy_params);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            }
        }
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    if (tiling.has_expanded_values != 0) {
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
        asc_vf_call<UnpermuteValuesSimtVf>(
            dim3(128), reinterpret_cast<__gm__ int32_t*>(recv_to_expanded_idx),
            reinterpret_cast<__gm__ float*>(expanded_values), reinterpret_cast<__gm__ float*>(unpermuted_values),
            token_begin, token_end, num_topk);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    }
}

} // namespace ascend_deepep::unpermute
