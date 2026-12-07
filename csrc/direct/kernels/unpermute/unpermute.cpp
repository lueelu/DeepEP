#include "kernels/unpermute/unpermute_impl.h"

namespace {
using namespace ascend_deepep::unpermute;
template <typename T>
__aicore__ inline void UnpermuteImpl(
    GM_ADDR x, GM_ADDR topk_weights, GM_ADDR expanded_values, GM_ADDR recv_to_expanded_idx,
    GM_ADDR unpermuted_x, GM_ADDR unpermuted_values, const ascend_deepep::UnpermuteTilingData& tiling)
{
    const int32_t core = get_block_idx() * get_subblockdim() + get_subblockid();
    const int32_t cores = get_block_num() * get_subblockdim();
    const int32_t rows = static_cast<int32_t>(tiling.num_recv_tokens);
    const int32_t per_core = (rows + cores - 1) / cores;
    const int32_t begin = UnpermuteMin(core * per_core, rows);
    ascend_deepep::UbWorkspace resource;
    UnpermuteRange<T>(resource, x, topk_weights, expanded_values, recv_to_expanded_idx,
        unpermuted_x, unpermuted_values, tiling, begin, UnpermuteMin(begin + per_core, rows));
}
} // namespace

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void unpermute_kernel(
    GM_ADDR x, GM_ADDR topk_weights, GM_ADDR expanded_values, GM_ADDR recv_to_expanded_idx, GM_ADDR unpermuted_x,
    GM_ADDR unpermuted_values, ascend_deepep::UnpermuteTilingData tiling, uint64_t ffts_addr)
{
    util_set_ffts_config(ffts_addr);
    if ASCEND_IS_AIC {
        return;
    }

    if (tiling.x_dtype == kUnpermuteDtypeBfloat16) {
        UnpermuteImpl<bfloat16_t>(
            x, topk_weights, expanded_values, recv_to_expanded_idx, unpermuted_x, unpermuted_values, tiling);
    } else if (tiling.x_dtype == kUnpermuteDtypeFloat16) {
        UnpermuteImpl<half>(
            x, topk_weights, expanded_values, recv_to_expanded_idx, unpermuted_x, unpermuted_values, tiling);
    }
}

extern "C" ASCEND_DEEPEP_EXPORT void unpermute_kernel_do(
    uint32_t block_dim, void* stream, uint8_t* x, uint8_t* topk_weights, uint8_t* expanded_values,
    uint8_t* recv_to_expanded_idx, uint8_t* unpermuted_x, uint8_t* unpermuted_values, uint8_t* tiling_host,
    uint64_t ffts_addr)
{
    auto* td = reinterpret_cast<ascend_deepep::UnpermuteTilingData*>(tiling_host);
    unpermute_kernel<<<block_dim, ASCEND_DEEPEP_KERNEL_LAUNCH_UB(kUnpermuteUbBytes), stream>>>(
        x, topk_weights, expanded_values, recv_to_expanded_idx, unpermuted_x, unpermuted_values, *td, ffts_addr);
}
