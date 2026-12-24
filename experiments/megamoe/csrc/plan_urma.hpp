// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include <cstdint>
#include <memory>
#include <tuple>
#include <torch/extension.h>

#include "host_utils.hpp"
#include "kernels/mega_moe_urma/mega_moe_urma_tiling.hpp"

namespace deepep::megamoe {

bool urma_shape_supported(int64_t world, int64_t local_experts, int64_t max_tokens, int64_t topk, int64_t hidden,
                          int64_t intermediate, bool is_a8w4, int64_t shared_experts);

int64_t urma_buffer_size(int64_t world, int64_t local_experts, int64_t max_tokens, int64_t topk, int64_t hidden,
                         bool route_weight_before_quant);

bool is_pod_direct_urma_machine(int64_t world = 0, int64_t ranks_per_node = 0);

int64_t urma_workspace_bytes(int64_t world, int64_t intermediate, int64_t topk, int64_t max_tokens, int64_t hidden,
                             int64_t shared_experts, int64_t shared_intermediate, int64_t local_experts,
                             bool route_weight_before_quant, const PlatformInfo& platform, bool use_direct_urma);

torch::Tensor allocate_urma_timer(const torch::Tensor& example);

class UrmaPlan {
public:
    bool uses_direct_urma() const noexcept { return direct_urma_channels_ != 0; }
    UrmaPlan(torch::Tensor example, int64_t bs, int64_t intermediate, int64_t topk, int64_t local_experts,
             int64_t world, int64_t max_tokens, int64_t shared_experts, int64_t shared_intermediate, uint64_t ffts,
             uint64_t symmetric_address, int64_t symmetric_bytes, bool route_weight_before_quant,
             bool variable_token_counts, c10::optional<torch::Tensor> workspace_hint, bool packed_fp4);
    ~UrmaPlan();
    UrmaPlan(const UrmaPlan&) = delete;
    UrmaPlan& operator=(const UrmaPlan&) = delete;

    void release_direct_channels() noexcept;
    void warmup_jit(uint32_t shared_mode);

    std::tuple<torch::Tensor, torch::Tensor> forward(
        torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
        torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
        c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
        c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
        c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> out,
        c10::optional<double> activation_clamp, c10::optional<torch::Tensor> routed_table,
        c10::optional<torch::Tensor> shared_table, bool shared_is_nz,
        c10::optional<torch::Tensor> routed_x, c10::optional<torch::Tensor> routed_sf);

    const torch::Tensor& workspace_tensor() const
    {
        return workspace_;
    }

    int64_t workspace_bytes() const
    {
        return workspace_.defined() ? workspace_.numel() : 0;
    }

private:
    void bind_workspace_regions(int64_t shared_intermediate);

    PlatformInfo platform_;
    MegaMoeUrma::Arguments base_args_{};
    bool packed_fp4_;
    torch::Tensor workspace_;
    uint64_t shared_bf16_x_addr_ = 0;
    uint64_t ffts_ = 0;
    uint64_t symmetric_address_ = 0;
    uint64_t direct_urma_channels_ = 0;
    int64_t bs_ = 0;
    int64_t hidden_ = 0;
    int64_t intermediate_ = 0;
    int64_t reserved_shared_intermediate_ = 0;
    int64_t topk_ = 0;
    int64_t local_experts_ = 0;
    int64_t world_ = 0;
    int64_t max_tokens_ = 0;
    int64_t shared_experts_ = 0;
    int64_t rank_ = 0;
    uint32_t topk_weights_type_ = 0;
    bool variable_token_counts_ = false;
    bool direct_urma_acquired_ = false;
};

}  // namespace deepep::megamoe
