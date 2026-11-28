// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <tuple>
#include <torch/extension.h>
#include "kernels/mega_moe_common/mega_moe_tiling.hpp"

namespace deepep::megamoe_ep32 {

struct PlatformInfo {
    uint32_t aic;
    uint32_t aiv;
    uint32_t ub;
    uint32_t block_dim;
    uint32_t system_workspace;
};

class LocalScratch {
public:
    void reserve(const torch::Tensor& example, int64_t bytes);
    torch::Tensor& acquire(const torch::Tensor& input, int64_t bytes);

private:
    torch::Tensor storage_;
    bool frozen_ = false;
};

// 一个 BS 对应一个准备好的计划；Python owner 保证同流串行复用及销毁顺序。
class Plan {
public:
    Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world, int64_t max_tokens,
         bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node, uint64_t ffts, uint64_t symmetric_address,
         int64_t symmetric_bytes, std::array<int64_t, 4> envelope, uint32_t domain, uint32_t configs,
         std::shared_ptr<LocalScratch> scratch = nullptr);

    std::tuple<torch::Tensor, torch::Tensor> forward(
        torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
        torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
        c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
        c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
        c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> routed_table,
        c10::optional<torch::Tensor> shared_table, float activation_clamp, uint64_t sequence,
        c10::optional<torch::Tensor> out);

    void set_wave(uint32_t wave)
    {
        TORCH_CHECK(wave <= 64U, "wave must be in [0, 64]");
        wave_override_ = wave;
    }

    uint32_t effective_wave() const
    {
        return tiling_.mGroupsPerWave;
    }

    bool bf16_bs96_active() const
    {
        return tiling_.bf16Bs96;
    }

    int64_t workspace_bytes() const
    {
        return workspace_bytes_;
    }

private:
    uint32_t wave_override_ = 0U;
    uint32_t default_wave_ = 0U;
    PlatformInfo platform_;
    MegaMoeTilingData tiling_;
    std::shared_ptr<LocalScratch> scratch_;
    int64_t workspace_bytes_;
    torch::Tensor context_;
    uint64_t ffts_;
};

int64_t buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                    int64_t ranks_per_node = 0, uint32_t configs = 1);

}  // namespace deepep::megamoe_ep32
