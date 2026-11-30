// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <tuple>
#include <torch/extension.h>
struct Ep32TilingData;

namespace deepep::megamoe_ep32 {

struct PlatformInfo {
    uint32_t aic;
    uint32_t aiv;
    uint32_t ub;
    uint32_t block_dim;
    uint32_t system_workspace;
};

struct LocalScratch;
class Plan {
public:
    Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world, int64_t max_tokens,
         bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node, uint64_t ffts, uint64_t symmetric_address,
         int64_t symmetric_bytes, int64_t private_offset, uint32_t domain, Plan* base);

    ~Plan();
    uint32_t effective_wave() const;
    bool bf16_decode_active(uint32_t bs = 0) const;

    std::tuple<torch::Tensor, torch::Tensor> forward(
        torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
        torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
        c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
        c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
        c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> routed_table,
        c10::optional<torch::Tensor> shared_table, float activation_clamp, uint64_t sequence,
        c10::optional<torch::Tensor> out);

    int64_t workspace_bytes() const
    {
        return workspace_bytes_;
    }

private:
    uint32_t default_wave_ = 0U;
    PlatformInfo platform_;
    std::unique_ptr<Ep32TilingData> tiling_storage_;
    std::shared_ptr<LocalScratch> scratch_;
    torch::Tensor workspace_;
    int64_t workspace_bytes_;
    torch::Tensor context_;
    uint64_t ffts_;
};

std::array<int64_t, 3> layout(int64_t experts, int64_t tokens, int64_t topk, int64_t hidden);
}  // namespace deepep::megamoe_ep32
