// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

#include <cstdint>
#include <tuple>
#include <memory>
#include <string>
#include <limits>
#include "kernel_launch.hpp"
#include <torch/extension.h>
#include "host_plan.hpp"

namespace deepep::megamoe_ep32 { class Plan; }

namespace deepep::megamoe {

struct UrmaWorkspace;

// One Host plan; backend selects private resource layout and the device entry.
class Plan {
public:
    Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world, int64_t max_tokens,
         bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node, uint64_t ffts, uint64_t symmetric_address,
         int64_t symmetric_bytes, const std::string& backend = "mte", int64_t topk_weights_type = 0,
         int64_t private_offset = 0, uint32_t domain = 0, Plan* base_plan = nullptr);
    ~Plan();

    std::tuple<torch::Tensor, torch::Tensor> forward(
        torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
        torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
        c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
        c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
        c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> out, int64_t generation = 0,
        float activation_clamp = std::numeric_limits<float>::max(), c10::optional<torch::Tensor> routed_table = {},
        c10::optional<torch::Tensor> shared_table = {}, bool shared_is_nz = false,
        c10::optional<torch::Tensor> cumulative = {});
    bool native_enabled() const;
    std::string ep32_variant() const;
    void ep32_drain();
    void ep32_clear();

    int64_t workspace_bytes() const;
    uint32_t effective_wave() const;
    bool bf16_decode_active(uint32_t bs = 0) const;

private:
    std::unique_ptr<megamoe_ep32::Plan> ep32_;
    Backend backend_;
    int64_t topk_weights_type_;
    std::unique_ptr<UrmaWorkspace> urma_;
    PlatformInfo platform_{};
    MegaMoeTilingData tiling_;
    std::shared_ptr<torch::Tensor> workspace_owner_;
    torch::Tensor workspace_;
    torch::Tensor context_;
    uint64_t ffts_;
    torch::Tensor example_;
    int64_t intermediate_, topk_, experts_, world_, max_tokens_, shared_experts_, ranks_per_node_;
    bool is_a8w4_;
    uint64_t symmetric_address_;
    int64_t symmetric_bytes_;
    int64_t last_generation_ = 0;
    int64_t shared_intermediate_ = 0;
    uint64_t direct_urma_channels_ = 0;
};

torch::Tensor allocate_timer(torch::Tensor example, const std::string& backend = "mte");

int64_t buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                    const std::string& backend = "mte", int64_t topk_weights_type = 0);

void copy_prepared_storage(torch::Tensor dst, torch::Tensor src);

}  // namespace deepep::megamoe
