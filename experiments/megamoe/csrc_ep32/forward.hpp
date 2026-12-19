// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

#include <array>
#include <vector>
#include <cstdint>
#include <memory>
#include <torch/extension.h>
#include "csrc/host_plan.hpp"
#include "csrc/kernel_launch.hpp"
#include "torch_npu/csrc/core/npu/NPUStream.h"

struct Ep32TilingData;
using Direct96Tiling = Ep32TilingData;

namespace deepep::megamoe_ep32 {

struct LocalScratch;
class Plan {
public:
    Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world, int64_t max_tokens,
         int64_t shared_experts, int64_t ranks_per_node, uint64_t symmetric_address,
         int64_t symmetric_bytes, int64_t private_offset, uint32_t domain, Plan* base);

    ~Plan();
    uint32_t effective_wave() const;
    bool bf16_decode_active(uint32_t bs = 0) const;

    bool native_enabled() const { return !native_.empty(); }
    const std::string& variant() const { return variant_; }
    void drain();
    void clear();

    void launch(megamoe::MteLaunchArgs& args, const torch::Tensor& x, const c10_npu::NPUStream& stream,
                const c10::optional<torch::Tensor>& routed_table, const c10::optional<torch::Tensor>& shared_table,
                bool shared_fp8, bool int64_ids, float activation_clamp, uint64_t sequence, bool cumulative);

    int64_t workspace_bytes() const
    {
        return workspace_bytes_;
    }

private:
    uint32_t default_wave_ = 0U;
    megamoe::PlatformInfo platform_;
    std::unique_ptr<Ep32TilingData> tiling_storage_, regular_;
    std::shared_ptr<LocalScratch> scratch_;
    bool native_view_ = false;
    torch::Tensor workspace_;
    int64_t workspace_bytes_;
    torch::Tensor context_, native_context_, direct_context_;
    std::unique_ptr<Direct96Tiling> direct_;
    std::vector<Ep32TilingData> native_;
    std::string variant_;
    uint32_t peer_;
};

int64_t native_bytes(int64_t tokens, int64_t experts, int64_t topk, int64_t h, int64_t intermediate, int64_t shared);
std::array<int64_t, 3> layout(int64_t experts, int64_t tokens, int64_t topk, int64_t hidden);
}  // namespace deepep::megamoe_ep32
