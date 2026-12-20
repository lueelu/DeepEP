// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
// Modified by guofanfeng 2026
// Modified by xixing 2026

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <map>
#include <vector>
#include <string>
#include <tuple>
#include <torch/extension.h>
#include "host_utils.hpp"
#include "mega_moe_quantized_tiling.hpp"
#include "mega_moe_bf16_tiling.hpp"

namespace MegaMoeOptimized {
struct MegaMoeOptimizedTilingData;
}

namespace MegaMoeBF16Impl {
struct TrainingSavedStateLayout;
}

namespace deepep::megamoe {

class UrmaPlan;

uint32_t InferenceMaxRecvTokens(uint32_t max_tokens, uint32_t world, uint32_t topk, uint32_t local_experts);
void FillPeerAddresses(uint64_t* addresses, void* window, int64_t world);

// 一个 BS 对应一个准备好的计划；Python owner 保证同流串行复用及销毁顺序。
class Plan {
public:
    Plan(torch::Tensor example, int64_t intermediate, int64_t topk, int64_t experts, int64_t world, int64_t max_tokens,
         bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node, uint64_t ffts, uint64_t symmetric_address,
         int64_t symmetric_bytes, int64_t local_rank = -1, bool route_weight_before_quant = false,
         bool variable_token_counts = false, c10::optional<torch::Tensor> workspace_hint = c10::nullopt,
         const std::string& backend = "mte", c10::optional<torch::Tensor> context_hint = c10::nullopt,
         int64_t shared_intermediate = 0, bool is_a4w4 = false, bool peer_put = false, bool early_reduce = false,
         uint32_t wave_groups = 0, uint32_t dispatch_slots = 0, uint32_t external_shared_experts = 0,
         uint32_t a4_mte_schedule = 0, uint32_t hybrid_schedule = 0);
    ~Plan();

    std::tuple<torch::Tensor, torch::Tensor> forward(
        torch::Tensor x, c10::optional<torch::Tensor> x_scales, torch::Tensor topk_ids, torch::Tensor topk_weights,
        torch::Tensor weight1, torch::Tensor weight2, torch::Tensor weight_scales1, torch::Tensor weight_scales2,
        c10::optional<torch::Tensor> timer, c10::optional<torch::Tensor> shared_weight1,
        c10::optional<torch::Tensor> shared_weight2, c10::optional<torch::Tensor> shared_weight_scales1,
        c10::optional<torch::Tensor> shared_weight_scales2, c10::optional<torch::Tensor> out,
        bool use_optimized = false, c10::optional<double> activation_clamp = c10::nullopt,
        c10::optional<torch::Tensor> routed_table = c10::nullopt,
        c10::optional<torch::Tensor> shared_table = c10::nullopt, bool shared_is_nz = false,
        c10::optional<torch::Tensor> x_fp4 = c10::nullopt, c10::optional<torch::Tensor> x_fp4_sf = c10::nullopt,
        c10::optional<torch::Tensor> rms_weight = c10::nullopt, double rms_eps = 1e-6);

    std::map<std::string, int64_t> flash_schedule() const;
    bool is_a4w4() const { return is_a4w4_; }
    void warmup_jit(uint32_t shared_mode = 0);
    torch::Tensor clock_sample(bool reset) const;
    torch::Tensor clock_wait(int64_t deadline) const;
    void release_urma_channels() noexcept;

    void enable_compute_replay();
    void disable_compute_replay();
    bool compute_replay_enabled() const
    {
        return compute_replay_;
    }
    void prepare_local_compute(torch::Tensor data, torch::Tensor scales, torch::Tensor counts);
    torch::Tensor local_compute_output();

    bool optimized_available() const
    {
        return static_cast<bool>(optimized_tiling_);
    }

    int64_t workspace_bytes() const
    {
        return workspace_.numel();
    }

    torch::Tensor workspace_tensor() const
    {
        return workspace_;
    }

    torch::Tensor context_tensor() const
    {
        return context_;
    }

    const std::string& backend_name() const
    {
        return backend_name_;
    }

    const std::string& last_launched_backend() const
    {
        return last_launched_backend_;
    }

private:
    PlatformInfo platform_;
    MegaMoeTilingData tiling_{};
    std::shared_ptr<const MegaMoeOptimized::MegaMoeOptimizedTilingData> optimized_tiling_;
    uint32_t hybrid_schedule_{0};
    std::unique_ptr<UrmaPlan> urma_plan_;
    torch::Tensor workspace_;
    torch::Tensor context_;
    torch::Tensor local_buffer_;
    torch::Tensor replay_counts_;
    std::string backend_name_ = "mte";
    std::string last_launched_backend_;
    uint64_t ffts_;
    int64_t local_rows_ = 0;
    bool is_a4w4_ = false;
    bool requires_optimized_ = false;
    bool compute_replay_ = false;
};

void init_combine_banks(uint64_t address, int64_t bytes, int64_t world, int64_t experts, int64_t tokens, bool is_a4w4);
int64_t buffer_size(int64_t world, int64_t experts, int64_t tokens, int64_t topk, int64_t hidden,
                    bool require_optimized = false, const std::string& backend = "mte",
                    bool route_weight_before_quant = false, bool is_a4w4 = false, bool early_reduce = false);

int64_t max_workspace_bytes(int64_t hidden, int64_t intermediate, int64_t topk, int64_t experts, int64_t world,
                            int64_t max_tokens, bool is_a8w4, int64_t shared_experts, int64_t ranks_per_node,
                            bool route_weight_before_quant = false, bool variable_token_counts = false,
                            bool include_urma = false, int64_t shared_intermediate = 0, bool include_mte = true,
                            bool is_a4w4 = false, uint32_t a4_mte_schedule = 0, uint32_t hybrid_schedule = 0);

torch::Tensor allocate_timer(torch::Tensor example, const std::string& backend = "mte");

}  // namespace deepep::megamoe

namespace deepep::megamoe::bf16 {

struct ForwardResult {
    torch::Tensor y;
    torch::Tensor counts;
    torch::Tensor saved_state;
    torch::Tensor dispatch_output;
    torch::Tensor timer;
};

struct BackwardResult {
    torch::Tensor dx;
    torch::Tensor dtopk_weights;
    torch::Tensor dw1;
    torch::Tensor dw2;
    torch::Tensor timer;
};

// Borrows the root Session window; Python controls its collective lifetime.
class BF16Plan {
public:
    BF16Plan(uintptr_t address, int64_t bytes, int rank, int world_size, torch::Tensor like, bool weight_before_gmm2,
             int ranks_per_node = 0);

    void close();
    void prepare(int64_t m, int64_t h, int64_t f, int64_t topk, int64_t local_experts, int64_t max_recv, double limit,
                 const std::string& save_type, bool fp32_p, const std::string& activation = "swiglu",
                 double activation_beta2 = 0.0);
    int64_t workspace_bytes() const
    {
        return workspace_.defined() ? workspace_.numel() : 0;
    }

    ForwardResult forward(torch::Tensor out, torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
                          torch::Tensor weight1, torch::Tensor weight2, int64_t max_recv_tokens,
                          double activation_beta1, const std::string& save_gmm1_output, bool capture_timer,
                          bool save_dispatched_x = true, const std::string& activation = "swiglu",
                          double activation_beta2 = 0.0);

    BackwardResult backward(torch::Tensor grad_y, torch::Tensor topk_weights, torch::Tensor weight1,
                            torch::Tensor weight2, torch::Tensor counts, torch::Tensor saved_state,
                            torch::Tensor dispatch_output, int64_t max_recv_tokens, double activation_beta1,
                            const std::string& save_gmm1_output, bool capture_timer,
                            const std::string& activation = "swiglu", double activation_beta2 = 0.0);

private:
    struct WeightLayout {
        int64_t n;
        bool transW;
    };
    static uint32_t TopkWeightType(torch::ScalarType dtype);
    static MegaMoeBF16Impl::TrainingSavedStateLayout MakeSavedStateLayout(const MegaMoeBf16TilingData& tiling,
                                                                          int64_t k, int64_t n,
                                                                          int64_t max_recv_tokens);
    static WeightLayout ResolveWeightLayout(const torch::Tensor& w1, const torch::Tensor& w2, int64_t k);
    void ClearWindowControl() const;
    torch::Tensor AllocateTimer(const torch::Tensor& like, const torch::Tensor& weights, const torch::Tensor& w1,
                                const torch::Tensor& w2, int64_t max_recv, int phase, const std::string& mode);
    MegaMoeBf16TilingData TilingForCall(int64_t m, int64_t k, int64_t n, int64_t topk, int64_t experts,
                                        int64_t max_recv, double limit, const std::string& mode, uint32_t weight_type,
                                        bool trans_w, const std::string& activation = "swiglu",
                                        double activation_beta2 = 0.0);
    // Weak ownership lets autograd discard or replace saved tensors between calls.
    struct Allocation {
        c10::weak_intrusive_ptr<c10::StorageImpl> storage;
        const void* data;
        const void* context;
        size_t bytes;
        c10::Stream stream;
    };
    std::vector<Allocation> allocations_;
    void RememberAllocation(const torch::Tensor& tensor);
    void RecordIfForeign(const torch::Tensor& tensor) const;

    PlatformInfo platform_;
    MegaMoeBf16TilingData tiling_{};
    torch::Tensor Context(const torch::Tensor& like);

    void* SymmetricBuffer() const;
    std::size_t SymmetricBufferBytes() const;
    uintptr_t address_;
    int64_t bytes_;
    int rank_;
    int world_size_;
    uint64_t ffts_addr_;
    torch::Tensor context_;
    torch::Tensor workspace_;
    c10::optional<c10::Stream> context_stream_;
    c10::optional<c10::Stream> workspace_stream_;
    bool weight_before_gmm2_;
    int ranks_per_node_;

    int context_rank_ = -1;
    int context_world_size_ = -1;
};

int64_t buffer_size(int64_t max_tokens, int64_t hidden, int64_t intermediate, int64_t topk, int64_t world,
                    int64_t local_experts, int64_t max_recv, bool need_grad);
}  // namespace deepep::megamoe::bf16
