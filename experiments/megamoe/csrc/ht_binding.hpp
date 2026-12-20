// Copyright (c) 2026, Lu Lu
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <vector>

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "shmem.h"
#include "plan.hpp"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe_ht/launch.hpp"

namespace deepep::megamoe {

// EP8, E384, S1, H5120, I2304, K6, 1024 rows per rank.
inline constexpr int64_t kHtA4WindowBytes = 444LL << 20;

inline std::tuple<torch::Tensor, torch::Tensor> ht_a4_init(
    const torch::Tensor& example, uint64_t address, int64_t capacity, int64_t rank)
{
    TORCH_CHECK(address != 0 && capacity >= kHtA4WindowBytes, "HT A4 requires a 444 MiB SHMEM window");
    TORCH_CHECK(rank >= 0 && rank < 8 && aclshmem_n_pes() == 8 && aclshmem_my_pe() == rank,
                "HT A4 expects the active EP8 SHMEM rank");
    TORCH_CHECK(example.device() == c10_npu::getCurrentNPUStream().unwrap().device(), "HT A4 device mismatch");

    // The session owns this storage and drains its stream before releasing it.
    // Resolve the subwindow itself so all input views share one peer displacement.
    auto* base = reinterpret_cast<void*>(address);
    std::array<uint64_t, 8> peers{};
    FillPeerAddresses(peers.data(), base, 8);
    std::array<int64_t, 8> offsets{};
    for (size_t i = 0; i < offsets.size(); ++i) {
        offsets[i] = static_cast<int64_t>(peers[i]) - static_cast<int64_t>(address);
    }
    offsets[rank] = 0;
    auto buffer = torch::from_blob(base, {capacity}, example.options().dtype(torch::kUInt8));
    auto device_offsets = torch::empty({8}, example.options().dtype(torch::kInt64));
    device_offsets.copy_(torch::from_blob(offsets.data(), {8}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU)),
                         /*non_blocking=*/false);
    return {buffer, device_offsets};
}

inline void ht_a4_forward(const torch::Tensor& buffer, const torch::Tensor& offsets, int64_t rank, int64_t bs,
                          const std::vector<torch::Tensor>& weights, const torch::Tensor& out,
                          const torch::Tensor& counts, const c10::optional<torch::Tensor>& timer, float clamp)
{
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto device = stream.unwrap().device();
    auto valid = [&](const torch::Tensor& tensor) {
        return tensor.defined() && tensor.device() == device && tensor.is_contiguous();
    };
    TORCH_CHECK(bs > 0 && bs <= 1024 && rank >= 0 && rank < 8 && std::isfinite(clamp) && clamp > 0,
                "Invalid HT A4 batch, rank or activation clamp");
    TORCH_CHECK(valid(buffer) && buffer.scalar_type() == torch::kUInt8 && buffer.numel() >= kHtA4WindowBytes &&
                    valid(offsets) && offsets.scalar_type() == torch::kInt64 && offsets.numel() == 8,
                "Invalid HT A4 symmetric window or peer offsets");
    TORCH_CHECK(valid(out) && out.scalar_type() == torch::kBFloat16 && out.sizes() == torch::IntArrayRef({bs, 5120}) &&
                    valid(counts) && counts.scalar_type() == torch::kInt32 && counts.numel() == 48,
                "HT A4 expects BF16 [BS,5120] output and 48 int32 expert counts");
    TORCH_CHECK(!timer || (valid(*timer) && timer->scalar_type() == torch::kInt64 &&
                           timer->numel() == AscendTimer::TOTAL_BUFFER_SIZE), "Invalid HT A4 timer buffer");

    // One E8M0 scale byte per 32 logical K values. Scale pairs may be viewed as int16.
    constexpr int64_t up = 5120 * 4608;
    constexpr int64_t down = 2304 * 5120;
    constexpr std::array<int64_t, 8> bytes{48 * up / 2, 48 * up / 32, 48 * down / 2, 48 * down / 32,
                                           up, up / 32, down, down / 32};
    TORCH_CHECK(weights.size() == bytes.size(), "Expected four HT A4 weight and scale pairs");
    for (size_t i = 0; i < bytes.size(); ++i) {
        TORCH_CHECK(valid(weights[i]) && weights[i].numel() * weights[i].element_size() == bytes[i],
                    "Invalid HT A4 packed weight or scale at index ", i);
    }
    auto ptr = [](const torch::Tensor& tensor) { return reinterpret_cast<uint64_t>(tensor.data_ptr()); };
    const HtA4Args args{ptr(out), ptr(counts), ptr(weights[0]), ptr(weights[1]), ptr(weights[2]), ptr(weights[3]),
                        ptr(weights[4]), ptr(weights[5]), ptr(weights[6]), ptr(weights[7]), ptr(buffer), ptr(offsets),
                        timer ? ptr(*timer) : 0, static_cast<uint32_t>(rank), static_cast<uint32_t>(bs), clamp};
    deepep_launch_ht_a4(stream.stream(), args);

    // Only allocator-owned tensors need a stream record. The session owns buffer.
    auto record = [&](const torch::Tensor& tensor) {
        c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    };
    record(out);
    record(counts);
    record(offsets);
    for (const auto& weight : weights) record(weight);
    if (timer) record(*timer);
}

}  // namespace deepep::megamoe
