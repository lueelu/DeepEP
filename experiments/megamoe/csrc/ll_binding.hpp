// EP64 A8W4 with pre-registered HCCL windows and CTP return queues.
#pragma once

#include <array>
#include <cmath>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe_ht/launch.hpp"
#include "ll_transport/transport.hpp"

namespace deepep::megamoe {

inline void ll_a8_forward(const LlTransport& t, int64_t bs, const std::vector<torch::Tensor>& weights,
                         const torch::Tensor& out, const torch::Tensor& counts,
                         const c10::optional<torch::Tensor>& timer, float clamp, bool native_a4)
{
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto device = stream.unwrap().device();
    auto valid = [&](const torch::Tensor& x) {
        return x.defined() && x.device() == device && x.is_contiguous();
    };
    TORCH_CHECK(bs > 0 && bs <= 1024 && std::isfinite(clamp) && clamp > 0, "Invalid LL batch or clamp");
    TORCH_CHECK(valid(counts) && counts.scalar_type() == torch::kInt32 &&
                    (counts.numel() == 6 || counts.numel() == 7),
                "EP64 LL expects six or seven local int32 expert counts");
    const auto local = counts.numel();
    TORCH_CHECK(t.rank < 64 && t.channels() && valid(t.buffer) && t.buffer.scalar_type() == torch::kUInt8 &&
                    t.buffer.numel() == (local == 6 ? 478150656 : 482344960) && valid(t.offsets) && t.offsets.scalar_type() == torch::kInt64 &&
                    t.offsets.numel() == 64 && valid(t.rows) && t.rows.scalar_type() == torch::kInt32 &&
                    t.rows.numel() == 32, "Invalid EP64 LL window, rank or transport");
    TORCH_CHECK(valid(out) && out.scalar_type() == torch::kBFloat16 && out.sizes() == torch::IntArrayRef({bs, 5120}),
                "EP64 LL expects BF16 [BS,5120] output");
    TORCH_CHECK(!timer || (valid(*timer) && timer->scalar_type() == torch::kInt64 &&
                           timer->numel() == AscendTimer::TOTAL_BUFFER_SIZE), "Invalid EP64 LL timer");
    constexpr int64_t up = 5120 * 4608;
    constexpr int64_t down = 2304 * 5120;
    const std::array<int64_t, 8> bytes{local * up / 2, local * up / 32, local * down / 2, local * down / 32,
                                           up, up / 32, down, down / 32};
    TORCH_CHECK(weights.size() == bytes.size(), "Expected four packed LL weight and scale pairs");
    for (size_t i = 0; i < bytes.size(); ++i) {
        TORCH_CHECK(valid(weights[i]) && weights[i].numel() * weights[i].element_size() == bytes[i],
                    "Invalid packed LL weight or scale at index ", i);
    }
    auto ptr = [](const torch::Tensor& x) { return reinterpret_cast<uint64_t>(x.data_ptr()); };
    const HtA4Args args{ptr(out), ptr(counts), ptr(weights[0]), ptr(weights[1]), ptr(weights[2]), ptr(weights[3]),
                        ptr(weights[4]), ptr(weights[5]), ptr(weights[6]), ptr(weights[7]), ptr(t.buffer), ptr(t.offsets),
                        timer ? ptr(*timer) : 0, t.rank, static_cast<uint32_t>(bs), clamp};
    const auto global_experts = static_cast<uint32_t>(local * 64);
    if (native_a4) {
        deepep_launch_ll_a4(stream.stream(), args, t.channels(), ptr(t.rows), global_experts);
    } else {
        deepep_launch_ll_a8(stream.stream(), args, t.channels(), ptr(t.rows), global_experts);
    }
    auto record = [&](const torch::Tensor& x) {
        c10_npu::NPUCachingAllocator::recordStream(x.storage().data_ptr(), stream);
    };
    record(out);
    record(counts);
    record(t.offsets);
    record(t.rows);
    for (const auto& weight : weights) record(weight);
    if (timer) record(*timer);
}

}  // namespace deepep::megamoe
