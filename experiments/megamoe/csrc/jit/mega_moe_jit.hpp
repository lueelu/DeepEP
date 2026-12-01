// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

// Runtime MegaMoE device compilation. The wheel no longer carries prebuilt
// MegaMoE device libraries: every variant is compiled through DeepJIT from the
// kernel sources bundled under deep_ep/_kernel_src, and each binary also
// publishes its SuperKernel bind record.
#pragma once

#include <cstdint>
#include <string>

namespace MegaMoeUrma {
struct Arguments;
}

namespace deepep::megamoe {

struct MteLaunchArgs;

// Called once from Python after the extension is imported. `package_root` is
// the deep_ep package directory that owns `_kernel_src`; `ascend_home` may be
// empty, in which case the active CANN installation is discovered.
void init_mega_moe_jit(const std::string& package_root, const std::string& ascend_home);

void launch_mega_moe_jit(uint32_t block_dim, uint32_t ub_bytes, void* stream, const MteLaunchArgs& args);
// Calibrates the GELU lookup factors on device; the kernel itself ships with
// the runtime-compiled MTE sources.
void launch_mega_moe_gelu_lut_jit(void* stream, uint8_t* output, uint32_t blocks);
// MTE+RoCE hierarchical backend. The caller resolves the tiling-derived variant
// because this module must not mix the two tiling headers.
void launch_mega_moe_hierarchical_jit(uint32_t block_dim, uint32_t ub_bytes, void* stream, uint32_t grouped_mode,
                                      bool early_weights, bool fuse_gate_up, uint8_t* context, uint8_t* x,
                                      uint8_t* x_scales, uint8_t* topk_ids, uint8_t* topk_weights, uint8_t* weight1,
                                      uint8_t* weight2, uint8_t* weight_scales1, uint8_t* weight_scales2,
                                      uint8_t* shared_weight1, uint8_t* shared_weight2,
                                      uint8_t* shared_weight_scales1, uint8_t* shared_weight_scales2, uint8_t* y,
                                      uint8_t* expert_token_nums, uint8_t* workspace, uint8_t* timer,
                                      const uint8_t* tiling_host, uint64_t ffts_addr);
void launch_ep32_jit(uint32_t block_dim, uint32_t ub_bytes, void* stream, const MteLaunchArgs& args,
                     bool small_batch, bool int64_ids);
void launch_mega_moe_urma_jit(uint32_t block_dim, uint32_t ub_bytes, void* stream,
                              const MegaMoeUrma::Arguments* args);

}  // namespace deepep::megamoe
