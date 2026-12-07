// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

// Runtime MegaMoE URMA device compilation via DeepJIT. MTE and BF16 training
// retain their AOT Bisheng kernel library; only URMA variants are compiled on
// demand and cached on disk/memory by DeepJIT.
#pragma once

#include <cstdint>
#include <string>

namespace MegaMoeUrma {
struct Config;
struct Arguments;
}  // namespace MegaMoeUrma

namespace deepep::megamoe {

void init_mega_moe_jit(const std::string& package_root, const std::string& ascend_home = "");

void warmup_mega_moe_urma_jit(const MegaMoeUrma::Config& config, bool shared);

void launch_mega_moe_urma_jit(uint32_t block_dim, uint32_t ub_bytes, void* stream,
                              const MegaMoeUrma::Arguments* args);

}  // namespace deepep::megamoe
