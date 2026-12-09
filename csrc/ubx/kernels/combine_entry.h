// Copyright (c) 2026, Lu Lu
#pragma once
#include <kernel_operator.h>
#include <shmem.h>
#include <ubx/kernels/combine_server_dedup_kernel.h>
#include <ubx/kernels/dispatch_server_dedup_magic.h>
#include <ubx/kernels/ep_memory_server_dedup_combine_tiling.h>

template <uint32_t Group, uint32_t Hidden, uint32_t TopK, uint32_t Experts, uint32_t UbBytes, bool WholeTable,
          bool RemoteFirst, bool LocalHierarchy>
__aicore__ inline void CombinePut(GM_ADDR comm, GM_ADDR expert, GM_ADDR destination, GM_ADDR counts, GM_ADDR weights,
                                  GM_ADDR types, GM_ADDR relay, GM_ADDR mask, GM_ADDR output, GM_ADDR tiling,
                                  uint32_t rowLimit)
{
    const auto* args = reinterpret_cast<const __gm__ UbxDispatch::CommArgs*>(comm);
    util_set_ffts_config(args->fftsVal);
    static_assert(!LocalHierarchy || (Group == 4U && !RemoteFirst));
#ifdef DEEPEP_EP16_COMPACT_MEMBERS
    static_assert(LocalHierarchy && Hidden == DEEPEP_EP16_COMPACT_MEMBERS && TopK == 8);
    static_assert(UbxCombine::EpCombineM5WorkBytes(Hidden, TopK) >= UbxCombine::PayloadProbe::samples * 32U);
#endif
    uint32_t magic = 0U;
    if constexpr (!LocalHierarchy) {
        AscendC::TPipe pipe;
        magic = UbxDispatch::RotateDispatchServerDedupMagic(args, AscendC::GetBlockIdx(), &pipe);
    }
    const auto* td = reinterpret_cast<const volatile __gm__ UbxCombine::EpServerDedupCombineTilingData*>(tiling);
    if (td->tilingKey != Group || !UbxDispatch::LlTilingKeyValid(args->rankSize, td->tilingKey)) {
        AscendC::Trap();
        return;
    }
    const bool dedup = deep_ep::EpServerDedupEnabled(td->numMaxTokensPerRank, args->rankSize, true);
    if constexpr (LocalHierarchy) {
        // The session maps every peer for MTE before creating the EP16 handle.
        if (!dedup || args->rankSize != UbxDispatch::kLlPhysicalRanksPerHost ||
            uint32_t(args->rank) >= uint32_t(args->rankSize) ||
            (args->reserved0 && args->reserved0 != UbxDispatch::kLlPhysicalRanksPerHost)) {
            AscendC::Trap();
            return;
        }
    }
    UbxCombine::CombineMemoryServerDedupKernel<Group, UbBytes, WholeTable, RemoteFirst, LocalHierarchy> kernel;
    kernel.Init(comm, expert, destination, counts, weights, types, relay, mask, output,
                td->bs, Hidden, TopK, Experts, td->dtype, magic, dedup, rowLimit);
    kernel.Process();
}
