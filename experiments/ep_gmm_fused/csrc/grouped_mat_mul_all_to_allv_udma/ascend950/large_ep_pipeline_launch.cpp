/* Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include "large_ep_pipeline_kernel.hpp"
#if defined(DEEPEP_EP_GMM_V3)
#include "canonical_reverse_kernel.hpp"
#endif
#include "catccos/dgemm/device/kernel_adapter.hpp"
namespace deepep::ep_gmm_fused {
template <class Kernel>
static void Launch(const typename Kernel::Params& params, uint32_t blockDim, void* stream, uint64_t fftsAddress)
{
    if (fftsAddress == 0) {
        Catccos::DGemm::Device::KernelAdapter<Kernel><<<blockDim, nullptr, stream>>>(params, nullptr);
    } else {
        Catccos::DGemm::Device::KernelAdapter<Kernel><<<blockDim, nullptr, stream>>>(params, fftsAddress, nullptr);
    }
}
template <class Config>
void LaunchLargeEp(const LargeEpParams<Config>& params, uint32_t blockDim, void* stream, uint64_t fftsAddress)
{
    using Roles = LargeEpPipeline::LanePlan;
    if (Roles::MaxRemotePeers(params.base.problemShape.rankSize(), blockDim) > Roles::kUsualCursorSlots) {
        Launch<LargeEpPipeline::Kernel<Config, TilingValidation::kMaxRanks, Roles::kMaxCursorSlots>>(
            params, blockDim, stream, fftsAddress);
    } else {
        Launch<LargeEpPipeline::Kernel<Config, TilingValidation::kMaxRanks, Roles::kUsualCursorSlots>>(
            params, blockDim, stream, fftsAddress);
    }
}

template void LaunchLargeEp(const LargeEpParams<GroupedMatMulAllToAllVUdmaDefaultConfig>&, uint32_t, void*, uint64_t);
template void LaunchLargeEp(const LargeEpN128Params&, uint32_t, void*, uint64_t);
template void LaunchLargeEp(const LargeEpParams<GroupedMatMulAllToAllVUdmaM0_256N0_256Config>&, uint32_t, void*,
                            uint64_t);
#if defined(DEEPEP_EP_GMM_V3)
template <class Config>
void LaunchCanonicalReverse(const LargeEpParams<Config>& params, uint32_t blockDim, void* stream,
                            uint64_t fftsAddress)
{
    Launch<LargeEpPipeline::CanonicalReverseKernel<Config>>(params, blockDim, stream, fftsAddress);
}
template void LaunchCanonicalReverse(const LargeEpParams<GroupedMatMulAllToAllVUdmaDefaultConfig>&,
                                     uint32_t, void*, uint64_t);
template void LaunchCanonicalReverse(const LargeEpParams<GroupedMatMulAllToAllVUdmaM0_256N0_256Config>&,
                                     uint32_t, void*, uint64_t);
#endif
}  // namespace deepep::ep_gmm_fused
