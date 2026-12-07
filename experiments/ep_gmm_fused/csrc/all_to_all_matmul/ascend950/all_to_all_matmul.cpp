// Copyright (c) 2026 Huawei Technologies Co., Ltd.

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "all_to_all_matmul_device.hpp"
#include "../../runtime/shmem_group.hpp"
#include "platform/platform_ascendc.h"

#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace deepep::ep_gmm_fused::alltoall_matmul {
namespace {
using namespace AscendC;
namespace Ring = Catccos::DGemm::Kernel::AllToAllMatmul;
using Barrier = Catccos::Comm::Kernel::HierarchicalBarrier;
using Row = Catlass::layout::RowMajor;
using Col = Catlass::layout::ColumnMajor;
using Bf16 = Ascend950Bf16AllToAllMatmulConfig<bfloat16_t, Row, bfloat16_t, Col, bfloat16_t, Row>;
template <uint32_t TileK, uint32_t ScaleFactor>
using MxFp8 = Ascend950MxFp8AllToAllMatmulConfig<float8_e4m3_t, Row, float8_e4m3_t, Col, float8_e8m0_t, Row,
                                                 float8_e8m0_t, Col, bfloat16_t, Row, TileK, ScaleFactor>;
constexpr uint32_t kGroupSize = CATCCOS_MXFP8_ALLTOALL_GROUP_SIZE;

struct Geometry {
    uint32_t m, n, k, world, window, slots;
    bool quantized;
    Ring::Layout layout;
    uint64_t barrierOffset, bytes;
};

Geometry GeometryFor(at::IntArrayRef values)
{
    TORCH_CHECK(values.size() == 7, "expected [M,N,K,world_size,window_rows,ring_slots,quantized]");
    for (size_t i = 0; i < 6; ++i) {
        TORCH_CHECK(values[i] > 0 && values[i] <= UINT32_MAX, "configuration exceeds positive uint32 range");
    }
    TORCH_CHECK(values[6] == 0 || values[6] == 1, "quantized must be 0 or 1");
    Geometry g{static_cast<uint32_t>(values[0]),
               static_cast<uint32_t>(values[1]),
               static_cast<uint32_t>(values[2]),
               static_cast<uint32_t>(values[3]),
               static_cast<uint32_t>(values[4]),
               static_cast<uint32_t>(values[5]),
               values[6] != 0,
               {},
               0,
               0};
    TORCH_CHECK(g.world >= 2 && g.world <= 32 && g.m <= UINT32_MAX / g.world && g.k % g.world == 0,
                "invalid world_size, M*world_size or K/world_size");
    const bool valid = g.quantized ? Ring::MakeLayout<true>(g.m * g.world, g.n, g.k / g.world, g.world, g.window,
                                                            g.layout, kGroupSize, g.slots)
                                   : Ring::MakeLayout<false>(g.m * g.world, g.n, g.k / g.world, g.world, g.window,
                                                             g.layout, kGroupSize, g.slots);
    TORCH_CHECK(valid, "unsupported AllToAll MatMul shape, group size, window or ring slots");
    g.barrierOffset = Ring::AlignUp(g.layout.symmetricBytes, Ring::ALIGNMENT);
    g.bytes = g.barrierOffset + Barrier::GetWorkspaceSize({0, g.world, kGroupSize, 0});
    TORCH_CHECK(g.bytes <= INT64_MAX && g.layout.heapBytes <= INT64_MAX, "workspace exceeds int64 range");
    return g;
}

std::vector<int64_t> Workspace(at::IntArrayRef values)
{
    const auto g = GeometryFor(values);
    return {static_cast<int64_t>(g.bytes), static_cast<int64_t>(g.layout.heapBytes), kGroupSize};
}

void Synchronize(const c10_npu::NPUStream& stream)
{
    // Drain torch_npu's host task queue before waiting on the ACL stream.
    TORCH_CHECK(aclrtSynchronizeStream(stream.stream()) == ACL_SUCCESS, "AllToAll MatMul stream wait failed");
}

struct AllToAllWorkspace {
    Geometry geometry{};
    uint8_t* memory = nullptr;
    uint32_t cores = 0, baseTicket = 0, epoch = 0;
    std::optional<c10_npu::NPUStream> lastStream;

    static AllToAllWorkspace& Instance()
    {
        static AllToAllWorkspace workspace;
        return workspace;
    }

    void Ensure(ShmemGroup& group, const ShmemGroupConfig& config, const Geometry& requested)
    {
        if (memory != nullptr) {
            TORCH_CHECK(requested.m == geometry.m && requested.n == geometry.n && requested.k == geometry.k &&
                            requested.quantized == geometry.quantized && requested.window == geometry.window &&
                            requested.slots == geometry.slots,
                        "AllToAll MatMul geometry changed; recreate the SHMEM group collectively");
            return;
        }
        TORCH_CHECK(requested.bytes <= config.heapBytes, "AllToAll MatMul workspace exceeds heap_size");
        auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        TORCH_CHECK(platform != nullptr, "Ascend platform is unavailable");
        cores = static_cast<uint32_t>(platform->GetCoreNumAic());
        TORCH_CHECK(cores > 0 && cores <= Ring::MAX_AIC_COUNT && 2 * cores >= requested.world + 1 &&
                        platform->GetCoreNumAiv() >= static_cast<int>(requested.world + 1),
                    "insufficient AIC/AIV resources");
        group.RegisterCleanup([] { Instance().Release(); });
        try {
            memory = static_cast<uint8_t*>(aclshmem_align(Ring::ALIGNMENT, requested.bytes));
            TORCH_CHECK(memory != nullptr, "AllToAll MatMul symmetric allocation failed");
            TORCH_CHECK(aclrtMemset(memory, requested.bytes, 0, requested.bytes) == ACL_SUCCESS,
                        "AllToAll MatMul workspace initialization failed");
            // Clear every rank before any peer can publish a window or barrier signal.
            TORCH_CHECK(aclshmem_barrier(ACLSHMEM_TEAM_WORLD) == ACLSHMEM_SUCCESS,
                        "AllToAll MatMul initialization barrier failed");
            geometry = requested;
        } catch (...) {
            group.MarkFailed();
            throw;
        }
    }

    void Release()
    {
        if (lastStream) Synchronize(*lastStream);
        aclshmem_free(memory);
        *this = AllToAllWorkspace{};
    }
};

struct InputShape {
    int64_t m, n, k, world;
    bool quantized;
};

InputShape CheckInputs(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                       const c10::optional<at::Tensor>& bScale, bool npu)
{
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "expected a[world*M,localK] and b[N,K]");
    TORCH_CHECK(a.size(0) > 0 && a.size(1) > 0 && b.size(0) > 0 && b.size(1) > 0, "empty inputs are unsupported");
    TORCH_CHECK(b.size(1) % a.size(1) == 0, "B's K must be divisible by A's localK");
    const auto world = b.size(1) / a.size(1);
    TORCH_CHECK(world >= 2 && world <= 32 && a.size(0) % world == 0, "invalid AllToAll input partition");
    const bool quantized = a.scalar_type() == at::ScalarType::Float8_e4m3fn;
    TORCH_CHECK(quantized || a.scalar_type() == at::kBFloat16, "A must be BF16 or FP8 E4M3");
    TORCH_CHECK(b.scalar_type() == a.scalar_type(), "A and B must have the same dtype");
    TORCH_CHECK(b.size(0) % 16 == 0, "N must be divisible by 16");
    TORCH_CHECK(aScale.has_value() == quantized && bScale.has_value() == quantized,
                "MXFP8 requires both scale tensors; BF16 takes neither");
    std::vector<at::Tensor> inputs{a, b};
    if (quantized) {
        TORCH_CHECK(a.size(1) % 64 == 0, "MXFP8 localK must be divisible by 64");
        TORCH_CHECK(aScale->scalar_type() == at::ScalarType::Float8_e8m0fnu &&
                        bScale->scalar_type() == at::ScalarType::Float8_e8m0fnu,
                    "scales must use E8M0 dtype");
        TORCH_CHECK(aScale->sizes() == at::IntArrayRef({a.size(0), a.size(1) / 64, 2}), "invalid A scale shape");
        TORCH_CHECK(bScale->sizes() == at::IntArrayRef({b.size(0), b.size(1) / 64, 2}), "invalid B scale shape");
        inputs.push_back(*aScale);
        inputs.push_back(*bScale);
    }
    for (const auto& input : inputs) {
        TORCH_CHECK(input.device() == a.device() && input.is_contiguous(), "inputs must be contiguous on one device");
        TORCH_CHECK(!input.requires_grad(), "AllToAll MatMul currently supports forward execution only");
        if (npu) {
            TORCH_CHECK(input.device().type() == c10::DeviceType::PrivateUse1 &&
                            at_npu::native::get_npu_format(input) == ACL_FORMAT_ND,
                        "inputs must use NPU ND storage");
        }
    }
    return {a.size(0) / world, b.size(0), b.size(1), world, quantized};
}

template <class Config>
void Submit(const Geometry& g, uint32_t rank, uint8_t* workspace, uint32_t ticket, uint32_t epoch, uint32_t cores,
            aclrtStream stream, const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
            const c10::optional<at::Tensor>& bScale, const at::Tensor& output)
{
    using Device = typename Config::Device;
    auto ptr = [](const at::Tensor& tensor) { return static_cast<uint8_t*>(tensor.data_ptr()); };
    const Catlass::GemmCoord shape{g.m * g.world, g.n, g.k / g.world};
    const typename Device::Arguments args = [&]() -> typename Device::Arguments {
        if constexpr (std::is_same_v<Config, Bf16>) {
            return {shape, rank, g.world, g.window, ptr(a), ptr(b), ptr(output), workspace, ticket, g.slots};
        } else {
            return {shape,        rank,         g.world,     g.window,  ptr(a), ptr(b),
                    ptr(*aScale), ptr(*bScale), ptr(output), workspace, ticket, g.slots};
        }
    }();
    Device device;
    TORCH_CHECK(device.Initialize(args) == Catlass::Status::kSuccess, "AllToAll MatMul initialization failed");
    const auto params = device.params();
    const auto barrier =
        Barrier::ToUnderlyingArguments({rank, g.world, kGroupSize, epoch}, workspace + g.barrierOffset);
    const uint64_t ffts = shmemx_get_ffts_config();
    // Own Tensor handles until queued host submission; allocator recordStream
    // separately keeps the underlying storage alive until device completion.
    std::vector<at::Tensor> keepAlive{a, b, output};
    if (aScale) {
        keepAlive.push_back(*aScale);
        keepAlive.push_back(*bScale);
    }
    at_npu::native::OpCommand::RunOpApi("AllToAllMatMul", [=]() -> int {
        (void)keepAlive;
        Catccos::DGemm::Device::KernelAdapter<Barrier><<<1, nullptr, stream>>>(barrier, ffts, nullptr);
        Catccos::DGemm::Device::KernelAdapter<typename Device::Kernel>
            <<<cores, nullptr, stream>>>(params, ffts, nullptr);
        return 0;
    });
}

template <uint32_t TileK, uint32_t ScaleFactor = 4, class... Args>
void SubmitMx(const Geometry& g, Args&&... args)
{
    if ((g.k / g.world) % (TileK * ScaleFactor) == 0) {
        Submit<MxFp8<TileK, ScaleFactor>>(g, std::forward<Args>(args)...);
    } else if constexpr (ScaleFactor > 1) {
        SubmitMx<TileK, ScaleFactor - 1>(g, std::forward<Args>(args)...);
    }
}

void RunChecked(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                const c10::optional<at::Tensor>& bScale, const at::Tensor& output, const InputShape& shape,
                int64_t windowRows, int64_t ringSlots)
{
    const c10::OptionalDeviceGuard guard(a.device());
    TORCH_CHECK(output.device() == a.device() && output.scalar_type() == at::kBFloat16 && output.is_contiguous() &&
                    output.sizes() == at::IntArrayRef({shape.m, shape.n}) &&
                    at_npu::native::get_npu_format(output) == ACL_FORMAT_ND && !output.requires_grad(),
                "out must be a contiguous ND BF16 [M,N] tensor on the input NPU");
    std::vector<at::Tensor> inputs{a, b};
    if (aScale) {
        inputs.push_back(*aScale);
        inputs.push_back(*bScale);
    }
    for (const auto& input : inputs) {
        TORCH_CHECK(at::get_overlap_status(output, input) == at::MemOverlapStatus::No, "out must not alias an input");
    }
    const auto requested = GeometryFor(
        {shape.m, shape.n, shape.k, shape.world, windowRows, ringSlots, static_cast<int64_t>(shape.quantized)});
    auto& group = ShmemGroup::Instance();
    auto lock = group.Lock();
    const auto& config = group.GetConfig(a.device().index());
    TORCH_CHECK(config.worldSize == shape.world, "input world size differs from the SHMEM group");
    TORCH_CHECK(config.ranksPerNode == kGroupSize, "group_size differs from the AllToAll MatMul compiled group size");
    auto& runtime = AllToAllWorkspace::Instance();
    runtime.Ensure(group, config, requested);
    const auto& g = runtime.geometry;
    TORCH_CHECK(uint64_t(runtime.baseTicket) + g.layout.windowCount <= UINT32_MAX && runtime.epoch < UINT32_MAX,
                "window ticket exhausted; recreate the group collectively");
    const auto npuStream = c10_npu::getCurrentNPUStream();
    if (runtime.lastStream && *runtime.lastStream != npuStream) Synchronize(*runtime.lastStream);
    const auto cores = runtime.cores;
    inputs.push_back(output);
    for (const auto& input : inputs) c10_npu::NPUCachingAllocator::recordStream(input.storage().data_ptr(), npuStream);
    const auto ticket = runtime.baseTicket;
    runtime.baseTicket += g.layout.windowCount;
    const auto epoch = ++runtime.epoch;
    runtime.lastStream = npuStream;
    try {
        const auto stream = npuStream.stream(false);
        if (!g.quantized) {
            Submit<Bf16>(g, config.rank, runtime.memory, ticket, epoch, cores, stream, a, b, aScale, bScale, output);
        } else if (Ring::SelectTileK(g.k / g.world) == 256) {
            SubmitMx<256>(g, config.rank, runtime.memory, ticket, epoch, cores, stream, a, b, aScale, bScale, output);
        } else if (Ring::SelectTileK(g.k / g.world) == 128) {
            SubmitMx<128>(g, config.rank, runtime.memory, ticket, epoch, cores, stream, a, b, aScale, bScale, output);
        } else {
            SubmitMx<64>(g, config.rank, runtime.memory, ticket, epoch, cores, stream, a, b, aScale, bScale, output);
        }
    } catch (...) {
        group.MarkFailed();
        throw;
    }
}

at::Tensor RunOut(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                  const c10::optional<at::Tensor>& bScale, const at::Tensor& output, int64_t windowRows,
                  int64_t ringSlots)
{
    RunChecked(a, b, aScale, bScale, output, CheckInputs(a, b, aScale, bScale, true), windowRows, ringSlots);
    return output;
}

at::Tensor Run(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
               const c10::optional<at::Tensor>& bScale, int64_t windowRows, int64_t ringSlots)
{
    const auto shape = CheckInputs(a, b, aScale, bScale, true);
    const c10::OptionalDeviceGuard guard(a.device());
    auto output =
        at_npu::native::empty_with_format({shape.m, shape.n}, a.options().dtype(at::kBFloat16), ACL_FORMAT_ND);
    RunChecked(a, b, aScale, bScale, output, shape, windowRows, ringSlots);
    return output;
}

at::Tensor Meta(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                const c10::optional<at::Tensor>& bScale, int64_t windowRows, int64_t ringSlots)
{
    const auto shape = CheckInputs(a, b, aScale, bScale, false);
    GeometryFor({shape.m, shape.n, shape.k, shape.world, windowRows, ringSlots, static_cast<int64_t>(shape.quantized)});
    return at::empty({shape.m, shape.n}, a.options().dtype(at::kBFloat16));
}

at::Tensor MetaOut(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                   const c10::optional<at::Tensor>& bScale, const at::Tensor& output, int64_t windowRows,
                   int64_t ringSlots)
{
    const auto shape = CheckInputs(a, b, aScale, bScale, false);
    GeometryFor({shape.m, shape.n, shape.k, shape.world, windowRows, ringSlots, static_cast<int64_t>(shape.quantized)});
    TORCH_CHECK(output.device() == a.device() && output.scalar_type() == at::kBFloat16 && output.is_contiguous() &&
                    output.sizes() == at::IntArrayRef({shape.m, shape.n}),
                "invalid out shape, dtype or device");
    return output;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("_alltoall_matmul_workspace(int[] config) -> int[]", &Workspace);
    m.def(
        "alltoall_matmul(Tensor a, Tensor b, Tensor? a_scale=None, Tensor? b_scale=None, "
        "int window_rows=512, int ring_slots=4) -> Tensor");
    m.def(
        "alltoall_matmul_out(Tensor a, Tensor b, Tensor? a_scale, Tensor? b_scale, Tensor(a!) out, "
        "int window_rows=512, int ring_slots=4) -> Tensor(a!)");
}
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("alltoall_matmul", &Run);
    m.impl("alltoall_matmul_out", &RunOut);
}
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("alltoall_matmul", &Meta);
    m.impl("alltoall_matmul_out", &MetaOut);
}
}  // namespace deepep::ep_gmm_fused::alltoall_matmul
