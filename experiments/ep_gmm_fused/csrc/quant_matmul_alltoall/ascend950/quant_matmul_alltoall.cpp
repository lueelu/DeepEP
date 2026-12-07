/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "../../runtime/shmem_group.hpp"
#include "../../tensor_validation.hpp"
#include "catccos/comm/kernel/ascend950_hierarchical_barrier.hpp"
#include "catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp"
#include "quant_matmul_alltoall_device.hpp"
#include <acl/acl.h>
#include "platform/platform_ascendc.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#ifndef EXTENSION_MODULE_NAME
#error "EXTENSION_MODULE_NAME must be provided by the EP_GMM_FUSED build"
#endif

using namespace AscendC;

namespace deepep::ep_gmm_fused {
namespace {
struct QmmaLaunchArgs {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t rank;
    uint32_t world_size;
    uint32_t ranks_per_node;
    uint32_t aic_num;
    uint32_t comm_interval;
    uint32_t tile_m;
    uint32_t lane_num;
    uint32_t epoch;
    uint32_t format;
    uint8_t* a;
    uint8_t* b;
    uint8_t* a_scale;
    uint8_t* b_scale;
    uint8_t* out;
    uint8_t* symmetric;
    void* stream;
    uint64_t ffts_address;
};

using QmmaBarrier = Catccos::Comm::Kernel::HierarchicalBarrier;
using QmmaLayout = Catccos::DGemm::Kernel::detail::QuantA2ASymLayout;

uint32_t Slots(const QmmaLaunchArgs& args)
{
    const uint32_t rounds =
        Catccos::DGemm::Kernel::detail::QuantA2ARoundCount(args.m, args.comm_interval * args.tile_m);
    return QmmaLayout::SlotCount(rounds);
}

// TX 发送缓冲区的字节数 = 槽数 × P × H × q × 2。
uint64_t TxBytes(const QmmaLaunchArgs& args)
{
    return QmmaLayout::TxBytes(Slots(args), args.world_size, args.comm_interval * args.tile_m, args.n / args.world_size,
                               sizeof(uint16_t));
}

// Y 输出区的字节数 = m × P × q × 2,即 [P*m, q] 这个 BF16 矩阵的大小。
uint64_t YBytes(const QmmaLaunchArgs& args)
{
    return QmmaLayout::YBytes(args.m, args.world_size, args.n / args.world_size, sizeof(uint16_t));
}

// ---- 把参数包交给 CatCCOS,真正启动 Kernel ----
// Config 是 quant_matmul_alltoall_device.hpp 里定义的模板配置(MXFP8 / MXFP4 / BF16 各一套)。
// 它在编译期就定好了数据类型和 tile 大小,所以这里是模板函数而不是运行时的 if-else。
// 返回值约定:0 = 成功,1 = CatCCOS 初始化参数失败,2 = 计时路径运行失败。
template <class Config>
int32_t Launch(const QmmaLaunchArgs& args)
{
    using DeviceOp = typename Config::Device;
    typename DeviceOp::Arguments kernelArgs{
        Catlass::GemmCoord{args.m, args.n, args.k},
        args.rank,
        args.world_size,
        args.ranks_per_node,
        args.aic_num,
        args.comm_interval,
        args.lane_num,
        args.epoch,
        args.a,
        args.b,
        args.a_scale,
        args.b_scale,
        args.out,
        args.symmetric,
    };
    DeviceOp operation;
    if (operation.Initialize(kernelArgs) != Catlass::Status::kSuccess) {
        return 1;
    }
    const auto stream = static_cast<aclrtStream>(args.stream);
#ifdef ENABLE_TIMER
    // CatCCOS waits for the timer data before exporting the CSV.
    return operation.Run(stream, args.aic_num, args.ffts_address) == Catlass::Status::kSuccess ? 0 : 2;
#else
    // Keep the kernel submission ordered with the barrier and output copy on this stream.
    using Kernel = typename Config::Kernel;
    const auto& params = operation.params();
    if (args.ffts_address == 0) {
        Catccos::DGemm::Device::KernelAdapter<Kernel><<<args.aic_num, nullptr, stream>>>(params, nullptr);
    } else {
        Catccos::DGemm::Device::KernelAdapter<Kernel>
            <<<args.aic_num, nullptr, stream>>>(params, args.ffts_address, nullptr);
    }
    return 0;
#endif
}

// CatCCOS owns the layout of the TX, Y, ready flags and producer tickets.
uint64_t SymmetricBytes(const QmmaLaunchArgs& args)
{
    return QmmaLayout::TotalBytes(Slots(args), args.world_size, args.m, args.comm_interval * args.tile_m,
                                  args.n / args.world_size, sizeof(uint16_t), args.aic_num);
}

// ---- 按 format 选择对应的模板配置并启动 ----
int32_t LaunchQuantMatmulAllToAll(const QmmaLaunchArgs* args)
{
    if (args->format == 0) {
        using Config = Ascend950QuantMatmulAllToAllConfigFp8<
            float8_e4m3_t, Catlass::layout::RowMajor, float8_e4m3_t, Catlass::layout::RowMajor, float8_e8m0_t,
            Catlass::layout::RowMajor, float8_e8m0_t, Catlass::layout::RowMajor, bfloat16_t, Catlass::layout::RowMajor>;
        return Launch<Config>(*args);
    }
    if (args->format == 1) {
        using Config = Ascend950QuantMatmulAllToAllConfigFp4<
            float4_e2m1x2_t, Catlass::layout::RowMajor, float4_e2m1x2_t, Catlass::layout::RowMajor, float8_e8m0_t,
            Catlass::layout::RowMajor, float8_e8m0_t, Catlass::layout::RowMajor, bfloat16_t, Catlass::layout::RowMajor>;
        return Launch<Config>(*args);
    }
    if ((args->n / args->world_size) % 256 != 0) {
        using Config = Ascend950QuantMatmulAllToAllConfigBf16N128<bfloat16_t, Catlass::layout::RowMajor, bfloat16_t,
                                                                  Catlass::layout::RowMajor, bfloat16_t,
                                                                  Catlass::layout::RowMajor>;
        return Launch<Config>(*args);
    }
    using Config =
        Ascend950QuantMatmulAllToAllConfigBf16<bfloat16_t, Catlass::layout::RowMajor, bfloat16_t,
                                               Catlass::layout::RowMajor, bfloat16_t, Catlass::layout::RowMajor>;
    return Launch<Config>(*args);
}

// ---- barrier(屏障)相关 ----
uint64_t BarrierWorkspaceBytes(uint32_t world_size, uint32_t ranks_per_node)
{
    const QmmaBarrier::Arguments args{0U, world_size, ranks_per_node, 1U};
    return QmmaBarrier::GetWorkspaceSize(args);
}

// 把一次全体 barrier 排入调用方的 NPU stream。stream 上后续任务会自然等待 barrier，
// 主机线程不在这里等待设备完成。
void LaunchHierarchicalBarrier(uint32_t rank, uint32_t world_size, uint32_t ranks_per_node, uint32_t epoch,
                               uint8_t* workspace, void* stream, uint64_t ffts_address)
{
    const QmmaBarrier::Arguments args{rank, world_size, ranks_per_node, epoch};
    const auto params = QmmaBarrier::ToUnderlyingArguments(args, workspace);

    if (ffts_address == 0) {
        Catccos::DGemm::Device::KernelAdapter<QmmaBarrier>
            <<<1, nullptr, static_cast<aclrtStream>(stream)>>>(params, nullptr);
    } else {
        Catccos::DGemm::Device::KernelAdapter<QmmaBarrier>
            <<<1, nullptr, static_cast<aclrtStream>(stream)>>>(params, ffts_address, nullptr);
    }
}

// 逻辑问题尺寸:Y = A[m, k] x B[k, n]。n 始终是完整列数。
struct ProblemShape {
    uint32_t m;
    uint32_t n;
    uint32_t k;
};

// 向上取整到 alignment 的整数倍。例:AlignUp(4097, 4096) = 8192。
uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1U) / alignment * alignment;
}

/// kernel 内 h = commInterval * L1_TILE_M(编译期 M tile),host 侧必须用同一基准,
/// 否则 rounds/TX/prodTicket 申请不足(kernel 侧 h 为 8192 而 host 按 4096 计)会越界(aclError 507015)。
uint32_t TileMFor(const ProblemShape& shape, int64_t format, int64_t epSize)
{
    if (format == 2 && (shape.n / epSize) % 256U != 0U) {
        return 256U;
    }
    return 128U;
}

QmmaLaunchArgs MakeLaunchArgs(const ProblemShape& shape, int64_t format, uint32_t commInterval,
                              const ShmemGroupConfig& config, uint32_t aicNum, const void* a, const void* b,
                              const void* aScale, const void* bScale, void* output, aclrtStream stream)
{
    return QmmaLaunchArgs{
        shape.m,
        shape.n,
        shape.k,
        config.rank,
        config.worldSize,
        config.ranksPerNode,
        aicNum,
        commInterval,
        TileMFor(shape, format, config.worldSize),
        config.lanes,
        0U,
        static_cast<uint32_t>(format),
        const_cast<uint8_t*>(static_cast<const uint8_t*>(a)),
        const_cast<uint8_t*>(static_cast<const uint8_t*>(b)),
        const_cast<uint8_t*>(static_cast<const uint8_t*>(aScale)),
        const_cast<uint8_t*>(static_cast<const uint8_t*>(bScale)),
        static_cast<uint8_t*>(output),
        nullptr,
        stream,
        config.fftsAddress,
    };
}

// The SHMEM group lock serializes workspace management and enqueueing within this process.
class QmmaWorkspace {
public:
    static QmmaWorkspace& Instance()
    {
        static QmmaWorkspace workspace;
        return workspace;
    }

    uint32_t AicNum(uint32_t worldSize) const
    {
        if (aicNum_ != 0) {
            return aicNum_;
        }
        const uint32_t aicNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        TORCH_CHECK(aicNum > 0 && aicNum <= 64 && 2U * aicNum >= worldSize, "insufficient AIC resources for QMMA");
        return aicNum;
    }

    uint8_t* EnsureWorkspace(ShmemGroup& group, const ShmemGroupConfig& config, uint64_t bytes, uint32_t aicNum)
    {
        if (symmetricMemory_ != nullptr) {
            TORCH_CHECK(bytes <= symmetricBytes_, "QMMA shape exceeds the allocated symmetric workspace");
            return symmetricMemory_;
        }
        TORCH_CHECK(bytes <= config.heapBytes, "QMMA shape exceeds heap_size");
        const uint64_t aligned = AlignUp(bytes, 4096U);
        try {
            group.RegisterCleanup([] { Instance().Release(); });
            symmetricMemory_ = static_cast<uint8_t*>(aclshmem_align(64U, aligned));
            TORCH_CHECK(symmetricMemory_ != nullptr, "QMMA symmetric allocation failed: ", aligned);
            const uint64_t barrierBytes = BarrierWorkspaceBytes(config.worldSize, config.ranksPerNode);
            barrierWorkspace_ = static_cast<uint8_t*>(aclshmem_calloc(1, barrierBytes));
            TORCH_CHECK(barrierWorkspace_ != nullptr, "QMMA barrier workspace allocation failed");
        } catch (...) {
            group.MarkFailed();
            throw;
        }
        aicNum_ = aicNum;
        symmetricBytes_ = aligned;
        return symmetricMemory_;
    }

    void RecordStream(aclrtStream stream)
    {
        // Same-stream submissions reuse the workspace after the preceding output copy.
        if (lastStream_ != nullptr && lastStream_ != stream) {
            TORCH_CHECK(aclrtSynchronizeStream(lastStream_) == ACL_SUCCESS,
                        "failed to synchronize the previous QMMA stream");
        }
        lastStream_ = stream;
    }

    void InitializeControl(const ShmemGroupConfig& config, uint64_t offset, uint64_t bytes, uint32_t epoch,
                           aclrtStream stream)
    {
        TORCH_CHECK(aclrtMemsetAsync(symmetricMemory_ + offset, bytes, 0, bytes, stream) == ACL_SUCCESS,
                    "QMMA control-area initialization failed");
        // All ranks must clear their own control region before any rank writes new ready flags.
        LaunchHierarchicalBarrier(config.rank, config.worldSize, config.ranksPerNode, epoch, barrierWorkspace_, stream,
                                  config.fftsAddress);
    }

    uint32_t NextEpoch()
    {
        TORCH_CHECK(epoch_ != std::numeric_limits<uint32_t>::max(), "QMMA epoch exhausted");
        return ++epoch_;
    }

private:
    void Release()
    {
        if (lastStream_ != nullptr) {
            TORCH_CHECK(aclrtSynchronizeStream(lastStream_) == ACL_SUCCESS,
                        "failed to synchronize the QMMA stream during finalization");
        }
        // The pinned SDK rendezvouses with all peers before releasing each allocation.
        aclshmem_free(barrierWorkspace_);
        aclshmem_free(symmetricMemory_);
        *this = QmmaWorkspace{};
    }

    uint32_t aicNum_{0};
    uint64_t symmetricBytes_{0};
    uint8_t* symmetricMemory_{nullptr};
    uint8_t* barrierWorkspace_{nullptr};
    aclrtStream lastStream_{nullptr};
    uint32_t epoch_{0};
};

// ---- 参数检查:以下函数只做检查、不碰数据,任何一项不满足就抛出带说明的异常 ----

// 把 int64 安全地转成 uint32:必须是正数,且不超过 uint32 的上限;否则报错并带上参数名。
uint32_t CheckedUint32(int64_t value, const char* name)
{
    TORCH_CHECK(value > 0 && value <= std::numeric_limits<uint32_t>::max(), name, " must fit uint32");
    return static_cast<uint32_t>(value);
}

// 推导逻辑形状并检查 CatCCOS 的分块约束，NPU 和 Meta 入口共用。
ProblemShape InferShape(const at::Tensor& a, const at::Tensor& b, int64_t format, int64_t epSize)
{
    TORCH_CHECK(format >= 0 && format <= 2, "format must be 0 (MXFP8), 1 (MXFP4), or 2 (BF16)");
    const uint32_t maxWorldSize = ShmemGroup::MaxWorldSize();
    TORCH_CHECK(epSize >= 2 && epSize <= maxWorldSize, "ep_size must be in [2, ", maxWorldSize, "]");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be two-dimensional");
    uint32_t k = CheckedUint32(a.size(1), "a width");
    uint32_t n = CheckedUint32(b.size(1), "b width");
    if (format == 1) {
        TORCH_CHECK(std::max(k, n) <= std::numeric_limits<uint32_t>::max() / 2U,
                    "unpacked MXFP4 widths must fit uint32");
        k *= 2U;
        n *= 2U;
    }
    TORCH_CHECK(b.size(0) == k, "b's first dimension must equal k");
    TORCH_CHECK(k % 32U == 0U, "k must be divisible by 32");
    const int64_t tileN = format == 2 ? 128 : 256;
    TORCH_CHECK(n % (epSize * tileN) == 0, "n/ep_size must be divisible by ", tileN);
    return {CheckedUint32(a.size(0), "m"), n, k};
}

// 张量必须落在 NPU 上,并且内存连续。
void CheckNpuTensor(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined() && tensor.device().type() == c10::DeviceType::PrivateUse1, name,
                " must be an NPU tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

// 逐项检查输入是否满足 Kernel 的要求
void CheckInputs(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                 const c10::optional<at::Tensor>& bScale, int64_t format, const ProblemShape& shape)
{
    CheckNpuTensor(a, "a");
    CheckNpuTensor(b, "b");
    TORCH_CHECK(a.device() == b.device(), "a and b must be on the same NPU");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "a and b must have the same dtype");
    if (format == 2) {  // ---- BF16 ----
        TORCH_CHECK(a.scalar_type() == at::kBFloat16, "BF16 format requires BF16 inputs");
        TORCH_CHECK(!aScale.has_value() && !bScale.has_value(), "BF16 format does not take MX scales");
    } else {  // ---- MXFP8 / MXFP4 ----
        TORCH_CHECK(a.element_size() == 1, "MX inputs must use one-byte physical storage");
        TORCH_CHECK(aScale.has_value() && bScale.has_value(), "MX formats require both scales");
        CheckNpuTensor(aScale.value(), "a_scale");
        CheckNpuTensor(bScale.value(), "b_scale");
        TORCH_CHECK(aScale->device() == a.device() && bScale->device() == a.device(),
                    "scales and inputs must be on the same NPU");
        TORCH_CHECK(aScale->element_size() == 1 && bScale->element_size() == 1,
                    "MX scales must use one-byte physical storage");
        const uint32_t groups = shape.k / 32U;                  // 缩放组数
        const uint32_t paddedGroups = (groups + 1U) / 2U * 2U;  // 补齐成偶数
        TORCH_CHECK(aScale->dim() == 2 && aScale->size(0) == shape.m && aScale->size(1) == paddedGroups,
                    "a_scale must have shape [m, padded_groups]");
        TORCH_CHECK(bScale->dim() == 3 && bScale->size(0) == paddedGroups / 2 && bScale->size(1) == shape.n &&
                        bScale->size(2) == 2,
                    "b_scale must have shape [padded_groups/2, n, 2]");
    }
}

void CheckOutputShape(const at::Tensor& output, const ProblemShape& shape, int64_t epSize)
{
    TORCH_CHECK(output.scalar_type() == at::kBFloat16, "out must have BF16 dtype");
    TORCH_CHECK(output.dim() == 2 && output.size(0) == static_cast<int64_t>(shape.m) * epSize &&
                    output.size(1) == static_cast<int64_t>(shape.n) / epSize,
                "out must have shape [ep_size*m, n/ep_size]");
}

uint32_t ResolveInterval(uint32_t m, int64_t requested, uint32_t tileM)
{
    TORCH_CHECK(requested >= 0 && requested <= std::numeric_limits<uint32_t>::max() / tileM,
                "comm_interval must be non-negative and fit uint32 after multiplying by tile_m");
    return requested == 0 ? std::min<uint32_t>(32, (m - 1U) / 256U + 1U) : static_cast<uint32_t>(requested);
}

at::Tensor QuantMatmulAllToAllImpl(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                                   const c10::optional<at::Tensor>& bScale, int64_t format, int64_t commInterval,
                                   int64_t epSize, const c10::optional<at::Tensor>& outputOptional,
                                   const c10::optional<int64_t>& lanes)
{
    const ProblemShape shape = InferShape(a, b, format, epSize);
    CheckInputs(a, b, aScale, bScale, format, shape);
    const c10::OptionalDeviceGuard guard(a.device());
    auto& group = ShmemGroup::Instance();
    auto executionLock = group.Lock();
    const auto& config = group.GetConfig(a.device().index());
    TORCH_CHECK(config.worldSize == epSize, "ep_size must equal the SHMEM group's world_size");
    TORCH_CHECK(config.ranksPerNode == CATCCOS_HIERARCHICAL_GROUP_SIZE,
                "group_size differs from the QMMA compiled group size");
    TORCH_CHECK(!lanes.has_value() || *lanes == config.lanes, "lanes must equal the SHMEM group's lanes");

    const uint32_t interval = ResolveInterval(shape.m, commInterval, TileMFor(shape, format, epSize));
    at::Tensor output;
    if (outputOptional.has_value()) {
        output = *outputOptional;
        CheckNpuTensor(output, "out");
        CheckOutputShape(output, shape, epSize);
        TORCH_CHECK(output.device() == a.device(), "out must be on the input NPU");
        CheckNoOverlap(output, a, "out", "a");
        CheckNoOverlap(output, b, "out", "b");
        if (aScale.has_value()) {
            CheckNoOverlap(output, *aScale, "out", "a_scale");
            CheckNoOverlap(output, *bScale, "out", "b_scale");
        }
    } else {
        output = at::empty({static_cast<int64_t>(shape.m) * epSize, static_cast<int64_t>(shape.n) / epSize},
                           a.options().dtype(at::kBFloat16));
    }

    // Submit pending torch_npu tasks before issuing raw ACL commands on their stream.
    const auto currentStream = c10_npu::getCurrentNPUStream();
    const aclrtStream stream = currentStream.stream();
    TORCH_CHECK(stream != nullptr, "failed to acquire the current NPU stream");
    auto& workspace = QmmaWorkspace::Instance();
    const uint32_t aicNum = workspace.AicNum(config.worldSize);
    QmmaLaunchArgs args = MakeLaunchArgs(shape, format, interval, config, aicNum, a.data_ptr(), b.data_ptr(),
                                         aScale.has_value() ? aScale->data_ptr() : nullptr,
                                         bScale.has_value() ? bScale->data_ptr() : nullptr, output.data_ptr(), stream);
    const uint64_t outputOffset = TxBytes(args);
    const uint64_t outputBytes = YBytes(args);
    const uint64_t controlOffset = outputOffset + outputBytes;
    const uint64_t workspaceBytes = SymmetricBytes(args);
    args.symmetric = workspace.EnsureWorkspace(group, config, workspaceBytes, aicNum);
    args.epoch = workspace.NextEpoch();

    // Raw ACL launches do not tell the allocator which stream uses these tensors.
    c10_npu::NPUCachingAllocator::recordStream(a.storage().data_ptr(), currentStream);
    c10_npu::NPUCachingAllocator::recordStream(b.storage().data_ptr(), currentStream);
    if (aScale.has_value()) {
        c10_npu::NPUCachingAllocator::recordStream(aScale->storage().data_ptr(), currentStream);
        c10_npu::NPUCachingAllocator::recordStream(bScale->storage().data_ptr(), currentStream);
    }
    if (outputOptional.has_value()) {
        c10_npu::NPUCachingAllocator::recordStream(output.storage().data_ptr(), currentStream);
    }
    try {
        workspace.RecordStream(stream);
        workspace.InitializeControl(config, controlOffset, workspaceBytes - controlOffset, args.epoch, stream);
        const int32_t status = LaunchQuantMatmulAllToAll(&args);
        TORCH_CHECK(status == 0, "CatCCOS QMMA launch failed: ", status);
        // Notify drains each peer's PUTs before publishing its ready flag. WaitAll
        // consumes this rank's flags before the kernel exits, so only the local
        // copy needs to finish before this rank can reset its workspace.
        TORCH_CHECK(aclrtMemcpyAsync(args.out, outputBytes, args.symmetric + outputOffset, outputBytes,
                                     ACL_MEMCPY_DEVICE_TO_DEVICE, stream) == ACL_SUCCESS,
                    "failed to copy the QMMA symmetric output");
    } catch (...) {
        group.MarkFailed();
        throw;
    }
    return output;
}

// torch.ops.deep_ep_ep_gmm_fused.quant_matmul_alltoall 在 NPU 上的实际实现:
// 不传 out,由算子内部新建输出张量并返回。
at::Tensor QuantMatmulAllToAllNpu(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                                  const c10::optional<at::Tensor>& bScale, int64_t format, int64_t commInterval,
                                  int64_t epSize, const c10::optional<int64_t>& lanes)
{
    return QuantMatmulAllToAllImpl(a, b, aScale, bScale, format, commInterval, epSize, c10::nullopt, lanes);
}

// quant_matmul_alltoall_out 的 NPU 实现:调用方自己传入 out(必须是 [ep_size*m, n/ep_size] 的 BF16),
// 算子把结果写进去并原样返回,省去一次内存分配。
at::Tensor QuantMatmulAllToAllOutNpu(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                                     const c10::optional<at::Tensor>& bScale, int64_t format, int64_t commInterval,
                                     int64_t epSize, const at::Tensor& output, const c10::optional<int64_t>& lanes)
{
    return QuantMatmulAllToAllImpl(a, b, aScale, bScale, format, commInterval, epSize, output, lanes);
}

// ---- Meta 实现:只推导输出形状,不做任何计算 ----
// 当模型用 torch.compile / FakeTensor 做图优化时,框架手里没有真实数据,只会调用 Meta 实现来问
// "这个算子的输出长什么样"。这里就按公式 [ep_size*m, n/ep_size]、BF16 返回一个形状正确的张量。
at::Tensor QuantMatmulAllToAllMeta(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>&,
                                   const c10::optional<at::Tensor>&, int64_t format, int64_t, int64_t epSize,
                                   const c10::optional<int64_t>&)
{
    const ProblemShape shape = InferShape(a, b, format, epSize);
    return at::empty({static_cast<int64_t>(shape.m) * epSize, static_cast<int64_t>(shape.n) / epSize},
                     a.options().dtype(at::kBFloat16));
}

// quant_matmul_alltoall_out 的 Meta 实现:输出就是调用方传入的 out,校验形状和类型后原样返回。
at::Tensor QuantMatmulAllToAllOutMeta(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>&,
                                      const c10::optional<at::Tensor>&, int64_t format, int64_t, int64_t epSize,
                                      const at::Tensor& output, const c10::optional<int64_t>&)
{
    CheckOutputShape(output, InferShape(a, b, format, epSize), epSize);
    return output;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    // 对外算子,两个版本:不传 out(内部新建输出)/ 传入 out(写进调用方的张量)。
    m.def(
        "quant_matmul_alltoall(Tensor a, Tensor b, Tensor? a_scale, Tensor? b_scale, int format, int comm_interval, "
        "int ep_size, int? lanes=None) -> Tensor");
    m.def(
        "quant_matmul_alltoall_out(Tensor a, Tensor b, Tensor? a_scale, Tensor? b_scale, int format, int "
        "comm_interval, int ep_size, Tensor(a!) out, int? lanes=None) -> Tensor(a!)");
}

// Meta 后端:只做形状推导(不接触真实数据),供 torch.compile / FakeTensor 使用。
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("quant_matmul_alltoall", QuantMatmulAllToAllMeta);
    m.impl("quant_matmul_alltoall_out", QuantMatmulAllToAllOutMeta);
}

// PrivateUse1 后端:PyTorch 把 NPU 这类私有设备统一归为 PrivateUse1,所以 NPU 上的实现在这里注册。
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("quant_matmul_alltoall", QuantMatmulAllToAllNpu);
    m.impl("quant_matmul_alltoall_out", QuantMatmulAllToAllOutNpu);
}

}  // namespace deepep::ep_gmm_fused
