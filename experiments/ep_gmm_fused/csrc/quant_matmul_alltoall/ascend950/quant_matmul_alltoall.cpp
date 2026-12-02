/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>

#include "torch_npu/csrc/core/npu/NPUStream.h"

#include "../../tensor_validation.hpp"
#include "catccos/comm/kernel/ascend950_hierarchical_barrier.hpp"
#include "catccos/dgemm/kernel/ascend950_quant_matmul_alltoall.hpp"
#include "quant_matmul_alltoall_device.hpp"
#include <acl/acl.h>
#include "platform/platform_ascendc.h"
#include "shmem.h"
#include "shmem_init.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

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

// M 方向 tile 的行数(128 或 256)。
uint32_t TileM(const QmmaLaunchArgs& args)
{
    return args.tile_m;
}

// 总轮数 = ceil(m / H)。例如 m = 1000、H = 256 时是 4 轮(前三轮各 256 行,最后一轮 232 行)。
uint32_t Rounds(const QmmaLaunchArgs& args)
{
    return Catccos::DGemm::Kernel::detail::QuantA2ARoundCount(args.m, args.comm_interval * TileM(args));
}

// 每张卡分到的列数 q。
uint32_t Q(const QmmaLaunchArgs& args)
{
    return args.n / args.world_size;
}

/// TX 采用双缓冲:kernel 只使用 min(rounds, TX_STAGES=2) 个物理槽。
// 也就是:只有 1 轮时 1 个槽就够;否则固定 2 个槽(AIC 往一个槽写的同时,AIV 搬另一个槽)。
uint32_t Slots(const QmmaLaunchArgs& args)
{
    const uint32_t rounds = Rounds(args);
    return rounds < 2U ? rounds : 2U;
}

// TX 发送缓冲区的字节数 = 槽数 × P × H × q × 2。
uint64_t TxBytes(const QmmaLaunchArgs& args)
{
    return QmmaLayout::TxBytes(Slots(args), args.world_size, args.comm_interval * TileM(args), Q(args),
                               sizeof(uint16_t));
}

// Y 输出区的字节数 = m × P × q × 2,即 [P*m, q] 这个 BF16 矩阵的大小。
uint64_t YBytes(const QmmaLaunchArgs& args)
{
    return QmmaLayout::YBytes(args.m, args.world_size, Q(args), sizeof(uint16_t));
}

// 控制区(Ready 握手区 + 生产票)的起始字节偏移 = TX 区大小 + Y 区大小。
uint64_t ControlOffset(const QmmaLaunchArgs& args)
{
    return TxBytes(args) + YBytes(args);
}

// ---- 把参数包交给 CatCCOS,真正启动 Kernel ----
// Config 是 quant_matmul_alltoall_device.hpp 里定义的模板配置(MXFP8 / MXFP4 / BF16 各一套)。
// 它在编译期就定好了数据类型和 tile 大小,所以这里是模板函数而不是运行时的 if-else。
// 返回值约定:0 = 成功,1 = CatCCOS 初始化参数失败,2 = Kernel 下发失败。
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
    return operation.Run(static_cast<aclrtStream>(args.stream), args.aic_num, args.ffts_address) ==
                   Catlass::Status::kSuccess
               ? 0
               : 2;
}

// 对称内存总字节数 = TX + Y + Ready 握手区 + 生产票。
// 公式由 CatCCOS 的 TotalBytes 提供(它内部会把 Ready 区按 64 字节对齐)。
// 这里的 h、q、slots 的算法与上面的 Rounds / Q / Slots 完全相同,只是独立再写了一遍。
// 最后一个参数 aic_num:生产票是"每个生产者核一个",所以核数越多需要的空间越大。
uint64_t SymmetricBytes(const QmmaLaunchArgs* args)
{
    const uint32_t h = args->comm_interval * TileM(*args);
    const uint32_t q = args->n / args->world_size;
    const uint32_t rounds = Catccos::DGemm::Kernel::detail::QuantA2ARoundCount(args->m, h);
    const uint32_t slots = rounds < 2U ? rounds : 2U;
    return QmmaLayout::TotalBytes(slots, args->world_size, args->m, h, q, sizeof(uint16_t), args->aic_num);
}

// Y 输出区在对称内存里的起始偏移。Kernel 跑完后,Host 从这里把结果拷到用户的 out 张量。
uint64_t OutputOffset(const QmmaLaunchArgs* args)
{
    return TxBytes(*args);
}

// 控制区在对称内存里的起始偏移。每次调用前,从这里到末尾的内容都要清零。
uint64_t ControlRegionOffset(const QmmaLaunchArgs* args)
{
    return ControlOffset(*args);
}

// 控制区的大小 = 对称内存总大小 - 控制区起始偏移。
uint64_t ControlRegionBytes(const QmmaLaunchArgs* args)
{
    return SymmetricBytes(args) - ControlOffset(*args);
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

// 启动一次全体 barrier,并阻塞 CPU 直到它完成。
int32_t LaunchHierarchicalBarrier(uint32_t rank, uint32_t world_size, uint32_t ranks_per_node, uint32_t epoch,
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
    return aclrtSynchronizeStream(static_cast<aclrtStream>(stream)) == ACL_SUCCESS ? 0 : 3;
}

constexpr uint32_t kRanksPerNode = CATCCOS_HIERARCHICAL_GROUP_SIZE;
constexpr uint32_t kMaxWorldSize = std::min(32U, 2U * kRanksPerNode);
constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kHeapAlignment = 2ULL * kMiB;
constexpr uint64_t kHeapReserve = 16ULL * kMiB;
constexpr uint32_t kDefaultTimeout = 60;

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
    if (format == 2 && epSize > 0 && (shape.n / epSize) % 256U != 0U) {
        return 256U;
    }
    return 128U;
}

QmmaLaunchArgs MakeLaunchArgs(const ProblemShape& shape, int64_t format, int64_t epSize, int64_t commInterval,
                              uint32_t rank, uint32_t lanes, uint32_t aicNum, uint32_t epoch, uint8_t* symmetric,
                              const void* a, const void* b, const void* aScale, const void* bScale, void* output,
                              aclrtStream stream, uint64_t fftsAddress)
{
    return QmmaLaunchArgs{
        shape.m,
        shape.n,
        shape.k,
        rank,
        static_cast<uint32_t>(epSize),
        kRanksPerNode,
        aicNum,
        static_cast<uint32_t>(commInterval),
        TileMFor(shape, format, epSize),
        lanes,
        epoch,
        static_cast<uint32_t>(format),
        const_cast<uint8_t*>(static_cast<const uint8_t*>(a)),
        const_cast<uint8_t*>(static_cast<const uint8_t*>(b)),
        const_cast<uint8_t*>(static_cast<const uint8_t*>(aScale)),
        const_cast<uint8_t*>(static_cast<const uint8_t*>(bScale)),
        static_cast<uint8_t*>(output),
        symmetric,
        stream,
        fftsAddress,
    };
}

QmmaLaunchArgs MakeLaunchArgs(const ProblemShape& shape, int64_t format, int64_t epSize, int64_t commInterval,
                              uint32_t rank, uint32_t lanes, uint32_t aicNum, uint32_t epoch)
{
    return MakeLaunchArgs(shape, format, epSize, commInterval, rank, lanes, aicNum, epoch, nullptr, nullptr, nullptr,
                          nullptr, nullptr, nullptr, nullptr, 0);
}

// 根据用户给的 heap_size 算出实际申请的对称堆大小
uint64_t SelectHeapBytes(uint64_t required)
{
    TORCH_CHECK(required <= std::numeric_limits<uint64_t>::max() - kHeapReserve,
                "QMMA symmetric workspace overflows heap sizing");
    const uint64_t rounded = AlignUp(required + kHeapReserve, kHeapAlignment);
    const uint64_t maxUniqueIdHeap = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    TORCH_CHECK(rounded <= maxUniqueIdHeap, "QMMA symmetric workspace exceeds the SHMEM heap range");
    return rounded;
}

// ============================================================================
// QmmaRuntime:QMMA 通信域的"大管家"(进程级单例)
// ----------------------------------------------------------------------------
// 一个进程只能有一个 SHMEM 通信域,所以这里做成单例(整个进程共用同一个对象)。它掌管:
//   - SHMEM 的初始化与销毁(Initialize / Destroy / Poison)
//   - 对称内存主工作区:首次按需申请,之后只要够大就复用(EnsureWorkspace)
//   - barrier 工作区:第一次用时申请一次,之后复用(EnsureBarrierWorkspace)
//   - 两个计数器:epoch(每次调用算子 +1)和 barrierEpoch(每次 barrier +1)
//   - 流的记录:换流时先等旧流跑完,避免两条流同时使用同一块对称内存(RecordStream)
// 所有会改状态的公开方法都先拿 mutex_,保证多线程调用时不会同时动 SHMEM。
// 一旦清理失败就调用 Poison 把整个运行时标记为"不可再用",之后必须重启分布式任务。
// ============================================================================
class QmmaRuntime {
public:
    // 获取全局唯一的实例。C++ 保证函数内的局部静态变量只会被构造一次,且线程安全。
    static QmmaRuntime& Instance()
    {
        static QmmaRuntime runtime;
        return runtime;
    }

    // SHMEM "unique ID" 的字节数。Python 侧要先问这个大小,再准备接收它的 tensor。
    static int64_t UniqueIdSize()
    {
        return static_cast<int64_t>(sizeof(aclshmemx_uniqueid_t));
    }

    // 生成一个 unique ID —— 相当于这次通信域的"入场暗号"。
    // 只有 rank 0 调用它;Python 侧再用 torch.distributed.broadcast 把暗号发给所有 rank,
    // 大家拿着同一个暗号去初始化,才能加入同一个通信域。
    // 返回值是逐字节的 int 列表:Python 不认识 aclshmemx_uniqueid_t 这个 C 结构体,只能拆成整数数组传递。
    static std::vector<int64_t> UniqueId()
    {
        aclshmemx_uniqueid_t uid{};
        TORCH_CHECK(aclshmemx_get_uniqueid(&uid) == ACLSHMEM_SUCCESS, "failed to create the QMMA SHMEM unique ID");
        std::vector<int64_t> values(sizeof(uid));  // 每个字节装成一个 int
        const auto* bytes = reinterpret_cast<const uint8_t*>(&uid);
        for (size_t i = 0; i < sizeof(uid); ++i) {
            values[i] = bytes[i];
        }
        return values;
    }

    // 初始化通信域。由 Python 的 init_qmma_group -> _initialize_qmma 调用,所有 rank 都要调。
    //   rank / worldSize   本卡编号、总卡数
    //   lanes              每对 rank 之间的队列对(QP)个数,范围 1~4
    //   minimumHeapSize    用户希望的对称堆大小(字节),实际会再补余量并对齐
    //   endpoint           "ip:port" 握手地址;用 unique ID 方式时传空串
    //   uid                rank 0 广播来的 unique ID 字节;用 endpoint 方式时传空
    // 两种握手方式二选一:uid 非空 -> 用 unique ID;否则用 endpoint。
    void Initialize(int32_t rank, int32_t worldSize, uint32_t lanes, uint64_t minimumHeapSize,
                    const std::string& endpoint, const std::vector<uint8_t>& uid)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        TORCH_CHECK(rank >= 0 && rank < worldSize && worldSize >= 2 && worldSize <= kMaxWorldSize,
                    "invalid QMMA topology");
        TORCH_CHECK(lanes >= 1 && lanes <= 4, "QMMA lanes must be in [1, 4]");
        TORCH_CHECK(minimumHeapSize > 0, "QMMA heap_size must be positive");
        TORCH_CHECK(endpoint.size() < ACLSHMEM_MAX_IP_PORT_LEN, "QMMA bootstrap endpoint is too long");
        TORCH_CHECK(endpoint.find('\0') == std::string::npos, "QMMA bootstrap endpoint contains NUL");
        TORCH_CHECK(uid.empty() || uid.size() == UniqueIdSize(), "invalid QMMA SHMEM unique ID");
        TORCH_CHECK(!uid.empty() || !endpoint.empty(), "QMMA bootstrap endpoint is empty");
        TORCH_CHECK(!initialized_ && !initializing_, "QMMA runtime is already initialized");
        TORCH_CHECK(aclshmemx_init_status() == ACLSHMEM_STATUS_NOT_INITIALIZED,
                    "another SHMEM runtime exists in this process");

        int32_t device = -1;
        TORCH_CHECK(aclrtGetDevice(&device) == ACL_SUCCESS, "cannot query the active NPU");
        const char* soc = aclrtGetSocName();
        TORCH_CHECK(soc != nullptr && std::string(soc).rfind("Ascend950", 0) == 0,
                    "QMMA is supported only on Ascend950");

        const uint32_t aicNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
        TORCH_CHECK(aicNum > 0 && aicNum <= 64 && 2U * aicNum >= static_cast<uint32_t>(worldSize),
                    "insufficient AIC resources for QMMA");

        // 记录状态,然后真正初始化 SHMEM ----
        rank_ = rank;
        worldSize_ = worldSize;
        device_ = device;
        lanes_ = lanes;
        aicNum_ = aicNum;
        heapBytes_ = SelectHeapBytes(minimumHeapSize);
        endpoint_ = endpoint;
        uid_ = uid;
        initializing_ = true;
        try {
            InitializeShmem();
            initialized_ = true;
            initializing_ = false;
        } catch (...) {
            PoisonShmem();
            throw;
        }
    }

    // 销毁通信域。
    void Destroy(aclrtStream stream)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!initialized_) {
            return;
        }
        TORCH_CHECK(!poisoned_, "QMMA cleanup previously failed; restart the distributed job");
        const aclrtStream waitStream = stream != nullptr ? stream : lastStream_;
        if (waitStream != nullptr) {
            TORCH_CHECK(aclrtSynchronizeStream(waitStream) == ACL_SUCCESS, "failed to drain the QMMA stream");
        }
        if (symmetricMemory_ != nullptr || barrierWorkspace_ != nullptr) {
            aclshmem_barrier_all();
        }
        if (barrierWorkspace_ != nullptr) {
            aclshmem_free(barrierWorkspace_);
            barrierWorkspace_ = nullptr;
        }
        if (symmetricMemory_ != nullptr) {
            aclshmem_free(symmetricMemory_);
            symmetricMemory_ = nullptr;
        }
        TORCH_CHECK(aclshmem_finalize() == ACLSHMEM_SUCCESS, "QMMA SHMEM finalization failed");
        Reset();
    }

    // 主动"投毒":把运行时标记为不可再用。Python 初始化失败时会调用,防止半初始化的状态被后续调用误用。
    void Poison()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        PoisonShmem();
    }

    // 检查张量所在的 NPU 就是初始化时用的那块(本运行时只绑定一块卡)。
    void CheckDevice(int32_t device) const
    {
        EnsureInitialized();
        TORCH_CHECK(device == device_, "QMMA tensor is not on the initialized NPU");
    }

    // 记录算子本次使用的流。如果和上一次用的不是同一条流,先同步旧流:
    // 对称内存、barrier 工作区和控制区都是跨调用复用的,不能让两条流同时碰它们。
    void RecordStream(aclrtStream stream)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        EnsureInitialized();
        if (lastStream_ != nullptr && lastStream_ != stream) {
            TORCH_CHECK(aclrtSynchronizeStream(lastStream_) == ACL_SUCCESS, "failed to drain the previous QMMA stream");
        }
        lastStream_ = stream;
    }

    // ---- 只读访问器(都要求已初始化)----
    uint32_t Rank() const  // 本卡编号
    {
        EnsureInitialized();
        return static_cast<uint32_t>(rank_);
    }

    uint32_t WorldSize() const  // 总卡数
    {
        EnsureInitialized();
        return static_cast<uint32_t>(worldSize_);
    }

    uint32_t Lanes() const  // 队列对个数
    {
        EnsureInitialized();
        return lanes_;
    }

    uint32_t AicNum() const  // AIC 核数
    {
        EnsureInitialized();
        return aicNum_;
    }

    uint64_t HeapBytes() const  // 实际申请的对称堆大小
    {
        EnsureInitialized();
        return heapBytes_;
    }

    uint64_t FftsAddress() const  // FFTS 配置表地址
    {
        EnsureInitialized();
        return fftsAddress_;
    }

    aclrtStream Stream() const  // 最近一次使用的流
    {
        EnsureInitialized();
        return lastStream_;
    }

    // 取一块至少 bytes 大小的对称内存主工作区。
    // 注意它只会"申请一次",所以 init 时的 heap_size 要按最大的形状设好。
    uint8_t* EnsureWorkspace(uint64_t bytes)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        EnsureInitialized();
        const uint64_t aligned = AlignUp(bytes, 4096U);
        if (symmetricMemory_ != nullptr) {
            TORCH_CHECK(aligned <= symmetricBytes_, "QMMA shape exceeds the allocated symmetric workspace");
            return symmetricMemory_;
        }
        TORCH_CHECK(aligned <= heapBytes_, "QMMA symmetric workspace exceeds heap_size");
        void* memory = aclshmem_align(64U, aligned);
        TORCH_CHECK(memory != nullptr, "QMMA symmetric allocation failed: ", aligned);
        symmetricMemory_ = static_cast<uint8_t*>(memory);
        symmetricBytes_ = aligned;
        return symmetricMemory_;
    }

    // 取 barrier 工作区。第一次用 aclshmem_calloc 申请(calloc 会自动清零),之后一直复用。
    uint64_t EnsureBarrierWorkspace(uint64_t barrierBytes)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        EnsureInitialized();
        TORCH_CHECK(barrierBytes > 0, "QMMA barrier workspace must be positive");
        if (barrierWorkspace_ == nullptr) {
            barrierWorkspace_ = static_cast<uint8_t*>(aclshmem_calloc(1, barrierBytes));
            TORCH_CHECK(barrierWorkspace_ != nullptr, "QMMA barrier workspace allocation failed");
            barrierBytes_ = barrierBytes;
        }
        TORCH_CHECK(barrierBytes <= barrierBytes_, "QMMA barrier workspace is too small");
        return barrierBytes_;
    }

    // 每次调用算子前的准备:清零控制区 + 全体 barrier。
    void InitializeControl(uint8_t* symmetric, uint64_t controlOffset, uint64_t controlBytes)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        EnsureInitialized();
        TORCH_CHECK(symmetric == symmetricMemory_ && controlOffset <= symmetricBytes_,
                    "QMMA control region exceeds the symmetric workspace");
        TORCH_CHECK(controlBytes <= symmetricBytes_ - controlOffset,
                    "QMMA control region size disagrees with CatCCOS layout");
        TORCH_CHECK(barrierWorkspace_ != nullptr, "QMMA barrier workspace is not allocated");
        TORCH_CHECK(aclrtMemset(symmetric + controlOffset, controlBytes, 0, controlBytes) == ACL_SUCCESS,
                    "QMMA control-area initialization failed");
        // 用新的 barrierEpoch 启动 barrier(LaunchHierarchicalBarrier 内部会同步等待它完成)。
        TORCH_CHECK(barrierEpoch_ != std::numeric_limits<uint32_t>::max(), "QMMA barrier epoch exhausted");
        const int32_t status = LaunchHierarchicalBarrier(Rank(), worldSize_, kRanksPerNode, ++barrierEpoch_,
                                                         barrierWorkspace_, lastStream_, fftsAddress_);
        TORCH_CHECK(status == 0, "QMMA initial barrier failed: ", status);
    }

    // 算子结束后的全体 barrier("出门前点到")。注意它与 Kernel 内部 Ready 握手的分工:
    //   Kernel 结尾的 WaitAll 只保证"所有对端发给本卡的数据已经到齐"。它只管自己收齐,并不知道别的 rank
    //   是否也已经跑完(慢的 rank 可能还在等第三方的数据)。
    //   这里再做一次 barrier,得到的是"集体完成边界":所有 rank 的 Kernel 都已结束,任何 rank 才从算子返回。
    //   对称工作区是跨调用复用的,有了这个边界,就不怕某个 rank 返回后马上复用或释放工作区时别的 rank 还在用。
    void FinalBarrier()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        EnsureInitialized();
        TORCH_CHECK(barrierEpoch_ != std::numeric_limits<uint32_t>::max(), "QMMA barrier epoch exhausted");
        TORCH_CHECK(LaunchHierarchicalBarrier(Rank(), WorldSize(), kRanksPerNode, ++barrierEpoch_, barrierWorkspace_,
                                              lastStream_, fftsAddress_) == 0,
                    "QMMA final barrier failed");
    }

    // 生成下一次调用的 epoch(从 1 开始递增)。
    uint32_t NextEpoch()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        EnsureInitialized();
        TORCH_CHECK(epoch_ != std::numeric_limits<uint32_t>::max(), "QMMA epoch exhausted");
        return ++epoch_;
    }

private:
    QmmaRuntime() = default;
    QmmaRuntime(const QmmaRuntime&) = delete;
    QmmaRuntime& operator=(const QmmaRuntime&) = delete;

    void EnsureInitialized() const
    {
        TORCH_CHECK(initialized_ && !poisoned_, "QMMA is not initialized; call init_qmma_group() first");
    }

    // 真正初始化 SHMEM 运行时(被 Initialize 调用)。
    void InitializeShmem()
    {
        const bool crossNode = worldSize_ > kRanksPerNode;
        TORCH_CHECK(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_UDMA, lanes_) == ACLSHMEM_SUCCESS,
                    "failed to configure QMMA UDMA QPs");
        if (crossNode) {
            TORCH_CHECK(aclshmemx_set_qp_num(ACLSHMEM_DATA_OP_ROCE, lanes_) == ACLSHMEM_SUCCESS,
                        "failed to configure QMMA RoCE QPs");
        }
        // ---- 准备初始化属性 ----
        aclshmemx_init_attr_t attributes{};
        auto mode = ACLSHMEMX_INIT_WITH_DEFAULT;
        if (!uid_.empty()) {
            // 方式一:unique ID 握手。把 Python 传来的字节还原成结构体填进属性,
            // 初始化时使用 ACLSHMEMX_INIT_WITH_UNIQUEID 模式。
            aclshmemx_uniqueid_t uniqueId{};
            std::memcpy(&uniqueId, uid_.data(), sizeof(uniqueId));
            TORCH_CHECK(aclshmemx_set_attr_uniqueid_args(rank_, worldSize_, static_cast<int64_t>(heapBytes_), &uniqueId,
                                                         &attributes) == ACLSHMEM_SUCCESS,
                        "failed to configure the QMMA SHMEM unique ID");
            mode = ACLSHMEMX_INIT_WITH_UNIQUEID;
        } else {
            // 方式二:endpoint 握手。由 set_attr(来自 shmem_init.h)把 rank / world_size / 堆大小 / "ip:port"
            // 填进属性;初始化时 rank 0 在这个地址上监听,其他 rank 连上来交换握手信息。
            aclshmemx_uniqueid_t ignored{};
            TORCH_CHECK(
                set_attr(rank_, worldSize_, heapBytes_, endpoint_.c_str(), &attributes, &ignored) == ACLSHMEM_SUCCESS,
                "failed to configure QMMA SHMEM attributes");
        }
        // ---- 传输引擎与超时 ----
        // 同机只用 UDMA;跨机 = UDMA(同机部分)+ RoCE(跨机部分),两者用位或合在一起。
        attributes.option_attr.data_op_engine_type =
            crossNode ? static_cast<data_op_engine_type_t>(ACLSHMEM_DATA_OP_UDMA | ACLSHMEM_DATA_OP_ROCE)
                      : ACLSHMEM_DATA_OP_UDMA;
        // 三个超时都设成 60 秒:依次是共享内存初始化、共享内存创建、控制面操作。
        attributes.option_attr.shm_init_timeout = kDefaultTimeout;
        attributes.option_attr.shm_create_timeout = kDefaultTimeout;
        attributes.option_attr.control_operation_timeout = kDefaultTimeout;
        attributes.runtime_config.udma_shared_jetty = ACLSHMEM_CONFIG_DISABLED;  // 关闭 UDMA 共享 jetty 选项
        runtimeStarted_ = true;  // 从这里开始 SHMEM 可能已经启动,之后若失败需要 PoisonShmem 收尾
        // ---- 真正初始化 ----
        TORCH_CHECK(aclshmemx_init_attr(mode, &attributes) == ACLSHMEM_SUCCESS, "QMMA SHMEM initialization failed");
        // 取 FFTS 配置表地址,之后每次启动 Kernel 都带上它。
        fftsAddress_ = shmemx_get_ffts_config();
        // ---- 自检:逐个确认"同机的每个 peer × 每条 lane"都建立了 UDMA 路由 ----
        // 跨机 peer 不在这里检查(它们走 RoCE)。缺路由时 CatCCOS 不会自动回退,所以必须在这里提前报错。
        for (int32_t peer = 0; peer < worldSize_; ++peer) {
            // 跳过自己,以及不在同一台机器上的 peer。
            if (peer == rank_ ||
                peer / static_cast<int32_t>(kRanksPerNode) != rank_ / static_cast<int32_t>(kRanksPerNode)) {
                continue;
            }
            for (uint32_t qp = 0; qp < lanes_; ++qp) {
                aclshmemx_net_layer_t layer{};
                const int status =
                    aclshmemx_get_qp_net_layer(ACLSHMEM_DATA_OP_UDMA, peer, static_cast<int>(qp), &layer);
                TORCH_CHECK(status == ACLSHMEM_SUCCESS, "QMMA rank ", rank_, " has no UDMA route to local peer ", peer,
                            " QP ", qp, ": ", status);
            }
        }
    }

    // 清理并标记"中毒":释放所有对称内存、结束 SHMEM、状态复位,最后把 poisoned_ 置为 true。
    // 之后实例还在,但 EnsureInitialized 会一直报错,直到进程重启。
    void PoisonShmem()
    {
        if (barrierWorkspace_ != nullptr) {
            aclshmem_free(barrierWorkspace_);
            barrierWorkspace_ = nullptr;
        }
        if (symmetricMemory_ != nullptr) {
            aclshmem_free(symmetricMemory_);
            symmetricMemory_ = nullptr;
        }
        if (runtimeStarted_) {
            // 只有真正调用过 aclshmemx_init_attr 才需要 finalize。
            aclshmem_finalize();
            runtimeStarted_ = false;
        }
        Reset();
        poisoned_ = true;
    }

    // 把所有成员变量恢复到构造时的默认值。
    void Reset()
    {
        initialized_ = false;
        initializing_ = false;
        poisoned_ = false;
        runtimeStarted_ = false;
        rank_ = -1;
        worldSize_ = 0;
        device_ = -1;
        lanes_ = 1;
        aicNum_ = 0;
        heapBytes_ = 0;
        symmetricBytes_ = 0;
        barrierBytes_ = 0;
        symmetricMemory_ = nullptr;
        barrierWorkspace_ = nullptr;
        lastStream_ = nullptr;
        fftsAddress_ = 0;
        epoch_ = 0;
        barrierEpoch_ = 0;
        endpoint_.clear();
        uid_.clear();
    }

    // ---- 成员变量 ----
    mutable std::mutex mutex_;            // 保护下面所有状态的大锁(mutable:const 方法里也要加锁)
    bool initialized_{false};             // 初始化成功
    bool initializing_{false};            // 正在初始化(用于检测重入)
    bool poisoned_{false};                // 清理失败后的标记,置位后拒绝一切操作
    bool runtimeStarted_{false};          // 已经调用过 aclshmemx_init_attr(失败收尾时要不要 finalize)
    int32_t rank_{-1};                    // 本卡编号
    int32_t worldSize_{0};                // 总卡数
    int32_t device_{-1};                  // 初始化时所在的 NPU 设备号
    uint32_t lanes_{1};                   // 队列对个数
    uint32_t aicNum_{0};                  // AIC 核数
    uint64_t heapBytes_{0};               // 实际申请的对称堆大小(含余量和对齐)
    uint64_t symmetricBytes_{0};          // 主工作区实际申请的大小
    uint64_t barrierBytes_{0};            // barrier 工作区实际申请的大小
    uint8_t* symmetricMemory_{nullptr};   // 主工作区地址(TX / Y / 控制区都在这里)
    uint8_t* barrierWorkspace_{nullptr};  // barrier 工作区地址
    aclrtStream lastStream_{nullptr};     // 最近一次算子调用使用的流
    uint64_t fftsAddress_{0};             // FFTS 配置表地址
    uint32_t epoch_{0};                   // 算子调用序号
    uint32_t barrierEpoch_{0};            // barrier 序号
    std::string endpoint_;                // "ip:port" 握手地址
    std::vector<uint8_t> uid_;            // unique ID 的原始字节
};

// ---- 参数检查:以下函数只做检查、不碰数据,任何一项不满足就抛出带说明的异常 ----

// 把 int64 安全地转成 uint32:必须是正数,且不超过 uint32 的上限;否则报错并带上参数名。
uint32_t CheckedUint32(int64_t value, const char* name)
{
    TORCH_CHECK(value > 0 && value <= std::numeric_limits<uint32_t>::max(), name, " must fit uint32");
    return static_cast<uint32_t>(value);
}

// 从输入张量的形状推出逻辑问题 (m, n, k)。
//   MXFP8 / BF16:A 是 [m, k],B 是 [k, n],张量形状就是逻辑形状。
//   MXFP4     :两个 4 位浮点打包在 1 个字节里,张量的"列数"只有逻辑上的一半,所以要乘 2 还原。
// 同时顺便检查:format 合法、ep_size 在支持范围内、a 和 b 都是二维、b 的行数等于 k。
ProblemShape InferShape(const at::Tensor& a, const at::Tensor& b, int64_t format, int64_t epSize)
{
    TORCH_CHECK(format >= 0 && format <= 2, "format must be 0 (MXFP8), 1 (MXFP4), or 2 (BF16)");
    TORCH_CHECK(epSize >= 2 && epSize <= kMaxWorldSize, "ep_size must be in [2, ", kMaxWorldSize, "]");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be two-dimensional");
    TORCH_CHECK(a.size(1) > 0 && b.size(1) > 0, "packed input widths must be positive");
    // format == 1(MXFP4)时列数要乘 2;其余格式直接用张量的列数。
    const int64_t k = format == 1 ? a.size(1) * 2 : a.size(1);
    const int64_t n = format == 1 ? b.size(1) * 2 : b.size(1);
    TORCH_CHECK(b.size(0) == k, "b's first dimension must equal k");
    return {CheckedUint32(a.size(0), "m"), CheckedUint32(n, "n"), CheckedUint32(k, "k")};
}

// 张量必须落在 NPU 上,并且内存连续。
// PrivateUse1 是 PyTorch 给"NPU 这类私有后端"分配的设备类型编号:torch_npu 就是把 NPU 注册成 PrivateUse1。
void CheckNpuTensor(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined() && tensor.device().type() == c10::DeviceType::PrivateUse1, name,
                " must be an NPU tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

// 逐项检查输入是否满足 Kernel 的要求:
//   1. a、b 在同一块 NPU 上,数据类型相同
//   2. BF16 格式:a、b 必须是 BF16,且不能传缩放系数
//   3. MX 格式  :a、b 每个元素只占 1 字节(MXFP8 本来就是 1 字节;MXFP4 是 2 个打包成 1 字节),
//                 必须同时给 a_scale 和 b_scale,并且它们与输入在同一块 NPU 上。
//                 缩放系数的形状 —— MX 规定"K 方向每 32 个连续元素共享一个缩放系数",所以一共
//                 groups = ceil(k / 32) 组,再补齐成偶数 paddedGroups:
//                   a_scale: [m, paddedGroups]          (按行排)
//                   b_scale: [paddedGroups / 2, n, 2]   (相邻两组放在最后一维)
//   4. k 是 32 的倍数(一个缩放组正好 32 个元素)
//   5. n 能被 ep_size 整除,且每卡分到的列数 q 是 tileN 的整数倍(BF16 为 128,MX 为 256),
//      这样每张卡那一块列恰好由整数个 tile 铺满,tile 不会跨 rank 边界
void CheckInputs(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                 const c10::optional<at::Tensor>& bScale, int64_t format, const ProblemShape& shape, int64_t epSize)
{
    CheckNpuTensor(a, "a");
    CheckNpuTensor(b, "b");
    TORCH_CHECK(a.device() == b.device(), "a and b must be on the same NPU");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "a and b must have the same dtype");
    if (format == 2) {  // ---- BF16 ----
        TORCH_CHECK(a.scalar_type() == at::kBFloat16, "BF16 format requires BF16 inputs");
        TORCH_CHECK(!aScale.has_value() && !bScale.has_value(), "BF16 format does not take MX scales");
    } else {  // ---- MXFP8 / MXFP4 ----
        TORCH_CHECK(a.element_size() == 1 && b.element_size() == 1, "MX inputs must use one-byte physical storage");
        TORCH_CHECK(aScale.has_value() && bScale.has_value(), "MX formats require both scales");
        CheckNpuTensor(aScale.value(), "a_scale");
        CheckNpuTensor(bScale.value(), "b_scale");
        TORCH_CHECK(aScale->device() == a.device() && bScale->device() == a.device(),
                    "scales and inputs must be on the same NPU");
        const uint32_t groups = (shape.k + 31U) / 32U;          // ceil(k / 32):缩放组数
        const uint32_t paddedGroups = (groups + 1U) / 2U * 2U;  // 补齐成偶数
        TORCH_CHECK(aScale->dim() == 2 && aScale->size(0) == shape.m && aScale->size(1) == paddedGroups,
                    "a_scale must have shape [m, padded_groups]");
        TORCH_CHECK(bScale->dim() == 3 && bScale->size(0) == paddedGroups / 2 && bScale->size(1) == shape.n &&
                        bScale->size(2) == 2,
                    "b_scale must have shape [padded_groups/2, n, 2]");
    }
    TORCH_CHECK(shape.k % 32 == 0, "k must be divisible by 32");
    const int64_t tileN = format == 2 ? 128 : 256;
    TORCH_CHECK(shape.n % epSize == 0 && (shape.n / epSize) % tileN == 0, "n/ep_size must be divisible by ", tileN);
}

// 输出张量要求:BF16、连续、与输入同一块 NPU,形状 [ep_size * m, n / ep_size]。
void CheckOutput(const at::Tensor& output, const at::Tensor& a, const ProblemShape& shape, int64_t epSize)
{
    CheckNpuTensor(output, "out");
    TORCH_CHECK(output.scalar_type() == at::kBFloat16 && output.device() == a.device(),
                "out must be contiguous BF16 on the input NPU");
    TORCH_CHECK(output.dim() == 2 && output.size(0) == static_cast<int64_t>(shape.m) * epSize &&
                    output.size(1) == static_cast<int64_t>(shape.n) / epSize,
                "out must have shape [ep_size*m, n/ep_size]");
}

// 决定本次使用的 comm_interval。
//   用户传了正数:直接用。
//   用户传 0(默认,表示"自动"):按 m 每 256 行取 1,最少 1、最多 32。
//   例:m = 1000 -> ceil(1000 / 256) = 4;m = 100000 -> 32(封顶)。
uint32_t ResolveInterval(uint32_t m, int64_t requested)
{
    TORCH_CHECK(requested >= 0 && requested <= std::numeric_limits<uint32_t>::max(),
                "comm_interval must be a non-negative uint32");
    return requested == 0 ? std::min<uint32_t>(32, std::max<uint32_t>(1, (m + 255U) / 256U))
                          : static_cast<uint32_t>(requested);
}

// 把所有与拓扑、对齐、内存容量有关的条件再查一遍:通过返回 nullptr,否则返回错误描述。
// 做成"返回字符串"而不是直接抛异常,是为了让调用方把它和其他信息拼在一起报错。
// 最后一项最关键:用精简版 MakeLaunchArgs 构造参数包,算出本次形状需要的对称内存大小,
// 再与初始化时申请的堆大小比较 —— 超了就说明用户在 init 时 heap_size 给小了。
const char* Validate(uint32_t format, const ProblemShape& shape, uint32_t worldSize, uint32_t lanes, uint32_t interval,
                     uint32_t aicNum, uint64_t heapBytes)
{
    // 基本范围:格式、rank 数、lane 数、AIC 数。
    if (format > 2 || worldSize < 2 || worldSize > kMaxWorldSize || lanes < 1 || lanes > 4 || aicNum == 0 ||
        aicNum > 64 || 2ULL * aicNum < worldSize) {
        return "invalid format, rank count, lane count, or AIC count";
    }
    // 维度与对齐:M/N/K 非零、k 是 32 的倍数、q 是 tileN 的整数倍。
    const uint32_t tileN = format == 2 ? 128U : 256U;
    if (shape.m == 0 || shape.n == 0 || shape.k == 0 || shape.k % 32 != 0 || shape.n % worldSize != 0 ||
        (shape.n / worldSize) % tileN != 0) {
        return "invalid M/N/K or N/world_size alignment";
    }
    // comm_interval 的范围:不能为 0(此时应已被 ResolveInterval 换成具体值),也不能大到与 tile_m 相乘溢出。
    const QmmaLaunchArgs args = MakeLaunchArgs(shape, format, worldSize, interval, 0, lanes, aicNum, 0);
    if (interval == 0 || interval > std::numeric_limits<uint32_t>::max() / args.tile_m) {
        return "invalid comm_interval";
    }
    // 容量:本次形状需要的对称内存不能超过堆大小。
    return SymmetricBytes(&args) <= heapBytes ? nullptr : "shape exceeds heap_size";
}

// Python 入口 _initialize_qmma 的实现。
//   device_anchor:一个空的 NPU 张量,唯一作用是"告诉 C++ 用哪块卡" —— 下面的 OptionalDeviceGuard
//                 会把当前设备切到这块卡,保证后面的 NPU 查询和初始化都发生在正确的卡上。
//   uid          :Python 侧传来的 int 列表,这里逐个检查范围(0~255)后还原成字节。
void InitializeQmma(const at::Tensor& deviceAnchor, int64_t rank, int64_t worldSize, int64_t lanes, int64_t heapSize,
                    const std::string& endpoint, const std::vector<int64_t>& uid)
{
    CheckNpuTensor(deviceAnchor, "device_anchor");
    TORCH_CHECK(worldSize >= 2 && worldSize <= kMaxWorldSize && rank >= 0 && rank < worldSize, "invalid QMMA topology");
    TORCH_CHECK(lanes >= 1 && lanes <= 4 && heapSize > 0, "invalid QMMA lanes or heap_size");
    TORCH_CHECK(uid.empty() || uid.size() == static_cast<int64_t>(QmmaRuntime::UniqueIdSize()),
                "invalid QMMA SHMEM unique ID");
    // int 列表 -> 字节数组。
    std::vector<uint8_t> bytes;
    bytes.reserve(uid.size());
    for (int64_t value : uid) {
        TORCH_CHECK(value >= 0 && value <= 255, "QMMA unique ID byte out of range");
        bytes.push_back(static_cast<uint8_t>(value));
    }
    // 把当前设备切到 anchor 所在的 NPU(guard 离开作用域时自动切回去)。
    const c10::OptionalDeviceGuard guard(deviceAnchor.device());
    QmmaRuntime::Instance().Initialize(static_cast<int32_t>(rank), static_cast<int32_t>(worldSize),
                                       static_cast<uint32_t>(lanes), static_cast<uint64_t>(heapSize), endpoint, bytes);
}

// Python 入口 _destroy_qmma 的实现:切到对应卡,取当前 NPU 流,然后销毁运行时。
void DestroyQmma(const at::Tensor& deviceAnchor)
{
    CheckNpuTensor(deviceAnchor, "device_anchor");
    const c10::OptionalDeviceGuard guard(deviceAnchor.device());
    const aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    QmmaRuntime::Instance().Destroy(stream);
}

// Python 入口 _poison_qmma 的实现:init 失败时调用,把运行时标记为不可再用。
void PoisonQmma()
{
    QmmaRuntime::Instance().Poison();
}

// ============================================================================
// 算子的核心实现:quant_matmul_alltoall 和 quant_matmul_alltoall_out 都走这里。
// outputOptional:用户给了 out 就用用户的;没给(nullopt)就在内部新建一个。
// 整体流程与文件头"四、调用一次算子的完整流程"一一对应。
// ============================================================================
at::Tensor QuantMatmulAllToAllImpl(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                                   const c10::optional<at::Tensor>& bScale, int64_t format, int64_t commInterval,
                                   int64_t epSize, const c10::optional<at::Tensor>& outputOptional)
{
    // 1. 推出逻辑形状 m / n / k,并把当前设备切到 a 所在的 NPU。
    const ProblemShape shape = InferShape(a, b, format, epSize);
    const c10::OptionalDeviceGuard guard(a.device());
    // 2. 检查所有输入。
    CheckInputs(a, b, aScale, bScale, format, shape, epSize);
    // 3. 取运行时单例,确认张量在初始化时用的那块卡上,且 ep_size 与通信域大小一致。
    QmmaRuntime& runtime = QmmaRuntime::Instance();
    runtime.CheckDevice(a.device().index());
    TORCH_CHECK(runtime.WorldSize() == epSize, "ep_size must equal the initialized QMMA world_size");

    // 4. 准备输出:没给 out 就新建 [ep_size*m, n/ep_size] 的 BF16 张量;给了就检查形状和类型。
    at::Tensor output =
        outputOptional.has_value()
            ? outputOptional.value()
            : at::empty({static_cast<int64_t>(shape.m) * epSize, static_cast<int64_t>(shape.n) / epSize},
                        a.options().dtype(at::kBFloat16));
    CheckOutput(output, a, shape, epSize);
    // 输出不能和任何输入是同一块内存(否则算子边读边写会出错)。
    TORCH_CHECK(!output.is_same(a) && !output.is_same(b), "QMMA output must not alias an input");
    if (aScale.has_value()) {
        TORCH_CHECK(!output.is_same(aScale.value()), "QMMA output must not alias a_scale");
    }
    if (bScale.has_value()) {
        TORCH_CHECK(!output.is_same(bScale.value()), "QMMA output must not alias b_scale");
    }

    // 5. 决定 comm_interval(0 = 自动),然后做拓扑、对齐、容量等校验。
    const uint32_t interval = ResolveInterval(shape.m, commInterval);
    const char* error = Validate(static_cast<uint32_t>(format), shape, runtime.WorldSize(), runtime.Lanes(), interval,
                                 runtime.AicNum(), runtime.HeapBytes());
    TORCH_CHECK(error == nullptr, "invalid QuantMatmulAllToAll configuration: ", error);

    // 6. 取当前 NPU 流;先用"指针为空"的参数包算出各区域的大小。
    const aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    TORCH_CHECK(stream != nullptr, "failed to acquire the current NPU stream");
    QmmaLaunchArgs layoutArgs =
        MakeLaunchArgs(shape, format, epSize, interval, runtime.Rank(), runtime.Lanes(), runtime.AicNum(), 0);
    const uint64_t symmetricBytes = SymmetricBytes(&layoutArgs);                              // 对称内存总大小
    const uint64_t barrierBytes = BarrierWorkspaceBytes(runtime.WorldSize(), kRanksPerNode);  // barrier 工作区大小
    // 7. 记录本次使用的流;拿到(或首次申请)主工作区和 barrier 工作区。
    runtime.RecordStream(stream);
    uint8_t* symmetric = runtime.EnsureWorkspace(symmetricBytes);
    runtime.EnsureBarrierWorkspace(barrierBytes);
    // 8. 清零控制区,并做一次全体 barrier。
    runtime.InitializeControl(symmetric, ControlRegionOffset(&layoutArgs), ControlRegionBytes(&layoutArgs));
    // 9. 组装带真实指针的参数包(epoch 用新值),然后启动 Kernel。
    QmmaLaunchArgs args = MakeLaunchArgs(
        shape, format, epSize, interval, runtime.Rank(), runtime.Lanes(), runtime.AicNum(), runtime.NextEpoch(),
        symmetric, a.data_ptr(), b.data_ptr(), aScale.has_value() ? aScale->data_ptr() : nullptr,
        bScale.has_value() ? bScale->data_ptr() : nullptr, output.data_ptr(), stream, runtime.FftsAddress());
    const int32_t status = LaunchQuantMatmulAllToAll(&args);
    TORCH_CHECK(status == 0, "CatCCOS QMMA launch failed: ", status);

    // 10. Kernel 把结果写在对称内存的 Y 区;这里把它拷贝到用户的 out 张量。
    //     拷贝异步提交到同一条流,所以会自动排在 Kernel 之后执行;最后同步等待完成。
    //     字节数 = m * n * 2:Y 是 [P*m, q],元素总数正好等于 m * n。
    const uint64_t outputOffset = OutputOffset(&layoutArgs);
    const uint64_t outputBytes = static_cast<uint64_t>(shape.m) * shape.n * sizeof(uint16_t);
    TORCH_CHECK(aclrtMemcpyAsync(output.data_ptr(), outputBytes, symmetric + outputOffset, outputBytes,
                                 ACL_MEMCPY_DEVICE_TO_DEVICE, stream) == ACL_SUCCESS,
                "failed to copy the QMMA symmetric output");
    TORCH_CHECK(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "failed to complete the QMMA output copy");
    // 11. 最后一次全体 barrier:所有 rank 都确认写完后,本次调用才算结束,对称内存才能留给下一次复用。
    runtime.FinalBarrier();
    return output;
}

// torch.ops.deep_ep_ep_gmm_fused.quant_matmul_alltoall 在 NPU 上的实际实现:
// 不传 out,由算子内部新建输出张量并返回。
at::Tensor QuantMatmulAllToAllNpu(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                                  const c10::optional<at::Tensor>& bScale, int64_t format, int64_t commInterval,
                                  int64_t epSize)
{
    return QuantMatmulAllToAllImpl(a, b, aScale, bScale, format, commInterval, epSize, c10::nullopt);
}

// quant_matmul_alltoall_out 的 NPU 实现:调用方自己传入 out(必须是 [ep_size*m, n/ep_size] 的 BF16),
// 算子把结果写进去并原样返回,省去一次内存分配。
at::Tensor QuantMatmulAllToAllOutNpu(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>& aScale,
                                     const c10::optional<at::Tensor>& bScale, int64_t format, int64_t commInterval,
                                     int64_t epSize, const at::Tensor& output)
{
    return QuantMatmulAllToAllImpl(a, b, aScale, bScale, format, commInterval, epSize, output);
}

// ---- Meta 实现:只推导输出形状,不做任何计算 ----
// 当模型用 torch.compile / FakeTensor 做图优化时,框架手里没有真实数据,只会调用 Meta 实现来问
// "这个算子的输出长什么样"。这里就按公式 [ep_size*m, n/ep_size]、BF16 返回一个形状正确的张量。
at::Tensor QuantMatmulAllToAllMeta(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>&,
                                   const c10::optional<at::Tensor>&, int64_t format, int64_t, int64_t epSize)
{
    const ProblemShape shape = InferShape(a, b, format, epSize);
    return at::empty({static_cast<int64_t>(shape.m) * epSize, static_cast<int64_t>(shape.n) / epSize},
                     a.options().dtype(at::kBFloat16));
}

// quant_matmul_alltoall_out 的 Meta 实现:输出就是调用方传入的 out,校验形状和类型后原样返回。
at::Tensor QuantMatmulAllToAllOutMeta(const at::Tensor& a, const at::Tensor& b, const c10::optional<at::Tensor>&,
                                      const c10::optional<at::Tensor>&, int64_t format, int64_t, int64_t epSize,
                                      const at::Tensor& output)
{
    const ProblemShape shape = InferShape(a, b, format, epSize);
    TORCH_CHECK(output.dim() == 2 && output.size(0) == static_cast<int64_t>(shape.m) * epSize &&
                    output.size(1) == static_cast<int64_t>(shape.n) / epSize && output.scalar_type() == at::kBFloat16,
                "out must have shape [ep_size*m, n/ep_size]");
    return output;
}

}  // namespace

// ============================================================================
// 算子注册:把上面的 C++ 函数暴露给 Python
// ----------------------------------------------------------------------------
// TORCH_LIBRARY_FRAGMENT(命名空间, m):在 torch.ops.<命名空间> 下登记算子的"签名"。
// 签名字符串里的类型写法:
//   Tensor = 张量;Tensor? = 可选张量(可以不传);int / str = 整数 / 字符串;int[] = 整数列表
//   -> () 表示没有返回值;Tensor(a!) 表示"会原地修改第 8 个参数 out"并把它返回
// 以下划线开头的 4 个是内部函数,只给 Python 侧的 init_qmma_group / destroy_qmma_group 使用。
// ============================================================================
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    // 初始化 QMMA 通信域(见 InitializeQmma)。
    m.def(
        "_initialize_qmma(Tensor device_anchor, int rank, int world_size, int lane_num, int heap_size, str endpoint, "
        "int[] uid) -> ()",
        &InitializeQmma);
    // unique ID 的字节数 / 生成一个 unique ID(只有 rank 0 调用后者)。
    m.def("_qmma_unique_id_size() -> int", &QmmaRuntime::UniqueIdSize);
    m.def("_qmma_unique_id() -> int[]", &QmmaRuntime::UniqueId);
    // 销毁通信域 / 标记为不可再用。
    m.def("_destroy_qmma(Tensor device_anchor) -> ()", &DestroyQmma);
    m.def("_poison_qmma() -> ()", &PoisonQmma);
    // 对外算子,两个版本:不传 out(内部新建输出)/ 传入 out(写进调用方的张量)。
    m.def(
        "quant_matmul_alltoall(Tensor a, Tensor b, Tensor? a_scale, Tensor? b_scale, int format, int comm_interval, "
        "int ep_size) -> Tensor");
    m.def(
        "quant_matmul_alltoall_out(Tensor a, Tensor b, Tensor? a_scale, Tensor? b_scale, int format, int "
        "comm_interval, int ep_size, Tensor(a!) out) -> Tensor(a!)");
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
