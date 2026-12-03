# QMMA 代码整理与验证

## 1. CatCCOS 和 DeepEP 使用的 SHMEM

QMMA 的 kernel 模板来自 CatCCOS，编译时使用 DeepEP 配置的 SHMEM 头文件和设备实现，运行时调用同一份 `libshmem.so`。已安装 wheel 由 `deep_ep._native` 校验并加载随包的 SHMEM 库，核心扩展与实验扩展在同一进程使用该库。

- CatCCOS 锁定提交为 `766b9e2a0d41b3a302a5e97a81d8493bc2f91acf`，它自己的 `3rdparty/shmem` gitlink 为 `3ed85a9ce25b91a2ebfde7f2346d61106e2a91f5`。
- DeepEP 锁定 SHMEM `b41a8fa560b03ddfd9001052cd6002c6a28de809`。`SHMEM_SOURCE_PATH` 提供同提交的设备私有头，`SHMEM_ROOT` 提供 SDK 头和链接库。

两个仓库记录的 SHMEM 提交可以不同。单独构建 CatCCOS 示例时，SHMEM 由 CatCCOS 的构建配置决定。DeepEP 实际采用的设备头、主机 ABI、RoCE 后端和门铃模式必须与所链接的 SDK 匹配，CatCCOS 的 kernel 也必须与这份 SDK 兼容。构建配置和 wheel 加载校验见 [实验依赖配置](../../cmake/EpGmmFusedDependencies.cmake)、[SDK 校验](../../cmake/Dependencies.cmake)和 [native 加载](../../deep_ep/_native.py)。

## 2. 公共初始化与握手

- `init_shmem_group()` 从进程组获取 rank，复用 HCCL/Gloo 控制设备选择逻辑。root 先广播生成状态，再广播 UID 字节。UID 由核心扩展已有的 `udma_unique_id_size` 和 `udma_unique_id` 提供。
- C++ 的 [ShmemGroup](csrc/runtime/shmem_group.hpp) 统一管理通信域，处理 UID 和地址握手、UDMA/RoCE QP 配置、超时及本机路径检查。`aclshmemx_init_attr` 执行期间 UID 对象保持有效。
- Python 用 `init_shmem_group()` 和 `destroy_shmem_group()` 管理通信域。QMMA 首次执行时检查 AIC 数量、分配自己的工作区并登记清理函数。其他 Ascend950 算子可读取同一组配置，并在首次分配对称内存前登记清理函数。各 rank 按相同顺序执行这些集体操作。

## 3. 异步执行

默认 `ENABLE_TIMER=OFF` 时，主机在当前 NPU stream 上依次提交控制区清零、入口 barrier、kernel 和输出拷贝，然后返回张量。首轮的对称工作区分配是集体操作，会在主机端等待。`ENABLE_TIMER=ON` 时需等 kernel 完成，再读取计时数据并导出 CSV。

同一通信域的调用串行复用工作区。`QmmaWorkspace::RecordStream()` 记录上一次提交使用的流。同流调用按提交顺序执行。切流时，CPU 先通过 `aclrtSynchronizeStream()` 等上一条流完成，再向新流提交。算子向 torch_npu 内存分配器登记输入和 `out` 的使用流，防止张量释放后存储被提前复用。调用方仍负责跨流建立读写依赖，并维持外部分配存储的生命周期。

## 4. `FinalBarrier`

常规调用去掉末尾全局 barrier，保留清零后的入口分层 barrier。依据是锁定版 CatCCOS 的 QMMA 通信路径。

1. kernel 使用 PUT 写对端输出。`Notify` 等发往该 peer 的数据 QP 完成，再写 READY，并等信号 QP 完成。
2. 本 rank 的 `WaitAll` 等齐所有源 rank 的 READY，本 rank 的设备侧输出拷贝排在该 kernel 之后。
3. 同流的提交顺序和切流时的主机等待保证本 rank 在拷贝完成后才复用工作区。下一轮的入口 barrier 保证各 rank 清零后才接受新一轮 PUT。

销毁通信域时，主机先等待 QMMA 最后使用的 stream，再由锁定 SHMEM SDK 的 `aclshmem_free` 通过主机控制面同步并释放两块对称内存。各 rank 须按相同顺序调用算子并销毁通信域。

## 5. 输入校验

Python 从初始化配置取 EP 并转发参数。C++ 统一检查形状与对齐、格式、设备、scale、`out`、lanes 和工作区容量。Meta 和 NPU 入口共用形状推导。初始化握手和实际 SDK 调用仍检查各自的错误。

## 6. 测试代码拆分

[qmma_run.py](tests/qmma_run.py) 负责 QMMA 精度入口和拓扑，[qmma_worker.py](tests/framework/qmma_worker.py) 负责每个 rank 的初始化、调用和比对。50 条单卡形状在 [qmma_cases.py](tests/framework/qmma_cases.py)，参考实现在 [reference/qmma.py](tests/reference/qmma.py)。旧命令 `tests.run accuracy --suite qmma` 和原 manifest 可继续回放，共用 torchrun 调度与报告。

生成新 case 要显式传 `--ep-size`，回放从 manifest 读取 EP。双机启动支持 `2×4`、`2×8`、`2×16`，编译时的 `CATCCOS_HIERARCHICAL_GROUP_SIZE` 要与每节点 rank 数匹配。命令见 [测试指南](tests/README.md#quantmatmulalltoall)。

## 7. CPU 用例清理

删除了 QMMA 的两组模拟 CMake 用例 `test_qmma_build_options_and_sdk_settings` 和 `test_qmma_rejects_invalid_build_group_size`。原有用例生成、manifest 回放、拓扑和工作区边界回归移到 [test_qmma.py](tests/test_qmma.py)。

## A5 验证

- `ep_gmm_fused_C` 编译和链接通过。QMMA 的普通入口、`out` 入口以及两个已有 GMM 算子均注册了 `Meta` 和 `PrivateUse1`。
- 使用模拟的 EP8 配置，从 Python 入口调用 MXFP8、MXFP4、BF16 的普通和 `out` 版本，验证了 Meta 输出形状及 dtype。
- 82 项 CPU 回归通过。单机 EP8 和双机 `2×4`、`2×8`、`2×16` 的执行计划生成及 manifest 回放通过。

实际 NPU 执行、跨流工作区复用和跨机精度仍待设备验证。
