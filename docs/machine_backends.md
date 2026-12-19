# Mesh+PCIe、Mesh+Clos 与 Global Clos

一个安装包包含两个独立实现，共用 `dependencies.lock.json` 固定的 CANN SHMEM。
Mesh+Clos 保留本仓已有的 HT、LL、
实验组件和接口限制。Direct 实现包含 V1 Buffer、V2 ElasticBuffer、
MTE/UDMA、fresh/cached、FP8/BF16、permute/unpermute 以及资源接口。
各实现继续使用自己的 kernel、工作区、QP 调度和 handle，功能范围不互相推导。
Mesh+PCIe（`mesh_pcie`，当前适配 board `0x6c`）使用 Direct 的 MTE kernel，
Global Clos（`global_clos`）使用 Direct 的 UDMA kernel，不复制公共实现或 SHMEM。
Global Clos 自动 rank 调度按需建立 QP0。各 EP 规模的 XOR 映射、通道数和日志核对方法
见[通道复用设计](global_clos_qp_reuse.md)。

V1 的统一入口为 `deep_ep/buffer.py`，V2 的统一入口为
`deep_ep/buffers/elastic.py`。拓扑入口和公共实现目录如下：

```text
deep_ep/backends/
├── mesh_pcie/       # Mesh+PCIe：同机和远端映射检查，选择 MTE
├── mesh_clos/       # Mesh+Clos：域内 Full Mesh，域间 Clos
├── global_clos/     # Global Clos：选择 UDMA
└── direct/         # Mesh+PCIe 与 Global Clos 共用的接口、资源和调度实现
```

“域”表示物理互联域，不是 EP、TP 或 PP 进程组。`direct` 是内部实现名称，
表示按 EP peer 直接组织通信，不表示物理直连，也不是第四种 `machine_type`。
Mesh+PCIe 当前仍要求已适配的四卡 Mesh 产品、同机 EP 和有效的远端内存映射；
名称调整不扩大硬件支持范围。构造时选择一次后端，
后续 dispatch/combine 直接调用对应实现。Python 公开入口统一为 `deep_ep`；
V1 的 `deep_ep.buffers.legacy` 仅保留兼容导入，不存放另一份算子实现。

旧的 `ascend_deepep` 及其 `buffer`、`elastic`、`config`、`event` 等公开子模块
作为兼容入口转发到同一套实现，构造 Buffer 时仍自动选择机型。兼容映射集中在
`ascend_deepep/__init__.py`，旧子模块动态注册，访问导出对象时才加载对应实现，
不再为每个旧路径保留单独的转发文件。兼容入口不包含
另一份原生库，也不恢复已移除的参数。安装时同一 Python 环境只保留一种 DeepEP
发行包；官方 DeepEP 与本仓共享 `deep_ep` 导入名，应使用独立环境。

公开 Config 默认使用 32 AIV。Clos V1 未传 Config 时使用 `set_num_sms` 设置的
当前核数，初始值为 32；V2 fresh dispatch 的默认核数为 32，cached dispatch 和
combine 未指定核数时沿用 handle 中的核数，包括显式 64 核的 handle。
显式核数继续校验；Mesh+Clos 的调度不受这一默认值调整影响。

## 构建

继续使用本仓的[编译安装流程](build.md)，同一 Python 环境需有匹配的 Torch/torch_npu。
Mesh+Clos 和 Direct 共用一份 SHMEM SDK。
构建产物包括 `_C`、`_clos_C` 和各自的 device library；二者加载同一 SDK 的 `libshmem.so`。
`_clos_C` 和 `libdeepep_clos_kernels.so` 保留二进制名称，实际承载 Direct 的 MTE/UDMA
两条路径；源码位于 `csrc/direct/`，构建定义位于 `cmake/Direct.cmake`。
升级目录布局时应使用干净的构建暂存目录。安装会拒绝残留的旧 backend 实现，
避免将两套 Python 模块同时打进 wheel；旧机型参数仍作为输入别名接受，
识别结果、日志和新配置统一使用上表中的拓扑名称。
构建面向 Ascend950，统一使用 64-bit top-k 索引。

## 运行前检查机型

在已安装本项目的 Python 环境中，检查本机参与任务的物理卡号，例如预期全 Clos 的八卡：

```bash
python -u scripts/check_machine.py --physical-devices 0 1 2 3 4 5 6 7 \
    --expect global_clos --json machine_check.json
```

`--expect` 也可设为 `mesh_clos` 或 `mesh_pcie`，仅校验自动识别结果，不强制改变选择。
成功打印 `MACHINE_CHECK_PASSED` 并返回 0；识别失败、机型不符或各卡结果不一致返回非零。
省略 `--expect` 可先查看识别结果。报告记录识别模块的实际路径、SHA 和逐卡证据；
输出文件须不存在。无需编译或加载 native 扩展；代码尚未安装时可加
`--implementation source` 检查当前 checkout，但这不证明已安装包的版本一致。

脚本与 Buffer 共用拓扑分类逻辑，只读取 rootinfo/topo，必要时执行限时 5 秒的 DCMI
管理查询；不导入 Torch，不设置 NPU，不创建 Buffer/SHMEM 会话或分配设备内存。
卡号必须是物理 chip ID，不是 EP rank 或可见设备的逻辑编号。此检查不验证逻辑卡号映射、
链路健康或通信正确性。实际任务应使用相同代码、拓扑文件及物理设备，并通过
`buffer.machine_type` / `buffer.machine_selection` 确认最终选择。多机需每台分别检查。

## 选择后端

在调用方设置当前 NPU 后构造 Buffer。两个类均接受：

```python
buffer = deep_ep.ElasticBuffer(
    group=ep_group,
    num_max_tokens_per_rank=8192,
    hidden=6144,
    num_topk=8,
    explicitly_destroy=True,
    machine_type="auto",  # auto / mesh_clos / global_clos / mesh_pcie
)
print(buffer.machine_type, buffer.machine_selection)
```

公开 `deep_ep.Buffer` / `deep_ep.ElasticBuffer` 的通信引擎由机型决定：

| `machine_type` | 物理拓扑 | 当前通信实现 |
| --- | --- | --- |
| `auto` | 自动识别 | 应用对应拓扑规则 |
| `mesh_clos` | 域内 Full Mesh，域间 Clos | V2 使用 MTE + UDMA |
| `global_clos` | 全局 Clos 互联 | UDMA payload，MTE 元数据/本地搬运 |
| `mesh_pcie` | 域内 Full Mesh，域间 PCIe | MTE，不创建 UDMA QP/Jetty |

`auto` 读取当前物理 device 对应的 `/etc/hccl_rootinfo.json` 及其中引用的 topo 文件。
`TOPO_FILE_DESC` 按 topo 边声明解释；有 Clos 且无 NPU Mesh 的设备选择 `global_clos`。
Mesh+Clos 还需已核对的 Mesh+Clos board 规则（0x03/0x07）。完整四卡 Mesh 域与 board `0x6c`
共同选择 `mesh_pcie`；主机 NIC 的 `d2h` 声明不算 NPU Clos。
缺省文件缺失时按 DCMI board 自动选择：`0x03/0x07` 为 `mesh_clos`，
`0x46/0x48` 为 `global_clos`，`0x6c` 为 `mesh_pcie`。已有文件仍优先按拓扑判断。
板号只决定 DeepEP 后端；后续 SHMEM 根据硬件信息自动生成 RootInfo 并建链，
无需创建 `/etc/hccl_rootinfo.json`，但仍需驱动提供的 topo 文件及相应硬件查询可用。
DCMI 查询超时为 5 秒，不重试。未知 board、缺失端点、文件矛盾或
不完整拓扑报错，要求显式指定，不能仅凭“16 卡”或某一 EID 位推断机型。
`rootinfo_path="/path/to/rootinfo.json"` 可指定文件；显式文件错误不会悄悄回退。
这些信息是拓扑声明，不证明物理连接健康或带宽利用率。

现场无法自动识别且已确认机型时，可显式设置 `machine_type`。显式选择跳过
自动探测，但不修改 SHMEM 自身的拓扑初始化；依赖的驱动/SDK 仍须支持该环境。
传入 EP ProcessGroup/MPI communicator 时，构造阶段先核对全组的后端选择和探测错误，
再进入 SHMEM 初始化。保留 Mesh+Clos 的显式 rank/world_size/MPI 启动方式；没有 EP group 时
不增加框架进程组，调用方须保证全体 rank 选择一致。

后端只在构造时选择一次。全 Clos 按实际 EP group 的 rank 数工作，保留单服务器
16 卡，不加入 `rank // 8` 的分组假设。rank ID 和物理 device ID 不是同一个编号。

显式选择 Clos 的 V1 示例：

```python
config = deep_ep.Config(num_sms=32)
num_bytes = config.get_nvl_buffer_size_hint(
    6144 * 2, ep_group.size(), 8192, num_topk=8, use_fp8_dispatch=False, machine_type="global_clos",
)
buffer = deep_ep.Buffer(
    ep_group, num_nvl_bytes=num_bytes, explicitly_destroy=True,
    machine_type="global_clos",
)
```

Direct V1 和 V2 使用相同的容量计算。V1 指明 dtype 时传 dispatch 的实际行字节数，例如
FP8 用 `hidden`，BF16 用 `2 * hidden`。沿用 V1 三参数调用时，传所有操作中的最大行字节数，
例如 BF16 combine 用 `2 * hidden`。这种调用会为两种传输和可选的 top-k、scale 预留容量。
V2 的 `get_buffer_size_hint(..., machine_type=...)` 同样选择 Buffer 使用的后端。
Global Clos UDMA 的 payload 直接写最终 GM，Mesh+PCIe MTE 保留接收中转区，两者都为 BF16 combine
留出空间。容量查询在本地完成。V2 还可在构造时直接按 shape 计算。
Mesh+Clos 保留其 endpoint/MPI bootstrap；Clos 保留默认 UID 与显式 `shmem_ip_port` 方式。

## 全 Clos 超时配置

在创建 Buffer 前为各 rank 设置相同的环境变量。两个变量均接受正整数，单位为秒。

| 环境变量 | 默认值 | 等待范围 |
|---|---:|---|
| `DEEPEP_NPU_TIMEOUT_SECONDS` | DeepEP 设备轮询 10 秒，SHMEM 设备同步沿用 SDK 设置 | Dispatch/Combine completion flag、FP8 scale ready，以及 SHMEM 集合和本卡软件同步 |
| `DEEPEP_CPU_TIMEOUT_SECONDS` | 120 | Fresh Notify 后，CPU 等待映射到 Host 的接收计数 |

`Buffer` 和 `ElasticBuffer` 的初始化参数 `shmem_init_timeout_secs` 默认 600 秒，
用于 SHMEM 初始化、创建和 bootstrap 控制操作。设备同步超时由上表中的 NPU 环境变量控制。

`DEEPEP_NPU_TIMEOUT_SECONDS` 显式设置时接受 1–4294 秒，DeepEP 和 SHMEM 使用同一阈值，
各自从进入等待时开始计时。SHMEM 在首次成功初始化时锁定进程级阈值，活跃实例存在时
不接受不同的显式配置。变量未设置时，后续 SHMEM 实例继承进程中已锁定的阈值。

设备超时直接打印阶段、rank、`aiv_core_idx`、等待对象、`timeout_s` 和 `elapsed_us`，
随后触发设备异常。Ascend950 的 `elapsed_us` 由系统计数器差值除以 1000 得到。
SHMEM 同步超时通过 `SHMEM_SYNC_TIMEOUT` 打印对应 PE、核、等待阶段及信号值后触发设备异常。
CPU 超时向 stderr 打印第一个未就绪的计数槽位和耗时，随后抛出异常。

CPU 阈值适用于默认 Host polling 路径。`DEEPEP_CLOS_NOTIFY_HOST_POLL=0` 或映射不可用时，
计数回读走同步拷贝，不使用这个阈值。NPU 阈值不覆盖硬件同步指令或 SHMEM 的独立 quiet。
同步超时后，由作业管理器停止失败通信组的所有 worker，并在新进程中重建通信组和 Buffer。

## 全 Clos 精度与带宽测试

Clos 提供以下精度与带宽测试入口：

```bash
python benchmarks/clos/bench_v1_bandwidth.py --ep-size 8 --output clos_v1_ep8
python benchmarks/clos/bench_v1_bandwidth.py --ep-size 8 --aiv 16 --notify-aiv 32 --combine-aiv 8 --reduce-aiv 32 --output clos_v1_split
python benchmarks/clos/bench_v2_bandwidth.py --ep-size 8 --output clos_v2_ep8
```

每个入口默认使用 32 AIV，覆盖 BF16/FP8 × 展开/不展开共 4 组配置，每组先做精度
检查，再测 fresh dispatch、无权重和带权重 cached dispatch、无权重和带权重 combine。
`cached-dispatch` 仅发送 payload 和可选的 scale。`cached-dispatch-weighted` 复用原路由，将权重翻倍后检查接收结果。
报告按实际打包路径统计远端索引和权重字节。通道打包按每行 K 个槽位计算，稀疏发送按有效槽位计算。旧版四项采样仍可用 `--report-only` 重算。
可通过 `--aiv 20` 指定核数；`--dtypes bf16 --expand 0` 可缩小功能组合。
保留 token/hidden/top-k、路由分布、bias、多机和报告重算选项。
V1 和 V2 均可用 `--combine-aiv` 指定 Combine 通信和独立 Notify 的核数，用 `--reduce-aiv` 指定归约核数。
两者默认各自继承当前用例的 `--aiv`。两套脚本中，`--aiv` 控制 SIMT Layout 和 Dispatch 通信，`--notify-aiv` 控制首次 Notify。展开时 Permute 和 Unpermute 默认用 64 核，受设备与构建上限约束。
每次预热、profiler 采样和调用方计时前，先按配置完成 L2 清理，再在已有通信流上执行全 rank 屏障并等待完成。清理和屏障均在计时区间之外。此顺序适用于四种算子。
报表中 `num_channels` 记录首次 Notify 的逻辑通道数，`notify_aiv` 对应每个算子的实际 Notify 核数。重算旧 V1 报表时沿用采集时的核数和同步方式。
通信带宽只用 `comm_us` 作分母，`notify_us` 和 `reduce_us` 单列。V1 的 `combine_with_reduce_us`
为 Unpermute、通信和归约的耗时之和，不含 Notify。用 `--report-only` 重算旧版 V1 融合结果时，
保留 `fused_combine_us`，独立通信和归约耗时显示为 N/A。

全 Clos 的 UDMA peer 调度支持 EP512。Dispatch 和 Combine 根据通信核数自动选择每核的
远端 rank 数，跳过本 rank。每个发送核独占一个 QP，复用同一 Buffer 切换核数时无需重建连接。

| EP512 通信 AIV | 每核最多负责的远端 rank | 最后一个发送核负责的远端 rank | 发送 QP 数 |
| --- | --- | --- | --- |
| 8 | 64 | 63 | 8 |
| 16 | 64 | 63 | 8 |
| 32 | 16 | 15 | 32 |

8～30 个通信 AIV 共用 8 个发送核，32～64 个通信 AIV 使用 32 个发送核。
16 核调用仍启动 16 个 AIV，其余 8 个可承担元数据或本地拷贝工作。
初始化仅预留 P64 与 P16 的并集，每 rank 共 894 条逻辑通道，其中 64 条使用 QP0。

V2 的 `do_expand=False/True` 共享上述调度。Dispatch 的载荷仍直接写入接收张量。
V1 和 V2 的 peer UDMA 紧凑 Combine 都按 `token_capacity × min(EP, 预留 topk)` 计算回传行数。
V1 使用带 `topk_idx` 的首次 Dispatch 所返回的原始 handle，拆分后的两个 kernel 复用同一份回传偏移表。
容量查询未指定 topk 时，V2 预留 32，V1 为仅提供 rank 掩码的调用按 EP 分区保守预留。

EP512 默认在非图捕获的 fresh Dispatch 和持有完整路由计划的带权 cached Dispatch 中
按通道打包元数据。每核只加载自己负责的 Peer 的 token 列表，同一个输入块的 TopK 索引和
权重由这些 Peer 共用。Ascend950 上，表中三档核数在带权 TopK8 下均可采用 128 个 token
的双缓冲分块。TopK 较大时根据 UB 余量缩小分块。

打包只传输有效行，发送暂存区仍按每个 Peer 和通道的最大行数预留。fresh 使用本次调用
分配的临时张量，带权 cached 使用 SHMEM 尾部。EP512、每 rank 16384 个 token、H=7168、
K=8、int64 索引时，`ElasticBuffer.get_buffer_size_hint()` 给出的 BF16 和 FP8 容量
分别为每 rank 1800 MiB 和 5700 MiB。FP8 估算按最多 128 列 scale 预留。
上述容量仅统计 SHMEM。同一配置下，32 个通道的带权 fresh Dispatch 在通信流上
临时申请一块 768 MiB 的打包空间，索引占 512 MiB，权重占 256 MiB。合并分配减少了
分配次数，打包数据的总字节数不变。Handle 不持有这块临时空间。
手动指定容量时应重新核对，尤其是带权 cached 调用。

带宽测试使用 `--ep-size 512 --aiv 8 16 32` 可依次覆盖三档核数。EP512 默认 32 台、
每台 16 rank。每台 8 rank 时用 `--nnodes 64`，各节点的 `--node-rank` 为 0 到 63。
EP256 默认 16 台、每台 16 rank；每台 8 rank 时用
`--nnodes 32`，各节点的 `--node-rank` 为 0 到 31。EP32 默认两机、每机 16 rank；
每机只有 8 卡时显式设置 `--nnodes 4`。所有节点
使用相同的 `--ep-size`、`--nnodes`、`--master-addr` 和 `--run-id`，分别设置
`--node-rank`。例如两机时在 node0/node1 分别执行以下命令并替换 node-rank：

```bash
python benchmarks/clos/bench_v2_bandwidth.py --ep-size 32 --nnodes 2 --node-rank 0 \
    --master-addr <NODE0_IP> --run-id clos_v2_ep32 --output clos_v2_ep32_node0
```

两个入口共用四个辅助模块：`bandwidth_multinode.py` 负责多机协调与结果收集，
`route_workloads.py` 负责路由生成，`profiling.py` 负责采样执行，
`stage_metrics.py` 负责采样标记、profiler 解析和阶段指标统计。

V1/V2 带宽脚本在每轮预热和 profiling 调用后等待本卡 NPU 执行完成，再提交下一轮，
避免未完成输出和分配持续积压。该 Host 等待位于采样结束标记之外，不计入 kernel
带宽分母；报告通过 `sampling.host_sync_each_iteration=true` 记录此测量方式。
V1 和 V2 的上述五项操作在每轮预热、profiling（含边界保护轮次）和独立 Event 计时前，
先按配置清理 L2，再通过 `stream_barrier` 等待本卡 NPU 并对齐通信组的所有 rank，随后开始计时。
L2 清理与外层同步均在计时区间外。报告通过 `all_rank_sync_each_iteration=true` 标识
这一采样方式，旧报告仍按其原有顺序解析。
SHMEM Host barrier 内部的设备 barrier kernel 仅在采样区间之外排除，原始 profiler 仍保留它。
它减少 rank 间的启动偏差，但不保证 kernel 同时启动；不同对齐条件下的性能需区分比较。

Direct 原生实现集中在 `csrc/direct/`：`bindings/` 提供 Python 注册，`runtime/`
管理 Buffer 和 SHMEM，`ops/` 处理参数、tensor 分配和 kernel 下发，`common/`
存放 host/device 共用定义。设备实现位于 `kernels/`，按 dispatch、combine、notify、
permute、unpermute 分组。`ops/stream_allocator.h` 由 V1/V2 共用，保持分配流与
执行流的生命周期约束。dispatch/combine 中无 `_udma` 后缀的通信 kernel 使用 MTE，
带 `_udma` 后缀的 kernel 使用 UDMA；`ops/launcher.cpp` 按选定引擎下发。

## Mesh+PCIe：四卡 Mesh 与跨域 PCIe

V1 Buffer 和 V2 ElasticBuffer 均支持 `machine_type="mesh_pcie"`。自动识别或显式
指定后固定使用 MTE，无需传入引擎参数。UDMA token 调度会在初始化前集体报错；
当前适配只支持同机 EP ProcessGroup/MPI communicator。

```python
buffer = deep_ep.ElasticBuffer(
    group=ep_group,
    num_max_tokens_per_rank=8192, hidden=6144, num_topk=8,
    machine_type="mesh_pcie", explicitly_destroy=True,
)
assert buffer.transport == "mte"
```

初始化前比较组内 Linux boot ID；缺失或不同则拒绝，不用 hostname 或 rank 编号猜同机。
SHMEM 初始化后、DeepEP 算子启动前，逐 peer 查询 metadata/workspace 的 Runtime 内存范围。
地址仅非空不足以通过：映射必须覆盖整个区间，查询不支持、失败或范围不足均集体报错并
释放本次 native 资源，不回退为盲读。失败路径不执行 DeepEP 的设备 barrier。
这些检查只在构造阶段运行，fresh/cached 热路径、分核及通信同步不变。

此变更需要按原构建流程重新编译安装 native 扩展；旧库缺少查询方法会拒绝初始化。
映射存在不等于物理链路健康或已验证性能。Mesh+PCIe 域内 EP4、跨域 EP8/EP16、多组 EP4 的
NPU 精度与稳定性尚待实机验证；不能将 Mesh+Clos 环境结果视为 Mesh+PCIe 验证通过。

## Global Clos V1 和 V2 的 Notify 与通信核数

UDMA peer 路径的 fresh Dispatch 默认使用 32 个 Notify AIV 和 32 个逻辑通道。
V1 在 `get_dispatch_layout` 和 `dispatch` 分别传入 `config`，V2 在 `dispatch` 传入 `num_sms`。两版默认共用 SIMT Layout。
V2 显式启用融合 Layout/Notify 时，整个融合 kernel 使用 Notify 核数。发送 P/W/Q、visit 和 QP 分配仍按通信核数选择。

```python
recv_x, recv_topk, recv_weights, handle, event = buffer.dispatch(
    x, topk_idx=topk_idx, topk_weights=topk_weights, num_experts=256,
    num_sms=8, notify_num_sms=32, do_expand=True,
)
# handle.num_sms == 8; handle.num_channels == 32
```

`notify_num_sms=None`（省略）在 fresh UDMA peer 调用中取32，在 cached 调用中继承
handle 的 channel 数；显式0在 fresh 调用中跟随 `num_sms`，在 cached 中仍继承 handle。
非零值使用设备支持的8～64之间偶数，所有 rank 必须一致。cached 调用不能改变 channel
布局，纯同步 cached notify 跟随本次调用解析后的 `num_sms`，与逻辑 channel 数独立；
plan 如需重建则按逻辑 channel 数启动。
V1 的 cached Dispatch 通过 `config` 选择通信核数，V2 可显式传入不同的 `num_sms`，省略或传 0 时继承 `handle.num_sms`。
例如首次使用 64 个 Notify 核后，缓存调用可以只用 8 个通信核，保留原来的 64 个逻辑通道。
普通展开和非展开都支持；展开路径统一先完成 unpermute，再提交 combine。
MTE 和 token 调度要求 Notify 与 Dispatch 通信核数一致。

`combine_num_sms`、`reduce_num_sms` 独立控制 Combine 和 Reduce，V1 默认继承本次调用的 `config` 核数，V2 默认继承
`handle.num_sms`。独立 Notify 更快不代表完整 Dispatch 更快。通信
仍包含 metadata、本卡处理和 handle 构建。需要重新编译安装 Host/kernel 后验证精度。

普通展开路径的本地算子独立控核：`dispatch(..., do_expand=True, permute_num_sms=0)`
和 `combine(..., unpermute_num_sms=0)` 默认使用设备可用的全部 AIV，不继承通信核数。
非零值可指定设备支持的偶数核数（最少2核）；例如通信8核、本地重排32核可以设置
`num_sms=8, permute_num_sms=32`，combine 设置 `combine_num_sms=8, unpermute_num_sms=32`。
逻辑 channel、handle 的通信默认值及 reduce 核数不变。全核不保证双流端到端更快，
需要与计算重叠时可显式限制本地算子核数。
展开 combine 统一先生成连续 unpermute 输出，旧的私有 early-single 和 unpermute pipeline
实验开关会被拒绝。无需 Buffer 的独立接口见 [本地 permute/unpermute](api.md#独立-permute--unpermute)。
单独调用 `Buffer.permute/unpermute` 时，省略 `config` 同样使用全部设备 AIV；显式
`Config(num_aiv=...)` 仍优先。不再用 `Buffer.set_num_sms` 控制这两个本地算子的默认值。

unpermute 对零贡献行直接写正零；单贡献且无 payload 乘权时直接复制原始位模式，
保留负零、NaN payload，不再执行 FP32 转换和加零。带乘权或多贡献行仍按原路由顺序
在 FP32 中累加。独立返回的 FP32 权重值不属于 payload 乘权，不影响单贡献复制条件。

单卡独立算子回归入口，无需构造 Buffer 或初始化通信组：

```bash
python tests/clos/source/check_token_layout.py --device 0
```

检查 BF16/FP16、零/单/多贡献、乘权与独立权重输出、空分区、非对齐及跨 UB 分块的
hidden、负零/NaN 位模式，以及 fresh/cached permute 跨核数复用映射。

带宽入口 `bench_v1_bandwidth.py` 和 `bench_v2_bandwidth.py` 均支持 `--notify-aiv`（默认 32），
可用 `--aiv 8 --notify-aiv 0` 对照跟随通信核数的配置；`--expand 0 1` 验证两种布局。
每个 case 内的 fresh/cached/combine 复用同一 Buffer 和 handle，profiler 分别检查 notify
与通信的实际核数。本参数不改变采样、精度检查或已有多 case 的会话划分。

两版带宽测试在计时结束后读取最后一次 Dispatch 的打包位置。`measurement.json` 和
`summary.csv` 的 `metadata_pack_storage` 字段用 `shmem` 表示复用工作区尾部，
`tensor` 表示使用临时张量。未按通道打包时留空，各 rank 路径不同时汇总为 `mixed`。

## 生命周期

同一进程不能并存 Mesh+Clos 和 Direct SHMEM 会话。初始化/销毁使用共享锁，native 端检查
SDK 初始化状态，禁止覆盖另一后端的 QP/heap 配置。必须在整个 EP group 中按相同顺序
完成操作、`destroy()` 后再重建。handle 不能跨 Buffer 或后端复用；公共 EventHandle
可作为 Clos 的 previous_event/epilogue 依赖，等待语义和原有 stream 顺序保留。

业务代码通过 `deep_ep.Buffer` / `deep_ep.ElasticBuffer` 选择后端。
`benchmarks/clos/` 保留现有命令路径，其带宽入口通过 `deep_ep.backends.global_clos`
使用固定的 Global Clos 后端，不经过公开入口的
自动机型选择；`check_machine.py` 的检查结果不会改变这些脚本的后端。
后端专用测试也可直接导入 `deep_ep.backends.direct`。
导入、CPU 契约检查、编译成功都不等于 NPU 精度或性能验证通过。

### 中断 notify 主机等待、单边释放与重建

Direct 后端（Global Clos 的 V1/V2）提供以下故障恢复接口。

- `abort_host_wait()` 可由另一个 Python 线程调用，仅设置当前 Buffer 的原子取消标志，
  不获取通信操作锁，不执行设备同步。正在轮询映射内存的 notify 计数等待抛出
  `deep_ep.NotifyWaitAborted`；没有取消时仍按原超时规则退出。
- 可中断的是 UDMA fresh dispatch 的 mapped host-count 路径，包括融合 notify。
  cached/fixed-capacity 路径没有这段计数等待；MTE、禁用 host polling 或映射失败后的
  阻塞 `.cpu()` 回读、SDK/设备同步不在可中断范围。取消不会停止 kernel 或撤销 WQE。
- 取消标志持续有效，后续 `dispatch()` 和 `combine()` 会抛出 `deep_ep.NotifyWaitAborted`。
  `barrier()` 仍可用于设备任务能够正常结束时的集合收尾。调用方须停止提交，
  等待正在执行的 Python 调用退出，并确认设备任务能够正常结束后再进行集合销毁。
  **host 取消返回不代表设备已停止；如果某些 rank 未提交后续通信，不能直接假设
  正常销毁会成功。** 设备停止与单边释放的前提见下文。
- `reinitialize()` 在同一组所有 rank 上以相同顺序调用，使用原构造参数先销毁旧对象的
  native 资源，再返回新的同后端 Buffer。必须接收返回值；旧对象保持 destroyed，
  旧 handle、图捕获及 SHMEM-backed Tensor 不能用于新对象。新 UID 使用原初始化流程生成，
  显式 endpoint 配置也保持原值；构造时依赖的环境配置应保持不变。
- `reinitialize()` 不要求 `explicitly_destroy=True`，但保留正常销毁的同步和全员参与要求。
  正常 dispatch/combine 不获取新增的生命周期锁；上层必须先停止提交并 join 所有 host 调用，
  库不自动检测它们是否仍在执行。生命周期锁只防止销毁／重建互相并发。
  销毁失败不会开始新建；新建失败时旧对象保持已销毁。
  不支持成员替换、切换 EP group 或重置失效的设备运行时。

**设备强制停止后的限制：** `abort_host_wait()` 只中断 CPU 轮询，与上层的设备停止、
kernel 强制终止或设备 reset 不同。如果设备 kernel 在 SHMEM 同步过程中被停止，
各 rank 的 barrier 轮次和信号槽可能只完成部分更新。旧实例上的下一次设备 barrier
不具备修复这些状态的能力，可能继续等待或超时；不能把“再做一次全卡同步”作为恢复保证。

设备同步返回错误不等于通信已安全结束；即使本地任务已停止，也不能据此证明远端访问已结束。
SHMEM finalize 内部的 Host control barrier 只协调清理进度，不修复设备侧同步状态。
当旧 EP 有成员失联时，使用默认固定地址 SDK 的存活进程可调用 `buffer.abort_local()`。
故障恢复框架须先停止旧任务提交、join 所有旧 Host 调用，并在旧 SHMEM 域之外确认
本地 kernel 已停止且所有对端（含在途 DMA）都不能再访问此实例。调用线程应切回创建
Buffer 的 ACL 设备上下文，退出图捕获，并停用旧 handle、图及 SHMEM 内存视图。
已完成的 Direct dispatch 输出由 Tensor 独立持有，本地释放后仍可读取。

`abort_local()` 选择本进程内该 Buffer 的 instance ID，调用 SHMEM 单边释放。
它跳过旧域的 Buffer barrier 和集合式内存释放；成功后再次调用可直接返回。
同进程内其他 Buffer 各自持有独立的 SHMEM 实例。SHMEM abort 返回错误后，DeepEP
保留实例编号和外部大页内存，阻止集合式销毁和重建。排除本地故障后可在原对象上重试
`abort_local()`。若 SDK 已成功释放，仅重试剩余的本地内存清理。若 SDK 已移除实例
且仍报告失败，保留错误并由框架重启该进程。动态 metadata 旧 SDK
缺少单边释放接口，调用会在销毁前报错。

新一轮由框架建立可用的 process group，所有新成员共同调用 Buffer 构造函数，
获得新的堆、链路和 handle。`reinitialize()` 用于旧成员均健康的集合式重建。
若进程中还保留其他旧域实例，构造仍会校验组身份和各 rank 的可用实例编号。不要
通过忽略这些校验将替换进程接入旧域。

可在四卡环境运行多实例回归，依次释放两组 rank，并校验存活 Buffer 的 dispatch 和 combine：

```bash
python tests/clos/source/test_multi_buffer.py --api v2 --ep-size 4 --cycles 1 --abort-local
```

```python
from deep_ep import NotifyWaitAborted

# 通信线程：捕获主动取消，与原有超时异常分别处理。
try:
    result = buffer.dispatch(x, topk_idx=topk_idx, num_experts=256)
except NotifyWaitAborted:
    pass  # 通知上层停止流程；此处不代表设备工作已完成。

# 停止线程：只中断当前 Buffer 的 host 计数等待。
buffer.abort_host_wait()

# 独立的正常重建流程：所有 rank 都可用，上层已停止提交并 join 所有 host 调用，
# 已确认既有设备工作正常完成，且没有强制停止 kernel/reset 设备。
# 不要将这行无条件放到上面的异常处理里。
buffer = buffer.reinitialize()
```

远端验证需配套重编 Host 扩展和 kernel，以匹配 permute/unpermute 的导出符号。先验证正常
fresh/cached/combine 与多轮重建，再验证另一线程的取消响应和新旧 handle 隔离；
取消后不得直接宣称故障域可以正常销毁。
