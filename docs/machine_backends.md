# 硬件与机型后端

一个安装包包含 A5 1D PoD 的 Mesh+Clos 实现和全 Clos、Atlas 350 共用的 Direct 实现。二者使用同一份锁定的 CANN SHMEM SDK，各自管理 kernel、工作区、调度和 handle。安装要求见[构建指南](build.md)。

| 硬件或部署 | `machine_type` | 当前实现 |
| --- | --- | --- |
| [Atlas 950 SuperPoD（华为云 A5 1D PoD）](#atlas-950-superpod华为云-a5-1d-pod) | `mesh_clos` | Mesh+Clos V2 HT/LL，V1 资源接口 |
| [灵衢全 Clos 组网](#灵衢全-clos-组网) | `global_clos` | Direct UDMA V1/V2 |
| [Atlas 350 加速卡](#atlas-350-加速卡) | `mesh_pcie` | 单机 Direct MTE V1/V2 |

使用 `deep_ep.Buffer`（V1）或 `deep_ep.ElasticBuffer`（V2）进入对应后端。源码入口分别为 [buffer.py](../deep_ep/buffer.py) 和 [buffers/elastic.py](../deep_ep/buffers/elastic.py)。`deep_ep.buffers.legacy` 和 `ascend_deepep` 的旧导入路径通过兼容层转发。拓扑中的「域」指物理互联域，应用仍用 EP 进程组组织 rank。`direct` 是供两个后端共用的内部实现，公开接口的 `machine_type` 取值见上表和 `auto`。

## 运行前检查机型

在每台主机传入作业使用的物理芯片 ID。以下以预期为全 Clos 的八卡为例。

```bash
python -u scripts/check_machine.py --physical-devices 0 1 2 3 4 5 6 7 \
    --expect global_clos --json machine_check.json
```

`--expect` 校验结果，可取 `mesh_clos`、`global_clos` 或 `mesh_pcie`。省略时只报告识别结果。成功打印 `MACHINE_CHECK_PASSED` 并返回 0。识别失败、机型不符或各卡结果不一致时返回非零。JSON 路径须不存在，报告记录识别模块路径、SHA 和逐卡证据。默认使用已安装 Python 实现，可加 `--implementation source` 检查当前源码。

检查脚本与 Buffer 共用[分类逻辑](../deep_ep/_machine.py)，只读取 rootinfo/topo 和必要的 DCMI 查询。卡号是物理芯片 ID。脚本不创建 SHMEM 会话或运行通信，也不验证链路健康、逻辑卡号映射和通信正确性。任务启动后通过 `buffer.machine_type` 和 `buffer.machine_selection` 核对实际结果。

## 选择后端

先绑定当前 NPU，再用 `machine_type="auto"`（默认值）或明确的 `machine_type` 创建 Buffer。构造阶段选择一次后端。传入 EP ProcessGroup 或 MPI communicator 时，进程在启动 SHMEM 前协调选择和探测错误。A5 的显式 rank/world_size 入口由调用方保证各 rank 选择一致。显式选择跳过 DeepEP 拓扑探测，SHMEM 仍执行自身初始化。旧值 `pod`、`clos_only`、`card_4pmesh` 分别作为三个机型的输入别名。通信引擎由后端确定。

自动探测读取 `/etc/hccl_rootinfo.json` 中相应设备引用的 topo 文件，并按 `TOPO_FILE_DESC` 和有效 NPU 端点解释边。主机 NIC 的 `d2h` 和仅涉及主机的 PCIe 边均不计入 NPU 互联。

| 证据 | 选择 |
| --- | --- |
| NPU Mesh 与 Clos 共存，且 DCMI board 为 `0x03` / `0x07` | `mesh_clos` |
| 有 NPU Clos，且无 NPU Mesh | `global_clos` |
| 完整四卡 NPU Mesh，且 DCMI board 为 `0x6c` | `mesh_pcie` |

缺少默认 rootinfo 时，DCMI board 回退规则为 `0x03` / `0x07` → `mesh_clos`、`0x46` / `0x48` → `global_clos`、`0x6c` → `mesh_pcie`。DCMI 限时 5 秒且不重试。已有的文件解析失败、缺少可用端点或拓扑无法分类时会报错。可用 `rootinfo_path="/path/to/rootinfo.json"` 指定有效文件，指定的文件出错时不触发回退。文件与板号描述配置，现场可用性由驱动和 SHMEM 初始化及设备测试确认。

V2 `get_buffer_size_hint(..., machine_type=...)` 应与实际构造使用同一种后端。容量查询不增加跨 rank 同步，也可以由构造函数根据 shape 计算容量。引导、进程组和生命周期见 [API 指南](api.md)。

## Atlas 950 SuperPoD（华为云 A5 1D PoD）

当前适配采用域内 8 卡 Full Mesh、跨域 Clos。华为云 A5 1D PoD 资源基于 Atlas 950 SuperPoD。DeepEP `mesh_clos` V2 使用 SHMEM、MTE 和 URMA 实现域内及跨域通信。其中连续 8 个 EP rank 构成一个逻辑 server，需按互联约束配置 rank。 [华为云 A5 1D PoD 介绍](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0002.html) · [组网架构](https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0003.html)

- V2 支持展开布局的 HT Prefill 和 LL Decode。LL 由调用条件选择，工作区恰好为 8 GiB。常规 `ElasticBuffer` 默认使用 1 GiB 大页。大页分配失败会报错，可以显式设置 `use_1g_huge_pages=False` 走常规 SHMEM 分配。 [路径、权重与容量](elastic.md)
- V1 仅提供资源构造、通信流、事件与销毁。V1 dispatch/combine 未实现。 [API 差异](api.md#容量与运行时)
- MegaMoE 是可选实验组件。 [构建、示例与测试](../experiments/megamoe/README.md)
- HT 和 LL 使用不同的设备测试和计时方式。 [A5 1D PoD 测试](../tests/README.md#atlas-950-superpod华为云-a5-1d-pod) · [性能口径](performance.md)

## 灵衢全 Clos 组网

该部署的 NPU 通过灵衢 Clos 互联，拓扑中没有 8 卡 Full Mesh 直连域。DeepEP `global_clos` 选择 Direct UDMA 承载 payload，MTE 承担元数据与本地搬运。EP 按实际进程组工作，支持单机 16 rank，软件不按 `rank // 8` 划分。交换芯片、拓扑级数与端口布线以现场可核实的部署资料为准。 [灵衢（UnifiedBus）协议介绍](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech)

V1/V2 均支持 fresh/cached dispatch 与 combine。V2 支持 BF16/FP8 payload 与展开或非展开布局。fresh dispatch 的通信默认使用 32 AIV，UDMA peer 路径的 Notify 核数可独立设置。cached dispatch 和 combine 默认继承 dispatch handle 的通信核数，UDMA V2 combine 可单独设置通信和最终归约核数。 [V2 示例](../README.md#灵衢全-clos-组网) · [独立核数](elastic.md#global-clos-v2-的独立-combine--reduce-核数)

### 全 Clos V1 入口

使用公共 V1 `Buffer` 和 `Config`。先计算工作区容量，再按 `get_dispatch_layout(topk_idx, num_experts)` → `dispatch(...)` → `combine(..., handle)` 调用。未传入 Config 时默认使用 32 AIV，可通过 `Buffer.set_num_sms` 更改默认值。

```python
import deep_ep

config = deep_ep.Config(num_sms=32)
num_bytes = config.get_nvl_buffer_size_hint(6144 * 2, ep_group.size(), 8192)
buffer = deep_ep.Buffer(
    ep_group, num_nvl_bytes=num_bytes, machine_type="global_clos",
    explicitly_destroy=True,
)
```

完整调用见[单机公开 API 精度用例](../tests/README.md#单机公开-api-精度)。多 Buffer 共存、秩顺序和资源释放见 [API 指南](api.md#global-clos-多-buffer)。

### Global Clos V2 的 notify 与通信核数

UDMA peer 路径的 fresh dispatch 默认使用32个 notify AIV 和32个逻辑 channel，
通信、独立 layout 及 expand 的核数仍由 `num_sms` 决定。融合 layout/notify 时整个融合
kernel 使用 notify 核数；发送 P/W/Q、visit 和 QP 分配仍按通信核数选择。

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
布局，纯同步 cached notify 仍使用通信核数，plan 如需重建则按逻辑 channel 数启动。
普通展开和非展开都支持；aggregate/通信重叠流水模式仍要求通信核数等于 channel 数。
MTE、token 调度和 V1 保留原有默认核数规则，不支持独立 notify 核数。

`combine_num_sms`、`reduce_num_sms` 继续独立控制 combine 和 reduce，默认继承
`handle.num_sms`，不继承 notify 核数。独立 notify 更快不代表完整 dispatch 更快；通信
仍包含 metadata、本卡处理和 handle 构建。需要重新编译安装 Host/kernel 后验证精度。

带宽入口 `benchmarks/clos/bench_v2_bandwidth.py` 新增 `--notify-aiv`（默认32），
可用 `--aiv 8 --notify-aiv 0` 对照跟随通信核数的配置；`--expand 0 1` 验证两种布局。
每个 case 内的 fresh/cached/combine 复用同一 Buffer 和 handle，profiler 分别检查 notify
与通信的实际核数。本参数不改变采样、精度检查或已有多 case 的会话划分。

### Direct 初始化参数

这些公开构造参数适用于 Global Clos 和 Atlas 350 共用的 Direct 实现。各 EP rank 须使用一致配置。

| 参数 | 默认值 | 范围 |
| --- | --- | --- |
| `shmem_init_timeout_secs` | `600` | V1/V2 SHMEM 初始化参数，设置 `shm_init_timeout`、`shm_create_timeout` 和 `control_operation_timeout`。覆盖 UID 和显式 IP/port 引导及控制操作。接受 1～4294967 的整数。 |
| `fused_layout_notify` | `False` | V2 可选开关。打开时将 layout 并入 fresh UDMA dispatch 的 Notify，cached dispatch 和 combine 沿用原流程。MTE 不支持开启。 |
| `combine_notify` | `False` | V1/V2 普通调用默认关闭 UDMA Combine 的独立前置 `cached_notify_combine_kernel`，完成同步仍执行。全 Clos V1/V2 带宽脚本固定开启。此构造参数取代旧的 `DEEPEP_CLOS_PROFILE_COMBINE_NOTIFY` 环境变量。 |
| `use_1g_huge_pages` | `False` | V1/V2 默认使用常规 SHMEM 工作区分配。显式开启时由 CANN VMM 为对称工作区提供 1 GiB 大页映射，须满足运行环境的页和地址对齐要求。 |

`shmem_init_timeout_secs` 不覆盖 UDMA channel 建链轮询、设备端计算和同步的 watchdog、外部进程组或 TCPStore 的超时。

### 全 Clos 超时配置

| 变量 | 未设置时 | 等待范围 |
| --- | --- | --- |
| `DEEPEP_NPU_TIMEOUT_SECONDS` | DeepEP 设备轮询 10 秒，SHMEM 设备同步继承 SDK 的已锁定阈值或初始默认 60 秒 | Dispatch/Combine 完成标志、FP8 scale ready、Combine aggregate ready，以及 SHMEM 集合和板内软件同步 |
| `DEEPEP_CPU_TIMEOUT_SECONDS` | 120 秒 | fresh Notify 后，CPU 等待映射到 Host 的接收计数 |

显式设置 `DEEPEP_NPU_TIMEOUT_SECONDS` 时，范围为 1～4294 秒，DeepEP 与 SHMEM 从各自进入等待时开始计时。SHMEM 设备同步配置是进程级状态，活跃实例存在时不能改成另一显式阈值。默认 Host polling 可用 `DEEPEP_CLOS_NOTIFY_HOST_POLL=0` 关闭，映射失败也会回退为同步回读，这两种情况不使用 Host polling 的阈值。

设备超时日志标记阶段、rank、AIV 和等待对象，SHMEM 同步超时打印 `SHMEM_SYNC_TIMEOUT`。Host 轮询超时打印未就绪的计数槽位和用时。失败后由作业管理器终止通信组中的 worker，并在新进程中重建。

### 全 Clos 精度与带宽测试

公开 API 精度入口可检查自动选择或显式构造。带宽脚本直接导入 `deep_ep.backends.global_clos`，固定使用全 Clos 后端。单机和多机运行方式以及报告边界见[全 Clos 测试](../tests/README.md#灵衢全-clos-组网)与[全 Clos 带宽口径](performance.md#全-clos-带宽测试)。

## Atlas 350 加速卡

Atlas 350 加速卡使用 Ascend 950PR 芯片。官方产品规格将专用 UnifiedBus（灵衢）连接器列为卡间互联，支持四卡全互连，主机接口为 PCIe。`mesh_pcie` 是 DeepEP 对该适配的后端名。 [Atlas 350 产品规格](https://www.hiascend.com/hardware/accelerator-card)

V1/V2 在此后端固定使用 Direct MTE，不创建 UDMA QP/Jetty。须提供同一主机上的 EP ProcessGroup 或 MPI communicator。当前 DeepEP `mesh_pcie` 后端没有跨机 RDMA 路径。 [单机 EP4 示例](../README.md#atlas-350-加速卡)

- SHMEM 初始化前比较组内各进程的 Linux boot ID。缺失或不一致时报错，用于保证同一 EP 组在同一主机。后端只允许 peer 调度。
- SHMEM 初始化后，检查每个 peer 的 metadata 和 workspace 的完整映射范围。查询不可用、失败或映射不全时，各 rank 共同拒绝初始化并释放已创建的 native 资源。失败清理不经过设备 barrier。
- 现有测试覆盖机型识别、同机约束、映射校验以及共用的 Direct MTE 通信逻辑。Atlas 350 公开后端的专用设备验收入口仍缺失。 [Atlas 350 测试范围](../tests/README.md#atlas-350-加速卡)

## 源码和生命周期

[Mesh+Clos Python](../deep_ep/backends/mesh_clos) 和 [Direct Python](../deep_ep/backends/direct) 集中组织实现。[Direct C++](../csrc/direct) 下的 `bindings/`、`runtime/`、`ops/` 和 `kernels/` 分别负责绑定、运行时、下发和算子。Direct 仍使用 `_clos_C` 和 `libdeepep_clos_kernels.so` 二进制名称，构建定义见 [Direct.cmake](../cmake/Direct.cmake)。两个实现加载同一 SDK 的 `libshmem.so`，构建统一使用 64 位 top-k 索引。

同一进程中的 Mesh+Clos 和 Direct SHMEM 会话互斥。切换后端前按 EP 组一致的顺序完成通信和销毁。通信流、事件和 handle 的用法见 [API 指南](api.md#生命周期与失败处理)。
