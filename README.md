<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# DeepEP

简体中文 | [English](readme_en.md)

**DeepEP 昇腾版本**（`Ascend/DeepEP`）是面向 Ascend NPU 混合专家模型（Mixture-of-Experts，MoE）推理与训练的专家并行（Expert Parallelism，EP）通信库，提供高吞吐 **Prefill**、低时延 **Decode** 通信，以及用于融合专家通信与计算的实验性 **MegaMoE** 算子。

## 最新进展

**DeepEP [v1.0.0](https://github.com/lueelu/DeepEP/releases#release-1.0.0) 正式发布。** 本版面向 Ascend 950，提供 MoE 推理与训练所需的专家并行通信，支持源码构建和 `ascend-deepep` wheel 安装。 [快速开始](#快速开始)

### 新增特性

- **支持 DeepEP V1 和 V2 接口。**
- **V1、V2接口支持按机型选择后端。**
- **Atlas 950 SuperPoD上支持高吞吐 Prefill 和低时延 Decode 共用的 V2 dispatch/combine 接口。**
- **支持 MegaMoE（实验性）。**
- **支持通算融合算子 `alltoallv_gmm` 和 `gmm_alltoallv`（实验性）。**

### 架构

DeepEP 的公开接口按机型选择通信后端。下图展示核心 EP 接口、实验性 MegaMoE 接口，以及它们使用的运行时、算子和通信组件。

<p align="center">
  <a href="figures/architecture.svg">
    <img src="figures/architecture.svg" alt="DeepEP 软件架构" width="800">
  </a>
</p>

```text
DeepEP/
├── deep_ep/
│   ├── backends/            # 机型后端和 Direct 公共实现
│   ├── buffers/             # V2 公开入口与 V1 兼容导入
│   └── utils/               # 事件与公共工具
├── ascend_deepep/           # 旧版 Python 导入兼容层
├── csrc/
│   ├── bindings/            # mesh_clos Python/C++ 绑定
│   ├── direct/              # 全 Clos 与 Atlas 350 共用的原生实现
│   ├── runtime/             # mesh_clos 通信资源与生命周期
│   ├── ops/                 # mesh_clos Host 校验与算子启动
│   └── kernels/             # mesh_clos Ascend C 通信算子
├── experiments/
│   ├── megamoe/             # MegaMoE 量化推理、BF16 推理与训练
│   └── ep_gmm_fused/        # 通信与分组矩阵乘融合算子
├── cmake/                   # 构建与安装
├── third-party/             # 依赖组件
├── configs/                 # 部署与执行配置
├── scripts/                 # SDK 准备、机型检查与打包验证
├── tests/                   # 正确性与回归测试
├── benchmarks/              # 性能测试
├── docs/                    # 详细文档
└── figures/                 # 架构与性能图
```

[架构说明](docs/architecture.md) · [文档导航](docs/README.md) · [贡献指南](CONTRIBUTING.md)

## 支持的硬件与组网

| 硬件或部署 | 支持的通信接口 | 详细指南 |
| --- | --- | --- |
| Atlas 950 SuperPoD（华为云 A5 1D PoD） | V2 `ElasticBuffer` 高吞吐和低时延 dispatch/combine | [A5 1D PoD](docs/machine_backends.md#atlas-950-superpod华为云-a5-1d-pod) |
| 灵衢全 Clos 组网 | V1 `Buffer`、V2 `ElasticBuffer` 的 dispatch/combine | [全 Clos](docs/machine_backends.md#灵衢全-clos-组网) |
| Atlas 350 加速卡（昇腾 950PR，四卡灵衢互联） | 单机 V1 `Buffer`、V2 `ElasticBuffer` 的 dispatch/combine | [Atlas 350](docs/machine_backends.md#atlas-350-加速卡) |

## Atlas 950 SuperPoD

### 支持功能

V2 `ElasticBuffer` 提供高吞吐（HT）Prefill 和低时延（LL）Decode。V1 `Buffer` 提供工作区、通信流、事件和销毁等资源接口，V1 的 `get_dispatch_layout()`、`dispatch()` 和 `combine()` 尚未实现。 [API 指南](docs/api.md)

MegaMoE 是可选实验组件，支持 W4A8/W8A8 量化推理及 BF16 推理与训练，构建和完整示例见 [MegaMoE 文档](experiments/megamoe/README.md)。

### 最小运行示例

#### 高吞吐 Prefill

单机 EP8。在[共用脚本](#示例启动与清理)中填入以下代码。每个 rank 有一个专家，示例以恒等变换代替专家计算，并在 Combine 前应用一次路由权重。HT 使用展开布局，结果按专家分行。

```python
tokens, hidden = 64, 7168
x = torch.full((tokens, hidden), float(rank + 1), dtype=torch.bfloat16, device=device)
topk_idx = torch.full((tokens, 1), (rank + 1) % ep_size, dtype=torch.int64, device=device)
topk_weights = torch.ones((tokens, 1), dtype=torch.float32, device=device)

buffer = ElasticBuffer(
    group=ep_group, machine_type="mesh_clos",
    num_max_tokens_per_rank=257, hidden=hidden, num_topk=1,
    explicitly_destroy=True,
)
recv_x, _, recv_weights, handle, _ = buffer.dispatch(
    x, topk_idx=topk_idx, topk_weights=topk_weights,
    num_experts=ep_size, do_expand=True,
)
expert_out = (recv_x * recv_weights[:, None]).to(torch.bfloat16).contiguous()
out, _, _ = buffer.combine(expert_out, handle)
torch.testing.assert_close(out, x)
```

HT 训练可用前向 handle 接通手动反向通信。 [前向与反向通信](docs/elastic.md#前向与反向通信)

#### 低时延 Decode

两机各 8 卡组成 EP16。单独运行此示例，每个 rank 的 token 上限为 32。`do_cpu_sync=True` 配合 EP 进程组获取精确接收行数。专家输出保持未乘权，LL Combine 从 handle 读取路由权重。

```python
tokens, hidden = 32, 7168
x = torch.full((tokens, hidden), float(rank + 1), dtype=torch.bfloat16, device=device)
topk_idx = torch.full((tokens, 1), (rank + 1) % ep_size, dtype=torch.int64, device=device)
topk_weights = torch.ones((tokens, 1), dtype=torch.float32, device=device)

buffer = ElasticBuffer(
    group=ep_group, machine_type="mesh_clos", num_bytes=8 << 30,
    num_max_tokens_per_rank=tokens, hidden=hidden, num_topk=1,
    explicitly_destroy=True,
)
recv_x, _, _, handle, _ = buffer.dispatch(
    x, topk_idx=topk_idx, topk_weights=topk_weights,
    num_experts=ep_size, do_cpu_sync=True,
)
assert handle.is_low_latency
expert_out = recv_x * 2
out, _, _ = buffer.combine(expert_out, handle)
torch.testing.assert_close(out, x * 2)
```

### 使用约束

- HT 支持 BF16/FP8 Dispatch。显式 `do_expand=True` 使用每个有效专家槽位一行的展开布局。fresh dispatch 读取计数，cached dispatch 按原 handle 复用路由。
- LL 路径由容量上限 `M`、实际 token 数 `B`、EP 规模、dtype、权重和调用选项共同决定。选择 LL 时须满足 `0 < B ≤ M ≤ 256`，且 Buffer 工作区恰好为 8 GiB。`M ≤ 32` 使用无 server 去重路径，`32 < M ≤ 256` 使用 server 去重路径。大小提示计算的是 HT 容量。LL 使用默认流选项，支持用同一个 handle 重复 Combine。
- 按物理互联域安排连续的 8 个 EP rank。工作区默认使用 1 GiB 大页。 [布局、权重和 shape 限制](docs/elastic.md) · [大页设置](docs/machine_backends.md#atlas-950-superpod华为云-a5-1d-pod)

### 对应测试

HT 运行 `tests/elastic/test_dispatch.py`、`test_combine.py`，随机路由和 peer-table 检查也在 HT 下。LL 运行 `tests/elastic/test_ep_low_latency.py`。 [HT 测试](tests/README.md#ht-单机测试) · [LL 测试](tests/README.md#ll-正确性与性能)

## 灵衢全 Clos 组网

### 支持功能

V1 与 V2 均提供 dispatch/combine，支持 fresh 和 cached dispatch、BF16/FP8 Dispatch。V2 可分别配置 UDMA Combine 通信和末端归约的核数。 [V1 入口](docs/machine_backends.md#全-clos-v1-入口)

### 最小运行示例

单机 EP8，使用 BF16、`do_expand=False`。每个 rank 有一个专家，用乘 2 代替专家计算。fresh dispatch 返回 handle，随后复用它发送新输入。将下面代码放进[共用脚本](#示例启动与清理)。

```python
tokens, hidden = 128, 6144
x = torch.full((tokens, hidden), float(rank + 1), dtype=torch.bfloat16, device=device)
topk_idx = torch.full((tokens, 1), (rank + 1) % ep_size, dtype=torch.int64, device=device)

buffer = ElasticBuffer(
    group=ep_group, machine_type="global_clos",
    num_max_tokens_per_rank=tokens, hidden=hidden, num_topk=1,
    explicitly_destroy=True,
)
recv_x, _, _, handle, _ = buffer.dispatch(
    x, topk_idx=topk_idx, num_experts=ep_size, num_sms=8, do_expand=False,
)
expert_out = recv_x * 2
out, _, _ = buffer.combine(expert_out, handle, combine_num_sms=8, reduce_num_sms=48)
torch.testing.assert_close(out, x * 2)

next_x = x + 1
cached_x, _, _, _, _ = buffer.dispatch(next_x, handle=handle, do_expand=False)
next_out, _, _ = buffer.combine(cached_x * 2, handle, combine_num_sms=8, reduce_num_sms=48)
torch.testing.assert_close(next_out, next_x * 2)
```

### 使用约束

不展开时，每个源 token 发往同一目标 rank 的数据合并为一行。本例每个 token 只路由到一个专家。集成多个本地专家时，需根据接收索引与权重在本 rank 生成对应的专家结果，保持 Combine 所需的行布局。

fresh dispatch 的 `num_sms=8` 存入 `handle.num_sms`。cached dispatch 和 Combine 的 `num_sms=0` 都沿用该值，显式传入时须与 handle 一致。`combine_num_sms=8` 与 `reduce_num_sms=48` 分别影响 UDMA 通信 kernel 和最终归约 kernel。各值为 0 时沿用解析后的 `num_sms`。 [核数规则](docs/elastic.md#global-clos-v2-的独立-combine--reduce-核数)

SHMEM 初始化超时、融合和大页的默认值见 [Direct 初始化参数](docs/machine_backends.md#direct-初始化参数)。

### 对应测试

单机用 `tests/clos/source/test_v1_v2_shared_backend.py` 验证公开 V1/V2 接口。单机和多机带宽入口为 `benchmarks/clos/bench_v1_bandwidth.py` 与 `bench_v2_bandwidth.py`。 [全 Clos 测试命令](tests/README.md#灵衢全-clos-组网)

## Atlas 350 加速卡

### 支持功能

V1 `Buffer` 和 V2 `ElasticBuffer` 提供同机 dispatch/combine。当前 DeepEP 的 `mesh_pcie` 后端只支持同机 MTE 通信，跨机 RDMA 路径未实现。

### 最小运行示例

单机 EP4。在[共用脚本](#示例启动与清理)中使用以下 V2 调用。每个 rank 有一个专家，乘 2 代表专家计算。

```python
assert ep_size == 4
tokens, hidden = 64, 6144
x = torch.full((tokens, hidden), float(rank + 1), dtype=torch.bfloat16, device=device)
topk_idx = torch.full((tokens, 1), (rank + 1) % ep_size, dtype=torch.int64, device=device)

buffer = ElasticBuffer(
    group=ep_group, machine_type="mesh_pcie",
    num_max_tokens_per_rank=tokens, hidden=hidden, num_topk=1,
    explicitly_destroy=True,
)
recv_x, _, _, handle, _ = buffer.dispatch(
    x, topk_idx=topk_idx, num_experts=ep_size, num_sms=8, do_expand=False,
)
out, _, _ = buffer.combine(recv_x * 2, handle)
torch.testing.assert_close(out, x * 2)
```

### 使用约束

传入同一主机上的 EP 进程组或 MPI communicator。构造期核对组内 Linux boot ID，并在 SHMEM 初始化后检查 peer 的 metadata 和 workspace 映射范围，全部通过才启动通信。MTE 的 Combine 与归约沿用 dispatch 的核数。 [同机与映射检查](docs/machine_backends.md#atlas-350-加速卡)

### 对应测试

当前入口包含机型识别、同机约束和 MTE 映射检查。共享 Direct MTE 用例覆盖公共实现，Atlas 350 公开入口仍缺专用设备验收用例。 [Atlas 350 测试范围](tests/README.md#atlas-350-加速卡)

## 快速开始

### 环境要求

| 组件 | 要求 |
| --- | --- |
| 平台 | Linux、Ascend 950、兼容的 CANN 9.2.0 构建及配套 950 ops 算子包 |
| Python | ≥ 3.11 |
| 构建工具 | C++17、CMake ≥ 3.20、Make 或 Ninja、Ascend C/Bisheng |
| 驱动和固件 | 请配套使用华为发布的 Q3 HDK 版本，此版本包含达成极致性能所需的配置 |
| 框架 | PyTorch 与 `torch_npu` |
| 通信 | [dependencies.lock.json](dependencies.lock.json) 固定版本的 SHMEM，以及 URMA 运行时 |
| MegaMoE | CATLASS、SHMEM，依赖版本见 [MegaMoE 使用说明](experiments/megamoe/README.md) |

### 安装

[构建指南](docs/build.md)

#### 方式一：源码构建

加载 CANN 环境并选择已准备好的 SHMEM SDK。

```bash
source /path/to/ascend-toolkit/set_env.sh
export SHMEM_ROOT=/path/to/shmem-sdk
```

```bash
git clone https://github.com/lueelu/DeepEP.git
cd DeepEP
export DEEPEP_NPU_ARCH=Ascend950
python -m pip install -r requirements-build.txt
python -m pip install -v --no-build-isolation --no-deps .
```

#### 方式二：从 PyPI 安装 wheel

激活目标 Python 环境并加载匹配的 CANN 环境，然后运行以下命令。

```bash
pip install ascend-deepep
```

wheel 自带 SHMEM 运行库。安装后在 Python 中使用 `import deep_ep`。

#### 构建 MegaMoE（可选）

在匹配 Torch/torch_npu 的环境中加载 CANN 9.2.0 后运行：

bash experiments/megamoe/scripts/build.sh
脚本准备依赖并安装包含 W4A8、W8A8、BF16 和 Timer 支持的 MegaMoE wheel。再次构建时会复用已校验的 SHMEM。手动构建时设置 DEEPEP_BUILD_MEGAMOE=ON，多机配置和验证步骤见 MegaMoE 使用说明。

### 机型探测

运行前用 `scripts/check_machine.py` 核对各节点的物理 NPU chip ID 和自动识别结果。创建 Buffer 时可使用 `machine_type="auto"`，或显式指定已确认的后端。构造后查看 `buffer.machine_type` 和 `buffer.machine_selection`。 [检测命令与回退条件](docs/machine_backends.md#运行前检查机型)

### 示例启动与清理

把以下初始化、所选场景的代码及末尾清理依次保存到同一个 `demo.py`。示例用 Gloo 协调 EP rank，payload 走对应的 SHMEM 通信后端。

```python
import os

import torch
import torch.distributed as dist
import torch_npu
from deep_ep import ElasticBuffer

device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
torch.npu.set_device(device)
dist.init_process_group("gloo")
ep_group = dist.group.WORLD
rank = dist.get_rank(ep_group)
ep_size = dist.get_world_size(ep_group)
```

```python
torch.npu.synchronize()
buffer.destroy()
dist.destroy_process_group()
```

在每台主机用 `ASCEND_RT_VISIBLE_DEVICES` 指定分配给作业的 NPU，`LOCAL_RANK` 对应可见列表中的逻辑卡号。单机按场景设置 `NPROC_PER_NODE` 为 8 或 4。运行 `mesh_clos` 时指定本作业独占的 SHMEM endpoint，例如 `export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:19091`。

```bash
torchrun --standalone --nproc-per-node="$NPROC_PER_NODE" demo.py
```

LL 示例在两台主机分别设置 `NODE_RANK=0/1`，`MASTER_ADDR` 指向首台可达 IPv4 地址。为作业分配独立的 torchrun 和 SHMEM 端口，并使用已分配的 NPU。

```bash
export DEEPEP_SHMEM_ENDPOINT="tcp://$MASTER_ADDR:19091"
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
    --master-addr="$MASTER_ADDR" --master-port=29500 demo.py
```

### 事件与生命周期

以上示例使用默认流选项，调用返回前为当前计算流建立输出依赖。支持异步的路径在使用 `async_with_compute_stream=True` 后，消费输出的流须通过返回事件建立依赖。`current_stream_wait()` 添加流依赖。所有 rank 按相同顺序调用和销毁 Buffer，handle 交回原 Buffer 使用。作业异常时，由启动器协调结束各 rank。 [事件、资源与异常处理](docs/api.md)

## 实验性分支

---

### MegaMoE

量化推理支持 W4A8 Prefill 和 Decode。BF16 推理与训练共用前向接口。配置及使用方法见 [MegaMoE 使用说明](experiments/megamoe/README.md)。

## 致谢

---

感谢 [DeepSeek DeepEP](https://github.com/deepseek-ai/DeepEP) 提供上游 EP 接口与工作流参考，以及参与本项目的昇腾通信和计算库贡献者。

## 许可证

---

Lu Lu 持有权利的项目内容采用 [BSD 2-Clause 许可证](LICENSE)。其他来源代码保留各自的版权声明和许可证文本。
