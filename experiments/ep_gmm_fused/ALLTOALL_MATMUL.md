<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. -->

# AllToAll MatMul Torch 接口

提供 Ascend950 上的 AllToAll → MatMul 融合算子，支持 BF16 和 MXFP8，FP32 累加、BF16 输出。
调用者直接传入 NPU Tensor；无需专家路由或调用 DeepEP dispatch/combine。
通信域由实验模块的 `ShmemGroup` 管理，算子自行管理环形工作区和 ticket；一个进程同时只拥有一个 SHMEM 域。

## 构建

使用本分支的标准 wheel 构建，启用 `DEEPEP_BUILD_EP_GMM_FUSED=ON`。顶层构建要求
固定版本的 HNS_1825 SHMEM SDK，PI-on-chip 模式从 SDK 身份读取；本接口不增加另一套 SDK。
先按[构建指南](../../docs/build.md)准备 CANN、Torch/torch_npu 和构建依赖，
再运行依赖准备脚本，并将脚本输出的 `export` 命令复制到当前终端。
本算子与已有 GMM 算子共用 `CATCCOS_SOURCE_PATH`，默认位于 `third-party/catccos`，
固定到包含窗口流水和尾窗调度优化的提交 `6331f052b5dcce22080cafc7b82e207fadd23440`。

```bash
export DEEPEP_NPU_ARCH=Ascend950
export DEEPEP_BUILD_EP_GMM_FUSED=ON
bash scripts/prepare_ep_gmm_fused_dependencies.sh
# 将脚本末尾输出的 export 命令复制到当前终端，再执行：
export EP_GMM_FUSED_ALLTOALL_GROUP_SIZE=8
python -m pip install -v --no-build-isolation --no-deps .
```

`EP_GMM_FUSED_ALLTOALL_GROUP_SIZE` 默认 16，可选 1、2、4、8、16，属于 kernel 的编译参数。
`init_shmem_group(group_size=...)` 必须使用相同值。省略 `group_size` 时，沿用 QMMA 的编译配置
`CATCCOS_HIERARCHICAL_GROUP_SIZE`（默认 16）；本算子建议显式指定。改变编译值需要重建 wheel。
与 QMMA 共用通信域时，两个算子的编译分组值必须相同；各自管理工作区，初始化一次后可以交替调用。
总 rank 数须为 2～32，且符合 kernel 的一个或两个连续 rank 分组约束。

**传输由 `group_size` 决定，与物理主机数不等价：**

- `rank // group_size == peer // group_size`：UDMA；本卡分片直接读普通 GM。
- 不同组：HNS 1825 RDMA。
- 例如 world=16、group=8 会启用跨组 RDMA，即使进程位于同一物理主机。
- world=8、group=8 使用 UDMA，构建依然依赖分支要求的 HNS 1825 SDK。

部署必须具备上述分组要求的 UDMA/RDMA 连通性；初始化、kernel 和轮次屏障使用同一个 group 值。
SDK 的拓扑初始化另有部署要求：没有 `/etc/hccl_rootinfo.json` 时，当前固定的 HNS SDK
会读取 `/var/run/ascend-topologyd/virtualTopology.xml` 并解析亲和 RoCE 网口的可用 IP。
即使本次 `world_size <= group_size`，网口没有链路也可能在 SHMEM 初始化阶段失败；
这不改变 kernel 按 rank 分组选择 UDMA/RDMA 的规则。

## 调用

每个 rank 一个进程。先创建通信域，首次算子调用固定形状、dtype 和窗口布局，随后可反复调用；更换这些参数时，
各 rank 完成销毁后，由调用方同步，再重新创建域，避免过早复用 bootstrap endpoint。
首次算子调用根据形状分配环形工作区，默认每窗 512 行、4 槽，占用不随总 M 增长。
通信域的 `heap_size` 默认 1 GiB，须覆盖本域所有算子的对称工作区总需求。

```python
import os
import torch
import torch.distributed as dist
import torch_npu
from deep_ep_experimental.ep_gmm_fused import (
    alltoall_matmul, init_shmem_group, destroy_shmem_group,
)

local_rank = int(os.environ["LOCAL_RANK"])
torch_npu.npu.set_device(local_rank)
dist.init_process_group("hccl")
init_shmem_group(group=dist.group.WORLD, local_rank=local_rank, group_size=8)
try:
    # a: BF16 [world_size*M, K/world_size]；b: BF16 [N,K]，均连续、ND 格式。
    c = alltoall_matmul(a, b, window_rows=512, ring_slots=4)
    # 同一 stream 上的后续 Torch 算子可直接消费结果。
    result = c + 1
    alltoall_matmul(a, b, out=c)
finally:
    destroy_shmem_group()
    dist.barrier()
    dist.destroy_process_group()
```

也可不传 ProcessGroup，显式传 `rank`、`world_size`、`local_rank` 和 `init_method="IPv4:port"`。
ProcessGroup 模式用 HCCL 或 Gloo 广播 SHMEM unique ID。已有 GMM 的 `init_udma_group()` 接口不变；
切换通信域时须先销毁并同步，再初始化另一套域。
底层入口为 `torch.ops.deep_ep_ep_gmm_fused.alltoall_matmul(a, b, a_scale, b_scale, window_rows, ring_slots)`。

| 参数 | 形状 | 类型与布局 |
| --- | --- | --- |
| `a` | `[world_size*M, localK]` | BF16 或 E4M3，连续行主序，按目标 rank 排列 |
| `b` | `[N,K]` | 与 A 同类型，连续行主序；直接对应 kernel 的列主序 B `[K,N]` |
| `a_scale` | `[world_size*M, localK/64, 2]` | MXFP8 必需，E8M0；BF16 不传 |
| `b_scale` | `[N,K/64,2]` | MXFP8 必需，E8M0；BF16 不传 |
| `out` / 返回值 | `[M,N]` | 连续 ND BF16；不得与输入重叠 |
| `window_rows` | 默认 `512` | 正数，256 的倍数 |
| `ring_slots` | 默认 `4` | 至少 2；工作区须能容纳配置的槽数 |

`localK=K/world_size` 必须为正整数；N 为 16 的倍数，MXFP8 localK 为 64 的倍数。
算子从输入推导 dtype，不会隐式转换 dtype、打包权重或转置复制。MXFP8
调用时传 `alltoall_matmul(a, b, a_scale=sa, b_scale=sb)`。

调用在当前 NPU stream 上异步执行，Tensor 生命周期由框架跟踪；同一工作区切换 stream 时
先完成上一条 stream 的工作。跨 stream 的 Tensor 依赖由调用方建立。
每次调用按序提交跨 rank 屏障和融合 kernel，票号持续递增。
所有 rank 的调用顺序必须一致；初始化、调用与销毁由同一 host 线程组织。
初始化或异步设备执行失败时，应终止并重新启动整个分布式作业。
当前为 eager 前向接口，`requires_grad=True` 会报错；Meta 支持形状检查，
不代表已支持 autograd、`torch.compile` 或图回放。

## 示例与验证

安装 wheel 后，从仓库根目录运行：

```bash
torchrun --standalone --nproc-per-node=8 -- \
  experiments/ep_gmm_fused/examples/alltoall_matmul.py \
  --dtype bf16 --m 529 --n 512 --k 2048 --group-size 8

torchrun --standalone --nproc-per-node=8 -- \
  experiments/ep_gmm_fused/examples/alltoall_matmul.py \
  --dtype mxfp8 --m 529 --n 512 --k 2048 --group-size 8
```

示例逐元素对比独立 CPU 参考，覆盖自动输出、预分配输出、临时输入、切换 stream、连续异步提交与重复调用，
随后记录每个 rank 的耗时。`--iterations` 包含预热，`--warmup` 控制剔除次数。
计时包含 Torch dispatch、每次调用的设备屏障以及从提交到流同步的时间，不能直接等同于
原 C++ 示例中排除轮次屏障的计时。比较性能时应统一计时口径，对同一轮各 rank 取最大值。

Tensor/Meta 契约测试：

```bash
python -m pytest experiments/ep_gmm_fused/tests/test_alltoall_matmul.py
```

设备测试复用本模块的计划、启动和报告框架，覆盖 BF16/MXFP8、尾窗、不同 K 分块、窗口环复用、
跨 stream、连续异步提交，以及通信域销毁后重新创建：

```bash
python -m experiments.ep_gmm_fused.tests.alltoall_matmul_run accuracy \
  --ep-size 8 --group-size 8 --output benchmark-runs/alltoall_matmul --run-id check
# 加 --dry-run 只生成计划；--bootstrap default 使用 endpoint，默认使用 ProcessGroup unique ID。
# 用 --cases benchmark-runs/alltoall_matmul/check/cases.json 回放相同用例。
python -m experiments.ep_gmm_fused.tests.alltoall_matmul_run report \
  --output benchmark-runs/alltoall_matmul/check
```

多机使用标准 torchrun rendezvous；独立示例的 `--init-method` 可指定所有 rank 共用的 SHMEM endpoint。
省略时通过 HCCL ProcessGroup 交换 unique ID。

两机各 8 卡、编译 `group_size=8` 时，在两台机器分别运行：

```bash
# 两台分别设置 NODE_RANK=0 和 NODE_RANK=1；MASTER_ADDR 均为节点 0 的可达地址。
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29600 -- \
  experiments/ep_gmm_fused/examples/alltoall_matmul.py \
  --dtype bf16 --m 529 --n 512 --k 4096 --group-size 8
```

改为 `--dtype mxfp8` 即验证 MXFP8。这里两个 rank 组恰好分别部署在两台机器；
传输选择仍然依据 rank 分组。
