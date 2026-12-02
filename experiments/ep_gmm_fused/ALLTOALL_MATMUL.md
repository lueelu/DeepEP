<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. -->

# AllToAll MatMul Torch 接口

本接口复用 CatCCOS `6331f052b5dcce22080cafc7b82e207fadd23440`（PR !258）的
`ascend950_alltoall_matmul_fused`，支持 BF16 和 MXFP8，FP32 累加、BF16 输出。
调用者直接传入 NPU Tensor；无需专家路由或调用 DeepEP dispatch/combine。
资源由本仓统一 Session 管理，一个进程同时只拥有一个 SHMEM 域。

## 构建

使用本分支的标准 wheel 构建，启用 `DEEPEP_BUILD_EP_GMM_FUSED=ON`。顶层构建要求
固定版本的 HNS_1825 SHMEM SDK，PI-on-chip 模式从 SDK 身份读取；本接口不增加另一套 SDK。
先按[构建指南](../../docs/build.md)准备 SDK、Torch/torch_npu 和 CatCCOS 依赖。
已有 CatCCOS 旧版本目录时，准备脚本会报错；请提供一个干净的、上述提交的 checkout，
以及该提交固定的 `3rdparty/catlass` 子模块。

```bash
export DEEPEP_NPU_ARCH=Ascend950
export DEEPEP_BUILD_EP_GMM_FUSED=ON
export CATCCOS_SOURCE_PATH=/path/to/catccos-at-6331f05
export SHMEM_SOURCE_PATH=/path/to/locked/shmem
export SHMEM_ROOT=/path/to/verified/hns1825-sdk
export EP_GMM_FUSED_ALLTOALL_GROUP_SIZE=8
python -m pip install -v --no-build-isolation --no-deps .
```

`EP_GMM_FUSED_ALLTOALL_GROUP_SIZE` 默认 16，可选 1、2、4、8、16，属于 kernel 的编译参数。
Python 的 `group_size` 省略时使用编译值，显式提供时必须相等。改变它需要重建 wheel。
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

每个 rank 一个进程。先创建固定形状的域，随后可反复调用函数；更换形状、dtype 或窗口布局时，
各 rank 同步销毁并重新创建域。初始化根据形状计算 SHMEM 环形工作区大小，默认每窗 512 行、4 槽，
占用不随总 M 增长。堆大小默认按布局计算，也可通过 `heap_size` 提供更大的容量。

```python
import torch
import torch_npu
from deep_ep_experimental.ep_gmm_fused import (
    alltoall_matmul, alltoall_matmul_group,
)

# torchrun 提供 RANK/WORLD_SIZE/LOCAL_RANK；也可显式传 rank/world_size/device_id。
with alltoall_matmul_group(
    m=M, n=N, k=K, dtype="bf16", group_size=8,
    window_rows=512, ring_slots=4,
    init_method="tcp://bootstrap-host:29601",
):
    # a: BF16 [world_size*M, K/world_size]；b: BF16 [N,K]，均连续、ND 格式。
    c = alltoall_matmul(a, b)
    # 同一 stream 上的后续 Torch 算子可直接消费结果。
    result = c + 1
    alltoall_matmul(a, b, out=c)
```

也可使用显式生命周期 `init_alltoall_matmul(...)` / `destroy_alltoall_matmul()`。
初始化完成后，底层入口为 `torch.ops.deep_ep_ep_gmm_fused.alltoall_matmul(a, b, a_scale, b_scale)`。

| 参数 | 形状 | 类型与布局 |
| --- | --- | --- |
| `a` | `[world_size*M, localK]` | BF16 或 E4M3，连续行主序，按目标 rank 排列 |
| `b` | `[N,K]` | 与 A 同类型，连续行主序；直接对应 kernel 的列主序 B `[K,N]` |
| `a_scale` | `[world_size*M, localK/64, 2]` | MXFP8 必需，E8M0；BF16 不传 |
| `b_scale` | `[N,K/64,2]` | MXFP8 必需，E8M0；BF16 不传 |
| `out` / 返回值 | `[M,N]` | 连续 ND BF16；不得与输入重叠 |

`localK=K/world_size` 必须为正整数；N 为 16 的倍数，MXFP8 localK 为 64 的倍数。
算子不会隐式转换 dtype、打包权重或转置复制。MXFP8 域使用 `dtype="mxfp8"`，
调用时传 `alltoall_matmul(a, b, a_scale=sa, b_scale=sb)`。

调用在当前 NPU stream 上异步执行，Tensor 生命周期由框架跟踪；同一工作区切换 stream 时
先完成上一条 stream 的工作。每次调用按序提交跨 rank 屏障和融合 kernel，票号持续递增。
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

多机使用标准 torchrun rendezvous；`--init-method` 单独指定所有 rank 共用的 SHMEM endpoint。
省略时使用 `MASTER_ADDR` 与 `MASTER_PORT+1`，也可用 `ALLTOALL_MASTER_ADDR/ALLTOALL_MASTER_PORT` 指定。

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

## 当前验证记录

2026-12-02，在两台 Linux x86_64 / Ascend950 UBX 上验收。Torch / torch_npu 均为 2.12.0，
CANN 均为 9.2.T101（节点 A 编译时间戳 `20261114_020025358`，节点 B 为 `20261124_020025536`），
HNS 1825 固件为 30.5.2.18。使用固定 SHMEM 1.8.0、PI-on-chip=1，以及同一份 `group_size=8` wheel。
SDK 和完整 wheel 已在节点 A 重建；节点 B 安装相同 wheel，并通过原生扩展加载检查。

以下单机 8 卡、同组 UDMA 用例，所有 rank 均通过独立 CPU 参考的完整输出校验：

| dtype | M | N | K | window_rows | ring_slots |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 529 | 512 | 2048 | 512 | 4 |
| MXFP8 | 529 | 512 | 2048 | 512 | 4 |
| BF16 | 1057 | 528 | 2048 | 256 | 2 |
| BF16 | 529 | 528 | 2056 | 512 | 4 |
| MXFP8 | 1041 | 528 | 512 | 256 | 2 |
| MXFP8 | 1041 | 512 | 1024 | 512 | 3 |
| MXFP8 | 1041 | 512 | 1536 | 256 | 2 |
| MXFP8 | 1041 | 512 | 6144 | 512 | 4 |

以下两机各 8 卡、共 16 个 rank 的用例，同组 UDMA、跨组 RDMA，
也均通过全部 16 个 rank 的完整输出校验：

| dtype | M | N | K | window_rows | ring_slots |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 529 | 512 | 4096 | 512 | 4 |
| MXFP8 | 529 | 512 | 4096 | 512 | 4 |
| BF16 | 1057 | 528 | 4096 | 256 | 2 |
| MXFP8 | 1057 | 528 | 1024 | 256 | 2 |

后两项使用 5 个窗口、2 个槽，覆盖跨组 RDMA 的槽复用、credit 回收和尾窗。

每个精度用例同时覆盖自动分配输出、`out=`、临时输入、当前 stream 的生产/消费、
切换 stream、连续异步提交和多轮复用。另已通过：

- 同一 8 卡作业先销毁 BF16 域，再创建不同形状的 MXFP8 域；重复初始化、嵌套上下文、
  显式生命周期，以及错误分组、错误形状、输出重叠、梯度输入的拒绝与后续正常调用。
- 原有 `alltoallv_gmm`、`gmm_alltoallv` 及其组合，在 EP2 / EP8 各 3 个小规模精度用例，共 6 项。
- Torch 2.12 环境下，已安装扩展的 6 项 Tensor/Meta 契约测试。

此前 Torch 2.13 环境的完整构建与 135 项构建/打包、27 项 CPU/ATen 回归、6 项 Meta 测试也已通过。
这些记录用于接口正确性验收；示例计时包含屏障与 Torch 提交，未据此宣称相对原 C++ 算子的性能变化。

部署问题单独记录：最初节点因 RoCE `NO-CARRIER` 无法初始化拓扑；更换节点后已完成上述设备验证。
节点 A 的单机 16 卡尝试在物理 NPU 12 创建 RDMA QP 时遇到驱动 `DlHalResAddrMapV2` 失败，
尚未进入融合 kernel；因此单机 16 卡、`group_size=8` 的该次尝试不能计为通过。
两机各使用物理 NPU 0～7 的验证已避开该设备，并实际完成跨组 RDMA。
