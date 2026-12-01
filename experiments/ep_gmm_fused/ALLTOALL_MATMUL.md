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

## 当前验证记录

2026-12-01，Linux x86_64 / Ascend950 UBX / CANN 9.2.T101 / Torch 2.13.0 /
torch_npu 2.13.0，编译 `group_size=8`：

- 固定 SHMEM 1.8.0 HNS_1825 SDK 与包含三个融合算子的完整 wheel 构建、安装通过。
- `tests/runtime/test_build.py` 和 `test_ep_gmm_fused_build.py`：135 项通过。
- 已安装扩展的 `test_alltoall_matmul.py`：6 项通过。
- 既有 `test_regressions.py` 的 CPU/ATen/Meta 回归：27 项通过。
- 8 卡 BF16 作业在 SHMEM 初始化阶段失败：亲和 RoCE 网口为 `NO-CARRIER`，且没有现成 rootinfo，
  SDK 报 `No usable affined RoCE IP address`。尚未执行融合 kernel，未获得设备精度或性能结果。
- MXFP8、多卡异步/stream 行为、跨组 RDMA 以及已有 GMM 算子的设备回归仍待可用链路环境验收。
