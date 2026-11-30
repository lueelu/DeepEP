<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# 架构与源码组织

DeepEP 的 Python 接口处理参数、路由 handle 和框架流依赖。C++ Host 层配置和启动设备 kernel，设备执行 token 通信与归并。模型侧提供路由、专家计算及与通信路径匹配的乘权操作。下文的 HT 和 LL 专指 A5 1D PoD 的 `mesh_clos` 后端。

## 调用链

```text
deep_ep.Buffer / deep_ep.ElasticBuffer
    → deep_ep/buffer.py / deep_ep/buffers/elastic.py
    → deep_ep/_machine.py（构造时选择）
    ├── mesh_clos → deep_ep/backends/mesh_clos/ → _C → csrc/ops/ → csrc/kernels/
    ├── global_clos → Direct UDMA ┐
    └── mesh_pcie   → Direct MTE  ┴→ deep_ep/backends/direct/ → _clos_C → csrc/direct/
```

Mesh+Clos 的 `csrc/bindings/module.cpp` 注册运行时和算子入口，`csrc/ops/` 校验参数、配置 tiling 并启动 kernel。Direct 在 `csrc/direct/bindings/` 注册入口，由其 `ops/` 和 `kernels/` 实现通信。两个后端共用 SHMEM SDK。 [后端和二进制说明](machine_backends.md#源码和生命周期) · [构建指南](build.md)

## 模块职责

| 路径 | 职责 |
| --- | --- |
| `deep_ep/__init__.py` | 公开对象导出 |
| `deep_ep/buffer.py`、`deep_ep/buffers/elastic.py`、`deep_ep/_machine.py` | V1/V2 公开入口、机型选择和后端感知的 V2 容量计算 |
| `deep_ep/backends/mesh_clos/` | V2 HT/LL 参数、路由和容量，V1 资源接口 |
| `deep_ep/backends/global_clos/`、`deep_ep/backends/mesh_pcie/` | 选择 Direct 引擎，Atlas 350 同机与映射校验 |
| `deep_ep/backends/direct/`、`csrc/direct/` | 共用的 V1/V2 Python、C++、MTE 与 UDMA 设备实现 |
| `deep_ep/buffers/legacy.py`、`deep_ep/_config.py` | V1 兼容导入和公开配置 |
| `deep_ep/_native.py` | 原生扩展延迟加载与 SDK 身份校验 |
| `deep_ep/_runtime.py` | 进程级资源 owner、框架通信流和进程组协调 |
| `deep_ep/utils/event.py` | NPU 事件、流等待与 Tensor 引用管理 |
| `csrc/bindings/module.cpp` | Python/C++ 注册入口 |
| `csrc/runtime/session.hpp/.cpp` | SHMEM 初始化、对称工作区、屏障与销毁 |
| `csrc/ops/` | Notify、HT 和 LL 的 Host 封装 |
| `csrc/kernels/` | Device 实现、启动声明和共用布局 |
| `cmake/`、`build_support.py` | 依赖校验、Host/Device 编译和安装 |
| `experiments/megamoe/` | MegaMoE 量化推理、BF16 推理与训练的 Python 接口、融合算子及构建和测试工具 |
| `experiments/ep_gmm_fused/` | 两类通信计算融合算子、UDMA 运行时封装及独立测试 |
| `tests/`、`benchmarks/` | 正确性验证、测试参考及测量工具 |

设备文件导航见 [csrc/kernels/README.md](../csrc/kernels/README.md)。

## 高吞吐路径

fresh dispatch 先运行 Notify，计算接收计数、转发与归并元数据，再分配输出并搬运 payload。cached dispatch 使用同一 Buffer 的合法 handle，复用既有路由。展开布局保留每个有效专家槽位，包括重复路由；hidden、FP8 scales 和权重按各自格式搬运。

专家计算保持 dispatch 给出的行顺序。HT combine 根据 handle 汇总专家输出，可选地通过独立通道回传权重，不自动对 hidden 乘 gate。Session 的固定前半区用于 Notify/dispatch，后半区用于 combine；路由元数据和返回 Tensor 另有框架存储。支持范围和容量约束见 [Elastic 接口](elastic.md)。

## 低时延路径

LL 通过同一组 dispatch/combine 方法进入独立 kernel。fresh dispatch 按 shape、token 容量上限和调用选项选择 LL，随后校验工作区大小。combine 按 handle 的路径执行。LL 使用固定 8 GiB 对称工作区，保留路由元数据供 combine 复用。

使用显式 rank/world_size 时返回容量缓冲区。可选地传入已有 Gloo/HCCL EP group 并允许 CPU 同步，可通过该组汇总计数、返回精确接收行数；payload 仍由 SHMEM 和 LL kernel 传输。内部计数、路由表和有效区域由 LL 实现管理，不能按 HT 的字段与布局解释。

## 资源与完成关系

各 Buffer 管理自己的运行时、SHMEM 工作区和在途资源。Direct 的同设备 Buffer 共用通信流。调用方管理设备和进程组。

所有 rank 以一致顺序执行通信与显式销毁。事件为消费流建立数据依赖；Python 方法返回和向流添加等待都不等于 CPU 已观察到设备完成。详细约束见 [API 与运行时](api.md)。

## MegaMoE 融合流程

MegaMoE 将 Dispatch、GMM1、SwiGLU、GMM2 和 Combine 融合到一次前向调用中。量化推理使用 `fp8_fp4_mega_moe()`，BF16 推理与训练使用 `bf16_mega_moe()`。两者共用 `SymmBuffer`、Host 扩展和 SHMEM 运行时。MegaMoE 的缓冲容量与初始化约束见[模块 README](../experiments/megamoe/README.md)。

BF16 推理在源 rank 归并时乘路由权重。训练在 GMM2 前乘权，并通过 PyTorch autograd 计算输入、路由权重和专家权重的梯度。每次训练前向独立持有反向所需状态，Plan 可跨调用复用临时 workspace。两种乘权方式和保存配置见 [BF16 接口](../experiments/megamoe/README.md#bf16-接口)。

## 通信计算融合算子

EpGmmFused 在 `deep_ep_experimental.ep_gmm_fused` 下提供 AllToAllV → GMM 和 GMM → AllToAllV。模块使用根 Session 的可选 UDMA 入口管理通信域，通过独立开关构建；输入路由、工作区和进程组生命周期见 [EpGmmFused 文档](../experiments/ep_gmm_fused/README.md)。
