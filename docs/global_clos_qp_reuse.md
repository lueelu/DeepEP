# Global Clos 的 XOR 调度与按需建立 QP0

Global Clos 的 Direct UDMA 自动 rank 调度在初始化时一次性预留所有可达的发送策略。
同一对 rank 尽量双向使用相同的 QP 编号，切换核数时复用已有通道。启动算子无需再次建链。
V1 `Buffer` 和 V2 `ElasticBuffer` 共用这套策略，无需设置环境变量。

## 每个 rank 的预留数量

表中每个非自身 `(peer, QP)` 计一条逻辑通道。以 DeepEP `7fca514` 为改动前基线，
两列都包含该版本自动调度所需的所有核数、Dispatch 和 Combine 的并集。
数值来自离线枚举。设备上的物理 SQ 数、初始化耗时和带宽需要单独测量。

| EP | 原有通道 | 当前通道 | 其中使用 QP0 | 降幅 |
|---:|---:|---:|---:|---:|
| 16 | 107 | 44 | 4 | 58.88% |
| 32 | 84 | 31 | 4 | 63.10% |
| 64 | 283 | 94 | 8 | 66.78% |
| 128 | 571 | 190 | 16 | 66.73% |
| 256 | 1,147 | 382 | 32 | 66.70% |
| 512 | 3,224 | **894** | **64** | **72.27%** |

[自动策略](../deep_ep/backends/direct/udma_policy.py) 根据 EP、通信核数和行宽枚举
`rank:P:W:Q`。P 是每组负责的最大 peer 数，W 是每个 peer 的发送核数，Q 是每个发送核使用的 QP 数。
[Host 预留](../csrc/direct/runtime/udma_qp_reservation.h) 对每个 peer 取两端和所有计划的掩码并集。
只有发送方确实用到 QP0 时才置位。提交前会检查所选计划是否在预留范围内。

## EP512 的两档发送策略

| 启动 AIV 数 | 发送 AIV 数 | P | 最后一个发送核的 peer 数 | 发送核使用的 QP |
|---|---:|---:|---:|---|
| 8～30，偶数 | 8 | 64 | 63 | 0～7 |
| 32～64，偶数 | 32 | 16 | 15 | 0～31 |

16 核调用仍启动 16 个 AIV。前 8 个 AIV 使用与 8 核调用相同的发送计划，余下的 AIV 可参与元数据、
自拷贝等工作。自动策略只预留 `rank:16:1:1;rank:64:1:1`。若保留 P32 独立档，所有计划取并集后
每个 rank 还需额外预留 127 条。

[公共调度代码](../csrc/direct/common/udma_schedule.h) 把 `d = rank ^ peer` 排成 16～511、1～15。
排除自身对应的 0 后，每个非自身 peer 恰好出现一次。交换 rank 与 peer，d 保持不变。
以第 g 个 P64 组为例，P16 计划把它的四段依次交给下列 QP。

| 组内位置 | 0～15 | 16～31 | 32～47 | 48～63 |
|---|---:|---:|---:|---:|
| P64 | g | g | g | g |
| P16 | g | g+8 | g+16 | g+24 |
| rank 0 的首组目标 | 16～31 | 32～47 | 48～63 | 64～79 |

最后一组只有 63 个 peer，最后一段的 15 个 peer 由 QP31 负责。两档各需 511 条通道，
其中每个原有 QP 保留前 16 条，因此并集大小为 `511 + 511 - 8 × 16 = 894`。
如强制所有 peer 都建 QP0，还需补上 `511 - 64 = 447` 条。

## 其他 EP 的映射

| EP | 自动计划的分组方式 |
|---:|---|
| 256 | P32 拆成两个 P16，组 g 的前半沿用 QP g，后半使用 QP g+8。两档共用 128 条，合计 382 条。 |
| 128 | P16 拆成两个 P8，组 g 的后半使用 QP g+8。 |
| 64 | P8 拆成两个 P4，组 g 的后半使用 QP g+8。 |
| 32 | P4 使用相同的双向 QP 编号。 |
| 16 | P2/W1 保留连续两项。P2/W2 按 P4/W2 的分组拆半，每个 peer 的两个发送核分别使用独立 QP。 |

只对 `UseXorOrder` 列出的 EP 和 P 使用 XOR。其他自动计划沿用循环顺序，照常按需预留两个方向的 QP。
例如 EP120 的每个 rank 需要 667 条通道。手动调度、调优会话和 token 调度保留原来的预留规则。
`bench_fast_sweep.py` 使用调优会话，不能用其通道数核对上表。

## 数据与同步约束

- [发送核](../csrc/direct/kernels/common/udma_shared_sender.h) 通过 `WorkerPeer` 反解 Host 的 `Owner`。
  同一次调用内，每个 QP 由一个发送核独占。W2 通过不同 lane 切分行或通道。
- Dispatch 仍按实际 peer 查询前缀及输出地址，直接写入接收张量。
  紧凑 Combine 使用原回传槽位，按 `token_capacity × min(EP, 预留 topk)` 分配。
  QP 编号不参与行偏移计算。原有 UB 窗口、WQE 批次、完成信号和屏障顺序保持不变，辅助核仍参与同步。
- 本仓锁定的 SHMEM `c81ee551` 提供 `aclshmemx_set_udma_explicit_qp_masks`。
  self 掩码必须为零，每个远端掩码必须非空，且两端一致。未建立的 QP 没有可用的队列上下文。
  发送、完成标记和 quiet 都要使用选定的 QP。对未建 QP0 的 peer，不能使用依赖默认 QP 的 UDMA 操作。
  修改同步后端或增加控制通信时，需要重新检查是否依赖 QP0。

## 验证与日志

按[构建指南](build.md)同步 SHMEM 子模块，重编 SDK 和 DeepEP wheel，所有 rank 使用一致的版本。
离线测试覆盖发送核归属、掩码对称、通道计数、未预留档位拒绝和 8/16/32 核切换。

```bash
python -m pytest -q tests/api/test_clos_compatibility.py tests/clos/test_fast_sweep.py
```

在每台机器上设置 SHMEM 日志目录，使用自动策略创建新的 Buffer 后，按每个 rank 的首次初始化核对日志。

```bash
export SHMEM_LOG_LEVEL=INFO
export SHMEM_LOG_TO_STDOUT=0
export SHMEM_LOG_PATH="$(mktemp -d)"
# 在当前环境运行 Global Clos 用例
grep -hF 'Create hcomm channels success' "$SHMEM_LOG_PATH"/aclshmem_*.log
```

EP512 应看到 `totalChannelNum = 894`、`explicitQpMasks = 1`、`qp0Channels = 64`。配置上限 `qpNumPerPeer` 仍为 32。
实机验收应在同一 Buffer 交替调用 8、16、32 核，覆盖复用与重建、fresh/cached Dispatch、
带权和无权 Combine、两种 expand 布局。均匀和偏斜路由分别与独立参考结果比较，
并记录最慢 rank 的初始化和完整 API 耗时。
