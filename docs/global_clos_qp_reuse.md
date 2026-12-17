# Global Clos 的 XOR 调度与按需建立 QP0

2026-12-17 · 设计基线 · DeepEP `b4adf14e` / SHMEM `5dd4c371`

配套分支为 DeepEP `global-clos-xor-qp-reuse` 和 SHMEM `udma-on-demand-qp0`。DeepEP 的子模块和 SDK 校验均锁定 SHMEM `c81ee551`。

目标是缩短共享 Jetty 的初始化，保留原来的 AIV 分工、WQE 提交和同步行为。优化分两层。DeepEP 让正反向和不同核数复用同一批通道。SHMEM 允许显式指定 QP 的调用方仅在确实需要 QP0 的 peer 上创建它。两层可以分别对照。

## 1. 每个 rank 预计能少建多少通道

下表按 Global Clos、direct UDMA、共享 Jetty、自动 rank 调度枚举。每个 rank 对所有非自身 peer 分别统计预留的 QP 编号，跨方向、跨策略取并集。每个不同的 `(peer, QP)` 计一条，按需列仅计实际发送用到的 QP0，其余列按表头计入控制预留。表中是离线计算的逻辑通道数，物理 SQ、初始化耗时和带宽要分别测量。

| EP | 原始 | 原顺序仅取消强制 QP0 | 仅 XOR 同号，保留 QP0 | 再跨策略复用，保留 QP0 | 复用且按需 QP0 | 相对原始降幅 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 107 | 100 | 67 | 55 | **44** | 58.88% |
| 32 | 84 | 61 | 58 | 58 | **31** | 63.10% |
| 64 | 283 | 236 | 177 | 149 | **94** | 66.78% |
| 128 | 571 | 476 | 357 | 301 | **190** | 66.73% |

[自动策略](https://github.com/lueelu/DeepEP/blob/b4adf14e8e5195a57b354c177830bd8cba8c5174/deep_ep/backends/direct/udma_policy.py#L110-L125) 会在初始化时一次性覆盖各个支持的发送策略。即使本次只执行 8 核，也可能为 32 核的调度提前建链。预留量取决于使用了哪些不同的 QP 编号，不能把各次调用的通道数直接相加。

## 2. 把正反向和不同核数的通道复用起来

当前发送核按从本 rank 的下一个 rank 开始的顺序分组。交换源和目的后，同一对 rank 往往分到不同 QP。切换每组 peer 数 P 后，组号又会变化。[Host 预留逻辑](https://github.com/lueelu/DeepEP/blob/b4adf14e8e5195a57b354c177830bd8cba8c5174/csrc/direct/runtime/udma_qp_reservation.h#L87-L96) 会保留所有出现过的编号。

改法分两步。

1. **正反向同号。** 用按位异或 `d = rank ^ peer` 分组。交换两端，d 不变。两端各用自己的同号 QP，保留 SHMEM 原有的双向预留检查。
2. **跨核数复用。** 当发送 AIV 从 8 个增加到 16 个时，原组的前半留给 AIV i / QP i，后半交给新增的 AIV i+8 / QP i+8。切换发生在两次算子调用之间，一次发送过程中 AIV 不换逻辑 QP。

### EP128 示例

将 d 排为 16～127、1～15，跳过自身。以 rank 0 为例，d 就是目标 rank。其他 rank 用 `peer = rank ^ d` 还原对端。

| 8 核原分组 | 32 核保留给原发送核 | 32 核交给新增发送核 |
|---|---|---|
| QP0 负责 16～31 | QP0 负责 16～23 | QP8 负责 24～31 |
| QP1 负责 32～47 | QP1 负责 32～39 | QP9 负责 40～47 |
| QP2～6 各负责 16 个对端 | 原 QP 各保留前 8 个 | QP10～14 各接手后 8 个 |
| QP7 负责 1～15 | QP7 负责 1～8 | QP15 负责 9～15 |

| rank 0 ↔ 16 | 8 核，0 发 16 | 8 核，16 发 0 | 32 核，0 发 16 | 32 核，16 发 0 | 每端预留 |
|---|---|---|---|---|---|
| 当前 | QP0 | QP6 | QP1 | QP13 | 4 条 |
| XOR 分组复用 | QP0 | QP0 | QP0 | QP0 | 1 条 |

rank 0 ↔ 24 在 8 核时用 QP0，在 32 核时用 QP8，因而每端仍需两条。保留全量 QP0 时，EP128 每个 rank 共需 **127 + 111 + 63 = 301 条**。其中 127 条为全部非自身 peer 的 QP0，111 条为 QP1～7 在 8 核时负责的对端，63 条为 QP8～15 新接手的对端。前 8 个 QP 在 32 核时使用的对端均已覆盖。

按需建立 QP0 时，只有 16 个 peer 仍要用 QP0，省去另外 111 条。8 核的 127 条加上新增发送核的 63 条，共 190 条。8 个原有发送核在 P8 档最多保留 8 × 8 = 64 个 peer，其余 63 个必须换到新增 QP。这给出了固定发送分工和单核单 QP 下的下界。按需指初始化时按所有可达计划的并集创建，运行时不临时建链。

## 3. 不同 EP 的分组

| 优先级 | EP | 保留现有发送策略 | 映射调整 |
|---|---|---|---|
| 第一批 | 128 | 8 核用 8 个发送核、P16，32 核用 16 个发送核、P8 | 按上表拆分 |
| 第一批 | 64 | 8 核和 32 核 Dispatch、8 核 Combine 均为 P8，32 核 Combine 为 P4 | d 依次为 16～63、1～15。将每个 P8 组拆成两个 P4 组，末组少一个对端 |
| 第二批 | 32 | 8 核、32 核均为 P4，8 个发送核 | d 依次为 16～31、1～15。只需正反向同号 |
| 单独验证 | 16 | 保留 P2/W1、P2/W2、P4/W2，Q 均为 1 | 按 W 区分分组。P2/W2 从 P4/W2 各组保留前两项，后半交给新增的两个发送核，跳过 self |

P 表示每组最多负责的 peer 数，W 表示每个 peer 由几个发送核分工，Q 表示每个发送核使用几个 QP。EP16 的 W2 表示两个发送核各用一个 QP。EP120 等非 2 的幂规模先保留原映射，直接套用 XOR 可能生成越界的 peer。

EP16 的 P2/W1 依次让 QP0 负责 d=1～2、QP1 负责 d=3～4。P4/W2 让 QP0、QP1 共同分工处理 d=1～4。P2/W2 让 QP0、QP1 分工处理 d=1～2，将 d=3～4 交给 QP8、QP9。其他组同理。只按 P 判断会混淆 P2/W1 和 P2/W2，无法达到 44 条。

### 均衡路由的边界

每个对端都发送 100 行时，EP128 的 8 个发送核负载为 7 × 1600 行和 1 × 1500 行，32 核配置下的 16 个发送核负载为 15 × 800 行和 1 × 700 行。原方案和 XOR 一致。XOR 将同一发送核的对端集中到同一台机器，实际耗时还受各条路径的服务速度影响。

一个反例是对所有非自身 peer，d=16～23 时发送 150 行，d=24～31 时发送 50 行，其他发送 100 行。每个 rank 收发各 12700 行，向每台远端服务器均发送 1600 行。Rank3 在 P8 下最忙核从 1000 行变为 1200 行，在 P16 下从 1800 行变为 1600 行。这里比较的是构造输入的负载，不能换算为实测性能。

## 4. SHMEM 的修改和能力边界

- 旧接口 `aclshmemx_set_udma_peer_qp_masks` 继续要求非自身 peer 保留 QP0。新增 `aclshmemx_set_udma_explicit_qp_masks` 供可逐笔指定 QP 的直接 UDMA 调用方使用。新模式下每个非自身 mask 至少选中一位，允许 bit 0 为零。两种接口均复制输入，传入 `nullptr, 0` 恢复全量模式。后续成功设置覆盖之前的设置，失败保留原配置。
- 校验 QP 范围、self 为零、非自身非空、跨 rank 模式相同且双向掩码一致。保留 Relay 限制。启动时通过原配置交换区分全量、传统稀疏及显式稀疏。配置在初始化成功后冻结，最后一个实例退出后重置。
- 直接建链按 mask 逐位创建，设备表仍按 `slot × qp_num + qp` 索引。未选条目保持空，不将未建的 QP0 静默指向另一个发送核的队列。共享 Jetty 时生产者独占 SQ，不能在默认控制路径中再引入一个并发写者。
- 默认 UDMA Put/Get、原子操作、默认 quiet 以及使用默认 UDMA 的集合操作可能直接访问 QP0。显式模式下禁止对缺少 QP0 的对端发起此类操作。想用它们应显式保留 bit 0，或走旧接口。指定 QP 的全局 quiet 要求该 QP 在所有目标存在。仅删除初始化校验可能导致访问空表项、漏等或挂起。
- DeepEP 发送和 quiet 传递具体 QP，初始化和销毁的 Host 控制屏障走 bootstrap。当前 Ascend 950 的 `aclshmemx_sync_vec_all` 经 V3/V4 在对称内存中发布和等待信号。更换同步后端或添加新的控制通信时，要重新核对 QP0 依赖。

## 5. DeepEP 接入和回退

在创建 Buffer 前设置 `DEEPEP_CLOS_QP_MODE`，各 rank 保持一致。自动 rank 调度、共享 Jetty、有效预留计划采用下表。手动、调优会话、token 调度及未开启共享 Jetty 的路径保持原行为。

| 模式 | peer 映射 | QP0 | EP128 通道数 |
|---|---|---|---:|
| `legacy` | 原顺序 | 全量 | 571 |
| `xor` | 支持的档位用 XOR 及跨策略复用 | 全量 | 301 |
| `on_demand`，默认 | 同上 | 按预留并集 | 190 |

EP120 等未覆盖规模保留原顺序，按需模式仍按正反向取并集。模式参与进程内实例兼容性判断。Host 和 Device 必须成套重新构建，所有 rank 使用一致版本，切换方案前销毁旧 Buffer 并重新初始化。回退到 `legacy` 可以验证原始映射，但构建仍需含新接口的 SHMEM。

### 数据所有权和同步

- Host 的 `QpReservation::Mask` 调用 `Owner`，Device 的 `SenderT` 用 `WorkerPeer` 做逆映射。固定 rank 后 XOR 是双射，排除 d=0 可覆盖每个非自身目标一次。W2 按原来的 worker lane 划分不重叠的行区间。发送核 i 独占本端 QP i。每个 peer 的地址、原始来源、行偏移和 self copy 的写入者保持不变。
- 沿用 `MakeDispatchWorkspaceLayout` 和 `MakeCombineWorkspaceLayout`。UDMA 信号从基址开始，每个来源 512 B，前后各 256 B 分别放完成和压力槽。Dispatch 的接收前缀、可选 x、src_idx、可选 top-k 索引及权重、scale 及其输入暂存按原行宽和容量顺序分配，各段 32 B 对齐，已发布的 x 仍直接写目标 GM。Combine 基址按 512 B 对齐，x 和可选权重区保留 EP × token 行容量和 32 B 对齐行宽。没有新增的对称堆、GM 或指针表。
- UB 沿用 WQE 区 [0,2048)、描述符 [2048,3072)、后续每 peer/QP 的 128 B 头部。压力请求使用预留的第二个头部位置。索引和元数据从原 `DispatchLiveSendUbBytes` 等函数计算的边界起放置。保留 SIMT 构造、MTE3 提交、事件等待和暂存区复用顺序。只在生成 peer 列表时做整数运算。
- 所有启动 AIV 按原顺序进入 Begin 及跨 rank 同步。发送者沿用 Publish、WaitIncoming 和 Quiet。空闲核仍参加原有屏障。保留发送核数量、每核容量、visit、批量提交、helper、自拷贝和多 Buffer 生命周期。

## 6. 风险和验收

1. **估算与实机。** 每机连续 16 rank、每对 peer 的有效载荷相同时，两种映射向每台远端机器都发送 16 个 peer 的数据。EP128 在 P16/P8 每个相同访问位置分别对每台远端机器覆盖 1/2 个目标。真实 AIV 进度独立，按专家或 rank 均衡不能保证每个源到每个目的等量。测试应覆盖均匀、偏斜和空 peer，分别统计最忙核、跨机吞吐和发送长尾。
2. **物理 SQ。** 12 月 16 日的两组 HCCL AllToAll 样本中，本机 16 个 rank 的 SetJettyInfo 记录均为 Die1 FE2。DeepEP 实际选路须用 SHMEM 日志核对。按单个 rank 和一次初始化统计 `Build UDMA channel from resolved route` 的 (peer, QP, planeId)，用 `udma shared jetty state map` 的 state_idx 核对 SQ。单 Die 不能保证同一 QP 的所有 peer 使用同一物理队列。
3. **正确性。** 离线验证所有 rank 的映射互逆、mask 对称、预留覆盖、QP0 取舍和不支持档位回退。实机先验证 Buffer 初始化、复用、销毁重建和多实例，再用独立 golden 检验 fresh/cached Dispatch、带权及无权 Combine、同一 Buffer 交替 8/32 核。EP16 在 hidden 2048 两侧覆盖 W1/W2。
4. **性能。** 在相同拓扑、输入、种子下分别以三种模式启动独立进程。DEBUG 用于核对路由，计时关闭 DEBUG。每轮统计最慢 rank 的 Buffer 初始化、建链就绪和完整 API 时间，成功轮次统计中位数及长尾，超时单列。记录 StateFlushes、ShortFlushes 和每个发送核实际字节。通道降幅无法直接换算为耗时降幅。

### 复核运行配置

使用配套 SHMEM 重编 SDK 和 DeepEP 的 Host、Device、wheel。每台机器在启动同一作业前选择相同的模式。按下例设置后运行原有的 Global Clos 用例，初始化完成后检查本次作业日志。

```bash
export DEEPEP_CLOS_QP_MODE=on_demand
export SHMEM_LOG_LEVEL=INFO
export SHMEM_LOG_TO_STDOUT=0
export SHMEM_LOG_PATH="$(mktemp -d)"
# 在当前环境启动原 DeepEP 用例，创建新的 Buffer 后再执行下面的查询
grep -hF 'Create hcomm channels success' "$SHMEM_LOG_PATH"/aclshmem_*.log
```

预期 EP128 的 `totalChannelNum` 和 `qp0Channels` 在 legacy、xor、on_demand 下分别为 571/127、301/127、190/16。EP64 分别为 283/63、149/63、94/8。这里的 `qpNumPerPeer` 始终是配置上限 32。成功日志位于通道就绪检查和 UDMA 设备表构建之后。若实测偏离先检查实际加载的 SHMEM 和 wheel、调优开关、自动策略以及是否混入其他实例的日志。

### 验证范围

Host 离线联测覆盖 EP8、16、32、48、64、120、128、256 的三种模式，逐个 rank 比对预留位和筛选后的建链请求。测试使用真实的分组及 mask 逻辑，模拟 bootstrap 和建链调用，未创建真实 HCOMM 通道。EP120 仍用原顺序，默认模式从 754 条降至 667 条。实机编译、精度、可用性和耗时仍需在 Ascend 950 集群验证。
