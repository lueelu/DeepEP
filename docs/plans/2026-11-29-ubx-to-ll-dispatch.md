# TileXR UBX Dispatch 迁移至 DeepEP LL Dispatch

日期：2026-11-29。状态：已接入首版代码，进行代码 review 和 Host 检查。按用户安排，本机不执行 CANN 编译或 NPU 测试，由用户在另一环境拉取候选代码验证。本文同时记录已确认方案、实际实现和后续工作。

## 1. 本轮范围

目标仓库为 `/users/hzy/workspace/DeepEP`。在原 LL **RDMA/RoCE Dispatch** 调用链中采用 UBX 通信方案，包括 RDMA 模式下 EP16 的纯机内情况。公开 `ElasticBuffer.dispatch()`、现有 LL 测试入口和 SHMEM 通信域保持不变，不新增后端选项或独立初始化。

已确认的实现选择：

- 保持公开 LL 的 shape 接口：EP16/32/64/128/256、`0<B<=M<=256`、native top-k 上限32，以及原 shape、UB、工作区检查允许的 BF16/FP8 配置。本轮运行另有每核 staging 容量前提，见第5节。ST 的 K 上限16不等同于公开接口上限。FP8 scales 保持 FP32/INT32 位模式。
- 复用原 EP group/显式 rank-world、bootstrap endpoint、rank 顺序、SHMEM Session、机内映射、ROCE QP/MR。直接扩大同一 Session 的分配和注册范围，不建立 TileXR communicator、第二套 SHMEM 或自管 QP。
- 自有 RDMA/SGE 接口已通过 PR #1 合入，但本轮明确保留 SHMEM 连续写路径。token 经 GM → UB → 已注册 GM 时直接密排，再调用原 `comm::Put` 批量提交，发送末尾按实际使用的 QP 统一 `comm::Quiet`。不混用两套队列状态，不新增输入 Tensor 的 MR 注册。
- 删除额外的整轮发送密排区，复用原每核128 KiB的 `ll_rdma_stage`。每核本轮所有远端包追加存放，直到末尾 Quiet 完成前不覆盖。当前测试负责确保能放下；保留原 Stage 边界断言，不新增分批回退、槽池或流控。后续测试框架按预期 buffer 大小调整通信空间申请。接收 landing 和 route 仍保留整轮空间。
- 沿用 LL 双 buffer；landing/route 同样有两份 bank。发送 staging 在当前 kernel 的 Quiet 完成后复用，不再保留两份 pack bank。bank 来自原0/1 magic，包 Flag 使用独立32位 Dispatch epoch。
- epoch 采用 `1→…→FFFFFFFF→1`，跳过0。首版不做回绕清理，接受稀疏旧 Flag 与新周期同值的已知风险，后续补齐。
- **Combine metadata 本轮完全延期。** 保留原五个 Tensor 的分配、形状及 handle 字段，kernel 不写入、不清零、不放置0值占位；Combine 不添加拒绝逻辑。五个字段为 `token_type`、`destination_index`、`relay_read_index`、`source_mask`、`source_weights`。本分支只验证 Dispatch，不执行 Combine 或 round-trip；最终版本须结合 Combine 方案补全。
- `send_counts`、专家计数、Dispatch payload/scales 和原有效行布局仍需生成。原 Python 返回 `(recv_x, None, None, handle, event)` 不变。
- 按后续人工调整，RDMA 分支移除原 LL Count 协议。计数从 UBX replicate4 路由在接收端重新生成，不再单独跨机发送 Count，也不调用 CountRetirement。最终输出的 Tensor 契约保持原样。
- 删除迁移初版新增的两次全核、全 rank Join，使用已有路由/数据 epoch 和本卡规划就绪依赖。连续 Dispatch 须按相同顺序执行，每卡下一次调用在上一次完整 kernel 完成后启动，bank 严格交替。
- 不再划分多模块验收检查点。本轮做集成代码开发和 review，设备编译、精度及性能由用户另一环境执行。

现有 `mte` 后端、HT、Direct 和 Combine 实现不因本次迁移改变。新 RDMA Dispatch handle 中的五个回传表内容未定义，不能将“未修改 Combine”表述为“新 Dispatch 已兼容 Combine”。

## 2. 基线与证据

| 用途 | 仓库/分支 | 基线提交 |
| --- | --- | --- |
| 目标 | `lueelu/DeepEP:feat/roce-support` | `433ecd2a25a34c82fd4f77668c4f722dace03cfe` |
| 算法来源 | `LingquLab/TileXR:UBX-dispatch-rdma-dual-landing` | `443c0696a4b27c97e09994a89e50227ac08d6ee2` |
| 参考 | `Choasp/DeepEP:feat/ubx-ep32-native-dispatch` | `8b56c85ab0ec85f254f8f3f490bf4a7098825ed7` |

主要文件：

- [公开入口及 handle](../../deep_ep/backends/mesh_clos/elastic.py)、[RDMA 适配](../../deep_ep/backends/ubx/elastic.py)、[Session](../../csrc/runtime/session.cpp)。
- [native 绑定](../../csrc/ops/low_latency.cpp)、[Host/JIT](../../csrc/kernels/ep/dispatch.hpp)、[原 LL 设备入口](../../deep_ep/include/deep_ep/impls/ep/dispatch.hpp)。
- [新增共享布局](../../deep_ep/include/deep_ep/layout/ep/ubx_dispatch.hpp)、[新增 UBX 调度](../../deep_ep/include/deep_ep/impls/ep/ubx_dispatch.hpp)、[原传输](../../deep_ep/include/deep_ep/comm/transport.hpp)。
- [原 LL ST](../../tests/elastic/test_ep_low_latency.py)、[新增 Host 布局测试](../../tests/elastic/test_ubx_dispatch_layout.py)。
- [来源入口](../../../TileXR-UBX/dispatch/dispatch-release/kernel/dispatch.cpp)、[来源 VectorEpoch](../../../TileXR-UBX/dispatch/dispatch-release/include/ubx/vector_epoch.h)。

目标硬件为现有构建支持的 Ascend950。来源 CANN 版本不能替代目标环境的版本确认。本机没有 CANN 编译器或 NPU，因此以下设备同步、缓存和性能结论仍需要硬件证据。

## 3. 调用链与职责

```text
原 LL ST / 模型调用
  → ElasticBuffer.dispatch / _dispatch_low_latency
  → 原 native dispatch_low_latency
  → 原 dispatch_jit / dispatch_body
      kRdma=true  → ubx_dispatch::Run
      kRdma=false → 原 MTE 实现
  → 原输出 Tensor、handle、事件
```

无需修改 Python/native 参数、`CommArgs`、176 B `DispatchArgs` 或 SuperKernel 参数布局。Host 和 device 都从共享 `ubx::Workspace(P, cores)` 计算新增区域。P 和活跃核数已由 Session 固定，原参数中的 SHMEM 基址足以定位新区域；不再按早期计划增加 `reservedAddresses[2]` 或布局描述 Tensor。

`Session` 扩大实际分配、SHMEM 注册和初始化清零的长度。公开容量仍为8 GiB，原两个4 GiB window、额外2 MiB尾部和旧 `ll_rdma_stage` 的偏移不变。新增地址由独立区域边界检查覆盖，原 LL 最终接收仍使用原 `comm::Check`。

## 4. 通信与数据格式

### 4.1 UBX 路由

物理主机按当前 Session 的每机16 rank 约定解释，不能另行推断物理连通性。

- 每个远端主机分两个8-rank payload组。源 `s` 发往 `(host, group)` 的落点为 `host*16 + group*8 + s%8`。
- 一个 token 命中同一 payload组内多个专家只传输一份跨机 payload；命中两组则各一份。多主机逐一遍历。
- **只合并连续命中段内相邻的两个源 token。** 不跨未命中的 token 配对。奇数尾包单独发送。
- 原 int32 `[B,K]` 路由采用 replicate4：每台主机四个4-rank组中的副本落点为 `host*16 + replica*4 + s%4`。中转核通过现有机内映射读取所在4-rank组的副本。
- 同机来源直接经 MTE 投递到最终专家暂存行；远端来源在8-rank落点读取紧凑包，再经 MTE 投递给该组内所有命中专家。
- 最终暂存行继续调用 `DispatchServerDedupDispatchOffset`。同一专家在路由中的先前出现次数给出 q；UBX 接收规划生成兼容 LL 的前缀，原 `RecvStage` 搬运框架据此决定公开输出行。

### 4.2 密排与到达标记

令 `F = data.headerPayloadOffset`，它包含 hidden、FP8 scales 及原对齐范围，不包含 Combine header。

| 区域 | 本轮格式 |
| --- | --- |
| 第一跳密排包 | 连续1或2个 F 字节 token，紧随32 B epoch Flag |
| 第一跳固定完成标记 | 每个256 KiB预留槽最后32 B；与正文及动态包尾分离 |
| 路由记录 | 32 B头保存 B；原 int32路由从+32开始；33 KiB记录末尾固定32 B Flag |
| LL 最终暂存 | 沿用原512 B分片，每片480 B数据+32 B Flag |
| Flag | 8个相同 uint32 epoch，逐字全等才就绪 |

发送核逐 token 将原 GM 的 hidden/scales 读入现有 UB hidden槽，直接按密排位置写入该核已有的注册 GM staging。无需两个完整 token 同驻 UB，也不将普通输入 Tensor 直接交给 NIC。每个源包仅占 `pair.count*F+32 B`，其中包尾 epoch 同时作为远端固定完成标记的发送源；本地不再预留256 KiB槽。原 LL UB 和 Stage 边界检查保留。

第一跳发送顺序：

1. GM → UB → 原 staging 构造紧凑正文和包尾，等待 MTE3完成。
2. 在当前核对应的同一 RC QP 上，依次 Put 正文及包尾、Put 固定完成标记，中间不 Quiet。完成标记使用该包尾32 B作为源，依赖同 QP 的 WRITE 顺序。
3. 继续追加后续包；跨目标 host/group 不重置 staging 写指针，不覆盖在途源。记录实际提交过请求的 peer。
4. 当前核的全部 route/payload Put 提交后，对这些 peer 的当前核 QP 各 Quiet 一次，再允许结束本轮并复用 staging。
5. 中转核先等固定完成标记，再核对本轮动态包尾，随后读取正文。发送完成不代表接收已消费，因此远端双 bank 保留。

固定完成标记解决正常轮次中 H/dtype/单双包变化导致包尾位置落在旧 payload 内的问题；不是回绕清理的替代方案。路由同样在同一 QP 上先提交正文，再提交固定 Flag；RouteTx 源保留到发送末尾统一 Quiet 完成。最终 MTE 投递分两次写：先写所有480 B数据片并等待完成，再发布所有32 B Flag。接收端采用现有不分配缓存的读方式并等待相应 MTE事件。

SDK scratch 复用静态 UB 布局中原 count.work 区域；RDMA 分支不再运行原 LL Count 协议。锁定 SHMEM 的 HNS_1825 Put 在返回前完成 WQE 的 UB→SQ 搬运和门铃准备，因此下一次 Put 可复用 UB scratch；它引用的 GM payload 则必须保持到 Quiet。当前无多 SGE、自管 SQ/CQ 或独立 QP。恢复的是批量 Put、末尾统一等待；普通 SHMEM Put 仍逐请求下门铃、每条 WQE 产生 CQE，并非来源的一次 doorbell、仅尾 CQE。SDK 在队列接近满时仍可能主动回收，不承诺其内部绝不轮询。

### 4.3 核角色与完整轮次

沿用 Session 固定的16至64合法偶数活跃核，前半发送，后半先中转再最终接收：

1. 每核读取独立 epoch，发送半核发布 UBX replicate4 路由；没有独立 Count 帧。
2. 各发送核提交自己的路由后继续发送，不等待路由 CQ、其他核或 rank；接收核逐来源等待本轮路由 epoch。
3. 发送半核执行同机发送、向原 staging 密排和远端批量发送，在全部提交后统一 Quiet。接收半核按来源 rank 分担路由直方图，只统计本目的 rank 的专家；在本卡 GM 发布各来源的计数及本轮 epoch。
4. 接收核0等待本卡计数到齐，按“本地专家、来源rank”顺序生成累计 send_counts，以及 int64 非累计 expert_token_nums。输出写回完成后发布本卡前缀就绪标记。所有接收核等待该标记，再分摊中转，完成后进入原接收任务循环。RecvStage 从 send_counts 读取前缀，不再读取旧 Count 工作区。
5. 所有最终 payload/scales 写入输出，原接收 Flag按原规则清理，各核排空自身流水，不广播全 rank 完成标记。
6. 各核写回自己的 epoch，然后返回原启动入口。

原先迁移新增的 Join0/Join1 及其全 rank 控制消息已删除。路由正文完成后才发布 epoch，读取者通过 LoadRoutes 等待；中转等待固定 commit 和包尾，最终接收等待分片 Flag。因此不要求所有 rank 同时进入 payload 阶段。发送源在原 staging 中追加，中转目的仍写整轮独占槽，不等待逐包消费确认，中转完成后才最终接收不会阻塞发送者。

正常轮次的复用依赖如下：A 开始 n+2，意味着 A 已完成 n+1；A 完成 n+1 需要读取所有 B 的 n+1 路由；B 发布 n+1 路由说明 B 已开始 n+1，而同 stream 顺序启动保证 B 的完整第 n 轮已结束。因此 A 复用第 n 轮 bank 时，所有消费者已完成第 n 轮。每轮必须无条件获取全部来源路由，空接收 rank 不能省略该步骤。源码分析覆盖普通 Dispatch-only 路径；SuperKernel 融合子入口必须由调用方保证同样的全核调用边界，当前未验证其调度。Combine 混用和 epoch 回绕不在此证明范围内。

SHMEM Put/Quiet、本卡 PlanCountsReady/PlanPrefixReady、MTE/V/S 依赖和末尾 PIPE_ALL 均保留；没有新增外部 barrier 或替代的全 rank 握手。QP 仍按原物理 AIV 编号使用。

### 4.4 接收规划与实现来源

新的计数流程对应来源 UBX 的 `CountSource → PublishDenseCount → BuildDensePrefixes/PublishDenseOutput`：从已接收路由统计本目的 rank 的专家命中，在本卡汇合，生成密排行位置。为覆盖 LL 的可变 EP/B/K，不照搬来源固定 EP32 的核号和尺寸。本版采用标量直方图与前缀转换，来源的 Vector histogram/scan 优化尚未移植。

各接收核负责 `source = receiver_id + n * receiver_count`。每个来源的路由头提供实际 B，统计全部 B×K 项；不能用去重后的跨机包数或相邻配对包数代替专家命中数。无来源任务的接收核仍发布完成 epoch；无接收行的 rank 输出全零前缀及专家计数。

本卡计数矩阵以来源为行，行宽按32 B对齐。接收核0将它转成专家优先、来源次序的 inclusive prefix，再计算各专家总数。两类输出分别保持 int32 和 int64，输出行仍按专家、来源、原路由顺序排列。旧 LL 的 CountStageBegin/Send/Recv/Cumsum/Finish 和 CountRetirement 均不在新 RDMA 调用链上；普通 MTE 后端保留原协议。

| 环节 | 当前来源 |
| --- | --- |
| 通信域、QP/MR、机内地址映射 | DeepEP LL Session/SHMEM |
| replicate4 路由、双8卡落点、组内去重、相邻配对、中转 | UBX 调度，经 LL 连续 Put/Quiet 适配 |
| 接收计数、专家总数、前缀 | UBX 接收路由规划，转换成 LL 输出契约；不再跨机发送 Count |
| 最终通信槽位和输出顺序 | LL 布局 |
| 最终 payload/scales 接收 | LL RecvStage 搬运框架，使用 UBX epoch 和新前缀 |
| ping-pong bank | LL magic；新增 UBX 区域同样双 bank |
| 全核/全rank两次 Join | 已删除；由按需 epoch 等待和双 bank 跨轮依赖替代 |
| Combine metadata | 延期，不生成 |

## 5. 双 buffer 与空间预算

原 bank magic 保留在 **window0 内的固定32 KiB前缀**，不是与两块 window 并列的第三块分配：

```text
SHMEM base + core_id * 512，固定地址，不加 window_offset
  +0  ... +31  原0/1 magic，Dispatch/Combine按原规则更新
  +32 ... +63  新32位 Dispatch epoch，重复8份，仅 Dispatch更新
  +64 ... +511 保留
```

原 magic恰好每个参与核每轮翻转一次。`bank = window_offset / 4 GiB` 同时选择原最终接收window和 landing/route bank；不由 Host在graph捕获时固定。发送 staging 由同 stream 的完整 kernel 边界及末尾 Quiet 保护，不需要额外 pack bank。两组payload落点与两轮ping-pong bank是不同维度。

同一 Session 的空间顺序：

```text
原8 GiB双window + 原2 MiB尾部 + 原LL RDMA staging
landing[0], landing[1]
route[0], route[1]
尾部：peer地址偏置所需的对齐余量
```

每个 landing bank按 `(P/16-1)*2*256*256 KiB` 预留，用于本rank负责的每个远端主机的两个源rank。单个包按第一 token编号定位，完整轮次内不回收。EP16不分配跨机staging/landing空间。两个发送 pack bank 已删除，EP32每rank少申请256 MiB。

发送 staging 仍为每核128 KiB，没有扩大。对发送核 c，所需字节为它在所有远端 host/group 上负责的包之和：`sum(pair.count*F+32)`；route 使用独立 RouteTx，不占此预算。当前测试须保证此值不超过128 KiB，不能把原公开 shape 准入等同于所有路由下都满足此预算。未来由测试框架计算预期容量，再一致更新通信申请、核间步长和 Host/device 布局；本轮不增加该配置机制。

每个 route bank按 `(P+cores)*33 KiB` 预留，包含每个源rank记录、每发送核的注册发送源和接收核规划槽。独立 Join 控制区已删除。LL peer 指针带有 `peer*1024 B` 偏置，因此实际申请在两个 route bank 后仍计入最大 `(P-1)*1024 B` 尾部余量，再按2 MiB对齐；不能直接以 route bank 的名义末尾截断申请。所有偏移使用64位。当前支持范围内，删除控制区不改变最终对齐后的分配大小。

接收规划复用上述预留中未被发送核使用的 RouteTx 槽，不扩大申请：首个接收核槽的前32 B为前缀就绪 epoch，+32 起为本卡各来源的专家计数矩阵；每个接收核槽的最后32 B为本核计数完成 epoch。矩阵最大8192 B，与各标记分离。数据和标记先后发布并等待 MTE3 完成；正常轮次使用相同双 bank/epoch 保护，不额外清零 GM。前缀只保存在公开 send_counts Tensor，各接收核在就绪后读取。

64活跃核时，每rank实际对称申请如下；若使用1 GiB大页，物理申请还会向上取整到整GiB：

| EP | 总申请/MiB | 相对原workspace及staging新增/MiB |
| --- | ---: | ---: |
| 16 | 8204 | 10 |
| 32 | 8468 | 266 |
| 64 | 8984 | 782 |
| 128 | 10012 | 1810 |
| 256 | 12068 | 3866 |

这些是当前共享公式的结果，不是性能或设备可用内存测量。用户已选择直接扩容；本版不处理申请空间不足的调度回退。

Combine也会推进原magic，因此未来D→C→D可能让两次Dispatch使用同一bank。删除 Join 后的跨轮证明要求连续 Dispatch 的 bank 严格交替，不能直接用于该混用情况。**本轮不运行D/C序列，也不宣称Combine覆盖原接收区后的复用已经验证**；后续metadata/Combine设计必须复查这一交互。

## 6. Epoch 回绕与延期工作

`NextEpoch` 使用无符号逻辑：初始0→1，正常加1，最大值后直接变1。每个参与核每轮都更新，包括没有payload任务的核；Combine仅操作其原magic首32 B。

全零初始化的Flag不能被当成有效 epoch，因此跳过0。跳0仍不能解决跨周期旧值：某稀疏槽长期保留旧1，下一个周期期待1时可能在新数据到达前误就绪。双bank和本版固定完成标记不能消除这一反例。用户已确认首版保留风险，不加绕回排空、buffer清理或额外拦截。

后续版本必须在最大值回1的那一轮协调排空所有RDMA/MTE及消费者，清理两bank所有相关Flag、route、landing和本卡规划就绪记录，再发布新周期；不能只清上一轮活跃槽。旧同值 epoch 会破坏读取路由所代表的跨轮依赖，因此删除 Join 并未消除已接受的回绕风险。重置握手本身也要避免旧值同等，保持graph执行可用。

其他后续工作：

- 与Combine方案共同设计并补齐五个回传metadata；补齐round-trip、重复Combine及D/C实际bank复用验证。
- 测试框架按本轮路由、包格式和核分工估算 staging 容量，再按预期 buffer 大小调整通信申请；当前用例保证每核128 KiB够用。
- 普通 PyTorch 输入不在 SHMEM MR 内。后续若使用 SGE 直接读取原 Tensor，须补齐输入 MR 注册、key 传递及生命周期；本轮明确延期，不用 Host 拷贝代替这项缺口。
- 原reference-profile中的包级日志依赖旧Combine header，本版不生成该日志，也不把未知源token/角色填为伪值。保留原入口和整轮/收发计时；旧 LL Count 的细分字段不再代表相同操作，接收规划主时间点对应本卡路由统计与前缀发布，不能直接与旧 Count 分段耗时对比。原metadata发送和旧逐包诊断字段没有新含义。

## 7. 修改文件

| 文件 | 修改 |
| --- | --- |
| `csrc/runtime/session.cpp` | 同一SHMEM分配扩容，沿用原初始化/注册/销毁 |
| `deep_ep/include/deep_ep/layout/ep/ubx_dispatch.hpp` | Host/device共用布局、路由映射、接收计数/前缀转换、相邻配对、epoch递增 |
| `deep_ep/include/deep_ep/impls/ep/ubx_dispatch.hpp` | UBX本卡接收规划、route复制、原staging密排、批量Put/末尾Quiet、MTE中转；无全rank Join |
| `deep_ep/include/deep_ep/impls/ep/dispatch.hpp` | RDMA转入新调度；整数Flag接收；仅写payload/scales；保留原MTE路径 |
| `tests/elastic/test_ubx_dispatch_layout.py` | 编译实际共享头，验证布局、路由和epoch核心性质 |

没有修改公开测试调用、Golden、native/kernel参数顺序、原Combine实现或Python handle分配。

## 8. 验证与交接

### 8.1 本机证据

- 本轮相关Host检查（布局测试、LL Host、ST接口约定）合计54通过；最终布局调整后重跑2项布局测试通过。
- 新Host测试用C++17编译实际共享头，开启 `-Wall -Wextra -Werror`；覆盖全部EP、16至64合法偶数核、原staging与landing/route及本卡规划标记边界与互不重叠，包括实际peer地址偏置后的申请边界；检查EP32删除发送bank后的申请大小；穷举9 token以内全部hit pattern验证不跨miss合包；覆盖M=256/K=32多主机命中和epoch边界。Host布局检查不代表这些shape的实际发送包都能放入每核128 KiB。
- 迁移初期较宽检查的历史记录：API、LL Host/ST接口约定和v2布局测试271通过、232跳过、2失败；缺少Torch/torch_npu等导致部分跳过。本轮没有重跑该组合，不作为当前通过证据。
- 上述历史两处失败当时均在未修改基线上复现：`ElasticBuffer.__init__` 的 `use_1g_huge_pages` 默认值 None与接口约定True不一致；v2测试 `dispatch() == combine()` 断言失败。本轮未修改这些接口约定/布局。
- 本轮独立代码review覆盖批量提交与末尾Quiet、GM源及UB scratch寿命、同QP正文/Flag顺序、地址偏置、空任务核和跨轮复用，未发现阻塞项。设备编译、NIC可见性、事件实际行为和性能未验证。

本机运行命令：

```bash
python3 -m pytest tests/elastic/test_ubx_dispatch_layout.py \
  tests/elastic/test_low_latency_host.py tests/elastic/test_ll_st_contract.py -q
```

### 8.2 另一环境的设备验证

从相同源码构建并安装匹配的wheel/JIT头文件及锁定SHMEM依赖，记录CANN、驱动、源码/wheel身份。先确认用例各发送核的整轮 staging 用量不超过128 KiB，再编译BF16、FP8、EP16与多机实例；扩展用例时仍须满足容量前提。本机Host通过不能替代这些编译和设备结果。

沿用原ST，必须保留 `--dispatch-only`。两台分别设置 `NODE_RANK=0/1`，共同设置连接参数：

```bash
python3 tests/elastic/test_ep_low_latency.py --backend rdma \
  --num-nodes 2 --num-processes 16 --node-rank "$NODE_RANK" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
  --shmem-ip-port "$SHMEM_ENDPOINT" \
  --num-tokens 32 --hidden 7168 --num-topk 8 --num-experts 384 \
  --dtype bf16 --do-cpu-sync 1 --correctness-repeats 3 \
  --dispatch-only --skip-perf-test --run-name "$RUN_NAME"
```

继续覆盖FP8两种scales dtype、CPU同步0/1、有/无Buffer group、handle copy、B<M、奇数尾包、连续不同B/H/dtype、hotspot、空接收rank、双组同时命中、多主机和合法偶数核。原公开接口允许而ST未提供的K>16，用原接口的补充用例验证，不修改ST上限充当已有覆盖。

同一Buffer至少连续3轮覆盖两bank复用，并验证graph replay、进度不齐和长时间QP循环。epoch边界用一致的设备状态注入检查，不靠长期运行触发；本版只将无历史同值Flag条件下的数值序列作为通过条件，不将旧1反例或任意进度差的回绕安全列为已解决。

性能沿用原profiler/时钟同步及入口名 `dispatch_jit`，所有密排、route交换、本卡接收规划和中转成本均在kernel内部，不能移出计时；已删除的全rank Join 不再执行，也不搬到计时区间外。不预先承诺加速。先报告Dispatch精度和实际扩容字节数，再在相同shape/路由/dtype/硬件条件下测性能。旧包级reference日志缺失按第6节披露，不能拿默认字段作新协议性能证据。

## 9. 首次 EP32 测试：TCPStore 与 CPU同步修复

用户报告32个rank均在 `dispatch.check` 报默认进程组未初始化。按前述命令，控制组默认为 `StoreGroup`，没有调用 `torch.distributed.init_process_group`；而 `--do-cpu-sync 1` 在 native启动前进入 `_notify_low_latency`，旧实现直接调用 `dist.get_rank(runtime.group)`，触发默认进程组检查。该路径在迁移前基线也存在，不是设备端的 `CountSendCnt`、`send_counts` 或 payload收发失败。

修复位于 `deep_ep/backends/mesh_clos/elastic.py`：对StoreGroup使用自身的rank/size，复用原路由直方图，再通过同一StoreGroup的 `all_gather` 交换每rank计数，计算本rank精确接收行数；不建立新进程组或通信域。原HCCL/Gloo分支继续使用原all_reduce。设备kernel没有改动。

使用PyTorch 2.6.0 CPU和真实HashStore，在未初始化默认进程组的条件下，用32个StoreGroup实例及并发线程复现旧代码的原始异常。修复后，32rank平衡/不平衡路由、无效索引、空接收rank、连续计数交换和原Gloo路径通过；相关Host/ST/布局测试共53通过。该验证不等同于多机TCP网络或NPU算子验证。

另一环境更新并重新安装包含修复的包后，可继续原 `--do-cpu-sync 1` 命令。暂不更新包时，可改用 `--do-cpu-sync 0` 跳过该Host精确行数预处理；这会返回容量行，原ST仍校验有效区，RDMA后端及输入保持不变。两种方式均保留 `--dispatch-only`。

## 10. 移除 LL Count 通信的调整与验证边界

43c2426 的 BS32/FP8/EP32 实测失败，经测试会话对保存 JIT 二进制反汇编，确认 `.83` 的 CountRetirement::Finish 在 SHMEM CQE owner/ready 轮询中超时触发 trap；`.86` 部分核停在 Join0。还没有证据确定计数数据是否已到远端或 CQE 缺失的底层原因。人工介入后停止该项定位；独立目录中的提前 Quiet 基线诊断改动未提交、未推送、未测试。

按用户新要求，迁移分支移除原 Count 通信，以第4.4节的 UBX 接收规划重新生成输出。这是实现方案调整，不能据此宣称底层 CQE 问题已修复：路由、控制消息和 payload 仍使用 SHMEM Put/Quiet，需重新进行设备验证。

本次 Host 检查共54项通过。新增计数检查编译实际共享 helper，用独立排序的接收条目验证累计前缀和专家总数，覆盖 EP16/32/64/128/256、16/56/64核、来源任务非整除及空任务、不同来源 B、奇数尾部、最大 B、热点和空接收；同时检查双 bank 下本卡计数矩阵及就绪标记的边界和复用。未运行 CANN 编译、NPU 精度或性能测试。公开测试入口、Golden、Host `--do-cpu-sync` 精确分配逻辑和 Combine metadata 延期约定均未改变。
