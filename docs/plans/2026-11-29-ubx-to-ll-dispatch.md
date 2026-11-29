# TileXR UBX Dispatch 迁移至 DeepEP LL Dispatch

日期：2026-11-29。本文描述当前第二版迁移；替代 `83e4ce0` 的半核、标量规划和 LL 接收内部实现。当前仅进行代码开发、review 和 Host 检查，未在本机执行 CANN 编译或 NPU 测试。设备编译、精度与性能由用户在另一环境验证。

## 1. 已确认范围

来源为 `LingquLab/TileXR:UBX-dispatch-rdma-dual-landing@443c0696a4b27c97e09994a89e50227ac08d6ee2` 的 `dispatch/dispatch-release` 完整入口；目标为 DeepEP 的 LL RDMA/RoCE Dispatch。用户本轮明确要求：

- 接收区划分、Token wire、分核处理、路由规划和接收流水按原 UBX 实现，仅在通信布局上扩充双 buffer。
- 输入是普通 PyTorch Tensor，允许并保留必要的 GM→UB→已注册GM 密排。继续使用 SHMEM 连续写与批量发送后统一 Quiet，不新增输入 MR 注册，也不切换到自有 SGE 传输。
- 本轮先固定原 UBX 支持范围：EP32、56 AIV、各 rank 统一 BS32/64/128、H3584、TopK8、384专家、FP8及每128元素一个32位scale。其他配置后续扩展，不回退到首版迁移实现。FP32/INT32 scale均按原位模式搬运。
- LL 公开调用签名、Tensor/handle和测试入口保持一致；原容量参数 M 仍接收且要求 M≥B，UBX内部按实际B寻址。原所有LL形状均需覆盖的要求由上述本轮范围替代。
- 沿用原 EP group、rank顺序、bootstrap、SHMEM Session/QP/MR和机内映射，不建立 TileXR communicator 或另一套 QP。
- 不恢复全核或跨rank barrier，不恢复原UBX轮末 SyncAll/外部round Barrier，也不恢复首版两次Join。保留各核的epoch，以及UB槽复用和源数据完成所需的本核事件/CQ依赖。
- Combine metadata继续延期：`token_type`、`destination_index`、`relay_read_index`、`source_mask`、`source_weights` 保留分配及handle字段，kernel不写、不清零、不加占位或Combine拦截。本轮不做Combine测试。
- 当前测试保证每核发送staging够用；不新增槽池、容量回退或流控。后续由测试框架按预期buffer大小调整通信申请。
- 不新增模块级验收检查点；完成集成开发和review后交由用户做设备验证。

MTE、HT、Direct、Combine实现保持原路径。公开Python返回仍为 `(recv_x, None, None, handle, event)`，但不能把保留接口表述为新Dispatch已兼容Combine。

## 2. 调用链和模块

```text
原LL测试 / ElasticBuffer.dispatch
  → native dispatch_low_latency：检查本轮UBX形状范围
  → 原JIT dispatch_body
  → RDMA分支 ubx_dispatch::Run
      原UBX角色、向量规划、relay、receiver
      SHMEM连续发送与LL Tensor写出适配
  → 原输出Tensor、handle、事件
```

| 模块 | 文件及职责 |
| --- | --- |
| 入口准入 | `csrc/ops/low_latency.cpp`；JIT前拒绝本轮未迁移的RDMA形状 |
| 共享布局 | `deep_ep/include/deep_ep/layout/ep/ubx_dispatch.hpp`；bank、UBX区域和Session容量 |
| 调度与发送 | `deep_ep/include/deep_ep/impls/ep/ubx_dispatch.hpp`；56核角色、路由压缩、注册GM密排和Put/Quiet |
| MTE/Tensor适配 | `deep_ep/include/deep_ep/impls/ep/ubx_dispatch_io.hpp`；原槽位事件流水、SHMEM映射和LL输出写出 |
| 来源算法 | `deep_ep/include/deep_ep/impls/ep/ubx_native/`；原UBX向量规划、目录、8槽relay、16槽receiver及epoch |
| 分配与交付 | `csrc/runtime/session.cpp`、`setup.py`、`build_support.py`；实际分配和JIT所需`.h`/`.hpp`打包 |

来源模块使用 `deep_ep::ubx_native` 命名空间，不依赖 TileXR 自有传输。原 NoSenderProfile 仍为空记录器；没有迁入独立诊断kernel、launcher或额外通信域。原 `176 B DispatchArgs`、CommArgs和Python/native ABI不增加字段。普通入口使用的UB规模受原构建配置检查。

## 3. 布局和双 buffer

每个bank使用原4 GiB window的起点，加固定32 KiB控制前缀后划分下列区域。原UBX单区域内的字段和索引保持不变，bank只是最外层偏移。

```text
bank_base = bank × 4 GiB
bank_base + 32 KiB:
  两个payload落点region：每个保留原MR的两个host slice
  原UBX专家/source/token接收槽
  同机路由复制槽
  四组跨机路由：各有发送槽及入站槽
  原UBX接收计数、前缀、ready规划区
  原输出描述位置（写出时转换到LL计数，不额外生成GM输出）
```

- Payload紧凑槽步长3776 B。两个源组分别有独立region，每个region保留两host slice；source和token按原wire的关系定位，不使用首版固定256 KiB槽。
- 最终接收槽为4096 B，索引为 `((local_expert*32 + source_rank)*B + source_token)*4096`。每片512 B含480 B数据和32 B epoch。
- 同机路由仍使用512 B分片；跨机路由为 `uint16[B,8]` 加紧邻32 B尾Flag。四组副本和来源`%4`落点关系保持原UBX规则，不使用固定33 KiB记录或额外B头。
- 每个bank按本轮B计算区域边界；两个bank均能放入原4 GiB window。首版额外稀疏landing/route banks不再申请。
- 原注册发送staging仍位于 `8 GiB + 2 MiB` 后，每核128 KiB；不新建发送pack双bank。发送源在对应Quiet前不可覆盖。
- LL peer指针已有`peer*1024`偏置，本机映射和远端SHMEM寻址必须一致。原尾部2 MiB与staging布局保留。

两个payload落点region与两个轮次bank是不同维度。所有跨bank偏移采用64位。

## 4. 发送和路由

原UBX向量规划产生连续命中段内的单双包；不跨空洞配对。每个目标8卡组的8个发送核按 `OwnedTasks` 连续均分任务。双包wire为：

```text
H0 H1 | padded_scale0 padded_scale1 | weight0 weight1 | epoch
```

单Token主体3744 B：hidden3584 B、scale112 B加16 B padding、weights32 B。单包3776 B，双包7520 B。普通输入的scale行步长为112 B，只有发送wire/本机UB槽补到128 B；不增加整张GM scale副本。

发送核用原任务表读取普通GM，在现有UB临时区按上述字段排列，写入本核注册staging，再用一次普通SHMEM Put发送整个包。每核独占一个目标peer，所有待完成包在staging中追加；完成原本机来源接收后，再Quiet该QP。路由由前4个专职relay worker压缩成uint16并发送正文+尾Flag，relay工作排空后Quiet其路由QP。

普通 SHMEM Put 仍逐请求发布WQE/DB；本轮没有接入defer/submit批量DB接口，因此不是原UBX的一次DB/仅尾CQE。也不混用已合入的自有SGE队列状态。原wire weights继续传输，但五个LL Combine metadata不生成。

## 5. 分核、规划和接收

| AIV | 职责 |
| --- | --- |
| 0–15 | 跨机发送；提交后接收本机对应来源；最后Quiet |
| 16–23 | 同机发送；排空原发送槽后加入relay，worker16–23 |
| 24–39 | 专职relay，worker0–15；前4worker同时负责路由发送 |
| 40–55 | 同机路由复制及远端对应source接收；core40汇总规划 |

保留原向量mask/相邻合包、同机任务分桶和蛇形分核、24个relay worker的转发任务均分，以及接收直方图/向量前缀。删除首版标量路由扫描、按source独占relay的分核、LL最终接收寻址及RDMA分支的LL RecvStage调用。

Relay保留批量Flag采样、就绪任务筛选、8槽预取及转发流水。Receiver保留16槽、4行批次和8个搬入通道；按原目录行号写出，完成搬入后直接把hidden/scales写入LL输出Tensor，不先生成完整UBX GM输出再搬运转换。仅追加测试身份字段的原PrepareReceiverTail操作不再执行。

原UBX规划的source计数、exclusive source前缀和expert/group基址转换为：

- `send_counts:int32[384]`：本地expert优先、source rank次序的inclusive累计前缀。
- `expert_token_nums:int64[12]`：每个本地expert的非累计Token总数。

转换只读取已有规划结果，不重新扫描路由，不恢复Count RDMA发送或CountRetirement。原计数和前缀的本卡ready依赖保留，它们不是额外全核轮次barrier。

## 6. epoch和轮次边界

原LL控制区中，每核512 B：`+0..31`为原bank magic，`+32..63`为Dispatch epoch的8份uint32。这里使用已有32 KiB前缀，不额外申请32 KiB。

每核在入口读取自己的旧epoch，生成本轮值，结束自身工作后写回；`1→…→FFFFFFFF→1`跳过0。各核不汇总epoch、不互等轮末，也不由core0更新共享epoch。来源 `VectorEpoch::Join` 仅为本核V→MTE3事件，保留它不代表恢复原全核SyncAll或迁移Join。

调用方必须保持各rank的Dispatch顺序一致，各rank下一次Dispatch在本次完整kernel结束后启动。原UBX密排规划仍读取全部32个来源路由，包括零Token命中的来源：A开始n+2需要A完成n+1；A完成n+1需要B发布n+1路由；B发布n+1意味着B的第n轮完整kernel已结束。这可约束正常流程中旧消费者与bank复用的关系，但不能排除下述旧字节误判问题。Combine交错和SuperKernel不同调度边界未经验证。

## 7. 本轮暂不处理的限制

1. **32位epoch回绕：**按用户此前选择，本版跳过0但不清理旧Flag；跨完整周期的旧值误判需后续补齐。
2. **单双包/形状变化后的Flag位置复用：**独立review发现，不需要rank快两轮也可能误判。第1轮双包的H1字节160–191处于包首偏移3744；第3轮同bank变成单包时，此处是新尾Flag。若旧FP8字节为8次`03 00 00 00`，它会在新包到达前被判为epoch3。即使各rank完全串行完成前两轮也成立，与回绕不同。用户要求本轮不扩展处理；已说明这一差别。当前保持原UBX尾Flag协议，不加独立commit或清理流程，不能宣称任意逐轮变路由/变形状的bank复用已验证。固定形状及固定路由的重复测试不触发这类位置切换。
3. **设备证据：**CPU stub只能验证软件字节布局、规划和模拟事件生命周期，不能证明真实MTE/cache/NIC顺序、目标CANN编译或性能。
4. **Combine：**五个metadata内容未定义，后续结合Combine设计补全。

## 8. 验证和设备交付

绿区已验证精确提交 `dcd2752567d0b6611ce43ba4802f639b2f3b4b82`：普通 wheel 构建、两机安装、JIT 编译及 BS32/EP32 Dispatch 正确性和性能均通过。完整配置、产物和范围见本节末尾；此结果不覆盖 Combine 或其他 shape/route。

已有Host布局检查覆盖UBX源组/host slice、原expert/source/token索引、路由副本、双bank及控制区/staging不重叠、单双包区间和OwnedTasks归属、epoch边界和形状准入。现有LL Host/ST契约回归继续执行；打包回归检查迁入`.h`和已有`.hpp`均被包含。

临时CPU检查复用来源API stub，检查规划模块及实际适配器：字段排列与112→128 B scale补齐、路由压缩、staging源保持、LL计数转换、分散输出行和relay单双包读取。临时驱动放在`/tmp`，不随仓库交付。独立review已检查地址、UB和事件生命周期，并记录第7节问题。

设备侧仍使用原 `tests/elastic/test_ep_low_latency.py`，选择RDMA、两机各16rank、56AIV、FP8、H3584、TopK8、384专家及BS32/64/128；保留`--dispatch-only`。先确认编译和单轮精度，再做固定形状/固定路由的多轮及性能采样。不得将来源TileXR实测、旧LL基线或CPU检查当作本候选设备通过的证据。

### CANN T101 寄存器 API 适配和编译依赖

`3ab09f5` 的绿区 wheel 构建在 `deepep_kernel_ll_plain` 的 Combine 编译单元报错：它为复用 `RotateDispatchServerDedupMagic` 包含了完整 Dispatch，进而解析 UBX helper 签名中的 `AscendC::MicroAPI` 类型。目标 CANN 9.2.T101 公共头经 `kernel_operator_intf.h`、`kernel_reg_compute_intf.h` 引入的寄存器 API 使用 `AscendC::Reg` 命名空间，`RegTensor`、`MaskReg` 的声明没有 Cube/Vector 排除条件。`kernel_macros.h` 仅在 `__NPU_ARCH__==3510` 时定义 `MicroAPI=Reg` 别名；该条件在 Cube/Vector 成立，在 Host 不成立。因此最早报错支持 Host 阶段的别名可见性问题，不能称整个 SDK 都没有 MicroAPI。迁入代码统一使用公共命名空间 `AscendC::Reg`，不靠隐藏 Host/Cube 代码规避错误。

核对 API 时必须沿公共入口读取实际包含的实现头，不能将部分声明头中未检出名称解释为接口不存在。例如 T101 的 common 实现头仍提供 `ReduceSum`，与 `Reduce<ReduceType::SUM>` 调用同一 `ReduceSumImpl`，本次保留原调用。`StoreUnAlign` 三参数和 `StoreUnAlignPost` 两参数形式也有独立重载，不添加 stride。

同时将原 bank 翻转函数原样移入 `impls/ep/magic.hpp`，Combine 仅包含此共享头；函数的 bank 翻转和事件顺序不变。保持已有编译选项和 `core_ratio(0, 1)` 启动方式，不将 `--cce-aicore-only` 当作仅编译 Vector 的开关；绿区空输入宏探测显示该选项仍保留 Cube 和 Vector 阶段。

Host 回归检查实际预处理依赖图，确保 Combine 不再依赖 UBX 实现，并检查新共享头被打包。这些检查不替代目标 CANN wheel/JIT 编译。本次不加入诊断插桩，不改 GID 或通信配置。

2026-11-29 绿区回传：`.83` 对精确提交 `31a9644a669858c2dfbe83d9b72964fb732f76d6` 的普通 wheel 构建成功，`build_exit_code=0`，`DEEPEP_LL_REFERENCE_PROFILE=OFF`，仍使用 T101 SDK 和原 SHMEM。产物为 `wheels-31a9644a6698/ascend_deepep-0.1.0.dev5-cp311-cp311-linux_x86_64.whl`，SHA256 为 `ed63badc1c86531a0320ce3b3a2aa0ac18922655334aa701d4123c36c6334ba9`。该次回执仅证明 AOT/wheel 构建修复通过，当时尚未安装或启动 Dispatch JIT、32P/NPU 测试。

未提交的 `DataCopy`、`DataCopyGather`、`DataCopyScatter` 改名已撤回，保留原调用。此前旧名兼容包装的只读取证没有返回结果，不能据此宣称接口缺失，也不能以 wheel 构建成功推断 JIT 模板实例化通过。最终 `dcd2752` 保留这些原调用并完成了下述真实 JIT 和设备验证。

### DeepJIT 依赖解析修复

用户随后授权继续测试。两机安装上述 `31a9644` wheel 后，首次 Dispatch 在 DeepJIT 的依赖解析阶段报 `non-standard include: "local_sender_plan.h"`；尚未进入设备 C++ 编译、算子执行或性能采样。

已核对锁定版本 `65f513952b8771408a19202f65e36398522db6db` 的 `utils/parser.hpp`：解析器先拒绝双引号 include，再按配置的 `deep_ep/` 前缀递归读取和计算依赖指纹。UBX 内部头统一改为 `<deep_ep/impls/ep/ubx_native/...>`，外部 CANN 头使用 `<kernel_operator.h>`，共修改 35 处 include。不能只将内部 basename 改为角括号，否则它既不能从现有 include 根目录定位，也不会被 `deep_ep/` 前缀纳入依赖追踪。

Host 回归使用锁定版本的原始 Parser，检查打包后的完整 Dispatch 依赖链、其余迁入头的解析，以及修改深层 `register_scan.h` 后入口依赖指纹的变化。测试仅替换诊断和摘要输出组件，以便不依赖 CANN、libdwfl 或 `std::format`；未改动 Parser，未模拟设备编译。本地先复现原错误，再验证 include 修复；后续目标 CANN JIT、32P 正确性和性能由绿区执行。

### UBX 入口的 UB 地址空间

绿区对 `398d06a` 的普通 wheel 构建和两机安装成功，quoted-include 错误消失。首次 Dispatch 进入真实设备 C++ 编译后，`Run<ub_layout_t>(context, ub)` 报地址空间不匹配：调用方传入 `__ubuf__ ub_layout_t*`，UBX 入口却声明普通 `Layout*`。入口形参补为 `__ubuf__ Layout*`，与现有 LL 阶段函数的 UB 参数约定一致；不添加地址空间强转，不修改函数体或 API 调用。

`398d06a` 该次编译未进入算子执行或性能采样；地址空间修复后的 `dcd2752` 已通过下述绿区验证。Host 检查本身不能代替 CANN 地址空间类型检查。

### BS32/EP32 最终绿区实测记录

以下结果来自验证会话回传的 CrossZone 任务 `dcd2752-ep32-perf`、iteration 1，状态 **PASS**。实测源码为 `dcd2752567d0b6611ce43ba4802f639b2f3b4b82`。普通 wheel 构建、两机安装、JIT 编译、32P Dispatch 正确性及性能采样均成功；两机 launcher 均 exit 0，各有 16 份 loaded-rank audit。未启用 profile 诊断，保留原寄存器 API 调用。

两节点各 16 rank，BS32、M32、H3584、TopK8、384 专家，FP8 输入、int32 scale，`route=normal`、`seed=20261128`。测试参数为 `--do-cpu-sync 0 --dispatch-only --correctness-repeats 1 --warmup 10 --num-iters 100 --perf-tail 50`；统计 32 rank × 50 个尾部样本，共 1600 个 `kernel_duration_us` 样本。

| 指标 | 耗时（μs） |
| --- | ---: |
| Mean | 42.705241875 |
| P50 | 42.573 |
| P90 | 52.1772 |
| P99 | 53.60633 |
| 最大 rank mean（rank 18） | 42.8292 |
| 最小 rank mean（rank 16） | 42.31986 |

相对 `83e4ce0` 的 394.2711925 μs，当前整体迁移版本约加速 **9.23 倍**、耗时降低 **89.2%**；相对此前 `lueelu@433ecd2` 的 39.717256875 μs，耗时高约 **7.5%**。这些对比来自绿区回传的历史基线，不是本次重新运行基线的结果。整体收益不能归因于最后一行地址空间修复，该修复解决的是编译阻塞。

可追溯信息：

- route SHA256：`06c289d08a9baa2c92ede587578a66862c25ab2fdddb836c5837d3bca95fda25`。
- wheel SHA256：`b917c2523df4017f16480d4df9a236b5d23ad4c5e82780a46fddcd3e744130a2`。
- dispatch 缓存键：`fbfe7d50f054658bc4265ffb6d96f988`。
- `.83`：已授权本地 GID 常量为 2，新缓存 `jit-cache-dcd2752567d0-gid2`；binary SHA256 为 `65567633de4d141ff06540d4654e08c2dadf2b1a8ebbe320ab71adcd4a6722bb`。
- `.86`：已授权本地 GID 常量为 1，新缓存 `jit-cache-dcd2752567d0-gid1`；binary SHA256 为 `db64711f08e06532b32ac5e8cc9ddbbc48e8c420e8bcf4ab49c3ded2dda1fea2`。
- 绿区 BASE：`/root/cross-zone/f64d4494-df67-4390-94f1-cee9a1436f69/latest-a83011cb7e8a`；run 相对路径：`results/ubx_bs32_ep32_dcd2752_perf_16`。
- CrossZone script SHA：`5a0e33c9a5c3b75afa0b53aea7a8a5ddb428d606`。

通过范围仅限上述 Dispatch 配置。Combine、其他 shape/route、逐轮变化路由及第 7 节已列明的 epoch/Flag 复用边界均未因此得到验证。
