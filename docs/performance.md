<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# 性能测量与复现

A5 1D PoD（`mesh_clos`）的 HT/LL 设备测试、全 Clos（`global_clos`）带宽脚本与通用 benchmark 协议采用各自的计时与汇总方法。运行方式见[测试入口](../tests/README.md)与 [benchmark 工具](../benchmarks/README.md)。

## 测量入口与范围

| 入口 | 计时范围 | 跨 rank 汇总 |
| --- | --- | --- |
| HT profiler 入口 | torch_npu profiler 记录的 Notify、cached dispatch 或 combine kernel 耗时 | 保存各 rank 统计，不自动汇总 |
| HT peer-table 入口 | NPU Event 计时；另有独立插桩采样 | 按每次采样取 rank MAX，再计算均值与中位数 |
| LL 系统测试 | torch_npu profiler 记录的 dispatch/combine kernel task 耗时 | 先算各 rank 均值，再报告最大 rank 均值 |
| 全 Clos V1/V2 带宽 | 通信 kernel、其他设备阶段及 caller-stream Event 分开测量 | 每项计时逐样本取 rank MAX，再对样本求均值 |
| 通用 benchmark 协议 | 同步 Host 墙钟，包含调用至结果可消费的等待 | 逐 iteration 取 rank MAX，再求均值与分位数 |

HT、LL 和全 Clos 入口可在对应设备上测量。通用入口目前提供配置规划，native 测量适配器尚未接入。

## HT kernel 耗时

`test_dispatch.py` 的 `--profile-op notify` 单独测量 Notify kernel；`--profile-op dispatch` 使用已生成的 handle 测量 cached dispatch，不包含 fresh 调用的 Notify。`test_combine.py --profile-op combine` 测量 combine kernel，单独记录 prepare kernel，后者不计入 combine 耗时。

HT Dispatch 性能用例默认在每次预热和采样的 kernel 前插入设备侧 barrier，减少 Python/C++ 准备工作造成的跨 rank 启动偏斜。profiler 的 Dispatch kernel 时长不包含这个 barrier。使用 `--no-dispatch-barrier` 可对照正常调用的启动行为；所有 rank 须采用一致配置。直接调用 `buffer.dispatch()` 默认关闭该测试功能，Notify/Combine 测量也保持原有行为。命令和内部开关示例见[Dispatch 启动对齐](../tests/README.md#dispatch-性能测试的启动对齐)。

每个 rank 在 `output/profile/<op>/<scenario>/rank_<rank>/<timestamp>/` 保存配置 `capture.json`、profiler 记录和 `summary.json`。预热后采集指定次数，检查样本完整性及输出正确性，再报告逐 rank 的原始样本、均值、中位数、最小值和最大值，单位为微秒。没有自动生成跨 rank 汇总；不得将某个 rank 的结果标为全作业耗时，也不能将 kernel 时间标为完整 API 或 MoE 前向时延。

## HT peer-table Event 计时

`run_peer_table_check.py` 使用 NPU Event 记录 dispatch 设备区间，`--kernel-profile` 另外采集插桩结果，`--routing-profile` 增加 fresh handle 的 Notify/建表采样。Notify 总时间已经包含建表子区间，不能重复相加。冷初始化的 Host 同步以及 Python 分配/校验不在对应设备 Event 区间内。

cached Dispatch 的采样默认开启前置 barrier，包括 API 墙钟、clean Event 和插桩采样。Event 的 `entry_barrier` 单独记录其耗时，`kernel` 记录 payload kernel，`device_total` 包含二者；默认不插入后置测试 barrier，`exit_barrier` 只保留末尾 Event 间隔。API 墙钟包含前置 barrier 等待及 Host 调用成本。JSON 的 `dispatch_entry_barrier` 记录是否开启；fresh Notify/建表采样保持原有同步方式。

`dispatch_metrics.py` 输出 `kernel-summary.json`，保留 `dispatch_entry_barrier`、逐次跨 rank 最大值，并计算均值与中位数。汇总要求各 rank 的 barrier 配置一致。各阶段的 rank 最大值不能相加解释为端到端耗时。命令、区间划分及跨轮同步约束见 [peer-table 测试说明](../tests/README.md#ht-peer-table-检查与计时)。

## LL kernel 耗时

dispatch 和 combine 分别采集 profiler 记录，combine 所需的 dispatch 和专家输入准备在其采集区间之外。统计只使用指定 kernel 的正有限耗时样本，单位为微秒，不包含整个 Python API 或 MoE 前向的全部工作。

每个 rank 保存原始样本。`--perf-tail=N` 使用最后 N 个样本统计，0 表示全部。各 rank 分别计算 mean/min/median/max/p95/p99；分位数在线性位置 `(N-1)*p` 上插值。汇总字段 `max_rank_mean_kernel_us` 为各 rank 均值的最大值，不是逐轮 rank MAX 的均值。

默认测量前检查 dispatch、combine 和重复调用的正确性。`--skip-check` 会标记跳过精度，不能将该结果写成精度通过。发布记录应保留配置、源码和依赖版本、各 rank 样本、profiler 输出及正常退出记录。`summary.json` 中的配置和路径可能包含本地信息，公开前检查导出内容。

LL ST 不直接输出逻辑带宽，也不测量完整专家计算。不得将其 kernel 时间标为端到端时延，或把独立测量的 dispatch/combine 简单相加当作实测 roundtrip。

## 全 Clos 带宽测试

全 Clos 的 [V1](../benchmarks/clos/bench_v1_bandwidth.py) 与 [V2](../benchmarks/clos/bench_v2_bandwidth.py) 脚本使用固定的 Global Clos 后端。每种配置分别测量 fresh dispatch、cached dispatch、无权重 Combine 和带权重 Combine。普通 V1/V2 Buffer 默认 `combine_notify=False`。这两个脚本都以 `combine_notify=True` 构造 Buffer，单独计时前置 Combine Notify，派生带宽时按下文口径排除。 [运行命令](../tests/README.md#单机和多机带宽)

### 逻辑带宽的字节数

记 `R_r` 为 rank `r` 在 dispatch 时接收的逻辑行数。每个源 token 按有效的目标 EP rank 去重，同一个目标 rank 上的多个专家只算一行，忽略无效槽位，包含本 rank 的路由。展开与非展开使用同一 `R_r`。令 `H` 为 hidden，`K` 为 top-k，当前构建的索引为 int64。

| 操作 | 单 rank 的 `official_logical_bytes` |
| --- | --- |
| BF16 fresh / cached dispatch | `R_r * (2*H + K*(8+4))` |
| FP8 fresh / cached dispatch | `R_r * (H + 4*ceil(H/128) + K*(8+4))` |
| 无权重 / 带权重 Combine | `R_r * 2*H`，即对应 dispatch 行数的 BF16 hidden |

Dispatch 按全 K 的索引和 FP32 权重计入分子。即使 cached dispatch 在这些脚本中只传 payload 和可选 FP8 scale，也采用相同逻辑分子。Combine 分子只计 BF16 hidden。结果也分别保存远端 payload、应用字节等统计。逻辑带宽不用于推导物理链路带宽或利用率。 [字节统计源码](../benchmarks/clos/stage_metrics.py)

### 通信、其他阶段与完整 API

| 指标 | 计时边界 |
| --- | --- |
| `comm_us` | profiler 记录的通信 kernel 耗时之和，包含 kernel 内的本地工作、同步、元数据和必要的数据搬运。V2 early-submit Combine 计 `early_submit_us + late_comm_us`，不含其间可能并行推进的传输区间。 |
| `notify_us`、`reduce_us` | Notify 和 V2 最终 Reduce 分开记录，均不计入 `comm_us`。layout、expand 和 aggregate 也单列。 |
| `combine_stage_us` | V2 的 `aggregate_us + comm_us`，不含 Notify 或最终 Reduce。`combine_stage_span_us` 还涵盖这组 kernel 之间的间隔。 |
| `fused_combine_us` | V1 Combine 的通信和归约在同一 kernel 内计时。用该分母得到 `logical_fused_combine_GBps`，独立通信和 Reduce 指标为空。`combine_with_reduce_us` 再加 aggregate。 |
| `device_sum_us`、`device_span_us` | 完整 API 样本的设备 kernel 耗时之和，以及首个 kernel 开始至最后一个 kernel 结束的区间。后者包含 kernel 间隔。 |
| `caller_us` | 独立于 profiler 的 caller-stream NPU Event 样本，围住 API 提交及返回事件的等待。涵盖该流观察到的完整调用区间，setup、输入准备、专家计算、校验和采样前对齐位于区间外。 |

`official_logical_GBps = official_logical_bytes / (comm_us * 1000)`，按十进制 GB/s 报告。V1 的融合 Combine 单独报告，不能套用这个通信分母。每个 rank 对本 rank 的各阶段样本求均值。全作业的 `rank="all"` 将各 rank 的字节数相加，对每个计时字段，先按样本序号在所有 rank 中取最大耗时，再对这些最大值求均值。全作业带宽用该字节和与对应耗时计算。同一统计表中各阶段的最大值可能来自不同 rank，完整 API 时延使用独立的完整区间样本。

### 采样前对齐

V2 的四种操作在预热、profiler（含保护轮）和独立 Event 计时的每轮开始前，先完成可选 L2 清理，再调用 `buffer.barrier(use_comm_stream=True, with_cpu_sync=True)`，随后才打采样标记并调用算子。该 barrier 在现有通信流上执行，并等待当前 rank 的设备同步。L2 清理、外部 barrier、采样标记及保护轮均在测量范围之外。报告使用 `sampling.all_rank_sync_each_iteration=true` 记录对齐条件，解析旧报告时仍采用其原有配置。

V1 每轮只对 Combine 执行 `torch.npu.synchronize()` 和 `buffer.barrier()`，然后执行可选 L2 清理。两脚本都在调用和采样结束标记后等待本卡完成，再提交下一轮，报告记录 `sampling.host_sync_each_iteration=true`。这些外部等待位于 kernel 和 caller-stream Event 计时之外。比较带宽时需匹配对齐及缓存配置。

## 通用 benchmark 协议

以下定义对应现有通用计时与结果代码，便于解释 dry-run 的计划及协议测试，不表示 CLI 已能执行 native 测量。

| 操作 | 计时工作 | 区间外准备 |
| --- | --- | --- |
| dispatch | 调用至输出可安全消费；fresh 包含布局/通知 | 输入和路由，cached handle |
| combine | 调用至 BF16 输出可安全消费 | dispatch 生成匹配 handle 和专家输入 |
| roundtrip | dispatch → 同一 handle 的 combine，不含专家 GEMM | 输入和路由；FP8 恢复 BF16 位于计时内 |

计时使用 `perf_counter_ns`。每轮先 barrier 和同步，再记录开始时间；调用后等待并同步，记录结束时间。API 内部分配计入，输入生成、正确性检查、结果释放和样本收集不计入。预热不进入样本，重复使用输入，不主动清 cache。

全 rank 样本按 iteration 对齐，逐轮取 MAX 后计算 mean/min/max 和 nearest-rank p50/p95：排序数组下标为 `ceil(p*N)-1`。前后正确性检查、全 rank 样本与会话退出均成功才可生成 `measured` 记录。

### 逻辑字节与带宽

`effective_bytes` 是全 rank 有效 hidden payload 的逻辑字节数：

- 普通布局按每个源 token 的有效目标 rank 数计行；expanded 按有效路由槽位计行，重复槽位分别计数。
- BF16 dispatch 每元素 2 字节，FP8 dispatch 每元素 1 字节；combine 每元素 2 字节；roundtrip 累加两方向字节。
- 包含本 rank 路由，不包含 padding、scale、索引、权重、协议开销或重传。

`bandwidth_gbps = effective_bytes / (mean_rank_max_us * 1000)`，使用十进制 GB/s。这不是物理链路带宽、单 rank 带宽或互联利用率。全无效路由可以有零有效字节，但耗时样本仍须为正有限值。

## 比较与发布记录

`require_native()` 首次成功调用时检查扩展文件并验证 native 模块，后续 Dispatch、Combine 等调用复用同一进程内的缓存，减少热路径上的文件系统查询。首次加载失败会保留错误并允许后续重试。更新 wheel 或 native 库后使用新进程；性能预热应覆盖首次加载。此缓存减少 Host 准备开销，前置 barrier 则用于对齐各 rank 的 kernel 启动，两者作用不同。

比较结果需保持版本、dtype/量化、负载、拓扑、路由、缓存策略、计时边界和统计方法一致。没有匹配的实测基线就不填写加速比；未测量不填 0。各测试的实际精度判据见[精度说明](precision.md)，不能用统一的“L2 通过”覆盖不同入口。

HT、LL 和全 Clos 使用各自的 summary、rank 统计与 profiler 文件。通用协议另有[结果格式说明](../benchmarks/results/README.md)。MegaMoE 记录完整融合前向，与相同语义的非融合流程比较，不与单独 EP kernel 时间混用。
