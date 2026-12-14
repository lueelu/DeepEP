<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# 性能测量与复现

仓库包含 HT、LL kernel 测量入口和通用 benchmark 协议，计时和统计口径各不相同。运行方式见[测试入口](../tests/README.md)与 [benchmark 工具](../benchmarks/README.md)。

## 测量入口与范围

| 入口 | 计时范围 | 跨 rank 汇总 |
| --- | --- | --- |
| HT profiler 入口 | torch_npu profiler 记录的 Notify、cached dispatch 或 combine kernel 耗时 | 保存各 rank 统计，不自动汇总 |
| HT peer-table 入口 | NPU Event 计时；另有独立插桩采样 | 按每次采样取 rank MAX，再计算均值与中位数 |
| LL 系统测试 | torch_npu profiler 记录的 dispatch/combine kernel task 耗时 | 每轮取各 rank 的最大耗时，再跨轮计算均值和分位数 |
| 通用 benchmark 协议 | 同步 Host 墙钟，包含调用至结果可消费的等待 | 逐 iteration 取 rank MAX，再求均值与分位数 |

HT、LL 入口可以执行设备测量；通用入口当前支持配置规划，其 native 测量适配器未接入。通用协议的 CPU 测试和 dry-run 不产生设备性能结论。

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

默认预热 10 轮、正式采样 50 轮。每次提交 dispatch 或 combine 前，各 rank 先等本卡工作完成，再等所有 rank 到齐。Profiler 提取目标 kernel 在本卡上从开始执行到结束的时长，集合发生在计时之前。各卡按本地 kernel 启动顺序匹配轮次。计算从全组最早启动到最晚结束的跨度还需要经过校准的跨卡时钟。

`rounds.csv` 保存每轮最慢 rank 的 kernel 耗时（µs）。`summary.csv` 中的 `round_max_mean_us` 和 `round_max_p95_us` 分别是这些逐轮最大值的均值和 P95，另有中位数、P99、最小值和最大值。默认汇总全部正式样本，显式设置 `--perf-tail=N` 可只统计最后 N 轮。分位数在线性位置 `(N-1)*p` 上插值。原始逐 rank 样本保存在各 rank 的 `samples.json` 中。`max_rank_mean_kernel_us` 表示先对每张卡取均值，再选其中最大值。

默认测量前检查 dispatch、combine 和重复调用的正确性。`--skip-check` 会标记跳过精度，不能将该结果写成精度通过。发布记录应保留配置、源码和依赖版本、各 rank 样本、profiler 输出及正常退出记录。`summary.json` 中的配置和路径可能包含本地信息，公开前检查导出内容。

LL ST 不直接输出逻辑带宽，也不测量完整专家计算。不得将其 kernel 时间标为端到端时延，或把独立测量的 dispatch/combine 简单相加当作实测 roundtrip。

每个算子预热结束后，若 Python 自动循环垃圾回收已开启，测试先主动回收一次，再暂停自动回收，直至校准和正式采样结束。退出采样区间时恢复原状态，包括异常退出。此处理不影响引用计数和逐轮释放输出。Profiler 使用十进制绝对时间戳检查任务间隔，避免浮点舍入将纳秒级间隔误报为重叠。

### LL 逐轮设备时钟对齐

从当前提交重新构建并安装 wheel，确保所有 rank 加载同一版本。默认关闭对齐，开启时只影响正式采样。先用下面的命令检查 EP16 参数，不需要 Torch 或设备。

```bash
python tests/elastic/test_ep_low_latency.py --plan --num-processes 8 --num-nodes 2 \
  --num-tokens 16 --hidden 7168 --num-topk 8 --num-experts 128 --dtype bf16 \
  --do-cpu-sync 0 1 --clock-align --num-iters 5
```

在两台各 8 卡的主机上，按[LL 测试说明](../tests/README.md)配置相同的 `MASTER_ADDR`、`MASTER_PORT`、`DEEPEP_SHMEM_ENDPOINT`，分别设置 `NODE_RANK=0` 和 `NODE_RANK=1`。将上面的 `--plan` 换成 `--node-rank "$NODE_RANK"` 即可运行。先加 `--dispatch-only` 检查 Dispatch，再去掉它验证 Dispatch 和 Combine。用相同参数去掉 `--clock-align` 做对照。保留正确性检查。JSON 配置使用同名下划线字段，如 `"clock_align": true`。

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `--clock-align-samples` | 64 | 每窗正式交换 8–256 组四时间戳，至少 75% 有效，取最小往返时延样本 |
| `--clock-align-warmup-samples` | 8 | 每窗预热 0–32 组，不参与拟合 |
| `--clock-align-calibration-windows` | 3 | 3–16 个窗口，最后一窗独立验证，前面各窗拟合频率比和偏移 |
| `--clock-align-calibration-gap-secs` | 5 | 拟合窗口间隔 0–120 秒，跨度过短可能无法分辨频率差 |
| `--clock-align-model-max-age-secs` | 60 | 任一 rank 的频率模型到期或新锚点残差越界时，全组重新拟合 |
| `--clock-align-lead-us` | 200000 | 从本轮最新公共时钟锚点预留的提前量，包含主机调度和 LL 输入准备时间 |
| `--clock-align-interval-us` | 1000 | 相邻目标的最小间隔。逐轮同步和首轮 Exp 延迟可能拉长实际间隔 |
| `--clock-align-timeout-secs` | 10 | 每次设备轮询超时，范围 1–60 秒 |
| `--clock-align-max-pair-error-ns` | 未设 | 启动前校验同一轮最大的两个 deadline 误差界之和。未设置时只报告 |

每个操作预热后，在现有 8 GiB 对称工作区的第一个窗口中使用 1536–1584 KiB 的控制槽。通过已有 MTE 映射与 rank 0 交换设备时间戳。模型沿用 [A 分支的有理数拟合](https://github.com/lueelu/DeepEP/blob/3424383ed406730d97bbd2a8518c2db1490e367c/deep_ep/utils/ll_clock_model.py)，v1 约定设备计数器为 1 GHz。校准失败、模型失效且重校失败或超出门限会终止测试。

每轮完成 NPU 同步、rank barrier、再次同步后，采集新窗口并更新锚点。公共目标取「最新参考时间加提前量」与「上一目标加最小间隔」的较大值，反算本地 deadline 时向上取整。计数、索引转换和 tiling 上传完成提交后，直接在 LL 通信流上依次提交等待和目标 kernel。每轮结束仍同步、释放输出。Profiler 按本地起点检查等待和 LL 任务交替出现，剔除校准及等待耗时。若导出文件缺少 Stream ID，`samples.json` 中的 `profiler.stream_verified` 为 false，需用 trace 另核对流。

运行目录的 `clock_alignment.json` 按 case 和操作保存各 rank 的模型、原始校准行、逐轮锚点、目标、deadline、实际释放计数和误差界。用 `calibration` 索引找到该轮模型，`reanchored` 为真时应用该轮 `anchors`。释放偏差按同轮换算后的最大值减最小值计算，迟到量按各 rank 释放时间减公共目标计算。两者均汇总全部正式轮次的 P50、P95、P99 和最大值，单位为 ns。检查迟到量以识别提交过晚的轮次，必要时增加提前量。模型界不覆盖非对称传输和后续 kernel 发射延迟。实际 LL 首指令的跨卡偏差仍需独立设备证据。

`summary.json` 的 `environment` 保存测试检出提交、wheel 源码指纹、CANN 和 SHMEM 信息、库路径及哈希、设备和 rank 映射。区分 LL 编译使用的 AIV 数与设备暴露的核数，无法读取的属性记为 null。检查 `rounds.csv` 与各 rank 的 `samples.json` 对应列最大值一致，再按 `--perf-tail` 核对汇总。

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

通用结果格式见[结果说明](../benchmarks/results/README.md)；HT、LL 分别使用各自的 summary、rank 统计和 profiler 文件。MegaMoE 记录完整融合前向，与相同语义的非融合流程比较，不与单独 EP kernel 时间混用。
