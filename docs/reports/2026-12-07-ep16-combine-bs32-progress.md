# EP16 UBX Combine：BS32 进展与 profiling 索引

更新时间：2026-12-07。Dispatch 与 Combine 分开统计。

## 当前结果与执行状态

- Combine BS32 最好测得 **28.19 µs**，用户提供的原版参考为 **25.90 µs**，仍差 **2.29 µs（8.8%）**。目标未达到。
- 最新同配置 plain profiling 测得 **28.32 µs**；最近原配对控制组为 **28.31 µs**。这些来自不同轮次，不应把最好值当成稳定保证。
- 当前保留：24 Send + 32 Recv、16 wire 槽、配对发送、提前读取本地 credit、合并入口 state/count 读取、原来的晚 Clear。
- 当前不采用：固定 event ID、bulk/lazy flags、更多 Send 核、RemoteFirst、提前 Clear、合并退出写回、首包单发、全部逐包发、probe filter。固定 event ID 曾有小收益，但未与最新组合验证。
- 最新 probe-filter 已完成功能和性能采集，但最终空闲检查未通过；没有显示值得采用的收益。只读诊断确认该任务相关进程为0，未重跑或终止进程。
- 按用户 2026-12-07 指示：今天不终止占用进程；发现占用就等待空闲。待测脚本已去掉自动清理占用进程的调用。
- 原版参考来自用户所述 `lueelu/deepep`；尚未拿到对应 25.90 µs 的确切 commit 和命令，未宣称已完成原版同口径复测。

## 当前代码与可复用产物

| 用途 | 分支 / commit | 本地位置 |
|---|---|---|
| 最好配置的功能代码 | `codex/ubx-ep16-combine-bs32-entry-read`，代码 `bf92e76de8125b3e106a34d75a1d02cc9b39b20e` | `/users/lzq/workspace/DeepEP-ubx-ep16-combine-bs32-entry-read` |
| 最新 profiling 代码 | `codex/ubx-ep16-combine-bs32-startup-profile`，代码 `47b1a54a2e70c6d144d2452476fcc1b87ab50c52` | `/users/lzq/workspace/DeepEP-ubx-ep16-combine-bs32-startup-profile` |
| 已否定的发送对照 | `codex/ubx-ep16-combine-bs32-posting`，代码 `20df4ef95c34c2834688576b9492f2113aa9d1c0` | `/users/lzq/workspace/DeepEP-ubx-ep16-combine-bs32-posting` |
| 已测试但不采用的 probe 实验 | `codex/ubx-ep16-combine-bs32-probe-filter`，`af2a7aabe9a99bc79d21cf40674427ece32c5c01` | `/users/lzq/workspace/DeepEP-ubx-ep16-combine-bs32-probe-filter` |

上表列代码 commit；分支后续另有报告提交。默认路径未切换为这些实验配置。

最好配置使用以下环境变量：

```bash
export DEEPEP_UBX_EP16_COMBINE_PATH=direct
export DEEPEP_UBX_EP16_COMBINE_MODE=v1
export DEEPEP_UBX_EP16_COMBINE_META=1
export DEEPEP_UBX_EP16_DIRECT_SEND_CORES=24
export DEEPEP_UBX_EP16_DIRECT_SEND_WIRES=16
export DEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT=1
export DEEPEP_UBX_EP16_DIRECT_ENTRY_READ=1
export DEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST=0
export DEEPEP_UBX_EP16_DIRECT_FLAT_SEND=0
```

最好配置的 `.81` 构建目录：

```text
/root/deepep-build-validation/ubx-ep16-combine-bs32-entry-read-bf92e76-host81-v1
```

Wheel SHA256：`bb64af9bdf54d29d75f7194f25f4890b50b78802baca02a956b7b9531cb12033`。

## 性能口径与对照结果

环境为 `.81`、CANN 9.3.0、16×Ascend950PR、56 AIV。仅 BS32、seed=1、route=normal、hidden=3584、topk=8、experts=384、do_cpu_sync=0。使用 clock-align NPUGraph、50轮、Level1 profiler 的纯 `combine_ep16_direct_jit` Task Duration；不含 Dispatch、Python API 或 GEMM。Mean 为16卡中最慢卡的50轮平均值。P99 列为各卡 P99 的最大值；tail10 为各卡最后10轮 Mean 的最大值。

下表每一行内部是同一轮对照；不把不同轮次的微小差别当成确定收益。除特别说明外单位均为 µs。

| 实验 / 代码 | 对照与结果（Mean） | 处理 |
|---|---|---|
| 阶段一 V1 | 44.74 | 历史参考 |
| 阶段二旧结构 mask=14 | 41.05 | 已由 Direct 路径替代 |
| Direct 早期配对流水 `a474ffc` | 32.20 | 历史参考 |
| wire 深度 `55506f1` | 8槽 30.27；12槽 29.80；16槽 28.69 | 保留16槽 |
| fixed events `a0cab63` | dynamic 28.89；fixed 28.66 | 小收益，未叠加到最新组合 |
| lazy flags `40cae8b` | eager 28.83；lazy 28.81 | 无明显收益 |
| bulk flags `ffd6669` | per-wire 28.68；bulk 28.77 | 不采用 |
| 核配比 `4706dd7` | 24+32 28.92；28+28 29.75；32+24 29.86 | 保留24+32 |
| 合并退出 `a1204d0` | legacy 28.75；fused 28.74 | 无明显收益 |
| credit/order `9c32215` | control 28.85；early credit 28.33；RemoteFirst 29.00；both 28.50 | 保留提前 credit，关闭 RemoteFirst |
| 提前 Clear `4c50378` | late 28.37；early 28.69 | 不采用 |
| 入口读取 `bf92e76` | separate 28.45；batched 28.19 | 下一轮继续使用 batched；tail10 未改善 |
| 发包方式 `20df4ef` | paired 28.31；first-single 29.09；immediate 30.04 | 保留配对 |
| probe filter `af2a7aa` | full 28.49；filtered 28.45 | 差别很小，P99/tail10变差；最终占用检查未通过，不采用 |

最新三组发包对照的完整主要数字：

| 发包方式 | Mean | P99 | tail10 |
|---|---:|---:|---:|
| 原配对 | 28.31 | 30.02 | 28.69 |
| 首包单发：15个有效槽 | 29.09 | 31.31 | 28.67 |
| 全部逐包发：8个 packed event 受控复用 | 30.04 | 32.75 | 30.21 |

这些对照说明上述改法在当前实现上没有改善 Mean；不能单凭核配比变慢证明链路已经饱和，也不能从 Scalar 指令发射区间推导完整 Vector 执行耗时。

最近一次独立 Dispatch D1 测得 BS32/64/128 为 **18.54 / 25.29 / 44.42 µs**，未与 Combine 相加。后续改动集中在 Combine，尚未做最终全量收口验收。BS64/128 优化及 Group4 实验继续暂停；Group4 的模型精度状态仍为 UNASSESSED。

## 最新 profiling 放在哪里

**完整数据保留在绿区 `.81`，蓝区本地保存汇总与脚本，没有下载完整原始 trace。**

主机：`90.90.93.81`。

构建根目录：

```text
/root/deepep-build-validation/ubx-ep16-combine-bs32-startup-profile-47b1a54-host81-v1
```

最新 profiling 运行目录：

```text
/root/deepep-build-validation/ubx-ep16-combine-bs32-startup-profile-47b1a54-host81-v1/bs32-startup-stage-profile-1796605217962930787
```

该目录的文件组织如下。`rank_000` 到 `rank_015` 均保留；profiler 自动生成的子目录名不在蓝区猜写。

```text
bs32-startup-stage-profile-1796605217962930787/
├── receipt.json                    # 完成状态、紧凑结果、健康与空闲检查
├── results.json                    # 16卡完整统计、逐轮 kernel samples、阶段摘要
├── device.log                      # 本轮设备执行日志
└── traces/
    ├── plain_bs32/
    │   └── rank_000/ ... rank_015/
    │       ├── clock-records.json  # 时钟校准及逐轮等待记录
    │       ├── stage-summary.json  # plain 的 pipe 指标；无设备打点阶段
    │       └── .../kernel_details.csv 等 profiler 输出
    └── diag_bs32/
        └── rank_000/ ... rank_015/
            ├── clock-records.json
            ├── stage-summary.json # 最后10轮的阶段统计及 pipe 指标
            ├── stage-cube.json    # 64 generation 槽 × 56核 × 64字段的 cycle 数据
            └── .../kernel_details.csv 等 profiler 输出
```

蓝区对应文件：

- 阶段报告：`/users/lzq/workspace/DeepEP-ubx-ep16-combine-bs32-startup-profile/docs/plans/2026-12-07-ep16-combine-bs32-startup-profile.md`。
- 采集 worker：`/tmp/ep16-cz-b563aca5/step1/npu_bs32_startup_profile.py`。
- cycle/pipe 解析：`/tmp/ep16-cz-b563aca5/step1/bs32_startup_profile_analysis.py`。
- 远端运行与紧凑汇总：`/tmp/ep16-cz-b563aca5/step1/remote_bs32_startup_profile.py`。
- 设备打点：`deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_direct_profile.hpp`，位于上述 profiling worktree。
- CrossZoneScript 已推送版本：`d36fa0a2f66c39c15b1d07420c5a71e5debe8128`，当前 session 分支 `b563aca5-0ce4-4be7-b332-a335815c49c0`。

Profiling wheel SHA256：`0e28a0d93da0b67e8947298452795e833aece661646ce6c1bd59f74a6536c36c`。

## 最新 profiling 的关键数字

plain Mean **28.32**，diag Mean **28.96**，打点扰动约 **+0.64 µs**；plain/diag tail10 为 **28.22 / 28.99**。两者最慢卡均为 rank0。每种模式通过独立 FP32 golden，`max_abs=0`，并验证44800条 clock-wait 记录。

以下为诊断版最后10轮：先计算每核平均值，再对同卡核取 min / median / max。Sender 为24核，Recv 为32核；单位 µs。

| 角色 / 区间 | min | median | max |
|---|---:|---:|---:|
| Sender 入口初始化 | 0.650 | 0.817 | 0.984 |
| Sender 入口 state/count 读取 | 0.315 | 0.363 | 0.439 |
| Sender credit 检查 | 0.318 | 0.319 | 0.326 |
| Sender 总区间 | 19.361 | 20.575 | 21.910 |
| Sender 最终 drain 区间 | 14.553 | 15.849 | 17.075 |
| Sender 首次 Store，相对本核入口 | 3.489 | 4.124 | 4.674 |
| Sender 最后 Store，相对本核入口 | 5.253 | 5.820 | 7.619 |
| Recv 总区间 | 22.638 | 24.222 | 26.357 |
| Recv probe 累计区间 | 14.233 | 16.217 | 20.162 |
| Recv 空 probe 累计区间 | 13.349 | 15.448 | 19.316 |
| Recv reduce 指令发射区间 | 0.667 | 0.671 | 0.674 |
| Recv Clear 指令发射区间 | 0.006 | 0.007 | 0.007 |
| Recv 初始化区间 | 1.399 | 3.401 | 5.306 |
| Recv 最后 raw 就绪，相对本核入口 | 21.399 | 22.763 | 24.861 |

部分区间的「最慢卡核中位数 / 16卡各自核中位数的中位数」：

| 区间 | 最慢卡 | 16卡中位数 |
|---|---:|---:|
| Sender 首次 Store | 4.124 | 3.981 |
| Sender metadata | 1.688 | 1.651 |
| Sender drain | 15.849 | 15.921 |
| Sender credit | 0.319 | 0.320 |
| Recv probe | 16.217 | 16.138 |
| Recv 空 probe | 15.448 | 15.308 |
| Recv 初始化 | 3.401 | 3.422 |

同一轮使用同卡最早 core Entry 作共同起点，再计算最大值，最后平均10轮：

| 指标 | µs |
|---|---:|
| 最晚 raw 就绪 | 25.421 |
| 最后 state 完成 | 27.917 |
| 两者尾差 | 2.496 |
| 最后关键核的 state 写回区间 | 0.248 |

10轮最后关键核均为 Recv。上述共同起点与前表「相对本核入口」不同，不能直接混减。cycle envelope 比同卡最后10轮 Level1 kernel 平均值短1.068 µs；诊断记录导出发生在 StateEnd 后，会增加 kernel 耗时。

plain 最慢卡的 PipeUtilization：Vec **8.93%**、Scalar **18.08%**、MTE2 **53.65%**、MTE3 **34.90%**。这些比率可能重叠，不要求总和为100%。

这些数据支持继续检查空 probe 读量，但没有证明它是唯一瓶颈。reduce/clear 数字是 Scalar 观察到的发射区间，不代表它们的全部执行耗时；不能把尾差全归给 Clear 或 state 写回。

## 之前的 BS32 profiling 对照

16槽、尚未加入提前 credit/入口合读的 `1486252` 数据保留在：

```text
/root/deepep-build-validation/ubx-ep16-combine-bs32-profile-1486252-host81-v1/bs32-stage-profile-1796597120620380752
```

该轮 plain Mean29.09、diag29.61；首包核中位数4.851；credit区间2.005；同轮最晚raw25.869、最后state28.464、尾差2.595 µs。完整本地报告在 `/users/lzq/workspace/DeepEP-ubx-ep16-combine-bs32-profile/docs/plans/2026-12-06-ep16-combine-bs32-profile.md`。两次 profiling 的差别不是同轮消融，不应逐项相加推导收益。

## Probe-filter 结果与今日运行约束

probe filter 的实现：先读取8个 packet 的最后32B flag块，共256B；采样不齐时返回 false；采样通过后仍读取全部3840B并检查960个 word，绝不只凭采样判定 Ready。正向采样会多一次检查，收益未知。

CPU 检查中，tail64个 word 的缺失被采样拦截，其余896个缺失被完整检查拦截。Receiver0/1定向复跑2项通过，其余Host/protocol/wire23项通过；独立审查未发现具体生产缺陷。初次 fixture 缺少 `kPacketBytes` 常量导致编译失败，已补齐后复跑。随后 CANN 构建、4项 smoke、17项精确校验和两组性能 worker 均完成，退出码0。

从本次用户指示起，后续待执行脚本仅查询占用并等待空闲，不调用旧的自动清理脚本，不向占用者发送信号。若等待超过当前执行预算，保留 WAITING_FOR_IDLE 和日志；恢复前先检查保存记录，不能把等待算作测试通过，也不能重跑已完成阶段。若自己的 worker 超过预算，记录 RUNNING_AFTER_TIMEOUT，不发信号，先查运行状态后再决定后续操作。


Probe-filter 保存的性能结果如下；不将 Mean 的0.04 µs差别解释为确定收益：

| 配置 | Mean | P99 | tail10 |
|---|---:|---:|---:|
| 完整轮询 | 28.49 | 30.29 | 28.18 |
| probe filter | 28.45 | 30.67 | 28.30 |

原 gate 为 **FAIL**：最后一次占用快照为 ok16、busy1、idle16=false，发生在所有阶段完成后；此前 post-correctness 也曾只读等待 busy1。没有 kernel/精度错误证据，但不能把原始 receipt 改成 PASS，或声称完整空闲验收已通过。只读恢复检查确认 clock_filtered 的原 PID 已不存在，针对该 root 的完整进程扫描为0。没有重跑测试，没有向占用进程发送信号。

数据目录：

```text
/root/deepep-build-validation/ubx-ep16-combine-bs32-probe-filter-af2a7aa-host81-v1/bs32-probe-filter-gate-1796607522531495868
```

其中 `receipt.json` 保留原 FAIL 和占用快照，`clock_full.json` / `clock_filtered.json` 保留性能结果，`correctness_filtered_smoke.json` / `correctness_filtered_full.json` 保留校验结果。原始构建回执留在绿区。该轮只是 probe 对照，不替代上文47b1a54的逐核 cycle profiling。

首次只读诊断的嵌套反斜杠转义失败，随后改成编译检查过的独立诊断脚本才读回保存结果。恢复脚本版本为 CrossZoneScript `46e2e4ec894731f147f9da6b9c10506bee128d96`。本次恢复始终只读。

后续 harness 已修正最终状态处理：先只读等待最终空闲快照，再标记完成，不立即追加一个可能与新占用竞争的快照去覆盖它。修正不会重写本轮原始记录，也没有触发重跑。四包突发、直接 MTE2 装 wire 和原版确切基线复测尚未执行。
