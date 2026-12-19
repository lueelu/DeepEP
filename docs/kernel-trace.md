# Kernel Trace

Kernel Trace 是 DeepEP 的通信 kernel 日志采集功能，适用于 Ascend950 Global Clos 环境中 V1 `Buffer` 和 V2 `ElasticBuffer` 的 eager UDMA 路径。采集以单个 rank 上的一次 kernel 启动为单位，覆盖该路径中受支持的 Notify、Dispatch 和 Combine kernel。日志包含 kernel 类型、参与 AIV 数和输入规模等运行信息，以及 Host 侧的提交时间。完成记录还给出 kernel 在 NPU 上的起止时间和耗时，便于按通信组和 rank 追踪各通信阶段的执行情况。

### 启用与验证

采集默认关闭。启动业务前，将 `DEEPEP_TRACE_RECORDER_ENABLE` 设为 `1`，并为 `DEEPEP_TRACE_DIR` 提供非空的日志目录路径。采集器会自动创建目录，运行进程需要写权限。同一 EP 组内的所有 rank 必须在创建 Buffer 前使用一致的启用状态，各节点可以使用不同的目录。将开关设为 `0` 或取消设置任一变量，再重启任务即可关闭采集。

```bash
export DEEPEP_TRACE_RECORDER_ENABLE=1
export DEEPEP_TRACE_DIR="$PWD/kernel-trace-logs"
```

| 可选环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `DEEPEP_TRACE_POLL_INTERVAL_MS` | `2` ms | 后台线程每轮扫描前的等待时间。 |
| `DEEPEP_TRACE_TIMEOUT_MS` | `10000` ms | 从 kernel 启动封装正常返回起，等待完成信号的超时阈值。 |

#### 单机四卡验证

在已安装支持 Kernel Trace 的 DeepEP wheel 的环境中，从仓库根目录运行。

```bash
export DEEPEP_TRACE_RECORDER_ENABLE=1
export DEEPEP_TRACE_DIR="$PWD/kernel-trace-logs"

python -u benchmarks/clos/bench_v2_bandwidth.py \
  --ep-size 4 --nnodes 1 --aiv 32 --dtypes bf16 --expand 0 \
  --num-tokens 2048 --hidden 6144 --num-topk 8 --experts-per-rank 32 \
  --warmup 2 --iterations 5 --no-flush-l2-cache \
  --output "./bandwidth_trace_$(date +%Y%m%d_%H%M%S)"
```

运行结束后，从 `DEEPEP_TRACE_DIR` 读取本次运行的记录。`--output` 是带宽测试结果的目录。测试 V1 时，将脚本名换成 `bench_v1_bandwidth.py`，使用新的输出目录。

### 日志解读

文件名为 `kernel-trace-<commId>-<busId>-<序号>.json`。`commId` 是通信组 ID，`busId` 是本机的 CANN 物理设备编号。文件内容采用 UTF-8 JSONL，采集器逐行追加，每行一个 JSON 对象。读取时对每行调用 `json.loads(line)`。尚未写入记录的文件为空。进程异常退出时，末尾可能只留下半条记录，此前的完整行仍可读取。

#### 完成与超时

| `type` | 含义 |
| --- | --- |
| `"END"` | 所有参与 AIV 的完成序号已收齐，记录包含设备起止时间和耗时。 |
| `"BEGIN"` | 已超时，且至少有一个参与 AIV 已开始执行。`start_tick` 取本次扫描确认的 AIV 中最早的开始 tick，`start_time` 为对应墙钟。`end_time`、`end_tick` 和 `elapsed_ns` 为 `null`。 |
| `"LAUNCH"` | 已超时，Host 的启动封装已正常返回，后台尚未确认任何参与 AIV 已开始执行。所有设备时间字段为 `null`。 |

后台只有在达到超时阈值且尚未收齐完成序号时才检查开始序号。一次 kernel 启动最多写一条超时记录（`BEGIN` 或 `LAUNCH`），采集器会继续等待完成。同一次启动后来完成时，用同一个 `gid` 补写 `END` 记录，此时的 `start_tick` 取所有参与 AIV 中最早的值。查找时在同一主机、通信组、设备和进程的日志中匹配 `gid`。

下面的文件包含一条 Dispatch 通信完成记录，设备执行区间约为 536.15 µs。

```json
{"type":"END","gid":1,"op_name":"direct_dispatch_udma_kernel","op_count":0,"dispatch_count":0,"ep_size":4,"bus_id":0,"rank":0,"hidden_size":6144,"num_experts":128,"num_sms":32,"num_tokens":2048,"topk":8,"pid":1234,"stream":42,"comm_id":123,"launch_time":"2026-01-01 08:00:00.000000","start_time":"2026-01-01 08:00:00.000100","end_time":"2026-01-01 08:00:00.000636","elapsed_ns":536148,"start_tick":100000,"end_tick":636148}
```

#### 字段说明

| 字段 | 含义 |
| --- | --- |
| `comm_id` / `rank` / `bus_id` / `pid` / `stream` | 通信组 ID / 组内 rank / CANN 物理设备编号 / Host 进程号 / 本地 ACL 流句柄。 |
| `type` / `gid` / `op_name` / `op_count` | 事件类型 / 进程内 kernel 启动序号，从 1 开始 / kernel 名称 / 本 rank 在当前通信组内按 kernel 名称分别统计的启动次数，从 0 开始。 |
| `dispatch_count` | 本 rank 的 Python Dispatch 调用计数，从 0 开始，fresh 和 cached 各计一次。同一次 Dispatch 的 Notify 和通信 kernel 共享此值。Combine 沿用 handle 关联的原始 fresh Dispatch 计数，缺失时为 `null`。 |
| `launch_time` / `start_time` / `end_time` | Host 提交前的墙钟 / 设备最早开始和最晚结束的参考墙钟。时间显示为 UTC+8。 |
| `elapsed_ns` / `start_tick` / `end_tick` | 设备执行耗时（ns） / 已确认开始的参与 AIV 中最早的开始 tick / 参与 AIV 中最晚的结束 tick。 |
| `num_sms` | 本次实际参与的 AIV 数。 |
| `ep_size` / `hidden_size` / `num_experts` / `num_tokens` / `topk` | EP 组大小 / 输入特征维度 / EP 组专家总数 / 本 rank 的原始 Dispatch 输入 token 数 / 每个 token 的 top-k 专家槽位数。 |

短格式有 17 个字段。长格式有 22 个字段，增加上表最后一行的 5 项。缺失的元数据字段值为 `null`。

#### Kernel 名称

| `op_name` | 阶段 | 格式 |
| --- | --- | --- |
| `notify_dispatch_kernel` | fresh Dispatch 的计数和通知 | 短 |
| `cached_notify_dispatch_kernel` | cached Dispatch 的通知同步 | 短 |
| `direct_dispatch_udma_kernel` | Dispatch 通信 | 长 |
| `cached_notify_combine_kernel` | 独立 Combine Notify | 短 |
| `direct_combine_udma_comm_kernel` | Combine 独立通信 | 长 |
| `direct_combine_udma_reduce_kernel` | Combine 独立归约 | 短 |
| `direct_combine_udma_early_kernel` | Combine 提前发送 | 长 |
| `direct_combine_udma_remaining_kernel` | Combine 剩余阶段 | 长 |
| `direct_combine_udma_pipeline_kernel` | Combine 流水阶段 | 长 |

每个实际启动的 kernel 独立记录。以 V1 为例，fresh Dispatch 通常启动 `notify_dispatch_kernel` 和 `direct_dispatch_udma_kernel`，cached Dispatch 通常启动 `cached_notify_dispatch_kernel` 和 `direct_dispatch_udma_kernel`。

V1 和 V2 的验收脚本均可通过 `--notify-aiv` 指定首次 Notify 核数，默认 32，传 0 时跟随 `--aiv`。缓存调用保留原有的逻辑通道划分，`cached_notify_dispatch_kernel` 的启动核数跟随本次 `--aiv`。

V1 和 V2 的常规 Combine 都按顺序记录 `direct_combine_udma_comm_kernel` 和 `direct_combine_udma_reduce_kernel`。两条记录的 `num_sms` 分别对应通信和归约的实际 AIV 数，验收脚本可通过 `--combine-aiv` 与 `--reduce-aiv` 分别指定。

#### 文件轮转与留存

每个通信组、每张物理设备使用 0–7 共 8 个轮转文件，每个文件上限为 1 GB（十进制）。下一条记录放不下时，采集器切换到下一个文件，清空该文件的旧内容后继续追加。

设备锁用于避免多个进程同时操作同一目录内同一设备的日志。同一进程内重建 Buffer 时会保留旧通信组的文件，并以新的 `commId` 写入。另一个进程首次在同一目录采集这张设备时，会根据归属标记清理上一进程留下的轮转文件。需要留存的文件请在重跑前移出日志目录。

### 监测开销验收

以单机四卡为例，脚本使用相同输入，交替运行 Trace 关闭（OFF）和开启（ON）两种模式，对比 API 耗时，并校验业务输出和日志。每次运行需指定一个新的输出目录。

```bash
python -u tests/runtime/test_kernel_trace.py --npu --api-version v2 \
  --ep-size 4 --first-device 0 \
  --num-tokens 2048 --hidden 6144 --num-topk 8 --experts-per-rank 32 \
  --aiv 32 --pairs 6 --windows 3 --iterations 100 --warmup 10 \
  --output "./kernel_trace_acceptance_$(date +%Y%m%d_%H%M%S)"
```

测试 V1 时将 `--api-version` 改为 `v1`。多机测试时，为每台主机填写对应的 `--node-rank`，各节点统一设置 `--nnodes`、`--master-addr`（节点 0 的可达地址）、`--run-id` 和测试参数。汇总在节点 0 的 `node0/acceptance.json`。

精度检查和预热结束后，脚本分窗口执行 fresh Dispatch、cached Dispatch、无权重 Combine 和带权重 Combine。窗口末尾的设备同步计入耗时。每个窗口取最慢 rank 的每次 API 耗时，每次试验取各窗口的中位数。每对的开销按 `(ON 耗时 / OFF 耗时 - 1) × 100%` 计算。打开 `acceptance.json`，查看每项操作的开销中位数、95% 区间和判定。每对试验的原始耗时在 `runs.json`，运行配置在 `config.json`。`pairXX_on/trace/` 保存开启采集时生成的日志。
