<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# API 与运行时

`deep_ep.ElasticBuffer` 提供 V2 dispatch/combine。高吞吐（HT）和低时延（LL）使用相同方法，输入、权重、布局及路径选择见 [Elastic 接口](elastic.md)。本页说明核心 `deep_ep` 的公共对象、初始化、资源生命周期和兼容范围。MegaMoE 的 `SymmBuffer/StoreGroup` 和 EpGmmFused 的 UDMA 域使用独立接口，分别见 [MegaMoE](../experiments/megamoe/README.md)与 [EpGmmFused](../experiments/ep_gmm_fused/README.md)。

下文初始化方式与算子参数限制描述 Mesh+Clos 路径；公共对象表注明后端差异。新增 Clos V1/V2、自动选择和使用方式见
[机型后端说明](machine_backends.md)，不能把 Mesh+Clos 的限制套到 Clos 路径。

## 公共对象

| 对象 | 导入路径 | 用途 |
| --- | --- | --- |
| `ElasticBuffer`、`EPHandle` | `deep_ep`、`deep_ep.buffers`、`deep_ep.buffers.elastic` | V2 通信资源、dispatch/combine 及配对路由信息 |
| `Buffer` | `deep_ep`、`deep_ep.buffers`、`deep_ep.buffers.legacy` | 按机型选择 V1 后端；Clos/CARD 支持高吞吐 dispatch/combine，Mesh+Clos 仅支持资源构造、通信流、事件与销毁 |
| `Config` | `deep_ep` | Clos V1 的核数、分块配置与容量查询，默认 32 AIV；不表示 Mesh+Clos 已支持 V1 通信 |
| `EventHandle`、`EventOverlap` | `deep_ep`、`deep_ep.utils`、`deep_ep.utils.event` | 记录 NPU 事件、建立流依赖和保留相关 Tensor |
| `permute`、`unpermute`、`PermuteHandle` | `deep_ep` | 本地专家展开、聚合与可复用映射，不要求构造 Buffer 或初始化通信组 |

同一对象的不同导入路径指向同一个类。普通 `import deep_ep` 不加载 Torch、torch_npu 或原生扩展；通信运行时调用按需加载当前安装目录的扩展并校验 SHMEM 库身份。普通导入成功不表示运行环境、算法或设备验证通过。

### 公共事件与后端兼容

Mesh+Clos 和 CLOS 共用 `deep_ep.EventHandle`、`deep_ep.EventOverlap`。旧的
`deep_ep.backends.direct.event` 路径仅转发相同的类，返回事件也可使用公共类型进行检查。
`EventHandle()` 记录当前流；`EventHandle(stream)` 记录指定的同设备 NPU 流。
事件操作只加载 Torch/torch_npu，不要求加载某个通信后端的原生扩展。

V1 的 `previous_event` 使用 `EventOverlap`，V2 使用 `EventHandle`；统一类型不改变两者的
参数约定。`EventOverlap()` / `EventOverlap(None)` 与官方一样允许构造，空包装退出
`with` 时不等待，显式 `current_stream_wait()` / `wait()` 则触发断言。构造器不对非空
事件做额外类型限制，等待时调用其 `current_stream_wait()` 方法。

Mesh+Clos 与 Direct 的同步调用均先建立计算流依赖，再返回 `event=None` 的包装；异步调用返回
有效事件。hook 成功执行一次后清除，等待返回 hook 的结果。`release_handle=True`
清除事件与内部资源，但保留用户传入的 `extra_tensors`，与官方保持一致。NPU Tensor
的生产/消费流登记和后端资源保活作为内部适配保留，不改变这些公共语义。

## 独立 permute / unpermute

两者使用 Direct 本地 kernel，由 Host 异步提交到调用方当前 NPU 流。运行需要安装原生
Host/kernel 及其动态库依赖，可以独立于 SHMEM 和通信流调用。`num_sms=0` 默认使用当前设备
可用且当前编译目标支持的全部 AIV，也可传入合法的偶数核数。

```python
import torch
import torch_npu
from deep_ep import permute, unpermute

torch.npu.set_device(0)
x = torch.ones((3, 2816), device="npu", dtype=torch.bfloat16)
routes = torch.tensor([[0, 1], [1, -1], [0, -1]], device="npu", dtype=torch.int64)
# counts 是每个本地专家的对齐后容量，来自调用方；接口不从 NPU 回读计数。
expert_x, expert_weights, layout = permute(x, routes, [2, 2])
# expert_x 可送入本地专家计算。聚合返回连续 [3, 2816]，第 0 行有两份贡献。
token_x, route_values = unpermute(expert_x, handle=layout)
# 不需要 PermuteHandle 时可直接传 int32 [tokens, topk] 映射；-1 表示无效路由。
token_x, _ = unpermute(expert_x, layout.recv_to_expanded_idx, num_sms=8)
```

`permute` 返回 `(expert_x, expert_weights, layout)`；输入也可为 `(payload, scales)`，
此时第一个返回值也是二元组。`topk_idx` 必须是本地专家编号，`-1` 为无效槽位；
`num_tokens_per_expert` 是 Host 整数列表，各项必须与路由及 `expert_alignment` 一致。
对齐 padding 内容未定义，不应参与计算。相同 token 顺序及路由可调用
`permute(new_x, handle=layout)` 复用映射，不能同时传入新路由或计数。

`unpermute` 返回 `(token_x, route_values)`：可选 `topk_weights` 是一维 FP32 的展开行权重，
会乘入 payload；可选 `expanded_values` 仅按映射回收为 `[tokens, topk]`，不乘入 payload。
无权单来源行保持原始位模式，空路由行清零，多来源按原路由次序以 FP32 累加后转换。
所有输出行均物化，不依赖 Buffer、rank prefix、single-source 表或通信 handle。

跨流时显式建立 event 依赖；算子内部登记输入存储在执行流上的使用，输出由当前流分配：

```python
producer = torch.npu.current_stream()
ready = torch.npu.Event()
ready.record(producer)
local_stream = torch.npu.Stream()
with torch.npu.stream(local_stream):
    ready.wait()
    expert_x, _, layout = permute(x, routes, [2, 2])
    token_x, _ = unpermute(expert_x, handle=layout)
    done = torch.npu.Event()
    done.record()
done.wait(producer)
token_x.record_stream(producer)  # 后续在 producer 流消费
```

V2 `dispatch(..., do_expand=True)` 在通信流上提交 permute，展开输出和专家前缀在对应的
设备任务完成后就绪。异步调用返回的事件可用于在消费流上建立依赖。使用展开 handle 的 V2
combine 先完整生成连续 unpermute 输出，再使用普通 combine 发送布局。Buffer 成员方法同样
使用 `permute()` 和 `unpermute()`，沿用各自的流与事件约定。单卡精度及跨流生命周期检查：
`python tests/clos/source/check_token_layout.py --device 0`。

## 初始化与资源

调用方先设置当前 NPU。传入 EP 进程组时，每次构造使用组内交换的新 SHMEM UID。Mesh+Clos 的显式 `rank/world_size` 方式使用 `DEEPEP_SHMEM_ENDPOINT=tcp://<IPv4>:<port>`；端口范围为 1024～65535，应为作业独占且未占用，多机时地址须可达。Direct 后端也可通过 `shmem_ip_port` 显式指定 endpoint。

### 显式 rank/world_size

当前 HT `test_dispatch.py`、`test_combine.py` 使用此方式：`group=None, rank=rank, world_size=ep_size`。Buffer 直接以显式身份初始化 SHMEM，无需创建 Gloo/HCCL 进程组。

`group` 默认值为 `None`，可以省略；此时必须提供 `rank/world_size`，不会自动使用框架的默认进程组。库仅执行本 rank 的配置检查，调用方保证所有 rank 的配置、设备映射和调用顺序一致。LL 也支持此方式，但返回容量缓冲区 `[C,H]`，即使设置 `do_cpu_sync=True`，也不会通过进程组取得精确接收行数。

### 可选的 Gloo/HCCL 进程组

框架已有 EP 进程组、需要借助它进行跨 rank 配置检查，或 LL 需要精确接收行数时，可以传入 `group=ep_group`。首页示例使用此方式。该组必须已初始化，后端为 Gloo 或 HCCL；由组内成员顺序确定 EP rank 和 world size，不能同时传入 `rank/world_size`。

| 使用位置 | 进程组的作用 |
| --- | --- |
| Buffer 初始化 | `all_gather` 检查工作区容量、超时、endpoint 和资源状态等配置 |
| HT dispatch/combine | 默认只做本地检查；`debug_collectives=True` 时通过 `all_gather` 检查调用参数及错误状态 |
| LL dispatch，`do_cpu_sync=None/True` | `all_reduce` 汇总路由计数，返回精确的 `[R,H]` |
| LL dispatch，`do_cpu_sync=False` | 不通过该组汇总精确接收行数，仍返回容量缓冲区 `[C,H]` |

两种身份配置方式下，token payload 均由 SHMEM 和对应 kernel 传输。Gloo/HCCL 在此承担协调和计数，不替代 dispatch/combine 的数据通信后端。LL 系统测试默认使用 HCCL 进程组，测试控制组与 Buffer 是否接收该组的区别见[测试说明](../tests/README.md#ll-正确性与性能)。

`ElasticBuffer(debug_collectives=True)` 需要传入进程组，且各 rank 设置一致。默认模式保留本地参数校验，某个 rank 报错后由框架终止整个作业；调试模式增加跨 rank 检查及 Host 等待，不用于性能测量。

库不创建或销毁调用方的进程组，不初始化、重置或释放调用方的 NPU 设备。使用和销毁 Buffer 时保持创建时的设备与 ACL context。

### 容量与运行时

#### Global Clos 多 Buffer

Global Clos / Mesh+PCIe 的 `Buffer` 与 `ElasticBuffer` 接受 `shmem_init_timeout_secs=600`（秒）。该参数统一设置 SHMEM 的 `shm_init_timeout`、`shm_create_timeout`、`control_operation_timeout`，覆盖 UID 和显式 IP/port 初始化及 bootstrap 控制操作。所有 EP rank 必须一致；仅接受 1～4294967 的整数，不接受 bool。它不改变 UDMA channel 建链轮询超时、设备算子超时或外部进程组/TCPStore 超时。

Global Clos / Mesh+PCIe 的 `Buffer` 与 `ElasticBuffer` 接受初始化参数 `combine_notify=False`。设为 `True` 时，UDMA combine 在通信 kernel 前执行独立 `cached_notify_combine_kernel`；原有完成同步仍保留。该参数在 Buffer 生命周期内固定，所有 EP rank 必须一致；benchmark 固定开启，普通调用默认关闭。它替代原 `DEEPEP_CLOS_PROFILE_COMBINE_NOTIFY` 环境变量。MTE 和需要独立 notify 的特殊阶段仍执行必要同步。

Global Clos / Mesh+PCIe 的 V2 `ElasticBuffer` 接受 `fused_layout_notify=False`。设为 `True` 时，fresh UDMA dispatch 将 layout 融入 notify；cached dispatch 和 combine 不变。该参数在 Buffer 生命周期内固定，同一 EP 所有 rank 必须一致；MTE 不支持开启。

同一进程可创建不同容量的 `Buffer` / `ElasticBuffer`，调用接口不变。每个对象持有独立的 SHMEM 实例、通信工作区、队列和同步状态。构造新对象不会销毁或扩展旧对象的存储：

```python
MiB = 1024 * 1024
cached_buffer = deep_ep.Buffer(
    ep_group, 64 * MiB, 0, machine_type="global_clos", explicitly_destroy=True,
)
buffer = deep_ep.Buffer(
    ep_group, 128 * MiB, 0, machine_type="global_clos", explicitly_destroy=True,
)
# cached_buffer 及其未消费的 handle 仍可继续执行 cached dispatch / combine。
# 各 rank 在对应通信完成后，按相同顺序释放各自的对象。
cached_buffer.destroy()
buffer.destroy()
```

上述容量仅为示例；实际容量仍按 shape 查询 size hint。同一时刻存活的对象须使用相同设备、EP 进程组与传输/QP 配置；各 rank 按相同顺序构造和销毁。默认 UID 初始化会为每个对象建立独立会话。显式 endpoint 须由调用方为每个存活实例分配独立端口。

V1 路由 handle 和 V2 `EPHandle` 都会保留所属 Buffer 的引用。handle 只能交回其原 Buffer，显式 `destroy()` 会使旧 handle 失效。Direct V1/V2 的 fresh 和 cached dispatch 输出拥有独立 GM 存储。通信完成后，只要保留输出 Tensor 的引用，复用或销毁原 Buffer 都不会覆盖输出。

Direct V1/V2 的异步 Dispatch 和 Combine 事件只保留所需的 Tensor。调用方应保留 Buffer 直到相关通信完成，再按各 rank 一致的顺序销毁。调用 `event.current_stream_wait(release_handle=True)` 只释放事件内部引用，调用方持有的路由 handle 仍绑定原 Buffer。

Global Clos 的 V1 和 V2 在以下阶段共享路由存储。每次 fresh 调用都会创建新存储，缓存重放继续使用原有映射。

| 阶段 | 同一块存储内的字段 |
| --- | --- |
| Layout | `num_tokens_per_rank` 和 `num_tokens_per_expert` |
| UDMA Dispatch | 三张前缀矩阵、`send_head`、Dispatch 计划、可用时的紧凑 Combine 计划、Notify 总数和各本地专家的未对齐计数。V2 还在同一块存储内保留公开的 Rank 和专家前缀表 |
| Permute | `expert_offsets`、`actual_expert_counts`、`recv_to_expanded_idx` |

各字段的起点按 32 字节对齐，数据区互不重叠，行内没有额外填充。`recv_src_idx`、`is_token_in_rank` 和返回的数据张量仍各自独立。请勿原地修改路由字段。保留任一共享字段会保留该阶段的整块存储，若只需长期保存一个小字段，可在通信完成后对它调用 `clone()`。独立调用 `deep_ep.permute` 时也适用上述 Permute 存储规则。

`allocate_on_comm_stream` 控制输出和路由的分配流。Layout 和 Permute 的临时工作区、融合 Notify 的临时计数在通信流上分配和使用。按通道打包的 TopK 发送数据仅供本次 Dispatch 使用，路由 handle 不持有打包区。

Direct V1 允许同时传入 `previous_event` 和 `allocate_on_comm_stream=False`。当调用流和通信流不同时，通信流还会等待调用流在本次调用前提交的工作，避免过早写入刚被复用的显存。Direct V2 传入 `previous_event` 时仍须使用 `allocate_on_comm_stream=True`。

异步 dispatch 后，在实际消费输出和路由的流上调用 `event.current_stream_wait()`。V1/V2 会在该流上登记返回数据及路由存储，再按 `release_handle` 释放事件保留的引用。多条流消费时，最后一次等待才设置 `release_handle=True`。该等待只建立流间依赖。若自行切换到未通过此事件等待的流，需要自行建立依赖，并为所使用的 Tensor 调用 `record_stream()` 或保留引用直到该流完成。

V1 保留布尔参数 `zero_copy` 以兼容已有调用。省略、传 `True` 或传 `False` 都走同一实现。Global Clos UDMA 把 payload 直接写入接收方的输出 Tensor，Mesh+PCIe MTE 使用中转区。

Global Clos V1 的 `get_dispatch_layout` 直接复用 V2 的 SIMT Layout。把同一份 `config` 传给 Layout 和 Dispatch，即可让两者使用相同核数。单独调用 Layout 且省略 `config` 时，采用 `Buffer.set_num_sms()` 设置的核数，默认 32。

```python
config = deep_ep.Config(8)
rank_counts, _, expert_counts, mask, event = buffer.get_dispatch_layout(
    topk_idx, num_experts, config=config, async_finish=True,
)
recv_x, recv_idx, recv_weights, counts, handle, _ = buffer.dispatch(
    x, topk_idx=topk_idx, topk_weights=topk_weights,
    num_tokens_per_rank=rank_counts, num_tokens_per_expert=expert_counts,
    is_token_in_rank=mask, previous_event=event,
    config=config, notify_num_sms=32,
)
assert handle.num_channels == 32
cached_x, *_ = buffer.dispatch(x, handle=handle, config=deep_ep.Config(16))
cached_x, _, cached_weights, _, _, event = buffer.dispatch(
    x, handle=handle, topk_weights=new_weights, config=deep_ep.Config(16),
)
```

这个例子中，首次 Layout 和 Dispatch 通信各用 8 核，Notify 建立 32 个逻辑通道。缓存调用用 16 核执行同步和通信，继续使用原来的 32 个通道。V1 handle 仍可按六元组解包。

两版 peer UDMA 的 `notify_num_sms` 默认取 32，显式传 0 时首次 Notify 跟随通信核数。缓存调用省略该参数或传 0 时均继承原通道数，传其他值必须与原通道数相同。V1 调用 `permute` 和 `unpermute` 时省略 `config`，默认使用 64 核，受设备和构建上限约束。

Global Clos V1 的带权 cached dispatch 需要使用首次传入 `topk_idx` 后返回的原始 handle，且不再传入 `topk_idx`。handle 引用首次调用的索引，调用方须保持其内容不变。新权重须为同形状的连续 FP32 张量。返回值第三项是重新路由的权重，第二、四、五项均为 `None`。仅凭 mask 创建的 handle 和手工组装的六元组仍可用于无权重缓存调用。

Global Clos V2 默认在 Layout 中保存一份发送端的 `topk_idx`。使用 `do_handle_copy=False` 时，调用方须保持原索引不变。未展开的首次 Dispatch 仍在第二项返回 `recv_topk_idx`。Direct 后端的 `EPHandle` 不再提供 `recv_src_metadata` 和 `dst_buffer_slot_idx`，也不持有接收索引。用完接收索引后可以释放它并继续使用原 handle 执行 cached dispatch 和 combine。

异步调用仍由返回事件临时保留输出。在消费流执行 `event.current_stream_wait(release_handle=True)` 后，释放接收索引和持有它的返回元组即可。

Global Clos V1/V2 的 peer UDMA 启用按通道打包时，fresh dispatch 和带权 cached dispatch 分时复用同一块 SHMEM 工作区尾部。无权重时只打包 TopK 索引。容量提示已计入打包区和对齐空间，发送完成后 Combine 可以复用这段地址。

如果手动指定的工作区能容纳接收区但放不下打包区，或打包区与输入张量重叠，fresh dispatch 会在通信流上临时分配一个 Tensor。带权 cached dispatch 的打包路径在普通执行和图捕获时都要求使用 SHMEM，空间不足或输入重叠会在启动 cached notify 前报错。

Global Clos V2 的 `ElasticBuffer` 自动分配和 `get_buffer_size_hint()` 在省略 `num_topk` 或传入 0 时按 32 预留。已知路由宽度时建议显式传入实际值，最大支持 128。Dispatch 仍按 `topk_idx.shape[1]` 校验实际容量。

Global Clos 的 V1 和 V2 在所有 EP 规模下都支持 peer UDMA 紧凑回传。回传区按 `num_max_tokens_per_rank × min(EP, K)` 预留，整个 SHMEM 工作区还要容纳 Dispatch 元数据及可选的 FP8 scale。首次 Dispatch 在 Notify 中生成偏移表，缓存路由复用原表。

V1 调用 `Config.get_nvl_buffer_size_hint(..., machine_type="global_clos", num_topk=K)` 时，`K` 取首次 Dispatch 的 `topk_idx.shape[1]`。将该次 Dispatch 返回的六元组 handle 原样传给 Combine，即使省略 `topk_weights` 也能使用紧凑回传。仅传 rank 掩码、将 handle 转为普通 tuple 或使用 token 调度时，回传仍按 EP 分区，此时容量查询应省略 `num_topk`。

Direct V1 的 `Buffer.combine` 和 V2 共用通信与归约两个 kernel。V1 在同一条通信 stream 上依次提交两者，返回的完成事件覆盖最终归约。通信阶段仍等待对端回传和本地发送完成。Global Clos UDMA 支持单独设置两个阶段的 AIV 数，Dispatch handle 的通道数保持不变。

```python
out, weights, event = buffer.combine(
    x, handle, config=deep_ep.Config(32),
    combine_num_sms=8, reduce_num_sms=32, async_finish=True,
)
event.current_stream_wait()
```

两个关键字参数默认均为 0，各自继承本次调用的 Config 核数。只设置 `combine_num_sms=8` 时，Reduce 仍继承 Config。通信核数最少为 8，归约核数最少为 2，均须为偶数且不超过设备与构建上限。Mesh+PCIe MTE 的两个阶段仍需与 Dispatch 使用相同核数。

同一进程、同一设备上的 Direct V1/V2 Buffer 共用一条通信 stream，SHMEM 实例及存储仍各自独立。销毁一个 Buffer 不会销毁共享 stream。计算 stream 可以不同，输入就绪和输出完成仍通过事件衔接；异步调用允许通信与计算重叠，不表示两个 Buffer 的通信 kernel 同时执行。

所有 rank 须按相同顺序提交不同 Buffer 的操作，包括 dispatch、combine 和 barrier。建议由一个 Host 线程统一提交；本地线程锁或共享 stream 本身不能纠正跨 rank 不一致的调用顺序。创建和销毁也应统一组织，不与在途 Host 调用竞争。MPI bootstrap、MegaMoE 与 fused 实验入口保留独占运行时约束。

多 Buffer 用例使用两条计算 stream，由单 Host 线程按 old→new 顺序提交到共享通信 stream。覆盖容量共存、旧输出与 handle 保留、cached dispatch/combine，以及销毁后重建；每轮先提交两次 dispatch，再执行 CPU 精度检查。用例检查两个 Buffer 和重建实例复用同一通信 stream，核数保持每次 32 AIV。该共享 stream 版本须在目标设备重新回归，不将此前双通信流结果计为本版本通过。

```bash
python tests/clos/source/test_multi_buffer.py \
    --api v2 --ep-size 8 --num-tokens 129 --small-tokens 17 \
    --hidden 6144 --num-aiv 32 --cycles 20 --allocate-on-comm-stream
```

`--api v1` 验证 V1。V2 可加 `--expand` 覆盖专家展开与 unpermute/combine，`--dtype fp8` 覆盖量化 payload 和 scale。每项会逐 rank 输出 `MULTI_BUFFER_PASSED`，同时要求整个命令退出码为 0。`--trace-workers` 保存各阶段及计算/通信 stream ID。旧 `--serialize-streams` 参数保留兼容，当前始终按一致顺序提交。

提前释放用例会分别在计算流和通信流上分配显存。第一种场景直接丢弃异步返回的 handle 和事件，第二种场景先在第三条流上排队读取路由，再丢弃引用。两种场景都会申请与路由存储同尺寸的显存并写入，再用一次无权重的 fresh dispatch 复用带权打包区，随后校验两次输出。其余轮次按 `--allocate-on-comm-stream` 选择分配流。

多机 EP64 在 8 台节点上分别执行同一命令；`NODE_RANK` 取 0～7，
`MASTER_ADDR` 为 0 号节点的可达 IP，`MASTER_PORT` 为该作业独占的空闲端口。
每台启动 8 个进程，使用本机 device 0～7：

```bash
python tests/clos/source/test_multi_buffer.py \
    --api v2 --ep-size 64 --nnodes 8 --node-rank "$NODE_RANK" \
    --dist-init-method "tcp://$MASTER_ADDR:$MASTER_PORT" \
    --num-tokens 129 --small-tokens 17 --hidden 6144 --num-aiv 32 --cycles 5 \
    --allocate-on-comm-stream --expand
```

`Buffer/ElasticBuffer` 的普通 Runtime 接受 EP2/4/8/16/32/64/128/256/512。对称工作区至少 2 MiB，按 2 MiB 对齐，字节数不能超过 int64 上限；实际分配受设备内存和 SHMEM 地址空间限制。各 rank 的容量相同。**这是资源准入范围；算子的 EP、shape 和容量限制另见 Elastic 文档。**

`ElasticBuffer` 使用 MTE+URMA Session。`num_bytes` 可显式指定；省略时由 HT size hint 计算，不能据此满足 LL 的固定 8 GiB 要求。Mesh+Clos 的 `Buffer` 使用 MTE 配置，要求显式进程组、`num_nvl_bytes` 和 `explicitly_destroy=True`，拒绝非零 `num_rdma_bytes`；资源构造不启用 V1 通信算法。Global Clos / Mesh+PCIe 的 V1 通信能力见机型后端说明。

`ElasticBuffer(use_1g_huge_pages=True)` 默认为 SHMEM 工作区申请 1 GiB 大页；所有 rank 须使用相同设置。设置为 `False` 使用 SHMEM 常规分配。`num_bytes` 仍表示逻辑容量，实际分配包含页对齐和必要的保护区。

## 生命周期与失败处理

同一进程可持有配置兼容的多个 Session，不接管外部已初始化的 SHMEM。每个实例的参与 rank 必须遵守相同的通信顺序；构造和销毁由框架按一致顺序协调。通信失败后应结束并重启整个分布式作业。

Mesh+Clos 的两个 Buffer 类都要求 `explicitly_destroy=True`；Global Clos 也建议显式管理生命周期。使用结束后，所有 rank 显式调用 `buffer.destroy()`：先等待通信流完成，再执行 SHMEM 集体清理、释放工作区和关闭 Session。如使用进程组，在 Buffer 销毁后再销毁该组。成功销毁后重复调用不再释放资源，其他运行时操作拒绝使用已关闭的对象。

Mesh+Clos 忘记销毁时只发出警告并保留资源，不在 Python GC 或解释器退出时发起 collective。Global Clos 的异步在途资源同样不得依赖 GC 释放。局部参数错误或某个 rank 退出也不代表其他 rank 已安全退出，调用方须管理整个作业的超时与终止。

`EPHandle` 由成功的 dispatch 返回，与创建它的 Buffer 绑定。不要修改内部路由 Tensor，也不要跨实例传入 handle。HT 支持在约束内 cached dispatch 和重复 combine；LL 的可用操作见 [Elastic 接口](elastic.md)。输出 Tensor 拥有独立框架存储，但 Buffer 销毁后 handle 不能继续用于通信。

## 流与事件

`get_comm_stream()` 返回真实 NPU 通信流。`Buffer.capture()` 返回 `EventOverlap`，`ElasticBuffer.capture()` 返回 `EventHandle`，均记录当前流的事件。

`event.current_stream_wait()` 向当前流添加依赖，不等同于 CPU 等待设备完成。读取输出、复用输入或交给另一条流之前，调用方须建立对应依赖。输入的 dtype/contiguous 转换应在 capture 之前完成。

`EventOverlap` 保留事件及相关 Tensor；空包装只表示没有可等待的事件，不代表设备已完成执行。`register_hook_after_wait()` 注册的 hook 在添加等待后执行一次，不是设备执行完成回调。上下文管理器退出时仅对非空事件添加等待。指定 `release_handle=True` 后清除事件及内部资源，保留 `extra_tensors`；该空包装不能再次显式等待。

HT 的 `async_with_compute_stream=True` 不在返回前为计算流添加输出依赖，调用方通过返回事件连接后续计算。fresh Notify 仍回读计数；cached Dispatch 支持 `do_cpu_sync=False`，复用 handle 的计数。Dispatch 控制区首次使用或布局变化时仍有原生 Host 同步，开启 `debug_collectives` 也会增加 Host 等待。cached Combine 复用 handle 的计数和布局，通过通信流上的 barrier 保护工作区，不保证所有调用均无 Host 阻塞。LL 只接受默认流选项。`ElasticBuffer.barrier()` 只支持显式 `with_cpu_sync=True, sequential=True` 的同步用法。

## 接口兼容范围

接口参考固定到 [DeepSeek DeepEP a56d6156](https://github.com/deepseek-ai/DeepEP/tree/a56d6156febcd9976e55adc85b5155bfac9f28f8)。[机器可读契约](../tests/api/api_contract.json)保存所选对象的参数、默认值、参考源码及哈希；它描述经过平台适配的接口，不代表上游全部 API 或行为均受支持。

这里保留 V1 Buffer 与旧版 V2 ElasticBuffer，不是升级为官方最新的 EPBuffer/V2.5。

容量和开关名称不承诺同名对象属性，也不代表对应通信路径已启用。V1 的 `num_qps_per_rank` 仅接受默认值 24；Elastic 构造接受 `num_allocated_qps=0/6`，HT 调用接受 `num_qps=0/2`，LL 调用只接受 0。QP 不作为所有 DMA 引擎的统一资源计数。

另有以下接口差异：

- `ElasticBuffer` 支持 `group=None` 配合 keyword-only 的 `rank/world_size`；传入有效进程组时由组取得身份。`get_buffer_size_hint()` 对应使用 `group=None, world_size=ep_size`，或传入进程组而省略 `world_size`。`None` 表示选择显式身份方式，不表示禁止传入进程组。
- `dispatch(do_expand=None)` 用于区分省略与显式传值。fresh 默认 expanded；cached 继承原 handle 的布局，显式冲突会报错。普通去重布局不在支持范围内。
- `EPHandle` 增加 `is_low_latency`，用于标识实际执行路径；combine 自动沿用该路径。
- 配置、拓扑及调优查询只在实际实现的范围内可用；保留签名的方法可能报 `NotImplementedError`。V1 通信和内置 autograd 不在本版本支持范围内。HT 的手动反向通信接线见 [Elastic 接口](elastic.md#前向与反向通信)；LL 暂不支持该流程。

API 契约和导入测试、资源/事件测试、设备通信测试分别运行，入口见[测试说明](../tests/README.md)。
