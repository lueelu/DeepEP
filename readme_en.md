<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# DeepEP

[简体中文](README.md) | English

**DeepEP on Ascend** (`Ascend/DeepEP`) is an expert-parallel (EP) communication library for mixture-of-experts (MoE) inference and training on Ascend NPUs. It provides high-throughput **prefill** and low-latency **decode** communication, along with experimental **MegaMoE** operators that fuse expert communication and computation.

## News

**DeepEP v1.0.0 is now available.** This release provides expert-parallel communication for MoE inference and training on Ascend 950. Build from source or install the `ascend-deepep` wheel. [Quick start](#quick-start)

### Release highlights

- **V1 and V2 APIs.** `deep_ep.Buffer` provides the V1 API, and `deep_ep.ElasticBuffer` provides the V2 API.
- **Backend selection by machine type.** Both APIs can detect the backend or accept an explicit `machine_type`. DeepEP uses MTE on four-card Atlas 350 deployments. On UnifiedBus Global Clos, UDMA carries payloads and MTE handles metadata and local copies. [Backend guide](docs/machine_backends.md)
- **Atlas 950 SuperPoD communication.** High-throughput prefill and low-latency decode share the V2 dispatch/combine interface. The high-throughput path supports BF16 and FP8 dispatch, integrated Notify, routing handle reuse, and deduplication. [Elastic guide](docs/elastic.md)
- **MegaMoE (experimental).** The fused expert path supports W4A8 and W8A8 quantized inference, along with BF16 inference and training. [MegaMoE guide](experiments/megamoe/README.md)
- **EpGmmFused (experimental).** The optional BF16 operators `alltoallv_gmm` and `gmm_alltoallv` fuse AllToAllV with grouped matrix multiplication in either order. [EpGmmFused guide](experiments/ep_gmm_fused/README.md)

### Architecture

The public DeepEP interfaces select a communication backend for the machine. The diagram shows the core EP and experimental MegaMoE interfaces and their runtime, kernel, and communication components.

<p align="center">
  <a href="figures/architecture_en.svg">
    <img src="figures/architecture_en.svg" alt="DeepEP software architecture" width="800">
  </a>
</p>

```text
DeepEP/
├── deep_ep/
│   ├── backends/            # Machine-specific backends and shared Direct implementation
│   ├── buffers/             # Public V2 entry point and V1 compatibility import
│   └── utils/               # Events and shared utilities
├── ascend_deepep/           # Legacy Python import compatibility
├── csrc/
│   ├── bindings/            # mesh_clos Python/C++ bindings
│   ├── direct/              # Native code shared by UnifiedBus Global Clos and Atlas 350
│   ├── runtime/             # mesh_clos communication resource lifecycle
│   ├── ops/                 # mesh_clos host validation and kernel launch
│   └── kernels/             # mesh_clos Ascend C communication kernels
├── experiments/
│   ├── megamoe/             # MegaMoE quantized inference, BF16 inference and training
│   └── ep_gmm_fused/        # Fused communication and grouped matmul
├── cmake/                   # Build and installation
├── third-party/             # Dependencies
├── configs/                 # Deployment and execution configuration
├── scripts/                 # SDK setup, machine detection, and package validation
├── tests/                   # Correctness and regression tests
├── benchmarks/              # Performance benchmarks
├── docs/                    # Detailed documentation
└── figures/                 # Architecture and performance figures
```

[Architecture guide](docs/architecture.md) · [Documentation](docs/README.md) · [Contributing](CONTRIBUTING.md)

## Supported hardware and interconnects

| Hardware or deployment | Communication APIs | Guide |
| --- | --- | --- |
| Atlas 950 SuperPoD (Huawei Cloud A5 1D PoD) | V2 `ElasticBuffer` high-throughput and low-latency dispatch/combine | [A5 1D PoD](docs/machine_backends.md#atlas-950-superpod华为云-a5-1d-pod) |
| UnifiedBus Global Clos deployment | V1 `Buffer` and V2 `ElasticBuffer` dispatch/combine | [Global Clos](docs/machine_backends.md#灵衢全-clos-组网) |
| Atlas 350 accelerator card (Ascend 950PR, four-card UnifiedBus) | Single-host V1 `Buffer` and V2 `ElasticBuffer` dispatch/combine | [Atlas 350](docs/machine_backends.md#atlas-350-加速卡) |

## Atlas 950 SuperPoD

### Supported features

V2 `ElasticBuffer` supports high-throughput (HT) prefill and low-latency (LL) decode. V1 `Buffer` provides workspace, communication stream, event, and teardown APIs. V1 `get_dispatch_layout()`, `dispatch()`, and `combine()` are unimplemented on this backend. [API guide](docs/api.md)

MegaMoE is an optional experimental component with W4A8/W8A8 inference and BF16 inference and training. [Build instructions and full examples](experiments/megamoe/README.md)

### Minimal runnable examples

#### High-throughput prefill

Run with EP8 on one host. Put this code in the [shared script](#launch-and-cleanup). The example assigns one expert per rank, uses the identity as its expert function, and applies each routing weight once before Combine. Expanded dispatch groups received rows by expert.

```python
tokens, hidden = 64, 7168
x = torch.full((tokens, hidden), float(rank + 1), dtype=torch.bfloat16, device=device)
topk_idx = torch.full((tokens, 1), (rank + 1) % ep_size, dtype=torch.int64, device=device)
topk_weights = torch.ones((tokens, 1), dtype=torch.float32, device=device)

buffer = ElasticBuffer(
    group=ep_group, machine_type="mesh_clos",
    num_max_tokens_per_rank=257, hidden=hidden, num_topk=1,
    explicitly_destroy=True,
)
recv_x, _, recv_weights, handle, _ = buffer.dispatch(
    x, topk_idx=topk_idx, topk_weights=topk_weights,
    num_experts=ep_size, do_expand=True,
)
expert_out = (recv_x * recv_weights[:, None]).to(torch.bfloat16).contiguous()
out, _, _ = buffer.combine(expert_out, handle)
torch.testing.assert_close(out, x)
```

For HT training, the forward handle also supports manual backward communication. [Forward and backward communication](docs/elastic.md#前向与反向通信)

#### Low-latency decode

Run this example separately with EP16 on two eight-device hosts. Each rank has a token capacity of 32. With the EP group and `do_cpu_sync=True`, the sample uses exact receive lengths. The LL handle carries the routing weights that Combine applies to the expert outputs.

```python
tokens, hidden = 32, 7168
x = torch.full((tokens, hidden), float(rank + 1), dtype=torch.bfloat16, device=device)
topk_idx = torch.full((tokens, 1), (rank + 1) % ep_size, dtype=torch.int64, device=device)
topk_weights = torch.ones((tokens, 1), dtype=torch.float32, device=device)

buffer = ElasticBuffer(
    group=ep_group, machine_type="mesh_clos", num_bytes=8 << 30,
    num_max_tokens_per_rank=tokens, hidden=hidden, num_topk=1,
    explicitly_destroy=True,
)
recv_x, _, _, handle, _ = buffer.dispatch(
    x, topk_idx=topk_idx, topk_weights=topk_weights,
    num_experts=ep_size, do_cpu_sync=True,
)
assert handle.is_low_latency
expert_out = recv_x * 2
out, _, _ = buffer.combine(expert_out, handle)
torch.testing.assert_close(out, x * 2)
```

### Constraints

- HT supports BF16 and FP8 dispatch with an expanded layout. Fresh dispatch reads receive counts. Cached dispatch reuses the routing information in the handle.
- LL selection depends on actual tokens `B`, configured capacity `M`, EP size, dtype, weights, and call options. LL requires `0 < B ≤ M ≤ 256` and exactly 8 GiB of workspace. It uses server-level deduplication when `32 < M ≤ 256` and skips that step when `M ≤ 32`. The size hint estimates HT workspace. LL uses default stream options and supports repeated Combine with the same handle.
- Assign consecutive groups of eight EP ranks according to the physical interconnect domains. The workspace uses 1 GiB pages by default. [Layout, weighting, and shape limits](docs/elastic.md) · [Huge-page settings](docs/machine_backends.md#atlas-950-superpod华为云-a5-1d-pod)

### Tests

`tests/elastic/test_dispatch.py` and `test_combine.py` are the V2 HT device tests. Random routing and peer-table checks also belong to HT. `tests/elastic/test_ep_low_latency.py` exercises V2 LL. [HT tests](tests/README.md#ht-单机测试) · [LL tests](tests/README.md#ll-正确性与性能)

## Global Clos (UnifiedBus)

### Supported features

V1 and V2 provide dispatch/combine, including fresh and cached dispatch and BF16/FP8 dispatch. V2 supports independent UDMA Combine communication and final reduction core counts. [V1 entry point](docs/machine_backends.md#全-clos-v1-入口)

### Minimal runnable example

Run on one host with EP8, BF16, and `do_expand=False`. The sample assigns one expert per rank and multiplies by two as the expert function. It uses the fresh handle again for cached dispatch of new input. Put this code in the [shared script](#launch-and-cleanup).

```python
tokens, hidden = 128, 6144
x = torch.full((tokens, hidden), float(rank + 1), dtype=torch.bfloat16, device=device)
topk_idx = torch.full((tokens, 1), (rank + 1) % ep_size, dtype=torch.int64, device=device)

buffer = ElasticBuffer(
    group=ep_group, machine_type="global_clos",
    num_max_tokens_per_rank=tokens, hidden=hidden, num_topk=1,
    explicitly_destroy=True,
)
recv_x, _, _, handle, _ = buffer.dispatch(
    x, topk_idx=topk_idx, num_experts=ep_size, num_sms=8, do_expand=False,
)
expert_out = recv_x * 2
out, _, _ = buffer.combine(expert_out, handle, combine_num_sms=8, reduce_num_sms=48)
torch.testing.assert_close(out, x * 2)

next_x = x + 1
cached_x, _, _, _, _ = buffer.dispatch(next_x, handle=handle, do_expand=False)
next_out, _, _ = buffer.combine(cached_x * 2, handle, combine_num_sms=8, reduce_num_sms=48)
torch.testing.assert_close(next_out, next_x * 2)
```

### Constraints

Unexpanded dispatch sends one row per source token per destination rank. The example uses one route per token. With multiple local experts, use the received indices and weights to prepare the expert contribution for each row and preserve the layout expected by Combine.

The fresh dispatch stores `num_sms=8` in `handle.num_sms`. Cached dispatch and Combine inherit that count when their `num_sms` is zero. Explicit `num_sms` must match the handle. `combine_num_sms=8` and `reduce_num_sms=48` set the UDMA communication and final reduction core counts respectively. Each zero override inherits the resolved `num_sms`. [Core-count rules](docs/elastic.md#global-clos-v2-的独立-combine--reduce-核数)

See the [Direct initialization options](docs/machine_backends.md#direct-初始化参数) for SHMEM initialization timeouts, fusion, and huge-page defaults.

### Tests

Run `tests/clos/source/test_v1_v2_shared_backend.py` for single-host public API correctness. `benchmarks/clos/bench_v1_bandwidth.py` and `bench_v2_bandwidth.py` cover single-host and multi-host bandwidth. [Global Clos test commands](tests/README.md#灵衢全-clos-组网)

## Atlas 350 accelerator card

### Supported features

Single-host dispatch/combine is available through V1 `Buffer` and V2 `ElasticBuffer`. The current DeepEP `mesh_pcie` backend has no cross-host RDMA path.

### Minimal runnable example

Run the [shared script](#launch-and-cleanup) with EP4 on one host. Each rank has one expert, represented by multiplication by two.

```python
assert ep_size == 4
tokens, hidden = 64, 6144
x = torch.full((tokens, hidden), float(rank + 1), dtype=torch.bfloat16, device=device)
topk_idx = torch.full((tokens, 1), (rank + 1) % ep_size, dtype=torch.int64, device=device)

buffer = ElasticBuffer(
    group=ep_group, machine_type="mesh_pcie",
    num_max_tokens_per_rank=tokens, hidden=hidden, num_topk=1,
    explicitly_destroy=True,
)
recv_x, _, _, handle, _ = buffer.dispatch(
    x, topk_idx=topk_idx, num_experts=ep_size, num_sms=8, do_expand=False,
)
out, _, _ = buffer.combine(recv_x * 2, handle)
torch.testing.assert_close(out, x * 2)
```

### Constraints

Supply an EP process group or MPI communicator whose ranks are on the same host. Buffer initialization checks the Linux boot ID across ranks. After SHMEM initializes, it verifies each peer's metadata and workspace mapping before starting any communication kernels. MTE Combine and reduction inherit the dispatch core count. [Host and mapping checks](docs/machine_backends.md#atlas-350-加速卡)

### Tests

The current tests cover machine detection, single-host constraints, and MTE mapping checks. The shared Direct MTE test exercises the common implementation. The Atlas 350 public entry point still needs a dedicated end-to-end device acceptance test. [Atlas 350 test coverage](tests/README.md#atlas-350-加速卡)

## Quick start

### Requirements

| Component | Requirement |
| --- | --- |
| Platform | Linux, Ascend 950, a compatible CANN 9.2.0 build, and the matching Ascend 950 ops package |
| Python | ≥ 3.11 |
| Build tools | C++17, CMake ≥ 3.20, Make or Ninja, Ascend C/Bisheng |
| Drivers and firmware | Use Huawei's matching Q3 HDK, which includes the configuration required for peak performance. |
| Framework | PyTorch and `torch_npu` |
| Communication | SHMEM pinned in [dependencies.lock.json](dependencies.lock.json) and the URMA runtime |
| MegaMoE | CATLASS and SHMEM. See the [MegaMoE guide](experiments/megamoe/README.md) for dependency versions. |

### Installation

[Build guide](docs/build.md)

#### Option 1: Build from source

Load CANN and provide the prepared SHMEM SDK.

```bash
source /path/to/ascend-toolkit/set_env.sh
export SHMEM_ROOT=/path/to/shmem-sdk
```

```bash
git clone https://github.com/lueelu/DeepEP.git
cd DeepEP
export DEEPEP_NPU_ARCH=Ascend950
python -m pip install -r requirements-build.txt
python -m pip install -v --no-build-isolation --no-deps .
```

#### Option 2: Install the wheel from PyPI

Activate the target Python environment and load the matching CANN environment. Then run the following command.

```bash
pip install ascend-deepep
```

The wheel bundles the SHMEM runtime. After installation, use `import deep_ep` in Python.

#### Build MegaMoE (optional)

In an environment with matching PyTorch and `torch_npu` versions, load CANN 9.2.0 and run:

```bash
bash experiments/megamoe/scripts/build.sh
```

The script prepares the dependencies and installs a MegaMoE wheel with W4A8, W8A8, BF16, and Timer support. Subsequent builds reuse the validated SHMEM SDK. For a manual build, set `DEEPEP_BUILD_MEGAMOE=ON`. [MegaMoE guide for multi-node setup and validation](experiments/megamoe/README.md)

### Machine detection

Before launching a job, run `scripts/check_machine.py` on each node with the allocated physical NPU chip IDs. Construct the Buffer with `machine_type="auto"` for detection or pass a known backend explicitly. Inspect `buffer.machine_type` and `buffer.machine_selection` after initialization. [Probe commands and fallback rules](docs/machine_backends.md#运行前检查机型)

### Launch and cleanup

Create `demo.py` with the following setup, the selected scenario's code, and the cleanup block. The examples use Gloo for EP coordination and SHMEM for payload communication.

```python
import os

import torch
import torch.distributed as dist
import torch_npu
from deep_ep import ElasticBuffer

device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
torch.npu.set_device(device)
dist.init_process_group("gloo")
ep_group = dist.group.WORLD
rank = dist.get_rank(ep_group)
ep_size = dist.get_world_size(ep_group)
```

```python
torch.npu.synchronize()
buffer.destroy()
dist.destroy_process_group()
```

Set `ASCEND_RT_VISIBLE_DEVICES` on each host to the NPUs allocated to the job. `LOCAL_RANK` indexes that visible device list. On one host, set `NPROC_PER_NODE` to 8 or 4 for the selected scenario. For `mesh_clos`, set a job-specific SHMEM endpoint such as `export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:19091`.

```bash
torchrun --standalone --nproc-per-node="$NPROC_PER_NODE" demo.py
```

For the LL example, set `NODE_RANK=0/1` on the respective hosts and set `MASTER_ADDR` to node 0's reachable IPv4 address. Allocate separate torchrun and SHMEM ports and use the assigned NPU devices.

```bash
export DEEPEP_SHMEM_ENDPOINT="tcp://$MASTER_ADDR:19091"
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
    --master-addr="$MASTER_ADDR" --master-port=29500 demo.py
```

### Events and lifecycle

These examples use default stream options. The call establishes the output dependency on the current compute stream before returning. When a supported path uses `async_with_compute_stream=True`, the consumer stream establishes the dependency through the returned event. `current_stream_wait()` adds a stream dependency. Keep the collective call and teardown order consistent across ranks, and pass each handle back to its originating Buffer. The launcher coordinates shutdown after a job failure. [Events, resources, and failure handling](docs/api.md)

## Experimental branches

---

### MegaMoE

W4A8 quantized inference supports prefill and decode. BF16 inference and training share the same forward interface. [MegaMoE configuration and usage guide](experiments/megamoe/README.md)

## Acknowledgement

---

We thank [DeepSeek DeepEP](https://github.com/deepseek-ai/DeepEP) for the upstream EP interface and workflow reference, and the Ascend communication and compute library contributors supporting this project.

## License

---

Project material for which Lu Lu holds the relevant rights is licensed under the [BSD 2-Clause License](LICENSE). Other source material retains its own copyright notices and license texts.
