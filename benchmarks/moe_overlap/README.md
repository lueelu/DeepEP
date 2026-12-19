# MoE communication and compute overlap

This benchmark measures the forward and backward passes of a single SwiGLU MoE layer using DeepEP. Serial and overlapping schedules use the same inputs, routing decisions and expert weights. Routed expert outputs feed the forward combine, and expert input gradients feed the backward combine. The device timer covers the selected window or layer. Full training steps and network bandwidth require separate measurements.

## Configurations

| Configuration | API and purpose | Tokens per rank | Hidden size | Experts / top-k |
| --- | --- | ---: | ---: | ---: |
| `v1_ep4_smoke` | V1, four-rank smoke test (default) | 32 | 256 | 8 / 2 |
| `v2_ep4_smoke` | V2, four-rank smoke test | 32 | 256 | 8 / 2 |
| `v2_ep16_compact_smoke` | V2, sixteen-rank compact smoke test | 128 | 512 | 32 / 2 |
| `v2_ep16_compact_perf` | V2, sixteen-rank compact layer timing | 8192 | 2816 | 256 / 8 |

The V1 adapter uses `Buffer` with a shared `num_sms` setting. The V2 adapter uses `ElasticBuffer` and accepts independent `dispatch_num_sms`, `combine_num_sms` and `reduce_num_sms` settings. Both adapters select Global Clos. In V2, leave the legacy `num_sms` field at zero. A zero dispatch setting selects the backend default, and zero combine or reduce settings inherit the dispatch handle's count.

The performance configuration uses BF16, ordinary GMM with gradient accumulation, a weight initialization standard deviation of 0.006, and 32/32/32 dispatch/combine/reduce cores. It runs 10 warmups and 30 samples per round for five rounds. With `--compact`, the benchmark groups received rows by expert and accumulates their contributions before combine. To compare compact and expanded layouts, repeat the command without `--compact`. Use each layout's serial result as its baseline.

## Running the benchmark

Run from the repository root. Preview the resolved parameters and checks with `python -m benchmarks.moe_overlap --api v2_elastic --case all`. Use `--help` to list the options. The default workload is V1 EP4 smoke. Each rank records the resolved configuration in `report.json` and rank zero includes it in `summary.json`.

For execution, load CANN and compatible DeepEP and torch_npu builds. Make one NPU visible per process and use a fresh `--out` directory for each launch. Match `--ep` to the total process count. V1 defaults to `--num-sms 32`. Selecting V2 sets that field to zero automatically.

### V1 EP4 smoke

```bash
torchrun --standalone --nproc-per-node=4 --module benchmarks.moe_overlap \
  --execute --out v1-ep4-smoke
```

### V2 EP4 smoke

```bash
torchrun --standalone --nproc-per-node=4 --module benchmarks.moe_overlap \
  --api v2_elastic --execute --out v2-ep4-smoke
```

### V2 EP16 compact smoke

```bash
torchrun --standalone --nproc-per-node=16 --module benchmarks.moe_overlap \
  --api v2_elastic --ep 16 --tokens 128 --hidden 512 --experts 32 \
  --width 128 --shared-width 128 --compact --recompute-experts \
  --case all --execute --out v2-ep16-compact-smoke
```

### V2 EP16 compact performance

```bash
torchrun --standalone --nproc-per-node=16 --module benchmarks.moe_overlap \
  --api v2_elastic --ep 16 --tokens 8192 --hidden 2816 --experts 256 --topk 8 \
  --width 768 --shared-width 768 --compact --recompute-experts --clamp 10 \
  --dispatch-num-sms 32 --combine-num-sms 32 --reduce-num-sms 32 \
  --warmup 10 --iterations 30 --repeats 5 --execute --out v2-ep16-compact-perf
```

### NPU operators and compute stream limits

Routed experts use `torch_npu.npu_grouped_matmul` for the forward pass and input gradients (`group_type=0`). For weight gradients, the same operator uses `group_type=2` and the benchmark accumulates the results into FP32 buffers. Shared expert projections, SwiGLU, gating and attention replay use PyTorch operations on NPU tensors.

Set `--compute-vector-cores` on the command line to control the compute stream independently of the communication core settings.

| Value | Compute stream |
| --- | --- |
| Omitted | Keep the current stream and tensor format settings. |
| `0` | Create a dedicated stream with the original vector core limit. |
| Positive integer | Create a dedicated stream, apply the limit and verify the device readback. |

Compare a positive limit against `0` with the same workload. Both runs use public tensor formats on the dedicated stream. The benchmark restores the previous stream and format settings on exit. Each rank records the requested, initial and effective limits in `compute_stream_limit`.

## Windows and layer schedules

The default `--case layer` runs the full forward and backward passes under both schedules in every measurement round. EP4 and EP16 use the same schedules. In `serial`, each communication finishes before its paired computation starts. In `parallel`, the layer schedules the following pairs at successive stages of the pass.

| Communication window | Work on the compute stream |
| --- | --- |
| `forward_dispatch` | Shared expert forward |
| `backward_cached_dispatch` | Shared expert backward and, when enabled, routed expert forward recomputation |
| `backward_combine` | Deferred weight gradients for both routed expert projections |

Both schedules wait for `forward_combine` to finish before adding the shared expert output. This dependency contributes to `total_us` without a separate window timer. Each of the three timed windows above covers its communication, computation and waits. `parallel` changes all three pairs together. To attribute an end-to-end improvement to a single pair, isolate that change in a separate experiment.

Each round alternates which layer schedule runs first. Each mode gets its own `warmup` iterations followed by `iterations` recorded samples. Rank synchronization and gradient resets happen before the NPU timer starts. Profiler ranges use `moe/<window name>/<paired computation>`.

### Recompute dispatch

`--case recompute_dispatch` skips the MoE layer entirely. It allocates the dispatch inputs and attention weights without creating expert weights or gradients. It measures fresh dispatch alongside causal attention replay under four controls (`comm_only`, `compute_only`, `serial` and `overlap`). Dispatch sends all saved input tokens. Replay uses the first `min(tokens, attention_tokens)` tokens, with `attention_tokens` defaulting to 32.

`--case all` checks both schedules for each workload before timing. It measures all layer rounds first, then all replay rounds using the same input tokens, routes and gates. Replay has its own timer and stays outside the layer's `total_us`.

The `recompute_experts` setting controls a separate operation within the layer. When enabled, the backward pass rebuilds routed expert activations during cached dispatch. It never consumes the attention replay output.

## Reading results

The default output directory is `benchmark-runs/moe-overlap/<out>/`. Each rank writes `rank<N>/report.json` with its configuration, correctness checks, environment and timings. Rank zero gathers the reports and writes `summary.json` after checking rank coverage, configuration, schedule results and resource cleanup.

Each rank records its PyTorch and torch_npu versions, local device model and DeepEP path. The summary includes rank zero's environment. Version checks across ranks cover PyTorch and torch_npu. Use the same DeepEP build and benchmark checkout on every rank, as the benchmark does not hash source or binary files.

Before warmup, each rank checks only the selected workloads. A mismatch stops the run. This checks schedule consistency only. Errors shared by both schedules can go undetected.

- For `layer`, it runs both schedules with fixed inputs, upstream gradients, routes, gates and weights. It clears accumulated gradients before each pass and saves an independent copy of the serial results. The comparison covers `Y`, `dX` and both projections' weight gradients for routed and shared experts.
- For `recompute_dispatch`, it compares `serial` and `overlap` on both the communication and attention outputs. An untimed combine returns dispatched tokens to source order for this check.

The check uses the RMS of each serial output matrix as its scale, separately for each routed expert. The error RMS must be at most `precision_rtol` times that scale. Each element must also satisfy `abs(error) <= precision_rtol * abs(serial) + precision_atol * scale`. The defaults are 0.02 and 0.002 respectively. A zero matrix must stay zero. Nonfinite values fail the check.

- For layer latency, use `modes.serial.total_us.mean` and the corresponding `modes.parallel.total_us.mean`. Both EP sizes also report `forward_dispatch_window_us`, `backward_cached_dispatch_window_us` and `backward_combine_window_us` for each schedule. Times are in microseconds. Every rank must supply a finite, positive time for each iteration. The slowest rank determines that iteration's sample.
- For the effect of changing the schedule, read `overlap_benefit.parallel.total_us` and the three window entries alongside it. For each repeat, compute `100 * (serial_mean - parallel_mean) / serial_mean`. `benefit_percent` averages those paired reductions. `repeat_benefit_percent` and `stdev_percentage_points` show how much the result varies across the `repeats` rounds.
- For the independent diagnostic, use `window_summary.recompute_dispatch.controls` and `window_summary.recompute_dispatch.overlap_benefit`. The latter compares the serial and overlap controls. A positive value indicates a shorter runtime. Measuring temporal overlap requires a device trace.

Use unprofiled runs for latency comparisons. To capture device traces, set `--profile-iterations` to a positive integer in a separate run. The profiler writes to `rank<N>/profile_<case>_<mode>/`.
