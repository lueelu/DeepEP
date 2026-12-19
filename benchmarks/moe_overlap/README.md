# MoE communication and compute overlap

This benchmark measures the forward and backward passes of a single SwiGLU MoE layer using DeepEP. Serial and overlapping schedules use the same inputs, routing decisions and expert weights. Routed expert outputs feed the forward combine, and expert input gradients feed the backward combine. The device timer covers the selected window or layer. Full training steps and network bandwidth require separate measurements.

## Configurations

| Configuration | API and purpose | Tokens per rank | Hidden size | Experts / top-k |
| --- | --- | ---: | ---: | ---: |
| [v1_ep4_smoke.json](configs/v1_ep4_smoke.json) | V1, four-rank smoke test (default) | 32 | 256 | 8 / 2 |
| [v2_ep4_smoke.json](configs/v2_ep4_smoke.json) | V2, four-rank smoke test | 32 | 256 | 8 / 2 |
| [v2_ep16_compact_smoke.json](configs/v2_ep16_compact_smoke.json) | V2, sixteen-rank compact smoke test | 128 | 512 | 32 / 2 |
| [v2_ep16_compact_perf.json](configs/v2_ep16_compact_perf.json) | V2, sixteen-rank compact layer timing | 8192 | 2816 | 256 / 8 |

The V1 adapter uses `Buffer` with a shared `num_sms` setting. The V2 adapter uses `ElasticBuffer` and accepts independent `dispatch_num_sms`, `combine_num_sms` and `reduce_num_sms` settings. Both adapters select Global Clos. In V2, leave the legacy `num_sms` field at zero. A zero dispatch setting selects the backend default, and zero combine or reduce settings inherit the dispatch handle's count.

The performance configuration uses BF16, ordinary GMM with gradient accumulation, a weight initialization standard deviation of 0.006, and 32/32/32 dispatch/combine/reduce cores. It runs 10 warmups and 30 samples per round for five rounds. With `do_expand=false`, the benchmark groups received rows by expert and accumulates their contributions before combine. To compare compact and expanded layouts, copy this configuration and change only `do_expand`. Use each layout's serial result as its baseline.

## Running the benchmark

Run commands from the repository root. Use `--preset` with a file name without its `.json` suffix, or `--config` with a JSON file path. Both commands below print the same plan. Preview works even on a host without PyTorch or torch_npu. Each selected workload lists its modes, timing metrics and outputs to check.

```bash
python -m benchmarks.moe_overlap --preset v2_ep16_compact_perf
python -m benchmarks.moe_overlap --config benchmarks/moe_overlap/configs/v2_ep16_compact_perf.json
```

Use `--case layer` (default) for full forward and backward passes, `--case recompute_dispatch` for an isolated dispatch experiment or `--case all` to run them in that order. Add `--execute` and `--out` to collect measurements.

## NPU execution

For an NPU run, load a compatible CANN environment, install matching DeepEP and torch_npu builds, and make the configured number of NPUs visible. The examples below each run one process per device on a single node. Choose a new `--out` name for each launch. Set any site-specific cache paths and thread environment variables before launching. The benchmark sets PyTorch CPU threads to one per rank.

```bash
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 \
  --module benchmarks.moe_overlap --execute \
  --config benchmarks/moe_overlap/configs/v2_ep16_compact_smoke.json \
  --case all --out compact-smoke

python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 \
  --module benchmarks.moe_overlap --execute \
  --config benchmarks/moe_overlap/configs/v2_ep16_compact_perf.json \
  --case layer --out compact-layer
```

### NPU operators and compute stream limits

Routed experts use `torch_npu.npu_grouped_matmul` for the forward pass and input gradients (`group_type=0`). For weight gradients, the same operator uses `group_type=2` and the benchmark accumulates the results into FP32 buffers. Shared expert projections, SwiGLU, gating and attention replay use PyTorch operations on NPU tensors.

Set `compute_vector_cores` in a copy of a preset to control the compute stream independently of the communication core settings.

| Value | Compute stream |
| --- | --- |
| Omitted or `null` | Keep the current stream and tensor format settings. |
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

Use unprofiled runs for latency comparisons. To capture device traces, set `profile_iterations` to a positive integer in a separate run. The profiler writes to `rank<N>/profile_<case>_<mode>/`.
