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

Run commands from the repository root. The first command prints a plan using only the Python standard library. The second checks the layer math against PyTorch autograd on the CPU.

```bash
python -m benchmarks.moe_overlap --config benchmarks/moe_overlap/configs/v2_ep16_compact_perf.json
python -m benchmarks.moe_overlap --check-local-math --out refactor-cpu-check
```

The local check uses `LocalRoutingSimulator` in [validation/local_cpu_check.py](validation/local_cpu_check.py) to route tensors in one process. It compares both schedules with the [full-layer autograd reference](validation/moe_layer_autograd.py) in float64 and writes `cpu_check.json`. The six checks cover `Y`, `dX`, and the two weight gradients for each of the routed and shared experts.

To check routing across four CPU processes, run the [Gloo EP4 check](validation/cpu_gloo_ep4_check.py) with a fresh output directory. Add `--recompute-experts` to exercise expert recomputation.

```bash
python -m torch.distributed.run --nproc-per-node=4 \
  --module benchmarks.moe_overlap.validation.cpu_gloo_ep4_check \
  --out benchmark-runs/moe-overlap/gloo-ep4
```

`GlooRoutingAdapter` uses all-gather and all-reduce to check uneven routing and an empty expert. Each rank writes `rank<N>/result.json` after comparing the same six results for both schedules. Neither CPU check exercises DeepEP on NPUs or measures device performance. Run the offline test suite with `python -m pytest -q tests/moe_overlap/`.

## NPU execution

For an NPU run, load a compatible CANN environment, install matching DeepEP and torch_npu builds, and make the configured number of NPUs visible. The examples below each run one process per device on a single node. Choose a new `--out` name for each launch.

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

## Windows and layer schedules

The default `--case layer` runs the full forward and backward passes under both schedules in every measurement round. EP4 and EP16 use the same schedules. In `serial`, each communication finishes before its paired computation starts. In `parallel`, the layer schedules the following pairs at successive stages of the pass.

| Communication window | Work on the compute stream |
| --- | --- |
| `forward_dispatch` | Shared expert forward |
| `backward_cached_dispatch` | Shared expert backward and, when enabled, routed expert forward recomputation |
| `backward_combine` | Deferred weight gradients for both routed expert projections |

Both schedules wait for `forward_combine` to finish before adding the shared expert output. Each window timing covers its communication, computation and waits. Profiler ranges use `moe/<window name>/<paired computation>`.

Use `--case recompute_dispatch` to measure dispatch paired with causal attention replay. This diagnostic runs four controls: communication only, computation only, serial and overlap. Use `--case all` to run both the full layer and the diagnostic.

## Reading results

The default output directory is `benchmark-runs/moe-overlap/<out>/`. Each rank writes `rank<N>/report.json` with its configuration, correctness checks, environment and timings. Rank zero writes `summary.json` after all rank reports pass correctness and resource-release checks.

Each rank records its local math check in `cpu_oracle`. The [sampled reference](validation/sampled_moe_reference.py) reconstructs expert weights for selected input tokens and checks `Y` and `dX` without repeating communication. See `source_reference_diagnostic` and `fp32_reference_diagnostic` for the error statistics.

- For layer latency, use `modes.serial.total_us.mean` and the corresponding `modes.parallel.total_us.mean`. Both EP sizes also report `forward_dispatch_window_us`, `backward_cached_dispatch_window_us` and `backward_combine_window_us` for each schedule. Times are in microseconds. Each sample uses the slowest rank.
- For the effect of changing the schedule, read `overlap_benefit.parallel.total_us`. A positive `benefit_percent` means a shorter runtime. The 95% interval uses paired round means. Isolated window results are under `window_summary`. Measuring overlap as a fraction of device execution time requires a device trace.
- For a DeepEP revision comparison, run the same workload and schedule with both builds. Keep the benchmark source and runtime environment fixed. The comparator reads two layer summaries and writes a same-mode comparison to `regression.json`.

```bash
python -m benchmarks.moe_overlap --compare \
  benchmark-runs/moe-overlap/base/summary.json \
  benchmark-runs/moe-overlap/candidate/summary.json \
  --out revision-comparison
```

Use `--margin-percent` to supply a regression margin calibrated for the workload and hardware. Use unprofiled runs for latency comparisons and separate profiled runs to inspect kernel overlap.

## Trace analysis

Run `python -m benchmarks.moe_overlap.analysis.trace --help` for the single-window and aggregation options. For each rank, select a device process, kernel category, time window and separate communication and compute patterns. Use `--aggregate` on the resulting `temporal_overlap.json` files to weight coverage by communication duration.

The benchmark and trace commands accept `--reference-overlap` for [external observations](analysis/overlap_observations.py). The benchmark records them in `reported_overlap_reference`. Compare percentages only when the workloads and ratio definitions match.
