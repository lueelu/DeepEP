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
python -m benchmarks.moe_overlap --cpu-check --out cpu-check
```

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

| Previous label | Window name | Work on the compute stream |
| --- | --- | --- |
| A | `forward_dispatch` | Shared expert forward |
| B | `forward_combine` | Output addition that depends on combine completion |
| R | `recompute_dispatch` | A small causal attention recomputation on saved inputs |
| C | `backward_cached_dispatch` | Shared expert backward and, when enabled, routed expert forward recomputation |
| D | `backward_combine` | Deferred weight gradients for both routed expert projections |

The default `--case layer` compares two schedules. In `serial`, each communication completes before its paired computation starts. In `parallel`, both EP4 and EP16 enable `forward_dispatch`, `backward_cached_dispatch` and `backward_combine` together: each communication overlaps the computation in its own table row, at successive points in one forward/backward pass. Both schedules wait for forward combine before adding the shared output. Per-window timings remain available in the layer report.

Use `--case recompute_dispatch` (legacy alias `--case R`) for the optional attention replay diagnostic, or `--case all` for the layer and the diagnostic. The diagnostic measures communication only, computation only, serial and overlapping execution.

Older reports called the three window timings `a_window_us`, `c_window_us` and `d_window_us`. The new fields use the corresponding window name in the table plus `_window_us`. Each measures the entire communication and compute window. New Trace labels use `moe/<window name>/<paired computation>`. The comparison command still checks the benchmark source fingerprint when reading older summaries.

## Reading results

The default output directory is `benchmark-runs/moe-overlap/<out>/`. Each rank writes `rank<N>/report.json` with its configuration, correctness checks, environment and timings. Rank zero writes `summary.json` after all rank reports pass correctness and resource-release checks.

- For layer latency, use `modes.serial.total_us.mean` and the corresponding `modes.parallel.total_us.mean`. Both EP sizes also report `forward_dispatch_window_us`, `backward_cached_dispatch_window_us` and `backward_combine_window_us` for each schedule. Times are in microseconds. Each sample uses the slowest rank.
- For the effect of changing the schedule, read `overlap_benefit.parallel.total_us`. A positive `benefit_percent` means a shorter runtime. The 95% interval uses paired round means. Isolated window results are under `window_summary`. Measuring overlap as a fraction of device execution time requires a device trace.
- For a DeepEP revision comparison, run the same workload and schedule with both builds. Keep the benchmark source and runtime environment fixed. The comparator reads two layer summaries and writes a same-mode comparison to `regression.json`.

```bash
python -m benchmarks.moe_overlap --compare \
  benchmark-runs/moe-overlap/base/summary.json \
  benchmark-runs/moe-overlap/candidate/summary.json \
  --out revision-comparison
```

Create a fresh baseline after migrating to the two-schedule benchmark.

Use `--margin-percent` to supply a regression margin calibrated for the workload and hardware. Use unprofiled runs for latency comparisons and separate profiled runs to inspect kernel overlap.
