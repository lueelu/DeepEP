# MoE communication and compute overlap

This benchmark measures one MoE layer with fixed routing and expert weights.
It compares serial and overlapping schedules and checks layer outputs and gradients.

| Configuration | Use | Tokens per rank | Hidden size |
| --- | --- | ---: | ---: |
| [v1_ep4_smoke.json](configs/v1_ep4_smoke.json) | Check V1 on four ranks (default) | 32 | 256 |
| [v2_ep4_smoke.json](configs/v2_ep4_smoke.json) | Check V2 on four ranks | 32 | 256 |
| [v2_ep16_compact_smoke.json](configs/v2_ep16_compact_smoke.json) | Check compact dispatch on 16 ranks | 128 | 512 |
| [v2_ep16_compact_perf.json](configs/v2_ep16_compact_perf.json) | Time the compact workload on 16 ranks | 8192 | 2816 |

From the repository root, print the default execution plan with
`python -m benchmarks.moe_overlap`. Use `--config` to select another workload.

For a device run, install compatible DeepEP and torch_npu builds, load the CANN
environment and make the configured number of NPUs visible. The following
command runs the compact smoke test on a single node with 16 NPUs.

```bash
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 \
  --module benchmarks.moe_overlap --execute \
  --config benchmarks/moe_overlap/configs/v2_ep16_compact_smoke.json \
  --case all --out compact-smoke
```

To measure layer performance, use `v2_ep16_compact_perf.json`, select
`--case layer` and choose a fresh output name. In
`benchmark-runs/moe-overlap/<out>/summary.json`, compare
`modes.serial.total_us.mean` with `modes.acd.total_us.mean` for the three overlap
switches enabled together. Times are in microseconds and use the slowest rank
per sample. For an expanded-layout comparison, copy the performance configuration
and change only `do_expand` to `true`. Use each layout's own serial timing as its baseline.
