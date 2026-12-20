# EP64 Hybrid LL 与层间混跑

在同一 HCCL 进程组中按层选择 A8W4、A4W4 或 A8W8。每次调用内的路由专家必须使用同一种精度。各 rank 必须按相同顺序准备并提交相同 BS、相同模式的调用。

| 项目 | 适用范围 |
| --- | --- |
| EP | 8 台 × 8 卡，组内每台的 8 个 rank 连续 |
| 模型 | H5120、I2304、TopK6、E384 或 E448 |
| 容量 | 每 rank 1～1024 个 token，所有 rank 实际 BS 相同 |
| A8W4、A4W4 | S1，A8W8 共享专家，路由权重在中间量化前应用，硬截断 SwiGLU |
| A8W8 | 独立 S0 层，MTE，在第二次投影后应用路由权重 |
| 混跑 | 单一 SHMEM 会话与工作流，各视图独立输入、计划与权重缓存。W4 视图各有独立 LL 窗口及跨机 CTP 队列 |

## 公开接口

使用编译了 MegaMoE 的 wheel，在各进程设置当前 NPU 并初始化 HCCL。若使用 StoreGroup，构造顺序应与下文设备用例一致。调用前检查进程组的设备顺序及网络环境。

```python
from deep_ep_experimental.megamoe import SymmBuffer, fp4_fp4_mega_moe, fp8_fp4_mega_moe

owner = SymmBuffer.mixed_ll(
    group, num_experts=384, num_max_tokens_per_rank=1024, num_topk=6,
    hidden=5120, intermediate_hidden=2304, num_shared_experts=1, ranks_per_node=8,
)
try:
    for bs in (32, 64, 128, 256, 512, 1024):
        owner.prepare(bs)
    for layer in layers:
        buf = getattr(owner, layer.mode)  # a4w4、a8w4 或 a8w8
        layer.copy_inputs_into(buf)
        forward = fp4_fp4_mega_moe if layer.mode == "a4w4" else fp8_fp4_mega_moe
        forward(layer.y, *layer.routed_weights, buf, activation_clamp=10.0, **layer.shared_kwargs)
finally:
    owner.destroy()
```

上例的 `layers` 由调用方提供。每层用 `transform_weights_for_mega_moe` 预转换一次。A4W4 选 `layout="a4w4_nd"`，A8W4 和 A8W8 选 `"auto"`。W4 的共享投影用 `shared=True` 转换，传入 `shared_l1_weights`、`shared_l2_weights`。A8W8 不传共享权重。首次使用新权重时先预热。不要在前向过程中原地修改已转换的权重。

每次将输入复制到对应视图的 `x`、`x_sf`、`topk_idx`、`topk_weights` 的前 BS 行。A4W4 另填 `x_fp4` 和 `x_fp4_sf`，由同一 BF16 源分别量化出 FP4 和 FP8。不可替换视图、独立销毁某个视图，或在多条流上并行覆盖同一输入。退出前销毁 owner，再销毁进程组。层间复用示例和位级校验见 [mixed_ll_ep64.py](../tests/w4a4/mixed_ll_ep64.py)。

## 设备验证

在 8 台 Ascend 950 主机安装同一份启用 MegaMoE 的 wheel，加载 CANN 和 SHMEM 环境。各机设置相同的 `MASTER_ADDR`、`MASTER_PORT`、`DEEPEP_SHMEM_ENDPOINT`，为 SHMEM 单独分配端口。按机器设置 `NODE_RANK`（0～7）和 HCCL 网络接口。`OUT` 指向本次运行专用的共享目录，使用绝对路径。

在各机从仓库根目录进入同一 Bash 会话，按顺序执行下列命令。先生成每机负责的 8 份 Golden，再对同一配置分别测精度和性能。四种配置各含 BS 32、64、128、256、512、1024，共 24 项。A4W4 的 `--input fp8` 表示使用预量化输入，路由专家实际使用 MXFP4。

```bash
set -euo pipefail
cd experiments/megamoe
RANKS="$((NODE_RANK * 8))-$((NODE_RANK * 8 + 7))"
launch=(python -m torch.distributed.run --nnodes 8 --nproc-per-node 8 --max-restarts 0
        --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT")
for cfg in ep64_ll_{a8w4,a4w4}_e{384,448}; do
    common=(--config "$cfg" --input fp8 --routing balanced)
    python -m deep_ep_experimental.megamoe.golden "${common[@]}" --ep-size 64 --ranks "$RANKS" \
        --check-tokens 0 --golden-dir "$OUT/golden"
    "${launch[@]}" --module deep_ep_experimental.megamoe.benchmark "${common[@]}" --mixed-ll \
        --mode accuracy --check-tokens 0 --golden-dir "$OUT/golden" --output-dir "$OUT/accuracy-$cfg"
    "${launch[@]}" --module deep_ep_experimental.megamoe.benchmark "${common[@]}" --mixed-ll \
        --mode perf --clock-align 1 --clock-align-lead-us 200000 --output-dir "$OUT/perf-$cfg"
done
```

### 三方精度和层间切换

使用同一份 Golden，逐项比较融合算子、小算子级联和 CPU 参考。每个 rank 校验全部 token、单次和累计专家计数。输出须有限，混合误差超过 0.01 的元素占比不超过 5%，最大混合误差不超过 0.1。每个 rank 和最差 token 的相对 RMSE 均不超过 2%。

```bash
"${launch[@]}" --module flash_cascade.accuracy --suite tests/w4a4 --mixed-ll --shared 1 \
    --golden-dir "$OUT/golden" --output "$OUT/cascade"

for e in 384 448; do
    "${launch[@]}" tests/w4a4/mixed_ll_ep64.py --experts "$e" --routing balanced \
        --bs 32 64 128 256 512 1024 --cycles 34 --output-dir "$OUT/mixed-$e"
done
```

每种专家数先运行 18 次独立前向作为对照，再用常驻视图交替调用 613 次。覆盖三种精度间全部六个切换方向，检查 BF16 输出逐位一致性、专家计数、跨机行数、缓存复用和资源释放。A8W8 S0 只验证混跑一致性。

### 汇总结果

各节点结束后，在一台机器的 `experiments/megamoe` 目录执行。第一条命令检查级联的 24 项结果，第二条核对精度与性能归档、设备时钟和版本信息，并逐档输出微秒数。它们只读取已有测试数据。

```bash
python -m flash_cascade.report "$OUT/cascade" --ep 64 --mixed-ll --shared 1
DEEPEP_EP64_RESULTS="$OUT" python -m pytest -q -s tests/w4a4/test_ep64.py::test_ll_results
```

EP64 的 P50、P95 使用关闭 Timer 的 `kernel_samples.json`。预热 10 轮后，每次采样先取 64 个 rank 的最大 kernel duration，再对全部 30 轮求分位数。`profiling.json` 的 `mean_us` 仍按主仓方式取后半段逐轮最小值的均值。与其他版本对比时，保持模型配置、BS 顺序、采样和统计方法一致。
