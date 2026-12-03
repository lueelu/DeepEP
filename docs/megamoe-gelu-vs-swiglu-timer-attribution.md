# MegaMoE GELU vs SwiGLU 打点归因报告

> 目的：把 EP16 / EP32 上 GELU 与 SwiGLU 的真实 timer 数据、代码路径差异和归因结论固化下来，让后续接手的人或 AI 能直接判断“哪些差异是激活函数本身，哪些是 early-weighting / prefetch 路径，哪些是共核反压”，避免把组合效应误记到 GELU 头上。

---

## 0. 给其他 AI 的 30 秒结论

1. **`AIV_SWIGLU` 变慢是 GELU 激活本身**：GELU 走 `ErfAPI::ErfSubsectionCompute`（或 LUT 双 `Gather`），SwiGLU 走 `Exp + Adds + Div + Mul`。单 tile 51.92 µs vs 5.93 µs（**8.8×**），且 GELU 的 `AIV_SWIGLU_WAIT` 为 0，说明是纯计算，不是等待。
2. **`AIV_GMM1_PROLOGUE` 变慢主要是 early-weighting 的 prefetch 路径**：GELU early（`topk_weights_type=1`）走 `Gmm1Aiv0PrefetchEpilogueGeneric`（等 GM tile 状态 + 从 GM 读回 + 反量化），SwiGLU late（`0`）走 `Gmm1Aiv0EpilogueGeneric`（直接消费 AIC 的 UB tile）。单次 26.89 µs vs 8.18 µs（**3.3×**），调用次数相同（50/core），所以不是“tile 数翻倍”造成的，而是单次 prefetch 成本。
3. **`AIV_DISPATCH` 变慢是调度/反压的连带效应**：dispatch 代码两臂相同，但 GELU 每核 slice 50 个 vs SwiGLU 46 个，且单次 span 17.16 µs vs 7.28 µs（**2.4×**）。dispatch 与 Activation/Combine 共用 AIV 核，激活变长会以核内等待/反压形式拉长 dispatch span。
4. **重要混淆变量**：当前对比是 **GELU early（`topk_weights_type=1`）vs SwiGLU late（`0`）**，同时改变了“激活函数 + 加权位置 + prefetch 路径”三件事。上述倍数是组合效应，**不能单独归因于 GELU**。
5. **端到端**：EP16 L01 W4A8，GELU 1.640 M token/s vs SwiGLU 3.246 M token/s；首窗掩盖率 Total **54.55% vs 63.53%（-8.97 pp）**。EP32 诊断值 **50.21% vs 55.11%（-4.90 pp）**，但非正式验收（两节点 build 不一致）。

---

## 1. 数据来源与可复现性

| 项 | 值 |
|---|---|
| 用例 | L01，BS=39280/卡，E=800，EP=16，topK=25，GMM1 4096×1536，GMM2 1536×4096 |
| 量化 | W4A8（`fp8xfp4`） |
| 拓扑 | 单机 16 卡，`backend=mte` |
| GELU arm | `gelu/perf-w4a8`，`run_id=071cd34d-1a3b-4ab7-85a2-aa8bb8d5d7d9`，`topk_weights_type=1` |
| SwiGLU arm | `swiglu/perf-w4a8`，`topk_weights_type=0` |

| timer ranks | `[0, 4, 8, 12]` |
| window | `window_tokens=256`，`windows_per_forward=154`，`iters=3` |

---

## 2. 测量口径（必须先读）

1. **单核中位数，不是跨核总和**。本文“每核耗时”指：对 28 个 AIV/AIC 核，各自累加该事件时长，再取中位数；“每核次数”同理。跨核总和会被核数放大，不能直接当延迟看。
2. **WAIT 是消费者等生产者**，不是硬件空闲。`AIC_GMM1_WAIT` 大 = AIC 在等 AIV0 的 prologue/输入；`AIV_SWIGLU_WAIT` 大 = 激活核在等 GMM1 tile。
3. **span 内含内部等待**。`AIV_DISPATCH`、`AIV_SWIGLU` 的 timer span 包住的不只是纯计算，还包含核内同步/反压，所以“变慢”可能是被下游拖住。
4. **首窗**。掩盖率只统计第一个 physical window（token `[0,256)`），不是全 batch；`Total` 是 Dispatch 与 Combine 的并集。
5. **GELU 是单投影**。`ActivationFactor(GELU)=ACTIVATION_N_SINGLE=1`，SwiGLU 为 `ACTIVATION_N_HALF=2`，所以 GELU 的激活 tile 数约为 SwiGLU 的一半（11/core vs 21/core），但单 tile 更贵。
6. **`AIV_SWIGLU_WAIT` 在 GELU 下计数为 0**：GELU early 的 prefetch 路径等待发生在 `WaitGmm1TileStatus`，但该 arm 未产生该事件；这本身是“GELU 激活 span 基本是纯计算”的直接证据。

---

## 3. 真实数据

### 3.1 首窗阶段分解（timer_breakdown，rank 0）

| 指标 | GELU | SwiGLU | 比值 |
|---|---:|---:|---:|
| head（到 dispatch） | 239.3 µs | 48.0 µs | 4.99× |
| launch（dispatch→首个 GMM） | 42.0 µs | 35.3 µs | 1.19× |
| **GMM window** | **1805.8 µs** | **1077.3 µs** | **1.68×** |
| tail | 345.5 µs | 85.8 µs | 4.03× |
| **visible span** | **2432.6 µs** | **1246.4 µs** | **1.95×** |
| GMM1 spans | 168.5 µs | 378.6 µs | 0.45× |
| GMM2 spans | 233.6 µs | 175.8 µs | 1.33× |
| **GMM uncovered** | **1403.7 µs** | **522.8 µs** | **2.68×** |
| input sync max | 191.9 µs | — | — |

> 关键：GELU 的 **GMM1 计算 span 反而更短**（单投影），但 GMM window 和 uncovered 大幅更长。说明瓶颈不在矩阵计算，而在 GMM1 前置准备、激活、通信 envelope。

### 3.2 每核事件统计（rank 0，28 核中位数）

| 事件 | GELU 每核总耗时 | GELU 每核次数 | GELU 单次 | SwiGLU 每核总耗时 | SwiGLU 每核次数 | SwiGLU 单次 | 总耗时比 | 单次比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `AIV_GMM1_PROLOGUE` | **1344.7 µs** | 50 | **26.89 µs** | 408.8 µs | 50 | 8.18 µs | **3.29×** | **3.29×** |
| `AIV_DISPATCH` | **857.8 µs** | 50 | **17.16 µs** | 334.7 µs | 46 | 7.28 µs | **2.56×** | **2.36×** |
| `AIV_SWIGLU` | **571.1 µs** | 11 | **51.92 µs** | 124.6 µs | 21 | 5.93 µs | **4.58×** | **8.75×** |
| `AIV_SWIGLU_WAIT` | — | 0 | — | 93.1 µs | 21 | 4.43 µs | — | — |
| `AIC_GMM1` | 153.7 µs | 11 | 13.97 µs | 371.3 µs | 21 | 17.68 µs | 0.41× | 0.79× |
| `AIC_GMM1_WAIT` | **1176.9 µs** | 11 | **106.99 µs** | 42.1 µs | 21 | 2.00 µs | **27.9×** | **53.5×** |
| `AIV_COMBINE` | 553.9 µs | 50 | 11.08 µs | 376.9 µs | 50 | 7.54 µs | 1.47× | 1.47× |
| `AIV_COMBINE_WAIT` | — | 0 | — | 22.0 µs | 50 | 0.44 µs | — | — |
| `AIC_GMM2` | 229.8 µs | 29 | 7.92 µs | 180.4 µs | 29 | 6.22 µs | 1.27× | 1.27× |
| `AIC_GMM2_WAIT` | 211.6 µs | 29 | 7.30 µs | 125.0 µs | 29 | 4.31 µs | 1.69× | 1.69× |
| `AIV_GMM2_PROLOGUE` | 461.2 µs | 50 | 9.22 µs | 306.4 µs | 50 | 6.13 µs | 1.51× | 1.51× |

> 读法：
> - `AIV_SWIGLU` 次数少一半、单次贵 8.75 倍，总耗时仍高 4.58 倍 → **纯计算差异**。
> - `AIV_GMM1_PROLOGUE` 次数相同、单次贵 3.29 倍 → **单次路径成本差异**（prefetch），不是 tile 数。
> - `AIC_GMM1_WAIT` 高 27.9 倍 → AIC 大量时间在等 AIV0 的 prologue，进一步证明 prologue 是上游瓶颈。
> - `AIV_DISPATCH` 次数只多 9%、单次贵 2.36 倍 → **不是 slice 数能解释的，主要是 span 内等待/反压**。

### 3.3 跨核总和（aggregate_events，rank 0）

| 事件 | GELU sum_us | SwiGLU sum_us |
|---|---:|---:|
| `AIV_GMM1_PROLOGUE` | 37299.6 | 11467.0 |
| `AIC_GMM1_WAIT` | 33040.0 | 1167.9 |
| `AIV_DISPATCH` | 24106.1 | 9352.8 |
| `AIV_SWIGLU` | 15567.5 | 3489.7 |
| `AIV_COMBINE` | 15325.4 | 10539.7 |
| `AIV_GMM2_PROLOGUE` | 12884.0 | 8568.9 |
| `AIC_GMM2_WAIT` | 6357.7 | 3386.0 |
| `AIC_GMM2` | 6321.4 | 5039.9 |
| `AIC_GMM1` | 4354.5 | 10443.1 |

> 注意：这是 28 核求和，只用于看“总工作量/总占用”，不要当单核延迟。

### 3.4 EP16 首窗掩盖率（`native-overlap.json`）

| 阶段 | GELU | SwiGLU | 差值 |
|---|---:|---:|---:|
| Dispatch | 57.58% | 64.83% | -7.24 pp |
| Combine | 55.80% | 64.03% | -8.23 pp |
| **Total** | **54.55%** | **63.53%** | **-8.97 pp** |
| 通信 envelope（Total） | 8307.5 µs | 4559.6 µs | +82% |
| 计算 envelope（Total） | 4532.0 µs | 2896.6 µs | +56% |
| 端到端吞吐 | 1,640,233 token/s | 3,245,661 token/s | -49% |

### 3.5 EP32 诊断掩盖率（非正式）

| 阶段 | GELU | SwiGLU | 差值 |
|---|---:|---:|---:|
| Dispatch | 68.13% | 62.50% | +5.64 pp |
| Combine | 38.18% | 54.94% | -16.76 pp |
| **Total** | **50.21%** | **55.11%** | **-4.90 pp** |
| 分节点 Total | node0 -2.69 pp / node1 -7.10 pp | | |

> EP32 的 Dispatch 方向与 EP16 相反（GELU 更好），但 Combine 大幅变差，Total 仍不达标。因两节点 wheel/source SHA 不一致，该结果**不是正式验收值**，只用于定位方向。

---

## 4. 逐事件归因

### 4.1 `AIV_SWIGLU`：GELU 激活本身慢（高置信）

**代码证据**

- GELU（`experiments/megamoe/csrc/kernels/mega_moe_common/epilogue/activation/activation_common.hpp`）：
  - `ComputeGeluFactor`（约 83–92 行）：`Muls(x, 0.70710678)` → `AscendC::ErfAPI::ErfSubsectionCompute(factor, scaled, mask)` → `Adds(factor, 1.0)`。
  - LUT 路径 `WeightedGeluVector`（约 115–136 行）：`Gather(base, table, page)` + `Gather(factor, table, pos)`，**每向量两次 Gather**。
  - `RunGELU`（139 行起）按行/向量循环。
- SwiGLU（`experiments/megamoe/csrc/kernels/mega_moe/epilogue/activation/swiglu_activation.hpp`）：
  - `RunSwiGLU`（24 行起）：`Mins/Maxs` → `Muls(-1)` → `Exp`（83）→ `Adds(1)`（84）→ `Div`（86/90）→ `Mul(up)`。
- 分派（`.../epilogue/block_epilogue_activation_mx_quant.hpp:340-347`）：
  - GELU 在 `TopkWeightsPrefetch && TileM==128 && TileN==256 && !IsInterleaved_ && geluTable_ != nullptr` 时走 LUT（343），否则走向量 erf（347）。

**数据证据**

- 单 tile 51.92 µs vs 5.93 µs（8.75×）。
- GELU 每核 11 次 vs SwiGLU 21 次（GELU 单投影，N 减半）。
- GELU `AIV_SWIGLU_WAIT` = 0；SwiGLU 有 21 次 × 4.43 µs 等待。→ GELU 的 51.92 µs 基本全是计算。

**结论**：这一项是真正的激活函数成本，优化点在 erf 近似或 LUT Gather 合并/预展开。

---

### 4.2 `AIV_GMM1_PROLOGUE`：early-weighting 的 prefetch 路径（高置信）

**代码证据**

- timer span：`experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp:212-226`，AIV0 的 `RunGmm1A8W4` 外包 `AIV_GMM1_PROLOGUE`。
- prefetch 分支：`.../mega_moe_common/stage/mega_moe_gmm1_activation.hpp`
  - `Gmm1Aiv0PrefetchEpilogueGeneric`（653 行起）：每 tile 先 `WaitGmm1TileStatus`（664），再 `Gmm1Aiv0PrefetchEpilogueTileGeneric` 从 GM 读。
  - `Gmm1Aiv0EpilogueGeneric`（679 行起）：非 prefetch，直接消费 AIC 的 UB tile。
  - 分派在 772/776 行：`TopkWeightsPrefetch` 为 true 走前者，否则走后者。
- tile 粒度：`.../mega_moe/mega_moe_arch35.hpp:195`
  `EPILOGUE_TILE_M = TopkWeightsPrefetch ? L1_TILE_M_128 : L1_TILE_M_256;`
- 单投影：`.../mega_moe_common/common/mega_moe_constants.hpp:106-110`
  `ActivationFactor(GELU)=ACTIVATION_N_SINGLE`，其他 `ACTIVATION_N_HALF`。

**数据证据**

- 每核调用次数相同（50），单次 26.89 µs vs 8.18 µs（3.29×）→ 是单次 prefetch 成本，不是次数。
- 连带 `AIC_GMM1_WAIT` 1176.9 µs vs 42.1 µs（27.9×）：AIC 在等 AIV0 把 tile 准备好。

**结论**：这一项的主因是 `topk_weights_type=1` 选择的 GM prefetch epilogue + 反量化，以及 `EPILOGUE_TILE_M=128` 带来的更细 tile；**不是 GELU 数学**。验证方式见第 6 节。

---

### 4.3 `AIV_DISPATCH`：共核调度与反压（中高置信）

**代码证据**

- timer span：`.../mega_moe/mega_moe_wave_a8w4.hpp:245-287`，包住 `ReloadDispatchCumsumRange` + `DispatchWaveRange`。
- dispatch 逻辑本身与激活函数无关；AIV 通信核同时承担 Dispatch、Activation、Combine。

**数据证据**

- 每核次数 50 vs 46（+9%），但单次 17.16 µs vs 7.28 µs（2.36×）→ 次数解释不了。
- 同核 `AIV_COMBINE` 也变慢（11.08 vs 7.54 µs），`AIC_GMM2_WAIT` 变慢（7.30 vs 4.31 µs）→ 全链路被激活/prologue 拖慢。
- EP32 上 Dispatch 掩盖率反而更高（68.13% vs 62.50%），说明 dispatch 的“慢”更多是 envelope 拉长，不是 dispatch 算法退化。

**结论**：`AIV_DISPATCH` 的变慢是“更长激活 + 更多 slice + AIV 共核”造成的 span 内等待，不是 dispatch 代码差异。不要直接优化 dispatch，应先缩短激活/prologue。

---

### 4.4 连带效应：Combine 与 GMM2

- `AIV_COMBINE` 553.9 vs 376.9 µs（1.47×），EP32 Combine 掩盖率 -16.76 pp。
- `AIC_GMM2_WAIT` 211.6 vs 125.0 µs（1.69×）。
- 解释：GELU 侧 GMM1 前置与激活占用 AIV 更久，GMM2/Combine 的启动被推迟，通信 envelope 变长，掩盖率下降。

---

## 5. 代码证据索引（可直接跳转）

| 主题 | 文件:行 |
|---|---|
| GELU erf | `experiments/megamoe/csrc/kernels/mega_moe_common/epilogue/activation/activation_common.hpp:83-92` |
| GELU LUT 双 Gather | `.../activation_common.hpp:115-136`（Gather 在 129、131） |
| GELU 主循环 | `.../activation_common.hpp:139` |
| SwiGLU Exp/Div | `experiments/megamoe/csrc/kernels/mega_moe/epilogue/activation/swiglu_activation.hpp:24,83-90` |
| 激活分派 / LUT 条件 | `experiments/megamoe/csrc/kernels/mega_moe/epilogue/block_epilogue_activation_mx_quant.hpp:340-347` |
| EPILOGUE_TILE_M | `experiments/megamoe/csrc/kernels/mega_moe/mega_moe_arch35.hpp:195` |
| ActivationFactor | `experiments/megamoe/csrc/kernels/mega_moe_common/common/mega_moe_constants.hpp:106-110` |
| GMM1 prologue timer | `experiments/megamoe/csrc/kernels/mega_moe/mega_moe_wave_a8w4.hpp:212-226` |
| Dispatch timer | `.../mega_moe_wave_a8w4.hpp:245-287` |
| prefetch epilogue | `.../mega_moe_common/stage/mega_moe_gmm1_activation.hpp:653-677` |
| 非 prefetch epilogue | `.../mega_moe_gmm1_activation.hpp:679` |
| prefetch 分支选择 | `.../mega_moe_gmm1_activation.hpp:772-776` |
| `AIV_SWIGLU_WAIT` scope | `.../mega_moe_gmm1_activation.hpp:642-651` |
| `AIV_SWIGLU` tile timer | `.../mega_moe_gmm1_activation.hpp:796,817` |

---

## 6. 混淆变量与验证矩阵

当前对比 **GELU early vs SwiGLU late** 同时改变：

1. 激活函数（GELU vs SwiGLU）
2. 加权位置（early `topk_weights_type=1` vs late `0`）
3. epilogue 路径（GM prefetch vs UB 直读）与 tile M（128 vs 256）

要拆开归因，必须补以下控制变量实验（同 EP、同量化、同规格、同 build）：

| 对比 | 隔离变量 | 预期 |
|---|---|---|
| GELU late vs SwiGLU late（都 `type=0`） | 纯激活函数 | `AIV_SWIGLU` 仍显著更高；`AIV_GMM1_PROLOGUE` 接近 |
| GELU early vs GELU late（都 GELU） | early-weighting / prefetch | `AIV_GMM1_PROLOGUE`、`AIC_GMM1_WAIT` 显著下降 |
| SwiGLU early vs SwiGLU late | 同上，交叉验证 | 同上方向 |
| GELU early vs SwiGLU early（都 `type=1`） | 激活函数（在 prefetch 路径下） | 隔离出 prefetch 下的 GELU 成本 |

> 在补齐之前，任何“GELU 比 SwiGLU 慢 N 倍”的表述都应注明是 early/late 组合效应。

---

## 7. 优化建议（按证据强度排序）

1. **确认 LUT 是否命中**：LUT 需要 `TopkWeightsPrefetch && TileM==128 && TileN==256 && !IsInterleaved_ && geluTable_ != nullptr`。若 `geluTable_` 为空会退回 erf 级数；若命中，两次 `Gather` 是热点，可考虑页基址合并、预展开或更低成本的 erf 近似。
2. **评估 GELU early 的 tile 粒度**：`EPILOGUE_TILE_M=128` 让 prologue 调用更多、AIC 等待更长。若能把 M tile 提到 256，prefetch 开销和 `AIC_GMM1_WAIT` 有希望明显下降。
3. **缩短激活以缓解 Dispatch/Combine 反压**：`AIV_DISPATCH`/`AIV_COMBINE` 的变慢是共核连带，激活变快后应同步收窄。
4. **EP32 正式验收前先统一两节点 build**：当前 `f55e4ce1` vs `c5005053`，`native-overlap` 会拒绝；需统一 wheel 并汇总 node1 rank 16–31。

---

## 8. 已知坑

1. **不要把跨核 sum 当延迟**：28 核求和会把单核 571 µs 放大成 15.6 ms。
2. **`AIV_SWIGLU_WAIT` 为 0 不代表没有等待**：GELU early 的等待在 `WaitGmm1TileStatus`，但该 arm 未产生该事件；判断“是否纯计算”要结合 `AIC_GMM1_WAIT` 和 span 形态。
3. **`AIC_GMM1` 更短不代表 GELU 更快**：GELU 单投影，GMM1 计算量本来就约为一半；要看 GMM window / uncovered。
4. **EP16 与 EP32 的 Dispatch 方向相反**：EP16 GELU Dispatch 掩盖率更低，EP32 更高；不要用单点外推。
5. **EP32 诊断值不是验收值**：两节点 build 不一致，正式结论必须统一 wheel 后重跑并汇总全部 timer rank。
6. **`input_sync_max_us` 在 SwiGLU arm 为 null**：该 arm 未记录 input sync 事件，不能据此说 SwiGLU 没有输入同步。

---
