# Zero-Polish：bitmap 与 Sender 收尾优化

独立父版：`f725dd93f3005b3a0a4ce14b3abe6e6595a38aa1`。该父版在 .79 原SDK/完整clock-align graph 下已通过 seed0 和 seed1/2/3 共四种 normal 路由。本候选按用户选择的路线A实现，不改该基线分支。

本包修改：

1. 配对 Count 帧的128-bit relay bitmap改为Vector计算。每64条route按目标Rank判定two-hop，归约为8个token bit，累计四个uint32 word。输入仍0..4096，输出仍frame[96..112)，不新增UB scratch、GM消息或同步；去掉原Count后为Scalar bitmap准备的V_S，保留Vector→MTE3发布依赖。
2. Source每核最多6槽，在循环前完成全部首次Vector零填充/epoch初始化，统一一次V_S；逐token写36 B头时无需再V_S，保留S_MTE3。继续使用原96 B对齐清零，避免对4004非32B起点直接调用Duplicate。Source没有槽复用；Relay仍按原Acquire保护MTE2覆盖。批预初始化可能推迟首包，实际收益须测。
3. Relay生产路径保留count1..8和每个descriptor的slot/source/topology检查；O(count²)去重及reserved zero扫描仅在`DEEPEP_EP16_ZERO_DEBUG_VALIDATE=1`或CPU完整validator中执行。release不是整包原子拒绝：若后续项非法，较早合法DMA可能已提交，但每次写入仍先验证地址。
4. 首个有效Source packet提交并Record后，对paired Count帧做一次TryLocalRoute。命中则读bitmap到既有独立UB区；未命中不等待远端发布，Source结束后仍走原Wait+Read。Try自身仍有采样与同步成本，不声称零成本或删除所有等待。

不纳入本包：WaitZeroCounts的flag acquire后重新读取8 KiB snapshot、16-task probe、C-1、Pending修改、输入ABI、EP32路径、核配比与对称堆布局。支持范围仍为BS32/64/128、每token有效Expert互异，未新增combine metadata支持。

CPU验证：

```
python -m pytest -q tests/elastic/test_ep16_zero_polish_bitmap.py tests/elastic/test_ep16_s2b_zero_control.py tests/elastic/test_ep16_s2b_zero_sender.py tests/elastic/test_ep16_s2b_zero_receiver.py tests/elastic/test_ep16_s2b_zero_end_to_end.py tests/elastic/test_ubx_ep16.py tests/elastic/test_ubx_dispatch_layout.py
```

18 PASS：实际MicroAPI bitmap算术对照Scalar oracle覆盖16rank×BS32/64/128、invalid/empty/全relay/边界token31/32/63/64/127及两侧guard；actual producer/relay帧与snapshot stale/partial测试保留；actual Sender两种debug/release模式验证immutable packet、源预初始化、probe命中/未中/空输入、八槽回绕、地址检查与事件消费；接收、四输出及EP16/EP32 host layout回归通过。MicroAPI算术与DMA/Event由CPU模型模拟，不代表CANN API或硬件可见性。权重构造采用all-mask Muls临时值加Select，不依赖未激活lane保留；CPU的Muls明确用zeroing模式复验。测试直接统计的两次V_S不含stub Try内部同步，不等于设备整个函数的总V_S数量。

后续目标验证：.79原A SDK、REF OFF、独立wheel/JIT/output、原ST完整clock-align graph，seed0 BS32→64→128。与f725同输入seed0三点22.21608625/31.66022375/49.24171750 µs对照，并保留多seed结果范围作参考。采样不并行构建；首编译/正确性失败保存首错停止。不得修改fit/validate阈值或将旧profiler缺ffts问题称已修复。性能结果回传后才决定采用与否，不预测具体收益。
