# Group4 Dispatch B1 实验

基于 `284c0a0`，只优化 Group4 Dispatch metadata；Combine B2 和 D1-2B 不在本实验内。原 Pair/Direct/Plane8 路径不启用本开关。

`DEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK` 严格接受 `0..3`，默认 `0`。bit 0 开启 D1-1；bit 1 开启 D1-2A。仅 Group4 metadata JIT 传入编译宏，未开启分支编译排除。

D1-1 用本地 4P expert ID 区间代替逐项除以 24。源与接收 rank 同 group 时只维护旧 RowMeta 的 mask，不计算 owner；保留原 RowMeta[5] 的同组 mask 合同。跨组按现有 SAMEPLANE=0/1 规则选择 owner，用区间比较计算 rank，保留最低 k 的选择顺序。SourcePlan 同步用 expert ID 的 96/192/288 阈值计算 group；SAMEPLANE=1 用组内 24/48/72 阈值计算候选 rank，SAMEPLANE=0 仅首个候选计算接收端 reducer rank。SourcePlan、路由和输出顺序不变。编译器可能已将原常数除法折叠，收益必须由实测判断。

D1-2A 在 batch 的 MTE2→Scalar acquire 后，将 owner 的 8 个 FP32 weight bit 原样复制到独立 UB snapshot，再 Record 当前槽。所有 row 的 metadata decode 后，统一建立 Scalar→MTE3 依赖，发布 owner snapshots，再等待 MTE3→Scalar 完成；下一 batch 才能复用 snapshot。Record 不再覆盖 owner weight 的 GM DMA。为避免每行新建 MTE2→Scalar 同步，Record 仍在 batch decode 内，在当前 row 的 snapshot 完成后触发；没有提前到 OutputRow 后、snapshot 前。

UB 证明：8 个 receive slots 为 `[0,32768)`；RowMeta 为 `[45056,61440)`，最多 512 行；新 snapshot 为 `[61440,61696)`，8×32B，32B 对齐；接收 UB 总分配仍为 65536B，剩余 3840B。每波最多 8 行，因此 ownerCount≤8。snapshot 与 receive slots、metadata、probe 和 plan 不重叠；batch 末尾 drain 保证后续波不能覆盖仍被 MTE3 读取的 snapshot。Handle 仍持有独立 owner_weights GM Tensor，后续 Dispatch 和旧 handle 的重复 Combine 不引用 UB snapshot。

验证先执行实际生产 Decode/Record 的 CPU 延迟 DMA 模型，覆盖四 mask、两 SAMEPLANE 配置、满 8-owner 波及连续复用，另核对原 Count SourcePlan 的独立 oracle和严格 Host parser。CPU 通过不证明 CANN API、硬件同步或性能收益；真实构建及 `.81` 独立功能/Dispatch 时延采样由主代理串行安排在 C 测试之后。
