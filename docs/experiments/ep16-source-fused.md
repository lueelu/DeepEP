# P4：同 Token 的 FirstHop / Direct 连续提交

父版 `586caf8b9489ecf016ad2ac47fca6abad120d7a4`，不叠加19e617f预取、peer base cache或输出行合并。

原路径先遍历全部 FirstHop，再遍历 Direct；同一源 Packet 即使命中缓存，仍需
Acquire → TokenLoaded → WaitLoad，发完后再次 Record。
候选按 task 中连续的 token 分组，仅装载一次 Packet、消费一次 load-ready 事件，
先发这个 token 的唯一 FirstHop，再发所有 Direct 目标，最后 Record 一次。
槽覆盖仍经过原 Acquire；所有 MTE3 提交排在该次 Record 之前。
Relay 路由等待/规划仍在全部本地 source 提交后，Relay 与收尾事件不变。
EP32、对称堆、路由复制、输出 ABI 不改。

代价是从“全部 FirstHop 优先”变成“每 Token 的 FirstHop 优先”；后续 token 的
首跳可能被前面 token 的 Direct 延后。是否改善端到端时延必须实测，不能仅凭事件数判断。

CPU 模型执行实际 issue 循环，对照无缓存/缓存/融合三策略：
16rank、BS32/64/128/256、空/invalid、混合路由、marker在direct之后、超过8槽复用，
核对全部目标 Packet bytes/写次数，融合每个有效 token 只装载及Record一次。
编排模型检查 source 先于 relay planning，并保留共享槽位及 drain 顺序。
这些是 Host 模型，不是 CCE/JIT 或设备边界验收。

设备计划：独立构建/JIT，使用原 tests/elastic/test_ep_low_latency.py 完整
BS32 correctness + graph clock 计时，与586同口径；不得调用已取消的P0-4 runner。
先看 Mean/P99/最慢Rank Mean，不自动合入或恢复旧复测，BS64/128后置。
