# EP16 Relay 读取与任务构建前移

基线 A b1d6ceb；沿用6605649的单次probe/独立route read事件机制。本候选合并读取与计算，不叠Source下一Token预取、Cache Hint或发送任务扫描优化。

首次Source packet全部Direct/FirstHop提交并Record后，回调单次探测当前epoch全部route flags。
Ready才读取独立relayRoutes，Wait/Release其独占MTE2_S，再构建relayTasks并保存count/planned。
该点之后继续Source，Source结束后仅消费已构建结果；Relay payload仍在Source之后发送。
未Ready不进入远端轮询；空Source未触发回调，两者在原PrepareRelay位置完整兜底。
planned与count分离，因此零任务不会被当作未规划。

Ready分支包含等待route copy完成和Vector规划，会暂停后续Source提交；只争取与先前已提交DMA重叠，不能声称Source与Relay计算独立并行或必然提高性能。
原8槽、Packet事件、对称堆、路由协议、EP32路径不变。source routes/tasks与payload不被relay规划覆盖。

CPU验证：原actual issue/orchestration、真实one-shot probe/route copy/owned event模型，以及实际融合回调的Ready/not-ready/空Source/重复回调/兜底调用计数。
目标CANN/JIT与设备结果单列，CPU模型不替代设备事件/流水验收。

使用原A SDK与test_ep_low_latency.py完整clock-align graph BS32；10warm/100iters/50tail，4校准窗口、64samples、2s lead、1replay。
采样期间无并行构建，报告Mean/P99/最慢Rank Mean及正确性、clock records/allwait/noearly。
