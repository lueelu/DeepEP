# 实验2：A基线Relay路由提前读取

直接父版A b1d6ceb，不叠实验1预取或cache。冻结A原SDK。
只改变route读取时机；relayTasks/relayCount仍在原PrepareEp16Relay位置生成。

SourceFused在每个token的Record后调用模板callback；默认no-op保持其他issue调用。
实际read-ahead状态只在首个source token后尝试一次。TryLocalRoute执行原flag协议的一次完整采样，
检查本段覆盖分片全部epoch words，不循环等待。未就绪/空source不留event，在原位置走原读取fallback。

ready后，CopyEp16RelaySegment将已发布的当轮片内路由异步搬到relayRoutes，
Alloc/Set一个独占MTE2_S事件。source继续提交；到原规划点Complete执行Wait/Release，然后只跳过重复读取，
原Build及Relay payload等待/发送不变。第一次Direct已提交，不能把远端ready变成本地首发前置依赖。
新事件不占8个payload loadReady/reuse的同方向池，也不使用Fetch来持有跨函数通知。

抽取原route body复制循环供早读和fallback共用；片边界及字节范围不变。
Scratch、sourceTasks、relayRoutes、payload和epoch区域互不覆盖。提前探测的同步成本包含在本候选中，
不声称early probe免费或有性能收益。早读成本现在落在source包络，后续诊断不得误解阶段变化。

12项Host检查通过，独立review无确认缺陷：
- 实际issue/Send编排覆盖callback在Record后、ready/not-ready、空source/relay及不提前Build。
- 实际Try/state/copy模型覆盖BS32/64/128/256全部24段、跨15Token分片、全部epoch words逐个损坏、
  epoch1/0xfffffff1、一次探测、不预读旧body、延迟DMA、一次消费及pending期间其它临时MTE2_S同步。
- 使用实际布局常量，核sourceRoutes/tasks及payload区域不变，事件全部消费释放。
模型不代替目标CCE编译、真实并发正确性或性能验证。

原ST BS32完整graph clock校准/统一target等待及100outputs/800tails，沿A参数/affinity，REF OFF、独立wheel/cache。
设备串行，测量无并行build。实验1已PASS但未整体改善A，不叠加。
先取得本候选正确性和性能，再以它作为实验3的提前计算父版；失败则先停。
