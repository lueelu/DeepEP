# P4 实验 A：同 Token 内 Direct 优先

直接父版 a747f90。保留融合发送、一次 Packet 装载、一次完整事件链、一次 Record，
以及本地 source 发送后再规划 Relay。仅将每 Token 的发送顺序改成 Direct → FirstHop。
不叠 R1/R2、发送预取或sender-drain；分核、对称堆、路由、Packet、输出ABI不变。

为隔离顺序，保留原marker扫描方式，只将其执行移到Direct循环之后，保存tokenBegin。
Record仍位于两类输出提交之后；标记task不用于expert数组索引。非融合阶段不改。
该策略与TileXR6a8的“全部Direct再全部FirstHop”不同；B全局优先、C错峰另立候选，不在本版叠加。

当前固定normal/seed0 routes SHA为f659b94843708961e99922d5200b02a18625f28a7bab956baeae5e80edeb9601。
按实际生产twoHop判定，4096个Expert任务含2592 Direct、1504 Relay；509个token同时含两类任务，
对应509个FirstHop Packet。这是Host对固定路由的统计，不是设备到达时间或实测带宽。

Host执行实际issue循环，16rank、BS32/64/128/256、invalid/空任务、marker晚于Direct、超过8槽回绕。
新增每Token全部实际输出地址序列检查，要求Direct*→mirror，保留字节、写次数、装载与通知验证。
11项Host检查通过；仍需CCE/JIT和设备正确性验收。

正式测试沿原test_ep_low_latency.py完整graph clock，.79/EP16/BS32/M256/H3584/K8/E384/FP8-int32/normal/seed0，
独立wheel/cache、REF OFF、100outputs/800tails，无并行构建。与a747的三项单批指标比较，不预先宣称收益。

阶段指标另列诊断，不能往正式计时包插入打点：
- Direct首/末Ready应定义为接收核检测到Flag就绪，不把发送提交或LoadIssued当物理到达。
- Relay flag等待、Flag采样次数、PayloadsIssued须来自当前候选诊断，不能复用P2a父版或用总时长推算。
- 未校准的不同核SYS_CNT不能组成全局时间线，阶段嵌套不相加；现有日志缺失则标missing。
先取得正式结果，诊断需独立固定pin、记录扰动与支持边界。
