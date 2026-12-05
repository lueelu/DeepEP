# S2b Zero 独立候选

直接父版 `3bcc45d9a1601d7e46a472120f4a5128f084d2b8`；不包含旧 Owner 候选的任何提交。实现用户指定的 512 B Count + 每 Receiver 独立 prefix + 全局行均分方案。

## 实现

- 核 0..23：本地读取 routes，六组 Vector histogram 生成本段 stable q 的初始值；仅检查本段 token 的有效 Expert 互异。Direct-first，再至多一次 FirstHop；36 B relay header 位于物理3968..4004，Scalar 写前等待首次 Vector 清零，发包前 S_MTE3 发布，之后 packet 不变。
- 核 24..39：每核负责一个目标，Vector 统计24项 count；512 B 帧中 target==paired 的96..112存 bitmap，零值也发送。跨区目标按固定六槽写到 pair。
- 核 40..45：只转发 pair 对应六个 count 帧，零 count 不跳过；46..55直接等待 count。
- 全32个 Receiver：先检查16帧的全部128个 epoch word，再重新读8 KiB snapshot；Vector 算384项 inclusive prefix，Core24输出1536 B send_counts及192 B int64 expert totals，其余核不等它。
- 输出行连续均分给32核，Vector upper_bound九步、每批64行生成紧凑槽，支持超过64行的循环。最多512任务/核，保留8-task完整8片 flag probe、8槽原串行 Load/Wait/Output/Record；没有叠加 C-1 或 Pending 改写。
- 两 Bank 布局各自隔离，保留原192 MiB BS128 recv容量、512 KiB mirror、8 KiB countRecv和3 KiB countRelay。sender UB57 KiB，receiver64 KiB，epoch另加288 B。EP32源码及外部分离Tensor ABI不改。

## 输入与验证边界

有效 Expert 范围0..383；其它值忽略。同 token 内有效 Expert 必须互异，以保证每 expert/source 的 q<BS；生产 sender 会对违反该条件触发设备断言，并不是 native Host 同步 ValueError。原 normal ST 每 token 选择不同目标rank，满足这个约束。原 Owner 候选则支持重复 Expert；两者不应混写支持范围。空源/空专家允许，但仍参与全部 count。

Count整512 B写的body/尾flag可见性沿用现有分片协议，不能称512 B硬件原子写。Relay整包搬入后独立MTE2_S再由Scalar读头。旧Epoch到UINT_MAX后拒绝继续，需要结束session并初始化新存储；不是已经验证wrap复用。保持stream有序和各rank相同session轮次，不能并发跨stream复用Bank。

CPU命令：

```
python -m pytest -q tests/elastic/test_ep16_s2b_zero_control.py tests/elastic/test_ep16_s2b_zero_end_to_end.py tests/elastic/test_ep16_s2b_zero_sender.py tests/elastic/test_ep16_s2b_zero_receiver.py tests/elastic/test_ubx_ep16.py tests/elastic/test_ubx_dispatch_layout.py
```

16 PASS。执行实际生产 sender、count workers、snapshot等待、Vector prefix/任务映射和接收调度；MicroAPI算术及DMA/Event端点由host值模型替代。六组前缀统计对照Scalar oracle；四项输出对照原expert/source/token/k行序oracle；含BS32/64/128、空/invalid/集中/8条relay同rank不同Expert、512任务/核、部分ready、8槽延期输出和回绕、两侧guard；snapshot采样覆盖连续六Epoch/双Bank及127/128匹配时继续等待。四输出测试重新建立每轮reference，不据此证明实际kernel跨轮安全。

已完成root与交叉独立review，未发现确定阻断；CANN API组合、GM分片可见性、真实UB与设备性能仍待验证。CPU guard不是硬件guard。新增 header fence、relay Scalar解析与每Receiver8 KiB读取成本须实测，不以架构名称推断收益，不宣称下游combine metadata适配完成。

仅.79，冻结原A SDK，独立wheel/JIT/output；REF OFF，原test_ep_low_latency.py完整clock-align graph，串行BS32→64→128，与fresh3bcc三点对照。采样不并行构建；首次编译或正确性失败保存首错后停止后续设备组。此文写入时无目标构建/设备结果。
