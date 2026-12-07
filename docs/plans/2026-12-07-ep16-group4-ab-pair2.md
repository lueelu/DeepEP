# group4_fast A/B 与 pair2_strict 对照执行计划

用户于2026-12-07批准完整A/B/C方案。此工作树从已验6113ddc隔离创建，保留未提交Burst实验。

## 固定条件

仅90.90.93.81、CANN9.3.0、frozen-A；seed1、clock-align graph50轮；占卡只读等待，绝不发信号。Dispatch/Combine分开；最终性能取Level1 kernel duration，报告最慢卡Mean、16rank Mean中位数、P99、tail10。模型精度仍UNASSESSED。

## A/B

- control：FM21、plan_mask3、tight_probe0、output_slots2、sameplane0。
- A：sameplane0，紧致[lo..hi] flag probe/clear；试output_slots4及6。保留2slot和旧probe作公平对照。
- B：A基础上sameplane1，远端4P组m>=2时优先从与source同平面(bit1)的实际有行专家中取最低k，否则全部成员最低k。
- 同一选举必须用于SourcePlan、RowMeta owner、Receiver参考和权重快照；handle及Session pin禁止跨配置误复用。
- span内部无效flags必须由原协议保证为零，跨轮bank复用与clear精确范围纳入测试。六输出槽不越过设备UB或硬事件池上限，完成前不可复用。
- 先CPU契约/延迟DMA事件检查，再4smoke+24full有序BF16 exact，再同轮对照；不将未验Burst4混入A/B。

## C（后续独立路径）

pair2_strict固定rank^2，同4P组直达、跨组只同平面Clos发送，跨平面数据先FM至配对出口。归约卡无本地行亦须发现任务并取权重；控制表及权重先写完、generation发布后才可读，沿用整Bank credit防跨轮覆写。建立独立有序BF16参考与源plan，不可用group4的选举参考替代。最终与Direct/A/B同机对照，按BS实测择优。

## 当前状态

实现中；尚无本计划A/B/C的CANN编译或实机结果。已有72.50us属于旧group4 mask3/FM21，不是新版本数据。
