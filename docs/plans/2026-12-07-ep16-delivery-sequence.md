# A6 交付推进顺序

用户批准基于284c0a0，固定A6：FM21、plan_mask3、tight_probe1、output_slots6、sameplane0。先准备B1，硬件等待C的P1/P2完成，不并发占用`.81`。

B1：D1-1范围判断/同组早退/减少除法，D1-2A每batch复制owner权重到独立UB后及时Record，再批量写出owned GM snapshot。先保持全部旧handle、bank、graph及metadata契约；CPU oracle明确反映任何受控字段变化。

条件性D1-2B只有仍余>.25us才评估：直接保存Dispatch接收池地址不能保证旧handle经后续Dispatch后重用，也不能由Combine bank credit保护。不得以此替代owned snapshot；需要等价寿命保证才可实现。

B2逐项开关递增消融：C1全56核Final静态分配与FinalOnlyInit；C2延迟Member/Final flags清理但Finish排空；C3group4专用MTE2直装wire与activeWires（先FM后FM+Clos）；C4先做本地建表、首远端写/Ready前确认AcquireBank。每项都先exact再测，保留独立归因，不把方案预测当时延结果。

验收仅`.81`、CANN9.3.0、seed1、50轮clock-align graph；占卡只读等待，绝不发信号。Dispatch、Combine分开。目标Dispatch约零增量、BS32≤25.9us、BS128不劣于约67.8us；BF16模型门限未给，ordered BF16 exact不能替代模型精度验收。默认路径推广待全部交付门槛通过。
