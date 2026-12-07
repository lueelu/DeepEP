# A6 Dispatch B1 实测

`.81` / CANN9.3.0 / seed1 / clock-align graph50轮，lead2s、interval1ms。源码537dbc94e22a574778953c5b330fc714e9a686d0，固定A6：FM21、plan3、tight probe、6输出槽、sameplane0。

## Dispatch D1 最慢卡Mean

单位us，与Combine分开。

|DISPATCH_MASK|BS32|BS64|BS128|
|---|---:|---:|---:|
|普通D1 control|18.65|25.36|44.35|
|0 原group4元数据|19.01|25.94|45.87|
|1 D1-1范围判断/早退|18.89|25.99|46.01|
|2 D1-2A owner快照批量写|19.23|26.65|47.38|
|3 两者|19.16|26.72|47.32|

mask0相对普通D1增量+.36/+.58/+1.52；mask1为+.24/+.63/+1.66；mask2为+.58/+1.29/+3.03；mask3为+.51/+1.36/+2.97。D1-1未见跨档稳定收益，D1-2A明显回退，不采用这两项为默认优化。零回退目标尚未达成。

此实验只测到总kernel回退，未对snapshot/Record/末尾drain做独立内部打点，不能给出各项独占耗时解释。新snapshot方法在批末等MTE3完成以保证私有UB可安全复用；该额外依赖是否主因仍需打点/消融证明。

## Combine 回归检查

最慢卡Mean/P99（us）。

|配置|BS32|BS64|BS128|
|---|---|---|---|
|DispatchMask0|28.59/31.40|41.28/44.66|67.39/71.09|
|DispatchMask3|28.65/31.62|40.97/43.95|67.31/72.22|

Combine性能保持原A6范围；这不抵消Dispatch回退。后续B2以DispatchMask0对照，逐项验证Final56、deferClear、直装wire、后移credit，不叠加未见收益的B1变体。

mask1/2/3各4smoke+24full、16rank有序BF16 EXACT_PASS。测试前后16卡健康空闲，无kill。模型精度依旧UNASSESSED；执行PASS不代表性能交付门槛通过。

## D1-2B边界

直接让Combine从Dispatch mem.recv读取owner weights会使旧handle在后续Dispatch复用接收bank后读取新数据。Combine whole-bank credit不保护Dispatch的接收池。为保持已验旧handle/graph语义，本轮不实现该裸地址方案，继续使用owned GM权重快照。若后续更改寿命协议，必须先明确并验证等价的持久副本保证。

## 产物

root `/root/deepep-build-validation/ubx-ep16-group4-delivery-537dbc9-host81-v1`，run `group4-delivery-b1-gate-1796633409298380927`；wheel SHA256 39ae6de39a6e853af066cefd53b1ba385c407a5f47f8632a3f3b58cf7406c72f。receipt、每mask验证JSON、Dispatch和Combine独立traces保留完整记录。
