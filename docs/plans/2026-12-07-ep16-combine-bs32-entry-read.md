# BS32 batched state and send_counts entry read

Base8449c9b/9c32215. Best qualified Mean28.33us comes from early credit1/RemoteFirst0 with24Send+32Recv,16wires,dynamic events,per-wire eager flags,bucket order. Early Clear4c50378 regressed28.37->28.69us, so it is excluded. Fused exit and larger splits also excluded.

Default-off DEEPEP_UBX_EP16_DIRECT_ENTRY_READ=1, Host-admitted onlyBS32/24Send. In RunDirect, ReadEntry for Sender cores submits32B local state to UB0 and4B send_counts[383] to existing SendLayout::scratch, then waits once for MTE2_S after one initial S_MTE2. Receiver cores retain their original state-only Read. RunSend skips its later count Read only in batch mode, preserving the same count/bounds/range validation. State is consumed by Scalar before metadata reuses UB0. Posted previous-bank release uses kBankStamp, disjoint from count scratch; nothing overwrites scratch before rows are read. Counts belong to the immutable Dispatch handle; no generation dependence is introduced.

Aligned32B state and unaligned4B count use the same DataCopy/DataCopyPad overloads as baseline. No new event IDs, fences removed beyond the redundant count Read pair, credit change, packet change, math change or Dispatch change. Output/flag clearing/state writes remain baseline. Early local credit prefetch remains enabled after the shared entry completion.

64 CPU checks passed in48.66s. CPU validation executes actual ReadEntry helper with deferred DMA for batch0/1, Sender/Receiver cores,zero/nonzero/capacity counts,verifying both destinations,one completion and UB guards. Actual production Sender runs the new preloaded-count path at the qualified wire16/early-credit1/bucket setting, alongside all prior order/wire variants. Host parser,receiver,bank/credit/layout and wire regressions also run. Native CANN9.3 validation pending.

Fresh .81 private gate:batch1 smoke4/full17 exact BS32 cases before same-build separate0/batched1 timing. Early-credit1/RemoteFirst0,seed1,50clock-align graph Level1 pure kernel samples,slow Mean/P99/tail10. Require independentFP32golden0 and16healthyidle pre/post. No BS64/128,Group4 or seed sweep. Stop on first phase failure. No gain assumed;target25.9us remains unmet.

Per-packet posting is still separate:current8packed event IDs protect16wire slots as pairs. A valid immediate schedule must prove each event's previous consumer has acknowledged it before reuse while preserving UB data retirement. Do not turn each pair into two unacknowledged Set operations.

## Host81 result

bf92e76de8125b3e106a34d75a1d02cc9b39b20e passed4smoke+17full exact checks,16healthyidle pre/post. Early-credit1/RemoteFirst0 fixed:separate Mean/P99/tail10(us)=28.45/30.65/28.28;batched=28.19/29.53/28.40. Matched Mean gain0.26us (~0.9%);tail10 did not improve. New best measured Mean28.19us,target gap2.29us;do not claim statistically stable improvement from one seed/run. Next posting experiment keeps entry-read1 and a matched same-build control.

Root /root/deepep-build-validation/ubx-ep16-combine-bs32-entry-read-bf92e76-host81-v1
Run bs32-entry-read-gate-1796603729576118338
Wheel SHA256 bb64af9bdf54d29d75f7194f25f4890b50b78802baca02a956b7b9531cb12033
