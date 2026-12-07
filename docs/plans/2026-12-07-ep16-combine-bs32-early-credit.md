# BS32 early local credit prefetch and RemoteFirst order

Base071ab4c/55506f1. Use24Send+32Recv,16wires,dynamic events,eager per-wire flags,bucket traversal. Exclude fixed IDs, bulk flags, fused exit and larger splits: their matched Mean improvements were marginal/absent; split28/32 was slower.

Two independent default-off Host/JIT options, each admitted only at BS32/24Send:
- DEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT=1: after send_counts and nonempty range validation, issue the local512B BankReady load before SendPipeline::Init and metadata Read. Its UB creditFrame is disjoint from every input, wire, metadata, stamp and scratch. No earlier Vector consumer exists in this launch. Metadata's subsequent MTE2_S completes its own read and preceding credit DMA; Acquire still issues MTE2_V before Vector Compare. The first Acquire consumes this snapshot without a duplicate load or initial V_MTE2. Every retry restores the original V_MTE2/load/MTE2_V/Compare/V_S sequence. GE and target mask remain unchanged. Generations1/2 and empty ranges do not prefetch. A stale snapshot can delay progress but cannot authorize premature reuse.
- DEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST=1: Target enumerates all12other4P-group ranks first, rotating group and lane by core, then the3nonself same-group ranks, and self last. Every target appears exactly once. Same bucket contents and per-target row order, same packet addresses and bytes. This assumes the existing rank-to-contiguous4P grouping used by prior topology probes; no topology or bandwidth claim is inferred from ordering alone.

No change to pair batching, event ownership, credit publication, bank clearing, FP32 reduction, Dispatch or public interfaces. The remaining per-packet-immediate Store proposal is a separate experiment: eight packed event IDs cannot be reused with an unacknowledged Set; retain the paired completion proof until a new schedule is tested.

62 CPU checks passed in43.72s. Production Sender is exercised for all5wire options x2flat traversal x2early x2remote modes with full payload/padding/flags, tails/ring wraps and event retirement. Sender Target code is extracted from the actual production layout rather than copied. Production layout verifies all16targets plus remote/same/self grouping for every rank/core. Actual credit functions run early0/1 with newer stamps and every128word individually stale on first probe, proving one-load fast path and two-load retry; existing bank/interleaving and receiver checks pass. Hardware compatibility remains pending.

Fresh .81 CANN9.3 private build, then early/remote/both each4smoke+17full exact BS32 cases before timing. Four same-build modes control(0,0),early(1,0),remote(0,1),both(1,1);seed1,50clock-align graph Level1 kernel samples, independentFP32golden. Report slow Mean/P99/tail10 andpre/posthealthyidle16. No BS64/128, Group4 or seed sweep. Stop at first failed phase, preserve logs. No expected-us claim until measured. Target25.9us remains unmet.

## Host81 result

9c3221532367ecf092bdb29f1c35b19fbafeba1f:early/remote/both each passed4smoke+17full exact BS32 cases. Pre/post16healthyidle. Same-build seed1 Mean/P99/tail10(us):control28.85/30.78/28.81,early28.33/30.69/28.40,remote29.00/31.36/29.04,both28.50/30.17/28.70. Early alone improves Mean0.52us (~1.8%). RemoteFirst did not improve Mean, so next candidate uses early1/remote0. Target25.9us remains unmet, gap2.43us. Do not infer link saturation or the latency of individual instructions solely from these aggregate timings.

Root /root/deepep-build-validation/ubx-ep16-combine-bs32-early-credit-9c32215-host81-v1
Run bs32-early-credit-gate-1796602725440233758
Wheel SHA256 587153c10e1d78ab2085116b44f9e903f1c81f0aa241961bbd64df855585797d
