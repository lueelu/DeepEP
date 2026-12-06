# BS32 sender metadata/order ablation

Prior host81 wire gate d10aaa7: legacy31.39us, two-input/six-wire31.55us, two-input/eight-wire30.36us; all changes remain opt-in, target25.9us not met. User restricted further performance work toBS32 and one seed. No Group4 orBS64/128 profiling is scheduled.

Add DEEPEP_UBX_EP16_DIRECT_FLAT_SEND=0(default)/1. Host rejects the experiment for BS other than32. Flat mode validates every local RowMeta and computes the same actual target-credit mask before any payload send. It skips head/tail initialization, UB linked-list construction and16-bucket traversal; instead it visits every local immutable row once, starting at(rank+core)%row_count and wrapping. Range partition, address bounds, optional ownership/reserved checks, packet destination, bank credits, wire payload and Source k-order reduction are unchanged. GEMM/Dense row order is unchanged. This is an order/Scalar-overhead experiment; it can change incast and is not assumed faster.

The helper shared by bucket and flat keeps the existing production address guards. Actual-production deferred DMA tests cover both orders with legacy, six-wire and eight-wire layouts; all payload/zero-padding/120flags and original metadata are compared, and all events released.20 relevant CPU tests passed. New matched hardware control is required because refactoring an inline guard may affect generated code.

Host81 isolated gate: seed1, BS32 only,17 strict numerical/metadata/bank/NaN/handle/graph fixtures for flat8 andflat0. Then compare bucket8,flat8,flat0 on50 clock-aligned graph kernel samples, all16ranks. Keep Mean/P99/tail10 and full rank samples. Do not time Dispatch together with Combine, do not launchBS64/128, and do not relax max_abs=0.
