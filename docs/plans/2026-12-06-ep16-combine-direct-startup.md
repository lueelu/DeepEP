# Direct startup experiment and next topology gate

Base: a474ffc. Target: Ascend950 / CANN9.3.0, seed1, separate Dispatch and Combine timings.

The send pipeline initializes six disjoint input/wire slots before reading RowMeta. Per-slot V_MTE2 orders padding before the first input DMA; packed V_MTE3 orders initial flags and payload Copy before every Store. The former global initialization V_MTE3 wait is removed. Six event IDs per relevant type leave two IDs for transient credit fences. Empty sender ranges allocate no events.

Production keeps source/token/k address bounds. Expert ownership and reserved-word diagnostics are enabled with DEEPEP_UBX_EP16_DIRECT_VALIDATE_METADATA=1. Both variants need target validation. No row order, wire format, bank credit, helper, or Dispatch device change.

CPU sender/receiver/protocol/Host checks: 12 passed. Independent review found no concrete event/lifetime defect. Hardware compile/correctness/performance remain pending; no timing gain claimed.

Measure current 24+32 and 28+28 on all BS with one seed, 50 clock-aligned graph iterations. Retain a474ffc 32.20/52.73/94.29 us on host81 as the primary reference. Diagnose last-token and exit tails from per-iteration same-core timestamp extrema, never kernel-minus-core-median arithmetic.

Next large-BS gate: compare matched 4P push and pull bulk transfers using immutable initialized symmetric GM input, disjoint per-writer output, end-to-end completion, correctness checks and equal active cores/bytes. Concentrated route kernel throughput is not a physical-port bandwidth measurement. Only after this gate choose sender-side 4P reduction and Clos return direction.

Group metadata can be derived from the eight expert IDs already present in IdentityTrailer. RowMeta has 96 reserved bits, but IdentityTrailer only has 32 reserved bits: do not insert 40 bits into that trailer. A future opt-in group ABI can populate RowMeta group masks/reducer lanes during receiver decode, or compute a Combine plan from owned route tensors; measure added Dispatch cost independently. No group ABI is enabled in this experiment.

BF16 partial is an experimental numerical mode. Report absolute error, relative error away from zero, normalized error and cosine similarity. Keep exact FP32 Direct as control. Model acceptance thresholds are presently unavailable; do not invent them or label BF16 model accuracy accepted.
