# EP16 Combine stage two

User-approved scope: C1-C4 from the supplied stage-one handoff, based on
7b403442a5cd41270b0498562ebc67c005b1f353. Worktree/branch:
DeepEP-ubx-ep16-combine-stage2 / codex/ubx-ep16-combine-stage2.
Keep the public API, wire header/slot ABI, V0/V1/V2 precision contract,
do_cpu_sync=0 graph operation and Dispatch D0/D1 behavior intact. Stage three
core-ratio/local-direct changes are outside this task.

1. C1: move two-bank reuse credit acquisition to entry; core 0 checks every
   peer's entire stamp >= generation-2, then all cores synchronize before writes.
   After local drain/SyncAll, cores 0..15 each publish to one peer and exit.
   Greater-than matching is necessary when a fast peer replaces an older stamp.
2. C2: batch token raw/partial flag sampling into padded per-slot regions,
   one MTE2/Vector/Scalar acquire per sweep, and preserve full 120/240-word checks.
3. C3: four sender slots, overlapped Scalar headers/MTE2, double receive/output
   slots at endpoint, double raw/partial slots at transit, paired reusable events
   with explicit drain at token/phase/launch boundaries. No waits on unissued events.
4. C4: bit-preserving register scatter packing for fragmented partials, preserving
   headers/flags/padding and non-finite representations.

Each capability has an independent compile-time ablation switch; compare C0,
+C1, +C2, +C3, +C4 without conflating changes. Implementation in entry/IO,
endpoint/transit and UB layout; focused CPU production-function tests in
existing elastic test conventions. Tests cover empty masks, 15/30-fragment tails,
arbitrary arrivals and epoch/bank skew including zero-work ranks and back-to-back
replay. Read-only independent review checks protocol and event ownership.

Validation: existing CPU regressions first; target CANN9.3/Ascend950 compilation,
real 16-rank official D0/D1, row metadata oracle, V0/V1/V2 precision and nine boundary
cases; graph capture and repeated replay. Use the established .81 frozen A SDK
and official clock_wait_table + NPUGraph + Level1 Task Duration pipeline with the
same seed/route/iteration windows as the stage-one baseline. Report slowest-rank
mean, median-rank mean, slowest-rank P99 and correctness/idle proof. API wall time
is not substituted for hardware kernel timing. Performance targets supplied by
user are hypotheses, not pass claims. Keep raw green logs local and return compact
revision-bound evidence through the existing cross-zone connection.

Implementation details: `DEEPEP_UBX_EP16_COMBINE_OPT_MASK` uses bits 1/2/4/8
for C1/C2/C3/C4 (default15). Host pins this mask for the entire Session; changing
it requires a new Session, because deferred-to-eager transition can skip bank
reuse credit. Mask0 preserves stage-one per-slot probe ordering; C1-off retains
the original exit join placement. Fixed 4B count-tail access avoids the inherited
28B GM overread. WireHeader reads/writes use explicit fields to avoid CANN TBAA
struct aliasing. Raw reduce and raw relay share receive slots; their owners drain
on mode transition before the other owner can reuse that UB.

Blue validation before first green build: 30 elastic/production-helper CPU checks
passed (25 baseline + 5 Stage2), and 9 UBX/RDMA adapter checks passed with the
existing POD test deselected. CPU models exercise actual production functions
under delayed transfer/consumer completion, but do not replace CANN or hardware
proof. Independent review confirmed C1 and shared-UB ownership invariants and
identified the Session mask-transition defect, now covered by the Host pin test.
