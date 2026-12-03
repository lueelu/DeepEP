# opt38 A PR75 repair status (R1-R22)

This file records the repair mapping, offline evidence and the explicit
device/performance status for the opt38 A / token_in_dispatch entry.

## Version

- Base: `lueelu/DeepEP:feat/roce-support` at `76fe4b0`
- PR: #75 (`feat/opt38a-token-in-dispatch`)
- Device status: **NOT_RUN / AWAITING_VALIDATION**
- Performance status: **N/A** (no device Duration has been produced here)

## R-task mapping

| Task | Implementation |
|---|---|
| R1 | `Context.pairedRank = (rank+16)%32`; every top-k/dense PUT and matching Quiet now uses that same peer and QP. `other` remains only a host base / assigned-source index. |
| R2 | `opt38a_ub_audit` reports `reported_ub_bytes`, `launch_ub_bytes` and `explicit_ub_end=237760`; `strict` refuses an unproven ceiling, `reference` reproduces the historical device-query launch request. Both native entries take the selected policy. |
| R3 | Driver binds `LOCAL_RANK` explicitly, constructs `ElasticBuffer(group=...)`, removes explicit rank/world, and propagates output/consumption failures with MIN reductions. |
| R4 | `dispatch_opt38_a_submit` accepts preallocated tensors only; the driver keeps 113 independent sets. Metadata is `0xA5`-filled and only valid rows are overwritten. |
| R5 | Device main path uses `asc_frequency_histogram_bin0` + register gather/unpack, `asc_squeeze` stable compact, `route_q` for general q. |
| R6 | Counters are read once into the packed UB, totals/before/base come from that copy; core 0 emits the inclusive 384-entry prefix and descriptor. |
| R7 | Three immutable frames per round; round 1 drains before reuse, round 2 stays pending until after row planning/retry. |
| R8 | Packet and count reads start together; ready packets persist; only missing packets are re-probed; row planning starts as soon as counts are ready. |
| R9 | 256 independent 32-byte identity slots at `[54016,62208)`; one scalar-to-MTE3 ordering point replaces per-row waits. |
| R10 | Paired/owner publishers send IDs first, overlap the weights load, then send weights; owner and FIRST_HOP are separate roles. |
| R11 | Remote metadata uses verified IDs + `route_q` (member q is the member's own q), loads weights only for blocks that need FIRST_HOP, and can prefetch counts. |
| R12 | `SubmitTable` issues per-expert 4B/12B strided bursts plus a contiguous relay range, with no per-expert scratch copy or drain. |
| R13 | Shifted LOCAL tables are submitted before the remote plan/retry and confirmed just before the final remote output. |
| R14 | Core roles 0..55, including 0/37/54/55 and both sender rounds, are kept; core 54 validates the complete 64 KiB mirror. |
| R15 | Driver and timing tool execute each of the 113 fresh samples exactly once; prefill runs once before the batch. |
| R16 | `tests/elastic/opt38a_timing.py` reuses `ll_clock_model` and the native clock-wait table, runs the Exp100 prefix and direct100 sequence, and extracts `dispatch_opt38a_jit` only. |
| R17 | Driver verifies all 113 sample outputs/tables/totals, snapshots mirror + paired dense, and runs the actual-table weighted consumption chain. |
| R19 | `tests/test_opt38a_repair_offline.py` implements O01-O30; `tests/test_opt38_a_reference.py` keeps the four fingerprints and the 8192/4119/1004/3069 chain. |

## Offline evidence

- `python -m pytest tests/test_opt38_a_reference.py tests/test_opt38a_repair_offline.py -q`: **29 passed**.
- Exact section-5 fingerprints: top-k, rank-0 identities, rank-0 FP8 output and rank-0 scales all match.
- Actual-table consumption chain: 8192 rows / LOCAL 4119 / FIRST_HOP 1004 / TERMINAL 3069 / inverse 3069 / 1024 source tokens, max error `0.0`.
- Device packing model (route_q + compact + packed publish) matches the reference for all 32 ranks.

## Compile evidence (compile only; no NPU execution)

- Ascend950 CANN 9.2.0 container: host wheel build succeeded
  (`ascend_deepep-0.1.0.dev5-cp312-cp312-linux_aarch64.whl`).
- Both JIT entries compiled with bisheng from the final source
  (`dav-3510`, HNS_1825, `PI_ON_CHIP=0`):
  `dispatch_opt38a_jit` and `prefill_opt38a_jit`.

## Round 2 (base 56c617f)

| Task | Resolution |
|---|---|
| F6 | Length results now occupy four 32-byte slots (`51200 + 32*b`; metadata `9216 + 32*b`); consumers read the first word at `+8*b`. This removes the observed device `340` alignment access. |
| F1 | `UnpackCounts12` performs the 1/2/4/8 register scan and stores exclusive offsets plus total; `PrefixVf` computes total/before/base with 8x64 gathers and folds; `SendCountsVf` transposes source-major counts into six 64-lane expert-major vectors and scans with a carry. |
| F2 | `BuildGroupQ` restores the four-batch group results (`mask/count/firstK`), uses two 128-bin byte histograms for per-token q, keeps histogram state in UB, and reuses the member's own q for FIRST_HOP relay. Scalar token classification is no longer on the device path. |
| F3/F5 | Driver exposes explicit `all_113_outputs_checked` and evidence fields and never reports performance. The timing tool has `--prepare-only`, `--skip-clock-wait`, a three-state formal gate, and a MIN stop exchange; skip/prepare-only can never report PASSED or a mean. |
| F4 | Timing evidence records sample ranges, prefill-once, Exp100, wait-record shape, direct100 sequence, all-113 verification, UB policy and gate status; missing evidence fails the gate. |

Round-2 offline result: **46 passed** (`test_opt38_a_reference.py` + `test_opt38a_repair_offline.py`), including L01-L08, M01-M03, G01-G02 and F03-F05. Device JIT `dispatch_opt38a_jit` (67616 B) and `prefill_opt38a_jit` (3328 B) compile on the 950 CANN 9.2.0 container; no NPU run.

## Round 3 (base d5d77d6)

| Task | Resolution |
|---|---|
| G1 | `UnpackCounts12` now forms exclusive offsets 0..11 and broadcasts the reduced total into lane 12, then performs one aligned 13-word store from the packed base. The old `packed+48` store is gone; count-record padding stays zero. |
| G7 | `GroupQuery` uses paired indices `(bin & 127) >> 1` in 0..63, only lanes 0..7 are valid, low/high gathers carry their own masks (`bin<128`, `bin>=128`), and invalid lanes get a safe index and zero result. |
| G2 | Each `GroupAdd` is followed by a V→S wait so its last `binTemp` read completes before the next scalar rewrite; hist state stays in UB and every reuse is bound to vector completion. |
| G8 | Register-source `asc_gather` is used for the 1/2/4/8 and 1/2/4/8/16/32 scans, prefix folds and send-count carries; scan scratch spills are removed. UB-source gather remains only where the source is genuinely UB (counts/packed/hist). |
| G4/G6 | The driver now gates sample0 output+snapshot, sample0 actual consumption, sample1/2, warmup and formal separately; any non-rank0 output failure or rank0 consumption failure stops all later submits. |
| G5 | The timing tool validates all 5600 wait-record slots, checks actual-table consumption, requires mirror/paired-dense snapshots, and feeds a real evidence set into the formal gate. Missing evidence or wait errors force `FORMAL_GATE_FAILED` with empty mean. |

Round-3 offline result: **55 passed**, including P01-P04 (aligned packed store), Q01-Q02 (gather boundaries), R01 (GroupAdd lifetime), W01-W02 (wait records), F03-F05 (gate/stop/evidence). JIT `dispatch_opt38a_jit` (67680 B) and `prefill_opt38a_jit` (3328 B) compile on the 950 CANN 9.2.0 container; no NPU run.

## Round 4 (base d5d77d6)

Status: **修改完成、离线通过、等待设备验收**. No device/performance PASS or
MEASURED is claimed.

| Task | Resolution |
|---|---|
| G3 | `GroupMaskBatch` classifies 64 remote flags per batch (four batches, eight lanes per token) with `lt/ge/hostStart/hostEnd`; `BuildGroupBatches` derives `mask/count/firstK` per token from that vector result before `BuildGroupQ` runs. The per-token scalar remote classification is removed. Same-token duplicate experts still add their smaller-k contribution explicitly in `routeQ`. |
| G3 lifetime | The mask scratch is a dedicated 256 B region per role (`kUbVecMask=34048`, `kUbMetaVecMask=39168`); every `BuildGroupQ` caller passes its own region. |
| G8 | `UnpackCounts12`, `PrefixVf` and `SendCountsVf` keep register-source gathers for all shift/fold/carry steps; UB-source gather is used only for genuine UB inputs (counts, packed, hist). |
| G4/G6 | `guarded()` in both drivers writes the local failure first, then runs a MIN all-rank stop reduction; a peer failure also stops every later submit. Cleanup suppresses destroy errors so the first failure is preserved. |
| G5 | Exp100 now runs inside the same profiler session as the 100 direct waits/Dispatches. `validate_profile_timeline` requires exactly 100 Exp/wait/Dispatch per rank, Exp fully before the first wait, wait end ≤ its Dispatch start, and Dispatch end ≤ the next wait start. |
| G5 clock | The fresh anchor enforces `MAX_MODEL_AGE_SECS=60`, reanchor residual ≤ limit, and the fourth-window holdout; stale or over-budget models force a recalibration. |
| G5 wait | `validate_wait_records` additionally rejects a release later than the deadline by more than `MAX_RELEASE_LATE_NS=100000`. |
| G5 evidence | `REQUIRED_EVIDENCE` now includes consumption, wait records, direct100 sequence, Exp100 and clock-model evidence; all are computed from real checks, never hardcoded. `--skip-verify`, `--skip-payload`, `--no-consumption`, `--skip-clock-wait` and `--prepare-only` can only produce a diagnostic/failed state. |

Round-4 offline result: **61 passed**, including P/Q/R/W/F, G01-G02, G05
timeline/model/evidence/tail50 fixtures and L/M series. JIT
`dispatch_opt38a_jit` (68592 B) and `prefill_opt38a_jit` (3328 B) compile on the
950 CANN 9.2.0 container; no NPU run.

## Explicitly not proven here

- `reported_ub_bytes` on the acceptance device is expected to be 221184 B,
  below the explicit 237760 B contract; `strict` therefore returns
  `UB_VALIDATION_PENDING` unless the acceptance environment proves otherwise.
  `reference` is only for the external acceptance flow.
- No device run, correctness sample, profiler Duration or tail50 aggregate has
  been produced in this workspace. `mean_us`, `difference_us` and
  `relative_difference_pct` must remain N/A until the acceptance run.
- The timing tool and driver are implemented but have not been executed on an
  NPU here.
