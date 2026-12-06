# Step1: barrier-free Direct concurrent Combine

Approved request: S1.1–S1.5 Direct foundation; Dispatch D1 device code untouched; G1 tests separately measure Dispatch and Combine. Base c8fa5f5. Step2 topology changes out of scope until G1. Targets are gates, not promised results.

## Contract

EP16/56 AIV/H3584/K8/E384/BS32,64,128/BF16, strict FP32 weighted sum in k order. Direct packet is 15×512 B, BF16 logical7168 plus32 zero padding, per-fragment eight float1 flags; no header. Exactly one writer per (source,t,k). Source weights persisted as an owned [BS,8] float32 snapshot by Python only for direct-capable dispatch handles; no Dispatch kernel changes. Actual rows from send_counts[383], never capacity tails.

Send/Recv split compile specialization 24+32 or28+28. Each Send core owns contiguous local_rows range, builds target linked lists in local RowMeta scratch, rotates start target by (rank+core)%16. Six contiguous input/packed output lanes; DataCopy+uncached peer tensors, two Copy packing commands with32B initialized padding. Receiver checks all960 flag words in one strided DMA and ReduceSum. Sum exact only because flags are exclusively0/1 under the generation credit protocol. No single-word flag or sum-of-generation check.

## Lifetime and progress proof obligations

Two banks plus ClearFlags alone do NOT prevent a fast rank from overwriting an unconsumed bank, or a future writer racing an old generation whose slot is still zero. Use per-source-token consumed-generation credit, independent of old pair path. For genN>=3, producer checks recipient token credit==N-2 before writing any slot of that token. Recipient clears all K×15×32B flags only after every payload MTE2 read retires, drains clear DMA, then publishes eight-word consumed creditN. Empty tokens also publish credit. N1/N2 use initially-zero workspace without a credit wait. No wrap. Dependencies go to older generations, not current receive credits; no SyncAll or collective exit barrier. Core generation state is local-per-core; Session stream orders launches locally. Wire/credits/control/state are disjoint from Dispatch and old Pair Combine.

Recv uses pending token rotation, consumes a token only after all valid slots ready, reduces k order with six input lanes, releases each input after Cast, double-buffered output. Empty tokens emit zero without reading expert output. There is one core owner per token.

Dynamic helping: Recv ordinal i<sendCores has one designated Send helper i. After send drain, helper publishes genN request then waits for one assignment. Recv may transfer one not-yet-started pending token via separate32B payload +32B generation-ready response, removing it from its pending list before publication. Response is written once per generation: assigned token or DONE sentinel. Recv completion always publishes DONE if no response has yet been sent, allowing a late helper to exit. No GM atomics or QP involvement, no shared counters. Local kernel/stream sequencing prevents local mailbox reuse before all helpers exit. Helper performs the same final token function and credit release. No reply overwrite before consumption.

## Components and owned tasks

Main: direct layout/common IO, receive/entry, host integration review, build/test orchestration.
Sender agent: direct_send.hpp only and production sender test; follows common interfaces below.
Host agent: csrc launch/ops/session and Python adapter + focused Host tests only; no device/layout edits.
Protocol reviewer: pure-helper tests/scheduling adversary and independent proof review only; no shared device writes.

Common namespace deep_ep::ubx_combine_ep16::direct. Context: peer_bases, expert_out, send_counts, row_meta, source_plan, source_weights, y_out, rank,bs,capacity_rows,core,send_cores,recv_cores,generation. Bank selected generation&1. Functions RunSend(ctx,bank,w); RunReceive(ctx,bank,w,ownerOrdinal); RunHelp(ctx,bank,w). Shared IO exposes Input(address), Output(address), Read/Write with scalar sync, WaitCreditFrame(ctx,bank,target,w), CompleteToken(ctx,bank,t,w). No mutation of old Pair implementation.

## Verification and delivery

CPU: production layout/route/probe/credit/helper state plus adversarial many generations, empty/invalid/changed writers, late helper/early owner, changed BS, repeated handles, flags partial readiness. Host shape/lifetime and option pin checks. Compile under installed CANN/actual UB budget and event allocation limits, never force240KiB beyond hardware-reported size. Independent review before candidate delivery. Real-device strict golden and boundaries first, then clock-align graph 50iter/last10, at least3seeds on selected default. Prefer81 if healthy else188 with explicit toolchain label. Preserve all acceptance artifacts. No performance target claimed without actual hardware proof.
