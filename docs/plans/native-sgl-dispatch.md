# Native UBX Dispatch: registered four-SGE transport

Base: SilentEmotion/DeepEP 2cc9e6f9269a38a510eec3a398047d87522ea140.
Device queue implementation: DeepEP P6 4d8ceea6aed24f2d754bb14e4ccfe28076ba5d83.
TileXR algorithm, dense receiver, route replication, output layout and bank protocol remain from the base. Existing source attribution is retained.

## Data and queue ownership

Ordinary input tensors are not assumed to be registered. Each payload core packs H, padded scales, weights and epoch into four independent bands in its SHMEM registered 128 KiB staging region. One four-SGE WRITE gathers the bands in wire order. One/two tokens occupy 3776/7520 remote bytes; the unused gaps in a short source slot are not transmitted. This is SGL staging, not zero-copy tensor RDMA.

Two WRs share one doorbell and only their last WR requests a CQE; an odd final WR requests its own CQE. WR/SQ/CQ accounting is independent. Staging slots survive until Quiet after local receive. The current implementation still waits for each packet's MTE3 completion before reusing packet UB; ping-pong and larger batches are not part of this candidate.

Payload uses QP1–8 per peer, with one physical writer per QP. Route uses QP9 and the same own single-SGE/completion API. QP0 is reserved. SHMEM owns resource creation and destruction only on these queues. Queue state and pending entries persist in a separate appended 2 MiB registered control area, outside both payload banks and staging. Combine on this RDMA Session is rejected.

Set `DEEPEP_UBX_RDMA_GID_INDEX` to the actual source GID before Session initialization (current test hosts: .83=2, .86=1). It is stored in registered control memory and read at runtime; no host-specific GID JIT constant is introduced by this path. The resource owner must still validate NIC/IP/GID correspondence.

`DEEPEP_RDMA_MAX_SGE` defaults to16; the P6 encoder supports configured maxima1–16 with its320-byte encoding scratch. This adapter binds a four-SGE limit. Two-card P6 evidence established four-SGE and tail-CQE wrap handling; it does not establish EP32 multi-QP correctness.

## Validation and limitations

Local: production bank/staging layout tests plus the imported P6 CPU wire/queue model. These do not replace CANN compilation or NIC validation.

Initial hardware gate: EP32 BS32/MaxBS32 H3584 E384 K8 FP8, Dispatch-only, fixed route, clock-align off. Build the exact candidate, check outputs/counts, then collect10 warmups and100 profiler iterations with the last50 per rank (1600 samples). Compare with the unmodified native base using identical configuration and routing; record SDK and loaded artifact identities. Do not compare this limited output test with the older complete metadata oracle.

Inherited limitations: variable routes/packet shapes can alias stale payload bytes with packet-tail flags; extra banks or epoch hashing alone do not prove correctness. Combine metadata is not emitted. No full variable-route or Combine acceptance is claimed. Device compilation and EP32 measurements remain pending at this commit.

## Count publication scheduling experiment

The next candidate defers `EmitLlCounts` until the owner's `GlobalReady` write has
completed MTE3. Group prefixes and bases retain their original publication order.
Other receiver cores can consume their dense plans and move payload while core40
converts the same GM count/prefix tables to product outputs. The owner performs
this conversion before its own payload IO starts; the existing conversion
scratch and live receiver directory retain their previous lifetimes. No queue,
wire, packet-tail, arithmetic or output-format changes are included.

Host scheduling regression checks execute the production `ReceiverDeviceIo::Write`
method against an IO recorder: no conversion at the descriptor or unrelated ready
writes, one conversion after GlobalReady, and repeated calls do not duplicate it.
Device MTE visibility, actual output equivalence and performance still require
EP32 verification. Compare to2609f15 with the same fixed inputs and graph clock
configuration; do not infer a gain from host tests.

## O3 whole-list register encoding experiment

This candidate starts directly at O1 `807f934`. It keeps the four-SGE source
bands, existing two-WR batches, SQ publish order, Pending accounting, batch-tail
CQEs and Quiet placement. Packet preparation still uses the original scalar task
values, but WQE encoding gathers task token/count fields into registers and
encodes the entire one/two-WR (128/256 byte) list together. It does not write an
intermediate scalar SGE descriptor array or encode one WQE per task. All four
SGE addresses/lengths, 64-bit address carries, SSN/owner and endian conversion
are formed with `AscendC::Reg`; the odd-tail task gather/store masks exclude the
nonexistent second WR. Fixed native packet bounds keep token/staging offsets
within 32 bits; the helper is not an arbitrary variable-SGE transport API.

The field-mask and vector byte-swap approach is adapted from TileXR
`src/ep/kernels/ep_ubx_rdma_send.h::Encode` at
`48ab0bbf69672ef7faa673c4a6bbfad90f375b31`; its wire layout is not copied. Native
DeepEP's scalar `rdma::encode_write` remains the byte-reference implementation.

`rdma_o3_wire_equivalence` executes the production vector helper against lane
arithmetic/mask/gather host doubles, comparing all output bytes with that scalar
encoder across one/two WRs, mixed packet sizes, odd tails, owner/SSN/WR wrap and
64-bit address carry. This is CPU semantic evidence only. CANN 9.3 compilation,
actual pipeline visibility and EP32 B32/M32 correctness/performance vs O1 remain
required before any hardware acceptance or speedup claim.

## EP16 and EP32 selection

The O1+O3-based EP16 adaptation retains the EP32 path and adds a separate
single-host MTE implementation. See [usage, scope and validation](../ubx-ep16-ep32.md).
EP16 has 24 local experts and split receivers; its layouts and constants do not
replace the EP32 topology. The source-GID requirement above applies to EP32.
