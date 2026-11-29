# DeepEP RDMA multi-SGE probe

This standalone test exercises the public kernel headers in
`deep_ep/include/deep_ep/comm/rdma/`. It does not call dispatch or alter its
kernel logic, Python API, workspace, or installed wheel.

## API contract

Include `rdma/shmem.hpp` when borrowing an initialized SHMEM HNS_1825 QP/MR,
or `rdma/hns_1825.hpp` when supplying a `QueueView` from another resource owner.
The bootstrap adapter only reads SHMEM descriptions; all WQE encoding, posting,
doorbells, completion polling, and quiet are implemented by DeepEP.

- `Queue<Hns1825IO>::RdmaWrite(remoteOffset, localOffset, bytes, ticket)` submits
  one contiguous source.
- `RdmaWriteWithMultiSge(remoteOffset, sges, numSges, ticket)` submits **one**
  signaled RDMA WRITE, gathering source segments in list order into a contiguous
  remote range. `Sge{offset, bytes}` is relative to `QueueView.local`, and
  `remoteOffset` is relative to `QueueView.remote`. This version uses one local
  registered MR per view; it does not accept arbitrary unregistered tensor
  addresses or gather across different MRs.
- The SGE descriptor array lives in the calling kernel's scalar/local storage
  and is read during submission. The payload lives in registered GM. Submission
  completes descriptor publication before returning, but **does not** complete
  the payload transfer. Keep sources and registration alive and immutable until
  the corresponding ticket completes or quiet succeeds.
- `PollCompletion(ticket)` is nonblocking and consumes at most one CQE. It
  returns `Pending` until the ticket and preceding writes have completed.
- `Quiet(timeoutCycles)` waits for a snapshot of this QP's submitted writes;
  it does not prove that the receiver application consumed them.
- `Busy` submits nothing. Poll or quiet, then retry. Invalid arguments also
  submit nothing. CQ errors, unrecognized completion sequences, external mirror
  changes, and quiet timeout poison the queue; they do not free unproven source
  lifetimes. Do not reset `Storage` to recover a live QP.

`DEEPEP_RDMA_MAX_SGE` defaults to **16**. It is a compilation ceiling, not a
capability query. The caller must supply qualified provider `maxSendSge` and
`maxSendWr` limits to `ShmemQueueView`; the pinned SHMEM descriptor does not
expose negotiated limits. The tests use the target environment's 16-SGE
qualification and a conservative maximum of 128 outstanding requests.

`QueueView.sgidIndex` (also an explicit `ShmemQueueView` argument) must match
the NIC and source IP used to establish this QP. The pinned SHMEM device
descriptor does not expose it. Read the selected NIC's GID table on the host
and match its IPv4-mapped or IPv6 GID to the actual bootstrap RoCE address;
index 1 is not portable. Do not change the machine's GID table for this test.

Allocate one zero-initialized, 64-byte-aligned persistent GM `Storage` per QP,
plus private 32-byte-aligned UB scratch of at least `kScratchBytes`. With the
default limit scratch is 384 bytes and a 16-SGE WQE occupies five 64-byte BBs.
Pass an available hardware event ID (default 7); retire preceding work using
that event and publish source writes before posting. Serialize users of a QP.
Retain `Storage` across kernel launches for the full QP lifetime.

Only a pristine QP (zero SQ head/tail and CQ tail) may be claimed. After claim,
every sender, poller, barrier, and other kernel using that QP must use DeepEP's
matching implementation. **Do not use SHMEM write/put/poll/quiet or an SDK
device barrier on these QPs.** Existing dispatch still uses its original
transport and is not connected to this API. Later integration must first
migrate every shared-QP user or provide separately owned QPs.

## Portable protocol tests

```bash
cmake -S tests/rdma -B build/rdma-host -DCMAKE_BUILD_TYPE=Release
cmake --build build/rdma-host
ctest --test-dir build/rdma-host --output-on-failure
```

The CPU NIC model independently decodes the emitted WQE bytes and verifies
gather order, mixed single/multiple SGE writes, SQ and CQ capacity, ring wrap,
16-bit request rollover, persistent reopen, invalid ranges, timeout, error CQEs,
and ownership violations. Host tests establish protocol behavior, not NIC proof.

## Ascend950 device build

Requires the repository's pinned SHMEM SDK and CANN 9.2 toolchain. This builds
only the probe, without rebuilding or installing DeepEP.

```bash
source "$ASCEND_HOME_PATH/set_env.sh"
cmake -S tests/rdma -B build/rdma-device \
  -DCMAKE_CXX_COMPILER="$ASCEND_HOME_PATH/tools/bisheng_compiler/bin/bisheng" \
  -DCMAKE_BUILD_TYPE=Release -DDEEPEP_BUILD_RDMA_PROBE=ON \
  -DASCEND_HOME_PATH="$ASCEND_HOME_PATH" -DSHMEM_ROOT="$SHMEM_ROOT"
cmake --build build/rdma-device -j2
```

## Two-host byte verification

Reserve an idle NPU on each host. Use two free ports: one SHMEM bootstrap port
and a different host TCP control port. The probe initializes a fresh ROCE-only
SHMEM instance, one QP per peer, and a 128 MiB heap. It does not use HCCL or
SHMEM device barriers. Pass the rank0 IPv4 address to both commands:

```bash
export LD_LIBRARY_PATH="$SHMEM_ROOT/lib:$LD_LIBRARY_PATH"
ulimit -n 65536
# Host 0: RANK DEVICE SHMEM_ENDPOINT CONTROL_IP CONTROL_PORT REQUESTS SGID_INDEX
timeout --signal=TERM --kill-after=10 120 \
  build/rdma-device/rdma_sgl_probe 0 0 tcp://HOST0:29561 HOST0 29562 65540 "$HOST0_GID_INDEX"
# Host 1:
timeout --signal=TERM --kill-after=10 120 \
  build/rdma-device/rdma_sgl_probe 1 0 tcp://HOST0:29561 HOST0 29562 65540 "$HOST1_GID_INDEX"
```

Each rank alternates 1, 2, and 16 noncontiguous, reverse-ordered, unaligned
segments with unequal lengths. Destination slots are disjoint. Two kernel
launches share the same persistent queue state. Host control synchronizes source
initialization and both senders' completion before checking every destination
byte and each slot's untouched guard bytes. The large request count covers SQ/CQ
wrap and 16-bit WR rollover on the qualified queue depths. The test rejects an
insufficient wrap workload rather than silently reporting wrap coverage.

Run the two processes together with a bounded launcher. On asymmetric failure,
terminate the other probe process; do not start device collectives for cleanup.
Both ranks must print `PASS`, return zero, and report equal SQ producer/completed
and WR producer/completed counters. A small six-request run can first establish
the basic 1/2/16-SGE path without claiming wrap coverage.

The optional arguments after `SGID_INDEX` are `PI_ON_CHIP` (0 or 1, default
from the SDK manifest), then `SENDER_RANK` (-1 for bidirectional, the default;
0 or 1 for a diagnostic one-way transfer). Keep the manifest PI setting unless
investigating a separately qualified firmware mode. In one-way mode the sender
checks completion/persistent reopen and the receiver checks payload/guards;
the final `send_checked`/`receive_checked` fields identify these roles.

## Validated configuration (2026-11-30)

Ascend950PR, CANN 9.2.0 (9.2.T101), SHMEM SDK revision
`b41a8fa560b03ddfd9001052cd6002c6a28de809`, HNS_1825, PI-on-chip=1.
Both hosts used byte-identical SDK libraries and device headers. This is
correctness validation; no dispatch integration or performance claim is made.

| Check | Result |
| --- | --- |
| CPU protocol model, macro ceilings 1/4/16, 70,000 mixed requests each | Passed |
| CPU CTest and AddressSanitizer/UndefinedBehaviorSanitizer | Passed |
| Two-host bidirectional 6-request probe, 1/2/16 SGEs | Passed |
| Two-host bidirectional 65,540 requests **per rank**, 1/2/16 SGEs | Passed |
| Final counters on each rank | SQ 174771/174771, WR 65540/65540 |
| Physical ring depths | SQ 16384 BBs, CQ 32768 entries |
| Payload bytes, slot guards, persistent reopen, SQ/CQ/16-bit WR wrap | Passed |

The original asymmetric first-request timeout was reproduced on idle devices.
The first host's IPv4 GID occupied index 2 (IPv6 occupied index 1), whereas the
second host's IPv4 GID occupied index 1. A fixed doorbell source GID index of 1
failed on the first host. Passing each QP's matching source GID index resolved
the bidirectional failure. The final large test ran after both hosts recovered
from an unrelated concurrent device reset and initialization became available.
