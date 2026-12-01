# Notify address checks

Rebuild Host and kernels together, then enable on every rank before starting the
reproducer:

```bash
export DEEPEP_NOTIFY_ADDRESS_CHECK=1
```

This replaces the earlier full communication trace. `DEEPEP_FAULT_TRACE_DIR` and
`DEEPEP_FAULT_TRACE_RECORDS` no longer enable anything. There are no trace GM
allocations, D2H snapshots, rolling binary files, or per-launch text logs.
Normal checks are silent. The default is disabled.

## Coverage

- Fresh `notify_dispatch_kernel`: Host checks tensor views against storage and
  the notify layout against the actual Buffer workspace capacity. Kernel-side
  checks guard its explicit `DataCopyPad` calls, including rank/expert counts,
  local prefix outputs and mapped Host counts.
- Receive-channel prefix gathering: check each remote translation and its MTE
  read, as well as the local output write.
- Remote pointers: check peer bounds, non-null/aligned translation, overflow,
  and consistency between translating the full workspace and its notify offset.
- Transfers: check the entire span of multi-block copies and the existing UB
  arena, including block strides and left/right padding. GM strides are bytes;
  UB strides are 32-byte blocks. Padding occupies space even with `isPad=false`.
  These units follow the [AscendC DataCopyPad reference](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0265.html).

Checks run on each participating notify AIV but print only on failure. A Host
failure raises before launch. A device failure prints
`DEEPEP_NOTIFY_ADDRESS_ERROR` (rank, instance, submit sequence, core, source file
and line, peer, failing address, span and known capacity), plus at most one
`DEEPEP_NOTIFY_COPY` line with the copy's source/destination and raw parameters,
then traps before issuing that copy. Multiple faulty cores/ranks can each print;
there is no additional cross-rank election or synchronization. Device printf
delivery during a fatal hardware failure is not guaranteed.

The submit sequence is process-local. Graph replay reuses its captured launch
sequence. `mapping_peer` identifies the guard's most recent peer translation;
it is not a claim that a later local output copy communicates with that peer.

## Limits

This is address-range validation, not a hardware registration probe. A
numerically valid address can still fail due to stale mapping, access permissions,
or a transport error. Mapped Host capacity is the allocation contract established
by `PrepareNotifyHostCounts`, not an independent query of device registration.
No check dereferences a remote pointer to test its availability.

The SHMEM library's internal synchronization SEND, SIMT lane accesses, fused
layout/plan helpers, cached notify, dispatch and combine are not instrumented.
No new diagnostic UB tile or barriers are introduced. Checks and one additional
pointer translation per mapped peer do add scalar work; performance is unmeasured.
Passing these checks does not prove that the entire notify kernel is correct.
If a valid-address transaction fails, retain the original hardware PC/registers
and map them to the actual loaded binary.

The offline helper does no automatic sampling or logging:

```bash
python tools/notify_fault.py collect --pid "$PID" --source "$CHECKOUT" \
  --output /data/notify-provenance --artifact "$DEVICE_ELF"
python tools/notify_fault.py pc --elf "$DEVICE_ELF" \
  --addr2line "$CANN_ADDR2LINE" --address 0xCORRECTED_ELF_ADDRESS
```

Preserve the exact loaded ELF/libraries, compiler arguments, SHMEM/CANN versions,
plog and device logs. Pathnames in `/proc/PID/maps` can have been replaced since
load; verify the deployment identity. Apply only the chip/runtime-specific PC
correction before symbolizing, not a guessed fixed offset.

## Validation

After rebuilding/installing the kernels, explicitly run the negative smoke test
on one idle NPU (no `torchrun`, Buffer, SHMEM initialization or training required):

```bash
python tools/test_notify_address_check.py --device 0 --output /tmp/notify-check-test-logs
```

Use a new output directory. Three separate processes each launch one AIV using
the same `Guard::CopyPad` implementation as notify: a valid 128-byte round trip,
then GM and UB rejection cases. All physical buffers hold 128 bytes; the negative
cases declare only 96 bytes to the guard. The rejected copy is never issued.
Normal Buffer operations never call this explicit diagnostic kernel entry.

The negative processes intentionally trap. The parent accepts each case only
if it sees the expected device exception **and** exactly one address-error line
plus one copy-detail line, with the correct reason, source line, addresses and
128/96-byte span/capacity. It retains each process's combined stdout/stderr.
An exception alone or missing printf output is a failed smoke test, not proof
of logging. SDKs that route printf elsewhere need their device/plog output
collected separately; do not mark this test passed from an exit code alone.
This verifies the notify guard, not remote communication or the original fault.
Real CANN compilation and NPU execution remain pending in the local environment.

CPU tests exercise the actual range/transfer guard with Host doubles: legal
tails, multi-block strides, padding, arithmetic overflow, GM/UB overrun, PE0,
null/inconsistent translation and disabled mode. They check that rejected
copies are not issued and successful copies emit no logs. They do not simulate
cache/MTE behavior or validate CANN compilation.

Before deployment, compile with the pinned SDK and run the existing fresh V2
precision cases with the check off/on: fused/unfused, zero-token ranks,
uneven routing and repeated Buffer reuse. Verify normal runs are silent and
preserve the original fault's runtime/device logs if it reappears.
