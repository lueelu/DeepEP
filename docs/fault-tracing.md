# Communication fault captures

Enable diagnostic captures before constructing the Buffer.

```bash
export DEEPEP_FAULT_TRACE_DIR=/data/deepep-fault
export DEEPEP_FAULT_TRACE_RECORDS=16384
export ASCEND_DUMP_SCENE=aic_err_detail_dump
export ASCEND_DUMP_PATH=/data/deepep-exception
```

Build Host and kernels together. Device builds retain `-g` with the normal
optimization level. Save the unstripped device build tree and the actual loaded
libraries. Rebuilding the same commit can change instruction offsets.

The implementation covers the Direct backend used by global_clos and mesh_pcie,
plus the shared instance synchronization kernel. It records scalar AIV copy
sites in fresh notify, dispatch and combine, their tiling-bearing helpers, cached
notify collectives, shared UDMA WQEs/doorbells/quiet, incoming marker waits, and
the mapped Host count publication. Each record identifies its source file hash
and source line. SIMT lane loads/stores and operations inside the external SHMEM
SDK require the matching exception PC and SDK binary. The separate mesh_clos
operator implementation has no per-access instrumentation in this change.

## Storage and ordering

Each launch owns a capture until its stream event completes. Four slots per
device/instance rotate across completed launches. Pending events are queried
only on their recording Host thread; thread migration may exhaust the pool
and is reported as unavailable capture. Each AIV exclusively writes
one 64-byte header followed by fixed 192-byte records. With 32 cores and 4096
records, one capture uses about 24 MiB of device memory and the same amount of
pinned Host memory. Four captures require about 96 MiB in each address space.
Capacity is configurable from 64 to 65536 records per AIV.

No diagnostic UB tile is allocated. Scalar record publication uses independent
local GM and cache-line publication. Existing data-copy UB ranges and collective
participants are preserved. Diagnostic WQE inspection adds a local `V_S` wait
before reading VF-produced SQEs. Enabling tracing changes timing and memory
traffic and is unsuitable for performance measurements.

Records append without wrapping within a launch. Overflow increments `dropped`;
it does not replace an outstanding request. When all capture slots are busy or
failed, Host logs `trace_unavailable` and the operator proceeds without capture.
Increase capacity when overflow prevents locating the failing access. Captures
with missing records cannot establish the last physical transaction.

`copy_returned` means the copy API returned. `dependency_returned` means the
original event wait returned; interpret its pipeline from the recorded source
line. Neither label universally means DMA completion. `quiet_returned` identifies
the return of that specific quiet call. Absolute cycle values are local to a
device. Records do not impose a common clock across ranks.

On successful launches a D2H snapshot and completion event follow the kernel on
its stream. Before reusing a completed slot, its previous snapshot is written to
a bounded slot file. A failed or incomplete launch is retained in device GM for
exception dump. There is no recovery copy submitted after a Host exception.
The launch JSONL contains its device address, size, core count and capacity.
On orderly Buffer teardown completed captures are saved. Graph capture is
rejected when diagnostics are enabled.

## Collect and decode

Run collection while the process still exists. Supply the exact build objects,
compiler command files and CANN/SHMEM version files using repeated `--artifact`.

```bash
python tools/fault_trace.py collect --pid "$PID" --source "$CHECKOUT" \
  --output /data/deepep-provenance \
  --artifact "$DEVICE_BUILD/libdeepep_clos_kernels.so"
```

The collector records `/proc/PID/maps`, command line, library hashes, source,
commit, dirty patch and a source-site map. A pathname from maps can have been
replaced since load; verify it against the runtime build identity. Deleted or
unavailable mappings are explicitly listed and need the original deployment
artifacts. Preserve plog, device/firmware logs, exception dump and trace JSONL
from every rank alongside this directory.

Decode a completed `.bin` or the exact trace GM region extracted from exception
dump. Match its length and address to the corresponding launch entry.

```bash
python tools/fault_trace.py decode capture.bin --cores 32 --capacity 16384 \
  --source /data/deepep-provenance/source \
  --sites /data/deepep-provenance/sites.json \
  --host-log /data/deepep-fault/HOST-PID.jsonl > decoded.jsonl
```

The decoder validates commit words, call identity and core ownership. It reports
unknown/torn records and overflow, and checks contiguous accesses against the
tensor storage allocations logged for that call. Multi-block copies retain raw block count,
length, strides, parameter format and element width for direction-specific SDK
interpretation. An unmatched address has unknown ownership; remote addresses
must be compared against the peer's registration/mapping records.

For a fault PC, preserve the raw PC and error registers. Apply only the PC
correction rule for the installed runtime and chip, then pass the resulting ELF
address to the matching CANN `addr2line` and extracted device ELF.

```bash
python tools/fault_trace.py pc --elf fault-device.elf \
  --addr2line "$CANN_ADDR2LINE" --address 0xELF_ADDRESS
```

Source records locate issued accesses; the hardware snapshot identifies which
instruction faulted. If that evidence is absent, report candidate outstanding
accesses with their addresses rather than selecting a culprit from the last
record alone. The decoder deliberately does not guess a hardware PC correction.

## Device validation

Compile Host/kernel with the pinned SHMEM and run the existing V2 precision
benchmark with tracing disabled and enabled, covering fresh/cached dispatch,
weighted/unweighted combine, expansion, repeated Buffer reuse and two Buffers.
Check captured address ranges against launch tensor and SHMEM allocations.
Exercise a small record capacity to verify overflow, four in-flight launches to
verify retention, and normal teardown to verify snapshot saving. Validate the
original timeout case with exception dumps enabled. CPU decoder/interface tests
do not establish CANN compilation, device precision or fault-dump availability.
