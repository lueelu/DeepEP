# Repository-wide development rules

These rules apply throughout this repository.

## DeepEP-owned RDMA transport

The following requirements govern development and migration of DeepEP's own RDMA transport. They describe the required implementation, not a claim that migration is already complete. Existing SHMEM send/completion calls must be treated as migration work, not as examples authorizing mixed use.

1. DeepEP's contiguous write, multi-SGE write, completion polling, and quiet APIs must be used together. They must share one consistent queue/completion state for each QP. `RdmaWrite`, `RdmaWriteWithMultiSge`, `PollCompletion`, and `Quiet` are design names; follow existing repository naming conventions in implementation.
2. Do not call SHMEM write/put, send-posting, completion-polling, or quiet implementations on this transport path. This prohibition covers public APIs, internal helpers, and wrappers that call them. SHMEM may still own initialization, bootstrap, QP/MR creation and destruction, and resource-description access.
3. Enforce this ownership across the QP lifetime, including other kernels and count, control, barrier, and payload paths that use the same QP. Draining a QP at a phase boundary does not make incompatible WR/WQEBB counters interchangeable. Do not hand a QP with incompatible accounting back to SHMEM send/completion code.
4. Use one DeepEP completion implementation for both single-SGE and multi-SGE writes; a separate `QuietMultiSge` is unnecessary. Track WR sequence, SQ WQEBB producer/retirement boundaries, and CQ consumption independently. Associate completions with the corresponding SQ boundaries before reclaiming space. Preserve correct ring wrap, owner publication, doorbell ordering, and failure handling; failed or unproven requests must not be retired as successful.
5. Keep the multi-SGE API independent of operator data formats. Gather caller-specified registered local GM segments in list order into one contiguous remote interval. Require valid MR keys and ranges, and source/MR lifetimes through completion. Quiet waits for requests submitted to that QP before its snapshot; it does not establish remote application consumption.
6. Provide an overridable `DEEPEP_RDMA_MAX_SGE` macro defaulting to 16. Validate `1 <= numSges <= DEEPEP_RDMA_MAX_SGE`, verify target QP capability, and size WQE scratch and queue reservations for the actual number of WQEBBs. A 16-SGE HNS_1825 WRITE uses five 64-byte WQEBBs with the current 48-byte header and 16-byte SGE format.
7. Keep README's RDMA contract consistent with implementation. Do not describe the new transport as implemented or validated until supported by code and the relevant evidence.
8. Supply the actual QP source GID index in `QueueView.sgidIndex` and `ShmemQueueView`. Never hardcode index 1: IPv6 configuration can move the IPv4-mapped GID to another slot. The resource owner must qualify the NIC/IP/GID mapping, just as it qualifies provider capabilities.
