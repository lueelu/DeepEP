# Direct helper and sender ring follow-up

Parent fd8db1e isolates next-entry bank release. Commit5c1e7fa restricts helping: if BS<=RecvCoreCount, both sides skip mailbox operations; otherwise owners delegate only while more than one token remains. Owners that do not delegate still publish DONE for late helpers. MixedBS calls reject old mailbox responses by generation.

Sender follow-up keeps six independent input/wire slots but replaces six-row waves with a continuous ring. Queue issues one input load and retires the oldest when two inputs are prefetched. A short final tail is drained by Flush. First remote packet needs at most two input loads. Input reuse waits V_MTE2 after both pack Copy reads; wire reuse waits prior MTE3_V; six per-slot packed V_MTE3 events order each pair of Copy commands before its store. Finish consumes all free flags and releases every allocated ID, including unused short-tail lanes. Six event IDs per direction leave capacity for the existing transient synchronization helpers.

CPU verification:12 targeted Direct tests passed. The actual production sender mock delays MTE2, Vector Copy and MTE3 independently, validates packet bytes/flags, ring reuse and source-buffer lifetime for0/1/5/6/7/31/128/683 rows, checks first packet after two loads and balanced events. Receiver tests cover skipped small-BS mailboxes, multi-token delegation, retaining the last owner token and pending progress. Independent review found no concrete production defect and reran9 sender/receiver/protocol tests successfully.

Hardware JIT compatibility, DMA event semantics and performance remain pending. This is a separate candidate from the currently running bank-only hardware experiment. No performance gain or final default is claimed.
