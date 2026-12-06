# BS32 deeper wire queue

Continue only BS32, seed1. Prior matched results: eight-wire bucket30.39us Mean/32.91P99; flat30.29/33.82 has no meaningful net gain. Keep bucket ordering. Six-to-eight wire depth improved approximately1us, motivating one bounded12/16-wire experiment rather than assuming more depth helps.

Extend DEEPEP_UBX_EP16_DIRECT_SEND_WIRES to12/16. Keep two input slots. Deep rings pair consecutive wire slots: one V_MTE3 packed event publishes the first and second Copy together, then two MTE3 writes, followed by one MTE3_V retirement event. Before the pair is reused, that retirement must be acquired. This keeps both event pools at6IDs for12wires and8IDs for16wires. Reusing one packed event for independently posted packets would be unsafe without consumer acknowledgement; no such event reuse is allowed here. Eight and smaller rings retain one event pair per wire.

An odd final packet is explicitly published alone in Finish, followed by the same retirement/release. Unused groups retain their initial free flag. Input release remains after Vector's last Copy reader and is independent of MTE3 wire retirement. All packet destinations,480+32 fragment format, binary flags, bank credit protocol, Source k-order FP32 accumulation and output BF16 conversion are unchanged. No global barrier was added. Deep mode submits the first packet together with the second, an intentional latency tradeoff to measure.

Sender UB reaches164480B plus32B bank stamp for16wires, below192KiB. All modes retain static GM addresses; the larger bank-stamp offset is local UB only. Sender event types with8 long-lived IDs have no transient same-type request; input and control synchronization use other pools. Every local state write still follows all business drains.

Actual production sender tests cover0/6/8/12/16 options, bucket/flat order, count0/1/short/odd/pair-full/wrap and683-row upper bound with deferred loads/Vector/stores, full data/padding/flags, destination identity and event release. Production layout and parser checks cover all options.26 relevant CPU tests passed. CANN compilation and real device event compatibility remain pending.

Fresh host81 build,17 BS32 exact protocol cases for12 and16 (plus4smoke for16), then matched eight-wire control vs12/16, seed1,50clock-aligned graph kernel samples. No BS64/128 launch, no Group4 work. Report Mean/P99/tail10; reject deeper queues if there is no measured benefit. Target25.9us remains unmet.
