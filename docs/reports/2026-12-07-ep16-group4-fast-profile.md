# group4_fast first measurement and role profiling

Release11df981 / .81 / CANN9.3.0 / seed1 / FM21. Four smoke and24full tests passed exact ordered group BF16 reference; modelaccuracyUNASSESSED. PureCombine slowmeans38.25/58.55/100.70us, actual16rankmeansmedians37.40/57.38/98.93us, P9942.32/62.15/106.10us. Dispatchseparatecontrol18.59/25.37/44.74us vsnew18.95/25.98/45.86us. Neitherperformancegate norDispatchincrementgoal passed. Pre/post16healthyidle.

Release evidence:
`/root/deepep-build-validation/ubx-ep16-group4-fast-11df981-host81-v1/group4-fast-gate-1796620879164585287`

Diagnostic3f3d3d0 on samehost/runtime, FM21,50clockalignedgraphcalls eachplain/diag, steady tail40..49. Both exactnumerics and clockrecordchecks passed. Plain/diagmeans: BS32 38.55/38.15us, BS64 59.24/57.08us, BS128 101.62/99.98us. Observereffect is not simply positive; phase timings indicate where to investigate, not an exact exclusive split of release latency.

| Diagnostic slowest card, core median | BS32 us | BS64 us | BS128 us |
| --- | ---: | ---: | ---: |
| FM send | 7.442 | 20.768 | 45.911 |
| FM drain | 4.032 | 15.373 | 25.158 |
| Clos send | 9.094 | 10.945 | 18.372 |
| Partial metadata | 7.716 | 14.798 | 28.857 |
| Partial owner prefetch | 0.349 | 0.416 | 0.562 |
| Partial total | 15.318 | 31.104 | 63.366 |
| Partial probe | 1.937 | 5.370 | 13.793 |
| Partial empty probe | 0.338 | 0.000 | 0.075 |
| Partial reduce | 1.131 | 2.209 | 3.985 |
| Final total | 7.501 | 11.373 | 16.169 |
| Final probe | 6.391 | 9.596 | 13.194 |
| Final reduce | 0.596 | 1.204 | 2.305 |

BS128 latestroleends relative to samecard commonentry: FM57.174,Clos30.118,Partial92.471,Final98.251us;criticalcore37. Rawpipe ratiosVec/Scalar/MTE2/MTE3: .099/.4556/.3437/.4011 (overlapallowed). Metadata Scalar work and full-spacependingconstruction are actionable; the counters do not establish a network-only bandwidthlimit. Rolemedians/endmaxima cannot be added or subtracted as if coming from one exclusive timeline.

Diagnostic evidence (full min/median/max andrankdata remainprivate):
`/root/deepep-build-validation/ubx-ep16-group4-fast-profile-3f3d3d0-host81-v1/group4-fast-profile-1796621736288247503`

Artifacts:receipt.json,profile.json,profile.log,traces/{plain,diag}_bs*/rank_*/clock-records.json,rank-samples.json,rank-stages.json,diagstage-cube.pt,andLevel1kernel_details.csv. Wheel04cb46d996975ef3b27d0cd83d876037d64f9156c1c156b9a93adc899325b79c. Nooccupantsignals;pre/post16healthyidle.
