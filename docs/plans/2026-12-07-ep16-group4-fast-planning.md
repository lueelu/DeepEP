# group4_fast planning ablation after profiling

Base11df981, production-only branchcodex/ubx-ep16-combine-group4-fast-plan. PreserveFM21,sendpipeline,metadataformat,packetformat andepochprotocol; Dispatchunchanged. See priorprofilingreport for actualmeasurements. No performancegainclaimbeforehardware.

PLAN_MASK0control;1compactpending;2vectorRowMetaplanner;3both. Default0 remains. Compactpending examinesonly56owner slots and sorts actualtasks by exactly theoriginal Closgroup/lane/tokenkey. ExhaustiveCPUcomparison includesall16ranks,3BS,28ordinals,empty/all/sparsetasks. Vectorhelper gather64rows atatime,filterownedrank/group/task then scatter row/owner/word tables; integerdivision28 uses((task*2341)>>16) overtask0..1535,allinputscheckedCPU. Everymalformedsource/token/k countsasanerror, acquiredbyV_Sandasserted; no silentboundsfiltering. PerchunkS_V/V_S dependenciesretiremetadatareaderbefore nextMTE2overwrite. Arrays/GMlayoutunchanged.

.81 one-seedisolatedreleasebuild;mask3 four smoke+24fulltests includinggraphs,thenmasks0/1/2/3clock-aligngraph50BS32/64/128 in independentworkers. BenchmarkvalidatesorderedBF16and44800clockrecordspercase. Reportslow/median/P99/tail10. NoDispatchrebenchmark needed becausethiscandidate changesonlyCombine planning; priorDispatchregression remains open. NoFM/burstablationmixedwiththischeck. Alloccupancyreadonlywait;nokill/nosignals;firstfailurestopandsavedreceiptinspection.

CPUhelpertestis an arithmeticmodel, notCANNcompilerproof. RegisterpressureandMicroAPIScatterperformance requiretargetnativegate.

Pre-native verification:47 related CPU tests passed,1 existing POD case deselected. Includes productionReceiver withmask0/1, actualvectorhelperarithmetic, compactorderoracle, parser/admission, metadata/referenceandpriorpathHostcontracts. After eliminating predicateinput/outputaliasing, vectorhelpertest reran1/1passed. Independent review found no concrete ordering/bounds/lifetime defect. Fullmask3device integration still requiresCANN/hardware; CPUfixturedoesnotemulate theSDKorregisterallocation.
