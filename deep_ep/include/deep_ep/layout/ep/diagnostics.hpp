// Copyright (c) 2026, Lu Lu
#pragma once

#include <cstdint>

#include <deep_ep/common/compiled.hpp>

#include <cstdint>

namespace profile {
// Independent LL dispatch reference record; not the stage-timer schema.
constexpr uint32_t kSchema = 4U;
constexpr uint64_t kMagic = 0x4c4c4350ULL;
constexpr uint32_t kSlots = 80U;
constexpr uint32_t kFields = 8U;
constexpr uint32_t kWordsPerCore = kSlots * kFields;
constexpr uint32_t kPacketTraceCapacity = 32U;
constexpr uint32_t kPacketTraceFields = 8U; // 32B per stable receive task
constexpr uint32_t kPacketLogWord = 128U;
constexpr const char* kNames[kWordsPerCore] = {
    "kernel_entry", "config_ready", "magic_begin", "magic_end", "counts_init_end", "role_init_end", "send_count_begin", "send_count_issue_end",
    "sender_begin", "sender_end_after_MTE3_S", "recv_count_begin", "recv_count_end", "cumsum_begin", "cumsum_issue_end", "complete_cumsum_begin", "complete_cumsum_issue_end",
    "count_drain_begin", "count_drain_end_PIPE_ALL", "receiver_begin", "receiver_end", "final_drain_begin", "final_drain_end_PIPE_ALL", "reserved", "reserved",
    "count_ready_poll_begin", "count_ready_poll_end_after_V_S", "cumsum_peer_join_begin", "cumsum_peer_join_clear_issue_end", "prefix_ready_wait_begin", "prefix_ready_wait_clear_issue_end", "receive_prefix_loaded_after_MTE2_S", "receive_tasks_built",
    "receive_buffers_ready", "receive_packet_poll_accum_cycles", "receive_load_consume_submit_accum_cycles", "receive_lane_wait_clear_issue_end", "receive_final_PIPE_ALL_end", "receive_task_count", "send_buffers_routes_ready", "send_packets_issue_end",
    "send_metadata_end_after_MTE3_S", "receive_probe_batch_count", "first_packet_ready", "send_route_count", "send_count_first_frame_issued", "send_count_last_frame_issued", "recv_count_first_ready", "recv_count_poll_first_iter_end",
    "receive_first_hop_tokens", "receive_relay_members", "rank", "AIV_core", "EP", "active_aiv", "BS", "schema",
    "operation", "before_finalize", "valid_mask", "magic", "boundary_mode", "complete", "receive_relay_distinct_ranks", "reserved",
    "packet_detail_version", "send_remote_packets", "send_group_packets", "remote_first_begin", "remote_last_put_return", "group_first_begin", "group_last_submit_return", "second_remote_begin",
    "second_remote_enqueue", "second_remote_put_begin", "second_remote_put_return", "second_remote_member_q_ticks", "second_remote_token", "second_remote_k", "second_remote_expert", "second_remote_peer",
    "batch_quiet_ticks", "batch_flush_count", "last_quiet_end", "second_remote_triggered_flush", "remote_first_order", "remote_last_order", "group_first_order", "group_last_order",
    "send_packet_count", "send_lanes", "second_stage_queued", "second_stage_wait_begin", "second_stage_wait_end", "deferred_remote_packets", "second_previous_submit_ticks", "second_post_deferred",
    "recv_trace_rows", "recv_trace_capacity", "recv_trace_total_tasks", "recv_trace_ready_seen", "recv_trace_processed_seen", "recv_trace_lanes", "recv_trace_export_begin", "recv_trace_export_end",
    "recv_trace_row_begin", "recv_trace_bs", "recv_trace_local_experts", "recv_trace_truncated", "detail_reserved", "detail_reserved", "detail_reserved", "detail_reserved",
    "recv_trace_row_stride", "detail_reserved", "detail_reserved", "detail_reserved", "detail_reserved", "detail_reserved", "detail_reserved", "detail_reserved",
    "detail_reserved", "detail_reserved", "detail_reserved", "detail_reserved", "detail_reserved", "detail_reserved", "detail_reserved", "detail_reserved",
    "packet_log_word_0", "packet_log_word_1", "packet_log_word_2", "packet_log_word_3", "packet_log_word_4", "packet_log_word_5", "packet_log_word_6", "packet_log_word_7",
    "packet_log_word_8", "packet_log_word_9", "packet_log_word_10", "packet_log_word_11", "packet_log_word_12", "packet_log_word_13", "packet_log_word_14", "packet_log_word_15",
    "packet_log_word_16", "packet_log_word_17", "packet_log_word_18", "packet_log_word_19", "packet_log_word_20", "packet_log_word_21", "packet_log_word_22", "packet_log_word_23",
    "packet_log_word_24", "packet_log_word_25", "packet_log_word_26", "packet_log_word_27", "packet_log_word_28", "packet_log_word_29", "packet_log_word_30", "packet_log_word_31",
    "packet_log_word_32", "packet_log_word_33", "packet_log_word_34", "packet_log_word_35", "packet_log_word_36", "packet_log_word_37", "packet_log_word_38", "packet_log_word_39",
    "packet_log_word_40", "packet_log_word_41", "packet_log_word_42", "packet_log_word_43", "packet_log_word_44", "packet_log_word_45", "packet_log_word_46", "packet_log_word_47",
    "packet_log_word_48", "packet_log_word_49", "packet_log_word_50", "packet_log_word_51", "packet_log_word_52", "packet_log_word_53", "packet_log_word_54", "packet_log_word_55",
    "packet_log_word_56", "packet_log_word_57", "packet_log_word_58", "packet_log_word_59", "packet_log_word_60", "packet_log_word_61", "packet_log_word_62", "packet_log_word_63",
    "packet_log_word_64", "packet_log_word_65", "packet_log_word_66", "packet_log_word_67", "packet_log_word_68", "packet_log_word_69", "packet_log_word_70", "packet_log_word_71",
    "packet_log_word_72", "packet_log_word_73", "packet_log_word_74", "packet_log_word_75", "packet_log_word_76", "packet_log_word_77", "packet_log_word_78", "packet_log_word_79",
    "packet_log_word_80", "packet_log_word_81", "packet_log_word_82", "packet_log_word_83", "packet_log_word_84", "packet_log_word_85", "packet_log_word_86", "packet_log_word_87",
    "packet_log_word_88", "packet_log_word_89", "packet_log_word_90", "packet_log_word_91", "packet_log_word_92", "packet_log_word_93", "packet_log_word_94", "packet_log_word_95",
    "packet_log_word_96", "packet_log_word_97", "packet_log_word_98", "packet_log_word_99", "packet_log_word_100", "packet_log_word_101", "packet_log_word_102", "packet_log_word_103",
    "packet_log_word_104", "packet_log_word_105", "packet_log_word_106", "packet_log_word_107", "packet_log_word_108", "packet_log_word_109", "packet_log_word_110", "packet_log_word_111",
    "packet_log_word_112", "packet_log_word_113", "packet_log_word_114", "packet_log_word_115", "packet_log_word_116", "packet_log_word_117", "packet_log_word_118", "packet_log_word_119",
    "packet_log_word_120", "packet_log_word_121", "packet_log_word_122", "packet_log_word_123", "packet_log_word_124", "packet_log_word_125", "packet_log_word_126", "packet_log_word_127",
    "packet_log_word_128", "packet_log_word_129", "packet_log_word_130", "packet_log_word_131", "packet_log_word_132", "packet_log_word_133", "packet_log_word_134", "packet_log_word_135",
    "packet_log_word_136", "packet_log_word_137", "packet_log_word_138", "packet_log_word_139", "packet_log_word_140", "packet_log_word_141", "packet_log_word_142", "packet_log_word_143",
    "packet_log_word_144", "packet_log_word_145", "packet_log_word_146", "packet_log_word_147", "packet_log_word_148", "packet_log_word_149", "packet_log_word_150", "packet_log_word_151",
    "packet_log_word_152", "packet_log_word_153", "packet_log_word_154", "packet_log_word_155", "packet_log_word_156", "packet_log_word_157", "packet_log_word_158", "packet_log_word_159",
    "packet_log_word_160", "packet_log_word_161", "packet_log_word_162", "packet_log_word_163", "packet_log_word_164", "packet_log_word_165", "packet_log_word_166", "packet_log_word_167",
    "packet_log_word_168", "packet_log_word_169", "packet_log_word_170", "packet_log_word_171", "packet_log_word_172", "packet_log_word_173", "packet_log_word_174", "packet_log_word_175",
    "packet_log_word_176", "packet_log_word_177", "packet_log_word_178", "packet_log_word_179", "packet_log_word_180", "packet_log_word_181", "packet_log_word_182", "packet_log_word_183",
    "packet_log_word_184", "packet_log_word_185", "packet_log_word_186", "packet_log_word_187", "packet_log_word_188", "packet_log_word_189", "packet_log_word_190", "packet_log_word_191",
    "packet_log_word_192", "packet_log_word_193", "packet_log_word_194", "packet_log_word_195", "packet_log_word_196", "packet_log_word_197", "packet_log_word_198", "packet_log_word_199",
    "packet_log_word_200", "packet_log_word_201", "packet_log_word_202", "packet_log_word_203", "packet_log_word_204", "packet_log_word_205", "packet_log_word_206", "packet_log_word_207",
    "packet_log_word_208", "packet_log_word_209", "packet_log_word_210", "packet_log_word_211", "packet_log_word_212", "packet_log_word_213", "packet_log_word_214", "packet_log_word_215",
    "packet_log_word_216", "packet_log_word_217", "packet_log_word_218", "packet_log_word_219", "packet_log_word_220", "packet_log_word_221", "packet_log_word_222", "packet_log_word_223",
    "packet_log_word_224", "packet_log_word_225", "packet_log_word_226", "packet_log_word_227", "packet_log_word_228", "packet_log_word_229", "packet_log_word_230", "packet_log_word_231",
    "packet_log_word_232", "packet_log_word_233", "packet_log_word_234", "packet_log_word_235", "packet_log_word_236", "packet_log_word_237", "packet_log_word_238", "packet_log_word_239",
    "packet_log_word_240", "packet_log_word_241", "packet_log_word_242", "packet_log_word_243", "packet_log_word_244", "packet_log_word_245", "packet_log_word_246", "packet_log_word_247",
    "packet_log_word_248", "packet_log_word_249", "packet_log_word_250", "packet_log_word_251", "packet_log_word_252", "packet_log_word_253", "packet_log_word_254", "packet_log_word_255",
    "packet_log_word_256", "packet_log_word_257", "packet_log_word_258", "packet_log_word_259", "packet_log_word_260", "packet_log_word_261", "packet_log_word_262", "packet_log_word_263",
    "packet_log_word_264", "packet_log_word_265", "packet_log_word_266", "packet_log_word_267", "packet_log_word_268", "packet_log_word_269", "packet_log_word_270", "packet_log_word_271",
    "packet_log_word_272", "packet_log_word_273", "packet_log_word_274", "packet_log_word_275", "packet_log_word_276", "packet_log_word_277", "packet_log_word_278", "packet_log_word_279",
    "packet_log_word_280", "packet_log_word_281", "packet_log_word_282", "packet_log_word_283", "packet_log_word_284", "packet_log_word_285", "packet_log_word_286", "packet_log_word_287",
    "packet_log_word_288", "packet_log_word_289", "packet_log_word_290", "packet_log_word_291", "packet_log_word_292", "packet_log_word_293", "packet_log_word_294", "packet_log_word_295",
    "packet_log_word_296", "packet_log_word_297", "packet_log_word_298", "packet_log_word_299", "packet_log_word_300", "packet_log_word_301", "packet_log_word_302", "packet_log_word_303",
    "packet_log_word_304", "packet_log_word_305", "packet_log_word_306", "packet_log_word_307", "packet_log_word_308", "packet_log_word_309", "packet_log_word_310", "packet_log_word_311",
    "packet_log_word_312", "packet_log_word_313", "packet_log_word_314", "packet_log_word_315", "packet_log_word_316", "packet_log_word_317", "packet_log_word_318", "packet_log_word_319",
    "packet_log_word_320", "packet_log_word_321", "packet_log_word_322", "packet_log_word_323", "packet_log_word_324", "packet_log_word_325", "packet_log_word_326", "packet_log_word_327",
    "packet_log_word_328", "packet_log_word_329", "packet_log_word_330", "packet_log_word_331", "packet_log_word_332", "packet_log_word_333", "packet_log_word_334", "packet_log_word_335",
    "packet_log_word_336", "packet_log_word_337", "packet_log_word_338", "packet_log_word_339", "packet_log_word_340", "packet_log_word_341", "packet_log_word_342", "packet_log_word_343",
    "packet_log_word_344", "packet_log_word_345", "packet_log_word_346", "packet_log_word_347", "packet_log_word_348", "packet_log_word_349", "packet_log_word_350", "packet_log_word_351",
    "packet_log_word_352", "packet_log_word_353", "packet_log_word_354", "packet_log_word_355", "packet_log_word_356", "packet_log_word_357", "packet_log_word_358", "packet_log_word_359",
    "packet_log_word_360", "packet_log_word_361", "packet_log_word_362", "packet_log_word_363", "packet_log_word_364", "packet_log_word_365", "packet_log_word_366", "packet_log_word_367",
    "packet_log_word_368", "packet_log_word_369", "packet_log_word_370", "packet_log_word_371", "packet_log_word_372", "packet_log_word_373", "packet_log_word_374", "packet_log_word_375",
    "packet_log_word_376", "packet_log_word_377", "packet_log_word_378", "packet_log_word_379", "packet_log_word_380", "packet_log_word_381", "packet_log_word_382", "packet_log_word_383",
    "packet_log_word_384", "packet_log_word_385", "packet_log_word_386", "packet_log_word_387", "packet_log_word_388", "packet_log_word_389", "packet_log_word_390", "packet_log_word_391",
    "packet_log_word_392", "packet_log_word_393", "packet_log_word_394", "packet_log_word_395", "packet_log_word_396", "packet_log_word_397", "packet_log_word_398", "packet_log_word_399",
    "packet_log_word_400", "packet_log_word_401", "packet_log_word_402", "packet_log_word_403", "packet_log_word_404", "packet_log_word_405", "packet_log_word_406", "packet_log_word_407",
    "packet_log_word_408", "packet_log_word_409", "packet_log_word_410", "packet_log_word_411", "packet_log_word_412", "packet_log_word_413", "packet_log_word_414", "packet_log_word_415",
    "packet_log_word_416", "packet_log_word_417", "packet_log_word_418", "packet_log_word_419", "packet_log_word_420", "packet_log_word_421", "packet_log_word_422", "packet_log_word_423",
    "packet_log_word_424", "packet_log_word_425", "packet_log_word_426", "packet_log_word_427", "packet_log_word_428", "packet_log_word_429", "packet_log_word_430", "packet_log_word_431",
    "packet_log_word_432", "packet_log_word_433", "packet_log_word_434", "packet_log_word_435", "packet_log_word_436", "packet_log_word_437", "packet_log_word_438", "packet_log_word_439",
    "packet_log_word_440", "packet_log_word_441", "packet_log_word_442", "packet_log_word_443", "packet_log_word_444", "packet_log_word_445", "packet_log_word_446", "packet_log_word_447",
    "packet_log_word_448", "packet_log_word_449", "packet_log_word_450", "packet_log_word_451", "packet_log_word_452", "packet_log_word_453", "packet_log_word_454", "packet_log_word_455",
    "packet_log_word_456", "packet_log_word_457", "packet_log_word_458", "packet_log_word_459", "packet_log_word_460", "packet_log_word_461", "packet_log_word_462", "packet_log_word_463",
    "packet_log_word_464", "packet_log_word_465", "packet_log_word_466", "packet_log_word_467", "packet_log_word_468", "packet_log_word_469", "packet_log_word_470", "packet_log_word_471",
    "packet_log_word_472", "packet_log_word_473", "packet_log_word_474", "packet_log_word_475", "packet_log_word_476", "packet_log_word_477", "packet_log_word_478", "packet_log_word_479",
    "packet_log_word_480", "packet_log_word_481", "packet_log_word_482", "packet_log_word_483", "packet_log_word_484", "packet_log_word_485", "packet_log_word_486", "packet_log_word_487",
    "packet_log_word_488", "packet_log_word_489", "packet_log_word_490", "packet_log_word_491", "packet_log_word_492", "packet_log_word_493", "packet_log_word_494", "packet_log_word_495",
    "packet_log_word_496", "packet_log_word_497", "packet_log_word_498", "packet_log_word_499", "packet_log_word_500", "packet_log_word_501", "packet_log_word_502", "packet_log_word_503",
    "packet_log_word_504", "packet_log_word_505", "packet_log_word_506", "packet_log_word_507", "packet_log_word_508", "packet_log_word_509", "packet_log_word_510", "packet_log_word_511"
};
static_assert(kWordsPerCore * sizeof(uint64_t) == 5120U, "aligned packet diagnostic record");

// Count-boundary micro profiling is independent of the schema-4 reference
// record. Mode 1 keeps the shared record limited to the parsed 29 stages; the
// count call sites still compile, so the reference-profile identity and the
// runtime wheel stay one variant.
constexpr uint32_t kCountComputeMode = 1U;
// Reference dispatch style: one clock and one scalar GM store per fixed point.
// Packet timing stays in local Scalar state. Receiver identities use spare UB
// and are copied only after business completion; no live lane is removed.
} // namespace LlReferenceProfile
