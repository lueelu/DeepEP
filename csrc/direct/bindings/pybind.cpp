// Copyright (c) 2026, Lu Lu
// Modified by Jimsu7 2026

#include <torch/extension.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/platform.h"
#include "common/types.h"
#ifndef DEEPEP_DISPATCH_AOT
#include "jit/runtime.hpp"
#endif
#include "runtime/kernel_trace.h"
#include "runtime/shmem_instance.h"
#include "ops/dispatch_host_timing.h"
#include "ops/dispatch_device_timing.h"
#include "ops/dispatch_channel_metadata.h"
#include "ops/combine.h"
#include "ops/permute.h"
#include "ops/unpermute.h"
#include "tiling/platform/platform_ascendc.h"

#if ASCEND_DEEPEP_ARCH == 2201
extern "C" int rtGetC2cCtrlAddr(uint64_t* config, uint32_t* len);
#endif

namespace {

// Local kernels need device capabilities, not a communication session. Resolve
// on every call rather than caching an address across devices/runtime resets.
int64_t ResolveLocalNumAiv(int64_t requested)
{
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, "failed to get the AscendC platform manager");
    const int64_t available = std::min<int64_t>(platform->GetCoreNumAiv(), ascend_deepep::platform::kMaxNumAiv);
    TORCH_CHECK(available > 0, "invalid device AIV core count");
    const int64_t resolved = requested == 0 ? available : requested;
    TORCH_CHECK(resolved > 0 && resolved % 2 == 0 && resolved <= available,
                "local num_sms must be zero (all available AIVs) or a positive even count <= ", available);
    return resolved;
}

uint64_t LocalFftsAddr()
{
#if ASCEND_DEEPEP_ARCH == 2201
    uint64_t address = 0;
    uint32_t length = 0;
    const int status = rtGetC2cCtrlAddr(&address, &length);
    TORCH_CHECK(status == 0, "rtGetC2cCtrlAddr failed: ", status);
    return address;
#else
    // Ascend 950 uses no FFTS control address, matching its device runtime.
    return 0;
#endif
}

uint32_t TracePhysicalDeviceId(int device)
{
    using Query = aclError (*)(int32_t, int32_t*);
    auto query = reinterpret_cast<Query>(dlsym(RTLD_DEFAULT, "aclrtGetPhyDevIdByUserDevId"));
    if (!query) query = reinterpret_cast<Query>(dlsym(RTLD_DEFAULT, "aclrtGetPhyDevIdByLogicDevId"));
    int32_t physical_device_id = -1;
    if (!query || query(device, &physical_device_id) != ACL_SUCCESS || physical_device_id < 0)
        throw std::runtime_error("physical device ID unavailable for ACL device " + std::to_string(device));
    return static_cast<uint32_t>(physical_device_id);
}

std::string TraceDeviceUuid(int device)
{
    using Query = aclError (*)(int32_t, aclrtUuid*);
    const auto query = reinterpret_cast<Query>(dlsym(RTLD_DEFAULT, "aclrtDeviceGetUuid"));
    aclrtUuid uuid{};
    if (!query || query(device, &uuid) != ACL_SUCCESS)
        throw std::runtime_error("device UUID unavailable for ACL device " + std::to_string(device));
    constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    for (const unsigned char byte : uuid.bytes) {
        hex += digits[byte >> 4];
        hex += digits[byte & 0xf];
    }
    if (hex.find_first_not_of('0') == std::string::npos)
        throw std::runtime_error("empty device UUID for ACL device " + std::to_string(device));
    return hex;
}

int ProbePythonGil()
{
#ifdef Py_GIL_DISABLED
    return -1;
#else
    return PyGILState_Check();  // Observe only; never acquire or release the GIL.
#endif
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    // No Buffer/SHMEM object is constructed. Launch and allocate on the current
    // NPU stream; StreamAllocator records incoming storage on that stream.
    m.def("local_permute", [](torch::Tensor x, c10::optional<torch::Tensor> scales, c10::optional<torch::Tensor> topk,
                              c10::optional<torch::Tensor> weights, std::vector<int64_t> counts, int64_t alignment,
                              int64_t cached_rows, c10::optional<torch::Tensor> offsets,
                              c10::optional<torch::Tensor> actual_counts, c10::optional<torch::Tensor> mapping,
                              int64_t num_sms) {
        return ascend_deepep::ops::Permute(x, scales, topk, weights, std::move(counts), alignment, cached_rows, offsets,
                                           actual_counts, mapping, ResolveLocalNumAiv(num_sms), LocalFftsAddr());
    });
    m.def("local_unpermute", [](torch::Tensor x, c10::optional<torch::Tensor> weights,
                                c10::optional<torch::Tensor> values, torch::Tensor mapping, int64_t num_sms) {
        return ascend_deepep::ops::Unpermute(x, weights, values, mapping, ResolveLocalNumAiv(num_sms), LocalFftsAddr());
    });
#ifdef DEEPEP_JIT_DYNAMIC_SHMEM
    m.attr("shmem_dynamic_meta") = true;
#else
    m.attr("shmem_dynamic_meta") = false;
#endif
#ifdef DEEPEP_DISPATCH_AOT
    m.attr("dispatch_jit_enabled") = false;
#else
    m.attr("dispatch_jit_enabled") = true;
    m.attr("direct_jit_abi") = 6;
    m.attr("direct_jit_types_sha256") = DEEPEP_DIRECT_TYPES_SHA256;
    m.def("init_direct_jit", &ascend_deepep::direct_jit::initialize,
          pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("prepare_direct_jit", &ascend_deepep::direct_jit::prepare, pybind11::arg("transport"),
          pybind11::call_guard<pybind11::gil_scoped_release>());
#endif
    m.def("get_shmem_unique_id", &GetShmemUniqueId);
    m.attr("kernel_trace_recorder_version") = 1;
    m.attr("kernel_trace_diagnostic_version") = 4;
    m.attr("host_dispatch_probe_version") = 3;
    m.attr("kernel_trace_metadata_version") = 2;
    m.def("_configure_trace_test_mode", &ascend_deepep::trace::ConfigureTraceTestMode,
          pybind11::arg("metadata_only") = false);
    m.def("check_host_dispatch_gil_probe", []() {
        const int held = ProbePythonGil();
        int released;
        {
            pybind11::gil_scoped_release release;
            released = ProbePythonGil();
        }
        pybind11::dict result;
        result["held_control"] = held;
        result["released_control"] = released;
        return result;
    });
    m.def(
        "configure_host_dispatch_probe",
        [](int64_t capacity, bool device_timing) {
            if (capacity < 0) throw std::runtime_error("negative Host dispatch probe capacity");
            ascend_deepep::trace::ConfigureHostDispatchProbe(static_cast<std::size_t>(capacity), &ProbePythonGil,
                                                             device_timing);
        },
        pybind11::arg("capacity"), pybind11::arg("device_timing") = false);
    m.def("take_host_dispatch_probe", []() {
        auto report = ascend_deepep::trace::TakeHostDispatchProbe();
        static constexpr const char* names[] = {
            "native_entry",      "notify_begin",     "notify_end", "wait_begin",    "first_pending",
            "first_count_ready", "all_counts_ready", "wait_end",   "outputs_begin", "outputs_end",
            "dispatch_begin",    "dispatch_end",     "native_exit"};
        static_assert(sizeof(names) / sizeof(names[0]) == ascend_deepep::trace::kDispatchProbePoints);
        pybind11::list samples;
        for (const auto& row : report.samples) {
            pybind11::dict item, ticks, gil;
            item["ordinal"] = row.ordinal;
            item["rank"] = row.rank;
            item["cached"] = row.cached;
            item["wait_path"] = row.wait_path;
            item["api_call_id"] = row.api_call_id;
            item["success"] = row.success;
            pybind11::dict device;
            device["sequence"] = row.notify_sequence;
            device["done_seq"] = row.notify_done;
            static constexpr const char* device_names[] = {"entry", "counts_ready", "publish_begin", "publish_end"};
            for (unsigned i = 0; i < 4; ++i) device[device_names[i]] = row.notify_ticks[i];
            static constexpr const char* sync_names[] = {
                "entry_collective", "channel_counts_join", "channel_prefix_join", "counts_collective",
                "gather_join",      "expert_reuse_join",   "expert_ready_join",   "final_join"};
            pybind11::dict sync_ns, sync_calls;
            for (unsigned i = 0; i < 8; ++i) {
                sync_ns[sync_names[i]] = row.notify_ticks[4 + i];
                sync_calls[sync_names[i]] = row.notify_ticks[12 + i];
            }
            device["sync_ns"] = sync_ns;
            device["sync_calls"] = sync_calls;
            item["notify_device"] = device;
            for (unsigned i = 0; i < ascend_deepep::trace::kDispatchProbePoints; ++i) {
                ticks[names[i]] = row.ticks[i];
                gil[names[i]] = row.gil[i];
            }
            item["steady_ns"] = ticks;
            item["gil_held"] = gil;
            samples.append(item);
        }
        pybind11::dict result;
        result["version"] = 1;
        result["dropped"] = report.dropped;
        result["samples"] = samples;
        return result;
    });
    using ascend_deepep::trace::KernelTrace;
    using ascend_deepep::trace::TraceRecord;
    struct Snapshot {
        ascend_deepep::trace::TraceMetadataSnapshot value;
    };
    pybind11::class_<Snapshot>(m, "TraceMetadataSnapshot");
    m.def(
        "make_trace_metadata",
        [](pybind11::dict fields, const Snapshot& parent, bool recorder) {
            auto value = std::make_shared<ascend_deepep::trace::TraceMetadata>();
            value->parent = parent.value;
            if (recorder && !parent.value)
                value->op_counters = std::make_shared<ascend_deepep::trace::KernelOpCounters>();
            for (const auto& item : fields) {
                auto key = pybind11::cast<std::string>(item.first);
                if (pybind11::isinstance<pybind11::str>(item.second))
                    value->labels[key] = pybind11::cast<std::string>(item.second);
                else
                    value->values[key] = pybind11::cast<int64_t>(item.second);
            }
            return Snapshot{value};
        },
        pybind11::arg("fields"), pybind11::arg("parent") = Snapshot{}, pybind11::arg("recorder") = false);
    m.def(
        "push_trace_metadata",
        [](const Snapshot& base, int64_t api, int64_t handle, int64_t dispatch_count) {
            auto value = ascend_deepep::trace::MakeCallMetadata(base.value, api, handle, dispatch_count);
            return Snapshot{ascend_deepep::trace::ExchangeTraceMetadata(value)};
        },
        pybind11::arg("base"), pybind11::arg("api"), pybind11::arg("handle"), pybind11::arg("dispatch_count") = -1);
    m.def("restore_trace_metadata",
          [](const Snapshot& previous) { ascend_deepep::trace::ExchangeTraceMetadata(previous.value); });
    auto to_dict = [](const TraceRecord& record) {
        pybind11::dict result;
        for (const auto& item : record.labels) result[pybind11::str(item.first)] = item.second;
        result["event"] = record.event;
        if (!record.op_name.empty()) result["op_name"] = record.op_name;
        if (!record.kernel_name.empty()) result["kernel_name"] = record.kernel_name;
        for (const auto& item : record.values) result[pybind11::str(item.first)] = item.second;
        return result;
    };
    pybind11::class_<KernelTrace, std::shared_ptr<KernelTrace>>(m, "KernelTrace")
        .def_property_readonly("identity", [](const KernelTrace& trace) { return reinterpret_cast<uintptr_t>(&trace); })
        .def_property_readonly("poll_interval_ms", &KernelTrace::PollIntervalMs)
        .def("calibration", [to_dict](const KernelTrace& trace) { return to_dict(trace.Calibration()); })
        .def(
            "device_identity",
            [](const KernelTrace& trace) {
                const int device = trace.Device();
                return std::pair{TracePhysicalDeviceId(device), TraceDeviceUuid(device)};
            },
            pybind11::call_guard<pybind11::gil_scoped_release>())
        .def(
            "drain_production_batches",
            [](KernelTrace& trace, uint32_t bus_id, bool closing) {
                std::map<std::string, std::string> batches;
                {
                    pybind11::gil_scoped_release release;
                    batches = trace.DrainProductionBatches(bus_id, closing);
                }
                pybind11::list result;
                for (const auto& [comm_id, jsonl] : batches)
                    result.append(pybind11::make_tuple(pybind11::str(comm_id), pybind11::bytes(jsonl)));
                return result;
            },
            pybind11::arg("bus_id"), pybind11::arg("closing") = false)
        .def(
            "drain_trace_json",
            [](KernelTrace& trace, bool closing) {
                std::string text;
                {
                    pybind11::gil_scoped_release release;
                    auto records = trace.Drain(closing);
                    text = ascend_deepep::trace::EncodeTraceRecords(records);
                }  // Native records and maps are destroyed before reacquiring GIL.
                return text;
            },
            pybind11::arg("closing") = false)
        .def(
            "drain_trace",
            [to_dict](KernelTrace& trace, bool closing) {
                std::vector<TraceRecord> records;
                {
                    pybind11::gil_scoped_release release;
                    records = trace.Drain(closing);
                }
                pybind11::list result;
                for (const auto& record : records) result.append(to_dict(record));
                return result;
            },
            pybind11::arg("closing") = false)
        .def("synchronize", &KernelTrace::Synchronize, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def(
            "drain_trace_diagnostic",
            [](KernelTrace& trace, bool include_records, bool timing, bool closing, bool return_text) {
                using Clock = std::chrono::steady_clock;
                const auto now = [timing]() -> int64_t {
                    return timing
                               ? std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
                                     .count()
                               : 0;
                };
                std::vector<TraceRecord> records;
                std::map<std::string, int64_t> counters{
                    {"polls", 1},         {"records", 0},       {"launches", 0},           {"ends", 0},
                    {"launch_errors", 0}, {"summaries", 0},     {"completed", 0},          {"incomplete", 0},
                    {"dropped", 0},       {"encoded_bytes", 0}, {"returned_text_bytes", 0}};
                int64_t drain_ns{}, serialize_ns{};
                std::string text;
                {
                    pybind11::gil_scoped_release release;
                    const auto begin = now();
                    records = trace.Drain(closing);  // Same done_seq validation and slot recycling as production.
                    drain_ns = now() - begin;
                    counters["records"] = records.size();
                    for (const auto& record : records) {
                        if (record.event == "launch")
                            ++counters["launches"];
                        else if (record.event == "end")
                            ++counters["ends"];
                        else if (record.event == "launch_error")
                            ++counters["launch_errors"];
                        else if (record.event == "summary") {
                            ++counters["summaries"];
                            for (const char* key : {"completed", "incomplete", "dropped"})
                                counters[key] += record.values.at(key);
                        }
                    }
                    if (include_records) {
                        const auto encode_begin = now();
                        text = ascend_deepep::trace::EncodeTraceRecords(records);
                        serialize_ns = now() - encode_begin;
                        counters["encoded_bytes"] = text.size();
                        if (!return_text) {
                            // Keep encoding and recycling identical, but free the payload before reacquiring the GIL.
                            std::string{}.swap(text);
                        }
                    }
                    counters["returned_text_bytes"] = text.size();
                    records.clear();
                }
                const auto begin = now();
                pybind11::str converted(text);
                const auto convert_ns = now() - begin;
                pybind11::dict result;
                for (const auto& item : counters) result[pybind11::str(item.first)] = item.second;
                result["drain_ns"] = drain_ns;
                result["convert_ns"] = convert_ns;
                result["text"] = converted;
                result["serialize_ns"] = serialize_ns;
                return result;
            },
            pybind11::arg("include_records"), pybind11::arg("timing") = false, pybind11::arg("closing") = false,
            pybind11::arg("return_text") = true);
    m.def("get_kernel_trace", &KernelTrace::Open);
    m.def("get_shmem_bootstrap", &GetShmemBootstrap);
    m.attr("fused_layout_notify_version") = 2;
    m.attr("v2_simt_layout_version") = 1;
    m.attr("dispatch_host_entry_version") = 1;
    m.attr("dispatch_notify_cores_version") = 1;
    m.attr("fused_notify_pipeline_version") = 1;
    m.def("take_dispatch_device_timing", &ascend_deepep::ops::TakeDispatchDeviceTiming);
    m.def("take_combine_device_timing", &ascend_deepep::ops::TakeCombineDeviceTiming);
    m.def("last_dispatch_channel_metadata", [] { return ascend_deepep::ops::LastDispatchChannelMetadata(); });
    m.def("last_combine_launch", [] { return ascend_deepep::ops::LastCombineLaunch(); });
    m.def("last_combine_wqe_fast", [] { return ascend_deepep::ops::LastCombineWqeFast(); });
    m.def("last_combine_payload_max_rows", [] { return ascend_deepep::ops::LastCombinePayloadMaxRows(); });
    m.def("last_dispatch_launch", [] { return ascend_deepep::ops::LastDispatchLaunch(); });
    m.def("last_dispatch_channel_metadata_tile_tokens",
          [] { return ascend_deepep::ops::LastDispatchChannelMetadataTileTokens(); });
    m.attr("dispatch_channel_metadata_version") = 4;
    m.def("last_dispatch_overlap_options", [] { return ascend_deepep::ops::LastDispatchOverlapOptions(); });
    m.attr("dispatch_overlap_version") = 1;
    m.attr("clos_sender_pipeline_version") = 4;
    m.def("last_dispatch_metadata_options", [] { return ascend_deepep::ops::LastDispatchMetadataOptions(); });
    m.attr("dispatch_metadata_output_version") = 2;
    m.attr("dispatch_device_timing_version") = 2;
    m.attr("combine_device_timing_version") = 2;
    m.attr("dispatch_device_timing_cycles_per_us") = ascend_deepep::kNpuSystemCyclesPerUs;
    m.attr("dispatch_device_timing_fields") = std::vector<std::string>{"version",
                                                                       "rank",
                                                                       "core",
                                                                       "cached",
                                                                       "payload_peers",
                                                                       "whole_channel",
                                                                       "src_threads",
                                                                       "topk_threads",
                                                                       "entry_cycles",
                                                                       "init_done",
                                                                       "begin_done",
                                                                       "metadata_done",
                                                                       "payload_queued",
                                                                       "published",
                                                                       "incoming_done",
                                                                       "quiet_done",
                                                                       "sync_done",
                                                                       "output_done",
                                                                       "handle_done",
                                                                       "work_done",
                                                                       "src_cycles",
                                                                       "topk_cycles",
                                                                       "self_cycles",
                                                                       "list_cycles",
                                                                       "list_windows",
                                                                       "put_rows_calls",
                                                                       "descriptor_cycles",
                                                                       "wqe_build_cycles",
                                                                       "wqe_submit_cycles",
                                                                       "credit_cycles",
                                                                       "credit_blocked_cycles",
                                                                       "credit_checks",
                                                                       "credit_blocked",
                                                                       "credit_max_cycles",
                                                                       "sq_used_max",
                                                                       "sq_used_sum",
                                                                       "sq_empty_checks",
                                                                       "wqes",
                                                                       "flushes",
                                                                       "short_flushes",
                                                                       "spans",
                                                                       "state_flushes",
                                                                       "qp_flushes",
                                                                       "index_flushes",
                                                                       "metadata_wqes",
                                                                       "metadata_flushes",
                                                                       "submit_no_credit",
                                                                       "self_begin",
                                                                       "self_end",
                                                                       "operation",
                                                                       "incoming_begin",
                                                                       "topk_init_cycles",
                                                                       "source_cycles",
                                                                       "slots_cycles",
                                                                       "src_output_bytes",
                                                                       "topk_output_bytes",
                                                                       "weight_output_bytes",
                                                                       "cqe_requested",
                                                                       "credit_checkpoints",
                                                                       "credit_quiet_calls",
                                                                       "final_quiet_cycles",
                                                                       "final_quiet_calls",
                                                                       "sq_wraps"};
    m.attr("combine_device_timing_fields") = m.attr("dispatch_device_timing_fields");
    m.def("begin_dispatch_host_timing", &ascend_deepep::ops::BeginDispatchHostTiming);
    m.def("end_dispatch_host_timing",
          [] { ascend_deepep::ops::MarkDispatchHostTiming(ascend_deepep::ops::ApiReturn); });
    m.def("complete_dispatch_host_timing",
          [] { ascend_deepep::ops::MarkDispatchHostTiming(ascend_deepep::ops::Complete); });
    m.def("take_dispatch_host_timings", &ascend_deepep::ops::TakeDispatchHostTimings);
    m.attr("dispatch_host_timing_fields") =
        std::vector<std::string>{"api_entry",         "native_entry",   "notify_submit_begin", "notify_submitted",
                                 "count_wait_begin",  "total_observed", "counts_observed",     "output_ready",
                                 "comm_submit_begin", "comm_submitted", "native_return",       "api_return",
                                 "complete",          "fused",          "host_prep",           "deferred_plan",
                                 "mapped_counts"};
    // Keep the Python dtype contract tied to the shared dispatch path.
    m.attr("topk_idx_t") = pybind11::cast(c10::CppTypeToScalarType<ascend_deepep::topk_idx_t>::value);
}
