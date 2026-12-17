// Copyright (c) 2026, Lu Lu

#include "ops/low_latency.hpp"
#include <pybind11/stl.h>
#include <climits>
#include <stdexcept>
#include <string>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <deep_ep/common/compiled.hpp>
#include <deep_ep/layout/ep/token.hpp>
#include <deep_ep/layout/ep/workspace.hpp>
#include <deep_ep/layout/ep/diagnostics.hpp>

#include <array>
#include <vector>
#include "runtime/session.hpp"
#include "runtime/ll_core_config.hpp"
#include "ubx/v2.hpp"
#include "ubx/launch.hpp"
#include "host/mem/shmem_host_heap.h"
#include "host/data_plane/shmem_host_rma.h"
#include "host/data_plane/shmem_host_p2p_sync.h"
#include "../kernels/combine/low_latency/combine_layout.h"
#include "../kernels/combine/low_latency/ep_memory_server_dedup_combine_tiling.h"
#include "kernels/ep/dispatch.hpp"
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include "deep_ep/comm/comm_args.hpp"
#include "../kernels/combine/low_latency/launch.hpp"
#include "../kernels/runtime/clock_alignment.h"
#include "../kernels/runtime/clock_wait.hpp"

namespace py = pybind11;
namespace deepep {
// Declared below; the reference-profile helper runs before it.
extern "C" uint32_t deepep_ll_reference_profile_enabled();
namespace {
using Shape = std::vector<int64_t>;
constexpr uint64_t kRankBaseBiasBytes = 1024U;

uint32_t device_combine_ub_bytes()
{
    return ubx::combine_ub_bytes(deep_ep::jit_num_ubuf_bytes_per_vec_core());
}

uint32_t pin_session_cores(Session& session)
{
    session.workspace();
    const auto config = query_ll_core_config();
    if (config.device < 0) throw std::runtime_error("LL launch requires a current device for core verification");
    return session.pin_low_latency_cores(config.active);
}

uint8_t* peer_buffer_base(Session& session, int peer)
{
    if (peer < 0 || peer >= session.world()) throw std::invalid_argument("Invalid LL peer");
    if (session.ll_rdma() && !deep_ep::LlSameHost(session.rank(), peer)) return nullptr;
    auto* original =
        static_cast<uint8_t*>(peer == session.rank() ? session.workspace() : aclshmem_ptr(session.workspace(), peer));
    if (original == nullptr) throw std::invalid_argument("Invalid LL peer mapping");
    if (session.capacity() != (8ULL << 30)) return original;
    // Translate the original symmetric pointer before applying the destination-rank
    // bias. The shared peer table keeps local receive and remote send views equal.
    return original + uint64_t(peer) * kRankBaseBiasBytes;
}
uint8_t* tensor(py::handle value, const Shape& shape, const char* dtype)
{
    auto torch = py::module_::import("torch");
    if (!torch.attr("is_tensor")(value).cast<bool>()) {
        throw std::invalid_argument("LL requires tensors");
    }
    auto obj = py::reinterpret_borrow<py::object>(value);
    if (!obj.attr("is_contiguous")().cast<bool>() || obj.attr("shape").cast<Shape>() != shape ||
        !obj.attr("dtype").is(torch.attr(dtype))) {
        throw std::invalid_argument("LL tensor shape, dtype or contiguity mismatch");
    }
    return reinterpret_cast<uint8_t*>(obj.attr("data_ptr")().cast<uintptr_t>());
}
void require_npu(py::handle value, const char* what)
{
    auto obj = py::reinterpret_borrow<py::object>(value);
    if (obj.attr("device").attr("type").cast<std::string>() != "npu")
        throw std::invalid_argument(std::string("LL clock wait requires ") + what + " on the NPU");
}
uint8_t* reference_profile(py::dict tensors, uint32_t cores)
{
    if (!tensors.contains("ll_reference_profile") || tensors["ll_reference_profile"].is_none()) return nullptr;
    if (!deepep_ll_reference_profile_enabled())
        throw std::invalid_argument("Rebuild with DEEPEP_LL_REFERENCE_PROFILE=ON");
    auto profile = py::reinterpret_borrow<py::object>(tensors["ll_reference_profile"]);
    auto device = profile.attr("device");
    if (device.attr("type").cast<std::string>() != "npu" ||
        !device.attr("__eq__")(tensors["input"].attr("device")).cast<bool>())
        throw std::invalid_argument("LL reference profile must be on the input NPU");
    auto* pointer = tensor(profile, {cores, profile::kSlots, profile::kFields}, "int64");
    if (reinterpret_cast<uintptr_t>(pointer) % 512U != 0U)
        throw std::invalid_argument("LL reference profile requires 512-byte alignment");
    return pointer;
}
deep_ep::EpMemoryServerDedupLayout layout(int p, int b, int h, int k, int e, deep_ep::EpServerDedupInputMode mode)
{
    const uint32_t coreNum = query_ll_core_config().active;
    if (b <= 0 || b > 65536) {
        throw std::invalid_argument("LL dispatch exceeds topology, shape, UB or workspace limits");
    }
    auto result = deep_ep::get_dispatch_buffer_size(uint32_t(p), uint32_t(b), uint32_t(h), uint32_t(k), uint32_t(e),
                                                    mode, coreNum);
    if (result.capacityRows > INT32_MAX) {
        throw std::invalid_argument("LL dispatch exceeds topology, shape, UB or workspace limits");
    }
    return result;
}
template <class T>
py::bytes bytes(const T& data)
{
    return py::bytes(reinterpret_cast<const char*>(&data), sizeof(data));
}
void check_dispatch_dtype(const std::string& dtype)
{
    if (dtype != "bfloat16" && dtype != "float8_e4m3fn")
        throw std::invalid_argument("LL dispatch supports BF16 or packed FP8 E4M3FN");
}
// Combine tiling dtype codes live with the Combine kernels; Dispatch has no
// dtype enum and only distinguishes "scales present" from plain BF16.
uint8_t combine_dtype_code(const std::string& dtype)
{
    if (dtype == "bfloat16") return CombineDedup::kEpServerDedupDtypeBf16;
    if (dtype == "float16") return CombineDedup::kEpServerDedupDtypeFp16;
    throw std::invalid_argument("LL combine supports BF16 or FP16 expert output");
}
void validate_ep16_dispatch(Session& session, int h, int k, int e, int capacity, bool fp8,
                            bool smooth_int8, uint32_t cores)
{
    if (!session.ll_rdma() || session.world() != 16 ||
        cores != deep_ep::kSenderCount + deep_ep::kRelayCount + deep_ep::kReceiverCount ||
        capacity <= 0 || capacity > int(deep_ep::kEp16MaxTokens) ||
        h <= 0 || h > 8192 || h % 32 || e < 16 || e > 1024 || e % 16 || k <= 0 || k > 8 || k > e ||
        (!smooth_int8 && !fp8))
        throw std::invalid_argument(
            "EP16 Dispatch requires 56 AIV, aligned H<=8192, M<=512, E<=1024, K<=8, and FP8 or shared Smooth INT8");
    const auto mode = smooth_int8 ? deep_ep::layout::InputMode::SharedSmoothInt8 : deep_ep::layout::InputMode::Fp8;
    if (deep_ep::layout::WorkspaceBytes(h, capacity, e, k, mode) > uint64_t(deep_ep::jit_num_ubuf_bytes_per_vec_core()))
        throw std::invalid_argument("EP16 Dispatch workspace exceeds available UB");
    const deep_ep::layout::DispatchGMLayout bank(2U);
    if (!bank.Fits(2U) || bank.end > session.capacity())
        throw std::invalid_argument("EP16 Dispatch overlaps reserved Combine memory or SHMEM bounds");
}
}  // namespace

// LL capability exports now live in the Host module: dispatch is compiled
// through DeepJIT, so no dispatch device translation unit exists any more.
// Combine/clock still load the device library for their own exports.
extern "C" uint32_t deepep_ll_core_protocol_version()
{
    return deep_ep::kLlCoreProtocolVersion;
}
extern "C" uint32_t deepep_ll_rdma_enabled()
{
#ifdef DEEPEP_LL_RDMA
    return 1U;
#else
    return 0U;
#endif
}
extern "C" uint32_t deepep_ll_ranks_per_group(uint32_t world)
{
    return deep_ep::LlGroupForWorld(world);
}
extern "C" uint32_t deepep_ll_reference_profile_enabled()
{
#ifdef DEEPEP_LL_REFERENCE_PROFILE
    return 1U;
#else
    return 0U;
#endif
}
extern "C" uint32_t deepep_ll_reference_profile_schema()
{
    return profile::kSchema;
}

void bind_low_latency(py::module_& module)
{
    if (deepep_ll_core_protocol_version() != deep_ep::kLlCoreProtocolVersion)
        throw std::runtime_error("LL Host/device core protocol mismatch; rebuild and reinstall the complete wheel");
    module.attr("low_latency_pair8_fixed_pitch") = true;
    module.attr("low_latency_pair8_tag") = deep_ep::kPair8HandleTag;
    module.attr("low_latency_put_route_tag") = deep_ep::kEpServerDedupPutRouteTag;
    module.attr("low_latency_core_protocol") = deep_ep::kLlCoreProtocolVersion;
    module.attr("low_latency_roce_qps_per_peer") = 0;  // actual active physical cores
    module.attr("low_latency_implementation") = "ndr-hns1825";
#ifdef DEEPEP_LL_RDMA
    if (!deepep_ll_rdma_enabled())
        throw std::runtime_error("LL Host/device RDMA build mismatch; rebuild complete wheel");
    module.attr("low_latency_rdma_enabled") = true;
#else
    if (deepep_ll_rdma_enabled())
        throw std::runtime_error("LL Host/device RDMA build mismatch; rebuild complete wheel");
    module.attr("low_latency_rdma_enabled") = false;
#endif
    const bool reference_enabled = bool(deepep_ll_reference_profile_enabled());
    if (deepep_ll_reference_profile_schema() != profile::kSchema)
        throw std::runtime_error("LL Host/device reference profile mismatch; rebuild and reinstall the complete wheel");
    module.attr("low_latency_reference_profile_enabled") = reference_enabled;
    module.def("low_latency_reference_profile_layout", []() {
        py::dict result;
        result["schema"] = profile::kSchema;
        result["slots"] = profile::kSlots;
        result["fields"] = profile::kFields;
        std::vector<std::string> names;
        for (const auto* name : profile::kNames) names.emplace_back(name);
        result["words"] = names;
        return result;
    });
    module.def("low_latency_core_config", []() {
        const auto cfg = query_ll_core_config();
        py::dict result;
        result["platform_aiv"] = cfg.platform;
        result["available_aiv"] = cfg.available;
        result["active_aiv"] = cfg.active;
        result["send_cores"] = cfg.active / 2U;
        result["recv_cores"] = cfg.active / 2U;
        result["device"] = cfg.device;
        result["runtime_device_queried"] = cfg.device >= 0;
        result["control_capacity_aiv"] = cfg.device >= 0 ? deep_ep::jit_num_vec_cores() : 0;
        return result;
    });
    for (uint32_t world : {16U, 32U, 64U, 128U, 256U})
        if (deepep_ll_ranks_per_group(world) != deep_ep::LlGroupForWorld(world))
            throw std::runtime_error("LL Host/device tiling-key policy mismatch; rebuild the complete wheel");
    module.def("low_latency_ranks_per_group", [](uint32_t world) { return deep_ep::LlGroupForWorld(world); });
    module.attr("low_latency_clock_alignment_version") = clock_alignment::kVersion;
    module.attr("low_latency_clock_cycles_per_second") = clock_alignment::kCyclesPerSecond;
    module.attr("low_latency_clock_wait_record_words") = deep_ep::kClockWaitRecordWords;
    module.attr("low_latency_clock_wait_record_fields") = std::vector<std::string>{"enter", "release", "batch", "core"};
    module.attr("low_latency_clock_wait_schema") = deep_ep::kClockWaitRecordSchema;
    module.attr("low_latency_clock_wait_record_stride_words") = deep_ep::kClockWaitRecordStrideWords;
    module.attr("low_latency_clock_wait_record_stride_bytes") = deep_ep::kClockWaitRecordStrideBytes;
    module.attr("low_latency_clock_wait_record_alignment_bytes") = deep_ep::kClockWaitRecordAlignmentBytes;
    module.attr("low_latency_clock_wait_arg_bytes") = deep_ep::kClockWaitArgBytes;
    module.def("low_latency_clock_sync", [](Session& session, py::object comm_args, py::object samples,
                                            uint32_t sample_count, uint32_t warmup_sample_count, uint64_t magic,
                                            uint64_t timeout_cycles, uintptr_t stream_address) {
        if (!session.ll_rdma() || !stream_address || !magic || !timeout_cycles || sample_count == 0U ||
            sample_count > clock_alignment::kMaxSamples || warmup_sample_count > clock_alignment::kMaxWarmupSamples) {
            throw std::invalid_argument("Invalid LL clock synchronization configuration");
        }
        auto* comm = tensor(comm_args, {sizeof(deep_ep::CommArgs)}, "uint8");
        auto* output = tensor(samples, {sample_count, clock_alignment::kSampleWords}, "int64");
        session.workspace();
        py::gil_scoped_release release;
        deepep_clock_sync_kernel_do(reinterpret_cast<void*>(stream_address), comm, output, sample_count,
                                    warmup_sample_count, magic, timeout_cycles);
    });
    module.def("low_latency_clock_sleep_at",
               [](Session& session, uint64_t local_deadline, py::object release_cycle, uintptr_t stream_address) {
                   if (!session.ll_rdma() || !stream_address) {
                       throw std::invalid_argument("Invalid LL clock sleep-at configuration");
                   }
                   uint8_t* output = nullptr;
                   if (!release_cycle.is_none()) {
                       output = tensor(release_cycle, {1}, "int64");
                   }
                   session.workspace();
                   py::gil_scoped_release release;
                   deepep_clock_sleep_at_kernel_do(reinterpret_cast<void*>(stream_address), local_deadline, output);
               });
    // In-graph wait shared by every captured call: the deadline lives in a GM
    // table and the call index is a runtime argument, so a replay only needs to
    // refresh the table contents. Cores must match the Dispatch launch exactly
    // because the record stride is a function of the participating core count.
    // Each record owns a 128-byte physical slot (schema 2); a narrower slot let
    // neighbouring cores overwrite each other's evidence.
    module.def(
        "low_latency_clock_wait_table",
        [](Session& session, py::object deadlines, int64_t num_iters, int64_t index, py::object records, int64_t batch,
           bool diagnostic, uintptr_t stream_address) {
            if (!session.ll_rdma() || !stream_address || num_iters <= 0 || num_iters > INT32_MAX || index < 0 ||
                index >= num_iters) {
                throw std::invalid_argument("Invalid LL clock wait-table configuration");
            }
            const uint32_t cores = pin_session_cores(session);
            if (cores == 0U) throw std::invalid_argument("LL clock wait-table has no active cores");
            auto* table = tensor(deadlines, {num_iters}, "int64");
            require_npu(deadlines, "deadlines");
            uint8_t* output = nullptr;
            if (diagnostic) {
                output = tensor(records, {num_iters, int64_t(cores), int64_t(deep_ep::kClockWaitRecordStrideWords)},
                                "int64");
                require_npu(records, "records");
                if (reinterpret_cast<uintptr_t>(output) % deep_ep::kClockWaitRecordAlignmentBytes) {
                    throw std::invalid_argument("LL clock wait records require 128-byte alignment");
                }
            }
            py::gil_scoped_release release;
            deep_ep::launch_clock_wait_table(cores, reinterpret_cast<void*>(stream_address), table, index, output,
                                             batch, diagnostic);
        },
        "Wait until deadlines[index] (device cycles) on every active AIV core; "
        "records, when requested, are int64[num_iters][cores][16] with the four "
        "leading words per slot holding enter, release, batch and core.");
    module.def(
        "low_latency_layout",
        [](int p, int b, int h, int k, int e, const std::string& dtype, bool smooth) {
            // A rejected shape is a Host-only capability result, not a launch failure.
            check_dispatch_dtype(dtype);
            if (smooth && dtype != "bfloat16") return py::object(py::none());
            const auto mode = smooth ? deep_ep::EpServerDedupInputMode::SmoothInt8
                                     : (dtype == "float8_e4m3fn" ? deep_ep::EpServerDedupInputMode::PrequantizedFp8Packs
                                                                 : deep_ep::EpServerDedupInputMode::Plain16);
            try {
                auto plan = layout(p, b, h, k, e, mode);
                py::dict result;
                result["pair8"] = p == 16;
                result["capacity_rows"] = plan.capacityRows;
                // Smooth INT8 emits one FP32 scale per expanded row; the legacy
                // per-128 packing only applies to prequantized FP8.
                result["scale_packs"] = smooth ? 1 : (h + 127) / 128;
                result["smooth_int8"] = smooth;
                return py::object(result);
            } catch (const std::invalid_argument&) {
                return py::object(py::none());
            }
        },
        py::arg("world"), py::arg("tokens"), py::arg("hidden"), py::arg("topk"), py::arg("experts"), py::arg("dtype"),
        py::arg("smooth") = false);
    module.def("low_latency_comm_args", [](Session& session) {
        if (session.combine_only()) throw std::invalid_argument("LL requires a dense-channel Session");
        if (session.capacity() != deep_ep::kEpServerDedupPeerBytes ||
            session.world() > deep_ep::DISPATCH_DEDUP_MAX_RANK_SIZE || session.world() < 16 ||
            session.world() % deep_ep::LlGroupForWorld(session.world()) != 0) {
            throw std::invalid_argument("LL requires exactly 8 GiB of symmetric workspace");
        }
        pin_session_cores(session);
        deep_ep::CommArgs args{};
        args.rank = session.rank();
        args.rankSize = session.world();
        args.localRank = session.rank() % deep_ep::LlGroupForWorld(session.world());
        args.localRankSize = deep_ep::LlGroupForWorld(session.world());
        args.reserved0 = deep_ep::kNumRanksPerHost;
        args.peerMemBytes = session.capacity();
        args.fftsVal = shmemx_get_ffts_config();
        if (session.ll_rdma_qps() != 0U) {
            args.reservedAddresses[0] = static_cast<uint8_t*>(session.workspace());
            args.reservedAddresses[1] = static_cast<uint8_t*>(session.ll_rdma_stage());
            args.reservedConfig[0] = deep_ep::rdma::kBackend;
            args.reservedConfig[1] = session.ll_rdma_qps();
        }
        for (int peer = 0; peer < session.world(); ++peer) {
            args.peerMems[peer] = peer_buffer_base(session, peer);
            if (session.ll_rdma() && !deep_ep::LlSameHost(session.rank(), peer)) continue;
            if (args.peerMems[peer] == nullptr || reinterpret_cast<uintptr_t>(args.peerMems[peer]) % 32) {
                throw std::invalid_argument("LL requires aligned MTE mappings for every peer");
            }
        }
        return bytes(args);
    });
    module.def(
        "low_latency_combine_tiling",
        [](int p, int b, int h, int k, int e, const std::string& dtype, int num_max_tokens_per_rank, bool rdma) {
            if (rdma) {
                return bytes(ubx::v2_tiling(p, b, h, k, e, combine_dtype_code(dtype), num_max_tokens_per_rank,
                                            query_ll_core_config().active, deep_ep::kNumRanksPerHost,
                                            device_combine_ub_bytes()));
            }
            CombineDedup::Layout plan{};
            if ((dtype != "bfloat16" && dtype != "float16") ||
                !CombineDedup::BuildLayout(p, b, h, k, e, plan, query_ll_core_config().active)) {
                throw std::invalid_argument("LL combine exceeds dtype, topology, UB or workspace limits");
            }
            CombineDedup::EpServerDedupCombineTilingData data{};
            data.bs = b;
            data.h = h;
            data.numMaxTokensPerRank = num_max_tokens_per_rank;
            data.topK = k;
            data.moeExpertNum = e;
            data.dtype = combine_dtype_code(dtype);
            return bytes(data);
        },
        py::arg("world"), py::arg("tokens"), py::arg("hidden"), py::arg("topk"), py::arg("experts"), py::arg("dtype"),
        py::arg("capacity"), py::arg("rdma") = false);
    module.def("initialize_low_latency_dispatch",
               [](Session& session, int h, int k, int e, int capacity, const std::string& dtype, bool smooth_int8,
                  uintptr_t stream_address) {
                   check_dispatch_dtype(dtype);
                   if (!stream_address || session.combine_only() ||
                       session.capacity() != deep_ep::kEpServerDedupPeerBytes || (smooth_int8 && dtype != "bfloat16"))
                       throw std::invalid_argument("Invalid EP16 Dispatch initialization configuration");
                   const auto cores = pin_session_cores(session);
                   validate_ep16_dispatch(session, h, k, e, capacity, dtype == "float8_e4m3fn", smooth_int8, cores);
                   // EP16 URMA+RDMA+MEM Dispatch uses unbiased symmetric offsets across all three transports.
                   auto* local = static_cast<uint8_t*>(session.workspace());
                   auto stream = reinterpret_cast<aclrtStream>(stream_address);
                   py::gil_scoped_release release;
                   // Reinitialize all three banks when the token layout changes.
                   session.invalidate_dispatch_controls();
                   const auto npu_stream = c10_npu::getStreamFromExternal(
                       stream, c10_npu::getCurrentNPUStream().device_index());
                   const c10_npu::NPUStreamGuard stream_guard(npu_stream);
                   auto phases = at_npu::native::from_blob(
                       local + deep_ep::kEp16PhaseOffset,
                       {int64_t(cores) * deep_ep::kEp16PhaseStride / int64_t(sizeof(uint32_t))}, [](void*) {},
                       at::TensorOptions().dtype(at::kInt), npu_stream.device());
                   phases.as_strided({int64_t(cores), 1},
                                     {int64_t(deep_ep::kEp16PhaseStride / sizeof(uint32_t)), 1})
                       .zero_();
                   const auto mode = smooth_int8 ? deep_ep::layout::InputMode::SharedSmoothInt8
                                                 : deep_ep::layout::InputMode::Fp8;
                   const deep_ep::layout::TokenLayout<> token_layout(h, mode);
                   const int64_t slot_words = token_layout.get_gm_stride() / sizeof(uint32_t);
                   const int64_t first_probe_word = token_layout.get_probe_offset(0U) / sizeof(uint32_t);
                   const int64_t rdma_flag_word = token_layout.rdma_flag_offset / sizeof(uint32_t);
                   auto seed = [&](uint64_t offset, int64_t slots, bool seed_rdma_flag) {
                       auto storage = at_npu::native::from_blob(
                           local + offset, {slots * slot_words}, [](void*) {},
                           at::TensorOptions().dtype(at::kInt), npu_stream.device());
                       storage.as_strided({slots, int64_t(token_layout.payload_probes), 8},
                                          {slot_words, 512 / sizeof(uint32_t), 1}, first_probe_word)
                           .fill_(int64_t(deep_ep::kEp16TokenSentinel));
                       if (seed_rdma_flag) {
                           storage.as_strided({slots, 8}, {slot_words, 1}, rdma_flag_word)
                               .fill_(int64_t(deep_ep::kEp16TokenSentinel));
                       }
                   };
                   for (uint32_t bank = 0U; bank < deep_ep::kEp16DispatchBanks; ++bank) {
                       const deep_ep::layout::DispatchGMLayout layout(bank);
                       // Session owns separate fixed recv and mirror reservations.
                       seed(layout.recv, int64_t(session.world()) * capacity, true);
                       seed(layout.mirror, capacity, false);
                       // Zero epoch-gated bitmap_recv and stage_done controls so epoch=1 never sees stale flags.
                       auto epoch_ctrls = at_npu::native::from_blob(
                           local + layout.bitmap_recv,
                           {int64_t((layout.count_recv - layout.bitmap_recv) / sizeof(uint32_t))}, [](void*) {},
                           at::TensorOptions().dtype(at::kInt), npu_stream.device());
                       epoch_ctrls.zero_();
                       const int64_t count_frames = deep_ep::kEp16CountFramesTotal;
                       const int64_t frames = count_frames + int64_t(deep_ep::kPlanAreaBytes / 512U);
                       auto controls = at_npu::native::from_blob(
                           local + layout.count_recv, {frames * 128}, [](void*) {},
                           at::TensorOptions().dtype(at::kInt), npu_stream.device());
                       // Clear CountFrame bodies (card_bitmap, card_tokens, num_tokens) before seeding probes.
                       controls.narrow(0, 0, count_frames * 128).zero_();
                       controls.as_strided({frames, 8}, {128, 1})
                           .fill_(int64_t(deep_ep::kEp16TokenSentinel));
                   }
                   // External streams do not support NPUStream::synchronize.
                   // Drain Torch's task queues and device work before acknowledging
                   // initialization to the other ranks.
                   c10_npu::device_synchronize();
               });
    module.def("dispatch_low_latency", [](Session& session, py::dict tensors, int b, int h, int k, int e, int rows,
                                          int capacity, const std::string& dtype, py::object smooth,
                                          uintptr_t stream_address) {
        if (session.combine_only()) throw std::invalid_argument("LL requires a dense-channel Session");
        check_dispatch_dtype(dtype);
        // DeepEP-Ascend carries no dtype enum: FP8 is exactly "scales present".
        // Smooth quantization is a separate optional tensor, never inferred from
        // scales, and only consumes BF16 input.
        const bool fp8 = dtype == "float8_e4m3fn";
        const bool smooth_int8 = !smooth.is_none();
        if (smooth_int8 && dtype != "bfloat16") {
            throw std::invalid_argument("Smooth INT8 dispatch requires BF16 input");
        }
        if (smooth_int8 && fp8) throw std::invalid_argument("Smooth INT8 cannot reuse prequantized FP8 input");
        const uint32_t cores = pin_session_cores(session);
        const auto mode = smooth_int8 ? deep_ep::EpServerDedupInputMode::SmoothInt8
                                      : (fp8 ? deep_ep::EpServerDedupInputMode::PrequantizedFp8Packs
                                             : deep_ep::EpServerDedupInputMode::Plain16);
        const auto plan = deep_ep::get_dispatch_buffer_size(uint32_t(session.world()), uint32_t(capacity), uint32_t(h),
                                                            uint32_t(k), uint32_t(e), mode, cores);
        const uint32_t group = deep_ep::LlGroupForWorld(uint32_t(session.world()));
        const int64_t c = plan.capacityRows;
        if (!stream_address || rows < c || b < 0 || (b == 0 && !(session.ll_rdma() && session.world() == 16)) || b > int(capacity) ||
            session.capacity() != deep_ep::kEpServerDedupPeerBytes) {
            throw std::invalid_argument("Invalid LL token count, output capacity, workspace or stream");
        }
        auto get = [&](const char* name, Shape shape, const char* type) { return tensor(tensors[name], shape, type); };
        const bool dedup = deep_ep::EpServerDedupEnabled(uint32_t(capacity), uint32_t(session.world()),
                                                        session.ll_rdma());
        // PUT Combine stores the FIRST_HOP inbox base in one 32-bit header word
        // and publishes base + member as an int32 destination_index row. Reject
        // launches whose largest slot cannot be represented.
        const bool ep16 = session.ll_rdma() && session.world() == 16;
        if (!ep16 && dedup && uint64_t(session.world()) * uint64_t(b) * uint64_t(k) > uint64_t(INT32_MAX) + 1U)
            throw std::invalid_argument("LL PUT inbox slots exceed int32 metadata");

        void* comm_args = get("comm_args", {sizeof(deep_ep::comm::CommArgs)}, "uint8");
        void* peer_ptrs = static_cast<uint8_t*>(comm_args) + offsetof(deep_ep::comm::CommArgs, peerMems);
        void* x = get("input", {b, h}, dtype.c_str());
        void* expert_ids = get("indices", {b, k}, "int32");
        void* expert_scales = get("weights", {b, k}, "float32");
        void* expand_x_out = get("output", {rows, h}, smooth_int8 ? "int8" : dtype.c_str());
        // Both formats occupy four bytes per 128 hidden elements. The kernel
        // transports opaque bytes: FP32 per-128 or packed E8M0 per-32.
        const char* scale_dtype = "int32";
        if (fp8) {
            auto torch = py::module_::import("torch");
            if (tensors["scales"].attr("dtype").is(torch.attr("float32"))) {
                scale_dtype = "float32";
            }
        }
        void* dynamic_scales_out = smooth_int8
                                       ? get("output_scales", {rows, 1}, "float32")
                                       : (fp8 ? get("output_scales", {rows, (h + 127) / 128}, scale_dtype) : nullptr);
        void* expert_token_nums_out = get("expert_recv_counts", {e / session.world()}, "int64");
        void* send_counts_out = get("send_counts", {e}, "int32");
        void* token_type_out = ep16 ? nullptr : get("token_type", {c}, "int32");
        void* destination_index_out = get("destination_index", {c, 3}, "int32");
        void* relay_read_index_out = ep16 ? get("pair8_plan", {2, capacity, 16}, "int32") : get("relay_read_index", {c, k, 2}, "int32");
        // Per-rank send metadata is sized by the admitted capacity M, while the
        // kernel only fills the first B rows.
        void* num_tokens_per_rank_out = ep16 ? get("num_tokens_per_rank", {16}, "int32") : nullptr;
        void* source_mask_out =
            ep16 ? num_tokens_per_rank_out : get("source_mask", {capacity}, "int32");
        void* source_weights_out = ep16 ? nullptr : get("source_weights", {capacity, k}, "float32");
        // Shared FP32 [1,H] coefficients occupy BF16's unused input-scales slot.
        // Revalidate native calls that bypass Python admission.
        void* smooth_ptr = nullptr;
        if (smooth_int8) {
            auto torch = py::module_::import("torch");
            if (!torch.attr("is_tensor")(smooth).cast<bool>())
                throw std::invalid_argument("Smooth INT8 dispatch requires a tensor smooth table");
            auto obj = py::reinterpret_borrow<py::object>(smooth);
            const auto shape = obj.attr("shape").cast<Shape>();
            if (shape != Shape{1, h})
                throw std::invalid_argument("Smooth INT8 dispatch requires a [1, H] FP32 table");
            if (!obj.attr("is_contiguous")().cast<bool>() || !obj.attr("dtype").is(torch.attr("float32")))
                throw std::invalid_argument("Smooth INT8 dispatch requires a contiguous FP32 table");
            if (obj.attr("device").attr("type").cast<std::string>() != "npu" ||
                !obj.attr("device").attr("__eq__")(tensors["input"].attr("device")).cast<bool>())
                throw std::invalid_argument("Smooth INT8 dispatch requires the table on the input NPU");
            smooth_ptr = reinterpret_cast<uint8_t*>(obj.attr("data_ptr")().cast<uintptr_t>());
        }
        void* input_scales =
            smooth_int8 ? smooth_ptr : (fp8 ? get("scales", {b, (h + 127) / 128}, scale_dtype) : nullptr);
        void* profile_out = reference_profile(tensors, cores);
        if (smooth_int8 && !ep16)
            throw std::invalid_argument("Shared Smooth INT8 requires EP16 Group4");
        if (ep16) {
            if (profile_out != nullptr)
                throw std::invalid_argument("EP16 Dispatch does not support reference-profile capture");
            validate_ep16_dispatch(session, h, k, e, capacity, fp8, smooth_int8, cores);
        }
        void* rdma_remote_base = session.ll_rdma() ? session.workspace() : nullptr;
        void* rdma_stage_base = session.ll_rdma() ? session.ll_rdma_stage() : nullptr;
        session.workspace();  // Validate the owning context before launch.
        py::gil_scoped_release release;
        session.invalidate_dispatch_controls();
        deep_ep::launch_dispatch(x, expert_ids, expert_scales, expand_x_out, dynamic_scales_out, expert_token_nums_out,
                                 send_counts_out, token_type_out, destination_index_out, relay_read_index_out,
                                 source_mask_out, source_weights_out, input_scales, peer_ptrs, rdma_remote_base,
                                 rdma_stage_base, profile_out, session.rank(), b, deep_ep::kNumRanksPerHost,
                                 session.ll_rdma() ? int(deep_ep::rdma::kBackend) : 0,
                                 session.ll_rdma() ? int(session.ll_rdma_qps()) : 0, int64_t(session.capacity()),
                                 session.world(), capacity, fp8 ? h : h * 2, k, e, int(cores),
                                 int(deep_ep::jit_num_ubuf_bytes_per_vec_core()), int(group), fp8, smooth_int8, dedup,
                                 session.ll_rdma(), reinterpret_cast<void*>(stream_address));
    });
    module.def("combine_low_latency", [](Session& session, py::dict tensors, int b, int h, int k, int e, int capacity,
                                         const std::string& dtype, uintptr_t stream_address) {
        if (session.combine_only()) throw std::invalid_argument("LL requires a dense-channel Session");
        ubx::PutLaunchPlan put_plan{};
        const bool pair8 = session.ll_rdma() && session.world() == 16;
        const int pitch = pair8 ? capacity : b;
        if (!stream_address || session.capacity() != deep_ep::kEpServerDedupPeerBytes ||
            (dtype != "bfloat16" && dtype != "float16") || b < 0 || (!pair8 && !b) || capacity < b) {
            throw std::invalid_argument("Invalid LL combine dtype, shape, workspace or stream");
        }
        const auto input_shape = tensors["input"].attr("shape").cast<Shape>();
        if (input_shape.size() != 2 || input_shape[0] < 0 || input_shape[1] != h) {
            throw std::invalid_argument("LL combine input must have shape [rows, H]");
        }
        uint32_t cores = 0;
        uint32_t ub_bytes = 0;
        if (session.ll_rdma()) {
            cores = pin_session_cores(session);
            ub_bytes = device_combine_ub_bytes();
            put_plan =
                ubx::v2_plan(session.world(), pitch, h, k, e, cores, deep_ep::kNumRanksPerHost, ub_bytes, input_shape[0]);
        } else {
            CombineDedup::Layout plan{};
            if (!CombineDedup::BuildLayout(session.world(), b, h, k, e, plan, query_ll_core_config().active))
                throw std::invalid_argument("Invalid LL combine shape");
        }
        // Row metadata was sized by the Dispatch capacity M, while the kernel
        // still works row-by-row over the actual B tokens.
        const uint64_t world = uint64_t(session.world());
        const uint64_t perRankExperts = uint64_t(e) / world;
        const int64_t c =
            int64_t(world * uint64_t(capacity) * (uint64_t(k) < perRankExperts ? uint64_t(k) : perRankExperts));
        int32_t device = -1;
        if (session.ll_rdma() && aclrtGetDevice(&device) != 0)
            throw std::runtime_error("LL Combine requires a current NPU");
        auto get = [&](const char* name, Shape shape, const char* type) {
            auto value = py::reinterpret_borrow<py::object>(tensors[name]);
            auto* pointer = tensor(value, shape, type);
            if (session.ll_rdma() && (value.attr("device").attr("type").cast<std::string>() != "npu" ||
                                      value.attr("device").attr("index").cast<int>() != device))
                throw std::invalid_argument("LL Combine tensors must be on the current NPU");
            return pointer;
        };
        deepep::EpServerDedupCombineKernelArgs args{};
        args.commArgs = get("comm_args", {sizeof(deep_ep::CommArgs)}, "uint8");
        // Python validates rows against the dispatch handle. The device selects
        // rows below the actual receive count; C_B sizes metadata, not expert storage.
        args.expertOut = get("input", input_shape, dtype.c_str());
        args.destinationIndex = get("destination_index", {c, 3}, "int32");
        args.sendCounts = get("send_counts", {e}, "int32");
        args.yOut = get("output", {b, h}, dtype.c_str());
        uint8_t* lengths = nullptr;
        if (pair8) {
            args.relayReadIndex = get("pair8_plan", {2, capacity, 16}, "int32");
            lengths = get("num_tokens_per_rank", {16}, "int32");
        } else {
            args.expertScales = get("source_weights", {capacity, k}, "float32");
            args.tokenType = get("token_type", {c}, "int32");
            args.relayReadIndex = get("relay_read_index", {c, k, 2}, "int32");
            args.sourceMask = get("source_mask", {capacity}, "int32");
            args.tilingData = get("tiling", {sizeof(CombineDedup::EpServerDedupCombineTilingData)}, "uint8");
        }
        session.workspace();
        py::gil_scoped_release release;
        session.invalidate_dispatch_controls();
        if (session.ll_rdma()) {
            deep_ep::launch_combine_put(
                reinterpret_cast<void*>(stream_address), cores, session.world(), b, ub_bytes, h, k, e,
                dtype == "bfloat16", put_plan, args.commArgs, args.expertOut, args.destinationIndex, args.sendCounts, args.expertScales,
                args.tokenType, args.relayReadIndex, args.sourceMask, args.yOut, args.tilingData, pitch, lengths);
        } else {
            combine_server_dedup_kernel_do(reinterpret_cast<void*>(stream_address), &args);
        }
    });
}
}  // namespace deepep
