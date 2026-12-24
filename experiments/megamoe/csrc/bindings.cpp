// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include <torch/extension.h>
#include "plan.hpp"
#include "plan_urma.hpp"
#include "jit/mega_moe_jit.hpp"
#include "shmem.h"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/quantized/common/mega_moe_constants.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_C, module)
{
    module.attr("api_protocol") = 9;
    module.attr("quantized_enabled") = true;
    module.attr("jit_enabled") = true;
    module.def("init_megamoe_jit", &deepep::megamoe::init_mega_moe_jit, py::arg("package_root"),
               py::arg("ascend_home") = "");
    using deepep::megamoe::Plan;
    module.attr("small_batch_max_tokens") = MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS;
    module.attr("paired_gate_up_max_tokens") = MegaMoeOptimizedImpl::W4A8_PAIRED_GATE_UP_MAX_TOKENS;
    module.def("urma_shape_supported", &deepep::megamoe::urma_shape_supported, py::arg("world"),
               py::arg("local_experts"), py::arg("max_tokens"), py::arg("topk"), py::arg("hidden"),
               py::arg("intermediate"), py::arg("is_a8w4"), py::arg("shared_experts"));
    module.def("buffer_size", &deepep::megamoe::buffer_size, py::arg("world"), py::arg("experts"), py::arg("tokens"),
               py::arg("topk"), py::arg("hidden"), py::arg("require_optimized") = false, py::arg("backend") = "mte",
               py::arg("route_weight_before_quant") = false);
    module.def("max_workspace_bytes", &deepep::megamoe::max_workspace_bytes, py::arg("hidden"), py::arg("intermediate"),
               py::arg("topk"), py::arg("experts"), py::arg("world"), py::arg("max_tokens"), py::arg("is_a8w4"),
               py::arg("shared_experts"), py::arg("ranks_per_node"), py::arg("route_weight_before_quant") = false,
               py::arg("variable_token_counts") = false, py::arg("include_urma") = false,
               py::arg("shared_intermediate") = 0, py::arg("include_mte") = true);
    module.def("allocate_timer", &deepep::megamoe::allocate_timer, py::arg("example"), py::arg("backend") = "mte");
    module.def("_inference_max_recv_tokens", &deepep::megamoe::InferenceMaxRecvTokens);
    py::class_<Plan>(module, "Plan")
        .def(py::init<torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t, uint64_t,
                      uint64_t, int64_t, int64_t, bool, bool, c10::optional<torch::Tensor>, const std::string&,
                      c10::optional<torch::Tensor>, int64_t, bool>(),
             py::arg("example"), py::arg("intermediate"), py::arg("topk"), py::arg("experts"), py::arg("world"),
             py::arg("max_tokens"), py::arg("is_a8w4"), py::arg("shared_experts"), py::arg("ranks_per_node"),
             py::arg("ffts"), py::arg("symmetric_address"), py::arg("symmetric_bytes"), py::arg("local_rank") = -1,
             py::arg("route_weight_before_quant") = false, py::arg("variable_token_counts") = false,
             py::arg("workspace_hint") = py::none(), py::arg("backend") = "mte", py::arg("context_hint") = py::none(),
             py::arg("shared_intermediate") = 0, py::arg("packed_fp4") = false)
        .def("forward", &Plan::forward, py::arg("x"), py::arg("x_scales"), py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("weight1"), py::arg("weight2"), py::arg("weight_scales1"), py::arg("weight_scales2"),
             py::arg("timer"), py::arg("shared_weight1"), py::arg("shared_weight2"), py::arg("shared_weight_scales1"),
             py::arg("shared_weight_scales2"), py::arg("out"), py::arg("use_optimized") = false,
             py::arg("activation_clamp") = py::none(), py::arg("routed_table") = py::none(),
             py::arg("shared_table") = py::none(), py::arg("shared_is_nz") = false,
             py::arg("routed_x") = py::none(), py::arg("routed_sf") = py::none())
        .def("warmup_jit", &Plan::warmup_jit, py::arg("shared_mode") = 0)
        .def("release_urma_channels", &Plan::release_urma_channels)
        .def("enable_compute_replay", &Plan::enable_compute_replay)
        .def("disable_compute_replay", &Plan::disable_compute_replay)
        .def_property_readonly("compute_replay_enabled", &Plan::compute_replay_enabled)
        .def("prepare_local_compute", &Plan::prepare_local_compute, py::arg("data"), py::arg("scales"),
             py::arg("counts"))
        .def("local_compute_output", &Plan::local_compute_output)
        .def_property_readonly("optimized_available", &Plan::optimized_available)
        .def_property_readonly("workspace_bytes", &Plan::workspace_bytes)
        .def_property_readonly("workspace_tensor", &Plan::workspace_tensor)
        .def_property_readonly("context_tensor", &Plan::context_tensor)
        .def_property_readonly("uses_direct_urma", &Plan::uses_direct_urma)
        .def_property_readonly("backend_name", &Plan::backend_name)
        .def_property_readonly("last_launched_backend", &Plan::last_launched_backend);
    module.attr("bf16_enabled") = true;
    module.def("bf16_buffer_size", &deepep::megamoe::bf16::buffer_size, py::arg("max_tokens"), py::arg("hidden"),
               py::arg("intermediate"), py::arg("topk"), py::arg("world"), py::arg("local_experts"),
               py::arg("max_recv"), py::arg("need_grad") = true);
    using deepep::megamoe::bf16::BackwardResult;
    using deepep::megamoe::bf16::BF16Plan;
    using deepep::megamoe::bf16::ForwardResult;
    py::class_<ForwardResult>(module, "ForwardResult")
        .def_readonly("y", &ForwardResult::y)
        .def_readonly("counts", &ForwardResult::counts)
        .def_readonly("saved_state", &ForwardResult::saved_state)
        .def_readonly("dispatch_output", &ForwardResult::dispatch_output)
        .def_readonly("timer", &ForwardResult::timer);
    py::class_<BackwardResult>(module, "BackwardResult")
        .def_readonly("dx", &BackwardResult::dx)
        .def_readonly("dtopk_weights", &BackwardResult::dtopk_weights)
        .def_readonly("dw1", &BackwardResult::dw1)
        .def_readonly("dw2", &BackwardResult::dw2)
        .def_readonly("timer", &BackwardResult::timer);
    py::class_<BF16Plan>(module, "BF16Plan")
        .def(py::init<uintptr_t, int64_t, int, int, torch::Tensor, bool, int>(), py::arg("address"), py::arg("bytes"),
             py::arg("rank"), py::arg("world_size"), py::arg("like"), py::arg("weight_before_gmm2"),
             py::arg("ranks_per_node") = 0)
        .def("prepare", &BF16Plan::prepare)
        .def_property_readonly("workspace_bytes", &BF16Plan::workspace_bytes)
        .def("forward", &BF16Plan::forward, py::arg("out"), py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("weight1"), py::arg("weight2"), py::arg("max_recv_tokens"), py::arg("activation_beta1"),
             py::arg("save_gmm1_output"), py::arg("capture_timer"), py::arg("save_dispatched_x") = true,
             py::arg("activation") = "swiglu", py::arg("activation_beta2") = 0.0)
        .def("backward", &BF16Plan::backward, py::arg("grad_y"), py::arg("topk_weights"), py::arg("weight1"),
             py::arg("weight2"), py::arg("counts"), py::arg("saved_state"), py::arg("dispatch_output"),
             py::arg("max_recv_tokens"), py::arg("activation_beta1"), py::arg("save_gmm1_output"),
             py::arg("capture_timer"), py::arg("activation") = "swiglu", py::arg("activation_beta2") = 0.0)
        .def("close", &BF16Plan::close);
    module.def("ffts_config", [] { return shmemx_get_ffts_config(); });
    module.attr("timer_numel") = AscendTimer::TOTAL_BUFFER_SIZE;
#ifdef DEEPEP_MEGAMOE_TIMER
    module.attr("timer_enabled") = true;
#else
    module.attr("timer_enabled") = false;
#endif
}
