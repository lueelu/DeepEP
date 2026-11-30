// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include "forward.hpp"
#include "csrc_ep32/forward.hpp"
#include "kernels/mega_moe_ep32/common/megamoe_combine_config.hpp"
#include "jit/mega_moe_jit.hpp"
#include "shmem.h"
#include "kernels/mega_moe_common/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe_common/common/mega_moe_constants.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_C, module)
{
    using deepep::megamoe::Plan;
    module.attr("api_protocol") = 11;
    module.attr("ep32_api_protocol") = 19;
    module.attr("source_sha256") = DEEPEP_MEGAMOE_SOURCE_SHA256;
    module.attr("ep32_sgid") = DEEPEP_EP32_SGID;
    module.attr("ep32_pi_on_chip") = DEEPEP_MEGAMOE_PI_ON_CHIP;
    module.def("_ep32_layout", &deepep::megamoe_ep32::layout);
    module.attr("combine_reduce_version") = deepep::megamoe_config::PROTOCOL;
    module.attr("combine_qps") = deepep::megamoe_config::COMBINE_QPS;
    module.attr("dispatch_qps") = deepep::megamoe_config::DISPATCH_QPS;
    module.attr("dispatch_workers") = deepep::megamoe_config::DISPATCH_WORKERS;
    module.attr("jit_enabled") = true;
    module.def("init_megamoe_jit", &deepep::megamoe::init_mega_moe_jit, py::arg("package_root"),
               py::arg("ascend_home") = "");
    module.attr("small_batch_max_tokens") = MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS;
    module.def("buffer_size", &deepep::megamoe::buffer_size, py::arg("world"), py::arg("experts"), py::arg("tokens"),
               py::arg("topk"), py::arg("hidden"), py::arg("backend") = "mte", py::arg("topk_weights_type") = 0);
    module.def("allocate_timer", &deepep::megamoe::allocate_timer, py::arg("example"), py::arg("backend") = "mte");
    py::class_<Plan>(module, "Plan")
        .def(py::init<torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t, uint64_t,
                      uint64_t, int64_t, const std::string&, int64_t, int64_t, uint32_t, Plan*>(),
             py::arg("example"), py::arg("intermediate"), py::arg("topk"), py::arg("experts"), py::arg("world"),
             py::arg("max_tokens"), py::arg("is_a8w4"), py::arg("shared_experts"), py::arg("ranks_per_node"),
             py::arg("ffts"), py::arg("symmetric_address"), py::arg("symmetric_bytes"), py::arg("backend") = "mte", py::arg("topk_weights_type") = 0,
             py::arg("private_offset") = 0, py::arg("domain") = 0, py::arg("base_plan") = nullptr)
        .def("forward", &Plan::forward, py::arg("x"), py::arg("x_scales"), py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("weight1"), py::arg("weight2"), py::arg("weight_scales1"), py::arg("weight_scales2"),
             py::arg("timer"), py::arg("shared_weight1"), py::arg("shared_weight2"), py::arg("shared_weight_scales1"),
             py::arg("shared_weight_scales2"), py::arg("out"), py::arg("generation") = 0, py::arg("activation_clamp") = std::numeric_limits<float>::max(),
             py::arg("routed_table") = py::none(), py::arg("shared_table") = py::none())
        .def_property_readonly("effective_wave", &Plan::effective_wave)
        .def_property_readonly("bf16_decode_active", [](const Plan& plan) { return plan.bf16_decode_active(); })
        .def_property_readonly("bf16_bs96_active", [](const Plan& plan) { return plan.bf16_decode_active(96); })
        .def_property_readonly("workspace_bytes", &Plan::workspace_bytes);
    module.def("ffts_config", [] { return shmemx_get_ffts_config(); });
    module.attr("timer_numel") = AscendTimer::TOTAL_BUFFER_SIZE;
#ifdef DEEPEP_MEGAMOE_TIMER
    module.attr("timer_enabled") = true;
#else
    module.attr("timer_enabled") = false;
#endif
}
