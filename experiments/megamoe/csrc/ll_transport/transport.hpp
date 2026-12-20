// EP64 low-latency host transport for DeepEP.
// Adapted from DeepGEMM-Ascend-public 2b14c07, csrc/apis/mega_moe.hpp.
// Copyright (c) 2026 DeepSeek. MIT license, see LICENSE.
#pragma once

#include <c10/core/DeviceGuard.h>
#include <torch/extension.h>
#include <pybind11/stl.h>
#include "channels.hpp"

namespace deepep::megamoe {

// All ranks in the HCCL process group construct a transport in the same order.
// The caller initializes both Combine banks and barriers before first use.
// Keep this owner alive for graph replay and release before process group teardown.
class LlTransport {
    struct Resources {
        std::shared_ptr<ll::Window> window;
        ll::CtpChannels ctp;
        torch::Tensor offsets;
        torch::Tensor rows;
    };

    // Views of buffer keep the registration leased, even if Python has already
    // discarded the transport object. Never free a queue while kernels use it.
    static void retire(Resources* resources) noexcept
    {
        try {
            const c10::DeviceGuard guard(resources->offsets.device());
            if (aclrtSynchronizeDevice() != ACL_SUCCESS) {
                TORCH_WARN("EP64 LL device drain failed, retaining the active window and queues");
                return;
            }
            delete resources;
        } catch (...) {
            // Device teardown has already begun. Do not recycle this window.
        }
    }

    uint64_t channels_ = 0;

public:
    const uint32_t rank;
    torch::Tensor buffer;
    torch::Tensor offsets;
    torch::Tensor rows;

    LlTransport(const std::string& group_name, uint32_t rank, uint64_t num_bytes,
                const std::vector<uint32_t>& rank_hosts)
        : rank(rank)
    {
        ll::validate_hosts(rank_hosts);
        auto window = ll::Window::acquire(group_name, rank, num_bytes);
        const auto options = torch::TensorOptions().device(c10::DeviceType::PrivateUse1, window->device);
        offsets = torch::empty({ll::kRanks}, options.dtype(torch::kInt64));
        TORCH_CHECK(aclrtMemcpy(offsets.data_ptr(), sizeof(window->offsets), window->offsets.data(),
                                sizeof(window->offsets), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
                    "EP64 LL peer displacement upload failed");
        rows = torch::empty({ll::kOwners}, options.dtype(torch::kInt32));
        auto resources = std::make_unique<Resources>();
        resources->window = window;
        resources->offsets = offsets;
        resources->rows = rows;
        resources->ctp.connect(*window, rank_hosts);
        channels_ = resources->ctp.address();
        auto owner = std::shared_ptr<Resources>(resources.release(), &LlTransport::retire);
        buffer = torch::from_blob(window->base, {static_cast<int64_t>(num_bytes)},
                                  [owner](void*) {}, options.dtype(torch::kUInt8));
    }

    uint64_t channels() const noexcept { return channels_; }
};

inline void bind_ll_transport(pybind11::module_& module)
{
    namespace py = pybind11;
    py::class_<LlTransport>(module, "LlTransport")
        .def(py::init<const std::string&, uint32_t, uint64_t, const std::vector<uint32_t>&>(),
             py::arg("group_name"), py::arg("rank"), py::arg("num_bytes"), py::arg("rank_hosts"))
        .def_readonly("rank", &LlTransport::rank)
        .def_readonly("buffer", &LlTransport::buffer)
        .def_readonly("offsets", &LlTransport::offsets)
        .def_readonly("rows", &LlTransport::rows);
}

}  // namespace deepep::megamoe
