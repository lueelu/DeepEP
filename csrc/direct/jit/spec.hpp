#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "common/platform.h"

namespace ascend_deepep::direct_jit {

enum class Transport { Mte, Udma };

struct Descriptor {
    Transport transport;
    const char* source_path;  // Relative to the separately installed jit/direct include root.
    const char* symbol;
    uint32_t ub_bytes;
};

inline constexpr std::array<Descriptor, 2> descriptors{{
    {Transport::Mte, "kernels/dispatch/dispatch.cpp", "direct_dispatch_kernel", platform::kKernelUbBytes},
    {Transport::Udma, "kernels/dispatch/dispatch_udma.cpp", "direct_dispatch_udma_kernel", platform::kKernelUbBytes},
}};

inline const Descriptor& descriptor(Transport transport)
{
    for (const auto& item : descriptors)
        if (item.transport == transport) return item;
    throw std::invalid_argument("Invalid Direct Dispatch transport");
}

inline Transport parse_transport(std::string_view value)
{
    if (value == "mte") return Transport::Mte;
    if (value == "udma") return Transport::Udma;
    throw std::invalid_argument("Direct JIT transport must be mte or udma");
}

inline std::string source(const Descriptor& item)
{
    return std::string("#include <") + item.source_path + ">\n";
}

}  // namespace ascend_deepep::direct_jit
