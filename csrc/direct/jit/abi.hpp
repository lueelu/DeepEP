#pragma once

#include <cstddef>
#include <string>
#include <type_traits>

#include "common/types.h"

namespace ascend_deepep::direct_jit {

// These assertions use the Host compiler's actual layout and are compiled by
// Bisheng with the installed Device sources. Python also verifies that the
// installed types header matches the SHA256 embedded in the native extension.
inline std::string abi_source()
{
    std::string result = "#include <common/types.h>\n";
    static_assert(std::is_standard_layout_v<DispatchTilingData> && std::is_trivially_copyable_v<DispatchTilingData>);
    result +=
        "static_assert(sizeof(ascend_deepep::DispatchTilingData) == " + std::to_string(sizeof(DispatchTilingData)) +
        ");\n";
    result +=
        "static_assert(alignof(ascend_deepep::DispatchTilingData) == " + std::to_string(alignof(DispatchTilingData)) +
        ");\n";
#define DEEPEP_DIRECT_ABI_FIELD(type, name, ...)                                                     \
    result += "static_assert(__builtin_offsetof(ascend_deepep::DispatchTilingData, " #name ") == " + \
              std::to_string(offsetof(DispatchTilingData, name)) + ");\n";
    DEEPEP_DIRECT_DISPATCH_FIELDS(DEEPEP_DIRECT_ABI_FIELD, DEEPEP_DIRECT_ABI_FIELD)
#undef DEEPEP_DIRECT_ABI_FIELD
    result += "static_assert(sizeof(ascend_deepep::topk_idx_t) == " + std::to_string(sizeof(topk_idx_t)) + ");\n";
    return result;
}

}  // namespace ascend_deepep::direct_jit
