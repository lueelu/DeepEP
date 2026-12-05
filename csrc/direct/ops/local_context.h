#pragma once

#include <algorithm>
#include <cstdint>
#include <torch/extension.h>
#include "tiling/platform/platform_ascendc.h"
#include "common/platform.h"

#if ASCEND_DEEPEP_ARCH == 2201
extern "C" int rtGetC2cCtrlAddr(uint64_t* config, uint32_t* len);
#endif

namespace ascend_deepep::ops {

// Local kernels need device capabilities, not a communication session. Resolve
// on every call rather than caching an address across devices/runtime resets.
inline int64_t ResolveLocalNumAiv(int64_t requested)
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

inline uint64_t LocalFftsAddr()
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

}  // namespace ascend_deepep::ops
