#include "common/launch.h"
#include "common/types.h"

// Distinct symbols prevent a JIT extension from binding AOT payload launchers
// (and vice versa) when loading a mismatched kernel library.
#ifdef DEEPEP_DISPATCH_AOT
extern "C" ASCEND_DEEPEP_EXPORT uint64_t direct_multi_instance_abi_5()
#else
extern "C" ASCEND_DEEPEP_EXPORT uint64_t direct_aot_dispatch_split_abi_5()
#endif
{
    return (uint64_t(sizeof(ascend_deepep::DispatchTilingData)) << 32) |
           uint64_t(sizeof(ascend_deepep::CombineTilingData));
}
