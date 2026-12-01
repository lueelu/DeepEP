#include "kernels/common/fault_trace.h"
#include "shmem.h"

#include "common/launch.h"

extern "C" [[bisheng::core_ratio(0, 1)]] __schedmode__(1) __global__ __aicore__ void cached_notify_combine_kernel(uint64_t ffts_addr, uint32_t instance_id, deepep::fault::Config config)
{
    aclshmemx_instance_ctx_set(instance_id);
    util_set_ffts_config(ffts_addr);
    deepep::fault::DeviceTrace fault(config);
    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::CollectiveEnter);
    aclshmemx_sync_vec_all();
    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::CollectiveReturned);
}

extern "C" ASCEND_DEEPEP_EXPORT void cached_notify_combine_kernel_do(
    uint32_t block_dim, void* stream, uint64_t ffts_addr, uint32_t instance_id)
{
    cached_notify_combine_kernel<<<block_dim, nullptr, stream>>>(ffts_addr, instance_id, {});
}

extern "C" ASCEND_DEEPEP_EXPORT void cached_notify_combine_trace_kernel_do(
    uint32_t block_dim, void* stream, uint64_t ffts_addr, uint32_t instance_id, deepep::fault::Config trace)
{
    cached_notify_combine_kernel<<<block_dim, nullptr, stream>>>(ffts_addr, instance_id, trace);
}
