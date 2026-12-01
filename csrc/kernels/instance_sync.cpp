#include "../direct/kernels/common/fault_trace.h"
#include "kernel_operator.h"
#include "shmem.h"

extern "C" [[bisheng::core_ratio(0, 1)]] __schedmode__(1) __global__ __aicore__
    void deepep_instance_sync_kernel(uint32_t instance_id, uint64_t ffts, bool wait_handle, deepep::fault::Config config)
{
    aclshmemx_instance_ctx_set(instance_id);
    AscendC::SetSyncBaseAddr(ffts);
    deepep::fault::DeviceTrace fault(config);
    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::CollectiveEnter);
    if (wait_handle)
        aclshmemi_handle(ACLSHMEM_TEAM_WORLD);
    else
        aclshmemx_sync_vec_all();
    fault.Record(DEEPEP_FAULT_SITE, deepep::fault::CollectiveReturned);
}

extern "C" __attribute__((visibility("default"))) void deepep_instance_sync_do(void* stream, uint32_t instance_id,
                                                                               uint64_t ffts, bool wait_handle)
{
    deepep_instance_sync_kernel<<<1, nullptr, stream>>>(instance_id, ffts, wait_handle, {});
}

extern "C" __attribute__((visibility("default"))) void deepep_instance_sync_traced_do(
    void* stream, uint32_t instance_id, uint64_t ffts, bool wait_handle, deepep::fault::Config config)
{
    deepep_instance_sync_kernel<<<1, nullptr, stream>>>(instance_id, ffts, wait_handle, config);
}
