// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include_next "shmem.h"

#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
#if defined(USE_SIMT) && !__has_include_next("device_simt/shmem_device_simt_instance.h")
namespace simt {
__simt_callee__ inline void aclshmemx_instance_ctx_set(uint32_t) {}
}  // namespace simt
#endif

// SDKs with explicit MR address contexts take a fifth argument. These raw SQE
// callers supply a final peer address, including for published output tensors.
#if defined(shmemx_abort) || !__has_include_next("device_simt/shmem_device_simt_instance.h")
template <typename T, aclshmemi_udma_opcode_t OP_CODE, typename SQE_PTR = __gm__ aclshmemi_sqe_ctx_t*,
          const aclshmemx_udma_op_config_t& CONFIG = ACLSHMEMX_UDMA_OP_CONFIG_DEFAULT>
ACLSHMEM_DEVICE void aclshmemi_udma_fill_sqe_base_ctx(SQE_PTR sqe_ctx, __gm__ uint8_t* remote_addr,
                                                      __gm__ aclshmemi_ubmem_info_t* remote_mem_info, uint32_t cur_head)
{
    const aclshmemi_udma_addr_ctx_t addr_ctx{reinterpret_cast<uint64_t>(remote_addr),
                                             reinterpret_cast<uint64_t>(remote_addr)};
    aclshmemi_udma_fill_sqe_base_ctx<T, OP_CODE, SQE_PTR, CONFIG>(sqe_ctx, remote_addr, remote_mem_info, cur_head,
                                                                  addr_ctx);
}

ACLSHMEM_DEVICE void aclshmemi_udma_copy_wqe_from_ub(__gm__ uint8_t* dst_gm, AscendC::LocalTensor<uint8_t>& ub_local,
                                                     uint32_t copy_len, uint32_t sync_id)
{
    aclshmemi_udma_copy_wqe_from_ub_async(dst_gm, ub_local, copy_len, sync_id);
    aclshmemi_udma_wait_wqe_copy_from_ub(sync_id);
}
#endif

// P2P-mapped addresses are for MTE loads/stores. The UDMA SQE needs the
// address in the peer's registered MR, which may have a different VA.
ACLSHMEM_DEVICE __gm__ uint8_t* deepep_udma_peer_address(__gm__ void* symmetric_ptr, uint32_t peer,
                                                         __gm__ aclshmemi_ubmem_info_t* memory)
{
#ifdef shmemx_abort
    return aclshmemi_remote_mr_addr(symmetric_ptr, aclshmemi_get_state()->heap_base, memory->addr);
#else
    return static_cast<__gm__ uint8_t*>(aclshmem_ptr(symmetric_ptr, peer));
#endif
}
#endif
