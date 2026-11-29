// Copyright (c) 2026, DeepEP contributors
#pragma once
#include <deep_ep/comm/rdma/hns_1825.hpp>
#include "device/gm2gm/engine/shmem_device_rdma.h"

#if !defined(ACLSHMEMI_RDMA_K_BACKEND_HNS_1825)
#error "DeepEP RDMA currently implements HNS_1825 only"
#endif

namespace deep_ep::rdma {
// Read-only bootstrap adapter. The pinned SHMEM device ABI does not export
// max_send_sge/max_send_wr: the caller must supply qualified provider limits,
// not infer them from SQ depth. This function does NOT claim or submit a QP.
// sgidIndex must match the source GID used by this QP's NIC/IP. It is not
// exported in the pinned device descriptor; never assume it is index 1.
__aicore__ inline Status ShmemQueueView(uint32_t peer, uint32_t qp,
        uint32_t maxSendSge, uint32_t maxSendWr, uint32_t sgidIndex, bool piOnChip, QueueView& view) {
    auto* state = aclshmemi_get_state();
    auto* info = aclshmemi_qp_info_fetch();
    if (!info || peer >= uint32_t(state->npes) || peer == uint32_t(aclshmemi_get_my_pe()) ||
        qp >= info->qp_num || sgidIndex > 127U) return Status::InvalidArgument;
    const uint64_t index = uint64_t(peer) * info->qp_num + qp;
    auto* sq = reinterpret_cast<__gm__ aclshmemi_rdma_sq_ctx*>(info->sq_ptr) + index;
    auto* cq = reinterpret_cast<__gm__ aclshmemi_rdma_cq_ctx*>(info->scq_ptr) + index;
    auto* mr = reinterpret_cast<__gm__ aclshmemi_rdma_mem_info*>(info->mem_ptr);
    auto* local = mr + aclshmemi_get_my_pe();
    auto* remote = mr + peer;
    view = {sq->buf_addr, cq->buf_addr, sq->head_addr, sq->tail_addr, cq->tail_addr,
            sq->db_addr, sq->db_sw_addr, cq->db_sw_addr,
            sq->depth, cq->depth, cq->cqe_size ? cq->cqe_size : 64U, sq->wqn,
            maxSendWr, maxSendSge, sq->mtu_shift, sq->db_cos, uint8_t(sgidIndex), piOnChip,
            // SHMEM's ordinary WRITE takes a local heap VA directly. Some
            // providers omit self addr/size in the peer MR table; the device
            // state's symmetric heap is the authoritative local VA/range.
            {reinterpret_cast<uint64_t>(state->heap_base), state->heap_size, local->lkey},
            {remote->addr, remote->size, remote->rkey}};
    return Status::Success;
}
} // namespace deep_ep::rdma
