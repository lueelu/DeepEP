// Host regression for RoceProgressReady with the pinned SDK's CQ-only doorbell.
#include <cassert>
#include <cstdint>
#include <cstring>

#define __aicore__
#define __gm__
#define __ubuf__
#define __CCE_KT_TEST__
#define ACLSHMEMI_RDMA_K_BACKEND_HNS_1825
namespace AscendC {
enum class TPosition { VECOUT };
enum class HardEvent { MTE2_S };
template<class T> struct LocalTensor { struct { uint8_t logicPos; uintptr_t bufferAddr; unsigned dataLen; } address_; };
template<class T> struct GlobalTensor { T* data; void SetGlobalBuffer(T* p) { data = p; } };
struct DataCopyExtParams { unsigned blocks, bytes, srcStride, dstStride, pad; };
template<class T> struct DataCopyPadExtParams { bool pad; unsigned left, right, value; };
template<class T> void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams copy, DataCopyPadExtParams<T>)
{ std::memcpy(reinterpret_cast<void*>(dst.address_.bufferAddr), src.data, copy.bytes); }
}
struct aclshmemi_hns_1825_cqe_t { uint32_t op_sr_wqebb; uint16_t wqe_counter; bool owner; };
struct aclshmemi_rdma_cq_ctx { uint32_t* tail_addr; uintptr_t buf_addr; uint32_t depth, cqe_size; };
struct aclshmemi_rdma_sq_ctx { uint32_t *head_addr, *tail_addr; };
struct aclshmemi_rdma_info { uint32_t qp_num; uintptr_t scq_ptr, sq_ptr; };
enum class aclshmemi_rdma_backend_t { HNS_1825 };
alignas(64) uint8_t ring[64][64]{}, scratch[256]{};
uint32_t cqTail, sqTail, head, dumps, acks, writes;
aclshmemi_rdma_cq_ctx cq{&cqTail, reinterpret_cast<uintptr_t>(ring), 64, 0};
aclshmemi_rdma_sq_ctx sq{&head, &sqTail};
aclshmemi_rdma_info info{1, reinterpret_cast<uintptr_t>(&cq), reinterpret_cast<uintptr_t>(&sq)};
auto aclshmemi_qp_info_fetch() { return &info; }
uint32_t aclshmemi_hns_1825_read_u32_gm(uint32_t* p) { return *p; }
void aclshmemi_hns_1825_write_u32_gm(uint32_t* p, uint32_t v) { ++writes; *p = v; }
void dcci_cachelines(void*, size_t) {}
template<AscendC::HardEvent> void aclshmemi_hns_1825_sync_func(unsigned) {}
bool aclshmemi_roce_hns_1825_check_cqe_owner(const aclshmemi_hns_1825_cqe_t* e, unsigned tail, unsigned depth)
{ return e->owner == bool(tail & depth); }
void aclshmemi_roce_hns_1825_dump_cqe(const aclshmemi_hns_1825_cqe_t* e)
{ assert((e->op_sr_wqebb >> 27) == 30); ++dumps; }
template<aclshmemi_rdma_backend_t, class... T> void aclshmemi_roce_ring_cq_doorbell(unsigned, unsigned, unsigned tail, T...)
{ ++acks; cqTail = tail; std::memset(scratch, 0, 64); }
[[noreturn]] void trap() { throw 1; }
#include "csrc_ep32/kernels/mega_moe/common/mega_moe_roce_progress.hpp"

void put(unsigned pos, unsigned wqe, unsigned opcode = 0, bool stale = false)
{
    aclshmemi_hns_1825_cqe_t e{opcode << 27, static_cast<uint16_t>(wqe), bool(pos & cq.depth) != stale};
    std::memcpy(ring[pos % cq.depth], &e, sizeof(e));
}
unsigned poll() { return MegaMoeImpl::RoceProgressReady(0, 0, scratch, 0); }
int main()
{
    sqTail = cqTail = 565; head = 568;
    for (unsigned i = 565; i < head; ++i) put(i, i);
    assert(poll() == 3 && sqTail == head && cqTail == 568 && writes == 1 && acks == 1);
    assert(poll() == 0 && acks == 1);
    sqTail = 65534; head = 65538;
    put(568, 65535); put(569, 1, 0, true);
    assert(poll() == 1 && sqTail == 65536 && cqTail == 569);
    put(569, 1, 31); assert(poll() == 0 && sqTail == 65536 && cqTail == 569);
    put(569, 1); assert(poll() == 1 && sqTail == head && cqTail == 570);
    sqTail = cqTail = 0; head = 33;
    for (unsigned i = 0; i < head; ++i) put(i, i);
    assert(poll() == 32 && sqTail == 32 && cqTail == 32);
    assert(poll() == 1 && sqTail == 33 && cqTail == 33);
    sqTail = cqTail = 0; head = 2; put(0, 0); put(1, 1, 30);
    const auto before = writes;
    try { poll(); return 1; } catch (int) {}
    assert(dumps == 1 && cqTail == 2 && sqTail == 0 && writes == before);
}
