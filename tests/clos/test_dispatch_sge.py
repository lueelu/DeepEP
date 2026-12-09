"""Decode the production dispatch WQEs and exercise SQ publication on a CPU ring."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.utils.cpp import cpp_functions


def test_dispatch_payload_sges(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("a C++17 compiler is required")
    direct = Path(__file__).resolve().parents[2] / "csrc/direct"
    sender = (direct / "kernels/dispatch/udma_dispatch_sender.h").read_text()
    shared = (direct / "kernels/common/udma_shared_sender.h").read_text()
    host = (direct / "ops/dispatch.cpp").read_text()
    harness = (
        r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include "common/dispatch_output.h"
#ifdef NDEBUG
#error "dispatch WQE checks require assertions"
#endif
using namespace ascend_deepep::udma;
#define __aicore__
#define __simt_vf__
#define __launch_bounds__(...)
#define __gm__
#define __ubuf__
unsigned traps = 0;
#define TORCH_CHECK(ok, ...) do { if (!(ok)) { ++traps; return 0U; } } while (0)
void trap() { ++traps; }
namespace __asc_simt_vf { void __trap() { trap(); } }
struct { uint32_t x; } threadIdx;
"""
        + sender[sender.index("inline constexpr uint32_t kDispatchSpanBlockShift") :].split(";", 1)[0]
        + ";\n"
        + cpp_functions(host, "DispatchPayloadSges")
        + cpp_functions(sender, "CountDispatchSgeSpan", "BuildDispatchWqes")
        + r"""
constexpr uint32_t kBatchWqes = 32, kWqeBytes = 64, EVENT_ID5 = 5;
namespace AscendC {
enum class TPosition { VECOUT };
template<class T> struct LocalTensor { struct { uint64_t bufferAddr; uint8_t logicPos; } address_; };
}
struct aclshmemi_udma_queue_state_t { uint32_t sq_head, credit; };
struct Context { uintptr_t buf_addr; uint32_t depth; };
bool aclshmemi_udma_sq_has_credit(aclshmemi_udma_queue_state_t* s, uint32_t n) { return n <= s->credit; }
void aclshmemi_udma_copy_wqe_from_ub(uint8_t* dst, AscendC::LocalTensor<uint8_t> src, uint32_t n, uint32_t) {
    std::memcpy(dst, reinterpret_cast<void*>(src.address_.bufferAddr), n);
}
void aclshmemi_udma_post_send_update_info(uint32_t head, Context*, aclshmemi_udma_queue_state_t* s) {
    s->sq_head = head;
}
struct Counters { static constexpr bool enabled = false; enum Field { SqWraps, WqeSubmitCycles }; };
template<class Trace> struct Queue {
    struct Peer { Context* context; uintptr_t state; } peers_[1];
    uint32_t last_ = 0;
    uint8_t* scratch_;
    Trace* trace_ = nullptr;
    uint64_t TraceNow() { return 0; }
    void TraceCount(typename Trace::Field) {}
    void TraceAdd(typename Trace::Field, uint64_t) {}
"""
        + cpp_functions(shared, "SubmitWqeBlocks")
        + r"""
};
struct ListWindow {
    static constexpr unsigned kRequestsOffset=0, kSavedIndicesOffset=32*4*sizeof(uint64_t);
    struct { unsigned has_x_scales=0, num_scales=0, scale_element_bytes=0, packed_peer_scales=0; } td_;
    uint8_t* scratch_;
    uint32_t spans_, saved_indices_=0;
"""
        + cpp_functions(sender, "PreserveIndices")
        + r"""
};
template<unsigned Width> void check(unsigned rows, unsigned span_limit, unsigned row_bytes, uint32_t head) {
    constexpr uint64_t guard = 0xfedcba9876543210ULL, x = 0x300000000ULL;
    constexpr unsigned depth = 64;
    std::array<uint64_t, 32*8 + 2> storage;
    storage.fill(guard);
    auto scratch = storage.data() + 1;
    alignas(uint64_t) uint8_t list[32 * (4*sizeof(uint64_t)+sizeof(int32_t))]{};
    auto spans=reinterpret_cast<uint64_t*>(list);
    uint64_t headers[2*16]{}, bases[2*kOutputRecordWords]{};
    int32_t indices[32], window[32];
    for (unsigned i=0; i<32; ++i) window[i]=indices[i]=int32_t((i*19+5)%37);
    for (unsigned p=0; p<2; ++p) {
        for (unsigned j=0; j<5; ++j) headers[p*16+j] = 0x89abcdef01000040ULL + p*8+j;
        bases[p*kOutputRecordWords] = 0x170000000ULL + p*0x2000000;
        bases[p*kOutputRecordWords+2] = 1024;
    }
    unsigned wqes=0, blocks=0, ns=0, saved=0;
    for (unsigned i=0; i<rows; ++ns) {
        unsigned n = std::min(span_limit,rows-i);
        const bool ub=ns%2==0;
        spans[ns*4] = reinterpret_cast<uintptr_t>((ub ? window : indices)+i);
        spans[ns*4+1] = (uint64_t(n)<<32) | (32*ns+3);
        spans[ns*4+2] = ns%2; // different peers may share an SQ
        spans[ns*4+3] = i | (uint64_t(ub)<<32) | (uint64_t(blocks)<<kDispatchSpanBlockShift);
        if (ub) saved+=n;
        if constexpr (Width==1) { wqes+=n; blocks+=n; }
        else CountDispatchSgeSpan(n,Width,wqes,blocks);
        i+=n;
    }
    ListWindow lists{{},list,ns};
    lists.PreserveIndices();
    std::fill_n(window,32,-1);
    lists.PreserveIndices();
    assert(lists.saved_indices_==saved);
    // Lane order must not affect writes to the common header or other SGEs.
    for (unsigned t=0; t<32; ++t) {
        threadIdx.x = 31-t;
        BuildDispatchWqes<Width>(scratch,spans,headers,bases,x,0,row_bytes,0,37,1,ns,rows);
    }
    assert(blocks<=rows && storage.front()==guard);
    for (unsigned i=1+8*blocks; i<storage.size(); ++i) assert(storage[i]==guard);
    std::array<uint64_t,depth*8> ring;
    ring.fill(guard);
    Context ctx{reinterpret_cast<uintptr_t>(ring.data()),depth};
    aclshmemi_udma_queue_state_t state{head,blocks};
    Queue<Counters> q{{{&ctx,reinterpret_cast<uintptr_t>(&state)}},0,reinterpret_cast<uint8_t*>(scratch)};
    // A full physical SQ must leave room for the next completion point.
    assert(traps==0);
    q.SubmitWqeBlocks(wqes,blocks,ns,false);
    assert(traps==1 && state.sq_head==head && std::all_of(ring.begin(),ring.end(),[&](auto v){return v==guard;}));
    traps=0;
    ++state.credit;
    q.SubmitWqeBlocks(wqes,blocks,ns,false);
    assert(traps==0 && state.sq_head==uint32_t(head+blocks));
    auto word=[&](unsigned i){return ring[((head%depth)*8+i)%(depth*8)];};
    // Independent wire decoder: six header words and two words per SGE.
    unsigned next=0, requests=0, consumed=0;
    for (unsigned s=0; s<ns; ++s) {
        const unsigned n=std::min(span_limit,rows-consumed), p=s%2;
        for (unsigned r=0; r<n;) {
            const unsigned entries=(word(next+1)>>24)&0xffU;
            assert(entries==std::min(Width,n-r));
            for (unsigned j=0; j<5; ++j) {
                const auto mask = j==1 ? ~0xff000000ULL : ~0ULL;
                assert((word(next+j)&mask)==(headers[p*16+j]&mask));
            }
            assert(word(next+5)==bases[p*kOutputRecordWords]+uint64_t(32*s+3+r)*row_bytes);
            for (unsigned j=0; j<entries; ++j) {
                assert(word(next+6+2*j)==row_bytes);
                assert(word(next+7+2*j)==x+uint64_t(indices[consumed+r+j])*row_bytes);
            }
            next+=((48+16*entries+63)/64)*8;
            r+=entries;
            ++requests;
        }
        consumed+=n;
    }
    assert(requests==wqes && next==blocks*8);
    for (; next<depth*8; ++next) assert(word(next)==guard);
}
int main() {
    assert(DispatchPayloadSges(nullptr)==1 && DispatchPayloadSges("1")==1);
    assert(DispatchPayloadSges("4")==4 && DispatchPayloadSges("8")==8);
    for (const char* bad : {"","0","2","04","8x","16"}) {
        DispatchPayloadSges(bad);
        assert(traps==1);
        traps=0;
    }
    // A follower must validate its own source index and destination row.
    uint64_t descriptor[16]{}, header[16]{}, output[kOutputRecordWords]{};
    int32_t ix[3]={0,1,-1};
    uint64_t span[]={reinterpret_cast<uintptr_t>(ix),uint64_t(3)<<32,0,0};
    threadIdx.x=2;
    output[2]=3;
    BuildDispatchWqes<4>(descriptor,span,header,output,64,0,32,0,3,1,1,3);
    assert(traps==1 && descriptor[11]==0);
    ix[2]=2;
    output[2]=2;
    BuildDispatchWqes<4>(descriptor,span,header,output,64,0,32,0,3,1,1,3);
    assert(traps==2 && descriptor[11]==0);
    traps=0;
    for (unsigned n=1; n<=32; ++n) for (unsigned span=1; span<=n; ++span)
    for (auto head : {0U,62U,63U,UINT32_MAX}) {
        check<1>(n,span,3072,head);
        check<4>(n,span,4096,head);
        check<8>(n,span,5632,head);
    }
}
"""
    )
    src = tmp_path / "dispatch_sge.cpp"
    exe = tmp_path / "dispatch_sge"
    src.write_text(harness)
    subprocess.run([compiler, "-std=c++17", "-O2", "-UNDEBUG", "-I", str(direct), str(src), "-o", str(exe)], check=True)
    try:
        subprocess.run([str(exe)], check=True, timeout=60)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise
