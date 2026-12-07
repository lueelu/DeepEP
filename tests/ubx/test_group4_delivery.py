"""Exercise the device metadata decoder with aligned, bounds-checked host DMA."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_group4_dma_layout_and_all_topk_masks(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("Requires a C++17 compiler")
    stub = tmp_path / "ubx/kernels"
    stub.mkdir(parents=True)
    (tmp_path / "kernel_operator.h").write_text(r"""
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
#define __aicore__
#define __gm__
using GM_ADDR = uint8_t*;
namespace AscendC {
unsigned core, blocks = 56, barriers = 0;
unsigned GetBlockNum() {return blocks;}
unsigned GetBlockIdx() {return core;}
void Trap() {assert(false);}
template<bool> void SyncAll(){++barriers;}
enum class HardEvent {MTE2_S, S_MTE3, MTE3_S, MTE3_MTE2};
template<class T> struct LocalTensor {
    T* p;
    LocalTensor operator[](unsigned i) const {return {p+i};}
    T GetValue(unsigned i) const {return p[i];}
    void SetValue(unsigned i,T value){p[i]=value;}
};
template<class T> struct GlobalTensor : LocalTensor<T> {void SetGlobalBuffer(T* a){this->p=a;}};
struct Copy {unsigned count, bytes, a,b,c;};
template<class T> void DataCopy(LocalTensor<T> dst,LocalTensor<T> src,unsigned n){
    assert(n*sizeof(T)%32==0);std::copy_n(src.p,n,dst.p);
}
template<class T> void DataCopyPad(LocalTensor<T> dst,LocalTensor<T> src,Copy p){
    assert(p.count==1 && p.bytes%sizeof(T)==0);std::copy_n(src.p,p.bytes/sizeof(T),dst.p);
}
}
""")
    (stub / "ll_transport.h").write_text('#pragma once\nnamespace UbxTransport {template<AscendC::HardEvent> void Sync(unsigned){}}\n')
    source = tmp_path / "test.cc"
    source.write_text(r"""
#include <ubx/kernels/combine_group4_decode.h>
using namespace AscendC;
using namespace UbxCombine;
int main() {
    for (unsigned mask=1;mask<256;++mask) {
        unsigned leader=0;while(!(mask&(1U<<leader))) ++leader;
        unsigned members=0;for(unsigned j=0;j<8;++j)members+=(mask>>j)&1U;
        for(unsigned k=leader,ordinal=0;k<8;++k) if(mask&(1U<<k)){
            for(unsigned src : {0U,4U}) {
                unsigned rank=(k%2==0 || k==leader)?5:6;
                bool partial=src==0 && members>1;
                unsigned word=mask|(partial?((leader<<8)|(5U<<11)|((k==leader)<<15)):0U);
                auto r=Group4Row(rank,512,src,511,k,word);
                assert(r.kind==(!partial?1U:k==leader?2U:3U));
                if(r.kind==2)assert(r.members==members-1 && r.slot==leader);
                if(r.kind==3)assert(r.slot==(src*512+511)*8+ordinal && r.tokenOrOwner==5);
            }
            ++ordinal;
        }
    }
    for(unsigned n : {0U,1U,7U,8U,9U,31U,32U,33U,511U,10001U,65536U}){
        unsigned stride=(n+7)/8*8;
        std::vector<unsigned> meta(n*8),weight(n*8),work(20*stride+8,0xfeed),ub(4096);
        for(unsigned i=0;i<n;++i){
            meta[i*8+1]=i%512;meta[i*8+2]=i%2?7:2;
            meta[i*8+5]=132|(2U<<8)|(5U<<11)|((i%2==0)<<15);
            for(unsigned k=0;k<8;++k)weight[8*i+k]=8*i+k;
        }
        barriers=0;
        for(core=0;core<blocks;++core)
            DecodeGroup4Rows({ub.data()},(GM_ADDR)meta.data(),(GM_ADDR)weight.data(),(GM_ADDR)work.data(),stride,n,5,512);
        assert(barriers==blocks);
        for(unsigned i=0;i<n;++i){
            assert(work[i]==(i%2?3U:2U));
            if(i%2)assert(work[stride+i*3+1]==5 && work[stride+i*3+2]==(i%512)*8+1);
            else {
                assert(work[stride+i*3+1]==i%512 && work[stride+i*3+2]==2);
                auto base=4*stride+16*i;
                assert(work[base]==1 && work[base+1]==8*i+2 && work[base+3]==8*i+7);
            }
        }
        for(unsigned i=n;i<stride;++i)assert(work[i]==0xfeed);
        for(unsigned i=20*stride;i<work.size();++i)assert(work[i]==0xfeed);
    }
}
""")
    exe = tmp_path / "check"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(tmp_path), "-I",
                    str(Path(__file__).resolve().parents[2] / "csrc"), str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_delivery_rows_reconstruct_source_outputs(monkeypatch):
    import importlib.util
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    import group4_fixture as fixture

    path = Path(__file__).resolve().parents[1] / "elastic/test_ep_low_latency.py"
    spec = importlib.util.spec_from_file_location("delivery_reference", path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    monkeypatch.setattr(torch.Tensor, "npu", lambda self: self, raising=False)
    bs, hidden, experts = 5, 32, 384
    routes = reference.make_routes(16, bs, 8, experts, 0)
    for s in range(16):
        routes[s][0] = [-1] * 8
        routes[s][1] = [120, -1, 121, 144, 122, -1, 96, 123]
        routes[s][2] = list(range(120, 128))
    packets, members, handles, expected = {}, {}, [], []
    for rank in range(16):
        x, h, ref = fixture.make_fixture(torch, reference, SimpleNamespace(), routes, rank, hidden, experts, bs)
        handles.append(h)
        expected.append(ref)
        for row in reversed(range(len(x))):
            s, t, k, _, _, word, _, _ = h.ubx_row_meta[row].tolist()
            mask = word & 255
            if (rank // 4 == s // 4) or mask.bit_count() == 1:
                packets[s, t, k] = x[row]
            else:
                owner = (word >> 11) & 15
                key = (owner, s, t, (word >> 8) & 7)
                members.setdefault(key, {})[k] = x[row]
                if word & 0x8000:
                    members[key]["weights"] = h.ubx_group4_owner_weights[row]
    for (_, s, t, anchor), rows in members.items():
        w = rows.pop("weights")
        assert min(rows) == anchor
        total = torch.zeros(hidden)
        for k in sorted(rows):
            total += rows[k].float() * w[k]
        packets[s, t, anchor] = total.bfloat16()
    for s, h in enumerate(handles):
        for t, word in enumerate(h.ubx_group4_source_plan.tolist()):
            total = torch.zeros(hidden)
            for k in range(8):
                if word & (1 << k):
                    w = 1 if word & (1 << (k + 8)) else h.ubx_direct_weights[t, k]
                    total += packets.pop((s, t, k)).float() * w
            assert torch.equal(total.bfloat16(), expected[s][t])
    assert not packets
