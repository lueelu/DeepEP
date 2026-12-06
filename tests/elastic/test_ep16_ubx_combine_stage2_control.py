"""Execute production C1/C2 control bodies with bounded, synchronous CPU IO.

This checks protocol arithmetic, flag completeness and synchronization placement;
it does not emulate SDK pipelines or prove device memory visibility.
"""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_stage2_production_credit_and_batched_probes(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17 compiler")
    header = (ROOT / "deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_io.hpp").read_text()
    probes = header[header.index("__aicore__ inline bool ProbeRawPacketReady("):header.index("// Load 7200 B stripped raw payload")]
    credit = header[header.index("__aicore__ inline void AcquireBankCredit("):header.rindex("}  // namespace deep_ep::ubx_combine_ep16")]
    code = r'''
#include <deep_ep/layout/ep/ubx_combine_ep16.hpp>
#include <array>
#include <cassert>
#include <cstring>
#include <functional>
#include <map>
#include <vector>
#define PIPE_V 0
namespace AscendC {
enum class HardEvent {V_MTE3,MTE3_S,V_MTE2,MTE2_V,V_S};
enum class CMPMODE {EQ,GE};
unsigned syncall=0, acquires=0, scalar_acquires=0;
template<bool> void SyncAll() {++syncall;}
template<int> void PipeBarrier() {}
template<class T> struct LocalTensor {
    uint8_t* p; size_t bytes;
    template<class U> LocalTensor<U> ReinterpretCast() const {return {p,bytes};}
    LocalTensor operator[](unsigned i) const {assert(i*sizeof(T)<=bytes);return {p+i*sizeof(T),bytes-i*sizeof(T)};}
    T GetValue(unsigned i) const {assert((i+1)*sizeof(T)<=bytes);T x;std::memcpy(&x,p+i*sizeof(T),sizeof(T));return x;}
};
template<class T> struct GlobalTensor {
    uint64_t address;unsigned bytes;
    void SetGlobalBuffer(T* p,unsigned n) {address=reinterpret_cast<uint64_t>(p);bytes=n;}
};
struct DataCopyExtParams {uint16_t count;unsigned bytes,stride,dstStride,reserved;};
template<class T> struct DataCopyPadExtParams {bool pad;unsigned left,right;T value;};
template<class T> void Duplicate(LocalTensor<T> dst,T value,unsigned count) {
    assert(count*sizeof(T)<=dst.bytes);
    for(unsigned i=0;i<count;++i)std::memcpy(dst.p+i*sizeof(T),&value,sizeof(T));
}
void Compares(LocalTensor<uint8_t> out,LocalTensor<uint32_t> in,uint32_t value,CMPMODE mode,unsigned count) {
    assert(count%8==0 && count/8<=out.bytes);std::memset(out.p,0,count/8);
    for(unsigned i=0;i<count;++i) {
        bool hit=mode==CMPMODE::EQ?in.GetValue(i)==value:in.GetValue(i)>=value;
        if(hit)out.p[i/8]|=1U<<(i%8);
    }
}
}
namespace deep_ep::ubx_combine_ep16 {
std::map<uint64_t,std::array<uint32_t,8>> gm;
std::vector<uint64_t> writes;
std::function<void()> after_read;
unsigned credit_reads=0;
struct CombineContext {const uint64_t* peer_bases;unsigned rank,core;};
namespace u16 {
template<AscendC::HardEvent E> void Sync() {
    if constexpr(E==AscendC::HardEvent::MTE2_V)++AscendC::acquires;
    if constexpr(E==AscendC::HardEvent::V_S)++AscendC::scalar_acquires;
}
struct VectorEpoch {
    std::array<uint32_t,64> value;
    explicit VectorEpoch(unsigned gen) {value.fill(gen);}
    AscendC::LocalTensor<uint32_t> Values() {return {reinterpret_cast<uint8_t*>(value.data()),sizeof(value)};}
    void Match(AscendC::LocalTensor<uint8_t> dst,AscendC::LocalTensor<uint32_t> src,unsigned count) {
        AscendC::Compares(dst,src,value[0],AscendC::CMPMODE::EQ,count);
    }
};
}
void CopyOutGm(uint64_t address,AscendC::LocalTensor<uint8_t> src,unsigned bytes) {
    assert(AscendC::syncall>0 && bytes==32 && src.bytes>=32);
    writes.push_back(address);std::memcpy(gm[address].data(),src.p,bytes);
}
}
namespace AscendC {
void DataCopyPad(LocalTensor<uint8_t> dst,GlobalTensor<uint8_t> src,DataCopyExtParams p,DataCopyPadExtParams<uint8_t>) {
    assert(p.bytes==32 && p.dstStride==0 && p.count*32<=dst.bytes);
    assert((p.count-1)*(p.bytes+p.stride)+p.bytes<=src.bytes);
    for(unsigned i=0;i<p.count;++i) {
        auto at=src.address+i*(p.bytes+p.stride);
        assert(deep_ep::ubx_combine_ep16::gm.count(at));
        std::memcpy(dst.p+i*32,deep_ep::ubx_combine_ep16::gm.at(at).data(),32);
    }
    if(p.count==16 && p.stride==480) {
        ++deep_ep::ubx_combine_ep16::credit_reads;
        if(deep_ep::ubx_combine_ep16::after_read)deep_ep::ubx_combine_ep16::after_read();
    }
}
}
namespace deep_ep::ubx_combine_ep16 {
''' + probes + credit + r'''
}
struct Guarded {
    std::vector<uint8_t> data;
    explicit Guarded(unsigned bytes):data(bytes+64,0xA5) {}
    AscendC::LocalTensor<uint8_t> tensor() {return {data.data()+32,data.size()-64};}
    void check() {for(unsigned i=0;i<32;++i)assert(data[i]==0xA5 && data[data.size()-1-i]==0xA5);}
};
int main() {
    namespace c=deep_ep::ubx_combine_ep16;
    Guarded sample(c::kBatchFlagWords*4),mask(c::kBatchFlagWords/8);
    std::array<uint64_t,16> bases{};for(unsigned r=0;r<16;++r)bases[r]=(uint64_t(r)+1)<<36;
    c::CombineBankLayout bank(1);
    // First two calls and non-owner cores must still participate in entry SyncAll.
    c::AcquireBankCredit({bases.data(),2,0},bank,1,sample.tensor(),mask.tensor());
    c::AcquireBankCredit({bases.data(),2,55},bank,5,sample.tensor(),mask.tensor());
    assert(AscendC::syncall==2 && c::credit_reads==0);
    // One stale word must prevent acquisition, even with all other words future-ready.
    for(unsigned peer=0;peer<16;++peer)c::gm[bases[2]+bank.DoneFlagOffset(peer)].fill(9);
    auto& torn=c::gm[bases[2]+bank.DoneFlagOffset(15)];torn[7]=2;
    c::after_read=[&] {assert(AscendC::syncall==2);torn[7]=3;};
    c::AcquireBankCredit({bases.data(),2,0},bank,5,sample.tensor(),mask.tensor());
    assert(c::credit_reads==2 && AscendC::syncall==3);
    c::after_read={};
    // Parallel publication: each of the first16 cores owns exactly one peer.
    c::u16::VectorEpoch epoch(5);
    for(unsigned core=0;core<56;++core) {
        const auto before=c::writes.size();
        c::RankCompletionBarrier({bases.data(),2,core},bank,sample.tensor(),mask.tensor(),epoch);
        assert(c::writes.size()==before+(core<16));
        if(core<16)assert(c::writes.back()==bases[core]+bank.DoneFlagOffset(2));
    }
    for(unsigned peer=0;peer<16;++peer)for(auto value:c::gm[bases[peer]+bank.DoneFlagOffset(2)])assert(value==5);
    const uint64_t raw=uint64_t(40)<<36,partial=uint64_t(41)<<36;
    auto fill=[&](uint64_t address,unsigned fragments,unsigned generation) {
        for(unsigned f=0;f<fragments;++f)c::gm[address+f*512+480].fill(generation);
    };
    for(unsigned k=0;k<8;++k)fill(raw+k*c::kRawWireBytes,15,5);
    fill(partial,30,5);
    for(unsigned rawMask=0;rawMask<256;++rawMask) {
        const auto a=AscendC::acquires,s=AscendC::scalar_acquires;
        auto ready=c::ProbeTokenPacketsReady(raw,rawMask,partial,30,sample.tensor(),mask.tensor(),epoch);
        assert(ready==(rawMask|256));
        assert(AscendC::acquires==a+1 && AscendC::scalar_acquires==s+1);
        sample.check();mask.check();
    }
    // Every physical flag, including fragment14/29 word7, is necessary.
    for(unsigned k=0;k<8;++k)for(unsigned word=0;word<120;++word) {
        auto& value=c::gm[raw+k*c::kRawWireBytes+(word/8)*512+480][word%8];value=4;
        auto ready=c::ProbeTokenPacketsReady(raw,255,partial,30,sample.tensor(),mask.tensor(),epoch);
        assert(ready==((255U&~(1U<<k))|256));value=5;
    }
    for(unsigned word=0;word<240;++word) {
        auto& value=c::gm[partial+(word/8)*512+480][word%8];value=4;
        assert(c::ProbeTokenPacketsReady(raw,255,partial,30,sample.tensor(),mask.tensor(),epoch)==255);value=5;
    }
    // BF16 partial uses only15 fragments; stale excluded slots must not appear.
    fill(partial,15,5);fill(raw+c::kRawWireBytes*7,15,4);
    assert(c::ProbeTokenPacketsReady(raw,1,partial,15,sample.tensor(),mask.tensor(),epoch)==257);
    assert(c::ProbeTokenPacketsReady(raw,0,0,0,sample.tensor(),mask.tensor(),epoch)==0);
    assert(c::ProbeTokenPacketsReady(raw,255,0,0,sample.tensor(),mask.tensor(),epoch)==127);
    sample.check();mask.check();
}
'''
    src, exe = tmp_path / "control.cpp", tmp_path / "control"
    src.write_text(code)
    subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(ROOT / "deep_ep/include"), str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=20)
