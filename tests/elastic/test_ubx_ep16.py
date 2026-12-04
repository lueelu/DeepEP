"""Host contract tests for the independent EP16 MTE Dispatch path."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def run_cpp(tmp_path, body):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('Requires C++17 compiler')
    source = tmp_path / 'ep16.cpp'
    source.write_text('''
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <deep_ep/impls/ep/ubx_ep16/local_sender_engine.h>
#include <cassert>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
namespace ep16 = deep_ep::ubx_ep16;
''' + body)
    binary = tmp_path / 'ep16'
    subprocess.run([compiler, '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_both_topologies_layout_and_split_receivers(tmp_path):
    run_cpp(tmp_path, r'''
int main() {
    namespace ep32 = deep_ep::ubx_native;
    static_assert(ep16::kRanks==16 && ep16::kExpertsPerRank==24);
    static_assert(ep32::kRanks==32 && ep32::kExpertsPerRank==12);
    assert(deep_ep::ubx::Workspace(16,56).bytes == (8ULL<<30)+(2ULL<<20));
    unsigned coverage[16][24]={},senders=0,idle=0;
    for(unsigned core=0;core<56;++core) {
        if(ep16::IsSender(core)) { ++senders;continue; }
        if(!ep16::IsReceiver(core)) { ++idle;continue; }
        for(unsigned e=ep16::ExpertBegin(core);e<ep16::ExpertBegin(core)+12;++e)
            ++coverage[ep16::ReceiverSource(core)][e];
    }
    assert(senders==12 && idle==12);
    for(auto& source:coverage) for(auto n:source) assert(n==1);
    for(unsigned bs:{32U,64U,128U}) {
        for(unsigned bank:{0U,1U}) {
            ep16::BankLayout m(bs,bank);
            assert(m.recv>=uint64_t(bank)*(4ULL<<30)+32768);
            assert(m.recv+ep16::LocalRecvBytes(bs)<=m.localRoutes);
            assert(m.localRoutes+ep16::LocalRouteCopyBytes(bs)<=m.plan);
            assert(m.plan+ep16::kDispatchPlanBytes<=m.descriptor);
            assert(m.descriptor+sizeof(ep16::DispatchOutputSegment)<=m.end);
            assert(m.end<=uint64_t(bank+1)*(4ULL<<30));
            for(unsigned e=0;e<24;++e) for(unsigned source=0;source<16;++source) {
                auto begin=ep16::LocalSlotOffset(e,source,0,bs);
                auto end=ep16::LocalSlotOffset(e,source,bs-1,bs)+4096;
                assert(begin==(uint64_t(e)*16+source)*bs*4096);
                assert(m.recv+end<=m.localRoutes);
                assert(end-begin==uint64_t(bs)*4096);
            }
            for(unsigned source=0;source<16;++source)
                assert(m.LocalRoute(source)+ep16::LocalRouteCopySlotBytes(bs)<=m.plan);
        }
        // 12-worker snake assignment includes partial rows and owns each token once.
        unsigned seen[128]={};
        for(unsigned worker=0;worker<12;++worker)
            for(unsigned row=0;row<(bs+11)/12;++row) {
                auto i=ep16::LocalSnakePosition(row,worker,12);
                if(i<bs) ++seen[i];
            }
        for(unsigned i=0;i<bs;++i) assert(seen[i]==1);
    }
}
''')


def test_separate_tensor_payload_reads(tmp_path):
    run_cpp(tmp_path, r'''
struct IO {
    std::array<unsigned char,4096> out;
    void ReadTokenBlocks(uint64_t address,unsigned offset,uint16_t blocks,unsigned bytes,
                         unsigned stride,uint8_t padding) {
        auto* src=reinterpret_cast<const unsigned char*>(address);
        unsigned dst=offset-ep16::kLocalTokenOffset;
        for(unsigned b=0;b<blocks;++b) {
            std::memcpy(out.data()+dst,src+b*bytes,bytes);
            std::memset(out.data()+dst+bytes,0,padding);
            dst+=((bytes+31)/32+stride)*32;
        }
    }
};
int main() {
    const unsigned bs=128;
    std::vector<unsigned char> hidden(bs*3584),scales(bs*112),weights(bs*32);
    for(unsigned i=0;i<hidden.size();++i) hidden[i]=(i*13+11)%251;
    for(unsigned i=0;i<scales.size();++i) scales[i]=(i*7+23)%251;
    for(unsigned i=0;i<weights.size();++i) weights[i]=(i*3+17)%251;
    ep16::LocalSenderLaunchArgs args{0,uint64_t(hidden.data()),uint64_t(scales.data()),
        uint64_t(weights.data()),0,0,bs};
    for(unsigned t:{0U,31U,63U,127U}) {
        IO io;io.out.fill(0xab);
        ep16::ReadLocalToken(io,args,t,ep16::kLocalTokenOffset);
        std::vector<unsigned char> logical;
        for(unsigned f=0;f<8;++f) {
            logical.insert(logical.end(),io.out.begin()+f*512,io.out.begin()+f*512+480);
            for(unsigned j=480;j<512;++j) assert(io.out[f*512+j]==0xab);
        }
        assert(std::equal(hidden.begin()+t*3584,hidden.begin()+(t+1)*3584,logical.begin()));
        assert(std::equal(scales.begin()+t*112,scales.begin()+(t+1)*112,logical.begin()+3584));
        for(unsigned i=3696;i<3712;++i) assert(logical[i]==0);
        assert(std::equal(weights.begin()+t*32,weights.begin()+(t+1)*32,logical.begin()+3712));
    }
}
''')


def test_count_conversion_matches_expert_source_order(tmp_path):
    text = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_io.hpp').read_text()
    begin = text.index('    __aicore__ inline void EmitLlCounts() {')
    method = text[begin:text.index('    __aicore__ inline void Sample(', begin)]
    run_cpp(tmp_path, r'''
namespace u = ep16;
template<class T> struct Tensor {
    unsigned char* p;
    T GetValue(unsigned i) const { T v;std::memcpy(&v,p+i*sizeof(T),sizeof(T));return v; }
    void SetValue(unsigned i,T v) const {std::memcpy(p+i*sizeof(T),&v,sizeof(T));}
    template<class U> Tensor<U> ReinterpretCast() const {return {p};}
};
struct Workspace {
    alignas(32) unsigned char data[65536]{};
    Tensor<unsigned char> operator[](unsigned i) {return {data+i};}
};
struct View { uint64_t address;uint64_t local_ptr() const {return address;} };
struct Context { View view;unsigned char* send_counts;unsigned char* expert_token_nums; };
void ReadGm(uint64_t address,Tensor<unsigned char> dst,unsigned n) {std::memcpy(dst.p,(void*)address,n);}
void WriteGm(uint64_t address,Tensor<unsigned char> src,unsigned n) {std::memcpy((void*)address,src.p,n);}
struct IO {
    Workspace workspace;
    const Context* ctx;
    const ep16::BankLayout* mem;
''' + method + r'''
};
int main() {
    // The mock local pointer is biased so only the actual plan bytes are allocated.
    const ep16::BankLayout mem(32);
    alignas(32) std::array<unsigned char,ep16::kDispatchPlanBytes> plan{};
    uint32_t expected[384]={},output[384]={};int64_t totals[24]={},expectedTotals[24]={};
    auto* counts=reinterpret_cast<uint32_t*>(plan.data()+32);
    auto* prefixes=reinterpret_cast<uint32_t*>(plan.data()+32+ep16::kDensePrefixes);
    auto* bases=reinterpret_cast<uint32_t*>(plan.data()+ep16::kDenseGroupBases);
    uint32_t base=0;
    for(unsigned e=0;e<24;++e) {
        bases[e]=base;unsigned prefix=0;
        for(unsigned source=0;source<16;++source) {
            unsigned n=(e==12 || e==23)?0:(source*7+e*3)%9;
            counts[source*32+e]=n;prefixes[source*32+e]=prefix;
            prefix+=n;expected[e*16+source]=base+prefix;
        }
        expectedTotals[e]=prefix;base+=prefix;
    }
    const Context ctx{{uint64_t(plan.data())-mem.plan},(unsigned char*)output,(unsigned char*)totals};
    IO io{{},&ctx,&mem};io.EmitLlCounts();
    assert(std::equal(output,output+384,expected));
    assert(std::equal(totals,totals+24,expectedTotals));
}
''')
