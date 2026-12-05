"""Host contract tests for the independent EP16 MTE Dispatch path."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def run_cpp(tmp_path, body, compiler_flags=()):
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
    subprocess.run([compiler, '-std=c++17', '-O2', *compiler_flags, '-Wall', '-Wextra', '-Werror',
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
    assert(senders==24 && idle==0);
    for(auto& source:coverage) for(auto n:source) assert(n==1);
    for(unsigned rank=0;rank<16;++rank) for(unsigned source=0;source<16;++source) {
        auto owner=ep16::RouteOwner(rank,source);
        assert(((owner^rank)&2U)==0U);
        assert(owner==source || owner==(source^2U));
        assert(ep16::RouteOwner(rank,rank)==rank);
    }
    for(unsigned bs:{32U,64U,128U}) {
        for(unsigned bank:{0U,1U}) {
            ep16::BankLayout m(bs,bank);
            assert(m.recv>=uint64_t(bank)*(4ULL<<30)+32768);
            assert(m.recv+ep16::LocalRecvBytes(bs)<=m.localRoutes);
            assert(m.localRoutes+ep16::LocalRouteCopyBytes(bs)<=m.mirror);
            assert(m.mirror+uint64_t(bs)*4096<=m.plan);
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
        // Every token has one sender, including unequal segment lengths.
        unsigned seen[128]={};
        for(unsigned worker=0;worker<24;++worker) {
            auto segment=ep16::Ep16TokenSegment(bs,worker);
            assert(segment.count>0 && segment.first+segment.count<=bs);
            for(unsigned i=segment.first;i<segment.first+segment.count;++i) ++seen[i];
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

#define __ubuf__
#define __VEC_SCOPE__ if(true)
namespace AscendC {
enum class HardEvent { S_V,V_S };
enum class CMPMODE { LT };
namespace MicroAPI {
template<class T> struct RegTensor {T v[64]{};};
struct MaskReg {bool v[64]{};};
template<class T> MaskReg CreateMask() {MaskReg m;for(auto& v:m.v)v=true;return m;}
template<class T> void Arange(RegTensor<T>& d,int n) {for(unsigned i=0;i<64;++i)d.v[i]=n+i;}
template<class T,class U> void Duplicate(RegTensor<T>& d,U n) {for(auto& v:d.v)v=n;}
#define SCALAR(NAME,OP) \
template<class T,class U> void NAME(RegTensor<T>& d,RegTensor<T> a,U b,MaskReg m) { \
 for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i] OP b;}
SCALAR(Adds,+) SCALAR(ShiftRights,>>) SCALAR(ShiftLefts,<<)
#undef SCALAR
#define BINARY(NAME,OP) \
template<class T> void NAME(RegTensor<T>& d,RegTensor<T> a,RegTensor<T> b,MaskReg m) { \
 for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i] OP b.v[i];}
BINARY(Add,+) BINARY(And,&)
#undef BINARY
template<class T,CMPMODE C,class U> void Compares(MaskReg& d,RegTensor<T> a,U b,MaskReg m) {
 for(unsigned i=0;i<64;++i)d.v[i]=m.v[i] && a.v[i]<T(b);
}
template<class T> void DataCopyGather(RegTensor<T>& d,const T* p,RegTensor<uint32_t> ix,MaskReg m) {
 for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=p[ix.v[i]];
}
template<class T> void DataCopyScatter(T* p,RegTensor<T> a,RegTensor<uint32_t> ix,MaskReg m) {
 for(unsigned i=0;i<64;++i)if(m.v[i])p[ix.v[i]]=a.v[i];
}
template<class T> void DataCopy(T* p,RegTensor<T> a,MaskReg m) {
 for(unsigned i=0;i<64;++i)if(m.v[i])p[i]=a.v[i];
}
}
}
namespace deep_ep::ubx_ep16 {template<AscendC::HardEvent> void Sync() {}}
namespace u = ep16;
template<class T> struct Tensor {
    unsigned char* p;
    unsigned char* GetPhyAddr() const {return p;}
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
    for(unsigned bs:{32U,64U,128U}) for(unsigned mode=0;mode<3;++mode) {
    const ep16::BankLayout mem(bs);
    alignas(32) std::array<unsigned char,ep16::kDispatchPlanBytes> plan{};
    uint32_t expected[384]={},output[384]={};int64_t totals[24]={},expectedTotals[24]={};
    std::fill(totals,totals+24,int64_t(-1));
    auto* counts=reinterpret_cast<uint32_t*>(plan.data()+32);
    auto* prefixes=reinterpret_cast<uint32_t*>(plan.data()+32+ep16::kDensePrefixes);
    auto* bases=reinterpret_cast<uint32_t*>(plan.data()+ep16::kDenseGroupBases);
    uint32_t base=0;
    for(unsigned e=0;e<24;++e) {
        bases[e]=base;unsigned prefix=0;
        for(unsigned source=0;source<16;++source) {
            unsigned n=mode==0?0U:mode==1?((e==12 || e==23)?0:(source*7+e*3)%9):bs;
            counts[source*32+e]=n;prefixes[source*32+e]=prefix;
            prefix+=n;expected[e*16+source]=base+prefix;
        }
        expectedTotals[e]=prefix;base+=prefix;
    }
    const Context ctx{{uint64_t(plan.data())-mem.plan},(unsigned char*)output,(unsigned char*)totals};
    IO io{{},&ctx,&mem};
    std::memset(io.workspace.data,0xa5,sizeof(io.workspace.data));
    io.EmitLlCounts();
    assert(std::equal(output,output+384,expected));
    assert(std::equal(totals,totals+24,expectedTotals));
    }
}
''', compiler_flags=('-fno-strict-aliasing',))


def test_two_hop_task_execution(tmp_path):
    """Execute production task issue loops with deterministic in-memory DMA."""
    text = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_send.hpp').read_text()
    issue = text[text.index('__aicore__ inline uint64_t Ep16RecvAddress'):
                 text.index('__aicore__ inline void CopyEp16RelaySegment')]
    run_cpp(tmp_path, r'''
#include <map>
#define __gm__
namespace AscendC {
template<class T> struct LocalTensor {
    T* p;
    T GetValue(unsigned i) const {return p[i];}
    LocalTensor operator[](unsigned i) const {return {p+i};}
};
}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch {};
constexpr uint32_t kRelayFirstHopPosition=1U<<31;
}
namespace u=ep16;
struct Ep16RouteArgs { uint64_t relayRoute,mirrorTarget,mirrorLocal; };
using Packet=std::array<uint8_t,4096>;
std::map<uint64_t,Packet> memory;
bool busy[8]{},acquireQueued[8]{},loadEvent[8]{},initialized[8]{};
uint8_t* packetBase=nullptr;
unsigned loads=0,loadSets=0,loadWaits=0,firstInits=0,acquires=0,records=0;
unsigned sourceCopies=0;
struct AfterTokenProbe {
    unsigned calls=0;
    void Run() {assert(records==++calls);}
};
constexpr uint32_t epochValue=0xfffffff1U;
std::map<uint64_t,unsigned> writes;
std::vector<uint64_t> writeOrder;
void CopyOutGm(uint64_t address,AscendC::LocalTensor<uint8_t> packet,unsigned bytes) {
    assert(bytes==4096);unsigned slot=unsigned(packet.p-packetBase)/4096;
    assert(!loadEvent[slot] && !busy[slot]);
    Packet value;std::memcpy(value.data(),packet.p,4096);
    memory[address]=value;++writes[address];writeOrder.push_back(address);
}
void CopyInGm(uint64_t address,AscendC::LocalTensor<uint8_t> packet,unsigned bytes) {
    assert(bytes==4096 && memory.count(address));unsigned slot=unsigned(packet.p-packetBase)/4096;assert((!busy[slot] || acquireQueued[slot]) && !loadEvent[slot]);
    std::memcpy(packet.p,memory.at(address).data(),4096);
}
void WaitLocalRoute(uint64_t address,unsigned,AscendC::LocalTensor<uint8_t>,u::VectorEpoch&) {
    assert(memory.count(address));
}
struct LocalSenderIo {
    const u::BankLayout* mem;
    AscendC::LocalTensor<uint8_t> workspace;
    void Acquire(unsigned slot) {acquireQueued[slot]=true;++acquires;}
    void TokenLoaded(unsigned slot) {assert(!loadEvent[slot] && acquireQueued[slot]);loadEvent[slot]=true;++loadSets;}
    void WaitLoad(unsigned slot) {assert(loadEvent[slot]);loadEvent[slot]=false;busy[slot]=false;acquireQueued[slot]=false;++loadWaits;}
    void Record(unsigned slot) {assert(!busy[slot] && !loadEvent[slot]);busy[slot]=true;++records;}

};
void LoadEp16Token(LocalSenderIo& io,const u::LocalSenderLaunchArgs& a,
                   unsigned token,unsigned slot,bool firstUse) {
    io.Acquire(slot);assert(!loadEvent[slot]);
    if(firstUse) {assert(!initialized[slot]);initialized[slot]=true;++firstInits;}
    assert(initialized[slot]);++loads;sourceCopies+=4;
    auto* packet=io.workspace.p+u::kLocalTokenOffset+slot*4096;
    for(unsigned b=0;b<4096;++b)packet[b]=(a.rank*11+token*37+b*13)%251;
    for(unsigned fragment=0;fragment<8;++fragment)
        for(unsigned word=0;word<8;++word)std::memcpy(packet+fragment*512+480+word*4,&epochValue,4);
}
''' + issue + r'''
int main() {
    uint64_t peers[16];for(unsigned i=0;i<16;++i) peers[i]=(uint64_t(i)+1)<<40;
    unsigned savedCopies=0;
    for(unsigned bs:{32U,64U,128U,256U}) for(unsigned source=0;source<16;++source)
    for(bool largeSegment:{false,true}) {
        const u::BankLayout mem(bs,1);
        std::map<uint64_t,Packet> uncached;std::map<uint64_t,unsigned> uncachedWrites;
        unsigned uncachedCopies=0;
        for(unsigned strategy:{0U,1U,2U}) {
            const bool enabled=strategy!=0U;
            memory.clear();writes.clear();unsigned copies=0,mirrors=0;
            for(unsigned worker=0;worker<(largeSegment?1U:24U);++worker) {
                auto segment=u::Ep16TokenSegment(bs,worker);
                if(largeSegment) {segment.first=0;segment.count=bs;}
                std::array<uint8_t,u::kLocalWorkspaceBytes> buffer{};
                AscendC::LocalTensor<uint8_t> w{buffer.data()};packetBase=buffer.data()+u::kLocalTokenOffset;
                LocalSenderIo io{&mem,w};u::VectorEpoch epoch;u::NoSenderProfile trace;
                const Ep16RouteArgs routes{0,peers[source^2]+mem.mirror,peers[source^2]+mem.mirror};
                u::LocalSenderLaunchArgs args{0,0,0,0,uint64_t(peers),source,bs};
                std::fill(busy,busy+8,false);std::fill(acquireQueued,acquireQueued+8,false);std::fill(loadEvent,loadEvent+8,false);
                std::fill(initialized,initialized+8,false);
                loads=loadSets=loadWaits=firstInits=acquires=records=sourceCopies=0;
                std::vector<uint32_t> experts,local,relay;
                // Direct-only, relay-only, mixed, and invalid tokens in every full segment.
                for(unsigned t=0;t<segment.count;++t) {
                    bool first=true;
                    for(unsigned k=0;k<8;++k) {
                        unsigned token=segment.first+t,mode=token%4;
                        unsigned dest=mode==0?source:mode==1?((source^2)^4):(k%2?((source^2)^4):source);
                        unsigned expert=mode==3?UINT32_MAX:dest*24+k;
                        unsigned pos=t*8+k;experts.push_back(expert);
                        if(expert==UINT32_MAX)continue;
                        bool twoHop=((dest^source)&2) && dest/4!=source/4;
                        if(twoHop) {
                            relay.push_back(pos);
                            if(first) {local.push_back(pos|u::kRelayFirstHopPosition);first=false;++mirrors;}
                        } else local.push_back(pos);
                    }
                }
                unsigned slot=0;Ep16SourcePacketCache cache;cache.Init();
                auto* selected=strategy==1U?&cache:nullptr;
                AfterTokenProbe afterToken;
                writeOrder.clear();
                if(strategy==2U) {
                    IssueEp16MemTasks<Ep16MemPhase::SourceFused>(args,routes,source,segment.first,local.size(),
                        {experts.data()},{local.data()},w,epoch,io,slot,trace,nullptr,&afterToken);
                } else {
                IssueEp16MemTasks<Ep16MemPhase::FirstHop>(args,routes,source,segment.first,local.size(),
                    {experts.data()},{local.data()},w,epoch,io,slot,trace,selected);
                IssueEp16MemTasks<Ep16MemPhase::Direct>(args,routes,source,segment.first,local.size(),
                    {experts.data()},{local.data()},w,epoch,io,slot,trace,selected);
                }
                unsigned sourceLoads=loads;
                if(strategy==2U) {
                    unsigned expected=0;
                    for(unsigned t=0;t<segment.count;++t)expected+=(segment.first+t)%4!=3;
                    assert(sourceLoads==expected && records==expected && afterToken.calls==expected);
                    std::vector<uint64_t> expectedOrder;
                    for(unsigned t=0;t<segment.count;++t) {
                        bool firstHop=false;
                        for(unsigned task:local) {
                            if((task&~u::kRelayFirstHopPosition)/8!=t)continue;
                            if(task&u::kRelayFirstHopPosition)firstHop=true;
                            else {
                                const unsigned expert=experts[task];
                                expectedOrder.push_back(peers[expert/24]+mem.recv+
                                    u::LocalSlotOffset(expert%24,source,segment.first+t,bs));
                            }
                        }
                        if(firstHop)expectedOrder.push_back(routes.mirrorTarget+uint64_t(segment.first+t)*4096);
                    }
                    assert(writeOrder==expectedOrder);
                }
                assert(firstInits==std::min(sourceLoads,8U));
                IssueEp16MemTasks<Ep16MemPhase::Relay>(args,routes,source,segment.first,relay.size(),
                    {experts.data()},{relay.data()},w,epoch,io,slot,trace,selected);
                assert(sourceLoads==loads && sourceCopies==4*loads);
                assert(loadSets==loadWaits && loadWaits==records && acquires==records);
                for(unsigned i=0;i<8;++i) {io.Acquire(i);assert(!loadEvent[i]);}
                if(strategy==1U && largeSegment) {
                    // More than eight relay packets replace every tag with invalid.
                    assert(slot>8);
                    for(unsigned i=0;i<8;++i)assert(cache.tokens[i]==UINT32_MAX);
                }
                copies+=sourceCopies;
                for(unsigned pos=0;pos<experts.size();++pos) {
                    unsigned expert=experts[pos],token=segment.first+pos/8;
                    if(expert==UINT32_MAX)continue;
                    uint64_t dst=peers[expert/24]+mem.recv+u::LocalSlotOffset(expert%24,source,token,bs);
                    assert(writes.at(dst)==1);
                    const auto& packet=memory.at(dst);
                    for(unsigned b=0;b<4096;++b) {
                        uint8_t expected=(source*11+token*37+b*13)%251;
                        if(b%512>=480)expected=reinterpret_cast<const uint8_t*>(&epochValue)[b%4];
                        assert(packet[b]==expected);
                    }
                }
            }
            unsigned outputs=0;for(auto& e:writes) {assert(e.second==1);++outputs;}
            assert(outputs==bs/4*3*8+mirrors);
            if(!enabled) {uncached=memory;uncachedWrites=writes;uncachedCopies=copies;}
            else {
                assert(memory==uncached && writes==uncachedWrites && copies<=uncachedCopies);
                if(!largeSegment && bs<=128)assert(copies<uncachedCopies);
                savedCopies+=uncachedCopies-copies;
            }
        }
    }
    assert(savedCopies>0);
}
''')


def test_route_published_once_to_both_destinations(tmp_path):
    text = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_io.hpp').read_text()
    begin = text.index('template<class Trace>\n__aicore__ inline void PublishLocalRoute(')
    method = text[begin:text.index('// One complete epoch sample;', begin)]
    run_cpp(tmp_path, r'''
#define PIPE_V 0
namespace AscendC {
enum class HardEvent { MTE2_V,V_MTE3,MTE3_S };
template<class T> struct LocalTensor {
    T* p;
    LocalTensor operator[](unsigned n) const {return {p+n};}
    template<class U> LocalTensor<U> ReinterpretCast() const {return {reinterpret_cast<U*>(p)};}
};
template<class T> void Duplicate(LocalTensor<T> d,T value,unsigned n) {std::fill(d.p,d.p+n,value);}
template<int> void PipeBarrier() {}
}
struct Pending { uint64_t address;const uint8_t* source;unsigned bytes; };
std::vector<Pending> pending;
unsigned reads=0,readBytes=0,drains=0;
bool vectorReady=false;
namespace deep_ep::ubx_ep16 {
template<AscendC::HardEvent E> void Sync() {
    if constexpr(E==AscendC::HardEvent::V_MTE3) vectorReady=true;
    if constexpr(E==AscendC::HardEvent::MTE3_S) {
        assert(pending.size()==2);
        for(auto copy:pending)std::memcpy(reinterpret_cast<void*>(copy.address),copy.source,copy.bytes);
        pending.clear();++drains;
    }
}
struct VectorEpoch {
    uint32_t value;unsigned copies=0;
    void Copy(AscendC::LocalTensor<uint32_t> dst,unsigned n) {
        ++copies;std::fill(dst.p,dst.p+n,value);
    }
};
}
namespace u=ep16;
void CopyLocalRouteBlocks(uint64_t address,AscendC::LocalTensor<uint8_t> dest,
                          unsigned count,unsigned bytes,unsigned gmGap,unsigned ubGap) {
    ++reads;readBytes+=count*bytes;
    for(unsigned i=0;i<count;++i)
        std::memcpy(dest.p+i*(bytes+ubGap*32),reinterpret_cast<const void*>(address+i*(bytes+gmGap)),bytes);
}
void CopyRouteIn(uint64_t address,AscendC::LocalTensor<uint8_t> dest,unsigned bytes) {
    ++reads;readBytes+=bytes;std::memcpy(dest.p,reinterpret_cast<const void*>(address),bytes);
}
void CopyRouteOut(uint64_t address,AscendC::LocalTensor<uint8_t> source,unsigned bytes) {
    assert(vectorReady);pending.push_back({address,source.p,bytes});
}
''' + method + r'''
int main() {
    for(unsigned bs:{32U,64U,128U}) for(unsigned epochValue:{1U,17U,UINT32_MAX}) {
        std::vector<uint32_t> input(bs*8);
        for(unsigned i=0;i<input.size();++i) input[i]=(i*31+bs)%384;
        unsigned bytes=u::LocalRouteCopySlotBytes(bs),fragments=u::LocalRouteFragmentCount(bs);
        std::vector<uint32_t> scratch(bytes/4,0xdeadbeef),local(bytes/4,0xabcdef),peer(bytes/4,0x123456);
        u::VectorEpoch epoch{epochValue};u::NoSenderProfile trace;
        reads=readBytes=drains=0;vectorReady=false;
        PublishLocalRoute(uint64_t(input.data()),uint64_t(local.data()),uint64_t(peer.data()),bs,
            {reinterpret_cast<uint8_t*>(scratch.data())},epoch,trace);
        assert(pending.empty() && drains==1 && reads==2);
        assert(readBytes==bs*32 && epoch.copies==fragments && local==peer);
        for(unsigned f=0;f<fragments;++f) {
            for(unsigned i=0;i<120;++i) {
                unsigned original=f*120+i;
                assert(local[f*128+i]==(original<input.size()?input[original]:0));
            }
            for(unsigned i=120;i<128;++i) assert(local[f*128+i]==epochValue);
        }
        // The function has drained both writes; immediate workspace reuse is safe.
        auto saved=local;std::fill(scratch.begin(),scratch.end(),0);
        assert(local==saved && peer==saved);
    }
}
''')


def test_receiver_identity_is_optional_without_changing_payload_or_lifetime(tmp_path):
    header = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_ep16/receiver_engine.h').read_text()
    start = header.index('template<bool PrepareIdentity=true,class IO,class Trace,class Output>')
    end = header.index('template<class IO,class Trace>\n__aicore__ inline uint32_t RunReceiverWork', start)
    loop = header[start:end]
    run_cpp(tmp_path, r'''
#define __aicore__
namespace AscendC {
template<class T> struct LocalTensor {
    unsigned char* p;
    LocalTensor operator[](unsigned i) const { return {p+i*sizeof(T)}; }
    template<class U> LocalTensor<U> ReinterpretCast() const { return {p}; }
    T GetValue(unsigned i) const { T v;std::memcpy(&v,p+i*sizeof(T),sizeof(T));return v; }
    void SetValue(unsigned i,T v) const { std::memcpy(p+i*sizeof(T),&v,sizeof(T)); }
};
}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch {};
static unsigned tails=0;
void PrepareReceiverTail(AscendC::LocalTensor<uint8_t> w,unsigned r,unsigned t,unsigned k,unsigned e) {
    ++tails;unsigned v[]={e,r,t,k};std::memcpy(w.p+kReceiverIdentityOffset,v,sizeof(v));
}
struct TestIO {
    unsigned char* w;unsigned acquired=0,loads=0,waits=0,records=0,outputs=0;bool busy[8]{};
    void Acquire(unsigned slot) { busy[slot]=false;++acquired; }
    void BeforeTail() {}
    void Load(uint64_t address,unsigned offset,unsigned channel) {
        assert(!busy[channel]);std::memcpy(w+offset,reinterpret_cast<void*>(address),kSlotBytes);++loads;
    }
    void WaitLoad(unsigned) { ++waits; }
    void Record(unsigned slot) { assert(!busy[slot]);busy[slot]=true;++records; }
};
struct TestTrace { template<class... T> void Mark(T...) const {} };
template<class IO> uint64_t CheckReceiverTasks(IO&,const ReceiverLaunchArgs&,
    const AscendC::LocalTensor<uint8_t>&,const AscendC::LocalTensor<uint32_t>&,
    unsigned count,unsigned,VectorEpoch*,const ReceiverUbLayout&) {
    return count==8?UINT64_MAX:(uint64_t(1)<<(count*8))-1;
}
struct TestOutput {
    TestIO& io;std::vector<unsigned char>& result;
    unsigned Row(unsigned,unsigned relative) const { return relative; }
    void operator()(unsigned,unsigned offset,unsigned count,const unsigned* rows) {
        for(unsigned i=0;i<count;++i) {
            auto* src=io.w+offset+i*kSlotBytes;
            auto* dst=result.data()+rows[i]*(kHiddenBytes+kScaleBytes);
            std::memcpy(dst,src,kHiddenBytes+kScaleBytes);++io.outputs;
        }
    }
};
''' + loop + r'''
}
int main() {
    for(unsigned bs:{32U,64U,128U}) for(unsigned tasks:{0U,1U,7U,8U,9U,17U}) {
        ep16::ReceiverUbLayout layout(bs,1);std::vector<unsigned char> input(tasks*ep16::kSlotBytes);
        for(unsigned i=0;i<input.size();++i) input[i]=(i*13+17)%251;
        std::vector<unsigned char> expected(tasks*(ep16::kHiddenBytes+ep16::kScaleBytes));
        for(unsigned i=0;i<tasks;++i) std::memcpy(expected.data()+i*3696,input.data()+i*4096,3696);
        for(bool prepare:{true,false}) {
            std::vector<unsigned char> workspace(layout.bytes,0xa5),result(expected.size(),0);
            AscendC::LocalTensor<uint8_t> w{workspace.data()};
            auto pending=w[layout.pending].ReinterpretCast<uint32_t>();
            auto directory=w[layout.directory].ReinterpretCast<uint32_t>();
            for(unsigned i=0;i<tasks;++i) {
                pending.SetValue(i,i);directory.SetValue(4*i,i);directory.SetValue(4*i+1,i);
                directory.SetValue(4*i+2,3*bs+i);directory.SetValue(4*i+3,i%8);
            }
            ep16::ReceiverLaunchArgs a{};a.recvBuffer=uint64_t(input.data());a.bs=bs;a.rank=2;
            ep16::TestIO io{workspace.data()};ep16::TestOutput output{io,result};ep16::tails=0;
            if(prepare) ep16::CopyReceiverPayloads(io,a,w,layout,tasks,ep16::TestTrace{},0,nullptr,output);
            else ep16::CopyReceiverPayloads<false>(io,a,w,layout,tasks,ep16::TestTrace{},0,nullptr,output);
            assert(result==expected);assert(ep16::tails==(prepare?tasks:0));
            assert(io.acquired==tasks && io.loads==tasks && io.waits==tasks && io.records==tasks && io.outputs==tasks);
        }
    }
}
''')


def test_receiver_direct_payload_events_and_release(tmp_path):
    header = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_io.hpp').read_text()
    header = header[header.index('struct ReceiverDeviceIo {'):]

    def method(name):
        start = header.index('    __aicore__ inline void ' + name + '(')
        body = header.index('{', start)
        depth = 1
        end = body + 1
        while depth:
            depth += (header[end] == '{') - (header[end] == '}')
            end += 1
        return header[start:end]

    fields = header[header.index('{') + 1:header.index('    __aicore__ inline void Init(')]
    methods = '\n'.join(method(name) for name in (
        'Init', 'BeginTokens', 'Sample', 'SampleToVector', 'Acquire', 'Load',
        'WaitLoad', 'OutputDense', 'Record', 'Flush', 'Finish'))
    run_cpp(tmp_path, r'''
#define __aicore__
#define __gm__
namespace AscendC {
enum class HardEvent { MTE3_MTE2,MTE2_MTE3,MTE2_V,V_MTE3,MTE3_V,MTE3_S,Count };
constexpr unsigned events=unsigned(HardEvent::Count);
struct Dma {uint8_t* dst;const uint8_t* src;unsigned bytes;};
std::vector<Dma> input,output;
unsigned inputDone=0,outputDone=0,sets[events]{},waits[events]{},peak[events]{};
bool owned[events][8]{},signaled[events][8]{};
unsigned tickets[events][8]{};
void Complete(std::vector<Dma>& queue,unsigned& done,unsigned until) {
    while(done<until) {auto d=queue[done++];std::memcpy(d.dst,d.src,d.bytes);}
}
struct TPipe {
    template<HardEvent E> int AllocEventID() {
        unsigned e=unsigned(E),count=0;for(bool v:owned[e])count+=v;
        assert(count<8);peak[e]=std::max(peak[e],count+1);
        for(unsigned i=0;i<8;++i)if(!owned[e][i]) {owned[e][i]=true;return i;}
        return -1;
    }
    template<HardEvent E> void ReleaseEventID(int id) {
        unsigned e=unsigned(E);assert(id>=0 && id<8 && owned[e][id] && !signaled[e][id]);
        owned[e][id]=false;
    }
};
template<HardEvent E> void SetFlag(int id) {
    unsigned e=unsigned(E);assert(id>=0 && id<8 && owned[e][id] && !signaled[e][id]);
    signaled[e][id]=true;++sets[e];
    tickets[e][id]=E==HardEvent::MTE3_MTE2?output.size():input.size();
}
template<HardEvent E> void WaitFlag(int id) {
    unsigned e=unsigned(E);assert(id>=0 && id<8 && owned[e][id] && signaled[e][id]);
    signaled[e][id]=false;++waits[e];
    if constexpr(E==HardEvent::MTE3_MTE2) Complete(output,outputDone,tickets[e][id]);
    if constexpr(E==HardEvent::MTE2_MTE3 || E==HardEvent::MTE2_V)
        Complete(input,inputDone,tickets[e][id]);
}
template<class T> struct LocalTensor {
    T* p;LocalTensor operator[](unsigned n) const {return {p+n};}
};
template<class T> struct GlobalTensor {
    T* p;void SetGlobalBuffer(T* ptr,unsigned) {p=ptr;}
};
struct DataCopyExtParams {uint16_t count;unsigned bytes,srcStride,dstStride,reserved;};
template<class T> struct DataCopyPadExtParams {bool pad;unsigned left,right;T value;};
void DataCopyPad(LocalTensor<uint8_t> dst,GlobalTensor<uint8_t> src,DataCopyExtParams p,
                 DataCopyPadExtParams<uint8_t>) {
    // Overwriting a UB slot before its output completes is an error, even if values happen to match.
    for(unsigned i=0;i<p.count;++i) {
        auto* target=dst.p+i*((p.bytes+31)/32*32+p.dstStride*32);
        for(unsigned q=outputDone;q<output.size();++q)
            assert(target+p.bytes<=output[q].src || target>=output[q].src+output[q].bytes);
        input.push_back({target,src.p+i*(p.bytes+p.srcStride),p.bytes});
    }
}
}
namespace deep_ep::ubx_ep16 {
template<AscendC::HardEvent E> void Sync() {
    // Finish must reuse an owned MTE2_MTE3 ID, rather than allocate a ninth one.
    static_assert(E==AscendC::HardEvent::MTE3_S);
    assert(AscendC::inputDone==AscendC::input.size());
    AscendC::Complete(AscendC::output,AscendC::outputDone,AscendC::output.size());
}
}
namespace u=ep16;
struct DispatchContext {uint8_t* expand_x;uint8_t* dynamic_scales;};
void CopyOutGm(uint64_t dst,AscendC::LocalTensor<uint8_t> src,unsigned bytes) {
    assert(AscendC::inputDone==AscendC::input.size());
    AscendC::output.push_back({reinterpret_cast<uint8_t*>(dst),src.p,bytes});
}
struct Device {
''' + fields + methods + r'''
};
int main() {
    using namespace AscendC;
    for(unsigned tasks:{0U,1U,7U,8U,9U,17U}) {
        input.clear();output.clear();inputDone=outputDone=0;
        std::fill(sets,sets+events,0);std::fill(waits,waits+events,0);
        std::vector<uint8_t> source(tasks*u::kSlotBytes),workspace(9*u::kSlotBytes,0xa5);
        std::vector<uint8_t> hidden(tasks*u::kHiddenBytes+32,0xd3),scales(tasks*u::kScaleBytes+32,0xd3);
        auto expectedHidden=hidden,expectedScales=scales;
        for(unsigned t=0;t<tasks;++t) {
            std::vector<uint8_t> packed(3840);
            for(unsigned b=0;b<packed.size();++b)packed[b]=(t*37+b*13+17)%251;
            for(unsigned block=0;block<8;++block)
                std::memcpy(source.data()+t*u::kSlotBytes+block*512,packed.data()+block*480,480);
            std::memcpy(expectedHidden.data()+t*u::kHiddenBytes,packed.data(),u::kHiddenBytes);
            std::memcpy(expectedScales.data()+t*u::kScaleBytes,packed.data()+u::kHiddenBytes,u::kScaleBytes);
        }
        TPipe pipe;DispatchContext ctx{hidden.data(),scales.data()};Device io{};
        io.workspace={workspace.data()};io.pipe=&pipe;io.ctx=&ctx;io.Init();io.BeginTokens();
        assert(peak[unsigned(HardEvent::MTE2_MTE3)]==8);
        // Sampling has its own Vector notification and cannot consume a payload event.
        std::vector<uint8_t> sample(4096,0x7b);
        io.Sample(uint64_t(sample.data()),8*u::kSlotBytes);
        io.SampleToVector();
        assert(waits[unsigned(HardEvent::MTE2_V)]==1);
        assert(waits[unsigned(HardEvent::MTE2_MTE3)]==0);
        for(unsigned i=0;i<256;++i)assert(workspace[8*u::kSlotBytes+i]==0x7b);
        for(unsigned t=0;t<tasks;++t) {
            unsigned slot=t%8;io.Acquire(slot);
            io.Load(uint64_t(source.data()+t*u::kSlotBytes),slot*u::kSlotBytes,slot);
            assert(inputDone<input.size()); // No eager DMA in this model.
            io.WaitLoad(slot);
            assert(waits[unsigned(HardEvent::MTE2_MTE3)]==t+1);
            io.OutputDense(0,slot*u::kSlotBytes,1,&t);io.Record(slot);
        }
        if(tasks)assert(outputDone<output.size());
        io.Finish();
        assert(hidden==expectedHidden && scales==expectedScales && io.pending==0);
        assert(waits[unsigned(HardEvent::MTE2_MTE3)]==tasks+1);
        assert(waits[unsigned(HardEvent::MTE3_MTE2)]==tasks);
        assert(waits[unsigned(HardEvent::MTE2_V)]==1);
        assert(waits[unsigned(HardEvent::V_MTE3)]==0 && waits[unsigned(HardEvent::MTE3_V)]==0);
        for(unsigned e=0;e<events;++e) {
            assert(sets[e]==waits[e]);
            for(unsigned i=0;i<8;++i)assert(!owned[e][i] && !signaled[e][i]);
        }
    }
}
''')


def test_source_issue_precedes_relay_planning(tmp_path):
    header = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_send.hpp').read_text()
    copy = header[header.index('__aicore__ inline void CopyEp16RelaySegment'):header.index('// 跨区路由副本')]
    plan = copy + header[header.index('struct Ep16SendPlan {'):header.rfind('\n}')]
    cache = header[header.index('struct Ep16SourcePacketCache {'):header.index('template<Ep16MemPhase Phase')]
    layout = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_ep16/ep16_send_plan.h').read_text()
    constants = layout[layout.index('constexpr uint32_t kEp16SegmentTokens='):layout.index('template<bool Relay>')]
    run_cpp(tmp_path, r'''
namespace AscendC {
template<class T> struct LocalTensor {
    T* p;LocalTensor operator[](unsigned n) const {return {p+n};}
    template<class U> LocalTensor<U> ReinterpretCast() const {return {reinterpret_cast<U*>(p)};}
};
}
namespace u=ep16;
std::vector<unsigned> events;
bool sourceEmpty=false,relayEmpty=false,earlyReady=false,owned=false,signaled=false;
unsigned probes=0,earlyWaits=0;
unsigned sourceCount=0,relayCount=0;
uint8_t* base=nullptr;
std::vector<uint8_t> live;
void CheckPackets() {
    assert(std::equal(live.begin(),live.end(),base+u::kLocalTokenOffset));
}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch {};
''' + constants + r'''
template<bool Relay>
unsigned BuildEp16SegmentTasks(AscendC::LocalTensor<uint8_t> workspace,
    AscendC::LocalTensor<uint32_t> routes,AscendC::LocalTensor<uint32_t> tasks,
    Ep16Segment segment,unsigned rank) {
    assert(workspace.p==base && rank==(Relay?5U^kRelayPairedRankBit:5U));
    assert(reinterpret_cast<uint8_t*>(routes.p)==base+(Relay?kEp16RelayRoutes:kEp16SourceRoutes));
    assert(reinterpret_cast<uint8_t*>(tasks.p)==base+(Relay?kEp16RelayTasks:kEp16SourceTasks));
    unsigned count=(Relay?relayEmpty:sourceEmpty)?0:segment.count*kTopK;
    for(unsigned i=0;i<count;++i)tasks.p[i]=i;
    std::fill(base+kEp16PlanPositions,base+kEp16PlanMask+32,0x6c);
    events.push_back(Relay?5:1);CheckPackets();
    (Relay?relayCount:sourceCount)=count;return count;
}
}
struct Ep16RouteArgs {uint64_t relayRoute=0,mirrorTarget=0,mirrorLocal=0;};
namespace AscendC {
enum class HardEvent {MTE2_S};
template<HardEvent E> void SetFlag(int) {assert(owned && !signaled);signaled=true;}
template<HardEvent E> void WaitFlag(int) {assert(owned && signaled);signaled=false;++earlyWaits;}
}
struct Pipe {
    template<AscendC::HardEvent E>int AllocEventID(){assert(!owned);owned=true;return 3;}
    template<AscendC::HardEvent E>void ReleaseEventID(int id){assert(id==3 && owned && !signaled);owned=false;}
};
Pipe* GetTPipePtr(){static Pipe p;return &p;}
bool TryLocalRoute(uint64_t,unsigned,const AscendC::LocalTensor<uint8_t>&,u::VectorEpoch&) {
    assert(events==std::vector<unsigned>({0,1,2,3}));++probes;CheckPackets();return earlyReady;
}
void CopyRouteIn(uint64_t,AscendC::LocalTensor<uint8_t> dst,unsigned bytes) {
    std::fill(dst.p,dst.p+bytes,0x37);CheckPackets();
}
struct Trace {template<class... T> void Mark(T...) {}};
void ReadGm(uint64_t address,AscendC::LocalTensor<uint8_t> dst,unsigned bytes) {
    events.push_back(0);std::memcpy(dst.p,reinterpret_cast<void*>(address),bytes);
}
void ReadEp16RelaySegment(const Ep16RouteArgs&,u::Ep16Segment segment,
    AscendC::LocalTensor<uint8_t> dst,AscendC::LocalTensor<uint8_t> scratch,u::VectorEpoch&,Trace&) {
    // This is the potentially blocking relay wait; the fused source issue must precede it.
    assert(events==std::vector<unsigned>({0,1,2,3}));events.push_back(6);
    assert(dst.p==base+u::kEp16RelayRoutes && scratch.p==base+u::kLocalIndexOffset);
    assert(scratch.p+512<=base+u::kLocalTokenOffset);
    std::fill(dst.p,dst.p+u::LocalRouteBytes(segment.count),0x37);
    std::fill(scratch.p,scratch.p+512,0x91);CheckPackets();
}
struct LocalSenderIo {
    AscendC::LocalTensor<uint8_t> workspace,packet;
    const u::BankLayout* mem;u::VectorEpoch* epoch;
    void BeginTokens() {events.push_back(2);}
    void FinishTokenLoads() {events.push_back(8);}
    void FinishTokenWrites() {events.push_back(9);CheckPackets();}
};
enum class Ep16MemPhase { FirstHop,Direct,Relay,SourceFused };
''' + cache + r'''
unsigned* sharedSlot=nullptr;Ep16SourcePacketCache* sharedCache=nullptr;LocalSenderIo* sharedIo=nullptr;
template<Ep16MemPhase Phase,class T,class AfterToken=Ep16NoAfterToken>
void IssueEp16MemTasks(const u::LocalSenderLaunchArgs&,const Ep16RouteArgs&,unsigned source,
    unsigned,unsigned count,AscendC::LocalTensor<uint32_t>,AscendC::LocalTensor<uint32_t>,
    AscendC::LocalTensor<uint8_t>,u::VectorEpoch&,LocalSenderIo& io,unsigned& slot,T&,
    Ep16SourcePacketCache* cache,AfterToken* afterToken=nullptr) {
    assert(cache==nullptr);
    if constexpr(Phase==Ep16MemPhase::SourceFused) {
        assert(events==std::vector<unsigned>({0,1,2}));events.push_back(3);
        assert(slot==0 && count==sourceCount && source==5);
        sharedSlot=&slot;sharedCache=cache;sharedIo=&io;
        if(count) slot=2;
    } else {
        static_assert(Phase==Ep16MemPhase::Relay);
        assert(&slot==sharedSlot && cache==sharedCache && &io==sharedIo);
        const std::vector<unsigned> expected=(earlyReady && !sourceEmpty)?std::vector<unsigned>{0,1,2,3,5}:std::vector<unsigned>{0,1,2,3,6,5};
        assert(events==expected);events.push_back(7);
        assert(slot==(sourceCount?2U:0U) && count==relayCount && source==(5U^u::kRelayPairedRankBit));
        CheckPackets();
    }
    if constexpr(Phase!=Ep16MemPhase::Relay) {
        if(count) {
            std::fill(io.packet.p,io.packet.p+u::kLocalSlotBytes,uint8_t(events.back()));
            live.assign(io.packet.p,io.packet.p+8*u::kLocalSlotBytes);
            if(afterToken)afterToken->Run();
        }
    }
}
''' + plan + r'''
int main() {
    for(bool tryReady:{false,true})for(unsigned bs:{32U,64U,128U,256U})for(bool emptySource:{false,true})for(bool emptyRelay:{false,true}) {
        sourceEmpty=emptySource;relayEmpty=emptyRelay;earlyReady=tryReady;events.clear();probes=earlyWaits=0;owned=signaled=false;
        std::vector<uint8_t> workspace(u::kLocalWorkspaceBytes,0xa5),routes(bs*32,0x13);
        base=workspace.data();live.assign(base+u::kLocalTokenOffset,base+u::kLocalTokenOffset+8*u::kLocalSlotBytes);
        AscendC::LocalTensor<uint8_t> w{base};u::LocalSenderLaunchArgs args{};
        args.bs=bs;args.rank=5;args.expertIds=uint64_t(routes.data());
        u::BankLayout mem(bs,1);u::VectorEpoch epoch;Trace trace;
        auto prepared=PrepareEp16Source(args,0,w,trace);
        assert(prepared.sourceCount==sourceCount && events==std::vector<unsigned>({0,1}));
        SendEp16Mem(args,Ep16RouteArgs{},mem,prepared,w,epoch,trace);
        const bool used=earlyReady && !sourceEmpty;
        const std::vector<unsigned> expected=used?std::vector<unsigned>{0,1,2,3,5,7,8,9}:std::vector<unsigned>{0,1,2,3,6,5,7,8,9};
        assert(events==expected && probes==unsigned(!sourceEmpty) && earlyWaits==unsigned(used));
        assert(!owned && !signaled);
    }
}
''')
