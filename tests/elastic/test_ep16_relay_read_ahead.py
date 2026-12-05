"""Exercise the production one-shot epoch probe and deferred route-read owner."""
from pathlib import Path
from tests.elastic.test_ubx_ep16 import run_cpp

ROOT = Path(__file__).resolve().parents[2]


def test_actual_one_shot_probe_and_deferred_segment_read(tmp_path):
    io = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_io.hpp').read_text()
    probe = io[io.index('__aicore__ inline bool TryLocalRoute('):io.index('__aicore__ inline void WaitLocalRoute(')]
    send = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_send.hpp').read_text()
    copy = send[send.index('__aicore__ inline void CopyEp16RelaySegment('):send.index('// 跨区路由副本')]
    state = send[send.index('struct Ep16RelayReadAhead {'):send.index('template<class Trace>\n__aicore__ inline Ep16SendPlan PrepareEp16Source')]
    layout = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_ep16/ep16_send_plan.h').read_text()
    constants = layout[layout.index('constexpr uint32_t kEp16SegmentTokens='):layout.index('template<bool Relay>')]
    # Compile real production bodies, replacing only CANN tensor/DMA/event endpoints.
    run_cpp(tmp_path, r'''
#define PIPE_V 0
namespace AscendC {
enum class HardEvent {V_MTE2,MTE2_V,V_S,MTE2_S};
constexpr unsigned directions=4;
bool owned[directions][8]{},signal[directions][8]{};
unsigned ticket[directions][8]{};
struct Copy {uint8_t* dst;const uint8_t* src;unsigned bytes;};
std::vector<Copy> copies;
unsigned copied=0,probes=0;
template<class T>struct LocalTensor {
    T* p;LocalTensor operator[](unsigned n)const{return {p+n};}
    template<class U>LocalTensor<U>ReinterpretCast()const{return {reinterpret_cast<U*>(p)};}
};
struct TPipe {
    template<HardEvent E>int AllocEventID(){
        for(unsigned i=0;i<8;++i)if(!owned[unsigned(E)][i] && !signal[unsigned(E)][i]) {owned[unsigned(E)][i]=true;return i;}
        assert(false);return -1;
    }
    int FetchEventID(HardEvent e){
        for(unsigned i=0;i<8;++i)if(!owned[unsigned(e)][i] && !signal[unsigned(e)][i])return i;
        assert(false);return -1;
    }
    template<HardEvent E>void ReleaseEventID(int id){assert(owned[unsigned(E)][id] && !signal[unsigned(E)][id]);owned[unsigned(E)][id]=false;}
};
template<HardEvent E>void SetFlag(int id){
    assert(!signal[unsigned(E)][id]);signal[unsigned(E)][id]=true;ticket[unsigned(E)][id]=copies.size();
}
template<HardEvent E>void WaitFlag(int id){
    assert(signal[unsigned(E)][id]);signal[unsigned(E)][id]=false;
    if constexpr(E==HardEvent::MTE2_S)while(copied<ticket[unsigned(E)][id]) {
        auto copy=copies[copied++];std::memcpy(copy.dst,copy.src,copy.bytes);
    }
}
template<class T>void Duplicate(LocalTensor<T> t,T value,unsigned n){std::fill(t.p,t.p+n,value);}
template<int>void PipeBarrier(){}
struct GatherMaskParams {unsigned a,b,c,d;};
void GatherMask(LocalTensor<uint32_t> dst,LocalTensor<uint32_t> src,LocalTensor<uint32_t> packed,
    bool,unsigned words,GatherMaskParams,uint64_t& count){
    count=0;const auto* mask=reinterpret_cast<const uint8_t*>(packed.p);
    for(unsigned i=0;i<words;++i)if(mask[i/8]&(1U<<(i%8)))dst.p[count++]=src.p[i];
}
}
AscendC::TPipe* GetTPipePtr(){static AscendC::TPipe pipe;return &pipe;}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch {uint32_t value;};
template<AscendC::HardEvent E>void Sync(){
    int id=GetTPipePtr()->FetchEventID(E);AscendC::SetFlag<E>(id);AscendC::WaitFlag<E>(id);
}
void MatchEpoch(AscendC::LocalTensor<uint8_t> mask,AscendC::LocalTensor<uint32_t> flags,
    unsigned lanes,uint32_t,VectorEpoch* epoch){
    std::fill(mask.p,mask.p+(lanes+7)/8,0);
    for(unsigned i=0;i<lanes;++i)if(flags.p[i]==epoch->value)mask.p[i/8]|=1U<<(i%8);
}
}
namespace u=ep16;
struct Ep16RouteArgs {uint64_t relayRoute,mirrorTarget,mirrorLocal;};
const uint8_t* gmBegin=nullptr;const uint8_t* gmEnd=nullptr;
void CopyLocalRouteBlocks(uint64_t address,AscendC::LocalTensor<uint8_t> dst,unsigned count,
    unsigned bytes,unsigned gap,unsigned ubGap){
    ++AscendC::probes;assert(bytes==32 && gap==480 && ubGap==0);
    for(unsigned i=0;i<count;++i){
        auto* src=reinterpret_cast<const uint8_t*>(address)+i*(bytes+gap);
        assert(src>=gmBegin && src+bytes<=gmEnd);std::memcpy(dst.p+i*bytes,src,bytes);
    }
}
void CopyRouteIn(uint64_t address,AscendC::LocalTensor<uint8_t> dst,unsigned bytes){
    auto* src=reinterpret_cast<const uint8_t*>(address);
    assert(src>=gmBegin && src+bytes<=gmEnd);
    assert(unsigned(src-gmBegin)%512+bytes<=480); // Never copy route epoch bytes as payload.
    AscendC::copies.push_back({dst.p,src,bytes});
}
namespace deep_ep::ubx_ep16 {
''' + constants + r'''
}
''' + probe + copy + state + r'''
int main(){
    using namespace AscendC;
    for(unsigned bs:{32U,64U,128U,256U})for(uint32_t epochValue:{1U,0xfffffff1U}) {
        const unsigned pages=u::LocalRouteFragmentCount(bs);
        std::vector<uint8_t> gm(pages*512,0);
        gmBegin=gm.data();gmEnd=gm.data()+gm.size();
        for(unsigned token=0;token<bs;++token)for(unsigned byte=0;byte<32;++byte)
            gm[token/15*512+(token%15)*32+byte]=(token*7+byte*3)%251;
        for(unsigned page=0;page<pages;++page)for(unsigned word=0;word<8;++word)
            std::memcpy(gm.data()+page*512+480+word*4,&epochValue,4);
        for(unsigned worker=0;worker<24;++worker){
            const auto segment=u::Ep16TokenSegment(bs,worker);
            const unsigned first=segment.first/15,last=(segment.first+segment.count-1)/15;
            const unsigned flagWords=(last-first+1)*8;
            for(unsigned bad=0;bad<=flagWords;++bad){
                copies.clear();copied=probes=0;
                if(bad<flagWords){uint32_t stale=epochValue^1U;
                    std::memcpy(gm.data()+(first+bad/8)*512+480+(bad%8)*4,&stale,4);}
                std::vector<uint8_t> mem(65536,0xa5);const auto original=mem;
                const LocalTensor<uint8_t> w{mem.data()};
                u::VectorEpoch epoch{epochValue};Ep16RouteArgs routes{uint64_t(gm.data()),0,0};
                Ep16RelayReadAhead read{routes,segment,w,epoch};
                read.Run();assert(probes==1);read.Run();assert(probes==1);
                const bool ready=bad==flagWords;
                assert((read.event>=0)==ready && read.attempted);
                assert(std::equal(mem.begin()+u::kEp16RelayRoutes,mem.begin()+u::kEp16RelayRoutes+segment.count*32,original.begin()+u::kEp16RelayRoutes));
                if(ready){
                    assert(copied==0 && copies.size()==last-first+1);
                    const int event=read.event;
                    // A temporary same-direction sync must not consume the owned read receipt.
                    u::Sync<HardEvent::MTE2_S>();assert(owned[unsigned(HardEvent::MTE2_S)][event] && signal[unsigned(HardEvent::MTE2_S)][event]);
                } else assert(copies.empty());
                assert(read.Complete()==ready && !read.Complete());
                for(unsigned n=0;n<segment.count*32;++n){
                    const unsigned token=segment.first+n/32,byte=n%32;
                    assert(mem[u::kEp16RelayRoutes+n]==(ready?uint8_t((token*7+byte*3)%251):uint8_t(0xa5)));
                }
                assert(std::equal(mem.begin(),mem.begin()+u::kEp16RelayRoutes,original.begin()));
                assert(std::equal(mem.begin()+u::kEp16SourceTasks,mem.begin()+u::kLocalIndexOffset,original.begin()+u::kEp16SourceTasks));
                assert(std::equal(mem.begin()+u::kLocalTokenOffset,mem.end(),original.begin()+u::kLocalTokenOffset));
                for(unsigned e=0;e<directions;++e)for(unsigned i=0;i<8;++i)assert(!owned[e][i] && !signal[e][i]);
                if(bad<flagWords)std::memcpy(gm.data()+(first+bad/8)*512+480+(bad%8)*4,&epochValue,4);
            }
        }
    }
}
''')
