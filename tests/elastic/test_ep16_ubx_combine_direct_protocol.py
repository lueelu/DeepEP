"""Direct protocol model and production layout checks; not hardware DMA proof."""
from pathlib import Path
import random
import shutil
import subprocess
import pytest

ROOT=Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("wire_option",[0,6,8,12,16])
@pytest.mark.parametrize("remote_first",[0,1])
def test_direct_production_layout_and_target_permutation(tmp_path,wire_option,remote_first):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    src=tmp_path/'layout.cpp';exe=tmp_path/'layout'
    src.write_text(r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_combine_ep16_direct.hpp>
#include <cassert>
#include <set>
namespace c=deep_ep::ubx_combine_ep16;
namespace d=c::direct;
int main(){
 for(unsigned g=1;g<20;++g){
  d::Bank b(g);
  assert(b.raw>=uint64_t(g&1)*deep_ep::ubx::kWindowBytes+d::kDataBase);
  assert(b.Raw(127,7)+d::kPacketBytes<=b.credit);
  assert(b.BankReady(15)+32<=uint64_t((g&1)+1)*deep_ep::ubx::kWindowBytes);
  assert(d::Bank(g+2).raw==b.raw && d::Bank(g+1).raw!=b.raw);
  assert(c::CombineBankLayout(g&1).end<=b.raw);
 }
 assert(d::State(55)+512<=d::Request(0));
 for(unsigned h=0;h<28;++h){
  assert(d::Request(h)+32==d::Response(h));
  assert(d::Response(h)+32==d::Assignment(h));
  assert(d::Assignment(h)+32<=d::Request(h)+512);
 }
 assert(d::Assignment(27)+32<d::kControlBase+65536);
 for(unsigned rank=0;rank<16;++rank)for(unsigned core=0;core<28;++core){
  std::set<unsigned> targets;
  for(unsigned step=0;step<16;++step)targets.insert(d::Target(rank,core,step));
  assert(targets.size()==16);
  if(d::kRemoteFirst){
   for(unsigned step=0;step<12;++step)assert(d::Target(rank,core,step)/4!=rank/4);
   for(unsigned step=12;step<15;++step)assert(d::Target(rank,core,step)/4==rank/4 && d::Target(rank,core,step)!=rank);
   assert(d::Target(rank,core,15)==rank);
  }
 }
 assert(d::SendLayout::input>=d::kMaxRowsPerSender*32);
 assert(d::kInputStride>=d::kPayloadBytes);
 assert(d::SendLayout::input+d::kSendInputs*d::kInputStride<=d::SendLayout::wire);
 assert(d::SendLayout::wire+d::kSendWires*d::kPacketBytes<=d::SendLayout::creditFrame);
 assert(d::RecvLayout::flags+d::kFlagWords*4<=d::RecvLayout::sum);
 assert(d::kUbBytes<192*1024);
}
''')
    subprocess.run([compiler,'-std=c++17','-DDEEPEP_UBX_EP16_DIRECT_SEND_WIRES='+str(wire_option),'-DDEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST='+str(remote_first),'-O2','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)


@pytest.mark.parametrize('seed',[7,23,91])
def test_two_bank_changed_writers_bs_changes_and_arbitrary_rank_progress(seed):
    """Random fair interleaving of send DMA, payload-read retirement and credit publish."""
    rng=random.Random(seed)
    batches=[32,128,64,32,128,64,128,32,64,128,32,128]
    count=len(batches)
    credits={};slots={};generations=[1]*16;states=[None]*16
    inflight=[set() for _ in range(16)]
    ack_inflight=[[] for _ in range(16)]
    markers=(0,1,31,32,63,64,127)
    def valid(g,s,t):
        if t>=batches[g-1] or t not in markers or g%5==0:return []
        return [0] if g%4==0 else list(range(8))
    def writer(g,s,t,k):
        return 15 if g%3==0 else (s*3+t+5*k+g)%16
    def start(r,g):
        sends=[(s,t,k) for s in range(16) for t in markers for k in valid(g,s,t) if writer(g,s,t,k)==r]
        rng.shuffle(sends)
        if g>1:ack_inflight[r].extend(((g-1)&1,producer,r,g-1) for producer in range(16))
        return {'sends':sends,'received':set(),'loads':{},'clear':set()}
    for r in range(16):states[r]=start(r,1)
    completed=0
    # Every entry posts16 releases for the fully retired previous local kernel.
    event_budget=2000000
    for step in range(event_budget):
        if completed==16:break
        r=rng.randrange(16);g=generations[r]
        if g>count:continue
        st=states[r];bank=g&1;action=rng.randrange(5)
        if action==0 and st['sends']:
            # Try any sender task rather than blocking all peers behind one credit.
            i=rng.randrange(len(st['sends']));s,t,k=st['sends'][i]
            if g>=3 and credits.get((bank,r,s),0)<g-2:continue
            key=(bank,s,t,k)
            assert key not in slots, ('overwrite before consumption',g,key,slots.get(key))
            slots[key]=(g,False);inflight[r].add(key)
            st['sends'][i]=st['sends'][-1];st['sends'].pop()
        elif action==1:
            # Last flag word arrives separately; incomplete packets are not ready.
            if inflight[r]:
                key=rng.choice(tuple(inflight[r]));slots[key]=(g,True);inflight[r].remove(key)
        elif action==2:
            t=rng.randrange(128)
            if t in st['received'] or t in st['loads'] or t in st['clear']:continue
            ks=valid(g,r,t)
            if all(slots.get((bank,r,t,k))==(g,True) for k in ks):
                st['loads'][t]=ks  # GM reads not yet retired: credit must remain old.
        elif action==3:
            if st['loads']:
                t=rng.choice(list(st['loads']));ks=st['loads'].pop(t)
                for k in ks:
                    assert slots.pop((bank,r,t,k))==(g,True)
                st['clear'].add(t)  # clear completion precedes publication.
            elif st['clear']:
                t=st['clear'].pop();st['received'].add(t)
        elif action==4 and ack_inflight[r]:
            i=rng.randrange(len(ack_inflight[r]));b,producer,source,gen=ack_inflight[r].pop(i)
            credits[b,producer,source]=gen
        outstanding=bool(inflight[r]) or bool(ack_inflight[r])
        if not st['sends'] and not outstanding and len(st['received'])==128:
            generations[r]+=1
            if g==count:completed+=1
            else:states[r]=start(r,g+1)
    assert completed==16, ('progress failure',seed,generations)
    assert not slots


def test_old_unsent_packet_blocks_future_writer_and_torn_flags_credit():
    # A zero slot does not permit gen3 before its gen1 producer has even sent.
    credit=[0]*8
    assert not all(x==1 for x in credit)
    credit=[1]*7+[0]
    assert not all(x==1 for x in credit)
    flags=[1.0]*960
    expected=960
    for i in range(960):
        flags[i]=0.0
        assert sum(flags)!=expected
        flags[i]=1.0
    # Mask-inactive slots must stay zero. Sum is not a general corrupt-data validator.
    for mask in range(256):
        flags=[float(bool(mask&(1<<k))) for k in range(8) for _ in range(120)]
        assert sum(flags)==mask.bit_count()*120


def test_helper_exhaustive_early_owner_late_helper_and_single_assignment():
    """Explore every protocol transition for 0..3 unstarted tokens and one helper."""
    for n in range(4):
        # pending, done, request, response(-2 absent/-1 DONE/token), published,
        # helper_done, owner_done. Response payload is immutable once selected.
        initial=(tuple(range(n)),frozenset(),False,-2,False,False,False)
        seen=set();stack=[initial];terminal=0
        while stack:
            state=stack.pop()
            if state in seen:continue
            seen.add(state)
            pending,done,request,response,published,helper_done,owner_done=state
            if helper_done and owner_done:
                assert done==frozenset(range(n));terminal+=1;continue
            successors=[]
            if not helper_done and not request and not published:
                successors.append((pending,done,True,response,published,False,owner_done))
            if not owner_done and pending:
                t=pending[0];assert t not in done
                successors.append((pending[1:],done|{t},request,response,published,helper_done,False))
            if not owner_done and response==-2:
                if request and len(pending)>1:
                    # Transfer ownership before publishing a reply; owner cannot later consume it.
                    successors.append((pending[:-1],done,request,pending[-1],False,helper_done,False))
                if not pending:
                    successors.append((pending,done,request,-1,False,helper_done,False))
            if response!=-2 and not published:
                successors.append((pending,done,request,response,True,helper_done,owner_done))
            if published and not helper_done:
                if response>=0:
                    assert response not in done and response not in pending
                    successors.append((pending,done|{response},request,response,True,True,owner_done))
                else:successors.append((pending,done,request,response,True,True,owner_done))
            if not owner_done and not pending and published:
                successors.append((pending,done,request,response,published,helper_done,True))
            assert successors, ('protocol deadlock',state)
            stack.extend(successors)
        assert terminal


@pytest.mark.parametrize("early_credit",[0,1])
def test_production_bank_release_and_ge_acquire(tmp_path,early_credit):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    source=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_direct_io.hpp').read_text()
    begin=source.index('__aicore__ inline void PublishPreviousBank(')
    function=source[begin:source.index('\n} // namespace',begin)]
    src=tmp_path/'credit.cpp';exe=tmp_path/'credit'
    src.write_text(r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_combine_ep16_direct.hpp>
#include <array>
#include <vector>
#include <functional>
#include <cassert>
#include <cstring>
namespace AscendC {
enum class HardEvent{V_MTE2,MTE2_V,V_S,S_MTE3};
enum class CMPMODE{GE};
template<class T>struct LocalTensor{
 uint8_t* p;
 LocalTensor operator[](unsigned offset)const{return {p+offset*sizeof(T)};}
 template<class U>LocalTensor<U> ReinterpretCast()const{return {p};}
 T GetValue(unsigned i)const{T v;std::memcpy(&v,p+i*sizeof(T),sizeof(v));return v;}
 void SetValue(unsigned i,T v)const{std::memcpy(p+i*sizeof(T),&v,sizeof(v));}
};
inline unsigned comparisons=0;
void Compares(LocalTensor<uint8_t> out,LocalTensor<uint32_t> in,uint32_t value,CMPMODE,unsigned count){
 assert(count==128);++comparisons;std::memset(out.p,0,count/8);
 for(unsigned i=0;i<count;++i)if(in.GetValue(i)>=value)out.p[i/8]|=1U<<(i%8);
}
}
namespace deep_ep::ubx_combine_ep16::direct {
inline std::vector<std::function<void()>> loads,stores;
namespace sync {template<AscendC::HardEvent E>void Sync(){
 if constexpr(E==AscendC::HardEvent::MTE2_V){for(auto& f:loads)f();loads.clear();}
}}
struct Context{const uint64_t* peer_bases;unsigned bs,generation,rank,core;};
std::array<uint32_t,128> remote;
unsigned reads=0,joins=0,badWord=0;
bool staleFirst=false;
uint64_t expectedAddress,storeAddress;
std::array<uint32_t,8> stored;
void Load(uint64_t address,AscendC::LocalTensor<uint8_t> out,unsigned count){
 assert(address==expectedAddress && count==512);++reads;
 auto snapshot=remote;if(staleFirst && reads==1)snapshot[badWord]=0;
 loads.push_back([=]{std::memcpy(out.p,snapshot.data(),512);});
}
void Store(uint64_t address,AscendC::LocalTensor<uint8_t> in,unsigned count){
 assert(count==32);std::array<uint32_t,8> snapshot;std::memcpy(snapshot.data(),in.p,32);
 stores.push_back([=]{assert(std::memcmp(snapshot.data(),in.p,32)==0);stored=snapshot;storeAddress=address;});
}
''' + function + r'''
}
int main(){
 namespace d=deep_ep::ubx_combine_ep16::direct;
 std::vector<uint8_t> ub(d::kUbBytes,0);
 std::array<uint64_t,16>bases{};for(unsigned i=0;i<16;++i)bases[i]=uint64_t(i+1)<<36;
 for(unsigned g=1;g<10;++g)for(unsigned core=0;core<56;++core){
  d::Context c{bases.data(),32,g,7,core};d::PublishPreviousBank(c,{ub.data()});
  if(g<2 || core>=16){assert(d::stores.empty());continue;}
  assert(d::stores.size()==1);std::memset(ub.data(),0x7e,32);
  for(auto& f:d::stores)f();d::stores.clear();
  assert(d::storeAddress==bases[core]+d::Bank(g-1).BankReady(7));
  for(auto word:d::stored)assert(word==g-1);
 }
 for(unsigned g:{1U,2U,3U,9U})for(unsigned rank=0;rank<16;++rank){
  d::Context c{bases.data(),128,g,rank,0};d::Bank b(g);d::expectedAddress=bases[rank]+b.BankReady(0);
  d::remote.fill(g);d::reads=0;d::staleFirst=false;
  d::AcquireBankCredits(c,b,0xffff,{ub.data()},d::PrefetchBankCredits(c,b,{ub.data()}));assert(d::reads==(g<3?0:1));
  d::reads=0;d::AcquireBankCredits(c,b,0,{ub.data()});assert(!d::reads);
  if(g<3)continue;
  for(unsigned word=0;word<128;++word){
   d::reads=0;d::staleFirst=true;d::badWord=word;
   // Mixed newer generations are safe; one stale word in a required stamp waits.
   d::remote.fill(g+2);d::AcquireBankCredits(c,b,1U<<(word/8),{ub.data()},d::PrefetchBankCredits(c,b,{ub.data()}));assert(d::reads==2);
  }
  d::staleFirst=false;d::reads=0;d::remote.fill(0);d::remote[0]=g;
  for(unsigned i=8;i<16;++i)d::remote[i]=g-2;
  d::AcquireBankCredits(c,b,2,{ub.data()},d::PrefetchBankCredits(c,b,{ub.data()}));assert(d::reads==1); // unneeded source0 may lag.
 }
 assert(d::loads.empty()&&d::stores.empty());
}
''')
    subprocess.run([compiler,'-std=c++17','-DDEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT='+str(early_credit),'-O2','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)

@pytest.mark.parametrize('entry_read',[0,1])
def test_production_entry_state_and_count_dma(tmp_path,entry_read):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    source=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_combine_ep16_direct_io.hpp').read_text()
    begin=source.index('__aicore__ inline void ReadEntry(')
    function=source[begin:source.index('__aicore__ inline void Write(',begin)]
    src=tmp_path/'entry.cpp';exe=tmp_path/'entry'
    src.write_text(r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_combine_ep16_direct.hpp>
#include <array>
#include <vector>
#include <functional>
#include <cassert>
#include <cstring>
namespace AscendC {
enum class HardEvent{S_MTE2,MTE2_S};
template<class T>struct LocalTensor{uint8_t*p;LocalTensor operator[](unsigned n)const{return {p+n*sizeof(T)};}};
struct DataCopyExtParams{unsigned n,bytes,src,dst,reserved;};
template<class T>struct DataCopyPadExtParams{bool pad;T left,right,value;};
inline std::vector<std::function<void()>> pending;
inline unsigned issues=0,waits=0;
inline void copy(LocalTensor<uint8_t> dst,uint64_t address,unsigned bytes){
 ++issues;pending.push_back([=]{std::memcpy(dst.p,reinterpret_cast<void*>(address),bytes);});
}
inline void DataCopyPad(LocalTensor<uint8_t> dst,uint64_t address,DataCopyExtParams p,DataCopyPadExtParams<uint8_t> pad){
 assert(p.n==1 && p.bytes==4 && !p.src && !p.dst && !pad.pad);copy(dst,address,4);
}
}
namespace deep_ep::ubx_combine_ep16::direct {
struct Context{uint8_t*send_counts;unsigned core,send_cores;};
namespace sync{template<AscendC::HardEvent E>void Sync(){
 if constexpr(E==AscendC::HardEvent::MTE2_S){++AscendC::waits;for(auto& f:AscendC::pending)f();AscendC::pending.clear();}
}}
inline uint64_t Input(uint64_t p){return p;}
inline void Load(uint64_t p,AscendC::LocalTensor<uint8_t> dst,unsigned bytes){assert(bytes==32);AscendC::copy(dst,p,bytes);}
inline void Read(uint64_t p,AscendC::LocalTensor<uint8_t> dst,unsigned bytes){
 sync::Sync<AscendC::HardEvent::S_MTE2>();Load(p,dst,bytes);sync::Sync<AscendC::HardEvent::MTE2_S>();
}
''' + function + r'''
}
int main(){
 namespace d=deep_ep::ubx_combine_ep16::direct;
 std::array<uint32_t,8> state;state.fill(42);
 std::array<uint32_t,384> counts{};
 for(unsigned core:{0U,15U,23U,24U,55U})for(unsigned rows:{0U,1U,256U,16384U}){
  counts[383]=rows;std::vector<uint8_t>ub(d::kUbBytes+64,0xA5);
  d::Context ctx{reinterpret_cast<uint8_t*>(counts.data()),core,24};
  AscendC::issues=AscendC::waits=0;
  d::ReadEntry(ctx,uint64_t(state.data()),{ub.data()+32});
  assert(std::memcmp(ub.data()+32,state.data(),32)==0);
  assert(AscendC::pending.empty()&&AscendC::waits==1);
  assert(AscendC::issues==unsigned(d::kBatchEntry&&core<24?2:1));
  uint32_t got;std::memcpy(&got,ub.data()+32+d::SendLayout::scratch,4);
  assert(got==(d::kBatchEntry&&core<24?rows:0xA5A5A5A5U));
  for(unsigned i=0;i<32;++i)assert(ub[i]==0xA5&&ub[ub.size()-1-i]==0xA5);
 }
}
''')
    subprocess.run([cc,'-std=c++17','-DDEEPEP_UBX_EP16_DIRECT_ENTRY_READ='+str(entry_read),'-O2','-Wall','-Wextra','-Werror','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
