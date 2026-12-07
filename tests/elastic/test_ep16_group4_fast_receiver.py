"""Production group4_fast Receiver with delayed pipe queues. CPU is not CANN proof."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('plan_mask',[0,1])
@pytest.mark.parametrize('tight',[0,1])
@pytest.mark.parametrize('output_slots',[2,4,6])
def test_group4_fast_receiver_local_remote_partial_final_and_flags(tmp_path,plan_mask,tight,output_slots):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    stub=tmp_path/'deep_ep/impls/ep/ubx_combine_ep16_group4_fast_io.hpp'
    stub.parent.mkdir(parents=True)
    stub.write_text(r'''
#pragma once
#include <array>
#include <algorithm>
#include <vector>
#include <deque>
#include <map>
#include <cstring>
#include <cassert>
#include <cstdint>
#include <functional>
#define __aicore__
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#define EP_DEVICE_ASSERT(x) assert(x)
#define PIPE_V 1
struct bfloat16_t{uint16_t bits;};
inline float fp(bfloat16_t b){uint32_t x=uint32_t(b.bits)<<16;float f;std::memcpy(&f,&x,4);return f;}
inline bfloat16_t bf(float f){uint32_t u;std::memcpy(&u,&f,4);u+=0x7fff+((u>>16)&1);return {uint16_t(u>>16)};}
struct Q{unsigned issued=0,done=0;std::deque<std::pair<unsigned,std::function<void()>>>tasks;
 void add(std::function<void()>f){tasks.push_back({++issued,f});}
 void drain(unsigned n){while(done<n){assert(!tasks.empty());auto t=tasks.front();tasks.pop_front();assert(t.first==done+1);t.second();++done;}}
};
inline Q m2,m3,vec;
namespace AscendC {
enum class HardEvent{V_MTE2,MTE2_V,MTE3_V,V_MTE3,V_S,MTE3_S,S_MTE2,MTE2_S,S_MTE3,MTE3_MTE2};
enum class RoundMode{CAST_NONE,CAST_RINT};
template<class T>struct LocalTensor{uint8_t*p;LocalTensor operator[](unsigned i)const{return {p+i*sizeof(T)};}template<class U>LocalTensor<U>ReinterpretCast()const{return {p};}T GetValue(unsigned i)const{T x;std::memcpy(&x,p+i*sizeof(T),sizeof(T));return x;}void SetValue(unsigned i,T x)const{std::memcpy(p+i*sizeof(T),&x,sizeof(T));}};
struct GlobalTensor{uint8_t*p;};
struct DataCopyParams{uint16_t n,len,src,dst;};
inline bool allocated[10][8]{},flags[10][8]{};inline unsigned fence[10][8]{};
template<HardEvent E>void SetFlag(int i){assert(!flags[int(E)][i]);flags[int(E)][i]=true;
 if constexpr(E==HardEvent::V_MTE2||E==HardEvent::V_MTE3||E==HardEvent::V_S)fence[int(E)][i]=vec.issued;
 else if constexpr(E==HardEvent::MTE2_V||E==HardEvent::MTE2_S)fence[int(E)][i]=m2.issued;
 else if constexpr(E==HardEvent::MTE3_V||E==HardEvent::MTE3_S||E==HardEvent::MTE3_MTE2)fence[int(E)][i]=m3.issued;
}
template<HardEvent E>void WaitFlag(int i){assert(flags[int(E)][i]);flags[int(E)][i]=false;
 if constexpr(E==HardEvent::V_MTE2||E==HardEvent::V_MTE3||E==HardEvent::V_S)vec.drain(fence[int(E)][i]);
 else if constexpr(E==HardEvent::MTE2_V||E==HardEvent::MTE2_S)m2.drain(fence[int(E)][i]);
 else if constexpr(E==HardEvent::MTE3_V||E==HardEvent::MTE3_S||E==HardEvent::MTE3_MTE2)m3.drain(fence[int(E)][i]);
}
template<int P>void PipeBarrier(){vec.drain(vec.issued);}
template<class T>void Duplicate(LocalTensor<T>d,T v,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,v);});}
inline unsigned payloadLoads=0,maxPendingLoads=0,lastProbeCount=0,lastClearCount=0;
inline std::function<void(uint8_t*)> afterFlagRead;
inline void DataCopy(LocalTensor<uint8_t>d,GlobalTensor s,DataCopyParams p){if(p.len==15)++payloadLoads;else if(p.len==1)lastProbeCount=p.n;m2.add([=]{for(unsigned i=0;i<p.n;++i)std::memcpy(d.p+i*(p.len+p.dst)*32,s.p+i*(p.len+p.src)*32,p.len*32);if(p.n==120 && afterFlagRead)afterFlagRead(s.p);});if(m2.issued-m2.done>maxPendingLoads)maxPendingLoads=m2.issued-m2.done;}
inline void DataCopy(GlobalTensor d,LocalTensor<uint8_t>s,DataCopyParams p){lastClearCount=p.n;m3.add([=]{for(unsigned i=0;i<p.n;++i)std::memcpy(d.p+i*(p.len+p.dst)*32,s.p+i*(p.len+p.src)*32,p.len*32);});}
struct CopyParams{unsigned a,b,d,s;};
inline void Copy(LocalTensor<int32_t>d,LocalTensor<int32_t>s,uint64_t mask,uint8_t repeats,CopyParams p){
 vec.add([=]{for(unsigned r=0;r<repeats;++r)for(unsigned i=0;i<mask;++i)d.SetValue(r*p.d*8+i,s.GetValue(r*p.s*8+i));});
}
template<class T>void Duplicate(LocalTensor<T>d,T value,uint64_t* mask,uint8_t repeat,unsigned,unsigned stride){
 assert(mask[0]==255&&mask[1]==0);vec.add([=]{for(unsigned r=0;r<repeat;++r)for(unsigned i=0;i<8;++i)d.SetValue(r*stride*8+i,value);});
}
inline void ReduceSum(LocalTensor<float>d,LocalTensor<float>s,LocalTensor<float>,unsigned mask,unsigned repeat,unsigned stride){assert((mask==64&&repeat==15&&stride==8)||(mask==8&&repeat<=120&&stride==1));vec.add([=]{float v=0;for(unsigned r=0;r<repeat;++r)for(unsigned i=0;i<mask;++i)v+=s.GetValue(r*stride*8+i);d.SetValue(0,v);});}
inline void Cast(LocalTensor<float>d,LocalTensor<bfloat16_t>s,RoundMode,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,fp(s.GetValue(i)));});}
inline void Cast(LocalTensor<bfloat16_t>d,LocalTensor<float>s,RoundMode,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,bf(s.GetValue(i)));});}
inline void Muls(LocalTensor<float>d,LocalTensor<float>s,float w,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,s.GetValue(i)*w);});}
inline void Add(LocalTensor<float>d,LocalTensor<float>a,LocalTensor<float>b,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,a.GetValue(i)+b.GetValue(i));});}
}
struct Pipe{template<AscendC::HardEvent E>int AllocEventID(){for(int i=0;i<7;++i)if(!AscendC::allocated[int(E)][i]){AscendC::allocated[int(E)][i]=true;return i;}assert(false);return -1;}template<AscendC::HardEvent E>void ReleaseEventID(int i){assert(AscendC::allocated[int(E)][i]&&!AscendC::flags[int(E)][i]);AscendC::allocated[int(E)][i]=false;}};
inline Pipe*GetTPipePtr(){static Pipe p;return &p;}

namespace deep_ep::ubx_combine_ep16::group4_fast {
constexpr unsigned kPlanMask=DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK;
constexpr unsigned kMaxBs=128,kLanes=6,kTopK=8,kHidden=3584,kRawDataBytes=7168,kInputStride=7424,kPacketBytes=7680,kFlagBlocks=120,kFlagWords=960,kNoRow=UINT32_MAX,kTaskSlots=56,kRecvCores=28,kMetadataBatch=1024;
constexpr bool kTightProbe=DEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE!=0;
constexpr unsigned kOutputSlots=DEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS;
struct FlagSpan{unsigned low,count;};
inline FlagSpan TightSpan(unsigned m){m&=255;if(!m)return{0,0};unsigned lo=0,hi=7;while(!(m&(1U<<lo)))++lo;while(!(m&(1U<<hi)))--hi;return{lo,hi-lo+1};}
struct RecvLayout{static constexpr unsigned rows=0,owners=1792,words=2048,metadata=2304,plans=35072,weights=35584,ownerWeights=39680,pending=41472,flags=41728,sum=45568+(kTightProbe?256:0),work=sum+256,zero=work+2048,acc=zero+4096,cast=acc+14336,product=cast+14336,input=product+14336,output=input+6*7424,bf16=output+kOutputSlots*7680,scratch=bf16+7424,bytes=scratch+512;};
struct Context{const uint64_t*peer_bases;uint8_t*expert_out,*send_counts,*row_meta,*source_plan,*source_weights,*owner_weights,*y_out;unsigned rank,bs,capacity_rows,core,member_cores,generation,local_rows;};
struct WorkRange{unsigned begin,count;};
inline WorkRange SplitRange(unsigned n,unsigned c,unsigned p){return {n*c/p,n*(c+1)/p-n*c/p};}
namespace direct{constexpr unsigned kMaxLocalRows=16384;}
namespace plan=deep_ep::ubx_ep16::group4_fast;

inline unsigned SourceRank(unsigned i,unsigned local){return ((i/4<local/4?i/4:i/4+1)*4)|(i&3);}
inline unsigned Popcount8(unsigned x){return __builtin_popcount(x&255);}
struct Bank{
 unsigned rank=6;
 uint64_t Raw(unsigned t,unsigned k)const{return(uint64_t(t)*8+k)*7680;}
 uint64_t Member(unsigned s,unsigned t,unsigned k)const{return (8ULL<<20)+((uint64_t(plan::RemoteIndex(s,rank))*128+t)*8+k)*7680;}
};
inline AscendC::GlobalTensor Input(uint64_t a){return {reinterpret_cast<uint8_t*>(a)};}
inline AscendC::GlobalTensor Output(uint64_t a){return Input(a);}
inline unsigned contiguousReads=0,stores=0;
inline void Load(uint64_t a,AscendC::LocalTensor<uint8_t>d,unsigned n){++contiguousReads;m2.add([=]{std::memcpy(d.p,reinterpret_cast<void*>(a),n);});}
inline void Read(uint64_t a,AscendC::LocalTensor<uint8_t>d,unsigned n){m2.add([=]{std::memcpy(d.p,reinterpret_cast<void*>(a),n);});m2.drain(m2.issued);}
inline void Store(uint64_t a,AscendC::LocalTensor<uint8_t>s,unsigned n){++stores;std::vector<uint8_t>before(s.p,s.p+n);m3.add([=]{assert(std::memcmp(before.data(),s.p,n)==0);std::memcpy(reinterpret_cast<void*>(a),s.p,n);});}
namespace sync{template<AscendC::HardEvent E>void Sync(){AscendC::SetFlag<E>(7);AscendC::WaitFlag<E>(7);}}
}
''')
    code=r'''
// Includes stdlib through stub before private shim; only accesses production methods.
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_io.hpp>
#define private public
#include <deep_ep/impls/ep/ubx_combine_ep16_group4_fast_recv.hpp>
#undef private
using namespace deep_ep::ubx_combine_ep16::group4_fast;
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned source:{0U,1U,2U,3U,8U,9U,10U,11U,12U,13U,14U,15U}){
  const unsigned rank=6,token=bs-1;
  std::vector<uint8_t>gm(110ULL<<20,0),ub(RecvLayout::bytes+64,0xA5),out(bs*7168,0xA5),expert(3*7168);
  std::array<uint64_t,16>bases{};bases.fill(uint64_t(gm.data()));
  std::vector<uint32_t>plans(bs,0U),meta(3*8,0);std::array<uint32_t,384>counts{};counts[383]=3;
  std::vector<float>weights(bs*8,0),ownerWeights(3*8,0);
  const unsigned opposite=7,owner=0,word=opposite|(owner<<8)|(rank<<11);
  // Three reducer-local rows: two contributing rows and one irrelevant source.
  meta[0]=source;meta[1]=token;meta[2]=0;meta[5]=word|0x8000;
  meta[8]=source;meta[9]=token;meta[10]=2;meta[13]=word;
  meta[16]=rank;meta[17]=token;meta[18]=7;meta[21]=0;
  for(unsigned i=0;i<3584;++i){auto a=bf(1),b=bf(-1);std::memcpy(expert.data()+i*2,&a,2);std::memcpy(expert.data()+7168+i*2,&b,2);}
  ownerWeights[0]=1;ownerWeights[1]=1;ownerWeights[2]=1;
  Bank bank;
  auto fill=[&](uint64_t offset,float value){for(unsigned i=0;i<3584;++i){auto b=bf(value);std::memcpy(gm.data()+offset+(i*2/480)*512+i*2%480,&b,2);}for(unsigned f=0;f<15;++f)for(unsigned j=0;j<8;++j){float one=1;std::memcpy(gm.data()+offset+f*512+480+j*4,&one,4);}};
  fill(bank.Member(source,token,1),1.0f/256);
  Context ctx{bases.data(),expert.data(),reinterpret_cast<uint8_t*>(counts.data()),reinterpret_cast<uint8_t*>(meta.data()),reinterpret_cast<uint8_t*>(plans.data()),reinterpret_cast<uint8_t*>(weights.data()),reinterpret_cast<uint8_t*>(ownerWeights.data()),out.data(),rank,bs,3,28,20,3,3};
  Receiver recv(ctx,bank,{ub.data()+32});recv.Init();
  // Check every physical flag word, not only the first word per fragment.
  const auto probe=bank.Raw(0,0);for(unsigned k=0;k<8;++k)fill(bank.Raw(0,k),0);
  for(unsigned bit=0;bit<960;++bit){auto offset=probe+(bit/120)*7680+((bit%120)/8)*512+480+(bit%8)*4;float zero=0,one=1;std::memcpy(gm.data()+offset,&zero,4);assert(!recv.Ready(uint64_t(gm.data())+probe,255));std::memcpy(gm.data()+offset,&one,4);}

  if(bs==32U && source==0U){
   for(unsigned mask:{0U,1U,128U,0x24U,0xaaU,0x81U}){
    std::memset(gm.data(),0,8*7680);
    for(unsigned k=0;k<8;++k)if(mask&(1U<<k))fill(bank.Raw(0,k),1);
    auto span=TightSpan(mask);
    // Poison excluded slots outside the span to verify address bounds. Gaps
    // inside the span stay zero, as guaranteed by unique-writer/bank lifetime.
    if(kTightProbe&&mask)for(unsigned k=0;k<8;++k)if(k<span.low||k>=span.low+span.count)fill(bank.Raw(0,k),2);
    assert(recv.Ready(uint64_t(gm.data())+bank.Raw(0,0),mask));
    if(mask)assert(AscendC::lastProbeCount==(kTightProbe?span.count*15:120));
    for(unsigned k=0;k<8;++k)if(mask&(1U<<k)){
     float z=0,one=1;auto off=bank.Raw(0,k)+14*512+480+7*4;
     std::memcpy(gm.data()+off,&z,4);assert(!recv.Ready(uint64_t(gm.data())+bank.Raw(0,0),mask));std::memcpy(gm.data()+off,&one,4);
    }
    recv.Reduce(rank,0,mask,0,false);
    m3.drain(m3.issued);
    if(kTightProbe&&mask)for(unsigned k=0;k<8;++k)for(unsigned f=0;f<15;++f){
     float flag;std::memcpy(&flag,gm.data()+bank.Raw(0,k)+f*512+480,4);
     assert(flag==((k<span.low||k>=span.low+span.count)?1.0f:0.0f));
    }
   }
  }

  // Clear temporary probe packets so M5 cannot accidentally consume them.
  std::memset(gm.data(),0,8*7680);
  unsigned ordinal=(plan::RemoteIndex(source,rank)*bs+token)%28;
  assert(recv.Ready(uint64_t(gm.data())+bank.Member(source,token,0),1U<<1));
  assert(AscendC::lastProbeCount==(kTightProbe?15U:120U));
  recv.PartialStage(ordinal);
  assert(AscendC::lastClearCount==(kTightProbe?15U:120U));
  assert(contiguousReads>=2); // all reducer-local contributing rows bypass inbox
  assert(!m3.tasks.empty());
  // Observe original M4 packet without retiring its outputFree event. Delay
  // other partial writes again afterwards to stress M4->M5 output slot reuse.
  m3.drain(m3.issued);
  for(unsigned j=0;j<3584;++j){bfloat16_t v;auto off=bank.Raw(token,owner)+(j*2/480)*512+j*2%480;std::memcpy(&v,gm.data()+off,2);assert(v.bits==bf(1.0f/256).bits);}
  recv.Reduce(source,token,opposite,(plan::RemoteIndex(source,rank)*bs+token)/28,true);
  assert(!m3.tasks.empty());
  for(unsigned extra=0;extra<3;++extra){
   unsigned t=extra;plans[t]=((1U<<0)|(1U<<2)|(1U<<5)|(1U<<7))|(((1U<<0)|(1U<<2)|(1U<<5))<<8);
   // Init captured plans earlier; update the production UB snapshot for these new fixtures.
   AscendC::LocalTensor<uint32_t>{ub.data()+32+RecvLayout::plans}.SetValue(t,plans[t]);
   weights[t*8]=99;weights[t*8+7]=-1;
   AscendC::LocalTensor<float>{ub.data()+32+RecvLayout::weights}.SetValue(t*8,99);
   AscendC::LocalTensor<float>{ub.data()+32+RecvLayout::weights}.SetValue(t*8+7,-1);
   // M4 result1+1/256-1 = 1/256 exactly beforeBF16cast. Set M5
   // fixture partial1 (must weight1, not sourceweight99), plus direct1.
   fill(bank.Raw(t,0),1);fill(bank.Raw(t,2),2);fill(bank.Raw(t,5),-2);fill(bank.Raw(t,7),1);
  }
  for(unsigned finalCore=0;finalCore<28;++finalCore){recv.FinalStage(finalCore,28);}
  recv.Finish();
  for(unsigned t=0;t<bs;++t)for(unsigned j=0;j<3584;++j){bfloat16_t value;std::memcpy(&value,out.data()+t*7168+j*2,2);assert(value.bits==0);}
  // No flag DMA can remain when the entry publishes bank release next call.
  assert(m2.tasks.empty()&&m3.tasks.empty()&&vec.tasks.empty());
  for(unsigned k=0;k<8;++k)for(unsigned f=0;f<15;++f)for(unsigned j=0;j<32;++j)assert(gm[bank.Member(source,token,k)+f*512+480+j]==0);
  for(unsigned i=0;i<32;++i)assert(ub[i]==0xA5&&ub[ub.size()-1-i]==0xA5);
  for(unsigned e=0;e<10;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::flags[e][i]&&!AscendC::allocated[e][i]);
 }
}
'''
    src=tmp_path/'recv.cpp';src.write_text(code);exe=tmp_path/'recv'
    subprocess.run([compiler,'-DDEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK='+str(plan_mask),'-DDEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE='+str(tight),'-DDEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS='+str(output_slots),'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
