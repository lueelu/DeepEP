"""Actual group4_fast Decode/Record with delayed owner DMA; not CANN proof."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('group4',[0,1])
def test_actual_receiver_decode_owner_weights_before_slot_reuse(tmp_path,group4):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    text=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_zero_recv.hpp').read_text()
    begin=text.index('    __aicore__ inline void DecodeRowMetaBatch(')
    end=text.index('\n};',begin)
    methods=text[begin:end]
    layout=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_ep16/zero_receiver_plan.h').read_text()
    layout=layout[layout.index('struct ZeroReceiverUbLayout {'):layout.index('namespace zero_receiver {')]
    src=tmp_path/'decode.cpp';exe=tmp_path/'decode'
    src.write_text('#include <cstdint>\nnamespace deep_ep::ubx_ep16 {\n'+layout+'}\n'+r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#include <array>
#include <cassert>
#include <cstring>
#include <functional>
#include <vector>
namespace AscendC {
enum class HardEvent{MTE2_S,S_MTE2};
template<class T>struct LocalTensor {
 uint8_t* p;
 LocalTensor operator[](unsigned n)const{return {p+n*sizeof(T)};}
 template<class U>LocalTensor<U>ReinterpretCast()const{return {p};}
 T GetValue(unsigned i)const{T v;std::memcpy(&v,p+i*sizeof(T),sizeof(T));return v;}
 void SetValue(unsigned i,T v)const{std::memcpy(p+i*sizeof(T),&v,sizeof(T));}
};
}
#define EP_DEVICE_ASSERT(x) assert(x)
namespace u=deep_ep::ubx_ep16;
namespace model {
std::vector<std::function<void()>> dma;
unsigned records=0,puts=0;
void drain(){for(auto& f:dma)f();dma.clear();}
struct IO{void Record(unsigned){++records;drain();}};
}
namespace deep_ep::ubx_ep16 {template<AscendC::HardEvent E>void Sync(){}}
void CopyOutGm(uint64_t dst,AscendC::LocalTensor<uint8_t>src,unsigned bytes){
 assert(bytes==32);++model::puts;std::array<uint8_t,32> snapshot;std::memcpy(snapshot.data(),src.p,32);
 model::dma.push_back([=]{assert(std::memcmp(snapshot.data(),src.p,32)==0);std::memcpy(reinterpret_cast<void*>(dst),src.p,32);});
}
struct Decoder {
 using L=u::ZeroReceiverUbLayout;
 model::IO io;
 AscendC::LocalTensor<uint8_t>w;
 uint32_t localRank,bs=128,beginRow=0;
 uint8_t* ownerWeights;
''' + methods + r'''
};
int main(){
 using namespace deep_ep::ubx_ep16;
 std::vector<uint8_t> storage(ZeroReceiverUbLayout::bytes,0),captured(128*32,0xA5);
 unsigned checked=0;
 for(unsigned source=0;source<16;++source)for(unsigned token:{0U,1U,31U,32U,63U,64U,127U}){
  // Distinct experts include repeated ranks; owner is exactly one occurrence.
  uint32_t experts[8]={((source+2)%16)*24,((source+2)%16)*24+1,((source+6)%16)*24+2,
      source*24+3,((source+4)%16)*24+4,65535,384,((source+3)%16)*24+5};
  unsigned owners=0;
  for(unsigned k=0;k<8;++k){
   if(experts[k]>=384)continue;
   const unsigned local=experts[k]/24,le=experts[k]%24,slot=k%8,row=k;
   Decoder d{{},{storage.data()},local,128,0,captured.data()};
   auto trailer=d.w[slot*4096+zero::kIdentityTrailerUbOffset].ReinterpretCast<uint32_t>();
   auto weights=d.w[slot*4096+zero::kWeightsUbOffset].ReinterpretCast<uint32_t>();
   trailer.SetValue(0,token);
   for(unsigned j=0;j<4;++j)trailer.SetValue(1+j,(experts[j*2]&65535)|((experts[j*2+1]&65535)<<16));
   trailer.SetValue(5,source);trailer.SetValue(6,zero::kCombineMetaVersion);
#ifdef DEEPEP_UBX_EP16_GROUP4_FAST_META
   trailer.SetValue(7,0);
#else
   trailer.SetValue(7,0);
#endif
   for(unsigned j=0;j<8;++j)weights.SetValue(j,0x3F000000U+j*65536+token);
   unsigned slots[]={slot},rows[]={row},tasks[]={((le*16+source)*128)+token};
   const unsigned before=model::records,putBefore=model::puts;
   d.Record(slot);
#ifdef DEEPEP_UBX_EP16_GROUP4_FAST_META
   assert(model::records==before);
#endif
   d.DecodeRowMetaBatch(slots,rows,tasks,1);
   assert(model::records==before+1 && model::dma.empty());
   auto m=d.w[ZeroReceiverUbLayout::rowMeta+row*32].ReinterpretCast<uint32_t>();
   assert(m.GetValue(0)==source && m.GetValue(1)==token && m.GetValue(2)==k);
   assert(m.GetValue(3)==weights.GetValue(k) && m.GetValue(4)==experts[k]);
   assert(m.GetValue(6)==0 && m.GetValue(7)==0);
#ifdef DEEPEP_UBX_EP16_GROUP4_FAST_META
   unsigned mask=0,first=8,n=0;
   for(unsigned j=0;j<8;++j)if(experts[j]<384 && experts[j]/96==local/4){mask|=1U<<j;if(first==8)first=j;++n;}
   const bool merged=source/4!=local/4 && n>=2;
   const unsigned ref=merged?(mask|(first<<8)|((experts[first]/24)<<11)|((k==first?1U:0U)<<15)):mask;
   assert(m.GetValue(5)==ref);
   if(merged && k==first){++owners;assert(model::puts==putBefore+1);assert(std::memcmp(captured.data()+row*32,weights.p,32)==0);}
   else assert(model::puts==putBefore);
#else
   assert(m.GetValue(5)==0 && model::puts==putBefore);
#endif
   std::memset(weights.p,0xCC,32);++checked;
  }
#ifdef DEEPEP_UBX_EP16_GROUP4_FAST_META
  unsigned expectedOwners=0;
  for(unsigned g=0;g<4;++g){unsigned n=0;for(unsigned k=0;k<8;++k)if(experts[k]<384 && experts[k]/96==g)++n;if(g!=source/4 && n>=2)++expectedOwners;}
  assert(owners==expectedOwners);
#endif
 }
 assert(checked>500);
}
''')
    cmd=[compiler,'-std=c++17','-O2','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)]
    if group4:cmd.insert(1,'-DDEEPEP_UBX_EP16_GROUP4_FAST_META=1')
    subprocess.run(cmd,check=True)
    subprocess.run([str(exe)],check=True)



@pytest.mark.parametrize('dispatch_mask',[0,1,2,3])
@pytest.mark.parametrize('sameplane',[0,1])
def test_actual_group4_count_blocks_disjoint_against_independent_oracle(tmp_path,dispatch_mask,sameplane):
    compiler=shutil.which('c++')
    if not compiler: pytest.skip('requires C++17')
    source=(ROOT/'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_zero_control.hpp').read_text()
    start=source.index('    if(target<mem.bs/8U){',source.index('#elif defined(DEEPEP_UBX_EP16_GROUP4_FAST_META)'))
    block=source[start:source.index('\n    }\n#endif',start)+6]
    src=tmp_path/'count.cpp';exe=tmp_path/'count'
    src.write_text(r'''
#define __aicore__
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#include <array>
#include <cassert>
#include <cstring>
#include <cstdint>
namespace AscendC {
enum class HardEvent {V_S};
template<class T>struct LocalTensor {
 uint8_t*p;LocalTensor operator[](unsigned i)const{return {p+i*sizeof(T)};}
 template<class U>LocalTensor<U>ReinterpretCast()const{return {p};}
 T GetValue(unsigned i)const{T v;std::memcpy(&v,p+i*sizeof(T),sizeof(T));return v;}
 void SetValue(unsigned i,T v)const{std::memcpy(p+i*sizeof(T),&v,sizeof(T));}
};
}
namespace u {namespace group4_fast=deep_ep::ubx_ep16::group4_fast;template<AscendC::HardEvent E>void Sync(){}}
unsigned writes=0;
void WriteGm(uint64_t dst,AscendC::LocalTensor<uint8_t>src,unsigned bytes){assert(bytes==32 && dst%32==0);++writes;std::memcpy(reinterpret_cast<void*>(dst),src.p,bytes);}
void Produce(unsigned rank,unsigned target,unsigned bs,AscendC::LocalTensor<uint8_t>w,uint8_t*out){
 struct{unsigned bs;}mem{bs};struct{uint8_t*ubx_group4_source_plan;}ctx{out};constexpr unsigned sourcePlanOffset=4608;
''' + block + r'''
}
unsigned Reference(unsigned rank,const uint32_t*route){
 unsigned out=0,partial=0;
 for(unsigned g=0;g<4;++g){unsigned n=0,mask=0,first=8;for(unsigned k=0;k<8;++k)if(route[k]<384 && route[k]/96==g){if(first==8)first=k;++n;mask|=1U<<k;}
#if DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE
 for(unsigned k=0;k<8;++k)if(route[k]<384 && route[k]/96==g && (((route[k]/24)^rank)&2U)==0U){first=k;break;}
#endif
 if(g!=rank/4 && n>=2){out|=1U<<first;partial|=1U<<first;}else out|=mask;
 }return out|(partial<<8);
}
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned rank=0;rank<16;++rank){
  alignas(32)std::array<uint8_t,128*4+64>gm;gm.fill(0xA5);
  alignas(32)std::array<uint8_t,8192>w{};
  auto*routes=reinterpret_cast<uint32_t*>(w.data());
  for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k)routes[t*8+k]=(t%8==0 || k==7)?UINT32_MAX:((rank+t+k*3)%16)*24+k;
  const auto original=w;
  for(unsigned target=0;target<16;++target)Produce(rank,target,bs,{w.data()},gm.data()+32);
  assert(std::memcmp(w.data(),original.data(),bs*32)==0);
  for(unsigned t=0;t<bs;++t){uint32_t got;std::memcpy(&got,gm.data()+32+t*4,4);assert(got==Reference(rank,routes+t*8));}
  for(unsigned i=0;i<32;++i)assert(gm[i]==0xA5);
  for(unsigned i=32+bs*4;i<gm.size();++i)assert(gm[i]==0xA5);
 }
 assert(writes==(32/8+64/8+128/8)*16);
}
''')
    subprocess.run([compiler,'-std=c++17','-O2','-I',str(ROOT/'deep_ep/include'),f'-DDEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK={dispatch_mask}',f'-DDEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE={sameplane}',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
