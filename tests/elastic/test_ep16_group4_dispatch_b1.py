"""Actual group4_fast Decode/Record with delayed owner DMA; not CANN proof."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('group4',[1])
@pytest.mark.parametrize('dispatch_mask',[0,1,2,3])
@pytest.mark.parametrize('sameplane',[0,1])
def test_actual_receiver_decode_owner_weights_before_slot_reuse(tmp_path,group4,dispatch_mask,sameplane):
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
enum class HardEvent{MTE2_S,S_MTE2,S_MTE3,MTE3_S};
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
namespace deep_ep::ubx_ep16 {template<AscendC::HardEvent E>void Sync(){if constexpr(E==AscendC::HardEvent::MTE3_S)model::drain();}}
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
   #if DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE
   for(unsigned j=0;j<8;++j)if(experts[j]<384 && experts[j]/96==local/4 && (((experts[j]/24)^source)&2U)==0U){first=j;break;}
#endif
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

 // Full eight-slot wave, eight owner rows: exercise the final 32B frame and
 // repeat immediately so any deferred GM read observes reused UB storage.
 for(unsigned wave=0;wave<3;++wave){
  Decoder d{{},{storage.data()},4,128,0,captured.data()};
  unsigned slots[8],rows[8],tasks[8];
  for(unsigned j=0;j<8;++j){
   slots[j]=j;rows[j]=j;tasks[j]=j;
   auto trailer=d.w[j*4096+zero::kIdentityTrailerUbOffset].ReinterpretCast<uint32_t>();
   trailer.SetValue(0,j);trailer.SetValue(1,96U|(97U<<16));
   for(unsigned n=2;n<=4;++n)trailer.SetValue(n,UINT32_MAX);
   trailer.SetValue(5,0);trailer.SetValue(6,zero::kCombineMetaVersion);trailer.SetValue(7,0);
   auto weights=d.w[j*4096+zero::kWeightsUbOffset].ReinterpretCast<uint32_t>();
   for(unsigned k=0;k<8;++k)weights.SetValue(k,0x3f800000U+wave*1024U+j*8U+k);
   d.Record(j);
  }
  const unsigned before=model::records,puts=model::puts;
  d.DecodeRowMetaBatch(slots,rows,tasks,8);
  assert(model::records==before+8 && model::puts==puts+8 && model::dma.empty());
  for(unsigned j=0;j<8;++j)for(unsigned k=0;k<8;++k){
   uint32_t got;std::memcpy(&got,captured.data()+j*32+k*4,4);
   assert(got==0x3f800000U+wave*1024U+j*8U+k);
  }
 }
 assert(checked>500);
}
''')
    cmd=[compiler,'-std=c++17','-O2','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)]
    if group4:cmd.insert(1,'-DDEEPEP_UBX_EP16_GROUP4_FAST_META=1')
    cmd[1:1]=[f'-DDEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK={dispatch_mask}',f'-DDEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE={sameplane}']
    subprocess.run(cmd,check=True)
    subprocess.run([str(exe)],check=True)


