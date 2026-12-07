"""Production Direct sender with delayed DMA, full wire verification and late credits."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

@pytest.mark.parametrize("wire_option",[0,6,8,12,16])
@pytest.mark.parametrize("flat_send",[0,1])
@pytest.mark.parametrize("early_credit",[0,1])
@pytest.mark.parametrize("remote_first",[0,1])
def test_direct_sender_wire_order_and_lifetimes(tmp_path,wire_option,flat_send,early_credit,remote_first):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    layout=(ROOT/'deep_ep/include/deep_ep/layout/ep/ubx_combine_ep16_direct.hpp').read_text()
    target=layout[layout.index('UBX_DIRECT_INLINE constexpr uint32_t Target('):layout.index('} // namespace deep_ep::ubx_combine_ep16::direct')].replace('UBX_DIRECT_INLINE','inline')
    stub=tmp_path/'deep_ep/impls/ep/ubx_combine_ep16_direct_io.hpp'
    stub.parent.mkdir(parents=True)
    stub.write_text(r'''
#pragma once
#include <array>
#include <vector>
#include <map>
#include <functional>
#include <cstring>
#include <cassert>
#include <cstdint>
#define __aicore__
#define EP_DEVICE_ASSERT(x) assert(x)
namespace AscendC {
enum class HardEvent {V_MTE2,MTE2_V,MTE3_V,V_MTE3,MTE3_S};
template<class T> struct LocalTensor {
 uint8_t*p;
 LocalTensor operator[](unsigned i)const{return {p+i*sizeof(T)};}
 template<class U>LocalTensor<U>ReinterpretCast()const{return {p};}
 T GetValue(unsigned i)const{T v;std::memcpy(&v,p+i*sizeof(T),sizeof(T));return v;}
 void SetValue(unsigned i,T v)const{std::memcpy(p+i*sizeof(T),&v,sizeof(T));}
};
inline bool flags[5][8]{},allocated[5][8]{};
inline std::vector<std::function<void()>> loads,stores,vectors;
inline unsigned maxLoads=0;
inline void drain(std::vector<std::function<void()>>& q){for(auto& f:q)f();q.clear();}
template<HardEvent E>void SetFlag(int i){assert(!flags[int(E)][i]);flags[int(E)][i]=true;}
template<HardEvent E>void WaitFlag(int i){assert(flags[int(E)][i]);flags[int(E)][i]=false;
 if constexpr(E==HardEvent::MTE2_V)drain(loads);
 if constexpr(E==HardEvent::V_MTE3||E==HardEvent::V_MTE2)drain(vectors);
 if constexpr(E==HardEvent::MTE3_V||E==HardEvent::MTE3_S)drain(stores);
}
template<class T>void Duplicate(LocalTensor<T>u,T v,unsigned n){for(unsigned i=0;i<n;++i)u.SetValue(i,v);}
template<class T>inline void Duplicate(LocalTensor<T>u,T v,uint64_t*mask,uint8_t repeat,unsigned,unsigned stride){
 assert(mask[0]==255&&mask[1]==0);for(unsigned r=0;r<repeat;++r)for(unsigned i=0;i<8;++i)u.SetValue(r*stride*8+i,v);
}
struct CopyParams{unsigned a,b,d,s;};
inline void Copy(LocalTensor<int32_t>d,LocalTensor<int32_t>s,uint64_t mask,uint8_t repeat,CopyParams p){
 assert(p.a==1&&p.b==1&&p.d==16&&p.s==15);
 vectors.push_back([=]{for(unsigned r=0;r<repeat;++r)for(unsigned i=0;i<mask;++i)d.SetValue(r*p.d*8+i,s.GetValue(r*p.s*8+i));});
}
}
struct Pipe{
 template<AscendC::HardEvent E>int AllocEventID(){for(int i=0;i<8;++i)if(!AscendC::allocated[int(E)][i]){AscendC::allocated[int(E)][i]=true;return i;}assert(false);return -1;}
 template<AscendC::HardEvent E>void ReleaseEventID(int i){assert(AscendC::allocated[int(E)][i]&&!AscendC::flags[int(E)][i]);AscendC::allocated[int(E)][i]=false;}
};
inline Pipe*GetTPipePtr(){static Pipe p;return &p;}
namespace deep_ep::ubx_combine_ep16::direct {
#ifndef DEEPEP_UBX_EP16_DIRECT_SEND_WIRES
#define DEEPEP_UBX_EP16_DIRECT_SEND_WIRES 0
#endif
#ifndef DEEPEP_UBX_EP16_DIRECT_FLAT_SEND
#define DEEPEP_UBX_EP16_DIRECT_FLAT_SEND 0
#endif
constexpr bool kBatchEntry=DEEPEP_UBX_EP16_DIRECT_ENTRY_READ!=0;
constexpr bool kRemoteFirst=DEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST!=0;
constexpr bool kFlatSend=DEEPEP_UBX_EP16_DIRECT_FLAT_SEND!=0;
constexpr unsigned kSendInputs=DEEPEP_UBX_EP16_DIRECT_SEND_WIRES?2:6;
constexpr unsigned kSendWires=DEEPEP_UBX_EP16_DIRECT_SEND_WIRES?DEEPEP_UBX_EP16_DIRECT_SEND_WIRES:6;
constexpr unsigned kWireRetireWidth=kSendWires>8?2:1,kWireRetireGroups=kSendWires/kWireRetireWidth,kPackedEvents=kWireRetireGroups;
constexpr unsigned kLanes=6,kRawDataBytes=7168,kInputStride=7424,kPacketBytes=7680,kMaxRowsPerSender=683,kMaxLocalRows=16384,kNoToken=UINT32_MAX;
struct SendLayout{static constexpr unsigned metadata=0,input=22016,wire=input+kSendInputs*7424,creditFrame=wire+kSendWires*7680,creditMask=creditFrame+4096,scratch=creditMask+128,bytes=scratch+512;};
struct Context{const uint64_t*peer_bases;uint8_t*expert_out,*send_counts,*row_meta,*source_plan,*source_weights,*y_out;unsigned rank,bs,capacity_rows,core,send_cores,recv_cores,generation;};
struct WorkRange{unsigned begin,count;};
inline WorkRange SplitRange(unsigned n,unsigned c,unsigned p){return {n*c/p,n*(c+1)/p-n*c/p};}
struct Bank{uint64_t Raw(unsigned t,unsigned k)const{return (t*8+k)*7680;}};
TARGET_IMPLEMENTATION
inline std::vector<uint64_t> destinations;
inline std::map<uint64_t,std::vector<uint8_t>> packets;
inline unsigned countReads=0,creditReads=0,inputLoads=0;
inline std::vector<unsigned> storeLoadCounts;
inline void Read(uint64_t a,AscendC::LocalTensor<uint8_t>u,unsigned n){if(n==4)++countReads;std::memcpy(u.p,reinterpret_cast<void*>(a),n);}
inline void Load(uint64_t a,AscendC::LocalTensor<uint8_t>u,unsigned n){assert(n==7168);++inputLoads;AscendC::loads.push_back([=]{std::memcpy(u.p,reinterpret_cast<void*>(a),n);});if(AscendC::loads.size()>AscendC::maxLoads)AscendC::maxLoads=AscendC::loads.size();}
inline void Store(uint64_t a,AscendC::LocalTensor<uint8_t>u,unsigned n){
 assert(n==7680);storeLoadCounts.push_back(inputLoads);std::vector<uint8_t>before(u.p,u.p+n);destinations.push_back(a);
 AscendC::stores.push_back([=]{assert(std::memcmp(before.data(),u.p,n)==0);assert(!packets.count(a));packets[a]=std::vector<uint8_t>(u.p,u.p+n);});
}
inline bool PrefetchBankCredits(const Context&c,const Bank&,AscendC::LocalTensor<uint8_t>){return DEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT && c.generation>=3;}
inline void AcquireBankCredits(const Context&c,const Bank&,unsigned targets,AscendC::LocalTensor<uint8_t>,bool prefetched=false){
 assert(prefetched==bool(DEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT && c.generation>=3));
 if(c.generation>=3){assert(targets);++creditReads;}
}
namespace sync{template<AscendC::HardEvent E>void Sync(){AscendC::SetFlag<E>(7);AscendC::WaitFlag<E>(7);}}
}
'''.replace('TARGET_IMPLEMENTATION',target))
    code=r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_send.hpp>
using namespace deep_ep::ubx_combine_ep16::direct;
int main(){
 std::array<uint64_t,16>bases{};for(unsigned i=0;i<16;++i)bases[i]=(uint64_t(i)+1)<<32;
 for(unsigned count:{0U,1U,5U,6U,7U,31U,128U,683U})for(unsigned gen:{1U,3U}){
  packets.clear();destinations.clear();countReads=creditReads=0;
  std::vector<uint8_t> ub(SendLayout::bytes+64,0xA5),expert((count+1)*7168,0xFE);
  std::vector<uint32_t>meta(count*8+8,0);std::array<uint32_t,384>prefix{};prefix[383]=count;
  for(unsigned row=0;row<count;++row){
   const unsigned s=row%16,t=row/128,k=(row/16)%8;
   meta[row*8]=s;meta[row*8+1]=t;meta[row*8+2]=k;meta[row*8+4]=72+row%24;
   for(unsigned j=0;j<7168;++j)expert[row*7168+j]=uint8_t(row*7+j);
  }
  auto original=meta;
  Context c{bases.data(),expert.data(),reinterpret_cast<uint8_t*>(prefix.data()),reinterpret_cast<uint8_t*>(meta.data()),nullptr,nullptr,nullptr,3,32,count,0,1,55,gen};
  // One synthetic sender owns this bounded range; production host admits24/28.
  auto beforeLoads=inputLoads;storeLoadCounts.clear();
  if(kBatchEntry)Read(uint64_t(c.send_counts)+383U*4U,{ub.data()+32+SendLayout::scratch},4U);
  RunSend(c,Bank{}, {ub.data()+32});
  if(count)assert(!storeLoadCounts.empty() && storeLoadCounts.front()-beforeLoads==(count<kWireRetireWidth+1?count:kWireRetireWidth+1));
  else assert(storeLoadCounts.empty());
  assert(countReads==1&&packets.size()==count&&meta==original);
  if(gen==3&&count>=16&&!kRemoteFirst)assert((destinations.front()>>32)!=1);
  for(unsigned row=0;row<count;++row){
   const unsigned s=row%16,t=row/128,k=(row/16)%8;
   auto& wire=packets.at(bases[s]+Bank{}.Raw(t,k));
   for(unsigned f=0;f<15;++f){
    for(unsigned j=0;j<480;++j){unsigned logical=f*480+j;assert(wire[f*512+j]==(logical<7168?expert[row*7168+logical]:0));}
    for(unsigned j=0;j<8;++j){float v;std::memcpy(&v,wire.data()+f*512+480+j*4,4);assert(v==1.0f);}
   }
  }
  for(unsigned j=0;j<32;++j)assert(ub[j]==0xA5&&ub[ub.size()-1-j]==0xA5);
  for(unsigned e=0;e<5;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::flags[e][i]&&!AscendC::allocated[e][i]);
 }
 assert(AscendC::maxLoads==2&&AscendC::loads.empty()&&AscendC::stores.empty()&&AscendC::vectors.empty());
}
'''
    src=tmp_path/'send.cpp';src.write_text(code);exe=tmp_path/'send'
    for entry_read in ([0,1] if (wire_option,flat_send,early_credit,remote_first)==(16,0,1,0) else [0]):
        subprocess.run([compiler,'-std=c++17','-DDEEPEP_UBX_EP16_DIRECT_SEND_WIRES='+str(wire_option),'-DDEEPEP_UBX_EP16_DIRECT_FLAT_SEND='+str(flat_send),'-DDEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT='+str(early_credit),'-DDEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST='+str(remote_first),'-DDEEPEP_UBX_EP16_DIRECT_ENTRY_READ='+str(entry_read),'-O2','-Wall','-Wextra','-Werror','-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
        subprocess.run([str(exe)],check=True)
