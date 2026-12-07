"""Actual plane8 sender scheduling with a queue-recording qualified-pipeline stub.

The Direct pipeline's delayed-DMA/event tests cover its internals separately;
this test verifies plane8 role partition, chunks, targets and immutable metadata.
"""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_production_plane8_sender_roles_chunks_and_targets(tmp_path):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    folder=tmp_path/'deep_ep/impls/ep';folder.mkdir(parents=True)
    (folder/'ubx_combine_ep16_plane8_io.hpp').write_text(r'''
#pragma once
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>
#define __aicore__
#define EP_DEVICE_ASSERT(x) assert(x)
namespace AscendC{
template<class T>struct LocalTensor{uint8_t*p;LocalTensor operator[](unsigned i)const{return{p+i*sizeof(T)};}template<class U>LocalTensor<U>ReinterpretCast()const{return{p};}T GetValue(unsigned i)const{T x;std::memcpy(&x,p+i*sizeof(T),sizeof(T));return x;}void SetValue(unsigned i,T x)const{std::memcpy(p+i*sizeof(T),&x,sizeof(T));}};
}
namespace deep_ep::ubx_combine_ep16{
constexpr unsigned kRawDataBytes=7168;
struct WorkRange{unsigned begin,count;};
inline WorkRange SplitRange(unsigned n,unsigned c,unsigned p){return{n*c/p,n*(c+1)/p-n*c/p};}
inline unsigned Popcount8(unsigned x){return __builtin_popcount(x&255);}
namespace direct{
constexpr unsigned kMaxLocalRows=16384;
struct SendLayout{static constexpr unsigned metadata=0,scratch=180000;};
inline unsigned Target(unsigned r,unsigned c,unsigned s){return(r+c+s)&15;}
inline bool open=false;
inline std::vector<std::pair<uint64_t,uint64_t>>queued;
struct SendPipeline{
 explicit SendPipeline(AscendC::LocalTensor<uint8_t>){}
 void Init(){assert(!open);open=true;}
 void Queue(uint64_t a,uint64_t b){assert(open);queued.push_back({a,b});}
 void Flush(){assert(open);}
 void Finish(){assert(open);open=false;}
};
}
namespace plane8{
namespace d=direct;
constexpr unsigned kSendCores=28,kNoRow=UINT32_MAX;
struct Context{const uint64_t*peer_bases;uint8_t*expert_out,*send_counts,*row_meta,*source_plan,*source_weights,*owner_weights,*y_out;unsigned rank,bs,capacity_rows,core,member_cores,generation,local_rows;};
struct Bank{
 uint64_t Raw(unsigned t,unsigned k)const{return(uint64_t(t)*8+k)*7680;}
 uint64_t Member(unsigned s,unsigned t,unsigned k)const{return(1ULL<<24)+((uint64_t((s&1)|((s>>2)<<1))*128+t)*8+k)*7680;}
};
inline unsigned reads=0,maxMetadataRead=0;
inline void Read(uint64_t a,AscendC::LocalTensor<uint8_t>u,unsigned n){if(n!=4){++reads;if(n>maxMetadataRead)maxMetadataRead=n;assert(n<=512*32);}std::memcpy(u.p,reinterpret_cast<void*>(a),n);}
}
}
''')
    (folder/'ubx_combine_ep16_direct_send.hpp').write_text('#pragma once\n')
    code=r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_plane8_send.hpp>
using namespace deep_ep::ubx_combine_ep16;
using namespace plane8;
int main(){
 // Exhaustive classifier across ranks and all masks. Reducer chosen actual
 // rank only when the row is opposite and mask popcount>=2.
 for(unsigned r=0;r<16;++r)for(unsigned s=0;s<16;++s)for(unsigned mask=0;mask<256;++mask){
  unsigned reducer=(r+1)%16;
  auto got=ClassifySend(r,s,mask|(reducer<<11));
  if(((r^s)&2)&&__builtin_popcount(mask)>=2){assert(got.kind==SendKind::Member&&got.target==reducer);assert(ClassifySend(r,s,mask|(r<<11)).kind==SendKind::Skip);}
  else assert(got.target==s&&got.kind==(r/4==s/4?SendKind::LocalDirect:SendKind::CrossDirect));
 }
 for(unsigned split:{18U,20U,22U})for(unsigned count:{0U,1U,511U,512U,513U,16384U}){
  std::vector<uint32_t>meta(count*8U,0);std::array<uint32_t,384>counts{};counts[383]=count;
  std::vector<uint8_t>ub(181000,0xA5);std::array<uint64_t,16>peers{};for(unsigned p=0;p<16;++p)peers[p]=(uint64_t(p)+1)<<40;
  const unsigned rank=6;
  std::map<uint64_t,uint64_t>expected;
  for(unsigned i=0;i<count;++i){
   unsigned source=(i/1024)%16,t=(i/8)%128,k=i%8;
   // Alternate reducer-local, member, and ordinary Direct rows.
   unsigned word=i%3==0?(3U|(rank<<11)):i%3==1?(3U|(14U<<11)):0U;
   meta[i*8]=source;meta[i*8+1]=t;meta[i*8+2]=k;meta[i*8+4]=rank*24+i%24;meta[i*8+5]=word;
   bool reduced=((rank^source)&2)&&__builtin_popcount(word&255)>=2;
   unsigned reducer=(word>>11)&15;
   if(reduced&&reducer==rank)continue;
   unsigned dst=reduced?reducer:source;
   auto off=reduced?Bank{}.Member(source,t,k):Bank{}.Raw(t,k);
   expected[0x10000000ULL+uint64_t(i)*7168]=peers[dst]+off;
  }
  auto original=meta;d::queued.clear();
  for(unsigned core=0;core<28;++core){
   Context ctx{peers.data(),reinterpret_cast<uint8_t*>(0x10000000ULL),reinterpret_cast<uint8_t*>(counts.data()),reinterpret_cast<uint8_t*>(meta.data()),nullptr,nullptr,nullptr,nullptr,rank,128,count,core,split,5,count};
   auto before=d::queued.size();RunSend(ctx,Bank{}, {ub.data()});assert(!d::open);
   bool sawLocal=false;
   for(unsigned j=before;j<d::queued.size();++j){
    auto row=(d::queued[j].first-0x10000000ULL)/7168;unsigned source=meta[row*8],word=meta[row*8+5];
    bool member=((rank^source)&2)&&__builtin_popcount(word&255)>=2;
    if(core<split){if(!member)sawLocal=true;else assert(!sawLocal);assert(member||source/4==rank/4);}
    else assert(!member&&source/4!=rank/4);
   }
  }
  assert(meta==original&&d::queued.size()==expected.size());
  std::map<uint64_t,uint64_t>actual;
  for(auto x:d::queued){assert(!actual.count(x.first));actual[x.first]=x.second;}
  assert(actual==expected);
 }
 assert(maxMetadataRead==512*32);
}
'''
    src=tmp_path/'send.cpp';src.write_text(code);exe=tmp_path/'send'
    subprocess.run([compiler,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
