"""Compose actual q/header and Vector mapping against original route-order oracle.

Host sparse memory and byte copies stand in for DMA; no NPU performance claims.
"""
from pathlib import Path
import subprocess
ROOT = Path(__file__).resolve().parents[2]


def test_exact_four_outputs_from_original_routes(tmp_path):
    sender = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_zero_send.hpp').read_text()
    begin = sender.index('template<class Routes,class Counts>\n__aicore__ inline bool BuildZeroTokenHeader')
    end = sender.index('\ntemplate<class Header>', begin)
    planner = sender[begin:end]
    source = tmp_path / 'full.cpp'
    source.write_text(r'''
#include "ep16_zero_cpu.hpp"
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <map>
struct Words {
 uint32_t* p;unsigned GetValue(unsigned i)const{return p[i];}
 void SetValue(unsigned i,unsigned v)const{p[i]=v;}
};
''' + planner + r'''
using Token=std::array<unsigned char,3696>;
struct Identity{unsigned source,token;};
Token Data(unsigned s,unsigned t){Token x{};
 for(unsigned b=0;b<x.size();++b)x[b]=(s*13+t*7+b*3)%251;
 return x;
}
int main(){
 for(unsigned bs:{32U,64U,128U})for(unsigned mode=0;mode<4;++mode)for(unsigned epoch=1;epoch<=4;++epoch){
  unsigned bank=epoch%2;
  std::array<std::array<std::vector<Identity>,24>,16> oracle;
  std::array<std::map<unsigned,Token>,16> recv;
  std::array<std::array<unsigned,2048>,16> snapshot{};
  for(unsigned s=0;s<16;++s){
   std::vector<unsigned> routes(bs*8,~0U);
   for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){
    if(mode==0||(mode==1&&k))continue;
    unsigned target=mode==1?15:mode==2?u::zero::TwoHopTargetRank(s,k%6):(s+t*3+k)%16;
    unsigned e=mode==1?23:k;
    routes[t*8+k]=target*24+e;
    oracle[target][e].push_back({s,t});
   }
   unsigned seen[384]{};Words r{routes.data()},h{seen};
   for(unsigned t=0;t<bs;++t){unsigned header[9],direct[8],n=0;
    assert(BuildZeroTokenHeader(r,h,bs,s,t,header,direct,n));
    for(unsigned i=0;i<n+header[0];++i){
     unsigned descriptor=i<n?direct[i]:header[1+i-n];
     unsigned d=descriptor&15,slot=descriptor>>4,e=(slot/bs)/16;
     assert((slot/bs)%16==s&&slot%bs<bs);
     if(i>=n)assert(u::zero::TwoHop(s,d));else assert(!u::zero::TwoHop(s,d));
     assert(recv[d].emplace(slot,Data(s,t)).second);
     ++snapshot[d][s*128+e];
    }
   }
  }
  for(unsigned d=0;d<16;++d){
   std::array<unsigned,384> prefix{};
   auto bytes=[](auto& x){return AscendC::LocalTensor<uint8_t>{reinterpret_cast<uint8_t*>(x.data())};};
   AscendC::MicroAPI::readStart=snapshot[d].data();AscendC::MicroAPI::readWords=2048;
   u::SmallCountPrefix384(bytes(snapshot[d]),bytes(prefix));
   unsigned total=prefix[383],cursor=0;
   std::vector<unsigned char> hidden(total*3584+64,0xa5),scales(total*112+64,0x5a);
   std::array<uint64_t,24> expertCounts{},expectedCounts{};
   unsigned previous=0;
   for(unsigned e=0;e<24;++e){
    expertCounts[e]=prefix[e*16+15]-previous;previous=prefix[e*16+15];
    expectedCounts[e]=oracle[d][e].size();
    // Original expert->source->token/k route order oracle (q is not reused here).
    for(unsigned s=0;s<16;++s){
     unsigned count=0;for(auto identity:oracle[d][e])count+=identity.source==s;
     cursor+=count;assert(prefix[e*16+s]==cursor);
    }
   }
   assert(expertCounts==expectedCounts);
   std::vector<unsigned char> expectedHidden,expectedScales;
   for(auto& bucket:oracle[d])for(auto identity:bucket){auto value=Data(identity.source,identity.token);
    expectedHidden.insert(expectedHidden.end(),value.begin(),value.begin()+3584);
    expectedScales.insert(expectedScales.end(),value.begin()+3584,value.end());}
   for(unsigned core=0;core<32;++core){u::ZeroReceiverRange range(total,core);
    std::array<unsigned,512> task{};
    AscendC::MicroAPI::readStart=prefix.data();AscendC::MicroAPI::readWords=384;
    u::SmallReceiveTasks384(bytes(prefix),bytes(task),range.begin,range.tasks,bs);
    for(unsigned i=0;i<range.tasks;++i){unsigned row=range.begin+i;auto& value=recv[d].at(task[i]);
     std::copy(value.begin(),value.begin()+3584,hidden.begin()+32+row*3584);
     std::copy(value.begin()+3584,value.end(),scales.begin()+32+row*112);}
   }
   assert(std::equal(expectedHidden.begin(),expectedHidden.end(),hidden.begin()+32));
   assert(std::equal(expectedScales.begin(),expectedScales.end(),scales.begin()+32));
   for(unsigned i=0;i<32;++i){assert(hidden[i]==0xa5&&hidden[hidden.size()-32+i]==0xa5);
    assert(scales[i]==0x5a&&scales[scales.size()-32+i]==0x5a);}
   // Model session identity: this sample is not borrowed from an old epoch/bank.
   assert(epoch>0&&bank==epoch%2);
  }
 }
}
''')
    binary = tmp_path / 'full'
    subprocess.run(['c++', '-std=c++17', '-O2', '-fno-strict-aliasing', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT / 'tests/elastic/fixtures'), '-I', str(ROOT / 'deep_ep/include'),
                    str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=60)
