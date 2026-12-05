"""Execute production zero sender planning and source/relay loops with delayed DMA.

Host dependency/value model only; target CANN compilation remains mandatory.
"""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("debug_validate", [0, 1])
def test_actual_zero_sender_source_and_relay(tmp_path, debug_validate):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('requires C++17 compiler')
    header = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_zero_send.hpp').read_text()
    production = header[header.index('namespace deep_ep::ubx_dispatch_ep16 {'):]
    source = tmp_path / 'sender.cpp'
    source.write_text(r'''
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <deep_ep/impls/ep/ubx_ep16/local_sender_engine.h>
#include <cassert>
#include <cstring>
#include <vector>
#include <array>
#include <map>
#include <algorithm>
#include <functional>
#define __aicore__
#define __gm__
#define PIPE_V 0
#define __ubuf__
#define __VEC_SCOPE__ if(true)
#define EP_DEVICE_ASSERT(x) assert(x)
namespace ep=deep_ep::ubx_ep16;
namespace model {
struct Copy{uint64_t dst;const uint8_t* src;unsigned size;};
std::map<uint64_t,std::vector<uint8_t>> gm;
std::vector<Copy> output;
std::vector<std::pair<uint64_t,std::vector<uint8_t>>> writes;
std::vector<std::function<void()>> input;
unsigned readTokens=0,loads=0,waits=0,records=0,scalarJoins=0,reuses=0,vectorJoins=0,probes=0,bitmapWaits=0;
bool tryReady=false;
bool scalarReady=true,vectorReady=true,vectorTailDone=true,headerPublished=true;
uint8_t* payloadBegin=nullptr;
void Flush(){for(auto c:output){std::vector<uint8_t> v(c.src,c.src+c.size);gm[c.dst]=v;writes.emplace_back(c.dst,v);}output.clear();}
void Load(){for(auto& f:input)f();input.clear();}
void NoLiveOutput(uint8_t* p,unsigned n){for(auto c:output)assert(p+n<=c.src || p>=c.src+c.size);}
uint8_t Value(unsigned source,unsigned token,unsigned byte){return (source*13+token*7+byte*3)%251;}
}
namespace AscendC {
enum class CMPMODE {LT,GE};
namespace MicroAPI {
template<class T>struct RegTensor {T v[256]{};};
struct MaskReg {bool v[256]{};};
enum class HistogramsBinType {BIN0};enum class HistogramsType {FREQUENCY};
template<class T>MaskReg CreateMask(){MaskReg m;for(unsigned i=0;i<256/sizeof(T);++i)m.v[i]=true;return m;}
template<class T>MaskReg UpdateMask(uint32_t& n){MaskReg m;for(unsigned i=0;i<n;++i)m.v[i]=true;return m;}
template<class T,class V>void Arange(RegTensor<T>& d,V n){for(unsigned i=0;i<256/sizeof(T);++i)d.v[i]=n+i;}
template<class T,class V>void Duplicate(RegTensor<T>& d,V n){for(auto& x:d.v)x=T(n);}
template<class T>void DataCopy(RegTensor<T>& d,const T* p){for(unsigned i=0;i<256/sizeof(T);++i)d.v[i]=p[i];}
template<class T>void DataCopy(T* p,const RegTensor<T>& d,MaskReg m){for(unsigned i=0;i<256/sizeof(T);++i)if(m.v[i])p[i]=d.v[i];}
template<class T,CMPMODE C,class V>void Compares(MaskReg& out,const RegTensor<T>& a,V b,MaskReg m){
 for(unsigned i=0;i<256;++i)out.v[i]=m.v[i]&&(C==CMPMODE::LT?a.v[i]<T(b):a.v[i]>=T(b));}
inline void And(MaskReg& out,MaskReg a,MaskReg b,MaskReg m){for(unsigned i=0;i<256;++i)out.v[i]=m.v[i]&&a.v[i]&&b.v[i];}
template<class T,class V>void Adds(RegTensor<T>& d,const RegTensor<T>& a,V b,MaskReg m){for(unsigned i=0;i<256;++i)if(m.v[i])d.v[i]=a.v[i]+T(b);}
template<class T>void Select(RegTensor<T>& d,RegTensor<T> a,RegTensor<T> b,MaskReg m){for(unsigned i=0;i<256/sizeof(T);++i)d.v[i]=m.v[i]?a.v[i]:b.v[i];}
template<class D,class S>void Pack(RegTensor<D>& d,const RegTensor<S>& s){for(unsigned i=0;i<256/sizeof(S);++i)d.v[i]=D(s.v[i]);}
template<class D,class S>void UnPack(RegTensor<D>& d,const RegTensor<S>& s){for(unsigned i=0;i<256/sizeof(D);++i)d.v[i]=D(s.v[i]);}
template<class I,class O,HistogramsBinType,HistogramsType>void Histograms(RegTensor<O>& out,const RegTensor<I>& in,MaskReg m){
 for(unsigned i=0;i<256/sizeof(I);++i)if(m.v[i]&&in.v[i]<128)++out.v[in.v[i]];}
}
enum class HardEvent {MTE2_S,V_S,S_MTE3,S_V};
template<int>void PipeBarrier(){}
template<class T>struct LocalTensor {
 T* p;T* GetPhyAddr()const{return p;}
 LocalTensor operator[](unsigned n)const{return {p+n};}
 template<class U>LocalTensor<U>ReinterpretCast()const{return {reinterpret_cast<U*>(p)};}
 T GetValue(unsigned i)const {
  const auto* b=reinterpret_cast<const uint8_t*>(p+i);
  if(model::payloadBegin && b>=model::payloadBegin && b<model::payloadBegin+8*4096)assert(model::scalarReady);
  T v;std::memcpy(&v,p+i,sizeof(T));return v;
 }
 void SetValue(unsigned i,T v)const{
  auto* b=reinterpret_cast<uint8_t*>(p+i);
  if(model::payloadBegin && b>=model::payloadBegin && b<model::payloadBegin+8*4096){
   assert(model::vectorTailDone);model::NoLiveOutput(b,sizeof(T));model::headerPublished=false;
  }
  std::memcpy(p+i,&v,sizeof(T));
 }
};
template<class T>void Duplicate(LocalTensor<T> d,T value,unsigned n){
 model::NoLiveOutput(reinterpret_cast<uint8_t*>(d.p),n*sizeof(T));
 for(unsigned i=0;i<n;++i)d.p[i]=value;
}
}
namespace deep_ep::ubx_ep16 {
struct VectorEpoch {
 uint32_t value;
 AscendC::LocalTensor<uint32_t> Values(){return {&value};}
};
template<AscendC::HardEvent E>void Sync(){
 if constexpr(E==AscendC::HardEvent::MTE2_S){model::Load();model::scalarReady=true;++model::scalarJoins;}
 if constexpr(E==AscendC::HardEvent::V_S){model::vectorTailDone=true;model::scalarReady=true;++model::vectorJoins;}
 if constexpr(E==AscendC::HardEvent::S_MTE3)model::headerPublished=true;
}
}
namespace deep_ep::ubx_dispatch_ep16 {
namespace u=deep_ep::ubx_ep16;
void ReadGm(uint64_t addr,AscendC::LocalTensor<uint8_t> dst,unsigned n){
 if(model::gm.count(addr)) {auto& v=model::gm.at(addr);assert(v.size()>=n);std::memcpy(dst.p,v.data(),n);}
 else {bool found=false;for(auto& item:model::gm)if(addr>=item.first && addr+n<=item.first+item.second.size()){std::memcpy(dst.p,item.second.data()+addr-item.first,n);found=true;break;}
  if(!found)std::memcpy(dst.p,reinterpret_cast<void*>(addr),n);}
 model::scalarReady=true;
}
void CopyInGm(uint64_t addr,AscendC::LocalTensor<uint8_t> dst,unsigned n){
 assert(model::gm.count(addr));model::NoLiveOutput(dst.p,n);model::scalarReady=false;
 model::input.push_back([=](){auto& v=model::gm.at(addr);assert(v.size()==n);std::memcpy(dst.p,v.data(),n);});
}
void CopyOutGm(uint64_t addr,AscendC::LocalTensor<uint8_t> src,unsigned n){
 assert(model::input.empty() && model::headerPublished);model::output.push_back({addr,src.p,n});
}
void WaitLocalRoute(uint64_t addr,unsigned n,AscendC::LocalTensor<uint8_t>,u::VectorEpoch& epoch){
 assert(n==8 || n==1);if(n==1)++model::bitmapWaits;auto& b=model::gm.at(addr);assert(b.size()==n*512);
 for(unsigned f=0;f<n;++f)for(unsigned i=0;i<8;++i){uint32_t v;std::memcpy(&v,b.data()+f*512+480+i*4,4);assert(v==epoch.value);}
}
bool TryLocalRoute(uint64_t addr,unsigned n,AscendC::LocalTensor<uint8_t> scratch,u::VectorEpoch& epoch){
 ++model::probes;if(!model::tryReady)return false;
 auto& b=model::gm.at(addr);assert(n==1&&b.size()==512);(void)scratch;
 for(unsigned i=0;i<8;++i){uint32_t x;std::memcpy(&x,b.data()+480+i*4,4);assert(x==epoch.value);}
 return true;
}
struct LocalSenderIo {
 AscendC::LocalTensor<uint8_t> workspace,tokens;const u::BankLayout* mem;u::VectorEpoch* epoch;
 bool pending[8]{},notified[8]{},used[8]{};
 void BeginTokens(){}
 void Acquire(unsigned slot){assert(slot<8 && !notified[slot]);if(pending[slot]){model::Flush();pending[slot]=false;++model::reuses;}}
 void InitializeToken(unsigned off){
  auto* p=workspace.p+off;model::NoLiveOutput(p,4096);model::vectorReady=false;model::vectorTailDone=false;
  std::memset(p,0,4096);
  for(unsigned f=0;f<8;++f)for(unsigned i=0;i<8;++i)std::memcpy(p+f*512+480+i*4,&epoch->value,4);
 }
 void TokenInitReady(unsigned){model::vectorReady=true;}
 void TokenLoaded(unsigned slot){assert(!notified[slot] && !pending[slot]);notified[slot]=true;++model::loads;}
 void WaitLoad(unsigned slot){assert(notified[slot]);notified[slot]=false;model::Load();++model::waits;}
 void Record(unsigned slot){assert(!notified[slot] && !pending[slot]);pending[slot]=true;used[slot]=true;++model::records;}
 void FinishTokenLoads(){model::Load();}
 void FinishTokenWrites(){model::Flush();for(unsigned i=0;i<8;++i){assert(!notified[i]);pending[i]=false;}}
};
}
namespace deep_ep::ubx_ep16 {
void ReadLocalToken(deep_ep::ubx_dispatch_ep16::LocalSenderIo& io,const LocalSenderLaunchArgs& args,
 unsigned token,unsigned offset){
 assert(model::vectorReady);++model::readTokens;auto* p=io.workspace.p+offset;
 model::NoLiveOutput(p,4096);
 model::input.push_back([=](){for(unsigned b=0;b<3744;++b)
  p[LocalPayloadOffset(b)]=(b>=3696 && b<3712)?0:model::Value(args.rank,token,b);});
}
}
''' + production + r'''
using namespace deep_ep::ubx_dispatch_ep16;
struct Trace {template<class... T>void Mark(T...) {}};
struct Expected {uint64_t address;unsigned source,token;};
void Check(const std::vector<uint32_t>& route,unsigned source,unsigned bs,unsigned bank,
 const std::array<uint64_t,16>& bases,std::vector<Expected>& expected,bool relayOnly){
 uint32_t count[384]{};ep::ZeroBankLayout mem(bs,bank);
 for(unsigned t=0;t<bs;++t){bool mirror=false;
  for(unsigned k=0;k<8;++k){unsigned e=route[t*8+k];if(e>=384)continue;
   unsigned q=count[e]++,d=e/24;bool relay=ep::zero::TwoHop(source,d);
   if(relay)mirror=true;
   if(relay==relayOnly){uint64_t slot=(uint64_t(e%24)*16+source)*bs+q;
    expected.push_back({bases[d]+mem.recv+slot*4096,source,t});}
  }
  if(mirror && !relayOnly)expected.push_back({bases[source^2]+mem.mirror+uint64_t(t)*4096,source,t});
 }
}
void InstallBitmap(const std::vector<uint32_t>& route,unsigned source,unsigned bs,unsigned bank,
 const std::array<uint64_t,16>& bases,unsigned epoch){
 ep::ZeroBankLayout mem(bs,bank);std::vector<uint8_t> b(512,0);uint32_t words[128]{};
 for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){unsigned e=route[t*8+k];
  if(e<384 && ep::zero::TwoHop(source,e/24))words[24+t/32]|=1U<<(t%32);}
 for(unsigned i=120;i<128;++i)words[i]=epoch;
 std::memcpy(b.data(),words,512);model::gm[bases[source^2]+mem.countRecv+source*512]=b;
}
void Run(const std::vector<uint32_t>& route,unsigned source,unsigned bs,unsigned bank,
 const std::array<uint64_t,16>& bases,unsigned epoch){
 for(unsigned worker=0;worker<24;++worker){
  std::vector<uint8_t> bytes(ep::kLocalWorkspaceBytes,0xa5);model::payloadBegin=bytes.data()+ep::kLocalTokenOffset;
  model::scalarReady=true;model::vectorReady=true;
  ep::LocalSenderLaunchArgs args{};args.bs=bs;args.rank=source;
  args.expertIds=uint64_t(route.data());args.recvBases=uint64_t(bases.data());
  ep::ZeroBankLayout mem(bs,bank);ep::VectorEpoch ev{epoch};Trace trace;
  unsigned joins=model::vectorJoins,probes=model::probes,waits=model::bitmapWaits;
  RunZeroSender(args,worker,mem,{bytes.data()},ev,trace);
  assert(model::vectorJoins-joins==2); // seed join + one batch init, never per-token
  auto segment=ep::Ep16TokenSegment(bs,worker);
  bool nonempty=false;
  for(unsigned t=segment.first;t<segment.first+segment.count;++t)
   for(unsigned k=0;k<8;++k)nonempty|=route[t*8+k]<384;
  assert(model::probes-probes==unsigned(nonempty));
  assert(model::bitmapWaits-waits==unsigned(!nonempty||!model::tryReady));
  assert(model::output.empty() && model::input.empty());model::payloadBegin=nullptr;
 }
}
int main(){
 std::array<uint64_t,16>bases;for(unsigned s=0;s<16;++s)bases[s]=(uint64_t(s)+1)<<44;
 for(unsigned bs:{32U,64U,128U})for(unsigned source=0;source<16;++source)
 for(unsigned mode=0;mode<4;++mode){
  unsigned bank=mode&1,epoch=mode==3?0xfffffffeU:mode+1;model::tryReady=(mode&1)==0;
  model::gm.clear();model::writes.clear();model::readTokens=model::loads=model::waits=model::records=model::scalarJoins=model::reuses=0;
  std::vector<uint32_t> route(bs*8),peer(bs*8),empty(bs*8,UINT32_MAX);
  std::vector<unsigned> direct,relay;
  for(unsigned d=0;d<16;++d)(ep::zero::TwoHop(source,d)?relay:direct).push_back(d);
  for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){
   unsigned d=(mode==0?direct[k%direct.size()]:mode==1?relay[k%relay.size()]:(t*3+k)%16);
   route[t*8+k]=mode==3 || (mode==2 && k==7 && t%3==0)?UINT32_MAX:
    d*24+(t+k)%24;
   // Paired source phase stays nonempty so its subsequent relay wraps eight slots at BS128.
   peer[t*8+k]=mode==3?UINT32_MAX:((t+k+source)%16)*24+(t*3+k)%24;
  }
  AscendC::LocalTensor<uint32_t> routeView{route.data()};assert(ValidZeroRoutes(routeView,0,bs));
  if(mode!=3){auto saved=route[1];route[1]=route[0];assert(!ValidZeroRoutes(routeView,0,bs));route[1]=saved;}
  uint32_t counts[384]{};AscendC::LocalTensor<uint32_t> seen{counts};
  if(mode!=3){counts[route[0]]=bs;uint32_t h[9],d[8],n;assert(!BuildZeroTokenHeader(routeView,seen,bs,source,0,h,d,n));}
  for(unsigned worker=0;worker<24;++worker){
   const auto segment=ep::Ep16TokenSegment(bs,worker);uint32_t scalar[384]{},vector[384]{};
   SeedZeroSender(routeView,AscendC::LocalTensor<uint32_t>{scalar},segment.first);
   SeedZeroSenderVector(routeView,AscendC::LocalTensor<uint32_t>{vector},segment.first);
   assert(std::equal(scalar,scalar+384,vector));
   assert(ValidZeroRoutes(routeView,segment.first,segment.count));
  }
  InstallBitmap(empty,source^2,bs,bank,bases,epoch);
  Run(route,source,bs,bank,bases,epoch);
  InstallBitmap(route,source,bs,bank,bases,epoch);
  Run(peer,source^2,bs,bank,bases,epoch);
  std::vector<Expected> expected;Check(route,source,bs,bank,bases,expected,false);
  Check(peer,source^2,bs,bank,bases,expected,false);Check(route,source,bs,bank,bases,expected,true);
  assert(expected.size()==model::writes.size());
  std::map<uint64_t,std::pair<unsigned,unsigned>> wanted;
  for(auto e:expected)assert(wanted.emplace(e.address,std::make_pair(e.source,e.token)).second);
  std::map<std::pair<unsigned,unsigned>,bool> mirrorSeen;ep::ZeroBankLayout checkMem(bs,bank);
  for(auto& output:model::writes){auto it=wanted.find(output.first);assert(it!=wanted.end());
   unsigned s=it->second.first,t=it->second.second;wanted.erase(it);auto& wire=output.second;
   auto identity=std::make_pair(s,t);
   bool mirror=output.first==bases[s^2]+checkMem.mirror+uint64_t(t)*4096;
   if(mirror){assert(!mirrorSeen[identity]);mirrorSeen[identity]=true;}
   else {unsigned d=0;while(d<16 && !(output.first>=bases[d] && output.first<bases[d]+(1ULL<<34)))++d;
    assert(d<16);if(!ep::zero::TwoHop(s,d))assert(!mirrorSeen[identity]);}
   assert(wire.size()==4096);for(unsigned b=0;b<3744;++b)
    assert(wire[ep::LocalPayloadOffset(b)]==((b>=3696 && b<3712)?0:model::Value(s,t,b)));
   auto* header=reinterpret_cast<uint32_t*>(wire.data()+3968);
   assert(header[0]<=8);
   for(unsigned i=header[0]+1;i<24;++i)assert(header[i]==0);
   for(unsigned f=0;f<8;++f)for(unsigned i=0;i<8;++i){uint32_t v;std::memcpy(&v,wire.data()+f*512+480+i*4,4);assert(v==epoch);}
   if(header[0]){AscendC::LocalTensor<uint32_t> h{header};assert(ValidateZeroRelayHeader(h,bs,s));
    auto count=header[0];header[0]=9;assert(!ValidateZeroRelayHeader(h,bs,s));header[0]=count;
    header[23]=1;assert(!ValidateZeroRelayHeader(h,bs,s));header[23]=0;
    assert(ValidZeroRelayTarget(header[1],bs,s));
    assert(!ValidZeroRelayTarget(header[1],bs,s^2));
    header[1]=UINT32_MAX;assert(!ValidateZeroRelayHeader(h,bs,s));
    assert(!ValidZeroRelayTarget(header[1],bs,s));
   }
  }
  assert(wanted.empty() && model::loads==model::waits && model::records==model::loads);
  assert(model::readTokens==(mode==3?0:2*bs));
  if(bs==128 && mode==1)assert(model::reuses>0);
 }
}
''')
    binary = tmp_path / 'sender'
    subprocess.run([compiler, '-std=c++17', '-O2', '-fno-strict-aliasing', '-Wall', '-Wextra', '-Werror',
                    '-DDEEPEP_EP16_ZERO_DEBUG_VALIDATE=' + str(debug_validate), '-I', str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
