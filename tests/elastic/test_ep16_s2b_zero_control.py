"""Actual zero count producer/relay control flow under host DMA endpoints."""
from pathlib import Path
import subprocess
ROOT = Path(__file__).resolve().parents[2]


def extract(text, name):
    start = text.index('__aicore__ inline void ' + name + '(')
    opening = text.index('{', start)
    depth, end = 1, opening + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]


def test_zero_control_topology_layout_and_actual_workers(tmp_path):
    control = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_zero_control.hpp').read_text()
    workers = extract(control, 'ProduceZeroCounts') + extract(control, 'RelayZeroCounts')
    source = tmp_path / 'zero_control.cpp'
    source.write_text(r'''
#define __aicore__
#define PIPE_V 0
#include <deep_ep/layout/ep/ubx_dispatch_ep16.hpp>
#include <array>
#include <vector>
#include <map>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <cstring>
#include <cassert>
namespace u=deep_ep::ubx_ep16;
namespace AscendC {
 enum class HardEvent{S_V,V_S,S_MTE3,V_MTE3,MTE3_S};
 template<int>void PipeBarrier(){}
 template<class T>struct LocalTensor{unsigned char* p;
  LocalTensor<T>operator[](unsigned i)const{return {p+i*sizeof(T)};}
  template<class Q>LocalTensor<Q>ReinterpretCast()const{return {p};}
  T GetValue(unsigned i)const{T x;std::memcpy(&x,p+i*sizeof(T),sizeof(T));return x;}
  void SetValue(unsigned i,T x)const{std::memcpy(p+i*sizeof(T),&x,sizeof(T));}
 };
 template<class T>void Duplicate(LocalTensor<T> w,T x,unsigned n){for(unsigned i=0;i<n;++i)w.SetValue(i,x);}
}
namespace deep_ep::ubx_ep16 {
 template<AscendC::HardEvent>void Sync(){}
 struct VectorEpoch{unsigned epoch;
  void Copy(AscendC::LocalTensor<unsigned> w,unsigned n){for(unsigned i=0;i<n;++i)w.SetValue(i,epoch);}
 };
}
using Bytes=AscendC::LocalTensor<unsigned char>;
std::mutex mutex;std::condition_variable cv;
std::map<uint64_t,std::vector<unsigned char>> memory;
struct View{unsigned rank;void* peer_ptr(unsigned r){return reinterpret_cast<void*>(uint64_t(r+1)<<56);}
 void*local_ptr(){return peer_ptr(rank);}};
struct DispatchContext{View view;void* expert_ids;};
void ReadGm(uint64_t address,Bytes w,unsigned n){
 if(address<(1ULL<<56)){std::memcpy(w.p,reinterpret_cast<void*>(address),n);return;}
 std::lock_guard<std::mutex> lock(mutex);auto& body=memory.at(address);assert(body.size()>=n);std::memcpy(w.p,body.data(),n);
}
void CopyOutGm(uint64_t address,Bytes w,unsigned n){std::lock_guard<std::mutex> lock(mutex);
 assert(n==512&&!memory.count(address));memory[address]=std::vector<unsigned char>(w.p,w.p+n);cv.notify_all();}
void WriteGm(uint64_t address,Bytes w,unsigned n){CopyOutGm(address,w,n);}
void WaitLocalRoute(uint64_t address,unsigned fragments,Bytes,u::VectorEpoch& epoch){
 assert(fragments==1);std::unique_lock<std::mutex> lock(mutex);cv.wait(lock,[&]{
  if(!memory.count(address))return false;
  auto& body=memory.at(address);
  for(unsigned i=0;i<8;++i){unsigned x;std::memcpy(&x,body.data()+480+i*4,4);if(x!=epoch.epoch)return false;}return true;});
}
void CountZeroDestination(Bytes routes,unsigned bs,unsigned target,Bytes frame){
 auto input=routes.ReinterpretCast<unsigned>(),output=frame.ReinterpretCast<unsigned>();
 for(unsigned e=0;e<24;++e)output.SetValue(e,0);
 for(unsigned i=0;i<bs*8;++i){unsigned e=input.GetValue(i);if(e<384&&e/24==target)output.SetValue(e%24,output.GetValue(e%24)+1);}
}
''' + workers + r'''
int main(){
 for(unsigned s=0;s<16;++s){unsigned seen[16]{};
  for(unsigned i=0;i<6;++i){unsigned target=u::zero::TwoHopTargetRank(s,i);
   assert(target<16&&u::zero::TwoHop(s,target)&&++seen[target]==1);
   assert(u::zero::RelayIndex(s,target)==i);}
  for(unsigned d=0;d<16;++d)assert(bool(seen[d])==u::zero::TwoHop(s,d));
 }
 for(unsigned bs:{32U,64U,128U})for(unsigned bank:{0U,1U})for(unsigned mode=0;mode<3;++mode){
  u::ZeroBankLayout mem(bs,bank);assert(mem.recv==uint64_t(bank)*(4ULL<<30)+32768);
  assert(mem.mirror==mem.recv+uint64_t(24)*16*bs*4096);
  assert(mem.countRecv==mem.mirror+uint64_t(bs)*4096&&mem.countRelay==mem.countRecv+8192);
  assert(mem.end==mem.countRelay+3072&&mem.end<uint64_t(bank+1)*(4ULL<<30));
  memory.clear();std::array<std::vector<unsigned>,16> routes;
  for(unsigned s=0;s<16;++s){routes[s].resize(bs*8);
   for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k)
    routes[s][t*8+k]=mode==0?~0U:mode==1?u::zero::TwoHopTargetRank(s,0)*24+k:(s*24+t*7+k)%384;}
  std::vector<std::thread> threads;
  // All relay workers can start before their source producer.
  for(int s=15;s>=0;--s)for(unsigned i=0;i<6;++i)threads.emplace_back([&,s,i]{
   std::array<unsigned char,65536> w{};u::VectorEpoch epoch{bank+3};DispatchContext ctx{{unsigned(s)},routes[s].data()};
   RelayZeroCounts(ctx,40+i,mem,{w.data()},epoch);});
  for(int s=15;s>=0;--s)for(unsigned d=0;d<16;++d)threads.emplace_back([&,s,d]{
   std::array<unsigned char,65536> w{};u::VectorEpoch epoch{bank+3};DispatchContext ctx{{unsigned(s)},routes[s].data()};
   ProduceZeroCounts(ctx,24+d,mem,{w.data()},epoch);});
  for(auto& t:threads)t.join();
  assert(memory.size()==16*(16+6));
  for(unsigned d=0;d<16;++d)for(unsigned s=0;s<16;++s){
   auto& data=memory.at((uint64_t(d+1)<<56)+mem.countRecv+s*512);assert(data.size()==512);
   unsigned expected[128]{};
   for(unsigned token=0;token<bs;++token)for(unsigned k=0;k<8;++k){unsigned e=routes[s][token*8+k];
    if(e<384&&e/24==d)++expected[e%24];
    if(d==(s^2)&&e<384&&u::zero::TwoHop(s,e/24))expected[24+token/32]|=1U<<(token%32);}
   for(unsigned i=120;i<128;++i)expected[i]=bank+3;
   assert(std::memcmp(data.data(),expected,512)==0);
  }
 }
}
''')
    binary = tmp_path / 'zero_control'
    subprocess.run(['c++', '-std=c++17', '-O2', '-pthread', '-Wall', '-Wextra', '-Werror', '-I',
                    str(ROOT / 'deep_ep/include'), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=60)


def test_actual_snapshot_poll_rejects_stale_and_partial_epochs(tmp_path):
    text = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_zero_control.hpp').read_text()
    wait = extract(text, 'WaitZeroCounts')
    source = tmp_path / 'snapshot.cpp'
    source.write_text(r'''
#include <array>
#include <cstring>
#include <cassert>
#include <cstdint>
#define __aicore__
#define PIPE_V 0
namespace AscendC {
 enum class HardEvent{V_MTE2,MTE2_V,V_S,S_V};
 template<int>void PipeBarrier(){}
 template<class T>struct LocalTensor {unsigned char* p;
  LocalTensor<T>operator[](unsigned i)const{return {p+i*sizeof(T)};}
  template<class Q>LocalTensor<Q>ReinterpretCast()const{return {p};}
  T GetValue(unsigned i)const{T value;std::memcpy(&value,p+i*sizeof(T),sizeof(T));return value;}
  void SetValue(unsigned i,T v)const{std::memcpy(p+i*sizeof(T),&v,sizeof(T));}
 };
}
namespace u {
 template<AscendC::HardEvent>void Sync(){}
 struct VectorEpoch{unsigned epoch;};
 void MatchEpoch(AscendC::LocalTensor<unsigned char> mask,AscendC::LocalTensor<unsigned> flags,
  unsigned n,unsigned,VectorEpoch* epoch){assert(n==128);
  std::memset(mask.p,0,16);for(unsigned i=0;i<n;++i)if(flags.GetValue(i)==epoch->epoch)mask.p[i/8]|=1U<<(i%8);}
}
using Bytes=AscendC::LocalTensor<unsigned char>;
std::array<std::array<unsigned,2048>,2> banks;
unsigned current=0,bank=0,polls=0,reads=0;
void CopyLocalRouteBlocks(uint64_t address,Bytes target,unsigned n,unsigned bytes,unsigned gap,unsigned stride){
 assert(address==480&&n==16&&bytes==32&&gap==480&&stride==0);++polls;
 // One word remains stale through poll3, even though127/128 match already.
 for(unsigned s=0;s<16;++s)for(unsigned k=0;k<8;++k){unsigned value=(polls>=4||s!=15||k!=7)?current:current-1;
  banks[bank][s*128+120+k]=value;target.ReinterpretCast<unsigned>().SetValue(s*8+k,value);}
}
void ReadGm(uint64_t address,Bytes out,unsigned bytes){
 assert(address==0&&bytes==8192&&polls==4);++reads;
 for(unsigned s=0;s<16;++s)for(unsigned k=0;k<8;++k)assert(banks[bank][s*128+120+k]==current);
 std::memcpy(out.p,banks[bank].data(),8192);
}
''' + wait + r'''
int main(){
 for(unsigned epoch=1;epoch<=6;++epoch){current=epoch;bank=epoch%2;polls=reads=0;
  unsigned other=bank^1;auto saved=banks[other];
  for(unsigned s=0;s<16;++s)for(unsigned e=0;e<24;++e)banks[bank][s*128+e]=epoch*1000+s*24+e;
  std::array<unsigned char,8192> snapshot{};std::array<unsigned char,1024> scratch{};u::VectorEpoch model{epoch};
  WaitZeroCounts(0,{snapshot.data()},{scratch.data()},model);
  assert(polls==4&&reads==1&&banks[other]==saved);
  assert(std::memcmp(snapshot.data(),banks[bank].data(),8192)==0);
 }
}
''')
    binary = tmp_path / 'snapshot'
    subprocess.run(['c++', '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
