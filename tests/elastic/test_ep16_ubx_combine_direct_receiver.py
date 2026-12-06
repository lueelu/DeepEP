"""Production Receiver under delayed pipe queues. CPU model is not CANN proof."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_receiver_flag_credit_weights_and_helpers(tmp_path):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    stub=tmp_path/'deep_ep/impls/ep/ubx_combine_ep16_direct_io.hpp'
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
inline unsigned payloadLoads=0,maxPendingLoads=0;
inline std::function<void(uint8_t*)> afterFlagRead;
inline void DataCopy(LocalTensor<uint8_t>d,GlobalTensor s,DataCopyParams p){if(p.len==15)++payloadLoads;m2.add([=]{for(unsigned i=0;i<p.n;++i)std::memcpy(d.p+i*(p.len+p.dst)*32,s.p+i*(p.len+p.src)*32,p.len*32);if(p.n==120 && afterFlagRead)afterFlagRead(s.p);});if(m2.issued-m2.done>maxPendingLoads)maxPendingLoads=m2.issued-m2.done;}
inline void DataCopy(GlobalTensor d,LocalTensor<uint8_t>s,DataCopyParams p){m3.add([=]{for(unsigned i=0;i<p.n;++i)std::memcpy(d.p+i*(p.len+p.dst)*32,s.p+i*(p.len+p.src)*32,p.len*32);});}
inline void ReduceSum(LocalTensor<float>d,LocalTensor<float>s,LocalTensor<float>,unsigned mask,unsigned repeat,unsigned stride){assert(mask==64&&repeat==15&&stride==8);vec.add([=]{float v=0;for(unsigned i=0;i<960;++i)v+=s.GetValue(i);d.SetValue(0,v);});}
inline void Cast(LocalTensor<float>d,LocalTensor<bfloat16_t>s,RoundMode,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,fp(s.GetValue(i)));});}
inline void Cast(LocalTensor<bfloat16_t>d,LocalTensor<float>s,RoundMode,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,bf(s.GetValue(i)));});}
inline void Muls(LocalTensor<float>d,LocalTensor<float>s,float w,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,s.GetValue(i)*w);});}
inline void Add(LocalTensor<float>d,LocalTensor<float>a,LocalTensor<float>b,unsigned n){vec.add([=]{for(unsigned i=0;i<n;++i)d.SetValue(i,a.GetValue(i)+b.GetValue(i));});}
}
struct Pipe{template<AscendC::HardEvent E>int AllocEventID(){for(int i=0;i<7;++i)if(!AscendC::allocated[int(E)][i]){AscendC::allocated[int(E)][i]=true;return i;}assert(false);return -1;}template<AscendC::HardEvent E>void ReleaseEventID(int i){assert(AscendC::allocated[int(E)][i]&&!AscendC::flags[int(E)][i]);AscendC::allocated[int(E)][i]=false;}};
inline Pipe*GetTPipePtr(){static Pipe p;return &p;}
namespace deep_ep::ubx_combine_ep16::direct {
constexpr unsigned kMaxBs=128,kLanes=6,kTopK=8,kHidden=3584,kRawDataBytes=7168,kInputStride=7424,kFlagBlocks=120,kFlagWords=960,kNoToken=UINT32_MAX;
struct RecvLayout{static constexpr unsigned plans=0,weights=512,pending=4608,flags=5120,sum=9216,work=9472,zero=11520,acc=15360,cast=29696,product=44032,input=58368,output=input+6*7424,readyFrame=output+2*7168,scratch=readyFrame+4096,bytes=scratch+512;};
struct SendLayout{static constexpr unsigned scratch=130000;};
struct Context{const uint64_t*peer_bases;uint8_t*expert_out,*send_counts,*row_meta,*source_plan,*source_weights,*y_out;unsigned rank,bs,capacity_rows,core,send_cores,recv_cores,generation;};
struct WorkRange{unsigned begin,count;};
inline WorkRange SplitRange(unsigned n,unsigned c,unsigned p){return {n*c/p,n*(c+1)/p-n*c/p};}
inline unsigned Popcount8(unsigned v){return __builtin_popcount(v&255);}
struct Bank{uint64_t Raw(unsigned t,unsigned k)const{return (uint64_t(t)*8+k)*7680;}uint64_t Credit(unsigned t,unsigned source=0)const{return 128ULL*8*7680+(source*128+t)*32;}};
inline uint64_t Request(unsigned i){return 128ULL*8*7680+4096+i*512;}
inline uint64_t Response(unsigned i){return Request(i)+32;}
inline uint64_t Assignment(unsigned i){return Request(i)+64;}
inline AscendC::GlobalTensor Input(uint64_t a){return {reinterpret_cast<uint8_t*>(a)};}
inline AscendC::GlobalTensor Output(uint64_t a){return Input(a);}
inline constexpr uint64_t gmStride=128ULL*8*7680+131072;
inline uint8_t* base=nullptr;inline std::vector<uint64_t> publications;
inline void Read(uint64_t a,AscendC::LocalTensor<uint8_t>d,unsigned n){m2.add([=]{std::memcpy(d.p,reinterpret_cast<void*>(a),n);});m2.drain(m2.issued);}
inline void Store(uint64_t a,AscendC::LocalTensor<uint8_t>s,unsigned n){
 uint64_t off=(a-uint64_t(base))%gmStride;
 // Bank readiness is published only at the next kernel entry, never here.
 assert(off<128ULL*8*7680 || off>=128ULL*8*7680+4096);
 std::vector<uint8_t>before(s.p,s.p+n);
 m3.add([=]{assert(std::memcmp(before.data(),s.p,n)==0);std::memcpy(reinterpret_cast<void*>(a),s.p,n);publications.push_back(a);});
}
inline void Write(uint64_t a,AscendC::LocalTensor<uint8_t>s,unsigned n){Store(a,s,n);m3.drain(m3.issued);}
namespace sync{template<AscendC::HardEvent E>void Sync(){AscendC::SetFlag<E>(7);AscendC::WaitFlag<E>(7);}}
}
''')
    code=r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_direct_recv.hpp>
using namespace deep_ep::ubx_combine_ep16::direct;
int main(){
 std::vector<uint8_t>gm(16*gmStride,0),ub(132000+64,0xA5),out(64*7168,0xA5);
 base=gm.data();std::array<uint64_t,16>bases{};for(unsigned p=0;p<16;++p)bases[p]=uint64_t(base)+p*gmStride;
 std::array<uint32_t,64>plans{};plans[0]=255;plans[1]=(1<<1)|(1<<6);std::array<float,64*8>weights{};
 for(unsigned t=0;t<32;++t)for(unsigned k=0;k<8;++k)weights[t*8+k]=float((int(k)%3)-1)*(t+1)/8;
 auto fill=[&](unsigned t,unsigned k){
  for(unsigned j=0;j<3584;++j){auto v=bf(float(k+1));std::memcpy(base+Bank{}.Raw(t,k)+(j*2/480)*512+j*2%480,&v,2);}
  for(unsigned f=0;f<15;++f)for(unsigned j=0;j<8;++j){float one=1;std::memcpy(base+Bank{}.Raw(t,k)+f*512+480+j*4,&one,4);}
 };
 for(unsigned k=0;k<8;++k){fill(0,k);}
 fill(1,1);fill(1,6);
 Context ctx{bases.data(),nullptr,nullptr,nullptr,reinterpret_cast<uint8_t*>(plans.data()),reinterpret_cast<uint8_t*>(weights.data()),out.data(),0,32,32,24,24,32,3};
 // Receiver retains Bank by reference; use a persistent bank for the real lifetime.
 Bank bank;Receiver r(ctx,bank,{ub.data()+32});r.Init();
 for(unsigned j=0;j<960;++j){unsigned k=j/120,f=(j%120)/8,w=j%8;float z=0,one=1;auto a=base+bank.Raw(0,k)+f*512+480+w*4;std::memcpy(a,&z,4);assert(!r.Ready(0));std::memcpy(a,&one,4);}
 assert(r.Ready(0));r.Reduce(0);assert(r.Ready(1));r.Reduce(1);
 unsigned loaded=AscendC::payloadLoads;assert(r.Ready(2));r.Reduce(2);assert(AscendC::payloadLoads==loaded);
 r.Respond(0,7);r.Finish();
 for(unsigned t=0;t<3;++t){float sum=0;for(unsigned k=0;k<8;++k)if(plans[t]&(1U<<k))sum+=float(k+1)*weights[t*8+k];for(unsigned j=0;j<3584;++j){bfloat16_t got;std::memcpy(&got,out.data()+t*7168+j*2,2);assert(got.bits==bf(sum).bits);}}
 for(unsigned t=0;t<3;++t)for(unsigned k=0;k<8;++k)for(unsigned f=0;f<15;++f)for(unsigned j=0;j<32;++j)
  assert(base[bank.Raw(t,k)+f*512+480+j]==0);
 assert(AscendC::maxPendingLoads>=6);
 auto body=std::find(publications.begin(),publications.end(),uint64_t(base)+Assignment(0));auto ready=std::find(publications.begin(),publications.end(),uint64_t(base)+Response(0));assert(body<ready);
 // Early owner completion publishes DONE; a late helper must return without payload reads.
 ctx.core=0;uint32_t done=UINT32_MAX;std::memcpy(base+Assignment(0),&done,4);
 unsigned before=AscendC::payloadLoads;RunHelp(ctx,bank,{ub.data()+32});assert(AscendC::payloadLoads==before);

 // Small-BS helper returns without handshake, even if a stale assignment exists.
 for(unsigned j=0;j<8;++j){uint32_t old=1;std::memcpy(base+Response(0)+j*4,&old,4);}
 before=publications.size();RunHelp(ctx,bank,{ub.data()+32});assert(publications.size()==before);
 // Large BS can delegate only when owner has more than one pending token.
 ctx.bs=64;
 // Requested helper gets exactly one token; owner removes it before starting.
 for(unsigned j=0;j<8;++j){uint32_t g=3;std::memcpy(base+Request(3)+j*4,&g,4);}
 ctx.core=27;RunReceive(ctx,bank,{ub.data()+32},3);
 uint32_t assigned;std::memcpy(&assigned,base+Assignment(3),4);assert(assigned==7);
 assert(std::count(publications.begin(),publications.end(),uint64_t(base)+Assignment(3))==1);
 for(unsigned j=0;j<7168;++j)assert(out[7*7168+j]==0xA5);
 ctx.core=3;before=AscendC::payloadLoads;RunHelp(ctx,bank,{ub.data()+32});
 assert(AscendC::payloadLoads==before);for(unsigned j=0;j<7168;++j)assert(out[7*7168+j]==0);
 // One token/core: both owner and helper skip the handshake.
 ctx.recv_cores=64;ctx.core=28;RunReceive(ctx,bank,{ub.data()+32},4);
 // One token/core disables the handshake and must not touch the old response.
 for(unsigned j=0;j<7168;++j)assert(out[4*7168+j]==0);
 ctx.core=4;RunHelp(ctx,bank,{ub.data()+32});
 ctx.recv_cores=32;
 // A requested owner with exactly one pending token keeps it and replies DONE.
 ctx.recv_cores=63;ctx.core=24;plans[0]=0;
 for(unsigned j=0;j<8;++j){uint32_t g=3;std::memcpy(base+Request(0)+j*4,&g,4);}
 RunReceive(ctx,bank,{ub.data()+32},0);
 std::memcpy(&assigned,base+Assignment(0),4);assert(assigned==kNoToken);
 ctx.recv_cores=32;
 // Real pending loop visits ready token5 before token4's last flags appear.
 plans[4]=1;plans[5]=0;ctx.bs=32;ctx.recv_cores=16;ctx.core=26;
 const auto publicationStart=publications.size();
 unsigned flagReads=0;
 AscendC::afterFlagRead=[&](uint8_t* source){if(source==base+bank.Raw(4,0)+480 && ++flagReads==1)fill(4,0);};
 RunReceive(ctx,bank,{ub.data()+32},2);AscendC::afterFlagRead={};
 auto five=std::find(publications.begin()+publicationStart,publications.end(),uint64_t(out.data())+5*7168);
 auto four=std::find(publications.begin()+publicationStart,publications.end(),uint64_t(out.data())+4*7168);
 assert(five<four && four!=publications.end() && flagReads>=2);
 for(unsigned j=0;j<32;++j)assert(ub[j]==0xA5&&ub[ub.size()-1-j]==0xA5);
 assert(m2.tasks.empty()&&m3.tasks.empty()&&vec.tasks.empty());
 for(unsigned e=0;e<10;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::flags[e][i]&&!AscendC::allocated[e][i]);
}
'''
    src=tmp_path/'recv.cpp';src.write_text(code);exe=tmp_path/'recv'
    subprocess.run([compiler,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(tmp_path),'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
