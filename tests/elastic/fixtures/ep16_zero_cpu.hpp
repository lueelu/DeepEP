// Host arithmetic/deferred-IO model only; not CANN API emulation.
#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <array>
#include <vector>
#include <random>
#define __aicore__
#define __simd_callee__
#define __ubuf__
#define __VEC_SCOPE__ if(true)
#define PIPE_V 0
namespace AscendC {
 enum class CMPMODE {LT,GE};
 template<int>void PipeBarrier(){}
 template<class T>struct LocalTensor{
  uint8_t* p;uint8_t* GetPhyAddr()const{return p;}
 };
 namespace MicroAPI {
 template<class T>struct RegTensor{T v[64]{};};
 struct MaskReg{bool v[64]{};};
 template<class T>MaskReg CreateMask(){MaskReg m;for(auto& v:m.v)v=true;return m;}
 template<class T>void Arange(RegTensor<T>& d,int n){for(unsigned i=0;i<64;++i)d.v[i]=n+i;}
 template<class T>void Duplicate(RegTensor<T>& d,T x){for(auto& v:d.v)v=x;}
 template<class T>void Duplicate(RegTensor<T>& d,RegTensor<T> x,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=x.v[0];}
 #define SCALAR(NAME,OP) \
 template<class T,class U>void NAME(RegTensor<T>& d,RegTensor<T> a,U b,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i] OP b;}
 SCALAR(Adds,+) SCALAR(Muls,*) SCALAR(ShiftRights,>>) SCALAR(ShiftLefts,<<)
 #undef SCALAR
 #define BINARY(NAME,OP) \
 template<class T>void NAME(RegTensor<T>& d,RegTensor<T> a,RegTensor<T> b,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i] OP b.v[i];}
 BINARY(Add,+) BINARY(Sub,-) BINARY(And,&)
 #undef BINARY
 template<class T,CMPMODE C,class U>void Compares(MaskReg& d,RegTensor<T>a,U b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]&&(C==CMPMODE::LT?a.v[i]<T(b):a.v[i]>=T(b));}
 template<class T,CMPMODE C>void Compare(MaskReg& d,RegTensor<T>a,RegTensor<T>b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]&&(C==CMPMODE::LT?a.v[i]<b.v[i]:a.v[i]>=b.v[i]);}
 template<class T>void Select(RegTensor<T>& d,RegTensor<T>a,RegTensor<T>b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]?a.v[i]:b.v[i];}
 template<class T>void Gather(RegTensor<T>& d,RegTensor<T>a,RegTensor<uint32_t>ix){for(unsigned i=0;i<64;++i){assert(ix.v[i]<64);d.v[i]=a.v[ix.v[i]];}}
 template<class T>void ReduceSum(RegTensor<T>&d,RegTensor<T>a,MaskReg m){T sum=0;for(unsigned i=0;i<64;++i)if(m.v[i])sum+=a.v[i];d.v[0]=sum;}
 const uint32_t* readStart=nullptr;unsigned readWords=0;
 template<class T>void DataCopyGather(RegTensor<T>&d,const T*p,RegTensor<uint32_t>ix,MaskReg m){
  for(unsigned i=0;i<64;++i)if(m.v[i]){assert(p==readStart&&ix.v[i]<readWords);d.v[i]=p[ix.v[i]];}}
 template<class T>void DataCopy(T*p,RegTensor<T>a,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])p[i]=a.v[i];}
 }
}
#include <deep_ep/impls/ep/ubx_ep16/zero_receiver_plan.h>
namespace u=deep_ep::ubx_ep16;
struct Payload {
 const unsigned* tasks;unsigned count,begin;
 std::vector<unsigned> pending,next,visits;std::vector<int64_t> out;
 struct Slot{unsigned state=0,input=0,row=0;};std::array<Slot,8> slots;
 unsigned loads=0,records=0;
 Payload(const unsigned* task,unsigned n,unsigned first):tasks(task),count(n),begin(first),out(n+64,-1){}
 void InitPending(unsigned n){assert(n==count);pending.resize(n);next.resize(n);visits.resize(n);for(unsigned i=0;i<n;++i)pending[i]=i;}
 unsigned Pending(unsigned i){return pending[i];}unsigned TaskSlot(unsigned i){assert(i<count);return tasks[i];}
 void Retain(unsigned i,unsigned task){next[i]=task;}void SwapPending(){pending.swap(next);}
 uint64_t Check(const unsigned* inputs,unsigned n){uint64_t flags=0;
  for(unsigned i=0;i<n;++i){auto found=std::find(tasks,tasks+count,inputs[i]);assert(found!=tasks+count);
   unsigned task=unsigned(found-tasks);if(++visits[task]>=1+task%3)flags|=uint64_t(255)<<(i*8);}
  return flags;}
 void Complete(unsigned slot){auto& v=slots[slot];assert(v.state==3&&v.row>=begin&&v.row<begin+count);
  assert(out[v.row-begin+32]==-1);out[v.row-begin+32]=v.input;v.state=0;}
 void Acquire(unsigned slot){if(slots[slot].state==3)Complete(slot);assert(slots[slot].state==0);}
 void LoadTask(unsigned input,unsigned slot){auto& v=slots[slot];assert(v.state==0);v.input=input;v.state=1;++loads;}
 void WaitLoad(unsigned slot){assert(slots[slot].state==1);slots[slot].state=2;}
 void OutputRow(unsigned slot,unsigned row){assert(slots[slot].state==2);slots[slot].row=row;}
 void Record(unsigned slot){assert(slots[slot].state==2);slots[slot].state=3;++records;}
 void Finish(){for(unsigned i=0;i<8;++i)if(slots[i].state==3)Complete(i);}
};
