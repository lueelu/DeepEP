#pragma once
#include <cstdint>
#define __aicore__
#define __ubuf__
#define __VEC_SCOPE__ if(true)
#define PIPE_V 0
namespace AscendC {
enum class CMPMODE {LT,GE,EQ,NE};
template<int> void PipeBarrier(){}
template<class T> struct LocalTensor {T* p;T* GetPhyAddr()const{return p;}};
namespace Reg {
template<class T> struct RegTensor {T data[64]{};};
struct MaskReg {bool data[64]{};};
template<class T> MaskReg CreateMask(){MaskReg m;for(auto& v:m.data)v=true;return m;}
template<class T> void Duplicate(RegTensor<T>&d,T v){for(auto& x:d.data)x=v;}
inline void Arange(RegTensor<int32_t>&d,int32_t v){for(unsigned i=0;i<64;++i)d.data[i]=v+i;}
#define BIN(NAME,OP) template<class T> void NAME(RegTensor<T>&d,const RegTensor<T>&a,const RegTensor<T>&b,const MaskReg&m){for(unsigned i=0;i<64;++i)if(m.data[i])d.data[i]=a.data[i] OP b.data[i];}
BIN(Add,+) BIN(And,&) BIN(Or,|)
#undef BIN
#define IMM(NAME,OP) template<class T,class U> void NAME(RegTensor<T>&d,const RegTensor<T>&a,U b,const MaskReg&m){for(unsigned i=0;i<64;++i)if(m.data[i])d.data[i]=a.data[i] OP b;}
IMM(Adds,+) IMM(Muls,*) IMM(ShiftLefts,<<) IMM(ShiftRights,>>)
#undef IMM
template<class T,CMPMODE mode> bool compare(T a,T b){if constexpr(mode==CMPMODE::LT)return a<b;if constexpr(mode==CMPMODE::GE)return a>=b;if constexpr(mode==CMPMODE::EQ)return a==b;return a!=b;}
template<class T,CMPMODE mode> void Compares(MaskReg&d,const RegTensor<T>&a,T b,const MaskReg&m){for(unsigned i=0;i<64;++i)d.data[i]=m.data[i]&&compare<T,mode>(a.data[i],b);}
template<class T,CMPMODE mode> void Compare(MaskReg&d,const RegTensor<T>&a,const RegTensor<T>&b,const MaskReg&m){for(unsigned i=0;i<64;++i)d.data[i]=m.data[i]&&compare<T,mode>(a.data[i],b.data[i]);}
template<class T> void Select(RegTensor<T>&d,const RegTensor<T>&a,const RegTensor<T>&b,const MaskReg&m){for(unsigned i=0;i<64;++i)d.data[i]=m.data[i]?a.data[i]:b.data[i];}
template<class T> void DataCopyGather(RegTensor<T>&d,T* p,const RegTensor<uint32_t>&idx,const MaskReg&m){for(unsigned i=0;i<64;++i)if(m.data[i])d.data[i]=p[idx.data[i]];}
template<class T> void DataCopy(T*p,const RegTensor<T>&s,const MaskReg&m){for(unsigned i=0;i<64;++i)if(m.data[i])p[i]=s.data[i];}
}}
