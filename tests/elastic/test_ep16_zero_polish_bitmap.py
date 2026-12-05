"""Production bitmap arithmetic, with a CPU MicroAPI value model (not CANN proof)."""
from pathlib import Path
import subprocess
ROOT = Path(__file__).resolve().parents[2]


def bitmap_model():
    return r'''
#define __aicore__
#define __simd_callee__
#define __ubuf__
#define __VEC_SCOPE__ if(true)
#define PIPE_V 0
#include <cstdint>
#include <cstring>
#include <cassert>
#include <array>
namespace AscendC {
enum class CMPMODE{LT,GE,NE};
template<int>void PipeBarrier(){}
template<class T>struct LocalTensor{T* p;T* GetPhyAddr()const{return p;}
 LocalTensor operator[](unsigned i)const{return {p+i};}
 template<class Q>LocalTensor<Q>ReinterpretCast()const{return {reinterpret_cast<Q*>(p)};}
 T GetValue(unsigned i)const{T x;std::memcpy(&x,p+i,sizeof(T));return x;}
 void SetValue(unsigned i,T x)const{std::memcpy(p+i,&x,sizeof(T));}
};
namespace MicroAPI {
template<class T>struct RegTensor{T v[64]{};};
struct MaskReg{bool v[64]{};};
template<class T>MaskReg CreateMask(){MaskReg m;for(auto& x:m.v)x=true;return m;}
template<class T,class V>void Arange(RegTensor<T>& d,V n){for(unsigned i=0;i<64;++i)d.v[i]=n+i;}
template<class T,class V>void Duplicate(RegTensor<T>& d,V n){for(auto& x:d.v)x=T(n);}
template<class T>void Duplicate(RegTensor<T>& d,RegTensor<T> n,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=n.v[0];}
template<class T>void DataCopy(RegTensor<T>& d,const T* p){std::memcpy(d.v,p,256);}
template<class T,CMPMODE C,class V>void Compares(MaskReg& d,RegTensor<T> a,V b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]&&(C==CMPMODE::LT?a.v[i]<T(b):C==CMPMODE::GE?a.v[i]>=T(b):a.v[i]!=T(b));}
void And(MaskReg& d,MaskReg a,MaskReg b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]&&a.v[i]&&b.v[i];}
#define BINARY(NAME,OP) template<class T>void NAME(RegTensor<T>& d,RegTensor<T> a,RegTensor<T> b,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i] OP b.v[i];}
BINARY(And,&) BINARY(Or,|) BINARY(Mul,*)
#define SCALAR(NAME,OP) template<class T,class V>void NAME(RegTensor<T>& d,RegTensor<T> a,V b,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i] OP b;}
SCALAR(Adds,+) SCALAR(ShiftRights,>>) SCALAR(ShiftLefts,<<)
// Model zeroing inactive lanes for Muls, so weight construction must not
// depend on merge semantics. Production now computes doubled with all lanes.
template<class T,class V>void Muls(RegTensor<T>& d,RegTensor<T> a,V b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]?a.v[i]*b:T(0);}
template<class T>void Select(RegTensor<T>& d,RegTensor<T> a,RegTensor<T> b,MaskReg m){for(unsigned i=0;i<64;++i)d.v[i]=m.v[i]?a.v[i]:b.v[i];}
template<class T>void Gather(RegTensor<T>& d,RegTensor<T> a,RegTensor<uint32_t> ix){for(unsigned i=0;i<64;++i){assert(ix.v[i]<64);d.v[i]=a.v[ix.v[i]];}}
template<class T>void ReduceSum(RegTensor<T>& d,RegTensor<T> a,MaskReg m){T s=0;for(unsigned i=0;i<64;++i)if(m.v[i])s+=a.v[i];d.v[0]=s;}
template<class T>void DataCopyScatter(T* p,RegTensor<T> a,RegTensor<uint32_t> ix,MaskReg m){for(unsigned i=0;i<64;++i)if(m.v[i]){assert(ix.v[i]<4);p[ix.v[i]]=a.v[i];}}
}}
'''


def bitmap_production():
    path = ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_ep16'
    text = (path / 'vector_send_addresses.h').read_text()
    helper = text[text.index('__simd_callee__ inline void RelayExpertRank'):text.index('// recv偏移')]
    header = (path / 'zero_bitmap.h').read_text()
    return 'namespace deep_ep::ubx_ep16 { constexpr unsigned kExpertsPerRank=24;\n' + helper + '}\n' + header[header.index('namespace deep_ep::ubx_ep16 {'):]


def test_actual_vector_bitmap(tmp_path):
    source = tmp_path / 'bitmap.cpp'
    source.write_text(bitmap_model() + bitmap_production() + r'''
int main(){
 for(unsigned rank=0;rank<16;++rank)for(unsigned bs:{32U,64U,128U})for(unsigned mode=0;mode<7;++mode){
  std::array<uint32_t,1024> routes;routes.fill(~0U);
  for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){
   unsigned e=~0U;
   if(mode==1)e=(t*29+k*47+rank*11)%384;
   if(mode==2)e=(t+k)%2?384U:0xffffffffU;
   if(mode==3)e=(((rank/4+1)%4)*4+((rank^2)&2)+(k%2))*24+k;
   if(mode==4)e=rank*24+k;
   if(mode==5&&(t==0||t==31||t==32||t==63||t==64||t==127)&&k==7)e=(((rank/4+1)%4)*4+((rank^2)&2))*24;
   if(mode==6)e=(t*131+k*13)%512;
   routes[t*8+k]=e;
  }
  std::array<uint32_t,12> out;out.fill(0xa5a5a5a5);uint32_t expected[4]{};
  for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){unsigned e=routes[t*8+k],d=e/24;
   if(e<384&&((rank^d)&2)&&rank/4!=d/4)expected[t/32]|=1U<<(t%32);
  }
  deep_ep::ubx_ep16::BuildZeroBitmap({reinterpret_cast<uint8_t*>(routes.data())},bs,rank,{reinterpret_cast<uint8_t*>(out.data()+4)});
  for(unsigned i=0;i<4;++i){assert(out[i]==0xa5a5a5a5);assert(out[i+4]==expected[i]);assert(out[i+8]==0xa5a5a5a5);}
 }
}
''')
    binary = tmp_path / 'bitmap'
    subprocess.run(['c++', '-std=c++17', '-O2', '-fno-strict-aliasing', str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
