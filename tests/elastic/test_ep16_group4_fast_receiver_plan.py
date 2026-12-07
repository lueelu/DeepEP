"""Actual bounded MicroAPI RowMeta planner vs independent scalar division oracle.

The value model checks active gather/scatter bounds; it does not prove CANN API
compatibility, pipeline visibility, or device execution time.
"""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]


def micro_model():
    text=(ROOT/'tests/elastic/fixtures/ep16_zero_cpu.hpp').read_text()
    text=text.replace('#pragma once','')
    text=text[:text.index('#include <deep_ep/impls/ep/ubx_ep16/zero_receiver_plan.h>')]
    text=text.replace('enum class CMPMODE {LT,GE};','enum class CMPMODE {LT,GE,EQ,NE};')
    text=text.replace('C==CMPMODE::LT?a.v[i]<T(b):a.v[i]>=T(b)',
        'C==CMPMODE::LT?a.v[i]<T(b):C==CMPMODE::GE?a.v[i]>=T(b):C==CMPMODE::EQ?a.v[i]==T(b):a.v[i]!=T(b)')
    return text+r'''
namespace AscendC::MicroAPI {
struct Target{uint32_t*base;unsigned words;};
std::vector<Target> targets;
template<class T>void DataCopyScatter(T*p,RegTensor<T>a,RegTensor<uint32_t>ix,MaskReg m){
 auto found=std::find_if(targets.begin(),targets.end(),[=](Target t){return t.base==p;});assert(found!=targets.end());
 for(unsigned i=0;i<64;++i)if(m.v[i]){assert(ix.v[i]<found->words);p[ix.v[i]]=a.v[i];}
}
}
'''


def test_actual_vector_rows_quotient_validation_and_scatter(tmp_path):
    compiler=shutil.which('c++')
    if not compiler: pytest.skip('requires C++17')
    src=tmp_path/'plan.cpp';exe=tmp_path/'plan'
    src.write_text(micro_model()+r'''
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_receiver_plan.h>
using Row=std::array<uint32_t,8>;
namespace R=AscendC::MicroAPI;
constexpr uint32_t noRow=UINT32_MAX,guard=0xA5A5A5A5;
struct Tables {
 std::array<uint32_t,56*8+16>rows;std::array<uint32_t,56+16>owners,words;
 std::array<uint32_t,24>error;
 Tables(){rows.fill(guard);owners.fill(guard);words.fill(guard);error.fill(guard);
  std::fill(rows.begin()+8,rows.end()-8,noRow);std::fill(owners.begin()+8,owners.end()-8,noRow);std::fill(words.begin()+8,words.end()-8,0);}
 void Guards()const{
  for(unsigned i=0;i<8;++i){assert(rows[i]==guard&&rows[rows.size()-1-i]==guard);assert(owners[i]==guard&&owners[owners.size()-1-i]==guard);assert(words[i]==guard&&words[words.size()-1-i]==guard);assert(error[i]==guard&&error[error.size()-1-i]==guard);}
 }
};
unsigned Reference(const Row*r,unsigned count,unsigned begin,unsigned bs,unsigned rank,unsigned core,Tables&out){
 unsigned bad=0;
 for(unsigned i=0;i<count;++i){const auto&m=r[i];unsigned s=m[0],t=m[1],k=m[2],word=m[5];
  if(s>=16 || t>=bs || k>=8){++bad;continue;}
  const auto mask=word&255;
  if(s/4==rank/4 || __builtin_popcount(mask)<2 || ((word>>11)&15)!=rank)continue;
  unsigned idx=0;for(unsigned source=0;source<s;++source)if(source/4!=rank/4)++idx;
  const unsigned task=idx*bs+t;if(task%28!=core)continue;const unsigned slot=task/28;
  assert(slot<56);out.rows[8+slot*8+k]=begin+i;
  if(word&0x8000){out.owners[8+slot]=begin+i;out.words[8+slot]=word;}
 }return bad;
}
void Run(const Row*meta,unsigned count,unsigned begin,unsigned bs,unsigned rank,unsigned core,Tables&actual,Tables&oracle){
 R::readStart=reinterpret_cast<const uint32_t*>(meta);R::readWords=count*8;
 R::targets={{actual.rows.data()+8,56*8},{actual.owners.data()+8,56},{actual.words.data()+8,56},{actual.error.data()+8,1}};
 auto tensor=[](auto*p){return AscendC::LocalTensor<uint8_t>{reinterpret_cast<uint8_t*>(p)};};
 const unsigned bad=Reference(meta,count,begin,bs,rank,core,oracle);
 deep_ep::ubx_ep16::BuildGroup4ReceiverRows(tensor(const_cast<Row*>(meta)),count,begin,bs,rank,core,
  tensor(actual.rows.data()+8),tensor(actual.owners.data()+8),tensor(actual.words.data()+8),tensor(actual.error.data()+8));
 assert(actual.rows==oracle.rows && actual.owners==oracle.owners && actual.words==oracle.words);
 assert(actual.error[8]==bad);for(unsigned i=9;i<16;++i)assert(actual.error[i]==guard);actual.Guards();
}
int main(){
 for(unsigned task=0;task<1536;++task)assert(((task*2341)>>16)==task/28);
 // Every source/token/key reaches its sole ordinal and slot, through chunks;
 // same-group rows remain direct and all table holes retain their old value.
 for(unsigned rank=0;rank<16;++rank)for(unsigned bs:{32U,64U,128U}){
  std::vector<Row>meta;
  for(unsigned s=0;s<16;++s)for(unsigned t=0;t<bs;++t)for(unsigned k=0;k<8;++k){
   const unsigned mask=t%5==0?1:255,reducer=t%7==0?(rank+1)%16:rank;
   Row m{};m[0]=s;m[1]=t;m[2]=k;m[4]=rank*24+k;m[5]=mask|(reducer<<11)|(k==0?0x8000:0);meta.push_back(m);
  }
  for(unsigned core=0;core<28;++core){Tables actual,oracle;
   for(unsigned begin=0;begin<meta.size();begin+=1024){unsigned n=std::min(1024U,unsigned(meta.size())-begin);Run(meta.data()+begin,n,100+begin,bs,rank,core,actual,oracle);}
  }
 }
 // Tail masks must suppress inactive gathers and scatters, independent of the
 // previous chunk's register values. Counts straddle every64-lane boundary.
 for(unsigned count:{0U,1U,2U,31U,32U,63U,64U,65U,127U,128U,129U,511U,513U,1023U,1024U}){
  std::vector<Row>meta(count+64);for(unsigned i=0;i<count;++i){auto&m=meta[i];m[0]=i/128%16;m[1]=i%128;m[2]=i%8;m[5]=255|(6U<<11)|(m[2]==0?0x8000:0);}
  for(unsigned i=count;i<meta.size();++i)meta[i].fill(UINT32_MAX);
  for(unsigned core=0;core<28;++core){Tables a,b;Run(meta.data(),count,937,128,6,core,a,b);}
 }
 // Malformed bounds must be reported even if the row would otherwise be
 // filtered out as local/singleton/wrong reducer. Never scatter invalid keys.
 for(unsigned field:{0U,1U,2U})for(unsigned value:{16U,128U,UINT32_MAX}){
  std::array<Row,65>meta{};
  for(unsigned i=0;i<meta.size();++i){meta[i][0]=0;meta[i][1]=i;meta[i][2]=i%8;meta[i][5]=1;}
  meta[0][field]=value;meta[32][field]=value;meta[64][field]=value;
  for(unsigned core=0;core<28;++core){Tables a,b;Run(meta.data(),meta.size(),500,64,6,core,a,b);}
 }
}
''')
    subprocess.run([compiler,'-std=c++17','-O2','-fno-strict-aliasing','-Wall','-Wextra','-Werror',
        '-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True,timeout=45)
