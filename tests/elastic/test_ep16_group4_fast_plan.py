"""Actual group4_fast pure helpers against an independent occurrence oracle."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_actual_group4_plan_exhaustive_masks_and_routing(tmp_path):
    compiler=shutil.which('c++')
    if not compiler: pytest.skip('requires C++17')
    src=tmp_path/'plan.cpp'; exe=tmp_path/'plan'
    src.write_text(r'''
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#include <cassert>
#include <array>
#include <set>
namespace q=deep_ep::ubx_ep16::group4_fast;
void Check(unsigned s,const uint32_t* e){
 unsigned expected=0,partial=0,partialCount=0;
 for(unsigned group=0;group<4;++group){
  unsigned mask=0,first=8,n=0;
  for(unsigned k=0;k<8;++k)if(e[k]<384 && e[k]/96==group){mask|=1U<<k;if(first==8)first=k;++n;}
  bool merged=group!=s/4 && n>=2;
  if(merged){expected|=1U<<first;partial|=1U<<first;++partialCount;}else expected|=mask;
  unsigned ownerRows=0;
  for(unsigned local=group*4;local<group*4+4;++local){
   auto p=q::BuildRowPlan(s,local,e);
   assert(p.mask==mask && p.owner==(merged?first:8) && p.reducer==(merged?e[first]/24:16));
   for(unsigned k=0;k<8;++k){
    unsigned ref=mask;
    if(merged)ref|=first<<8|(e[first]/24)<<11|unsigned(k==first)<<15;
    assert(q::RowWord(p,k)==ref);
    if(e[k]<384 && e[k]/24==local && (q::RowWord(p,k)&0x8000))++ownerRows;
   }
  }
  assert(ownerRows==unsigned(merged));
 }
 assert(partialCount<=3 && q::SourceWord(s,e)==(expected|partial<<8));
}
int main(){
 for(unsigned s=0;s<16;++s)for(unsigned mask=0;mask<256;++mask)for(unsigned rotation=0;rotation<4;++rotation){
  uint32_t e[8];for(unsigned k=0;k<8;++k)e[k]=(mask&(1U<<k))?(((s+rotation+k)%16)*24+k):65535;
  Check(s,e);
  // Every possible local-group mask, duplicate rank with distinct experts.
  for(unsigned group=0;group<4;++group){for(unsigned k=0;k<8;++k)e[k]=(mask&(1U<<k))?group*96+((k+rotation)%4)*24+k:384;Check(s,e);}
 }
 for(unsigned s=0;s<16;++s){uint32_t e[8];for(unsigned k=0;k<8;++k)e[k]=((s/4+1+k/2)%4)*96+k;Check(s,e);}
 for(unsigned local=0;local<16;++local){
  std::set<unsigned> sources;
  for(unsigned i=0;i<12;++i){auto s=q::RemoteSource(i,local);assert(s<16 && s/4!=local/4);assert(q::RemoteIndex(s,local)==i);sources.insert(s);}
  assert(sources.size()==12);
  std::set<unsigned> targets;
  for(unsigned g=0;g<3;++g)for(unsigned lane=0;lane<4;++lane)targets.insert(q::ClosTarget(local,g,lane));
  assert(targets==sources);
  for(unsigned core=0;core<28;++core){std::set<unsigned> peers;for(unsigned step=0;step<3;++step){auto p=q::FmTarget(local,core,step);assert(p/4==local/4 && p!=local);peers.insert(p);}assert(peers.size()==3);}
 }
 // Only synchronized ISSUE fan-in is constrained. This is no arrival-time proof.
 for(unsigned g=0;g<3;++g)for(unsigned lane=0;lane<4;++lane){std::array<unsigned,16> fanin{};for(unsigned r=0;r<16;++r)++fanin[q::ClosTarget(r,g,lane)];for(auto n:fanin)assert(n==1);}
}
''')
    subprocess.run([compiler,'-std=c++17','-O2','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
