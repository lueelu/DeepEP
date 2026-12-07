"""Compact pending must preserve the full token sweep's exact issue ordering."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_actual_compact_pending_equals_ordered_full_sweep(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    code=r'''
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#include <array>
#include <vector>
#include <random>
#include <cassert>
namespace p=deep_ep::ubx_ep16::group4_fast;
struct Words{uint32_t*p;uint32_t GetValue(unsigned i)const{return p[i];}void SetValue(unsigned i,uint32_t v)const{p[i]=v;}};
int main(){
 std::mt19937 rng(9027);
 for(unsigned bs:{32U,64U,128U})for(unsigned rank=0;rank<16;++rank)for(unsigned core=0;core<28;++core)for(unsigned pattern=0;pattern<10;++pattern){
  std::array<uint32_t,56>owner,out;owner.fill(UINT32_MAX);out.fill(0xabcdef);
  for(unsigned task=core;task<12*bs;task+=28)if(pattern==0 || (pattern>1 && rng()%pattern==0))owner[task/28]=task;
  std::vector<unsigned>expected;
  for(unsigned g=0;g<3;++g)for(unsigned t=0;t<4;++t){
   unsigned source=p::ClosTarget(rank,g,t),index=p::RemoteIndex(source,rank);
   for(unsigned token=0;token<bs;++token){unsigned task=index*bs+token;if(task%28==core && owner[task/28]!=UINT32_MAX)expected.push_back(task/28);}
  }
  auto n=p::BuildPending(Words{owner.data()},Words{out.data()},core,bs,rank);
  assert(n==expected.size());for(unsigned i=0;i<n;++i)assert(out[i]==expected[i]);
  for(unsigned i=n;i<56;++i)assert(out[i]==0xabcdef);
 }
}
'''
    src=tmp_path/'pending.cpp';src.write_text(code);exe=tmp_path/'pending'
    subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
