"""Production plane8 address/task contracts; no SDK or DMA emulation."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_plane8_bank_bounds_tasks_and_unique_writers(tmp_path):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    src=tmp_path/'layout.cpp';exe=tmp_path/'layout'
    src.write_text(r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_combine_ep16_plane8.hpp>
#include <array>
#include <cassert>
#include <set>
#include <map>
namespace p=deep_ep::ubx_combine_ep16::plane8;
namespace q=p::plan;
int main(){
 for(unsigned g=1;g<7;++g){
  p::Bank b(g);auto base=uint64_t(g&1)*deep_ep::ubx::kWindowBytes;
  assert(b.Raw(127,7)+p::kPacketBytes<=b.member);
  assert(b.Member(15,127,7)+p::kPacketBytes<=b.credit);
  assert(b.BankReady(15)+32<base+deep_ep::ubx::kWindowBytes);
  std::set<uint64_t> member;
  for(unsigned local=0;local<16;++local){
   std::set<unsigned> sources;
   for(unsigned idx=0;idx<8;++idx){
    auto s=p::SourceRank(idx,local);assert(s<16 && !q::SamePlane(s,local));
    assert(q::PlaneIndex(s)==idx);sources.insert(s);
   }
   assert(sources.size()==8);
  }
  // Same-plane sources compress uniquely; no two opposite sources share inbox.
  for(unsigned s=0;s<16;++s)if(!(s&2))for(unsigned t=0;t<128;++t)for(unsigned k=0;k<8;++k)
   assert(member.insert(b.Member(s,t,k)).second);
  assert(member.size()==8*128*8);
 }
 for(unsigned bs:{32U,64U,128U}){
  std::array<unsigned,28> tasks{};
  for(unsigned idx=0;idx<8;++idx)for(unsigned t=0;t<bs;++t){
   unsigned task=idx*bs+t,ordinal=task%28,slot=task/28;
   assert(slot<p::kTaskSlots);assert(ordinal+slot*28==task);++tasks[ordinal];
  }
  for(auto n:tasks)assert(n<=p::kTaskSlots);
  for(unsigned members:{18U,20U,22U}){
   unsigned finals=56-members;std::set<unsigned> tokens;
   for(unsigned ordinal=0;ordinal<finals;++ordinal){
    auto r=deep_ep::ubx_combine_ep16::SplitRange(bs,ordinal,finals);
    for(unsigned i=0;i<r.count;++i)assert(tokens.insert(r.begin+i).second);
   }
   assert(tokens.size()==bs);
  }
 }
 // Check full route: each original contribution is either local reducer row,
 // a unique member inbox occurrence, or a direct final occurrence.
 for(unsigned source=0;source<16;++source)for(unsigned t=0;t<128;++t){
  uint32_t e[8];for(unsigned k=0;k<8;++k)e[k]=((source+t+k*3)%16)*24+k;
  auto plan=q::BuildTokenPlan(source,t,e);
  unsigned local=0,member=0,direct=0,owners=0;
  for(unsigned k=0;k<8;++k){
   auto rank=e[k]/24;
   if(plan.owner_k<8 && (plan.opposite_mask&(1U<<k))){
    if(rank==plan.reducer_rank)++local;else ++member;
    if(k==plan.owner_k){++owners;assert(rank==plan.reducer_rank);}
   }else ++direct;
  }
  assert(local+member+direct==8);
  assert(owners==(plan.owner_k<8?1U:0U));
  assert(__builtin_popcount(plan.expected_mask)==direct+(owners?1:0));
 }
 assert(p::RecvLayout::rows+40*8*4<=p::RecvLayout::owners);
 assert(p::RecvLayout::owners+40*4<=p::RecvLayout::words);
 assert(p::RecvLayout::words+40*4<=p::RecvLayout::metadata);
 assert(p::RecvLayout::plans+128*4<=p::RecvLayout::weights);
 assert(p::RecvLayout::ownerWeights+32<=p::RecvLayout::pending);
 assert(p::RecvLayout::pending+40*4<=p::RecvLayout::flags);
 assert(p::RecvLayout::flags+960*4<=p::RecvLayout::sum);
 assert(p::RecvLayout::input+6*p::kInputStride<=p::RecvLayout::output);
 assert(p::RecvLayout::output+2*p::kPacketBytes<=p::RecvLayout::bf16);
 assert(p::RecvLayout::scratch+512<=p::kBankStamp);
}
''')
    subprocess.run([compiler,'-std=c++17','-O2','-DDEEPEP_UBX_EP16_DIRECT_SEND_WIRES=16','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
