"""Production group4_fast bounds/task mapping; CPU does not establish DMA ordering."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_actual_group4_layout_addresses_and_tasks(tmp_path):
    compiler=shutil.which('c++')
    if not compiler: pytest.skip('requires C++17')
    src=tmp_path/'layout.cpp';exe=tmp_path/'layout'
    src.write_text(r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_combine_ep16_group4_fast.hpp>
#include <cassert>
#include <array>
#include <set>
namespace p=deep_ep::ubx_combine_ep16::group4_fast;
namespace q=p::plan;
int main(){
 for(unsigned g=1;g<7;++g)for(unsigned local=0;local<16;++local){
  p::Bank b(g,local);auto base=uint64_t(g&1)*deep_ep::ubx::kWindowBytes;
  assert(b.Raw(127,7)+p::kPacketBytes==b.member);
  assert(b.BankReady(15)+32<=base+deep_ep::ubx::kWindowBytes);
  std::set<uint64_t> member;
  for(unsigned s=0;s<16;++s)if(s/4!=local/4)for(unsigned t=0;t<128;++t)for(unsigned k=0;k<8;++k){auto a=b.Member(s,t,k);assert(a>=b.member && a+p::kPacketBytes<=b.credit);assert(member.insert(a).second);}
  assert(member.size()==12*128*8);
  // Reducer can differ within group; index/remote pointer address must agree.
  for(unsigned peer=(local/4)*4;peer<(local/4)*4+4;++peer)for(unsigned s=0;s<16;++s)if(s/4!=local/4)assert(b.Member(s,127,7)==p::Bank(g,peer).Member(s,127,7));
  assert(p::Bank(g^1,local).Raw(0,0)!=b.Raw(0,0));
 }
 for(unsigned bs:{32U,64U,128U}){
  std::array<unsigned,28> counts{};
  for(unsigned idx=0;idx<12;++idx)for(unsigned t=0;t<bs;++t){unsigned task=idx*bs+t,core=task%28,slot=task/28;assert(slot<p::kTaskSlots && core+slot*28==task);++counts[core];}
  for(auto count:counts)assert(count<=55);
  std::set<unsigned> tokens;for(unsigned core=0;core<28;++core){auto range=deep_ep::ubx_combine_ep16::SplitRange(bs,core,28);for(unsigned t=range.begin;t<range.begin+range.count;++t)assert(tokens.insert(t).second);}assert(tokens.size()==bs);
 }
 using L=p::RecvLayout;
 assert(L::rows+p::kTaskSlots*8*4<=L::owners);
 assert(L::owners+p::kTaskSlots*4<=L::words);
 assert(L::words+p::kTaskSlots*4<=L::metadata);
 assert(L::metadata+p::kMetadataBatch*32<=L::plans);
 assert(L::plans+128*4<=L::weights);
 assert(L::weights+128*32<=L::ownerWeights);
 assert(L::ownerWeights+p::kTaskSlots*32<=L::pending);
 assert(L::pending+p::kTaskSlots*4<=L::flags);
 assert(L::flags+p::kFlagWords*4<=L::sum);
 assert(L::zero+p::kFlagWords*4<=L::acc);
 assert(L::input+6*p::kInputStride<=L::output);
 assert(L::output+2*p::kPacketBytes<=L::bf16);
 assert(L::scratch+512<=p::kBankStamp);
 assert(p::kUbBytes<=192*1024);
}
''')
    subprocess.run([compiler,'-std=c++17','-O2','-DDEEPEP_UBX_EP16_DIRECT_SEND_WIRES=16','-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
