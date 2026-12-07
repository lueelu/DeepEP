"""Actual option-dependent layouts and tight slot spans, including masked-load guard."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

@pytest.mark.parametrize('tight',[0,1])
@pytest.mark.parametrize('slots',[2,4,6])
def test_tight_span_and_actual_output_ring_bounds(tmp_path,tight,slots):
    compiler=shutil.which('c++')
    if not compiler:pytest.skip('requires C++17')
    src=tmp_path/'bounds.cpp';exe=tmp_path/'bounds'
    src.write_text(r'''
#define __aicore__
#include <deep_ep/layout/ep/ubx_combine_ep16_group4_fast.hpp>
#include <cassert>
namespace p=deep_ep::ubx_combine_ep16::group4_fast;
int main(){
 for(unsigned mask=0;mask<256;++mask){
  auto s=p::TightSpan(mask);
  if(!mask){assert(s.low==0&&s.count==0);continue;}
  assert(s.low<8&&s.count>=1&&s.low+s.count<=8);
  assert(mask&(1U<<s.low));assert(mask&(1U<<(s.low+s.count-1)));
  for(unsigned k=0;k<8;++k)if(mask&(1U<<k))assert(k>=s.low&&k<s.low+s.count);
  // Last masked-repeat source load may read256B, even with8activewords.
  unsigned loadEnd=(s.count*15-1)*32+256;
  if(p::kTightProbe)assert(p::RecvLayout::flags+loadEnd<=p::RecvLayout::sum);
 }
 using L=p::RecvLayout;
 assert(L::output+p::kOutputSlots*p::kPacketBytes==L::bf16);
 assert(L::bf16+p::kInputStride==L::scratch);
 assert(L::bytes<=p::kBankStamp&&p::kUbBytes<=192*1024);
 assert(p::kOutputSlots<=8); // HardEvent MTE3_V IDs; input directions independent.
 if(!p::kTightProbe&&p::kOutputSlots==2){assert(L::sum==45568&&L::bytes==162816);}
}
''')
    flags=['-DDEEPEP_UBX_EP16_DIRECT_SEND_WIRES=16','-DDEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE='+str(tight),'-DDEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS='+str(slots)]
    subprocess.run([compiler,'-std=c++17','-O2',*flags,'-I',str(ROOT/'deep_ep/include'),str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
