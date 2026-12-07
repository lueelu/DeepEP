"""Execute production planning option and compiler-flag construction."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_actual_dispatch_mask_parser_and_flag(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    text=(ROOT/'csrc/kernels/ep/dispatch.hpp').read_text()
    begin=text.index('inline uint32_t group4_fast_dispatch_mask()')
    parser=text[begin:text.index('inline uint32_t group4_fast_sameplane()',begin)]
    flag=next(line for line in text.splitlines() if 'extra_bisheng_flags.push_back' in line and 'DISPATCH_MASK=' in line)
    code='''#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <cassert>
'''+parser+'''
std::string flags(){struct {std::vector<std::string> extra_bisheng_flags;} options;
'''+flag+'''
 assert(options.extra_bisheng_flags.size()==1);return options.extra_bisheng_flags[0];}
int main(){
 unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK");assert(group4_fast_dispatch_mask()==0);
 assert(flags()=="-DDEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK=0");
 for(const char* value:{"0","1","2","3"}){
  setenv("DEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK",value,1);
  assert(group4_fast_dispatch_mask()==std::stoul(value));
  assert(flags()==std::string("-DDEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK=")+value);
 }
 for(const char* value:{"","4","-1","00","01"," 1","1 ","1x","999999999999999999999"}){
  setenv("DEEPEP_UBX_EP16_GROUP4_FAST_DISPATCH_MASK",value,1);
  bool rejected=false;try{flags();}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 }
}
'''
    src=tmp_path/'host.cpp';src.write_text(code);exe=tmp_path/'host'
    subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)


@pytest.mark.parametrize('sameplane',[0,1])
def test_fast_election_all_occurrence_masks(tmp_path,sameplane):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    code=r'''
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#include <cassert>
namespace q=deep_ep::ubx_ep16::group4_fast;
int main(){
 for(unsigned s=0;s<16;++s)for(unsigned local=0;local<16;++local)
 for(unsigned mask=0;mask<256;++mask)for(unsigned rotation=0;rotation<16;++rotation){
  q::RowPlan p;unsigned expected=0,first=8,preferred=8;uint32_t experts[8];
  for(unsigned k=0;k<8;++k){
   experts[k]=mask&(1U<<k)?((rotation+k)%16)*24+k:65535;
   q::IncludeExpertFast(p,s,local,k,experts[k]);
   if(experts[k]>=384 || experts[k]/96!=local/4)continue;
   expected|=1U<<k;if(first==8)first=k;
   if(preferred==8 && (((experts[k]/24)^s)&2)==0)preferred=k;
  }
#if DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE
  if(preferred!=8)first=preferred;
#endif
  if(s/4==local/4 || !(expected&(expected-1))){p.owner=8;p.reducer=16;}
  assert(p.mask==expected);
  const bool merged=s/4!=local/4 && (expected&(expected-1));
  assert(p.owner==(merged?first:8));assert(p.reducer==(merged?experts[first]/24:16));
  if(local==0){
   unsigned reference=0,partials=0;
   for(unsigned group=0;group<4;++group){
    unsigned bits=0,owner=8,preferredOwner=8,n=0;
    for(unsigned k=0;k<8;++k)if(experts[k]<384 && experts[k]/24/4==group){
     bits|=1U<<k;++n;if(owner==8)owner=k;
     if(preferredOwner==8 && (((experts[k]/24)^s)&2U)==0)preferredOwner=k;
    }
#if DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE
    if(preferredOwner!=8)owner=preferredOwner;
#endif
    if(group!=s/4 && n>1){reference|=1U<<owner;partials|=1U<<owner;}else reference|=bits;
   }
   assert(q::SourceWordFast(s,experts)==(reference|(partials<<8)));
  }
 }
}
'''
    src=tmp_path/'fast.cpp';src.write_text(code);exe=tmp_path/'fast'
    subprocess.run([cc,'-std=c++17','-O2','-I',str(ROOT/'deep_ep/include'),f'-DDEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE={sameplane}',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
