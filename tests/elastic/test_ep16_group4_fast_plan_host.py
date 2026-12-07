"""Execute production planning option and compiler-flag construction."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_actual_plan_mask_parser_and_flag(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    text=(ROOT/'csrc/kernels/ep/combine_ep16_group4_fast.hpp').read_text()
    begin=text.index('static inline uint32_t combine_ep16_group4_fast_plan_mask()')
    parser=text[begin:text.index('static void launch_',begin)]
    flag=next(line for line in text.splitlines() if 'extra_bisheng_flags.push_back' in line and 'PLAN_MASK=' in line)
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
 unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK");assert(combine_ep16_group4_fast_plan_mask()==0);
 assert(flags()=="-DDEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK=0");
 for(const char* value:{"0","1","2","3"}){
  setenv("DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK",value,1);
  assert(combine_ep16_group4_fast_plan_mask()==std::stoul(value));
  assert(flags()==std::string("-DDEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK=")+value);
 }
 for(const char* value:{"","4","-1","00","01"," 1","1 ","1x","999999999999999999999"}){
  setenv("DEEPEP_UBX_EP16_GROUP4_FAST_PLAN_MASK",value,1);
  bool rejected=false;try{flags();}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 }
}
'''
    src=tmp_path/'host.cpp';src.write_text(code);exe=tmp_path/'host'
    subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
