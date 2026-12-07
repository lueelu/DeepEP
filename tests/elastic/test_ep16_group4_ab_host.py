"""Execute the production A receiver option parsers and JIT flag lines."""
from pathlib import Path
import shutil,subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]

def test_receiver_options(tmp_path):
 cc=shutil.which('c++')
 if not cc:pytest.skip('requires C++17')
 text=(ROOT/'csrc/kernels/ep/combine_ep16_group4_fast.hpp').read_text()
 parser=text[text.index('static inline uint32_t combine_ep16_group4_fast_tight_probe()'):text.index('static void launch_')]
 flags='\n'.join(line for line in text.splitlines() if 'extra_bisheng_flags.push_back' in line and ('TIGHT_PROBE=' in line or 'OUTPUT_SLOTS=' in line))
 src=tmp_path/'check.cpp'
 code='#include <cstdint>\n#include <cstdlib>\n#include <string>\n#include <stdexcept>\n#include <cassert>\n#include <vector>\n'+parser
 code+='\nvoid flags(){struct{std::vector<std::string> extra_bisheng_flags;}options;'+flags+';assert(options.extra_bisheng_flags.size()==2);}'
 code+=r'''
 int main(){
  unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE");unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS");
  assert(combine_ep16_group4_fast_tight_probe()==0 && combine_ep16_group4_fast_output_slots()==2);flags();
  for(const char* value:{"0","1"}){setenv("DEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE",value,1);assert(combine_ep16_group4_fast_tight_probe()==std::stoul(value));flags();}
  for(const char* value:{"2","4","6"}){setenv("DEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS",value,1);assert(combine_ep16_group4_fast_output_slots()==std::stoul(value));flags();}
  for(const char* value:{"","-1","01"," 1","1x","3","8"}){setenv("DEEPEP_UBX_EP16_GROUP4_FAST_OUTPUT_SLOTS",value,1);bool bad=false;try{combine_ep16_group4_fast_output_slots();}catch(const std::invalid_argument&){bad=true;}assert(bad);}
  for(const char* value:{"","-1","01"," 1","1x","2"}){setenv("DEEPEP_UBX_EP16_GROUP4_FAST_TIGHT_PROBE",value,1);bool bad=false;try{combine_ep16_group4_fast_tight_probe();}catch(const std::invalid_argument&){bad=true;}assert(bad);}
 }
'''
 src.write_text(code);exe=tmp_path/'check'
 subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
 subprocess.run([str(exe)],check=True)
