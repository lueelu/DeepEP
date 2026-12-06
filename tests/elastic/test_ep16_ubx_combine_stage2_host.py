"""Actual Host option parser and Session pin: no GPU or SDK emulation."""
from pathlib import Path
import shutil
import subprocess
import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_optimization_mask_is_pinned_for_the_session(tmp_path):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('requires C++17 compiler')
    launcher = (ROOT / 'csrc/kernels/ep/combine_ep16.hpp').read_text()
    a = launcher.index('static uint32_t combine_ep16_optimization_mask()')
    parser = launcher[a:launcher.index('static std::vector', a)]
    session = (ROOT / 'csrc/runtime/session.hpp').read_text()
    a = session.index('    uint32_t pin_combine_ep16_options(')
    method = session[a:session.index('    static bool busy();', a)]
    code = '''#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
''' + parser + '''
struct Session {
 uint32_t combine_ep16_options_ = 16U;
 void check_context() {}
''' + method + '''
};
int main() {
 unsetenv("DEEPEP_UBX_EP16_COMBINE_OPT_MASK");
 assert(combine_ep16_optimization_mask()==15);
 for (uint32_t mask=0;mask<16;++mask) {
  auto value=std::to_string(mask);
  setenv("DEEPEP_UBX_EP16_COMBINE_OPT_MASK",value.c_str(),1);
  assert(combine_ep16_optimization_mask()==mask);
  Session s;
  assert(s.pin_combine_ep16_options(mask)==mask);
  assert(s.pin_combine_ep16_options(mask)==mask);
  for (uint32_t changed=0;changed<16;++changed) if(changed!=mask) {
   bool rejected=false;
   try {s.pin_combine_ep16_options(changed);} catch(const std::runtime_error&) {rejected=true;}
   assert(rejected && s.combine_ep16_options_==mask);
  }
 }
 for (const char* value:{"", "-1", "16", "1x", " 1", "999999999999999999999999999999999999"}) {
  setenv("DEEPEP_UBX_EP16_COMBINE_OPT_MASK",value,1);
  bool rejected=false;
  try {(void)combine_ep16_optimization_mask();} catch(const std::exception&) {rejected=true;}
  assert(rejected);
 }
}
'''
    src, exe = tmp_path / 'host.cpp', tmp_path / 'host'
    src.write_text(code)
    subprocess.run([compiler, '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', str(src), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
