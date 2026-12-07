"""Actual production ABI and admission fragment for opt-in plane8 metadata."""
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_plane8_dispatch_abi_and_paired_admission(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    device=(ROOT/'deep_ep/include/deep_ep/impls/ep/dispatch.hpp').read_text()
    a=device.index('struct DispatchArgs {');b=device.index('\n// Core-context',a) if '\n// Core-context' in device[a:] else device.index('\ntemplate <',a)
    abi=device[a:b]
    host=(ROOT/'csrc/ops/low_latency.cpp').read_text();a=host.index('        const bool has_plane8_plan =');b=host.index('        void* rdma_remote_base',a)
    admission=host[a:b]
    code='''#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <cassert>
#define __gm__
#define EP_STATIC_ASSERT static_assert
'''+abi+'''
void admit(bool plan,bool weights,bool emit_combine_meta){
 int b=32,c=4096;
 auto has_tensor=[&](const char* key){return std::string(key)=="ubx_plane8_source_plan"?plan:(std::string(key)=="ubx_owner_weights"?weights:false);};
 unsigned calls=0;
 auto get=[&](const char* key,std::vector<int> shape,const char* dtype)->void*{
  ++calls;
  if(std::string(key)=="ubx_plane8_source_plan")assert(shape==std::vector<int>({b})&&std::string(dtype)=="int32");
  else assert(shape==std::vector<int>({c,8})&&std::string(dtype)=="float32");
  return reinterpret_cast<void*>(uintptr_t(calls*32));
 };
'''+admission+'''
 assert(calls==(plan?2U:0U));
 assert(bool(ubx_plane8_source_plan_out)==plan&&bool(ubx_owner_weights_out)==weights);
}
int main(){
 for(bool p:{false,true})for(bool w:{false,true})for(bool m:{false,true}){
  bool rejected=false;try{admit(p,w,m);}catch(const std::invalid_argument&){rejected=true;}
  assert(rejected==((p||w)&&(!p||!w||!m)));
 }
}
'''
    src=tmp_path/'host.cpp';src.write_text(code);exe=tmp_path/'host'
    subprocess.run([cc,'-std=c++17','-O2',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
