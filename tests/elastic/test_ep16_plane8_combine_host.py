"""Execute production Plane8 option parser and Session identity checks."""
from pathlib import Path
import shutil
import subprocess
import ast
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_member_parser_and_session_pin(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    text=(ROOT/'csrc/kernels/ep/combine_ep16_plane8.hpp').read_text()
    parser=text[text.index('static uint32_t combine_ep16_plane8_member_cores()'):text.index('static void launch_')]
    text=(ROOT/'csrc/runtime/session.hpp').read_text()
    method=text[text.index('    void pin_combine_ep16_path('):text.index('    uint32_t pin_combine_ep16_options(')]
    code='''#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <cassert>
'''+parser+'''
struct Session{uint32_t combine_ep16_path_=UINT32_MAX;void check_context(){}
'''+method+'''};
int main(){
 unsetenv("DEEPEP_UBX_EP16_PLANE8_MEMBER_CORES");assert(combine_ep16_plane8_member_cores()==20);
 for(const char* v:{"18","20","22"}){
  setenv("DEEPEP_UBX_EP16_PLANE8_MEMBER_CORES",v,1);
  auto n=combine_ep16_plane8_member_cores();assert(n==std::stoul(v));
  Session s;s.pin_combine_ep16_path(2,n);assert(s.combine_ep16_path_==(0x100|n));s.pin_combine_ep16_path(2,n);
  for(uint32_t m:{18U,20U,22U})if(m!=n){bool bad=false;try{s.pin_combine_ep16_path(2,m);}catch(const std::runtime_error&){bad=true;}assert(bad);}
  for(uint32_t c:{0U,24U,28U}){bool bad=false;try{s.pin_combine_ep16_path(c?1U:0U,c);}catch(const std::runtime_error&){bad=true;}assert(bad);}
 }
 for(const char* v:{"","0","24","28"," 20","20x","-1"}){
  setenv("DEEPEP_UBX_EP16_PLANE8_MEMBER_CORES",v,1);bool bad=false;
  try{combine_ep16_plane8_member_cores();}catch(const std::invalid_argument&){bad=true;}assert(bad);
 }
 for(uint32_t c:{0U,24U,28U}){
  Session s;s.pin_combine_ep16_path(c?1U:0U,c);bool bad=false;
  try{s.pin_combine_ep16_path(2,20);}catch(const std::runtime_error&){bad=true;}assert(bad);
 }
 for(uint32_t n:{0U,24U,28U,56U}){
  Session s;bool bad=false;try{s.pin_combine_ep16_path(2,n);}catch(const std::invalid_argument&){bad=true;}assert(bad);
 }
}
'''
    src=tmp_path/'host.cpp';src.write_text(code);exe=tmp_path/'host'
    subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)


def test_plane8_adapter_metadata_admission():
    tree=ast.parse((ROOT/'deep_ep/backends/ubx/elastic.py').read_text())
    combine=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='combine')
    ep16=next(n for n in ast.walk(combine) if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='use_ep16_mte')
    validations=[n for n in ep16.body if isinstance(n,ast.If) and isinstance(n.test,ast.BoolOp)
                 and isinstance(n.test.values[0],ast.Name) and n.test.values[0].id=='plane8']
    assert len(validations)==2
    code=compile(ast.Module(body=validations,type_ignores=[]),'<production-plane8-validation>','exec')
    class Handle:pass
    h=Handle();h.ubx_plane8_source_plan=object();h.ubx_owner_weights=object();h.ubx_direct_weights=object()
    ns={'plane8':True,'combine_mode':2,'handle':h}
    exec(code,ns)
    for mode in (0,1):
        ns['combine_mode']=mode
        with pytest.raises(ValueError):exec(code,ns)
    ns['combine_mode']=2
    for name in ('ubx_plane8_source_plan','ubx_owner_weights','ubx_direct_weights'):
        value=getattr(h,name);setattr(h,name,None)
        with pytest.raises(ValueError):exec(code,ns)
        setattr(h,name,value)
    ns['plane8']=False;ns['handle']=Handle();ns['combine_mode']=1;exec(code,ns)
