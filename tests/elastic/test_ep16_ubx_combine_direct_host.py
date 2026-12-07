"""Execute actual Host pin/parser functions and Python path selection on CPU."""
import ast
from pathlib import Path
import shutil
import subprocess
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_direct_host_options_pin(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    text=(ROOT/'csrc/kernels/ep/combine_ep16_direct.hpp').read_text()
    parser=text[text.index('static uint32_t combine_ep16_direct_send_cores()'):text.index('static void launch_')]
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
 for(const char* name:{"DEEPEP_UBX_EP16_DIRECT_EARLY_CREDIT","DEEPEP_UBX_EP16_DIRECT_REMOTE_FIRST","DEEPEP_UBX_EP16_DIRECT_ENTRY_READ"}){
  unsetenv(name);assert(!combine_ep16_direct_startup_option(name));
  for(const char* v:{"0","1"}){setenv(name,v,1);assert(combine_ep16_direct_startup_option(name)==(std::string(v)=="1"));}
  for(const char* v:{"","2"," 1","1x","-1"}){setenv(name,v,1);bool bad=false;try{combine_ep16_direct_startup_option(name);}catch(const std::invalid_argument&){bad=true;}assert(bad);}
 }
 unsetenv("DEEPEP_UBX_EP16_DIRECT_FLAT_SEND");assert(!combine_ep16_direct_flat_send());
 for(const char* v:{"0","1"}){setenv("DEEPEP_UBX_EP16_DIRECT_FLAT_SEND",v,1);assert(combine_ep16_direct_flat_send()==(std::string(v)=="1"));}
 for(const char* v:{"","2"," 1","1x","-1"}){
  setenv("DEEPEP_UBX_EP16_DIRECT_FLAT_SEND",v,1);bool bad=false;
  try{combine_ep16_direct_flat_send();}catch(const std::invalid_argument&){bad=true;}assert(bad);
 }
 unsetenv("DEEPEP_UBX_EP16_DIRECT_SEND_WIRES");assert(combine_ep16_direct_send_wires()==0);
 for(const char* v:{"0","6","8","12","16"}){
  setenv("DEEPEP_UBX_EP16_DIRECT_SEND_WIRES",v,1);assert(combine_ep16_direct_send_wires()==std::stoul(v));
 }
 for(const char* v:{"","2","7"," 8","8x","-1"}){
  setenv("DEEPEP_UBX_EP16_DIRECT_SEND_WIRES",v,1);bool bad=false;
  try{combine_ep16_direct_send_wires();}catch(const std::invalid_argument&){bad=true;}assert(bad);
 }
 unsetenv("DEEPEP_UBX_EP16_DIRECT_SEND_CORES");assert(combine_ep16_direct_send_cores()==24);
 for(const char* s:{"24","28"}){
  setenv("DEEPEP_UBX_EP16_DIRECT_SEND_CORES",s,1);assert(combine_ep16_direct_send_cores()==std::stoul(s));
 }
 for(const char* s:{"","0","56"," 24","24x","-1"}){
  setenv("DEEPEP_UBX_EP16_DIRECT_SEND_CORES",s,1);bool bad=false;
  try{combine_ep16_direct_send_cores();}catch(const std::invalid_argument&){bad=true;}assert(bad);
 }
 for(uint32_t c:{24U,28U}){
  Session s;s.pin_combine_ep16_path(1,c);s.pin_combine_ep16_path(1,c);
  for(uint32_t next:{0U,24U,28U})if(next!=c){
   bool bad=false;try{s.pin_combine_ep16_path(next?1:0,next);}catch(const std::runtime_error&){bad=true;}assert(bad);
  }
 }
 Session p;p.pin_combine_ep16_path(0,0);bool bad=false;
 try{p.pin_combine_ep16_path(1,24);}catch(const std::runtime_error&){bad=true;}assert(bad);
 for(auto path:{0U,1U,2U})for(auto cores:{0U,24U,28U,56U}){
  if((path==0&&cores==0)||(path==1&&(cores==24||cores==28)))continue;
  Session s;bool invalid=false;try{s.pin_combine_ep16_path(path,cores);}catch(const std::invalid_argument&){invalid=true;}assert(invalid);
 }
}
'''
    src=tmp_path/'host.cpp';src.write_text(code);exe=tmp_path/'host'
    subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)


def test_direct_python_selector(monkeypatch):
    import os
    tree=ast.parse((ROOT/'deep_ep/backends/ubx/elastic.py').read_text())
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('_parse_ep16_combine_path','_parse_ep16_combine_mode')]
    ns={'os':os};exec(compile(ast.Module(body=funcs,type_ignores=[]),'<production-selector>','exec'),ns)
    monkeypatch.delenv('DEEPEP_UBX_EP16_COMBINE_PATH',raising=False)
    assert ns['_parse_ep16_combine_path']()=='pair'
    for value,expected in [('direct','direct'),(' pair ','pair'),('DIRECT','direct'),('plane8','plane8')]:
        monkeypatch.setenv('DEEPEP_UBX_EP16_COMBINE_PATH',value)
        assert ns['_parse_ep16_combine_path']()==expected
    for value in ('','v1','unknown'):
        monkeypatch.setenv('DEEPEP_UBX_EP16_COMBINE_PATH',value)
        with pytest.raises(ValueError):ns['_parse_ep16_combine_path']()


def test_direct_dispatch_snapshot_has_independent_storage():
    tree=ast.parse((ROOT/'deep_ep/backends/mesh_clos/elastic.py').read_text())
    branch=next(node for node in ast.walk(tree) if isinstance(node,ast.If)
                and isinstance(node.test,ast.Compare)
                and isinstance(node.test.left,ast.Name)
                and node.test.left.id=='combine_path'
                and isinstance(node.test.ops[0],ast.In))
    class Weights:
        calls=0
        def __init__(self,values):self.values=list(values)
        def clone(self):
            Weights.calls+=1
            return Weights(self.values)
    original=Weights([1,2,3])
    tensors={}
    ns={'tensors':tensors,'topk_weights':original,'combine_path':'direct'}
    code=compile(ast.Module(body=[branch],type_ignores=[]),'<production-dispatch-snapshot>','exec')
    exec(code,ns)
    saved=tensors['ubx_direct_weights'];original.values[:]=[7,8,9]
    assert saved.values==[1,2,3] and Weights.calls==1
    ns['tensors']={};ns['combine_path']='pair'
    exec(code,ns)
    assert ns['tensors']=={} and Weights.calls==1
    ns['combine_path']='plane8';exec(code,ns)
    assert ns['tensors']['ubx_direct_weights'].values==[7,8,9] and Weights.calls==2
