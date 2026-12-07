"""Execute production Group4Fast option parser and Session identity checks."""
from pathlib import Path
import shutil
import subprocess
import ast
import pytest
ROOT=Path(__file__).resolve().parents[2]


def test_member_parser_and_session_pin(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    text=(ROOT/'csrc/kernels/ep/combine_ep16_group4_fast.hpp').read_text()
    parser=text[text.index('static uint32_t combine_ep16_group4_fast_fm_cores()'):text.index('static void launch_')]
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
 unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_FM_CORES");assert(combine_ep16_group4_fast_fm_cores()==21);
 for(const char* v:{"20","21","22"}){
  setenv("DEEPEP_UBX_EP16_GROUP4_FAST_FM_CORES",v,1);
  auto n=combine_ep16_group4_fast_fm_cores();assert(n==std::stoul(v));
  Session s;s.pin_combine_ep16_path(3,n);assert(s.combine_ep16_path_==(0x200|n));s.pin_combine_ep16_path(3,n);
  for(uint32_t m:{20U,21U,22U})if(m!=n){bool bad=false;try{s.pin_combine_ep16_path(3,m);}catch(const std::runtime_error&){bad=true;}assert(bad);}
  for(uint32_t c:{0U,24U,28U}){bool bad=false;try{s.pin_combine_ep16_path(c?1U:0U,c);}catch(const std::runtime_error&){bad=true;}assert(bad);}
 }
 for(const char* v:{"","0","24","28"," 20","20x","-1"}){
  setenv("DEEPEP_UBX_EP16_GROUP4_FAST_FM_CORES",v,1);bool bad=false;
  try{combine_ep16_group4_fast_fm_cores();}catch(const std::invalid_argument&){bad=true;}assert(bad);
 }
 for(uint32_t c:{0U,24U,28U}){
  Session s;s.pin_combine_ep16_path(c?1U:0U,c);bool bad=false;
  try{s.pin_combine_ep16_path(3,20);}catch(const std::runtime_error&){bad=true;}assert(bad);
 }
 for(uint32_t n:{0U,18U,24U,28U,56U}){
  Session s;bool bad=false;try{s.pin_combine_ep16_path(3,n);}catch(const std::invalid_argument&){bad=true;}assert(bad);
 }
}
'''
    src=tmp_path/'host.cpp';src.write_text(code);exe=tmp_path/'host'
    subprocess.run([cc,'-std=c++17','-O2','-Wall','-Wextra','-Werror',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)


def test_group4_fast_adapter_metadata_admission():
    tree=ast.parse((ROOT/'deep_ep/backends/ubx/elastic.py').read_text())
    combine=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='combine')
    ep16=next(n for n in ast.walk(combine) if isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='use_ep16_mte')
    validations=[n for n in ep16.body if isinstance(n,ast.If) and isinstance(n.test,ast.BoolOp)
                 and isinstance(n.test.values[0],ast.Name) and n.test.values[0].id=='group4_fast']
    assert len(validations)==2
    code=compile(ast.Module(body=validations,type_ignores=[]),'<production-group4_fast-validation>','exec')
    class Handle:pass
    h=Handle();h.ubx_group4_source_plan=object();h.ubx_group4_owner_weights=object();h.ubx_direct_weights=object()
    ns={'group4_fast':True,'combine_mode':2,'handle':h}
    exec(code,ns)
    for mode in (0,1):
        ns['combine_mode']=mode
        with pytest.raises(ValueError):exec(code,ns)
    ns['combine_mode']=2
    for name in ('ubx_group4_source_plan','ubx_group4_owner_weights','ubx_direct_weights'):
        value=getattr(h,name);setattr(h,name,None)
        with pytest.raises(ValueError):exec(code,ns)
        setattr(h,name,value)
    ns['group4_fast']=False;ns['handle']=Handle();ns['combine_mode']=1;exec(code,ns)


def test_group4_dispatch_abi_and_mutually_exclusive_outputs(tmp_path):
    cc=shutil.which('c++')
    if not cc:pytest.skip('requires C++17')
    text=(ROOT/'deep_ep/include/deep_ep/impls/ep/dispatch.hpp').read_text()
    start=text.index('struct DispatchArgs {');abi=text[start:text.index('\ntemplate <',start)]
    text=(ROOT/'csrc/ops/low_latency.cpp').read_text()
    start=text.index('        const bool has_plane8_plan =');admission=text[start:text.index('        void* rdma_remote_base',start)]
    code='''#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <cassert>
#define __gm__
#define EP_STATIC_ASSERT static_assert
'''+abi+'''
void admit(unsigned flags,bool emit_combine_meta){
 int b=32,c=4096;
 auto has_tensor=[&](const char* key){std::string k(key);unsigned bit=k=="ubx_plane8_source_plan"?0:k=="ubx_owner_weights"?1:k=="ubx_group4_source_plan"?2:3;return bool(flags&(1U<<bit));};
 unsigned calls=0;
 auto get=[&](const char* key,std::vector<int> shape,const char* dtype)->void*{
  ++calls;
  if(std::string(key).find("source_plan")!=std::string::npos)assert(shape==std::vector<int>({b})&&std::string(dtype)=="int32");
  else assert(shape==std::vector<int>({c,8})&&std::string(dtype)=="float32");
  return reinterpret_cast<void*>(uintptr_t(calls*32));
 };
'''+admission+'''
 assert(calls==((flags==3||flags==12)?2U:0U));
 (void)ubx_group4_source_plan_out;(void)ubx_group4_owner_weights_out;
 (void)ubx_plane8_source_plan_out;(void)ubx_owner_weights_out;
}
int main(){for(unsigned flags=0;flags<16;++flags)for(bool meta:{false,true}){
 bool rejected=false;try{admit(flags,meta);}catch(const std::invalid_argument&){rejected=true;}
 assert(rejected!=(flags==0 || (meta&&(flags==3||flags==12))));
}}
'''
    src=tmp_path/'abi.cpp';src.write_text(code);exe=tmp_path/'abi'
    subprocess.run([cc,'-std=c++17','-O2',str(src),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)


def test_group4_snapshot_and_stream_retention():
    from types import SimpleNamespace
    tree=ast.parse((ROOT/'deep_ep/backends/mesh_clos/elastic.py').read_text())
    snapshot=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
                  and isinstance(n.test.left,ast.Name) and n.test.left.id=='combine_path'
                  and isinstance(n.test.ops[0],ast.In))
    class Tensor:
        def __init__(self,values=()):self.values=list(values);self.streams=[]
        def clone(self):return Tensor(self.values)
        def record_stream(self,stream):self.streams.append(stream)
    original=Tensor([1,2,3]);tensors={}
    ns={'combine_path':'group4_fast','tensors':tensors,'topk_weights':original}
    exec(compile(ast.Module(body=[snapshot],type_ignores=[]),'<actual-snapshot>','exec'),ns)
    saved=tensors['ubx_direct_weights'];original.values[0]=99
    assert saved.values==[1,2,3]
    tree=ast.parse((ROOT/'deep_ep/backends/ubx/elastic.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='combine')
    stream_with=next(n for n in ast.walk(fn) if isinstance(n,ast.With) and any(
        isinstance(s,ast.If) and isinstance(s.test,ast.Name) and s.test.id=='group4_fast' for s in n.body))
    start=next(i for i,n in enumerate(stream_with.body) if isinstance(n,ast.If) and isinstance(n.test,ast.BoolOp)
               and any(isinstance(v,ast.Name) and v.id=='group4_fast' for v in n.test.values))
    stop=next(i for i,n in enumerate(stream_with.body[start:],start) if isinstance(n,ast.For))
    selected=stream_with.body[start:stop+1]
    handle=SimpleNamespace(ubx_direct_weights=saved,ubx_group4_source_plan=Tensor(),ubx_group4_owner_weights=Tensor())
    tensors={k:Tensor() for k in ('input','output','send_counts','ubx_row_meta','ubx_source_plan','ubx_pair_plan','comm_args')}
    stream=object();runtime=SimpleNamespace(stream=stream)
    ns=dict(tensors=tensors,handle=handle,direct=False,plane8=False,group4_fast=True,biases=(),runtime=runtime,torch=SimpleNamespace(Tensor=Tensor))
    exec(compile(ast.Module(body=selected,type_ignores=[]),'<actual-retention>','exec'),ns)
    assert 'ubx_pair_plan' not in tensors and 'ubx_source_plan' not in tensors
    for value in (saved,handle.ubx_group4_source_plan,handle.ubx_group4_owner_weights):
        assert value in ns['retained'] and value.streams==[stream]
    assert runtime.notify_inflight is ns['retained']
