"""Execute both production elections, strict options, and immutable-handle admission."""
import ast
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def compile_run(tmp_path, code, *flags):
    cc = shutil.which('c++')
    if not cc:
        pytest.skip('requires C++17')
    src = tmp_path / 'test.cpp'
    src.write_text(code)
    exe = tmp_path / 'test'
    subprocess.run([cc, '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-I', str(ROOT/'deep_ep/include'), *flags, str(src), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


@pytest.mark.parametrize('sameplane', [0, 1])
def test_actual_election_all_ranks_masks_groups(tmp_path, sameplane):
    compile_run(tmp_path, r'''
#include <deep_ep/impls/ep/ubx_ep16/group4_fast_plan.h>
#include <cassert>
namespace q=deep_ep::ubx_ep16::group4_fast;
void check(unsigned s,const uint32_t* e){
 unsigned expected=0,partial=0;
 for(unsigned group=0;group<4;++group){
  unsigned mask=0,first=8,preferred=8;
  for(unsigned k=0;k<8;++k)if(e[k]<384 && e[k]/96==group){
   mask|=1U<<k;if(first==8)first=k;
   if((((e[k]/24)^s)&2U)==0U && preferred==8)preferred=k;
  }
  unsigned owner=first;
#if DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE
  if(preferred!=8)owner=preferred;
#endif
  const bool merged=group!=s/4 && (mask&(mask-1));
  expected|=merged?1U<<owner:mask;if(merged)partial|=1U<<owner;
  for(unsigned rank=group*4;rank<group*4+4;++rank){
   auto p=q::BuildRowPlan(s,rank,e);
   assert(p.mask==mask && p.owner==(merged?owner:8));
   assert(p.reducer==(merged?e[owner]/24:16));
   q::RowPlan incremental;
   for(unsigned k=0;k<8;++k)if(e[k]<384 && e[k]/96==group)q::IncludeRow(incremental,s,k,e[k]/24);
   if(group==s/4 || !(mask&(mask-1))){incremental.owner=8;incremental.reducer=16;}
   assert(incremental.mask==p.mask && incremental.owner==p.owner && incremental.reducer==p.reducer);
   for(unsigned k=0;k<8;++k){
    unsigned word=mask;
    if(merged)word|=(owner<<8)|(e[owner]/24<<11)|(unsigned(k==owner)<<15);
    assert(q::RowWord(p,k)==word);
   }
  }
 }
 assert(q::SourceWord(s,e)==(expected|(partial<<8)));
}
int main(){
 for(unsigned s=0;s<16;++s)for(unsigned mask=0;mask<256;++mask)for(unsigned rot=0;rot<16;++rot){
  uint32_t e[8];
  for(unsigned k=0;k<8;++k)e[k]=mask&(1U<<k)?((k+rot)%16)*24+k:65535;
  check(s,e);
  for(unsigned group=0;group<4;++group){
   for(unsigned k=0;k<8;++k)e[k]=mask&(1U<<k)?group*96+((k+rot)%4)*24+k:384;
  check(s,e);
   // Duplicate expert occurrences still elect one occurrence, never a rank-only owner.
   for(unsigned k=0;k<8;++k)e[k]=mask&(1U<<k)?group*96+(rot%4)*24:65535;
  check(s,e);
  }
 }
}
''', f'-DDEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE={sameplane}')


def test_actual_host_parser_and_session_identity(tmp_path):
    text = (ROOT/'csrc/kernels/ep/dispatch.hpp').read_text()
    start = text.index('inline uint32_t group4_fast_sameplane()')
    parser = text[start:text.index('// Host admission.', start)]
    text = (ROOT/'csrc/runtime/session.hpp').read_text()
    start = text.index('    void pin_combine_ep16_path(')
    pin = text[start:text.index('    uint32_t pin_combine_ep16_options(', start)]
    compile_run(tmp_path, '''
#include <cstdint>
#include <cstdlib>
#include <string>
#include <stdexcept>
#include <cassert>
'''+parser+'''
struct Session{uint32_t combine_ep16_path_=UINT32_MAX;void check_context(){}
'''+pin+'''};
int main(){
 unsetenv("DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE");assert(group4_fast_sameplane()==0);
 for(const char* v:{"0","1"}){setenv("DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE",v,1);assert(group4_fast_sameplane()==unsigned(v[0]-'0'));}
 for(const char* v:{"","2","01"," 1","1 ","true","-1","1x"}){
  setenv("DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE",v,1);bool bad=false;
  try{group4_fast_sameplane();}catch(const std::invalid_argument&){bad=true;}assert(bad);
 }
 for(unsigned policy:{0U,1U})for(unsigned fm:{20U,21U,22U}){
  Session s;s.pin_combine_ep16_path(3,fm,policy);assert(s.combine_ep16_path_==(0x200U|(policy<<10)|fm));
  s.pin_combine_ep16_path(3,fm,policy);bool bad=false;
  try{s.pin_combine_ep16_path(3,fm,1-policy);}catch(const std::runtime_error&){bad=true;}assert(bad);
  for(unsigned path:{0U,1U,2U}){bad=false;try{s.pin_combine_ep16_path(path,path==0?0:28);}catch(const std::exception&){bad=true;}assert(bad);}
 }
 for(unsigned policy:{2U,UINT32_MAX}){Session s;bool bad=false;try{s.pin_combine_ep16_path(3,21,policy);}catch(const std::invalid_argument&){bad=true;}assert(bad);}
 for(unsigned path:{0U,1U,2U}){Session s;bool bad=false;try{s.pin_combine_ep16_path(path,0,1);}catch(const std::invalid_argument&){bad=true;}assert(bad);}
}
''')


def test_actual_python_parser_and_handle_pin(monkeypatch):
    tree = ast.parse((ROOT/'deep_ep/backends/ubx/elastic.py').read_text())
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
             ('_parse_group4_sameplane', '_check_group4_sameplane')]
    ns = {'os': os}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), '<production-option>', 'exec'), ns)
    parse, check = ns['_parse_group4_sameplane'], ns['_check_group4_sameplane']
    key = 'DEEPEP_UBX_EP16_GROUP4_FAST_SAMEPLANE'
    monkeypatch.delenv(key, raising=False)
    assert parse() == 0
    for value in ('0', '1'):
        monkeypatch.setenv(key, value)
        handle = SimpleNamespace(ubx_group4_sameplane=int(value))
        assert check(handle) == int(value)
        for invalid_handle in (SimpleNamespace(), SimpleNamespace(ubx_group4_sameplane=1-int(value))):
            with pytest.raises(ValueError):
                check(invalid_handle)
    for value in ('', '2', '01', ' 1', '1 ', 'true', '-1'):
        monkeypatch.setenv(key, value)
        with pytest.raises(ValueError):
            parse()


def test_actual_dispatch_config_snapshot_is_outside_tensor_retention():
    tree = ast.parse((ROOT/'deep_ep/backends/mesh_clos/elastic.py').read_text())
    blocks = [n for n in ast.walk(tree) if isinstance(n, ast.If)
              and isinstance(n.test, ast.Compare)
              and isinstance(n.test.left, ast.Constant)
              and n.test.left.value == 'ubx_group4_source_plan']
    launch = next(n for n in blocks if isinstance(n.body[0], ast.Assign)
                  and isinstance(n.body[0].targets[0], ast.Name))
    attach = next(n for n in blocks if isinstance(n.body[0], ast.Assign)
                  and isinstance(n.body[0].targets[0], ast.Attribute))
    plan, weights = object(), object()
    tensors = {'ubx_group4_source_plan': plan, 'ubx_group4_owner_weights': weights}
    result = SimpleNamespace()
    ns = dict(tensors=tensors, launch_tensors=tensors, group4_sameplane=1, result=result)
    exec(compile(ast.Module(body=[launch, attach], type_ignores=[]), '<production-snapshot>', 'exec'), ns)
    assert 'ubx_group4_sameplane' not in tensors
    assert ns['launch_tensors']['ubx_group4_sameplane'] == 1
    assert ns['launch_tensors']['ubx_group4_source_plan'] is plan
    assert result.ubx_group4_sameplane == 1
    assert result.ubx_group4_owner_weights is weights
