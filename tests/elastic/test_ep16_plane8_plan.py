"""Independent exhaustive rank-pair checks of the production plane8 plan helper."""
from pathlib import Path
import shutil
import subprocess

import pytest


def _compile_and_run(tmp_path, name, code):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17 compiler")
    root = Path(__file__).resolve().parents[2]
    src, exe = tmp_path / (name + ".cpp"), tmp_path / name
    src.write_text(code)
    subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-I", str(root / "deep_ep/include"), str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_plane8_plan_contract(tmp_path):
    _compile_and_run(tmp_path, 'plane8_plan', r'''
#include <deep_ep/impls/ep/ubx_ep16/plane8_plan.h>
#include <array>
#include <cassert>
#include <set>
#include <vector>
namespace p = deep_ep::ubx_ep16::plane8;
void check(uint32_t s, uint32_t t, const std::array<uint32_t,8>& e) {
    std::set<uint32_t> ranks, fast;
    uint32_t valid=0, opp=0, m=0;
    for (unsigned k=0;k<8;++k) {
        if(e[k]>=384)continue;
        valid |= 1U<<k;
        uint32_t d=e[k]/24;
        if ((s&2)==(d&2))continue;
        opp |= 1U<<k; ++m; ranks.insert(d);
        if(s/4!=d/4)fast.insert(d);
    }
    const auto x=p::BuildTokenPlan(s,t,e.data());
    assert(x.valid_mask==valid && x.opposite_mask==opp);
    uint32_t expected=valid, owner=8, reducer=16;
    if(m>=2) {
        const auto& selected=fast.empty()?ranks:fast;
        std::vector<uint32_t> v(selected.begin(),selected.end());
        reducer=v[t%v.size()];
        for(unsigned k=0;k<8;++k)if(e[k]<384 && e[k]/24==reducer){owner=k;break;}
        expected=(valid^opp)|(1U<<owner);
    }
    assert(x.owner_k==owner && x.reducer_rank==reducer && x.expected_mask==expected);
    assert(p::SourceWord(x)==(expected|(owner<<8)));
    for(unsigned k=0;k<8;++k) {
        const uint32_t word=p::RowWord(x,k);
        assert((word&255)==opp && (word>>16)==0);
        assert(((word>>15)&1)==(owner<8 && k==owner));
        if(owner<8)assert(((word>>8)&7)==owner && ((word>>11)&15)==reducer);
        else assert((word>>8)==0);
    }
}
int main(){
    // Every candidate subset/ordinal validates compressed-rank selection,
    // including the masks not reached by the two-rank route sweep below.
    for (unsigned mask=1;mask<256;++mask) {
        std::vector<unsigned> indices;
        for(unsigned i=0;i<8;++i)if(mask&(1U<<i))indices.push_back(i);
        assert(p::CountRanks(mask)==indices.size());
        for(unsigned i=0;i<indices.size();++i)assert(p::SelectRank(mask,i)==indices[i]);
    }
    for(unsigned s=0;s<16;++s) {
        std::set<uint32_t> indices;
        for(unsigned d=0;d<16;++d)if((s&2)==(d&2))indices.insert(p::PlaneIndex(d));
        assert(indices.size()==8 && *indices.begin()==0 && *indices.rbegin()==7);
        for(unsigned a=0;a<16;++a)for(unsigned b=0;b<16;++b)
            for(unsigned m=0;m<=8;++m)for(unsigned t: {0U,1U,31U,32U,63U,127U}) {
                std::array<uint32_t,8> e;e.fill(0xffffffffU);
                for(unsigned k=0;k<m;++k)e[k]=(k%2?a:b)*24+k;
                check(s,t,e);
            }
        // Every valid-slot mask, all opposite destinations, repeated same-card experts.
        for(unsigned mask=0;mask<256;++mask) {
            std::array<uint32_t,8> e;
            for(unsigned k=0;k<8;++k)e[k]=(mask&(1U<<k))?((s^2U)*24+k):384U;
            check(s,mask%128,e);
        }
        // Mixed eight-rank opposite plane tests fast preference and token balancing.
        std::array<uint32_t,8> e;unsigned n=0;
        for(unsigned d=0;d<16;++d)if((s&2)!=(d&2))e[n++]=d*24;
        for(unsigned t=0;t<128;++t)check(s,t,e);
    }
}
''')
