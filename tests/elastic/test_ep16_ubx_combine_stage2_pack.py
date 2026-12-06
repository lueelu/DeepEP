"""Exercise the production C4 register packing with bounded CPU register IO.

This checks address arithmetic and bit preservation, not target SDK semantics
or the performance of scatter stores.
"""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_partial_pack_preserves_bits_and_wire_control(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++17 compiler")
    # Supply only the target-specific register primitives; include the actual
    # production header so the loop, reciprocal and scatter map are not copied.
    (tmp_path / "kernel_operator.h").write_text(r'''
#pragma once
#include <cassert>
#include <cstdint>
#include <cstring>
#define __aicore__
#define __ubuf__
#define __VEC_SCOPE__ if (true)
#define PIPE_V 0
namespace AscendC {
template<int> void PipeBarrier() {}
template<class T> struct LocalTensor {
    uint8_t* pointer;
    uint8_t* GetPhyAddr() const {return pointer;}
};
namespace MicroAPI {
template<class T> struct RegTensor {T v[64]{};};
struct MaskReg {bool v[64]{};};
inline const uint32_t* inputStart;
inline uint32_t inputWords;
inline uint32_t* outputStart;
inline uint32_t outputWords;
inline uint32_t stores;
template<class T> MaskReg CreateMask() {MaskReg m;for(auto& x:m.v)x=true;return m;}
template<class T> void Arange(RegTensor<T>& d,int x) {for(unsigned i=0;i<64;++i)d.v[i]=T(x+i);}
template<class T> void DataCopy(RegTensor<T>& d,const T* input) {
    assert(input>=inputStart && input+64<=inputStart+inputWords);
    std::memcpy(d.v,input,256);
}
#define SCALAR(NAME,OP) \
template<class T,class U> void NAME(RegTensor<T>& d,RegTensor<T> a,U b,MaskReg m) {for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i] OP b;}
SCALAR(Adds,+) SCALAR(Muls,*) SCALAR(ShiftRights,>>) SCALAR(ShiftLefts,<<)
#undef SCALAR
template<class T> void Add(RegTensor<T>& d,RegTensor<T> a,RegTensor<T> b,MaskReg m) {
    for(unsigned i=0;i<64;++i)if(m.v[i])d.v[i]=a.v[i]+b.v[i];
}
template<class T> void DataCopyScatter(T* output,RegTensor<T> d,RegTensor<uint32_t> ix,MaskReg m) {
    assert(output==outputStart);
    for(unsigned i=0;i<64;++i)if(m.v[i]) {
        assert(ix.v[i]<outputWords);
        // Physical words 120..127 of each fragment are epoch flags.
        assert(ix.v[i]%128<120);
        output[ix.v[i]]=d.v[i];++stores;
    }
}
}
}
''')
    src = tmp_path / "pack.cpp"
    src.write_text(r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_pack.hpp>
#include <array>
#include <random>
#include <vector>
namespace c=deep_ep::ubx_combine_ep16;
namespace r=AscendC::MicroAPI;
int main() {
    // Exhaustive domain proof protects every fragment boundary, not a handful
    // of selected offsets. Wider domains require a different reciprocal.
    for(uint32_t i=0;i<3584;++i) assert(((i*4370U)>>19)==i/120U);
    const std::array<uint32_t,12> special={0U,0x80000000U,0x7F800000U,0xFF800000U,
        0x7FC00001U,0x7FA12345U,0xFFCABCDEU,0x00000001U,0xFFFFFFFFU,0x7F80FF80U,
        0x80000001U,0x7F817FC1U};
    std::mt19937 rng(1049);
    for(uint32_t bytes:{c::kRawDataBytes,c::kPartialFp32DataBytes}) {
        const uint32_t wireBytes=bytes==c::kRawDataBytes?c::kRawWireBytes:c::kPartialFp32WireBytes;
        for(unsigned round=0;round<32;++round) {
            std::vector<uint32_t> input(bytes/4),wire(wireBytes/4+16),before;
            for(unsigned i=0;i<input.size();++i) input[i]=round?uint32_t(rng()):special[i%special.size()];
            for(auto& value:wire)value=uint32_t(rng());
            before=wire;
            r::inputStart=input.data();r::inputWords=input.size();
            r::outputStart=wire.data();r::outputWords=wireBytes/4;r::stores=0;
            c::PackPartialData({reinterpret_cast<uint8_t*>(input.data())},
                               {reinterpret_cast<uint8_t*>(wire.data())},bytes);
            assert(r::stores==input.size());
            for(unsigned i=0;i<input.size();++i) {
                const unsigned physical=(i/120)*128+i%120;
                assert(wire[physical]==input[i]);
                before[physical]=input[i];
            }
            // Includes every flag, header, padding word and trailing guard.
            assert(wire==before);
        }
    }
}
''')
    exe = tmp_path / "pack"
    subprocess.run([compiler, "-std=c++17", "-O2", "-fno-strict-aliasing", "-Wall", "-Wextra", "-Werror",
                    "-I", str(tmp_path), "-I", str(ROOT / "deep_ep/include"), str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=10)
