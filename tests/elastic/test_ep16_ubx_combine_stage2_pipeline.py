"""Production C3 helper ownership under delayed transfers and consumer reads.

The event model tests lifetime/order and matched event allocation. It does not
establish CANN hard-event scheduling or target API compatibility.
"""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_pipeline_slots_and_event_retirement(tmp_path):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('requires C++17 compiler')
    stub = tmp_path / 'deep_ep/impls/ep/ubx_combine_ep16_io.hpp'
    stub.parent.mkdir(parents=True)
    stub.write_text(r'''
#pragma once
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>
#define __aicore__
namespace AscendC {
enum class HardEvent {MTE2_S,MTE2_V,S_MTE2,V_MTE2,MTE2_MTE3,MTE3_MTE2,MTE3_V,MTE3_S,V_MTE3,S_MTE3};
template<class T> struct LocalTensor {
    uint8_t* p;
    LocalTensor operator[](uint32_t offset) const {return {p+offset};}
};
inline bool flags[10][8]{},allocated[10][8]{};
inline std::vector<std::function<void()>> input,output,vector,scalar;
inline void drain(std::vector<std::function<void()>>& queue) {
    for(auto& f:queue) {f();}
    queue.clear();
}
template<HardEvent E> void SetFlag(int id) {assert(id>=0&&id<8&&!flags[int(E)][id]);flags[int(E)][id]=true;}
template<HardEvent E> void WaitFlag(int id) {
    assert(id>=0&&id<8&&flags[int(E)][id]);
    if constexpr(E==HardEvent::MTE2_S||E==HardEvent::MTE2_V||E==HardEvent::MTE2_MTE3)drain(input);
    if constexpr(E==HardEvent::MTE3_S||E==HardEvent::MTE3_V||E==HardEvent::MTE3_MTE2)drain(output);
    if constexpr(E==HardEvent::V_MTE2||E==HardEvent::V_MTE3)drain(vector);
    if constexpr(E==HardEvent::S_MTE2||E==HardEvent::S_MTE3)drain(scalar);
    flags[int(E)][id]=false;
}
}
struct Pipe {
    template<AscendC::HardEvent E> int AllocEventID() {
        for(int i=0;i<7;++i)if(!AscendC::allocated[int(E)][i]){AscendC::allocated[int(E)][i]=true;return i;}
        assert(false);return -1;
    }
    template<AscendC::HardEvent E> void ReleaseEventID(int i) {
        assert(AscendC::allocated[int(E)][i]&&!AscendC::flags[int(E)][i]);AscendC::allocated[int(E)][i]=false;
    }
};
inline Pipe* GetTPipePtr(){static Pipe pipe;return &pipe;}
namespace deep_ep::ubx_combine_ep16 {
constexpr unsigned kTopK=8,kRawWireBytes=7680,kRawPayloadBytes=7200;
inline std::array<std::array<uint8_t,kRawWireBytes>,8> source,destination;
inline uint64_t inputBase=0x100000000ULL,outputBase=0x200000000ULL;
namespace u16 {
template<AscendC::HardEvent E> void Sync(){AscendC::SetFlag<E>(7);AscendC::WaitFlag<E>(7);}
}
inline void CopyInGm(uint64_t addr,AscendC::LocalTensor<uint8_t> dst,unsigned bytes) {
    assert(addr>=inputBase&&(addr-inputBase)%kRawWireBytes==0&&bytes<=kRawWireBytes);
    const unsigned key=(addr-inputBase)/kRawWireBytes;assert(key<8);
    AscendC::input.push_back([=] {
        // Reads of the old packet must retire before its UB slot is overwritten.
        assert(AscendC::vector.empty()&&AscendC::scalar.empty());
        std::memcpy(dst.p,source[key].data(),bytes);
    });
}
inline void LoadStrippedRawPayload(uint64_t addr,AscendC::LocalTensor<uint8_t> dst) {CopyInGm(addr,dst,kRawPayloadBytes);}
inline void CopyOutGm(uint64_t addr,AscendC::LocalTensor<uint8_t> src,unsigned bytes) {
    assert(addr>=outputBase&&(addr-outputBase)%kRawWireBytes==0&&bytes<=kRawWireBytes);
    const unsigned key=(addr-outputBase)/kRawWireBytes;assert(key<8);
    AscendC::output.push_back([=] {assert(src.p[0]==key+1);std::memcpy(destination[key].data(),src.p,bytes);});
}
inline void scalarRead(AscendC::LocalTensor<uint8_t> slot,unsigned expected) {
    AscendC::scalar.push_back([=]{assert(slot.p[0]==expected);});
}
inline void vectorRead(AscendC::LocalTensor<uint8_t> slot,unsigned expected) {
    AscendC::vector.push_back([=]{assert(slot.p[kRawPayloadBytes-1]==expected);});
}
inline void noEventsLeft() {
    for(unsigned e=0;e<10;++e)for(unsigned i=0;i<8;++i)assert(!AscendC::allocated[e][i]&&!AscendC::flags[e][i]);
    assert(AscendC::input.empty()&&AscendC::output.empty()&&AscendC::vector.empty()&&AscendC::scalar.empty());
}
}
''')
    src = tmp_path / 'pipeline.cpp'
    src.write_text(r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_pipeline.hpp>
namespace c=deep_ep::ubx_combine_ep16;
int main(){
    std::array<uint8_t,c::kRawWireBytes*2> storage{};
    AscendC::LocalTensor<uint8_t> w{storage.data()};
    for(unsigned k=0;k<8;++k)c::source[k].fill(k+1);
    // All masks include no-op/one-slot waves and repeated per-token Begin calls.
    {
        c::RawReducePipeline pipe(w,0,c::kRawWireBytes);pipe.Init();
        for(unsigned mask=0;mask<256;++mask){
            pipe.Begin(c::inputBase,mask);assert(pipe.Count()==unsigned(__builtin_popcount(mask)));unsigned previous=0;
            for(unsigned i=0;i<pipe.Count();++i){
                auto slot=pipe.Wait(i);const unsigned key=pipe.Key(i);
                assert((mask&(1U<<key))&&(i==0||key>previous));previous=key;
                c::scalarRead(slot,key+1);c::vectorRead(slot,key+1);pipe.Retire(i);
            }
        }
        pipe.Finish();c::noEventsLeft();
    }
    {
        c::RawRelayPipeline pipe(w,0,c::kRawWireBytes);pipe.Init();
        for(unsigned mask=0;mask<256;++mask){
            for(auto& packet:c::destination)packet.fill(0);
            pipe.Begin(c::inputBase,mask);assert(pipe.Count()==unsigned(__builtin_popcount(mask)));
            for(unsigned i=0;i<pipe.Count();++i){
                auto slot=pipe.Wait(i);unsigned key=pipe.Key(i);
                c::scalarRead(slot,key+1);pipe.Forward(i,c::outputBase+uint64_t(key)*c::kRawWireBytes);
            }
            // Finish/re-init tests final outstanding sends and all empty paths.
            pipe.Finish();c::noEventsLeft();
            for(unsigned k=0;k<8;++k)if(mask&(1U<<k))assert(c::destination[k]==c::source[k]);
            if(mask!=255)pipe.Init();
        }
    }
    // Scalar header packets and vector-only output writes share the same
    // ownership protocol, but the latter must not wait on unissued Scalar IDs.
    {
        c::VectorSendPipeline<true> pipe(w,0,c::kRawWireBytes);pipe.Init();
        for(unsigned i=0;i<8;++i){
            auto slot=pipe.Acquire(i);
            AscendC::vector.push_back([=]{std::memset(slot.p,i+1,c::kRawWireBytes);});
            AscendC::scalar.push_back([=]{slot.p[c::kRawWireBytes-1]=i+1;});
            pipe.Send(i,c::outputBase+uint64_t(i)*c::kRawWireBytes,c::kRawWireBytes);
        }
        pipe.Finish();c::noEventsLeft();
        for(unsigned k=0;k<8;++k)assert(c::destination[k]==c::source[k]);
    }
    {
        c::VectorSendPipeline<false> pipe(w,0,c::kRawWireBytes);pipe.Init();
        for(unsigned i=0;i<8;++i){
            auto slot=pipe.Acquire(i);
            AscendC::vector.push_back([=]{std::memset(slot.p,i+1,c::kRawPayloadBytes);});
            pipe.Send(i,c::outputBase+uint64_t(i)*c::kRawWireBytes,c::kRawPayloadBytes);
        }
        pipe.Finish();c::noEventsLeft();
    }
    {c::RawReducePipeline pipe(w,0,c::kRawWireBytes);pipe.Init();pipe.Begin(c::inputBase,0);pipe.Finish();c::noEventsLeft();}
    {c::RawRelayPipeline pipe(w,0,c::kRawWireBytes);pipe.Init();pipe.Begin(c::inputBase,0);pipe.Finish();c::noEventsLeft();}
    {c::VectorSendPipeline<true> pipe(w,0,c::kRawWireBytes);pipe.Init();pipe.Finish();c::noEventsLeft();}
    {c::VectorSendPipeline<false> pipe(w,0,c::kRawWireBytes);pipe.Init();pipe.Finish();c::noEventsLeft();}
}
''')
    exe = tmp_path / 'pipeline'
    subprocess.run([compiler, '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-I', str(tmp_path), '-I', str(ROOT / 'deep_ep/include'), str(src), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=10)
