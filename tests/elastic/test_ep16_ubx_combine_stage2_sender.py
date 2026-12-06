"""Execute production four-slot sender with delayed data, header and send IO.

Only transfer/event behavior is modeled; this is not CANN compilation proof.
"""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_production_four_slot_sender(tmp_path):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('requires C++17 compiler')
    stub = tmp_path / 'deep_ep/impls/ep/ubx_combine_ep16_io.hpp'
    stub.parent.mkdir(parents=True)
    stub.write_text(r'''
#pragma once
#include <deep_ep/layout/ep/ubx_combine_ep16.hpp>
#include <array>
#include <cassert>
#include <cstring>
#include <functional>
#include <map>
#include <vector>
#define EP_DEVICE_ASSERT(x) assert(x)
namespace AscendC {
enum class HardEvent {MTE3_MTE2,MTE3_S,MTE2_MTE3,V_MTE2,V_S,V_MTE3,S_MTE3};
template<class T>struct LocalTensor {
    uint8_t* p;
    LocalTensor operator[](unsigned offset)const{return {p+offset*sizeof(T)};}
    template<class U>LocalTensor<U> ReinterpretCast()const{return {p};}
    T GetValue(unsigned i)const{T v;std::memcpy(&v,p+i*sizeof(T),sizeof(T));return v;}
};
inline bool flags[7][8]{},allocated[7][8]{};
inline unsigned setCounts[7]{},waitCounts[7]{},headerFences=0;
inline std::vector<std::function<void()>> input,output,scalar,vector;
inline void drain(std::vector<std::function<void()>>& q){for(auto& f:q){f();}q.clear();}
template<HardEvent E>void SetFlag(int id){assert(!flags[int(E)][id]);flags[int(E)][id]=true;++setCounts[int(E)];}
template<HardEvent E>void WaitFlag(int id){
    assert(flags[int(E)][id]);flags[int(E)][id]=false;++waitCounts[int(E)];
    if constexpr(E==HardEvent::MTE3_MTE2||E==HardEvent::MTE3_S)drain(output);
    if constexpr(E==HardEvent::MTE2_MTE3)drain(input);
    if constexpr(E==HardEvent::V_MTE2||E==HardEvent::V_S||E==HardEvent::V_MTE3)drain(vector);
    if constexpr(E==HardEvent::S_MTE3){drain(scalar);++headerFences;}
}
}
struct Pipe {
    template<AscendC::HardEvent E>int AllocEventID(){
        for(int i=0;i<7;++i)if(!AscendC::allocated[int(E)][i]){AscendC::allocated[int(E)][i]=true;return i;}
        assert(false);return -1;
    }
    template<AscendC::HardEvent E>void ReleaseEventID(int id){assert(AscendC::allocated[int(E)][id]&&!AscendC::flags[int(E)][id]);AscendC::allocated[int(E)][id]=false;}
};
inline Pipe* GetTPipePtr(){static Pipe p;return &p;}
namespace deep_ep::ubx_combine_ep16 {
namespace u16 {
using namespace deep_ep::ubx_ep16;
struct VectorEpoch {uint32_t generation=0xA55A1234U;};
template<AscendC::HardEvent E>void Sync(){AscendC::SetFlag<E>(7);AscendC::WaitFlag<E>(7);}
}
struct CombineContext {
    uint8_t* expert_out;uint8_t* ubx_row_meta;const uint64_t* peer_bases;
    unsigned rank,bs;
};
inline uint8_t* metaStart;
inline uint8_t* dataStart;
inline unsigned rowsAllocated,metadataLoads,sendCount;
inline std::map<uint64_t,unsigned> expectedRow;
inline std::map<uint64_t,std::array<uint8_t,kRawWireBytes>> received;
inline void ReadGmSync(uint64_t address,AscendC::LocalTensor<uint8_t> ub,unsigned bytes){
    const auto* p=reinterpret_cast<const uint8_t*>(address);
    assert(p>=metaStart&&p+bytes<=metaStart+rowsAllocated*32U);
    assert(bytes>0&&bytes<=EndpointUbLayout::rowMetaBatchRows*32U&&bytes%32U==0);
    std::memcpy(ub.p,p,bytes);++metadataLoads;
}
inline void InitRawWireSlotFlags(AscendC::LocalTensor<uint8_t> ub,u16::VectorEpoch& epoch){
    const uint32_t gen=epoch.generation;
    AscendC::vector.push_back([=]{for(unsigned f=0;f<kRawFragments;++f)for(unsigned j=0;j<8;++j)std::memcpy(ub.p+f*512+480+j*4,&gen,4);});
}
inline void WriteWireHeader(AscendC::LocalTensor<uint8_t> ub,const WireHeader& h){
    const WireHeader copied=h;
    AscendC::scalar.push_back([=]{std::memcpy(ub.p,&copied,sizeof(copied));});
}
inline void LoadExpertRowIntoRawWireSlot(uint64_t address,AscendC::LocalTensor<uint8_t> wire){
    const auto* p=reinterpret_cast<const uint8_t*>(address);
    assert(p>=dataStart&&p+kRawDataBytes<=dataStart+uint64_t(rowsAllocated)*kRawDataBytes);
    assert((p-dataStart)%kRawDataBytes==0);
    AscendC::input.push_back([=]{for(unsigned i=0;i<kRawDataBytes;++i)wire.p[(i/480)*512+i%480]=p[i];});
}
inline void CopyOutGm(uint64_t address,AscendC::LocalTensor<uint8_t> wire,unsigned bytes){
    assert(bytes==kRawWireBytes&&expectedRow.count(address));
    const unsigned row=expectedRow.at(address);
    AscendC::output.push_back([=]{
        assert(!received.count(address));
        for(unsigned i=0;i<kRawDataBytes;++i)assert(wire.p[(i/480)*512+i%480]==dataStart[uint64_t(row)*kRawDataBytes+i]);
        for(unsigned f=0;f<kRawFragments;++f)for(unsigned j=0;j<8;++j){uint32_t gen;std::memcpy(&gen,wire.p+f*512+480+j*4,4);assert(gen==0xA55A1234U);}
        deep_ep::ubx_ep16::zero::RowMeta meta;std::memcpy(&meta,metaStart+row*32U,32);
        WireHeader header;std::memcpy(&header,wire.p+kRawHeaderPhysical,32);
        assert(header.version==kWireVersion&&header.source==meta.source_rank&&header.token==meta.token_id);
        assert(header.covered_mask==(1U<<meta.topk_slot)&&header.kind==kKindRawBf16&&header.weight_bits==meta.weight_bits);
        assert(header.reserved0==0&&header.reserved1==0);
        std::array<uint8_t,kRawWireBytes> bytes{};std::memcpy(bytes.data(),wire.p,kRawWireBytes);received.emplace(address,bytes);++sendCount;
    });
}
}
''')
    src = tmp_path / 'sender.cpp'
    src.write_text(r'''
#include <deep_ep/impls/ep/ubx_combine_ep16_send.hpp>
namespace c=deep_ep::ubx_combine_ep16;
namespace a=AscendC;
int main(){
    for(unsigned count:{0U,1U,2U,3U,4U,5U,31U,32U,33U,65U})for(unsigned rank:{0U,9U,15U}){
        constexpr unsigned begin=3;
        std::vector<c::u16::zero::RowMeta> meta(begin+count);
        std::vector<uint8_t> data(uint64_t(begin+count)*c::kRawDataBytes);
        for(unsigned row=0;row<meta.size();++row){
            meta[row]={((row*5U)+rank)%16U,row,row%8U,0x80000000U+row*1234567U,rank*24U+row%24U,{0,0,0}};
            for(unsigned j=0;j<c::kRawDataBytes;++j)data[uint64_t(row)*c::kRawDataBytes+j]=uint8_t((row*19+j*7)%251);
        }
        std::array<uint64_t,16> bases{};for(unsigned r=0;r<16;++r)bases[r]=(uint64_t(r)+1)<<36U;
        c::CombineBankLayout mem(count&1);
        c::expectedRow.clear();c::received.clear();c::metadataLoads=c::sendCount=0;
        for(unsigned row=begin;row<begin+count;++row){
            unsigned s=meta[row].source_rank;
            bool pair=(rank==(s^2U))||(((s^rank)&2U)!=0U&&s/4U!=rank/4U);
            unsigned target=pair?(s^2U):s;
            uint64_t offset=pair?mem.RelayRawOffset(meta[row].token_id,meta[row].topk_slot):mem.FinalRawOffset(meta[row].token_id,meta[row].topk_slot);
            assert(c::expectedRow.emplace(bases[target]+offset,row).second);
        }
        std::vector<uint8_t> ub(c::EndpointUbLayout::bytes+128U,0xA7);
        c::metaStart=reinterpret_cast<uint8_t*>(meta.data());c::dataStart=data.data();c::rowsAllocated=meta.size();
        for(auto& row:a::setCounts){row=0;}
        for(auto& row:a::waitCounts){row=0;}
        a::headerFences=0;
        c::CombineContext ctx{data.data(),reinterpret_cast<uint8_t*>(meta.data()),bases.data(),rank,128};
        c::u16::VectorEpoch epoch;
        c::SendEndpointRows4(ctx,mem,{ub.data()+64U},{begin,count},epoch);
        assert(c::sendCount==count&&c::received.size()==count);
        assert(c::metadataLoads==(count+31U)/32U&&a::headerFences==(count+3U)/4U);
        assert(a::input.empty()&&a::output.empty()&&a::scalar.empty()&&a::vector.empty());
        for(unsigned e=0;e<7;++e)for(unsigned id=0;id<8;++id)assert(!a::allocated[e][id]&&!a::flags[e][id]);
        for(auto e:{a::HardEvent::MTE3_MTE2,a::HardEvent::MTE3_S,a::HardEvent::MTE2_MTE3})assert(a::setCounts[int(e)]==count&&a::waitCounts[int(e)]==count);
        for(unsigned i=0;i<64;++i)assert(ub[i]==0xA7&&ub[ub.size()-1-i]==0xA7);
    }
}
''')
    exe = tmp_path / 'sender'
    subprocess.run([compiler, '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
                    '-I', str(tmp_path), '-I', str(ROOT / 'deep_ep/include'), str(src), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=10)
