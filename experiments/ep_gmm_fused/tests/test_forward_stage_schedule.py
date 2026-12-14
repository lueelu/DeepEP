"""CPU checks for the exact forward window/cursor and extracted PUT control flow.

These validate scheduling/address/protocol invariants, not device timing or NPU
memory ordering. NPU precision, mixed export use and performance still need a run.
"""
from pathlib import Path
import os
import shutil
import subprocess

import pytest

COMPONENT = Path(__file__).resolve().parents[1]
NATIVE = COMPONENT / "csrc"
OVERLAY = NATIVE / "catccos_overlay/include"
KERNEL = OVERLAY / "catccos/dgemm/kernel/ascend950_alltoallv_grouped_matmul.hpp"
COMM = OVERLAY / "catccos/comm/block/comm_block_scheduler_alltoallv_allgather.hpp"


def run_cpp(tmp_path, source):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    stub = tmp_path / "catlass"
    stub.mkdir()
    (stub / "catlass.hpp").write_text("#pragma once\n#define CATLASS_HOST_DEVICE\n#define CATLASS_DEVICE\n", encoding="utf-8")
    src = tmp_path / "check.cpp"
    src.write_text(source, encoding="utf-8")
    exe = tmp_path / ("check.exe" if os.name == "nt" else "check")
    subprocess.run([compiler, "-std=c++17", "-O2", "-UNDEBUG", "-I", str(tmp_path), "-I", str(OVERLAY),
                    "-I", str(NATIVE), str(src), "-o", str(exe)], check=True, capture_output=True, text=True)
    return subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout


def test_window_active_fragments_and_ub(tmp_path):
    source = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>
#include "catccos/dgemm/forward_stage_schedule.hpp"
#include "tiling_validation.hpp"
using namespace Catccos::DGemm;
namespace TV = deepep::ep_gmm_fused::TilingValidation;
struct Sink {
    std::vector<uint32_t> sizes, count, local, offset;
    uint32_t Count(uint32_t e) { return sizes[e]; }
    void Clear(uint32_t e) { count[e] = 0; }
    void Emit(uint32_t e,uint32_t a,uint32_t b,uint32_t n) {count[e]=n;local[e]=a;offset[e]=b;}
};
int main() {
    std::mt19937 rng(93485);
    uint64_t checked=0;
    for(uint32_t world:{16U,32U,64U,128U}) for(uint32_t experts:{7U,14U,18U,64U})
    for(uint32_t rows:{128U,256U,512U}) for(bool half:{false,true}) for(uint32_t pattern=0;pattern<6;++pattern) {
        ForwardStageWindow w{rows,half?rows/2:rows};
        for(uint32_t peer=0;peer<world;++peer) {
            Sink sink;
            for(uint32_t e=0;e<experts;++e) sink.sizes.push_back(pattern==0?0:pattern==1?512:
                pattern==2?(e==experts-1?65536:0):rng()%1000);
            sink.count.resize(experts);sink.local.resize(experts);sink.offset.resize(experts);
            uint32_t total=0;for(auto n:sink.sizes)total+=n;
            ForwardActiveCursor cursor;
            uint32_t covered=0;
            for(uint32_t round=0;round<w.Count(total)+2;++round) {
                cursor.Update(sink,experts,w.Rows(round));
                uint32_t prefix=0,sum=0;
                for(uint32_t e=0;e<experts;++e) {
                    uint32_t begin=std::max(prefix,w.Start(round));
                    uint32_t end=std::min(prefix+sink.sizes[e],w.Start(round)+w.Rows(round));
                    uint32_t want=end>begin?end-begin:0;
                    assert(sink.count[e]==want);
                    if(want) {assert(sink.local[e]==begin-prefix);assert(sink.offset[e]==begin-w.Start(round));}
                    sum+=want;prefix+=sink.sizes[e];++checked;
                }
                covered+=sum;
                if(round<w.Count(total))assert(sum>0);
            }
            assert(covered==total);
        }
    }
    assert(ForwardStageWindow(256,128).Count(65536)==257);
    assert(ForwardFirstStageRows(256,256,2,true)==128);
    assert(ForwardFirstStageRows(128,128,2,true)==64);
    assert(ForwardFirstStageRows(512,256,2,true)==512);
    assert(ForwardFirstStageRows(256,256,3,true)==256);
    assert(ForwardFirstStageRows(256,256,2,false)==256);
    for(uint32_t k:{0U,256U,3072U,3584U,4096U,6144U,65536U,0xfffffff0U})
    for(uint32_t rows:{0U,1U,4U,8U,16U,32U,256U,0xffffffffU})
    for(uint64_t ub:{0ULL,256ULL,128ULL*1024,248ULL*1024,256ULL*1024}) {
        auto got=TV::FullKLocalCopyColumns(k,256,rows,ub);
        const uint64_t budget=std::min(ub,TV::kCompiledUbBytes);
        bool fits=k>=256 && k%16==0 && rows!=0 && budget>=TV::kWqeScratchBytes &&
          uint64_t(rows)<=(budget-TV::kWqeScratchBytes)/(4ULL*k);
        assert(got==(fits?k:0));
    }
    assert(TV::FullKLocalCopyColumns(3583,256,4,256*1024)==0);
    assert(TV::FullKLocalCopyColumns(3584,256,4,256*1024)==3584);
    assert(TV::FullKLocalCopyColumns(3584,256,32,256*1024)==0);
    std::cout << "fragment intersections checked=" << checked << "\n";
}
"""
    assert "fragment intersections checked=" in run_cpp(tmp_path, source)


def test_actual_peer_pair_control(tmp_path):
    kernel = KERNEL.read_text(encoding="utf-8")
    begin = kernel.index("                                        // At most two credited cross-node peers")
    end = kernel.index("                                        if (striped) {", begin)
    actual_control = kernel[begin:end]
    source = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#define __gm__
constexpr int ACLSHMEM_CMP_EQ=0,ACLSHMEM_CMP_GE=1,ACLSHMEM_SIGNAL_ADD=0;
std::array<int,128> outstanding,notifications,credits,payload,packed;
int expectedCredit,overlaps;
int aclshmem_signal_wait_until(int* ptr,int cmp,int target) {
    if(cmp==ACLSHMEM_CMP_GE){assert(target==0);return *ptr;}
    assert(target==expectedCredit);assert(std::count(outstanding.begin(),outstanding.end(),1)==0);
    return *ptr=expectedCredit;
}
int* shmem_ptr(int*,uint32_t peer){return &credits.at(peer);}
struct Shape{uint32_t peer;uint32_t column()const{return 3584;}};
uint32_t Numel(Shape s){return payload.at(s.peer);}
struct Schedule{uint32_t GetBlockOffset(int,uint32_t peer){return peer;}}scheduler;
struct Remapper{Shape GetResidueShape(uint32_t peer){return {peer};}}remapperSrc;
struct Layout{int width=3584;Layout GetTileLayout(Shape s){return {packed.at(s.peer)?3584:3600};}int stride(int){return width;}}layoutA,layoutTagSymmetric;
struct Params{uint32_t ranksPerNode=8;}params;
namespace Comm::Tile {
 bool UseStripedPeer(uint32_t a,uint32_t b,uint32_t width){return a/width!=b/width;}
 void FinishStripedPeer(uint32_t peer){assert(outstanding.at(peer));outstanding[peer]=0;}
}
void aclshmemx_signal_op(int*,int count,int,uint32_t peer){assert(count>0&&!outstanding[peer]&&!notifications[peer]);notifications[peer]=count;}
int main(){
 uint64_t cases=0;
 for(uint32_t rankSize:{16U,32U,64U,128U})for(uint32_t cores:{24U,32U,36U})
 for(uint32_t rankIdx=0;rankIdx<rankSize;++rankIdx)for(uint32_t firstPeer=0;firstPeer<std::min(cores,rankSize);++firstPeer)
 for(uint32_t commIdx=0;commIdx<3;++commIdx)for(uint32_t pattern=0;pattern<12;++pattern){
  outstanding={};notifications={};expectedCredit=commIdx+1;bool pairRound=pattern!=11;
  for(uint32_t p=0;p<rankSize;++p){credits[p]=expectedCredit-int((p+pattern)%3==0);payload[p]=(p+pattern)%5!=0;packed[p]=(p+pattern)%4!=0;}
  uint32_t peerStride=cores,pendingPeer=rankSize;int32_t pendingBlocks=0;
  int* syncMmadFinish=nullptr;int* syncCommFinish=nullptr;
  for(uint32_t dstRankIdx=firstPeer;dstRankIdx<rankSize;dstRankIdx+=peerStride){
   if(dstRankIdx==rankIdx||!payload[dstRankIdx])continue;
   if(pendingBlocks==0)aclshmem_signal_wait_until(shmem_ptr(syncMmadFinish,dstRankIdx),ACLSHMEM_CMP_EQ,commIdx+1);
   if(std::count(outstanding.begin(),outstanding.end(),1)==1)++overlaps;
   outstanding[dstRankIdx]=1;
   assert(std::count(outstanding.begin(),outstanding.end(),1)<=2);
   const bool striped=Comm::Tile::UseStripedPeer(rankIdx,dstRankIdx,8)&&packed[dstRankIdx];
   const int peerCompletedBlocks=commIdx+1;
ACTUAL_CONTROL
   Comm::Tile::FinishStripedPeer(dstRankIdx);
   aclshmemx_signal_op(syncCommFinish,peerCompletedBlocks,ACLSHMEM_SIGNAL_ADD,dstRankIdx);
  }
  assert(pendingBlocks==0);
  assert(std::count(outstanding.begin(),outstanding.end(),1)==0);
  for(uint32_t p=firstPeer;p<rankSize;p+=peerStride)assert(notifications[p]==((p!=rankIdx&&payload[p])?expectedCredit:0));
  ++cases;
 }
 assert(overlaps>0);std::cout<<"pair cases="<<cases<<" overlaps="<<overlaps<<"\n";
}
""".replace("ACTUAL_CONTROL", actual_control)
    assert "pair cases=" in run_cpp(tmp_path, source)


def test_actual_round_remapper_and_prepost_slot(tmp_path):
    comm = COMM.read_text(encoding="utf-8")
    counter = comm[comm.index("    uint32_t GetActualReceiveAccum("):comm.index("    CATLASS_DEVICE\n    uint32_t GetCoreLoops(")]
    begin = comm.index("        MatrixCoord operator()(SymmMatrixCoord const& blockOffset)")
    end = comm.index("    };", begin)
    remapper = comm[begin:end]
    source = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include "catccos/dgemm/forward_stage_schedule.hpp"
using U=uint32_t;
using Catccos::DGemm::ForwardStageWindow;
struct MatrixCoord {
 U m,n; U row()const{return m;} U column()const{return n;}
 MatrixCoord operator+(MatrixCoord b)const{return {m+b.m,n+b.n};}
};
namespace Catlass {template<class T>MatrixCoord MakeCoord(T a,T b){return {U(a),U(b)};}}
U Min(U a,U b){return std::min(a,b);} U ClipSub(U a,U b){return a>b?a-b:0;}
MatrixCoord Min(MatrixCoord a,MatrixCoord b){return {Min(a.m,b.m),Min(a.n,b.n)};}
MatrixCoord ClipSub(MatrixCoord a,MatrixCoord b){return {ClipSub(a.m,b.m),ClipSub(a.n,b.n)};}
U ceilDiv(U x,U y){return (x+y-1)/y;}
MatrixCoord CeilDiv(MatrixCoord a,MatrixCoord b){return {ceilDiv(a.m,b.m),ceilDiv(a.n,b.n)};}
U Numel(MatrixCoord a){return a.m*a.n;}
struct SymmMatrixCoord{U peer,off;U remote()const{return peer;}MatrixCoord GetMatrixCoord()const{return {off,0};}};
struct Problem {U world=128;U rankSize()const{return world;}U epSize()const{return world;}U k()const{return 3584;}};
struct Scheduler {
 Problem problemShape;ForwardStageWindow window{256};
 MatrixCoord blockShape{32,3584},commShape{256,3584};
 U inputSplitList[128]{},outputSplitList[128]{};uint64_t inputOffsetList[128]{};
ACTUAL_COUNTER
};
struct Remapper{Scheduler* scheduler;U commIdx;
ACTUAL_REMAP
};
int main(){
 const U sizes[]={0,1,63,64,65,127,128,129,255,256,257,383,384,385,1022,1025,1029};
 uint64_t preposts=0,coverage=0;
 for(U world:{16U,32U,64U,128U})for(U cores:{24U,32U,36U})for(U first:{64U,128U,256U})
 for(U rank=0;rank<world;++rank)for(U seed=0;seed<17;++seed){
  Scheduler s{};s.problemShape.world=world;s.window={256,first};U prefix=0;
  for(U p=0;p<world;++p){s.inputOffsetList[p]=prefix;s.outputSplitList[p]=s.inputSplitList[p]=sizes[(p+seed)%17];prefix+=s.inputSplitList[p];}
  for(U round=0;round<6;++round){
   U blocks=0;
   Remapper remap{&s,round};
   for(U p=0;p<world;++p){
    U start=round==0?0:first+(round-1)*256;
    U end=round==0?first:first+round*256;
    U rows=std::min(s.inputSplitList[p],end)-std::min(s.inputSplitList[p],start);
    assert(remap({p,0}).m==s.inputOffsetList[p]+start);
    assert(remap.GetResidueShape({p,0}).m==rows);
    blocks+=ceilDiv(rows,32);coverage+=rows;
   }
   assert(s.GetActualReceiveAccum(round)==blocks);
  }
  for(U lane=0;lane<std::min(cores,world);++lane){
   Remapper next{&s,1};U selected=world;
   for(U peer=lane;peer<world;peer+=cores){
    if(peer/8==rank/8||!next.GetResidueShape({peer,0}).m)continue;
    selected=peer;++preposts;break;
   }
   if(selected==world)continue;
   const uint64_t slot0=uint64_t(rank)*256,slot1=uint64_t(world+rank)*256;
   assert(slot0+256<=uint64_t(world)*256 && slot1>=uint64_t(world)*256);
   Remapper ordinary{&s,1};
   assert(ordinary({selected,0}).m==next({selected,0}).m);
   assert(ordinary.GetResidueShape({selected,0}).m==next.GetResidueShape({selected,0}).m);
  }
 }
 assert(preposts>0&&coverage>0);std::cout<<"prepost windows="<<preposts<<"\n";
}
""".replace("ACTUAL_COUNTER", counter).replace("ACTUAL_REMAP", remapper)
    assert "prepost windows=" in run_cpp(tmp_path, source)
