"""CPU doubles test guard decisions only, not CANN/NPU transport or faults."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def guard_program(tmp_path_factory):
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler:
        command = [compiler]
    elif importlib.util.find_spec("ziglang"):
        command = [sys.executable, "-m", "ziglang", "c++"]
    else:
        pytest.skip("C++17 compiler required")
    folder = tmp_path_factory.mktemp("notify-address-checks")
    (folder / "kernel_operator.h").write_text(r"""
#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#define __aicore__
#define __gm__
inline unsigned get_block_idx(){return 3;}
inline unsigned get_subblockdim(){return 1;}
inline unsigned get_subblockid(){return 0;}
inline void trap(){throw std::runtime_error("trap");}
namespace AscendC {
inline unsigned copies=0;
inline std::vector<std::string> logs;
template<class... Args> void printf(const char* format,Args... args){
 char line[2048]; std::snprintf(line,sizeof(line),format,args...); logs.emplace_back(line);
}
template<class T> struct GlobalTensor {uint64_t p; const T* GetPhyAddr()const{return reinterpret_cast<T*>(p);}};
template<class T> struct LocalTensor {uint64_t p; T* GetPhyAddr()const{return reinterpret_cast<T*>(p);}};
struct DataCopyExtParams {uint16_t blockCount; uint32_t blockLen,srcStride,dstStride,rsv;};
template<class T> struct DataCopyPadExtParams {bool isPad; uint8_t leftPadding,rightPadding; T paddingValue;};
template<class... Args> void DataCopyPad(Args...){++copies;}
}
""")
    (folder / "shmem.h").write_text(r"""
#pragma once
inline unsigned mapping_mode=0;
inline void* aclshmem_ptr(void* local,unsigned peer){
 if(mapping_mode==1) return nullptr;
 auto address=reinterpret_cast<uint64_t>(local)+uint64_t(peer)*0x100000;
 if(mapping_mode==2 && (reinterpret_cast<uint64_t>(local)&0xfff)) address+=32;
 return reinterpret_cast<void*>(address);
}
""")
    (folder / "guard.cpp").write_text(r"""
#define __CCE_KT_TEST__
#include "kernels/notify/notify_address_guard.h"
#include <cassert>
#include <string>
using namespace ascend_deepep::notify_check;
int main(int argc,char** argv){
 const std::string test=argv[1];
 uint64_t size=0;
 if(test=="arithmetic") {
   assert(Contains({0,128},0,128)); // legal UB base zero
   assert(!Contains({0x1000,128},0xfff,1));
   assert(!Contains({0x1000,128},0x1080,1));
   assert(!Contains({UINT64_MAX-7,16},UINT64_MAX-7,1));
   assert(!Add(UINT64_MAX,1,size)); assert(!Mul(UINT64_MAX,2,size));
   // Independent division-based Host oracle. Test both operand orders, upper
   // limbs, carry-only overflow and preservation of the output on rejection.
   const uint64_t edges[]={0,1,2,31,32,UINT32_MAX-1,UINT32_MAX,
       uint64_t(UINT32_MAX)+1,uint64_t(UINT32_MAX)+2,
       UINT64_MAX/2,UINT64_MAX/2+1,UINT64_MAX-1,UINT64_MAX};
   auto verify_mul=[](uint64_t a,uint64_t b){
     const bool expected=a==0 || b<=UINT64_MAX/a;
     uint64_t actual=0x123456789abcdef0ULL;
     assert(Mul(a,b,actual)==expected);
     assert(actual==(expected ? a*b : 0x123456789abcdef0ULL));
   };
   for(auto a:edges) for(auto b:edges) verify_mul(a,b);
   uint64_t state=0x63c5a724c89b154eULL;
   auto next=[&](){state^=state<<13;state^=state>>7;state^=state<<17;return state;};
   for(unsigned i=0;i<20000;++i){
     const auto a=next(),b=next();
     verify_mul(a,b); verify_mul(a,static_cast<uint32_t>(b));
     verify_mul(static_cast<uint32_t>(a),b);
     verify_mul(static_cast<uint32_t>(a),static_cast<uint32_t>(b));
     const uint64_t small=(b&255)+1,limit=UINT64_MAX/small;
     verify_mul(limit,small);
     if(limit<UINT64_MAX) verify_mul(limit+1,small);
   }
   assert(Extent(36,2,1,false,0,size) && size==73);
   assert(Extent(36,2,1,true,0,size) && size==160);
   assert(Extent(32,1,0,true,4,size) && size==64);
   assert(!Extent(UINT64_MAX,1,0,true,0,size));
   assert(!Extent(UINT64_MAX/2+1,3,0,false,0,size));
   return 0;
 }
 Config c{}; c.enabled=1; c.rank=24; c.instance=2; c.world=32; c.call=17;
 c.allocation={0x100000,8192}; c.notify_offset=512;
 c.regions[Workspace]={0x100200,512}; c.regions[RankCounts]={0x300000,128};
 Guard guard(c,0,256);
 AscendC::GlobalTensor<int> src{0x300000}; AscendC::LocalTensor<int> dst{0};
 AscendC::DataCopyExtParams params{1,128,0,0,0};
 AscendC::DataCopyPadExtParams<int> pad{false,0,0,0};
 bool should_trap=false;
 if(test=="gm_oob") {src.p+=4;should_trap=true;}
 if(test=="ub_oob") {dst.p=160;should_trap=true;}
 if(test=="strided") {params={2,36,1,1,0};}
 if(test=="strided_oob") {params={2,36,80,0,0};should_trap=true;}
 if(test=="padding") {params={1,32,0,0,0};pad={false,1,0,0};dst.p=224;should_trap=true;}
 if(test=="disabled") {c.enabled=0;src.p=0;dst.p=UINT64_MAX;}
 if(test=="empty") {params.blockCount=0;should_trap=true;}
 if(test=="null_mapping") {mapping_mode=1;should_trap=true;}
 if(test=="bad_translation") {mapping_mode=2;should_trap=true;}
 if(test=="remote_oob") should_trap=true;
 bool caught=false;
 try {
   if(test=="remote" || test=="remote_oob" || mapping_mode){
     auto* remote=guard.Remote("notify.cpp",380,reinterpret_cast<void*>(0x100200),0);
     // PE0 is a valid remote peer, not a sentinel for 'unknown'.
     src.p=reinterpret_cast<uint64_t>(remote)+(test=="remote_oob"?480:0);
   }
   guard.CopyPad("notify.cpp",380,dst,src,params,pad);
 } catch(const std::runtime_error&) {caught=true;}
 assert(caught==should_trap);
 assert(AscendC::copies==(should_trap?0:1));
 if(should_trap) {
   assert(!AscendC::logs.empty() && AscendC::logs.size()<=2);
   assert(AscendC::logs[0].find("rank=24 instance=2 call=17 core=3")!=std::string::npos);
   assert(AscendC::logs[0].find("site=notify.cpp:380")!=std::string::npos);
 } else assert(AscendC::logs.empty());
}
""")
    executable = folder / ("guard.exe" if sys.platform == "win32" else "guard")
    result = subprocess.run([*command, "-std=c++17", "-I", str(folder), "-I", str(ROOT / "csrc/direct"),
                             str(folder / "guard.cpp"), "-o", str(executable)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return executable


@pytest.mark.parametrize("case", ["arithmetic", "valid", "gm_oob", "ub_oob", "strided", "strided_oob",
                                  "padding", "disabled", "empty", "null_mapping", "bad_translation", "remote", "remote_oob"])
def test_guard_before_transfer(guard_program, case):
    subprocess.run([str(guard_program), case], check=True)


@pytest.fixture(scope="module")
def smoke_verdict():
    spec = importlib.util.spec_from_file_location("notify_check_smoke", ROOT / "tools/test_notify_address_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.check_result


@pytest.mark.parametrize("case", ["gm", "ub"])
def test_device_smoke_requires_address_and_copy_evidence(smoke_verdict, case):
    # Parser test only: these strings do not claim device printf was observed.
    address = "0x300000" if case == "gm" else "0x0"
    log = (
        f"DEEPEP_NOTIFY_ADDRESS_ERROR rank=0 instance=0 call=1 core=0 "
        f"site=notify_dispatch.cpp:501 reason={case}_range peer=4294967295 "
        f"address={address} bytes=128 base={address} capacity=96\n"
        "DEEPEP_NOTIFY_COPY src=0x300000 dst=0x0 blockLen=128 blockCount=1 "
        "srcStride=0 dstStride=0 mapping_peer=4294967295\n"
        "NOTIFY_CHECK_EXPECTED_DEVICE_ERROR trap\n"
    )
    assert smoke_verdict(case, 86, log)
    assert not smoke_verdict(case, 0, log)
    assert not smoke_verdict(case, 86, "NOTIFY_CHECK_EXPECTED_DEVICE_ERROR trap\n")
    assert not smoke_verdict(case, 86, log.replace("capacity=96", "capacity=128"))
    assert not smoke_verdict(case, 86, log.replace(f"reason={case}_range", "reason=other"))
    assert not smoke_verdict(case, 86, log.replace("src=0x300000 dst=0x0", "src=0x400000 dst=0x20"))
    assert not smoke_verdict(case, 86, log + log)


def test_device_smoke_positive_control(smoke_verdict):
    assert smoke_verdict("valid", 0, "NOTIFY_CHECK_VALID_OK\n")
    assert not smoke_verdict("valid", 0, "")
    assert not smoke_verdict("valid", 86, "NOTIFY_CHECK_VALID_OK\n")
    assert not smoke_verdict("valid", 0, "NOTIFY_CHECK_VALID_OK\nDEEPEP_NOTIFY_ADDRESS_ERROR\n")
