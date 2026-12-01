import importlib.util
from pathlib import Path
import struct

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("fault_trace_tool", ROOT / "tools/fault_trace.py")
trace = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trace)


def capture(*, committed=True, dropped=0, cursor=1, call=7):
    header = [trace.MAGIC, 7, cursor, dropped, 2, 0, 0, 0]
    record = [0] * 24
    record[:10] = [1 if committed else 0, call, trace.file_id("csrc/example.cpp"), 380, 2, 100,
                   0x1000, 0x2000, 128, 1]
    record[12] = 1 | (2 << 8)
    record[18:21] = [1, 4, 0]
    return struct.pack("<56Q", *header, *record, *([0] * 24))


def test_commit_survives_interrupted_header_update():
    rows = list(trace.decode(capture(cursor=0), 1, 2, {trace.file_id("csrc/example.cpp"): "csrc/example.cpp"}))
    assert rows[1]["file"] == "csrc/example.cpp"
    assert rows[1]["line"] == 380
    assert rows[1]["contiguous_bytes"] == 128
    assert rows[1]["src_space"] == 1
    assert rows[1]["dst_space"] == 2


def test_incomplete_record_is_not_reported_as_a_completed_copy():
    rows = list(trace.decode(capture(committed=False), 1, 2, {}))
    assert len(rows) == 1
    assert list(trace.decode(capture(call=6), 1, 2, {}))[1]["status"] == "torn_or_stale_record"


def test_overflow_is_explicit():
    header = next(trace.decode(capture(dropped=4), 1, 2, {}))
    assert header["dropped"] == 4
    assert not header["complete_history"]


def test_address_extent_and_unknown_regions():
    record = list(trace.decode(capture(), 1, 2, {}))[1]
    trace.match_regions(record, [{"name": "src", "address": 0x1000, "bytes": 128},
                                 {"name": "dst", "address": 0x2000, "bytes": 127}])
    assert record["src_regions"][0]["fits"]
    assert not record["dst_regions"][0]["fits"]
    trace.match_regions(record, [])
    assert record["src_regions"] == []
    assert "out_of_bounds" not in record


def test_wrong_layout_is_rejected():
    with pytest.raises(ValueError, match="capture size"):
        list(trace.decode(capture(), 2, 2, {}))


def test_file_hash_known_vector():
    assert trace.file_id("") == 14695981039346656037
    assert trace.file_id("a") == 0xAF63DC4C8601EC8C


def test_device_record_writer_with_host_doubles(tmp_path):
    """Exercise the real writer ABI; does not simulate MTE, cache or NPU execution."""
    import shutil
    import subprocess
    import sys
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler:
        command = [compiler]
    elif importlib.util.find_spec("ziglang"):
        command = [sys.executable, "-m", "ziglang", "c++"]
    else:
        pytest.skip("C++17 compiler required")
    (tmp_path / 'kernel_operator.h').write_text(r"""#pragma once
#include <cstdint>
#define __aicore__
#define __gm__
#define __ubuf__
inline unsigned test_core=0;
inline unsigned get_block_idx(){return test_core;}
inline unsigned get_subblockdim(){return 1;}
inline unsigned get_subblockid(){return 0;}
namespace AscendC {
inline uint64_t GetSystemCycle(){return 123;}
template<class T> struct GlobalTensor {T* p; const T* GetPhyAddr() const{return p;} T GetValue(uint64_t i) const{return p[i];}};
template<class T> struct LocalTensor {T* p; T* GetPhyAddr() const{return p;} T GetValue(uint64_t i) const{return p[i];}};
struct DataCopyExtParams {uint32_t blockCount,blockLen,srcStride,dstStride,rsv;};
struct DataCopyParams {uint32_t blockCount,blockLen,srcStride,dstStride;};
template<class... T> void DataCopyPad(T... t){}
template<class... T> void DataCopy(T... t){}
}
""")
    (tmp_path / 'shmem.h').write_text(r"""#pragma once
inline void dcci_cacheline(unsigned char*){}
""")
    source = r"""#define __CCE_KT_TEST__
#include "@ROOT@/csrc/direct/kernels/common/fault_trace.h"
#include <array>
#include <cassert>
#include <type_traits>
int main(){
 using namespace deepep::fault;
 static_assert(std::is_trivial_v<Config>);
 std::array<uint64_t,2*(8+24*3)+2> storage{};
 storage.front()=0xaabb; storage.back()=0xccdd;
 Config c{reinterpret_cast<uint64_t>(storage.data()+1),42,3,2};
 DeviceTrace t(c);
 int a[32]{},b[32]{};
 AscendC::GlobalTensor<int> src{a}; AscendC::LocalTensor<int> dst{b};
 t.CopyPad(1,2,dst,src,AscendC::DataCopyExtParams{1,128,0,0,0});
 t.Record(1,3,WaitEnter);
 t.Record(1,4,WaitObserved);
 auto* h=storage.data()+1;
 assert(h[0]==kMagic && h[1]==42 && h[2]==3 && h[3]==1);
 auto* r=h+8;
 assert(r[0]==1 && r[4]==CopyIssue && r[6]==reinterpret_cast<uint64_t>(a) && r[8]==128);
 test_core=1; t.Record(3,5,Enter); assert(h[8+24*3+2]==1);
 test_core=2; t.Record(3,6,Exit); // out-of-range AIV must not write
 assert(storage.front()==0xaabb && storage.back()==0xccdd);
 DeviceTrace off({}); off.Record(1,1,Enter);
}

""".replace("@ROOT@", ROOT.as_posix())
    (tmp_path / "writer.cpp").write_text(source)
    executable = tmp_path / ("writer.exe" if sys.platform == "win32" else "writer")
    result = subprocess.run([*command, "-std=c++17", "-I", str(tmp_path),
                             str(tmp_path / "writer.cpp"), "-o", str(executable)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    subprocess.run([str(executable)], check=True)
