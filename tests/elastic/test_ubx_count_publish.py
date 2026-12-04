"""Exercise the production IO scheduling method without an NPU runtime.

WriteGm's hardware completion is a device-test obligation; this host test checks
which writes and conversions are issued, including another receiver's ready flag.
"""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("adapter", ["ubx_dispatch_io.hpp", "ubx_dispatch_ep16_io.hpp"])
def test_count_conversion_follows_global_ready(tmp_path, adapter):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('Requires C++17 compiler')
    root = Path(__file__).resolve().parents[2]
    text = (root / 'deep_ep/include/deep_ep/impls/ep' / adapter).read_text()
    receiver = text.split('struct ReceiverDeviceIo {', 1)[1]
    begin = receiver.index('    __aicore__ inline void Write(')
    end = receiver.index('    // Convert the original', begin)
    method = receiver[begin:end]
    source = tmp_path / 'schedule.cpp'
    source.write_text(r'''
#include <cassert>
#include <cstdint>
#include <vector>
#define __aicore__
namespace u { constexpr uint32_t kDenseGlobalReady=32; }
struct View { uint64_t local_ptr() const { return 0x100000; } };
struct Context { View view; };
struct Memory { uint64_t descriptor=0x2000, plan=0x1000; };
struct Workspace { unsigned operator[](unsigned offset) const { return offset; } };
struct IO {
    Context context;
    Context* ctx=&context;
    Memory memory;
    Memory* mem=&memory;
    Workspace workspace;
    bool llCountsPending=false;
    std::vector<uint64_t> writes;
    unsigned conversions=0;
    void WriteGm(uint64_t address,unsigned,unsigned) { writes.push_back(address); }
    void EmitLlCounts() {
        assert(!writes.empty());
        assert(writes.back()==ctx->view.local_ptr()+mem->plan+u::kDenseGlobalReady);
        assert(!llCountsPending);
        ++conversions;
    }
''' + method + r'''
};
int main() {
    IO io;
    const uint64_t descriptor=io.ctx->view.local_ptr()+io.mem->descriptor;
    const uint64_t ready=io.ctx->view.local_ptr()+io.mem->plan+u::kDenseGlobalReady;
    // Non-owner receiver can publish other data without emitting product counts.
    io.Write(ready,0,32);
    assert(io.conversions==0);
    for(unsigned round=0;round<4;++round) {
        const auto before=io.writes.size();
        io.Write(descriptor,0,128);
        assert(io.writes.size()==before && io.llCountsPending);
        assert(io.conversions==round);
        io.Write(ready+512,0,32);
        assert(io.llCountsPending && io.conversions==round);
        io.Write(ready,0,32);
        assert(!io.llCountsPending && io.conversions==round+1);
        io.Write(ready,0,32);
        assert(io.conversions==round+1);
    }
}
''')
    binary = tmp_path / 'schedule'
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
