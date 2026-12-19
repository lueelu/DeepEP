"""Execute the production SIMT scale gather on CPU with independent row checks."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.utils.cpp import cpp_functions


@pytest.mark.parametrize("index_bits", [32, 64])
def test_dispatch_pack_workspace(tmp_path, index_bits):
    """Check shared send offsets, Fresh fallback and Cached rejection with a short workspace."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    source = (Path(__file__).resolve().parents[2] / "csrc/direct/ops/dispatch.cpp").read_text()
    layout = source[source.index("struct DispatchWorkspaceLayout {") : source.index("int64_t CheckedMulInt64(")]
    functions = (
        "CheckedMulInt64",
        "CheckedAddInt64",
        "AlignUpInt64",
        "AppendWorkspaceRegion",
        "MakeDispatchRouteLayout",
        "MakePackedChannelLayout",
        "MakeDispatchWorkspaceLayout",
    )
    permute = (Path(__file__).resolve().parents[2] / "csrc/direct/ops/permute.cpp").read_text()
    begin = permute.index("struct PermuteRouteLayout {")
    permute_layout = permute[begin : permute.index("};", begin) + 2]
    path = tmp_path / "dispatch_workspace.cpp"
    path.write_text(
        r"""
#include <cstdint>
#include <limits>
// Represent a rejected layout by an empty result during constant evaluation.
#define TORCH_CHECK(cond, ...) do { if (!(cond)) return {}; } while (0)
namespace ascend_deepep { using topk_idx_t = INDEX_TYPE; }
constexpr int64_t kDispatchLayoutAlignElems = 8, kDispatchWorkspaceAlignment = 32;
"""
        + layout
        + permute_layout
        + "\nconstexpr "
        + cpp_functions(permute, "MakePermuteRouteLayout")
        + "".join("constexpr " + cpp_functions(source, name) for name in functions)
        + r"""
// Odd EP and T, ten logical channels. Padding separates matrices, never rows.
constexpr auto routes = MakeDispatchRouteLayout(3, 10, 13, 3*10*8, 8+3*10, 8+8+8+5);
static_assert(routes.channel_prefix_offset == 16 && routes.recv_channel_prefix_offset == 48);
static_assert(routes.head_offset == 80 && routes.plan_offset == 120 && routes.combine_plan_offset == 360);
static_assert(routes.notify_offset == 400 && routes.elements == 429);
constexpr auto large = MakeDispatchRouteLayout(512, 32, 16384, 512*32*512, 512*33, 8+8+512+1);
static_assert(large.combine_plan_offset == 512*(512+2*32+2*16384));
static_assert(large.notify_offset == large.combine_plan_offset + 512*33);
static_assert(large.elements == large.notify_offset + 8+8+512+1);
constexpr auto empty = MakeDispatchRouteLayout(2, 8, 0, 0, 0, 8+8);
static_assert(empty.head_offset == 40 && empty.plan_offset == 40 && empty.notify_offset == 40 && empty.elements == 56);
constexpr auto perm = MakePermuteRouteLayout(8, 19, 3);
static_assert(perm.counts_offset == 16 && perm.mapping_offset == 24 && perm.elements == 81);
constexpr auto zero = MakePermuteRouteLayout(7, 0, 8);
static_assert(zero.counts_offset == 8 && zero.mapping_offset == 16 && zero.elements == 16);
static_assert(MakePermuteRouteLayout(1024, 0xffffffffLL, 128).elements == 2056 + 0xffffffffLL*128);
constexpr auto idx_bytes = 3*10*8*7*sizeof(INDEX_TYPE);
constexpr auto packed = MakePackedChannelLayout(3*10*8, 7, true);
static_assert(packed.weights_offset == idx_bytes && packed.bytes == idx_bytes + 3*10*8*7*4);
static_assert(MakePackedChannelLayout(3*10*8, 7, false).bytes == idx_bytes);
static_assert(MakePackedChannelLayout(0, 7, true).bytes == 0);
static_assert(MakePackedChannelLayout(1, 3, true).weights_offset == 32);

constexpr int64_t base = 64*512 + 34304; // control + aligned fresh notify for 256 experts
constexpr auto layout(int64_t bytes, bool pack, bool cached = false, bool weighted = true) {
    return MakeDispatchWorkspaceLayout(base, 64, 32, 64, 3072, 16, true, weighted, 0, 0, true, pack, bytes, cached);
}
constexpr auto receive = layout(2<<20, false);
constexpr int64_t front = base + receive.total_bytes;
constexpr int64_t elements = 64*32*8*16;
constexpr int64_t exact = front + elements*(sizeof(ascend_deepep::topk_idx_t)+4);
static_assert(receive.total_bytes > 0 && receive.packed_end_offset == 0);
static_assert(layout(front-1, true).total_bytes == 0);  // Even the receive regions must fit.
static_assert(layout(front, true).total_bytes == receive.total_bytes);
static_assert(layout(exact-1, true).total_bytes == receive.total_bytes);
static_assert(layout(exact-1, true).packed_end_offset == 0);
static_assert(layout(exact-1, true, true).total_bytes == 0);
constexpr auto fresh = layout(exact, true);
constexpr auto cached = layout(exact, true, true);
static_assert(fresh.total_bytes == exact-base && cached.total_bytes == fresh.total_bytes);
static_assert(fresh.packed_indices_offset == front && cached.packed_indices_offset == front);
static_assert(fresh.packed_weights_offset == exact - elements*4 && cached.packed_weights_offset == fresh.packed_weights_offset);
static_assert(layout(exact+31, true).packed_end_offset == exact);
static_assert(layout(exact+32, true).packed_indices_offset == front+32);

// No weight rows at either end of the workspace for an unweighted fresh dispatch.
constexpr int64_t unweighted_front = front - 64*16*4;
constexpr int64_t index_only = unweighted_front + elements*sizeof(INDEX_TYPE);
constexpr auto unweighted = layout(index_only, true, false, false);
static_assert(unweighted.packed_indices_offset == unweighted_front && unweighted.packed_weights_offset == 0);
static_assert(unweighted.packed_end_offset == index_only);
static_assert(layout(index_only-1, true, false, false).packed_end_offset == 0);

// EP512 FP8 dispatch. 62 channels pad T=16384 to 16864 rows
// per peer, more than any of the 8/16/32/64-channel launches.
constexpr auto large_layout(int64_t bytes, bool pack, bool cached = false) {
    return MakeDispatchWorkspaceLayout(4LL<<20, 512, 62, 512*16384, 7168, 8, true, true,
                                       512, 16384*512, true, pack ? 16384 : 0, bytes, cached);
}
constexpr auto large_front = (4LL<<20) + large_layout(8LL<<30, false).total_bytes;
constexpr auto large_elements = 512LL * 16864 * 8;
constexpr auto large_exact = large_front + large_elements * (sizeof(ascend_deepep::topk_idx_t) + 4);
static_assert(large_front > (4LL<<30) && large_exact <= (5700LL<<20));
static_assert(large_layout(large_exact - 1, true).packed_end_offset == 0);
static_assert(large_layout(large_exact - 1, true, true).total_bytes == 0);
static_assert(large_layout(large_exact, true).packed_indices_offset == large_front);
static_assert(large_layout(large_exact, true, true).packed_indices_offset == large_front);
static_assert(large_layout(large_exact, true).packed_weights_offset == large_exact - large_elements*4);
static_assert(large_layout(5700LL<<20, true).packed_indices_offset >= large_front);
"""
    )
    subprocess.run(
        [compiler, "-std=c++17", f"-DINDEX_TYPE=int{index_bits}_t", "-c", path, "-o", tmp_path / "dispatch.o"],
        check=True,
        timeout=60,
    )


def test_serial_unpermute_self_copy_native_gate(tmp_path):
    """Execute native tiling selection with serial and overlapping producers."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    root = Path(__file__).resolve().parents[2]
    source = (root / "csrc/direct/ops/combine.cpp").read_text()
    begin = source.index("    tiling.udma_self_copy_after_submit = use_udma;")
    end = source.index("    tiling.udma_weight_mode", begin)
    eligibility = next(line for line in source.splitlines() if "const bool full_peer_reduce =" in line)
    gate = eligibility + "\n" + source[begin:end]
    harness = (
        r"""
#include <cassert>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#define TORCH_CHECK(condition, ...) do { if (!(condition)) throw std::runtime_error("gate"); } while (0)
namespace ascend_deepep::udma {
int MetadataFirst(int, int, int, int, int, int) { return 6; }
}
struct Tiling {
    bool udma_token_schedule = false, udma_self_copy_after_submit = false;
    int udma_self_copy_first_aiv = 0;
    int world_size = 4, udma_peers_per_worker = 1, block_dim = 48;
    int udma_peer_order = 0, udma_ranks_per_group = 4, udma_workers_per_peer = 2;
};
int main() {
    for (bool expanded_x : {false,true})
    for (bool run_unpermute : {false,true})
    for (int pipeline_chunk_tokens : {0,32})
    for (bool topk_weights : {false,true})
    for (bool use_udma : {false,true})
    for (bool token : {false,true})
    for (int mode : {0,1,2}) {
        std::function<void()> unpermute;
        if (run_unpermute) unpermute = [] {};
        Tiling tiling;
        tiling.udma_token_schedule = token;
        const bool peer_udma = use_udma && !token;
        struct { int self_copy; } udma_launch{mode};
"""
        + gate
        + r"""
        bool serial_peer = use_udma && !token && !run_unpermute && !pipeline_chunk_tokens;
        assert(tiling.udma_self_copy_after_submit == use_udma);
        assert(tiling.udma_self_copy_first_aiv ==
               (serial_peer && mode == 1 && !topk_weights ? 6 : 0));
    }
}
"""
    )
    path = tmp_path / "combine_gate.cpp"
    executable = tmp_path / "combine_gate"
    path.write_text(harness)
    subprocess.run([compiler, "-std=c++17", "-O2", str(path), "-o", str(executable)], check=True, timeout=60)
    try:
        subprocess.run([str(executable)], check=True, timeout=30)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise


def test_batched_notify_count_tiles_and_source_ownership(tmp_path):
    """Run production integer reductions against scalar sums, including tails."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    root = Path(__file__).resolve().parents[2]
    functions = cpp_functions(
        (root / "csrc/direct/kernels/notify/notify_dispatch.cpp").read_text(),
        "NotifyCountTileWidth",
        "NotifyCountRowsPerOwner",
        "PrefixNotifyCountsVf",
        "ReduceNotifyExpertsVf",
    )
    harness = (
        r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
#define __aicore__
#define __simt_vf__
#define __launch_bounds__(...)
#define __gm__
#define __ubuf__
constexpr uint32_t kMaxVectorTileElems = 16384, kNotifyInt32AlignElems = 8;
struct { uint32_t x; } threadIdx;
void asc_threadfence() {}
"""
        + functions
        + r"""
int main() {
    assert(NotifyCountTileWidth(0, 16384) == 0);
    assert(NotifyCountTileWidth(128, 1023) == 0);
    assert(NotifyCountTileWidth(2049, UINT64_MAX) == 0);
    assert(NotifyCountTileWidth(256, UINT64_MAX) == 64);
    for (uint32_t world : {2U,3U,4U,7U,8U,16U,32U,64U,128U,192U,256U,512U})
    for (uint32_t cores : {1U,2U,6U,8U,16U,20U,32U,48U,64U}) {
        uint32_t rs=(world+7)/8*8, group=NotifyCountRowsPerOwner(world);
        std::vector<int> owners(world,-1), lines((world*world+7)/8,-1);
        for(uint32_t c=0;c<cores;++c)
        for(uint32_t first=c*group;first<world;first+=cores*group)
        for(uint32_t s=first;s<std::min(world,first+group);++s) {
            assert(owners[s]==-1); owners[s]=c;
            for(uint32_t l=s*world/8;l<=(s*world+world-1)/8;++l) {
                assert(lines[l]==-1 || lines[l]==int(c)); lines[l]=c;
            }
        }
        for(auto c:owners)assert(c>=0);
        uint32_t tile=NotifyCountTileWidth(world,16384);
        uint32_t ec=NotifyCountTileWidth(world,uint64_t(cores)*rs);
        if(!ec)continue; // Capacity fallback remains the original kernel.
        assert(uint64_t(world)*tile<=16384 && uint64_t(world)*ec<=uint64_t(cores)*rs);
        for(uint32_t iteration=0;iteration<2;++iteration) {
            // Preserve an independent input: output overwrites the raw GM stage.
            std::vector<int32_t> counts(world*world), stage(world*world+8,-123), pub(world*world+8,-123);
            for(uint32_t s=0;s<world;++s)for(uint32_t d=0;d<world;++d)
                stage[s*world+d]=counts[s*world+d]=(!iteration || d==0 ? 0 : (s*13+d*7)%97);
            for(uint32_t b=0;b<world;b+=tile) {
                uint32_t n=std::min(tile,world-b), stride=(n+7)/8*8;
                std::vector<int32_t> ub(world*stride,-999);
                for(uint32_t s=0;s<world;++s)for(uint32_t j=0;j<n;++j)ub[s*stride+j]=stage[s*world+b+j];
                for(threadIdx.x=0;threadIdx.x<128;++threadIdx.x)
                    PrefixNotifyCountsVf(ub.data(),stage.data(),pub.data(),world,b,n,stride);
            }
            for(uint32_t d=0;d<world;++d) {
                int32_t sum=0;
                for(uint32_t s=0;s<world;++s) {
                    sum+=counts[s*world+d];
                    assert(stage[s*world+d]==sum && pub[s*world+d]==sum);
                }
            }
            for(uint32_t i=0;i<8;++i)assert(stage[world*world+i]==-123 && pub[world*world+i]==-123);
            for(uint32_t local : {1U,3U,4U,7U,8U,9U,31U,64U,129U,257U}) {
                uint32_t width=std::min(ec,(local+7)/8*8);
                std::vector<int32_t> out(local+8,-123), expected(local,0);
                for(uint32_t s=0;s<world;++s)for(uint32_t e=0;e<local;++e)
                    expected[e]+=(!iteration || e==0 ? 0 : (s*11+e*17)%53);
                for(uint32_t b=0;b<local;b+=width) {
                    uint32_t n=std::min(width,local-b);
                    std::vector<int32_t> scratch(world*width,-999);
                    for(uint32_t s=0;s<world;++s)for(uint32_t e=0;e<n;++e)
                        scratch[s*width+e]=(!iteration || b+e==0 ? 0 : (s*11+(b+e)*17)%53);
                    for(threadIdx.x=0;threadIdx.x<128;++threadIdx.x)
                        ReduceNotifyExpertsVf(scratch.data(),out.data(),world,b,n,width);
                }
                for(uint32_t e=0;e<local;++e)assert(out[e]==expected[e]);
                for(uint32_t i=0;i<8;++i)assert(out[local+i]==-123);
            }
        }
    }
}
"""
    )
    source, binary = tmp_path / "notify_tiles.cpp", tmp_path / "notify_tiles"
    source.write_text(harness)
    subprocess.run([compiler, "-std=c++17", "-O2", str(source), "-o", str(binary)], check=True, capture_output=True)
    try:
        subprocess.run([str(binary)], check=True, capture_output=True, timeout=60)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise


def test_notify_prefix_publication_and_host_count_packing(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    root = Path(__file__).resolve().parents[2]
    prefix = cpp_functions(
        (root / "csrc/direct/kernels/notify/notify_dispatch_plan.h").read_text(),
        "PrefixAndPublishChannelsVf",
    )
    publish = cpp_functions(
        (root / "csrc/direct/kernels/notify/notify_dispatch.cpp").read_text(), "PackNotifyHostCountsVf"
    )
    harness = (
        r"""
#include <cassert>
#include <cstdint>
#include <vector>
#define __simt_vf__
#define __launch_bounds__(...)
#define __gm__
#define __ubuf__
struct { uint32_t x; } threadIdx;
void asc_threadfence() {}
"""
        + prefix
        + publish
        + r"""
int main() {
    for (uint32_t world : {2U,4U,8U,64U,128U,256U})
    for (uint32_t channels : {2U,6U,8U,20U,48U,64U}) {
        uint32_t rs=(world+7)/8*8, cs=(channels+7)/8*8;
        std::vector<int32_t> input(rs*channels, -999), out(world*channels+8,-123);
        std::vector<int32_t> padded(world*cs+8,-123);
        for(uint32_t c=0;c<channels;++c)for(uint32_t r=0;r<world;++r)
            input[c*rs+r]=(r==0 ? 0 : (c*13+r*7)%9);
        for(threadIdx.x=0;threadIdx.x<128;++threadIdx.x)
            PrefixAndPublishChannelsVf(input.data(),out.data(),padded.data(),world,rs,channels,cs);
        for(uint32_t r=0;r<world;++r) {
            int32_t expected=0;
            for(uint32_t c=0;c<cs;++c) {
                if(c<channels) {
                    expected+=input[c*rs+r];
                    assert(out[r*channels+c]==expected);
                    assert(padded[r*cs+c]==expected);
                } else assert(padded[r*cs+c]==0);
            }
        }
        for(uint32_t i=0;i<8;++i) {
            assert(out[world*channels+i]==-123);
            assert(padded[world*cs+i]==-123);
        }
    }
    for(uint32_t experts : {1U,3U,64U,129U,256U}) {
        std::vector<int32_t> ranks(16,0), counts(experts,0);
        std::vector<uint32_t> host(experts+2,0);
        for(uint32_t round=0;round<20;++round) {
            for(uint32_t i=0;i<=experts;++i)host[i]=0;
            host[experts+1]=0xdeadbeef;
            ranks[13]=round;
            for(uint32_t i=0;i<experts;++i) counts[i]=i%2 ? round*7 : 0;
            // Exercise the actual UB packer, including a nonzero chunk offset.
            // The kernel publishes this packed snapshot to mapped host via MTE3.
            for(uint32_t offset=0;offset<=experts;offset+=7) {
                uint32_t remaining=experts+1-offset, length=remaining<7?remaining:7;
                for(threadIdx.x=0;threadIdx.x<128;++threadIdx.x)
                    PackNotifyHostCountsVf(ranks.data()+13,counts.data(),host.data()+offset,offset,length);
            }
            assert(host[0]==round+1);
            for(uint32_t i=0;i<experts;++i)assert(host[i+1]==uint32_t(counts[i])+1);
            assert(host[experts+1]==0xdeadbeef);
        }
    }
}
"""
    )
    source, binary = tmp_path / "notify.cpp", tmp_path / "notify"
    source.write_text(harness)
    subprocess.run([compiler, "-std=c++17", "-O2", str(source), "-o", str(binary)], check=True, capture_output=True)
    try:
        subprocess.run([str(binary)], check=True, capture_output=True, timeout=30)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise


@pytest.mark.parametrize("clos_debug", [False, True])
def test_dispatch_channel_bounds_and_metadata_windows(tmp_path, clos_debug):
    """Check both production SIMT indexers at compile time, including padding and short tails."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    root = Path(__file__).resolve().parents[2] / "csrc/direct"
    source = (root / "kernels/dispatch/channel_metadata.h").read_text()
    kernel = cpp_functions(source, "PackPlanMetadataVf", "PackRemoteMetadataVf")
    path = tmp_path / "dispatch_metadata.cpp"
    path.write_text(
        r"""
#include "common/dispatch_channel_metadata.h"
#include "common/platform.h"
#include "common/udma_schedule.h"
#include "kernels/dispatch/dispatch_diagnostics.h"
using namespace ascend_deepep;
using namespace ascend_deepep::udma;
static_assert(SupportsChannelMetadata(512, 8) && SupportsChannelMetadata(512, 128));
static_assert(!SupportsChannelMetadata(513, 8) && !SupportsChannelMetadata(512, 129));
constexpr uint32_t budget512(uint32_t peers, uint32_t channels, bool pingpong) {
    return ChannelMetadataTileBudget(platform::kKernelUbBytes, DispatchMetadataScratchOffset(peers,1,512,channels),
                                     peers, pingpong);
}
static_assert(budget512(64,64,true) == 58768);
static_assert(!ChannelMetadataTileBudget(1024,1025,64,true));
static_assert(!ChannelMetadataTileBudget(1024,0,64,true));
static_assert(!SelectChannelMetadataTile(64,64,128,8,true,budget512(64,64,true)).tokens);
constexpr bool packing512(uint32_t peers) {
    for (uint32_t channels=8; channels<=64; channels+=2)
    for (uint32_t bytes=4; bytes<=8; bytes+=4)
    for (uint32_t slots=1; slots<=2; ++slots)
    for (uint32_t k=8; k<=128; k*=2) {
        const auto budget=budget512(peers,channels,slots==2);
        const auto tile=SelectChannelMetadataTile(0,peers,k,bytes,true,budget);
        if (!tile.tokens || (k==8 && tile.tokens!=128)) return false;
        const auto stride=(16384+8*channels-1)/(8*channels)*8;
        for (uint32_t count=peers-1; count<=peers; ++count) {
            const auto cache=ExtendMetadataPlanCache(tile,count,stride,budget);
            const auto end=DispatchMetadataScratchOffset(peers,1,512,channels) +
                           slots*(ChannelMetadataDescriptorBytes(peers)+cache.input.bytes);
            if (cache.plan_tokens<tile.tokens || cache.plan_tokens%8 || cache.input.index_offset%32 ||
                cache.input.weight_offset%32 || end>platform::kKernelUbBytes) return false;
        }
    }
    return true;
}
static_assert(packing512(16) && packing512(32) && packing512(64));
static_assert(ValidDispatchChannel(0, 0, 0, 0, 0, 0));
static_assert(ValidDispatchChannel(8, 9, 4, 5, 7, 12));
static_assert(!ValidDispatchChannel(8, 9, 4, 6, 7, 13)); // count exceeds short tail
static_assert(!ValidDispatchChannel(8, 9, 4, 3, 0, 12));
static_assert(!ValidDispatchChannel(8, 9, 4, 5, 8, 12));
static_assert(!ValidDispatchChannel(8, 9, 4, 5, UINT32_MAX, 12));
static_assert(!ValidDispatchChannel(8, 8, 4, 5, 0, 12));
static_assert(ValidMetadataSpan(4, 7, 8, 4));
static_assert(!ValidMetadataSpan(4, 7, 8, 3));
static_assert(!ValidMetadataSpan(4, 8, 8, 8));
static_assert(!ValidMetadataSpan(UINT32_MAX, 0, 8, 8));
static_assert(!ValidMetadataSpan(4, UINT32_MAX, 8, 8));
static_assert(DispatchSelfAfterSubmit(0, 8, true));
static_assert(DispatchSelfAfterSubmit(7, 8, true));
static_assert(DispatchSelfAfterSubmit(8, 10, true));
static_assert(!DispatchSelfAfterSubmit(8, 10, false));
static_assert(!DispatchSelfAfterSubmit(3, 8, true));
static_assert(!DispatchSelfAfterSubmit(8, 32, true));
#define __simt_vf__ constexpr
#define __launch_bounds__(...)
#define __gm__
#define __ubuf__
using topk_idx_t = int64_t;
constexpr void asc_threadfence() {}
constexpr uint32_t asc_activemask() { return 1U; }
namespace __asc_simt_vf {
    constexpr void __trap() {}
    template<class... Args> constexpr void printf(const char*, Args...) {}
}
namespace AscendC {
    template<class... Args> constexpr void printf(const char*, Args...) {}
}
constexpr bool check_aiv_reporter() {
    uint32_t reports = 0;
    DEEPEP_TRAP_LOG("id=%u", ++reports);
    return reports == DEEPEP_CLOS_DEBUG;
}
static_assert(check_aiv_reporter());
// Simulate only failing lanes. Logging arguments must be evaluated exactly
// once in diagnostic builds, and never in normal builds.
constexpr bool check_reporter(uint32_t base, uint32_t mask, uint32_t expected) {
    auto asc_activemask = [mask] { return mask; };
    uint32_t reports = 0, reporter = UINT32_MAX;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        if (!(mask & (1U << lane))) continue;
        const struct { uint32_t x; } threadIdx{base + lane};
        DEEPEP_DISPATCH_SIMT_TRAP("count=%u lane=%u", ++reports, reporter = threadIdx.x);
    }
    return DEEPEP_CLOS_DEBUG ? reports == 1 && reporter == expected
                                        : reports == 0 && reporter == UINT32_MAX;
}
static_assert(check_reporter(0, UINT32_MAX, 0));
static_assert(check_reporter(32, (1U << 3) | (1U << 7) | (1U << 18), 35));
static_assert(check_reporter(96, 1U << 31, 127));
struct MetadataLane {
    struct { uint32_t x; } threadIdx;
"""
        + kernel
        + r"""
};
// The extra bound is absent from the regular VF argument list.
#if DEEPEP_CLOS_DEBUG
#define INPUT_WINDOW(begin, count) begin, count
#else
#define INPUT_WINDOW(begin, count) begin
#endif
constexpr bool check(int32_t token, int expected) {
    MetadataLane lane{{0}};
    int32_t plan[] = {token};
    topk_idx_t topk[] = {4, 5};
    float weights[] = {1, 2};
    topk_idx_t local[] = {-2};
    float local_weight[] = {0};
    uint32_t peer[] = {1, 1, 0, 0};
    lane.PackPlanMetadataVf(plan, topk, weights, local, local_weight, nullptr, 1, INPUT_WINDOW(7, 2), 1, 1, 4, 1);
    topk_idx_t packed[] = {-2,-2};
    float packed_weights[] = {0,0};
    lane.PackRemoteMetadataVf(plan, peer, topk, weights, packed, packed_weights, 1, 1, INPUT_WINDOW(7, 2), 1, 4, 1, 0, 1, 1);
    return local[0] == expected && packed[1] == expected &&
           local_weight[0] == (expected < 0 ? 0 : expected + 1) && packed_weights[1] == local_weight[0];
}
static_assert(check(7,0) && check(8,1));
#if DEEPEP_CLOS_DEBUG
// Any read beyond the two loaded tokens fails constant evaluation.
static_assert(check(-1,-2) && check(6,-2) && check(9,-2));
#endif

// One lane owns one TopK8 slot. Only slot zero writes the source token.
constexpr bool check_topk8_lane(uint32_t slot) {
    MetadataLane lane{{8 + slot}};
    int32_t plan[] = {-1, 7, 8}, src[] = {-1, -1};
    uint32_t peer[] = {1, 2, 0, 1};
    topk_idx_t input[] = {0, 4, 5, -1, 7, 8, 6, 3, 4, 5, 6, 7, -1, 0, 8, 9};
    topk_idx_t out[16]{}, remote[32]{};
    for (auto& value : out) value = -2;
    for (auto& value : remote) value = -2;
    lane.PackPlanMetadataVf(plan+1, input, nullptr, out, nullptr, src, 2, INPUT_WINDOW(7, 2), 8, 1, 4, 0);
    lane.PackRemoteMetadataVf(plan, peer, input, nullptr, remote, nullptr, 1, 3, INPUT_WINDOW(7, 2), 8, 4, 1, 0, 2, 0);
    for (uint32_t i = 0; i < 16; ++i) {
        const auto expected = i != 8+slot ? -2 : slot < 4 ? int32_t(slot) : -1;
        if (out[i] != expected || remote[16+i] != expected || remote[i] != -2) return false;
    }
    return src[0] == -1 && src[1] == (slot == 0 ? 8 : -1);
}
static_assert(check_topk8_lane(0) && check_topk8_lane(1) && check_topk8_lane(7));

// Last peer and last row of the last channel, with empty preceding peers.
// K=2 hits rank 511 and rank 255, which must not alias via an 8-bit rank.
template<uint32_t peers> constexpr bool check_last_peer() {
    constexpr unsigned last=(512*2*8-1)*2;
    uint32_t descriptors[peers*4]{};
    descriptors[peers*4-4]=511;
    descriptors[peers*4-3]=1;
    descriptors[peers*4-2]=7;
    descriptors[peers*4-1]=7;
    int32_t plans[peers*8]{};
    plans[peers*8-1]=15;
    topk_idx_t input[]={1023,511}, out[last+3]{};
    float weights[]={0.5f,0.25f}, packed[last+3]{};
    for (uint32_t lane=0; lane<2; ++lane)
        MetadataLane{{lane}}.PackRemoteMetadataVf(plans,descriptors,input,weights,out,packed,
            peers,8,INPUT_WINDOW(15,1),2,2,2,1,8,1);
    return out[last]==1 && out[last+1]==-1 && packed[last]==0.5f && packed[last+1]==0 &&
           out[last-1]==0 && out[last+2]==0;
}
static_assert(check_last_peer<64>() && check_last_peer<63>());

// Both tokens are in bounds. Only debug builds reject duplicate or reversed rows.
constexpr bool check_plan_order(int32_t first, int32_t second) {
    MetadataLane lane{{1}};
    int32_t plan[] = {first, second};
    uint32_t peer[] = {0, 2, 0, 0};
    topk_idx_t input[] = {2, 3}, out[] = {-2, -2}, remote[] = {-2, -2};
    lane.PackPlanMetadataVf(plan, input, nullptr, out, nullptr, nullptr, 2, INPUT_WINDOW(7, 2), 1, 0, 4, 0);
    lane.PackRemoteMetadataVf(plan, peer, input, nullptr, remote, nullptr, 1, 2, INPUT_WINDOW(7, 2), 1, 4, 1, 0, 2, 0);
    const auto expected = DEEPEP_CLOS_DEBUG && first >= second ? -2 : input[second-7];
    return out[1] == expected && remote[1] == expected;
}
static_assert(check_plan_order(7,8) && check_plan_order(8,8) && check_plan_order(8,7));

// Run all lanes with a nonzero cache cursor, an empty peer and a short tail.
template<uint32_t K, uint32_t rows = 33>
constexpr bool check_rows(bool weighted, int32_t last_token = 6 + 2 * rows) {
    constexpr uint32_t inputs = 2 * rows, stride = rows + 7, base = 3 * stride + 2;
    int32_t plan[rows+1]{}, src[rows]{};
    uint32_t descriptors[] = {1, rows, 2, 1, 0, 0, 0, 0};
    topk_idx_t indices[inputs*K]{}, local[rows*K]{}, remote[(base+rows+1)*K]{};
    float weights[inputs*K]{}, local_w[rows*K]{}, remote_w[(base+rows+1)*K]{};
    for (uint32_t i = 0; i < inputs*K; ++i) {
        indices[i] = int32_t(i % 10) - 1;
        weights[i] = float(i + 1);
    }
    for (uint32_t i = 0; i < rows; ++i) plan[1+i] = 8 + 2*i;
    plan[rows] = last_token;
    for (auto& value : local) value = -2;
    for (auto& value : remote) value = -2;
    for (uint32_t t = 0; t < 128; ++t) {
        MetadataLane lane{{t}};
        lane.PackPlanMetadataVf(plan+1, indices, weighted ? weights : nullptr, local,
            weighted ? local_w : nullptr, src, rows, INPUT_WINDOW(7, inputs), K, 1, 4, weighted);
        lane.PackRemoteMetadataVf(plan, descriptors, indices, weighted ? weights : nullptr, remote,
            weighted ? remote_w : nullptr, 2, rows+1, INPUT_WINDOW(7, inputs), K, 4, 2, 1, stride, weighted);
    }
    for (uint32_t row = 0; row < rows; ++row) {
        const bool bad = row + 1 == rows && last_token != int32_t(6 + inputs);
        if (src[row] != (bad ? 0 : plan[1+row])) return false;
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t i = row*K + k, j = (2*row+1)*K + k;
            const bool valid = indices[j] >= 4 && indices[j] < 8;
            const int64_t id = bad ? -2 : valid ? indices[j] - 4 : -1;
            const float w = !bad && weighted && valid ? weights[j] : 0;
            if (local[i] != id || remote[base*K+i] != id ||
                local_w[i] != w || remote_w[base*K+i] != w) return false;
        }
    }
    return remote[base*K-1] == -2 && remote[(base+rows)*K] == -2;
}
static_assert(check_rows<8>(true) && check_rows<8>(false));
static_assert(check_rows<8, 1>(true) && check_rows<8, 128>(false));
static_assert(check_rows<8, 129>(true));
#if DEEPEP_CLOS_DEBUG
static_assert(check_rows<8>(true, -1) && check_rows<8>(false, 73) && check_rows<8, 129>(true, 265));
#endif
static_assert(check_rows<5>(true) && check_rows<6>(false) && check_rows<10>(true) && check_rows<16>(true));
"""
    )
    flags = ["-DASCEND_DEEPEP_ARCH=3510", f"-DDEEPEP_CLOS_DEBUG={int(clos_debug)}"]
    subprocess.run(
        [compiler, *flags, "-std=c++17", "-c", "-I", str(root), str(path), "-o", str(tmp_path / "metadata.o")],
        check=True,
        timeout=60,
    )


@pytest.mark.parametrize("clos_debug", [False, True])
def test_peer_scale_pack_preserves_bits_strides_and_empty_channels(tmp_path, clos_debug):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("a C++17 compiler is required")
    root = Path(__file__).resolve().parents[2]
    source = (root / "csrc/direct/kernels/dispatch/dispatch_scale_pack.h").read_text()
    kernel = cpp_functions(source, "GatherDispatchScaleRows", "CopyDispatchSelfScalesVf", "PackDispatchPeerScalesVf")
    harness = (
        r"""
#include <cassert>
#include <cstdint>
#include <vector>
#include "kernels/dispatch/dispatch_diagnostics.h"
#define __simt_callee__
#define __simt_vf__
#define __launch_bounds__(...)
#define __gm__
struct { uint32_t x; } threadIdx;
constexpr uint32_t kDispatchScalePackThreads = 128;
void asc_threadfence() {}
uint32_t mask_reads = 0, reports = 0;
uint32_t asc_activemask() { ++mask_reads; return 1U; }
namespace __asc_simt_vf {
    bool trapped = false;
    void __trap() { trapped = true; }
    template<class... Args> void printf(const char*, Args...) { ++reports; }
}
"""
        + kernel
        + r"""
int main() {
    for (uint32_t tokens : {0U, 1U, 37U, 257U})
    for (uint32_t channels : {2U, 8U, 32U})
    for (uint32_t workers : {1U, 3U, 48U})
    for (uint32_t layout : {0U, 1U, 2U, 3U, 4U}) {
        mask_reads = reports = 0;
        const uint32_t world = 8, rank = 3, scales = 56;
        const uint32_t chunk = (tokens + channels - 1) / channels;
        const uint32_t stride = (chunk + 7) / 8 * 8;
        const uint64_t ts = layout == 1 ? 1 : layout == 2 ? 0 : layout == 4 ? scales : scales + 3;
        const uint64_t ss = layout == 1 ? tokens + 5 : layout == 3 ? 0 : 1;
        std::vector<uint32_t> input((uint64_t(tokens) + 1) * ts + scales * ss, 0);
        const uint32_t untouched = 0xdeadbeefU;
        std::vector<uint32_t> output(uint64_t(world) * tokens * scales, untouched);
        std::vector<uint32_t> self_output((tokens + 2) * scales, untouched);
        std::vector<int32_t> plan(world * channels * stride, -1), prefix(world * channels, 0);
        for (uint32_t p = 0; p < world; ++p) {
            uint32_t total = 0;
            for (uint32_t ch = 0; ch < channels; ++ch) {
                uint32_t count = 0;
                for (uint32_t t = ch * chunk; t < tokens && t < (ch + 1) * chunk; ++t)
                    if (p != 0 && (t + p) % 3 != 0) {
                        plan[(p * channels + ch) * stride + count++] = t;
                        ++total;
                    }
                prefix[p * channels + ch] = total;
            }
        }
        // Reuse the same plan and outputs with different input bits. Exercise
        // both the helper partition and the peer/channel sender partition.
        for (bool sender_owned : {false, true}) {
            for (uint32_t t = 0; t < tokens; ++t)
                for (uint32_t c = 0; c < scales; ++c)
                    input[t * ts + c * ss] = (sender_owned ? 0x80000000U : 0x7f800001U) ^ (t * 131U + c * 65537U);
            auto pack = [&](uint32_t first, uint32_t end, uint32_t step) {
                for (threadIdx.x = 0; threadIdx.x < kDispatchScalePackThreads; ++threadIdx.x)
                    PackDispatchPeerScalesVf(input.data(), output.data(), plan.data(), prefix.data(),
                        rank, channels, stride, tokens, scales, ts, ss, first, end, step);
            };
            for (uint32_t worker = 0; worker < workers; ++worker) {
                if (sender_owned) {
                    for (uint32_t p = 0; p < world; ++p)
                        if (p != rank) pack(p * channels + worker, (p + 1) * channels, workers);
                } else {
                    pack(worker, world * channels, workers);
                }
            }
            for (uint32_t ch = 0; ch < channels; ++ch) {
                const uint32_t task = rank * channels + ch;
                const uint32_t begin = ch ? prefix[task - 1] : 0, count = prefix[task] - begin;
                if (!count) continue;
                for (threadIdx.x = 0; threadIdx.x < kDispatchScalePackThreads; ++threadIdx.x)
                    CopyDispatchSelfScalesVf(input.data(), self_output.data() + (1 + begin) * scales,
                        plan.data() + task * stride, count, tokens, scales, ts, ss);
            }
            for (uint32_t p = 0; p < world; ++p) {
                uint32_t row = 0;
                if (p != rank && p != 0)
                    for (uint32_t t = 0; t < tokens; ++t)
                        if ((t + p) % 3 != 0) {
                            for (uint32_t c = 0; c < scales; ++c)
                                assert(output[(uint64_t(p) * tokens + row) * scales + c] ==
                                       input[t * ts + c * ss]);
                            ++row;
                        }
                for (; row < tokens; ++row)
                    for (uint32_t c = 0; c < scales; ++c)
                        assert(output[(uint64_t(p) * tokens + row) * scales + c] == untouched);
            }
            uint32_t self_row = 1;
            for (uint32_t t = 0; t < tokens; ++t)
                if ((t + rank) % 3 != 0) {
                    for (uint32_t c = 0; c < scales; ++c)
                        assert(self_output[self_row * scales + c] == input[t * ts + c * ss]);
                    ++self_row;
                }
            assert(!__asc_simt_vf::trapped && !mask_reads && !reports);
            for (uint32_t c = 0; c < scales; ++c) assert(self_output[c] == untouched);
            for (uint32_t i = self_row * scales; i < self_output.size(); ++i) assert(self_output[i] == untouched);
        }
        // A producer must reject corrupt routing before reading beyond input.
        if (tokens) {
            // The CPU trap stub returns. Isolate one task so the modified
            // prefix cannot inject a second failure in the next channel.
            constexpr uint32_t logging = DEEPEP_CLOS_DEBUG;
            prefix[channels] = 1;
            plan[channels * stride] = tokens;
            threadIdx.x = 0;
            PackDispatchPeerScalesVf(input.data(), output.data(), plan.data(), prefix.data(),
                rank, channels, stride, tokens, scales, ts, ss, channels, channels + 1, 1);
            assert(__asc_simt_vf::trapped && mask_reads == logging && reports == logging);
            __asc_simt_vf::trapped = false;
            prefix[channels] = tokens + 1;
            PackDispatchPeerScalesVf(input.data(), output.data(), plan.data(), prefix.data(),
                rank, channels, stride, tokens, scales, ts, ss, channels, channels + 1, 1);
            assert(__asc_simt_vf::trapped && mask_reads == 2 * logging && reports == 2 * logging);
            __asc_simt_vf::trapped = false;
        }
    }
    // The logical span exceeds the plan stride. Back both rows with storage
    // so the normal build can execute this fixture without an invalid read.
    uint32_t src[] = {17, 19}, dst[4]{};
    int32_t indices[] = {0, 1, 0}, ends[] = {0, 2};
    threadIdx.x = 0;
    PackDispatchPeerScalesVf(src, dst, indices, ends, 0, 1, 1, 2, 1, 1, 1, 1, 2, 1);
    assert(__asc_simt_vf::trapped == bool(DEEPEP_CLOS_DEBUG));
    assert(dst[2] == (DEEPEP_CLOS_DEBUG ? 0U : 19U));
}
"""
    )
    path = tmp_path / "scale_pack.cpp"
    executable = tmp_path / "scale_pack"
    path.write_text(harness)
    flags = ["-DDEEPEP_CLOS_DEBUG=1"] if clos_debug else []
    subprocess.run(
        [compiler, *flags, "-std=c++17", "-O2", "-I", str(root / "csrc/direct"), str(path), "-o", str(executable)],
        check=True,
        timeout=60,
    )
    try:
        subprocess.run([str(executable)], check=True, timeout=30)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise
