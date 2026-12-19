"""Check the actual compact Notify, WQE and Reduce arithmetic without an NPU."""

from pathlib import Path
import shutil
import subprocess

import pytest

from tests.utils.cpp import cpp_functions


DIRECT = Path(__file__).resolve().parents[2] / "csrc/direct"


def test_compact_combine_workspace(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("needs a C++17 compiler")
    source = (DIRECT / "ops/combine.cpp").read_text(encoding="utf-8")
    layout = source[source.index("struct CombineWorkspaceLayout {") : source.index("int64_t AlignUpInt64(")]
    program = tmp_path / "layout.cpp"
    program.write_text(
        r"""
#include <cstdint>
#include <limits>
#define TORCH_CHECK(cond, ...) do { if (!(cond)) return {}; } while (0)
constexpr int64_t kCombineWorkspaceBaseAlignment = 512, kCombineAlignmentBytes = 32;
"""
        + layout
        + "".join(
            "constexpr " + cpp_functions(source, name)
            for name in ("AlignUpInt64", "CheckedMulInt64", "MakeCombineWorkspaceLayout")
        )
        + r"""
constexpr int64_t base = 3LL << 20;
constexpr auto weighted = MakeCombineWorkspaceLayout(base, 8, 16384, 14336, 32, true, 1800LL<<20);
constexpr auto bare = MakeCombineWorkspaceLayout(base, 8, 16384, 14336, 0, true, 1800LL<<20);
static_assert(weighted.token_capacity == 16384 && weighted.total_bytes == (1796LL<<20));
static_assert(weighted.topk_weights_buffer_offset == base + (1792LL<<20));
static_assert(weighted.end_offset == base + (1796LL<<20) && bare.end_offset == weighted.topk_weights_buffer_offset);
constexpr auto padded = MakeCombineWorkspaceLayout(512, 3, 17, 130, 12, true, 16384);
static_assert(padded.topk_weights_buffer_offset == 512 + 3*17*160 && padded.end_offset == 512 + 3*17*192);
constexpr auto fixed = MakeCombineWorkspaceLayout(base, 512, 16384, 14336, 32, true, 120LL<<30);
static_assert(fixed.total_bytes == (114944LL<<20));
""",
        encoding="utf-8",
    )
    subprocess.run([compiler, "-std=c++17", "-fsyntax-only", program], check=True, timeout=60)


def test_compact_combine_addresses(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("needs a C++17 compiler")

    def extract(path, name):
        return cpp_functions((DIRECT / path).read_text(encoding="utf-8"), name)

    program = tmp_path / "return_plan.cpp"
    program.write_text(
        r"""
#include "common/types.h"
#define __gm__
#define __ubuf__
#define __aicore__ constexpr
#define __simt_vf__ constexpr
#define __simt_callee__ constexpr
#define __launch_bounds__(n)
constexpr void asc_threadfence() {}
void trap();
namespace __asc_simt_vf { void __trap(); }
namespace AscendC {
template<class T> struct LocalTensor {
    const T* values;
    constexpr T GetValue(uint32_t i) const { return values[i]; }
};
}

// Replay each warp twice. The first pass records broadcasts and ballot
// masks. The second uses the completed masks, including higher lanes.
// Up-shuffles depend only on preceding lanes within the same pass.
struct Warp {
    struct { uint32_t x; } threadIdx{};
    uint32_t step = 0, vote = 0;
    // EP512 / 8 AIV / 4 warps, with 10 up-shuffles and a broadcast per peer.
    uint32_t values[16 * 11][32]{}, masks[3]{};
    constexpr void start(uint32_t thread) { threadIdx.x = thread; step = vote = 0; }
    constexpr uint32_t asc_shfl(uint32_t v, uint32_t src, uint32_t width) {
        auto& lanes = values[step++];
        lanes[threadIdx.x % width] = v;
        return lanes[src];
    }
    constexpr uint32_t asc_shfl_up(uint32_t v, uint32_t delta, uint32_t width) {
        const auto lane = threadIdx.x % width;
        return asc_shfl(v, lane < delta ? lane : lane - delta, width);
    }
    constexpr uint32_t asc_ballot(bool yes) {
        auto& mask = masks[vote++];
        if (yes) mask |= 1U << threadIdx.x;
        return mask;
    }
"""
        + extract("kernels/common/v2_handle.h", "BuildCombinePlan")
        + extract("kernels/common/v2_handle.h", "DispatchHandleCountsVf")
        + extract("kernels/combine/udma_combine_sender.h", "BuildCombineWqesCoalesced")
        + "};\n"
        + extract("kernels/combine/combine_udma.cpp", "DenseReturnSlot")
        + r"""
constexpr void plan_core(const int32_t* rp, const int32_t* counts, const int32_t* ends, int32_t* plan,
                         unsigned rank, unsigned p, unsigned stride, unsigned n, unsigned core, unsigned cores,
                         int32_t* ranks, int32_t* experts) {
    constexpr int32_t expert_counts[] = {3, 0, 5};
    for (unsigned w = 0; w < 4; ++w) {
        Warp warp{};
        for (unsigned pass = 0; pass < 2; ++pass) {
            for (unsigned lane = 0; lane < 32; ++lane) {
                warp.start(32*w+lane);
                warp.DispatchHandleCountsVf(rp, expert_counts, ranks, experts, rank, p, 3, 4,
                                           counts, ends, plan, p, stride, n, core, cores);
            }
        }
    }
}

// Token scheduling and MTE still produce the ordinary handle without a plan.
constexpr bool counts_only() {
    int32_t rp[4]{1, 2, 3, 5}, ranks[2]{}, counts[1]{2}, experts[1]{};
    Warp warp{};
    for (unsigned lane = 0; lane < 128; ++lane) {
        warp.start(lane);
        warp.DispatchHandleCountsVf(rp, counts, ranks, experts, 1, 2, 1, 4,
                                    nullptr, nullptr, nullptr, 0, 8, 32, 0, 1);
    }
    return ranks[0] == 2 && ranks[1] == 5 && experts[0] == 4;
}
static_assert(counts_only());

// Include empty sources, self hits, duplicate destinations and sparse tails.
constexpr bool hit(unsigned s, unsigned t, unsigned d, unsigned p) {
    return s != 1 && t % 7 && ((t + s) % p == d || (t / 3 + s) % p == d);
}
template<unsigned P, unsigned N, unsigned T>
constexpr bool verify(unsigned rank) {
    constexpr unsigned stride = (P + 7) / 8 * 8, width = (T + N - 1) / N;
    int32_t rp[P*P]{}, local[P]{}, ends[P*N]{}, plan[stride + P*N]{}, tx[P]{};
    for (unsigned s = 0; s < P; ++s) {
        for (unsigned d = 0; d < P; ++d) {
            int32_t count = 0;
            for (unsigned t = 0; t < T; ++t) {
                if (!hit(s, t, d, P)) continue;
                ++count;
                if (s == rank) ++ends[d*N + t/width];
            }
            if (s == rank) local[d] = count;
            if (d < rank) tx[s] += count;
            rp[s*P+d] = count + (s ? rp[(s-1)*P+d] : 0);
        }
    }
    for (unsigned d = 0; d < P; ++d)
        for (unsigned c = 1; c < N; ++c) ends[d*N+c] += ends[d*N+c-1];
    for (auto& v : plan) v = -1;
    constexpr unsigned workers = stride / 8 < N ? stride / 8 : N;
    int32_t ranks[P]{}, experts[3]{};
    for (unsigned core = 0; core < workers; ++core)
        plan_core(rp, local, ends, plan, rank, P, stride, N, core, workers, ranks, experts);
    if (experts[0] != 4 || experts[1] != 4 || experts[2] != 12) return false;
    for (unsigned s = 0; s < P; ++s)
        if (ranks[s] != rp[s*P+rank]) return false;
    ascend_deepep::CombineTilingData td{};
    td.num_tokens = T;
    td.num_channels = N;
    td.token_capacity = T + 2;
    // Reduce only needs the absolute starts, irrespective of the WQE limit.
    AscendC::LocalTensor<int32_t> starts{plan + stride};
    unsigned slot = 0;
    for (unsigned d = 0; d < P; ++d) {
        if (tx[d] != plan[d]) return false;
        for (unsigned c = 0; c < N; ++c) {
            if (starts.GetValue(d*N+c) != int32_t(slot)) return false;
            unsigned ordinal = 0;
            for (unsigned t = c*width; t < T && t < (c+1)*width; ++t) {
                if (!hit(rank, t, d, P)) continue;
                if (DenseReturnSlot(td, starts, d, t, ordinal++) != slot++) return false;
            }
        }
    }
    return slot <= 2*T;
}
static_assert(verify<2, 8, 13>(0) && verify<2, 8, 13>(1));
static_assert(verify<4, 8, 13>(0) && verify<4, 8, 13>(1) && verify<4, 8, 13>(3));
static_assert(verify<8, 32, 27>(7));
static_assert(verify<13, 10, 31>(9));
static_assert(verify<37, 64, 11>(36));
static_assert(verify<65, 8, 5>(64)); // Last owner wraps to the first AIV.

// Exercise the last AIV of Notify at real EP sizes. Each source
// sends 1, 1 + (source % 2), 1 tokens to three destinations. Only the
// first two counts belong to the last destination's exclusive TX base.
template<unsigned P, unsigned N, unsigned Cores = 32, bool V1 = false>
constexpr bool last_owner() {
    int32_t rp[P*P]{}, local[P]{}, ends[P*N]{}, plan[P + P*N]{};
    for (unsigned s = 0; s < P; ++s) {
        rp[s*P] = s + 1;
        rp[s*P + P-2] = s + 1 + (s+1)/2;
        rp[s*P + P-1] = s + 1;
    }
    local[0] = 1;
    local[P-2] = 2;
    local[P-1] = 1;
    for (unsigned c = 0; c < N; ++c) {
        ends[c] = 1;
        ends[(P-2)*N + c] = 1 + (c == N-1);
        ends[(P-1)*N + c] = c == N-1;
    }
    int32_t ranks[P]{};
    plan_core(rp, local, ends, plan, P-1, P, P, N, Cores-1, Cores, V1 ? nullptr : ranks, nullptr);
    for (unsigned i = (Cores-1)*8; i < P; i += Cores*8)
        for (unsigned peer = i; peer < i+8; ++peer)
            if (plan[peer] != int32_t(2 + peer%2)) return false;
    ascend_deepep::CombineTilingData td{};
    td.num_tokens = td.num_channels = N;
    AscendC::LocalTensor<int32_t> starts{plan + P};
    return DenseReturnSlot(td, starts, P-2, 0, 0) == 1 &&
           DenseReturnSlot(td, starts, P-2, N-1, 0) == 2 && starts.GetValue(P*N-1) == 3;
}
static_assert(last_owner<256, 32>());
static_assert(last_owner<512, 8, 8>());
static_assert(last_owner<512, 16, 16>());
static_assert(last_owner<512, 32, 32>());
static_assert(last_owner<512, 64>());
// V1 Notify produces exactly the same offsets without exporting V2 prefixes.
static_assert(last_owner<256, 16, 16, true>());
static_assert(last_owner<512, 8, 8, true>());
static_assert(last_owner<512, 32, 32, true>());

// One batch mixes two peers and starts partway through the first peer's
// interval. The second segment starts beyond the original token capacity.
constexpr bool wqes(unsigned limit, unsigned bytes, unsigned stride) {
    uint64_t headers[32]{}, bases[2]{1000,2000}, out[32*8]{};
    uint64_t spans[]{2, 5 | (3ULL<<32), 0, 0, 9, 12 | (2ULL<<32), 1, 3};
    uint32_t count = 0;
    Warp warp{};
    for (unsigned pass = 0; pass < 2; ++pass)
        for (unsigned lane = 0; lane < 32; ++lane) {
            warp.start(lane);
            warp.BuildCombineWqesCoalesced(out, spans, headers, bases, &count,
                4000, 512, bytes, stride, 11, 2, 5, limit);
        }
    unsigned n = 0;
    for (unsigned i = 0; i < 5;) {
        const unsigned peer = i >= 3, slot = peer ? i + 6 : i + 2, row = peer ? i + 9 : i + 5;
        unsigned rows = 1;
        while (stride == bytes && rows < limit && (rows + 1) * bytes <= 65536 &&
               i + rows < (peer ? 5U : 3U)) ++rows;
        if (out[8*n+5] != bases[peer] + 512 + slot*stride ||
            out[8*n+6] != rows*bytes || out[8*n+7] != 4000 + row*bytes) return false;
        ++n;
        i += rows;
    }
    return count == n;
}
static_assert(wqes(1, 14336, 14336) && wqes(2, 14336, 14336) && wqes(4, 14336, 14336));
static_assert(wqes(1, 130, 160) && wqes(4, 32768, 32768));
""",
        encoding="utf-8",
    )
    subprocess.run([compiler, "-std=c++17", "-fsyntax-only", "-I", DIRECT, program], check=True, timeout=60)
