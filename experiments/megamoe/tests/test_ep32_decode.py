"""Exercise EP32 specialization and compact scale windows without an NPU runtime."""

from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("timer", [False, True])
def test_ep32_decode(tmp_path, timer):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires g++")
    # Compile the production source generator with a recording launch backend.
    jit = (ROOT / "csrc/jit/mega_moe_jit.cpp").read_text()
    runs = (ROOT / "csrc/kernels/mega_moe_ep32/stage/mega_moe_combine_vf.hpp").read_text()
    assert runs.count("uint32_t TakeSlotRun(") == 1
    source = r"""
#include <array>
#include <cassert>
#include <cstring>
#include <utility>
#include "csrc/jit/mega_moe_jit.hpp"
#define __aicore__
#define DEEPEP_EP32_N256
#include "kernels/mega_moe/catlass_gmm/a8w4_k_plan.hpp"

"""
    source += runs[runs.index("__aicore__ inline uint32_t TakeSlotRun"):runs.index("constexpr AscendC::Reg::CastTrait")]
    source += r"""
namespace deepep::megamoe {
struct MteLaunchArgs { const unsigned char* tiling; };
void EnsureMegaJit() {}
std::string code;
int CompiledKernel(std::string, std::string src, bool, bool, bool) { code = src; return 0; }
void LaunchMte(int, unsigned, unsigned, void*, const MteLaunchArgs&, std::array<uint64_t,46>) {}
"""
    source += jit[jit.index("std::string MteParameters"):jit.index("// Fixed plan capacity")]
    source += jit[jit.index("std::string launch_ep32_jit"):jit.index("void launch_mega_moe_urma_jit")]
    source += r"""
}
using namespace deepep::megamoe;
using namespace deepep::megamoe_ep32;

template<unsigned K> void check_supply() {
    unsigned next = 0, loaded = 0;
    MegaMoeImpl::GmmKernel::CompactL1::Supply<K>(
        [&](unsigned i, bool refresh, bool prefetch) {
            assert(i == next && i < loaded && refresh == (i % 10 == 0));
            assert(prefetch == (i + 2 < K));
            ++next;
        },
        [&](unsigned begin, unsigned count) {
            assert(begin == next && begin == loaded && count && count <= 10);
            loaded += count;
        });
    assert(next == K && loaded == K);
    if constexpr (K > 1) check_supply<K-1>();
}

int main() {
    check_supply<32>();
    for (unsigned mask = 0; mask < 256; ++mask) for (unsigned limit : {2U, 6U, 32U}) {
        for (unsigned bits : {mask, mask << 24, mask * 0x01010101U}) {
            while (bits) {
                unsigned before = bits, start, k = 0;
                while (!(before & (1U << k))) ++k;
                unsigned n = TakeSlotRun(bits, start, limit);
                assert(start == k && n && n <= limit && n <= 32 - k);
                for (unsigned j = 0; j < n; ++j) before ^= 1U << (k + j);
                assert(before == bits && (n == limit || k+n == 32 || !(bits & (1U << (k+n)))));
            }
        }
    }
    static_assert(UseNativePlan(true, 0, false) && !UseNativePlan(true, 1, false));
    unsigned char data[368]{};
    auto has = [](const char* s) { return code.find(s) != std::string::npos; };
    Ep32Geometry shapes[] = {{13,6,5120,2304,1}, {12,3,5120,2304,1}, {1,1,1024,256,0},
                             {8,4,4096,1664,2}, {128,32,8192,4096,8}, {4,3,1088,384,1},
                             {13,6,2304,2304,1}};
    for (auto s : shapes) for (bool tiled : {false,true}) for (bool fp8 : {false,true}) {
        if (tiled && s.h % 256) continue;
        s.fp8 = fp8;
        std::string generic;
        for (unsigned b = 1; b <= 256; ++b) {
            bool fixed = fp8 && b == 96 && s.experts == 13 && s.h == 5120;
            bool direct = fixed && tiled;
#ifdef DEEPEP_MEGAMOE_TIMER
            direct = false;
#endif
            s.plan = SelectDecode(true, fp8, tiled,
                b == FixedBatch(s.experts, s.topk, s.h, s.intermediate, s.shared));
            auto name = launch_ep32_jit(28, 248*1024, nullptr, {data}, true, true, tiled, true, s);
            assert(s.plan.fixedBatch == fixed && s.plan.fixedLayout == direct);
            assert(has("direct96/entry.hpp") == direct && has("EP32_BS96") == fixed);
            assert(has("EP32_N256") == tiled && has("EP32_FLEX") == (tiled && !direct));
            assert(has("EP32_BF16_INPUT") == !fp8 && has("EP32_ACCUMULATE"));
            assert(has("EP32_STORE12") == tiled);
            assert(name.find("_i64_acc") != std::string::npos && has("SK_BIND("));
            if (b == 1) generic = code;
            assert((code != generic) == fixed);
        }
        s.plan = SelectDecode(false, fp8, tiled, true);
        launch_ep32_jit(28, 248*1024, nullptr, {data}, true, false, tiled, false, s);
        assert(!has("EP32_NATIVE") && !has("direct96/entry.hpp") && !has("EP32_ACCUMULATE"));
    }
}
"""
    exe = tmp_path / "decode"
    flags = ["-DDEEPEP_EP32_VEC3510", "-DDEEPEP_EP32_STORE12"]
    if timer:
        flags.append("-DDEEPEP_MEGAMOE_TIMER")
    subprocess.run([compiler, "-std=c++17", "-I.", "-Icsrc", *flags, "-x", "c++", "-", "-o", exe],
                   cwd=ROOT, input=source, text=True, check=True)
    subprocess.run([exe], check=True)


@pytest.mark.parametrize("k", [256, 384, 1664, 2304, 4096, 5120, 8192])
def test_n256_scale_roundtrip(k):
    import numpy as np
    from deep_ep_experimental.megamoe.weights import _encode_scales

    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(k)
    # Two physical N tiles. Each projection chooses its own exponent width.
    original = [rng.integers(100, 100 + 2**bits if bits < 8 else 254, (1, 512, k // 64, 2), dtype=np.uint8)
                for bits in (2, 4, 8)]
    slots = [torch.from_numpy(a.copy()) for a in original]
    _encode_scales(slots)
    for bits, slot, expected in zip((2, 4, 8), slots, original):
        if k % 256:
            np.testing.assert_array_equal(slot.numpy(), expected)
            continue
        raw = slot.numpy().ravel()
        base = 0
        if bits < 8:
            assert raw[:4].tolist() == [100, int(bits == 2), 255, 1]
            base = raw[0]
            raw = raw[32:32 + raw.size // 2]
        restored = []
        start = 0
        for offset in range(0, k, 512):
            pairs = min(k - offset, 512) // 64
            count = pairs * 64 * bits
            data = raw.reshape(2, -1)[:, start:start + count]
            shifts = np.arange(0, 8, bits, dtype=np.uint8)
            values = ((data[..., None] >> shifts) & ((1 << bits) - 1)) + base
            restored.append(values.reshape(2, 16, pairs, 16, 2).transpose(0, 1, 3, 2, 4))
            start += pairs * (512 if bits == 8 else 256)
        np.testing.assert_array_equal(np.concatenate(restored, axis=3).reshape(expected.shape), expected)
