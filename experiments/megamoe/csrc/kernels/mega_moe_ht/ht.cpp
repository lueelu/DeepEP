// Native MXFP4 high-throughput path for EP8. Inputs live in the DeepEP MTE session.
#include "launch.hpp"
#if defined(__NPU_DEVICE__)
#define DEEPEP_HT_NATIVE_A4 1
#define DEEPEP_HT_COMBINE_URMA 0
#include "mega_moe.hpp"

template <class T>
__aicore__ __forceinline__ __gm__ T* ht_ptr(uint64_t address)
{
    return __builtin_bit_cast(__gm__ T*, address);
}
#endif

template <bool Timer>
__global__ __mix__(1, 2) void mega_moe_ht_a4_kernel(HtA4Args a)
{
#if defined(__NPU_DEVICE__)
    using namespace deepep_ht::mega_moe;
    const layout::Weights weights{
        {ht_ptr<uint8_t>(a.w1), ht_ptr<int16_t>(a.sf1)},
        {ht_ptr<uint8_t>(a.w2), ht_ptr<int16_t>(a.sf2)},
        {ht_ptr<uint8_t>(a.sw1), ht_ptr<int16_t>(a.ssf1)},
        {ht_ptr<uint8_t>(a.sw2), ht_ptr<int16_t>(a.ssf2)}};
    const layout::SymBuffer peers{static_cast<int64_t>(a.base), a.rank, ht_ptr<int64_t>(a.offsets)};
    run_mte<8, 384, 1, 1024, 6, 5120, 2304, false, 436, bfloat16_t, false, Timer, 0, false, 6, 1024, 5120>(
        ht_ptr<bfloat16_t>(a.output), ht_ptr<int32_t>(a.counts), weights, a.bs, a.clamp, peers,
        nullptr, 0.0f, ht_ptr<int64_t>(a.timer));
#endif
}

extern "C" void deepep_launch_ht_a4(void* stream, const HtA4Args& a)
{
    if (a.timer) {
        mega_moe_ht_a4_kernel<true><<<32, 0, stream>>>(a);
    } else {
        mega_moe_ht_a4_kernel<false><<<32, 0, stream>>>(a);
    }
}
