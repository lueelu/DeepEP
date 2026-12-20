// A8W4 LL for EP64. Keep the Hcomm headers out of the EP8 MTE translation unit.
#include "launch.hpp"

#if defined(__NPU_DEVICE__)
#define DEEPEP_HT_NATIVE_A4 0
#define DEEPEP_HT_COMBINE_URMA 1
#include "mega_moe.hpp"

template <class T>
__aicore__ __forceinline__ __gm__ T* ll_ptr(uint64_t address)
{
    return __builtin_bit_cast(__gm__ T*, address);
}
#endif

template <uint32_t Experts, bool Timer, bool InterleaveNZ>
__global__ __mix__(1, 2) void mega_moe_ll_a8_kernel(HtA4Args a, uint64_t channels, uint64_t rows)
{
#if defined(__NPU_DEVICE__)
    using namespace deepep_ht::mega_moe;
    const layout::Weights weights{
        {ll_ptr<uint8_t>(a.w1), ll_ptr<int16_t>(a.sf1)},
        {ll_ptr<uint8_t>(a.w2), ll_ptr<int16_t>(a.sf2)},
        {ll_ptr<uint8_t>(a.sw1), ll_ptr<int16_t>(a.ssf1)},
        {ll_ptr<uint8_t>(a.sw2), ll_ptr<int16_t>(a.ssf2)}};
    const layout::SymBuffer peers{static_cast<int64_t>(a.base), a.rank, ll_ptr<int64_t>(a.offsets)};
    constexpr uint32_t progress = Experts == 384U ? 3082U : 3083U;
    run_mte<64, Experts, 1, 1024, 6, 5120, 2304, true, progress, bfloat16_t, false, Timer, 0, InterleaveNZ, 6, 1024, 5120>(
        ll_ptr<bfloat16_t>(a.output), ll_ptr<int32_t>(a.counts), weights, a.bs, a.clamp, peers,
        nullptr, 0.0f, ll_ptr<int64_t>(a.timer), ll_ptr<void>(channels), ll_ptr<int32_t>(rows));
#endif
}

template <uint32_t Experts>
static void launch_ll_a8(void* stream, const HtA4Args& a, uint64_t channels, uint64_t rows)
{
    // Only AIV0 UB staging changes. Both variants consume the same packed weights.
    if (a.bs <= 32U) {
        if (a.timer) {
            mega_moe_ll_a8_kernel<Experts, true, true><<<32, 0, stream>>>(a, channels, rows);
        } else {
            mega_moe_ll_a8_kernel<Experts, false, true><<<32, 0, stream>>>(a, channels, rows);
        }
    } else if (a.timer) {
        mega_moe_ll_a8_kernel<Experts, true, false><<<32, 0, stream>>>(a, channels, rows);
    } else {
        mega_moe_ll_a8_kernel<Experts, false, false><<<32, 0, stream>>>(a, channels, rows);
    }
}

extern "C" void deepep_launch_ll_a8(void* stream, const HtA4Args& a, uint64_t channels, uint64_t rows, uint32_t experts)
{
    if (experts == 384U) {
        launch_ll_a8<384U>(stream, a, channels, rows);
    } else if (experts == 448U) {
        launch_ll_a8<448U>(stream, a, channels, rows);
    }
}
