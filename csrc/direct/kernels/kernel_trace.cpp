#include "common/launch.h"
#include "kernels/common/kernel_trace.h"

using namespace AscendC;
using ascend_deepep::trace::PublishTraceTick;

extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void kernel_trace_clock(GM_ADDR output)
{
    const auto tick = GetSystemCycle();
    TPipe pipe;
    TBuf<TPosition::VECOUT> scratch;
    pipe.InitBuffer(scratch, 32);
    PublishTraceTick(reinterpret_cast<uint64_t>(output), scratch.Get<uint64_t>(), tick);
}

extern "C" ASCEND_DEEPEP_EXPORT void kernel_trace_clock_do(void* stream, uint8_t* output)
{
    kernel_trace_clock<<<1, ASCEND_DEEPEP_KERNEL_LAUNCH_UB(32), stream>>>(output);
}
