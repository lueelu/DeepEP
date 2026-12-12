#pragma once
#include "kernel_operator.h"
#include "common/kernel_trace_layout.h"

namespace ascend_deepep::trace {
using namespace AscendC;
__aicore__ inline void PublishTraceTick(uint64_t address, LocalTensor<uint64_t> scratch, uint64_t tick, uint64_t end = 0,
                                      uint64_t third = 0, uint64_t fourth = 0)
{
    GlobalTensor<uint64_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(address), 4);
    output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    scratch.SetValue(0, tick);
    scratch.SetValue(1, end);
    scratch.SetValue(2, third);
    scratch.SetValue(3, fourth);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopy(output, scratch, 4);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

__aicore__ inline void PublishBegin(uint64_t line, LocalTensor<uint64_t> scratch, uint64_t sequence, uint64_t start)
{
    PublishTraceTick(line, scratch, start);
    PublishTraceTick(line + kTraceBeginSeqOffset, scratch, sequence);
}

__aicore__ inline void PublishEnd(uint64_t line, LocalTensor<uint64_t> scratch, uint64_t sequence, uint64_t end)
{
    GlobalTensor<uint64_t> output;
    // Preserve the start tick published at the beginning of this launch.
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(line + sizeof(uint64_t)), 1);
    output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    scratch.SetValue(0, end);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    const DataCopyExtParams copy{1, sizeof(uint64_t), 0, 0, 0};
    DataCopyPad(output, scratch, copy);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    PublishTraceTick(line + kTraceDoneSeqOffset, scratch, sequence);
}

__aicore__ inline void Begin(uint64_t slot, uint64_t sequence, uint32_t cores, uint64_t start)
{
    if (!slot || cores != uint32_t(get_block_num() * get_subblockdim())) return;
    const uint32_t core = get_block_idx() * get_subblockdim() + get_subblockid();
    TPipe pipe;
    TBuf<TPosition::VECOUT> buffer;
    pipe.InitBuffer(buffer, 32);
    PublishBegin(slot + uint64_t(core) * kTraceCoreBytes, buffer.Get<uint64_t>(), sequence, start);
    pipe.Destroy();
}

// Called after the implementation has consumed its event credits.
// Reduction may finish with MTE3_V waits: bridge V and stores to the scalar
// timer before reusing UB. These are local pipeline fences, not collectives.
__aicore__ inline void Finish(uint64_t slot, uint64_t sequence, uint32_t cores)
{
    if (!slot || cores != uint32_t(get_block_num() * get_subblockdim())) return;
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    const auto end = GetSystemCycle();
    const uint32_t core = get_block_idx() * get_subblockdim() + get_subblockid();
    TPipe pipe;
    TBuf<TPosition::VECOUT> buffer;
    pipe.InitBuffer(buffer, 32);
    const auto line = slot + uint64_t(core) * kTraceCoreBytes;
    PublishEnd(line, buffer.Get<uint64_t>(), sequence, end);
}
}
