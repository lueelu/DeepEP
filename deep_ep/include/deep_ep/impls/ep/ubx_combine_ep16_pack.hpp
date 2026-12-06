// Bit-preserving contiguous-to-fragmented partial payload packing for Ascend950.
#pragma once
#include <kernel_operator.h>
#include <deep_ep/common/exception.hpp>
#include <deep_ep/layout/ep/ubx_combine_ep16.hpp>

namespace deep_ep::ubx_combine_ep16 {

// Copy only payload data. Caller owns header/padding/epoch initialization and
// establishes V->MTE3 before publishing the completed wire slot. Buffers must
// not overlap: scatter expansion would overwrite unread contiguous input.
__aicore__ inline void PackPartialData(
    const AscendC::LocalTensor<uint8_t>& data,
    const AscendC::LocalTensor<uint8_t>& wire,
    uint32_t dataBytes) {
    EP_DEVICE_ASSERT(dataBytes == kRawDataBytes || dataBytes == kPartialFp32DataBytes);
    static_assert(kRawDataBytes % 256U == 0U && kPartialFp32DataBytes % 256U == 0U,
                  "partial data must contain complete 64-word registers");
    static_assert(kPartialFp32DataBytes / 4U <= 3584U,
                  "bounded reciprocal division requires word index <= 3583");
    auto* input = reinterpret_cast<__ubuf__ uint32_t*>(data.GetPhyAddr());
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(wire.GetPhyAddr());
    const uint32_t words = dataBytes / 4U;
    __VEC_SCOPE__ {
        namespace R = AscendC::MicroAPI;
        auto all = R::CreateMask<uint32_t>();
        R::RegTensor<int32_t> lane;
        R::RegTensor<uint32_t> index, fragment, gap, destination, bits;
        R::Arange(lane, 0);
        // ceil(2^19 / 120) = 4370. Multiplication followed by >>19 is
        // exactly floor(i/120) for every i in [0,3583]; no general division.
        for (uint16_t base = 0U; base < words; base += 64U) {
            R::DataCopy(bits, input + uint32_t(base));
            R::Adds(index, reinterpret_cast<R::RegTensor<uint32_t>&>(lane), uint32_t(base), all);
            R::Muls(fragment, index, 4370U, all);
            R::ShiftRights(fragment, fragment, int16_t(19), all);
            R::ShiftLefts(gap, fragment, int16_t(3), all);
            R::Add(destination, index, gap, all);
            R::DataCopyScatter(output, bits, destination, all);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace deep_ep::ubx_combine_ep16
