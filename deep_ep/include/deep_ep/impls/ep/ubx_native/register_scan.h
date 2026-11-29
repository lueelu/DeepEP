// Adapted from LingquLab/TileXR dispatch-release, commit 443c0696.
/* 功能：在 RegBase 寄存器中计算前缀最大值或前缀和，供合包和 SQ 偏移计算使用。 */
#ifndef DEEPEP_UBX_NATIVE_REGISTER_SCAN_H
#define DEEPEP_UBX_NATIVE_REGISTER_SCAN_H
namespace deep_ep { namespace ubx_native {
namespace register_scan {
constexpr uint16_t kLanes = 64U;
constexpr uint32_t kLaneMask = kLanes - 1U;

template <uint16_t Step, uint16_t Lanes, bool Sum = false>
struct Scan {
    __simd_callee__ inline static void Run(AscendC::MicroAPI::RegTensor<uint32_t>& prefix,
        AscendC::MicroAPI::RegTensor<uint32_t>& lane, AscendC::MicroAPI::RegTensor<uint32_t>& wrap,
        AscendC::MicroAPI::RegTensor<uint32_t>& zero, AscendC::MicroAPI::MaskReg& all) {
        namespace R = AscendC::MicroAPI;
        R::RegTensor<uint32_t> index, shifted;
        R::MaskReg hasPrevious;
        R::Adds(index, lane, uint32_t(kLanes - Step), all);
        R::And(index, index, wrap, all);
        R::Gather(shifted, prefix, index);
        R::Compares<uint32_t, AscendC::CMPMODE::GE>(hasPrevious, lane, uint32_t(Step), all);
        R::Select(shifted, shifted, zero, hasPrevious);
        if (Sum) {
            R::Add(prefix, prefix, shifted, all);
        } else {
            R::MaskReg takeShifted;
            R::Compare<uint32_t, AscendC::CMPMODE::LT>(takeShifted, prefix, shifted, all);
            R::Select(prefix, shifted, prefix, takeShifted);
        }
        Scan<Step * 2U, Lanes, Sum>::Run(prefix, lane, wrap, zero, all);
    }
};

template <uint16_t Lanes, bool Sum>
struct Scan<Lanes, Lanes, Sum> {
    __simd_callee__ inline static void Run(AscendC::MicroAPI::RegTensor<uint32_t>&,
        AscendC::MicroAPI::RegTensor<uint32_t>&, AscendC::MicroAPI::RegTensor<uint32_t>&,
        AscendC::MicroAPI::RegTensor<uint32_t>&, AscendC::MicroAPI::MaskReg&) {}
};
} // namespace register_scan
}} // namespace deep_ep::ubx_native
#endif
