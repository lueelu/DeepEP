#pragma once
#include "kernel_operator.h"

namespace MegaMoeSoftClamp {
__simd_callee__ inline void Bound(AscendC::Reg::RegTensor<float>& x, float limit, AscendC::Reg::MaskReg mask)
{
    using namespace AscendC::Reg;
    RegTensor<float> z, num, den, magnitude;
    MaskReg small;
    Abs(magnitude, x, mask);
    CompareScalar<float, AscendC::CMPMODE::LT>(small, magnitude, limit * 0.0009765625f, mask);
    Muls(z, x, 2.0f / limit, mask);
    Mins(z, z, 20.0f, mask);
    Exp(z, z, mask);
    Adds(num, z, -1.0f, mask);
    Adds(den, z, 1.0f, mask);
    Div(z, num, den, mask);
    Muls(z, z, limit, mask);
    Select(x, x, z, small);
}
}
