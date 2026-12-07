/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/pto-inst.hpp>
#include <array>
#include <cassert>
#include <cfenv>
#include <limits>
#include <stdexcept>
using namespace pto;
int main()
{
    using V = Tile<Location::Vec, float, 1, 32>;
    using I = Tile<Location::Vec, int32_t, 1, 32>;
    std::array<float, 32> in{};
    in[0] = -1.75f;
    in[1] = std::numeric_limits<float>::quiet_NaN();
    in[2] = 2.5f;
    V f;
    I i;
    global_tensor<const float, RowMajor<1, 32>> gm(in.data());
    TLOAD(f, gm);
    std::array<int32_t, 32> actual{};
    global_tensor<int32_t, RowMajor<1, 32>> out(actual.data());
    std::feclearexcept(FE_ALL_EXCEPT);
    TCVT(i, f);
    TSTORE(out, i);
    assert(actual[0] == -1 && actual[1] == INT32_MIN && actual[2] == 2);
    assert(std::fetestexcept(FE_INVALID) && std::fetestexcept(FE_INEXACT));
    TCVT<LINX_RNE>(i, f);
    TSTORE(out, i);
    assert(actual[0] == -2 && actual[2] == 2);
    using S = VecTileM32<float, 32, 1>;
    using E = VecTileM32<__fp8_e8m0, 32, 1>;
    S two, back;
    E scale;
    TEXPANDS(two, 2.f);
    TCVT(scale, two);
    TCVT(back, scale);
    assert(linx_cpu::readBits(scale, 0, 0) == 0x80 && linx_cpu::read(back, 0, 0) == 2.f);
    using H = VecTileM32<uint8_t, 32, 4>;
    H vals, mixed;
    TEXPANDS(vals, uint8_t(2));
    PredicateTile<H> pred;
    TCMPS<CmpMode::EQ>(pred, vals, uint8_t(2));
    TAND(mixed, pred, vals);
    assert(linx_cpu::readBits(mixed, 2, 1) == 0);
    TOR(mixed, vals, pred);
    assert(linx_cpu::readBits(mixed, 2, 1) == 3);
    float padded[8 * 16]{};
    global_tensor<float, RowMajor<DYNAMIC, DYNAMIC>> dynamic(padded, 8, 8, 16);
    auto sub = dynamic.subview(2, 3, 3, 4);
    assert(sub.data() == &padded[35] && sub.GetStride(3) == 16);
    using BF = Tile<Location::Vec, __bf16, 1, 64>;
    BF negZero, posZero, bfMin, bfMax;
    TEXPANDS(negZero, linx_cpu::fromBits<__bf16>(0x8000));
    TEXPANDS(posZero, linx_cpu::fromBits<__bf16>(0x0000));
    TMIN(bfMin, negZero, posZero);
    assert(linx_cpu::readBits(bfMin, 0, 0) == 0x8000);
    TMIN(bfMin, posZero, negZero);
    assert(linx_cpu::readBits(bfMin, 0, 0) == 0x8000);
    TMAX(bfMax, negZero, posZero);
    assert(linx_cpu::readBits(bfMax, 0, 0) == 0x0000);
    TMAX(bfMax, posZero, negZero);
    assert(linx_cpu::readBits(bfMax, 0, 0) == 0x0000);
    Tile<Location::Vec, float, 1, 32, BLayout::RowMajor, DYNAMIC, DYNAMIC> dynSrc(1, 16);
    Tile<Location::Vec, int32_t, 1, 32, BLayout::RowMajor, DYNAMIC, DYNAMIC> dynDst(1, 8);
    TEXPANDS(dynSrc, 1.0f);
    bool rejectedShapeMismatch = false;
    try {
        TCVT(dynDst, dynSrc);
    } catch (const std::invalid_argument&) {
        rejectedShapeMismatch = true;
    }
    assert(rejectedShapeMismatch);
}
