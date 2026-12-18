/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TFMOD_HPP
#define TFMOD_HPP

#include <limits>
#include <pto/common/constants.hpp>
#include <pto/common/utils.hpp>
#include <pto/npu/a5/common.hpp>
#include <pto/npu/a5/utils.hpp>
#include <pto/npu/a5/TBinOp.hpp>
#include <pto/common/debug.h>
#include "TRem.hpp"

namespace pto {

// The remainder kernels of the default algorithm are written for A5 and A6. The other targets that include this
// header keep the plain quotient formula in FModOp and FModSOp.
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)

// TFMOD with FmodAlgorithm::DEFAULT on A5. Precision, special values and limits of the half and the float path
// are specified in docs/en/isa/TFMOD.md, section "Default Algorithm (A5)".

// TFMOD fp16 on magnitudes: the sign and both magnitudes in fp16, the residual in fp32, the sign back with one
// masked negation (-0 included, NaN left alone). fmod(x, +-inf) = x, but a zero digit times an infinite divisor
// is NaN: those lanes take the magnitude of the dividend back with one compare and one select.
template <bool OneDigit>
PTO_INTERNAL void halfFmod(
    RegTensor<half>& reg_dst, RegTensor<half>& reg_src0, RegTensor<half>& reg_src1, MaskReg& preg)
{
    RegTensor<float> x, y, minusY;
    RegTensor<half> divisor, gap, even, odd;
    MaskReg negative, infinite;
    vcmps_lt(negative, (RegTensor<int16_t>&)reg_src0, static_cast<int16_t>(0), preg);
    vabs(reg_src0, reg_src0, preg, MODE_ZEROING);
    vabs(divisor, reg_src1, preg, MODE_ZEROING);

    vcvt(x, reg_src0, preg, PART_EVEN);
    vcvt(y, divisor, preg, PART_EVEN);
    vneg(minusY, y, preg, MODE_ZEROING);
    halfRemainderDigits<OneDigit>(x, y, minusY, preg);
    vcvt(even, x, preg, ROUND_Z, RS_ENABLE, PART_EVEN);

    vcvt(x, reg_src0, preg, PART_ODD);
    vcvt(y, divisor, preg, PART_ODD);
    vneg(minusY, y, preg, MODE_ZEROING);
    halfRemainderDigits<OneDigit>(x, y, minusY, preg);
    vcvt(odd, x, preg, ROUND_Z, RS_ENABLE, PART_ODD);
    vor(reg_dst, even, odd, preg);
    if constexpr (!OneDigit) {
        // |y| - |x| is +inf exactly for a finite dividend over an infinite divisor (0x7C00), NaN where both are.
        // Only reached for a finite scalar divisor otherwise.
        vsub(gap, divisor, reg_src0, preg, MODE_ZEROING);
        vcmps_eq(infinite, (RegTensor<uint16_t>&)gap, static_cast<uint16_t>(0x7C00), preg);
        vsel(reg_dst, reg_src0, reg_dst, infinite);
    }
    vneg(reg_dst, reg_dst, negative, MODE_MERGING);
}

// TFMOD float32 without the high-precision algorithm: two truncated quotient digits on the magnitudes, the first
// scaled away from zero, and one divisor added back where the residual is negative. An infinite divisor leaves the
// dividend. x: |dividend|, becomes the remainder; y, minusY: |divisor| and its negation; negative: the sign of x.
PTO_INTERNAL void floatFmodDigits(
    RegTensor<float>& x, RegTensor<float>& y, RegTensor<float>& minusY, RegTensor<float>& dividend, MaskReg& negative,
    MaskReg& mask)
{
    RegTensor<float> digit, sum, result;
    MaskReg overshoot, infinite;
    // 1 + 2^-24: the nearest float32 above 1.0.
    constexpr float kAboveOne = 1.00000005960464477539f;
    vdiv(digit, x, y, mask, MODE_ZEROING);
    vmuls(digit, digit, kAboveOne, mask, MODE_ZEROING);
    vtrc(digit, digit, ROUND_Z, mask);
    vmadd(digit, minusY, x, mask, MODE_ZEROING);
    vdiv(sum, digit, y, mask, MODE_ZEROING);
    vtrc(sum, sum, ROUND_Z, mask);
    vmadd(sum, minusY, digit, mask, MODE_ZEROING);
    vcmps_lt(overshoot, sum, 0.0f, mask);
    vadd(digit, sum, y, overshoot, MODE_ZEROING);
    vsel(result, digit, sum, overshoot);
    vneg(result, result, negative, MODE_MERGING);
    // |y| - |x| is +inf exactly for a finite dividend over an infinite divisor, NaN where both are.
    vsub(digit, y, x, mask, MODE_ZEROING);
    vcmps_eq(infinite, digit, std::numeric_limits<float>::infinity(), mask);
    vsel(x, dividend, result, infinite);
}
#endif

template <FmodAlgorithm PrecisionType, typename T>
struct FModOp {
    PTO_INTERNAL static void BinInstr(
        RegTensor<T>& reg_dst, RegTensor<T>& reg_src0, RegTensor<T>& reg_src1, MaskReg& preg)
    {
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
        constexpr bool isHighPrecision = (PrecisionType == FmodAlgorithm::HIGH_PRECISION && std::is_same_v<T, float>);
#else
        constexpr bool isHighPrecision = false;
#endif
        if constexpr (isHighPrecision) {
            TFmodRemHP<true>(reg_dst, reg_src0, reg_src1, preg);
        }
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
        else if constexpr (std::is_same<T, float>::value) {
            RegTensor<float> y, minusY;
            MaskReg negative;
            vcmps_lt(negative, (RegTensor<int32_t>&)reg_src0, 0, preg);
            vabs(reg_dst, reg_src0, preg, MODE_ZEROING);
            vabs(y, reg_src1, preg, MODE_ZEROING);
            vneg(minusY, y, preg, MODE_ZEROING);
            floatFmodDigits(reg_dst, y, minusY, reg_src0, negative, preg);
        } else if constexpr (std::is_same<T, half>::value) {
            halfFmod<false>(reg_dst, reg_src0, reg_src1, preg);
        }
#else
        else if constexpr (std::is_same<T, float>::value) {
            vdiv(reg_dst, reg_src0, reg_src1, preg, MODE_ZEROING);
            vtrc(reg_dst, reg_dst, ROUND_Z, preg);
            vmul(reg_dst, reg_dst, reg_src1, preg, MODE_ZEROING);
            vsub(reg_dst, reg_src0, reg_dst, preg, MODE_ZEROING);
        } else if constexpr (std::is_same<T, half>::value) {
            RegTensor<float> reg_tmp_even0, reg_tmp_even1, reg_tmp_even2, reg_tmp_odd0, reg_tmp_odd1, reg_tmp_odd2;
            RegTensor<T> reg_dst_even, reg_dst_odd;
            vcvt(reg_tmp_even0, reg_src0, preg, PART_EVEN);
            vcvt(reg_tmp_even1, reg_src1, preg, PART_EVEN);
            vdiv(reg_tmp_even2, reg_tmp_even0, reg_tmp_even1, preg, MODE_ZEROING);
            vtrc(reg_tmp_even2, reg_tmp_even2, ROUND_Z, preg);
            vmul(reg_tmp_even2, reg_tmp_even2, reg_tmp_even1, preg, MODE_ZEROING);
            vsub(reg_tmp_even2, reg_tmp_even0, reg_tmp_even2, preg, MODE_ZEROING);
            vcvt(reg_dst_even, reg_tmp_even2, preg, ROUND_Z, RS_ENABLE, PART_EVEN);

            vcvt(reg_tmp_odd0, reg_src0, preg, PART_ODD);
            vcvt(reg_tmp_odd1, reg_src1, preg, PART_ODD);
            vdiv(reg_tmp_odd2, reg_tmp_odd0, reg_tmp_odd1, preg, MODE_ZEROING);
            vtrc(reg_tmp_odd2, reg_tmp_odd2, ROUND_Z, preg);
            vmul(reg_tmp_odd2, reg_tmp_odd2, reg_tmp_odd1, preg, MODE_ZEROING);
            vsub(reg_tmp_odd2, reg_tmp_odd0, reg_tmp_odd2, preg, MODE_ZEROING);
            vcvt(reg_dst_odd, reg_tmp_odd2, preg, ROUND_Z, RS_ENABLE, PART_ODD);

            vor(reg_dst, reg_dst_even, reg_dst_odd, preg);
        }
#endif
        else {
            vdiv(reg_dst, reg_src0, reg_src1, preg, MODE_ZEROING);
            vmul(reg_dst, reg_dst, reg_src1, preg, MODE_ZEROING);
            vsub(reg_dst, reg_src0, reg_dst, preg, MODE_ZEROING);
        }
    }
};

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, unsigned ElementsPerRepeat,
    unsigned BlockSizeElem, auto PrecisionType = FmodAlgorithm::DEFAULT>
__tf__ PTO_INTERNAL OP_NAME(TFMODS) OP_TYPE(element_wise) void TFMod(
    typename TileDataDst::TileDType __out__ dst, typename TileDataSrc0::TileDType __in__ src0,
    typename TileDataSrc1::TileDType __in__ src1, unsigned validRows, unsigned validCols,
    VFImplKind version = VFImplKind::VFIMPL_DEFAULT)
{
    using T = typename TileDataDst::DType;
    __ubuf__ T* dstPtr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* src0Ptr = (__ubuf__ T*)__cce_get_tile_ptr(src0);
    __ubuf__ T* src1Ptr = (__ubuf__ T*)__cce_get_tile_ptr(src1);
    BinaryInstr<FModOp<PrecisionType, T>, TileDataDst, TileDataSrc0, TileDataSrc1, ElementsPerRepeat, BlockSizeElem>(
        dstPtr, src0Ptr, src1Ptr, validRows, validCols, version);
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1>
PTO_INTERNAL void TFModCheck(const TileDataDst& dst, const TileDataSrc0& src0, const TileDataSrc1& src1)
{
    using T = typename TileDataDst::DType;
    static_assert(
        std::is_same<T, half>::value || std::is_same<T, float>::value || std::is_same<T, uint16_t>::value ||
            std::is_same<T, int16_t>::value || std::is_same<T, uint32_t>::value || std::is_same<T, int32_t>::value,
        "Fix: TFMOD has invalid data type.");
    static_assert(
        TileDataDst::isRowMajor && TileDataSrc0::isRowMajor && TileDataSrc1::isRowMajor,
        "Fix: TFMOD only support row major layout.");
    static_assert(
        std::is_same<T, typename TileDataSrc0::DType>::value && std::is_same<T, typename TileDataSrc1::DType>::value,
        "Fix: TFMOD input tile src0, src1 and dst tile data type mismatch.");
    unsigned validRows = dst.GetValidRow();
    unsigned validCols = dst.GetValidCol();
    PTO_ASSERT(
        src0.GetValidRow() == validRows && src0.GetValidCol() == validCols,
        "Fix: TFMOD input tile src0 valid shape mismatch with output tile dst shape. "
        "src0 actual: validRow=%u, validCol=%u; expected (dst): validRow=%u, validCol=%u.",
        static_cast<unsigned>(src0.GetValidRow()), static_cast<unsigned>(src0.GetValidCol()), validRows, validCols);
    PTO_ASSERT(
        src1.GetValidRow() == validRows && src1.GetValidCol() == validCols,
        "Fix: TFMOD input tile src1 valid shape mismatch with output tile dst shape. "
        "src1 actual: validRow=%u, validCol=%u; expected (dst): validRow=%u, validCol=%u.",
        static_cast<unsigned>(src1.GetValidRow()), static_cast<unsigned>(src1.GetValidCol()), validRows, validCols);
}

template <
    auto PrecisionType = FmodAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1>
PTO_INTERNAL void TFMOD_IMPL(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1)
{
    using T = typename TileDataDst::DType;
    TFModCheck<TileDataDst, TileDataSrc0, TileDataSrc1>(dst, src0, src1);
    constexpr unsigned blockSizeElem = BLOCK_BYTE_SIZE / sizeof(T);
    constexpr unsigned elementsPerRepeat = CCE_VL / sizeof(T);

    TFMod<TileDataDst, TileDataSrc0, TileDataSrc1, elementsPerRepeat, blockSizeElem, PrecisionType>(
        dst.data(), src0.data(), src1.data(), dst.GetValidRow(), dst.GetValidCol());
}
} // namespace pto
#endif
