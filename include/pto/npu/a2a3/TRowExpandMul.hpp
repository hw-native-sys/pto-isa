/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TROWEXPANDMUL_HPP
#define TROWEXPANDMUL_HPP

#include <pto/common/constants.hpp>
#include <pto/common/utils.hpp>
#include <pto/npu/a2a3/TRowExpandBinOp.hpp>

namespace pto {
template <typename T>
struct RowExpandMulOp {
    static constexpr const char* instrName = "TROWEXPANDMUL";
    PTO_INTERNAL static void RowExpandBinInstr(__ubuf__ T* dst, __ubuf__ T* src0, __ubuf__ T* src1, uint8_t repeats)
    {
        vmul(dst, src0, src1, repeats, 1, 1, 0, 8, 8, 0);
    }
    PTO_INTERNAL static void RowExpandBinInstr(
        __ubuf__ T* dst, __ubuf__ T* src0, __ubuf__ T* src1, uint8_t repeats, uint8_t dstRepeatStride,
        uint8_t src0RepeatStride)
    {
        vmul(dst, src0, src1, repeats, 1, 1, 0, dstRepeatStride, src0RepeatStride, 1);
    }
};

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1>
PTO_INTERNAL void TRowExpandMulTypeCheck()
{
    using T = typename TileDataDst::DType;
    static_assert(
        std::is_same_v<T, typename TileDataSrc0::DType> && std::is_same_v<T, typename TileDataSrc1::DType>,
        "Fix: TROWEXPANDMUL src and dst data type is different!");
    static_assert(
        std::is_same_v<T, int32_t> || std::is_same_v<T, int> || std::is_same_v<T, int16_t> || std::is_same_v<T, half> ||
            std::is_same_v<T, float16_t> || std::is_same_v<T, float> || std::is_same_v<T, float32_t>,
        "Fix: TROWEXPANDMUL Invalid data type.");
    static_assert(TileDataDst::isRowMajor, "Fix: TROWEXPANDMUL Invalid tile shape.");
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1>
PTO_INTERNAL void TROWEXPANDMUL_IMPL(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1)
{
    using T = typename TileDataDst::DType;
    TRowExpandMulTypeCheck<TileDataDst, TileDataSrc0, TileDataSrc1>();
#ifndef __PTO_AUTO__
    unsigned validRow = dst.GetValidRow();
    unsigned validCol = dst.GetValidCol();
    bool src0eqdst = (validRow == src0.GetValidRow()) && (validCol == src0.GetValidCol());
    bool src1eqdst = (validRow == src1.GetValidRow()) && (validCol == src1.GetValidCol());
    if (src0eqdst && src1eqdst) {
        src0eqdst = (TileDataSrc0::RowStride >= TileDataSrc1::RowStride);
    }
    PTO_ASSERT(
        (src0eqdst && TileDataSrc0::isRowMajor) || (src1eqdst && TileDataSrc1::isRowMajor),
        "TROWEXPANDMUL: the validShape of src0 or src1 should be equal to those of dst.");
    if (src0eqdst) {
        TRowExpandBinDispatch<RowExpandMulOp<T>, RowExpandMulOp<T>, TileDataDst, TileDataSrc0, TileDataSrc1, true>(
            dst, src0, src1);
    } else {
        TRowExpandBinDispatch<RowExpandMulOp<T>, RowExpandMulOp<T>, TileDataDst, TileDataSrc0, TileDataSrc1, false>(
            dst, src0, src1);
    }
#else
    constexpr bool src0eqdst = std::is_same_v<TileDataDst, TileDataSrc0>;
    constexpr bool src1eqdst = std::is_same_v<TileDataDst, TileDataSrc1>;
    PTO_ASSERT(
        (src0eqdst && TileDataSrc0::isRowMajor) || (src1eqdst && TileDataSrc1::isRowMajor),
        "TROWEXPANDMUL: auto mode only supports same-type tiles.");
    TRowExpandBinDispatch<RowExpandMulOp<T>, RowExpandMulOp<T>, TileDataDst, TileDataSrc0, TileDataSrc1, src0eqdst>(
        dst, src0, src1);
#endif
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp>
PTO_INTERNAL void TROWEXPANDMUL_IMPL(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp)
{
    using T = typename TileDataDst::DType;
    TRowExpandMulTypeCheck<TileDataDst, TileDataSrc0, TileDataSrc1>();
#ifndef __PTO_AUTO__
    unsigned validRow = dst.GetValidRow();
    unsigned validCol = dst.GetValidCol();
    bool src0eqdst = (validRow == src0.GetValidRow()) && (validCol == src0.GetValidCol());
    bool src1eqdst = (validRow == src1.GetValidRow()) && (validCol == src1.GetValidCol());
    PTO_ASSERT(
        (src0eqdst && TileDataSrc0::isRowMajor) || (src1eqdst && TileDataSrc1::isRowMajor),
        "TROWEXPANDMUL: the validShape of src0 or src1 should be equal to those of dst.");
    if (src0eqdst) {
        TRowExpandBinDispatchTmp<
            RowExpandMulOp<T>, RowExpandMulOp<T>, TileDataDst, TileDataSrc0, TileDataSrc1, TileDataTmp, true>(
            dst, src0, src1, tmp);
    } else {
        TRowExpandBinDispatchTmp<
            RowExpandMulOp<T>, RowExpandMulOp<T>, TileDataDst, TileDataSrc0, TileDataSrc1, TileDataTmp, false>(
            dst, src0, src1, tmp);
    }
#else
    constexpr bool src0eqdst = std::is_same_v<TileDataDst, TileDataSrc0>;
    constexpr bool src1eqdst = std::is_same_v<TileDataDst, TileDataSrc1>;
    PTO_ASSERT(
        (src0eqdst && TileDataSrc0::isRowMajor) || (src1eqdst && TileDataSrc1::isRowMajor),
        "TROWEXPANDMUL: auto mode only supports same-type tiles.");
    TRowExpandBinDispatchTmp<
        RowExpandMulOp<T>, RowExpandMulOp<T>, TileDataDst, TileDataSrc0, TileDataSrc1, TileDataTmp, src0eqdst>(
        dst, src0, src1, tmp);
#endif
}
} // namespace pto
#endif
