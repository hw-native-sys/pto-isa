/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TGATHER_HPP
#define TGATHER_HPP

#include <pto/common/constants.hpp>
#include "common.hpp"
#include "utils.hpp"
#include "TBinOp.hpp"
#include "pto/common/arch/register/tgather_common.hpp"

namespace pto {

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
template <
    typename T, typename I, unsigned DstRowStride, unsigned IdxRowStride, unsigned DstColStride = 1,
    unsigned IdxColStride = 1>
PTO_INTERNAL void Int64Gather(
    __ubuf__ T* dst, __ubuf__ T* src, __ubuf__ I* index, unsigned validRows, unsigned validCols)
{
    static_assert(sizeof(I) == sizeof(uint32_t), "Int64Gather requires b32 indices");
    constexpr unsigned elementsPerRepeat = CCE_VL / sizeof(T);
    constexpr unsigned loadCols = IdxColStride == 1 ? IdxRowStride : 0x7fffffffU;
    uint16_t colRepeats = CeilDivision(validCols, elementsPerRepeat);
    uint16_t fullRepeats = Int64FullLoadRepeats<loadCols, elementsPerRepeat>(colRepeats);
    __VEC_SCOPE__
    {
        vector_u32 idx, wordIdx, highIdx, low, high;
        uint16_t rows = validRows;

        uint32_t fullMaskCols = elementsPerRepeat;
        MaskReg allMask = plt_b32(fullMaskCols, POST_UPDATE);
        for (uint16_t row = 0; row < rows; ++row) {
            for (uint16_t colRepeat = 0; colRepeat < fullRepeats; ++colRepeat) {
                uint32_t colOffset = colRepeat * elementsPerRepeat;
                uint32_t remainingCols = validCols - colOffset;
                MaskReg validMask = plt_b32(remainingCols, POST_UPDATE);
                MaskReg repeatMask;
                pand(repeatMask, validMask, allMask, allMask);
                if constexpr (IdxColStride == 1) {
                    Int64LoadIndices<IdxRowStride, true>(
                        idx, (__ubuf__ uint32_t*)index + row * IdxRowStride + colOffset, colOffset, repeatMask);
                } else {
                    vci((vector_s32&)wordIdx, 0, INC_ORDER);
                    vmuls(wordIdx, wordIdx, IdxColStride, repeatMask, MODE_ZEROING);
                    vadds(wordIdx, wordIdx, row * IdxRowStride + colOffset * IdxColStride, repeatMask, MODE_ZEROING);
                    vgather2(idx, (__ubuf__ uint32_t*)index, wordIdx, repeatMask);
                }
                vadd(wordIdx, idx, idx, repeatMask, MODE_ZEROING);
                vadds(highIdx, wordIdx, 1u, repeatMask, MODE_ZEROING);
                vgather2(low, (__ubuf__ uint32_t*)src, wordIdx, repeatMask);
                vgather2(high, (__ubuf__ uint32_t*)src, highIdx, repeatMask);
                if constexpr (DstColStride == 1) {
                    Int64StoreMasked(
                        (vector_s32&)low, (vector_s32&)high,
                        (__ubuf__ int32_t*)dst + (row * DstRowStride + colOffset) * 2, repeatMask);
                } else {
                    vci((vector_s32&)wordIdx, 0, INC_ORDER);
                    vmuls(wordIdx, wordIdx, DstColStride * 2, repeatMask, MODE_ZEROING);
                    vadds(
                        wordIdx, wordIdx, (row * DstRowStride + colOffset * DstColStride) * 2, repeatMask,
                        MODE_ZEROING);
                    vadds(highIdx, wordIdx, 1u, repeatMask, MODE_ZEROING);
                    vscatter(low, (__ubuf__ uint32_t*)dst, wordIdx, repeatMask);
                    vscatter(high, (__ubuf__ uint32_t*)dst, highIdx, repeatMask);
                }
            }
            for (uint16_t colRepeat = fullRepeats; colRepeat < colRepeats; ++colRepeat) {
                uint32_t colOffset = colRepeat * elementsPerRepeat;
                uint32_t remainingCols = validCols - colOffset;
                MaskReg validMask = plt_b32(remainingCols, POST_UPDATE);
                MaskReg repeatMask;
                pand(repeatMask, validMask, allMask, allMask);
                if constexpr (IdxColStride == 1) {
                    Int64LoadIndices<IdxRowStride, false>(
                        idx, (__ubuf__ uint32_t*)index + row * IdxRowStride + colOffset, colOffset, repeatMask);
                } else {
                    vci((vector_s32&)wordIdx, 0, INC_ORDER);
                    vmuls(wordIdx, wordIdx, IdxColStride, repeatMask, MODE_ZEROING);
                    vadds(wordIdx, wordIdx, row * IdxRowStride + colOffset * IdxColStride, repeatMask, MODE_ZEROING);
                    vgather2(idx, (__ubuf__ uint32_t*)index, wordIdx, repeatMask);
                }
                vadd(wordIdx, idx, idx, repeatMask, MODE_ZEROING);
                vadds(highIdx, wordIdx, 1u, repeatMask, MODE_ZEROING);
                vgather2(low, (__ubuf__ uint32_t*)src, wordIdx, repeatMask);
                vgather2(high, (__ubuf__ uint32_t*)src, highIdx, repeatMask);
                if constexpr (DstColStride == 1) {
                    Int64StoreMasked(
                        (vector_s32&)low, (vector_s32&)high,
                        (__ubuf__ int32_t*)dst + (row * DstRowStride + colOffset) * 2, repeatMask);
                } else {
                    vci((vector_s32&)wordIdx, 0, INC_ORDER);
                    vmuls(wordIdx, wordIdx, DstColStride * 2, repeatMask, MODE_ZEROING);
                    vadds(
                        wordIdx, wordIdx, (row * DstRowStride + colOffset * DstColStride) * 2, repeatMask,
                        MODE_ZEROING);
                    vadds(highIdx, wordIdx, 1u, repeatMask, MODE_ZEROING);
                    vscatter(low, (__ubuf__ uint32_t*)dst, wordIdx, repeatMask);
                    vscatter(high, (__ubuf__ uint32_t*)dst, highIdx, repeatMask);
                }
            }
        }
    }
}
#else
// Declaration-only stubs for kirin9030/kirinX90 (no 64-bit intrinsics).
// See TBinOp.hpp for details.
template <
    typename T, typename I, unsigned DstRowStride, unsigned IdxRowStride, unsigned DstColStride = 1,
    unsigned IdxColStride = 1>
PTO_INTERNAL void Int64Gather(
    __ubuf__ T* dst, __ubuf__ T* src, __ubuf__ I* index, unsigned validRows, unsigned validCols);
#endif

template <typename DstTileData, typename Src0TileData, typename Src1TileData>
PTO_INTERNAL void CheckValid()
{
    static_assert(
        (sizeof(typename DstTileData::DType) == 1) || (sizeof(typename DstTileData::DType) == 2) ||
            (sizeof(typename DstTileData::DType) == 4) || (sizeof(typename DstTileData::DType) == 8),
        "Fix: TGATHER expect b8/b16/b32/b64");
    static_assert(
        (sizeof(typename Src1TileData::DType) == 2) || (sizeof(typename Src1TileData::DType) == 4),
        "Fix: TGATHER expect b16/b32");
    static_assert(
        sizeof(typename DstTileData::DType) != 8 || sizeof(typename Src1TileData::DType) == 4,
        "Fix: TGATHER expects b32 indices for b64 data");
    static_assert(
        sizeof(typename DstTileData::DType) != 1 || sizeof(typename Src1TileData::DType) == 2,
        "Fix: TGATHER expects b16 indices for b8 data");
    static_assert(
        (std::is_same<typename DstTileData::DType, typename Src0TileData::DType>::value),
        "Fix: TGATHER expect same datatype for src and dst");
}

template <typename TileDataD, typename TileDataS0, typename TileDataS1>
__tf__ AICORE void TGather_b32(
    typename TileDataD::TileDType __out__ dst, typename TileDataS0::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ src1, unsigned validCol, unsigned validRow)
{
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS0::DType* src0Ptr = (__ubuf__ typename TileDataS0::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataS1::DType* src1Ptr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(src1);
    unsigned elementsPerRepeat = CCE_VL / sizeof(typename TileDataS1::DType);
    uint16_t innerLoopNum = CeilDivision(validCol, elementsPerRepeat);
    __VEC_SCOPE__
    {
        RegTensor<typename TileDataS1::DType> index;
        RegTensor<typename TileDataD::DType> v_output;
        MaskReg preg;
        for (uint16_t i = 0; i < (uint16_t)validRow; ++i) {
            uint32_t sreg = (uint32_t)(validCol);
            for (uint16_t j = 0; j < innerLoopNum; ++j) {
                preg = CreatePredicate<typename TileDataS1::DType>(sreg);
                vlds(index, src1Ptr, (i * TileDataS1::Cols + j * elementsPerRepeat), NORM);
                vgather2(v_output, src0Ptr, (vector_u32&)index, preg);
                vsts(v_output, dstPtr, (i * TileDataD::Cols + j * elementsPerRepeat), NORM_B32, preg);
            }
        }
    }
}

template <typename TileDataD, typename TileDataS0, typename TileDataS1>
__tf__ AICORE void TGather_b16(
    typename TileDataD::TileDType __out__ dst, typename TileDataS0::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ src1, unsigned validCol, unsigned validRow)
{
    __ubuf__ typename TileDataS0::DType* src0Ptr = (__ubuf__ typename TileDataS0::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataS1::DType* src1Ptr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(src1);
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    uint16_t elementsPerRepeat = CCE_VL / sizeof(typename TileDataS1::DType);
    uint16_t innerLoopNum = CeilDivision(validCol, elementsPerRepeat);
    __VEC_SCOPE__
    {
        MaskReg preg;
        RegTensor<typename TileDataS1::DType> index;
        RegTensor<typename TileDataD::DType> v_output;
        for (uint16_t i = 0; i < (uint16_t)validRow; ++i) {
            uint32_t sreg = (uint32_t)(validCol);
            for (uint16_t j = 0; j < innerLoopNum; ++j) {
                preg = CreatePredicate<typename TileDataS1::DType>(sreg);
                vlds(index, src1Ptr, (i * TileDataS1::Cols + j * elementsPerRepeat), NORM);
                vgather2(v_output, src0Ptr, (vector_u16&)index, preg);
                vsts(v_output, dstPtr, (i * TileDataD::Cols + j * elementsPerRepeat), NORM_B16, preg);
            }
        }
    }
}

template <typename TileDataD, typename TileDataS0, typename TileDataS1>
__tf__ AICORE void TGather_b16_bc(
    typename TileDataD::TileDType __out__ dst, typename TileDataS0::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ src1, unsigned validCol, unsigned validRow)
{
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS0::DType* src0Ptr = (__ubuf__ typename TileDataS0::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataS1::DType* src1Ptr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(src1);
    uint16_t elementsPerRepeat = CCE_VL / sizeof(typename TileDataS1::DType);
    uint16_t innerLoop = CeilDivision(validCol, elementsPerRepeat);
    __VEC_SCOPE__
    {
        MaskReg preg;
        RegTensor<typename TileDataS1::DType> index;
        RegTensor<typename TileDataD::DType> v_output;
        for (uint16_t i = 0; i < (uint16_t)validRow; ++i) {
            uint32_t sreg = (uint32_t)(validCol);
            for (uint16_t j = 0; j < innerLoop; ++j) {
                preg = CreatePredicate<typename TileDataS1::DType>(sreg);
                vlds(index, src1Ptr, (i * TileDataS1::Cols + j * elementsPerRepeat), NORM);
                vgather2_bc(v_output, src0Ptr, (vector_u32&)index, preg);
                vsts(v_output, dstPtr, (i * TileDataD::Cols + j * elementsPerRepeat), PK_B32, preg);
            }
        }
    }
}

template <typename TileDataD, typename TileDataS0, typename TileDataS1>
__tf__ AICORE void TGather_b8(
    typename TileDataD::TileDType __out__ dst, typename TileDataS0::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ src1, unsigned validCol, unsigned validRow)
{
    __ubuf__ typename TileDataS0::DType* src0Ptr = (__ubuf__ typename TileDataS0::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataS1::DType* src1Ptr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(src1);
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    // vgather2 for int8_t/uint8_t bases zero-extends gathered bytes into 16-bit lanes, so the
    // result register must be 16-bit; the PK_B16 store packs it back to b8 (issue #829). f8
    // bases keep their native f8 destination overloads and are unaffected.
    using GatherT = std::conditional_t<
        std::is_same_v<typename TileDataS0::DType, int8_t>, int16_t,
        std::conditional_t<std::is_same_v<typename TileDataS0::DType, uint8_t>, uint16_t, typename TileDataS0::DType>>;
    // The packed store addresses the destination through GatherT* (2-byte units; the vsts builtin
    // scales the offset by sizeof(GatherT)), so every row start i * Cols must be even, and j *
    // elementsPerRepeat is always even (elementsPerRepeat = CCE_VL / 2 for b16 indices). RowMajor
    // Vec tiles already guarantee Cols * sizeof(DType) is 32-byte aligned (pto_tile.hpp), so this
    // holds for every instantiable tile; the assert documents the requirement and keeps the
    // offset division above exact if the tile alignment rules ever change.
    static_assert(
        sizeof(GatherT) != 2 || TileDataD::Cols % 2 == 0,
        "Fix: TGATHER b8 gather requires an even dst Cols (PK_B16-packed rows are addressed in 2-byte units)");
    uint16_t elementsPerRepeat = CCE_VL / sizeof(typename TileDataS1::DType);
    uint16_t LoopNum = CeilDivision(validCol, elementsPerRepeat);
    __VEC_SCOPE__
    {
        MaskReg preg;
        RegTensor<GatherT> v_output;
        RegTensor<typename TileDataS1::DType> index;
        for (uint16_t i = 0; i < (uint16_t)validRow; ++i) {
            uint32_t sreg = (uint32_t)(validCol);
            for (uint16_t j = 0; j < LoopNum; ++j) {
                preg = CreatePredicate<typename TileDataS1::DType>(sreg);
                vlds(index, src1Ptr, (i * TileDataS1::Cols + j * elementsPerRepeat), NORM);
                vgather2(v_output, src0Ptr, (vector_u16&)index, preg);
                vsts(
                    v_output, (__ubuf__ GatherT*)dstPtr,
                    (i * TileDataD::Cols + j * elementsPerRepeat) * sizeof(typename TileDataD::DType) / sizeof(GatherT),
                    PK_B16, preg);
            }
        }
    }
}

template <typename TileDataD, typename TileDataS0, typename TileDataS1, typename TileDataTmp>
PTO_INTERNAL void TGATHER_IMPL(TileDataD& dst, TileDataS0& src0, TileDataS1& src1, TileDataTmp& tmp)
{
    CheckValid<TileDataD, TileDataS0, TileDataS1>();

    unsigned kValidCols = dst.GetValidCol();
    unsigned kValidRows = dst.GetValidRow();

    if constexpr (sizeof(typename TileDataS0::DType) == 8) {
        using T = typename TileDataS0::DType;
        using I = typename TileDataS1::DType;
        Int64Gather<T, I, TileDataD::RowStride, TileDataS1::RowStride, TileDataD::ColStride, TileDataS1::ColStride>(
            (__ubuf__ T*)dst.data(), (__ubuf__ T*)src0.data(), (__ubuf__ I*)src1.data(), kValidRows, kValidCols);
    } else if constexpr (sizeof(typename TileDataS0::DType) == 4) {
        TGather_b32<TileDataD, TileDataS0, TileDataS1>(dst.data(), src0.data(), src1.data(), kValidCols, kValidRows);
    } else if constexpr (sizeof(typename TileDataS0::DType) == 2 && sizeof(typename TileDataS1::DType) == 2) {
        TGather_b16<TileDataD, TileDataS0, TileDataS1>(dst.data(), src0.data(), src1.data(), kValidCols, kValidRows);
    } else if constexpr (sizeof(typename TileDataS0::DType) == 2 && sizeof(typename TileDataS1::DType) == 4) {
        TGather_b16_bc<TileDataD, TileDataS0, TileDataS1>(dst.data(), src0.data(), src1.data(), kValidCols, kValidRows);
    } else {
        TGather_b8<TileDataD, TileDataS0, TileDataS1>(dst.data(), src0.data(), src1.data(), kValidCols, kValidRows);
    }
}

template <typename DstTileData, typename SrcTileData, MaskPattern maskPattern, auto gatherType = GatherAxis::GATHER_ROW>
__tf__ AICORE void TGather(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, unsigned validRow,
    unsigned validCol)
{
    using T = typename DstTileData::DType;
    // fp8 types (e4m3/e5m2/hifloat8) have no vlds/vsqz/vstur/vstar overloads on A5, but mask-pattern
    // gather is pure byte movement, so run them through the uint8_t path (both are 1-byte).
    constexpr bool isFp8 =
        std::is_same_v<T, float8_e4m3_t> || std::is_same_v<T, float8_e5m2_t> || std::is_same_v<T, hifloat8_t>;
    using TWork = std::conditional_t<isFp8, uint8_t, T>;
    constexpr unsigned srcStride = SrcTileData::RowStride;
    constexpr unsigned dstStride = DstTileData::RowStride;
    __ubuf__ TWork* dstPtr = (__ubuf__ TWork*)__cce_get_tile_ptr(dst);
    __ubuf__ TWork* srcPtr = (__ubuf__ TWork*)__cce_get_tile_ptr(src);
    constexpr uint16_t nElemPerVL = CCE_VL / sizeof(TWork);
    uint16_t repeatTimes = CeilDivision(validCol, nElemPerVL);

    __VEC_SCOPE__
    {
        RegTensor<TWork> srcReg;
        MaskReg loadMask;
        uint32_t maskValue = 0;
        if constexpr (gatherType == GatherAxis::GATHER_COL) {
            uint16_t stride = 0;
            constexpr auto distValue =
                std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<TWork, DistVST::DIST_NORM>())>();
            for (uint16_t i = 0; i < (uint16_t)validRow; ++i) {
                stride = GetStrideByMask<maskPattern, srcStride>(i);
                maskValue = validCol;
                for (uint16_t j = 0; j < repeatTimes; ++j) {
                    loadMask = CreatePredicate<TWork>(maskValue);
                    vlds(srcReg, srcPtr, stride + j * nElemPerVL, NORM);
                    vsts(srcReg, dstPtr, i * dstStride + j * nElemPerVL, distValue, loadMask);
                }
            }
        } else {
            constexpr uint8_t SPR_AR_VALUE = 74;
            constexpr auto sprValue = std::integral_constant<::Spr, static_cast<::Spr>(SPR_AR_VALUE)>();
            sprclr(sprValue);

            MaskReg dstPg0 = GetMaskVal<TWork, maskPattern>();
            RegTensor<TWork> dstReg;
            MaskReg executeMask;
            UnalignReg ureg;

            for (uint16_t i = 0; i < (uint16_t)validRow; ++i) {
                maskValue = validCol;
                for (uint16_t j = 0; j < repeatTimes; ++j) {
                    loadMask = CreatePredicate<TWork>(maskValue);
                    vlds(srcReg, srcPtr + i * srcStride, j * nElemPerVL, NORM);
                    pand(executeMask, dstPg0, loadMask, loadMask);
                    vsqz(dstReg, srcReg, executeMask, MODE_STORED);
                    vstur(ureg, dstReg, dstPtr, POST_UPDATE);
                }
            }
            vstar(ureg, dstPtr);
        }
    }
}

template <typename T, MaskPattern maskPattern, unsigned DstCols, unsigned SrcCols>
PTO_INTERNAL void Int64GatherPattern(__ubuf__ T* dst, __ubuf__ T* src, unsigned validRows, unsigned validCols)
{
    constexpr unsigned times = GetTimesByMask<maskPattern>();
    constexpr unsigned offset = Int64MaskPatternOffset<maskPattern>();
    constexpr unsigned elementsPerRepeat = CCE_VL / sizeof(T);
    unsigned outputValidCols = validCols > offset ? CeilDivision(validCols - offset, times) : 0;
    if (validRows == 0 || outputValidCols == 0) {
        return;
    }
    __ubuf__ uint32_t* dstPtr = (__ubuf__ uint32_t*)dst;
    __VEC_SCOPE__
    {
        constexpr uint8_t SPR_AR_VALUE = 74;
        constexpr auto sprValue = std::integral_constant<::Spr, static_cast<::Spr>(SPR_AR_VALUE)>();
        sprclr(sprValue);
        vector_u32 lane, elementIndex, lowIndex, highIndex, low, high, packed, unused, squeezed;
        UnalignReg ureg;
        vci((vector_s32&)lane, 0, INC_ORDER);
        uint16_t rows = validRows;
        for (uint16_t row = 0; row < rows; ++row) {
            __ubuf__ uint32_t* rowSrc = (__ubuf__ uint32_t*)src + row * SrcCols * 2;
            uint16_t colRepeats = CeilDivision(outputValidCols, elementsPerRepeat);
            uint32_t fullMaskCols = elementsPerRepeat;
            MaskReg allMask = plt_b32(fullMaskCols, POST_UPDATE);
            for (uint16_t colRepeat = 0; colRepeat < colRepeats; ++colRepeat) {
                uint32_t colOffset = colRepeat * elementsPerRepeat;
                uint32_t remainingCols = outputValidCols - colOffset;
                MaskReg validMask = plt_b32(remainingCols, POST_UPDATE);
                MaskReg repeatMask;
                pand(repeatMask, validMask, allMask, allMask);
                vadds(elementIndex, lane, colOffset, repeatMask, MODE_ZEROING);
                vmuls(elementIndex, elementIndex, static_cast<uint32_t>(times), repeatMask, MODE_ZEROING);
                vadds(elementIndex, elementIndex, static_cast<uint32_t>(offset), repeatMask, MODE_ZEROING);
                vadd(lowIndex, elementIndex, elementIndex, repeatMask, MODE_ZEROING);
                vadds(highIndex, lowIndex, 1u, repeatMask, MODE_ZEROING);
                vgather2(low, rowSrc, lowIndex, repeatMask);
                vgather2(high, rowSrc, highIndex, repeatMask);
                MaskReg wordMask, unusedMask;
                pintlv_b32(wordMask, unusedMask, repeatMask, repeatMask);
                vintlv(packed, unused, low, high);
                vsqz(squeezed, packed, wordMask, MODE_STORED);
                vstur(ureg, squeezed, dstPtr, POST_UPDATE);
            }
        }
        vstar(ureg, dstPtr);
    }
}

template <typename DstTileData, typename SrcTileData, MaskPattern maskPattern, auto gatherType = GatherAxis::GATHER_ROW>
PTO_INTERNAL void TGATHER_IMPL(DstTileData& dst, SrcTileData& src)
{
    using T = typename SrcTileData::DType;
    using U = typename DstTileData::DType;
    static_assert(
        std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t> || std::is_same_v<T, int8_t> ||
            std::is_same_v<T, uint8_t> || std::is_same_v<T, int16_t> || std::is_same_v<T, uint16_t> ||
            std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t> || std::is_same_v<T, half> ||
            std::is_same_v<T, bfloat16_t> || std::is_same_v<T, float> || std::is_same_v<T, float8_e4m3_t> ||
            std::is_same_v<T, float8_e5m2_t> || std::is_same_v<T, hifloat8_t>,
        "Fix: TGATHER Src data type must be int8_t/uint8_t/int16_t/uint16_t/int32_t/uint32_t/"
        "half/bfloat16_t/float/float8_e4m3_t/float8_e5m2_t/hifloat8_t.");
    static_assert(
        std::is_same_v<U, int64_t> || std::is_same_v<U, uint64_t> || std::is_same_v<U, int8_t> ||
            std::is_same_v<U, uint8_t> || std::is_same_v<U, int16_t> || std::is_same_v<U, uint16_t> ||
            std::is_same_v<U, int32_t> || std::is_same_v<U, uint32_t> || std::is_same_v<U, half> ||
            std::is_same_v<U, bfloat16_t> || std::is_same_v<U, float> || std::is_same_v<U, float8_e4m3_t> ||
            std::is_same_v<U, float8_e5m2_t> || std::is_same_v<U, hifloat8_t>,
        "Fix: TGATHER Dst data type must be int8_t/uint8_t/int16_t/uint16_t/int32_t/uint32_t/"
        "half/bfloat16_t/float/float8_e4m3_t/float8_e5m2_t/hifloat8_t.");
    static_assert((sizeof(U) == sizeof(T)), "Fix: TGATHER expect same type size for dst and src");
    static_assert(
        (DstTileData::Loc == TileType::Vec) && (SrcTileData::Loc == TileType::Vec), "Fix: TGATHER expect vec TileType");
    static_assert((DstTileData::isRowMajor && SrcTileData::isRowMajor), "Fix: TGATHER expect row major");
    unsigned rows = src.GetValidRow();
    unsigned cols = src.GetValidCol();
    if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
        static_assert(gatherType == GatherAxis::GATHER_ROW, "TGATHER B64 pattern currently supports row gather.");
        Int64GatherPattern<T, maskPattern, DstTileData::Cols, SrcTileData::Cols>(
            (__ubuf__ T*)dst.data(), (__ubuf__ T*)src.data(), rows, cols);
    } else {
        TGather<DstTileData, SrcTileData, maskPattern, gatherType>(dst.data(), src.data(), rows, cols);
    }
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
__tf__ AICORE void TGather_float_gt(
    typename TileDataD::TileDType __out__ dst, typename TileDataS::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ k_value, uint32_t offset, typename TileDataC::TileDType __in__ cdst,
    unsigned srcValidCol, unsigned srcValidRow, unsigned dstValidCol, unsigned dstValidRow)
{
    __ubuf__ typename TileDataS::DType* src0Ptr = (__ubuf__ typename TileDataS::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataC::DType* cdstPtr = (__ubuf__ typename TileDataC::DType*)__cce_get_tile_ptr(cdst);
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS1::DType* kvaluePtr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(k_value);

    constexpr unsigned elementsPerRepeat = CCE_VL / sizeof(typename TileDataS::DType);
    uint16_t repeatTimes = CeilDivision(srcValidCol, elementsPerRepeat);
    unsigned srcRowStride = TileDataS::RowStride;
    unsigned dstRowStride = TileDataD::RowStride;

    __VEC_SCOPE__
    {
        vector_bool preg_b32 = pset_b32(PAT_ALL);
        vector_align align_index;
        vector_s32 add_offset;
        vector_s32 index;
        sprclr(SPR_AR);
        vbr(add_offset, 0x00000040);
        MaskReg preg;

        for (uint16_t i = 0; i < (uint16_t)srcValidRow; ++i) {
            typename TileDataS1::DType k_scalar1 = *(kvaluePtr + i);
            // Typed K tile: thresholds are already float, so compare the f32 score directly
            // (no f32->s32 rounding); non-integer thresholds (0.5f) are directly expressible.
            constexpr bool kTyped = std::is_same_v<typename TileDataS1::DType, typename TileDataS::DType>;
            // Restart the element-index vector at this row's base so the squeezed indices are
            // offset + i * Cols + lane even when srcValidCol is not a multiple of the repeat width.
            vci(index, offset + i * TileDataS::Cols, INC_ORDER);
            uint32_t cols1 = (uint32_t)(srcValidCol);
            for (uint16_t j = 0; j < repeatTimes; ++j) {
                RegTensor<typename TileDataS::DType> score;
                vlds(score, src0Ptr, (i * TileDataS::Cols + j * elementsPerRepeat), NORM);

                // Mask the compare to the valid lanes of this repeat so tail lanes beyond
                // srcValidCol cannot match.
                uint32_t count = cols1 > elementsPerRepeat ? elementsPerRepeat : cols1;
                preg = CreatePredicate<uint32_t>(count);

                vector_bool pout_ge;
                vector_s32 sqz_index_out;
                if constexpr (kTyped) {
                    vcmps_gt(pout_ge, score, k_scalar1, preg);
                } else {
                    vector_s32 score_s32;
                    // f32->s32
                    vcvt(score_s32, score, preg_b32, ROUND_R, RS_DISABLE);
                    vcmps_gt(pout_ge, (vector_u32)score_s32, k_scalar1, preg);
                }
                vsqz(sqz_index_out, index, pout_ge, MODE_STORED);
                vstur(align_index, (vector_u32)sqz_index_out, (__ubuf__ uint32_t*)dstPtr, POST_UPDATE);
                vadd(index, index, add_offset, preg_b32, MODE_ZEROING);
                cols1 = cols1 > elementsPerRepeat ? cols1 - elementsPerRepeat : 0;
            }
            vstar(align_index, (__ubuf__ uint32_t*)dstPtr);
            sprsts(SPR_AR, cdstPtr, i * sizeof(typename TileDataC::DType));
            sprclr(SPR_AR);
            dstPtr = dstPtr + TileDataD::Cols;
        }
    }
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
__tf__ AICORE void TGather_float_eq(
    typename TileDataD::TileDType __out__ dst, typename TileDataS::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ k_value, uint32_t offset, typename TileDataC::TileDType __in__ cdst,
    unsigned srcValidCol, unsigned srcValidRow, unsigned dstValidCol, unsigned dstValidRow)
{
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS::DType* src0Ptr = (__ubuf__ typename TileDataS::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataC::DType* cdstPtr = (__ubuf__ typename TileDataC::DType*)__cce_get_tile_ptr(cdst);
    __ubuf__ typename TileDataS1::DType* kvaluePtr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(k_value);

    using T = typename TileDataD::DType;
    constexpr unsigned elementsPerRepeat = CCE_VL / sizeof(typename TileDataS::DType);
    uint16_t repeatTimes = CeilDivision(srcValidCol, elementsPerRepeat);

    __VEC_SCOPE__
    {
        vector_bool preg_b32 = pset_b32(PAT_ALL);
        vector_align align_index;
        vector_s32 index;
        vector_s32 add_offset;
        MaskReg preg;
        vbr(add_offset, 0x00000040);
        sprclr(SPR_AR);

        for (uint16_t i = 0; i < (uint16_t)srcValidRow; ++i) {
            uint32_t cols1 = (uint32_t)(srcValidCol);
            typename TileDataS1::DType k_scalar1 = *(kvaluePtr + i);
            // Typed K tile: thresholds are already float, so compare the f32 score directly
            // (no f32->s32 rounding); non-integer thresholds are directly expressible.
            constexpr bool kTyped = std::is_same_v<typename TileDataS1::DType, typename TileDataS::DType>;
            // Restart the element-index vector at this row's base so the squeezed indices are
            // offset + i * Cols + lane even when srcValidCol is not a multiple of the repeat width.
            vci(index, offset + i * TileDataS::Cols, INC_ORDER);
            for (uint16_t j = 0; j < repeatTimes; ++j) {
                RegTensor<typename TileDataS::DType> score;
                vlds(score, src0Ptr, (i * TileDataS::Cols + j * elementsPerRepeat), NORM);

                uint32_t count = (cols1 > elementsPerRepeat) ? elementsPerRepeat : cols1;
                preg = CreatePredicate<typename TileDataS::DType>(count);

                vector_bool pout_eq;
                vector_s32 sqz_index_out;
                if constexpr (kTyped) {
                    vcmps_eq(pout_eq, score, k_scalar1, preg);
                } else {
                    vector_s32 score_s32;
                    vcvt(score_s32, score, preg_b32, ROUND_R, RS_DISABLE);
                    vcmps_eq(pout_eq, (vector_u32)score_s32, k_scalar1, preg);
                }
                vsqz(sqz_index_out, index, pout_eq, MODE_STORED);
                vadd(index, index, add_offset, preg_b32, MODE_ZEROING);
                vstur(align_index, (vector_u32)sqz_index_out, (__ubuf__ uint32_t*)dstPtr, POST_UPDATE);
                cols1 -= elementsPerRepeat;
            }
            vstar(align_index, (__ubuf__ uint32_t*)dstPtr);
            sprsts(SPR_AR, cdstPtr, i * sizeof(typename TileDataC::DType));
            sprclr(SPR_AR);
            dstPtr = dstPtr + TileDataD::Cols;
        }
    }
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
__tf__ AICORE void TGather_b32_gt(
    typename TileDataD::TileDType __out__ dst, typename TileDataS::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ k_value, uint32_t offset, typename TileDataC::TileDType __in__ cdst,
    unsigned srcValidCol, unsigned srcValidRow, unsigned dstValidCol, unsigned dstValidRow)
{
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS::DType* src0Ptr = (__ubuf__ typename TileDataS::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataC::DType* cdstPtr = (__ubuf__ typename TileDataC::DType*)__cce_get_tile_ptr(cdst);
    __ubuf__ typename TileDataS1::DType* kvaluePtr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(k_value);

    constexpr unsigned elementsPerRepeat = CCE_VL / sizeof(typename TileDataS::DType);
    uint16_t repeatTimes = CeilDivision(srcValidCol, elementsPerRepeat);
    unsigned srcRowStride = TileDataS::RowStride;
    unsigned dstRowStride = TileDataD::RowStride;

    __VEC_SCOPE__
    {
        vector_bool preg_b32 = pset_b32(PAT_ALL);
        vector_s32 add_offset;
        vector_align align_index1;
        vector_s32 index1;
        MaskReg preg;
        sprclr(SPR_AR);
        vbr(add_offset, 0x00000040);

        for (uint16_t i = 0; i < (uint16_t)srcValidRow; ++i) {
            typename TileDataS1::DType k_scalar = *(kvaluePtr + i);
            // Restart the element-index vector at this row's base so the squeezed indices are
            // offset + i * Cols + lane even when srcValidCol is not a multiple of the repeat width.
            vci(index1, offset + i * TileDataS::Cols, INC_ORDER);
            uint32_t cols1 = (uint32_t)(srcValidCol);
            for (uint16_t j = 0; j < repeatTimes; ++j) {
                RegTensor<typename TileDataS::DType> score;
                vlds(score, src0Ptr, (i * TileDataS::Cols + j * elementsPerRepeat), NORM);

                // Mask the compare to the valid lanes of this repeat so tail lanes beyond
                // srcValidCol cannot match.
                uint32_t count = cols1 > elementsPerRepeat ? elementsPerRepeat : cols1;
                preg = CreatePredicate<uint32_t>(count);

                vector_bool pout_ge;
                vector_s32 sqz_index_out;
                vcmps_gt(pout_ge, score, k_scalar, preg);
                vsqz(sqz_index_out, index1, pout_ge, MODE_STORED);
                vstur(align_index1, (vector_u32)sqz_index_out, (__ubuf__ uint32_t*)dstPtr, POST_UPDATE);
                vadd(index1, index1, add_offset, preg_b32, MODE_ZEROING);
                cols1 = cols1 > elementsPerRepeat ? cols1 - elementsPerRepeat : 0;
            }
            vstar(align_index1, (__ubuf__ uint32_t*)dstPtr);
            sprsts(SPR_AR, cdstPtr, i * sizeof(typename TileDataC::DType));
            sprclr(SPR_AR);
            dstPtr = dstPtr + TileDataD::Cols;
        }
    }
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
__tf__ AICORE void TGather_b32_eq(
    typename TileDataD::TileDType __out__ dst, typename TileDataS::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ k_value, uint32_t offset, typename TileDataC::TileDType __in__ cdst,
    unsigned srcValidCol, unsigned srcValidRow, unsigned dstValidCol, unsigned dstValidRow)
{
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS::DType* src0Ptr = (__ubuf__ typename TileDataS::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataS1::DType* kvaluePtr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(k_value);
    __ubuf__ typename TileDataC::DType* cdstPtr = (__ubuf__ typename TileDataC::DType*)__cce_get_tile_ptr(cdst);

    using T = typename TileDataD::DType;
    constexpr unsigned elementsPerRepeat = CCE_VL / sizeof(typename TileDataS::DType);
    uint16_t repeatTimes = CeilDivision(srcValidCol, elementsPerRepeat);

    __VEC_SCOPE__
    {
        vector_bool preg_b32 = pset_b32(PAT_ALL);
        vector_align align_index2;
        vector_s32 index2;
        vector_s32 add_offset;
        vbr(add_offset, 0x00000040);
        sprclr(SPR_AR);
        MaskReg preg;

        for (uint16_t i = 0; i < (uint16_t)srcValidRow; ++i) {
            typename TileDataS1::DType k_scalar = *(kvaluePtr + i);
            // Restart the element-index vector at this row's base so the squeezed indices are
            // offset + i * Cols + lane even when srcValidCol is not a multiple of the repeat width.
            vci(index2, offset + i * TileDataS::Cols, INC_ORDER);
            uint32_t cols1 = (uint32_t)(srcValidCol);
            for (uint16_t j = 0; j < repeatTimes; ++j) {
                RegTensor<typename TileDataS::DType> score;
                vlds(score, src0Ptr, (i * TileDataS::Cols + j * elementsPerRepeat), NORM);

                // Mask the compare to the valid lanes of this repeat so tail lanes beyond
                // srcValidCol cannot match.
                uint32_t count = cols1 > elementsPerRepeat ? elementsPerRepeat : cols1;
                preg = CreatePredicate<uint32_t>(count);

                vector_bool pout_eq;
                vector_s32 sqz_index_out;
                vcmps_eq(pout_eq, score, k_scalar, preg);
                vsqz(sqz_index_out, index2, pout_eq, MODE_STORED);
                vadd(index2, index2, add_offset, preg_b32, MODE_ZEROING);
                vstur(align_index2, (vector_u32)sqz_index_out, (__ubuf__ uint32_t*)dstPtr, POST_UPDATE);
                cols1 = cols1 > elementsPerRepeat ? cols1 - elementsPerRepeat : 0;
            }
            vstar(align_index2, (__ubuf__ uint32_t*)dstPtr);
            sprsts(SPR_AR, cdstPtr, i * sizeof(typename TileDataC::DType));
            sprclr(SPR_AR);
            dstPtr = dstPtr + TileDataD::Cols;
        }
    }
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
__tf__ AICORE void TGather_b16_gt(
    typename TileDataD::TileDType __out__ dst, typename TileDataS::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ k_value, uint32_t offset, typename TileDataC::TileDType __in__ cdst,
    unsigned srcValidCol, unsigned srcValidRow, unsigned dstValidCol, unsigned dstValidRow)
{
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS::DType* src0Ptr = (__ubuf__ typename TileDataS::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataC::DType* cdstPtr = (__ubuf__ typename TileDataC::DType*)__cce_get_tile_ptr(cdst);
    __ubuf__ typename TileDataS1::DType* kvaluePtr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(k_value);

    unsigned dstStride = TileDataD::Cols;
    constexpr unsigned elementsPerRepeat = CCE_VL / sizeof(typename TileDataD::DType);
    uint16_t repeatTimes = CeilDivision(srcValidCol, elementsPerRepeat);

    __VEC_SCOPE__
    {
        vector_bool preg_b16 = pset_b16(PAT_ALL);
        vector_s32 add_offset;
        vector_align align_index;
        vector_u32 mask_k;
        vector_s32 index;

        vbr(add_offset, 0x00000040);
        sprclr(SPR_AR);

        for (uint16_t i = 0; i < (uint16_t)srcValidRow; ++i) {
            typename TileDataS1::DType k_scalar = *(kvaluePtr + i);
            float k_value_f32 = (float)k_scalar;
            vbr(mask_k, k_value_f32);
            // Restart the element-index vector at this row's base so the squeezed indices are
            // offset + i * Cols + lane; a full-register compare would otherwise run past
            // srcValidCol into the next row's data with the current row's threshold.
            vci(index, offset + i * TileDataS::Cols, INC_ORDER);
            uint32_t cols1 = srcValidCol;
            for (uint16_t j = 0; j < repeatTimes; ++j) {
                vector_u16 score;
                vlds(score, (__ubuf__ uint16_t*)src0Ptr, (i * TileDataS::Cols + j * elementsPerRepeat), UNPK_B16);

                // Mask the compare to the valid lanes of this repeat so tail lanes beyond
                // srcValidCol cannot match.
                uint32_t count = cols1 > elementsPerRepeat ? elementsPerRepeat : cols1;
                MaskReg pregCmp = CreatePredicate<uint32_t>(count);

                vector_bool pout_ge;
                vector_s32 sqz_index_out;
                vcmp_gt(pout_ge, (vector_u32)score, mask_k, pregCmp);
                vsqz(sqz_index_out, index, pout_ge, MODE_STORED);
                vstur(align_index, (vector_u32)sqz_index_out, (__ubuf__ uint32_t*)dstPtr, POST_UPDATE);
                vector_bool pregAll = pset_b32(PAT_ALL);
                vadd(index, index, add_offset, pregAll, MODE_ZEROING);
                cols1 = cols1 > elementsPerRepeat ? cols1 - elementsPerRepeat : 0;
            }
            vstar(align_index, (__ubuf__ uint32_t*)dstPtr);
            sprsts(SPR_AR, cdstPtr, i * sizeof(typename TileDataC::DType));
            sprclr(SPR_AR);
            dstPtr = dstPtr + dstStride;
        }
    }
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
__tf__ AICORE void TGather_b16_eq(
    typename TileDataD::TileDType __out__ dst, typename TileDataS::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ k_value, uint32_t offset, typename TileDataC::TileDType __in__ cdst,
    unsigned srcValidCol, unsigned srcValidRow, unsigned dstValidCol, unsigned dstValidRow)
{
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS::DType* src0Ptr = (__ubuf__ typename TileDataS::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataC::DType* cdstPtr = (__ubuf__ typename TileDataC::DType*)__cce_get_tile_ptr(cdst);
    __ubuf__ typename TileDataS1::DType* kvaluePtr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(k_value);

    constexpr unsigned elementsPerRepeat = CCE_VL / sizeof(typename TileDataD::DType);
    uint16_t repeatTimes = CeilDivision(srcValidCol, elementsPerRepeat);

    __VEC_SCOPE__
    {
        vector_bool preg_b16 = pset_b16(PAT_ALL);
        vector_align align_index;
        vector_u32 mask_k;

        vector_s32 index;
        vector_s32 idx_offset;
        vbr(idx_offset, 0x00000040);
        sprclr(SPR_AR);

        for (uint16_t i = 0; i < (uint16_t)srcValidRow; ++i) {
            typename TileDataS1::DType k_scalar = *(kvaluePtr + i);
            float k_value_f32 = (float)k_scalar;
            vbr(mask_k, k_value_f32);
            // Restart the element-index vector at this row's base so the squeezed indices are
            // offset + i * Cols + lane; a full-register compare would otherwise run past
            // srcValidCol into the next row's data with the current row's threshold.
            vci(index, offset + i * TileDataS::Cols, INC_ORDER);
            uint32_t cols1 = srcValidCol;

            for (uint16_t j = 0; j < repeatTimes; ++j) {
                vector_u16 score;
                vlds(score, (__ubuf__ uint16_t*)src0Ptr, (i * TileDataS::Cols + j * elementsPerRepeat), UNPK_B16);

                // Mask the compare to the valid lanes of this repeat so tail lanes beyond
                // srcValidCol cannot match.
                uint32_t count = cols1 > elementsPerRepeat ? elementsPerRepeat : cols1;
                MaskReg pregCmp = CreatePredicate<uint32_t>(count);

                vector_bool pout_eq;
                vector_s32 sqz_index_out;
                vcmp_eq(pout_eq, (vector_u32)score, mask_k, pregCmp);
                vsqz(sqz_index_out, index, pout_eq, MODE_STORED);
                vstur(align_index, (vector_u32)sqz_index_out, (__ubuf__ uint32_t*)dstPtr, POST_UPDATE);
                vector_bool pregAll = pset_b32(PAT_ALL);
                vadd(index, index, idx_offset, pregAll, MODE_ZEROING);
                cols1 = cols1 > elementsPerRepeat ? cols1 - elementsPerRepeat : 0;
            }
            vstar(align_index, (__ubuf__ uint32_t*)dstPtr);
            sprsts(SPR_AR, cdstPtr, i * sizeof(typename TileDataC::DType));
            sprclr(SPR_AR);
            dstPtr = dstPtr + TileDataD::Cols;
        }
    }
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
__tf__ AICORE void TGather_half_gt(
    typename TileDataD::TileDType __out__ dst, typename TileDataS::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ k_value, uint32_t offset, typename TileDataC::TileDType __in__ cdst,
    unsigned srcValidCol, unsigned srcValidRow, unsigned dstValidCol, unsigned dstValidRow)
{
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS::DType* src0Ptr = (__ubuf__ typename TileDataS::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataC::DType* cdstPtr = (__ubuf__ typename TileDataC::DType*)__cce_get_tile_ptr(cdst);
    __ubuf__ typename TileDataS1::DType* kvaluePtr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(k_value);

    constexpr unsigned elementsPerRepeat = CCE_VL / sizeof(typename TileDataD::DType);
    uint16_t repeatTimes = CeilDivision(srcValidCol, elementsPerRepeat);
    unsigned srcRowStride = TileDataS::RowStride;
    unsigned dstRowStride = TileDataD::RowStride;

    __VEC_SCOPE__
    {
        vector_bool preg_b16 = pset_b16(PAT_ALL);
        vector_align align_index;
        vector_f32 mask_k;
        vector_s32 index;
        vector_s16 mask_k_b16;

        vector_s32 index_offset;
        vbr(index_offset, 0x00000040);
        sprclr(SPR_AR);

        for (uint16_t i = 0; i < (uint16_t)srcValidRow; ++i) {
            typename TileDataS1::DType k_scalar = *(kvaluePtr + i);
            // Typed K tile: thresholds are already half, broadcast the value as f16 and convert
            // f16->f32 with the vector pipe; non-integer thresholds (0.5h) are directly expressible.
            if constexpr (std::is_same_v<typename TileDataS1::DType, typename TileDataS::DType>) {
                vector_f16 mask_k_f16;
                vbr(mask_k_f16, k_scalar);
                vcvt(mask_k, mask_k_f16, preg_b16, PART_EVEN);
            } else {
                vbr(mask_k_b16, k_scalar);
                vcvt(mask_k, mask_k_b16, preg_b16, PART_EVEN);
            }
            // Restart the element-index vector at this row's base so the squeezed indices are
            // offset + i * Cols + lane; a full-register compare would otherwise run past
            // srcValidCol into the next row's data with the current row's threshold.
            vci(index, offset + i * TileDataS::Cols, INC_ORDER);
            uint32_t cols1 = srcValidCol;
            for (uint16_t j = 0; j < repeatTimes; ++j) {
                vector_f16 score;
                vector_f32 score_f32;
                vlds(score, (__ubuf__ half*)src0Ptr, (i * TileDataS::Cols + j * elementsPerRepeat), UNPK_B16);
                vcvt(score_f32, score, preg_b16, PART_EVEN);

                // Mask the compare to the valid lanes of this repeat so tail lanes beyond
                // srcValidCol cannot match.
                uint32_t count = cols1 > elementsPerRepeat ? elementsPerRepeat : cols1;
                MaskReg pregCmp = CreatePredicate<uint32_t>(count);

                vector_bool pout_ge;
                vector_s32 sqz_index_out;

                vcmp_gt(pout_ge, score_f32, mask_k, pregCmp);
                vsqz(sqz_index_out, index, pout_ge, MODE_STORED);

                vstur(align_index, (vector_u32)sqz_index_out, (__ubuf__ uint32_t*)dstPtr, POST_UPDATE);
                vector_bool pregAll = pset_b32(PAT_ALL);
                vadd(index, index, index_offset, pregAll, MODE_ZEROING);
                cols1 = cols1 > elementsPerRepeat ? cols1 - elementsPerRepeat : 0;
            }
            vstar(align_index, (__ubuf__ uint32_t*)dstPtr);
            sprsts(SPR_AR, cdstPtr, i * sizeof(typename TileDataC::DType));
            sprclr(SPR_AR);
            dstPtr = dstPtr + TileDataD::Cols;
        }
    }
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
__tf__ AICORE void TGather_half_eq(
    typename TileDataD::TileDType __out__ dst, typename TileDataS::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ k_value, uint32_t offset, typename TileDataC::TileDType __in__ cdst,
    unsigned srcValidCol, unsigned srcValidRow, unsigned dstValidCol, unsigned dstValidRow)
{
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS::DType* src0Ptr = (__ubuf__ typename TileDataS::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataC::DType* cdstPtr = (__ubuf__ typename TileDataC::DType*)__cce_get_tile_ptr(cdst);
    __ubuf__ typename TileDataS1::DType* kvaluePtr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(k_value);

    unsigned TShape1 = TileDataD::Cols;
    using T = typename TileDataD::DType;
    constexpr unsigned elementsPerRepeat = CCE_VL / sizeof(typename TileDataD::DType);
    uint16_t repeatTimes = CeilDivision(srcValidCol, elementsPerRepeat);

    __VEC_SCOPE__
    {
        vector_bool preg_b32 = pset_b32(PAT_ALL);
        vector_bool preg_b32_half = pset_b32(PAT_H);
        vector_bool preg_b16 = pset_b16(PAT_ALL);
        vector_s32 add_offset;
        vector_align align_index;
        vector_f32 mask_k;
        vector_s16 mask_k_b16;

        vector_s32 index;
        vbr(add_offset, 0x00000040);
        sprclr(SPR_AR);

        for (uint16_t i = 0; i < (uint16_t)srcValidRow; ++i) {
            typename TileDataS1::DType k_scalar = *(kvaluePtr + i);
            // Typed K tile: thresholds are already half, broadcast the value as f16 and convert
            // f16->f32 with the vector pipe; non-integer thresholds (0.5h) are directly expressible.
            if constexpr (std::is_same_v<typename TileDataS1::DType, typename TileDataS::DType>) {
                vector_f16 mask_k_f16;
                vbr(mask_k_f16, k_scalar);
                vcvt(mask_k, mask_k_f16, preg_b16, PART_EVEN);
            } else {
                vbr(mask_k_b16, k_scalar);
                vcvt(mask_k, mask_k_b16, preg_b16, PART_EVEN);
            }
            // Restart the element-index vector at this row's base so the squeezed indices are
            // offset + i * Cols + lane even when srcValidCol is not a multiple of the repeat width.
            vci(index, offset + i * TileDataS::Cols, INC_ORDER);
            uint32_t cols1 = srcValidCol;

            for (uint16_t j = 0; j < repeatTimes; ++j) {
                vector_f16 score;
                vlds(score, (__ubuf__ half*)src0Ptr, (i * TileDataS::Cols + j * elementsPerRepeat), UNPK_B16);
                vector_f32 score_f32;
                vcvt(score_f32, score, preg_b16, PART_EVEN);

                vector_bool pout_eq;
                vector_s32 sqz_index_out;

                // Mask the compare to the valid lanes of this repeat so tail lanes beyond
                // srcValidCol cannot match.
                uint32_t count = cols1 > elementsPerRepeat ? elementsPerRepeat : cols1;
                MaskReg pregCmp = CreatePredicate<uint32_t>(count);

                vcmp_eq(pout_eq, score_f32, mask_k, pregCmp);
                vsqz(sqz_index_out, index, pout_eq, MODE_STORED);
                vstur(align_index, (vector_u32)sqz_index_out, (__ubuf__ uint32_t*)dstPtr, POST_UPDATE);
                vector_bool pregAll = pset_b32(PAT_ALL);
                vadd(index, index, add_offset, pregAll, MODE_ZEROING);
                cols1 = cols1 > elementsPerRepeat ? cols1 - elementsPerRepeat : 0;
            }
            vstar(align_index, (__ubuf__ uint32_t*)dstPtr);
            sprsts(SPR_AR, cdstPtr, i * sizeof(typename TileDataC::DType));
            sprclr(SPR_AR);
            dstPtr = dstPtr + TShape1;
        }
    }
}

PTO_INTERNAL void cmpGtSqzStore(
    RegTensor<uint32_t> score_u32, vector_u32 mask_k, vector_bool pregCmp, vector_s32& index, vector_s32 add_offset,
    vector_align& align_index, __ubuf__ uint32_t* dstPtr)
{
    vector_bool pout_ge;
    vector_s32 sqz_index_out;
    vcmp_gt(pout_ge, (vector_u32)score_u32, mask_k, pregCmp);
    vsqz(sqz_index_out, index, pout_ge, MODE_STORED);
    vstur(align_index, (vector_u32)sqz_index_out, dstPtr, POST_UPDATE);
    // Advance every lane so the next chunk keeps sequential element indices even when
    // pregCmp masks off tail lanes (valid-col boundary inside a repeat).
    vector_bool pregAll = pset_b32(PAT_ALL);
    vadd(index, index, add_offset, pregAll, MODE_ZEROING);
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
__tf__ AICORE void TGather_b8_gt(
    typename TileDataD::TileDType __out__ dst, typename TileDataS::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ k_value, uint32_t offset, typename TileDataC::TileDType __in__ cdst,
    unsigned srcValidCol, unsigned srcValidRow, unsigned dstValidCol, unsigned dstValidRow)
{
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS::DType* src0Ptr = (__ubuf__ typename TileDataS::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataC::DType* cdstPtr = (__ubuf__ typename TileDataC::DType*)__cce_get_tile_ptr(cdst);
    __ubuf__ typename TileDataS1::DType* kvaluePtr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(k_value);

    constexpr unsigned srcElementsPerRepeat = CCE_VL / sizeof(uint16_t);
    uint16_t repeatTimes = CeilDivision(srcValidCol, srcElementsPerRepeat);

    __VEC_SCOPE__
    {
        vector_bool preg_b32 = pset_b32(PAT_ALL);
        vector_bool preg_b8 = pset_b8(PAT_ALL);
        vector_s32 add_offset;
        vector_align align_index;
        vector_u32 mask_k;
        vector_s32 index;

        vbr(add_offset, 0x00000040);
        sprclr(SPR_AR);

        RegTensor<uint8_t> v_zero;
        vdup(v_zero, 0, preg_b8, MODE_ZEROING);

        for (uint16_t i = 0; i < (uint16_t)srcValidRow; ++i) {
            typename TileDataS1::DType k_scalar = *(kvaluePtr + i);
            float k_value_f32 = (float)(int32_t)k_scalar;
            vbr(mask_k, k_value_f32);
            // Restart the element-index vector at this row's base so the squeezed indices are
            // offset + i * Cols + lane; a full-register compare would otherwise run past
            // srcValidCol into the next row's data with the current row's threshold.
            vci(index, offset + i * TileDataS::Cols, INC_ORDER);
            uint32_t cols1 = srcValidCol;
            for (uint16_t j = 0; j < repeatTimes; ++j) {
                RegTensor<uint8_t> v_input_0;
                vlds(v_input_0, (__ubuf__ uint8_t*)src0Ptr, (i * TileDataS::Cols + j * srcElementsPerRepeat), UNPK_B8);

                RegTensor<uint8_t> v_input_1, v_input_2;
                vintlv(v_input_1, v_input_2, v_input_0, v_zero);

                RegTensor<uint32_t> score_u32_0, score_u32_1;
                vcvt(score_u32_0, v_input_1, preg_b8, PART_P0);
                vcvt(score_u32_1, v_input_2, preg_b8, PART_P0);

                // Each interleaved half covers 64 elements; mask the compare to the valid
                // lanes of this row so tail lanes beyond srcValidCol cannot match.
                uint32_t cnt0 = cols1 > 64 ? 64 : cols1;
                MaskReg pregCmp0 = CreatePredicate<uint32_t>(cnt0);
                cmpGtSqzStore(
                    score_u32_0, mask_k, pregCmp0, index, add_offset, align_index, (__ubuf__ uint32_t*)dstPtr);

                uint32_t cnt1 = cols1 > 64 ? ((cols1 - 64) > 64 ? 64 : (cols1 - 64)) : 0;
                MaskReg pregCmp1 = CreatePredicate<uint32_t>(cnt1);
                cmpGtSqzStore(
                    score_u32_1, mask_k, pregCmp1, index, add_offset, align_index, (__ubuf__ uint32_t*)dstPtr);

                cols1 = cols1 > srcElementsPerRepeat ? cols1 - srcElementsPerRepeat : 0;
            }
            vstar(align_index, (__ubuf__ uint32_t*)dstPtr);
            sprsts(SPR_AR, cdstPtr, i * sizeof(typename TileDataC::DType));
            sprclr(SPR_AR);
            dstPtr = dstPtr + TileDataD::Cols;
        }
    }
}

PTO_INTERNAL void cmpEqSqzStore(
    RegTensor<uint32_t> score_u32, vector_u32 mask_k, vector_bool pregCmp, vector_s32& index, vector_s32 add_offset,
    vector_align& align_index, __ubuf__ uint32_t* dstPtr)
{
    vector_bool pout_eq;
    vector_s32 sqz_index_out;
    vcmp_eq(pout_eq, (vector_u32)score_u32, mask_k, pregCmp);
    vsqz(sqz_index_out, index, pout_eq, MODE_STORED);
    vstur(align_index, (vector_u32)sqz_index_out, dstPtr, POST_UPDATE);
    // Advance every lane so the next chunk keeps sequential element indices even when
    // pregCmp masks off tail lanes (valid-col boundary inside a repeat).
    vector_bool pregAll = pset_b32(PAT_ALL);
    vadd(index, index, add_offset, pregAll, MODE_ZEROING);
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
__tf__ AICORE void TGather_b8_eq(
    typename TileDataD::TileDType __out__ dst, typename TileDataS::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ k_value, uint32_t offset, typename TileDataC::TileDType __in__ cdst,
    unsigned srcValidCol, unsigned srcValidRow, unsigned dstValidCol, unsigned dstValidRow)
{
    __ubuf__ typename TileDataD::DType* dstPtr = (__ubuf__ typename TileDataD::DType*)__cce_get_tile_ptr(dst);
    __ubuf__ typename TileDataS::DType* src0Ptr = (__ubuf__ typename TileDataS::DType*)__cce_get_tile_ptr(src0);
    __ubuf__ typename TileDataC::DType* cdstPtr = (__ubuf__ typename TileDataC::DType*)__cce_get_tile_ptr(cdst);
    __ubuf__ typename TileDataS1::DType* kvaluePtr = (__ubuf__ typename TileDataS1::DType*)__cce_get_tile_ptr(k_value);

    constexpr unsigned srcElementsPerRepeat = CCE_VL / sizeof(uint16_t);
    uint16_t repeatTimes2 = CeilDivision(srcValidCol, srcElementsPerRepeat);

    __VEC_SCOPE__
    {
        vector_bool preg_b8 = pset_b8(PAT_ALL);
        vector_s32 add_offset;
        vector_align align_index;
        vector_s32 index;
        vector_u32 mask_k;

        vbr(add_offset, 0x00000040);
        sprclr(SPR_AR);

        RegTensor<uint8_t> v_zero;
        vdup(v_zero, 0, preg_b8, MODE_ZEROING);

        for (uint16_t i = 0; i < (uint16_t)srcValidRow; ++i) {
            typename TileDataS1::DType k_scalar2 = *(kvaluePtr + i);
            float k_value_f32 = (float)(int32_t)k_scalar2;
            vbr(mask_k, k_value_f32);
            // Restart the element-index vector at this row's base; a full-register compare
            // would otherwise run past srcValidCol into the next row's data.
            vci(index, offset + i * TileDataS::Cols, INC_ORDER);
            uint32_t cols1 = srcValidCol;
            for (uint16_t j = 0; j < repeatTimes2; ++j) {
                RegTensor<uint8_t> v_input_0;
                vlds(v_input_0, (__ubuf__ uint8_t*)src0Ptr, (i * TileDataS::Cols + j * srcElementsPerRepeat), UNPK_B8);

                RegTensor<uint8_t> v_input1, v_input2;
                vintlv(v_input1, v_input2, v_input_0, v_zero);

                RegTensor<uint32_t> score_u32_0, score_u32_1;
                vcvt(score_u32_0, v_input1, preg_b8, PART_P0);
                vcvt(score_u32_1, v_input2, preg_b8, PART_P0);

                // Each interleaved half covers 64 elements; mask the compare to the valid
                // lanes of this row so tail lanes beyond srcValidCol cannot match.
                uint32_t cnt0 = cols1 > 64 ? 64 : cols1;
                MaskReg pregCmp0 = CreatePredicate<uint32_t>(cnt0);
                cmpEqSqzStore(
                    score_u32_0, mask_k, pregCmp0, index, add_offset, align_index, (__ubuf__ uint32_t*)dstPtr);

                uint32_t cnt1 = cols1 > 64 ? ((cols1 - 64) > 64 ? 64 : (cols1 - 64)) : 0;
                MaskReg pregCmp1 = CreatePredicate<uint32_t>(cnt1);
                cmpEqSqzStore(
                    score_u32_1, mask_k, pregCmp1, index, add_offset, align_index, (__ubuf__ uint32_t*)dstPtr);

                cols1 = cols1 > srcElementsPerRepeat ? cols1 - srcElementsPerRepeat : 0;
            }
            vstar(align_index, (__ubuf__ uint32_t*)dstPtr);
            sprsts(SPR_AR, cdstPtr, i * sizeof(typename TileDataC::DType));
            sprclr(SPR_AR);
            dstPtr = dstPtr + TileDataD::Cols;
        }
    }
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
AICORE void TGather_cmp_gt(
    typename TileDataD::TileDType dst, typename TileDataS::TileDType src0, typename TileDataC::TileDType cdst,
    typename TileDataS1::TileDType k_value, uint32_t offset, unsigned srcValidCol, unsigned srcValidRow,
    unsigned dstValidCol, unsigned dstValidRow)
{
    if constexpr (sizeof(typename TileDataS::DType) == 1) {
        TGather_b8_gt<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, k_value, offset, cdst, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    } else if constexpr (std::is_same_v<typename TileDataS::DType, float>) {
        TGather_float_gt<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, k_value, offset, cdst, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    } else if constexpr (sizeof(typename TileDataS::DType) == 4) {
        TGather_b32_gt<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, k_value, offset, cdst, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    } else if constexpr (std::is_same_v<typename TileDataS::DType, half>) {
        TGather_half_gt<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, k_value, offset, cdst, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    } else if constexpr (
        std::is_same_v<typename TileDataS::DType, int16_t> || std::is_same_v<typename TileDataS::DType, uint16_t>) {
        // b16 GT compares zero-extended lanes in the u32 domain, which is exact for uint16
        // (issue #13: uint16 GT used to fall into the EQ catch-all and silently return EQ results).
        TGather_b16_gt<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, k_value, offset, cdst, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    } else {
        // Unreachable for every dtype x cmpMode pair allowed by TGATHER_IMPL's static_asserts; a hard
        // error here keeps new combinations from silently degrading to EQ again.
        static_assert(
            sizeof(typename TileDataS::DType) == 0, "Fix: TGATHER unsupported src dtype x cmpMode combination.");
    }
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
AICORE void TGather_cmp_eq(
    typename TileDataD::TileDType dst, typename TileDataS::TileDType src0, typename TileDataC::TileDType cdst,
    typename TileDataS1::TileDType k_value, uint32_t offset, unsigned srcValidCol, unsigned srcValidRow,
    unsigned dstValidCol, unsigned dstValidRow)
{
    if constexpr (sizeof(typename TileDataS::DType) == 1) {
        TGather_b8_eq<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, k_value, offset, cdst, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    } else if constexpr (std::is_same_v<typename TileDataS::DType, float>) {
        TGather_float_eq<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, k_value, offset, cdst, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    } else if constexpr (sizeof(typename TileDataS::DType) == 4) {
        TGather_b32_eq<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, k_value, offset, cdst, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    } else if constexpr (std::is_same_v<typename TileDataS::DType, half>) {
        TGather_half_eq<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, k_value, offset, cdst, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    } else if constexpr (
        std::is_same_v<typename TileDataS::DType, int16_t> || std::is_same_v<typename TileDataS::DType, uint16_t>) {
        TGather_b16_eq<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, k_value, offset, cdst, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    } else {
        // Unreachable for every dtype x cmpMode pair allowed by TGATHER_IMPL's static_asserts; a hard
        // error here keeps new combinations from silently degrading to EQ again.
        static_assert(
            sizeof(typename TileDataS::DType) == 0, "Fix: TGATHER unsupported src dtype x cmpMode combination.");
    }
}

template <typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, CmpMode cmpMode>
AICORE void TGather_cmp(
    typename TileDataD::TileDType dst, typename TileDataS::TileDType src0, typename TileDataC::TileDType cdst,
    typename TileDataS1::TileDType k_value, uint32_t offset, unsigned srcValidCol, unsigned srcValidRow,
    unsigned dstValidCol, unsigned dstValidRow)
{
    if constexpr (cmpMode == CmpMode::GT) {
        TGather_cmp_gt<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, cdst, k_value, offset, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    } else {
        TGather_cmp_eq<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
            dst, src0, cdst, k_value, offset, srcValidCol, srcValidRow, dstValidCol, dstValidRow);
    }
}

template <
    typename TileDataD, typename TileDataS, typename TileDataS1, typename TileDataC, typename TileDataTmp,
    CmpMode cmpMode>
PTO_INTERNAL void TGATHER_IMPL(
    TileDataD& dst, TileDataS& src0, TileDataS1& k_value, TileDataC& cdst, TileDataTmp& tmp, uint32_t offset)
{
    static_assert(
        std::is_same_v<typename TileDataD::DType, uint32_t> || std::is_same_v<typename TileDataD::DType, int32_t>,
        "Fix: TGATHER Dst data type must be int32_t/uint32_t.");
    static_assert(
        std::is_same_v<typename TileDataS::DType, float> || std::is_same_v<typename TileDataS::DType, uint32_t> ||
            std::is_same_v<typename TileDataS::DType, int32_t> || std::is_same_v<typename TileDataS::DType, uint16_t> ||
            std::is_same_v<typename TileDataS::DType, int16_t> || std::is_same_v<typename TileDataS::DType, half> ||
            std::is_same_v<typename TileDataS::DType, int8_t> || std::is_same_v<typename TileDataS::DType, uint8_t>,
        "Fix: TGATHER Src data type must be int8_t/uint8_t/int16_t/uint16_t/int32_t/uint32_t/half/float.");
    static_assert((cmpMode == CmpMode::GT || cmpMode == CmpMode::EQ), "Fix: TGATHER only support GT or EQ mode");
    static_assert(
        std::is_same_v<typename TileDataS1::DType, typename TileDataS::DType> ||
            std::is_same_v<typename TileDataS1::DType, uint16_t> ||
            std::is_same_v<typename TileDataS1::DType, uint32_t>,
        "Fix: TGATHER k_value tile must use the src dtype (typed thresholds, e.g. 0.5f in a float "
        "K tile) or uint16_t/uint32_t (integer-coded, numerically converted).");

    unsigned sValidCols = src0.GetValidCol();
    unsigned sValidRows = src0.GetValidRow();
    unsigned dValidCols = dst.GetValidCol();
    unsigned dValidRows = dst.GetValidRow();

    TGather_cmp<TileDataD, TileDataS, TileDataS1, TileDataC, cmpMode>(
        dst.data(), src0.data(), cdst.data(), k_value.data(), offset, sValidCols, sValidRows, dValidCols, dValidRows);
}

} // namespace pto
#endif
