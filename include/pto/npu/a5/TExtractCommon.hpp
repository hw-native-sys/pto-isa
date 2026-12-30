/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef PTO_TEXTRACT_COMMON_HPP
#define PTO_TEXTRACT_COMMON_HPP

#include "common.hpp"
#include "utils.hpp"
#include "TImg2col.hpp"

namespace pto {

constexpr const int KHALF = 2;             // for b4 data
constexpr const int M_STEP_MIN_VAL_B8 = 2; // m_step per loop for fp8
constexpr const int SHIFT_M_STEP_B8 = 1;   // 2^1 = 2
constexpr const int M_STEP_MIN_VAL_B4 = 4; // m_step per loop for fp4
constexpr const int SHIFT_M_STEP_B4 = 2;   // 2^2 = 4

constexpr const int SHIFT_MX_COL = 1; // 2^1 = 2
constexpr const int SHIFT_MX_ROW = 4; // 2^4 = 16
constexpr const int CO_SIZE_SCALE = 2;
constexpr const int SCALE_CUBE_BLOCK_SIZE = 32;
template <typename T>
using TExtractRegT =
    std::conditional_t<sizeof(T) == 1 && !std::is_same_v<T, int8_t> && !std::is_same_v<T, uint8_t>, int8_t, T>;

template <typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TExtractToAmx(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol, uint16_t validRow, uint16_t validCol)
{
    static_assert(
        (SrcTileData::SFractal == SLayout::RowMajor && SrcTileData::isRowMajor), "TMov_mx: SrcTile Invalid Fractal.");
    static_assert(
        (DstTileData::SFractal == SLayout::RowMajor && DstTileData::isRowMajor), "TMov_mx: DstTile Invalid Fractal.");

    using DataType = typename DstTileData::DType;
    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    uint64_t dstAddr = (uint64_t)__cce_get_tile_ptr(dst);
    uint16_t rowStartPosition = indexRow >> SHIFT_MX_ROW;
    uint16_t colStartPosition = (indexCol * sizeof(DataType)) >> SHIFT_MX_COL;

    if constexpr (DstTileData::Rows == 1) {
        uint8_t shiftCol = CeilDivision(validCol * sizeof(DataType), SCALE_CUBE_BLOCK_SIZE) * CO_SIZE_SCALE;
        uint8_t colStep = (shiftCol * sizeof(DataType)) >> SHIFT_MX_COL;
        uint16_t srcStride = shiftCol >> SHIFT_MX_COL;
        uint16_t dstStride = shiftCol >> SHIFT_MX_COL;

        load_cbuf_to_ca_mx(
            dstAddr, static_cast<__cbuf__ void*>(srcAddr), rowStartPosition, colStartPosition, 1, colStep, srcStride,
            dstStride);
    } else if constexpr (DstTileData::Compact == CompactMode::Normal) {
        uint16_t validRowAlign = CeilDivision(validRow, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW;
        uint8_t rowStep = validRowAlign >> SHIFT_MX_ROW;
        uint8_t colStep = (validCol * sizeof(DataType)) >> SHIFT_MX_COL;
        constexpr uint16_t srcStride = SrcTileData::Cols >> SHIFT_MX_COL;
        uint16_t dstStride = validCol >> SHIFT_MX_COL;

        load_cbuf_to_ca_mx(
            dstAddr, static_cast<__cbuf__ void*>(srcAddr), rowStartPosition, colStartPosition, rowStep, colStep,
            srcStride, dstStride);
    } else {
        constexpr uint8_t rowStep = DstTileData::Rows >> SHIFT_MX_ROW;
        constexpr uint8_t colStep = (DstTileData::Cols * sizeof(DataType)) >> SHIFT_MX_COL;
        constexpr uint16_t srcStride = SrcTileData::Cols >> SHIFT_MX_COL;
        constexpr uint16_t dstStride = DstTileData::Cols >> SHIFT_MX_COL;

        load_cbuf_to_ca_mx(
            dstAddr, static_cast<__cbuf__ void*>(srcAddr), rowStartPosition, colStartPosition, rowStep, colStep,
            srcStride, dstStride);
    }
}

template <typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TExtractToBmx(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol, uint16_t validRow, uint16_t validCol)
{
    static_assert(
        (SrcTileData::SFractal == SLayout::ColMajor && !SrcTileData::isRowMajor), "TMov_mx: SrcTile Invalid Fractal.");
    static_assert(
        (DstTileData::SFractal == SLayout::ColMajor && !DstTileData::isRowMajor), "TMov_mx: DstTile Invalid Fractal.");

    using DataType = typename DstTileData::DType;
    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    uint64_t dstAddr = (uint64_t)__cce_get_tile_ptr(dst);
    uint16_t rowStartPosition = indexCol >> SHIFT_MX_ROW;
    uint16_t colStartPosition = (indexRow * sizeof(DataType)) >> SHIFT_MX_COL;

    if constexpr (DstTileData::Compact == CompactMode::Normal) {
        uint16_t validColAlign = CeilDivision(validCol, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW;
        uint8_t rowStep = validColAlign >> SHIFT_MX_ROW;
        uint8_t colStep = (validRow * sizeof(DataType)) >> SHIFT_MX_COL;
        constexpr uint16_t srcStride = SrcTileData::Rows >> SHIFT_MX_COL;
        uint16_t dstStride = validRow >> SHIFT_MX_COL;

        load_cbuf_to_cb_mx(
            dstAddr, reinterpret_cast<__cbuf__ void*>(srcAddr), rowStartPosition, colStartPosition, rowStep, colStep,
            srcStride, dstStride);
    } else {
        constexpr uint8_t rowStep = DstTileData::Cols >> SHIFT_MX_ROW;
        constexpr uint8_t colStep = (DstTileData::Rows * sizeof(DataType)) >> SHIFT_MX_COL;
        constexpr uint16_t srcStride = SrcTileData::Rows >> SHIFT_MX_COL;
        constexpr uint16_t dstStride = DstTileData::Rows >> SHIFT_MX_COL;

        load_cbuf_to_cb_mx(
            dstAddr, reinterpret_cast<__cbuf__ void*>(srcAddr), rowStartPosition, colStartPosition, rowStep, colStep,
            srcStride, dstStride);
    }
}

template <typename DstTileData, typename SrcTileData, bool Transpose, bool isFp4Type>
__tf__ PTO_INTERNAL void TExtractToA(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol)
{
    constexpr int32_t srcRow = SrcTileData::Rows;
    constexpr int32_t srcCol = SrcTileData::Cols;
    constexpr int32_t dstRow = DstTileData::Rows;
    constexpr int32_t dstCol = DstTileData::Cols;
    using DataType = typename SrcTileData::DType;
    constexpr int typeSize = sizeof(DataType);
    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    __ca__ DataType* dstAddr = (__ca__ DataType*)__cce_get_tile_ptr(dst);
    constexpr int c0Size = isFp4Type ? BLOCK_BYTE_SIZE * KHALF / typeSize : BLOCK_BYTE_SIZE / typeSize;

    if constexpr (!Transpose) {
        uint16_t mStartPosition = indexRow >> SHIFT_BLOCK_LEN;
        uint16_t kStartPosition = (indexCol * typeSize) >> SHIFT_BLOCK_BYTE;
        constexpr uint8_t mStep = dstRow >> SHIFT_BLOCK_LEN;
        constexpr uint8_t kStep = (dstCol * typeSize) >> SHIFT_BLOCK_BYTE;
        constexpr uint16_t srcStride = srcRow >> SHIFT_BLOCK_LEN;
        constexpr uint16_t dstStride = dstRow >> SHIFT_BLOCK_LEN;

        if constexpr (isFp4Type) {
            load_cbuf_to_ca_s4(
                dstAddr, srcAddr, mStartPosition, kStartPosition / KHALF, mStep, kStep / KHALF, srcStride, dstStride,
                0);
        } else {
            load_cbuf_to_ca(dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride, 0);
        }
    } else {
        static_assert(
            (srcRow % (typeSize == 1 ? c0Size : FRACTAL_NZ_ROW)) == 0,
            "srcRow must be aligned"); // fp16, fp32 should be aligned to 16
        static_assert((srcCol % (typeSize == 1 ? c0Size : FRACTAL_NZ_ROW)) == 0, "srcCol must be aligned");
        static_assert((dstRow % (typeSize == 1 ? c0Size : FRACTAL_NZ_ROW)) == 0, "dstRow must be aligned");
        static_assert((dstCol % (typeSize == 1 ? c0Size : FRACTAL_NZ_ROW)) == 0, "dstCol must be aligned");

        uint16_t mStartPosition = indexCol >> SHIFT_BLOCK_LEN;
        uint16_t kStartPosition = (indexRow * typeSize) >> SHIFT_BLOCK_BYTE;
        constexpr uint8_t mStep = dstCol >> SHIFT_BLOCK_LEN;
        constexpr uint8_t kStep = (dstRow * typeSize) >> SHIFT_BLOCK_BYTE;
        constexpr uint16_t srcStride = srcCol >> SHIFT_BLOCK_LEN;
        constexpr uint16_t dstStride = dstRow >> SHIFT_BLOCK_LEN;

        if constexpr (isFp4Type) {
            load_cbuf_to_ca_s4(
                dstAddr, srcAddr, mStartPosition, kStartPosition / KHALF, mStep, kStep / KHALF, srcStride, dstStride,
                1);
        } else {
            load_cbuf_to_ca(dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride, 1);
        }
    }
}

template <typename DstTileData, typename SrcTileData, bool isFp4Type>
__tf__ PTO_INTERNAL void TExtractToAVector(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol, uint16_t dstValidCol)
{
    using DataType = typename SrcTileData::DType;
    constexpr int typeSize = sizeof(DataType);
    constexpr int32_t fractalSize = isFp4Type ? CUBE_BLOCK_SIZE * KHALF : CUBE_BLOCK_SIZE / typeSize;
    int32_t kAlign = (dstValidCol + fractalSize - 1) & ~(fractalSize - 1);

    static_assert((SrcTileData::Cols % fractalSize) == 0, "srcCol * sizeof(DataType) must be aligned to 512B");
    static_assert((DstTileData::Cols % fractalSize) == 0, "dstCol * sizeof(DataType) must be aligned to 512B");
    PTO_ASSERT(
        (indexCol % fractalSize) == 0,
        "indexCol * sizeof(DataType) must be aligned to 512B. indexCol=%u, "
        "fractalSize=%u.",
        indexCol, fractalSize);

    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    __ca__ DataType* dstAddr = (__ca__ DataType*)__cce_get_tile_ptr(dst);
    uint16_t kStartPosition = (indexCol * typeSize) >> SHIFT_FRACTAL_BYTE;
    uint8_t kStep = kAlign / fractalSize;
    if constexpr (isFp4Type) {
        load_cbuf_to_ca_s4(dstAddr, srcAddr, 0, kStartPosition / KHALF, 1, kStep, 1, 1, 0);
    } else {
        load_cbuf_to_ca(dstAddr, srcAddr, 0, kStartPosition, 1, kStep, 1, 1, 0);
    }
}

template <typename DstTileData, typename SrcTileData, bool isFp4Type>
__tf__ PTO_INTERNAL void TExtractToACompact(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol, uint16_t madM, uint16_t madK)
{
    using DataType = typename SrcTileData::DType;
    constexpr int typeSize = sizeof(DataType);
    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    __ca__ DataType* dstAddr = (__ca__ DataType*)__cce_get_tile_ptr(dst);
    constexpr int c0Size = isFp4Type ? BLOCK_BYTE_SIZE * KHALF / typeSize : BLOCK_BYTE_SIZE / typeSize;
    uint16_t madMAlign = CeilDivision(madM, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW;
    uint16_t madKAlign = CeilDivision(madK, c0Size) * c0Size;

    uint16_t mStartPosition = indexRow >> SHIFT_BLOCK_LEN;
    uint16_t kStartPosition = (indexCol * typeSize) >> SHIFT_BLOCK_BYTE;
    uint8_t mStep = madMAlign >> SHIFT_BLOCK_LEN;
    uint8_t kStep = (madKAlign * typeSize) >> SHIFT_BLOCK_BYTE;
    constexpr uint16_t srcStride = SrcTileData::Rows >> SHIFT_BLOCK_LEN;
    uint16_t dstStride = madMAlign >> SHIFT_BLOCK_LEN;
    if constexpr (isFp4Type) {
        load_cbuf_to_ca_s4(
            dstAddr, srcAddr, mStartPosition, kStartPosition / KHALF, mStep, kStep / KHALF, srcStride, dstStride, 0);
    } else {
        load_cbuf_to_ca(dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride, 0);
    }
}

template <typename DstTileData, typename SrcTileData, bool isFp4Type>
__tf__ PTO_INTERNAL void TExtractToATransCompact(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol, uint16_t madM, uint16_t madK)
{
    using DataType = typename SrcTileData::DType;
    constexpr int typeSize = sizeof(DataType);
    constexpr int c0Size = isFp4Type ? BLOCK_BYTE_SIZE * KHALF / typeSize : BLOCK_BYTE_SIZE / typeSize;
    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    __ca__ DataType* dstAddr = (__ca__ DataType*)__cce_get_tile_ptr(dst);

    uint16_t alignNum = max(FRACTAL_NZ_ROW, c0Size);
    uint16_t madMAlign = CeilDivision(madM, alignNum) * alignNum;
    uint16_t madKAlign = CeilDivision(madK, alignNum) * alignNum;

    uint16_t mStartPosition = indexCol >> SHIFT_BLOCK_LEN;
    uint16_t kStartPosition = (indexRow * typeSize) >> SHIFT_BLOCK_BYTE;
    uint8_t mStep = madKAlign >> SHIFT_BLOCK_LEN;
    uint8_t kStep = (madMAlign * typeSize) >> SHIFT_BLOCK_BYTE;
    constexpr uint16_t srcStride = SrcTileData::Cols >> SHIFT_BLOCK_LEN;
    uint16_t dstStride = madMAlign >> SHIFT_BLOCK_LEN;
    if constexpr (isFp4Type) { // b4
        uint16_t dstAddrStride = CeilDivision(madM, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW * BLOCK_BYTE_SIZE;
        uint16_t mLoop = mStep >> SHIFT_M_STEP_B4;
        mStep = M_STEP_MIN_VAL_B4;
        for (uint16_t idx = 0; idx < mLoop; ++idx) {
            load_cbuf_to_ca_s4(
                dstAddr, srcAddr, mStartPosition, kStartPosition / KHALF, mStep, kStep / KHALF, srcStride, dstStride,
                1);
            dstAddr += dstAddrStride;
            mStartPosition += M_STEP_MIN_VAL_B4;
        }
    } else if constexpr (typeSize == 1) { // b8
        uint16_t dstAddrStride = CeilDivision(madM, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW * BLOCK_BYTE_SIZE;
        uint16_t mLoop = mStep >> SHIFT_M_STEP_B8;
        mStep = M_STEP_MIN_VAL_B8;
        for (uint16_t idx = 0; idx < mLoop; ++idx) {
            load_cbuf_to_ca(dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride, 1);
            dstAddr += dstAddrStride;
            mStartPosition += M_STEP_MIN_VAL_B8;
        }
    } else { // b16/b32
        load_cbuf_to_ca(dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride, 1);
    }
}

template <typename DstTileData, typename SrcTileData, bool Transpose, bool isFp4Type>
__tf__ PTO_INTERNAL void TExtractToB(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol)
{
    using DataType = typename SrcTileData::DType;
    constexpr int typeSize = sizeof(DataType);
    constexpr int32_t srcRow = SrcTileData::Rows;
    constexpr int32_t srcCol = SrcTileData::Cols;
    constexpr int32_t dstRow = DstTileData::Rows;
    constexpr int32_t dstCol = DstTileData::Cols;
    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    __cb__ DataType* dstAddr = (__cb__ DataType*)__cce_get_tile_ptr(dst);
    constexpr int c0Size = isFp4Type ? BLOCK_BYTE_SIZE * KHALF / typeSize : BLOCK_BYTE_SIZE / typeSize;

    if constexpr (!Transpose) {
        uint16_t mStartPosition = indexCol >> SHIFT_BLOCK_LEN;
        uint16_t kStartPosition = (indexRow * typeSize) >> SHIFT_BLOCK_BYTE;
        constexpr uint8_t mStep = dstCol >> SHIFT_BLOCK_LEN;
        constexpr uint8_t kStep = (dstRow * typeSize) >> SHIFT_BLOCK_BYTE;
        constexpr uint16_t srcStride = srcCol >> SHIFT_BLOCK_LEN;
        constexpr uint16_t dstStride = dstCol >> SHIFT_BLOCK_LEN;
        if constexpr (isFp4Type) {
            load_cbuf_to_cb_s4(
                dstAddr, srcAddr, mStartPosition, kStartPosition / KHALF, mStep, kStep / KHALF, srcStride, dstStride,
                0);
        } else {
            pto_load_cbuf_to_cb<false>(
                dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride);
        }
    } else {
        static_assert(
            (srcRow % (typeSize == 1 ? c0Size : FRACTAL_NZ_ROW)) == 0,
            "srcRow must be aligned"); // fp16, fp32 should be aligned to 16
        static_assert((srcCol % (typeSize == 1 ? c0Size : FRACTAL_NZ_ROW)) == 0, "srcCol must be aligned");
        static_assert((dstRow % (typeSize == 1 ? c0Size : FRACTAL_NZ_ROW)) == 0, "dstRow must be aligned");
        static_assert((dstCol % (typeSize == 1 ? c0Size : FRACTAL_NZ_ROW)) == 0, "dstCol must be aligned");

        uint16_t mStartPosition = indexRow >> SHIFT_BLOCK_LEN;
        uint16_t kStartPosition = (indexCol * typeSize) >> SHIFT_BLOCK_BYTE;
        constexpr uint8_t mStep = dstRow >> SHIFT_BLOCK_LEN;
        constexpr uint8_t kStep = (dstCol * typeSize) >> SHIFT_BLOCK_BYTE;
        constexpr uint16_t srcStride = srcRow >> SHIFT_BLOCK_LEN;
        constexpr uint16_t dstStride = dstCol >> SHIFT_BLOCK_LEN;
        if constexpr (isFp4Type) {
            load_cbuf_to_cb_s4(
                dstAddr, srcAddr, mStartPosition, kStartPosition / KHALF, mStep, kStep / KHALF, srcStride, dstStride,
                1);
        } else {
            pto_load_cbuf_to_cb<true>(
                dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride);
        }
    }
}

template <typename DstTileData, typename SrcTileData, bool isFp4Type>
__tf__ PTO_INTERNAL void TExtractToBCompact(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol, uint16_t madK, uint16_t madN)
{
    using DataType = typename SrcTileData::DType;
    constexpr int typeSize = sizeof(DataType);
    constexpr int c0Size = isFp4Type ? BLOCK_BYTE_SIZE * KHALF / typeSize : BLOCK_BYTE_SIZE / typeSize;

    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    __cb__ DataType* dstAddr = (__cb__ DataType*)__cce_get_tile_ptr(dst);
    uint16_t madNAlign = CeilDivision(madN, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW;
    uint16_t madKAlign = CeilDivision(madK, c0Size) * c0Size;

    uint16_t mStartPosition = indexCol >> SHIFT_BLOCK_LEN;
    uint16_t kStartPosition = (indexRow * typeSize) >> SHIFT_BLOCK_BYTE;
    uint8_t mStep = madNAlign >> SHIFT_BLOCK_LEN;
    uint8_t kStep = (madKAlign * typeSize) >> SHIFT_BLOCK_BYTE;
    constexpr uint16_t srcStride = SrcTileData::Cols >> SHIFT_BLOCK_LEN;
    uint16_t dstStride = madNAlign >> SHIFT_BLOCK_LEN;
    if constexpr (isFp4Type) {
        load_cbuf_to_cb_s4(
            dstAddr, srcAddr, mStartPosition, kStartPosition / KHALF, mStep, kStep / KHALF, srcStride, dstStride, 0);
    } else {
        pto_load_cbuf_to_cb<false>(
            dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride);
    }
}

template <typename DstTileData, typename SrcTileData, bool isFp4Type>
__tf__ PTO_INTERNAL void TExtractToBTransCompact(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol, uint16_t madK, uint16_t madN)
{
    using DataType = typename SrcTileData::DType;
    constexpr int typeSize = sizeof(DataType);
    constexpr int c0Size = isFp4Type ? BLOCK_BYTE_SIZE * KHALF / typeSize : BLOCK_BYTE_SIZE / typeSize;
    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    __cb__ DataType* dstAddr = (__cb__ DataType*)__cce_get_tile_ptr(dst);

    uint16_t alignNum = max(FRACTAL_NZ_ROW, c0Size);
    uint16_t madNAlign = CeilDivision(madN, alignNum) * alignNum;
    uint16_t madKAlign = CeilDivision(madK, alignNum) * alignNum;

    uint16_t mStartPosition = indexRow >> SHIFT_BLOCK_LEN;
    uint16_t kStartPosition = (indexCol * typeSize) >> SHIFT_BLOCK_BYTE;
    uint8_t mStep = madKAlign >> SHIFT_BLOCK_LEN;
    uint8_t kStep = (madNAlign * typeSize) >> SHIFT_BLOCK_BYTE;
    constexpr uint16_t srcStride = SrcTileData::Rows >> SHIFT_BLOCK_LEN;
    uint16_t dstStride = madNAlign >> SHIFT_BLOCK_LEN;
    if constexpr (isFp4Type) { // b4
        uint16_t dstAddrStride = CeilDivision(madN, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW * BLOCK_BYTE_SIZE;
        uint16_t nLoop = mStep >> SHIFT_M_STEP_B4;
        mStep = M_STEP_MIN_VAL_B4;
        for (uint16_t idx = 0; idx < nLoop; ++idx) {
            load_cbuf_to_cb_s4(
                dstAddr, srcAddr, mStartPosition, kStartPosition / KHALF, mStep, kStep / KHALF, srcStride, dstStride,
                1);
            dstAddr += dstAddrStride;
            mStartPosition += M_STEP_MIN_VAL_B4;
        }
    } else if constexpr (typeSize == 1) { // b8
        uint16_t dstAddrStride = CeilDivision(madN, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW * BLOCK_BYTE_SIZE;
        uint16_t nLoop = mStep >> SHIFT_M_STEP_B8;
        mStep = M_STEP_MIN_VAL_B8;
        for (uint16_t idx = 0; idx < nLoop; ++idx) {
            pto_load_cbuf_to_cb<true>(
                dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride);
            dstAddr += dstAddrStride;
            mStartPosition += M_STEP_MIN_VAL_B8;
        }
    } else { // b16/b32
        pto_load_cbuf_to_cb<true>(dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride);
    }
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
template <typename DstTileData, typename SrcTileData>
AICORE PTO_INLINE void TCopyNdToNzUbToMatCore(
    __cbuf__ uint8_t* dstBase, __ubuf__ uint8_t* srcBase, uint32_t validRows, uint32_t validCols,
    uint32_t srcRowOffset = 0, uint32_t srcColOffset = 0, uint32_t dstRowOffset = 0, uint32_t dstColOffset = 0)
{
    using T = typename SrcTileData::DType;
    static_assert(std::is_same_v<T, typename DstTileData::DType>, "UB-to-L1 ND-to-NZ requires matching data types.");
    static_assert(sizeof(T) <= 4, "UB-to-L1 ND-to-NZ supports b4/b8/b16/b32 data.");
    static_assert(
        SrcTileData::Loc == TileType::Vec && SrcTileData::isRowMajor && SrcTileData::SFractal == SLayout::NoneBox,
        "UB-to-L1 ND-to-NZ requires an ND Vec source.");
    static_assert(
        DstTileData::Loc == TileType::Mat && !DstTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor &&
            (DstTileData::SFractalSize == CUBE_BLOCK_SIZE || DstTileData::SFractalSize == 2 * CUBE_BLOCK_SIZE) &&
            DstTileData::Compact == CompactMode::Null,
        "UB-to-L1 ND-to-NZ requires a non-compact NZ512 or NZ1024 Mat destination.");
    constexpr bool isFp4Type = caps::IsFP4<T>();
    constexpr uint32_t burstLenBlocks = DstTileData::SFractalSize == 2 * CUBE_BLOCK_SIZE ? 2u : 1u;
    constexpr uint32_t baseC0Size =
        isFp4Type ? static_cast<uint32_t>(B4_C0_SIZE) : static_cast<uint32_t>(BLOCK_BYTE_SIZE / sizeof(T));
    constexpr uint32_t c0Size = baseC0Size * burstLenBlocks;
    constexpr uint32_t srcRowStrideBlocks = static_cast<uint32_t>(SrcTileData::RowStride) / baseC0Size;
    constexpr uint32_t dstColStrideBlocks = static_cast<uint32_t>(DstTileData::Rows) * burstLenBlocks;
    static_assert(
        SrcTileData::RowStride % baseC0Size == 0, "UB-to-L1 ND-to-NZ source row stride must be 32-byte aligned.");
    static_assert(
        srcRowStrideBlocks >= burstLenBlocks && (srcRowStrideBlocks - burstLenBlocks) <= 65535u &&
            dstColStrideBlocks >= burstLenBlocks && (dstColStrideBlocks - burstLenBlocks) <= 65535u,
        "UB-to-L1 ND-to-NZ DMA gaps must fit in 16 bits.");
    PTO_ASSERT(
        validCols % c0Size == 0 && srcColOffset % c0Size == 0 && dstColOffset % c0Size == 0,
        "UB-to-L1 ND-to-NZ columns and column offsets must be aligned to C0! validCols=%u, srcColOffset=%u, "
        "dstColOffset=%u, c0Size=%u.",
        validCols, srcColOffset, dstColOffset, c0Size);
    PTO_ASSERT(
        srcRowOffset + validRows <= SrcTileData::Rows && srcColOffset + validCols <= SrcTileData::Cols,
        "UB-to-L1 ND-to-NZ source window exceeds storage! srcRowOffset=%u, validRows=%u, srcRows=%d, "
        "srcColOffset=%u, validCols=%u, srcCols=%d.",
        srcRowOffset, validRows, SrcTileData::Rows, srcColOffset, validCols, SrcTileData::Cols);
    PTO_ASSERT(
        dstRowOffset + validRows <= DstTileData::Rows && dstColOffset + validCols <= DstTileData::Cols,
        "UB-to-L1 ND-to-NZ destination window exceeds storage! dstRowOffset=%u, validRows=%u, dstRows=%d, "
        "dstColOffset=%u, validCols=%u, dstCols=%d.",
        dstRowOffset, validRows, DstTileData::Rows, dstColOffset, validCols, DstTileData::Cols);
    if (validRows == 0 || validCols == 0) {
        return;
    }
    const uint64_t srcBaseBlocks =
        static_cast<uint64_t>(srcRowOffset) * srcRowStrideBlocks + static_cast<uint64_t>(srcColOffset / baseC0Size);
    const uint64_t dstBaseBlocks = static_cast<uint64_t>(dstColOffset / c0Size) * dstColStrideBlocks +
                                   static_cast<uint64_t>(dstRowOffset) * burstLenBlocks;
    __ubuf__ uint8_t* srcPtr = srcBase + srcBaseBlocks * BLOCK_BYTE_SIZE;
    __cbuf__ uint8_t* dstPtr = dstBase + dstBaseBlocks * BLOCK_BYTE_SIZE;
    const uint32_t colBlockCount = validCols / c0Size;
    constexpr uint32_t maxBurstCount = 4095u;
    constexpr uint16_t burstLen = static_cast<uint16_t>(burstLenBlocks);
    if (colBlockCount > validRows) {
        constexpr uint16_t dstGap = static_cast<uint16_t>(dstColStrideBlocks - burstLenBlocks);
        for (uint32_t row = 0; row < validRows; ++row) {
            for (uint32_t colBlock = 0; colBlock < colBlockCount; colBlock += maxBurstCount) {
                const uint32_t remain = colBlockCount - colBlock;
                const uint16_t burstCount = static_cast<uint16_t>(remain < maxBurstCount ? remain : maxBurstCount);
                const uint64_t dstOffBlocks =
                    static_cast<uint64_t>(colBlock) * dstColStrideBlocks + static_cast<uint64_t>(row) * burstLenBlocks;
                const uint64_t srcOffBlocks =
                    static_cast<uint64_t>(row) * srcRowStrideBlocks + static_cast<uint64_t>(colBlock) * burstLenBlocks;
                copy_ubuf_to_cbuf(
                    dstPtr + dstOffBlocks * BLOCK_BYTE_SIZE, srcPtr + srcOffBlocks * BLOCK_BYTE_SIZE, 0, burstCount,
                    burstLen, 0, dstGap);
            }
        }
    } else {
        constexpr uint16_t srcGap = static_cast<uint16_t>(srcRowStrideBlocks - burstLenBlocks);
        for (uint32_t colBlock = 0; colBlock < colBlockCount; ++colBlock) {
            for (uint32_t row = 0; row < validRows; row += maxBurstCount) {
                const uint32_t remain = validRows - row;
                const uint16_t burstCount = static_cast<uint16_t>(remain < maxBurstCount ? remain : maxBurstCount);
                const uint64_t dstOffBlocks =
                    static_cast<uint64_t>(colBlock) * dstColStrideBlocks + static_cast<uint64_t>(row) * burstLenBlocks;
                const uint64_t srcOffBlocks =
                    static_cast<uint64_t>(row) * srcRowStrideBlocks + static_cast<uint64_t>(colBlock) * burstLenBlocks;
                copy_ubuf_to_cbuf(
                    dstPtr + dstOffBlocks * BLOCK_BYTE_SIZE, srcPtr + srcOffBlocks * BLOCK_BYTE_SIZE, 0, burstCount,
                    burstLen, srcGap, 0);
            }
        }
    }
}

template <typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TCopyNdToNzUbToMat(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint32_t validRows,
    uint32_t validCols, uint32_t srcRowOffset = 0, uint32_t srcColOffset = 0, uint32_t dstRowOffset = 0,
    uint32_t dstColOffset = 0)
{
    TCopyNdToNzUbToMatCore<DstTileData, SrcTileData>(
        (__cbuf__ uint8_t*)__cce_get_tile_ptr(dst), (__ubuf__ uint8_t*)__cce_get_tile_ptr(src), validRows, validCols,
        srcRowOffset, srcColOffset, dstRowOffset, dstColOffset);
}
#endif

template <typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TExtractVecToMat(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol, uint32_t srcValidRow, uint32_t srcValidCol, uint32_t dstValidRow, uint32_t dstValidCol)
{
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    if constexpr (
        SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::NoneBox) && !DstTileData::isRowMajor &&
        (DstTileData::SFractal == SLayout::RowMajor)) {
        PTO_ASSERT(
            indexRow + dstValidRow <= srcValidRow,
            "TEXTRACT ND->NZ Vec->Mat: indexRow + dstValidRow exceeds srcValidRow! indexRow=%u, dstValidRow=%u, "
            "srcValidRow=%u.",
            indexRow, dstValidRow, srcValidRow);
        PTO_ASSERT(
            indexCol + dstValidCol <= srcValidCol,
            "TEXTRACT ND->NZ Vec->Mat: indexCol + dstValidCol exceeds srcValidCol! indexCol=%u, dstValidCol=%u, "
            "srcValidCol=%u.",
            indexCol, dstValidCol, srcValidCol);
        TCopyNdToNzUbToMatCore<DstTileData, SrcTileData>(
            (__cbuf__ uint8_t*)__cce_get_tile_ptr(dst), (__ubuf__ uint8_t*)__cce_get_tile_ptr(src), dstValidRow,
            dstValidCol, indexRow, indexCol, 0, 0);
    } else
#endif
    {
        using T = typename SrcTileData::DType;
        constexpr bool isFp4Type = caps::IsFP4<typename SrcTileData::DType>();
        constexpr int32_t c0Size = isFp4Type ? B4_C0_SIZE : BLOCK_BYTE_SIZE / sizeof(T);
        constexpr uint32_t logicalColsPerT = isFp4Type ? 2 : 1;
        uint32_t offset = SrcTileData::Rows * c0Size * (indexCol / c0Size) + (indexRow * c0Size + (indexCol % c0Size));
        offset /= logicalColsPerT;
        if constexpr (SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::NoneBox)) {
            offset = indexRow * (SrcTileData::RowStride / logicalColsPerT) + indexCol / logicalColsPerT;
        }

        __ubuf__ T* srcPtr = (__ubuf__ T*)__cce_get_tile_ptr(src) + offset;
        __cbuf__ T* dstPtr = (__cbuf__ T*)__cce_get_tile_ptr(dst);
        if constexpr (SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::NoneBox)) {
            constexpr uint32_t srcRowStrideT = SrcTileData::RowStride / logicalColsPerT;
            constexpr uint32_t dstRowStrideT = DstTileData::RowStride / logicalColsPerT;
            const uint32_t dstValidColT = dstValidCol / logicalColsPerT;
            const uint32_t rowBytes = isFp4Type ? dstValidColT * sizeof(T) : dstValidCol * sizeof(T);
            const uint32_t totalBytes = dstValidRow * rowBytes;
            PTO_ASSERT(
                indexRow + dstValidRow <= srcValidRow,
                "TEXTRACT ND Vec->Mat: indexRow + dstValidRow exceeds srcValidRow! indexRow=%u, dstValidRow=%u, "
                "srcValidRow=%u.",
                indexRow, dstValidRow, srcValidRow);
            PTO_ASSERT(
                indexCol + dstValidCol <= srcValidCol,
                "TEXTRACT ND Vec->Mat: indexCol + dstValidCol exceeds srcValidCol! indexCol=%u, dstValidCol=%u, "
                "srcValidCol=%u.",
                indexCol, dstValidCol, srcValidCol);
            PTO_ASSERT(
                indexCol * sizeof(T) % (logicalColsPerT * BLOCK_BYTE_SIZE) == 0,
                "TEXTRACT ND Vec->Mat: indexCol must be 32-byte aligned! indexCol=%u, logicalColsPerT=%u, "
                "blockBytes=%lu.",
                indexCol, logicalColsPerT, static_cast<unsigned long>(BLOCK_BYTE_SIZE));
            PTO_ASSERT(
                dstValidCol * sizeof(T) % (logicalColsPerT * BLOCK_BYTE_SIZE) == 0 &&
                    (srcRowStrideT - dstValidColT) * sizeof(T) % BLOCK_BYTE_SIZE == 0 &&
                    (dstRowStrideT - dstValidColT) * sizeof(T) % BLOCK_BYTE_SIZE == 0,
                "TEXTRACT ND Vec->Mat: validCol, source row gap, and destination row gap must be 32-byte aligned! "
                "dstValidCol=%u, srcRowStrideT=%u, dstRowStrideT=%u, dstValidColT=%u, logicalColsPerT=%u, "
                "typeSize=%lu, "
                "blockBytes=%lu.",
                dstValidCol, srcRowStrideT, dstRowStrideT, dstValidColT, logicalColsPerT,
                static_cast<unsigned long>(sizeof(T)), static_cast<unsigned long>(BLOCK_BYTE_SIZE));
            if constexpr (DstTileData::ValidRow == DYNAMIC || DstTileData::ValidCol == DYNAMIC) {
                if (dstValidRow == 0 || dstValidCol == 0) {
                    return;
                }
            }
            if constexpr (DstTileData::ValidRow > 0 && DstTileData::ValidCol > 0) {
                constexpr uint32_t staticDstValidColT = DstTileData::ValidCol / logicalColsPerT;
                constexpr uint32_t staticTotalBytes = DstTileData::ValidRow * staticDstValidColT * sizeof(T);
                if constexpr (
                    staticDstValidColT == srcRowStrideT && staticDstValidColT == dstRowStrideT &&
                    staticTotalBytes >= BLOCK_BYTE_SIZE) {
                    constexpr uint16_t blockLen = static_cast<uint16_t>(staticTotalBytes / BLOCK_BYTE_SIZE);
                    copy_ubuf_to_cbuf(dstPtr, srcPtr, 0, 1, blockLen, 0, 0);
                } else {
                    constexpr uint16_t rowBurstLen =
                        static_cast<uint16_t>(staticDstValidColT * sizeof(T) / BLOCK_BYTE_SIZE);
                    constexpr uint16_t srcGap =
                        static_cast<uint16_t>((srcRowStrideT - staticDstValidColT) * sizeof(T) / BLOCK_BYTE_SIZE);
                    constexpr uint16_t dstGap =
                        static_cast<uint16_t>((dstRowStrideT - staticDstValidColT) * sizeof(T) / BLOCK_BYTE_SIZE);
                    copy_ubuf_to_cbuf(
                        dstPtr, srcPtr, 0, static_cast<uint16_t>(DstTileData::ValidRow), rowBurstLen, srcGap, dstGap);
                }
            } else {
                if (dstValidColT == srcRowStrideT && dstValidColT == dstRowStrideT && totalBytes >= BLOCK_BYTE_SIZE) {
                    uint16_t blockLen = static_cast<uint16_t>(
                        isFp4Type ? dstValidRow * dstValidCol / B4_C0_SIZE :
                                    dstValidRow * dstValidCol * sizeof(T) / BLOCK_BYTE_SIZE);
                    copy_ubuf_to_cbuf(dstPtr, srcPtr, 0, 1, blockLen, 0, 0);
                } else {
                    uint16_t rowBurstLen = static_cast<uint16_t>(rowBytes / BLOCK_BYTE_SIZE);
                    uint16_t srcGap =
                        static_cast<uint16_t>((srcRowStrideT - dstValidColT) * sizeof(T) / BLOCK_BYTE_SIZE);
                    uint16_t dstGap =
                        static_cast<uint16_t>((dstRowStrideT - dstValidColT) * sizeof(T) / BLOCK_BYTE_SIZE);
                    copy_ubuf_to_cbuf(
                        dstPtr, srcPtr, 0, static_cast<uint16_t>(dstValidRow), rowBurstLen, srcGap, dstGap);
                }
            }
        } else if constexpr (!SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::RowMajor)) {
            if constexpr (DstTileData::ValidRow == DYNAMIC || DstTileData::ValidCol == DYNAMIC) {
                if (dstValidRow == 0 || dstValidCol == 0) {
                    return;
                }
            }
            uint16_t blockCout = static_cast<uint16_t>(CeilDivision(dstValidCol, c0Size));
            const uint32_t alignRow = (dstValidRow + FRACTAL_NZ_ROW - 1) / FRACTAL_NZ_ROW * FRACTAL_NZ_ROW;
            uint16_t blockLen = static_cast<uint16_t>(
                isFp4Type ? alignRow * c0Size / (logicalColsPerT * BLOCK_BYTE_SIZE) :
                            alignRow * c0Size * sizeof(T) / BLOCK_BYTE_SIZE);
            constexpr uint16_t srcStride = static_cast<uint16_t>(SrcTileData::Rows - DstTileData::Rows);
            copy_ubuf_to_cbuf(dstPtr, srcPtr, 0, blockCout, blockLen, srcStride, 0);
        }
    }
}

template <
    typename DstTileData, typename SrcTileData, QuantMode_t QuantPre, ReluPreMode reluMode,
    STPhase Phase = STPhase::Unspecified>
__tf__ PTO_INTERNAL void TExtractAccToMat(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t indexRow, uint16_t indexCol)
{
    using dstType = typename DstTileData::DType;
    using srcType = typename SrcTileData::DType;
    constexpr bool channelSplitEnable = (!DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::RowMajor)) &&
                                        (std::is_same_v<dstType, float>) &&
                                        (DstTileData::SFractalSize == CUBE_BLOCK_SIZE);
    constexpr int32_t c0Size = (!channelSplitEnable) && (DstTileData::SFractalSize == 2 * CUBE_BLOCK_SIZE) ?
                                   2 * C0_SIZE_BYTE / sizeof(dstType) :
                                   C0_SIZE_BYTE / sizeof(dstType);
    constexpr uint32_t dstStride = DstTileData::Rows * c0Size;
    uint16_t nSize = CeilDivision(validCol, c0Size) * c0Size;
    uint32_t srcOffset = SrcTileData::Rows * ACC_C0_SIZE * (indexCol / ACC_C0_SIZE) +
                         (indexRow * ACC_C0_SIZE + (indexCol % ACC_C0_SIZE));
    __cbuf__ dstType* dstAddr = (__cbuf__ dstType*)__cce_get_tile_ptr(dst);
    __cc__ srcType* srcData = (__cc__ srcType*)__cce_get_tile_ptr(src) + srcOffset;
    constexpr uint8_t unitFlagCtrl = static_cast<uint8_t>(Phase);

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    if constexpr (
        !DstTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor &&
        (std::is_same_v<dstType, half> || std::is_same_v<dstType, bfloat16_t>) &&
        DstTileData::SFractalSize == 2 * CUBE_BLOCK_SIZE) {
        static_assert(
            QuantPre == QuantMode_t::F322F16 || QuantPre == QuantMode_t::F322BF16,
            "TEXTRACT half/bfloat16 NZ1024 currently supports plain float conversion only.");
        PTO_ASSERT(
            indexRow + validRow <= SrcTileData::Rows && indexCol + validCol <= SrcTileData::Cols,
            "TEXTRACT Acc->Mat window exceeds source storage. indexRow=%u, validRow=%u, srcRows=%u, indexCol=%u, "
            "validCol=%u, srcCols=%u.",
            indexRow, validRow, SrcTileData::Rows, indexCol, validCol, SrcTileData::Cols);
        PTO_ASSERT(
            validCol % (C0_SIZE_BYTE / sizeof(dstType)) == 0,
            "TEXTRACT NZ1024 valid columns must occupy complete 32-byte blocks. validCol=%u, c0Size=%lu.", validCol,
            static_cast<unsigned long>(C0_SIZE_BYTE / sizeof(dstType)));
        // Each NZ1024 column group is a row-major matrix with 32 columns.
        // Fixpipe's native half/bfloat16 NZ output has only 16 columns per group.
        set_loop3_para(static_cast<uint64_t>(1));
        for (uint32_t col = 0; col < validCol; col += c0Size) {
            const uint16_t width = validCol - col < c0Size ? validCol - col : c0Size;
            const uint8_t groupPhase = Phase == STPhase::Final && col + width < validCol ?
                                           static_cast<uint8_t>(STPhase::Partial) :
                                           unitFlagCtrl;
            pto_copy_matrix_cc_to_cbuf(
                dstAddr + (col / c0Size) * dstStride, srcData + (col / ACC_C0_SIZE) * SrcTileData::Rows * ACC_C0_SIZE,
                0, width, validRow, c0Size, SrcTileData::Rows, 0, 0, groupPhase, QuantPre,
                static_cast<uint8_t>(reluMode), false, true, 0, 0, false, false, 0, false, false, false, false, false,
                false);
        }
        return;
    }

    if constexpr (
        !DstTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor && std::is_same_v<srcType, int32_t> &&
        std::is_same_v<dstType, int32_t> && DstTileData::SFractalSize == CUBE_BLOCK_SIZE) {
        static_assert(
            QuantPre == QuantMode_t::NoQuant && reluMode == ReluPreMode::NoRelu,
            "TEXTRACT int32 NZ512 requires an unmodified 32-bit move.");
        // NoQuant/NoRelu copies bits without floating-point arithmetic. Use the float
        // overload solely to split each 16-column block into two 8-column blocks.
        pto_copy_matrix_cc_to_cbuf(
            reinterpret_cast<__cbuf__ float*>(dstAddr), reinterpret_cast<__cc__ float*>(srcData), 0, nSize, validRow,
            dstStride, SrcTileData::Rows, 0, 0, unitFlagCtrl, QuantMode_t::NoQuant, 0, true, false, 0, 0, false, false,
            0, false, false, false, false, false, false);
        return;
    }

#endif
    pto_copy_matrix_cc_to_cbuf(
        dstAddr, srcData, 0, nSize, validRow, dstStride, SrcTileData::Rows, 0, 0, unitFlagCtrl, QuantPre,
        static_cast<uint8_t>(reluMode), channelSplitEnable, false, 0, 0, false, false, 0, false, false, false, false,
        false, false);
}

template <typename DstTileData, typename SrcTileData, AccToVecMode mode, QuantMode_t quantPre, ReluPreMode reluMode>
__tf__ PTO_INTERNAL void TExtractAccToVec(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t srcValidRow, uint16_t srcValidCol, uint16_t indexRow, uint16_t indexCol)
{
    using dstType = typename DstTileData::DType;
    using srcType = typename SrcTileData::DType;
#if defined(PTO_NPU_ARCH_A6)
    static_assert(
        mode == AccToVecMode::SingleModeVec0, "A6 L0C2UB TEXTRACT only supports AccToVecMode::SingleModeVec0.");
#endif
    if constexpr (mode == AccToVecMode::DualModeSplitM || mode == AccToVecMode::DualModeSplitN) {
        static_assert(quantPre == QuantMode_t::NoQuant, "TExtract L0C->UB: Quant is not support in dual Dst Mode.");
        static_assert(reluMode == ReluPreMode::NoRelu, "TExtract L0C->UB: ReluPre is not support in dual Dst Mode.");
        static_assert(
            !(!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox),
            "TExtract L0C->UB: NZ2DN is not support in dual Dst Mode.");
    }
    constexpr int32_t c0Size = BLOCK_BYTE_SIZE / sizeof(dstType);
    constexpr bool subBlockId = (mode == AccToVecMode::SingleModeVec1);
    constexpr uint8_t dualDstCtl = GetDualDstCtl<DstTileData, SrcTileData, mode, quantPre>();
    constexpr uint32_t dstStride = DstTileData::Cols;
    static_assert(
        ((dstStride * sizeof(dstType) % C0_SIZE_BYTE == 0) && ((dstStride) > 0)),
        "Dst Tile Cols * sizeof(dstT) must be multiples of 32 and not 0 when nz2nd.");
    constexpr uint16_t ndNum = 1;
    constexpr uint16_t dstNdStride = 0;
    constexpr uint16_t srcNdStride = 0;
    constexpr uint64_t loop3Para = static_cast<uint64_t>(dstNdStride) << 32 | static_cast<uint64_t>(srcNdStride) << 16 |
                                   static_cast<uint64_t>(ndNum);
    set_loop3_para(loop3Para);
    __ubuf__ dstType* dstAddr = (__ubuf__ dstType*)__cce_get_tile_ptr(dst);
    auto srcStride = SrcTileData::Rows;
    uint32_t srcOffset = SrcTileData::Rows * ACC_C0_SIZE * (indexCol / ACC_C0_SIZE) +
                         (indexRow * ACC_C0_SIZE + (indexCol % ACC_C0_SIZE));
    if constexpr (SrcTileData::Compact == CompactMode::Normal) {
        srcStride = (srcValidRow + BLOCK_LEN - 1) / BLOCK_LEN * BLOCK_LEN;
        srcOffset =
            srcStride * ACC_C0_SIZE * (indexCol / ACC_C0_SIZE) + (indexRow * ACC_C0_SIZE + (indexCol % ACC_C0_SIZE));
    }
    validCol = (validCol + c0Size - 1) / c0Size * c0Size;
    __cc__ srcType* srcData = (__cc__ srcType*)__cce_get_tile_ptr(src) + srcOffset;
    if constexpr (dualDstCtl == 0) {
        pto_copy_matrix_cc_to_ub(
            dstAddr, srcData, 0, validCol, validRow, dstStride, srcStride, dualDstCtl, subBlockId, 0, 0, quantPre,
            static_cast<uint8_t>(reluMode), false, true, 0, 0, false, false, 0, false, false, false, false, false,
            false);
    } else {
        srcValidCol = (srcValidCol + c0Size - 1) / c0Size * c0Size;
        pto_copy_matrix_cc_to_ub(
            dstAddr, srcData, 0, srcValidCol, srcValidRow, dstStride, srcStride, dualDstCtl, subBlockId, 0, 0, quantPre,
            static_cast<uint8_t>(reluMode), false, true, 0, 0, false, false, 0, false, false, false, false, false,
            false);
    }
}

template <typename DstTileData>
PTO_INTERNAL uint32_t GetTExtractConvTileDstStride(
    DstTileData& dst, uint16_t& validRow, uint16_t& validCol, uint16_t srcValidRow, uint16_t srcValidCol,
    uint16_t indexRow, uint16_t indexCol)
{
    static_assert(DstTileData::Loc == TileType::Vec, "TEXTRACT ConvTile destination only support Vec.");
    static_assert(
        (DstTileData::layout == Layout::NCHW) || (DstTileData::layout == Layout::NCDHW),
        "TEXTRACT ConvTile destination only support NCHW or NCDHW.");
    static_assert(DstTileData::totalDimCount == 5, "TEXTRACT ConvTile destination shape must have 5 dimensions.");

    int64_t n = 0;
    int64_t c = 0;
    int64_t h = 0;
    int64_t w = 0;
    uint32_t dstStride = 0;
    if constexpr (DstTileData::layout == Layout::NCHW) {
        // NCHW is represented as <1, N, C, H, W>.
        n = dst.GetShape(1);
        c = dst.GetShape(2);
        h = dst.GetShape(3);
        w = dst.GetShape(4);
        dstStride = static_cast<uint32_t>(h * w);
    } else {
        // NCDHW is represented as <N, C, D, H, W>.
        n = dst.GetShape(0);
        c = dst.GetShape(1);
        h = dst.GetShape(3);
        w = dst.GetShape(4);
        dstStride = static_cast<uint32_t>(dst.GetShape(2) * h * w);
    }
    validRow = static_cast<uint16_t>(n * h * w);
    validCol = static_cast<uint16_t>(c);
    PTO_ASSERT(
        validRow == n * h * w, "TEXTRACT ConvTile: validRow must be N * H * W. validRow=%u, N=%lu, H=%lu, W=%lu.",
        validRow, static_cast<unsigned long>(n), static_cast<unsigned long>(h), static_cast<unsigned long>(w));
    PTO_ASSERT(
        validCol == c, "TEXTRACT ConvTile: validCol must be C. validCol=%u, C=%lu.", validCol,
        static_cast<unsigned long>(c));
    PTO_ASSERT(
        indexRow + validRow <= srcValidRow,
        "TEXTRACT ConvTile: window exceeds source valid rows. indexRow=%u, validRow=%u, srcValidRow=%u.", indexRow,
        validRow, srcValidRow);
    PTO_ASSERT(
        indexCol + validCol <= srcValidCol,
        "TEXTRACT ConvTile: window exceeds source valid columns. indexCol=%u, validCol=%u, srcValidCol=%u.", indexCol,
        validCol, srcValidCol);
    return dstStride;
}

template <typename DstTileData, typename SrcTileData, AccToVecMode mode, QuantMode_t quantPre, ReluPreMode reluMode>
__tf__ PTO_INTERNAL void TExtractAccToVec(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t srcValidRow, uint16_t srcValidCol, uint16_t indexRow, uint16_t indexCol,
    uint32_t dstStride)
{
    using dstType = typename DstTileData::DType;
    using srcType = typename SrcTileData::DType;
#if defined(PTO_NPU_ARCH_A6)
    static_assert(
        mode == AccToVecMode::SingleModeVec0, "A6 L0C2UB TEXTRACT only supports AccToVecMode::SingleModeVec0.");
#endif
    constexpr int32_t c0Size = BLOCK_BYTE_SIZE / sizeof(dstType);
    constexpr bool subBlockId = (mode == AccToVecMode::SingleModeVec1);
    PTO_ASSERT(
        ((dstStride * sizeof(dstType) % C0_SIZE_BYTE == 0) && (dstStride > 0)),
        "TEXTRACT ConvTile dstStride * sizeof(dstType) must be a non-zero multiple of 32 bytes. dstStride=%u, "
        "typeSize=%lu.",
        dstStride, static_cast<unsigned long>(sizeof(dstType)));

    constexpr uint16_t ndNum = 1;
    constexpr uint16_t dstNdStride = 0;
    constexpr uint16_t srcNdStride = 0;
    constexpr uint64_t loop3Para = static_cast<uint64_t>(dstNdStride) << 32 | static_cast<uint64_t>(srcNdStride) << 16 |
                                   static_cast<uint64_t>(ndNum);
    set_loop3_para(loop3Para);
    constexpr uint64_t channelPara = static_cast<uint64_t>(1) << 48;
    set_channel_para(channelPara);

    __ubuf__ dstType* dstAddr = (__ubuf__ dstType*)__cce_get_tile_ptr(dst);
    uint32_t srcStride = SrcTileData::Rows;
    uint32_t srcOffset = SrcTileData::Rows * ACC_C0_SIZE * (indexCol / ACC_C0_SIZE) +
                         (indexRow * ACC_C0_SIZE + (indexCol % ACC_C0_SIZE));

    validRow = (validRow + c0Size - 1) / c0Size * c0Size;
    __cc__ srcType* srcData = (__cc__ srcType*)__cce_get_tile_ptr(src) + srcOffset;
    pto_copy_matrix_cc_to_ub(
        dstAddr, srcData, 0, validCol, validRow, dstStride, srcStride, 0, subBlockId, 0, 0, quantPre,
        static_cast<uint8_t>(reluMode), false, false, 0, 0, false, false, 0, false, false, false, false, false, true);
}

template <
    typename DstTileData, typename SrcTileData, AccToVecMode mode, QuantMode_t quantPre, ReluPreMode reluMode,
    std::enable_if_t<is_conv_tile_v<DstTileData>, int> = 0>
PTO_INTERNAL void TExtractAccToVec(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol)
{
    static_assert(
        SrcTileData::Compact == CompactMode::Null, "TEXTRACT ConvTile does not support compact mode source tiles.");
    static_assert(
        (mode == AccToVecMode::SingleModeVec0) || (mode == AccToVecMode::SingleModeVec1),
        "TEXTRACT ConvTile destination only support single destination modes.");
    uint16_t validRow = 0;
    uint16_t validCol = 0;
    uint16_t srcValidRow = src.GetValidRow();
    uint16_t srcValidCol = src.GetValidCol();
    uint32_t dstStride =
        GetTExtractConvTileDstStride(dst, validRow, validCol, srcValidRow, srcValidCol, indexRow, indexCol);
    TExtractAccToVec<DstTileData, SrcTileData, mode, quantPre, reluMode>(
        dst.data(), src.data(), validRow, validCol, srcValidRow, srcValidCol, indexRow, indexCol, dstStride);
}

template <typename DstTileData, typename SrcTileData, bool Transpose>
__tf__ PTO_INTERNAL void TExtractToBConv(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t srcCol,
    uint16_t dstValidRow, uint16_t dstValidCol, uint16_t indexRow, uint16_t indexCol)
{
    using DataType = typename SrcTileData::DType;
    constexpr int c0Size = BLOCK_BYTE_SIZE / sizeof(DataType);

    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    __cb__ DataType* dstAddr = (__cb__ DataType*)__cce_get_tile_ptr(dst);
    uint16_t dstValidColAlign = CeilDivision(dstValidCol, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW;
    uint16_t dstValidRowAlign = CeilDivision(dstValidRow, c0Size) * c0Size;
    uint16_t srcColAlign = CeilDivision(srcCol, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW;

    uint16_t srcStride = srcColAlign >> SHIFT_BLOCK_LEN;
    uint16_t dstStride = dstValidColAlign >> SHIFT_BLOCK_LEN;
    uint16_t mStartPosition = indexCol >> SHIFT_BLOCK_LEN;
    uint16_t kStartPosition = (indexRow * sizeof(DataType)) >> SHIFT_BLOCK_BYTE;
    uint8_t mStep = 0;
    uint8_t kStep = 0;

    if constexpr (!Transpose) {
        mStep = dstValidColAlign >> SHIFT_BLOCK_LEN;
        kStep = (dstValidRowAlign * sizeof(DataType)) >> SHIFT_BLOCK_BYTE;
    } else {
        mStep = dstValidRowAlign >> SHIFT_BLOCK_LEN;
        kStep = (dstValidColAlign * sizeof(DataType)) >> SHIFT_BLOCK_BYTE;
    }
    pto_load_cbuf_to_cb<Transpose>(
        dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride);
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TExtractToBConvDispatch(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t srcCol,
    uint16_t dstValidRow, uint16_t dstValidCol, uint16_t indexRow, uint16_t indexCol, bool transpose)
{
    if (transpose) {
        TExtractToBConv<DstTileData, SrcTileData, true>(dst, src, srcCol, dstValidRow, dstValidCol, indexRow, indexCol);
    } else {
        TExtractToBConv<DstTileData, SrcTileData, false>(
            dst, src, srcCol, dstValidRow, dstValidCol, indexRow, indexCol);
    }
}

template <typename DstTileData, typename SrcTileData, bool Transpose>
__tf__ PTO_INTERNAL void TExtractToAConv(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t srcRow,
    uint16_t dstValidRow, uint16_t dstValidCol, uint16_t indexRow, uint16_t indexCol)
{
    using DataType = typename SrcTileData::DType;
    constexpr int c0Size = BLOCK_BYTE_SIZE / sizeof(DataType);
    __cbuf__ DataType* srcAddr = (__cbuf__ DataType*)__cce_get_tile_ptr(src);
    __ca__ DataType* dstAddr = (__ca__ DataType*)__cce_get_tile_ptr(dst);
    uint16_t dstValidColAlign = CeilDivision(dstValidCol, c0Size) * c0Size;
    uint16_t dstValidRowAlign = CeilDivision(dstValidRow, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW;
    uint16_t srcRowAlign = CeilDivision(srcRow, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW;

    uint16_t mStartPosition = indexRow >> SHIFT_BLOCK_LEN;
    uint16_t kStartPosition = (indexCol * sizeof(DataType)) >> SHIFT_BLOCK_BYTE;
    uint16_t mStep = 0;
    uint16_t kStep = 0;
    uint16_t srcStride = srcRowAlign >> SHIFT_BLOCK_LEN;
    uint16_t dstStride = dstValidRowAlign >> SHIFT_BLOCK_LEN;
    if constexpr (Transpose) {
        mStep = dstValidColAlign >> SHIFT_BLOCK_LEN;
        kStep = (dstValidRowAlign * sizeof(DataType)) >> SHIFT_BLOCK_BYTE;
        load_cbuf_to_ca(dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride, 1);
    } else {
        mStep = dstValidRowAlign >> SHIFT_BLOCK_LEN;
        kStep = (dstValidColAlign * sizeof(DataType)) >> SHIFT_BLOCK_BYTE;
        load_cbuf_to_ca(dstAddr, srcAddr, mStartPosition, kStartPosition, mStep, kStep, srcStride, dstStride, 0);
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TExtractToAConvDispatch(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t srcRow,
    uint16_t dstValidRow, uint16_t dstValidCol, uint16_t indexRow, uint16_t indexCol, bool transpose)
{
    if (transpose) {
        TExtractToAConv<DstTileData, SrcTileData, true>(dst, src, srcRow, dstValidRow, dstValidCol, indexRow, indexCol);
    } else {
        TExtractToAConv<DstTileData, SrcTileData, false>(
            dst, src, srcRow, dstValidRow, dstValidCol, indexRow, indexCol);
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TextractConvTileCheck(DstTileData& dst, SrcTileData& src)
{
    static_assert(
        std::is_same_v<typename DstTileData::DType, int8_t> || std::is_same_v<typename DstTileData::DType, uint8_t> ||
            std::is_same_v<typename DstTileData::DType, int16_t> ||
            std::is_same_v<typename DstTileData::DType, uint16_t> ||
            std::is_same_v<typename DstTileData::DType, int32_t> ||
            std::is_same_v<typename DstTileData::DType, uint32_t> ||
            std::is_same_v<typename DstTileData::DType, half> ||
            std::is_same_v<typename DstTileData::DType, bfloat16_t> ||
            std::is_same_v<typename DstTileData::DType, float>,
        "Fix: Data type must be int8_t/uint8_t/int16_t/uint16_t/int32_t/uint32_t/half/bfloat16_t/float!");
    static_assert(SrcTileData::Loc == pto::TileType::Mat, "Fix: Src TileType must be Mat!");
    static_assert(
        DstTileData::Loc == pto::TileType::Left || DstTileData::Loc == pto::TileType::Right,
        "Fix: Dst TileType must be Left or Right!");
    static_assert(
        sizeof(typename DstTileData::DType) == sizeof(typename SrcTileData::DType),
        "Fix: Source dtype must be same with dst dtype!");

    static_assert(
        (SrcTileData::layout == Layout::FRACTAL_Z) || (SrcTileData::layout == Layout::FRACTAL_Z_3D) ||
            (SrcTileData::layout == Layout::NC1HWC0),
        "TExtract: Source layout only support FRACTAL_Z, FRACTAL_Z_3D, or NC1HWC0.");
    if constexpr (DstTileData::Loc == pto::TileType::Right) {
        static_assert(
            (SrcTileData::layout == Layout::FRACTAL_Z) || (SrcTileData::layout == Layout::FRACTAL_Z_3D),
            "TExtract: Right destination only supports FRACTAL_Z and FRACTAL_Z_3D source layouts.");
        constexpr bool isTranspose = DstTileData::SFractal == SLayout::RowMajor && !DstTileData::isRowMajor;
        static_assert(
            (DstTileData::SFractal == SLayout::ColMajor && DstTileData::isRowMajor) || isTranspose,
            "TExtract: Destination layout only support SLayout is ColMajor with BLayout RowMajor, or SLayout is "
            "RowMajor with BLayout ColMajor.");
    } else {
        static_assert(
            SrcTileData::layout == Layout::NC1HWC0,
            "TExtract: Left destination only supports the NC1HWC0 source layout.");
        static_assert(
            DstTileData::SFractal == SLayout::RowMajor,
            "TExtract: Left destination layout only supports SLayout RowMajor.");
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TExtractToAConvUnaligned(
    DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol, bool isTranspose)
{
    // `load_cbuf_to_ca` requires the source row extent (H*W) to be 16-aligned. For an unaligned
    // NC1HWC0 ConvTile, use a 1x1/no-padding/no-stride/no-dilation IMG2COL move: channelSize is
    // the source channel extent, and posM/posK preserve the extraction window.
    uint8_t padList[4] = {0};
    constexpr uint32_t c0Size = BLOCK_BYTE_SIZE / sizeof(typename DstTileData::DType);
    SetFmatrix<SetFmatrixMode::FMATRIX_A_AUTO>(
        static_cast<uint16_t>(src.GetShape(2)), static_cast<uint16_t>(src.GetShape(3)), padList); // set H W
    SetRepeat<SetFmatrixMode::FMATRIX_A_AUTO>(0, 1, 0, DstTileData::Rows / FRACTAL_NZ_ROW, 0);
    SetPadding<SetFmatrixMode::FMATRIX_A_AUTO, typename DstTileData::DType>(typename DstTileData::DType{0});

    const auto validRow = dst.GetValidRow();
    const auto validCol = dst.GetValidCol();

    const auto stepM = isTranspose ? validCol : validRow;
    const auto stepK = isTranspose ? validRow : validCol;
    const auto srcCol = src.GetShape(1) * src.GetShape(4);
    TImg2colToA<DstTileData, SrcTileData, SetFmatrixMode::FMATRIX_A_AUTO>(
        dst.data(), src.data(), stepM, stepK, indexRow, indexCol, 1, 1, 1, 1, 1, 1, isTranspose, srcCol);
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TExtractToAConv(
    DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol, bool isTranspose)
{
    const auto srcRow = src.GetShape(2) * src.GetShape(3); // H*W is row
    if (srcRow % FRACTAL_NZ_ROW == 0) {
        TExtractToAConvDispatch<DstTileData, SrcTileData>(
            dst.data(), src.data(), srcRow, dst.GetValidRow(), dst.GetValidCol(), indexRow, indexCol, isTranspose);
    } else {
        TExtractToAConvUnaligned<DstTileData, SrcTileData>(dst, src, indexRow, indexCol, isTranspose);
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TExtractToBConv(
    DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol, bool isTranspose)
{
    if constexpr (SrcTileData::totalDimCount == 4) { // right ConvTile layout is [C1HW,N/16,16,C0] FRACTAL_Z
        constexpr uint32_t c0ElemCount = C0_SIZE_BYTE / sizeof(typename SrcTileData::DType);
        static_assert(
            SrcTileData::staticShape[2] == FRACTAL_NZ_ROW && SrcTileData::staticShape[3] == c0ElemCount,
            "Fix: The SrcTileData last 2 dim must be static and satisfy [16, 32 / sizeof(DataType)]");
        const auto srcCol = src.GetShape(1) * src.GetShape(2);
        TExtractToBConvDispatch<DstTileData, SrcTileData>(
            dst.data(), src.data(), srcCol, dst.GetValidRow(), dst.GetValidCol(), indexRow, indexCol, isTranspose);
    } else { // [C1,H,W,N,C0] FRACTAL_Z_3D
        TExtractToBConvDispatch<DstTileData, SrcTileData>(
            dst.data(), src.data(), src.GetShape(3), dst.GetValidRow(), dst.GetValidCol(), indexRow, indexCol,
            isTranspose);
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TEXTRACT_CONVTILE_IMPL(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol)
{
    TextractConvTileCheck<DstTileData, SrcTileData>(dst, src);
    const bool isTranspose = src.GetTranspose();
    if constexpr (DstTileData::Loc == pto::TileType::Left) { // left ConvTile layout is [N,C1,H,W,C0]
        TExtractToAConv<DstTileData, SrcTileData>(dst, src, indexRow, indexCol, isTranspose);
    } else {
        TExtractToBConv<DstTileData, SrcTileData>(dst, src, indexRow, indexCol, isTranspose);
    }
}

template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TExtractVecToVecNDImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint32_t indexRow,
    uint32_t indexCol, uint16_t validRow, uint16_t validCol)
{
    __ubuf__ T* dstAddr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcAddr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    constexpr uint32_t dstRowStride = DstTileData::RowStride;
    constexpr uint32_t srcRowStride = SrcTileData::RowStride;

    __ubuf__ T* srcStart = srcAddr + indexRow * srcRowStride + indexCol;
    uint32_t rowBytes = static_cast<uint32_t>(validCol) * sizeof(T);
    uint32_t totalBytes = static_cast<uint32_t>(validRow) * rowBytes;
    uint16_t rowBurstLen = static_cast<uint16_t>(rowBytes / BLOCK_BYTE_SIZE);

    if (validCol == dstRowStride && validCol == srcRowStride && totalBytes >= BLOCK_BYTE_SIZE) {
        uint16_t burstLen = static_cast<uint16_t>(totalBytes / BLOCK_BYTE_SIZE);
        pto_copy_ubuf_to_ubuf((__ubuf__ void*)dstAddr, (__ubuf__ void*)srcStart, 1, burstLen, 0, 0);
    } else {
        uint16_t srcGap = static_cast<uint16_t>((srcRowStride - validCol) * sizeof(T) / BLOCK_BYTE_SIZE);
        uint16_t dstGap = static_cast<uint16_t>((dstRowStride - validCol) * sizeof(T) / BLOCK_BYTE_SIZE);
        pto_copy_ubuf_to_ubuf((__ubuf__ void*)dstAddr, (__ubuf__ void*)srcStart, validRow, rowBurstLen, srcGap, dstGap);
    }
}

template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TExtractVecToVecNDScalarImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint32_t indexRow,
    uint32_t indexCol)
{
    __ubuf__ T* dstAddr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcAddr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    constexpr uint32_t srcRowStride = SrcTileData::RowStride;
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    dstAddr[0] = srcAddr[indexRow * srcRowStride + indexCol];
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TExtractVecToVecNZScalarImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint32_t indexRow,
    uint32_t indexCol)
{
    __ubuf__ T* dstAddr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcAddr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    constexpr uint32_t c0Size = BLOCK_BYTE_SIZE / sizeof(T);
    constexpr uint32_t srcRows = SrcTileData::Rows;
    uint32_t srcOffset = (indexCol / c0Size) * srcRows * c0Size + indexRow * c0Size + (indexCol % c0Size);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    dstAddr[0] = srcAddr[srcOffset];
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

// vector quant
template <typename FpTileData>
__tf__ PTO_INTERNAL void SetFPC(typename FpTileData::TileDType __in__ fp, uint16_t indexCol)
{
    __fbuf__ typename FpTileData::DType* dstAddrFp =
        (__fbuf__ typename FpTileData::DType*)__cce_get_tile_ptr(fp) + indexCol;
    uint64_t deqTensorAddr = ((uint64_t)dstAddrFp >> static_cast<uint64_t>(7)) << 8;
    set_fpc(deqTensorAddr);
}

} // namespace pto
#endif // PTO_TEXTRACT_COMMON_HPP
