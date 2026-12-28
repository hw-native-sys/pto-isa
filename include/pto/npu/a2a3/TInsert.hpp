/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TINSERT_HPP
#define TINSERT_HPP
#include "common.hpp"

namespace pto {

template <typename T, typename DstTileData, typename SrcTileData>
__tf__ AICORE void TInsertVecToVecNDUnaligned(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint32_t indexRow, uint32_t indexCol)
{
    __ubuf__ T* dstAddr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcAddr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    constexpr uint32_t srcRowStride = SrcTileData::RowStride;
    constexpr uint32_t dstRowStride = DstTileData::RowStride;
    __ubuf__ T* dstStart = dstAddr + indexRow * dstRowStride + indexCol;
    uint32_t totalBytes = static_cast<uint32_t>(validCol) * sizeof(T);
    uint32_t alignedBytes = (totalBytes / BLOCK_BYTE_SIZE) * BLOCK_BYTE_SIZE;
    uint32_t tailBytes = totalBytes - alignedBytes;
    if (alignedBytes > 0) {
        uint16_t burstLen = static_cast<uint16_t>(alignedBytes / BLOCK_BYTE_SIZE);
        uint16_t srcGap = static_cast<uint16_t>((srcRowStride * sizeof(T) - alignedBytes) / BLOCK_BYTE_SIZE);
        uint16_t dstGap = static_cast<uint16_t>((dstRowStride * sizeof(T) - alignedBytes) / BLOCK_BYTE_SIZE);
        pto_copy_ubuf_to_ubuf((__ubuf__ void*)dstStart, (__ubuf__ void*)srcAddr, validRow, burstLen, srcGap, dstGap);
    }
    if (tailBytes > 0) {
        uint32_t alignedElems = alignedBytes / sizeof(T);
        __ubuf__ uint16_t* srcTail = (__ubuf__ uint16_t*)(srcAddr + alignedElems);
        __ubuf__ uint16_t* dstTail = (__ubuf__ uint16_t*)(dstStart + alignedElems);
        constexpr uint32_t srcStrideU16 = srcRowStride * sizeof(T) / sizeof(uint16_t);
        constexpr uint32_t dstStrideU16 = dstRowStride * sizeof(T) / sizeof(uint16_t);
        constexpr uint16_t srcRptU16 = static_cast<uint16_t>(srcRowStride * sizeof(T) / BLOCK_BYTE_SIZE);
        constexpr uint16_t dstRptU16 = static_cast<uint16_t>(dstRowStride * sizeof(T) / BLOCK_BYTE_SIZE);
        uint64_t tailU16 = static_cast<uint64_t>(tailBytes / sizeof(uint16_t));
        set_mask_count();
        set_vector_mask(0, tailU16);
        uint16_t remainRows = validRow;
        while (remainRows > 0) {
            uint8_t chunk =
                remainRows > REPEAT_MAX ? static_cast<uint8_t>(REPEAT_MAX) : static_cast<uint8_t>(remainRows);
            vcopy(dstTail, srcTail, chunk, 1, 1, dstRptU16, srcRptU16);
            remainRows -= chunk;
            srcTail += static_cast<uint32_t>(chunk) * srcStrideU16;
            dstTail += static_cast<uint32_t>(chunk) * dstStrideU16;
        }
        set_mask_norm();
        set_vector_mask(-1, -1);
    }
}

template <typename T, typename DstTileData, typename SrcTileData>
__tf__ AICORE void TInsertVecToVecNZUnaligned(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint32_t indexRow, uint32_t indexCol)
{
    __ubuf__ T* dstAddr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcAddr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    constexpr uint32_t typeSize = sizeof(T);
    constexpr uint32_t c0Size = BLOCK_BYTE_SIZE / typeSize;
    constexpr uint32_t srcRows = SrcTileData::Rows;
    constexpr uint32_t dstRows = DstTileData::Rows;
    uint16_t fullStripes = static_cast<uint16_t>(validCol / c0Size);
    uint16_t tailCols = static_cast<uint16_t>(validCol % c0Size);
    uint32_t dstOffsetBase = (indexCol / c0Size) * dstRows * c0Size + indexRow * c0Size;
    if (fullStripes > 0) {
        uint16_t burstLen = validRow;
        uint16_t srcGap = static_cast<uint16_t>(srcRows - validRow);
        uint16_t dstGap = static_cast<uint16_t>(dstRows - validRow);
        pto_copy_ubuf_to_ubuf(
            (__ubuf__ void*)(dstAddr + dstOffsetBase), (__ubuf__ void*)srcAddr, fullStripes, burstLen, srcGap, dstGap);
    }
    if (tailCols > 0) {
        uint32_t srcTailElems = static_cast<uint32_t>(fullStripes) * srcRows * c0Size;
        uint32_t dstTailElems = dstOffsetBase + static_cast<uint32_t>(fullStripes) * dstRows * c0Size;
        __ubuf__ uint16_t* srcTail = (__ubuf__ uint16_t*)(srcAddr + srcTailElems);
        __ubuf__ uint16_t* dstTail = (__ubuf__ uint16_t*)(dstAddr + dstTailElems);
        uint64_t tailU16 = static_cast<uint64_t>(tailCols) * typeSize / sizeof(uint16_t);
        constexpr uint16_t rptStride = static_cast<uint16_t>(c0Size * typeSize / BLOCK_BYTE_SIZE);
        constexpr uint32_t strideU16 = c0Size * typeSize / sizeof(uint16_t);
        set_mask_count();
        set_vector_mask(0, tailU16);
        uint16_t remainRows = validRow;
        while (remainRows > 0) {
            uint8_t chunk =
                remainRows > REPEAT_MAX ? static_cast<uint8_t>(REPEAT_MAX) : static_cast<uint8_t>(remainRows);
            vcopy(dstTail, srcTail, chunk, 1, 1, rptStride, rptStride);
            remainRows -= chunk;
            srcTail += static_cast<uint32_t>(chunk) * strideU16;
            dstTail += static_cast<uint32_t>(chunk) * strideU16;
        }
        set_mask_norm();
        set_vector_mask(-1, -1);
    }
}

template <
    typename DstTileData, typename SrcTileData, QuantMode_t QuantPre, ReluPreMode reluMode,
    STPhase Phase = STPhase::Unspecified>
__tf__ PTO_INTERNAL void TInsertAccToMat(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t indexRow, uint16_t indexCol)
{
    using SrcType = typename SrcTileData::DType;
    using DstType = typename DstTileData::DType;
    constexpr int32_t c0Size = BLOCK_BYTE_SIZE / sizeof(DstType);
    uint32_t dstOffset = DstTileData::Rows * c0Size * (indexCol / c0Size) + (indexRow * c0Size + (indexCol % c0Size));
    __cc__ SrcType* srcAddr = (__cc__ SrcType*)__cce_get_tile_ptr(src);
    __cbuf__ DstType* dstAddr = (__cbuf__ DstType*)__cce_get_tile_ptr(dst) + dstOffset;

    constexpr uint32_t dstStrideD = DstTileData::Rows;
    constexpr uint16_t srcStride = SrcTileData::Rows;
    uint16_t nSize = CeilDivision(validCol, c0Size) * c0Size;
    constexpr uint8_t unitFlagCtrl = static_cast<uint8_t>(Phase);
    pto_copy_matrix_cc_to_cbuf(
        dstAddr, srcAddr, 0, nSize, SrcTileData::Rows, dstStrideD, srcStride, unitFlagCtrl, QuantPre,
        static_cast<uint8_t>(reluMode), false, false);
}

#include "pto/common/arch/memory/tinsert_common.hpp"

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TInsertVecToVecNDDispatch(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol)
{
    using T = typename DstTileData::DType;
    CheckTInsertVecToVecND<DstTileData, SrcTileData>();
    uint32_t idxRow = static_cast<uint32_t>(indexRow);
    uint32_t idxCol = static_cast<uint32_t>(indexCol);
    if constexpr (SrcTileData::ValidRow == 1 && SrcTileData::ValidCol == 1) {
        PTO_ASSERT(
            idxRow < DstTileData::Rows, "TINSERT ND Vec->Vec : indexRow exceeds dstRows! indexRow=%u, dstRows=%u.",
            idxRow, DstTileData::Rows);
        PTO_ASSERT(
            idxCol < DstTileData::Cols, "TINSERT ND Vec->Vec : indexCol exceeds dstCols! indexCol=%u, dstCols=%u.",
            idxCol, DstTileData::Cols);
        TInsertVecToVecNDScalar<T, DstTileData, SrcTileData>(dst.data(), src.data(), idxRow, idxCol);
    } else {
        uint16_t validRow = static_cast<uint16_t>(src.GetValidRow());
        uint16_t validCol = static_cast<uint16_t>(src.GetValidCol());
        if constexpr (SrcTileData::ValidCol == DYNAMIC) {
            PTO_ASSERT(
                (static_cast<uint32_t>(validCol) * sizeof(T)) % sizeof(uint16_t) == 0,
                "TINSERT ND Vec->Vec : SrcTile validCol bytes must be at least 2-byte aligned. validCol=%u.", validCol);
        }
        PTO_ASSERT(
            idxCol * sizeof(T) % BLOCK_BYTE_SIZE == 0,
            "TINSERT ND Vec->Vec : indexCol bytes must be 32-byte aligned (A3 limitation). indexCol=%u, "
            "alignment=%lu.",
            idxCol, static_cast<unsigned long>(BLOCK_BYTE_SIZE));
        PTO_ASSERT(
            idxRow + validRow <= DstTileData::Rows,
            "TINSERT ND Vec->Vec : indexRow + srcValidRow exceeds destination rows! indexRow=%u, srcValidRow=%u, "
            "dstRows=%u.",
            idxRow, validRow, DstTileData::Rows);
        PTO_ASSERT(
            idxCol + validCol <= DstTileData::Cols,
            "TINSERT ND Vec->Vec : indexCol + srcValidCol exceeds destination cols! indexCol=%u, srcValidCol=%u, "
            "dstCols=%u.",
            idxCol, validCol, DstTileData::Cols);
        if constexpr (SrcTileData::ValidRow == DYNAMIC || SrcTileData::ValidCol == DYNAMIC) {
            if (validRow == 0 || validCol == 0) {
                return;
            }
        }
        if constexpr (SrcTileData::ValidCol > 0 && (SrcTileData::ValidCol * sizeof(T)) % BLOCK_BYTE_SIZE == 0) {
            TInsertVecToVecNDAligned<T, DstTileData, SrcTileData>(
                dst.data(), src.data(), validRow, validCol, idxRow, idxCol);
        } else {
            TInsertVecToVecNDUnaligned<T, DstTileData, SrcTileData>(
                dst.data(), src.data(), validRow, validCol, idxRow, idxCol);
        }
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TINSERT_IMPL(DstTileData& dst, SrcTileData& src, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    if constexpr (DstTileData::Loc == TileType::Vec && SrcTileData::Loc == TileType::Vec) {
        CheckTInsertVecToVecCommon<DstTileData, SrcTileData>();
        if constexpr (
            DstTileData::isRowMajor && SrcTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox &&
            SrcTileData::SFractal == SLayout::NoneBox) {
            TInsertVecToVecNDDispatch<DstTileData, SrcTileData>(dst, src, indexRow, indexCol);
        } else if constexpr (
            !DstTileData::isRowMajor && !SrcTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor &&
            SrcTileData::SFractal == SLayout::RowMajor) {
            TInsertVecToVecNZDispatch<DstTileData, SrcTileData>(dst, src, indexRow, indexCol);
        } else {
            static_assert(
                !std::is_same_v<DstTileData, DstTileData>,
                "TINSERT Vec->Vec : Source and destination layout must match (both ND or both NZ).");
        }
    } else {
        CheckTMovAccToMat<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, true>();
        PTO_ASSERT(
            indexRow + SrcTileData::Rows <= DstTileData::Rows,
            "The sum of indexRow and srcRows should be no greater than dstRows! indexRow=%u, srcRows=%u, dstRows=%u.",
            indexRow, SrcTileData::Rows, DstTileData::Rows);
        PTO_ASSERT(
            indexCol + SrcTileData::Cols <= DstTileData::Cols,
            "The sum of indexCol and srcCols should be no greater than dstCols! indexCol=%u, srcCols=%u, dstCols=%u.",
            indexCol, SrcTileData::Cols, DstTileData::Cols);
        constexpr QuantMode_t quantPre =
            GetCastPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
        TInsertAccToMat<DstTileData, SrcTileData, quantPre, ReluPreMode::NoRelu>(
            dst.data(), src.data(), src.GetValidRow(), src.GetValidCol(), indexRow, indexCol);
    }
}

// relu
template <typename DstTileData, typename SrcTileData, ReluPreMode reluMode, STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TINSERT_IMPL(DstTileData& dst, SrcTileData& src, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    CheckTMovAccToMat<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, true>();
    PTO_ASSERT(
        indexRow + SrcTileData::Rows <= DstTileData::Rows,
        "The sum of indexRow and srcRows should be no greater than dstRows! indexRow=%u, srcRows=%u, dstRows=%u.",
        indexRow, SrcTileData::Rows, DstTileData::Rows);
    PTO_ASSERT(
        indexCol + SrcTileData::Cols <= DstTileData::Cols,
        "The sum of indexCol and srcCols should be no greater than dstCols! indexCol=%u, srcCols=%u, dstCols=%u.",
        indexCol, SrcTileData::Cols, DstTileData::Cols);
    constexpr QuantMode_t quantPre = GetCastPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    TInsertAccToMat<DstTileData, SrcTileData, quantPre, reluMode, Phase>(
        dst.data(), src.data(), src.GetValidRow(), src.GetValidCol(), indexRow, indexCol);
}

// scalar quant
template <
    typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TINSERT_IMPL(
    DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    CheckTMovAccToMat<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, false>();
    PTO_ASSERT(
        indexCol + SrcTileData::Cols <= DstTileData::Cols,
        "The sum of indexCol and srcCols should be no greater than dstCols! indexCol=%u, srcCols=%u, dstCols=%u.",
        indexCol, SrcTileData::Cols, DstTileData::Cols);
    PTO_ASSERT(
        indexRow + SrcTileData::Rows <= DstTileData::Rows,
        "The sum of indexRow and srcRows should be no greater than dstRows! indexRow=%u, srcRows=%u, dstRows=%u.",
        indexRow, SrcTileData::Rows, DstTileData::Rows);
    constexpr QuantMode_t quantPre = GetScalarPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    set_quant_pre(preQuantScalar);
    TInsertAccToMat<DstTileData, SrcTileData, quantPre, reluMode, Phase>(
        dst.data(), src.data(), src.GetValidRow(), src.GetValidCol(), indexRow, indexCol);
}

// vector quant
template <
    typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TINSERT_IMPL(
    DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    CheckTMovAccToMat<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, false>();
    PTO_ASSERT(
        indexRow + SrcTileData::Rows <= DstTileData::Rows,
        "The sum of indexRow and srcRows should be no greater than dstRows! indexRow=%u, srcRows=%u, dstRows=%u.",
        indexRow, SrcTileData::Rows, DstTileData::Rows);
    PTO_ASSERT(
        indexCol + SrcTileData::Cols <= DstTileData::Cols,
        "The sum of indexCol and srcCols should be no greater than dstCols! indexCol=%u, srcCols=%u, dstCols=%u.",
        indexCol, SrcTileData::Cols, DstTileData::Cols);
    static_assert(FpTileData::Loc == TileType::Scaling, "Fp only support Scaling.");
    constexpr QuantMode_t quantPre = GetVectorPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    SetFPCInsert<FpTileData>(fp.data());
    TInsertAccToMat<DstTileData, SrcTileData, quantPre, reluMode, Phase>(
        dst.data(), src.data(), src.GetValidRow(), src.GetValidCol(), indexRow, indexCol);
}
} // namespace pto
#endif // TINSERT_HPP
