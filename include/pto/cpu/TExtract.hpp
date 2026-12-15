/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TEXTRACT_HPP
#define TEXTRACT_HPP

#include <bit>
#include <cassert>
#include "common.hpp"
#include "ConvTileTransfer.hpp"
#include "../common/utils.hpp"
#include <cmath>

namespace pto {

template <typename DstTileData, typename SrcTileData, QuantMode_t quantMode, bool applyRelu, bool scalarQuant = false>
PTO_INTERNAL void TExtract_Impl(
    DstTileData& dst, SrcTileData& src, uint32_t idxRow, uint32_t idxCol, const std::vector<uint64_t>& scalars = {})
{
    assert(dst.GetValidRow() + idxRow <= src.GetValidRow() && dst.GetValidCol() + idxCol <= src.GetValidCol());

    using D = typename DstTileData::DType;
    using S = typename SrcTileData::DType;

    for (size_t c = 0; c < dst.GetValidCol(); c++) {
        // Scalar scales are broadcast over destination columns; vector scales follow source columns.
        const size_t scaleCol = scalarQuant ? c : c + idxCol;
        if constexpr (quantMode != QuantMode_t::NoQuant) {
            assert(scaleCol < scalars.size());
        }
        for (size_t r = 0; r < dst.GetValidRow(); r++) {
            if constexpr (quantMode != QuantMode_t::NoQuant) {
                dst.SetElement(
                    r, c,
                    quantize_element<D, S, quantMode, applyRelu>(
                        src.GetElement(r + idxRow, c + idxCol), scalars[scaleCol]));
            } else {
                S val = src.GetElement(r + idxRow, c + idxCol);
                if constexpr (applyRelu) {
                    val = ReLU(val);
                }
                dst.SetElement(r, c, val);
            }
        }
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TextractConvTileCheck()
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
        DstTileData::Loc == TileType::Left || DstTileData::Loc == TileType::Right,
        "TEXTRACT: ConvTile destination must be Left or Right.");
    static_assert(
        sizeof(typename DstTileData::DType) == sizeof(typename SrcTileData::DType),
        "Fix: Source dtype must be same with dst dtype!");

    if constexpr (DstTileData::Loc == TileType::Left) {
        static_assert(SrcTileData::layout == Layout::NC1HWC0, "TEXTRACT: Left requires an NC1HWC0 source.");
        static_assert(
            DstTileData::SFractal == SLayout::RowMajor && DstTileData::BFractal == BLayout::ColMajor,
            "TEXTRACT: CPU-SIM ConvTile extraction to Left requires an Nz destination.");
    } else {
        static_assert(
            SrcTileData::layout == Layout::FRACTAL_Z || SrcTileData::layout == Layout::FRACTAL_Z_3D,
            "TEXTRACT: Right requires a FRACTAL_Z or FRACTAL_Z_3D source.");
        static_assert(
            DstTileData::SFractal == SLayout::ColMajor && DstTileData::BFractal == BLayout::RowMajor,
            "TEXTRACT: CPU-SIM ConvTile extraction to Right requires a Zn destination.");
        if constexpr (SrcTileData::totalDimCount == 4) {
            constexpr size_t C0 = C0_SIZE_BYTE / sizeof(typename SrcTileData::DType);
            static_assert(
                SrcTileData::staticShape[2] == FRACTAL_NZ_ROW && SrcTileData::staticShape[3] == C0,
                "TEXTRACT: The last two FRACTAL_Z dimensions must be [16, 32 / sizeof(DType)].");
        }
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void checkConvTileLeftExtract(
    const DstTileData& dst, const SrcTileData& src, size_t spatialSize, size_t spatialStart, uint16_t indexCol,
    size_t dstPitch)
{
    constexpr size_t C0 = C0_SIZE_BYTE / sizeof(typename SrcTileData::DType);
    static_assert(
        DstTileData::InnerRows == FRACTAL_NZ_ROW && DstTileData::InnerCols == C0,
        "TEXTRACT: CPU-SIM ConvTile extraction to Left requires complete L0A fractals.");
    PTO_CPU_ASSERT(indexCol % C0 == 0, "TEXTRACT ConvTile to Left: indexCol must be aligned to C0.");
    const size_t rows = dst.GetValidRow();
    const size_t cols = dst.GetValidCol();
    if (rows == 0 || cols == 0) {
        return;
    }

    const bool transpose = src.GetTranspose();
    const size_t channelCount = src.GetShape(1) * src.GetShape(4);
    const size_t spatialCount = transpose ? cols : rows;
    const size_t channelsToCopy = transpose ? rows : cols;
    PTO_CPU_ASSERT(
        spatialCount <= spatialSize && spatialStart <= spatialSize - spatialCount,
        "TEXTRACT: Left extraction window exceeds the source spatial extent.");
    PTO_CPU_ASSERT(
        channelsToCopy <= channelCount && indexCol / C0 * C0 <= channelCount - channelsToCopy,
        "TEXTRACT: Left extraction window exceeds the source channel extent.");

    PTO_CPU_ASSERT(cols <= C0 || dstPitch >= rows, "TEXTRACT: Left destination panels overlap.");
    const size_t lastCol = cols - 1;
    const size_t lastOffset = (lastCol / C0 * dstPitch + rows - 1) * C0 + lastCol % C0;
    PTO_CPU_ASSERT(
        lastOffset < DstTileData::StorageNumel, "TEXTRACT: Left extraction exceeds the destination storage.");
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void extractConvTileToLeft(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol)
{
    using DstType = typename DstTileData::DType;
    constexpr size_t C0 = C0_SIZE_BYTE / sizeof(typename SrcTileData::DType);
    const size_t spatialSize = src.GetShape(2) * src.GetShape(3);
    const bool aligned = spatialSize % FRACTAL_NZ_ROW == 0;
    const size_t spatialStart = aligned ? indexRow / FRACTAL_NZ_ROW * FRACTAL_NZ_ROW : indexRow;
    const bool transpose = src.GetTranspose();
    const size_t rows = dst.GetValidRow();
    const size_t cols = dst.GetValidCol();
    // The aligned load uses the valid extent; IMG2COL SetRepeat encodes declared Rows in whole blocks.
    const size_t dstPitch = aligned ? CeilDivision(rows, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW :
                                      DstTileData::Rows / FRACTAL_NZ_ROW * FRACTAL_NZ_ROW;
    checkConvTileLeftExtract(dst, src, spatialSize, spatialStart, indexCol, dstPitch);

    // Keep the CANN simulator's channel-block selection separate from the alignment check.
    const size_t channelStart = indexCol / C0 * C0;

    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < cols; ++col) {
            const size_t position = spatialStart + (transpose ? col : row);
            const size_t channel = channelStart + (transpose ? row : col);
            const size_t offset = (channel / C0 * spatialSize + position) * C0 + channel % C0;
            const size_t dstOffset = (col / C0 * dstPitch + row) * C0 + col % C0;
            dst.data()[dstOffset] = std::bit_cast<DstType>(src.data()[offset]);
        }
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void extractConvTileToRight(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol)
{
    using DstType = typename DstTileData::DType;
    constexpr size_t C0 = C0_SIZE_BYTE / sizeof(typename SrcTileData::DType);
    constexpr size_t FILTERS_PER_FRACTAL = FRACTAL_NZ_ROW;
    static_assert(
        DstTileData::InnerRows == C0 && DstTileData::InnerCols == FILTERS_PER_FRACTAL && DstTileData::Rows % C0 == 0,
        "TEXTRACT: CPU-SIM ConvTile extraction to Right requires complete L0B fractals.");

    size_t filterCount;
    if constexpr (SrcTileData::totalDimCount == 4) {
        // [C1HW, N/16, 16, C0]
        filterCount = src.GetShape(1) * src.GetShape(2);
    } else {
        // [C1, H, W, N, C0]
        filterCount = src.GetShape(3);
    }
    const size_t filterPitch = CeilDivision(filterCount, FILTERS_PER_FRACTAL) * FILTERS_PER_FRACTAL;
    const size_t kernelInputStart = indexRow / C0 * C0;
    const size_t filterStart = indexCol / FILTERS_PER_FRACTAL * FILTERS_PER_FRACTAL;

    const bool transpose = src.GetTranspose();
    const size_t rows = dst.GetValidRow();
    const size_t cols = dst.GetValidCol();
    // A5 packs Zn row panels using the rounded valid column count, not the declared Cols.
    const size_t dstPitch = CeilDivision(cols, FILTERS_PER_FRACTAL) * FILTERS_PER_FRACTAL;
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < cols; ++col) {
            const size_t kernelInput = kernelInputStart + (transpose ? col : row);
            const size_t filter = filterStart + (transpose ? row : col);

            const size_t offset = (kernelInput / C0 * filterPitch + filter) * C0 + kernelInput % C0;
            const size_t dstOffset = (row / C0 * dstPitch + col) * C0 + row % C0;
            dst.data()[dstOffset] = std::bit_cast<DstType>(src.data()[offset]);
        }
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TEXTRACT_CONVTILE_IMPL(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol)
{
    TextractConvTileCheck<DstTileData, SrcTileData>();
    if constexpr (DstTileData::Loc == TileType::Left) {
        extractConvTileToLeft(dst, src, indexRow, indexCol);
    } else {
        extractConvTileToRight(dst, src, indexRow, indexCol);
    }
}

template <
    typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TEXTRACT_IMPL(DstTileData& dst, SrcTileData& src, uint16_t idxRow, uint16_t idxCol)
{
    (void)Phase;
    if constexpr (is_conv_tile_v<DstTileData> && SrcTileData::Loc == TileType::Acc) {
        constexpr bool useRelu = reluMode == ReluPreMode::NormalRelu;
        AccToConvTileTransfer<false, DstTileData, SrcTileData, QuantMode_t::NoQuant, useRelu>(dst, src, idxRow, idxCol);
    } else if constexpr (is_conv_tile_v<SrcTileData>) {
        TEXTRACT_CONVTILE_IMPL(dst, src, idxRow, idxCol);
    } else {
        constexpr bool useRelu = reluMode == ReluPreMode::NormalRelu;
        TExtract_Impl<DstTileData, SrcTileData, QuantMode_t::NoQuant, useRelu>(dst, src, idxRow, idxCol);
    }
}

template <typename DstTileData, typename SrcTileData, AccToVecMode mode, ReluPreMode reluMode>
PTO_INTERNAL void TEXTRACT_IMPL(DstTileData& dst, SrcTileData& src, uint32_t idxRow, uint32_t idxCol)
{
    constexpr bool useRelu = reluMode == ReluPreMode::NormalRelu;
    if constexpr (is_conv_tile_v<DstTileData> && SrcTileData::Loc == TileType::Acc) {
        AccToConvTileTransfer<false, DstTileData, SrcTileData, QuantMode_t::NoQuant, useRelu>(dst, src, idxRow, idxCol);
    } else {
        TExtract_Impl<DstTileData, SrcTileData, QuantMode_t::NoQuant, useRelu>(dst, src, idxRow, idxCol);
    }
}

template <typename DstTileData, typename SrcTileData, ReluPreMode reluMode, STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TEXTRACT_IMPL(
    DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, uint32_t idxRow, uint32_t idxCol)
{
    (void)Phase;
    constexpr QuantMode_t quantPre = GetScalarPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    constexpr bool useRelu = reluMode == ReluPreMode::NormalRelu;
    if constexpr (is_conv_tile_v<DstTileData> && SrcTileData::Loc == TileType::Acc) {
        std::vector<uint64_t> scalars(dst.GetValidShape(1), preQuantScalar);
        AccToConvTileTransfer<false, DstTileData, SrcTileData, quantPre, useRelu, true>(
            dst, src, idxRow, idxCol, scalars);
    } else {
        std::vector<uint64_t> scalars(dst.GetValidCol(), preQuantScalar);
        TExtract_Impl<DstTileData, SrcTileData, quantPre, useRelu, true>(dst, src, idxRow, idxCol, scalars);
    }
}

template <typename DstTileData, typename SrcTileData, AccToVecMode mode, ReluPreMode reluMode>
PTO_INTERNAL void TEXTRACT_IMPL(
    DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, uint32_t idxRow, uint32_t idxCol)
{
    constexpr QuantMode_t quantPre = GetScalarPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    constexpr bool useRelu = reluMode == ReluPreMode::NormalRelu;
    if constexpr (is_conv_tile_v<DstTileData> && SrcTileData::Loc == TileType::Acc) {
        std::vector<uint64_t> scalars(dst.GetValidShape(1), preQuantScalar);
        AccToConvTileTransfer<false, DstTileData, SrcTileData, quantPre, useRelu, true>(
            dst, src, idxRow, idxCol, scalars);
    } else {
        std::vector<uint64_t> scalars(dst.GetValidCol(), preQuantScalar);
        TExtract_Impl<DstTileData, SrcTileData, quantPre, useRelu, true>(dst, src, idxRow, idxCol, scalars);
    }
}

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode,
    STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TEXTRACT_IMPL(DstTileData& dst, SrcTileData& src, FpTileData& fp, uint32_t idxRow, uint32_t idxCol)
{
    (void)Phase;
    constexpr QuantMode_t quantPre = GetVectorPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    constexpr bool useRelu = reluMode == ReluPreMode::NormalRelu;

    std::vector<uint64_t> scalars(fp.GetValidCol(), 0);
    for (size_t i = 0; i < fp.GetValidCol(); i++) {
        const size_t quantTileIdx = GetTileElementOffset<FpTileData>(0, i);
        scalars[i] = fp.data()[quantTileIdx];
    }
    if constexpr (is_conv_tile_v<DstTileData> && SrcTileData::Loc == TileType::Acc) {
        AccToConvTileTransfer<false, DstTileData, SrcTileData, quantPre, useRelu>(dst, src, idxRow, idxCol, scalars);
    } else {
        TExtract_Impl<DstTileData, SrcTileData, quantPre, useRelu>(dst, src, idxRow, idxCol, scalars);
    }
}

template <typename DstTileData, typename SrcTileData, typename FpTileData, AccToVecMode mode, ReluPreMode reluMode>
PTO_INTERNAL void TEXTRACT_IMPL(DstTileData& dst, SrcTileData& src, FpTileData& fp, uint32_t idxRow, uint32_t idxCol)
{
    constexpr QuantMode_t quantPre = GetVectorPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    constexpr bool useRelu = reluMode == ReluPreMode::NormalRelu;

    std::vector<uint64_t> scalars(fp.GetValidCol(), 0);
    for (size_t i = 0; i < fp.GetValidCol(); i++) {
        const size_t quantTileIdx = GetTileElementOffset<FpTileData>(0, i);
        scalars[i] = fp.data()[quantTileIdx];
    }
    if constexpr (is_conv_tile_v<DstTileData> && SrcTileData::Loc == TileType::Acc) {
        AccToConvTileTransfer<false, DstTileData, SrcTileData, quantPre, useRelu>(dst, src, idxRow, idxCol, scalars);
    } else {
        TExtract_Impl<DstTileData, SrcTileData, quantPre, useRelu>(dst, src, idxRow, idxCol, scalars);
    }
}

// Structural checks for the two-destination ND->2xNZ overload. The CPU simulator is
// layout-aware through GetElement/SetElement (tile_offsets.hpp maps the logical (r, c)
// to the NZ physical offset), so the copy itself is element-wise; these checks pin the
// interface to the same ND source / NZ destination contract as the A5/A2A3 backends
// (see docs/en/isa/TEXTRACT.md, "ND -> 2xNZ extraction path").
template <typename T, typename DstTileData, typename SrcTileData>
PTO_INTERNAL void CheckTExtractNdToNzCpu()
{
    static_assert(
        SrcTileData::Loc == TileType::Vec && DstTileData::Loc == TileType::Vec,
        "TEXTRACT ND->2xNZ (CPU): Source and destinations must be Vec (UB) tiles.");
    static_assert(
        SrcTileData::isRowMajor && SrcTileData::SFractal == SLayout::NoneBox,
        "TEXTRACT ND->2xNZ (CPU): Source must be ND (RowMajor, NoneBox).");
    static_assert(
        !DstTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor,
        "TEXTRACT ND->2xNZ (CPU): Destination must be NZ (ColMajor, RowMajor fractal).");
    static_assert(
        std::is_same_v<typename DstTileData::DType, typename SrcTileData::DType>,
        "TEXTRACT ND->2xNZ (CPU): Source and destination data types must match.");
    constexpr uint32_t c0Size = BLOCK_BYTE_SIZE / sizeof(T);
    static_assert(DstTileData::Cols % c0Size == 0, "TEXTRACT ND->2xNZ (CPU): Destination cols must be c0-aligned.");
    static_assert(
        (SrcTileData::RowStride * sizeof(T)) % BLOCK_BYTE_SIZE == 0,
        "TEXTRACT ND->2xNZ (CPU): Source row stride must be 32-byte aligned.");
}

// Two-destination ND->2xNZ extraction: extracts two independent ND sub-windows from a
// single ND source and writes each as a separate NZ destination. Each window k copies
// dst_k[r][c] = src[indexRow_k + r][indexCol_k + c] for the valid window, leaving the
// rest of the destination tile untouched (callers zero the padding, e.g. ZeroDst).
template <typename Dst0TileData, typename Dst1TileData, typename SrcTileData>
PTO_INTERNAL void TEXTRACT_ND2XNZ_IMPL(
    Dst0TileData& dst0, Dst1TileData& dst1, SrcTileData& src, uint16_t indexRow0, uint16_t indexCol0,
    uint16_t indexRow1, uint16_t indexCol1)
{
    using T = typename SrcTileData::DType;
    CheckTExtractNdToNzCpu<T, Dst0TileData, SrcTileData>();
    CheckTExtractNdToNzCpu<T, Dst1TileData, SrcTileData>();

    const uint32_t validRow0 = dst0.GetValidRow();
    const uint32_t validCol0 = dst0.GetValidCol();
    const uint32_t validRow1 = dst1.GetValidRow();
    const uint32_t validCol1 = dst1.GetValidCol();

    PTO_CPU_ASSERT(
        indexRow0 + validRow0 <= SrcTileData::Rows,
        "TEXTRACT ND->2xNZ (CPU): window0 indexRow + validRow exceeds srcRows!");
    PTO_CPU_ASSERT(
        indexCol0 + validCol0 <= SrcTileData::Cols,
        "TEXTRACT ND->2xNZ (CPU): window0 indexCol + validCol exceeds srcCols!");
    PTO_CPU_ASSERT(
        indexRow1 + validRow1 <= SrcTileData::Rows,
        "TEXTRACT ND->2xNZ (CPU): window1 indexRow + validRow exceeds srcRows!");
    PTO_CPU_ASSERT(
        indexCol1 + validCol1 <= SrcTileData::Cols,
        "TEXTRACT ND->2xNZ (CPU): window1 indexCol + validCol exceeds srcCols!");

    for (size_t c = 0; c < validCol0; c++) {
        for (size_t r = 0; r < validRow0; r++) {
            dst0.SetElement(r, c, src.GetElement(r + indexRow0, c + indexCol0));
        }
    }
    for (size_t c = 0; c < validCol1; c++) {
        for (size_t r = 0; r < validRow1; r++) {
            dst1.SetElement(r, c, src.GetElement(r + indexRow1, c + indexCol1));
        }
    }
}

} // namespace pto
#endif // TEXTRACT_HPP
