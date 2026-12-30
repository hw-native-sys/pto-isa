/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include "utils.hpp"
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
#include "TExtractCommon.hpp"
#endif
#include "pto/common/arch/register/tinsert_common.hpp"

namespace pto {
template <
    typename DstTileData, typename SrcTileData, QuantMode_t QuantPre, ReluPreMode reluMode,
    STPhase Phase = STPhase::Unspecified>
__tf__ PTO_INTERNAL void TInsertAccToMat(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t indexRow, uint16_t indexCol)
{
    using dstType = typename DstTileData::DType;
    constexpr bool channelSplitEnable = (!DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::RowMajor)) &&
                                        (std::is_same_v<dstType, float>) &&
                                        (DstTileData::SFractalSize == CUBE_BLOCK_SIZE);
    constexpr int32_t c0Size = (!channelSplitEnable) && (DstTileData::SFractalSize == 2 * CUBE_BLOCK_SIZE) ?
                                   2 * C0_SIZE_BYTE / sizeof(dstType) :
                                   C0_SIZE_BYTE / sizeof(dstType);
    uint32_t dstOffset = DstTileData::Rows * c0Size * (indexCol / c0Size) + (indexRow * c0Size + (indexCol % c0Size));
    constexpr uint32_t dstStride = DstTileData::Rows * c0Size;
    uint16_t nSize = CeilDivision(validCol, c0Size) * c0Size;
    __cbuf__ dstType* dstAddr = (__cbuf__ dstType*)__cce_get_tile_ptr(dst) + dstOffset;
    __cc__ typename SrcTileData::DType* srcData = (__cc__ typename SrcTileData::DType*)__cce_get_tile_ptr(src);
    constexpr uint8_t unitFlagCtrl = static_cast<uint8_t>(Phase);

    pto_copy_matrix_cc_to_cbuf(
        dstAddr, srcData, 0, nSize, SrcTileData::Rows, dstStride, SrcTileData::Rows, 0, 0, unitFlagCtrl, QuantPre,
        static_cast<uint8_t>(reluMode), channelSplitEnable, false, 0, 0, false, false, 0, false, false, false, false,
        false, false);
}

template <typename DstTileData, typename SrcTileData, AccToVecMode mode, QuantMode_t QuantPre, ReluPreMode reluMode>
__tf__ PTO_INTERNAL void TInsertAccToVec(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t indexRow, uint16_t indexCol)
{
    using dstType = typename DstTileData::DType;
    if constexpr (mode == AccToVecMode::DualModeSplitM || mode == AccToVecMode::DualModeSplitN) {
        static_assert(QuantPre == QuantMode_t::NoQuant, "TInsert L0C->UB: Quant is not support in dual Dst Mode.");
        static_assert(reluMode == ReluPreMode::NoRelu, "TInsert L0C->UB: ReluPre is not support in dual Dst Mode.");
        static_assert(
            !(!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox),
            "TInsert L0C->UB: NZ2DN is not support in dual Dst Mode.");
    }
    constexpr bool subBlockId = (mode == AccToVecMode::SingleModeVec1);
    constexpr uint8_t dualDstCtl = GetDualDstCtl<DstTileData, SrcTileData, mode, QuantPre>();
    constexpr bool enableNz2Nd = (DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox);
    constexpr bool enableNz2Dn = (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox);
    constexpr bool enableNz2Nz = (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor);
    constexpr bool channelSplitEnable =
        enableNz2Nz && (std::is_same_v<dstType, float>) && (DstTileData::SFractalSize == CUBE_BLOCK_SIZE);
    constexpr uint32_t dstStride = GetTmovAccDstStride<DstTileData, SrcTileData>();

    uint32_t dstOffset;
    if constexpr (enableNz2Nd) {
        dstOffset = static_cast<uint32_t>(indexRow) * DstTileData::Cols + indexCol;
        constexpr int32_t c0Size = BLOCK_BYTE_SIZE / sizeof(dstType);
        validCol = (validCol + c0Size - 1) / c0Size * c0Size;
    } else if constexpr (enableNz2Dn) {
        dstOffset = static_cast<uint32_t>(indexCol) * DstTileData::Rows + indexRow;
        constexpr int32_t c0Size = BLOCK_BYTE_SIZE / sizeof(dstType);
        validRow = (validRow + c0Size - 1) / c0Size * c0Size;
    } else {
        constexpr int32_t c0Size = (!channelSplitEnable) && (DstTileData::SFractalSize == 2 * CUBE_BLOCK_SIZE) ?
                                       2 * C0_SIZE_BYTE / sizeof(dstType) :
                                       C0_SIZE_BYTE / sizeof(dstType);
        dstOffset = DstTileData::Rows * c0Size * (indexCol / c0Size) + (indexRow * c0Size + (indexCol % c0Size));
    }

    if constexpr (enableNz2Nz) {
        constexpr int32_t c0Size = BLOCK_BYTE_SIZE / sizeof(dstType);
        validRow = SrcTileData::Rows;
        if constexpr ((mode == AccToVecMode::SingleModeVec0 || mode == AccToVecMode::SingleModeVec1)) {
            if constexpr (std::is_same_v<dstType, float>) {
                constexpr int32_t align = channelSplitEnable ? c0Size : FRACTAL_NZ_ROW;
                validCol = CeilDivision(static_cast<uint32_t>(validCol), static_cast<uint32_t>(align)) * align;
            } else {
                validCol = CeilDivision(static_cast<uint32_t>(validCol), static_cast<uint32_t>(c0Size)) * c0Size;
            }
        } else if constexpr (mode == AccToVecMode::DualModeSplitM) {
            validCol =
                CeilDivision(static_cast<uint32_t>(validCol), static_cast<uint32_t>(FRACTAL_NZ_ROW)) * FRACTAL_NZ_ROW;
        } else {
            validCol =
                CeilDivision(static_cast<uint32_t>(validCol), static_cast<uint32_t>(BLOCK_BYTE_SIZE)) * BLOCK_BYTE_SIZE;
        }
    }

    if constexpr (enableNz2Nd) {
        SetLoop3Para();
    } else if constexpr (enableNz2Dn) {
        SetLoop3Para();
        constexpr uint64_t channelPara = static_cast<uint64_t>(1) << 48;
        set_channel_para(channelPara);
    }

    auto srcStride = (validRow + BLOCK_LEN - 1) / BLOCK_LEN * BLOCK_LEN;
    __ubuf__ dstType* dstAddr = (__ubuf__ dstType*)__cce_get_tile_ptr(dst) + dstOffset;
    __cc__ typename SrcTileData::DType* srcData = (__cc__ typename SrcTileData::DType*)__cce_get_tile_ptr(src);

    pto_copy_matrix_cc_to_ub(
        dstAddr, srcData, 0, validCol, validRow, dstStride, srcStride, dualDstCtl, subBlockId, 0, 0, QuantPre,
        static_cast<uint8_t>(reluMode), channelSplitEnable, enableNz2Nd, 0, 0, false, false, 0, false, false, false,
        false, false, enableNz2Dn);
}

template <typename FpTileData>
__tf__ PTO_INTERNAL void SetFPCInsert(typename FpTileData::TileDType __in__ fp)
{
    __fbuf__ typename FpTileData::DType* dstAddrFp = (__fbuf__ typename FpTileData::DType*)__cce_get_tile_ptr(fp);
    uint64_t deqTensorAddr = ((uint64_t)dstAddrFp >> static_cast<uint64_t>(7)) << 8;
    set_fpc(deqTensorAddr);
}

template <typename DstTileData>
PTO_INTERNAL uint32_t GetTInsertConvTileDstStride(
    DstTileData& dst, uint16_t validRow, uint16_t validCol, uint16_t indexRow, uint16_t indexCol)
{
    static_assert(DstTileData::Loc == TileType::Vec, "TINSERT ConvTile destination only support Vec.");
    static_assert(
        (DstTileData::layout == Layout::NCHW) || (DstTileData::layout == Layout::NCDHW),
        "TINSERT ConvTile destination only support NCHW or NCDHW.");
    static_assert(DstTileData::totalDimCount == 5, "TINSERT ConvTile destination shape must have 5 dimensions.");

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
    PTO_ASSERT(
        validRow <= n * h * w,
        "TINSERT ConvTile: validRow must not exceed N * H * W. validRow=%u, N=%lu, H=%lu, W=%lu.", validRow,
        static_cast<unsigned long>(n), static_cast<unsigned long>(h), static_cast<unsigned long>(w));
    PTO_ASSERT(
        validCol <= c, "TINSERT ConvTile: validCol must not exceed C. validCol=%u, C=%lu.", validCol,
        static_cast<unsigned long>(c));
    PTO_ASSERT(
        indexRow + validRow <= n * h * w,
        "TINSERT ConvTile: inserted rows are out of range. indexRow=%u, validRow=%u, N=%lu, H=%lu, W=%lu.", indexRow,
        validRow, static_cast<unsigned long>(n), static_cast<unsigned long>(h), static_cast<unsigned long>(w));
    PTO_ASSERT(
        indexCol + validCol <= c, "TINSERT ConvTile: inserted cols are out of range. indexCol=%u, validCol=%u, C=%lu.",
        indexCol, validCol, static_cast<unsigned long>(c));
    return dstStride;
}

template <
    typename DstTileData, typename SrcTileData, AccToVecMode mode, QuantMode_t QuantPre, ReluPreMode reluMode,
    STPhase Phase = STPhase::Unspecified>
__tf__ PTO_INTERNAL void TInsertAccToVec(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t indexRow, uint16_t indexCol, uint32_t dstStride)
{
    using dstType = typename DstTileData::DType;
    static_assert(
        SrcTileData::Compact == CompactMode::Null, "TINSERT ConvTile does not support compact mode source tiles.");
    static_assert(
        (mode == AccToVecMode::SingleModeVec0) || (mode == AccToVecMode::SingleModeVec1),
        "TINSERT ConvTile destination only support single destination modes.");
    constexpr bool subBlockId = (mode == AccToVecMode::SingleModeVec1);
    constexpr uint8_t unitFlagCtrl = static_cast<uint8_t>(Phase);
    constexpr int32_t c0Size = BLOCK_BYTE_SIZE / sizeof(dstType);

    PTO_ASSERT(
        ((dstStride * sizeof(dstType) % C0_SIZE_BYTE == 0) && (dstStride > 0)),
        "TINSERT ConvTile dstStride * sizeof(dstType) must be a non-zero multiple of 32 bytes. dstStride=%u, "
        "typeSize=%lu.",
        dstStride, static_cast<unsigned long>(sizeof(dstType)));
    PTO_ASSERT(
        (indexRow * sizeof(dstType) % C0_SIZE_BYTE == 0),
        "TINSERT ConvTile indexRow * sizeof(dstType) must be a multiple of 32 bytes. indexRow=%u, typeSize=%u.",
        indexRow, static_cast<uint32_t>(sizeof(dstType)));
    SetLoop3Para();
    constexpr uint64_t channelPara = static_cast<uint64_t>(1) << 48;
    set_channel_para(channelPara);

    uint32_t srcStride = GetTmovAccSrcStride<SrcTileData>(validRow);
    validRow = (validRow + c0Size - 1) / c0Size * c0Size;
    uint32_t dstOffset = static_cast<uint32_t>(indexCol) * dstStride + indexRow;
    __ubuf__ dstType* dstAddr = (__ubuf__ dstType*)__cce_get_tile_ptr(dst) + dstOffset;
    __cc__ typename SrcTileData::DType* srcData = (__cc__ typename SrcTileData::DType*)__cce_get_tile_ptr(src);
    pto_copy_matrix_cc_to_ub(
        dstAddr, srcData, 0, validCol, validRow, dstStride, srcStride, 0, subBlockId, 0, unitFlagCtrl, QuantPre,
        static_cast<uint8_t>(reluMode), false, false, 0, 0, false, false, 0, false, false, false, false, false, true);
}

template <
    typename DstTileData, typename SrcTileData, AccToVecMode mode, QuantMode_t quantPre, ReluPreMode reluMode,
    STPhase Phase = STPhase::Unspecified, std::enable_if_t<is_conv_tile_v<DstTileData>, int> = 0>
PTO_INTERNAL void TInsertAccToVec(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol)
{
    uint16_t validRow = src.GetValidRow();
    uint16_t validCol = src.GetValidCol();
    uint32_t dstStride = GetTInsertConvTileDstStride(dst, validRow, validCol, indexRow, indexCol);
    TInsertAccToVec<DstTileData, SrcTileData, mode, quantPre, reluMode, Phase>(
        dst.data(), src.data(), validRow, validCol, indexRow, indexCol, dstStride);
}

template <
    typename DstTileData, typename SrcTileData, AccToVecMode mode, QuantMode_t quantPre, ReluPreMode reluMode,
    STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TInsertAccDispatch(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol)
{
    if constexpr (DstTileData::Loc == TileType::Mat) {
        static_assert(
            (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor),
            "Dst fractal format should be (BFractal: ColMajor, SFractal: RowMajor).");
        TInsertAccToMat<DstTileData, SrcTileData, quantPre, reluMode, Phase>(
            dst.data(), src.data(), src.GetValidRow(), src.GetValidCol(), indexRow, indexCol);
    } else if constexpr (DstTileData::Loc == TileType::Vec) {
        static_assert(Phase == STPhase::Unspecified, "STPhase is only supported for Acc-to-Mat TINSERT");
        if constexpr (is_conv_tile_v<DstTileData>) {
            TInsertAccToVec<DstTileData, SrcTileData, mode, quantPre, reluMode, Phase>(dst, src, indexRow, indexCol);
        } else {
            TInsertAccToVec<DstTileData, SrcTileData, mode, quantPre, reluMode>(
                dst.data(), src.data(), src.GetValidRow(), src.GetValidCol(), indexRow, indexCol);
        }
    } else {
        static_assert(
            DstTileData::Loc == TileType::Mat || DstTileData::Loc == TileType::Vec,
            "TINSERT: Destination must be Mat or Vec.");
    }
}

// relu (Acc→Mat or Acc→Vec, default AccToVecMode::SingleModeVec0)
template <typename DstTileData, typename SrcTileData, ReluPreMode reluMode, STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TINSERT_IMPL(DstTileData& dst, SrcTileData& src, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType>();
    constexpr QuantMode_t quantPre = GetCastPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    TInsertAccDispatch<DstTileData, SrcTileData, AccToVecMode::SingleModeVec0, quantPre, reluMode, Phase>(
        dst, src, indexRow, indexCol);
}

// relu with explicit AccToVecMode
template <typename DstTileData, typename SrcTileData, AccToVecMode mode, ReluPreMode reluMode = ReluPreMode::NoRelu>
PTO_INTERNAL void TINSERT_IMPL(DstTileData& dst, SrcTileData& src, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    static_assert((DstTileData::Loc == TileType::Vec), "Destination TileType only support Vec.");
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType>();
    constexpr QuantMode_t quantPre = GetCastPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    if constexpr (is_conv_tile_v<DstTileData>) {
        TInsertAccToVec<DstTileData, SrcTileData, mode, quantPre, reluMode>(dst, src, indexRow, indexCol);
    } else {
        TInsertAccToVec<DstTileData, SrcTileData, mode, quantPre, reluMode>(
            dst.data(), src.data(), src.GetValidRow(), src.GetValidCol(), indexRow, indexCol);
    }
}

// scalar quant (Acc→Mat or Acc→Vec, default AccToVecMode::SingleModeVec0)
template <
    typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TINSERT_IMPL(
    DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, true>();
    constexpr QuantMode_t quantPre = GetScalarPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    set_quant_pre(preQuantScalar);
    TInsertAccDispatch<DstTileData, SrcTileData, AccToVecMode::SingleModeVec0, quantPre, reluMode, Phase>(
        dst, src, indexRow, indexCol);
}

// scalar quant with AccToVecMode
template <typename DstTileData, typename SrcTileData, AccToVecMode mode, ReluPreMode reluMode = ReluPreMode::NoRelu>
PTO_INTERNAL void TINSERT_IMPL(
    DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    static_assert((DstTileData::Loc == TileType::Vec), "Destination TileType only support Vec.");
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, true>();
    constexpr QuantMode_t quantPre = GetScalarPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    set_quant_pre(preQuantScalar);
    if constexpr (is_conv_tile_v<DstTileData>) {
        TInsertAccToVec<DstTileData, SrcTileData, mode, quantPre, reluMode>(dst, src, indexRow, indexCol);
    } else {
        TInsertAccToVec<DstTileData, SrcTileData, mode, quantPre, reluMode>(
            dst.data(), src.data(), src.GetValidRow(), src.GetValidCol(), indexRow, indexCol);
    }
}

// vector quant (Acc→Mat or Acc→Vec, default AccToVecMode::SingleModeVec0)
template <
    typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TINSERT_IMPL(
    DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    static_assert(FpTileData::Loc == TileType::Scaling, "Fp only support Scaling.");
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, true>();
    constexpr QuantMode_t quantPre = GetVectorPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    SetFPCInsert<FpTileData>(fp.data());
    TInsertAccDispatch<DstTileData, SrcTileData, AccToVecMode::SingleModeVec0, quantPre, reluMode, Phase>(
        dst, src, indexRow, indexCol);
}

// vector quant with AccToVecMode
template <
    typename DstTileData, typename SrcTileData, typename FpTileData, AccToVecMode mode,
    ReluPreMode reluMode = ReluPreMode::NoRelu>
PTO_INTERNAL void TINSERT_IMPL(
    DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    static_assert((DstTileData::Loc == TileType::Vec), "Destination TileType only support Vec.");
    static_assert(FpTileData::Loc == TileType::Scaling, "Fp only support Scaling.");
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, true>();
    constexpr QuantMode_t quantPre = GetVectorPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    SetFPCInsert<FpTileData>(fp.data());
    if constexpr (is_conv_tile_v<DstTileData>) {
        TInsertAccToVec<DstTileData, SrcTileData, mode, quantPre, reluMode>(dst, src, indexRow, indexCol);
    } else {
        TInsertAccToVec<DstTileData, SrcTileData, mode, quantPre, reluMode>(
            dst.data(), src.data(), src.GetValidRow(), src.GetValidCol(), indexRow, indexCol);
    }
}
template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TInsertImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t dstRow, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    __cbuf__ T* dstAddr = (__cbuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcAddr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    uint16_t burstNum, burstLen, srcGap, dstGap;
    uint32_t dstOffset;
    ComputeNZBlockParams<T, DstTileData, SrcTileData>(
        validRow, validCol, dstRow, burstNum, burstLen, srcGap, dstGap, dstOffset, indexRow, indexCol);
    if constexpr (SrcTileData::ValidRow == DYNAMIC || SrcTileData::ValidCol == DYNAMIC) {
        if (burstNum == 0 || burstLen == 0) {
            return;
        }
    }
    __cbuf__ T* dstAddr2 = dstAddr + dstOffset;
    copy_ubuf_to_cbuf(dstAddr2, srcAddr, 0, burstNum, burstLen, srcGap, dstGap);
}

template <uint32_t SplitCount, typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TInsertSplitImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    __cbuf__ T* dstAddr = (__cbuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcAddr = (__ubuf__ T*)__cce_get_tile_ptr(src);

    constexpr uint32_t typeSize = sizeof(T);
    constexpr bool isFp4Type = caps::IsFP4<T>();
    constexpr uint32_t c0Size = BLOCK_BYTE_SIZE / typeSize;
    constexpr uint32_t nzRow = FRACTAL_NZ_ROW;

    uint32_t byteValidCol = isFp4Type ? CeilDivision(validCol, 2) : validCol;
    uint32_t byteIndexCol = isFp4Type ? indexCol / 2 : indexCol;
    uint32_t alignedRow = CeilDivision(validRow, nzRow) * nzRow;
    uint16_t totalBurstNum = static_cast<uint16_t>(CeilDivision(byteValidCol, c0Size));
    uint16_t burstLen = (alignedRow * c0Size * typeSize) / BLOCK_BYTE_SIZE;
    if constexpr (SrcTileData::ValidRow == DYNAMIC || SrcTileData::ValidCol == DYNAMIC) {
        if (totalBurstNum == 0 || burstLen == 0) {
            return;
        }
    }
    uint16_t partBurstNum = totalBurstNum / SplitCount;
    uint16_t lastBurstNum = totalBurstNum - partBurstNum * (SplitCount - 1);
    uint32_t srcStrideRows;
    if constexpr (SrcTileData::Compact == CompactMode::Null) {
        srcStrideRows = SrcTileData::Rows;
    } else if constexpr (SrcTileData::Compact == CompactMode::RowPlusOne) {
        srcStrideRows = alignedRow + 1;
    } else {
        srcStrideRows = alignedRow;
    }
    uint16_t srcGap = static_cast<uint16_t>(srcStrideRows - alignedRow);
    uint16_t dstGap = static_cast<uint16_t>(DstTileData::Rows - alignedRow);
    uint32_t srcBlockSize = (burstLen + srcGap) * BLOCK_BYTE_SIZE / typeSize;
    uint32_t dstBlockSize = DstTileData::Rows * c0Size;

    uint32_t colBlockOffset = (byteIndexCol / c0Size) * DstTileData::Rows * c0Size;
    uint32_t rowOffset = indexRow * c0Size + (byteIndexCol % c0Size);
    uint32_t dstOffset = colBlockOffset + rowOffset;

    __cbuf__ T* dstAddr0 = dstAddr + dstOffset;
    if constexpr (SrcTileData::ValidCol > 0) {
        constexpr uint32_t staticByteValidCol = isFp4Type ? (SrcTileData::ValidCol + 1) / 2 : SrcTileData::ValidCol;
        constexpr uint16_t staticTotalBurstNum = static_cast<uint16_t>((staticByteValidCol + c0Size - 1) / c0Size);
        constexpr uint16_t staticPartBurstNum = staticTotalBurstNum / SplitCount;
        if constexpr (SplitCount >= 2 && staticPartBurstNum > 0) {
            copy_ubuf_to_cbuf(dstAddr0, srcAddr, 0, partBurstNum, burstLen, srcGap, dstGap);
            if constexpr (SplitCount >= 4) {
                __ubuf__ T* src1 = srcAddr + partBurstNum * srcBlockSize;
                __cbuf__ T* dst1 = dstAddr0 + partBurstNum * dstBlockSize;
                copy_ubuf_to_cbuf(dst1, src1, 0, partBurstNum, burstLen, srcGap, dstGap);

                __ubuf__ T* src2 = srcAddr + 2 * partBurstNum * srcBlockSize;
                __cbuf__ T* dst2 = dstAddr0 + 2 * partBurstNum * dstBlockSize;
                copy_ubuf_to_cbuf(dst2, src2, 0, partBurstNum, burstLen, srcGap, dstGap);
            }
        }
    } else if constexpr (SplitCount >= 2) {
        if (partBurstNum > 0) {
            copy_ubuf_to_cbuf(dstAddr0, srcAddr, 0, partBurstNum, burstLen, srcGap, dstGap);
            if constexpr (SplitCount >= 4) {
                __ubuf__ T* src1 = srcAddr + partBurstNum * srcBlockSize;
                __cbuf__ T* dst1 = dstAddr0 + partBurstNum * dstBlockSize;
                copy_ubuf_to_cbuf(dst1, src1, 0, partBurstNum, burstLen, srcGap, dstGap);

                __ubuf__ T* src2 = srcAddr + 2 * partBurstNum * srcBlockSize;
                __cbuf__ T* dst2 = dstAddr0 + 2 * partBurstNum * dstBlockSize;
                copy_ubuf_to_cbuf(dst2, src2, 0, partBurstNum, burstLen, srcGap, dstGap);
            }
        }
    }

    __ubuf__ T* srcLast = srcAddr + (SplitCount - 1) * partBurstNum * srcBlockSize;
    __cbuf__ T* dstLast = dstAddr0 + (SplitCount - 1) * partBurstNum * dstBlockSize;
    copy_ubuf_to_cbuf(dstLast, srcLast, 0, lastBurstNum, burstLen, srcGap, dstGap);
}

template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TInsertNDImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t dstCols, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    __cbuf__ T* dstAddr = (__cbuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcAddr = (__ubuf__ T*)__cce_get_tile_ptr(src);

    uint32_t dstOffset = indexRow * dstCols + indexCol;
    __cbuf__ T* dstStart = dstAddr + dstOffset;

    uint32_t totalBytes = static_cast<uint32_t>(validRow) * static_cast<uint32_t>(validCol) * sizeof(T);

    if (validCol == SrcTileData::Cols && validCol == dstCols && totalBytes >= BLOCK_BYTE_SIZE) {
        uint16_t burstLen = static_cast<uint16_t>(totalBytes / BLOCK_BYTE_SIZE);
        copy_ubuf_to_cbuf(dstStart, srcAddr, 0, 1, burstLen, 0, 0);
    } else if (static_cast<uint32_t>(validCol) * sizeof(T) >= BLOCK_BYTE_SIZE) {
        uint16_t rowBurstLen = static_cast<uint16_t>((validCol * sizeof(T)) / BLOCK_BYTE_SIZE);
        uint16_t srcRowGap =
            static_cast<uint16_t>((SrcTileData::Cols * sizeof(T) - validCol * sizeof(T)) / BLOCK_BYTE_SIZE);
        uint16_t dstRowGap = static_cast<uint16_t>((dstCols * sizeof(T) - validCol * sizeof(T)) / BLOCK_BYTE_SIZE);
        copy_ubuf_to_cbuf(dstStart, srcAddr, 0, validRow, rowBurstLen, srcRowGap, dstRowGap);
    } else {
        uint16_t burstLen = static_cast<uint16_t>(CeilDivision(totalBytes, static_cast<uint32_t>(BLOCK_BYTE_SIZE)));
        copy_ubuf_to_cbuf(dstStart, srcAddr, 0, 1, burstLen, 0, 0);
    }
}

// vlds+vstus path: strides or indexCol NOT 32B-aligned.
template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL OP_NAME(TINSERT) OP_TYPE(element_wise) void TInsertVecToVecNDVectorImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol, uint16_t validRow, uint16_t validCol, VFImplKind version)
{
    using RegT = TInsertRegT<T>;
    __ubuf__ RegT* srcAddr = (__ubuf__ RegT*)__cce_get_tile_ptr(src);
    __ubuf__ RegT* dstAddr = (__ubuf__ RegT*)__cce_get_tile_ptr(dst);
    constexpr uint32_t dstRowStride = DstTileData::RowStride;
    constexpr uint32_t srcRowStride = SrcTileData::RowStride;
    constexpr uint32_t elementsPerRepeat = CCE_VL / sizeof(RegT);
    uint16_t fullRepeats = static_cast<uint16_t>(validCol / elementsPerRepeat);
    uint32_t remainder = validCol % elementsPerRepeat;

    if constexpr (srcRowStride * sizeof(RegT) % BLOCK_BYTE_SIZE == 0) {
        uintptr_t maxTailEnd = reinterpret_cast<uintptr_t>(
                                   srcAddr + static_cast<uint32_t>(validRow - 1) * srcRowStride +
                                   static_cast<uint32_t>(fullRepeats) * elementsPerRepeat) +
                               CCE_VL;
        bool needBoundedTail = (remainder > 0) && (maxTailEnd > TInsertUbufSizeBytes());
        if (!needBoundedTail) {
            __VEC_SCOPE__
            {
                RegTensor<RegT> vreg;
                UnalignReg ureg;

                for (uint16_t i = 0; i < validRow; ++i) {
                    uint32_t srcRowOff = static_cast<uint32_t>(i) * srcRowStride;
                    __ubuf__ RegT* pdst = dstAddr + (indexRow + static_cast<uint32_t>(i)) * dstRowStride + indexCol;
                    for (uint16_t j = 0; j < fullRepeats; ++j) {
                        vlds(vreg, srcAddr, srcRowOff + static_cast<uint32_t>(j) * elementsPerRepeat, NORM);
                        vstus(ureg, elementsPerRepeat, vreg, pdst, POST_UPDATE);
                    }
                    if (remainder > 0) {
                        vlds(vreg, srcAddr, srcRowOff + static_cast<uint32_t>(fullRepeats) * elementsPerRepeat, NORM);
                        vstus(ureg, remainder, vreg, pdst, POST_UPDATE);
                    }
                    vstas(ureg, pdst, 0, POST_UPDATE);
                }
            }
        } else {
            uint32_t remCount = remainder;
            __VEC_SCOPE__
            {
                RegTensor<RegT> vreg;
                UnalignReg ureg;
                MaskReg pregRem = CreatePredicate<RegT>(remCount);
                RegTensor<uint32_t> blkOff = TInsertMakeBlockOffsets<RegT>(remainder);

                for (uint16_t i = 0; i < validRow; ++i) {
                    uint32_t srcRowOff = static_cast<uint32_t>(i) * srcRowStride;
                    __ubuf__ RegT* pdst = dstAddr + (indexRow + static_cast<uint32_t>(i)) * dstRowStride + indexCol;
                    for (uint16_t j = 0; j < fullRepeats; ++j) {
                        vlds(vreg, srcAddr, srcRowOff + static_cast<uint32_t>(j) * elementsPerRepeat, NORM);
                        vstus(ureg, elementsPerRepeat, vreg, pdst, POST_UPDATE);
                    }
                    TInsertLoadBounded(
                        vreg, srcAddr, srcRowOff + static_cast<uint32_t>(fullRepeats) * elementsPerRepeat, blkOff,
                        pregRem);
                    vstus(ureg, remainder, vreg, pdst, POST_UPDATE);
                    vstas(ureg, pdst, 0, POST_UPDATE);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            RegTensor<RegT> vreg;
            UnalignReg ureg;
            UnalignReg uregSrc;

            for (uint16_t i = 0; i < validRow; ++i) {
                uint32_t srcRowOff = static_cast<uint32_t>(i) * srcRowStride;
                __ubuf__ RegT* psrc = srcAddr + srcRowOff;
                __ubuf__ RegT* pdst = dstAddr + (indexRow + static_cast<uint32_t>(i)) * dstRowStride + indexCol;
                for (uint16_t j = 0; j < fullRepeats; ++j) {
                    vldas(uregSrc, psrc + static_cast<uint32_t>(j) * elementsPerRepeat);
                    vldus(vreg, uregSrc, psrc + static_cast<uint32_t>(j) * elementsPerRepeat);
                    vstus(ureg, elementsPerRepeat, vreg, pdst, POST_UPDATE);
                }
                if (remainder > 0) {
                    vldas(uregSrc, psrc + static_cast<uint32_t>(fullRepeats) * elementsPerRepeat);
                    vldus(vreg, uregSrc, psrc + static_cast<uint32_t>(fullRepeats) * elementsPerRepeat);
                    vstus(ureg, remainder, vreg, pdst, POST_UPDATE);
                }
                vstas(ureg, pdst, 0, POST_UPDATE);
            }
        }
    }
}

template <typename T, typename DstTileData, typename SrcTileData>
PTO_INTERNAL void ComputeZNBlockParams(
    uint32_t validRow, uint32_t validCol, uint32_t dstCol, uint16_t& burstNum, uint16_t& burstLen, uint16_t& srcGap,
    uint16_t& dstGap, uint32_t& dstOffset, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    constexpr uint32_t typeSize = sizeof(T);
    constexpr bool isFp4Type = caps::IsFP4<T>();
    uint32_t irSize = BLOCK_BYTE_SIZE / typeSize;
    uint32_t byteValidRow = isFp4Type ? validRow / 2 : validRow;
    uint32_t byteIndexRow = isFp4Type ? indexRow / 2 : indexRow;
    burstNum = static_cast<uint16_t>(CeilDivision(byteValidRow, irSize));
    burstLen = (validCol * irSize * sizeof(T)) / BLOCK_BYTE_SIZE;
    uint32_t rowBlockOffset = (byteIndexRow / irSize) * dstCol * irSize;
    uint32_t colOffset = indexCol * irSize + (byteIndexRow % irSize);
    dstOffset = rowBlockOffset + colOffset;
    uint32_t srcStrideCols;
    if constexpr (SrcTileData::Compact == CompactMode::Null) {
        srcStrideCols = SrcTileData::Cols;
    } else if constexpr (SrcTileData::Compact == CompactMode::RowPlusOne) {
        srcStrideCols = CeilDivision(validCol, static_cast<uint32_t>(FRACTAL_NZ_ROW)) * FRACTAL_NZ_ROW + 1;
    } else {
        srcStrideCols = CeilDivision(validCol, static_cast<uint32_t>(FRACTAL_NZ_ROW)) * FRACTAL_NZ_ROW;
    }
    srcGap = static_cast<uint16_t>(srcStrideCols - validCol);
    dstGap = static_cast<uint16_t>(dstCol - validCol);
}

template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TInsertZNImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t dstCol, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    __cbuf__ T* dstAddr = (__cbuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcAddr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    uint16_t burstNum, burstLen, srcGap, dstGap;
    uint32_t dstOffset;
    ComputeZNBlockParams<T, DstTileData, SrcTileData>(
        validRow, validCol, dstCol, burstNum, burstLen, srcGap, dstGap, dstOffset, indexRow, indexCol);
    __cbuf__ T* dstAddr2 = dstAddr + dstOffset;
    copy_ubuf_to_cbuf(dstAddr2, srcAddr, 0, burstNum, burstLen, srcGap, dstGap);
}

template <typename T, typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TInsertVecToMatImpl(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol)
{
    static_assert(
        SrcTileData::isRowMajor || (!SrcTileData::isRowMajor && SrcTileData::SFractal == SLayout::RowMajor),
        "TINSERT Vec->Mat: unsupported source layout. Supported: ND, NZ, ZN. A DN source "
        "(col-major/NoneBox) has no insert path — transpose-view it into ND first.");

    uint16_t validRow = static_cast<uint16_t>(src.GetValidRow());
    uint16_t validCol = static_cast<uint16_t>(src.GetValidCol());

    if constexpr (SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::ColMajor)) {
        static_assert(
            DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::ColMajor),
            "TINSERT ZN : Destination must be ZN format (row-major, ColMajor fractal)");
        constexpr uint16_t irSize = static_cast<uint16_t>(BLOCK_BYTE_SIZE / sizeof(T));
        constexpr uint16_t dstCol = static_cast<uint16_t>(DstTileData::Cols);
        PTO_ASSERT(
            indexRow % irSize == 0,
            "TINSERT ZN : indexRow must be aligned to the fractal row size! indexRow=%u, "
            "fractalRowSize=%u.",
            indexRow, irSize);
        PTO_ASSERT(
            validRow % irSize == 0,
            "TINSERT ZN : validRow must be aligned to the fractal row size! validRow=%u, "
            "fractalRowSize=%u.",
            validRow, irSize);
        TInsertZNImpl<T, DstTileData, SrcTileData>(
            dst.data(), src.data(), validRow, validCol, dstCol, indexRow, indexCol);
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    } else if constexpr (
        SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::NoneBox) && !DstTileData::isRowMajor &&
        (DstTileData::SFractal == SLayout::RowMajor)) {
        TCopyNdToNzUbToMat<DstTileData, SrcTileData>(
            dst.data(), src.data(), src.GetValidRow(), src.GetValidCol(), 0, 0, indexRow, indexCol);
#endif
    } else if constexpr (SrcTileData::isRowMajor) {
        uint16_t dstCols = static_cast<uint16_t>(DstTileData::Cols);
        TInsertNDImpl<T, DstTileData, SrcTileData>(
            dst.data(), src.data(), validRow, validCol, dstCols, indexRow, indexCol);
    } else if constexpr (!SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::RowMajor)) {
        constexpr uint16_t dstRow =
            static_cast<uint16_t>(DstTileData::BFractal == BLayout::ColMajor ? DstTileData::Rows : DstTileData::Cols);
        PTO_ASSERT(
            indexRow + validRow <= dstRow,
            "TINSERT NZ : indexRow + validRow exceeds destination rows! indexRow=%u, validRow=%u, dstRows=%u.",
            indexRow, validRow, dstRow);
        TInsertImpl<T, DstTileData, SrcTileData>(
            dst.data(), src.data(), validRow, validCol, dstRow, indexRow, indexCol);
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TINSERT_IMPL(DstTileData& dst, SrcTileData& src, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    if constexpr (
        (DstTileData::Loc == TileType::Mat || DstTileData::Loc == TileType::Vec) && SrcTileData::Loc == TileType::Acc) {
        // Acc→Mat/Vec path
        CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType>();
        constexpr QuantMode_t quantPre =
            GetCastPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
        TInsertAccDispatch<DstTileData, SrcTileData, AccToVecMode::SingleModeVec0, quantPre, ReluPreMode::NoRelu>(
            dst, src, indexRow, indexCol);
    } else {
        using T = typename SrcTileData::DType;
        static_assert(
            std::is_same<typename DstTileData::DType, typename SrcTileData::DType>::value,
            "TINSERT : Source and destination data types must match");
        static_assert(
            (std::is_same<T, half>::value) || (std::is_same<T, bfloat16_t>::value) || (std::is_same<T, float>::value) ||
                (std::is_same<T, int32_t>::value) || (std::is_same<T, float8_e4m3_t>::value) ||
                (std::is_same<T, float8_e5m2_t>::value) || (std::is_same<T, hifloat8_t>::value) ||
                (std::is_same<T, int8_t>::value) || (std::is_same<T, float8_e8m0_t>::value) ||
                (std::is_same<T, float4_e2m1x2_t>::value) || (std::is_same<T, float4_e1m2x2_t>::value),
            "TINSERT : Unsupported data type.");

        if constexpr (DstTileData::Loc == TileType::Vec && SrcTileData::Loc == TileType::Vec) {
            TInsertVecToVecImpl<T>(dst, src, indexRow, indexCol);
        } else if constexpr (DstTileData::Loc == TileType::Mat && SrcTileData::Loc == TileType::Vec) {
            TInsertVecToMatImpl<T>(dst, src, indexRow, indexCol);
        }
    } // else (non Acc→Mat)
}

template <TInsertMode mode, typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TINSERT_IMPL(DstTileData& dst, SrcTileData& src, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    using T = typename SrcTileData::DType;
    static_assert(
        std::is_same<typename DstTileData::DType, typename SrcTileData::DType>::value,
        "TINSERT : Source and destination data types must match");
    static_assert(DstTileData::Loc == TileType::Mat, "TINSERT : Destination must be Mat tile (L1/cbuf)");
    static_assert(SrcTileData::Loc == TileType::Vec, "TINSERT : Source must be Vec tile (UB/ubuf)");
    static_assert(
        !SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::RowMajor),
        "TINSERT NZ : Source must be NZ format (column-major, RowMajor fractal)");
    static_assert(
        (std::is_same<T, half>::value) || (std::is_same<T, bfloat16_t>::value) || (std::is_same<T, float>::value) ||
            (std::is_same<T, int32_t>::value) || (std::is_same<T, float8_e4m3_t>::value) ||
            (std::is_same<T, float8_e5m2_t>::value) || (std::is_same<T, hifloat8_t>::value) ||
            (std::is_same<T, int8_t>::value) || (std::is_same<T, float8_e8m0_t>::value) ||
            (std::is_same<T, float4_e2m1x2_t>::value) || (std::is_same<T, float4_e1m2x2_t>::value),
        "TINSERT NZ : Unsupported data type.");

    uint16_t validRow = static_cast<uint16_t>(src.GetValidRow());
    uint16_t validCol = static_cast<uint16_t>(src.GetValidCol());
    PTO_ASSERT(
        indexRow + validRow <= DstTileData::Rows,
        "TINSERT : indexRow + validRow exceeds destination rows! indexRow=%u, validRow=%u, dstRows=%u.", indexRow,
        validRow, DstTileData::Rows);
    PTO_ASSERT(
        indexCol + validCol <= DstTileData::Cols,
        "TINSERT : indexCol + validCol exceeds destination cols! indexCol=%u, validCol=%u, dstCols=%u.", indexCol,
        validCol, DstTileData::Cols);

    if constexpr (mode == TInsertMode::SPLIT2) {
        TInsertSplitImpl<2, T, DstTileData, SrcTileData>(
            dst.data(), src.data(), validRow, validCol, indexRow, indexCol);
    } else if constexpr (mode == TInsertMode::SPLIT4) {
        TInsertSplitImpl<4, T, DstTileData, SrcTileData>(
            dst.data(), src.data(), validRow, validCol, indexRow, indexCol);
    }
}

} // namespace pto
#endif // TInsert_HPP
