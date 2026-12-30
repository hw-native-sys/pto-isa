/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TMOV_HPP
#define TMOV_HPP
#include <pto/common/constants.hpp>
#include "common.hpp"
#include <pto/common/arch_impl_switch.hpp>
#include "TPartAdd.hpp"
#include "TExtractCommon.hpp"

namespace pto {
template <typename T>
PTO_INTERNAL constexpr bool IsTmovSupportedType()
{
#if defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_A6R2)
    // hifloat4x2_t and int4b_t are A6-family only here; the A5 compiler does
    // not define the former and A5 TMOV does not enable the latter.
    return std::disjunction_v<
        std::is_same<T, int8_t>, std::is_same<T, uint8_t>, std::is_same<T, int16_t>, std::is_same<T, uint16_t>,
        std::is_same<T, int32_t>, std::is_same<T, uint32_t>, std::is_same<T, float8_e4m3_t>,
        std::is_same<T, float8_e5m2_t>, std::is_same<T, hifloat8_t>, std::is_same<T, half>, std::is_same<T, bfloat16_t>,
        std::is_same<T, float>, std::is_same<T, float4_e2m1x2_t>, std::is_same<T, float4_e1m2x2_t>,
        std::is_same<T, hifloat4x2_t>, std::is_same<T, int4b_t>>;
#else
    return std::disjunction_v<
        std::is_same<T, int8_t>, std::is_same<T, uint8_t>, std::is_same<T, int16_t>, std::is_same<T, uint16_t>,
        std::is_same<T, int32_t>, std::is_same<T, uint32_t>, std::is_same<T, float8_e4m3_t>,
        std::is_same<T, float8_e5m2_t>, std::is_same<T, hifloat8_t>, std::is_same<T, half>, std::is_same<T, bfloat16_t>,
        std::is_same<T, float>, std::is_same<T, float4_e2m1x2_t>, std::is_same<T, float4_e1m2x2_t>>;
#endif
}

template <typename DstTileData, typename SrcTileData>
__tf__ AICORE void TMovToBt(typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src)
{
    using DstType = typename DstTileData::DType;
    using SrcType = typename SrcTileData::DType;
    static_assert(
        (std::is_same_v<SrcType, int32_t> && std::is_same_v<DstType, int32_t>) ||
            (std::is_same_v<SrcType, float> && std::is_same_v<DstType, float>) ||
            (std::is_same_v<SrcType, half> && std::is_same_v<DstType, float>) ||
            (std::is_same_v<SrcType, bfloat16_t> && std::is_same_v<DstType, float>),
        "Incorrect data type.");

    constexpr int32_t srcRow = SrcTileData::Rows;
    constexpr int32_t srcCol = SrcTileData::Cols;
    constexpr int32_t dstCol = DstTileData::Cols;
    constexpr const int BIAS_TABLE_UNIT = 64;
    constexpr const int BIAS_TABLE_SIZE = 4096;
    constexpr const int ONE_ROW = 1;

    static_assert(srcRow == ONE_ROW, "TMov: When TileType is Bias, row must be 1.");
    static_assert(
        dstCol * sizeof(DstType) % BIAS_TABLE_UNIT == 0,
        "TMov: When TileType is Bias, col * sizeof(Dtype) must be aligned to 64.");
    static_assert(
        dstCol * sizeof(DstType) <= BIAS_TABLE_SIZE,
        "TMov: The memory occupation of BiasTile exceeds 4.0KB bias table size.");

    __cbuf__ SrcType* srcAddrP = (__cbuf__ SrcType*)__cce_get_tile_ptr(src);
    uint64_t dstAddrP = (uint64_t)dst;

    bool convControl = false;
    constexpr uint16_t burstNum = 1;
    constexpr const int BURST_LEN_UNIT_SHIFT = 5; // BURST_LEN_UNIT = 32;
    constexpr uint16_t burstLen = srcRow * srcCol * sizeof(SrcType) >> BURST_LEN_UNIT_SHIFT;
    constexpr uint16_t srcGap = 0;
    constexpr uint16_t dstGap = 0;

    if constexpr (std::is_same_v<SrcType, half> && std::is_same_v<DstType, float>) {
        convControl = true;
    }
    copy_cbuf_to_bt(dstAddrP, srcAddrP, convControl, burstNum, burstLen, srcGap, dstGap);
}

template <typename DstTileData, typename SrcTileData>
__tf__ AICORE void TMovToFb(typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src)
{
    using SrcType = typename SrcTileData::DType;
    using DstType = typename DstTileData::DType;
    constexpr int32_t srcRow = SrcTileData::Rows;
    constexpr int32_t srcCol = SrcTileData::Cols;
    constexpr int32_t dstCol = DstTileData::Cols;
    constexpr const int FIXPIPE_BUFFER_UNIT = 128;
    constexpr const int FIXPIPE_BUFFER_SIZE = 4096;
    constexpr const int ONE_ROW = 1;

    static_assert(srcRow == ONE_ROW, "TMov: When TileType is Scaling, row must be 1.");
    static_assert(
        dstCol * sizeof(DstType) % FIXPIPE_BUFFER_UNIT == 0,
        "TMov: When TileType is Scaling, col * sizeof(Dtype) must be aligned to 128.");
    static_assert(
        dstCol * sizeof(DstType) <= FIXPIPE_BUFFER_SIZE,
        "TMov: The memory occupation of FbTile exceeds 4.0KB fixpipe buffer size.");
    static_assert(
        std::is_same<DstType, uint64_t>::value || std::is_same<DstType, int64_t>::value, "TMov: Invalid data type.");
    __cbuf__ SrcType* srcAddrP = (__cbuf__ SrcType*)__cce_get_tile_ptr(src);
    __fbuf__ DstType* dstAddrP = (__fbuf__ DstType*)__cce_get_tile_ptr(dst);

    constexpr uint16_t burstNum = 1;
    constexpr int BURST_LEN_UNIT_SHIFT = 6; // BURST_LEN_UNIT = 64;
    constexpr uint16_t burstLen = srcRow * srcCol * sizeof(SrcType) >> BURST_LEN_UNIT_SHIFT;
    constexpr uint16_t srcGap = 0;
    constexpr uint16_t dstGap = 0;

    copy_cbuf_to_fbuf(dstAddrP, srcAddrP, burstNum, burstLen, srcGap, dstGap);
}

PTO_INTERNAL void SetLoop3Para()
{
    constexpr uint16_t ndNum = 1;
    constexpr uint16_t dstNdStride = 0;
    constexpr uint16_t srcNdStride = 0;
    constexpr uint64_t loop3Para = static_cast<uint64_t>(dstNdStride) << 32 | static_cast<uint64_t>(srcNdStride) << 16 |
                                   static_cast<uint64_t>(ndNum);
    set_loop3_para(loop3Para);
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL constexpr uint32_t GetTmovAccDstStride()
{
    if constexpr (DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox) {
        return DstTileData::Cols;
    } else if constexpr (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox) {
        return DstTileData::Rows;
    }
    constexpr bool channelSplitEnable = (!DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::RowMajor)) &&
                                        (std::is_same_v<typename DstTileData::DType, float>) &&
                                        (DstTileData::SFractalSize == 512);
    constexpr uint32_t c0Size = (!channelSplitEnable) &&
                                        (!DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::RowMajor)) &&
                                        (DstTileData::SFractalSize == 1024) ?
                                    2 * C0_SIZE_BYTE / sizeof(typename DstTileData::DType) :
                                    C0_SIZE_BYTE / sizeof(typename DstTileData::DType);
    return DstTileData::Rows * c0Size;
}

template <typename SrcTileData>
PTO_INTERNAL uint32_t GetTmovAccSrcStride(uint16_t validRow)
{
    if constexpr (SrcTileData::ValidRow > 0 && SrcTileData::ValidRow < SrcTileData::Rows) {
        return CeilDivision(SrcTileData::Rows, BLOCK_LEN) * BLOCK_LEN;
    } else {
        return CeilDivision(static_cast<uint32_t>(validRow), static_cast<uint32_t>(BLOCK_LEN)) * BLOCK_LEN;
    }
}

template <
    typename DstTileData, typename SrcTileData, QuantMode_t QuantPre, ReluPreMode reluMode,
    STPhase Phase = STPhase::Unspecified>
__tf__ AICORE void TMovCcToCb(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol)
{
    using dstType = typename DstTileData::DType;
    using srcType = typename SrcTileData::DType;
    constexpr uint32_t dstStride = GetTmovAccDstStride<DstTileData, SrcTileData>();
    static_assert(
        ((dstStride * sizeof(dstType) % C0_SIZE_BYTE == 0) && ((dstStride) > 0)),
        "Dst Tile Cols * sizeof(dstT) must be multiples of 32 and not 0 when nz2nd. \
            Dst Tile Rows * sizeof(dstT) must be multiples of 32 and not 0 when nz2dn. \
            Dst Tile Cols * sizeof(dstType) must be multiples of 32 and not 0 when nz2nz.");
    constexpr int32_t c0Size = BLOCK_BYTE_SIZE / sizeof(dstType);
    constexpr bool enableNz2Nz = (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor);
    constexpr bool channelSplitEnable = (!DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::RowMajor)) &&
                                        (std::is_same_v<typename DstTileData::DType, float>) &&
                                        (DstTileData::SFractalSize == 512);
    if constexpr (enableNz2Nz) {
        validRow = SrcTileData::Rows;
        if constexpr (std::is_same_v<typename DstTileData::DType, float>) {
            constexpr int32_t align = channelSplitEnable ? c0Size : FRACTAL_NZ_ROW;
            validCol = CeilDivision(validCol, align) * align;
        } else {
            validCol = CeilDivision(validCol, c0Size) * c0Size;
        }
    }

    constexpr bool enableNz2Nd = (DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox);
    constexpr bool enableNz2Dn = (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox);
    constexpr uint8_t unitFlagCtrl = static_cast<uint8_t>(Phase);
    uint32_t srcStride = GetTmovAccSrcStride<SrcTileData>(validRow);
    if constexpr (enableNz2Nd || enableNz2Dn) {
        if constexpr (enableNz2Nd) {
            // validCol is an element count. if enable nz2nd, copy_matrix_cc_to_cbuf
            // requires the moved column width to be 32-byte aligned.
            validCol = CeilDivision(validCol, c0Size) * c0Size;
        } else {
            // validRow is an element count. if enable nz2dn, copy_matrix_cc_to_cbuf
            // requires the moved row width to be 32-byte aligned.
            validRow = CeilDivision(validRow, c0Size) * c0Size;
        }
        SetLoop3Para();
    }
    if constexpr (enableNz2Dn) {
        constexpr uint64_t channelPara = static_cast<uint64_t>(1) << 48;
        set_channel_para(channelPara);
    }
    __cbuf__ dstType* dstAddr = (__cbuf__ dstType*)__cce_get_tile_ptr(dst);
    __cc__ srcType* srcData = (__cc__ srcType*)__cce_get_tile_ptr(src);

    pto_copy_matrix_cc_to_cbuf(
        dstAddr, srcData, 0, validCol, validRow, dstStride, srcStride, 0, 0, unitFlagCtrl, QuantPre,
        static_cast<uint8_t>(reluMode), channelSplitEnable, enableNz2Nd, 0, 0, false, false, 0, false, false, false,
        false, false, enableNz2Dn);
}

template <
    typename DstTileData, typename SrcTileData, AccToVecMode mode, QuantMode_t quantPre, ReluPreMode reluMode,
    STPhase Phase = STPhase::Unspecified>
__tf__ AICORE void TMovCcToUb(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol)
{
    using dstType = typename DstTileData::DType;
    using srcType = typename SrcTileData::DType;
#if defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_A6R2)
    static_assert(mode == AccToVecMode::SingleModeVec0, "A6 L0C2UB TMOV only supports AccToVecMode::SingleModeVec0.");
#endif
    constexpr int32_t c0Size = BLOCK_BYTE_SIZE / sizeof(dstType);
    constexpr bool subBlockId = (mode == AccToVecMode::SingleModeVec1);
    constexpr uint8_t dualDstCtl = GetDualDstCtl<DstTileData, SrcTileData, mode, quantPre>();
    constexpr uint8_t unitFlagCtrl = static_cast<uint8_t>(Phase);
    constexpr bool enableNz2Nd = (DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox);
    constexpr bool enableNz2Dn = (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox);
    constexpr bool enableNz2Nz = (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor);
    constexpr bool channelSplitEnable = (!DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::RowMajor)) &&
                                        (std::is_same_v<typename DstTileData::DType, float>) &&
                                        (DstTileData::SFractalSize == 512);
    constexpr uint32_t dstStride = GetTmovAccDstStride<DstTileData, SrcTileData>();
    static_assert(
        ((dstStride * sizeof(dstType) % C0_SIZE_BYTE == 0) && ((dstStride) > 0)),
        "Dst Tile Cols * sizeof(dstT) must be multiples of 32 and not 0 when nz2nd. \
            Dst Tile Rows * sizeof(dstT) must be multiples of 32 and not 0 when nz2dn. \
            Dst Tile Cols * sizeof(dstType) must be multiples of 32 and not 0 when nz2nz.");

    if constexpr (enableNz2Nz) {
        validRow = SrcTileData::Rows;
        if constexpr ((mode == AccToVecMode::SingleModeVec0 || mode == AccToVecMode::SingleModeVec1)) {
            if constexpr (std::is_same_v<typename DstTileData::DType, float>) {
                constexpr int32_t align = channelSplitEnable ? c0Size : FRACTAL_NZ_ROW;
                validCol = CeilDivision(validCol, align) * align;
            } else {
                validCol = CeilDivision(validCol, c0Size) * c0Size;
            }
        } else if constexpr (mode == AccToVecMode::DualModeSplitM) {
            validCol = CeilDivision(validCol, FRACTAL_NZ_ROW) * FRACTAL_NZ_ROW;
        } else {
            validCol = CeilDivision(validCol, BLOCK_BYTE_SIZE) * BLOCK_BYTE_SIZE;
        }
    }
    uint32_t srcStride = GetTmovAccSrcStride<SrcTileData>(validRow);
    if constexpr (enableNz2Nd) {
#if defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_A6R2)
        // validCol is an element count. if enable nz2nd, copy_matrix_cc_to_ub requires the moved
        // column width to be 32-byte aligned in A6, so round it up to C0 elements.
        validCol = CeilDivision(validCol, c0Size) * c0Size;
#endif
        SetLoop3Para();
    } else if constexpr (enableNz2Dn) {
        // validRow is an element count. if enable nz2dn, copy_matrix_cc_to_ub
        // requires the moved row width to be 32-byte aligned, so round it up to C0 elements.
        validRow = CeilDivision(validRow, c0Size) * c0Size;
        SetLoop3Para();
        constexpr uint64_t channelPara = static_cast<uint64_t>(1) << 48;
        set_channel_para(channelPara);
    }
    __ubuf__ dstType* dstAddr = (__ubuf__ dstType*)__cce_get_tile_ptr(dst);
    __cc__ srcType* srcData = (__cc__ srcType*)__cce_get_tile_ptr(src);
    pto_copy_matrix_cc_to_ub(
        dstAddr, srcData, 0, validCol, validRow, dstStride, srcStride, dualDstCtl, subBlockId, 0, unitFlagCtrl,
        quantPre, static_cast<uint8_t>(reluMode), channelSplitEnable, enableNz2Nd, 0, 0, false, false, 0, false, false,
        false, false, false, enableNz2Dn);
}

template <
    typename DstTileData, typename SrcTileData, AccToVecMode mode, QuantMode_t quantPre, ReluPreMode reluMode,
    STPhase Phase = STPhase::Unspecified, std::enable_if_t<is_conv_tile_v<DstTileData>, int> = 0>
__tf__ AICORE void TMovCcToUb(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint32_t dstStride)
{
    using dstType = typename DstTileData::DType;
    using srcType = typename SrcTileData::DType;
#if defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_A6R2)
    static_assert(mode == AccToVecMode::SingleModeVec0, "A6 L0C2UB TMOV only supports AccToVecMode::SingleModeVec0.");
#endif
    constexpr bool subBlockId = (mode == AccToVecMode::SingleModeVec1);
    constexpr uint8_t unitFlagCtrl = static_cast<uint8_t>(Phase);
    SetLoop3Para();
    constexpr uint64_t channelPara = static_cast<uint64_t>(1) << 48;
    set_channel_para(channelPara);
    uint32_t srcStride = GetTmovAccSrcStride<SrcTileData>(validRow);
    constexpr int32_t c0Size = BLOCK_BYTE_SIZE / sizeof(dstType);
    validRow = CeilDivision(validRow, c0Size) * c0Size;
    __ubuf__ dstType* dstAddr = (__ubuf__ dstType*)__cce_get_tile_ptr(dst);
    __cc__ srcType* srcData = (__cc__ srcType*)__cce_get_tile_ptr(src);
    pto_copy_matrix_cc_to_ub(
        dstAddr, srcData, 0, validCol, validRow, dstStride, srcStride, 0, subBlockId, 0, unitFlagCtrl, quantPre,
        static_cast<uint8_t>(reluMode), false, false, 0, 0, false, false, 0, false, false, false, false, false, true);
}

template <typename DstTileData>
PTO_INTERNAL uint32_t GetTMovConvTileDstStride(DstTileData& dst, uint16_t validRow, uint16_t validCol)
{
    static_assert(DstTileData::Loc == TileType::Vec, "TMov ConvTile destination only support Vec.");
    static_assert(
        (DstTileData::layout == Layout::NCHW) || (DstTileData::layout == Layout::NCDHW),
        "TMov ConvTile destination only support NCHW or NCDHW.");
    static_assert(DstTileData::totalDimCount == 5, "TMov ConvTile destination shape must have 5 dimensions.");

    int64_t n = 0;
    int64_t c = 0;
    int64_t h = 0;
    int64_t w = 0;
    uint32_t dstStride = 0;
    if constexpr (DstTileData::layout == Layout::NCHW) {
        // NCHW is represented as <1, N, C, H, W>.
        PTO_ASSERT(dst.GetShape(0) == 1, "TMov NCHW: shape0 must be 1. shape0=%d.", dst.GetShape(0));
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
        validRow == n * h * w, "TMov ConvTile: validRow must be N * H * W. validRow=%u, nTimesHtimesW=%lu.",
        static_cast<unsigned>(validRow), static_cast<unsigned long>(n * h * w));
    PTO_ASSERT(
        validCol == c, "TMov ConvTile: validCol must be C. validCol=%u, c=%lu.", static_cast<unsigned>(validCol),
        static_cast<unsigned long>(c));
    return dstStride;
}

template <
    typename DstTileData, typename SrcTileData, AccToVecMode mode, QuantMode_t quantPre, ReluPreMode reluMode,
    STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TMovCcToUb(DstTileData& dst, SrcTileData& src, uint16_t validRow, uint16_t validCol)
{
    if constexpr (mode == AccToVecMode::DualModeSplitM || mode == AccToVecMode::DualModeSplitN) {
        static_assert(quantPre == QuantMode_t::NoQuant, "TMov L0C->UB: Quant is not support in dual Dst Mode.");
        static_assert(reluMode == ReluPreMode::NoRelu, "TMov L0C->UB: ReluPre is not support in dual Dst Mode.");
        static_assert(
            !(!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox),
            "TMov L0C->UB: NZ2DN is not support in dual Dst Mode.");
    }
    if constexpr (is_conv_tile_v<DstTileData>) {
        static_assert(
            (mode == AccToVecMode::SingleModeVec0) || (mode == AccToVecMode::SingleModeVec1),
            "TMov ConvTile destination only support single destination modes.");
        uint32_t dstStride = GetTMovConvTileDstStride(dst, validRow, validCol);
        TMovCcToUb<DstTileData, SrcTileData, mode, quantPre, reluMode, Phase>(
            dst.data(), src.data(), validRow, validCol, dstStride);
    } else {
        TMovCcToUb<DstTileData, SrcTileData, mode, quantPre, reluMode, Phase>(
            dst.data(), src.data(), validRow, validCol);
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL constexpr void CommonCheck()
{
    static_assert(
        IsTmovSupportedType<typename DstTileData::DType>(),
        "TMov: Unsupported data type! Supported types: int8_t, hifloat8_t, float8_e5m2_t, float8_e4m3_t, \
            uint8_t, int16_t, uint16_t, int32_t, uint32_t, half, bfloat16_t, float, float4_e2m1x2_t, \
            float4_e1m2x2_t; hifloat4x2_t and int4b_t are supported on A6/A6R2");
    static_assert(
        std::is_same<typename DstTileData::DType, typename SrcTileData::DType>::value,
        "TMov: Destination and Source tile data types must be the same.");

    static_assert(
        (SrcTileData::SFractal == SLayout::ColMajor && SrcTileData::isRowMajor) ||
            (SrcTileData::SFractal == SLayout::RowMajor && !SrcTileData::isRowMajor) || (SrcTileData::isRowMajor),
        "TMov: SrcTile Invalid Fractal.");
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL constexpr void CommonCheckMX()
{
#if defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_A6R2)
    // Scale tiles may use their byte storage type directly, or the packed GM type.
    static_assert(
        std::is_same_v<typename DstTileData::DType, float8_e8m0_t> ||
            std::is_same_v<typename DstTileData::DType, uint8_t> ||
            std::is_same_v<typename DstTileData::DType, hif4_scale>,
        "TMov MX: Unsupported data type! Only float8_e8m0_t, uint8_t, and hif4_scale are supported.");
#else
    static_assert(
        std::is_same_v<typename DstTileData::DType, float8_e8m0_t>,
        "TMov MX: Unsupported data type! Only float8_e8m0_t is supported.");
#endif
    static_assert(
        std::is_same<typename DstTileData::DType, typename SrcTileData::DType>::value,
        "TMov: Destination and Source tile data types must be the same.");
}

template <typename DstTileData, typename SrcTileData, typename TmpTileData>
PTO_INTERNAL constexpr void CommonCheckZZ()
{
    using T = typename DstTileData::DType;
    static_assert(
        std::is_same_v<T, uint8_t> || std::is_same_v<T, hifloat8_t> || std::is_same_v<T, float8_e8m0_t>,
        "TMov ND->ZZ: Data type must be uint8_t, hifloat8_t, or float8_e8m0_t.");
    static_assert(
        std::is_same_v<T, typename SrcTileData::DType> && std::is_same_v<T, typename TmpTileData::DType>,
        "TMov ND->ZZ: Destination, source, and temporary tile data types must all be the same.");
}

// Zero source padding beyond validRows (up to paddedRows aligned to 16) so that
// vgather2 reads zeros instead of stale UB residue on real NPU hardware.
PTO_INTERNAL void ZeroSourcePaddingB16(__ubuf__ uint16_t* srcPtr_b16, uint16_t validB16, uint16_t totalB16)
{
    constexpr uint16_t vlElem = CCE_VL / sizeof(uint16_t); // 128
    if (validB16 >= totalB16) {
        return;
    }
    vector_u16 vb16_zero;
    vbr(vb16_zero, 0);
    const uint16_t skipVLs = validB16 / vlElem;
    __ubuf__ uint16_t* zBase = srcPtr_b16 + skipVLs * vlElem;
    const uint16_t localValid = validB16 - skipVLs * vlElem;
    const uint16_t localTotal = totalB16 - skipVLs * vlElem;
    if (localTotal <= vlElem) {
        uint32_t totalCount = (uint32_t)localTotal;
        uint32_t validCount = (uint32_t)localValid;
        MaskReg preg_total = CreatePredicate<uint16_t>(totalCount);
        MaskReg preg_valid = CreatePredicate<uint16_t>(validCount);
        MaskReg preg_pad;
        pnot(preg_pad, preg_valid, preg_total);
        vsts(vb16_zero, zBase, 0, NORM_B16, preg_pad);
    } else {
        uint32_t firstTotal = (uint32_t)vlElem;
        uint32_t firstValid = (uint32_t)localValid;
        MaskReg preg_first_total = CreatePredicate<uint16_t>(firstTotal);
        MaskReg preg_first_valid = CreatePredicate<uint16_t>(firstValid);
        MaskReg preg_first_pad;
        pnot(preg_first_pad, preg_first_valid, preg_first_total);
        vsts(vb16_zero, zBase, vlElem, NORM_B16, preg_first_pad, POST_UPDATE);
        uint16_t remaining = localTotal - vlElem;
        const uint16_t fullItersZ = remaining / vlElem;
        const uint16_t tailB16 = remaining % vlElem;
        MaskReg preg_all = pset_b16(PAT_ALL);
        for (uint16_t i = 0; i < fullItersZ; ++i) {
            vsts(vb16_zero, zBase, vlElem, NORM_B16, preg_all, POST_UPDATE);
        }
        if (tailB16 > 0) {
            uint32_t tailCount = (uint32_t)tailB16;
            MaskReg preg_tail = CreatePredicate<uint16_t>(tailCount);
            vsts(vb16_zero, zBase, 0, NORM_B16, preg_tail);
        }
    }
    mem_bar(VST_VLD);
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void GenerateB8IndicesZZToUB(
    __ubuf__ uint8_t* dst, __ubuf__ uint8_t* src, __ubuf__ uint8_t* tmp, unsigned rows, unsigned groupedCols)
{
    const uint16_t P = groupedCols / 2;
    const uint16_t rowBlockCount = (rows + 15) / 16; // ceil-divide to support non-16-aligned row counts
    const uint16_t N_blk = rowBlockCount * P;
    const uint16_t vlElem = CCE_VL / sizeof(uint16_t);          // 128
    constexpr uint16_t blkElem = BLOCK_SIZE / sizeof(uint16_t); // 16
    constexpr uint16_t blksPerVL = CCE_VL / BLOCK_SIZE;         // 8
    __ubuf__ uint16_t* srcPtr_b16 = (__ubuf__ uint16_t*)src;
    __ubuf__ uint16_t* dstPtr_b16 = (__ubuf__ uint16_t*)dst;
    __ubuf__ uint16_t* basePtr = (__ubuf__ uint16_t*)tmp;
    __ubuf__ uint16_t* offsetBuf = basePtr + blkElem;

    vector_u16 vb16_base;
    MaskReg preg_blk = pset_b16(PAT_VL16);
    vci((vector_s16&)vb16_base, 0, INC_ORDER);
    vmuls(vb16_base, vb16_base, P, preg_blk, MODE_ZEROING);
    vsts(vb16_base, basePtr, 0, NORM_B16, preg_blk);

    __ubuf__ uint16_t* offWr = offsetBuf;
    vector_u16 vb16_off;
    vector_align ureg_align;
    for (uint16_t rb = 0; rb < rowBlockCount; ++rb) {
        vci((vector_s16&)vb16_off, (int16_t)(rb * 16 * P), INC_ORDER);
        vstus(ureg_align, (uint32_t)P, vb16_off, offWr, POST_UPDATE);
    }
    vstus(ureg_align, (uint32_t)blkElem, vb16_off, offWr, POST_UPDATE);
    vstas(ureg_align, offWr, 0, POST_UPDATE);
    mem_bar(VST_VLD);

    // Zero source padding (rows beyond validRows up to paddedRows16) so vgather2
    // reads zeros rather than stale UB residue on real NPU hardware.
    ZeroSourcePaddingB16(srcPtr_b16, rows * P, rowBlockCount * 16 * P);

    __ubuf__ uint16_t* offRd = offsetBuf;
    const uint16_t fullIters = N_blk / blksPerVL;
    const uint16_t tailBlks = N_blk % blksPerVL;
    vector_u16 vb16_base_blk, vb16_blk_off, vb16_idx, vb16_gathered;
    vlds(vb16_base_blk, basePtr, 0, BLK);
    MaskReg preg_full = pset_b16(PAT_ALL);
    for (uint16_t i = 0; i < fullIters; ++i) {
        vlds(vb16_blk_off, offRd, blksPerVL, E2B_B16, POST_UPDATE);
        vadd(vb16_idx, vb16_blk_off, vb16_base_blk, preg_full, MODE_ZEROING);
        vgather2(vb16_gathered, srcPtr_b16, vb16_idx, preg_full);
        vsts(vb16_gathered, dstPtr_b16, vlElem, NORM_B16, preg_full, POST_UPDATE);
    }
    if (tailBlks > 0) {
        uint32_t tailCount = (uint32_t)tailBlks * blkElem;
        MaskReg preg_tail = CreatePredicate<uint16_t>(tailCount);
        vlds(vb16_blk_off, offRd, blksPerVL, E2B_B16, POST_UPDATE);
        vadd(vb16_idx, vb16_blk_off, vb16_base_blk, preg_tail, MODE_ZEROING);
        vgather2(vb16_gathered, srcPtr_b16, vb16_idx, preg_tail);
        vsts(vb16_gathered, dstPtr_b16, vlElem, NORM_B16, preg_tail, POST_UPDATE);
    }
}

template <typename DstTileData, typename SrcTileData, typename TmpTileData>
__tf__ PTO_INTERNAL void TMovNdTo2Zz(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src,
    typename TmpTileData::TileDType __in__ tmp, uint32_t validRow, uint32_t validCol)
{
    CommonCheckZZ<DstTileData, SrcTileData, TmpTileData>();
    static_assert(
        SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::NoneBox),
        "TMov ND->ZZ: Source tile must be RowMajor with NoneBox layout.");
    static_assert(
        DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::RowMajor),
        "TMov ND->ZZ: Destination Mat tile must use ColMajor + RowMajor fractal layout.");

    const uint32_t srcBytes = validRow * validCol * sizeof(uint8_t);
    const uint32_t rowBlockCount = (validRow + 15) / 16; // ceil-divide to support non-16-aligned row counts
    const uint32_t P = validCol / 2;
    const uint32_t tmpBytes =
        (BLOCK_SIZE / sizeof(uint16_t) + rowBlockCount * P + BLOCK_SIZE / sizeof(uint16_t)) * sizeof(uint16_t);

    __ubuf__ uint8_t* srcPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src);
    __ubuf__ uint8_t* dstPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst);
    __ubuf__ uint8_t* tmpPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(tmp);

    __VEC_SCOPE__ { GenerateB8IndicesZZToUB<DstTileData, SrcTileData>(dstPtr, srcPtr, tmpPtr, validRow, validCol); }
}

// DN->ZZ gather. Source is the RowMajor M̂xN exponent tile from TQUANT DN (groups on
// axis 0). Target ZZ box is [16,2]: 16 along N (columns), 2 along M̂ (row-group pairs):
//   E_ZZ[cb,p,q,δ] = E_DN[2p+δ][16cb+q]
// The two source rows for a (cb,p) box — E_DN[2p][16cb+·] and E_DN[2p+1][16cb+·] — are
// each 16 contiguous bytes; vintlv zips them into the q0δ0,q0δ1,... order the ZZ box
// needs. So each box is two contiguous 16-B loads + vintlv + one 32-B store: no index
// gather, no BLK/E2B (cheaper than ND->ZZ, whose 16 intra-box elements are strided).
// Iterating over col blocks (cb) along a row advances the source pointer by 16 (cols
// are contiguous); advancing to the next row-group pair advances it by N. tmp is unused
// (kept in the signature to match the ND->ZZ TMOV interface).
// DN->ZZ exponent gather. See docs/en/isa/TQUANT_DN.md §"Implementation: vlds + vintlv + vsstb".
// Produces the cb-outer ZZ layout from the DN (axis-0-grouped) exponent tile via
// vlds + vintlv (cb-inner boxes) + vsstb block-strided scatter (cb-outer). No scalar
// computation, no data-dependent branching, no static predicates.
template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void GenerateB8IndicesDN2ZZToUB(
    __ubuf__ uint8_t* dst, __ubuf__ uint8_t* src, __ubuf__ uint8_t* tmp, unsigned hatM, unsigned colsN)
{
    (void)tmp;
    const uint16_t N = (uint16_t)colsN;
    const uint16_t colBlockCount = N / 16;
    const uint16_t numPairs = (uint16_t)hatM / 2;
    const uint16_t colVLCount = (colBlockCount + 7) / 8;
    const uint32_t cfgStride = ((uint32_t)numPairs << 16u) | 0u; // blockStride=numPairs, repeatStride=0
    __ubuf__ uint8_t* rowBase = src;
    for (uint16_t p = 0; p < numPairs; ++p) {
        __ubuf__ uint8_t* row0Base = rowBase + (uint32_t)p * 2U * N;
        __ubuf__ uint8_t* row1Base = row0Base + N;
        uint32_t remainingBytes = (uint32_t)colBlockCount * 32U; // CreatePredicate auto-decrements
        for (uint16_t vl = 0; vl < colVLCount; ++vl) {
            vector_u8 vRow0, vRow1, vZ0, vZ1;
            vlds(vRow0, row0Base, (uint32_t)vl * 128U, NORM);
            vlds(vRow1, row1Base, (uint32_t)vl * 128U, NORM);
            vintlv(vZ0, vZ1, vRow0, vRow1);
            MaskReg pregBoxes = CreatePredicate<uint8_t>(remainingBytes);
            __ubuf__ uint8_t* dstP = dst + ((uint32_t)vl * 8U * numPairs + p) * 32U;
            vsstb(vZ0, dstP, cfgStride, pregBoxes, POST_UPDATE);
        }
    }
}

// DN->ZZ: axis-0-grouped (DN) E8M0 exponent tile -> cube ZZ scale fractal. Source is
// the RowMajor M̂xN exponent tile from TQUANT<0,...>; equivalent to transposing it to
// NxM̂ then applying the stock ND->ZZ, but done in a single gather. M̂ must be even
// (M mod 64 == 0); see tquant-mxfp8-dn.md §5.5.
template <typename DstTileData, typename SrcTileData, typename TmpTileData>
__tf__ PTO_INTERNAL void TMovDnTo2Zz(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src,
    typename TmpTileData::TileDType __in__ tmp, uint32_t hatM, uint32_t colsN)
{
    CommonCheckZZ<DstTileData, SrcTileData, TmpTileData>();
    static_assert(
        SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::NoneBox),
        "TMov DN->ZZ: Source tile must be RowMajor with NoneBox layout.");
    static_assert(
        DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::RowMajor),
        "TMov DN->ZZ: Destination Mat tile must use ColMajor + RowMajor fractal layout.");

    __ubuf__ uint8_t* srcPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src);
    __ubuf__ uint8_t* dstPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst);
    __ubuf__ uint8_t* tmpPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(tmp);

    __VEC_SCOPE__ { GenerateB8IndicesDN2ZZToUB<DstTileData, SrcTileData>(dstPtr, srcPtr, tmpPtr, hatM, colsN); }
}

// Both pointers are re-seeded from their bases at the top of every column group instead of
// being unwound with post-update fixups. vsstb's repeat stride (low half of cfgVsstb) only
// decides where the base lands after a store, never where the data goes, so the group wrap
// needs no dedicated last-iteration config and the row walk carries no "rows - 1" term --
// rows == 0 is then a natural no-op rather than an unsigned underflow.
template <typename WorkT, typename SrcTileData>
PTO_INTERNAL void TMovNd2NzLoop(
    __ubuf__ WorkT* srcBase, __ubuf__ WorkT* dstBase, uint16_t repeatTimes, uint16_t rows, uint32_t validCol,
    uint32_t cfgVsstb, uint32_t virtualRow, uint32_t srcRowStride)
{
    constexpr uint32_t elementsPerRepeat = CCE_VL / sizeof(WorkT);
    RegTensor<WorkT> vreg;
    MaskReg preg;
    uint32_t cols = validCol;
    for (uint16_t j = 0; j < repeatTimes; ++j) {
        uint32_t count = cols - static_cast<uint32_t>(cols > elementsPerRepeat) * (cols - elementsPerRepeat);
        preg = CreatePredicate<WorkT>(count);
        // A column group covers 8 fractal panels of virtualRow rows each, i.e.
        // 8 * virtualRow * c0Elems == virtualRow * elementsPerRepeat elements.
        __ubuf__ WorkT* psrc = srcBase + static_cast<uint32_t>(j) * elementsPerRepeat;
        __ubuf__ WorkT* pdst = dstBase + static_cast<uint32_t>(j) * virtualRow * elementsPerRepeat;
        for (uint16_t i = 0; i < rows; ++i) {
            vlds(vreg, psrc, srcRowStride, NORM, POST_UPDATE);
            vsstb(vreg, pdst, cfgVsstb, preg, POST_UPDATE);
        }
        cols -= elementsPerRepeat;
    }
}

template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TMovToVecNd2Nz(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint32_t validRow,
    uint32_t validCol, uint32_t srcValidRow, unsigned version = VFImplKind::VFIMPL_DEFAULT)
{
    static_assert(
        (std::is_same<T, half>::value) || (std::is_same<T, bfloat16_t>::value) || (std::is_same<T, float>::value) ||
            (std::is_same<T, int32_t>::value) || (std::is_same<T, float8_e4m3_t>::value) ||
            (std::is_same<T, float8_e5m2_t>::value) || (std::is_same<T, hifloat8_t>::value) ||
            (std::is_same<T, int8_t>::value) || (std::is_same<T, uint8_t>::value) ||
            (std::is_same<T, float4_e2m1x2_t>::value) || (std::is_same<T, float4_e1m2x2_t>::value),
        "Dst and src must be float/int32_t/half/bfloat16_t/int8_t/uint8_t/float8_e4m3_t/float8_e5m2_t/"
        "hifloat8_t/float4_e2m1x2_t/float4_e1m2x2_t.");
    __ubuf__ T* dstPtr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcPtr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    constexpr int32_t srcRow = SrcTileData::Rows;
    constexpr int32_t srcCol = SrcTileData::Cols;
    constexpr int32_t srcByteSize = srcRow * srcCol * sizeof(T);
    constexpr int32_t dstByteSize = DstTileData::Rows * DstTileData::Cols * sizeof(T);

    constexpr uint32_t elementsPerRepeat = CCE_VL / sizeof(T);
    constexpr bool isByte = (sizeof(T) == 1);
    // fp4x2 packs two nibbles per byte: tile Cols/validCol/RowStride are
    // nibble-counted, but the u8 loop below addresses UB in bytes. Convert via
    // GetByteSize (no-op for the unpacked 1-byte types), otherwise the row
    // stride doubles and every other source row is skipped.
    const uint32_t validColLoop = isByte ? GetByteSize<T>(validCol) : validCol;
    const uint32_t srcRowStride = isByte ? GetByteSize<T>(SrcTileData::RowStride) : SrcTileData::RowStride;
    uint16_t repeatTimes = CeilDivision(validColLoop, elementsPerRepeat);
    constexpr bool isOptForConflict = DstTileData::Compact == CompactMode::RowPlusOne;
    uint32_t alignRow = (validRow + FRACTAL_NZ_ROW - 1) / FRACTAL_NZ_ROW * FRACTAL_NZ_ROW;
    uint32_t blockStride = isOptForConflict ? ((alignRow + 1) * C0_SIZE_BYTE) / BLOCK_BYTE_SIZE :
                                              (alignRow * C0_SIZE_BYTE) / BLOCK_BYTE_SIZE;
    uint32_t virtualRow = isOptForConflict ? alignRow + 1 : alignRow;
    uint32_t cfgVsstb = (blockStride << 16u) | (1 & 0xFFFFU);
    // The dst fractal geometry above is derived from validRow, so the row walk must stay
    // within it: a source with more valid rows than the destination would spill into the
    // next fractal panel.
    PTO_ASSERT(srcValidRow > 0, "Fix: TMOV ND->NZ source validRow is 0. srcValidRow=%u.", srcValidRow);
    PTO_ASSERT(
        srcValidRow <= validRow,
        "Fix: TMOV ND->NZ source validRow exceeds destination validRow. srcValidRow=%u, validRow=%u.",
        static_cast<unsigned>(srcValidRow), static_cast<unsigned>(validRow));
    uint16_t moveRow = static_cast<uint16_t>((srcValidRow < validRow) ? srcValidRow : validRow);
    __VEC_SCOPE__
    {
        if constexpr (isByte) {
            // For 1-byte types (hifloat8_t, int8_t, float8_e4m3_t, etc.), cast to uint8_t
            // since vlds/vsstb don't directly support these types.
            TMovNd2NzLoop<uint8_t, SrcTileData>(
                (__ubuf__ uint8_t*)srcPtr, (__ubuf__ uint8_t*)dstPtr, repeatTimes, moveRow, validColLoop, cfgVsstb,
                virtualRow, srcRowStride);
        } else {
            TMovNd2NzLoop<T, SrcTileData>(
                srcPtr, dstPtr, repeatTimes, moveRow, validColLoop, cfgVsstb, virtualRow, srcRowStride);
        }
    } // end of VF
}

// ND -> ZN within-fractal transpose. See docs/en/isa/TMOV.md for full algorithm details.
template <typename T, typename WorkT, typename GatherDstT, typename IdxT, typename UIdxT>
PTO_INTERNAL void Nd2ZnGatherOneVL(
    __ubuf__ WorkT* srcFractal, __ubuf__ T* dstFractal, uint16_t g, uint32_t elemsPerVL, uint32_t k0Log2,
    uint16_t srcStride, RegTensor<UIdxT>& vMask, MaskReg pregAll, uint32_t elemBytes)
{
    RegTensor<IdxT> vd;
    RegTensor<UIdxT> vi, vj, vtIdx;
    RegTensor<WorkT> vout;
    vci(vd, (IdxT)(g * elemsPerVL), INC_ORDER);
    vand(vi, (RegTensor<UIdxT>&)vd, vMask, pregAll, MODE_ZEROING);
    vshrs(vj, (RegTensor<UIdxT>&)vd, (int16_t)k0Log2, pregAll, MODE_ZEROING);
    vmuls(vtIdx, vi, srcStride, pregAll, MODE_ZEROING);
    vadd(vtIdx, vtIdx, vj, pregAll, MODE_ZEROING);
    vgather2((RegTensor<GatherDstT>&)vout, srcFractal, vtIdx, pregAll);
    if constexpr (
        std::is_same_v<T, uint8_t> || std::is_same_v<T, int8_t> || std::is_same_v<T, hifloat8_t> ||
        std::is_same_v<T, float8_e4m3_t> || std::is_same_v<T, float8_e5m2_t> || std::is_same_v<T, float4_e2m1x2_t> ||
        std::is_same_v<T, float4_e1m2x2_t>) {
        constexpr auto pkB16 =
            std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<WorkT, DistVST::DIST_PK_B16>())>();
        vsts(vout, (__ubuf__ WorkT*)dstFractal, g * elemsPerVL, pkB16, pregAll);
    } else {
        constexpr auto norm =
            std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<T, DistVST::DIST_NORM>())>();
        vsts(vout, dstFractal, g * elemsPerVL, norm, pregAll);
    }
}

template <typename T, typename DstTileData, typename SrcTileData>
PTO_INTERNAL void GenerateNd2ZnGather(__ubuf__ T* dstPtr, __ubuf__ T* srcPtr, uint32_t validRow, uint32_t validCol)
{
    constexpr uint32_t elemBytes = sizeof(T);
    constexpr uint32_t k0 = BLOCK_BYTE_SIZE / elemBytes;
    constexpr uint32_t k0Log2 = (elemBytes == 1) ? 5 : (elemBytes == 2 ? 4 : 3);
    constexpr uint32_t k0Mask = k0 - 1;
    constexpr uint32_t nInner = FRACTAL_NZ_ROW;
    constexpr uint32_t elemsPerVL = (elemBytes == 1) ? (CCE_VL / 2) : (CCE_VL / elemBytes);
    constexpr uint32_t elemsPerFractal = k0 * nInner;
    const uint32_t kFractals = validRow / k0;
    const uint32_t nFractals = validCol / nInner;
    constexpr uint32_t gathersPerFractal = elemsPerFractal / elemsPerVL;
    const uint16_t srcStride = (uint16_t)validCol;

    using WorkT = std::conditional_t<elemBytes == 1, uint8_t, T>;
    using GatherDstT = std::conditional_t<elemBytes == 1, uint16_t, T>;
    using IdxT = std::conditional_t<elemBytes == 4, int32_t, int16_t>;
    using UIdxT = std::conditional_t<elemBytes == 4, uint32_t, uint16_t>;

    __VEC_SCOPE__
    {
        MaskReg pregAll = (elemBytes == 4) ? pset_b32(PAT_ALL) : pset_b16(PAT_ALL);
        RegTensor<UIdxT> vMask;
        vbr(vMask, (UIdxT)k0Mask);
        const uint16_t kFractalsU16 = (uint16_t)kFractals;
        const uint16_t nFractalsU16 = (uint16_t)nFractals;
        constexpr uint16_t gathersPerFractalU16 = (uint16_t)gathersPerFractal;
        for (uint16_t kf = 0; kf < kFractalsU16; ++kf) {
            for (uint16_t nf = 0; nf < nFractalsU16; ++nf) {
                __ubuf__ WorkT* srcFractal =
                    (__ubuf__ WorkT*)srcPtr + ((uint32_t)kf * k0) * validCol + ((uint32_t)nf * nInner);
                __ubuf__ T* dstFractal = dstPtr + (((uint32_t)kf * nFractals + (uint32_t)nf) * nInner * k0);
                for (uint16_t g = 0; g < gathersPerFractalU16; ++g) {
                    Nd2ZnGatherOneVL<T, WorkT, GatherDstT, IdxT, UIdxT>(
                        srcFractal, dstFractal, g, elemsPerVL, k0Log2, srcStride, vMask, pregAll, elemBytes);
                }
            }
        }
    }
}

template <typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TMovNdTo2Zn(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint32_t validRow,
    uint32_t validCol)
{
    using T = typename DstTileData::DType;
    static_assert(
        (std::is_same<T, half>::value) || (std::is_same<T, bfloat16_t>::value) || (std::is_same<T, float>::value) ||
            (std::is_same<T, int32_t>::value) || (std::is_same<T, int8_t>::value) ||
            (std::is_same<T, uint8_t>::value) || (std::is_same<T, float8_e4m3_t>::value) ||
            (std::is_same<T, float8_e5m2_t>::value) || (std::is_same<T, hifloat8_t>::value) ||
            (std::is_same<T, float4_e2m1x2_t>::value) || (std::is_same<T, float4_e1m2x2_t>::value),
        "ND->ZN: unsupported type. See docs/en/isa/TMOV.md for supported types.");
    constexpr uint32_t k0 = BLOCK_BYTE_SIZE / sizeof(T);
    static_assert((SrcTileData::Rows % k0 == 0) || (SrcTileData::Rows == -1), "ND->ZN: Rows must be divisible by K0.");
    static_assert(
        (SrcTileData::Cols % FRACTAL_NZ_ROW == 0) || (SrcTileData::Cols == -1),
        "ND->ZN: Cols must be divisible by 16.");

    __ubuf__ T* dstPtr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcPtr = (__ubuf__ T*)__cce_get_tile_ptr(src);

    GenerateNd2ZnGather<T, DstTileData, SrcTileData>(dstPtr, srcPtr, validRow, validCol);
}

template <typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL OP_NAME(TMOV) OP_TYPE(element_wise) void TMovVecToVec(
    typename DstTileData::TileDType __out__ dstData, typename SrcTileData::TileDType __in__ srcData, unsigned validRow,
    unsigned validCol, unsigned version = VFImplKind::VFIMPL_DEFAULT)
{
    using T = typename DstTileData::DType;
    __ubuf__ T* dst = (__ubuf__ T*)__cce_get_tile_ptr(dstData);
    __ubuf__ T* src = (__ubuf__ T*)__cce_get_tile_ptr(srcData);
    constexpr unsigned nRepeatElem = CCE_VL / sizeof(T);
    __VEC_SCOPE__
    {
        RegTensor<T> vreg0;
        MaskReg preg;
        uint32_t sreg;
        uint16_t repeatTimes = CeilDivision(validCol, nRepeatElem);
        constexpr auto distValue =
            std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<T, DistVST::DIST_NORM>())>();
        for (uint16_t i = 0; i < (uint16_t)validRow; ++i) {
            sreg = (uint32_t)validCol;
            for (uint16_t j = 0; j < (uint16_t)repeatTimes; ++j) {
                preg = CreatePredicate<T>(sreg);
                vlds(vreg0, src, i * SrcTileData::RowStride + j * nRepeatElem, NORM);
                vsts(vreg0, dst, i * DstTileData::RowStride + j * nRepeatElem, distValue, preg);
            }
        }
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TMovToVec(DstTileData& dst, SrcTileData& src)
{
    uint64_t validSrcRow = src.GetValidRow();
    uint64_t validDstRow = dst.GetValidRow();
    uint64_t validSrcCol = src.GetValidCol();
    uint64_t validDstCol = dst.GetValidCol();
    uint64_t validRow = (validSrcRow < validDstRow) ? validSrcRow : validDstRow;
    uint64_t validCol = (validSrcCol < validDstCol) ? validSrcCol : validDstCol;
    TMovVecToVec<DstTileData, SrcTileData>(dst.data(), src.data(), validRow, validCol);
}

template <typename DstTileData, typename SrcTileData>
AICORE void TMovToLeft(DstTileData& dst, SrcTileData& src)
{
    CommonCheck<DstTileData, SrcTileData>();
    static_assert(
        DstTileData::SFractal == SLayout::RowMajor && !DstTileData::isRowMajor, "TMov: DstTile Invalid Fractal.");
    constexpr bool isFp4Type = caps::IsFP4<typename SrcTileData::DType>();
    if constexpr (SrcTileData::Rows == 1 && SrcTileData::isRowMajor) {
        TExtractToAVector<DstTileData, SrcTileData, isFp4Type>(dst.data(), src.data(), 0, 0, dst.GetValidCol());
    } else if constexpr (DstTileData::SFractal == SrcTileData::SFractal) {
        if constexpr (DstTileData::Compact == CompactMode::Normal) {
            TExtractToACompact<DstTileData, SrcTileData, isFp4Type>(
                dst.data(), src.data(), 0, 0, dst.GetValidRow(), dst.GetValidCol());
        } else {
            TExtractToA<DstTileData, SrcTileData, false, isFp4Type>(dst.data(), src.data(), 0, 0);
        }
    } else {
        if constexpr (DstTileData::Compact == CompactMode::Normal || sizeof(typename SrcTileData::DType) == 1) {
            TExtractToATransCompact<DstTileData, SrcTileData, isFp4Type>(
                dst.data(), src.data(), 0, 0, dst.GetValidRow(), dst.GetValidCol());
        } else {
            TExtractToA<DstTileData, SrcTileData, true, isFp4Type>(dst.data(), src.data(), 0, 0);
        }
    }
}

template <typename DstTileData, typename SrcTileData>
AICORE void TMovToRight(DstTileData& dst, SrcTileData& src)
{
    CommonCheck<DstTileData, SrcTileData>();
    static_assert(
        DstTileData::SFractal == SLayout::ColMajor && DstTileData::isRowMajor, "TMov: DstTile Invalid Fractal.");
    constexpr bool isFp4Type = caps::IsFP4<typename SrcTileData::DType>();
    if constexpr (DstTileData::SFractal == SrcTileData::SFractal) {
        if constexpr (DstTileData::Compact == CompactMode::Normal) {
            TExtractToBCompact<DstTileData, SrcTileData, isFp4Type>(
                dst.data(), src.data(), 0, 0, dst.GetValidRow(), dst.GetValidCol());
        } else {
            TExtractToB<DstTileData, SrcTileData, false, isFp4Type>(dst.data(), src.data(), 0, 0);
        }
    } else {
        if constexpr (DstTileData::Compact == CompactMode::Normal || sizeof(typename SrcTileData::DType) == 1) {
            TExtractToBTransCompact<DstTileData, SrcTileData, isFp4Type>(
                dst.data(), src.data(), 0, 0, dst.GetValidRow(), dst.GetValidCol());
        } else {
            TExtractToB<DstTileData, SrcTileData, true, isFp4Type>(dst.data(), src.data(), 0, 0);
        }
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TMOV_CONVTILE_IMPL(DstTileData& dst, SrcTileData& src)
{
    TEXTRACT_CONVTILE_IMPL(dst, src, 0, 0);
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TMOV_TILE_IMPL(DstTileData& dst, SrcTileData& src)
{
    if constexpr (SrcTileData::Loc == TileType::Mat) {
        static_assert(
            (SrcTileData::Rows == DstTileData::Rows) && ((SrcTileData::Cols == DstTileData::Cols)),
            "TMov: The shape of destination and source tile must be the same.");
        if constexpr (DstTileData::Loc == TileType::Bias) {
            TMovToBt<DstTileData, SrcTileData>(dst.data(), src.data());
        } else if constexpr (DstTileData::Loc == TileType::Scaling) {
            TMovToFb<DstTileData, SrcTileData>(dst.data(), src.data());
        } else if constexpr (DstTileData::Loc == TileType::Left) {
            TMovToLeft(dst, src);
        } else if constexpr (DstTileData::Loc == TileType::Right) {
            TMovToRight(dst, src);
        } else if constexpr (DstTileData::Loc == TileType::ScaleLeft) {
            CommonCheckMX<DstTileData, SrcTileData>();
            TExtractToAmx<DstTileData, SrcTileData>(dst.data(), src.data(), 0, 0, dst.GetValidRow(), dst.GetValidCol());
        } else if constexpr (DstTileData::Loc == TileType::ScaleRight) {
            CommonCheckMX<DstTileData, SrcTileData>();
            TExtractToBmx<DstTileData, SrcTileData>(dst.data(), src.data(), 0, 0, dst.GetValidRow(), dst.GetValidCol());
        }
    } else if constexpr (SrcTileData::Loc == TileType::Acc) {
        CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType>();
        uint16_t m = src.GetValidRow();
        uint16_t n = src.GetValidCol();
        constexpr QuantMode_t quantPre =
            GetCastPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
        if constexpr (DstTileData::Loc == TileType::Vec) {
            TMovCcToUb<DstTileData, SrcTileData, AccToVecMode::SingleModeVec0, quantPre, ReluPreMode::NoRelu>(
                dst, src, m, n);
        } else if constexpr (DstTileData::Loc == TileType::Mat) {
            TMovCcToCb<DstTileData, SrcTileData, quantPre, ReluPreMode::NoRelu>(dst.data(), src.data(), m, n);
        }
    } else if constexpr (SrcTileData::Loc == TileType::Vec) {
        if constexpr (DstTileData::Loc == TileType::Vec) {
            if constexpr (
                (SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::NoneBox)) &&
                (!DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::RowMajor))) {
                TMovToVecNd2Nz<typename DstTileData::DType, DstTileData, SrcTileData>(
                    dst.data(), src.data(), dst.GetValidRow(), dst.GetValidCol(), src.GetValidRow());
            } else if constexpr (
                (SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::NoneBox)) &&
                (DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::ColMajor))) {
                TMovNdTo2Zn<DstTileData, SrcTileData>(dst.data(), src.data(), dst.GetValidRow(), dst.GetValidCol());
            } else {
                // No layout conversion here: reject unsupported layout pairs
                // instead of copying raw bytes across formats.
                static_assert(
                    (SrcTileData::isRowMajor && SrcTileData::SFractal == SLayout::NoneBox) ||
                        (SrcTileData::isRowMajor == DstTileData::isRowMajor &&
                         SrcTileData::SFractal == DstTileData::SFractal),
                    "TMov Vec->Vec: DN source is not supported, declare ND tiles instead");
                TMovToVec<DstTileData, SrcTileData>(dst, src);
            }
        } else if constexpr (DstTileData::Loc == TileType::Mat) {
            CommonCheck<DstTileData, SrcTileData>();
            if constexpr (
                SrcTileData::isRowMajor && (SrcTileData::SFractal == SLayout::NoneBox) && !DstTileData::isRowMajor &&
                (DstTileData::SFractal == SLayout::RowMajor)) {
                PTO_ASSERT(
                    src.GetValidRow() == dst.GetValidRow() && src.GetValidCol() == dst.GetValidCol(),
                    "TMOV ND->NZ Vec->Mat: valid shape mismatch! srcValid=(%u,%u), dstValid=(%u,%u).",
                    src.GetValidRow(), src.GetValidCol(), dst.GetValidRow(), dst.GetValidCol());
            }
            TExtractVecToMat<DstTileData, SrcTileData>(
                dst.data(), src.data(), 0, 0, src.GetValidRow(), src.GetValidCol(), dst.GetValidRow(),
                dst.GetValidCol());
        }
    }
}

template <typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TMOV_IMPL(DstTileData& dst, SrcTileData& src)
{
    if constexpr (is_conv_tile_v<SrcTileData>) {
        TMOV_CONVTILE_IMPL(dst, src);
    } else {
        TMOV_TILE_IMPL(dst, src);
    }
}

// grp_axis-aware X->ZZ dispatch for the 3-arg TMOV(dst, src, tmp) form.
// grp_axis = 1 (default, ND): source is M x (N/32) exponents -> stock ND->ZZ.
// grp_axis = 0 (DN): source is (M/32) x N exponents (axis-0 grouping) -> DN->ZZ.
// Only the ZZ path is parameterised; all other TMOV overloads are unaffected.
template <
    int grp_axis = 1, typename DstTileData, typename SrcTileData, typename TmpTileData,
    std::enable_if_t<(TmpTileData::Loc != TileType::Scaling), int> = 0>
PTO_INTERNAL void TMOV_IMPL(DstTileData& dst, SrcTileData& src, TmpTileData& tmp)
{
    CommonCheckZZ<DstTileData, SrcTileData, TmpTileData>();
    if constexpr (grp_axis == 0) {
        TMovDnTo2Zz<DstTileData, SrcTileData, TmpTileData>(
            dst.data(), src.data(), tmp.data(), src.GetValidRow(), src.GetValidCol());
    } else {
        TMovNdTo2Zz<DstTileData, SrcTileData, TmpTileData>(
            dst.data(), src.data(), tmp.data(), dst.GetValidRow(), dst.GetValidCol());
    }
}

template <typename DstTileData, typename SrcTileData, ReluPreMode reluMode, STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TMOV_IMPL(DstTileData& dst, SrcTileData& src)
{
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType>();
    uint16_t m = src.GetValidRow();
    uint16_t n = src.GetValidCol();
    constexpr QuantMode_t quantPre = GetCastPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    if constexpr (DstTileData::Loc == TileType::Vec) {
        TMovCcToUb<DstTileData, SrcTileData, AccToVecMode::SingleModeVec0, quantPre, reluMode, Phase>(dst, src, m, n);
    } else if constexpr (DstTileData::Loc == TileType::Mat) {
        TMovCcToCb<DstTileData, SrcTileData, quantPre, reluMode, Phase>(dst.data(), src.data(), m, n);
    }
}

template <
    typename DstTileData, typename SrcTileData, AccToVecMode mode, ReluPreMode reluMode = ReluPreMode::NoRelu,
    STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TMOV_IMPL(DstTileData& dst, SrcTileData& src)
{
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType>();
    static_assert((DstTileData::Loc == TileType::Vec), "Destination location only support Vec.");
    uint16_t m = src.GetValidRow();
    uint16_t n = src.GetValidCol();
    constexpr QuantMode_t quantPre = GetCastPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    TMovCcToUb<DstTileData, SrcTileData, mode, quantPre, reluMode, Phase>(dst, src, m, n);
}

template <
    typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TMOV_IMPL(DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar)
{
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, true>();
    uint16_t m = src.GetValidRow();
    uint16_t n = src.GetValidCol();
    constexpr QuantMode_t quantPre = GetScalarPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    set_quant_pre(preQuantScalar);
    if constexpr (DstTileData::Loc == TileType::Vec) {
        TMovCcToUb<DstTileData, SrcTileData, AccToVecMode::SingleModeVec0, quantPre, reluMode, Phase>(dst, src, m, n);
    } else if constexpr (DstTileData::Loc == TileType::Mat) {
        TMovCcToCb<DstTileData, SrcTileData, quantPre, reluMode, Phase>(dst.data(), src.data(), m, n);
    }
}

template <
    typename DstTileData, typename SrcTileData, AccToVecMode mode, ReluPreMode reluMode = ReluPreMode::NoRelu,
    STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TMOV_IMPL(DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar)
{
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, true>();
    static_assert(
        (mode == AccToVecMode::SingleModeVec0) || (mode == AccToVecMode::SingleModeVec1),
        "Quant is not support in dual Dst Mode.");
    static_assert((DstTileData::Loc == TileType::Vec), "Destination location only support Vec.");
    uint16_t m = src.GetValidRow();
    uint16_t n = src.GetValidCol();
    constexpr QuantMode_t quantPre = GetScalarPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    set_quant_pre(preQuantScalar);
    TMovCcToUb<DstTileData, SrcTileData, mode, quantPre, reluMode, Phase>(dst, src, m, n);
}

template <typename FpTileData>
__tf__ PTO_INTERNAL void SetFPC(typename FpTileData::TileDType __in__ fp)
{
    __fbuf__ typename FpTileData::DType* dstAddrFp = (__fbuf__ typename FpTileData::DType*)__cce_get_tile_ptr(fp);
    uint64_t deqTensorAddr = ((uint64_t)dstAddrFp >> static_cast<uint64_t>(7)) << 8;
    set_fpc(deqTensorAddr);
}

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    STPhase Phase = STPhase::Unspecified, std::enable_if_t<(FpTileData::Loc == TileType::Scaling), int> = 0>
PTO_INTERNAL void TMOV_IMPL(DstTileData& dst, SrcTileData& src, FpTileData& fp)
{
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, true>();
    static_assert(FpTileData::Loc == TileType::Scaling, "Fp only support Scaling.");
    uint16_t m = src.GetValidRow();
    uint16_t n = src.GetValidCol();
    constexpr QuantMode_t quantPre = GetVectorPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    SetFPC<FpTileData>(fp.data());
    if constexpr (DstTileData::Loc == TileType::Vec) {
        TMovCcToUb<DstTileData, SrcTileData, AccToVecMode::SingleModeVec0, quantPre, reluMode, Phase>(dst, src, m, n);
    } else if constexpr (DstTileData::Loc == TileType::Mat) {
        TMovCcToCb<DstTileData, SrcTileData, quantPre, reluMode, Phase>(dst.data(), src.data(), m, n);
    }
}

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, AccToVecMode mode,
    ReluPreMode reluMode = ReluPreMode::NoRelu, STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TMOV_IMPL(DstTileData& dst, SrcTileData& src, FpTileData& fp)
{
    CheckTMovAccValid<DstTileData, SrcTileData, typename DstTileData::DType, typename SrcTileData::DType, true>();
    static_assert(
        (mode == AccToVecMode::SingleModeVec0) || (mode == AccToVecMode::SingleModeVec1),
        "Quant is not support in dual Dst Mode.");
    static_assert((DstTileData::Loc == TileType::Vec), "Destination location only support Vec.");
    static_assert(FpTileData::Loc == TileType::Scaling, "Fp only support Scaling.");
    constexpr QuantMode_t quantPre = GetVectorPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    uint16_t m = src.GetValidRow();
    uint16_t n = src.GetValidCol();
    SetFPC<FpTileData>(fp.data());
    TMovCcToUb<DstTileData, SrcTileData, mode, quantPre, reluMode, Phase>(dst, src, m, n);
}
} // namespace pto
#endif
