/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_NPU_A6R2_TMOV_HPP
#define PTO_NPU_A6R2_TMOV_HPP

#include <pto/common/constants.hpp>
#include <pto/common/fixpipe.hpp>
#include <pto/npu/a6/common.hpp>

namespace pto {

template <int SideOutputs>
struct MaxTrackSideTag {
    static_assert(SideOutputs == 2 || SideOutputs == 3, "MaxTrack TMOV supports two or three outputs.");
};

AICORE constexpr bool IsValidMaxTrackGroupNum(uint8_t groupNum)
{
    return groupNum == 8 || groupNum == 16 || groupNum == 32 || groupNum == 48 || groupNum == 64 || groupNum == 80 ||
           groupNum == 96 || groupNum == 112 || groupNum == 128;
}

AICORE constexpr bool IsValidMaxTrackQuantMode(QuantMode_t quantMode)
{
    return quantMode == QuantMode_t::NoQuant || quantMode == QuantMode_t::F322F16 ||
           quantMode == QuantMode_t::F322BF16 || quantMode == QuantMode_t::QF322F32_PRE ||
           quantMode == QuantMode_t::VQF322F32_PRE || quantMode == QuantMode_t::QF322F16_PRE ||
           quantMode == QuantMode_t::VQF322F16_PRE || quantMode == QuantMode_t::QF322BF16_PRE ||
           quantMode == QuantMode_t::VQF322BF16_PRE;
}

// Common compile-time checks for A6R2 MaxTrack TMOV. Overload-specific checks
// (two/three outputs, rowmax-only, FpTile location) stay in the TMOV_IMPL.
template <typename TConfig, typename DstTileData, typename SrcTileData>
PTO_INTERNAL constexpr void CheckMaxTrackTMOV()
{
    static_assert(DstTileData::Loc == TileType::Vec, "Fix: MaxTrack TMOV destination must be Vec.");
    static_assert(SrcTileData::Loc == TileType::Acc, "Fix: MaxTrack TMOV source must be Acc.");
    static_assert(
        TConfig::LayoutMode == LayoutMode_t::NZ2ND || TConfig::LayoutMode == LayoutMode_t::NZ2DN,
        "Fix: MaxTrack TMOV only supports NZ2ND / NZ2DN.");
    static_assert(TConfig::SubBlockId == 0, "Fix: MaxTrack TMOV only supports SubBlockId 0.");
    static_assert(
        IsValidMaxTrackGroupNum(TConfig::group_num),
        "Fix: MaxTrack TMOV group_num must be one of 8/16/32/48/64/80/96/112/128.");
    static_assert(
        IsValidMaxTrackQuantMode(TConfig::QuantPre),
        "Fix: MaxTrack TMOV QuantMode only supports NoQuant/F322F16/F322BF16/QF322F32_PRE/VQF322F32_PRE/"
        "QF322F16_PRE/VQF322F16_PRE/QF322BF16_PRE/VQF322BF16_PRE.");
    static_assert(
        std::is_same_v<typename SrcTileData::DType, float>, "Fix: MaxTrack TMOV source dtype only supports fp32.");
    static_assert(
        IsMaxTrackDType<typename DstTileData::DType>,
        "Fix: MaxTrack TMOV destination dtype only supports fp32 / fp16 / bf16.");
}

// Pack A6R2 FIXP MaxTrack sideband for set_fixp_max_cfg:
//   rowmax_compare_en [0]
//   rowmax_output     [1]
//   groupmax8_en      [5]      — group granularity: 8 when set, 16 when clear
//   GROUP_N           [4:2]    — 0-based group-size multiplier minus one
//   abs_en            [8]
//   groupmax_addr     [31:16]  — UB offset in C0 (32B) units
//   rowmax_addr       [47:32]  — UB offset in C0 (32B) units
// HW decodes the group size as (GROUP_N + 1) * (groupmax8_en ? 8 : 16), so the
// supported sizes are the multiples of 8 up to 64 and the multiples of 16 up to
// 128. Encoding groupNum as a raw nibble only happens to be right for 8 and 16;
// 32 would truncate to 0 and silently program group 16. Use FixpGroupNumField()
// instead.
// Byte addresses must be converted: field = byteAddr / C0_SIZE_BYTE.
// Passing raw bytes (e.g. 0x28000) truncates via &0xFFFF to 0x8000; if HW
// treats that as 32B units it becomes 0x100000 and trips "fixp write ub overflow".
PTO_INTERNAL constexpr bool IsFixpGroupNumSupported(uint8_t groupNum)
{
    if (groupNum == 0) {
        return false;
    }
    // Base-8 sizes: 8, 24, 40, 56 (multiples of 8 that are not multiples of 16).
    // Base-16 sizes: 16, 32, 48, ..., 128 (GROUP_N field is 3 bits).
    if ((groupNum % 8) != 0) {
        return false;
    }
    const uint32_t groupN = (groupNum % 16 == 0) ? (groupNum / 16 - 1) : (groupNum / 8 - 1);
    return groupN <= 7;
}

// Encode groupNum into the 4-bit [5:2] field: bit 3 is groupmax8_en, bits [2:0]
// are GROUP_N. Only call after IsFixpGroupNumSupported(groupNum).
PTO_INTERNAL constexpr uint8_t FixpGroupNumField(uint8_t groupNum)
{
    if (groupNum % 16 == 0) {
        return static_cast<uint8_t>((groupNum / 16 - 1) & 0x7);
    }
    return static_cast<uint8_t>(0x8 | ((groupNum / 8 - 1) & 0x7));
}

PTO_INTERNAL uint64_t MakeFixpMaxConfig(
    bool rowmaxCompareEn, bool rowmaxOutput, uint8_t groupNum, bool absEn, uint32_t groupmaxAddr, uint32_t rowmaxAddr)
{
    PTO_CPU_ASSERT((groupmaxAddr % C0_SIZE_BYTE) == 0, "Fix: groupmax UB addr must be 32B-aligned.");
    PTO_CPU_ASSERT((rowmaxAddr % C0_SIZE_BYTE) == 0, "Fix: rowmax UB addr must be 32B-aligned.");
    PTO_CPU_ASSERT(
        IsFixpGroupNumSupported(groupNum),
        "Fix: FIXP MaxTrack group_num must be a multiple of 8 (<= 64) or 16 (<= 128).");
    const uint32_t groupmaxC0 = groupmaxAddr / static_cast<uint32_t>(C0_SIZE_BYTE);
    const uint32_t rowmaxC0 = rowmaxAddr / static_cast<uint32_t>(C0_SIZE_BYTE);
    uint64_t cfg = 0;
    cfg |= (rowmaxCompareEn ? 1ULL : 0ULL) << 0;                    // rowmax_compare_en [0]
    cfg |= (rowmaxOutput ? 1ULL : 0ULL) << 1;                       // rowmax_output     [1]
    cfg |= static_cast<uint64_t>(FixpGroupNumField(groupNum)) << 2; // groupmax8_en [5] and GROUP_N [4:2]
    cfg |= (absEn ? 1ULL : 0ULL) << 8;                              // abs_en            [8]
    cfg |= (static_cast<uint64_t>(groupmaxC0) & 0xFFFFULL) << 16;   // groupmax_addr [31:16], UB offset in C0 units
    cfg |= (static_cast<uint64_t>(rowmaxC0) & 0xFFFFULL) << 32;     // rowmax_addr [47:32], UB offset in C0 units
    return cfg;
}

// A6R2 Acc->UB MaxTrack: dst/src plus groupmax / rowmax Vec tiles for set_fixp_max_cfg.
template <
    typename DstTileData, typename SrcTileData, typename GMaxTileData, typename RMaxTileData, AccToVecMode mode,
    QuantMode_t quantPre, ReluPreMode reluMode, STPhase Phase, bool absEn, bool rowMaxEn, bool groupMaxEn,
    bool rowmaxCompareEn, bool rowmaxOutput, uint8_t groupNum>
__tf__ AICORE void TMovCcToUb(
    typename DstTileData::TileDType __out__ dst, typename GMaxTileData::TileDType __out__ gMax,
    typename RMaxTileData::TileDType __out__ rMax, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol)
{
    using dstType = typename DstTileData::DType;
    using srcType = typename SrcTileData::DType;
    static_assert(mode == AccToVecMode::SingleModeVec0, "A6R2 L0C2UB TMOV only supports AccToVecMode::SingleModeVec0.");
    static_assert(
        IsMaxTrackDType<dstType>, "Fix: MaxTrack Acc→UB only supports float / half / bfloat16_t destination dtype.");
    static_assert(GMaxTileData::Loc == TileType::Vec, "Fix: MaxTrack groupmax tile must be Vec.");
    static_assert(RMaxTileData::Loc == TileType::Vec, "Fix: MaxTrack rowmax tile must be Vec.");
    constexpr int32_t c0Size = BLOCK_BYTE_SIZE / sizeof(dstType);
    constexpr bool subBlockId = (mode == AccToVecMode::SingleModeVec1);
    constexpr uint8_t dualDstCtl = GetDualDstCtl<DstTileData, SrcTileData, mode, quantPre>();
    constexpr uint8_t unitFlagCtrl = static_cast<uint8_t>(Phase);
    constexpr bool enableNz2Nd = (DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox);
    constexpr bool enableNz2Dn = (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox);
    constexpr bool enableNz2Nz = (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor);
    static_assert(
        !groupMaxEn || enableNz2Nd || enableNz2Dn,
        "Fix: MaxTrack groupmax_en / rowmax_en are only effective when NZ2ND or NZ2DN is enabled.");
    // HW: N/group_num <= 16 when groupmax_en && NZ2ND.
    static_assert(
        !(groupMaxEn && enableNz2Nd) || ((SrcTileData::Cols / groupNum) <= 16),
        "Fix: MaxTrack (N/group_num) must be <= 16 when groupmax_en=1 && NZ2ND.");
    constexpr bool channelSplitEnable = (!DstTileData::isRowMajor && (DstTileData::SFractal == SLayout::RowMajor)) &&
                                        (std::is_same_v<typename DstTileData::DType, float>) &&
                                        (DstTileData::SFractalSize == 512);
    constexpr uint32_t dstStride = GetTmovAccDstStride<DstTileData, SrcTileData>();
    static_assert(
        ((dstStride * sizeof(dstType) % C0_SIZE_BYTE == 0) && ((dstStride) > 0)),
        "Dst Tile Cols * sizeof(dstT) must be multiples of 32 and not 0 when nz2nd. \
            Dst Tile Rows * sizeof(dstT) must be multiples of 32 and not 0 when nz2dn. \
            Dst Tile Cols * sizeof(dstType) must be multiples of 32 and not 0 when nz2nz.");

    // HW: validRow <= 128 when rowmax_en, or when groupmax_en && NZ2DN.
    if constexpr (rowMaxEn || (groupMaxEn && enableNz2Dn)) {
        PTO_ASSERT(
            validRow <= 128,
            "Fix: MaxTrack srcTile validRow must be <= 128 when rowmax_en=1 or NZ2DN. validRow=%u, "
            "limit=128.",
            validRow);
    }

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
    if constexpr (enableNz2Nd) {
        SetLoop3Para();
    } else if constexpr (enableNz2Dn) {
        SetLoop3Para();
        constexpr uint64_t channelPara = static_cast<uint64_t>(1) << 48;
        set_channel_para(channelPara);
    }

    const uint32_t groupmaxAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(__cce_get_tile_ptr(gMax)));
    uint32_t rowmaxAddr = 0;
    if constexpr (rowMaxEn) {
        rowmaxAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(__cce_get_tile_ptr(rMax)));
    }
    const uint64_t fixpMaxConfig =
        MakeFixpMaxConfig(rowmaxCompareEn, rowmaxOutput, groupNum, absEn, groupmaxAddr, rowmaxAddr);
    set_fixp_max_cfg(fixpMaxConfig);

    uint32_t srcStride = GetTmovAccSrcStride<SrcTileData>(validRow);
    __ubuf__ dstType* dstAddr = (__ubuf__ dstType*)__cce_get_tile_ptr(dst);
    __cc__ srcType* srcData = (__cc__ srcType*)__cce_get_tile_ptr(src);
    // A6R2 order: dual, sub, row_max_en, group_max_en, quant_pre_rnd, clip_relu_pre, ...
    pto_copy_matrix_cc_to_ub(
        dstAddr, srcData, validCol, validRow, dstStride, srcStride, dualDstCtl, subBlockId, rowMaxEn, groupMaxEn,
        false /* quant_pre_rnd */, 0 /* clip_relu_pre */, unitFlagCtrl, quantPre, static_cast<uint8_t>(reluMode),
        channelSplitEnable, enableNz2Nd, 0, 0, false, false, 0, false, false, false, false, false, enableNz2Dn);
}

template <
    typename DstTileData, typename SrcTileData, typename GMaxTileData, typename RMaxTileData, AccToVecMode mode,
    QuantMode_t quantPre, ReluPreMode reluMode, STPhase Phase, bool absEn, bool rowMaxEn, bool groupMaxEn,
    bool rowmaxCompareEn, bool rowmaxOutput, uint8_t groupNum>
PTO_INTERNAL void TMovCcToUb(
    DstTileData& dst, GMaxTileData& gMax, RMaxTileData& rMax, SrcTileData& src, uint16_t validRow, uint16_t validCol)
{
    TMovCcToUb<
        DstTileData, SrcTileData, GMaxTileData, RMaxTileData, mode, quantPre, reluMode, Phase, absEn, rowMaxEn,
        groupMaxEn, rowmaxCompareEn, rowmaxOutput, groupNum>(
        dst.data(), gMax.data(), rMax.data(), src.data(), validRow, validCol);
}

template <typename TConfig, typename DstTileData, typename SideTile, typename SrcTileData>
PTO_INTERNAL void TMOV_IMPL(DstTileData& dst, SideTile& sideTile, SrcTileData& src, MaxTrackSideTag<2>)
{
    CheckMaxTrackTMOV<TConfig, DstTileData, SrcTileData>();
    constexpr QuantMode_t quantPre = GetCastPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    static_assert(TConfig::QuantPre == quantPre, "Fix: MaxTrack non-quant TMOV QuantPre must match src/dst dtype.");
    static_assert(TConfig::groupmax_en != TConfig::rowmax_en, "Fix: two-output TMOV needs exactly one sideband.");
    static_assert(
        !TConfig::rowmax_en || TConfig::rowmax_output, "Fix: rowmax-only two-output TMOV requires rowmax_output.");
    TMovCcToUb<
        DstTileData, SrcTileData, SideTile, SideTile, (AccToVecMode) static_cast<uint8_t>(TConfig::SubBlockId),
        quantPre, TConfig::ReluMode, TConfig::Phase, TConfig::abs_en, TConfig::rowmax_en, TConfig::groupmax_en,
        TConfig::rowmax_compare_en, TConfig::rowmax_output, TConfig::group_num>(
        dst, sideTile, sideTile, src, src.GetValidRow(), src.GetValidCol());
}

template <typename TConfig, typename DstTileData, typename SideTile, typename SrcTileData>
PTO_INTERNAL void TMOV_IMPL(
    DstTileData& dst, SideTile& sideTile, SrcTileData& src, uint64_t preQuantScalar, MaxTrackSideTag<2>)
{
    CheckMaxTrackTMOV<TConfig, DstTileData, SrcTileData>();
    constexpr QuantMode_t quantPre = GetScalarPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    static_assert(TConfig::QuantPre == quantPre, "Fix: MaxTrack scalar-quant TMOV QuantPre must match src/dst dtype.");
    static_assert(TConfig::groupmax_en != TConfig::rowmax_en, "Fix: two-output TMOV needs exactly one sideband.");
    static_assert(
        !TConfig::rowmax_en || TConfig::rowmax_output, "Fix: rowmax-only two-output TMOV requires rowmax_output.");
    set_quant_pre(preQuantScalar);
    TMovCcToUb<
        DstTileData, SrcTileData, SideTile, SideTile, (AccToVecMode) static_cast<uint8_t>(TConfig::SubBlockId),
        quantPre, TConfig::ReluMode, TConfig::Phase, TConfig::abs_en, TConfig::rowmax_en, TConfig::groupmax_en,
        TConfig::rowmax_compare_en, TConfig::rowmax_output, TConfig::group_num>(
        dst, sideTile, sideTile, src, src.GetValidRow(), src.GetValidCol());
}

template <typename TConfig, typename DstTileData, typename SideTile, typename SrcTileData, typename FpTileData>
PTO_INTERNAL void TMOV_IMPL(DstTileData& dst, SideTile& sideTile, SrcTileData& src, FpTileData& fp, MaxTrackSideTag<2>)
{
    CheckMaxTrackTMOV<TConfig, DstTileData, SrcTileData>();
    constexpr QuantMode_t quantPre = GetVectorPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    static_assert(TConfig::QuantPre == quantPre, "Fix: MaxTrack tensor-quant TMOV QuantPre must match src/dst dtype.");
    static_assert(TConfig::groupmax_en != TConfig::rowmax_en, "Fix: two-output TMOV needs exactly one sideband.");
    static_assert(
        !TConfig::rowmax_en || TConfig::rowmax_output, "Fix: rowmax-only two-output TMOV requires rowmax_output.");
    static_assert(FpTileData::Loc == TileType::Scaling, "Fix: MaxTrack tensor-quant fp must be Scaling.");
    SetFPC<FpTileData>(fp.data());
    TMovCcToUb<
        DstTileData, SrcTileData, SideTile, SideTile, (AccToVecMode) static_cast<uint8_t>(TConfig::SubBlockId),
        quantPre, TConfig::ReluMode, TConfig::Phase, TConfig::abs_en, TConfig::rowmax_en, TConfig::groupmax_en,
        TConfig::rowmax_compare_en, TConfig::rowmax_output, TConfig::group_num>(
        dst, sideTile, sideTile, src, src.GetValidRow(), src.GetValidCol());
}

// Three-output form: dst + gMax + rMax. TConfig decides which sidebands are
// actually enabled. In the two-output form above, SideTile is passed as the
// disabled-side placeholder required by TMovCcToUb; its address is ignored by
// hardware because the corresponding enable bit is false.
template <typename TConfig, typename DstTileData, typename GMaxTile, typename RMaxTile, typename SrcTileData>
PTO_INTERNAL void TMOV_IMPL(
    DstTileData& dst, GMaxTile& gMaxTile, RMaxTile& rMaxTile, SrcTileData& src, MaxTrackSideTag<3>)
{
    CheckMaxTrackTMOV<TConfig, DstTileData, SrcTileData>();
    constexpr QuantMode_t quantPre = GetCastPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    static_assert(TConfig::QuantPre == quantPre, "Fix: MaxTrack non-quant TMOV QuantPre must match src/dst dtype.");
    static_assert(TConfig::groupmax_en && TConfig::rowmax_en, "Fix: three-output TMOV needs gMax and rMax.");
    TMovCcToUb<
        DstTileData, SrcTileData, GMaxTile, RMaxTile, (AccToVecMode) static_cast<uint8_t>(TConfig::SubBlockId),
        quantPre, TConfig::ReluMode, TConfig::Phase, TConfig::abs_en, TConfig::rowmax_en, TConfig::groupmax_en,
        TConfig::rowmax_compare_en, TConfig::rowmax_output, TConfig::group_num>(
        dst, gMaxTile, rMaxTile, src, src.GetValidRow(), src.GetValidCol());
}

template <typename TConfig, typename DstTileData, typename GMaxTile, typename RMaxTile, typename SrcTileData>
PTO_INTERNAL void TMOV_IMPL(
    DstTileData& dst, GMaxTile& gMaxTile, RMaxTile& rMaxTile, SrcTileData& src, uint64_t preQuantScalar,
    MaxTrackSideTag<3>)
{
    CheckMaxTrackTMOV<TConfig, DstTileData, SrcTileData>();
    constexpr QuantMode_t quantPre = GetScalarPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    static_assert(TConfig::QuantPre == quantPre, "Fix: MaxTrack scalar-quant TMOV QuantPre must match src/dst dtype.");
    static_assert(TConfig::groupmax_en && TConfig::rowmax_en, "Fix: three-output TMOV needs gMax and rMax.");
    set_quant_pre(preQuantScalar);
    TMovCcToUb<
        DstTileData, SrcTileData, GMaxTile, RMaxTile, (AccToVecMode) static_cast<uint8_t>(TConfig::SubBlockId),
        quantPre, TConfig::ReluMode, TConfig::Phase, TConfig::abs_en, TConfig::rowmax_en, TConfig::groupmax_en,
        TConfig::rowmax_compare_en, TConfig::rowmax_output, TConfig::group_num>(
        dst, gMaxTile, rMaxTile, src, src.GetValidRow(), src.GetValidCol());
}

template <
    typename TConfig, typename DstTileData, typename GMaxTile, typename RMaxTile, typename SrcTileData,
    typename FpTileData>
PTO_INTERNAL void TMOV_IMPL(
    DstTileData& dst, GMaxTile& gMaxTile, RMaxTile& rMaxTile, SrcTileData& src, FpTileData& fp, MaxTrackSideTag<3>)
{
    CheckMaxTrackTMOV<TConfig, DstTileData, SrcTileData>();
    constexpr QuantMode_t quantPre = GetVectorPreQuantMode<typename SrcTileData::DType, typename DstTileData::DType>();
    static_assert(TConfig::QuantPre == quantPre, "Fix: MaxTrack tensor-quant TMOV QuantPre must match src/dst dtype.");
    static_assert(TConfig::groupmax_en && TConfig::rowmax_en, "Fix: three-output TMOV needs gMax and rMax.");
    static_assert(FpTileData::Loc == TileType::Scaling, "Fix: MaxTrack tensor-quant fp must be Scaling.");
    SetFPC<FpTileData>(fp.data());
    TMovCcToUb<
        DstTileData, SrcTileData, GMaxTile, RMaxTile, (AccToVecMode) static_cast<uint8_t>(TConfig::SubBlockId),
        quantPre, TConfig::ReluMode, TConfig::Phase, TConfig::abs_en, TConfig::rowmax_en, TConfig::groupmax_en,
        TConfig::rowmax_compare_en, TConfig::rowmax_output, TConfig::group_num>(
        dst, gMaxTile, rMaxTile, src, src.GetValidRow(), src.GetValidCol());
}

} // namespace pto

#endif // PTO_NPU_A6R2_TMOV_HPP
