/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_NPU_A6R2_TQUANT_HPP
#define PTO_NPU_A6R2_TQUANT_HPP

#include <type_traits>

#include <pto/common/constants.hpp>
#include <pto/common/fixpipe.hpp>
#include <pto/common/type.hpp>
#include <pto/npu/a6/TQuant.hpp>

namespace pto {

// A6R2 MaxTrack TQUANT: the group max (stage-1 abs + group-max) is provided by
// the FIXP unit itself and popped via TPOP(pipe, vecTile, gMaxTile), so this
// overload skips AbsReduceMax and runs only stages 2-3 (exponent/scaling
// extraction from the group max, then scale + cast to FP8) on the popped
// source tile.
//
// Reached through the pto_instr.hpp wrapper
//   TQUANT<grp_axis, mx_alg, MxMaxSource::FixpGMax>(dst, src, exp, max, scaling)
// where `max` is the popped GMaxTile (an input, not scratch). The 3rd explicit
// template argument keeps this overload out of overload resolution for every
// existing TQUANT call site.
//
// Contract with the producer (TPUSH MaxTrack + TPOP):
//   - group size 32 (MX); GMaxTile storage Cols must equal
//     MaxTrackGMaxStorageCols<T>(srcTile Cols / 32) — the 32-B-padded FIXP
//     gMax row stride (pad lanes are zero).
//   - GMaxTile Rows == srcTile Rows; dtypes match (both are the fixpipe
//     consumer dtype: float / half / bfloat16_t).
//   - grp_axis == 1 (ND): the popped vec tile is a RowMajor NZ2ND tile.
//
// Stage-2/3 reuse the A6 strided helpers (ExtractB8ExponentAndScaling_2D_Strided /
// CalcQuantizedFP8Values_2D_Strided):
//   - maxRowGroupStride  = GMaxTile::Cols (padded FIXP stride; 32-B rows)
//   - exp row stride     = derived from the exp tile (see below); MUST be a
//     multiple of 32 bytes — stage 2 stores each row's exponents with one
//     32-B-aligned packed VST (RV_VST dist:PK_B16), so a packed (Cols/32)
//     stride trips "not aligned to 32 bytes" on the sim/board.
//   - scaling row stride = derived from the scaling tile; MUST be a multiple
//     of 32 bytes for the same reason (scaling rows are stored per src row).
// Exp / scaling tile shapes (both accept 2D [srcRows, stride] or flat
// [1, srcRows * stride]; a flat tile's stride is Cols / srcRows):
//   - stride >= srcCols / 32 groups
//   - exp stride (uint8) % 32 == 0; scaling stride * sizeof(T) % 32 == 0
//   - stride lanes beyond srcCols / 32 are never written by stage 2 nor read
//     by stage 3, so their contents are don't-care scratch.
template <
    int grp_axis, MxQuantAlg mx_alg, MxMaxSource maxSrc, typename TileDataOut, typename TileDataSrc,
    typename TileDataExp, typename TileDataMax, typename TileDataScaling>
PTO_INTERNAL void TQUANT_IMPL(
    TileDataOut& dst, TileDataSrc& src, TileDataExp* exp, TileDataMax* max, TileDataScaling* scaling)
{
    static_assert(maxSrc == MxMaxSource::FixpGMax, "Fix: this TQUANT_IMPL is the A6R2 MaxTrack (FixpGMax) path.");
    static_assert(grp_axis == 1, "Fix: the A6R2 MaxTrack TQUANT supports ND (grp_axis == 1) only.");
    constexpr bool isFp8 = (mx_alg == MxQuantAlg::OcpMxFp8E4M3 || mx_alg == MxQuantAlg::NvMxFp8E4M3);
    static_assert(isFp8, "Fix: the A6R2 MaxTrack TQUANT supports MXFP8 (E4M3) only for now.");

    using T = typename TileDataSrc::DType;
    using OutT = typename TileDataOut::DType;
    constexpr QuantScaleAlg scale_alg = (mx_alg == MxQuantAlg::NvMxFp8E4M3) ? QuantScaleAlg::NV : QuantScaleAlg::OCP;
    CheckTQuantMxTypes<QuantType::MXFP8, T, OutT>();
    static_assert(IsMaxTrackDType<T>, "Fix: MaxTrack TQUANT src has to be float / half / bfloat16_t.");
    static_assert(
        std::is_same<typename TileDataMax::DType, T>::value, "Fix: MaxTrack TQUANT gMax and src DType must match.");
    static_assert(
        std::is_same<typename TileDataExp::DType, uint8_t>::value, "Fix: MaxTrack TQUANT exp tile has to be uint8.");
    static_assert(TileDataSrc::isRowMajor, "Fix: MaxTrack TQUANT src has to be RowMajor (NZ2ND popTile).");
    static_assert((TileDataSrc::Cols % 32) == 0, "Fix: MaxTrack TQUANT src Cols must be a multiple of 32 (MX).");
    static_assert(TileDataMax::isRowMajor, "Fix: MaxTrack TQUANT gMax tile has to be RowMajor.");
    static_assert(
        TileDataMax::Cols == MaxTrackGMaxStorageCols<T>(TileDataSrc::Cols / 32),
        "Fix: MaxTrack TQUANT gMax storage Cols must equal the 32B-padded src Cols/32 "
        "(MaxTrackGMaxStorageCols; group size 32).");
    static_assert(TileDataMax::Rows == TileDataSrc::Rows, "Fix: MaxTrack TQUANT gMax Rows must equal src Rows.");
    static_assert(
        (TileDataOut::Rows == 1) || (TileDataOut::RowStride == TileDataSrc::Cols),
        "Fix: MaxTrack TQUANT dst row stride must equal src Cols (or use a 1-row flat dst).");
    constexpr int srcGroupsPerRow = TileDataSrc::Cols / 32;

    // Row stride (elements) between consecutive src rows inside the exp /
    // scaling scratch. 2D tiles carry it in Cols; flat 1-row tiles pack the
    // rows back to back, so the stride is Cols / srcRows.
    constexpr int expStride = (TileDataExp::Rows > 1) ? TileDataExp::Cols : (TileDataExp::Cols / TileDataSrc::Rows);
    constexpr int scalingStride =
        (TileDataScaling::Rows > 1) ? TileDataScaling::Cols : (TileDataScaling::Cols / TileDataSrc::Rows);
    if constexpr (TileDataExp::Rows > 1) {
        static_assert(TileDataExp::Rows == TileDataSrc::Rows, "Fix: MaxTrack TQUANT 2D exp Rows must equal src Rows.");
    } else {
        static_assert(
            (TileDataExp::Cols % TileDataSrc::Rows) == 0,
            "Fix: MaxTrack TQUANT flat exp Cols must be srcRows * row-stride.");
    }
    if constexpr (TileDataScaling::Rows > 1) {
        static_assert(
            TileDataScaling::Rows == TileDataSrc::Rows, "Fix: MaxTrack TQUANT 2D scaling Rows must equal src Rows.");
    } else {
        static_assert(
            (TileDataScaling::Cols % TileDataSrc::Rows) == 0,
            "Fix: MaxTrack TQUANT flat scaling Cols must be srcRows * row-stride.");
    }
    static_assert(expStride >= srcGroupsPerRow, "Fix: MaxTrack TQUANT exp row stride must hold Cols/32 exponents.");
    static_assert(
        (expStride % 32) == 0, "Fix: MaxTrack TQUANT exp row stride (bytes) must be a multiple of 32 "
                               "(stage-2 exp row store is a 32-B-aligned VST).");
    static_assert(
        scalingStride >= srcGroupsPerRow, "Fix: MaxTrack TQUANT scaling row stride must hold Cols/32 scales.");
    static_assert(
        ((scalingStride * static_cast<int>(sizeof(T))) % 32) == 0,
        "Fix: MaxTrack TQUANT scaling row stride (bytes) must be a multiple of 32 "
        "(stage-2 scaling row store is a 32-B-aligned VST).");

    const unsigned validRows = src.GetValidRow();
    const unsigned validCols = src.GetValidCol();
    // The producer's group_num and valid shape must line up with the popped
    // gMax (group size 32); mismatch means TPUSH/TPOP used a different
    // MaxTrack config than this TQUANT expects.
    PTO_ASSERT(
        (max->GetValidRow() == validRows) && (max->GetValidCol() == (unsigned)(validCols / 32)),
        "Fix: MaxTrack TQUANT gMax valid shape must be [srcValidRow, srcValidCol/32] (group size 32).");

    __ubuf__ T* srcPtr = src.data();
    __ubuf__ T* maxPtr = max->data();
    __ubuf__ uint8_t* expPtr = exp->data();
    __ubuf__ T* scalingPtr = scaling->data();
    __ubuf__ uint8_t* dstPtr = reinterpret_cast<__ubuf__ uint8_t*>(dst.data());

    const unsigned srcCols = static_cast<unsigned>(TileDataSrc::Cols);
    const unsigned maxRowGroupStride = static_cast<unsigned>(TileDataMax::Cols);
    const unsigned scalingRowGroupStride = static_cast<unsigned>(scalingStride);
    const unsigned expColStride = static_cast<unsigned>(expStride);

    set_ctrl(static_cast<uint64_t>(1) << 50);
    __VEC_SCOPE__
    {
        // Zero the pad columns of the popped tile so pad groups quantize to
        // zero (their gMax slots are zero); TSTORE trims them via the GM shape.
        ZeroPadSourceTile<T, TileDataSrc::Cols>(srcPtr, validRows, validCols);
        mem_bar(VST_VLD);

        ExtractB8ExponentAndScaling_2D_Strided<scale_alg, T>(
            maxPtr, expPtr, scalingPtr, validRows, srcCols, maxRowGroupStride, expColStride, scalingRowGroupStride);
        mem_bar(VST_VLD);
        CalcQuantizedFP8Values_2D_Strided<T>(srcPtr, scalingPtr, dstPtr, validRows, srcCols, scalingRowGroupStride);
    }
}

} // namespace pto
#endif // PTO_NPU_A6R2_TQUANT_HPP
