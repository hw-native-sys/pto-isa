/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/pto-inst.hpp>
#include <pto/common/pto_tile.hpp>
#include <pto/common/constants.hpp>

using namespace pto;

constexpr uint16_t BLOCK_CUBE_M_N = 16;
constexpr uint16_t BLOCK_ALIGN_BYTE = 32;

template <typename T>
AICORE constexpr inline T CeilAlign(T num_1, T num_2)
{
    if (num_2 == 0) {
        return 0;
    }
    return (num_1 + num_2 - 1) / num_2 * num_2;
}

template <typename T>
using CType = typename std::conditional<std::is_same<T, int8_t>::value, int32_t, float>::type;

template <
    typename AType, typename BType, typename fbType, int M, int K, int N, int validM, int validK, int validN,
    AccPhase phase = AccPhase::Unspecified>
AICORE inline void RunMATMUL(__gm__ AType* src0, __gm__ BType* src1, __gm__ fbType* src2)
{
    using GlobalDataSrc0 = GlobalTensor<
        AType, pto::Shape<1, 1, 1, validM, validK>,
        pto::Stride<1 * validM * validK, 1 * validM * validK, validM * validK, validK, 1>>;
    using GlobalDataSrc1 = GlobalTensor<
        BType, pto::Shape<1, 1, 1, validK, validN>,
        pto::Stride<1 * validK * validN, 1 * validK * validN, validK * validN, validN, 1>>;
    GlobalDataSrc0 src0Global(src0);
    GlobalDataSrc1 src1Global(src1);

    using TileMatAData = Tile<TileType::Mat, AType, M, K, BLayout::ColMajor, validM, validK, SLayout::RowMajor, 512>;
    using TileMatBData = Tile<TileType::Mat, BType, K, N, BLayout::ColMajor, validK, validN, SLayout::RowMajor, 512>;
    TileMatAData aMatTile;
    TileMatBData bMatTile;
    TASSIGN(aMatTile, 0x20000);
    TASSIGN(bMatTile, 0x10000);

    using LeftTile = TileLeft<AType, M, K, validM, validK>;
    using RightTile = TileRight<BType, K, N, validK, validN>;
    using AccTile = TileAcc<CType<AType>, M, N, validM, validN>;
    LeftTile aTile;
    RightTile bTile;
    AccTile cTile;
    TASSIGN(aTile, 0x0);
    TASSIGN(bTile, 0x0);
    TASSIGN(cTile, 0x0);
#if defined(__DAV_CUBE__)
    /*************************************TLOAD****************************************/
    TLOAD(aMatTile, src0Global);
    TLOAD(bMatTile, src1Global);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
#endif

    /**********************************TMOV && TEXTRACT**********************************/
    TMOV(aTile, aMatTile);
    TMOV(bTile, bMatTile);

#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
#endif

    /**********************************TMATMUL**********************************/
    if constexpr (phase == AccPhase::Unspecified) {
        TMATMUL(cTile, aTile, bTile);
    } else {
        TMATMUL<phase>(cTile, aTile, bTile);
    }

#ifndef __PTO_AUTO__
    if constexpr (phase == AccPhase::Unspecified) {
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    }
#endif
#endif
}

template <typename AType, typename BType, typename fbType, int M, int K, int N, int validM, int validK, int validN>
AICORE inline void RunMATMUL_NZUNALIGN(__gm__ AType* src0, __gm__ BType* src1, __gm__ fbType* src2)
{
    using GlobalDataSrc0 =
        GlobalTensor<AType, pto::Shape<1, 1, 1, M, K>, pto::Stride<1 * M * K, 1 * M * K, M * K, K, 1>>;
    using GlobalDataSrc1 =
        GlobalTensor<BType, pto::Shape<1, 1, 1, K, N>, pto::Stride<1 * K * N, 1 * K * N, K * N, N, 1>>;
    GlobalDataSrc0 src0Global(src0);
    GlobalDataSrc1 src1Global(src1);

    using TileMatAData = Tile<TileType::Mat, AType, M, K, BLayout::ColMajor, M, K, SLayout::RowMajor, 512>;
    using TileMatBData = Tile<TileType::Mat, BType, K, N, BLayout::ColMajor, K, N, SLayout::RowMajor, 512>;
    TileMatAData aMatTile;
    TileMatBData bMatTile;
    TASSIGN(aMatTile, 0x20000);
    TASSIGN(bMatTile, 0x10000);

    using LeftTile = TileLeft<AType, M, K, M, K>;
    using RightTile = TileRight<BType, K, N, K, N>;
    using AccTile = TileAcc<CType<AType>, M, N, validM, validN>;
    LeftTile aTile;
    RightTile bTile;
    AccTile cTile;
    TASSIGN(aTile, 0x0);
    TASSIGN(bTile, 0x0);
    TASSIGN(cTile, 0x0);
#if defined(__DAV_CUBE__)
    /*************************************TLOAD****************************************/
    TLOAD(aMatTile, src0Global);
    TLOAD(bMatTile, src1Global);

#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
#endif

    /**********************************TMOV && TEXTRACT**********************************/
    TMOV(aTile, aMatTile);
    TMOV(bTile, bMatTile);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
#endif
    /**********************************TMATMUL**********************************/
    TMATMUL(cTile, aTile, bTile);

#ifndef __PTO_AUTO__
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
#endif
#endif
}

template <
    typename OutType, typename SrcTileData, typename GMaxTileData, typename RMaxTileData, int validM, int validN,
    Layout layoutType = Layout::ND, int sfractalSize = 512, bool rowMaxOnly = false>
AICORE inline void RunTSTORE(
    __gm__ OutType* out, __gm__ OutType* outGMax, __gm__ OutType* outRMax, GMaxTileData& srcGMaxTile,
    RMaxTileData& srcRMaxTile, SrcTileData& srcTile)
{
    if constexpr (layoutType == Layout::ND) {
        using GlobalDataOut = GlobalTensor<
            OutType, pto::Shape<1, 1, 1, validM, validN>,
            pto::Stride<1 * validM * validN, 1 * validM * validN, validM * validN, validN, 1>>;
        GlobalDataOut dstGlobal(out);
        TSTORE(dstGlobal, srcTile);

        using GlobalDataGMax = GlobalTensor<
            OutType, pto::Shape<1, 1, 1, validM, GMaxTileData::ValidCol>,
            pto::Stride<
                1 * validM * GMaxTileData::ValidCol, 1 * validM * GMaxTileData::ValidCol,
                validM * GMaxTileData::ValidCol, GMaxTileData::ValidCol, 1>,
            layoutType>;
        using GlobalDataRMax =
            GlobalTensor<OutType, pto::Shape<1, 1, 1, 1, validM>, pto::Stride<validM, validM, validM, validM, 1>>;
        GlobalDataRMax dstRMaxGlobal(outRMax);
        TSTORE(dstRMaxGlobal, srcRMaxTile);
        if constexpr (!rowMaxOnly) {
            GlobalDataGMax dstGMaxGlobal(outGMax);
            TSTORE(dstGMaxGlobal, srcGMaxTile);
        }
    } else if constexpr (layoutType == Layout::DN) {
        using GlobalDataOut = GlobalTensor<
            OutType, pto::Shape<1, 1, 1, validM, validN>,
            pto::Stride<1 * validM * validN, 1 * validM * validN, validM * validN, 1, validM>, layoutType>;
        GlobalDataOut dstGlobal(out);
        TSTORE(dstGlobal, srcTile);

        using GlobalDataGMax = GlobalTensor<
            OutType, pto::Shape<1, 1, 1, validM, GMaxTileData::ValidCol>,
            pto::Stride<
                1 * validM * GMaxTileData::ValidCol, 1 * validM * GMaxTileData::ValidCol,
                validM * GMaxTileData::ValidCol, 1, validM>,
            layoutType>;
        using GlobalDataRMax =
            GlobalTensor<OutType, pto::Shape<1, 1, 1, 1, validM>, pto::Stride<validM, validM, validM, validM, 1>>;
        GlobalDataRMax dstRMaxGlobal(outRMax);
        TSTORE(dstRMaxGlobal, srcRMaxTile);
        if constexpr (!rowMaxOnly) {
            GlobalDataGMax dstGMaxGlobal(outGMax);
            TSTORE(dstGMaxGlobal, srcGMaxTile);
        }
    }
}

template <Layout layoutType>
AICORE inline constexpr BLayout GetTileBLayout()
{
    if constexpr (layoutType == Layout::DN) {
        return BLayout::ColMajor;
    } else {
        return BLayout::RowMajor;
    }
}

template <Layout layoutType>
AICORE inline constexpr SLayout GetTileSLayout()
{
    if constexpr (layoutType == Layout::NZ) {
        return SLayout::RowMajor;
    } else {
        return SLayout::NoneBox;
    }
}

template <typename OutType>
AICORE inline constexpr int Align32Elems(int value)
{
    return CeilAlign<int>(value, BLOCK_BYTE_SIZE / sizeof(OutType));
}

template <
    typename OutType, typename AType, typename BType, int validM, int validK, int validN, int row, int col,
    bool isNZUnalign = false, bool isRelu = false, Layout layoutType = Layout::ND, int sfractalSize = 512,
    STPhase phase = STPhase::Unspecified, AccPhase accPhase = AccPhase::Unspecified, bool rowMaxOnly = false>
__global__ AICORE void RunTMOV(
    __gm__ OutType* out, __gm__ OutType* outGMax, __gm__ OutType* outRMax, __gm__ AType* src0, __gm__ BType* src1)
{
    static_assert(
        layoutType == Layout::ND || layoutType == Layout::DN, "MaxTrack TMOV testcase only supports NZ2ND / NZ2DN.");
    static_assert(phase == STPhase::Unspecified, "MaxTrack TMOV testcase only supports STPhase::Unspecified.");
    constexpr int blockAlign = std::is_same_v<AType, int8_t> ? 32 : 16;
    constexpr int M = CeilAlign<int>(validM, blockAlign);
    constexpr int N = CeilAlign<int>(validN, blockAlign);
    constexpr int K = CeilAlign<int>(validK, blockAlign);
    if constexpr (!isNZUnalign) {
        RunMATMUL<AType, BType, OutType, M, K, N, validM, validK, validN, accPhase>(src0, src1, nullptr);
    } else {
        RunMATMUL_NZUNALIGN<AType, BType, OutType, M, K, N, validM, validK, validN>(src0, src1, nullptr);
    }
    using AccTile = TileAcc<CType<AType>, M, N, validM, N>; // fixpipe N need multiples of 16
    AccTile cTile;
    TASSIGN(cTile, 0x0);
    constexpr uint8_t kGroupNum = 8;
    constexpr int GMaxLogicalCols = CeilAlign<int>(validN, kGroupNum) / kGroupNum;
    constexpr int GMaxRows = layoutType == Layout::ND ? validM : Align32Elems<OutType>(M);
    constexpr int GMaxCols = layoutType == Layout::ND ? Align32Elems<OutType>(GMaxLogicalCols) : GMaxLogicalCols;
    using GMaxTile =
        Tile<TileType::Vec, OutType, GMaxRows, GMaxCols, GetTileBLayout<layoutType>(), validM, GMaxLogicalCols>;
    constexpr int RMaxCols = Align32Elems<OutType>(validM);
    using RMaxTile = Tile<TileType::Vec, OutType, 1, RMaxCols, BLayout::RowMajor, 1, validM>;
    GMaxTile gMaxTile;
    RMaxTile rMaxTile;
    TASSIGN(gMaxTile, 0x20000);
    TASSIGN(rMaxTile, 0x24000);

    using SrcAccType = CType<AType>;
    constexpr QuantMode_t quantPre = GetCastPreQuantMode<SrcAccType, OutType>();
    constexpr LayoutMode_t layoutMode = layoutType == Layout::ND ? LayoutMode_t::NZ2ND : LayoutMode_t::NZ2DN;
    using MaxTrackCfgInit = MaxTrack<false, true, true, false, true, kGroupNum>;
    using MaxTrackCfgOnlyRowMax = MaxTrack<false, false, true, false, true, kGroupNum>;
    using MaxTrackCfg = std::conditional_t<rowMaxOnly, MaxTrackCfgOnlyRowMax, MaxTrackCfgInit>;

    uint8_t syncId = 0;
    using DstTileData = std::conditional_t<
        isNZUnalign,
        Tile<
            TileType::Vec, OutType, row, col, GetTileBLayout<layoutType>(), row, col, GetTileSLayout<layoutType>(),
            sfractalSize>,
        Tile<
            TileType::Vec, OutType, row, col, GetTileBLayout<layoutType>(), validM, validN,
            GetTileSLayout<layoutType>(), sfractalSize>>;
    DstTileData dstTileData;
    TASSIGN(dstTileData, 0x0);

#if defined(__DAV_CUBE__)
    if constexpr (isRelu) {
        if constexpr (phase == STPhase::Unspecified) {
            using FixpipeConfigWithRelu = FixpipeParams<
                layoutMode, quantPre, ReluPreMode::NormalRelu, phase, 0, AtomicType::AtomicNone,
                ClipReluMode_t::NOCLIP_RELU, false, MaxTrackCfg>;
            if constexpr (rowMaxOnly) {
                TMOV<FixpipeConfigWithRelu>(dstTileData, rMaxTile, cTile);
            } else {
                TMOV<FixpipeConfigWithRelu>(dstTileData, gMaxTile, rMaxTile, cTile);
            }
        }
    } else {
        if constexpr (phase == STPhase::Unspecified) {
            using FixpipeConfigNoRelu = FixpipeParams<
                layoutMode, quantPre, ReluPreMode::NoRelu, phase, 0, AtomicType::AtomicNone,
                ClipReluMode_t::NOCLIP_RELU, false, MaxTrackCfg>;
            if constexpr (rowMaxOnly) {
                TMOV<FixpipeConfigNoRelu>(dstTileData, rMaxTile, cTile);
            } else {
                TMOV<FixpipeConfigNoRelu>(dstTileData, gMaxTile, rMaxTile, cTile);
            }
        }
    }

#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID0);
#endif
    set_intra_block(PIPE_FIX, syncId);
#endif
#if defined(__DAV_VEC__)
    wait_intra_block(PIPE_MTE3, syncId);
    RunTSTORE<OutType, DstTileData, GMaxTile, RMaxTile, validM, validN, layoutType, sfractalSize, rowMaxOnly>(
        out, outGMax, outRMax, gMaxTile, rMaxTile, dstTileData);
#endif
}

template <
    typename OutType, typename AType, typename BType, typename fbType, int validM, int validK, int validN, int row,
    int col, bool isNZUnalign = false, bool isRelu = false, Layout layoutType = Layout::ND, int sfractalSize = 512,
    STPhase phase = STPhase::Unspecified, AccPhase accPhase = AccPhase::Unspecified>
__global__ AICORE void RunTMOVFBQuant(
    __gm__ OutType* out, __gm__ OutType* outGMax, __gm__ OutType* outRMax, __gm__ AType* src0, __gm__ BType* src1,
    __gm__ fbType* src2)
{
    static_assert(
        layoutType == Layout::ND || layoutType == Layout::DN, "MaxTrack TMOV testcase only supports NZ2ND / NZ2DN.");
    static_assert(phase == STPhase::Unspecified, "MaxTrack TMOV testcase only supports STPhase::Unspecified.");
    constexpr int blockAlign = std::is_same_v<AType, int8_t> ? 32 : 16;
    constexpr int M = CeilAlign<int>(validM, blockAlign);
    constexpr int N = CeilAlign<int>(validN, blockAlign);
    constexpr int K = CeilAlign<int>(validK, blockAlign);
    if constexpr (!isNZUnalign) {
        RunMATMUL<AType, BType, fbType, M, K, N, validM, validK, validN, accPhase>(src0, src1, src2);
    } else {
        RunMATMUL_NZUNALIGN<AType, BType, fbType, M, K, N, validM, validK, validN>(src0, src1, src2);
    }

#if defined(__DAV_CUBE__)
    static_assert(
        phase != STPhase::Partial, "STPhase::Partial is not wired into this testcase path; use Unspecified or Final.");
    using TileMatFbData = Tile<TileType::Mat, fbType, 1, N, BLayout::RowMajor, 1, validN, SLayout::NoneBox>;
    TileMatFbData fbMatTile;
    TASSIGN(fbMatTile, 0x0);
    if (src2 != nullptr) {
        using GlobalDataSrc2 = GlobalTensor<
            fbType, pto::Shape<1, 1, 1, 1, validN>, pto::Stride<1 * validN, 1 * validN, 1 * validN, validN, 1>>;
        GlobalDataSrc2 src2Global(src2);
        TLOAD(fbMatTile, src2Global);
    }

#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID0);
#endif

#endif

    using AccTile = TileAcc<CType<AType>, M, N, validM, N>; // fixpipe N need multiples of 16
    AccTile cTile;
    TASSIGN(cTile, 0x0);
    constexpr uint8_t kGroupNum = 8;
    constexpr int GMaxLogicalCols = CeilAlign<int>(validN, kGroupNum) / kGroupNum;
    constexpr int GMaxRows = layoutType == Layout::ND ? validM : Align32Elems<OutType>(validM);
    constexpr int GMaxCols = layoutType == Layout::ND ? Align32Elems<OutType>(GMaxLogicalCols) : GMaxLogicalCols;
    using GMaxTile =
        Tile<TileType::Vec, OutType, GMaxRows, GMaxCols, GetTileBLayout<layoutType>(), validM, GMaxLogicalCols>;
    constexpr int RMaxCols = Align32Elems<OutType>(validM);
    using RMaxTile = Tile<TileType::Vec, OutType, 1, RMaxCols, BLayout::RowMajor, 1, validM>;
    GMaxTile gMaxTile;
    RMaxTile rMaxTile;
    TASSIGN(gMaxTile, 0x20000);
    TASSIGN(rMaxTile, 0x24000);
    using SrcAccType = CType<AType>;
    constexpr QuantMode_t quantPre = GetVectorPreQuantMode<SrcAccType, OutType>();
    constexpr LayoutMode_t layoutMode = layoutType == Layout::ND ? LayoutMode_t::NZ2ND : LayoutMode_t::NZ2DN;
    using MaxTrackCfg = MaxTrack<false, true, true, false, true, kGroupNum>;
    uint8_t syncId = 0;

    using FbTile = Tile<TileType::Scaling, fbType, 1, N, BLayout::RowMajor, 1, validN, SLayout::NoneBox>;
    FbTile fbTile;
    TASSIGN(fbTile, 0x0);
    using DstTileData = std::conditional_t<
        isNZUnalign,
        Tile<
            TileType::Vec, OutType, row, col, GetTileBLayout<layoutType>(), row, col, GetTileSLayout<layoutType>(),
            sfractalSize>,
        Tile<
            TileType::Vec, OutType, row, col, GetTileBLayout<layoutType>(), validM, validN,
            GetTileSLayout<layoutType>(), sfractalSize>>;
    DstTileData dstTileData;
    TASSIGN(dstTileData, 0x0);

#if defined(__DAV_CUBE__)
    TMOV(fbTile, fbMatTile);

    if constexpr (isRelu) {
        using FixpipeConfig = FixpipeParams<
            layoutMode, quantPre, ReluPreMode::NormalRelu, phase, 0, AtomicType::AtomicNone,
            ClipReluMode_t::NOCLIP_RELU, false, MaxTrackCfg>;
        TMOV<FixpipeConfig>(dstTileData, gMaxTile, rMaxTile, cTile, fbTile);
    } else {
        using FixpipeConfig = FixpipeParams<
            layoutMode, quantPre, ReluPreMode::NoRelu, phase, 0, AtomicType::AtomicNone, ClipReluMode_t::NOCLIP_RELU,
            false, MaxTrackCfg>;
        TMOV<FixpipeConfig>(dstTileData, gMaxTile, rMaxTile, cTile, fbTile);
    }

#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID0);
#endif
    set_intra_block(PIPE_FIX, syncId);
#endif
#if defined(__DAV_VEC__)
    wait_intra_block(PIPE_MTE3, syncId);
    RunTSTORE<OutType, DstTileData, GMaxTile, RMaxTile, validM, validN, layoutType, sfractalSize>(
        out, outGMax, outRMax, gMaxTile, rMaxTile, dstTileData);
#endif
}

template <
    typename OutType, typename AType, typename BType, int validM, int validK, int validN, int row, int col,
    bool isNZUnalign = false, bool isRelu = false, Layout layoutType = Layout::ND, int sfractalSize = 512,
    STPhase phase = STPhase::Unspecified, AccPhase accPhase = AccPhase::Unspecified>
__global__ AICORE void RunTMOVSCQuant(
    __gm__ OutType* out, __gm__ OutType* outGMax, __gm__ OutType* outRMax, __gm__ AType* src0, __gm__ BType* src1,
    float scalar)
{
    static_assert(
        layoutType == Layout::ND || layoutType == Layout::DN, "MaxTrack TMOV testcase only supports NZ2ND / NZ2DN.");
    static_assert(phase == STPhase::Unspecified, "MaxTrack TMOV testcase only supports STPhase::Unspecified.");
    constexpr int blockAlign = std::is_same_v<AType, int8_t> ? 32 : 16;
    constexpr int M = CeilAlign<int>(validM, blockAlign);
    constexpr int N = CeilAlign<int>(validN, blockAlign);
    constexpr int K = CeilAlign<int>(validK, blockAlign);
    if constexpr (!isNZUnalign) {
        RunMATMUL<AType, BType, OutType, M, K, N, validM, validK, validN, accPhase>(src0, src1, nullptr);
    } else {
        RunMATMUL_NZUNALIGN<AType, BType, OutType, M, K, N, validM, validK, validN>(src0, src1, nullptr);
    }
    using AccTile = TileAcc<CType<AType>, M, N, validM, N>; // fixpipe N need multiples of 16
    AccTile cTile;
    TASSIGN(cTile, 0x0);
    constexpr uint8_t kGroupNum = 8;
    constexpr int GMaxLogicalCols = CeilAlign<int>(validN, kGroupNum) / kGroupNum;
    constexpr int GMaxCols = CeilAlign<int>(GMaxLogicalCols, BLOCK_BYTE_SIZE / sizeof(OutType));
    using GMaxTile = Tile<TileType::Vec, OutType, M, GMaxCols, GetTileBLayout<layoutType>(), M, GMaxLogicalCols>;
    constexpr int RMaxCols = CeilAlign<int>(M, BLOCK_BYTE_SIZE / sizeof(OutType));
    using RMaxTile = Tile<TileType::Vec, OutType, 1, RMaxCols, BLayout::RowMajor, 1, RMaxCols>;
    GMaxTile gMaxTile;
    RMaxTile rMaxTile;
    TASSIGN(gMaxTile, 0x20000);
    TASSIGN(rMaxTile, 0x24000);
    using SrcAccType = CType<AType>;
    constexpr QuantMode_t quantPre = GetScalarPreQuantMode<SrcAccType, OutType>();
    constexpr LayoutMode_t layoutMode = layoutType == Layout::ND ? LayoutMode_t::NZ2ND : LayoutMode_t::NZ2DN;
    using MaxTrackCfg = MaxTrack<false, true, true, false, true, kGroupNum>;
    uint8_t syncId = 0;
    using DstTileData = std::conditional_t<
        isNZUnalign,
        Tile<
            TileType::Vec, OutType, row, col, GetTileBLayout<layoutType>(), row, col, GetTileSLayout<layoutType>(),
            sfractalSize>,
        Tile<
            TileType::Vec, OutType, row, col, GetTileBLayout<layoutType>(), validM, validN,
            GetTileSLayout<layoutType>(), sfractalSize>>;
    DstTileData dstTileData;
    TASSIGN(dstTileData, 0x0);

#if defined(__DAV_CUBE__)
    uint64_t preScalar = static_cast<uint64_t>(*reinterpret_cast<int32_t*>(&scalar));
    if (sizeof(OutType) == 1) {
        constexpr bool sign = std::is_same_v<typename DstTileData::DType, int8_t>;
        preScalar = (preScalar & ~(static_cast<uint64_t>(1) << 46)) | (static_cast<uint64_t>(sign) << 46);
    }
    if constexpr (isRelu) {
        using FixpipeConfig = FixpipeParams<
            layoutMode, quantPre, ReluPreMode::NormalRelu, phase, 0, AtomicType::AtomicNone,
            ClipReluMode_t::NOCLIP_RELU, false, MaxTrackCfg>;
        TMOV<FixpipeConfig>(dstTileData, gMaxTile, rMaxTile, cTile, preScalar);
    } else {
        using FixpipeConfig = FixpipeParams<
            layoutMode, quantPre, ReluPreMode::NoRelu, phase, 0, AtomicType::AtomicNone, ClipReluMode_t::NOCLIP_RELU,
            false, MaxTrackCfg>;
        TMOV<FixpipeConfig>(dstTileData, gMaxTile, rMaxTile, cTile, preScalar);
    }

#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID0);
#endif
    set_intra_block(PIPE_FIX, syncId);
#endif
#if defined(__DAV_VEC__)
    wait_intra_block(PIPE_MTE3, syncId);
    RunTSTORE<OutType, DstTileData, GMaxTile, RMaxTile, validM, validN, layoutType, sfractalSize>(
        out, outGMax, outRMax, gMaxTile, rMaxTile, dstTileData);
#endif
}

template <int32_t tilingKey>
void LaunchTMOVAcc2VecNZ2ND(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream)
{
    if constexpr (tilingKey == 1) {
        RunTMOV<float, half, half, 60, 127, 120, 64, 128, false, true><<<1, 0, stream>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<float*>(outGMax), reinterpret_cast<float*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1));
    } else if constexpr (tilingKey == 2) {
        RunTMOV<half, half, half, 110, 100, 80, 112, 80, false, true><<<1, 0, stream>>>(
            reinterpret_cast<half*>(out), reinterpret_cast<half*>(outGMax), reinterpret_cast<half*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1));
    } else if constexpr (tilingKey == 3) {
        RunTMOV<bfloat16_t, half, half, 6, 7, 8, 32, 32, false, false><<<1, 0, stream>>>(
            reinterpret_cast<bfloat16_t*>(out), reinterpret_cast<bfloat16_t*>(outGMax),
            reinterpret_cast<bfloat16_t*>(outRMax), reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1));
    }
}

template void LaunchTMOVAcc2VecNZ2ND<1>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecNZ2ND<2>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecNZ2ND<3>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecRowMaxOnlyNZ2ND(uint8_t* out, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream)
{
    if constexpr (tilingKey == 1) {
        RunTMOV<
            float, half, half, 60, 127, 120, 64, 128, false, true, Layout::ND, 512, STPhase::Unspecified,
            AccPhase::Unspecified, true><<<1, 0, stream>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<float*>(0), reinterpret_cast<float*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1));
    } else if constexpr (tilingKey == 2) {
        RunTMOV<
            half, half, half, 110, 100, 80, 112, 80, false, true, Layout::ND, 512, STPhase::Unspecified,
            AccPhase::Unspecified, true><<<1, 0, stream>>>(
            reinterpret_cast<half*>(out), reinterpret_cast<half*>(0), reinterpret_cast<half*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1));
    } else if constexpr (tilingKey == 3) {
        RunTMOV<
            bfloat16_t, half, half, 6, 7, 8, 32, 32, false, false, Layout::ND, 512, STPhase::Unspecified,
            AccPhase::Unspecified, true><<<1, 0, stream>>>(
            reinterpret_cast<bfloat16_t*>(out), reinterpret_cast<bfloat16_t*>(0),
            reinterpret_cast<bfloat16_t*>(outRMax), reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1));
    }
}

template void LaunchTMOVAcc2VecRowMaxOnlyNZ2ND<1>(
    uint8_t* out, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecRowMaxOnlyNZ2ND<2>(
    uint8_t* out, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecRowMaxOnlyNZ2ND<3>(
    uint8_t* out, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecFBQuantNZ2ND(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, uint8_t* src2, void* stream)
{
    if constexpr (tilingKey == 1) {
        RunTMOVFBQuant<float, half, half, uint64_t, 60, 127, 120, 64, 128, false, true><<<1, 0, stream>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<float*>(outGMax), reinterpret_cast<float*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1), reinterpret_cast<uint64_t*>(src2));
    } else if constexpr (tilingKey == 2) {
        RunTMOVFBQuant<half, half, half, uint64_t, 110, 100, 80, 112, 80, false, true><<<1, 0, stream>>>(
            reinterpret_cast<half*>(out), reinterpret_cast<half*>(outGMax), reinterpret_cast<half*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1), reinterpret_cast<uint64_t*>(src2));
    } else if constexpr (tilingKey == 3) {
        RunTMOVFBQuant<bfloat16_t, half, half, uint64_t, 6, 7, 8, 32, 32, false, true><<<1, 0, stream>>>(
            reinterpret_cast<bfloat16_t*>(out), reinterpret_cast<bfloat16_t*>(outGMax),
            reinterpret_cast<bfloat16_t*>(outRMax), reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1),
            reinterpret_cast<uint64_t*>(src2));
    }
}

template void LaunchTMOVAcc2VecFBQuantNZ2ND<1>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, uint8_t* src2, void* stream);
template void LaunchTMOVAcc2VecFBQuantNZ2ND<2>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, uint8_t* src2, void* stream);
template void LaunchTMOVAcc2VecFBQuantNZ2ND<3>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, uint8_t* src2, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecSCQuantNZ2ND(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream)
{
    if constexpr (tilingKey == 1) {
        RunTMOVSCQuant<float, half, half, 60, 127, 120, 64, 128, false, true><<<1, 0, stream>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<float*>(outGMax), reinterpret_cast<float*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1), 2);
    } else if constexpr (tilingKey == 2) {
        RunTMOVSCQuant<half, half, half, 110, 100, 80, 112, 80, false, true><<<1, 0, stream>>>(
            reinterpret_cast<half*>(out), reinterpret_cast<half*>(outGMax), reinterpret_cast<half*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1), 2);
    } else if constexpr (tilingKey == 3) {
        RunTMOVSCQuant<bfloat16_t, half, half, 6, 7, 8, 32, 32, false, true><<<1, 0, stream>>>(
            reinterpret_cast<bfloat16_t*>(out), reinterpret_cast<bfloat16_t*>(outGMax),
            reinterpret_cast<bfloat16_t*>(outRMax), reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1), 2);
    }
}

template void LaunchTMOVAcc2VecSCQuantNZ2ND<1>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecSCQuantNZ2ND<2>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecSCQuantNZ2ND<3>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecNZ2DN(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream)
{
    if constexpr (tilingKey == 1) {
        RunTMOV<float, float, float, 8, 7, 6, 32, 32, false, false, Layout::DN><<<1, 0, stream>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<float*>(outGMax), reinterpret_cast<float*>(outRMax),
            reinterpret_cast<float*>(src0), reinterpret_cast<float*>(src1));
    } else if constexpr (tilingKey == 2) {
        RunTMOV<half, half, half, 112, 48, 95, 112, 96, false, false, Layout::DN><<<1, 0, stream>>>(
            reinterpret_cast<half*>(out), reinterpret_cast<half*>(outGMax), reinterpret_cast<half*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1));
    } else if constexpr (tilingKey == 3) {
        RunTMOV<bfloat16_t, half, half, 48, 31, 31, 64, 32, false, true, Layout::DN><<<1, 0, stream>>>(
            reinterpret_cast<bfloat16_t*>(out), reinterpret_cast<bfloat16_t*>(outGMax),
            reinterpret_cast<bfloat16_t*>(outRMax), reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1));
    }
}

template void LaunchTMOVAcc2VecNZ2DN<1>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecNZ2DN<2>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecNZ2DN<3>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecRowMaxOnlyNZ2DN(uint8_t* out, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream)
{
    if constexpr (tilingKey == 1) {
        RunTMOV<
            float, float, float, 8, 7, 6, 32, 32, false, false, Layout::DN, 512, STPhase::Unspecified,
            AccPhase::Unspecified, true><<<1, 0, stream>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<float*>(0), reinterpret_cast<float*>(outRMax),
            reinterpret_cast<float*>(src0), reinterpret_cast<float*>(src1));
    } else if constexpr (tilingKey == 2) {
        RunTMOV<
            half, half, half, 112, 48, 95, 112, 96, false, false, Layout::DN, 512, STPhase::Unspecified,
            AccPhase::Unspecified, true><<<1, 0, stream>>>(
            reinterpret_cast<half*>(out), reinterpret_cast<half*>(0), reinterpret_cast<half*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1));
    } else if constexpr (tilingKey == 3) {
        RunTMOV<
            bfloat16_t, half, half, 48, 31, 31, 64, 32, false, true, Layout::DN, 512, STPhase::Unspecified,
            AccPhase::Unspecified, true><<<1, 0, stream>>>(
            reinterpret_cast<bfloat16_t*>(out), reinterpret_cast<bfloat16_t*>(0),
            reinterpret_cast<bfloat16_t*>(outRMax), reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1));
    }
}

template void LaunchTMOVAcc2VecRowMaxOnlyNZ2DN<1>(
    uint8_t* out, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecRowMaxOnlyNZ2DN<2>(
    uint8_t* out, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecRowMaxOnlyNZ2DN<3>(
    uint8_t* out, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecFBQuantNZ2DN(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, uint8_t* src2, void* stream)
{
    if constexpr (tilingKey == 1) {
        RunTMOVFBQuant<float, float, float, uint64_t, 8, 7, 6, 32, 32, false, false, Layout::DN><<<1, 0, stream>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<float*>(outGMax), reinterpret_cast<float*>(outRMax),
            reinterpret_cast<float*>(src0), reinterpret_cast<float*>(src1), reinterpret_cast<uint64_t*>(src2));
    } else if constexpr (tilingKey == 2) {
        RunTMOVFBQuant<half, half, half, uint64_t, 112, 48, 95, 112, 96, false, false, Layout::DN><<<1, 0, stream>>>(
            reinterpret_cast<half*>(out), reinterpret_cast<half*>(outGMax), reinterpret_cast<half*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1), reinterpret_cast<uint64_t*>(src2));
    } else if constexpr (tilingKey == 3) {
        RunTMOVFBQuant<bfloat16_t, half, half, uint64_t, 48, 31, 31, 64, 32, false, true, Layout::DN><<<1, 0, stream>>>(
            reinterpret_cast<bfloat16_t*>(out), reinterpret_cast<bfloat16_t*>(outGMax),
            reinterpret_cast<bfloat16_t*>(outRMax), reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1),
            reinterpret_cast<uint64_t*>(src2));
    }
}

template void LaunchTMOVAcc2VecFBQuantNZ2DN<1>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, uint8_t* src2, void* stream);
template void LaunchTMOVAcc2VecFBQuantNZ2DN<2>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, uint8_t* src2, void* stream);
template void LaunchTMOVAcc2VecFBQuantNZ2DN<3>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, uint8_t* src2, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecSCQuantNZ2DN(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream)
{
    if constexpr (tilingKey == 1) {
        RunTMOVSCQuant<float, float, float, 8, 7, 6, 32, 32, false, false, Layout::DN><<<1, 0, stream>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<float*>(outGMax), reinterpret_cast<float*>(outRMax),
            reinterpret_cast<float*>(src0), reinterpret_cast<float*>(src1), 2);
    } else if constexpr (tilingKey == 2) {
        RunTMOVSCQuant<half, half, half, 112, 48, 95, 112, 96, false, false, Layout::DN><<<1, 0, stream>>>(
            reinterpret_cast<half*>(out), reinterpret_cast<half*>(outGMax), reinterpret_cast<half*>(outRMax),
            reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1), 2);
    } else if constexpr (tilingKey == 3) {
        RunTMOVSCQuant<bfloat16_t, half, half, 48, 31, 31, 64, 32, false, true, Layout::DN><<<1, 0, stream>>>(
            reinterpret_cast<bfloat16_t*>(out), reinterpret_cast<bfloat16_t*>(outGMax),
            reinterpret_cast<bfloat16_t*>(outRMax), reinterpret_cast<half*>(src0), reinterpret_cast<half*>(src1), 2);
    }
}

template void LaunchTMOVAcc2VecSCQuantNZ2DN<1>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecSCQuantNZ2DN<2>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
template void LaunchTMOVAcc2VecSCQuantNZ2DN<3>(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);
