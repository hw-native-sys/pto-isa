/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include <iostream>
#include "acl/acl.h"
#include "tgather_common.h"

#include "../int64_gather_scatter_guard_kernel.h"

using namespace std;
using namespace pto;

template <MaskPattern maskPattern>
constexpr int GetHostTimesByMask()
{
    if constexpr (maskPattern == MaskPattern::P1111) {
        return 1;
    } else if constexpr (maskPattern == MaskPattern::P1010 || maskPattern == MaskPattern::P0101) {
        return 2;
    } else {
        return 4;
    }
}

template <
    typename Tsrc0, typename Tsrc1, int kGRows0_, int kGCols0_, int kGRows1_, int kGCols1_, int kTRows_, int kTCols_>
__global__ AICORE void runTGather(__gm__ Tsrc0 __out__* out, __gm__ Tsrc0 __in__* src0, __gm__ Tsrc1 __in__* src1)
{
    using DynShapeDim5_src0 = pto::Shape<1, 1, 1, kGRows0_, kGCols0_>;
    using DynStridDim5_src0 = pto::Stride<1, 1, 1, kGCols0_, 1>;
    using GlobalData_src0 = GlobalTensor<Tsrc0, DynShapeDim5_src0, DynStridDim5_src0>;
    using DynShapeDim5_src1 = pto::Shape<1, 1, 1, kGRows1_, kGCols1_>;
    using DynStridDim5_src1 = pto::Stride<1, 1, 1, kGCols1_, 1>;
    using GlobalData_src1 = GlobalTensor<Tsrc1, DynShapeDim5_src1, DynStridDim5_src1>;
    using DynShapeDim5_dst = pto::Shape<1, 1, 1, kGRows1_, kGCols1_>;
    using DynStridDim5_dst = pto::Stride<1, 1, 1, kGCols1_, 1>;
    using GlobalData_dst = GlobalTensor<Tsrc0, DynShapeDim5_dst, DynStridDim5_dst>;

    constexpr int src0_row = kGRows0_;
    constexpr int src0_col = kGCols0_;
    constexpr int src1_row = kGRows1_;
    constexpr int src1_col = kGCols1_;
    constexpr int dst_row = kGRows1_;
    constexpr int dst_col = kGCols1_;

    using TileData_src0 = Tile<TileType::Vec, Tsrc0, kGRows0_, kGCols0_, BLayout::RowMajor, -1, -1>;
    using TileData_src1 = Tile<TileType::Vec, Tsrc1, kGRows1_, kGCols1_, BLayout::RowMajor, -1, -1>;
    using TileData_dst = Tile<TileType::Vec, Tsrc0, kGRows1_, kGCols1_, BLayout::RowMajor, -1, -1>;
    using TileData_tmp = Tile<TileType::Vec, Tsrc1, kGRows1_, kGCols1_, BLayout::RowMajor, -1, -1>;
    TileData_src0 src0Tile(src0_row, src0_col);
    TileData_src1 src1Tile(src1_row, src1_col);
    TileData_dst dstTile(dst_row, dst_col);
    TileData_tmp tmpTile(src1_row, src1_col);

    TASSIGN(src0Tile, 0x0);
    TASSIGN(src1Tile, 0x0 + src0_row * src0_col * sizeof(Tsrc0));
    TASSIGN(dstTile, 0x0 + src0_row * src0_col * sizeof(Tsrc0) + src1_row * src1_col * sizeof(Tsrc1));
    TASSIGN(tmpTile, 0x0 + src0_row * src0_col * sizeof(Tsrc0) + src1_row * src1_col * (sizeof(Tsrc1) + sizeof(Tsrc0)));

    GlobalData_src0 src0Global(src0);
    GlobalData_src1 src1Global(src1);
    GlobalData_dst dstGlobal(out);

    TLOAD(src0Tile, src0Global);
    TLOAD(src1Tile, src1Global);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif
    TGATHER(dstTile, src0Tile, src1Tile, tmpTile);
#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <
    typename src0T, typename src1T, typename dstT, uint32_t SRCROW, uint32_t SRCCOL, uint32_t DSTROW, uint32_t DSTCOL,
    bool isF8E4M3 = false, bool isF8E5M2 = false>
void launchTGATHER_demo(src0T* src0, src1T* src1, dstT* out, void* stream)
{
    cout << "launch TGATHER index start!" << endl;
    if constexpr (isF8E4M3) {
        runTGather<float8_e4m3_t, src1T, SRCROW, SRCCOL, DSTROW, DSTCOL, SRCROW, SRCCOL>
            <<<1, nullptr, stream>>>((float8_e4m3_t*)(out), (float8_e4m3_t*)(src0), src1);
    } else if constexpr (isF8E5M2) {
        runTGather<float8_e5m2_t, src1T, SRCROW, SRCCOL, DSTROW, DSTCOL, SRCROW, SRCCOL>
            <<<1, nullptr, stream>>>((float8_e5m2_t*)(out), (float8_e5m2_t*)(src0), src1);
    } else {
        runTGather<src0T, src1T, SRCROW, SRCCOL, DSTROW, DSTCOL, SRCROW, SRCCOL>
            <<<1, nullptr, stream>>>(out, src0, src1);
    }
    cout << "launch TGATHER index end!" << endl;
}

template void launchTGATHER_demo<float, int32_t, float, 32, 1024, 16, 64>(
    float* src0, int32_t* src1, float* out, void* stream);
template void launchTGATHER_demo<int32_t, int32_t, int32_t, 32, 512, 16, 256>(
    int32_t* src0, int32_t* src1, int32_t* out, void* stream);
template void launchTGATHER_demo<int16_t, int16_t, int16_t, 16, 1024, 16, 128>(
    int16_t* src0, int16_t* src1, int16_t* out, void* stream);
template void launchTGATHER_demo<int16_t, int16_t, int16_t, 32, 256, 32, 64>(
    int16_t* src0, int16_t* src1, int16_t* out, void* stream);
template void launchTGATHER_demo<int8_t, int16_t, int8_t, 16, 128, 16, 64, true, false>(
    int8_t* src0, int16_t* src1, int8_t* out, void* stream);
template void launchTGATHER_demo<int8_t, int16_t, int8_t, 16, 128, 16, 64, false, true>(
    int8_t* src0, int16_t* src1, int8_t* out, void* stream);
template void launchTGATHER_demo<int8_t, uint16_t, int8_t, 16, 128, 16, 64>(
    int8_t* src0, uint16_t* src1, int8_t* out, void* stream);
template void launchTGATHER_demo<uint8_t, uint16_t, uint8_t, 16, 128, 16, 64>(
    uint8_t* src0, uint16_t* src1, uint8_t* out, void* stream);
template void launchTGATHER_demo<int64_t, uint32_t, int64_t, 4, 16, 4, 16>(
    int64_t* src0, uint32_t* src1, int64_t* out, void* stream);
template void launchTGATHER_demo<uint64_t, uint32_t, uint64_t, 4, 16, 4, 16>(
    uint64_t* src0, uint32_t* src1, uint64_t* out, void* stream);
template void launchTGATHER_demo<int64_t, uint32_t, int64_t, 4, 72, 4, 72>(
    int64_t* src0, uint32_t* src1, int64_t* out, void* stream);
template void launchTGATHER_demo<uint64_t, uint32_t, uint64_t, 4, 72, 4, 72>(
    uint64_t* src0, uint32_t* src1, uint64_t* out, void* stream);

template <typename srcT, typename dstT, int kGRows_, int kGCols_, int kTRows_, int kTCols_, MaskPattern maskPattern>
__global__ AICORE void runTGATHER(__gm__ dstT __out__* out, __gm__ srcT __in__* src)
{
    using DynShapeDim5 = pto::Shape<1, 1, 1, kGRows_, kGCols_>;
    using DynStridDim5 = pto::Stride<1, 1, 1, kGCols_, 1>;
    using SrcGlobalData = GlobalTensor<srcT, DynShapeDim5, DynStridDim5>;
    using DstGlobalData = GlobalTensor<dstT, DynShapeDim5, DynStridDim5>;
    using TileData = Tile<TileType::Vec, srcT, (kTRows_ + 5), (kTCols_ + 32), BLayout::RowMajor, -1, -1>;
    using DstTileData = Tile<TileType::Vec, dstT, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>;
    TileData srcTile(kTRows_, kTCols_);
    DstTileData dstTile(kTRows_, kTCols_);
    TASSIGN(srcTile, 0x0);
    TASSIGN(dstTile, 0x0 + (kTRows_ + 5) * (kTCols_ + 32) * sizeof(dstT));

    SrcGlobalData srcGlobal(src);
    DstGlobalData dstGlobal(out);

    TLOAD(srcTile, srcGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif
    TGATHER<DstTileData, TileData, maskPattern>(dstTile, srcTile);
#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
#endif
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename T, int cols, MaskPattern maskPattern>
__global__ AICORE void runTGATHERWideInt64(__gm__ T __out__* out, __gm__ T __in__* src)
{
    constexpr int tileRows = 1;
    constexpr int tileCols = 64;
    constexpr int dstTileCols = tileCols / GetTimesByMask<maskPattern>();
    constexpr int dstCols = cols / GetTimesByMask<maskPattern>();

    using DynShapeDim5 = Shape<1, 1, 1, -1, -1>;
    using DynStrideDim5 = pto::Stride<1, 1, 1, -1, -1>;
    using SrcGlobal = GlobalTensor<T, DynShapeDim5, DynStrideDim5>;
    using DstGlobal = GlobalTensor<T, DynShapeDim5, DynStrideDim5>;
    using SrcTile = Tile<TileType::Vec, T, tileRows, tileCols, BLayout::RowMajor, -1, -1>;
    using DstTile = Tile<TileType::Vec, T, tileRows, dstTileCols, BLayout::RowMajor, -1, -1>;

    for (int col = 0; col < cols; col += tileCols) {
        int validCols = (col + tileCols <= cols) ? tileCols : (cols - col);
        int validDstCols = validCols / GetTimesByMask<maskPattern>();
        SrcGlobal srcGlobal(src + col, DynShapeDim5(tileRows, validCols), DynStrideDim5(cols, 1));
        DstGlobal dstGlobal(
            out + col / GetTimesByMask<maskPattern>(), DynShapeDim5(tileRows, validDstCols), DynStrideDim5(dstCols, 1));
        SrcTile srcTile(tileRows, validCols);
        DstTile dstTile(tileRows, validDstCols);
        TASSIGN(srcTile, 0x0);
        TASSIGN(dstTile, 0x4000);

        TLOAD(srcTile, srcGlobal);
#ifndef __PTO_AUTO__
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif
        TGATHER<DstTile, SrcTile, maskPattern>(dstTile, srcTile);
#ifndef __PTO_AUTO__
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#endif
        TSTORE(dstGlobal, dstTile);
        pipe_barrier(PIPE_ALL);
    }
}

template <typename srcT, typename dstT, int kGRows_, int kGCols_, int kTRows_, int kTCols_, MaskPattern maskPattern>
void LaunchTGATHER(dstT* out, srcT* src, void* stream)
{
    constexpr int wideTileCols = 64;
    constexpr int maskTimes = GetHostTimesByMask<maskPattern>();
    constexpr int safeMaskTimes = (maskTimes == 0) ? 1 : maskTimes;
    if constexpr (std::is_same_v<srcT, uint16_t>) {
        runTGATHER<half, half, kGRows_, kGCols_, kTRows_, kTCols_, maskPattern>
            <<<1, nullptr, stream>>>(reinterpret_cast<half*>(out), reinterpret_cast<half*>(src));
    } else if constexpr (
        (std::is_same_v<srcT, int64_t> || std::is_same_v<srcT, uint64_t>) && kGRows_ == 1 && kTRows_ == 1 &&
        kGCols_ == kTCols_ && kGCols_ > wideTileCols && maskTimes > 0 && kGCols_ % safeMaskTimes == 0) {
        runTGATHERWideInt64<srcT, kGCols_, maskPattern><<<1, nullptr, stream>>>(out, src);
    } else {
        runTGATHER<srcT, dstT, kGRows_, kGCols_, kTRows_, kTCols_, maskPattern><<<1, nullptr, stream>>>(out, src);
    }
}

// Mask-pattern gather for fp8 device types (float8_e4m3_t / float8_e5m2_t / hifloat8_t), which are
// 1-byte like int8_t/uint8_t. The host test passes raw byte buffers and the launcher reinterpret-casts
// them to the fp8 device type. Only A5 mask-pattern gather supports fp8 (see TGatherCheck).
template <int ROW, int COL, MaskPattern maskPattern>
void LaunchTGATHERFp8E4M3(uint8_t* out, uint8_t* src, void* stream)
{
    runTGATHER<float8_e4m3_t, float8_e4m3_t, ROW, COL, ROW, COL, maskPattern>
        <<<1, nullptr, stream>>>((float8_e4m3_t*)(out), (float8_e4m3_t*)(src));
}
template <int ROW, int COL, MaskPattern maskPattern>
void LaunchTGATHERFp8E5M2(uint8_t* out, uint8_t* src, void* stream)
{
    runTGATHER<float8_e5m2_t, float8_e5m2_t, ROW, COL, ROW, COL, maskPattern>
        <<<1, nullptr, stream>>>((float8_e5m2_t*)(out), (float8_e5m2_t*)(src));
}
template <int ROW, int COL, MaskPattern maskPattern>
void LaunchTGATHERFp8HiF8(uint8_t* out, uint8_t* src, void* stream)
{
    runTGATHER<hifloat8_t, hifloat8_t, ROW, COL, ROW, COL, maskPattern>
        <<<1, nullptr, stream>>>((hifloat8_t*)(out), (hifloat8_t*)(src));
}

template <typename T, int staticRows, int staticCols, int validRows, int validCols, MaskPattern maskPattern>
__global__ AICORE void runTGATHERDynamic(__gm__ T* out, __gm__ T* src)
{
    constexpr int outputCols = validCols / GetTimesByMask<maskPattern>();
    constexpr int outputElements = validRows * outputCols;
    constexpr int staticOutputCols = (outputElements + 3) / 4 * 4;
    using SrcGlobal = GlobalTensor<T, pto::Shape<1, 1, 1, validRows, validCols>, pto::Stride<1, 1, 1, validCols, 1>>;
    using DstGlobal = GlobalTensor<T, pto::Shape<1, 1, 1, 1, outputElements>, pto::Stride<1, 1, 1, outputElements, 1>>;
    using SrcTile = Tile<TileType::Vec, T, staticRows, staticCols, BLayout::RowMajor, -1, -1>;
    using DstTile = Tile<TileType::Vec, T, staticRows, staticCols, BLayout::RowMajor, -1, -1>;
    using StoreTile = Tile<TileType::Vec, T, 1, staticOutputCols, BLayout::RowMajor, -1, -1>;
    SrcTile srcTile(validRows, validCols);
    DstTile dstTile(validRows, outputCols);
    StoreTile storeTile(1, outputElements);
    TASSIGN(srcTile, 0x0);
    TASSIGN(dstTile, 0x10000);
    TASSIGN(storeTile, 0x10000);
    SrcGlobal srcGlobal(src);
    DstGlobal dstGlobal(out);
    TLOAD(srcTile, srcGlobal);
    pipe_barrier(PIPE_ALL);
    TGATHER<DstTile, SrcTile, maskPattern>(dstTile, srcTile);
#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(dstGlobal, storeTile);
}

template <typename T, int staticRows, int staticCols, int validRows, int validCols, MaskPattern maskPattern>
void LaunchTGATHERDynamic(T* out, T* src, void* stream)
{
    runTGATHERDynamic<T, staticRows, staticCols, validRows, validCols, maskPattern><<<1, nullptr, stream>>>(out, src);
}

template void
LaunchTGATHER<int8_t, int8_t, HALF_P0101_ROW, HALF_P0101_COL, HALF_P0101_ROW, HALF_P0101_COL, MaskPattern::P0101>(
    int8_t* out, int8_t* src, void* stream);

template void
LaunchTGATHER<uint8_t, uint8_t, HALF_P1010_ROW, HALF_P1010_COL, HALF_P1010_ROW, HALF_P1010_COL, MaskPattern::P1010>(
    uint8_t* out, uint8_t* src, void* stream);

template void
LaunchTGATHER<int8_t, int8_t, HALF_P0001_ROW, HALF_P0001_COL, HALF_P0001_ROW, HALF_P0001_COL, MaskPattern::P0001>(
    int8_t* out, int8_t* src, void* stream);

template void
LaunchTGATHER<uint8_t, uint8_t, HALF_P0010_ROW, HALF_P0010_COL, HALF_P0010_ROW, HALF_P0010_COL, MaskPattern::P0010>(
    uint8_t* out, uint8_t* src, void* stream);

template void
LaunchTGATHER<int8_t, int8_t, HALF_P0100_ROW, HALF_P0100_COL, HALF_P0100_ROW, HALF_P0100_COL, MaskPattern::P0100>(
    int8_t* out, int8_t* src, void* stream);

template void
LaunchTGATHER<uint8_t, uint8_t, HALF_P1000_ROW, HALF_P1000_COL, HALF_P1000_ROW, HALF_P1000_COL, MaskPattern::P1000>(
    uint8_t* out, uint8_t* src, void* stream);

template void
LaunchTGATHER<int8_t, int8_t, HALF_P1111_ROW, HALF_P1111_COL, HALF_P1111_ROW, HALF_P1111_COL, MaskPattern::P1111>(
    int8_t* out, int8_t* src, void* stream);

template void
LaunchTGATHER<uint16_t, uint16_t, HALF_P0101_ROW, HALF_P0101_COL, HALF_P0101_ROW, HALF_P0101_COL, MaskPattern::P0101>(
    uint16_t* out, uint16_t* src, void* stream);

template void
LaunchTGATHER<uint16_t, uint16_t, HALF_P1010_ROW, HALF_P1010_COL, HALF_P1010_ROW, HALF_P1010_COL, MaskPattern::P1010>(
    uint16_t* out, uint16_t* src, void* stream);

template void
LaunchTGATHER<int16_t, int16_t, HALF_P0001_ROW, HALF_P0001_COL, HALF_P0001_ROW, HALF_P0001_COL, MaskPattern::P0001>(
    int16_t* out, int16_t* src, void* stream);

template void
LaunchTGATHER<int16_t, int16_t, HALF_P0010_ROW, HALF_P0010_COL, HALF_P0010_ROW, HALF_P0010_COL, MaskPattern::P0010>(
    int16_t* out, int16_t* src, void* stream);

template void LaunchTGATHER<
    uint32_t, uint32_t, FLOAT_P0100_ROW, FLOAT_P0100_COL, FLOAT_P0100_ROW, FLOAT_P0100_COL, MaskPattern::P0100>(
    uint32_t* out, uint32_t* src, void* stream);

template void
LaunchTGATHER<int32_t, int32_t, FLOAT_P1000_ROW, FLOAT_P1000_COL, FLOAT_P1000_ROW, FLOAT_P1000_COL, MaskPattern::P1000>(
    int32_t* out, int32_t* src, void* stream);

template void
LaunchTGATHER<int32_t, int32_t, FLOAT_P1111_ROW, FLOAT_P1111_COL, FLOAT_P1111_ROW, FLOAT_P1111_COL, MaskPattern::P1111>(
    int32_t* out, int32_t* src, void* stream);

template void LaunchTGATHER<int64_t, int64_t, 4, 16, 4, 16, MaskPattern::P1010>(
    int64_t* out, int64_t* src, void* stream);
template void LaunchTGATHER<uint64_t, uint64_t, 4, 16, 4, 16, MaskPattern::P0001>(
    uint64_t* out, uint64_t* src, void* stream);
template void LaunchTGATHER<int64_t, int64_t, 4, 72, 4, 72, MaskPattern::P1010>(
    int64_t* out, int64_t* src, void* stream);
template void LaunchTGATHER<uint64_t, uint64_t, 4, 144, 4, 144, MaskPattern::P0001>(
    uint64_t* out, uint64_t* src, void* stream);
template void LaunchTGATHER<int64_t, int64_t, 1, 16368, 1, 16368, MaskPattern::P1010>(
    int64_t* out, int64_t* src, void* stream);
template void LaunchTGATHER<uint64_t, uint64_t, 1, 16368, 1, 16368, MaskPattern::P1010>(
    uint64_t* out, uint64_t* src, void* stream);
template void LaunchTGATHERDynamic<int64_t, 4, 24, 3, 15, MaskPattern::P1010>(int64_t* out, int64_t* src, void* stream);
template void LaunchTGATHERDynamic<uint64_t, 4, 24, 3, 15, MaskPattern::P1010>(
    uint64_t* out, uint64_t* src, void* stream);

template void
LaunchTGATHER<half, half, HALF_P0101_ROW, HALF_P0101_COL, HALF_P0101_ROW, HALF_P0101_COL, MaskPattern::P0101>(
    half* out, half* src, void* stream);

template void
LaunchTGATHER<half, half, HALF_P1010_ROW, HALF_P1010_COL, HALF_P1010_ROW, HALF_P1010_COL, MaskPattern::P1010>(
    half* out, half* src, void* stream);

template void
LaunchTGATHER<half, half, HALF_P0001_ROW, HALF_P0001_COL, HALF_P0001_ROW, HALF_P0001_COL, MaskPattern::P0001>(
    half* out, half* src, void* stream);

template void
LaunchTGATHER<half, half, HALF_P0010_ROW, HALF_P0010_COL, HALF_P0010_ROW, HALF_P0010_COL, MaskPattern::P0010>(
    half* out, half* src, void* stream);

template void
LaunchTGATHER<half, half, HALF_P0100_ROW, HALF_P0100_COL, HALF_P0100_ROW, HALF_P0100_COL, MaskPattern::P0100>(
    half* out, half* src, void* stream);

template void
LaunchTGATHER<half, half, HALF_P1000_ROW, HALF_P1000_COL, HALF_P1000_ROW, HALF_P1000_COL, MaskPattern::P1000>(
    half* out, half* src, void* stream);

template void
LaunchTGATHER<half, half, HALF_P1111_ROW, HALF_P1111_COL, HALF_P1111_ROW, HALF_P1111_COL, MaskPattern::P1111>(
    half* out, half* src, void* stream);

template void
LaunchTGATHER<uint16_t, uint16_t, HALF_P0001_ROW, HALF_P0001_COL, HALF_P0001_ROW, HALF_P0001_COL, MaskPattern::P0001>(
    uint16_t* out, uint16_t* src, void* stream);

template void
LaunchTGATHER<uint16_t, uint16_t, HALF_P0010_ROW, HALF_P0010_COL, HALF_P0010_ROW, HALF_P0010_COL, MaskPattern::P0010>(
    uint16_t* out, uint16_t* src, void* stream);

template void
LaunchTGATHER<uint16_t, uint16_t, HALF_P0100_ROW, HALF_P0100_COL, HALF_P0100_ROW, HALF_P0100_COL, MaskPattern::P0100>(
    uint16_t* out, uint16_t* src, void* stream);

template void
LaunchTGATHER<uint16_t, uint16_t, HALF_P1000_ROW, HALF_P1000_COL, HALF_P1000_ROW, HALF_P1000_COL, MaskPattern::P1000>(
    uint16_t* out, uint16_t* src, void* stream);

template void
LaunchTGATHER<uint16_t, uint16_t, HALF_P1111_ROW, HALF_P1111_COL, HALF_P1111_ROW, HALF_P1111_COL, MaskPattern::P1111>(
    uint16_t* out, uint16_t* src, void* stream);

template void
LaunchTGATHER<float, float, FLOAT_P0101_ROW, FLOAT_P0101_COL, FLOAT_P0101_ROW, FLOAT_P0101_COL, MaskPattern::P0101>(
    float* out, float* src, void* stream);

template void
LaunchTGATHER<float, float, FLOAT_P1010_ROW, FLOAT_P1010_COL, FLOAT_P1010_ROW, FLOAT_P1010_COL, MaskPattern::P1010>(
    float* out, float* src, void* stream);

template void
LaunchTGATHER<float, float, FLOAT_P0001_ROW, FLOAT_P0001_COL, FLOAT_P0001_ROW, FLOAT_P0001_COL, MaskPattern::P0001>(
    float* out, float* src, void* stream);

template void
LaunchTGATHER<float, float, FLOAT_P0010_ROW, FLOAT_P0010_COL, FLOAT_P0010_ROW, FLOAT_P0010_COL, MaskPattern::P0010>(
    float* out, float* src, void* stream);

template void
LaunchTGATHER<float, float, FLOAT_P0100_ROW, FLOAT_P0100_COL, FLOAT_P0100_ROW, FLOAT_P0100_COL, MaskPattern::P0100>(
    float* out, float* src, void* stream);

template void
LaunchTGATHER<float, float, FLOAT_P1000_ROW, FLOAT_P1000_COL, FLOAT_P1000_ROW, FLOAT_P1000_COL, MaskPattern::P1000>(
    float* out, float* src, void* stream);

template void
LaunchTGATHER<float, float, FLOAT_P1111_ROW, FLOAT_P1111_COL, FLOAT_P1111_ROW, FLOAT_P1111_COL, MaskPattern::P1111>(
    float* out, float* src, void* stream);

template void
LaunchTGATHER<float, int32_t, FLOAT_P1010_ROW, FLOAT_P1010_COL, FLOAT_P1010_ROW, FLOAT_P1010_COL, MaskPattern::P1010>(
    int32_t* out, float* src, void* stream);

template <
    typename srcT, typename src1T, typename dstT, int kGRows_, int kGCols_, int kTRows_, int kTCols_, int K,
    CmpMode cmpMode>
__global__ AICORE void runTGATHER_CMP(__gm__ srcT* src, __gm__ src1T* src1, __gm__ dstT* out, uint32_t offset)
{
    using DynShapeDim5 = pto::Shape<1, 1, 1, kGRows_, kGCols_>;
    using DynStridDim5 = pto::Stride<1, 1, 1, kGCols_, 1>;
    using SrcGlobalData = GlobalTensor<srcT, DynShapeDim5, DynStridDim5>;
    using Src1GlobalData =
        GlobalTensor<src1T, pto::Shape<1, 1, 1, kGRows_, 1>, pto::Stride<1, 1, 1, kGCols_, 1>, Layout::DN>;
    using DstGlobalData = GlobalTensor<dstT, pto::Shape<1, 1, 1, kGRows_, K>, pto::Stride<1, 1, 1, K, 1>>;
    using TileData = Tile<TileType::Vec, srcT, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>;
    constexpr int k_row = (kTRows_ * sizeof(src1T)) < 32 ? (32 / sizeof(src1T)) : kTRows_;
    using TileData1 = Tile<TileType::Vec, src1T, k_row, 1, BLayout::ColMajor, -1, -1>;
    using DstTileData = Tile<TileType::Vec, dstT, kTRows_, K, BLayout::RowMajor, -1, -1>;
    TileData srcTile(kTRows_, kTCols_);
    TileData1 src1Tile(kTRows_, 1);
    DstTileData dstTile(kTRows_, K);
    size_t srcSize = kTRows_ * kTCols_ * sizeof(srcT);
    size_t src1Size = k_row * sizeof(src1T);
    size_t dstSize = kTRows_ * K * sizeof(dstT);
    TASSIGN(srcTile, 0x0);
    TASSIGN(src1Tile, srcSize);
    TASSIGN(dstTile, srcSize + src1Size);

    // for TCONCAT
    constexpr int concat_row = (kTRows_ * sizeof(srcT)) < 32 ? (32 / sizeof(srcT)) : kTRows_;
    using ConcatTileData = Tile<TileType::Vec, dstT, concat_row, 1, BLayout::ColMajor, -1, -1>;
    ConcatTileData concatTile(kTRows_, 1);
    TASSIGN(concatTile, 0x20000);

    SrcGlobalData srcGlobal(src);
    Src1GlobalData src1Global(src1);
    DstGlobalData dstGlobal(out);
    constexpr int cmpVCol = (kTCols_ + 7) / 8;
    constexpr int cmpCol = (cmpVCol + 31) / 32 * 32;
    using TmpTileData = Tile<TileType::Vec, uint8_t, kTRows_, cmpCol, BLayout::RowMajor, -1, -1>;
    TmpTileData tmpTile(kTRows_, cmpVCol);

    TLOAD(srcTile, srcGlobal);
    TLOAD(src1Tile, src1Global);
    TLOAD(dstTile, dstGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif
    TGATHER<DstTileData, TileData, TileData1, ConcatTileData, TmpTileData, cmpMode>(
        dstTile, srcTile, src1Tile, concatTile, tmpTile, offset);

#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
#endif
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

// kTypedHalfK: set for a typed (half-dtype) K tile; src1T is then an aclFloat16/uint16_t buffer
// holding half values and is reinterpreted as the kernel-side half type, which only this TU knows.
template <
    typename srcT, typename src1T, typename dstT, int kGRows_, int kGCols_, int kTRows_, int kTCols_, int K,
    CmpMode cmpMode, bool kTypedHalfK = false>
void LaunchTGATHER_CMP(srcT* src, src1T* src1, dstT* out, uint32_t offset, void* stream)
{
    if constexpr (std::is_same_v<srcT, aclFloat16>) {
        using KernelSrc1T = std::conditional_t<kTypedHalfK, half, src1T>;
        runTGATHER_CMP<half, KernelSrc1T, dstT, kGRows_, kGCols_, kTRows_, kTCols_, K, cmpMode>
            <<<1, nullptr, stream>>>((half*)(src), reinterpret_cast<KernelSrc1T*>(src1), out, offset);
    } else {
        runTGATHER_CMP<srcT, src1T, dstT, kGRows_, kGCols_, kTRows_, kTCols_, K, cmpMode>
            <<<1, nullptr, stream>>>(src, src1, out, offset);
    }
}

template void LaunchTGATHER_CMP<float, uint32_t, uint32_t, 16, 64, 16, 64, 32, CmpMode::GT>(
    float* src, uint32_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<uint32_t, uint32_t, uint32_t, 8, 128, 8, 128, 64, CmpMode::GT>(
    uint32_t* src, uint32_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<float, uint32_t, uint32_t, 4, 256, 4, 256, 64, CmpMode::EQ>(
    float* src, uint32_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<int16_t, uint16_t, uint32_t, 16, 128, 16, 128, 32, CmpMode::GT>(
    int16_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<int16_t, uint16_t, uint32_t, 4, 64, 4, 64, 32, CmpMode::EQ>(
    int16_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<aclFloat16, uint16_t, uint32_t, 2, 256, 2, 256, 32, CmpMode::GT>(
    aclFloat16* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<aclFloat16, uint16_t, uint32_t, 8, 128, 8, 128, 32, CmpMode::EQ>(
    aclFloat16* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<int8_t, uint16_t, uint32_t, 16, 128, 16, 128, 32, CmpMode::GT>(
    int8_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<int8_t, uint16_t, uint32_t, 8, 64, 8, 64, 16, CmpMode::GT>(
    int8_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<int8_t, uint16_t, uint32_t, 16, 64, 16, 64, 16, CmpMode::GT>(
    int8_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<int8_t, uint16_t, uint32_t, 8, 128, 8, 128, 32, CmpMode::GT>(
    int8_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<int8_t, uint16_t, uint32_t, 8, 64, 8, 64, 32, CmpMode::GT>(
    int8_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<int8_t, uint16_t, uint32_t, 16, 64, 16, 64, 32, CmpMode::GT>(
    int8_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<aclFloat16, aclFloat16, uint32_t, 8, 96, 8, 96, 32, CmpMode::EQ, true>(
    aclFloat16* src, aclFloat16* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<aclFloat16, uint16_t, uint32_t, 16, 128, 16, 128, 32, CmpMode::GT, false>(
    aclFloat16* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<int8_t, uint16_t, uint32_t, 16, 128, 16, 128, 32, CmpMode::EQ>(
    int8_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<uint8_t, uint16_t, uint32_t, 16, 128, 16, 128, 32, CmpMode::GT>(
    uint8_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
// Direct uint16 compare-form launchers (issue #13): bypass LaunchTGATHER_CMP, whose aclFloat16
// branch (aclFloat16 is a uint16_t typedef on the host) would capture uint16_t and reroute to the
// half kernel.
template <int ROW, int COL, int K, CmpMode cmpMode>
void LaunchTGATHER_CMP_U16(uint16_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream)
{
    runTGATHER_CMP<uint16_t, uint16_t, uint32_t, ROW, COL, ROW, COL, K, cmpMode>
        <<<1, nullptr, stream>>>(src, src1, out, offset);
}
template void LaunchTGATHER_CMP_U16<16, 128, 32, CmpMode::GT>(
    uint16_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP_U16<16, 128, 32, CmpMode::EQ>(
    uint16_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP_U16<16, 128, 96, CmpMode::GT>(
    uint16_t* src, uint16_t* src1, uint32_t* out, uint32_t offset, void* stream);
// Typed K tiles (issue #366): the K tile uses the src dtype, so non-integer thresholds (0.5) are
// directly expressible without the legacy integer encoding.
template void LaunchTGATHER_CMP<float, float, uint32_t, 16, 64, 16, 64, 64, CmpMode::GT>(
    float* src, float* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<float, float, uint32_t, 16, 64, 16, 64, 64, CmpMode::EQ>(
    float* src, float* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<aclFloat16, aclFloat16, uint32_t, 8, 128, 8, 128, 128, CmpMode::GT, true>(
    aclFloat16* src, aclFloat16* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<aclFloat16, aclFloat16, uint32_t, 8, 128, 8, 128, 128, CmpMode::EQ, true>(
    aclFloat16* src, aclFloat16* src1, uint32_t* out, uint32_t offset, void* stream);
template void LaunchTGATHER_CMP<int32_t, int32_t, uint32_t, 8, 128, 8, 128, 64, CmpMode::EQ>(
    int32_t* src, int32_t* src1, uint32_t* out, uint32_t offset, void* stream);

template void LaunchInt64GatherScatterGuard<int64_t, 0, 4, 8, 3, 1, 8>(
    int64_t* out, int64_t* input, uint32_t* indices, void* stream);
template void LaunchInt64GatherScatterGuard<uint64_t, 0, 4, 8, 3, 1, 8>(
    uint64_t* out, uint64_t* input, uint32_t* indices, void* stream);
template void LaunchInt64GatherScatterGuard<int64_t, 0, 4, 72, 3, 65, 80>(
    int64_t* out, int64_t* input, uint32_t* indices, void* stream);
template void LaunchInt64GatherScatterGuard<uint64_t, 0, 4, 72, 3, 65, 80>(
    uint64_t* out, uint64_t* input, uint32_t* indices, void* stream);
template void LaunchInt64GatherScatterGuard<int64_t, 1, 4, 24, 3, 15, 8>(
    int64_t* out, int64_t* input, uint32_t* indices, void* stream);
template void LaunchInt64GatherScatterGuard<uint64_t, 1, 4, 24, 3, 15, 12, pto::MaskPattern::P0101>(
    uint64_t* out, uint64_t* input, uint32_t* indices, void* stream);
template void LaunchInt64GatherScatterGuard<int64_t, 1, 4, 24, 3, 15, 4, pto::MaskPattern::P1000>(
    int64_t* out, int64_t* input, uint32_t* indices, void* stream);
template void LaunchInt64GatherScatterGuard<uint64_t, 1, 4, 80, 3, 67, 36, pto::MaskPattern::P0101>(
    uint64_t* out, uint64_t* input, uint32_t* indices, void* stream);
template void LaunchInt64GatherScatterGuard<uint64_t, 1, 4, 8, 3, 1, 4, pto::MaskPattern::P1000>(
    uint64_t* out, uint64_t* input, uint32_t* indices, void* stream);

// fp8 mask-pattern instantiations (A5)
template void LaunchTGATHERFp8E4M3<HALF_P0101_ROW, HALF_P0101_COL, MaskPattern::P0101>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E4M3<HALF_P1010_ROW, HALF_P1010_COL, MaskPattern::P1010>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E4M3<HALF_P0001_ROW, HALF_P0001_COL, MaskPattern::P0001>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E4M3<HALF_P0010_ROW, HALF_P0010_COL, MaskPattern::P0010>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E4M3<HALF_P0100_ROW, HALF_P0100_COL, MaskPattern::P0100>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E4M3<HALF_P1000_ROW, HALF_P1000_COL, MaskPattern::P1000>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E4M3<HALF_P1111_ROW, HALF_P1111_COL, MaskPattern::P1111>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E5M2<HALF_P0101_ROW, HALF_P0101_COL, MaskPattern::P0101>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E5M2<HALF_P1010_ROW, HALF_P1010_COL, MaskPattern::P1010>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E5M2<HALF_P0001_ROW, HALF_P0001_COL, MaskPattern::P0001>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E5M2<HALF_P0010_ROW, HALF_P0010_COL, MaskPattern::P0010>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E5M2<HALF_P0100_ROW, HALF_P0100_COL, MaskPattern::P0100>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E5M2<HALF_P1000_ROW, HALF_P1000_COL, MaskPattern::P1000>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8E5M2<HALF_P1111_ROW, HALF_P1111_COL, MaskPattern::P1111>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8HiF8<HALF_P0101_ROW, HALF_P0101_COL, MaskPattern::P0101>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8HiF8<HALF_P1010_ROW, HALF_P1010_COL, MaskPattern::P1010>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8HiF8<HALF_P0001_ROW, HALF_P0001_COL, MaskPattern::P0001>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8HiF8<HALF_P0010_ROW, HALF_P0010_COL, MaskPattern::P0010>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8HiF8<HALF_P0100_ROW, HALF_P0100_COL, MaskPattern::P0100>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8HiF8<HALF_P1000_ROW, HALF_P1000_COL, MaskPattern::P1000>(uint8_t*, uint8_t*, void*);
template void LaunchTGATHERFp8HiF8<HALF_P1111_ROW, HALF_P1111_COL, MaskPattern::P1111>(uint8_t*, uint8_t*, void*);
