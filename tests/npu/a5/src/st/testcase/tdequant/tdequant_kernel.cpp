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
#include <pto/common/constants.hpp>
#include "acl/acl.h"

using namespace pto;

template <typename dstType, typename srcType, int kTRows_, int kTCols_, int vRows, int vCols>
__global__ AICORE void runTDeuant(
    __gm__ dstType __out__* out, __gm__ srcType __in__* src, __gm__ dstType __in__* scale,
    __gm__ dstType __in__* offset)
{
    constexpr unsigned paraRow = (kTRows_ * sizeof(dstType) + 31) / 32 * 32 / sizeof(dstType);
    using DynShapeDim5 = Shape<1, 1, 1, -1, -1>;
    using DynStridDim5 = pto::Stride<1, 1, -1, -1, 1>;
    using dstGlobalData = GlobalTensor<dstType, DynShapeDim5, DynStridDim5>;
    using srcGlobalData = GlobalTensor<srcType, DynShapeDim5, DynStridDim5>;
    using paraGlobalData = GlobalTensor<dstType, DynShapeDim5, DynStridDim5, Layout::DN>;
    using srcTileData = Tile<TileType::Vec, srcType, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>;
    using dstTileData = Tile<TileType::Vec, dstType, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>;
    using paraTileData = Tile<TileType::Vec, dstType, paraRow, 1, BLayout::ColMajor, vRows, 1>;

    srcGlobalData srcGlobal(src, DynShapeDim5(vRows, vCols), DynStridDim5(kTRows_, kTCols_));
    dstGlobalData dstGlobal(out, DynShapeDim5(vRows, vCols), DynStridDim5(kTRows_, kTCols_));
    paraGlobalData scaleGlobal(scale, DynShapeDim5(vRows, 1), DynStridDim5(kTRows_, 1));
    paraGlobalData offsetGlobal(offset, DynShapeDim5(vRows, 1), DynStridDim5(kTRows_, 1));
    srcTileData srcTile(vRows, vCols);
    dstTileData dstTile(vRows, vCols);
    paraTileData scaleTile;
    paraTileData offsetTile;
    TASSIGN(srcTile, 0x0);
    TASSIGN(dstTile, kTRows_ * kTCols_ * sizeof(srcType));
    TASSIGN(scaleTile, kTRows_ * kTCols_ * (sizeof(srcType) + sizeof(dstType)));
    TASSIGN(offsetTile, paraRow * kTCols_ * (sizeof(srcType) + sizeof(dstType)) + paraRow * sizeof(dstType));

    TLOAD(srcTile, srcGlobal);
    TLOAD(scaleTile, scaleGlobal);
    TLOAD(offsetTile, offsetGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif
    TDEQUANT(dstTile, srcTile, scaleTile, offsetTile);
#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <typename dstType, typename srcType, int kTRows_, int kTCols_, int vRows, int vCols>
void launchTDequant(dstType* out, srcType* src, dstType* scale, dstType* offset, void* stream)
{
    runTDeuant<dstType, srcType, kTRows_, kTCols_, vRows, vCols><<<1, nullptr, stream>>>(out, src, scale, offset);
}

template void launchTDequant<float, int16_t, 64, 64, 64, 64>(
    float* out, int16_t* src, float* scale, float* offset, void* stream);
template void launchTDequant<float, int16_t, 128, 128, 64, 64>(
    float* out, int16_t* src, float* scale, float* offset, void* stream);
template void launchTDequant<float, int16_t, 128, 128, 63, 63>(
    float* out, int16_t* src, float* scale, float* offset, void* stream);
template void launchTDequant<float, int8_t, 64, 64, 64, 64>(
    float* out, int8_t* src, float* scale, float* offset, void* stream);
template void launchTDequant<float, int8_t, 128, 128, 64, 64>(
    float* out, int8_t* src, float* scale, float* offset, void* stream);
template void launchTDequant<float, int8_t, 128, 128, 63, 63>(
    float* out, int8_t* src, float* scale, float* offset, void* stream);
template void launchTDequant<float, int16_t, 51, 112, 51, 112>(
    float* out, int16_t* src, float* scale, float* offset, void* stream);
template void launchTDequant<float, int16_t, 64, 128, 64, 128>(
    float* out, int16_t* src, float* scale, float* offset, void* stream);
template void launchTDequant<float, int8_t, 64, 128, 64, 128>(
    float* out, int8_t* src, float* scale, float* offset, void* stream);

template <pto::QuantType quant_type, bool OutBf16, int Rows, int Cols>
__global__ AICORE void runTDequantMx(
    __gm__ uint8_t __out__* out, __gm__ uint8_t __in__* src, __gm__ uint8_t __in__* exp)
{
    constexpr int kMxBlock = 32;
    constexpr int kNumGroups = Rows * (Cols / kMxBlock);
    constexpr int kExpStaticCols = ((kNumGroups + 31) / 32) * 32;
    constexpr int kSrcCols = (quant_type == pto::QuantType::MXFP4_E2M1) ? (Cols / 2) : Cols;
    using DstElemT = typename std::conditional<OutBf16, bfloat16_t, float>::type;
    using ScratchElemT = typename std::conditional<quant_type == pto::QuantType::MXFP8, float, bfloat16_t>::type;
    constexpr int kScratchElems = (quant_type == pto::QuantType::MXFP4_E2M1 && OutBf16) ? kNumGroups : (2 * kNumGroups);
    constexpr int kScratchAlign = 32 / sizeof(ScratchElemT);
    constexpr int kScratchStaticCols = ((kScratchElems + kScratchAlign - 1) / kScratchAlign) * kScratchAlign;

    using GlobalU8 = GlobalTensor<uint8_t, Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>>;
    using GlobalDst = GlobalTensor<DstElemT, Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>>;
    GlobalU8 srcGlobal(
        src, pto::Shape(1, 1, 1, Rows, kSrcCols),
        pto::Stride(Rows * kSrcCols, Rows * kSrcCols, Rows * kSrcCols, kSrcCols, 1));
    GlobalU8 expGlobal(
        exp, pto::Shape(1, 1, 1, 1, kNumGroups), pto::Stride(kNumGroups, kNumGroups, kNumGroups, kNumGroups, 1));
    GlobalDst dstGlobal(
        (__gm__ DstElemT*)out, pto::Shape(1, 1, 1, Rows, Cols),
        pto::Stride(Rows * Cols, Rows * Cols, Rows * Cols, Cols, 1));

    using TileSrc = Tile<TileType::Vec, uint8_t, Rows, kSrcCols, BLayout::RowMajor, -1, -1>;
    using TileExp = Tile<TileType::Vec, uint8_t, 1, kExpStaticCols, BLayout::RowMajor, -1, -1>;
    using TileScratch = Tile<TileType::Vec, ScratchElemT, 1, kScratchStaticCols, BLayout::RowMajor, -1, -1>;
    using TileDst = Tile<TileType::Vec, DstElemT, Rows, Cols, BLayout::RowMajor, -1, -1>;

    TileSrc srcTile(Rows, kSrcCols);
    TileExp expTile(1, kNumGroups);
    TileScratch scratchTile(1, kScratchElems);
    TileDst dstTile(Rows, Cols);

    constexpr uint32_t offSrc = 0;
    constexpr uint32_t offExp = ((offSrc + Rows * kSrcCols) + 31u) & ~31u;
    constexpr uint32_t offDst = ((offExp + kExpStaticCols) + 31u) & ~31u;
    constexpr uint32_t offScratch = ((offDst + Rows * Cols * sizeof(DstElemT)) + 31u) & ~31u;

    TASSIGN(srcTile, offSrc);
    TASSIGN(expTile, offExp);
    TASSIGN(dstTile, offDst);
    TASSIGN(scratchTile, offScratch);

    TLOAD(srcTile, srcGlobal);
    TLOAD(expTile, expGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif
    TDEQUANT<quant_type>(dstTile, srcTile, expTile, scratchTile);
#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(dstGlobal, dstTile);
}

template <int Rows, int Cols>
__global__ AICORE void runTDequantMxFp4Typed(
    __gm__ uint8_t __out__* out, __gm__ uint8_t __in__* src, __gm__ uint8_t __in__* exp)
{
    constexpr int kNumGroups = Rows * (Cols / 32);
    using GlobalFp4 = GlobalTensor<float4_e2m1x2_t, Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>>;
    using GlobalU8 = GlobalTensor<uint8_t, Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>>;
    using GlobalDst = GlobalTensor<bfloat16_t, Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>>;
    GlobalFp4 srcGlobal(
        (__gm__ float4_e2m1x2_t*)src, pto::Shape(1, 1, 1, Rows, Cols),
        pto::Stride(Rows * Cols, Rows * Cols, Rows * Cols, Cols, 1));
    GlobalU8 expGlobal(
        exp, pto::Shape(1, 1, 1, 1, kNumGroups), pto::Stride(kNumGroups, kNumGroups, kNumGroups, kNumGroups, 1));
    GlobalDst dstGlobal(
        (__gm__ bfloat16_t*)out, pto::Shape(1, 1, 1, Rows, Cols),
        pto::Stride(Rows * Cols, Rows * Cols, Rows * Cols, Cols, 1));

    using TileSrc = Tile<TileType::Vec, float4_e2m1x2_t, Rows, Cols, BLayout::RowMajor, -1, -1>;
    using TileExp = Tile<TileType::Vec, uint8_t, 1, kNumGroups, BLayout::RowMajor, -1, -1>;
    using TileScratch = Tile<TileType::Vec, bfloat16_t, 1, kNumGroups, BLayout::RowMajor, -1, -1>;
    using TileDst = Tile<TileType::Vec, bfloat16_t, Rows, Cols, BLayout::RowMajor, -1, -1>;

    TileSrc srcTile(Rows, Cols);
    TileExp expTile(1, kNumGroups);
    TileScratch scratchTile(1, kNumGroups);
    TileDst dstTile(Rows, Cols);

    constexpr uint32_t offSrc = 0;
    constexpr uint32_t offExp = ((offSrc + Rows * (Cols / 2)) + 31u) & ~31u;
    constexpr uint32_t offDst = ((offExp + kNumGroups) + 31u) & ~31u;
    constexpr uint32_t offScratch = ((offDst + Rows * Cols * sizeof(bfloat16_t)) + 31u) & ~31u;

    TASSIGN(srcTile, offSrc);
    TASSIGN(expTile, offExp);
    TASSIGN(dstTile, offDst);
    TASSIGN(scratchTile, offScratch);

    TLOAD(srcTile, srcGlobal);
    TLOAD(expTile, expGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif
    TDEQUANT<pto::QuantType::MXFP4_E2M1>(dstTile, srcTile, expTile, scratchTile);
#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(dstGlobal, dstTile);
}

template <int Rows, int Cols, int ExpStaticCols>
__global__ AICORE void runTDequantMxFp8Exp2D(
    __gm__ uint8_t __out__* out, __gm__ uint8_t __in__* src, __gm__ uint8_t __in__* exp)
{
    constexpr int kGroupsPerRow = Cols / 32;
    constexpr int kNumGroups = Rows * kGroupsPerRow;
    constexpr int kScratchElems = 2 * kNumGroups;
    using GlobalU8 = GlobalTensor<uint8_t, Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>>;
    using GlobalDst = GlobalTensor<float, Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>>;
    GlobalU8 srcGlobal(
        src, pto::Shape(1, 1, 1, Rows, Cols), pto::Stride(Rows * Cols, Rows * Cols, Rows * Cols, Cols, 1));
    GlobalU8 expGlobal(
        exp, pto::Shape(1, 1, 1, Rows, kGroupsPerRow),
        pto::Stride(Rows * kGroupsPerRow, Rows * kGroupsPerRow, Rows * kGroupsPerRow, kGroupsPerRow, 1));
    GlobalDst dstGlobal(
        (__gm__ float*)out, pto::Shape(1, 1, 1, Rows, Cols),
        pto::Stride(Rows * Cols, Rows * Cols, Rows * Cols, Cols, 1));

    using TileSrc = Tile<TileType::Vec, uint8_t, Rows, Cols, BLayout::RowMajor, -1, -1>;
    using TileExp = Tile<TileType::Vec, uint8_t, Rows, ExpStaticCols, BLayout::RowMajor, -1, -1>;
    using TileScratch = Tile<TileType::Vec, float, 1, kScratchElems, BLayout::RowMajor, -1, -1>;
    using TileDst = Tile<TileType::Vec, float, Rows, Cols, BLayout::RowMajor, -1, -1>;

    TileSrc srcTile(Rows, Cols);
    TileExp expTile(Rows, kGroupsPerRow);
    TileScratch scratchTile(1, kScratchElems);
    TileDst dstTile(Rows, Cols);

    constexpr uint32_t offSrc = 0;
    constexpr uint32_t offExp = ((offSrc + Rows * Cols) + 31u) & ~31u;
    constexpr uint32_t offDst = ((offExp + Rows * ExpStaticCols) + 31u) & ~31u;
    constexpr uint32_t offScratch = ((offDst + Rows * Cols * sizeof(float)) + 31u) & ~31u;

    TASSIGN(srcTile, offSrc);
    TASSIGN(expTile, offExp);
    TASSIGN(dstTile, offDst);
    TASSIGN(scratchTile, offScratch);

    TLOAD(srcTile, srcGlobal);
    TLOAD(expTile, expGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif
    TDEQUANT<pto::QuantType::MXFP8>(dstTile, srcTile, expTile, scratchTile);
#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(dstGlobal, dstTile);
}

template <int Rows, int Cols, int ScratchFloats>
__global__ AICORE void runTDequantMxFp8Guard(
    __gm__ uint8_t __out__* out, __gm__ uint8_t __out__* guardOut, __gm__ uint8_t __in__* src,
    __gm__ uint8_t __in__* exp, __gm__ uint8_t __in__* guardIn)
{
    constexpr int kNumGroups = Rows * (Cols / 32);
    constexpr int kGuardBytes = 256;
    using GlobalU8 = GlobalTensor<uint8_t, Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>>;
    using GlobalDst = GlobalTensor<float, Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>>;
    GlobalU8 srcGlobal(
        src, pto::Shape(1, 1, 1, Rows, Cols), pto::Stride(Rows * Cols, Rows * Cols, Rows * Cols, Cols, 1));
    GlobalU8 expGlobal(
        exp, pto::Shape(1, 1, 1, 1, kNumGroups), pto::Stride(kNumGroups, kNumGroups, kNumGroups, kNumGroups, 1));
    GlobalU8 guardInGlobal(
        guardIn, pto::Shape(1, 1, 1, 1, kGuardBytes),
        pto::Stride(kGuardBytes, kGuardBytes, kGuardBytes, kGuardBytes, 1));
    GlobalU8 guardOutGlobal(
        guardOut, pto::Shape(1, 1, 1, 1, kGuardBytes),
        pto::Stride(kGuardBytes, kGuardBytes, kGuardBytes, kGuardBytes, 1));
    GlobalDst dstGlobal(
        (__gm__ float*)out, pto::Shape(1, 1, 1, Rows, Cols),
        pto::Stride(Rows * Cols, Rows * Cols, Rows * Cols, Cols, 1));

    using TileSrc = Tile<TileType::Vec, uint8_t, Rows, Cols, BLayout::RowMajor, -1, -1>;
    using TileExp = Tile<TileType::Vec, uint8_t, 1, kNumGroups, BLayout::RowMajor, -1, -1>;
    using TileScratch = Tile<TileType::Vec, float, 1, ScratchFloats, BLayout::RowMajor, -1, -1>;
    using TileGuard = Tile<TileType::Vec, uint8_t, 1, kGuardBytes, BLayout::RowMajor, -1, -1>;
    using TileDst = Tile<TileType::Vec, float, Rows, Cols, BLayout::RowMajor, -1, -1>;

    TileSrc srcTile(Rows, Cols);
    TileExp expTile(1, kNumGroups);
    TileScratch scratchTile(1, ScratchFloats);
    TileGuard guardTile(1, kGuardBytes);
    TileDst dstTile(Rows, Cols);

    constexpr uint32_t offSrc = 0;
    constexpr uint32_t offExp = ((offSrc + Rows * Cols) + 31u) & ~31u;
    constexpr uint32_t offDst = ((offExp + kNumGroups) + 31u) & ~31u;
    constexpr uint32_t offScratch = ((offDst + Rows * Cols * sizeof(float)) + 31u) & ~31u;
    constexpr uint32_t offGuard = offScratch + ScratchFloats * sizeof(float);

    TASSIGN(srcTile, offSrc);
    TASSIGN(expTile, offExp);
    TASSIGN(dstTile, offDst);
    TASSIGN(scratchTile, offScratch);
    TASSIGN(guardTile, offGuard);

    TLOAD(srcTile, srcGlobal);
    TLOAD(expTile, expGlobal);
    TLOAD(guardTile, guardInGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif
    TDEQUANT<pto::QuantType::MXFP8>(dstTile, srcTile, expTile, scratchTile);
#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(dstGlobal, dstTile);
    TSTORE(guardOutGlobal, guardTile);
}

template <bool IsFp4, bool OutBf16, int Rows, int Cols>
void launchTDequantMx(uint8_t* out, uint8_t* src, uint8_t* exp, void* stream)
{
    constexpr pto::QuantType qt = IsFp4 ? pto::QuantType::MXFP4_E2M1 : pto::QuantType::MXFP8;
    runTDequantMx<qt, OutBf16, Rows, Cols><<<1, nullptr, stream>>>(out, src, exp);
}

template <int Rows, int Cols>
void launchTDequantMxFp4Typed(uint8_t* out, uint8_t* src, uint8_t* exp, void* stream)
{
    runTDequantMxFp4Typed<Rows, Cols><<<1, nullptr, stream>>>(out, src, exp);
}

template <int Rows, int Cols, int ExpStaticCols>
void launchTDequantMxFp8Exp2D(uint8_t* out, uint8_t* src, uint8_t* exp, void* stream)
{
    runTDequantMxFp8Exp2D<Rows, Cols, ExpStaticCols><<<1, nullptr, stream>>>(out, src, exp);
}

template <int Rows, int Cols, int ScratchFloats>
void launchTDequantMxFp8Guard(
    uint8_t* out, uint8_t* guardOut, uint8_t* src, uint8_t* exp, uint8_t* guardIn, void* stream)
{
    runTDequantMxFp8Guard<Rows, Cols, ScratchFloats><<<1, nullptr, stream>>>(out, guardOut, src, exp, guardIn);
}

template void launchTDequantMx<false, false, 128, 128>(uint8_t*, uint8_t*, uint8_t*, void*);
template void launchTDequantMx<false, true, 128, 128>(uint8_t*, uint8_t*, uint8_t*, void*);
template void launchTDequantMx<false, false, 64, 128>(uint8_t*, uint8_t*, uint8_t*, void*);
template void launchTDequantMx<true, true, 128, 128>(uint8_t*, uint8_t*, uint8_t*, void*);
template void launchTDequantMx<true, false, 128, 128>(uint8_t*, uint8_t*, uint8_t*, void*);
template void launchTDequantMx<true, true, 64, 128>(uint8_t*, uint8_t*, uint8_t*, void*);
template void launchTDequantMx<true, false, 3, 128>(uint8_t*, uint8_t*, uint8_t*, void*);
template void launchTDequantMxFp4Typed<128, 128>(uint8_t*, uint8_t*, uint8_t*, void*);
template void launchTDequantMxFp8Exp2D<3, 128, 32>(uint8_t*, uint8_t*, uint8_t*, void*);
template void launchTDequantMxFp8Guard<8, 128, 64>(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, void*);
