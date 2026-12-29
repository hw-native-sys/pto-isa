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

template <
    typename T, int dstTileH, int dstTileW, int src0TileH, int src0TileW, int src1TileH, int src1TileW, int vRows,
    int vCols0, int vCols1>
__global__ AICORE void runTConcat(__gm__ T __out__* out, __gm__ T __in__* src0, __gm__ T __in__* src1)
{
    using DynShape = pto::Shape<-1, -1, -1, -1, -1>;
    using DynStride = pto::Stride<-1, -1, -1, -1, -1>;
    using GlobalData = GlobalTensor<T, DynShape, DynStride>;
    GlobalData dstGlobal(
        out, pto::Shape(1, 1, 1, vRows, dstTileW),
        pto::Stride(dstTileH * dstTileW, dstTileH * dstTileW, dstTileH * dstTileW, dstTileW, 1));
    GlobalData src0Global(
        src0, pto::Shape(1, 1, 1, vRows, vCols0),
        pto::Stride(src0TileH * src0TileW, src0TileH * src0TileW, src0TileH * src0TileW, src0TileW, 1));
    GlobalData src1Global(
        src1, pto::Shape(1, 1, 1, vRows, vCols1),
        pto::Stride(src1TileH * src1TileW, src1TileH * src1TileW, src1TileH * src1TileW, src1TileW, 1));

    using TileDataDst = Tile<TileType::Vec, T, dstTileH, dstTileW, BLayout::RowMajor, -1, -1>;
    using TileDataSrc0 = Tile<TileType::Vec, T, src0TileH, src0TileW, BLayout::RowMajor, -1, -1>;
    using TileDataSrc1 = Tile<TileType::Vec, T, src1TileH, src1TileW, BLayout::RowMajor, -1, -1>;
    TileDataDst dstTile(vRows, dstTileW);
    TileDataSrc0 src0Tile(vRows, vCols0);
    TileDataSrc1 src1Tile(vRows, vCols1);
    TASSIGN(src0Tile, 0x0);
    TASSIGN(src1Tile, 0x10000);
    TASSIGN(dstTile, 0x20000);

    TLOAD(src0Tile, src0Global);
    TLOAD(src1Tile, src1Global);
    TLOAD(dstTile, dstGlobal);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCONCAT_IMPL(dstTile, src0Tile, src1Tile);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstGlobal, dstTile);
    out = dstGlobal.data();
}

template <
    typename T, int dstTileH, int dstTileW, int src0TileH, int src0TileW, int src1TileH, int src1TileW, int vRows,
    int vCols0, int vCols1>
void LaunchTConcat(T* out, T* src0, T* src1, void* stream)
{
    runTConcat<T, dstTileH, dstTileW, src0TileH, src0TileW, src1TileH, src1TileW, vRows, vCols0, vCols1>
        <<<1, nullptr, stream>>>(out, src0, src1);
}

template <
    int dstTileH, int dstTileW, int src0TileH, int src0TileW, int src1TileH, int src1TileW, int vRows, int vCols0,
    int vCols1>
void LaunchTConcatHalf(aclFloat16* out, aclFloat16* src0, aclFloat16* src1, void* stream)
{
    runTConcat<half, dstTileH, dstTileW, src0TileH, src0TileW, src1TileH, src1TileW, vRows, vCols0, vCols1>
        <<<1, nullptr, stream>>>((half*)(out), (half*)(src0), (half*)(src1));
}

template void LaunchTConcat<float, 64, 128, 64, 64, 64, 64, 64, 64, 64>(
    float* out, float* src0, float* src1, void* stream);
template void LaunchTConcat<int32_t, 64, 128, 64, 64, 64, 64, 64, 64, 64>(
    int32_t* out, int32_t* src0, int32_t* src1, void* stream);
template void LaunchTConcatHalf<16, 256, 16, 128, 16, 128, 16, 128, 128>(
    aclFloat16* out, aclFloat16* src0, aclFloat16* src1, void* stream);
template void LaunchTConcat<float, 16, 64, 16, 32, 16, 32, 16, 32, 32>(
    float* out, float* src0, float* src1, void* stream);
template void LaunchTConcat<int16_t, 32, 256, 32, 128, 32, 128, 32, 128, 128>(
    int16_t* out, int16_t* src0, int16_t* src1, void* stream);
template void LaunchTConcatHalf<16, 128, 16, 64, 16, 64, 16, 63, 64>(
    aclFloat16* out, aclFloat16* src0, aclFloat16* src1, void* stream);
template void LaunchTConcat<float, 16, 64, 16, 32, 16, 32, 16, 31, 32>(
    float* out, float* src0, float* src1, void* stream);
template void LaunchTConcat<int16_t, 32, 256, 32, 128, 32, 128, 32, 127, 128>(
    int16_t* out, int16_t* src0, int16_t* src1, void* stream);
template void LaunchTConcat<int16_t, 32, 192, 32, 128, 32, 128, 32, 128, 64>(
    int16_t* out, int16_t* src0, int16_t* src1, void* stream);
template void LaunchTConcatHalf<16, 64, 16, 32, 16, 32, 16, 31, 32>(
    aclFloat16* out, aclFloat16* src0, aclFloat16* src1, void* stream);
template void LaunchTConcat<float, 128, 64, 56, 32, 56, 32, 56, 32, 16>(
    float* out, float* src0, float* src1, void* stream);
template void LaunchTConcat<int8_t, 128, 64, 56, 32, 56, 32, 56, 32, 16>(
    int8_t* out, int8_t* src0, int8_t* src1, void* stream);
template void LaunchTConcat<int8_t, 16, 64, 16, 32, 16, 32, 16, 31, 32>(
    int8_t* out, int8_t* src0, int8_t* src1, void* stream);
template void LaunchTConcat<int8_t, 32, 128, 32, 64, 32, 64, 32, 33, 31>(
    int8_t* out, int8_t* src0, int8_t* src1, void* stream);
template void LaunchTConcat<float, 32, 128, 32, 64, 32, 64, 32, 33, 31>(
    float* out, float* src0, float* src1, void* stream);

template <typename T, int R, int dstW, int src0W, int src1W, bool WithDstIdx>
__global__ AICORE void runTConcatIndexed(
    __gm__ T __out__* out, __gm__ T __in__* src0, __gm__ T __in__* src1, __gm__ int32_t __out__* dstIdx,
    __gm__ int32_t __in__* src0Idx, __gm__ int32_t __in__* src1Idx)
{
    using DS = pto::Shape<-1, -1, -1, -1, -1>;
    using DT = pto::Stride<-1, -1, -1, -1, -1>;
    using GD = GlobalTensor<T, DS, DT>;
    using GI = GlobalTensor<int32_t, DS, DT>;
    GD dstG(out, pto::Shape(1, 1, 1, R, dstW), pto::Stride(R * dstW, R * dstW, R * dstW, dstW, 1));
    GD src0G(src0, pto::Shape(1, 1, 1, R, src0W), pto::Stride(R * src0W, R * src0W, R * src0W, src0W, 1));
    GD src1G(src1, pto::Shape(1, 1, 1, R, src1W), pto::Stride(R * src1W, R * src1W, R * src1W, src1W, 1));
    GI src0IG(src0Idx, pto::Shape(1, 1, 1, R, 8), pto::Stride(R * 8, R * 8, R * 8, 8, 1));
    GI src1IG(src1Idx, pto::Shape(1, 1, 1, R, 8), pto::Stride(R * 8, R * 8, R * 8, 8, 1));

    using TD = Tile<TileType::Vec, T, R, dstW, BLayout::RowMajor, -1, -1>;
    using TS0 = Tile<TileType::Vec, T, R, src0W, BLayout::RowMajor, -1, -1>;
    using TS1 = Tile<TileType::Vec, T, R, src1W, BLayout::RowMajor, -1, -1>;
    using TI = Tile<TileType::Vec, int32_t, R, 8, BLayout::RowMajor, -1, -1>;
    TD dstT(R, dstW);
    TS0 src0T(R, src0W);
    TS1 src1T(R, src1W);
    TI src0IT(R, 8);
    TI src1IT(R, 8);
    constexpr uint32_t b0 = R * src0W * sizeof(T);
    constexpr uint32_t b1 = R * src1W * sizeof(T);
    constexpr uint32_t bD = R * dstW * sizeof(T);
    constexpr uint32_t bI = R * 8 * sizeof(int32_t);
    TASSIGN(src0T, 0x0);
    TASSIGN(src1T, b0);
    TASSIGN(dstT, b0 + b1);
    TASSIGN(src0IT, b0 + b1 + bD);
    TASSIGN(src1IT, b0 + b1 + bD + bI);

    TLOAD(src0T, src0G);
    TLOAD(src1T, src1G);
    TLOAD(dstT, dstG);
    TLOAD(src0IT, src0IG);
    TLOAD(src1IT, src1IG);
    if constexpr (WithDstIdx) {
        GI dstIG(dstIdx, pto::Shape(1, 1, 1, R, 1), pto::Stride(R * 8, R * 8, R * 8, 8, 1));
        TI dstIT(R, 1);
        TASSIGN(dstIT, b0 + b1 + bD + 2 * bI);
        TLOAD(dstIT, dstIG);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TCONCAT_IMPL(dstT, src0T, src1T, dstIT, src0IT, src1IT);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TSTORE(dstG, dstT);
        TSTORE(dstIG, dstIT);
    } else {
        (void)dstIdx;
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TCONCAT_IMPL(dstT, src0T, src1T, src0IT, src1IT);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TSTORE(dstG, dstT);
    }
}

__global__ AICORE void runTConcatIndexedPipeHazard(
    __gm__ float __out__* out, __gm__ float __in__* src0, __gm__ float __in__* src1, __gm__ int32_t __out__* dstIdx,
    __gm__ int32_t __in__* src0Idx, __gm__ int32_t __in__* src1Idx)
{
    constexpr int R = 8;
    constexpr int W = 64;
    constexpr int W0 = 32;
    constexpr int W1 = 32;
    using DS = pto::Shape<-1, -1, -1, -1, -1>;
    using DT = pto::Stride<-1, -1, -1, -1, -1>;
    GlobalTensor<float, DS, DT> dstG(out, pto::Shape(1, 1, 1, R, W), pto::Stride(R * W, R * W, R * W, W, 1));
    GlobalTensor<float, DS, DT> src0G(src0, pto::Shape(1, 1, 1, R, W0), pto::Stride(R * W0, R * W0, R * W0, W0, 1));
    GlobalTensor<float, DS, DT> src1G(src1, pto::Shape(1, 1, 1, R, W1), pto::Stride(R * W1, R * W1, R * W1, W1, 1));
    GlobalTensor<int32_t, DS, DT> dstIG(dstIdx, pto::Shape(1, 1, 1, R, 1), pto::Stride(R * 8, R * 8, R * 8, 8, 1));
    GlobalTensor<int32_t, DS, DT> src0IG(src0Idx, pto::Shape(1, 1, 1, R, 8), pto::Stride(R * 8, R * 8, R * 8, 8, 1));
    GlobalTensor<int32_t, DS, DT> src1IG(src1Idx, pto::Shape(1, 1, 1, R, 8), pto::Stride(R * 8, R * 8, R * 8, 8, 1));

    using TD = Tile<TileType::Vec, float, R, W, BLayout::RowMajor, -1, -1>;
    using TS = Tile<TileType::Vec, float, R, W0, BLayout::RowMajor, -1, -1>;
    using TI = Tile<TileType::Vec, int32_t, R, 8, BLayout::RowMajor, -1, -1>;
    TD dstT(R, W);
    TS src0T(R, W0);
    TS src1T(R, W1);
    TI dstIT(R, 1);
    TI src0IT(R, 8);
    TI src1IT(R, 8);
    TASSIGN(src0T, 0x0);
    TASSIGN(src1T, 0x1000);
    TASSIGN(dstT, 0x2000);
    TASSIGN(src0IT, 0x4000);
    TASSIGN(src1IT, 0x4400);
    TASSIGN(dstIT, 0x4800);

    TLOAD(src0T, src0G);
    TLOAD(src1T, src1G);
    TLOAD(dstT, dstG);
    TLOAD(src0IT, src0IG);
    TLOAD(src1IT, src1IG);
    TLOAD(dstIT, dstIG);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TADDS(src0T, src0T, 1.0f);
    TADDS(src1T, src1T, 2.0f);
    TADDS(src0IT, src0IT, 4);
    pipe_barrier(PIPE_V);
    TCONCAT_IMPL(dstT, src0T, src1T, dstIT, src0IT, src1IT);
    pipe_barrier(PIPE_V);
    TADDS(dstT, dstT, 10.0f);
    TADDS(dstIT, dstIT, 4);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dstG, dstT);
    TSTORE(dstIG, dstIT);
}

template <typename T, int R, int dstW, int src0W, int src1W, bool WithDstIdx>
void LaunchTConcatIndexed(T* out, T* src0, T* src1, int32_t* dstIdx, int32_t* src0Idx, int32_t* src1Idx, void* stream)
{
    runTConcatIndexed<T, R, dstW, src0W, src1W, WithDstIdx>
        <<<1, nullptr, stream>>>(out, src0, src1, dstIdx, src0Idx, src1Idx);
}

void LaunchTConcatIndexedBf16(
    uint16_t* out, uint16_t* src0, uint16_t* src1, int32_t* dstIdx, int32_t* src0Idx, int32_t* src1Idx, void* stream)
{
    runTConcatIndexed<bfloat16_t, 1, 32896, 32896, 16, true><<<1, nullptr, stream>>>(
        reinterpret_cast<bfloat16_t*>(out), reinterpret_cast<bfloat16_t*>(src0), reinterpret_cast<bfloat16_t*>(src1),
        dstIdx, src0Idx, src1Idx);
}

void LaunchTConcatIndexedPipeHazard(
    float* out, float* src0, float* src1, int32_t* dstIdx, int32_t* src0Idx, int32_t* src1Idx, void* stream)
{
    runTConcatIndexedPipeHazard<<<1, nullptr, stream>>>(out, src0, src1, dstIdx, src0Idx, src1Idx);
}

template void LaunchTConcatIndexed<float, 1, 16448, 16448, 8, false>(
    float*, float*, float*, int32_t*, int32_t*, int32_t*, void*);
template void LaunchTConcatIndexed<float, 1, 16448, 8, 16448, false>(
    float*, float*, float*, int32_t*, int32_t*, int32_t*, void*);
template void LaunchTConcatIndexed<float, 1, 16448, 16448, 8, true>(
    float*, float*, float*, int32_t*, int32_t*, int32_t*, void*);
template void LaunchTConcatIndexed<float, 1, 16448, 8, 16448, true>(
    float*, float*, float*, int32_t*, int32_t*, int32_t*, void*);
template void LaunchTConcatIndexed<float, 1, 16512, 16512, 8, true>(
    float*, float*, float*, int32_t*, int32_t*, int32_t*, void*);
template void LaunchTConcatIndexed<int8_t, 16, 128, 64, 64, true>(
    int8_t*, int8_t*, int8_t*, int32_t*, int32_t*, int32_t*, void*);
template void LaunchTConcatIndexed<uint8_t, 1, 65600, 32, 65600, true>(
    uint8_t*, uint8_t*, uint8_t*, int32_t*, int32_t*, int32_t*, void*);
