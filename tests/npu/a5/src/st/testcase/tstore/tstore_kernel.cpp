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
#include <iostream>

using namespace std;
using namespace pto;
namespace {
template <typename T>
AICORE constexpr uint32_t GetBlockSize()
{
    if constexpr (std::is_same<T, float4_e1m2x2_t>::value || std::is_same<T, float4_e2m1x2_t>::value) {
        return 64;
    }
    return 32 / sizeof(T);
}
} // namespace
template <
    typename T, int gShape0, int gShape1, int gShape2, int gShape3, int gShape4, int gWholeShape0, int gWholeShape1,
    int gWholeShape2, int gWholeShape3, int gWholeShape4>
AICORE inline void RunTStoreRowMajor(__gm__ T __out__* out, __gm__ T __in__* src)
{
    constexpr int gStride[5] = {
        gWholeShape1 * gWholeShape2 * gWholeShape3 * gWholeShape4, gWholeShape2 * gWholeShape3 * gWholeShape4,
        gWholeShape3 * gWholeShape4, gWholeShape4, 1};

    constexpr int blockSize = GetBlockSize<T>();
    constexpr int validRow = gShape0 * gShape1 * gShape2 * gShape3;
    constexpr int validCol = gShape4;
    constexpr int Row = gShape0 * gShape1 * gShape2 * gShape3;
    constexpr int Col = (gShape4 + blockSize - 1) / blockSize * blockSize;

    using DynShapeDim5 = Shape<gShape0, gShape1, gShape2, gShape3, gShape4>;
    using DynStridDim5 = pto::Stride<gStride[0], gStride[1], gStride[2], gStride[3], gStride[4]>;
    using GlobalData = GlobalTensor<T, DynShapeDim5, DynStridDim5>;
    using TileData = Tile<TileType::Vec, T, Row, Col, BLayout::RowMajor, -1, -1>;

    TileData srcTile(validRow, validCol);

    TASSIGN(srcTile, 0x0);

    int offset = 0;
    GlobalData srcGlobal(src);
    GlobalData dstGlobal(out);

    TLOAD(srcTile, srcGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(dstGlobal, srcTile);
    out = dstGlobal.data();
}

template <
    typename T, int gShape0, int gShape1, int gShape2, int gShape3, int gShape4, int gWholeShape0, int gWholeShape1,
    int gWholeShape2, int gWholeShape3, int gWholeShape4>
AICORE inline void RunTStoreColMajor(__gm__ T __out__* out, __gm__ T __in__* src)
{
    constexpr int gStride[5] = {
        gWholeShape1 * gWholeShape2 * gWholeShape3 * gWholeShape4, gWholeShape2 * gWholeShape3 * gWholeShape4,
        gWholeShape3 * gWholeShape4, 1, gWholeShape3};

    constexpr int blockSize = GetBlockSize<T>();
    constexpr int Row = (gShape3 + blockSize - 1) / blockSize * blockSize;
    constexpr int Col = gShape0 * gShape1 * gShape2 * gShape4;
    constexpr int validRow = gShape3;
    constexpr int validCol = gShape0 * gShape1 * gShape2 * gShape4;

    using DynShapeDim5 = Shape<gShape0, gShape1, gShape2, gShape3, gShape4>;
    using DynStridDim5 = pto::Stride<gStride[0], gStride[1], gStride[2], gStride[3], gStride[4]>;
    using GlobalData = GlobalTensor<T, DynShapeDim5, DynStridDim5, Layout::DN>;
    using TileData = Tile<TileType::Vec, T, Row, Col, BLayout::ColMajor, -1, -1>;

    TileData srcTile(validRow, validCol);

    TASSIGN(srcTile, 0x0);

    int offset = 0;
    GlobalData srcGlobal(src);
    GlobalData dstGlobal(out);

    TLOAD(srcTile, srcGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(dstGlobal, srcTile);
    out = dstGlobal.data();
}

template <
    typename T, int gShape0, int gShape1, int gShape2, int gShape3, int gShape4, int gWholeShape0, int gWholeShape1,
    int gWholeShape2, int gWholeShape3, int gWholeShape4>
AICORE inline void RunTStoreNZ(__gm__ T __out__* out, __gm__ T __in__* src)
{
    constexpr int gStride[5] = {
        gWholeShape1 * gWholeShape2 * gWholeShape3 * gWholeShape4, gWholeShape2 * gWholeShape3 * gWholeShape4,
        gWholeShape3 * gWholeShape4, gWholeShape4, 1};

    constexpr int Row = gShape2 * gShape3;
    constexpr int Col = gShape0 * gShape1 * gShape4;
    int validRow = gShape2 * gShape3;
    int validCol = gShape0 * gShape1 * gShape4;

    using DynShapeDim5 = Shape<gShape0, gShape1, gShape2, gShape3, gShape4>;
    using DynStridDim5 = pto::Stride<gStride[0], gStride[1], gStride[2], gStride[3], gStride[4]>;
    using GlobalData = GlobalTensor<T, DynShapeDim5, DynStridDim5, Layout::NZ>;
    using TileData = Tile<TileType::Vec, T, Row, Col, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512>;

    TileData srcTile(validRow, validCol);

    TASSIGN(srcTile, 0x0);
    int offset = 0;
    GlobalData srcGlobal(src);
    GlobalData dstGlobal(out);

    TLOAD(srcTile, srcGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(dstGlobal, srcTile);
    out = dstGlobal.data();
}

template <
    typename T, pto::Layout format, int gShape0, int gShape1, int gShape2, int gShape3, int gShape4, int gWholeShape0,
    int gWholeShape1, int gWholeShape2, int gWholeShape3, int gWholeShape4>
__global__ AICORE void TStoreKernel(__gm__ T* out, __gm__ T* src)
{
    if constexpr (format == pto::Layout::ND) {
        RunTStoreRowMajor<
            T, gShape0, gShape1, gShape2, gShape3, gShape4, gWholeShape0, gWholeShape1, gWholeShape2, gWholeShape3,
            gWholeShape4>(out, src);
    } else if constexpr (format == pto::Layout::DN) {
        RunTStoreColMajor<
            T, gShape0, gShape1, gShape2, gShape3, gShape4, gWholeShape0, gWholeShape1, gWholeShape2, gWholeShape3,
            gWholeShape4>(out, src);
    } else if constexpr (format == pto::Layout::NZ) {
        RunTStoreNZ<
            T, gShape0, gShape1, gShape2, gShape3, gShape4, gWholeShape0, gWholeShape1, gWholeShape2, gWholeShape3,
            gWholeShape4>(out, src);
    }
}

template <
    int format, typename T, int gShape0, int gShape1, int gShape2, int gShape3, int gShape4, int gWholeShape0,
    int gWholeShape1, int gWholeShape2, int gWholeShape3, int gWholeShape4>
void LaunchTStore(T* out, T* src, void* stream)
{
    if constexpr (format == 0) {
        TStoreKernel<
            T, pto::Layout::ND, gShape0, gShape1, gShape2, gShape3, gShape4, gWholeShape0, gWholeShape1, gWholeShape2,
            gWholeShape3, gWholeShape4><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (format == 1) {
        TStoreKernel<
            T, pto::Layout::DN, gShape0, gShape1, gShape2, gShape3, gShape4, gWholeShape0, gWholeShape1, gWholeShape2,
            gWholeShape3, gWholeShape4><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (format == 2) {
        TStoreKernel<
            T, pto::Layout::NZ, gShape0, gShape1, gShape2, gShape3, gShape4, gWholeShape0, gWholeShape1, gWholeShape2,
            gWholeShape3, gWholeShape4><<<1, nullptr, stream>>>(out, src);
    }
}

template void LaunchTStore<0, float, 2, 1, 1, 39, 47, 3, 2, 1, 43, 61>(float* out, float* src, void* stream);
template void LaunchTStore<0, int16_t, 1, 2, 1, 23, 121, 3, 2, 2, 35, 125>(int16_t* out, int16_t* src, void* stream);
template void LaunchTStore<0, int8_t, 2, 2, 3, 23, 47, 3, 3, 4, 32, 50>(int8_t* out, int8_t* src, void* stream);
template void LaunchTStore<1, float, 1, 1, 1, 4, 21, 1, 1, 1, 8, 32>(float* out, float* src, void* stream);
template void LaunchTStore<1, uint16_t, 3, 1, 1, 1, 124, 5, 1, 1, 2, 128>(uint16_t* out, uint16_t* src, void* stream);
template void LaunchTStore<1, int8_t, 2, 3, 7, 47, 13, 2, 3, 7, 55, 29>(int8_t* out, int8_t* src, void* stream);
template void LaunchTStore<2, float, 1, 1, 1, 16, 8, 1, 1, 2, 16, 8>(float* out, float* src, void* stream);
template void LaunchTStore<2, int16_t, 2, 2, 2, 16, 16, 5, 3, 3, 16, 16>(int16_t* out, int16_t* src, void* stream);
template void LaunchTStore<2, uint8_t, 1, 2, 1, 16, 32, 2, 4, 2, 16, 32>(uint8_t* out, uint8_t* src, void* stream);
template void LaunchTStore<0, int64_t, 1, 1, 2, 16, 16, 2, 2, 2, 16, 16>(int64_t* out, int64_t* src, void* stream);
template void LaunchTStore<1, uint64_t, 1, 1, 2, 16, 64, 2, 2, 2, 16, 64>(uint64_t* out, uint64_t* src, void* stream);
template void LaunchTStore<0, int64_t, 1, 1, 2, 39, 47, 2, 2, 2, 43, 50>(int64_t* out, int64_t* src, void* stream);

template <
    int format, typename T, int gShape0, int gShape1, int gShape2, int gShape3, int gShape4, int gWholeShape0,
    int gWholeShape1, int gWholeShape2, int gWholeShape3, int gWholeShape4>
void LaunchTStoreB4(T* out, T* src, void* stream)
{
    if constexpr (format == 0) {
        TStoreKernel<
            float4_e1m2x2_t, pto::Layout::ND, gShape0, gShape1, gShape2, gShape3, gShape4 * 2, gWholeShape0,
            gWholeShape1, gWholeShape2, gWholeShape3, gWholeShape4 * 2>
            <<<1, nullptr, stream>>>(reinterpret_cast<float4_e1m2x2_t*>(out), reinterpret_cast<float4_e1m2x2_t*>(src));
    } else if constexpr (format == 1) {
        TStoreKernel<
            float4_e1m2x2_t, pto::Layout::DN, gShape0, gShape1, gShape2, gShape3 * 2, gShape4, gWholeShape0,
            gWholeShape1, gWholeShape2, gWholeShape3 * 2, gWholeShape4>
            <<<1, nullptr, stream>>>(reinterpret_cast<float4_e1m2x2_t*>(out), reinterpret_cast<float4_e1m2x2_t*>(src));
    } else if constexpr (format == 2) {
        TStoreKernel<
            float4_e1m2x2_t, pto::Layout::NZ, gShape0, gShape1, gShape2, gShape3, gShape4 * 2, gWholeShape0,
            gWholeShape1, gWholeShape2, gWholeShape3, gWholeShape4 * 2>
            <<<1, nullptr, stream>>>(reinterpret_cast<float4_e1m2x2_t*>(out), reinterpret_cast<float4_e1m2x2_t*>(src));
    }
}
template void LaunchTStoreB4<0, uint8_t, 2, 2, 3, 23, 47, 3, 3, 4, 32, 50>(uint8_t* out, uint8_t* src, void* stream);
template void LaunchTStoreB4<1, uint8_t, 2, 3, 7, 47, 13, 2, 3, 7, 55, 29>(uint8_t* out, uint8_t* src, void* stream);
template void LaunchTStoreB4<2, uint8_t, 1, 2, 1, 16, 32, 2, 4, 2, 16, 32>(uint8_t* out, uint8_t* src, void* stream);

namespace {
template <typename TileData>
AICORE inline void loadStoreInput(TileData& tile, __gm__ typename TileData::DType* src)
{
    using T = typename TileData::DType;
    using Input =
        GlobalTensor<T, Shape<1, 1, 1, TileData::Rows, TileData::Cols>, pto::Stride<1, 1, 1, TileData::Cols, 1>>;
    Input input(src);
    TASSIGN(tile, 0);
    TLOAD(tile, input);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    // An extra iteration of either loop would overwrite a gap or the trailing guard.
    set_loop1_stride_ubtoout(sizeof(T));
    set_loop2_stride_ubtoout(2 * sizeof(T));
    set_loop_size_ubtoout((2ULL << 21) | 2);
#endif
}

template <int Rows, int Width, int Pitch, typename T>
__global__ AICORE void RunTStorePackedRows(__gm__ T* out, __gm__ T* src, int rows, int width, int pitch)
{
    constexpr int validCols = Rows * Width == 32 ? 32 : DYNAMIC;
    using Source = Tile<TileType::Vec, T, 1, 32, BLayout::RowMajor, 1, validCols>;
    using Extent = Shape<1, 1, 1, Rows, Width>;
    using Strides = pto::Stride<1, 1, 1, Pitch, 1>;
    using Output = GlobalTensor<T, Extent, Strides>;
    Source tile;
    if constexpr (validCols == DYNAMIC) {
        tile.SetValidCol(32);
    }
    loadStoreInput(tile, src);
    if constexpr (validCols == DYNAMIC && Rows != 0) {
        tile.SetValidCol(Rows == DYNAMIC ? rows * width : Rows * Width);
    }
    Output dst(out + 8, Extent(1, 1, 1, rows, width), Strides(1, 1, 1, pitch, 1));
    TSTORE(dst, tile);
    if constexpr (Rows == 0) {
#ifndef __PTO_AUTO__
        // Probe the loop counts immediately, before another TSTORE could reset them.
        using DmaT = LoadTypeBySize_t<T>;
        pto_copy_ubuf_to_gm_align_v2(
            reinterpret_cast<__gm__ DmaT*>(out), reinterpret_cast<__ubuf__ DmaT*>(tile.data()), 0, 1, sizeof(T), 0, 0,
            32);
#else
        // In auto mode, verify that a normal store still succeeds after the empty transfer.
        GlobalTensor<T, Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>> first(out);
        tile.SetValidCol(1);
        TSTORE(first, tile);
#endif
        // A zero-width destination must leave the guard untouched even with a nonempty source.
        using EmptyRow = GlobalTensor<T, Shape<1, 1, 1, 1, DYNAMIC>, pto::Stride<1, 1, 1, 32, 1>>;
        EmptyRow empty(out + 8, typename EmptyRow::Shape(0));
        TSTORE(empty, tile);
    }
}

#ifndef _DEBUG
// Invalid transfers assert in debug builds. In release each must leave its own 64-element region untouched.
__global__ AICORE void RunTStoreGuards(
    __gm__ float* out, __gm__ float* src, int64_t rows, int64_t width, int64_t pitch, int64_t unit)
{
    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, 1, DYNAMIC> tile(32);
    loadStoreInput(tile, src);
    tile.SetValidCol(12);
    using Extent = Shape<1, 1, 1, DYNAMIC, DYNAMIC>;
    using Strides = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    using Output = GlobalTensor<float, Extent, Strides>;
    Output mismatch(out, Extent(rows, width + 1), Strides(pitch));
    Output overlap(out + 64, Extent(rows, width), Strides(width - 1));
    // Narrowing before validation would turn each of these into a valid 4 x 3 store.
    Output widePitch(out + 128, Extent(rows, width), Strides((1LL << 38) + pitch));
    Output wideRows(out + 192, Extent((1LL << 32) + rows, width), Strides(pitch));
    Output wideCols(out + 256, Extent(rows, (1LL << 32) + width), Strides(pitch));
    TSTORE(mismatch, tile);
    TSTORE(overlap, tile);
    TSTORE(widePitch, tile);
    TSTORE(wideRows, tile);
    TSTORE(wideCols, tile);

    // Unit values supplied at runtime cannot enable splitting in the general ND loop path.
    using LastStride = pto::Stride<1, 1, 1, 8, DYNAMIC>;
    using OuterShape = Shape<DYNAMIC, 1, 1, DYNAMIC, DYNAMIC>;
    using Outer = GlobalTensor<float, OuterShape, pto::Stride<32, 1, 1, 8, 1>>;
    GlobalTensor<float, Extent, LastStride> dynamicStride(out + 320, Extent(rows, width), LastStride(unit));
    Outer dynamicOuter(out + 384, OuterShape(unit, rows, width));
    Outer repeatedOuter(out + 448, OuterShape(2, unit, width));
#ifndef __PTO_AUTO__
    // Observe the rejected non-flat store's reset before another TSTORE can mask it.
    set_loop_size_ubtoout((2ULL << 21) | 2);
#endif
    TSTORE(dynamicStride, tile);
#ifndef __PTO_AUTO__
    pto_copy_ubuf_to_gm_align_v2(out + 640, (__ubuf__ float*)tile.data(), 0, 1, sizeof(float), 0, 0, 32);
#else
    GlobalTensor<float, Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>> first(out + 640);
    tile.SetValidCol(1);
    TSTORE(first, tile);
    tile.SetValidCol(12);
#endif
    TSTORE(dynamicOuter, tile);
    TSTORE(repeatedOuter, tile);
    Outer wideOuter(out + 704, OuterShape((1LL << 32) + unit, unit, 12));
    TSTORE(wideOuter, tile);
    Output negativeRows(out + 768, Extent(-rows, width), Strides(pitch));
    Output negativeWidth(out + 832, Extent(rows, -width), Strides(pitch));
    TSTORE(negativeRows, tile);
    TSTORE(negativeWidth, tile);

    // A dynamic valid row count cannot enable splitting, even if its runtime value is one.
    Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, DYNAMIC, DYNAMIC> dynRow(1, 12);
    TRESHAPE(dynRow, tile);
    Output invalidSource(out + 896, Extent(rows, width), Strides(pitch));
    TSTORE(invalidSource, dynRow);

    // Ordinary single-row stores still use the source valid width, including a wider GM view in release.
    tile.SetValidCol(13);
    Output single(out + 512, Extent(unit, 32), Strides(32));
    Outer singleOuter(out + 576, OuterShape(unit, unit, 13));
    TSTORE(single, tile);
    TSTORE(singleOuter, tile);

    // A nonempty source must not overwrite a destination with an empty or negative inner extent.
    Tile<TileType::Vec, float, 4, 8, BLayout::RowMajor, 4, DYNAMIC> nd(8);
    Tile<TileType::Vec, float, 8, 4, BLayout::ColMajor, 8, 4> dn;
    TRESHAPE(nd, tile);
    TRESHAPE(dn, tile);
    using ND = GlobalTensor<float, Shape<1, 1, 1, 4, DYNAMIC>, pto::Stride<1, 1, 1, 8, 1>>;
    using DN = GlobalTensor<float, Shape<1, 1, 1, DYNAMIC, 4>, pto::Stride<1, 1, 1, 1, 8>, Layout::DN>;
    ND emptyND(out + 960, ND::Shape(0));
    ND negativeND(out + 1024, ND::Shape(-width));
    DN emptyDN(out + 1088, DN::Shape(0));
    DN negativeDN(out + 1152, DN::Shape(-width));
    TSTORE(emptyND, nd);
    TSTORE(negativeND, nd);
    TSTORE(emptyDN, dn);
    TSTORE(negativeDN, dn);

    // Narrowing the burst count before checking the source would turn both into valid four-burst stores.
    using ColStrides = pto::Stride<1, 1, 1, 1, DYNAMIC>;
    using ColOutput = GlobalTensor<float, Extent, ColStrides, Layout::DN>;
    const int64_t wideCount = (1LL << 32) + rows;
    Output wideCountND(out + 19 * 64, Extent(wideCount, 8), Strides(pitch));
    ColOutput wideCountDN(out + 20 * 64, Extent(8, wideCount), ColStrides(pitch));
    TSTORE(wideCountND, nd);
    TSTORE(wideCountDN, dn);

    // Each pitch would encode as eight floats if truncated to the low 40 bits in bytes.
    Output widePitchND(out + 21 * 64, Extent(rows, 8), Strides((1LL << 38) + pitch));
    ColOutput negativePitchDN(out + 22 * 64, Extent(8, rows), ColStrides(pitch - (1LL << 38)));
    TSTORE(widePitchND, nd);
    TSTORE(negativePitchDN, dn);
    nd.SetValidCol(pitch + 1);
    Output excessWidth(out + 23 * 64, Extent(rows, pitch + 1), Strides(pitch + 1));
    TSTORE(excessWidth, nd);

    // Both layouts can use the full source tile. A single burst ignores the destination pitch.
    nd.SetValidCol(8);
    Output fullND(out + 24 * 64, Extent(rows, 8), Strides(pitch));
    ColOutput fullDN(out + 25 * 64, Extent(8, rows), ColStrides(pitch));
    Output unusedPitch(out + 26 * 64, Extent(unit, 13), Strides(1LL << 38));
    TSTORE(fullND, nd);
    TSTORE(fullDN, dn);
    TSTORE(unusedPitch, tile);
}
#endif

__global__ AICORE void RunTStorePitched(__gm__ bfloat16_t* out, __gm__ bfloat16_t* src)
{
    using Source = Tile<TileType::Vec, bfloat16_t, 32, 1024, BLayout::RowMajor, 32, DYNAMIC>;
    using Output = GlobalTensor<bfloat16_t, Shape<1, 1, 1, 32, 256>, pto::Stride<1, 1, 1, 512, 1>>;
    Source tile(1024);
    loadStoreInput(tile, src);
    tile.SetValidCol(256);
    Output dst(out + 16);
    TSTORE(dst, tile);
}
} // namespace

template <int Rows, int Width, int Pitch, bool Dynamic, typename T>
void LaunchTStorePackedRows(T* out, T* src, void* stream)
{
    // Pass FP16 bit patterns through the host test harness without conversion.
    using DeviceT = std::conditional_t<std::is_same_v<T, uint16_t>, half, T>;
    RunTStorePackedRows<Dynamic ? DYNAMIC : Rows, Dynamic ? DYNAMIC : Width, Dynamic ? DYNAMIC : Pitch, DeviceT>
        <<<1, nullptr, stream>>>((__gm__ DeviceT*)out, (__gm__ DeviceT*)src, Rows, Width, Pitch);
}

template void LaunchTStorePackedRows<1, 32, 32, false>(float*, float*, void*);
template void LaunchTStorePackedRows<32, 1, 4, false>(float*, float*, void*);
template void LaunchTStorePackedRows<8, 4, 16, false>(float*, float*, void*);
template void LaunchTStorePackedRows<4, 3, 8, true>(float*, float*, void*);
template void LaunchTStorePackedRows<4, 3, 8, false>(uint8_t*, uint8_t*, void*);
template void LaunchTStorePackedRows<4, 3, 8, false>(uint16_t*, uint16_t*, void*);
template void LaunchTStorePackedRows<4, 3, 8, false>(int64_t*, int64_t*, void*);
template void LaunchTStorePackedRows<0, 4, 8, false>(float*, float*, void*);
template void LaunchTStorePackedRows<1, 13, 32, false>(float*, float*, void*);

#ifndef _DEBUG
void LaunchTStoreGuards(float* out, float* src, void* stream)
{
    RunTStoreGuards<<<1, nullptr, stream>>>(out, src, 4, 3, 8, 1);
}
#endif

void LaunchTStorePitched(uint16_t* out, uint16_t* src, void* stream)
{
    RunTStorePitched<<<1, nullptr, stream>>>((__gm__ bfloat16_t*)out, (__gm__ bfloat16_t*)src);
}
