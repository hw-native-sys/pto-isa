/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef __CCE_AICORE__
#include <iostream>
#endif
#include <pto/pto-inst.hpp>
#include <pto/common/pto_tile.hpp>
#include <pto/common/constants.hpp>

using namespace std;
using namespace pto;

template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void tf_copy_cbuf_to_ubuf(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t vector,
    uint16_t blockLen)
{
    __cbuf__ T* srcMatAddr = __cce_get_tile_ptr(src);
    __ubuf__ T* dstUbAddr = __cce_get_tile_ptr(dst);
    copy_cbuf_to_ubuf(
        (__ubuf__ void*)dstUbAddr, (__cbuf__ void*)srcMatAddr, vector, 1, blockLen, 0,
        0); // move to vector0 or vector1
}

template <
    typename T, uint32_t Rows, uint32_t Cols, uint32_t ExtraRows, uint32_t ValidRows = Rows, uint32_t ValidCols = Cols,
    uint32_t IndexRows = 0, uint32_t IndexCols = 0>
AICORE void runTmovUb2l1(__gm__ T* out, __gm__ T* src)
{
    using SrcShapeDim5 = pto::Shape<1, 1, 1, Rows, Cols>;
    using SrcStridDim5 = pto::Stride<1, 1, 1, Cols, 1>;
    using SrcGlobalData = GlobalTensor<T, SrcShapeDim5, SrcStridDim5>;

    constexpr bool isFp4Type = std::is_same_v<T, float4_e2m1x2_t> || std::is_same_v<T, float4_e1m2x2_t>;
    constexpr uint32_t c0Size = isFp4Type ? B4_C0_SIZE : CUBE_BLOCK_SIZE / (FRACTAL_NZ_ROW * sizeof(T));
    using OutShapeDim5 = pto::Shape<1, ValidCols / c0Size, ValidRows / FRACTAL_NZ_ROW, FRACTAL_NZ_ROW, c0Size>;
    using OutStridDim5 = pto::Stride<Cols * ValidRows, ValidRows * c0Size, FRACTAL_NZ_ROW * c0Size, c0Size, 1>;
    using OutGlobalData = GlobalTensor<T, OutShapeDim5, OutStridDim5, Layout::NZ>;

    using SrcTileData = Tile<TileType::Vec, T, Rows, Cols, BLayout::RowMajor, -1, -1>;
    using TmpTileData = std::conditional_t<
        (ExtraRows > Rows),
        Tile<
            TileType::Vec, T, ExtraRows, Cols, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null,
            CompactMode::RowPlusOne>,
        Tile<TileType::Vec, T, ExtraRows, Cols, BLayout::ColMajor, -1, -1, SLayout::RowMajor>>;

    using DstTileData = Tile<TileType::Vec, T, ValidRows, ValidCols, BLayout::ColMajor, -1, -1, SLayout::RowMajor>;
    using MatTileData = Tile<TileType::Mat, T, ValidRows, ValidCols, BLayout::ColMajor, -1, -1, SLayout::RowMajor>;

    SrcTileData srcTile(Rows, Cols);
    TmpTileData tmpTile(Rows, Cols);
    DstTileData dstTile(ValidRows, ValidCols);
    MatTileData matTile(ValidRows, ValidCols);
    TASSIGN(srcTile, 0x0);
    TASSIGN(tmpTile, 0x10000);
    TASSIGN(dstTile, 0x20000);
    TASSIGN(matTile, 0x0);

    SrcGlobalData srcGlobal(src);
    OutGlobalData dstGlobal(out);
    uint8_t syncId = 0;
    uint8_t eventIdNum = 16;
    uint16_t blockLen =
        isFp4Type ? ValidRows * ValidCols / B4_C0_SIZE : ValidRows * ValidCols * sizeof(T) / BLOCK_BYTE_SIZE;

#if defined(__DAV_VEC__)
    TLOAD(srcTile, srcGlobal); // gm->ub
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif
    TMOV(tmpTile, srcTile); // ub2Ub
#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#endif
    if constexpr (IndexRows != 0 || IndexCols != 0) {
        TEXTRACT(matTile, tmpTile, IndexRows, IndexCols);
    } else {
        TMOV(matTile, tmpTile); // ub2l1
    }
    set_intra_block(PIPE_MTE3, syncId);
#endif

#if defined(__DAV_CUBE__)
    wait_intra_block(PIPE_MTE1, syncId); // MTE1 等待V侧MTE3流水
    wait_intra_block(PIPE_MTE1, syncId + eventIdNum);

#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
#endif
    tf_copy_cbuf_to_ubuf<T, DstTileData, MatTileData>(dstTile.data(), matTile.data(), 0, blockLen);
    tf_copy_cbuf_to_ubuf<T, DstTileData, MatTileData>(dstTile.data(), matTile.data(), 1, blockLen);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
#endif

    set_intra_block(PIPE_MTE1, syncId); // ub2l1 告诉V侧已经搬完,C侧L12UB MTE1流水
    set_intra_block(PIPE_MTE1, syncId + eventIdNum);
#endif

#if defined(__DAV_VEC__)
    wait_intra_block(PIPE_MTE3, syncId);
    TSTORE(dstGlobal, dstTile); // UB -> GM : AIV
#endif
    out = dstGlobal.data();
}

template <
    typename T, uint32_t Rows, uint32_t Cols, uint32_t ExtraRows, uint32_t ValidRows = Rows, uint32_t ValidCols = Cols,
    uint32_t IndexRows = 0, uint32_t IndexCols = 0>
__global__ AICORE void launchTmovUb2l1(__gm__ uint64_t* out, __gm__ uint64_t* src)
{
    runTmovUb2l1<T, Rows, Cols, ExtraRows, ValidRows, ValidCols, IndexRows, IndexCols>(
        reinterpret_cast<__gm__ T*>(out), reinterpret_cast<__gm__ T*>(src));
}

template <
    typename T, uint32_t Rows, uint32_t Cols, uint32_t ValidRows, uint32_t ValidCols, uint32_t IndexRows,
    uint32_t IndexCols>
AICORE void runTmovUb2l1ND2NZ(__gm__ T* out, __gm__ T* src)
{
    using SrcShapeDim5 = pto::Shape<1, 1, 1, Rows, Cols>;
    using SrcStridDim5 = pto::Stride<1, 1, 1, Cols, 1>;
    using SrcGlobalData = GlobalTensor<T, SrcShapeDim5, SrcStridDim5>;

    constexpr bool isFp4Type = std::is_same_v<T, float4_e2m1x2_t> || std::is_same_v<T, float4_e1m2x2_t>;
    constexpr uint32_t c0Size = isFp4Type ? B4_C0_SIZE : CUBE_BLOCK_SIZE / (FRACTAL_NZ_ROW * sizeof(T));
    using OutShapeDim5 = pto::Shape<1, ValidCols / c0Size, ValidRows / FRACTAL_NZ_ROW, FRACTAL_NZ_ROW, c0Size>;
    using OutStridDim5 = pto::Stride<Cols * ValidRows, ValidRows * c0Size, FRACTAL_NZ_ROW * c0Size, c0Size, 1>;
    using OutGlobalData = GlobalTensor<T, OutShapeDim5, OutStridDim5, Layout::NZ>;

    using SrcTileData = Tile<TileType::Vec, T, Rows, Cols, BLayout::RowMajor, -1, -1>;
    using DstTileData = Tile<TileType::Vec, T, ValidRows, ValidCols, BLayout::ColMajor, -1, -1, SLayout::RowMajor>;
    using MatTileData = Tile<TileType::Mat, T, ValidRows, ValidCols, BLayout::ColMajor, -1, -1, SLayout::RowMajor>;

    SrcTileData srcTile(Rows, Cols);
    DstTileData dstTile(ValidRows, ValidCols);
    MatTileData matTile(ValidRows, ValidCols);
    TASSIGN(srcTile, 0x0);
    TASSIGN(dstTile, 0x0);
    TASSIGN(matTile, 0x0);

    SrcGlobalData srcGlobal(src);
    OutGlobalData dstGlobal(out);
    uint8_t syncId = 0;
    uint8_t eventIdNum = 16;
    uint16_t blockLen =
        isFp4Type ? ValidRows * ValidCols / B4_C0_SIZE : ValidRows * ValidCols * sizeof(T) / BLOCK_BYTE_SIZE;

#if defined(__DAV_VEC__)
    TLOAD(srcTile, srcGlobal); // GM -> UB, source stays ND.
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
#endif
    TEXTRACT(matTile, srcTile, IndexRows, IndexCols); // UB ND -> L1 NZ.
    set_intra_block(PIPE_MTE3, syncId);
#endif

#if defined(__DAV_CUBE__)
    wait_intra_block(PIPE_MTE1, syncId);
    wait_intra_block(PIPE_MTE1, syncId + eventIdNum);

    tf_copy_cbuf_to_ubuf<T, DstTileData, MatTileData>(dstTile.data(), matTile.data(), 0, blockLen);
    tf_copy_cbuf_to_ubuf<T, DstTileData, MatTileData>(dstTile.data(), matTile.data(), 1, blockLen);

    set_intra_block(PIPE_MTE1, syncId);
    set_intra_block(PIPE_MTE1, syncId + eventIdNum);
#endif

#if defined(__DAV_VEC__)
    wait_intra_block(PIPE_MTE3, syncId);
    TSTORE(dstGlobal, dstTile); // UB NZ -> GM NZ.

#endif
    out = dstGlobal.data();
}

template <
    typename T, uint32_t Rows, uint32_t Cols, uint32_t ValidRows, uint32_t ValidCols, uint32_t IndexRows,
    uint32_t IndexCols>
__global__ AICORE void launchTmovUb2l1ND2NZ(__gm__ uint64_t* out, __gm__ uint64_t* src)
{
    runTmovUb2l1ND2NZ<T, Rows, Cols, ValidRows, ValidCols, IndexRows, IndexCols>(
        reinterpret_cast<__gm__ T*>(out), reinterpret_cast<__gm__ T*>(src));
}

template <typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void tf_copy_cbuf_to_ubuf_raw(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t vector,
    uint16_t blockLen)
{
    copy_cbuf_to_ubuf(
        (__ubuf__ void*)__cce_get_tile_ptr(dst), (__cbuf__ void*)__cce_get_tile_ptr(src), vector, 1, blockLen, 0, 0);
}

template <typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void tf_init_l1_zero(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t blockLen)
{
    copy_ubuf_to_cbuf(
        (__cbuf__ void*)__cce_get_tile_ptr(dst), (__ubuf__ void*)__cce_get_tile_ptr(src), 0, 1, blockLen, 0, 0);
}

template <
    typename T, uint32_t SrcRows, uint32_t SrcCols, uint32_t DstRows, uint32_t DstCols, uint32_t OpMode,
    uint32_t IndexRow = 0, uint32_t IndexCol = 0, int32_t FractalSize = 512, CompactMode DstCompact = CompactMode::Null,
    uint32_t SrcValidCols = SrcCols>
AICORE void runTmovUb2l1Nd2NzRaw(__gm__ T* out, __gm__ T* src)
{
    constexpr bool isFp4Type = std::is_same_v<T, float4_e2m1x2_t> || std::is_same_v<T, float4_e1m2x2_t>;
    constexpr uint32_t srcByteCols = isFp4Type ? SrcCols / 2 : SrcCols * sizeof(T);
    constexpr uint32_t dstByteCols = isFp4Type ? DstCols / 2 : DstCols * sizeof(T);
    constexpr uint32_t dstBytes = DstRows * dstByteCols;
    constexpr uint16_t dstBlockLen = static_cast<uint16_t>(dstBytes / BLOCK_BYTE_SIZE);

    using RawSrcTile = Tile<TileType::Vec, uint8_t, SrcRows, srcByteCols, BLayout::RowMajor, SrcRows, srcByteCols>;
    using RawDstTile = Tile<TileType::Vec, uint8_t, DstRows, dstByteCols, BLayout::RowMajor, DstRows, dstByteCols>;
    using SrcTileData = Tile<TileType::Vec, T, SrcRows, SrcCols, BLayout::RowMajor, SrcRows, SrcValidCols>;
    using MatTileData = Tile<
        TileType::Mat, T, DstRows, DstCols, BLayout::ColMajor, DstRows, DstCols, SLayout::RowMajor, FractalSize,
        PadValue::Null, DstCompact>;
    using SrcGlobalData =
        GlobalTensor<uint8_t, pto::Shape<1, 1, 1, SrcRows, srcByteCols>, pto::Stride<1, 1, 1, srcByteCols, 1>>;
    using OutGlobalData =
        GlobalTensor<uint8_t, pto::Shape<1, 1, 1, DstRows, dstByteCols>, pto::Stride<1, 1, 1, dstByteCols, 1>>;

    RawSrcTile rawSrcTile;
    RawDstTile rawDstTile;
    SrcTileData srcTile;
    MatTileData matTile;
    TASSIGN(rawSrcTile, 0x0);
    TASSIGN(srcTile, 0x0);
    TASSIGN(rawDstTile, 0x10000);
    TASSIGN(matTile, 0x0);

    SrcGlobalData srcGlobal(reinterpret_cast<__gm__ uint8_t*>(src));
    OutGlobalData dstGlobal(reinterpret_cast<__gm__ uint8_t*>(out));
    constexpr uint8_t syncId = 0;
    constexpr uint8_t eventIdNum = 16;

#if defined(__DAV_VEC__)
    if constexpr (OpMode == 2) {
        TEXPANDS(rawDstTile, static_cast<uint8_t>(0));
#ifndef __PTO_AUTO__
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#endif
        tf_init_l1_zero<MatTileData, RawDstTile>(matTile.data(), rawDstTile.data(), dstBlockLen);
#ifndef __PTO_AUTO__
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
#endif
    }
    TLOAD(rawSrcTile, srcGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
#endif
    if constexpr (OpMode == 0) {
        TMOV(matTile, srcTile);
    } else if constexpr (OpMode == 1) {
        TEXTRACT(matTile, srcTile, static_cast<uint16_t>(IndexRow), static_cast<uint16_t>(IndexCol));
    } else {
        TINSERT(matTile, srcTile, static_cast<uint16_t>(IndexRow), static_cast<uint16_t>(IndexCol));
    }
    set_intra_block(PIPE_MTE3, syncId);
#endif

#if defined(__DAV_CUBE__)
    wait_intra_block(PIPE_MTE1, syncId);
    wait_intra_block(PIPE_MTE1, syncId + eventIdNum);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
#endif
    tf_copy_cbuf_to_ubuf_raw<RawDstTile, MatTileData>(rawDstTile.data(), matTile.data(), 0, dstBlockLen);
    tf_copy_cbuf_to_ubuf_raw<RawDstTile, MatTileData>(rawDstTile.data(), matTile.data(), 1, dstBlockLen);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
#endif
    set_intra_block(PIPE_MTE1, syncId);
    set_intra_block(PIPE_MTE1, syncId + eventIdNum);
#endif

#if defined(__DAV_VEC__)
    wait_intra_block(PIPE_MTE3, syncId);
    if (get_subblockid() == 0) {
        TSTORE(dstGlobal, rawDstTile);
    }
#endif
}

template <
    typename T, uint32_t SrcRows, uint32_t SrcCols, uint32_t DstRows, uint32_t DstCols, uint32_t OpMode,
    uint32_t IndexRow = 0, uint32_t IndexCol = 0, int32_t FractalSize = 512, CompactMode DstCompact = CompactMode::Null,
    uint32_t SrcValidCols = SrcCols>
__global__ AICORE void launchTmovUb2l1Nd2NzRaw(__gm__ uint64_t* out, __gm__ uint64_t* src)
{
    runTmovUb2l1Nd2NzRaw<
        T, SrcRows, SrcCols, DstRows, DstCols, OpMode, IndexRow, IndexCol, FractalSize, DstCompact, SrcValidCols>(
        reinterpret_cast<__gm__ T*>(out), reinterpret_cast<__gm__ T*>(src));
}

template <int32_t testKey>
void launchTmovUb2l1(uint64_t* out, uint64_t* src, void* stream)
{
#ifndef __CCE_AICORE__
    cout << "launchTmovUb2l1 start!" << endl;
#endif
    if constexpr (testKey == 1) {
        launchTmovUb2l1<half, 16, 32, 17><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 2) {
        launchTmovUb2l1<half, 64, 256, 65><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 3) {
        launchTmovUb2l1<float, 48, 72, 48><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 4) {
        launchTmovUb2l1<float, 96, 8, 97><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 5) {
        launchTmovUb2l1<int8_t, 32, 512, 32><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 6) {
        launchTmovUb2l1<int8_t, 64, 96, 64><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 7) {
        launchTmovUb2l1<half, 64, 64, 65, 48, 48, 16, 16><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 8) {
        launchTmovUb2l1<float, 128, 128, 128, 64, 64, 64, 64><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 9) {
        launchTmovUb2l1<int8_t, 256, 256, 256, 32, 32, 224, 224><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 10) {
        launchTmovUb2l1<float4_e2m1x2_t, 16, 128, 17><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 11) {
        launchTmovUb2l1<float4_e1m2x2_t, 64, 192, 64, 32, 128, 32, 64><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 12) {
        launchTmovUb2l1ND2NZ<half, 64, 64, 48, 48, 16, 16><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 13) {
        launchTmovUb2l1ND2NZ<int8_t, 64, 64, 48, 32, 16, 32><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 14) {
        launchTmovUb2l1ND2NZ<float, 64, 64, 48, 48, 16, 16><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 15) {
        launchTmovUb2l1ND2NZ<float4_e2m1x2_t, 64, 256, 48, 128, 16, 64><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 16) {
        launchTmovUb2l1ND2NZ<half, 4096, 32, 4096, 32, 0, 0><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 17) {
        launchTmovUb2l1Nd2NzRaw<float, 64, 256, 64, 256, 0><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 18) {
        launchTmovUb2l1Nd2NzRaw<half, 16, 512, 16, 512, 0><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 19) {
        launchTmovUb2l1Nd2NzRaw<half, 64, 128, 32, 64, 1, 16, 32, 512, CompactMode::Normal>
            <<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 20) {
        launchTmovUb2l1Nd2NzRaw<float, 32, 64, 32, 64, 0, 0, 0, 512, CompactMode::Normal>
            <<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 21) {
        launchTmovUb2l1Nd2NzRaw<float, 32, 64, 32, 64, 0, 0, 0, 1024><<<1, nullptr, stream>>>(out, src);
    } else if constexpr (testKey == 22) {
        launchTmovUb2l1Nd2NzRaw<int8_t, 16, 512, 64, 256, 2, 16, 0, 512, CompactMode::Normal, 256>
            <<<1, nullptr, stream>>>(out, src);
    }
#ifndef __CCE_AICORE__
    cout << "launchTmovUb2l1 end!" << endl;
#endif
}

template void launchTmovUb2l1<1>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<2>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<3>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<4>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<5>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<6>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<7>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<8>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<9>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<10>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<11>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<12>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<13>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<14>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<15>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<16>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<17>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<18>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<19>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<20>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<21>(uint64_t* out, uint64_t* src, void* stream);
template void launchTmovUb2l1<22>(uint64_t* out, uint64_t* src, void* stream);
