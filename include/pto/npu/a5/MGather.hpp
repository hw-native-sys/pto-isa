/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef MGATHER_HPP
#define MGATHER_HPP

#include <pto/common/arch_macro.hpp>
#include <pto/common/debug.h>
#include <pto/common/utils.hpp>
#include <pto/common/constants.hpp>
#include <pto/common/pto_tile.hpp>
#include <pto/common/arch_cce_intrinsic.hpp>
#include "common.hpp"
#include "utils.hpp"
#if defined(PTO_NPU_ARCH_A5) && defined(__CCE_AICORE__)
#include <pto/common/event.hpp>
#endif

namespace pto {

#ifndef PTO_GATHER_EXEC_ENUM_DEFINED
#define PTO_GATHER_EXEC_ENUM_DEFINED
enum class GatherExec : uint8_t { Scalar = 0, Simt = 1 };
#endif

template <typename T>
struct IsValidGatherDType {
    static constexpr bool value =
        std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t> || std::is_same_v<T, int16_t> ||
        std::is_same_v<T, uint16_t> || std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t> ||
        std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t> || std::is_same_v<T, float> ||
        std::is_same_v<T, hifloat8_t> || std::is_same_v<T, float8_e4m3_t> || std::is_same_v<T, float8_e5m2_t>;
};

namespace mgather_cfg {
constexpr uint32_t WARP_SIZE = 32u;
constexpr uint32_t MAX_WARPS = 32u;
constexpr uint32_t MAX_THREADS = WARP_SIZE * MAX_WARPS;
} // namespace mgather_cfg

template <GatherOOB Oob>
__simt_callee__ AICORE PTO_INLINE uint32_t gather_remap(uint32_t idx, uint32_t cap, uint32_t& doRead)
{
    if constexpr (Oob == GatherOOB::Clamp) {
        doRead = 1u;
        return (idx >= cap) ? (cap - 1u) : idx;
    } else if constexpr (Oob == GatherOOB::Undefined) {
        doRead = 1u;
        return idx;
    } else if constexpr (Oob == GatherOOB::Wrap) {
        doRead = 1u;
        return idx % cap;
    } else {
        doRead = (idx < cap) ? 1u : 0u;
        return idx;
    }
}

template <typename T>
__simt_callee__ AICORE PTO_INLINE void mgather_copy_or_zero(__ubuf__ T* dst, __gm__ const T* src, uint32_t doRead)
{
    if constexpr (
        std::is_same_v<T, float8_e4m3_t> || std::is_same_v<T, float8_e5m2_t> || std::is_same_v<T, hifloat8_t>) {
        __ubuf__ uint8_t* dstByte = reinterpret_cast<__ubuf__ uint8_t*>(dst);
        __gm__ const uint8_t* srcByte = reinterpret_cast<__gm__ const uint8_t*>(src);
        *dstByte = doRead ? *srcByte : static_cast<uint8_t>(0);
    } else {
        *dst = doRead ? *src : static_cast<T>(0);
    }
}

#ifndef PTO_TILE_OFFSET_2D_DEFINED
#define PTO_TILE_OFFSET_2D_DEFINED
template <typename Tile2D>
__simt_callee__ AICORE PTO_INLINE uint32_t tile_offset_2d(uint32_t r, uint32_t c)
{
    if constexpr (Tile2D::isRowMajor) {
        return r * static_cast<uint32_t>(Tile2D::Cols) + c;
    } else {
        return c * static_cast<uint32_t>(Tile2D::Rows) + r;
    }
}
#endif

template <
    typename T, typename TIdx, typename TileDst, GatherOOB Oob, uint32_t ValidRowsT, uint32_t ValidColsT,
    uint32_t TableRowsT>
AICORE __simt_vf__ LAUNCH_BOUND(1024) PTO_INLINE void simt_mgather_row_kernel(
    __ubuf__ T* __restrict__ dst, __gm__ const T* __restrict__ table, __ubuf__ const TIdx* __restrict__ indices,
    uint32_t validRowsRT, uint32_t validColsRT, uint32_t tableRowsRT)
{
    constexpr bool kStaticR = (ValidRowsT > 0u);
    constexpr bool kStaticC = (ValidColsT > 0u);
    constexpr bool kStaticTR = (TableRowsT > 0u);
    const uint32_t validRows = kStaticR ? ValidRowsT : validRowsRT;
    const uint32_t validCols = kStaticC ? ValidColsT : validColsRT;
    const uint32_t tableRows = kStaticTR ? TableRowsT : tableRowsRT;

    const uint32_t kRowWarps =
        (validRows == 0u) ? 1u : ((validRows < mgather_cfg::MAX_WARPS) ? validRows : mgather_cfg::MAX_WARPS);
    const uint32_t kFreeWarps = mgather_cfg::MAX_WARPS / kRowWarps;
    const uint32_t kColChunks = (validCols + mgather_cfg::WARP_SIZE - 1u) / mgather_cfg::WARP_SIZE;
    const uint32_t kWarpsPerRowRaw = (kFreeWarps < kColChunks) ? kFreeWarps : kColChunks;
    const uint32_t kWarpsPerRow = (kWarpsPerRowRaw == 0u) ? 1u : kWarpsPerRowRaw;
    const uint32_t kColStride = kWarpsPerRow * mgather_cfg::WARP_SIZE;

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t rowWarp = ty % kRowWarps;
    const uint32_t colSeg = ty / kRowWarps;

#pragma unroll 1
    for (uint32_t row = rowWarp; row < validRows; row += kRowWarps) {
        const uint32_t rawIdx = static_cast<uint32_t>(indices[row]);
        uint32_t doRead;
        const uint32_t safeIdx = gather_remap<Oob>(rawIdx, tableRows, doRead);
        __gm__ const T* srcRow = table + safeIdx * validCols;
#pragma unroll 4
        for (uint32_t col = colSeg * mgather_cfg::WARP_SIZE + tx; col < validCols; col += kColStride) {
            mgather_copy_or_zero(dst + tile_offset_2d<TileDst>(row, col), srcRow + col, doRead);
        }
    }
}

template <
    typename T, typename TIdx, typename TileDst, typename TileIdx, GatherOOB Oob, uint32_t ValidRowsT,
    uint32_t ValidColsT, uint32_t TableSizeT>
AICORE __simt_vf__ LAUNCH_BOUND(1024) PTO_INLINE void simt_mgather_elem_kernel(
    __ubuf__ T* __restrict__ dst, __gm__ const T* __restrict__ table, __ubuf__ const TIdx* __restrict__ indices,
    uint32_t validRowsRT, uint32_t validColsRT, uint32_t tableSizeRT)
{
    constexpr bool kStaticR = (ValidRowsT > 0u);
    constexpr bool kStaticC = (ValidColsT > 0u);
    constexpr bool kStaticTS = (TableSizeT > 0u);
    const uint32_t validRows = kStaticR ? ValidRowsT : validRowsRT;
    const uint32_t validCols = kStaticC ? ValidColsT : validColsRT;
    const uint32_t tableSize = kStaticTS ? TableSizeT : tableSizeRT;

    const uint32_t totalElems = validRows * validCols;
    const uint32_t kNeededWarps = (totalElems + mgather_cfg::WARP_SIZE - 1u) / mgather_cfg::WARP_SIZE;
    const uint32_t kLaunchWarps =
        (kNeededWarps == 0u) ? 1u : ((kNeededWarps < mgather_cfg::MAX_WARPS) ? kNeededWarps : mgather_cfg::MAX_WARPS);
    const uint32_t kLaunchThreads = kLaunchWarps * mgather_cfg::WARP_SIZE;

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = ty * mgather_cfg::WARP_SIZE + tx;

#pragma unroll 1
    for (uint32_t i = tid; i < totalElems; i += kLaunchThreads) {
        const uint32_t r = (validCols == 1u) ? i : (i / validCols);
        const uint32_t c = (validCols == 1u) ? 0u : (i - r * validCols);
        const uint32_t dstOff = tile_offset_2d<TileDst>(r, c);
        const uint32_t idxOff = tile_offset_2d<TileIdx>(r, c);
        const uint32_t rawIdx = static_cast<uint32_t>(indices[idxOff]);
        uint32_t doRead;
        const uint32_t safeIdx = gather_remap<Oob>(rawIdx, tableSize, doRead);
        mgather_copy_or_zero(dst + dstOff, table + safeIdx, doRead);
    }
}

template <
    typename T, typename TIdx, GatherOOB Oob, uint32_t ValidRowsT, uint32_t ValidColsT, uint32_t TableRowsT,
    typename DstTileData, typename IdxTileData>
__tf__ AICORE void MGatherRowImpl(
    typename DstTileData::TileDType __out__ dst, __gm__ const T* __restrict__ tablePtr,
    typename IdxTileData::TileDType __in__ indices, uint32_t validRows, uint32_t validCols, uint32_t tableRows)
{
    __ubuf__ T* dstPtr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ const TIdx* idxPtr = (__ubuf__ const TIdx*)__cce_get_tile_ptr(indices);

    const uint32_t rowWarps =
        (validRows == 0u) ? 1u : ((validRows < mgather_cfg::MAX_WARPS) ? validRows : mgather_cfg::MAX_WARPS);
    const uint32_t freeWarps = mgather_cfg::MAX_WARPS / rowWarps;
    const uint32_t colChunks = (validCols + mgather_cfg::WARP_SIZE - 1u) / mgather_cfg::WARP_SIZE;
    const uint32_t warpsPerRowRaw = (freeWarps < colChunks) ? freeWarps : colChunks;
    const uint32_t warpsPerRow = (warpsPerRowRaw == 0u) ? 1u : warpsPerRowRaw;
    const uint32_t launchWarps = rowWarps * warpsPerRow;

    cce::async_invoke<simt_mgather_row_kernel<T, TIdx, DstTileData, Oob, ValidRowsT, ValidColsT, TableRowsT>>(
        cce::dim3{mgather_cfg::WARP_SIZE, launchWarps}, dstPtr, tablePtr, idxPtr, validRows, validCols, tableRows);
}

template <
    typename T, typename TIdx, GatherOOB Oob, uint32_t ValidRowsT, uint32_t ValidColsT, uint32_t TableSizeT,
    typename DstTileData, typename IdxTileData>
__tf__ AICORE void MGatherElemImpl(
    typename DstTileData::TileDType __out__ dst, __gm__ const T* __restrict__ tablePtr,
    typename IdxTileData::TileDType __in__ indices, uint32_t validRows, uint32_t validCols, uint32_t tableSize)
{
    __ubuf__ T* dstPtr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ const TIdx* idxPtr = (__ubuf__ const TIdx*)__cce_get_tile_ptr(indices);

    const uint32_t totalElems = validRows * validCols;
    const uint32_t needed = (totalElems + mgather_cfg::WARP_SIZE - 1u) / mgather_cfg::WARP_SIZE;
    const uint32_t launchWarps =
        (needed == 0u) ? 1u : ((needed < mgather_cfg::MAX_WARPS) ? needed : mgather_cfg::MAX_WARPS);
    cce::async_invoke<
        simt_mgather_elem_kernel<T, TIdx, DstTileData, IdxTileData, Oob, ValidRowsT, ValidColsT, TableSizeT>>(
        cce::dim3{mgather_cfg::WARP_SIZE, launchWarps}, dstPtr, tablePtr, idxPtr, validRows, validCols, tableSize);
}

template <typename T, typename TIdx, GatherOOB Oob, typename DstTileData, typename IdxTileData>
__tf__ AICORE void MGatherScalarImpl(
    typename DstTileData::TileDType __out__ dst, __gm__ const T* __restrict__ tablePtr,
    typename IdxTileData::TileDType __in__ indices, uint32_t tableSize)
{
    __ubuf__ T* dstPtr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ const TIdx* idxPtr = (__ubuf__ const TIdx*)__cce_get_tile_ptr(indices);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const uint32_t rawIdx = static_cast<uint32_t>(idxPtr[0]);
    uint32_t doRead;
    uint32_t safeIdx;
    if constexpr (Oob == GatherOOB::Undefined) {
        doRead = 1u;
        safeIdx = rawIdx;
    } else if constexpr (Oob == GatherOOB::Clamp) {
        doRead = 1u;
        safeIdx = (rawIdx >= tableSize) ? (tableSize - 1u) : rawIdx;
    } else if constexpr (Oob == GatherOOB::Wrap) {
        doRead = 1u;
        safeIdx = rawIdx % tableSize;
    } else {
        doRead = (rawIdx < tableSize) ? 1u : 0u;
        safeIdx = rawIdx;
    }
    if constexpr (
        std::is_same_v<T, float8_e4m3_t> || std::is_same_v<T, float8_e5m2_t> || std::is_same_v<T, hifloat8_t>) {
        __ubuf__ uint8_t* dstByte = reinterpret_cast<__ubuf__ uint8_t*>(dstPtr);
        __gm__ const uint8_t* srcByte = reinterpret_cast<__gm__ const uint8_t*>(tablePtr);
        dstByte[0] = doRead ? srcByte[safeIdx] : static_cast<uint8_t>(0);
    } else {
        dstPtr[0] = doRead ? tablePtr[safeIdx] : static_cast<T>(0);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

template <typename Tile>
struct IsMGatherNZTile {
    static constexpr bool value =
        !Tile::isRowMajor && (Tile::SFractal == SLayout::RowMajor) && (Tile::SFractalSize == TileConfig::fractalABSize);
};

template <GatherOOB Oob>
AICORE PTO_INLINE uint32_t gather_remap_l1(uint32_t idx, uint32_t cap, uint32_t& doRead)
{
    if constexpr (Oob == GatherOOB::Undefined) {
        doRead = 1u;
        return idx;
    } else if constexpr (Oob == GatherOOB::Clamp) {
        doRead = 1u;
        return (idx >= cap) ? (cap - 1u) : idx;
    } else if constexpr (Oob == GatherOOB::Wrap) {
        doRead = 1u;
        return idx % cap;
    } else {
        doRead = (idx < cap) ? 1u : 0u;
        return idx;
    }
}

template <GatherOOB Oob, typename T, typename TIdx, typename DstTile>
__tf__ AICORE void MGatherGm2L1RowImpl(
    typename DstTile::TileDType __out__ dst, __gm__ const T* tablePtr, __gm__ const TIdx* idxPtr, uint32_t validRow,
    uint32_t validCol, uint32_t tableRows, uint32_t tableRowStride)
{
#if defined(PTO_COMPILE_CUBE)
    constexpr uint32_t kC0 = C0_SIZE_BYTE / sizeof(T);
    constexpr uint32_t kTileRows = DstTile::Rows;
    constexpr uint32_t kTileCols = DstTile::Cols;
    __cbuf__ T* dstPtr = (__cbuf__ T*)__cce_get_tile_ptr(dst);

    if constexpr (Oob == GatherOOB::Zero) {
        constexpr uint32_t kColBlocks = kTileCols / kC0;
        int64_t repeatConfig = (static_cast<int64_t>(kTileRows) << 16) | static_cast<int64_t>(kColBlocks);
        pto_create_cbuf_matrix((__cbuf__ uint16_t*)dstPtr, repeatConfig, 0);
    }

    constexpr uint16_t ndNum = 1;
    constexpr uint16_t loop2DstStride = 1;
    constexpr uint16_t loop3DstStride = kTileRows;
    constexpr uint16_t loop4DstStride = 0;
    uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48;
    mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;
    mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;
    mte2NzPara |= static_cast<uint64_t>(ndNum);
    set_mte2_nz_para(mte2NzPara);

    const uint64_t loop1SrcStride = static_cast<uint64_t>(tableRowStride) * sizeof(T);
    for (uint32_t r = 0; r < validRow; r++) {
        uint32_t rawIdx = static_cast<uint32_t>(idxPtr[r]);
        uint32_t doRead;
        uint32_t safeIdx = gather_remap_l1<Oob>(rawIdx, tableRows, doRead);
        if (doRead) {
            __gm__ const T* srcRow = tablePtr + static_cast<uint64_t>(safeIdx) * tableRowStride;
            __cbuf__ T* dstRow = dstPtr + static_cast<uint64_t>(r) * kC0;
            pto_copy_gm_to_cbuf_multi_nd2nz<T>(
                dstRow, const_cast<__gm__ T*>(srcRow), 0, loop1SrcStride, 0, 1, static_cast<uint32_t>(validCol), 0);
        }
    }
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
#endif
}

template <GatherOOB Oob, typename T, typename TIdx, typename DstTile>
__tf__ AICORE void MGatherGm2L1ElemImpl(
    typename DstTile::TileDType __out__ dst, __gm__ const T* tablePtr, __gm__ const TIdx* idxPtr, __gm__ T* scratchPtr,
    uint32_t validRow, uint32_t validCol, uint32_t tableSize, uint32_t idxRowStride)
{
#if defined(PTO_COMPILE_CUBE)
    __cbuf__ T* dstPtr = (__cbuf__ T*)__cce_get_tile_ptr(dst);
    constexpr uint32_t kC0 = C0_SIZE_BYTE / sizeof(T);
    constexpr uint32_t kTileRows = DstTile::Rows;
    constexpr uint32_t kTileCols = DstTile::Cols;
    constexpr uint32_t kTileNumel = kTileRows * kTileCols;
    constexpr bool kIsFp8Byte =
        std::is_same_v<T, float8_e4m3_t> || std::is_same_v<T, float8_e5m2_t> || std::is_same_v<T, hifloat8_t>;

    for (uint32_t i = 0; i < kTileNumel; i++) {
        if constexpr (kIsFp8Byte) {
            reinterpret_cast<__gm__ uint8_t*>(scratchPtr)[i] = static_cast<uint8_t>(0);
        } else {
            scratchPtr[i] = static_cast<T>(0);
        }
    }
    for (uint32_t r = 0; r < validRow; r++) {
        const uint32_t idxRowOff = r * idxRowStride;
        for (uint32_t c = 0; c < validCol; c++) {
            uint32_t rawIdx = static_cast<uint32_t>(idxPtr[idxRowOff + c]);
            uint32_t doRead;
            uint32_t safeIdx = gather_remap_l1<Oob>(rawIdx, tableSize, doRead);
            if (doRead == 1) {
                const uint32_t blockCol = c / kC0;
                const uint32_t colInBlock = c - blockCol * kC0;
                const uint64_t off =
                    static_cast<uint64_t>(blockCol) * static_cast<uint64_t>(kTileRows) * static_cast<uint64_t>(kC0) +
                    static_cast<uint64_t>(r) * static_cast<uint64_t>(kC0) + static_cast<uint64_t>(colInBlock);
                if constexpr (kIsFp8Byte) {
                    reinterpret_cast<__gm__ uint8_t*>(scratchPtr)[off] =
                        reinterpret_cast<__gm__ const uint8_t*>(tablePtr)[safeIdx];
                } else {
                    scratchPtr[off] = tablePtr[safeIdx];
                }
            }
        }
    }
    constexpr uint32_t kCacheLineBytes = 64;
    const uint32_t totalBytes = kTileNumel * sizeof(T);
    const uint32_t numLines = (totalBytes + kCacheLineBytes - 1) / kCacheLineBytes;
    __gm__ uint8_t* flushPtr = reinterpret_cast<__gm__ uint8_t*>(scratchPtr);
    for (uint32_t i = 0; i < numLines; i++) {
        dcci(static_cast<__gm__ void*>(flushPtr + i * kCacheLineBytes), cache_line_t::SINGLE_CACHE_LINE);
    }
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    const uint32_t lenBurst = kTileNumel * sizeof(T);
    pto_copy_gm_to_cbuf_align_v2<T>(dstPtr, scratchPtr, 0, 1, lenBurst, 0, 0, true, 0, 0, 0);
#endif
}

template <
    typename T, typename TIdx, GatherOOB Oob, uint32_t TileRowsT, uint32_t TileColsT, uint32_t ValidRowsT,
    uint32_t ValidColsT, uint32_t TableSizeT>
AICORE __simt_vf__ LAUNCH_BOUND(1024) PTO_INLINE void simt_mgather_l1_elem_kernel(
    __gm__ T* __restrict__ scratch, __gm__ const T* __restrict__ table, __gm__ const TIdx* __restrict__ indices,
    uint32_t validRowsRT, uint32_t validColsRT, uint32_t tableSizeRT, uint32_t idxRowStrideRT)
{
    constexpr uint32_t kC0 = C0_SIZE_BYTE / sizeof(T);
    constexpr uint32_t kTileRows = TileRowsT;
    constexpr uint32_t kTileNumel = TileRowsT * TileColsT;
    constexpr uint32_t kBlockSpan = kTileRows * kC0;

    const uint32_t validRows = (ValidRowsT > 0u) ? ValidRowsT : validRowsRT;
    const uint32_t validCols = (ValidColsT > 0u) ? ValidColsT : validColsRT;
    const uint32_t tableSize = (TableSizeT > 0u) ? TableSizeT : tableSizeRT;
    const uint32_t idxRowStride = idxRowStrideRT;

    const uint32_t kNeededWarps = (kTileNumel + mgather_cfg::WARP_SIZE - 1u) / mgather_cfg::WARP_SIZE;
    const uint32_t kLaunchWarps =
        (kNeededWarps == 0u) ? 1u : ((kNeededWarps < mgather_cfg::MAX_WARPS) ? kNeededWarps : mgather_cfg::MAX_WARPS);
    const uint32_t kLaunchThreads = kLaunchWarps * mgather_cfg::WARP_SIZE;

    const uint32_t tid = threadIdx.y * mgather_cfg::WARP_SIZE + threadIdx.x;
    constexpr bool kIsFp8Byte =
        std::is_same_v<T, float8_e4m3_t> || std::is_same_v<T, float8_e5m2_t> || std::is_same_v<T, hifloat8_t>;

#pragma unroll 1
    for (uint32_t off = tid; off < kTileNumel; off += kLaunchThreads) {
        const uint32_t blockCol = off / kBlockSpan;
        const uint32_t rem = off - blockCol * kBlockSpan;
        const uint32_t r = rem / kC0;
        const uint32_t colInBlock = rem - r * kC0;
        const uint32_t c = blockCol * kC0 + colInBlock;
        if constexpr (kIsFp8Byte) {
            uint8_t val = static_cast<uint8_t>(0);
            if (r < validRows && c < validCols) {
                const uint32_t rawIdx = static_cast<uint32_t>(indices[r * idxRowStride + c]);
                uint32_t doRead;
                const uint32_t safeIdx = gather_remap<Oob>(rawIdx, tableSize, doRead);
                val = doRead ? reinterpret_cast<__gm__ const uint8_t*>(table)[safeIdx] : static_cast<uint8_t>(0);
            }
            reinterpret_cast<__gm__ uint8_t*>(scratch)[off] = val;
        } else {
            T val = static_cast<T>(0);
            if (r < validRows && c < validCols) {
                const uint32_t rawIdx = static_cast<uint32_t>(indices[r * idxRowStride + c]);
                uint32_t doRead;
                const uint32_t safeIdx = gather_remap<Oob>(rawIdx, tableSize, doRead);
                val = doRead ? table[safeIdx] : static_cast<T>(0);
            }
            scratch[off] = val;
        }
    }
}

template <GatherOOB Oob, typename T, typename TIdx, typename DstTile, uint8_t SyncId>
__tf__ AICORE void MGatherGm2L1ElemSimtImpl(
    typename DstTile::TileDType __out__ dst, __gm__ const T* tablePtr, __gm__ const TIdx* idxPtr, __gm__ T* scratchPtr,
    uint32_t validRow, uint32_t validCol, uint32_t tableSize, uint32_t idxRowStride)
{
    constexpr uint32_t kTileRows = DstTile::Rows;
    constexpr uint32_t kTileCols = DstTile::Cols;
    constexpr uint32_t kTileNumel = kTileRows * kTileCols;
#if defined(PTO_COMPILE_VEC)
    if (get_subblockid() == 0) {
        const uint32_t needed = (kTileNumel + mgather_cfg::WARP_SIZE - 1u) / mgather_cfg::WARP_SIZE;
        const uint32_t launchWarps =
            (needed == 0u) ? 1u : ((needed < mgather_cfg::MAX_WARPS) ? needed : mgather_cfg::MAX_WARPS);
        cce::async_invoke<simt_mgather_l1_elem_kernel<T, TIdx, Oob, kTileRows, kTileCols, 0u, 0u, 0u>>(
            cce::dim3{mgather_cfg::WARP_SIZE, launchWarps}, scratchPtr, tablePtr, idxPtr, validRow, validCol, tableSize,
            idxRowStride);

        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

        constexpr uint32_t kCacheLineBytes = 64;
        const uint32_t totalBytes = kTileNumel * sizeof(T);
        const uint32_t numLines = (totalBytes + kCacheLineBytes - 1) / kCacheLineBytes;
        __gm__ uint8_t* flushPtr = reinterpret_cast<__gm__ uint8_t*>(scratchPtr);
        for (uint32_t i = 0; i < numLines; i++) {
            dcci(static_cast<__gm__ void*>(flushPtr + i * kCacheLineBytes), cache_line_t::SINGLE_CACHE_LINE);
        }
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, SyncId);
    }
#endif
#if defined(PTO_COMPILE_CUBE)
    __cbuf__ T* dstPtr = (__cbuf__ T*)__cce_get_tile_ptr(dst);
    wait_intra_block(PIPE_MTE2, SyncId);
    const uint32_t lenBurst = kTileNumel * sizeof(T);
    pto_copy_gm_to_cbuf_align_v2<T>(dstPtr, scratchPtr, 0, 1, lenBurst, 0, 0, true, 0, 0, 0);
    (void)tablePtr;
    (void)idxPtr;
    (void)validRow;
    (void)validCol;
    (void)tableSize;
    (void)idxRowStride;
#endif
}

template <Coalesce Mode, GatherOOB Oob, typename DstTile, typename GlobalTable, typename IdxSrc>
PTO_INTERNAL void MGatherCheckGm2L1()
{
    using T = typename DstTile::DType;

    static_assert(
        IsValidGatherDType<T>::value,
        "MGATHER A5 GM->L1 data type must be int8/uint8/int16/uint16/int32/uint32/half/bfloat16/float/"
        "hifloat8/float8_e4m3/float8_e5m2.");
    static_assert(
        std::is_same_v<typename GlobalTable::DType, __gm__ T>,
        "MGATHER A5 GM->L1 table must be a GM GlobalTensor with element type matching the destination.");
    static_assert(
        std::is_same_v<typename IdxSrc::DType, __gm__ int32_t> ||
            std::is_same_v<typename IdxSrc::DType, __gm__ uint32_t>,
        "MGATHER A5 GM->L1 indices must be a GM int32_t/uint32_t GlobalTensor.");
    static_assert(DstTile::Loc == TileType::Mat, "MGATHER A5 GM->L1 destination must be a Mat tile (L1).");
    static_assert(
        IsMGatherNZTile<DstTile>::value,
        "MGATHER A5 GM->L1 destination must be NZ (BLayout::ColMajor + SLayout::RowMajor + "
        "SFractalSize=512).");
    static_assert(GlobalTable::layout == Layout::ND, "MGATHER A5 GM->L1 table must use Layout::ND.");
    static_assert(
        DstTile::Cols % (C0_SIZE_BYTE / sizeof(T)) == 0,
        "MGATHER A5 GM->L1 destination tile Cols must be a multiple of C0 (= 32 / sizeof(T)).");
    static_assert(
        DstTile::Rows % FRACTAL_NZ_ROW == 0,
        "MGATHER A5 GM->L1 destination tile Rows must be a multiple of FRACTAL_NZ_ROW (16).");
    if constexpr (Mode == Coalesce::Row) {
        static_assert(sizeof(T) <= 4, "MGATHER A5 GM->L1 Coalesce::Row supports b8/b16/b32 element types.");
    }
}

template <Coalesce Mode, typename TileDst, typename GlobalTable, typename TileIdx>
PTO_INTERNAL void MGatherCheck(const TileDst& dst, const GlobalTable& table, const TileIdx& indices)
{
    using T = typename TileDst::DType;
    using TIdx = typename TileIdx::DType;

    static_assert(
        IsValidGatherDType<T>::value,
        "MGATHER data type must be int8/uint8/int16/uint16/int32/uint32/half/bfloat16/float/"
        "hifloat8/float8_e4m3/float8_e5m2.");

    static_assert(
        std::is_same_v<TIdx, int32_t> || std::is_same_v<TIdx, uint32_t>,
        "MGATHER index type must be int32_t or uint32_t.");

    static_assert(
        std::is_same_v<typename GlobalTable::DType, __gm__ T>,
        "MGATHER source table must be a GM GlobalTensor with element type matching the destination tile.");

    static_assert(TileDst::Loc == TileType::Vec, "MGATHER destination must be a Vec tile (UB).");
    static_assert(TileIdx::Loc == TileType::Vec, "MGATHER indices must be a Vec tile (UB).");

    constexpr int kDstValidR = TileDst::ValidRow;
    constexpr int kDstValidC = TileDst::ValidCol;
    constexpr int kIdxValidR = TileIdx::ValidRow;
    constexpr int kIdxValidC = TileIdx::ValidCol;

    using ShapeType = typename GlobalTable::Shape;
    constexpr int64_t kTableCols = ShapeType::staticShape[4];

    if constexpr (Mode == Coalesce::Row) {
        if constexpr (kDstValidR > 0 && kDstValidC > 0) {
            static_assert(
                kDstValidR >= 1 && kDstValidC >= 1,
                "MGATHER Coalesce::Row requires non-empty valid destination shape [R, C].");
        }
        if constexpr (kDstValidR > 0 && kIdxValidR > 0 && kIdxValidC > 0) {
            static_assert(
                (kIdxValidR == 1 && kIdxValidC == kDstValidR) || (kIdxValidR == kDstValidR && kIdxValidC == 1),
                "MGATHER Coalesce::Row requires index tile valid shape [1, R] or [R, 1] matching TileDst::ValidRow.");
        }
        if constexpr (kDstValidC > 0 && kTableCols > 0) {
            static_assert(
                kTableCols == kDstValidC,
                "MGATHER Coalesce::Row requires GlobalTensor inner dim (Shape[4]) == TileDst::ValidCol.");
        }
    } else {
        if constexpr (kDstValidR > 0 && kIdxValidR > 0) {
            static_assert(
                kIdxValidR == kDstValidR,
                "MGATHER Coalesce::Elem requires index tile ValidRow == destination tile ValidRow.");
        }
        if constexpr (kDstValidC > 0 && kIdxValidC > 0) {
            static_assert(
                kIdxValidC == kDstValidC,
                "MGATHER Coalesce::Elem requires index tile ValidCol == destination tile ValidCol.");
        }
        if constexpr (kDstValidR > 0 && kDstValidC > 0) {
            static_assert(
                kDstValidR >= 1 && kDstValidC >= 1,
                "MGATHER Coalesce::Elem requires non-empty valid destination shape.");
        }
    }
}

template <
    Coalesce Mode = Coalesce::Row, GatherOOB Oob = GatherOOB::Undefined, typename TileDst, typename GlobalTable,
    typename TileIdx>
PTO_INTERNAL void MGATHER_IMPL(TileDst& dst, GlobalTable& table, TileIdx& indices)
{
    using T = typename TileDst::DType;

    if constexpr (TileDst::Loc == TileType::Mat) {
        MGatherCheckGm2L1<Coalesce::Row, Oob, TileDst, GlobalTable, TileIdx>();
        using TIdx = std::conditional_t<std::is_same_v<typename TileIdx::DType, __gm__ uint32_t>, uint32_t, int32_t>;
        __gm__ const T* tablePtr = reinterpret_cast<__gm__ const T*>(table.data());
        __gm__ const TIdx* idxPtr = reinterpret_cast<__gm__ const TIdx*>(indices.data());
        const uint32_t validRow = dst.GetValidRow();
        const uint32_t validCol = dst.GetValidCol();
        const uint32_t tableRows = static_cast<uint32_t>(
            table.GetShape(GlobalTensorDim::DIM_0) * table.GetShape(GlobalTensorDim::DIM_1) *
            table.GetShape(GlobalTensorDim::DIM_2) * table.GetShape(GlobalTensorDim::DIM_3));
        const uint32_t tableRowStride = static_cast<uint32_t>(table.GetStride(GlobalTensorDim::DIM_3));
        MGatherGm2L1RowImpl<Oob, T, TIdx, TileDst>(
            dst.data(), tablePtr, idxPtr, validRow, validCol, tableRows, tableRowStride);
        return;
    } else {
        using TIdx = typename TileIdx::DType;

        MGatherCheck<Mode>(dst, table, indices);

        __gm__ const T* tablePtr = reinterpret_cast<__gm__ const T*>(table.data());

        constexpr int kDstValidRowS = TileDst::ValidRow;
        constexpr int kDstValidColS = TileDst::ValidCol;
        constexpr uint32_t kValidRowsT = (kDstValidRowS > 0) ? static_cast<uint32_t>(kDstValidRowS) : 0u;
        constexpr uint32_t kValidColsT = (kDstValidColS > 0) ? static_cast<uint32_t>(kDstValidColS) : 0u;

        const uint32_t validRows = dst.GetValidRow();
        const uint32_t validCols = dst.GetValidCol();

        if constexpr (Mode == Coalesce::Row) {
            using TableShape = typename GlobalTable::Shape;
            constexpr int64_t kTableRowsS = TableShape::staticShape[3];
            constexpr uint32_t kTableRowsT = (kTableRowsS > 0) ? static_cast<uint32_t>(kTableRowsS) : 0u;
            const uint32_t tableRows = static_cast<uint32_t>(table.GetShape(GlobalTensorDim::DIM_3));
            MGatherRowImpl<T, TIdx, Oob, kValidRowsT, kValidColsT, kTableRowsT, TileDst, TileIdx>(
                dst.data(), tablePtr, indices.data(), validRows, validCols, tableRows);
        } else {
            using TableShape = typename GlobalTable::Shape;
            constexpr int64_t kTS0 = TableShape::staticShape[0];
            constexpr int64_t kTS1 = TableShape::staticShape[1];
            constexpr int64_t kTS2 = TableShape::staticShape[2];
            constexpr int64_t kTS3 = TableShape::staticShape[3];
            constexpr int64_t kTS4 = TableShape::staticShape[4];
            constexpr bool kAllStatic = (kTS0 > 0) && (kTS1 > 0) && (kTS2 > 0) && (kTS3 > 0) && (kTS4 > 0);
            constexpr uint32_t kTableSizeT = kAllStatic ? static_cast<uint32_t>(kTS0 * kTS1 * kTS2 * kTS3 * kTS4) : 0u;
            const uint32_t tableSize = static_cast<uint32_t>(
                table.GetShape(GlobalTensorDim::DIM_0) * table.GetShape(GlobalTensorDim::DIM_1) *
                table.GetShape(GlobalTensorDim::DIM_2) * table.GetShape(GlobalTensorDim::DIM_3) *
                table.GetShape(GlobalTensorDim::DIM_4));
            if constexpr (TileDst::ValidRow == 1 && TileDst::ValidCol == 1) {
                MGatherScalarImpl<T, TIdx, Oob, TileDst, TileIdx>(dst.data(), tablePtr, indices.data(), tableSize);
            } else {
                MGatherElemImpl<T, TIdx, Oob, kValidRowsT, kValidColsT, kTableSizeT, TileDst, TileIdx>(
                    dst.data(), tablePtr, indices.data(), validRows, validCols, tableSize);
            }
        }
    }
}

template <
    Coalesce Mode = Coalesce::Elem, GatherOOB Oob = GatherOOB::Undefined, typename TileDst, typename GlobalTable,
    typename IdxSrc, typename GlobalScratch>
PTO_INTERNAL void MGATHER_IMPL(TileDst& dst, GlobalTable& table, IdxSrc& indices, GlobalScratch& scratch)
{
    using T = typename TileDst::DType;

    MGatherCheckGm2L1<Coalesce::Elem, Oob, TileDst, GlobalTable, IdxSrc>();
    static_assert(
        std::is_same_v<typename GlobalScratch::DType, __gm__ T>,
        "MGATHER A5 GM->L1 scratch must be a GM GlobalTensor with element type matching the destination.");

    using TIdx = std::conditional_t<std::is_same_v<typename IdxSrc::DType, __gm__ uint32_t>, uint32_t, int32_t>;
    __gm__ const T* tablePtr = reinterpret_cast<__gm__ const T*>(table.data());
    __gm__ const TIdx* idxPtr = reinterpret_cast<__gm__ const TIdx*>(indices.data());
    __gm__ T* scratchPtr = reinterpret_cast<__gm__ T*>(scratch.data());

    const uint32_t validRow = dst.GetValidRow();
    const uint32_t validCol = dst.GetValidCol();
    const uint32_t tableSize = static_cast<uint32_t>(
        table.GetShape(GlobalTensorDim::DIM_0) * table.GetShape(GlobalTensorDim::DIM_1) *
        table.GetShape(GlobalTensorDim::DIM_2) * table.GetShape(GlobalTensorDim::DIM_3) *
        table.GetShape(GlobalTensorDim::DIM_4));
    const uint32_t idxRowStride = static_cast<uint32_t>(indices.GetStride(GlobalTensorDim::DIM_3));

    MGatherGm2L1ElemImpl<Oob, T, TIdx, TileDst>(
        dst.data(), tablePtr, idxPtr, scratchPtr, validRow, validCol, tableSize, idxRowStride);
}

template <
    Coalesce Mode, GatherOOB Oob, GatherExec Exec, typename TileDst, typename GlobalTable, typename IdxSrc,
    typename GlobalScratch>
PTO_INTERNAL void MGATHER_IMPL(TileDst& dst, GlobalTable& table, IdxSrc& indices, GlobalScratch& scratch)
{
    using T = typename TileDst::DType;

    if constexpr (Exec == GatherExec::Scalar) {
        MGATHER_IMPL<Mode, Oob>(dst, table, indices, scratch);
    } else {
        static_assert(Mode == Coalesce::Elem, "MGATHER A5 GM->L1 SIMT executor is only supported for Coalesce::Elem.");
        MGatherCheckGm2L1<Coalesce::Elem, Oob, TileDst, GlobalTable, IdxSrc>();
        static_assert(
            std::is_same_v<typename GlobalScratch::DType, __gm__ T>,
            "MGATHER A5 GM->L1 scratch need GM GlobalTensor with element type matching the destination");

        using TIdx1 = std::conditional_t<std::is_same_v<typename IdxSrc::DType, __gm__ uint32_t>, uint32_t, int32_t>;
        __gm__ const T* tablePtr = reinterpret_cast<__gm__ const T*>(table.data());
        __gm__ const TIdx1* idxPtr = reinterpret_cast<__gm__ const TIdx1*>(indices.data());
        __gm__ T* scratchPtr = reinterpret_cast<__gm__ T*>(scratch.data());

        const uint32_t validRow = dst.GetValidRow();
        const uint32_t validCol = dst.GetValidCol();
        const uint32_t tableSize = static_cast<uint32_t>(
            table.GetShape(GlobalTensorDim::DIM_0) * table.GetShape(GlobalTensorDim::DIM_1) *
            table.GetShape(GlobalTensorDim::DIM_2) * table.GetShape(GlobalTensorDim::DIM_3) *
            table.GetShape(GlobalTensorDim::DIM_4));
        const uint32_t idxRowStride = static_cast<uint32_t>(indices.GetStride(GlobalTensorDim::DIM_3));

        constexpr uint8_t kSimtSyncId = 2;
        MGatherGm2L1ElemSimtImpl<Oob, T, TIdx1, TileDst, kSimtSyncId>(
            dst.data(), tablePtr, idxPtr, scratchPtr, validRow, validCol, tableSize, idxRowStride);
    }
}

#if defined(PTO_NPU_ARCH_A5) && defined(__CCE_AICORE__)
constexpr uint64_t GATHER_PAIR_REVERSED = uint64_t{1} << 62;
constexpr uint64_t GATHER_PAIR_ACTIVE = uint64_t{1} << 63;

namespace detail {

constexpr uint64_t GATHER_MAX_SOURCE_DISTANCE = (uint64_t{1} << 40) - 1;
constexpr uint64_t GATHER_PAIR_STRIDES_MASK = (uint64_t{1} << 61) - 1;
constexpr uint32_t GATHER_BATCH = 4;

template <typename TileDst, typename GlobalTable>
struct GatherDmaGeometry {
    using T = typename TileDst::DType;
    static constexpr uint64_t PACK_FACTOR = TileDst::kPackedElementsPerByte;
    static constexpr int64_t RECORD_COLS = GlobalTable::staticShape[GlobalTensorDim::DIM_4];
    static constexpr int64_t SOURCE_STRIDE = GlobalTable::staticStride[GlobalTensorDim::DIM_3];
    static constexpr int64_t TABLE_ROWS = GlobalTable::staticShape[GlobalTensorDim::DIM_3];

    static_assert(
        is_global_data_v<GlobalTable> && GlobalTable::layout == Layout::ND &&
            GlobalTable::staticShape[GlobalTensorDim::DIM_0] == 1 &&
            GlobalTable::staticShape[GlobalTensorDim::DIM_1] == 1 &&
            GlobalTable::staticShape[GlobalTensorDim::DIM_2] == 1 &&
            GlobalTable::staticStride[GlobalTensorDim::DIM_4] == 1 && RECORD_COLS > 0 &&
            (TABLE_ROWS > 0 || TABLE_ROWS == DYNAMIC) && std::is_same_v<T, typename GlobalTable::RawDType>,
        "DMA MGATHER needs an ND table of shape [1, 1, 1, rows, cols] with unit inner stride and matching dtype.");
    static_assert(
        RECORD_COLS < ((uint64_t{1} << 17) * PACK_FACTOR) / sizeof(T) && RECORD_COLS % PACK_FACTOR == 0,
        "DMA MGATHER needs a record whose byte length fits the 17-bit DMA length field.");
    static constexpr bool VALID_SOURCE_STRIDE = (SOURCE_STRIDE >= RECORD_COLS) && (SOURCE_STRIDE > 0) &&
                                                SOURCE_STRIDE % PACK_FACTOR == 0 &&
                                                SOURCE_STRIDE / PACK_FACTOR <= UINT64_MAX / sizeof(T);
    static_assert(VALID_SOURCE_STRIDE, "DMA MGATHER needs a static source row stride at least as large as the record.");

    static constexpr uint64_t RECORD_BYTES = (RECORD_COLS / PACK_FACTOR) * sizeof(T);
    static constexpr uint64_t SOURCE_STRIDE_BYTES = VALID_SOURCE_STRIDE ? (SOURCE_STRIDE / PACK_FACTOR) * sizeof(T) : 0;
    static constexpr uint64_t MAX_PAIR_ROWS =
        SOURCE_STRIDE_BYTES == 0 ? 0 : GATHER_MAX_SOURCE_DISTANCE / SOURCE_STRIDE_BYTES;
    static constexpr bool TABLE_DISTANCE_FITS = TABLE_ROWS > 0 &&
                                                static_cast<uint64_t>(TABLE_ROWS - 1) <= MAX_PAIR_ROWS;
    static constexpr bool FLAT = TileDst::Rows == 1 && TileDst::ValidCol > RECORD_COLS;

    static_assert(
        TileDst::Loc == TileType::Vec && TileDst::isRowMajor && TileDst::SFractal == SLayout::NoneBox &&
            TileDst::ValidRow > 0 &&
            ((FLAT && TileDst::ValidCol % RECORD_COLS == 0) || TileDst::ValidCol == RECORD_COLS),
        "DMA MGATHER needs a static row-major UB destination with full valid records.");

    static constexpr uint32_t RECORD_COUNT = FLAT ? TileDst::ValidCol / RECORD_COLS : TileDst::ValidRow;
    static constexpr uint64_t DST_STRIDE_BYTES = FLAT ? RECORD_BYTES : (TileDst::Cols / PACK_FACTOR) * sizeof(T);
    static constexpr uint64_t DST_STRIDE_CONFIG = DST_STRIDE_BYTES << 40;
    static constexpr uint64_t LENGTH_CONFIG = RECORD_BYTES << 25;

    static_assert(
        RECORD_BYTES % 32 == 0 && SOURCE_STRIDE_BYTES % 32 == 0 && DST_STRIDE_BYTES % 32 == 0 &&
            DST_STRIDE_BYTES < (uint64_t{1} << 21),
        "DMA MGATHER requires 32-byte aligned record lengths and strides; the UB stride must fit 21 bits.");

    PTO_INTERNAL static void copySingle(__ubuf__ uint8_t* dst, __gm__ uint8_t* src)
    {
#if defined(PTO_COMPILE_VEC)
        copy_gm_to_ubuf_align_v2(dst, src, LENGTH_CONFIG | (uint64_t{1} << 4), DST_STRIDE_CONFIG);
#endif
    }

    PTO_INTERNAL static void copyPaired(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint64_t strides)
    {
#if defined(PTO_COMPILE_VEC)
        copy_gm_to_ubuf_align_v2(dst, src, LENGTH_CONFIG | (uint64_t{2} << 4), strides);
#endif
    }

    // Check the order even when the static table size guarantees that the distance fits.
    PTO_INTERNAL static constexpr bool canPair(uint64_t first, uint64_t second)
    {
        return second >= first && (TABLE_DISTANCE_FITS || second - first <= GATHER_MAX_SOURCE_DISTANCE);
    }

    PTO_INTERNAL static void copyOrderedPair(
        __ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint64_t first, uint64_t second)
    {
        if (canPair(first, second)) {
            copyPaired(dst, src + first, DST_STRIDE_CONFIG | (second - first));
        } else {
            copySingle(dst, src + first);
            copySingle(dst + DST_STRIDE_BYTES, src + second);
        }
    }
};

template <typename Index, uint32_t Rows>
PTO_INTERNAL void checkGatherIds()
{
    using T = remove_gm_t<typename Index::DType>;
    static_assert(
        std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>, "DMA MGATHER requires int32_t or uint32_t row IDs.");
    if constexpr (is_global_data_v<Index>) {
        constexpr auto& shape = Index::staticShape;
        constexpr auto& stride = Index::staticStride;
        static_assert(
            Index::layout == Layout::ND && shape[0] == 1 && shape[1] == 1 && shape[2] == 1 &&
                ((shape[3] == 1 && shape[4] == Rows && stride[4] == 1) ||
                 (shape[3] == Rows && shape[4] == 1 && stride[3] == 1)),
            "DMA MGATHER requires a contiguous GM vector with one ID per destination record.");
    } else {
        static_assert(
            Index::Loc == TileType::Vec && Index::SFractal == SLayout::NoneBox &&
                ((Index::isRowMajor && Index::ValidRow == 1 && Index::ValidCol == Rows) ||
                 (!Index::isRowMajor && Index::ValidRow == Rows && Index::ValidCol == 1)),
            "DMA MGATHER requires a contiguous UB vector with one ID per destination record.");
    }
}

template <typename Metadata, typename Word, uint32_t Rows, uint32_t Cols>
constexpr bool isGatherMetadata =
    Metadata::Loc == TileType::Vec && Metadata::isRowMajor && Metadata::SFractal == SLayout::NoneBox &&
    Metadata::ValidRow == Rows && Metadata::ValidCol == Cols && std::is_same_v<typename Metadata::DType, Word>;

#if defined(__PTO_AUTO__) && defined(PTO_COMPILE_VEC)
// Expose the scalar use of offsets to auto-sync before the MTE2 tile function.
// Otherwise the VF's output and the next loop's ID load can share a V -> MTE2 flag.
template <typename OffsetTile>
__tf__ PTO_INTERNAL void waitGatherOffsets([[maybe_unused]] typename OffsetTile::TileDType __in__ offsets)
{
    pipe_barrier(PIPE_ALL);
}
#endif

// Load adjacent entries before issuing copies so the scalar pipe can combine UB loads.
template <bool ByteOffsets, typename Geometry, uint32_t Count, typename IndexPtr>
PTO_INTERNAL void gatherOrderedBatch(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, IndexPtr indices, uint32_t start)
{
    uint64_t offsets[Count];
#pragma unroll
    for (uint32_t i = 0; i < Count; ++i) {
        const auto value = indices[start + i];
        if constexpr (ByteOffsets) {
            offsets[i] = value;
        } else {
            offsets[i] = static_cast<uint32_t>(value) * Geometry::SOURCE_STRIDE_BYTES;
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < Count / 2; ++i) {
        Geometry::copyOrderedPair(
            dst + (start + 2 * i) * Geometry::DST_STRIDE_BYTES, src, offsets[2 * i], offsets[2 * i + 1]);
    }
    if constexpr (Count % 2 != 0) {
        Geometry::copySingle(dst + (start + Count - 1) * Geometry::DST_STRIDE_BYTES, src + offsets[Count - 1]);
    }
}

template <bool ByteOffsets, typename Geometry, typename IndexPtr>
PTO_INTERNAL void gatherOrdered(
    __ubuf__ uint8_t* dst, __gm__ uint8_t* src, IndexPtr indices, [[maybe_unused]] int64_t tableRows)
{
#ifdef _DEBUG
    // Validate the entire selection before the first payload DMA, including the tail.
    if (tableRows <= 0) {
        PTO_ASSERT(false, "DMA MGATHER requires a positive table row count.");
        return;
    }
#pragma unroll 1
    for (uint32_t i = 0; i < Geometry::RECORD_COUNT; ++i) {
        const int64_t value = indices[i];
        if constexpr (ByteOffsets) {
            constexpr uint64_t STRIDE = Geometry::SOURCE_STRIDE_BYTES;
            if (value < 0 || value % STRIDE != 0 || value / STRIDE >= static_cast<uint64_t>(tableRows)) {
                PTO_ASSERT(
                    false, "DMA MGATHER byte offset at entry %u must point to the start of a valid table row.", i);
                return;
            }
        } else if (value < 0 || value >= tableRows) {
            PTO_ASSERT(false, "DmaScalar row ID at entry %u is outside the table.", i);
            return;
        }
    }
#endif
    constexpr uint32_t BATCH = GATHER_BATCH;
    constexpr uint32_t BATCHED = Geometry::RECORD_COUNT / BATCH * BATCH;
#pragma unroll 1
    for (uint32_t i = 0; i < BATCHED; i += BATCH) {
        gatherOrderedBatch<ByteOffsets, Geometry, BATCH>(dst, src, indices, i);
    }
    if constexpr (BATCHED != Geometry::RECORD_COUNT) {
        gatherOrderedBatch<ByteOffsets, Geometry, Geometry::RECORD_COUNT - BATCHED>(dst, src, indices, BATCHED);
    }
}

template <typename TileDst, typename GlobalTable, typename GlobalIndex>
__tf__ PTO_INTERNAL OP_NAME(MGATHER) OP_TYPE(memory) void gatherGmIds(
    typename TileDst::TileDType __in__ __out__ dst, typename GlobalTable::DType __in__* table,
    typename GlobalIndex::DType __in__* indices, int64_t tableRows)
{
    using Geometry = GatherDmaGeometry<TileDst, GlobalTable>;
    auto* dstBytes = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(dst));
    gatherOrdered<false, Geometry>(dstBytes, reinterpret_cast<__gm__ uint8_t*>(table), indices, tableRows);
}

template <bool AllActive, typename Geometry, uint32_t Count, bool OddTail = false>
PTO_INTERNAL void gatherPairedBatch(
    __ubuf__ uint8_t* dst, __gm__ uint8_t* src, const __ubuf__ uint64_t* offsets, const __ubuf__ uint64_t* controls,
    uint32_t start)
{
    uint64_t first[Count];
    uint64_t control[Count];
#pragma unroll
    for (uint32_t i = 0; i < Count; ++i) {
        control[i] = controls[start + i];
        first[i] = offsets[start + i];
    }
#pragma unroll
    for (uint32_t i = 0; i < Count; ++i) {
        const uint32_t row = 2 * (start + i);
        if (AllActive || (control[i] & GATHER_PAIR_ACTIVE) != 0) {
            auto* dstRow = dst + row * Geometry::DST_STRIDE_BYTES;
            auto* srcRow = src + first[i];
            if constexpr (OddTail) {
                Geometry::copySingle(dstRow, srcRow);
            } else {
                Geometry::copyPaired(dstRow, srcRow, control[i] & GATHER_PAIR_STRIDES_MASK);
            }
        }
    }
}

template <bool AllActive, typename Geometry>
PTO_INTERNAL void gatherPaired(
    __ubuf__ uint8_t* dstBytes, __gm__ uint8_t* srcBytes, const __ubuf__ uint64_t* offsets,
    const __ubuf__ uint64_t* controls, [[maybe_unused]] int64_t tableRows)
{
    constexpr bool ODD_TAIL = Geometry::RECORD_COUNT % 2 != 0;
    constexpr uint32_t COUNT = Geometry::RECORD_COUNT / 2;
    constexpr uint32_t BATCH = GATHER_BATCH;
    constexpr uint32_t BATCHED_COUNT = COUNT / BATCH * BATCH;
#ifdef _DEBUG
    // Check descriptors before issuing any DMA, outside the unrolled copy loop.
    constexpr uint64_t STRIDE = Geometry::SOURCE_STRIDE_BYTES;
    const uint64_t rows = static_cast<uint64_t>(tableRows);
#pragma unroll 1
    for (uint32_t i = 0; i < COUNT + ODD_TAIL; ++i) {
        const uint64_t control = controls[i];
        const bool active = (control & GATHER_PAIR_ACTIVE) != 0;
        if (!active) {
            if constexpr (AllActive) {
                PTO_ASSERT(false, "DmaPaired descriptor %u is inactive with AllActive enabled.", i);
                return;
            }
            continue;
        }
        const uint64_t first = offsets[i];
        if (tableRows <= 0 || first % STRIDE != 0 || first / STRIDE >= rows) {
            PTO_ASSERT(false, "DmaPaired descriptor %u has an invalid first source row.", i);
            return;
        }
        if (i == COUNT) {
            break; // The odd tail only reads the first record.
        }
        const uint64_t distance = control & GATHER_MAX_SOURCE_DISTANCE;
        // Bound the distance in rows without overflowing the byte extent of the table.
        if (distance % STRIDE != 0 || distance / STRIDE >= rows - first / STRIDE || distance > UINT64_MAX - first) {
            PTO_ASSERT(false, "DmaPaired descriptor %u has an invalid second source row.", i);
            return;
        }
        if (((control & GATHER_PAIR_STRIDES_MASK) >> 40) != Geometry::DST_STRIDE_BYTES) {
            PTO_ASSERT(false, "DmaPaired descriptor %u has the wrong destination stride.", i);
            return;
        }
    }
#endif

    // Unrolling two complete, active batches lets the compiler pair the wide UB loads.
    // Keep one batch in the loop body when activity checks or a remainder are needed.
    constexpr uint32_t UNROLL = AllActive && COUNT % (2 * BATCH) == 0 ? 2 : 1;
#pragma unroll UNROLL
    for (uint32_t start = 0; start < BATCHED_COUNT; start += BATCH) {
        gatherPairedBatch<AllActive, Geometry, BATCH>(dstBytes, srcBytes, offsets, controls, start);
    }
    if constexpr (BATCHED_COUNT != COUNT) {
        gatherPairedBatch<AllActive, Geometry, COUNT - BATCHED_COUNT>(
            dstBytes, srcBytes, offsets, controls, BATCHED_COUNT);
    }
    if constexpr (ODD_TAIL) {
        gatherPairedBatch<AllActive, Geometry, 1, true>(dstBytes, srcBytes, offsets, controls, COUNT);
    }
}

// The destination is also an input so row padding and inactive DmaPaired records survive.
template <GatherMode Mode, bool AllActive, typename TileDst, typename GlobalTable, typename IndexTile>
__tf__ PTO_INTERNAL OP_NAME(MGATHER) OP_TYPE(memory) void gatherUbEntries(
    typename TileDst::TileDType __in__ __out__ dst, typename GlobalTable::DType __in__* table,
    typename IndexTile::TileDType __in__ entries, int64_t tableRows)
{
    using Geometry = GatherDmaGeometry<TileDst, GlobalTable>;
    auto* dstBytes = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(dst));
    auto* srcBytes = reinterpret_cast<__gm__ uint8_t*>(table);
    auto* entryPtr = __cce_get_tile_ptr(entries);
#if defined(__PTO_AUTO__) && defined(PTO_COMPILE_VEC)
    // Synchronize direct UB reads here to keep loop-carried TLOAD flags balanced.
    // DmaVector orders its VF writes in waitGatherOffsets.
    if constexpr (Mode != GatherMode::DmaVector) {
        pipe_barrier(PIPE_ALL);
    }
#endif
    if constexpr (Mode == GatherMode::DmaPaired) {
        gatherPaired<AllActive, Geometry>(dstBytes, srcBytes, entryPtr, entryPtr + IndexTile::Cols, tableRows);
    } else {
        gatherOrdered<Mode != GatherMode::DmaScalar, Geometry>(dstBytes, srcBytes, entryPtr, tableRows);
    }
}

template <uint32_t Count, uint64_t Stride>
PTO_INTERNAL void prepareGatherOffsetChunk(__ubuf__ uint32_t* src, __ubuf__ uint32_t* dst, vector_u32 strideLow)
{
    constexpr uint32_t IDS_PER_VECTOR = CCE_VL / sizeof(uint32_t);
    vector_u32 index, lane;
    MaskReg mask;
    if constexpr (Count == IDS_PER_VECTOR) {
        mask = pset_b32(PAT_ALL);
        vlds(index, src, 0, NORM);
    } else if constexpr (Count == IDS_PER_VECTOR / 2) {
        // UNPK reads half a vector into even lanes. Compact them and store only the first 32 products.
        vector_u32 unpacked, unused;
        vlds(unpacked, src, 0, UNPK_B32);
        vdintlv(index, unused, unpacked, unpacked);
        mask = pset_b32(PAT_ALL);
    } else {
        // Normal vector loads have a full-vector footprint. Gather only the live IDs in the tail.
        uint32_t lanes = Count;
        mask = plt_b32(lanes, POST_UPDATE);
        vci((vector_s32&)lane, 0, INC_ORDER);
        vgather2(index, src, lane, mask);
    }

    vector_u32 low, high;
    vmull(low, high, index, strideLow, mask);
    if constexpr (Stride > UINT32_MAX) {
        // Add the high half of the stride's contribution at bit 32.
        vector_s32 strideHigh;
        vbr(strideHigh, static_cast<int32_t>(Stride >> 32));
        vmula((vector_s32&)high, (vector_s32&)index, strideHigh, mask, MODE_ZEROING);
    }
    if constexpr (Count == IDS_PER_VECTOR) {
        // INTLV_B32 writes both vectors in full, even with a partial predicate.
        vsts(low, high, dst, 0, INTLV_B32, mask);
    } else if constexpr (Count == IDS_PER_VECTOR / 2) {
        vector_u32 packed, unused;
        vintlv(packed, unused, low, high);
        vsts(packed, dst, 0, NORM_B32, mask);
    } else {
        // Reuse the live ID lanes to write only words 2*i and 2*i+1, even at the end of UB.
        vector_u32 lowWord, highWord;
        pto_vshls(lowWord, lane, uint32_t{1}, mask);
        vadds(highWord, lowWord, 1u, mask, MODE_ZEROING);
        vscatter(low, dst, lowWord, mask);
        vscatter(high, dst, highWord, mask);
    }
}

template <typename Geometry, typename IdxTile, typename OffsetTile>
__tf__ PTO_INTERNAL void prepareGatherOffsets(
    typename IdxTile::TileDType __in__ ids, typename OffsetTile::TileDType __out__ offsets)
{
#if defined(PTO_COMPILE_VEC)
    constexpr uint32_t IDS_PER_VECTOR = CCE_VL / sizeof(uint32_t);
    constexpr uint16_t FULL_CHUNKS = Geometry::RECORD_COUNT / IDS_PER_VECTOR;
    constexpr uint32_t FULL_ROWS = FULL_CHUNKS * IDS_PER_VECTOR;
    constexpr uint32_t TAIL_ROWS = Geometry::RECORD_COUNT % IDS_PER_VECTOR;
    auto* src = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(ids));
    auto* dst = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(offsets));
    __VEC_SCOPE__
    {
        vector_u32 strideLow;
        vbr(strideLow, static_cast<uint32_t>(Geometry::SOURCE_STRIDE_BYTES));
        for (uint16_t chunk = 0; chunk < FULL_CHUNKS; ++chunk) {
            const uint32_t row = chunk * IDS_PER_VECTOR;
            prepareGatherOffsetChunk<IDS_PER_VECTOR, Geometry::SOURCE_STRIDE_BYTES>(
                src + row, dst + 2 * row, strideLow);
        }
        if constexpr (TAIL_ROWS != 0) {
            prepareGatherOffsetChunk<TAIL_ROWS, Geometry::SOURCE_STRIDE_BYTES>(
                src + FULL_ROWS, dst + 2 * FULL_ROWS, strideLow);
        }
    }
#endif
}

template <typename GlobalTable>
PTO_INTERNAL int64_t gatherTableRows([[maybe_unused]] GlobalTable& table)
{
#ifdef _DEBUG
    return table.GetShape(GlobalTensorDim::DIM_3);
#else
    return 0;
#endif
}

} // namespace detail

template <GatherMode Mode, bool AllActive, typename TileDst, typename GlobalTable, typename Index>
PTO_INTERNAL void MGATHER_DMA_IMPL(TileDst& dst, GlobalTable& table, Index& idx)
{
    using Geometry = detail::GatherDmaGeometry<TileDst, GlobalTable>;
    using IndexData = std::remove_cv_t<Index>;
    constexpr bool IS_UB_TILE = is_tile_data_v<std::remove_const_t<Index>>;
    const int64_t tableRows = detail::gatherTableRows(table);
    if constexpr (is_global_data_v<IndexData>) {
        if constexpr (Mode != GatherMode::DmaScalar) {
            static_assert(Mode == GatherMode::DmaScalar, "Only DmaScalar accepts a GM index tensor.");
        } else if constexpr (!is_global_data_v<Index>) {
            static_assert(is_global_data_v<Index>, "DmaScalar needs a non-const, non-volatile GM index tensor.");
        } else {
            detail::checkGatherIds<IndexData, Geometry::RECORD_COUNT>();
            detail::gatherGmIds<TileDst, GlobalTable, Index>(dst.data(), table.data(), idx.data(), tableRows);
        }
    } else if constexpr (IS_UB_TILE) {
        constexpr bool VALID = Mode == GatherMode::DmaScalar ||
                               (Mode == GatherMode::DmaOffsets &&
                                detail::isGatherMetadata<IndexData, int64_t, 1, Geometry::RECORD_COUNT>) ||
                               (Mode == GatherMode::DmaPaired &&
                                detail::isGatherMetadata<IndexData, uint64_t, 2, (Geometry::RECORD_COUNT + 1) / 2>);
        if constexpr (VALID) {
            if constexpr (Mode == GatherMode::DmaScalar) {
                detail::checkGatherIds<IndexData, Geometry::RECORD_COUNT>();
            }
            detail::gatherUbEntries<Mode, AllActive, TileDst, GlobalTable, Index>(
                dst.data(), table.data(), idx.data(), tableRows);
        } else {
            static_assert(
                VALID, "DMA MGATHER requires a row-major UB tile of the specified metadata type and valid shape.");
        }
    } else {
        static_assert(IS_UB_TILE, "DMA MGATHER needs a non-volatile UB tile or a GM index tensor.");
    }
}

template <event_t OffsetSyncEventId, typename TileDst, typename GlobalTable, typename IndexTile, typename OffsetTile>
PTO_INTERNAL void MGATHER_DMA_IMPL(TileDst& dst, GlobalTable& table, IndexTile& idx, OffsetTile& tmp)
{
    using Geometry = detail::GatherDmaGeometry<TileDst, GlobalTable>;
    using IndexData = std::remove_const_t<IndexTile>;
    if constexpr (!is_tile_data_v<IndexData>) {
        static_assert(is_tile_data_v<IndexData>, "DmaVector needs IDs in UB. Use TLOAD to stage GM indices.");
    } else if constexpr (!detail::isGatherMetadata<OffsetTile, int64_t, 1, Geometry::RECORD_COUNT>) {
        static_assert(
            (detail::isGatherMetadata<OffsetTile, int64_t, 1, Geometry::RECORD_COUNT>),
            "DmaVector needs a row-major UB scratch tile with one int64_t offset per row.");
    } else {
        detail::checkGatherIds<IndexData, Geometry::RECORD_COUNT>();
        detail::prepareGatherOffsets<Geometry, IndexTile, OffsetTile>(idx.data(), tmp.data());
#if defined(__PTO_AUTO__) && defined(PTO_COMPILE_VEC)
        detail::waitGatherOffsets<OffsetTile>(tmp.data());
#elif defined(PTO_COMPILE_VEC)
        PtoSetWaitFlag<PIPE_V, PIPE_S>(OffsetSyncEventId, OffsetSyncEventId);
#endif
        detail::gatherUbEntries<GatherMode::DmaVector, false, TileDst, GlobalTable, OffsetTile>(
            dst.data(), table.data(), tmp.data(), detail::gatherTableRows(table));
    }
}

#endif // PTO_NPU_ARCH_A5 && __CCE_AICORE__

} // namespace pto

#endif // MGATHER_HPP
