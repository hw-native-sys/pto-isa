/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TCONCAT_HPP
#define TCONCAT_HPP

#include <pto/common/constants.hpp>
#include <pto/common/utils.hpp>

namespace pto {
template <typename TileDataD, typename TileDataS0, typename TileDataS1>
__tf__ PTO_INTERNAL void TConcatImpl(
    typename TileDataD::TileDType __out__ dst, typename TileDataS0::TileDType __in__ src0,
    typename TileDataS1::TileDType __in__ src1, unsigned validRow, unsigned validCol0, unsigned validCol1)
{
    using TD = typename TileDataD::DType;
    using TS0 = typename TileDataS0::DType;
    using TS1 = typename TileDataS1::DType;

    __ubuf__ TD* dstPtr = (__ubuf__ TD*)__cce_get_tile_ptr(dst);
    __ubuf__ TS0* src0Ptr = (__ubuf__ TS0*)__cce_get_tile_ptr(src0);
    __ubuf__ TS1* src1Ptr = (__ubuf__ TS1*)__cce_get_tile_ptr(src1);

    constexpr unsigned elementsPerBlock = BLOCK_BYTE_SIZE / sizeof(TD);
    constexpr unsigned dstRowStride = TileDataD::RowStride;
    constexpr unsigned src0RowStride = TileDataS0::RowStride;
    constexpr unsigned src1RowStride = TileDataS1::RowStride;

    unsigned src0BlockLen = (validCol0 * sizeof(TD) + BLOCK_BYTE_SIZE - 1) / BLOCK_BYTE_SIZE;
    unsigned src1BlockLen = (validCol1 * sizeof(TD) + BLOCK_BYTE_SIZE - 1) / BLOCK_BYTE_SIZE;
    unsigned src0Gap = (TileDataS0::Cols * sizeof(TD) + BLOCK_BYTE_SIZE - 1) / BLOCK_BYTE_SIZE - src0BlockLen;
    unsigned dstGap = (TileDataD::Cols * sizeof(TD) + BLOCK_BYTE_SIZE - 1) / BLOCK_BYTE_SIZE - src0BlockLen;
    for (int i = 0; i < validRow; i++) {
        pto_copy_ubuf_to_ubuf(dstPtr + i * dstRowStride, src0Ptr + i * src0RowStride, 1, src0BlockLen, src0Gap, dstGap);
    }

    bool isAligned = (validCol0 % elementsPerBlock) == 0;
    if (isAligned) {
        unsigned src1AlignedBlockLen = (validCol1 * sizeof(TD)) / BLOCK_BYTE_SIZE;
        unsigned src1TailLen = validCol1 - src1AlignedBlockLen * elementsPerBlock;
        if (src1AlignedBlockLen > 0) {
            unsigned src1Gap =
                (TileDataS1::Cols * sizeof(TD) + BLOCK_BYTE_SIZE - 1) / BLOCK_BYTE_SIZE - src1AlignedBlockLen;
            dstGap = (TileDataD::Cols * sizeof(TD) + BLOCK_BYTE_SIZE - 1) / BLOCK_BYTE_SIZE - src1AlignedBlockLen;
            for (int i = 0; i < validRow; i++) {
                pto_copy_ubuf_to_ubuf(
                    dstPtr + i * dstRowStride + validCol0, src1Ptr + i * src1RowStride, 1, src1AlignedBlockLen, src1Gap,
                    dstGap);
            }
        }
        if (src1TailLen > 0) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            for (unsigned i = 0; i < validRow; i++) {
                for (unsigned j = 0; j < src1TailLen; j++) {
                    dstPtr[i * dstRowStride + validCol0 + src1AlignedBlockLen * elementsPerBlock + j] =
                        src1Ptr[i * src1RowStride + src1AlignedBlockLen * elementsPerBlock + j];
                }
            }
        }
    } else {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        for (unsigned i = 0; i < validRow; i++) {
            for (unsigned j = 0; j < validCol1; j++) {
                dstPtr[i * dstRowStride + validCol0 + j] = src1Ptr[i * src1RowStride + j];
            }
        }
    }
}

template <typename TileDataD, typename TileDataS0, typename TileDataS1>
PTO_INTERNAL void TCONCAT_IMPL(TileDataD& dst, TileDataS0& src0, TileDataS1& src1)
{
    using TD = typename TileDataD::DType;
    using TS0 = typename TileDataS0::DType;
    using TS1 = typename TileDataS1::DType;

    static_assert(
        std::is_same<TD, TS0>::value && std::is_same<TD, TS1>::value,
        "TCONCAT: Data type of dst, src0 and src1 must be the same.");
    static_assert(
        std::is_same<TD, int32_t>::value || std::is_same<TD, int16_t>::value || std::is_same<TD, int8_t>::value ||
            std::is_same<TD, uint32_t>::value || std::is_same<TD, uint16_t>::value ||
            std::is_same<TD, uint8_t>::value || std::is_same<TD, half>::value || std::is_same<TD, float16_t>::value ||
            std::is_same<TD, float32_t>::value || std::is_same<TD, bfloat16_t>::value,
        "TCONCAT: Invalid data type.");
    static_assert(
        TileDataD::Loc == TileType::Vec && TileDataS0::Loc == TileType::Vec && TileDataS1::Loc == TileType::Vec,
        "TCONCAT: TileType of src and dst tiles must be TileType::Vec.");
    static_assert(
        TileDataD::ValidRow <= TileDataD::Rows && TileDataS0::ValidRow <= TileDataS0::Rows &&
            TileDataS1::ValidRow <= TileDataS1::Rows,
        "TCONCAT: Number of valid rows must not be greater than number of tile rows.");

    unsigned validRow = dst.GetValidRow();
    unsigned validCol0 = src0.GetValidCol();
    unsigned validCol1 = src1.GetValidCol();

    PTO_ASSERT(validRow == src0.GetValidRow(), "TCONCAT: validRow of src0 must match dst.");
    PTO_ASSERT(validRow == src1.GetValidRow(), "TCONCAT: validRow of src1 must match dst.");
    PTO_ASSERT(validCol0 + validCol1 <= TileDataD::Cols, "TCONCAT: Total columns exceed dst capacity.");

    TConcatImpl<TileDataD, TileDataS0, TileDataS1>(
        dst.data(), src0.data(), src1.data(), validRow, validCol0, validCol1);
}

template <pipe_t SrcPipe, pipe_t DstPipe>
PTO_INTERNAL void SetWaitFlag()
{
    set_flag(SrcPipe, DstPipe, EVENT_ID0);
    wait_flag(SrcPipe, DstPipe, EVENT_ID0);
}

template <typename CopyPtr, unsigned elementsPerRepeat, unsigned maxRepeats, typename DataT>
PTO_INTERNAL void CopyRowVcopy(__ubuf__ DataT* dst, __ubuf__ DataT* src, unsigned elemCount)
{
    constexpr unsigned copyTypeElemSize = (sizeof(DataT) == sizeof(int32_t)) ? sizeof(int32_t) : sizeof(int16_t);
    // 1-byte tiles use 16-bit vcopy; copy only even bytes so the trailing odd byte never clobbers dst[elemCount].
    unsigned copyCount = (sizeof(DataT) == sizeof(int8_t)) ? (elemCount & ~1u) : elemCount;
    unsigned repeatCount = copyCount / elementsPerRepeat;
    unsigned maskNum = (copyCount - repeatCount * elementsPerRepeat) * sizeof(DataT) / copyTypeElemSize;

    if constexpr (maxRepeats > REPEAT_MAX) {
        while (repeatCount > 0) {
            unsigned chunk = repeatCount > REPEAT_MAX ? REPEAT_MAX : repeatCount;
            vcopy(reinterpret_cast<CopyPtr>(dst), reinterpret_cast<CopyPtr>(src), chunk, 1, 1, 8, 8);
            dst += chunk * elementsPerRepeat;
            src += chunk * elementsPerRepeat;
            repeatCount -= chunk;
        }
    } else if (repeatCount > 0) {
        vcopy(reinterpret_cast<CopyPtr>(dst), reinterpret_cast<CopyPtr>(src), repeatCount, 1, 1, 8, 8);
        dst += repeatCount * elementsPerRepeat;
        src += repeatCount * elementsPerRepeat;
    }
    if (maskNum > 0) {
        SetContinuousMask(maskNum);
        vcopy(reinterpret_cast<CopyPtr>(dst), reinterpret_cast<CopyPtr>(src), 1, 1, 1, 8, 8);
        set_vector_mask(-1, -1);
    }
}

template <typename CopyPtr, unsigned elementsPerBlock, unsigned elementsPerRepeat, unsigned maxRepeats, typename DataT>
PTO_INTERNAL bool CopySrc1Row(
    __ubuf__ DataT* dstRow, __ubuf__ DataT* src0Row, __ubuf__ DataT* src1Row, unsigned src0Num, unsigned src1Num)
{
    if ((src0Num % elementsPerBlock) == 0) {
        CopyRowVcopy<CopyPtr, elementsPerRepeat, maxRepeats>(dstRow + src0Num, src1Row, src1Num);
        if constexpr (sizeof(DataT) == sizeof(int8_t)) {
            if ((src1Num & 1u) != 0u) {
                SetWaitFlag<PIPE_V, PIPE_S>();
                dstRow[src0Num + src1Num - 1] = src1Row[src1Num - 1];
                return true;
            }
        }
        return false;
    }
    SetWaitFlag<PIPE_V, PIPE_S>();
    if constexpr (sizeof(DataT) == sizeof(int8_t)) {
        if ((src0Num & 1u) != 0u) {
            dstRow[src0Num - 1] = src0Row[src0Num - 1];
        }
    }
    for (unsigned j = 0; j < src1Num; j++) {
        dstRow[src0Num + j] = src1Row[j];
    }
    return true;
}

template <
    typename DstTile, typename Src0Tile, typename Src1Tile, typename DstIdxTile, typename Src0IdxTile,
    typename Src1IdxTile, unsigned elementsPerBlock, unsigned elementsPerRepeat, unsigned dstStride,
    unsigned src0Stride, unsigned src1Stride, unsigned dstIdxStride, unsigned idx0Stride, unsigned idx1Stride,
    bool NeedCntDstIdx = false>
__tf__ PTO_INTERNAL void TConcatIdx(
    typename DstTile::TileDType __out__ dst, typename Src0Tile::TileDType __in__ src0,
    typename Src1Tile::TileDType __in__ src1, typename DstIdxTile::TileDType __out__ dstIdx,
    typename Src0IdxTile::TileDType __in__ idx0, typename Src1IdxTile::TileDType __in__ idx1, unsigned validRow,
    unsigned dstValidCol)
{
    using dataType = typename DstTile::DType;
    using idxType = typename Src0IdxTile::DType;
    using copyType = std::conditional_t<sizeof(dataType) == sizeof(int32_t), __ubuf__ int32_t*, __ubuf__ int16_t*>;
    constexpr unsigned maxRepeats = DstTile::Cols / elementsPerRepeat;

    __ubuf__ dataType* dstPtr = (__ubuf__ dataType*)__cce_get_tile_ptr(dst);
    __ubuf__ dataType* src0Ptr = (__ubuf__ dataType*)__cce_get_tile_ptr(src0);
    __ubuf__ dataType* src1Ptr = (__ubuf__ dataType*)__cce_get_tile_ptr(src1);
    __ubuf__ idxType* idx0Ptr = (__ubuf__ idxType*)__cce_get_tile_ptr(idx0);
    __ubuf__ idxType* idx1Ptr = (__ubuf__ idxType*)__cce_get_tile_ptr(idx1);
    __ubuf__ idxType* dstIdxPtr = NeedCntDstIdx ? (__ubuf__ idxType*)__cce_get_tile_ptr(dstIdx) : nullptr;

    SetWaitFlag<PIPE_MTE2, PIPE_S>();
    SetWaitFlag<PIPE_V, PIPE_S>();
    bool hasScalarDstWrite = NeedCntDstIdx && (validRow > 0);
    for (unsigned i = 0; i < validRow; i++) {
        unsigned idx0Num = *(idx0Ptr + i * idx0Stride) / sizeof(idxType);
        unsigned idx1Num = *(idx1Ptr + i * idx1Stride) / sizeof(idxType);
        unsigned src0Num = idx0Num < dstValidCol ? idx0Num : dstValidCol;
        unsigned src1Num = idx1Num < (dstValidCol - src0Num) ? idx1Num : (dstValidCol - src0Num);
        if constexpr (NeedCntDstIdx) {
            *(dstIdxPtr + i * dstIdxStride) = static_cast<idxType>((src0Num + src1Num) * sizeof(idxType));
        }

        __ubuf__ dataType* dstRow = dstPtr + i * dstStride;
        __ubuf__ dataType* src0Row = src0Ptr + i * src0Stride;
        __ubuf__ dataType* src1Row = src1Ptr + i * src1Stride;
        CopyRowVcopy<copyType, elementsPerRepeat, maxRepeats>(dstRow, src0Row, src0Num);
        if (CopySrc1Row<copyType, elementsPerBlock, elementsPerRepeat, maxRepeats>(
                dstRow, src0Row, src1Row, src0Num, src1Num)) {
            hasScalarDstWrite = true;
        }
    }
    if (hasScalarDstWrite) {
        SetWaitFlag<PIPE_S, PIPE_V>();
        SetWaitFlag<PIPE_S, PIPE_MTE3>();
    }
}

template <typename DstTile, typename Src0Tile, typename Src1Tile, typename Src0IdxTile, typename Src1IdxTile>
PTO_INTERNAL void TConcatIdxCheck()
{
    using dataType = typename DstTile::DType;
    using idxType = typename Src0IdxTile::DType;

    static_assert(
        std::is_same<dataType, typename Src0Tile::DType>::value &&
            std::is_same<dataType, typename Src1Tile::DType>::value,
        "TCONCAT: Data type of dst, src0 and src1 must be the same.");
    static_assert(
        std::is_same<idxType, typename Src1IdxTile::DType>::value,
        "TCONCAT: Data type of src0Idx and src1Idx must be the same.");
    static_assert(
        std::is_same<dataType, int32_t>::value || std::is_same<dataType, int16_t>::value ||
            std::is_same<dataType, int8_t>::value || std::is_same<dataType, uint32_t>::value ||
            std::is_same<dataType, uint16_t>::value || std::is_same<dataType, uint8_t>::value ||
            std::is_same<dataType, half>::value || std::is_same<dataType, float32_t>::value ||
            std::is_same<dataType, bfloat16_t>::value,
        "TCONCAT: Invalid data type.");
    static_assert(
        std::is_same<idxType, int32_t>::value || std::is_same<idxType, int16_t>::value ||
            std::is_same<idxType, int8_t>::value || std::is_same<idxType, uint32_t>::value ||
            std::is_same<idxType, uint16_t>::value || std::is_same<idxType, uint8_t>::value,
        "TCONCAT: Invalid data type of src0Idx.");
    static_assert(
        DstTile::Loc == TileType::Vec && Src0Tile::Loc == TileType::Vec && Src1Tile::Loc == TileType::Vec,
        "TCONCAT: TileType of src and dst tiles must be TileType::Vec.");
    static_assert(
        DstTile::ValidRow <= DstTile::Rows && Src0Tile::ValidRow <= Src0Tile::Rows &&
            Src1Tile::ValidRow <= Src1Tile::Rows,
        "TCONCAT: Number of valid rows must not be greater than number of tile rows.");
}

template <typename DstTile, typename Src0Tile, typename Src1Tile, typename Src0IdxTile, typename Src1IdxTile>
PTO_INTERNAL void TCONCAT_IMPL(DstTile& dst, Src0Tile& src0, Src1Tile& src1, Src0IdxTile& src0Idx, Src1IdxTile& src1Idx)
{
    TConcatIdxCheck<DstTile, Src0Tile, Src1Tile, Src0IdxTile, Src1IdxTile>();

    unsigned validRow = dst.GetValidRow();
    unsigned dstValidCol = dst.GetValidCol();
    constexpr unsigned elementsPerBlock = BLOCK_BYTE_SIZE / sizeof(typename DstTile::DType);
    constexpr unsigned elementsPerRepeat = REPEAT_BYTE / sizeof(typename DstTile::DType);
    constexpr unsigned dstStride = DstTile::RowStride;
    constexpr unsigned src0Stride = Src0Tile::RowStride;
    constexpr unsigned src1Stride = Src1Tile::RowStride;
    constexpr unsigned idx0Stride = Src0IdxTile::RowStride;
    constexpr unsigned idx1Stride = Src1IdxTile::RowStride;

    PTO_ASSERT(validRow == src0.GetValidRow(), "TCONCAT: validRow of src0 must match dst.");
    PTO_ASSERT(validRow == src1.GetValidRow(), "TCONCAT: validRow of src1 must match dst.");

    TConcatIdx<
        DstTile, Src0Tile, Src1Tile, Src0IdxTile, Src0IdxTile, Src1IdxTile, elementsPerBlock, elementsPerRepeat,
        dstStride, src0Stride, src1Stride, idx0Stride, idx0Stride, idx1Stride>(
        dst.data(), src0.data(), src1.data(), src0Idx.data(), src0Idx.data(), src1Idx.data(), validRow, dstValidCol);
}

template <
    typename DstTile, typename Src0Tile, typename Src1Tile, typename DstIdxTile, typename Src0IdxTile,
    typename Src1IdxTile>
PTO_INTERNAL void TCONCAT_IMPL(
    DstTile& dst, Src0Tile& src0, Src1Tile& src1, DstIdxTile& dstIdx, Src0IdxTile& src0Idx, Src1IdxTile& src1Idx)
{
    TConcatIdxCheck<DstTile, Src0Tile, Src1Tile, Src0IdxTile, Src1IdxTile>();
    static_assert(
        std::is_same<typename DstIdxTile::DType, typename Src0IdxTile::DType>::value,
        "TCONCAT: Data type of src0Idx and dstIdx must be the same.");

    unsigned validRow = dst.GetValidRow();
    unsigned dstValidCol = dst.GetValidCol();

    PTO_ASSERT(validRow == src0.GetValidRow(), "TCONCAT: validRow of src0 must match dst.");
    PTO_ASSERT(validRow == src1.GetValidRow(), "TCONCAT: validRow of src1 must match dst.");
    PTO_ASSERT(dstIdx.GetValidCol() == 1, "TCONCAT: validCol of dstIdx must match 1.");

    constexpr unsigned elementsPerBlock = BLOCK_BYTE_SIZE / sizeof(typename DstTile::DType);
    constexpr unsigned elementsPerRepeat = REPEAT_BYTE / sizeof(typename DstTile::DType);
    constexpr unsigned dstStride = DstTile::RowStride;
    constexpr unsigned src0Stride = Src0Tile::RowStride;
    constexpr unsigned src1Stride = Src1Tile::RowStride;
    constexpr unsigned idx0Stride = Src0IdxTile::RowStride;
    constexpr unsigned idx1Stride = Src1IdxTile::RowStride;
    constexpr unsigned dstIdxStride = DstIdxTile::RowStride;

    TConcatIdx<
        DstTile, Src0Tile, Src1Tile, DstIdxTile, Src0IdxTile, Src1IdxTile, elementsPerBlock, elementsPerRepeat,
        dstStride, src0Stride, src1Stride, dstIdxStride, idx0Stride, idx1Stride, true>(
        dst.data(), src0.data(), src1.data(), dstIdx.data(), src0Idx.data(), src1Idx.data(), validRow, dstValidCol);
}
} // namespace pto

#endif
