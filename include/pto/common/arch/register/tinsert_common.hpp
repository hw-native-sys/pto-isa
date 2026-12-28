/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

/**
 * @file tinsert_common.hpp
 * @brief Common TINSERT Vec→Vec helpers for A5, Kirin9030, Kirin9050
 *
 * The arch shell must include its own arch common.hpp / utils.hpp (for
 * MaskReg, CreatePredicate, etc.) before this file.
 */

#ifndef TINSERT_COMMON_REGISTER_HPP
#define TINSERT_COMMON_REGISTER_HPP

#if !defined(__CPU_SIM) && !defined(__COSTMODEL) &&                                                      \
    (defined(PTO_NPU_ARCH_A2A3) || defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6) ||               \
     defined(PTO_NPU_ARCH_A6R2) || defined(PTO_NPU_ARCH_KIRIN9030) || defined(PTO_NPU_ARCH_KIRIN9050) || \
     defined(PTO_NPU_ARCH_KIRINX90))
#include <pto/common/buffer_limits.hpp>
#endif
#include <pto/common/utils.hpp>

namespace pto {

//---------------------------------------------------------------------------------------
// Interface contracts: each arch shell must provide these definitions
//---------------------------------------------------------------------------------------

// GetDistVst is arch-utils-provided (defined in a5/utils.hpp, shared by the
// kirin9030/kirin9050 utils chain). Declared here because the helpers below
// call it with explicit template arguments (no ADL).
template <typename T, DistVST dist>
PTO_INTERNAL constexpr DistVST GetDistVst();

// vlds+vstus path: strides or indexCol NOT 32B-aligned. Kirin9050 unrolls
// the repeat loop with compile-time ValidCol; a5 uses the runtime parameter.
// Declared here because TInsertVecToVecNDDispatch below calls it with explicit
// template arguments (no ADL).
template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL OP_NAME(TINSERT) OP_TYPE(element_wise) void TInsertVecToVecNDVectorImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol, uint16_t validRow, uint16_t validCol, VFImplKind version = VFImplKind::VFIMPL_DEFAULT);

template <typename T>
using TInsertRegT =
    std::conditional_t<sizeof(T) == 1 && !std::is_same_v<T, int8_t> && !std::is_same_v<T, uint8_t>, int8_t, T>;

template <typename RegT>
PTO_INTERNAL RegTensor<uint32_t> TInsertMakeBlockOffsets(uint32_t elemCount)
{
    uint32_t nBlocks = CeilDivision(elemCount * static_cast<uint32_t>(sizeof(RegT)), BLOCK_BYTE_SIZE);
    MaskReg blkMask = plt_b32(nBlocks, POST_UPDATE);
    RegTensor<uint32_t> blkOff;
    vci((RegTensor<int32_t>&)blkOff, 0, INC_ORDER);
    vshls(blkOff, blkOff, static_cast<int16_t>(5), blkMask, MODE_ZEROING);
    return blkOff;
}

PTO_INTERNAL constexpr uintptr_t TInsertUbufSizeBytes()
{
#ifdef PTO_UBUF_SIZE_BYTES
    return static_cast<uintptr_t>(PTO_UBUF_SIZE_BYTES);
#else
    return static_cast<uintptr_t>(256u * 1024u);
#endif
}

template <typename RegT>
PTO_INTERNAL void TInsertLoadBounded(
    RegTensor<RegT>& vreg, __ubuf__ RegT* srcAddr, uint32_t elemOff, RegTensor<uint32_t>& blkOff, MaskReg& mask)
{
    __ubuf__ RegT* rowPtr = srcAddr + elemOff;
    if (reinterpret_cast<uintptr_t>(rowPtr) + CCE_VL <= TInsertUbufSizeBytes()) {
        vlds(vreg, srcAddr, elemOff, NORM);
    } else {
#if defined(PTO_NPU_ARCH_KIRIN9030) || defined(PTO_NPU_ARCH_KIRIN9050) || defined(PTO_NPU_ARCH_KIRINX90)
        (void)mask;
        vgatherb(vreg, rowPtr, blkOff);
#else
        vgatherb(vreg, rowPtr, blkOff, mask);
#endif
    }
}

//---------------------------------------------------------------------------------------
// Common helpers
//---------------------------------------------------------------------------------------

template <typename T, typename DstTileData, typename SrcTileData>
PTO_INTERNAL void ComputeNZBlockParams(
    uint32_t validRow, uint32_t validCol, uint32_t dstRow, uint16_t& burstNum, uint16_t& burstLen, uint16_t& srcGap,
    uint16_t& dstGap, uint32_t& dstOffset, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    constexpr uint32_t typeSize = sizeof(T);
    constexpr bool isFp4Type = caps::IsFP4<T>();
    uint32_t c0Size = BLOCK_BYTE_SIZE / typeSize;
    uint32_t byteValidCol = isFp4Type ? CeilDivision(validCol, 2) : validCol;
    uint32_t byteIndexCol = isFp4Type ? indexCol / 2 : indexCol;
    burstNum = static_cast<uint16_t>(CeilDivision(byteValidCol, c0Size));
    burstLen = (validRow * c0Size * sizeof(T)) / BLOCK_BYTE_SIZE;
    uint32_t colBlockOffset = (byteIndexCol / c0Size) * dstRow * c0Size;
    uint32_t rowOffset = indexRow * c0Size + (byteIndexCol % c0Size);
    dstOffset = colBlockOffset + rowOffset;
    uint32_t srcStrideRows;
    if constexpr (SrcTileData::Compact == CompactMode::Null) {
        srcStrideRows = SrcTileData::Rows;
    } else if constexpr (SrcTileData::Compact == CompactMode::RowPlusOne) {
        srcStrideRows = CeilDivision(validRow, static_cast<uint32_t>(FRACTAL_NZ_ROW)) * FRACTAL_NZ_ROW + 1;
    } else {
        srcStrideRows = CeilDivision(validRow, static_cast<uint32_t>(FRACTAL_NZ_ROW)) * FRACTAL_NZ_ROW;
    }
    srcGap = static_cast<uint16_t>(srcStrideRows - validRow);
    dstGap = static_cast<uint16_t>(dstRow - validRow);
}

template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TInsertVecToVecNDImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t indexRow, uint16_t indexCol)
{
    __ubuf__ T* dstAddr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcAddr = (__ubuf__ T*)__cce_get_tile_ptr(src);

    constexpr bool isFp4Type =
        (sizeof(T) == 1) && (std::is_same_v<T, float4_e2m1x2_t> || std::is_same_v<T, float4_e1m2x2_t>);
    constexpr uint32_t logicalColsPerT = isFp4Type ? 2 : 1;
    constexpr uint32_t dstRowStride = DstTileData::RowStride / logicalColsPerT;
    constexpr uint32_t srcRowStride = SrcTileData::RowStride / logicalColsPerT;
    uint32_t validColT = static_cast<uint32_t>(validCol) / logicalColsPerT;
    uint32_t indexColT = static_cast<uint32_t>(indexCol) / logicalColsPerT;

    uint32_t dstOffset = static_cast<uint32_t>(indexRow) * dstRowStride + indexColT;
    __ubuf__ T* dstStart = dstAddr + dstOffset;

    uint32_t rowBytes = validColT * sizeof(T);
    uint32_t totalBytes = static_cast<uint32_t>(validRow) * rowBytes;
    uint16_t rowBurstLen = static_cast<uint16_t>(rowBytes / BLOCK_BYTE_SIZE);

    if constexpr (srcRowStride == dstRowStride) {
        if constexpr (SrcTileData::ValidCol > 0 && SrcTileData::ValidRow > 0) {
            constexpr uint32_t staticValidColT = static_cast<uint32_t>(SrcTileData::ValidCol) / logicalColsPerT;
            constexpr uint32_t staticTotalBytes =
                static_cast<uint32_t>(SrcTileData::ValidRow) * staticValidColT * sizeof(T);
            if constexpr (staticValidColT == srcRowStride && staticTotalBytes >= BLOCK_BYTE_SIZE) {
                constexpr uint16_t burstLen = static_cast<uint16_t>(staticTotalBytes / BLOCK_BYTE_SIZE);
                pto_copy_ubuf_to_ubuf((__ubuf__ void*)dstStart, (__ubuf__ void*)srcAddr, 1, burstLen, 0, 0);
            } else {
                constexpr uint16_t srcGap =
                    static_cast<uint16_t>((srcRowStride - staticValidColT) * sizeof(T) / BLOCK_BYTE_SIZE);
                constexpr uint16_t dstGap =
                    static_cast<uint16_t>((dstRowStride - staticValidColT) * sizeof(T) / BLOCK_BYTE_SIZE);
                pto_copy_ubuf_to_ubuf(
                    (__ubuf__ void*)dstStart, (__ubuf__ void*)srcAddr, validRow, rowBurstLen, srcGap, dstGap);
            }
        } else {
            if (validColT == srcRowStride && totalBytes >= BLOCK_BYTE_SIZE) {
                uint16_t burstLen = static_cast<uint16_t>(totalBytes / BLOCK_BYTE_SIZE);
                pto_copy_ubuf_to_ubuf((__ubuf__ void*)dstStart, (__ubuf__ void*)srcAddr, 1, burstLen, 0, 0);
            } else {
                uint16_t srcGap = static_cast<uint16_t>((srcRowStride - validColT) * sizeof(T) / BLOCK_BYTE_SIZE);
                uint16_t dstGap = static_cast<uint16_t>((dstRowStride - validColT) * sizeof(T) / BLOCK_BYTE_SIZE);
                pto_copy_ubuf_to_ubuf(
                    (__ubuf__ void*)dstStart, (__ubuf__ void*)srcAddr, validRow, rowBurstLen, srcGap, dstGap);
            }
        }
    } else {
        uint16_t srcGap = static_cast<uint16_t>((srcRowStride - validColT) * sizeof(T) / BLOCK_BYTE_SIZE);
        uint16_t dstGap = static_cast<uint16_t>((dstRowStride - validColT) * sizeof(T) / BLOCK_BYTE_SIZE);
        pto_copy_ubuf_to_ubuf((__ubuf__ void*)dstStart, (__ubuf__ void*)srcAddr, validRow, rowBurstLen, srcGap, dstGap);
    }
}

template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TInsertVecToVecNZImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t validRow,
    uint16_t validCol, uint16_t dstRow, uint16_t indexRow = 0, uint16_t indexCol = 0)
{
    __ubuf__ T* dstAddr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcAddr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    uint16_t burstNum, burstLen, srcGap, dstGap;
    uint32_t dstOffset;
    ComputeNZBlockParams<T, DstTileData, SrcTileData>(
        validRow, validCol, dstRow, burstNum, burstLen, srcGap, dstGap, dstOffset, indexRow, indexCol);
    if constexpr (SrcTileData::ValidRow == DYNAMIC || SrcTileData::ValidCol == DYNAMIC) {
        if (burstNum == 0 || burstLen == 0) {
            return;
        }
    }
    __ubuf__ T* dstStart = dstAddr + dstOffset;
    pto_copy_ubuf_to_ubuf((__ubuf__ void*)dstStart, (__ubuf__ void*)srcAddr, burstNum, burstLen, srcGap, dstGap);
}

// vlds+vsts path: strides + indexCol are 32B-aligned, ValidCol may not be.
template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL OP_NAME(TINSERT) OP_TYPE(element_wise) void TInsertVecToVecNDAlignedImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol, uint16_t validRow, uint16_t validCol, VFImplKind version = VFImplKind::VFIMPL_DEFAULT)
{
    using RegT = TInsertRegT<T>;
    __ubuf__ RegT* dstAddr = (__ubuf__ RegT*)__cce_get_tile_ptr(dst);
    __ubuf__ RegT* srcAddr = (__ubuf__ RegT*)__cce_get_tile_ptr(src);
    constexpr uint32_t srcRowStride = SrcTileData::RowStride;
    constexpr uint32_t dstRowStride = DstTileData::RowStride;
    constexpr uint32_t elementsPerRepeat = CCE_VL / sizeof(RegT);
    constexpr int32_t kStaticValidCol = SrcTileData::ValidCol;
    constexpr bool kSingleChunkStatic =
        (kStaticValidCol > 0) && (static_cast<uint32_t>(kStaticValidCol) <= elementsPerRepeat);

    if constexpr (kSingleChunkStatic) {
        uint32_t kTail = static_cast<uint32_t>(kStaticValidCol);
        bool needBoundedTail = false;
        if constexpr (static_cast<uint32_t>(kStaticValidCol) < elementsPerRepeat) {
            uintptr_t lastRowEnd =
                reinterpret_cast<uintptr_t>(srcAddr + static_cast<uint32_t>(validRow - 1) * srcRowStride) + CCE_VL;
            needBoundedTail = (lastRowEnd > TInsertUbufSizeBytes());
        }
        if (!needBoundedTail) {
            __VEC_SCOPE__
            {
                constexpr auto distValue =
                    std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<RegT, DistVST::DIST_NORM>())>();
                RegTensor<RegT> vreg;
                MaskReg pregTail = CreatePredicate<RegT>(kTail);
                for (uint16_t i = 0; i < validRow; ++i) {
                    uint32_t srcRowOff = static_cast<uint32_t>(i) * srcRowStride;
                    uint32_t dstRowOff = (indexRow + static_cast<uint32_t>(i)) * dstRowStride + indexCol;
                    vlds(vreg, srcAddr, srcRowOff, NORM);
                    vsts(vreg, dstAddr, dstRowOff, distValue, pregTail);
                }
            }
        } else {
            __VEC_SCOPE__
            {
                constexpr auto distValue =
                    std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<RegT, DistVST::DIST_NORM>())>();
                RegTensor<RegT> vreg;
                MaskReg pregTail = CreatePredicate<RegT>(kTail);
                RegTensor<uint32_t> blkOff = TInsertMakeBlockOffsets<RegT>(static_cast<uint32_t>(kStaticValidCol));
                for (uint16_t i = 0; i < validRow; ++i) {
                    uint32_t srcRowOff = static_cast<uint32_t>(i) * srcRowStride;
                    uint32_t dstRowOff = (indexRow + static_cast<uint32_t>(i)) * dstRowStride + indexCol;
                    TInsertLoadBounded(vreg, srcAddr, srcRowOff, blkOff, pregTail);
                    vsts(vreg, dstAddr, dstRowOff, distValue, pregTail);
                }
            }
        }
    } else {
        uint16_t repeatTimes = CeilDivision(static_cast<uint32_t>(validCol), elementsPerRepeat);
        uint32_t tailEleNum = static_cast<uint32_t>(validCol) % elementsPerRepeat;
        if (tailEleNum == 0) {
            tailEleNum = elementsPerRepeat;
        }
        uint32_t fullEleNum = elementsPerRepeat;
        uint16_t lastRepeat = repeatTimes - 1;
        uintptr_t maxTailEnd = reinterpret_cast<uintptr_t>(
                                   srcAddr + static_cast<uint32_t>(validRow - 1) * srcRowStride +
                                   static_cast<uint32_t>(lastRepeat) * elementsPerRepeat) +
                               CCE_VL;
        bool needBoundedTail = (tailEleNum < elementsPerRepeat) && (maxTailEnd > TInsertUbufSizeBytes());

        if (!needBoundedTail) {
            __VEC_SCOPE__
            {
                constexpr auto distValue =
                    std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<RegT, DistVST::DIST_NORM>())>();
                RegTensor<RegT> vreg;
                MaskReg pregFull = CreatePredicate<RegT>(fullEleNum);
                MaskReg pregTail = CreatePredicate<RegT>(tailEleNum);

                for (uint16_t i = 0; i < validRow; ++i) {
                    uint32_t srcRowOff = static_cast<uint32_t>(i) * srcRowStride;
                    uint32_t dstRowOff = (indexRow + static_cast<uint32_t>(i)) * dstRowStride + indexCol;
                    for (uint16_t j = 0; j < lastRepeat; ++j) {
                        vlds(vreg, srcAddr, srcRowOff + static_cast<uint32_t>(j) * elementsPerRepeat, NORM);
                        vsts(
                            vreg, dstAddr, dstRowOff + static_cast<uint32_t>(j) * elementsPerRepeat, distValue,
                            pregFull);
                    }
                    vlds(vreg, srcAddr, srcRowOff + static_cast<uint32_t>(lastRepeat) * elementsPerRepeat, NORM);
                    vsts(
                        vreg, dstAddr, dstRowOff + static_cast<uint32_t>(lastRepeat) * elementsPerRepeat, distValue,
                        pregTail);
                }
            }
        } else {
            uint32_t tailEleCount = tailEleNum;
            __VEC_SCOPE__
            {
                constexpr auto distValue =
                    std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<RegT, DistVST::DIST_NORM>())>();
                RegTensor<RegT> vreg;
                MaskReg pregFull = CreatePredicate<RegT>(fullEleNum);
                MaskReg pregTail = CreatePredicate<RegT>(tailEleNum);
                RegTensor<uint32_t> blkOff = TInsertMakeBlockOffsets<RegT>(tailEleCount);

                for (uint16_t i = 0; i < validRow; ++i) {
                    uint32_t srcRowOff = static_cast<uint32_t>(i) * srcRowStride;
                    uint32_t dstRowOff = (indexRow + static_cast<uint32_t>(i)) * dstRowStride + indexCol;
                    for (uint16_t j = 0; j < lastRepeat; ++j) {
                        vlds(vreg, srcAddr, srcRowOff + static_cast<uint32_t>(j) * elementsPerRepeat, NORM);
                        vsts(
                            vreg, dstAddr, dstRowOff + static_cast<uint32_t>(j) * elementsPerRepeat, distValue,
                            pregFull);
                    }
                    TInsertLoadBounded(
                        vreg, srcAddr, srcRowOff + static_cast<uint32_t>(lastRepeat) * elementsPerRepeat, blkOff,
                        pregTail);
                    vsts(
                        vreg, dstAddr, dstRowOff + static_cast<uint32_t>(lastRepeat) * elementsPerRepeat, distValue,
                        pregTail);
                }
            }
        }
    }
}

// Scalar path: ValidRow==1, ValidCol==1 — Scalar array element copy.
template <typename T, typename DstTileData, typename SrcTileData>
__tf__ PTO_INTERNAL void TInsertVecToVecNDScalarImpl(
    typename DstTileData::TileDType __out__ dst, typename SrcTileData::TileDType __in__ src, uint16_t indexRow,
    uint16_t indexCol)
{
    using RegT = TInsertRegT<T>;
    __ubuf__ RegT* dstAddr = (__ubuf__ RegT*)__cce_get_tile_ptr(dst);
    __ubuf__ RegT* srcAddr = (__ubuf__ RegT*)__cce_get_tile_ptr(src);
    constexpr uint32_t dstRowStride = DstTileData::RowStride;
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    dstAddr[static_cast<uint32_t>(indexRow) * dstRowStride + indexCol] = srcAddr[0];
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
}

template <typename T, typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TInsertVecToVecNDDispatch(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol)
{
    uint16_t validRow = static_cast<uint16_t>(src.GetValidRow());
    uint16_t validCol = static_cast<uint16_t>(src.GetValidCol());

    if constexpr (SrcTileData::ValidRow == DYNAMIC || SrcTileData::ValidCol == DYNAMIC) {
        PTO_ASSERT(
            validRow <= SrcTileData::Rows && validCol <= SrcTileData::Cols,
            "TINSERT ND_VEC : srcValid exceeds src physical shape! validRow=%u, srcRows=%d, validCol=%u, srcCols=%d.",
            validRow, SrcTileData::Rows, validCol, SrcTileData::Cols);
    }
    PTO_ASSERT(
        static_cast<uint32_t>(indexRow) + static_cast<uint32_t>(validRow) <= static_cast<uint32_t>(DstTileData::Rows),
        "TINSERT ND_VEC : indexRow + srcValidRows exceeds dstRows! indexRow=%u, validRow=%u, dstRows=%d.", indexRow,
        validRow, DstTileData::Rows);
    PTO_ASSERT(
        static_cast<uint32_t>(indexCol) + static_cast<uint32_t>(validCol) <= static_cast<uint32_t>(DstTileData::Cols),
        "TINSERT ND_VEC : indexCol + srcValidCols exceeds dstCols! indexCol=%u, validCol=%u, dstCols=%d.", indexCol,
        validCol, DstTileData::Cols);

    if constexpr (SrcTileData::ValidRow == DYNAMIC || SrcTileData::ValidCol == DYNAMIC) {
        if (validRow == 0 || validCol == 0) {
            return;
        }
    }

    constexpr bool isFp4Type =
        (sizeof(T) == 1) && (std::is_same_v<T, float4_e2m1x2_t> || std::is_same_v<T, float4_e1m2x2_t>);
    if constexpr (isFp4Type) {
        constexpr uint32_t fp4BlockElems = BLOCK_BYTE_SIZE * 2;
        static_assert(
            SrcTileData::RowStride % fp4BlockElems == 0,
            "TINSERT ND Vec→Vec fp4: SrcTile RowStride must be 32-byte aligned.");
        static_assert(
            DstTileData::RowStride % fp4BlockElems == 0,
            "TINSERT ND Vec→Vec fp4: DstTile RowStride must be 32-byte aligned.");
        if constexpr (SrcTileData::ValidCol > 0) {
            static_assert(
                SrcTileData::ValidCol % fp4BlockElems == 0,
                "TINSERT ND Vec→Vec fp4: SrcTile ValidCol must be 32-byte aligned.");
        } else {
            PTO_ASSERT(
                validCol % fp4BlockElems == 0,
                "TINSERT ND Vec→Vec fp4: validCol must be 32-byte aligned! validCol=%u, alignment=%u.", validCol,
                fp4BlockElems);
        }
        PTO_ASSERT(
            indexCol % fp4BlockElems == 0,
            "TINSERT ND Vec→Vec fp4: indexCol must be 32-byte aligned! indexCol=%u, alignment=%u.", indexCol,
            fp4BlockElems);
        TInsertVecToVecNDImpl<T, DstTileData, SrcTileData>(
            dst.data(), src.data(), validRow, validCol, indexRow, indexCol);
        return;
    }

    constexpr bool kStridesAligned = (SrcTileData::RowStride * sizeof(T) % BLOCK_BYTE_SIZE == 0) &&
                                     (DstTileData::RowStride * sizeof(T) % BLOCK_BYTE_SIZE == 0);
    constexpr bool kValidColAligned =
        (SrcTileData::ValidCol > 0) && (SrcTileData::ValidCol * sizeof(T) % BLOCK_BYTE_SIZE == 0);

    if constexpr (kStridesAligned) {
        if (indexCol * sizeof(T) % BLOCK_BYTE_SIZE == 0) {
            if constexpr (kValidColAligned) {
                TInsertVecToVecNDImpl<T, DstTileData, SrcTileData>(
                    dst.data(), src.data(), validRow, validCol, indexRow, indexCol);
            } else if constexpr (SrcTileData::ValidCol == DYNAMIC) {
                if (static_cast<uint32_t>(validCol) * sizeof(T) % BLOCK_BYTE_SIZE == 0) {
                    TInsertVecToVecNDImpl<T, DstTileData, SrcTileData>(
                        dst.data(), src.data(), validRow, validCol, indexRow, indexCol);
                } else {
                    TInsertVecToVecNDAlignedImpl<T, DstTileData, SrcTileData>(
                        dst.data(), src.data(), indexRow, indexCol, validRow, validCol);
                }
            } else {
                TInsertVecToVecNDAlignedImpl<T, DstTileData, SrcTileData>(
                    dst.data(), src.data(), indexRow, indexCol, validRow, validCol);
            }
        } else {
            TInsertVecToVecNDVectorImpl<T, DstTileData, SrcTileData>(
                dst.data(), src.data(), indexRow, indexCol, validRow, validCol);
        }
    } else {
        TInsertVecToVecNDVectorImpl<T, DstTileData, SrcTileData>(
            dst.data(), src.data(), indexRow, indexCol, validRow, validCol);
    }
}

template <typename T, typename DstTileData, typename SrcTileData>
PTO_INTERNAL void TInsertVecToVecImpl(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol)
{
    if constexpr (
        DstTileData::isRowMajor && SrcTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox &&
        SrcTileData::SFractal == SLayout::NoneBox) {
        constexpr int kSrcCheckRows = (SrcTileData::ValidRow > 0) ? SrcTileData::ValidRow : SrcTileData::Rows;
        constexpr int kSrcCheckCols = (SrcTileData::ValidCol > 0) ? SrcTileData::ValidCol : SrcTileData::Cols;
        static_assert(
            kSrcCheckRows <= DstTileData::Rows, "TINSERT ND Vec→Vec : Source rows must not exceed destination rows");
        static_assert(
            kSrcCheckCols <= DstTileData::Cols, "TINSERT ND Vec→Vec : Source cols must not exceed destination cols");

        constexpr bool isFp4Type =
            (sizeof(T) == 1) && (std::is_same_v<T, float4_e2m1x2_t> || std::is_same_v<T, float4_e1m2x2_t>);
        if constexpr (SrcTileData::ValidRow == 1 && SrcTileData::ValidCol == 1 && !isFp4Type) {
            PTO_ASSERT(indexRow < DstTileData::Rows, "TINSERT : indexRow exceeds dstRows!");
            PTO_ASSERT(indexCol < DstTileData::Cols, "TINSERT : indexCol exceeds dstCols!");
            TInsertVecToVecNDScalarImpl<T, DstTileData, SrcTileData>(dst.data(), src.data(), indexRow, indexCol);
        } else {
            TInsertVecToVecNDDispatch<T>(dst, src, indexRow, indexCol);
        }
    } else if constexpr (
        !DstTileData::isRowMajor && !SrcTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor &&
        SrcTileData::SFractal == SLayout::RowMajor) {
        constexpr int kSrcCheckCols = (SrcTileData::ValidCol > 0) ? SrcTileData::ValidCol : SrcTileData::Cols;
        static_assert(
            kSrcCheckCols <= DstTileData::Cols, "TINSERT NZ Vec→Vec : Source cols must not exceed destination cols");
        uint16_t validRow = static_cast<uint16_t>(src.GetValidRow());
        uint16_t validCol = static_cast<uint16_t>(src.GetValidCol());
        PTO_ASSERT(
            static_cast<uint32_t>(indexRow) + static_cast<uint32_t>(validRow) <=
                static_cast<uint32_t>(DstTileData::Rows),
            "TINSERT NZ Vec→Vec : indexRow + validRow exceeds destination rows!");
        PTO_ASSERT(
            static_cast<uint32_t>(indexCol) + static_cast<uint32_t>(validCol) <=
                static_cast<uint32_t>(DstTileData::Cols),
            "TINSERT NZ Vec→Vec : indexCol + validCol exceeds destination cols!");
        TInsertVecToVecNZImpl<T, DstTileData, SrcTileData>(
            dst.data(), src.data(), validRow, validCol, static_cast<uint16_t>(DstTileData::Rows), indexRow, indexCol);
    } else {
        static_assert(
            !std::is_same_v<DstTileData, DstTileData>,
            "TINSERT Vec→Vec : Source and destination layout must match (both ND or both NZ)");
    }
}

} // namespace pto
#endif // TINSERT_COMMON_REGISTER_HPP
