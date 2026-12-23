/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TSTORE_COMMON_MEMORY
#define TSTORE_COMMON_MEMORY
#include <pto/common/utils.hpp>

// TStoreUb2gmInstr is arch-specific (burst instruction form differs between
// a2a3 and kirinX90) and is defined by each arch shell. Declared here because
// the UB→GM path helpers below call it with explicit template arguments (no ADL).
template <typename GlobalData, typename TileData>
PTO_INTERNAL void TStoreUb2gmInstr(
    typename GlobalData::DType* dst, __ubuf__ typename TileData::DType* src, uint16_t nBurst, uint32_t lenBurst,
    uint32_t gmGap, uint32_t ubGap);

template <typename GlobalData, typename TileData>
PTO_INTERNAL void TStoreMat2GmInstr(
    typename GlobalData::DType* dstAddr, __cbuf__ typename TileData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gStride0, int gStride1, int gStride2, int64_t srcStride2, uint16_t nBurst, uint16_t lenBurst,
    uint16_t dstStride, uint16_t srcStride)
{
    typename GlobalData::DType* dstAddrP = dstAddr;
    __cbuf__ typename TileData::DType* srcAddrP = srcAddr;

    int64_t srcStride1 = static_cast<int64_t>(gShape2) * srcStride2;
    int64_t srcStride0 = static_cast<int64_t>(gShape1) * srcStride1;
    for (uint32_t i = 0; i < gShape0; i++) {
        int64_t dstAddr0 = static_cast<int64_t>(i) * gStride0;
        int64_t srcAddr0 = static_cast<int64_t>(i) * srcStride0;
        for (uint32_t j = 0; j < gShape1; j++) {
            int64_t dstAddr1 = static_cast<int64_t>(j) * gStride1;
            int64_t srcAddr1 = static_cast<int64_t>(j) * srcStride1;
            for (uint32_t k = 0; k < gShape2; k++) {
                srcAddrP = srcAddr + srcAddr0 + srcAddr1 + static_cast<int64_t>(k) * srcStride2;
                dstAddrP = dstAddr + dstAddr0 + dstAddr1 + static_cast<int64_t>(k) * gStride2;
                copy_cbuf_to_gm(dstAddrP, srcAddrP, (uint8_t)0, nBurst, lenBurst, srcStride, dstStride);
            }
        }
    }
}

template <typename GlobalData, typename TileData>
PTO_INTERNAL void TStoreMat2GmNd2Nd(
    typename GlobalData::DType* dstAddr, __cbuf__ typename TileData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int gStride0, int gStride1, int gStride2, int gStride3, int gStride4,
    int validRow, int validCol)
{
    PTO_ASSERT(
        gShape4 * sizeof(typename TileData::DType) % BLOCK_BYTE_SIZE == 0,
        "The 5th dim of ND shape must be 32 bytes aligned!");
    PTO_ASSERT(validCol == gShape4, "The validCol of TileData must be equal to the 5th dim(Shape4) of ND shape!");
    PTO_ASSERT(
        validRow == gShape0 * gShape1 * gShape2 * gShape3,
        "The validRow of TileData must be equal to (Shape0 * Shape1 * Shape2 * Shape3) of ND shape!");
    PTO_ASSERT(gShape3 < 4096, "The gshape3 (which equals nBurst) must be less than 4096");
    uint16_t nBurst = gShape3;
    uint16_t lenBurst = (validCol * sizeof(typename TileData::DType)) >> SHIFT_BLOCK_BYTE;
    uint16_t dstStride = ((gStride3 - gShape4) * sizeof(typename TileData::DType)) >> SHIFT_BLOCK_BYTE;
    uint16_t srcStride = ((TileData::Cols - validCol) * sizeof(typename TileData::DType)) >> SHIFT_BLOCK_BYTE;

    int64_t srcStride2 = gShape3 * TileData::Cols;
    TStoreMat2GmInstr<GlobalData, TileData>(
        dstAddr, srcAddr, gShape0, gShape1, gShape2, gStride0, gStride1, gStride2, srcStride2, nBurst, lenBurst,
        dstStride, srcStride);
}

template <typename GlobalData, typename TileData>
PTO_INTERNAL void TStoreMat2GmDn2Dn(
    typename GlobalData::DType* dstAddr, __cbuf__ typename TileData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int gStride0, int gStride1, int gStride2, int gStride3, int gStride4,
    int validRow, int validCol)
{
    PTO_ASSERT(
        gShape3 * sizeof(typename TileData::DType) % BLOCK_BYTE_SIZE == 0,
        "The 4th dim of DN shape must be 32 bytes aligned!");
    PTO_ASSERT(validRow == gShape3, "The validCol of TileData must be equal to the 4th dim(Shape3) of DN shape!");
    PTO_ASSERT(
        validCol == gShape0 * gShape1 * gShape2 * gShape4,
        "The validRow of TileData must be equal to (Shape0 * Shape1 * Shape2 * Shape4) of DN shape!");
    PTO_ASSERT(gShape4 < 4096, "The gshape4 (which equals nBurst) must be less than 4096");
    uint16_t nBurst = gShape4;
    uint16_t lenBurst = (validRow * sizeof(typename TileData::DType)) >> SHIFT_BLOCK_BYTE;
    uint16_t dstStride = ((gStride4 - gShape3) * sizeof(typename TileData::DType)) >> SHIFT_BLOCK_BYTE;
    uint16_t srcStride = ((TileData::Rows - gShape3) * sizeof(typename TileData::DType)) >> SHIFT_BLOCK_BYTE;

    int64_t srcStride2 = gShape4 * TileData::Rows;
    TStoreMat2GmInstr<GlobalData, TileData>(
        dstAddr, srcAddr, gShape0, gShape1, gShape2, gStride0, gStride1, gStride2, srcStride2, nBurst, lenBurst,
        dstStride, srcStride);
}

template <typename GlobalData, typename TileData>
PTO_INTERNAL void TStoreMat2GmNz2Nz(
    typename GlobalData::DType* dstAddr, __cbuf__ typename TileData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int gStride0, int gStride1, int gStride2, int gStride3, int gStride4,
    int validRow, int validCol)
{
    static_assert(
        GlobalData::staticShape[3] == FRACTAL_NZ_ROW &&
            GlobalData::staticShape[4] == BLOCK_BYTE_SIZE / sizeof(typename TileData::DType),
        "When TileData is NZ format, the last 2 dim must be static and satisfy [16, 32 / sizeof(DataType)]");
    PTO_ASSERT(gShape1 < 4096, "The gshape1 (which equals nBurst) must be less than 4096");
    PTO_ASSERT(validRow == gShape2 * gShape3, "The validRow of TileData must be equal to Shape2 * Shape3 of NZ shape!");
    PTO_ASSERT(
        validCol == gShape0 * gShape1 * gShape4,
        "The validCol of TileData must be equal to Shape0 * Shape1 * Shape4 of NZ shape!");
    uint16_t nBurst = gShape1;
    uint32_t lenBurst = validRow;
    uint32_t dstStride =
        ((gStride1 - gShape2 * gShape3 * gShape4) * sizeof(typename TileData::DType)) >> SHIFT_BLOCK_BYTE;
    uint32_t srcStride = TileData::Rows - validRow;

    typename GlobalData::DType* dstAddrP = dstAddr;
    __cbuf__ typename TileData::DType* srcAddrP = srcAddr;

    int64_t tileStride = TileData::Rows * gShape1 * gShape4;

    for (uint32_t i = 0; i < gShape0; i++) {
        dstAddrP = dstAddr + i * gStride0;
        srcAddrP = srcAddr + i * tileStride;
        copy_cbuf_to_gm(dstAddrP, srcAddrP, 0, nBurst, lenBurst, srcStride, dstStride);
    }
}

template <typename GlobalData, typename TileData, AtomicType atomicType = AtomicType::AtomicNone>
__tf__ AICORE void TStoreMat(
    typename GlobalData::DType __out__* dst, typename TileData::TileDType __in__ src, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int gStride0, int gStride1, int gStride2, int gStride3, int gStride4,
    int validRow, int validCol)
{
    __cbuf__ typename TileData::DType* srcAddr = (__cbuf__ typename TileData::DType*)__cce_get_tile_ptr(src);
    typename GlobalData::DType* dstAddr = dst;

    if constexpr (TileData::isRowMajor & (TileData::SFractal == SLayout::NoneBox)) {
        TStoreMat2GmNd2Nd<GlobalData, TileData>(
            dstAddr, srcAddr, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3,
            gStride4, validRow, validCol);
    } else if constexpr (!TileData::isRowMajor & (TileData::SFractal == SLayout::NoneBox)) {
        TStoreMat2GmDn2Dn<GlobalData, TileData>(
            dstAddr, srcAddr, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3,
            gStride4, validRow, validCol);
    } else if constexpr (!TileData::isRowMajor & (TileData::SFractal == SLayout::RowMajor)) {
        TStoreMat2GmNz2Nz<GlobalData, TileData>(
            dstAddr, srcAddr, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3,
            gStride4, validRow, validCol);
    }
}

template <typename T>
PTO_INTERNAL void SetAtomicAdd()
{
    static_assert(
        (std::is_same<T, __gm__ half>::value) || (std::is_same<T, __gm__ float>::value) ||
            (std::is_same<T, __gm__ int16_t>::value) || (std::is_same<T, __gm__ int32_t>::value) ||
            (std::is_same<T, __gm__ int8_t>::value) || (std::is_same<T, __gm__ bfloat16_t>::value),
        "Dst and src must be half / float / int16_t / int32_t / int8_t / bfloat16_t.");
    if constexpr (std::is_same<T, __gm__ float>::value) {
        set_atomic_f32();
    } else if constexpr (std::is_same<T, __gm__ half>::value) {
        set_atomic_f16();
    } else if constexpr (std::is_same<T, __gm__ int16_t>::value) {
        set_atomic_s16();
    } else if constexpr (std::is_same<T, __gm__ int32_t>::value) {
        set_atomic_s32();
    } else if constexpr (std::is_same<T, __gm__ int8_t>::value) {
        set_atomic_s8();
    } else if constexpr (std::is_same<T, __gm__ bfloat16_t>::value) {
        set_atomic_bf16();
    }
    set_atomic_add();
}

PTO_INTERNAL void SetAtomicNone() { set_atomic_none(); }

template <
    typename GlobalData, typename TileData, QuantMode_t quantizationMode = QuantMode_t::NoQuant,
    ReluPreMode reluPreMode = ReluPreMode::NoRelu, STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TStoreAccNz2nd(
    typename GlobalData::DType* dstAddr, __cc__ typename TileData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int gStride0, int gStride1, int gStride2, int gStride3, int gStride4,
    int validRow, int validCol)
{
    PTO_ASSERT(gShape0 == 1 && gShape1 == 1 && gShape2 == 1, "NZ2ND only supports 2D-to-2D conversions.");
    PTO_ASSERT(validCol == gShape4, "The validCol of TileData must be equal to the 5th dim(Shape4) of ND shape!");
    PTO_ASSERT(validRow == gShape3, "The validRow of TileData must be equal to Shape3 of ND shape!");
    PTO_ASSERT(validRow >= 1 && validRow <= 8192, "When GlobalData is ND format, the range of validRow is [1, 8192].");
    uint16_t mSize = validRow;
    uint16_t nSize = validCol;

    uint16_t srcStride = TileData::Rows;
    uint32_t dstD = gStride3;

    uint16_t ndNum = validCol / gShape4;
    constexpr uint8_t c0 = 16;
    uint16_t srcNdStride = TileData::Rows * c0 * gShape4;
    if constexpr (TileData::Compact == CompactMode::Normal) {
        srcStride = (validRow + FRACTAL_NZ_ROW - 1) / FRACTAL_NZ_ROW * FRACTAL_NZ_ROW;
        srcNdStride = srcStride * gShape4 * c0;
    }

    uint16_t dstNdStride = gStride2;

    constexpr uint8_t nz2ndEn = 1;
    constexpr uint8_t unitFlagCtrl = static_cast<uint8_t>(Phase);

    uint64_t xmReg =
        ((nSize & 0xfff) << 4) |                          // Xm[15:4] the n-direction size of the matrix
        (static_cast<uint64_t>(mSize & 0xffff) << 16) |   // Xm[31:16] the m-direction size of the matrix
        (static_cast<uint64_t>(dstD & 0xffffffff) << 32); // Xm[63:32] destination stride between the start addr
    uint64_t xtReg = srcStride |                          // Xt[15:0] the source stride between the start addr
                     (static_cast<uint64_t>(unitFlagCtrl & 0x3) << 32) |      // Xt[33:32] unit flag control bit
                     (static_cast<uint64_t>(quantizationMode & 0x1f) << 34) | // Xt[38:34] pre-stage quantization mode
                     ((static_cast<uint64_t>(reluPreMode) & 0x7) << 39) |     //  Xt[41:39] relu pre mode
                     (static_cast<uint64_t>(nz2ndEn & 0x1) << 43);            // Xt[43] nz2nd control bit
    uint64_t ndParaSPR = 0;
    ndParaSPR = ndNum |                                               // ND_PARA[15:0] the number of source nd
                (static_cast<uint64_t>(srcNdStride & 0xffff) << 16) | // ND_PARA[31:16] the stride of source nd
                (static_cast<uint64_t>(dstNdStride & 0xffff) << 32);  // ND_PARA[47:32] the stride of destination nd
    set_nd_para(ndParaSPR);
    copy_matrix_cc_to_gm(dstAddr, srcAddr, xmReg, xtReg);
}

template <
    typename GlobalData, typename TileData, QuantMode_t quantizationMode = QuantMode_t::NoQuant,
    ReluPreMode reluPreMode = ReluPreMode::NoRelu, STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TStoreAccNz2NC1HWC0(
    typename GlobalData::DType* dstAddr, __cc__ typename TileData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int gStride1, int gStride3, int validRow, int validCol)
{
    PTO_ASSERT(
        validRow == gShape0 * gShape2 * gShape3,
        "The validRow of TileData must be equal to gShape0 * Shape2 * Shape3 of NC1HWC0 shape!");
    PTO_ASSERT(
        validCol == gShape1 * gShape4, "The validCol of TileData must be equal to Shape1 * Shape4 of NC1HWC0 shape!");
    PTO_ASSERT(
        validRow >= 1 && validRow <= 65535, "When GlobalData is NC1HWC0 format, the range of validRow is [1, 65535].");

    static_assert(
        (std::is_same_v<typename GlobalData::DType, __gm__ float> &&
         (GlobalData::staticShape[4] == 8 || GlobalData::staticShape[4] == 16)) ||
            (std::is_same_v<typename GlobalData::DType, __gm__ int32_t> && GlobalData::staticShape[4] == 16) ||
            (GlobalData::staticShape[4] == BLOCK_BYTE_SIZE / sizeof(typename GlobalData::DType)),
        "When GlobalData is in NC1HWC0 format: if DstType is float, the last dimension must be either 8 or 16, "
        "and the dimension value is 8 if and only if Channel Split is enabled; if DstType is int32_t, the "
        "last dimension must be exactly 16. In addition, the last dimension must be static and satisfy 32 / "
        "sizeof(DstType).");
    uint8_t channelSplitEn = 0;
    if (std::is_same_v<typename TileData::DType, float> && std::is_same_v<typename GlobalData::DType, __gm__ float>) {
        if (gShape4 == 8) {
            channelSplitEn = 1;
        }
    }

    uint16_t mSize = validRow;
    uint16_t nSize = validCol;
    uint32_t c0Size = sizeof(typename GlobalData::DType) * gShape4;
    uint16_t srcStride = TileData::Rows;
    if constexpr (CompactMode::Normal == TileData::Compact) {
        srcStride = CeilAlignment(validRow, FRACTAL_NZ_ROW);
    }
    uint32_t dstStride = gShape0 * gStride1 / gStride3 * c0Size >> SHIFT_BLOCK_BYTE;
    constexpr uint8_t unitFlagCtrl = static_cast<uint8_t>(Phase);
    uint64_t xmReg = (static_cast<uint64_t>(nSize & 0xfff) << 4) | (static_cast<uint64_t>(mSize & 0xffff) << 16) |
                     (static_cast<uint64_t>(dstStride & 0xffffffff) << 32);
    uint64_t xtReg = srcStride | (static_cast<uint64_t>(unitFlagCtrl & 0x3) << 32) |
                     (static_cast<uint64_t>(quantizationMode & 0x1f) << 34) |
                     ((static_cast<uint64_t>(reluPreMode) & 0x7) << 39) |
                     (static_cast<uint64_t>(channelSplitEn & 0x1) << 42);

    copy_matrix_cc_to_gm(dstAddr, srcAddr, xmReg, xtReg);
}

template <
    typename GlobalData, typename TileData, QuantMode_t quantizationMode = QuantMode_t::NoQuant,
    ReluPreMode reluPreMode = ReluPreMode::NoRelu, STPhase Phase = STPhase::Unspecified>
PTO_INTERNAL void TStoreAccNz2NDC1HWC0(
    typename GlobalData::DType* dstAddr, __cc__ typename TileData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int gStride2, int gStride4, int validRow, int validCol)
{
    constexpr uint32_t c0ElemCount = std::is_same_v<typename GlobalData::DType, __gm__ int32_t> ?
                                         16 :
                                         C0_SIZE_BYTE / sizeof(typename GlobalData::DType);
    PTO_ASSERT(
        validRow == gShape0 * gShape3 * gShape4,
        "The validRow of TileData must be equal to Shape0 * Shape3 * Shape4 of NDC1HWC0 shape!");
    PTO_ASSERT(
        validCol == gShape1 * gShape2 * c0ElemCount,
        "The validCol of TileData must be equal to Shape1 * Shape2  * c0ElemCount of NDC1HWC0 shape!");
    PTO_ASSERT(
        validRow >= 1 && validRow <= 65535, "When GlobalData is NDC1HWC0 format, the range of validRow is [1, 65535].");

    static_assert(
        std::is_same_v<typename GlobalData::DType, __gm__ float> ||
            std::is_same_v<typename GlobalData::DType, __gm__ int32_t> ||
            std::is_same_v<typename GlobalData::DType, __gm__ half> ||
            std::is_same_v<typename GlobalData::DType, __gm__ bfloat16_t> ||
            std::is_same_v<typename GlobalData::DType, __gm__ int8_t> ||
            std::is_same_v<typename GlobalData::DType, __gm__ uint8_t>,
        "GlobalData::DType must be float/int32_t/half/bfloat16_t/int8_t/uint8_t.");

    uint8_t channelSplitEn = 0;
    if (std::is_same_v<typename TileData::DType, float> && std::is_same_v<typename GlobalData::DType, __gm__ float>) {
        channelSplitEn = 1;
    }

    uint16_t mSize = validRow;
    uint16_t nSize = validCol;
    uint16_t srcStride = TileData::Rows;
    if constexpr (CompactMode::Normal == TileData::Compact) {
        srcStride = CeilAlignment(validRow, FRACTAL_NZ_ROW);
    }

    uint32_t c0Size = sizeof(typename GlobalData::DType) * c0ElemCount;
    uint32_t dstStride = gShape0 * gStride2 / gStride4 * c0Size >> SHIFT_BLOCK_BYTE;
    constexpr uint8_t unitFlagCtrl = static_cast<uint8_t>(Phase);
    uint64_t xtReg = srcStride | (static_cast<uint64_t>(unitFlagCtrl & 0x3) << 32) |
                     (static_cast<uint64_t>(quantizationMode & 0x1f) << 34) |
                     ((static_cast<uint64_t>(reluPreMode) & 0x7) << 39) |
                     (static_cast<uint64_t>(channelSplitEn & 0x1) << 42);
    uint64_t xmReg = (static_cast<uint64_t>(nSize & 0xfff) << 4) | (static_cast<uint64_t>(mSize & 0xffff) << 16) |
                     (static_cast<uint64_t>(dstStride & 0xffffffff) << 32);

    copy_matrix_cc_to_gm(dstAddr, srcAddr, xmReg, xtReg);
}

template <typename TileData, typename GlobalData>
PTO_INTERNAL void CheckStaticForVecAndMat()
{
    static_assert(
        std::is_same_v<typename TileData::DType, int8_t> || std::is_same_v<typename TileData::DType, uint8_t> ||
            std::is_same_v<typename TileData::DType, int16_t> || std::is_same_v<typename TileData::DType, uint16_t> ||
            std::is_same_v<typename TileData::DType, int32_t> || std::is_same_v<typename TileData::DType, uint32_t> ||
            std::is_same_v<typename TileData::DType, int64_t> || std::is_same_v<typename TileData::DType, uint64_t> ||
            std::is_same_v<typename TileData::DType, half> || std::is_same_v<typename TileData::DType, bfloat16_t> ||
            std::is_same_v<typename TileData::DType, float>,
        "Data type must be int8_t/uint8_t/int16_t/uint16_t/int32_t/uint32_t/int64_t/uint64_t/half/bfloat16_t/float!");
    static_assert(
        sizeof(typename TileData::DType) == sizeof(typename GlobalData::DType),
        "Source dtype must be same with dst dtype!");
    static_assert(
        ((GlobalData::layout == Layout::ND) && (TileData::isRowMajor && (TileData::SFractal == SLayout::NoneBox))) ||
            ((GlobalData::layout == Layout::DN) &&
             (!TileData::isRowMajor && (TileData::SFractal == SLayout::NoneBox))) ||
            ((GlobalData::layout == Layout::NZ) &&
             (!TileData::isRowMajor && (TileData::SFractal == SLayout::RowMajor))) ||
            (TileData::Rows == 1) || (TileData::Cols == 1),
        "Src and dst layout must be same, only support ND/DN/NZ or the special case of one row/one column!");
    if constexpr (
        std::is_same_v<typename TileData::DType, int64_t> || std::is_same_v<typename TileData::DType, uint64_t>) {
        static_assert(
            (GlobalData::layout == Layout::ND && (TileData::isRowMajor && TileData::SFractal == SLayout::NoneBox)) ||
                (GlobalData::layout == Layout::DN && (!TileData::isRowMajor && TileData::SFractal == SLayout::NoneBox)),
            "TSTORE(GlobalTensor, VecTile) only support ND2ND/DN2DN for b64!");
    }
}

template <typename GlobalData, typename TileData>
PTO_INTERNAL void TStoreUb2gmNd2nd(
    typename GlobalData::DType* dstAddr, __ubuf__ typename TileData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int validRow, int validCol)
{
    PTO_ASSERT(validCol == gShape4, "The validCol of TileData must be equal to the 5th dim(Shape4) of ND shape!");
    PTO_ASSERT(
        validRow == gShape0 * gShape1 * gShape2 * gShape3,
        "The validRow of TileData must be equal to (Shape0 * Shape1 * Shape2 * Shape3) of ND shape!");
    PTO_ASSERT(gShape3 < 4096, "The gshape3 (which equals nBurst) must be less than 4096");
    uint16_t nBurst = gShape3;
    uint32_t lenBurst = validCol * sizeof(typename TileData::DType);
    // A2/A3 GM gap field supports at most UINT32_MAX bytes; split bursts beyond that
    // (and for negative gaps, which the field cannot encode) and address each burst directly.
    const int64_t gmGapElements = gStride3 - gShape4;
    constexpr int64_t maxGmGapElements =
        static_cast<int64_t>(UINT32_MAX) / static_cast<int64_t>(sizeof(typename TileData::DType));
    const bool splitBursts = gmGapElements < 0 || gmGapElements > maxGmGapElements;
    uint32_t gmGap = 0;
    if (!splitBursts) {
        gmGap = static_cast<uint32_t>(gmGapElements * static_cast<int64_t>(sizeof(typename TileData::DType)));
    }
    uint32_t ubGap = ((TileData::Cols - validCol) * sizeof(typename TileData::DType)) >> SHIFT_BLOCK_BYTE;
    typename GlobalData::DType* dstGlobalAddr = dstAddr;
    __ubuf__ typename TileData::DType* srcTileAddr = srcAddr;

    int64_t srcStride2 = static_cast<int64_t>(gShape3) * TileData::Cols;
    int64_t srcStride1 = static_cast<int64_t>(gShape2) * srcStride2;
    int64_t srcStride0 = static_cast<int64_t>(gShape1) * srcStride1;
    for (uint32_t i = 0; i < gShape0; i++) {
        int64_t dstAddr0 = static_cast<int64_t>(i) * gStride0;
        int64_t srcAddr0 = static_cast<int64_t>(i) * srcStride0;
        for (uint32_t j = 0; j < gShape1; j++) {
            int64_t dstAddr1 = static_cast<int64_t>(j) * gStride1;
            int64_t srcAddr1 = static_cast<int64_t>(j) * srcStride1;
            for (uint32_t k = 0; k < gShape2; k++) {
                dstGlobalAddr = dstAddr + dstAddr0 + dstAddr1 + static_cast<int64_t>(k) * gStride2;
                srcTileAddr = srcAddr + srcAddr0 + srcAddr1 + static_cast<int64_t>(k) * srcStride2;
                if (splitBursts) {
                    for (uint32_t burst = 0; burst < nBurst; ++burst) {
                        auto* dstBurstAddr = dstGlobalAddr + static_cast<int64_t>(burst) * gStride3;
                        auto* srcBurstAddr = srcTileAddr + static_cast<int64_t>(burst) * TileData::Cols;
                        TStoreUb2gmInstr<GlobalData, TileData>(dstBurstAddr, srcBurstAddr, 1, lenBurst, 0, ubGap);
                    }
                } else {
                    TStoreUb2gmInstr<GlobalData, TileData>(dstGlobalAddr, srcTileAddr, nBurst, lenBurst, gmGap, ubGap);
                }
            }
        }
    }
}

template <typename GlobalData, typename TileData>
PTO_INTERNAL void TStoreUb2gmDn2dn(
    typename GlobalData::DType* dstAddr, __ubuf__ typename TileData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int validRow, int validCol)
{
    PTO_ASSERT(validRow == gShape3, "The validCol of TileData must be equal to the 4th dim(Shape3) of DN shape!");
    PTO_ASSERT(
        validCol == gShape0 * gShape1 * gShape2 * gShape4,
        "The validRow of TileData must be equal to (Shape0 * Shape1 * Shape2 * Shape4) of DN shape!");
    PTO_ASSERT(gShape4 < 4096, "The gshape4 (which equals nBurst) must be less than 4096");
    uint16_t nBurst = gShape4;
    uint32_t lenBurst = validRow * sizeof(typename TileData::DType);
    // A2/A3 GM gap field supports at most UINT32_MAX bytes; split bursts beyond that
    // (and for negative gaps, which the field cannot encode) and address each burst directly.
    const int64_t gmGapElements = gStride4 - gShape3;
    constexpr int64_t maxGmGapElements =
        static_cast<int64_t>(UINT32_MAX) / static_cast<int64_t>(sizeof(typename TileData::DType));
    const bool splitBursts = gmGapElements < 0 || gmGapElements > maxGmGapElements;
    uint32_t gmGap = 0;
    if (!splitBursts) {
        gmGap = static_cast<uint32_t>(gmGapElements * static_cast<int64_t>(sizeof(typename TileData::DType)));
    }
    uint32_t ubGap = ((TileData::Rows - gShape3) * sizeof(typename TileData::DType)) >> SHIFT_BLOCK_BYTE;
    typename GlobalData::DType* dstGlobalAddr = dstAddr;
    __ubuf__ typename TileData::DType* srcTileAddr = srcAddr;
    int64_t srcStride2 = static_cast<int64_t>(TileData::Rows) * gShape4;
    int64_t srcStride1 = static_cast<int64_t>(gShape2) * srcStride2;
    int64_t srcStride0 = static_cast<int64_t>(gShape1) * srcStride1;

    for (uint32_t i = 0; i < gShape0; i++) {
        int64_t srcAddr0 = static_cast<int64_t>(i) * srcStride0;
        int64_t dstAddr0 = static_cast<int64_t>(i) * gStride0;
        for (uint32_t j = 0; j < gShape1; j++) {
            int64_t srcAddr1 = static_cast<int64_t>(j) * srcStride1;
            int64_t dstAddr1 = static_cast<int64_t>(j) * gStride1;
            for (uint32_t k = 0; k < gShape2; k++) {
                dstGlobalAddr = dstAddr + dstAddr0 + dstAddr1 + static_cast<int64_t>(k) * gStride2;
                srcTileAddr = srcAddr + srcAddr0 + srcAddr1 + static_cast<int64_t>(k) * srcStride2;
                if (splitBursts) {
                    for (uint32_t burst = 0; burst < nBurst; ++burst) {
                        auto* dstBurstAddr = dstGlobalAddr + static_cast<int64_t>(burst) * gStride4;
                        auto* srcBurstAddr = srcTileAddr + static_cast<int64_t>(burst) * TileData::Rows;
                        TStoreUb2gmInstr<GlobalData, TileData>(dstBurstAddr, srcBurstAddr, 1, lenBurst, 0, ubGap);
                    }
                } else {
                    TStoreUb2gmInstr<GlobalData, TileData>(dstGlobalAddr, srcTileAddr, nBurst, lenBurst, gmGap, ubGap);
                }
            }
        }
    }
}

template <typename GlobalData, typename TileData>
PTO_INTERNAL void TStoreUb2gmNz2nz(
    typename GlobalData::DType* dstAddr, __ubuf__ typename TileData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int validRow, int validCol)
{
    static_assert(
        GlobalData::staticShape[3] == FRACTAL_NZ_ROW &&
            GlobalData::staticShape[4] == BLOCK_BYTE_SIZE / sizeof(typename TileData::DType),
        "When TileData is NZ format, the last 2 dim must be static and satisfy [16, 32 / sizeof(DataType)]");
    PTO_ASSERT(
        validCol == gShape0 * gShape1 * gShape4,
        "The validCol of TileData must be equal to Shape0 * Shape1 * Shape4 of NZ shape!");
    PTO_ASSERT(gShape1 < 4096, "The gshape1 (which equals nBurst) must be less than 4096");
    uint16_t nBurst = gShape1;
    uint32_t lenBurst = validRow * C0_SIZE_BYTE;
    // A2/A3 GM gap field supports at most UINT32_MAX bytes; split bursts beyond that
    // (and for negative gaps, which the field cannot encode) and address each burst directly.
    const int64_t gmGapElements = gStride1 - static_cast<int64_t>(validRow) * gShape4;
    constexpr int64_t maxGmGapElements =
        static_cast<int64_t>(UINT32_MAX) / static_cast<int64_t>(sizeof(typename TileData::DType));
    const bool splitBursts = gmGapElements < 0 || gmGapElements > maxGmGapElements;
    uint32_t gmGap = 0;
    if (!splitBursts) {
        gmGap = static_cast<uint32_t>(gmGapElements * static_cast<int64_t>(sizeof(typename TileData::DType)));
    }
    uint32_t ubGap = TileData::Rows - validRow;

    typename GlobalData::DType* dstGlobalAddr = dstAddr;
    __ubuf__ typename TileData::DType* srcTileAddr = srcAddr;

    int64_t tileStride = static_cast<int64_t>(TileData::Rows) * gShape1 * gShape4;
    for (uint32_t i = 0; i < gShape0; i++) {
        dstGlobalAddr = dstAddr + static_cast<int64_t>(i) * gStride0;
        srcTileAddr = srcAddr + static_cast<int64_t>(i) * tileStride;
        if (splitBursts) {
            const int64_t srcBurstStride = static_cast<int64_t>(TileData::Rows) * gShape4;
            for (uint32_t burst = 0; burst < nBurst; ++burst) {
                auto* dstBurstAddr = dstGlobalAddr + static_cast<int64_t>(burst) * gStride1;
                auto* srcBurstAddr = srcTileAddr + static_cast<int64_t>(burst) * srcBurstStride;
                TStoreUb2gmInstr<GlobalData, TileData>(dstBurstAddr, srcBurstAddr, 1, lenBurst, 0, ubGap);
            }
        } else {
            TStoreUb2gmInstr<GlobalData, TileData>(dstGlobalAddr, srcTileAddr, nBurst, lenBurst, gmGap, ubGap);
        }
    }
}

template <typename GlobalData, typename TileData, TStoreL2Hint l2Control = TStoreL2Hint::NormalFirstVictim>
__tf__ PTO_INTERNAL void TStore(
    typename GlobalData::DType __out__* dst, typename TileData::TileDType __in__ src, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int validRow, int validCol)
{
    (void)l2Control;
    __ubuf__ typename TileData::DType* srcAddr = (__ubuf__ typename TileData::DType*)__cce_get_tile_ptr(src);
    typename GlobalData::DType* dstAddr = dst;

    if constexpr (TileData::isRowMajor & (TileData::SFractal == SLayout::NoneBox)) {
        TStoreUb2gmNd2nd<GlobalData, TileData>(
            dstAddr, srcAddr, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3,
            gStride4, validRow, validCol);
    } else if constexpr (!TileData::isRowMajor & (TileData::SFractal == SLayout::NoneBox)) {
        TStoreUb2gmDn2dn<GlobalData, TileData>(
            dstAddr, srcAddr, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3,
            gStride4, validRow, validCol);
    } else if constexpr (!TileData::isRowMajor & (TileData::SFractal == SLayout::RowMajor)) {
        TStoreUb2gmNz2nz<GlobalData, TileData>(
            dstAddr, srcAddr, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3,
            gStride4, validRow, validCol);
    }
}

template <
    typename GlobalData, typename TileData, typename FpTileData, QuantMode_t quantizationMode = QuantMode_t::NoQuant,
    ReluPreMode reluPreMode = ReluPreMode::NoRelu, STPhase Phase = STPhase::Unspecified>
__tf__ AICORE void TStoreAccFp(
    typename GlobalData::DType __out__* dst, typename TileData::TileDType __in__ src,
    typename FpTileData::TileDType __in__ fp, int gShape0, int gShape1, int gShape2, int gShape3, int gShape4,
    int gStride0, int gStride1, int gStride2, int gStride3, int gStride4, int validRow, int validCol)
{
    __fbuf__ typename FpTileData::DType* fpDstAddr = (__fbuf__ typename FpTileData::DType*)__cce_get_tile_ptr(fp);
    uint64_t deqTensorAddr = ((uint64_t)fpDstAddr >> static_cast<uint64_t>(7)) << 8;
    set_fpc(deqTensorAddr);
    pipe_barrier(PIPE_FIX);
    if constexpr (GlobalData::layout == Layout::ND) {
        TStoreAccNz2nd<GlobalData, TileData, quantizationMode, reluPreMode, Phase>(
            dst, __cce_get_tile_ptr(src), gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2,
            gStride3, gStride4, validRow, validCol);
    } else if constexpr (GlobalData::layout == Layout::NZ) {
        TStoreAccNz2nz<GlobalData, TileData, quantizationMode, reluPreMode, Phase>(
            dst, __cce_get_tile_ptr(src), gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2,
            gStride3, gStride4, validRow, validCol);
    } else if constexpr (GlobalData::layout == Layout::NC1HWC0) {
        TStoreAccNz2NC1HWC0<GlobalData, TileData, quantizationMode, reluPreMode, Phase>(
            dst, __cce_get_tile_ptr(src), gShape0, gShape1, gShape2, gShape3, gShape4, gStride1, gStride3, validRow,
            validCol);
    } else if constexpr (GlobalData::layout == Layout::NDC1HWC0) {
        TStoreAccNz2NDC1HWC0<GlobalData, TileData, quantizationMode, reluPreMode, Phase>(
            dst, __cce_get_tile_ptr(src), gShape0, gShape1, gShape2, gShape3, gShape4, gStride2, gStride4, validRow,
            validCol);
    }
}

#endif
