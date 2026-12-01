/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TLOAD_COMMON_REGISTER
#define TLOAD_COMMON_REGISTER
#include <pto/common/arch_macro.hpp>
#include <pto/common/utils.hpp>

namespace pto {
constexpr uint64_t TLOAD_MAX_SRC_STRIDE = (1ULL << 40) - 1;

// Templated L2-aware base for A5/A6. Kirin keeps non-template LoadOpBase (NormalFirstVictim).
template <TLoadL2Hint l2Control>
struct LoadOpL2Base {
private:
    static constexpr int MAX_UNROLLED_BURSTS = 8;

    template <int UnrollFactor, typename T, typename U>
    PTO_INTERNAL static void loadUbFallback(
        __ubuf__ T* dst, __gm__ U* src, uint32_t nBurst, uint32_t lenBurst, uint64_t gmStride, uint32_t ubStride,
        bool enableUBPad)
    {
        using LoadT = LoadTypeBySize_t<T>;
#pragma unroll UnrollFactor
        for (uint32_t i = 0; i < nBurst; ++i) {
            auto dstBurst =
                reinterpret_cast<__ubuf__ LoadT*>(reinterpret_cast<__ubuf__ uint8_t*>(dst) + uint64_t(i) * ubStride);
            auto srcBurst =
                reinterpret_cast<__gm__ LoadT*>(reinterpret_cast<__gm__ uint8_t*>(src) + uint64_t(i) * gmStride);
            pto_copy_gm_to_ubuf_align_v2(
                dstBurst, srcBurst, 0 /*sid*/, 1, lenBurst, 0, 0, enableUBPad, static_cast<uint8_t>(l2Control), 0, 0);
        }
    }

    template <int UnrollFactor, typename T>
    PTO_INTERNAL static void loadL1Fallback(
        __cbuf__ T* dst, __gm__ T* src, uint32_t nBurst, uint32_t lenBurst, uint64_t srcStride, uint32_t dstStride,
        uint32_t padCount)
    {
#pragma unroll UnrollFactor
        for (uint32_t i = 0; i < nBurst; ++i) {
            auto dstBurst =
                reinterpret_cast<__cbuf__ T*>(reinterpret_cast<__cbuf__ uint8_t*>(dst) + uint64_t(i) * dstStride);
            auto srcBurst =
                reinterpret_cast<__gm__ T*>(reinterpret_cast<__gm__ uint8_t*>(src) + uint64_t(i) * srcStride);
            pto_copy_gm_to_cbuf_align_v2(
                dstBurst, srcBurst, 0 /*sid*/, 1, lenBurst, 0, padCount, true, static_cast<uint8_t>(l2Control), 0, 0);
        }
    }

public:
    template <typename T, typename U>
    PTO_INTERNAL static void TLoadInstr(
        __ubuf__ T* dst, __gm__ U* src, uint32_t nBurst, uint32_t lenBurst, uint64_t gmStride, uint32_t ubStride,
        bool enableUBPad)
    {
        using LoadT = LoadTypeBySize_t<T>;
        if (gmStride <= TLOAD_MAX_SRC_STRIDE) {
            pto_copy_gm_to_ubuf_align_v2(
                reinterpret_cast<__ubuf__ LoadT*>(dst), reinterpret_cast<__gm__ LoadT*>(src), 0 /*sid*/, nBurst,
                lenBurst, 0, 0, enableUBPad, static_cast<uint8_t>(l2Control), gmStride, ubStride);
            return;
        }
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
        // Unroll only small, known burst counts; keep dynamic and large loops compact.
        if (__builtin_constant_p(nBurst) && nBurst <= MAX_UNROLLED_BURSTS) {
            loadUbFallback<MAX_UNROLLED_BURSTS>(dst, src, nBurst, lenBurst, gmStride, ubStride, enableUBPad);
            return;
        }
#endif
        loadUbFallback<1>(dst, src, nBurst, lenBurst, gmStride, ubStride, enableUBPad);
    }

    template <typename T>
    PTO_INTERNAL static void TLoadCubeInstr(
        __cbuf__ T* dst, __gm__ T* src, uint32_t nBurst, uint32_t lenBurst, uint64_t srcStride, uint32_t dstStride,
        uint32_t padCount)
    {
        if constexpr (sizeof(T) == sizeof(uint64_t)) {
            padCount *= sizeof(uint64_t) / sizeof(uint32_t);
        }
        if (srcStride <= TLOAD_MAX_SRC_STRIDE) {
            pto_copy_gm_to_cbuf_align_v2(
                dst, src, 0 /*sid*/, nBurst, lenBurst, 0, padCount, true, static_cast<uint8_t>(l2Control), srcStride,
                dstStride);
            return;
        }
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
        // Unroll only small, known burst counts; keep dynamic and large loops compact.
        if (__builtin_constant_p(nBurst) && nBurst <= MAX_UNROLLED_BURSTS) {
            loadL1Fallback<MAX_UNROLLED_BURSTS>(dst, src, nBurst, lenBurst, srcStride, dstStride, padCount);
            return;
        }
#endif
        loadL1Fallback<1>(dst, src, nBurst, lenBurst, srcStride, dstStride, padCount);
    }
};

struct LoadOpBase : LoadOpL2Base<TLoadL2Hint::NormalFirstVictim> {
    using LoadOpL2Base<TLoadL2Hint::NormalFirstVictim>::TLoadInstr;
    using LoadOpL2Base<TLoadL2Hint::NormalFirstVictim>::TLoadCubeInstr;
};

template <typename Op, typename TileData, typename GlobalData>
PTO_INTERNAL void TLoadVecND2ND(
    __ubuf__ typename TileData::DType* dstAddr, typename GlobalData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int validRow, int validCol, bool enableUBPad);

template <typename Op, typename TileData, typename GlobalData>
PTO_INTERNAL void TLoadVecDN2DN(
    __ubuf__ typename TileData::DType* dstAddr, typename GlobalData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int validRow, int validCol, bool enableUBPad);

template <typename Op, typename TileData, typename GlobalData>
PTO_INTERNAL void TLoadCubeND2ND(
    __cbuf__ typename TileData::DType* dst, typename GlobalData::DType* src, int gShape0, int gShape1, int gShape2,
    int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3, int64_t gStride4,
    int validRow, int validCol);

template <typename Op, typename TileData, typename GlobalData>
PTO_INTERNAL void TLoadCubeDN2DN(
    __cbuf__ typename TileData::DType* dst, typename GlobalData::DType* src, int gShape0, int gShape1, int gShape2,
    int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3, int64_t gStride4,
    int validRow, int validCol);

template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL void TLoad5HD(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int srcShape0, int srcShape1,
    int srcShape2, int srcShape3, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int dstShape0, int dstShape1, int dstShape2, int dstShape3);

template <typename Op, typename TileData, typename GlobalData>
PTO_INTERNAL void TLoadVecNZ2NZ(
    __ubuf__ typename TileData::DType* dstAddr, typename GlobalData::DType* srcAddr, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int validRow, int validCol)
{
    uint32_t nBurst = gShape1;
    uint32_t lenBurst = validRow * C0_SIZE_BYTE;
    uint64_t gmStride = GetByteSize<typename TileData::DType>(gStride1);
    uint32_t ubStride = TileData::Rows * C0_SIZE_BYTE;

    typename GlobalData::DType* srcAddrP = srcAddr;
    __ubuf__ typename TileData::DType* dstAddrP = dstAddr;

    int64_t tileStride = int64_t(gShape1) * TileData::Rows * gShape4;
    set_loop_size_outtoub(1ULL << 21 | 1ULL);
    if constexpr (caps::IsFP4<typename TileData::DType>()) {
        tileStride = tileStride >> 1; // fp4 dstAddr offset need divide 2 as use b8 to move
        gStride0 = gStride0 >> 1;     // fp4 srcAddr offset need divide 2 as use b8 to move
    }
    for (uint32_t i = 0; i < gShape0; i++) {
        srcAddrP = srcAddr + int64_t(i) * gStride0;
        dstAddrP = dstAddr + i * tileStride;
        Op::TLoadInstr(dstAddrP, srcAddrP, nBurst, lenBurst, gmStride, ubStride, 0);
    }
}

template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL OP_NAME(TLOAD) OP_TYPE(memory) void TLoad(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int validRow, int validCol)
{
    __ubuf__ typename TileData::DType* dstAddr = (__ubuf__ typename TileData::DType*)__cce_get_tile_ptr(dst);
    typename GlobalData::DType* srcAddr = src;
    constexpr bool enableUBPad = TileData::PadVal != PadValue::Null;
    if constexpr (enableUBPad) {
        pto_set_tload_pad_val<TileType::Vec>(GetPadValue<TileData>());
    }
    if constexpr (TileData::isRowMajor && (TileData::SFractal == SLayout::NoneBox)) {
        TLoadVecND2ND<Op, TileData, GlobalData>(
            dstAddr, srcAddr, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3,
            gStride4, validRow, validCol, enableUBPad);
    } else if constexpr (!TileData::isRowMajor && (TileData::SFractal == SLayout::NoneBox)) {
        TLoadVecDN2DN<Op, TileData, GlobalData>(
            dstAddr, srcAddr, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3,
            gStride4, validRow, validCol, enableUBPad);
    } else if constexpr (!TileData::isRowMajor && (TileData::SFractal == SLayout::RowMajor)) {
        TLoadVecNZ2NZ<Op, TileData, GlobalData>(
            dstAddr, srcAddr, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3,
            gStride4, validRow, validCol);
    }
}

template <typename TileData, typename GlobalData>
PTO_INTERNAL void TLoadCubeCheck()
{
    // support ND2NZ DN2NZ ND2ND DN2DN NZ2NZ DN2ZN
    static_assert(
        ((GlobalData::layout == pto::Layout::ND) &&
         (!TileData::isRowMajor && (TileData::SFractal == SLayout::RowMajor))) ||
            ((GlobalData::layout == pto::Layout::DN) &&
             (!TileData::isRowMajor && (TileData::SFractal == SLayout::RowMajor))) ||
            ((GlobalData::layout == pto::Layout::NZ) &&
             (!TileData::isRowMajor && (TileData::SFractal == SLayout::RowMajor))) ||
            (((GlobalData::layout == pto::Layout::ND) &&
              (TileData::isRowMajor && (TileData::SFractal == SLayout::NoneBox)))) ||
            (((GlobalData::layout == pto::Layout::DN) &&
              (!TileData::isRowMajor && (TileData::SFractal == SLayout::NoneBox)))) ||
            (((GlobalData::layout == pto::Layout::DN) &&
              (TileData::isRowMajor && (TileData::SFractal == SLayout::ColMajor)))),
        "Fix: now only support ND2NZ DN2NZ ND2ND DN2DN NZ2NZ DN2ZN in current platform");

    // L1 space check
    static_assert(TileData::Rows <= 16384, "Fix: TileData::Rows must less than 16384 in L1");
    static_assert(
        TileData::Rows * TileData::Cols <= 512 * 1024, "Fix: TileData static shape must less than 512KB in L1");

    // ND2NZ or DN2NZ
    if constexpr (
        (GlobalData::layout == pto::Layout::ND || GlobalData::layout == pto::Layout::DN) &&
        (!TileData::isRowMajor && (TileData::SFractal == SLayout::RowMajor))) {
        static_assert(TileData::SFractalSize == 512, "Fix: TileData SFractalSize must be 512 of NZ format in L1");
        // GlobalTensor is 2 dim, or 3 dim with DIM_2 mapped onto the hardware nd-matrix loop (ndNum).
        static_assert(
            GlobalData::staticShape[0] == 1 && GlobalData::staticShape[1] == 1,
            "Fix: GlobalTensor input shape now only support 2 dim, or 3 dim with Shape2 as ndNum");
        constexpr bool multiNd = GlobalData::staticShape[2] != 1;
        static_assert(
            !multiNd || GlobalData::layout == pto::Layout::ND,
            "Fix: GlobalTensor Shape2 != 1 (multi-ND) is only supported for ND2NZ, not DN2NZ");
        static_assert(
            !multiNd || caps::SupportsNd2nzMultiND<>(),
            "Fix: GlobalTensor Shape2 != 1 (multi-ND ND2NZ) is not supported on current platform");
        static_assert(
            !multiNd || !caps::IsFP4<typename TileData::DType>(), "Fix: multi-ND ND2NZ does not support fp4/hif4");
        if constexpr (caps::IsFP4<typename TileData::DType>()) {
            static_assert(
                GlobalData::layout != pto::Layout::DN &&
                    !(TileData::isRowMajor && (TileData::SFractal == SLayout::ColMajor)),
                "Fix: DN2NZ not support if input dtype is fp4");
        }
    }

    // DN2ZN uses the same ND2NZ DMA with the logical row/column axes exchanged.
    if constexpr (
        GlobalData::layout == pto::Layout::DN && TileData::isRowMajor && TileData::SFractal == SLayout::ColMajor &&
        GlobalData::staticShape[2] != 1) {
        static_assert(
            GlobalData::staticShape[0] == 1 && GlobalData::staticShape[1] == 1,
            "Fix: multi-ND DN2ZN requires Shape0 == Shape1 == 1");
        static_assert(TileData::SFractalSize == 512, "Fix: multi-ND DN2ZN requires a 512-byte ZN fractal");
        static_assert(
            sizeof(typename TileData::DType) <= 4 && !caps::IsFP4<typename TileData::DType>(),
            "Fix: multi-ND DN2ZN only supports b8, b16 and b32, not fp4/hif4");
        static_assert(
            GlobalData::staticShape[2] == 1 || caps::SupportsNd2nzMultiND<>(),
            "Fix: multi-ND DN2ZN is not supported on current platform");
        static_assert(TileData::Cols <= 65535, "Fix: multi-ND DN2ZN destination stride must fit in 16 bits");
    }

    // NZ2NZ
    if constexpr (
        (GlobalData::layout == pto::Layout::NZ) &&
        (!TileData::isRowMajor && (TileData::SFractal == SLayout::RowMajor))) {
        if constexpr (caps::IsFP4<typename TileData::DType>()) {
            static_assert(
                BLOCK_BYTE_SIZE * 2 == GlobalData::staticShape[4] && BLOCK_LEN == GlobalData::staticShape[3],
                "Fix: Src GlobalTensor staticShape[3][4] must be satisfied with NZ format require!");
        } else {
            static_assert(
                BLOCK_BYTE_SIZE / sizeof(typename GlobalData::DType) == GlobalData::staticShape[4] &&
                    BLOCK_LEN == GlobalData::staticShape[3],
                "Fix: Src GlobalTensor staticShape[3][4] must be satisfied with NZ format require!");
        }
    }
}

template <typename Op, typename TileData, typename GlobalData>
PTO_INTERNAL void TLoadCubeND2NZ(
    __cbuf__ typename TileData::DType* dst, typename GlobalData::DType* src, int gShape0, int gShape1, int gShape2,
    int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3, int64_t gStride4,
    int validRow, int validCol)
{
    // ZN [D, M] aliases NZ [M, D]: the merged extent and C0-block stride use tile columns.
    constexpr bool isZn = TileData::isRowMajor && TileData::SFractal == SLayout::ColMajor;
    constexpr bool multiNd = (GlobalData::layout == pto::Layout::ND || isZn) && GlobalData::staticShape[2] != 1;
    constexpr auto instrLayout = isZn ? pto::Layout::ND : GlobalData::layout;
    const int matrixRows = isZn ? gShape4 : gShape3;
    const int validRows = isZn ? validCol : validRow;
    uint16_t nValue = matrixRows;
    uint32_t dValue = isZn ? validRow : validCol;
    if constexpr (caps::IsFP4<typename TileData::DType>()) {
        dValue = (dValue + 1) >> 1; // move fp4 as b8, ceil division to include last nibble for odd counts
    }
    if constexpr (sizeof(typename TileData::DType) == sizeof(uint64_t)) {
        dValue = dValue << 1; // move b64 as b32
    }

    uint64_t loop1SrcStride = GetByteSize<typename TileData::DType>(gStride3);
    if constexpr (GlobalData::layout == pto::Layout::DN) {
        loop1SrcStride = GetByteSize<typename TileData::DType>(gStride4);
    }
    // DIM_2 stacks complete matrices along NZ rows or ZN columns, followed by a partial matrix.
    uint16_t ndNum = 1;
    uint16_t tailRows = 0;
    uint16_t loop4DstStride = 0;
    uint64_t loop4SrcStride = 0;
    if constexpr (multiNd) {
        PTO_ASSERT(gShape2 > 0 && gShape2 <= 65535, "The Shape2 (ndNum) of GlobalTensor must be in [1, 65535]!");
        if constexpr (isZn) {
            PTO_ASSERT(gStride3 == 1, "The Stride3 must be 1 in multi-ND DN2ZN!");
            PTO_ASSERT(gShape4 > 0 && gShape4 <= 16384, "The Shape4 of GlobalTensor must be in [1, 16384]!");
            PTO_ASSERT(validCol > 0 && validCol <= TileData::Cols, "The validCol must be in [1, TileData::Cols]!");
            PTO_ASSERT(
                validCol <= static_cast<int64_t>(gShape2) * gShape4,
                "The validCol must not exceed Shape2 * Shape4 in multi-ND DN2ZN!");
            PTO_ASSERT(
                validRow > 0 && validRow <= TileData::Rows && validRow <= gShape3,
                "The validRow must be in [1, min(TileData::Rows, Shape3)] in multi-ND DN2ZN!");
        } else {
            PTO_ASSERT(gShape3 > 0 && gShape3 <= 16384, "The Shape3 of GlobalTensor must be in range of [1, 16384]!");
            PTO_ASSERT(validRow > 0 && validRow <= TileData::Rows, "The validRow must be in [1, TileData::Rows]!");
            PTO_ASSERT(
                validRow <= static_cast<int64_t>(gShape2) * gShape3,
                "The validRow must not exceed Shape2 * Shape3 in multi-ND ND2NZ!");
        }
        ndNum = static_cast<uint16_t>(validRows / matrixRows);
        tailRows = static_cast<uint16_t>(validRows % matrixRows);
        loop4DstStride = nValue; // one nd matrix takes nValue rows in the NZ tile, unit is 32B
        loop4SrcStride = static_cast<uint64_t>(gStride2) * sizeof(typename TileData::DType);
    }
    uint16_t loop2DstStride = 1;
    uint16_t loop3DstStride = isZn ? TileData::Cols : TileData::Rows;  // unit is 32B
    uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48; // MTE2_NZ_PARA[63:48]
    mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;         // MTE2_NZ_PARA[47:32]
    mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;         // MTE2_NZ_PARA[31:16]
    mte2NzPara |= static_cast<uint64_t>(ndNum);                        // MTE2_NZ_PARA[15:0]
    if (ndNum != 0) {
        set_mte2_nz_para(mte2NzPara);
        Op::template TLoadCubeInstr<instrLayout>(dst, src, loop1SrcStride, nValue, dValue, loop4SrcStride);
    }
    if constexpr (multiNd) {
        if (tailRows != 0) {
            // Keep the full tile's C0-block stride when appending the partial ND matrix.
            const uint64_t tailPara =
                (static_cast<uint64_t>(loop3DstStride) << 32) | (static_cast<uint64_t>(loop2DstStride) << 16) | 1ULL;
            set_mte2_nz_para(tailPara);
            const uint64_t dstOffset =
                static_cast<uint64_t>(validRows - tailRows) * (BLOCK_BYTE_SIZE / sizeof(typename TileData::DType));
            const uint64_t srcOffset = static_cast<uint64_t>(ndNum) * gStride2;
            Op::template TLoadCubeInstr<instrLayout>(
                dst + dstOffset, src + srcOffset, loop1SrcStride, tailRows, dValue, 0);
        }
    }
}
template <typename Op, typename TileData, typename GlobalData>
PTO_INTERNAL void TLoadCubeNZ2NZ(
    __cbuf__ typename TileData::DType* dst, typename GlobalData::DType* src, int gShape0, int gShape1, int gShape2,
    int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3, int64_t gStride4,
    int validRow, int validCol)
{
    __cbuf__ typename TileData::DType* dstAddrP = dst;
    typename GlobalData::DType* srcAddrP = src;
    uint32_t nBurst = gShape1;
    uint32_t lenBurst = validRow * BLOCK_BYTE_SIZE;
    uint64_t gmStride = GetByteSize<typename TileData::DType>(gStride1);
    uint32_t dstStride = TileData::Rows * BLOCK_BYTE_SIZE;

    int64_t tileStride = int64_t(gShape1) * TileData::Rows * gShape4;
    if constexpr (caps::IsFP4<typename TileData::DType>()) {
        gStride0 = gStride0 >> 1;     // fp4 srcAddr offset need divide 2 as use b8 to move
        tileStride = tileStride >> 1; // fp4 dstAddr offset need divide 2 as use b8 to move
    }
    set_loop_size_outtol1(1ULL << 21 | 1ULL);
    for (uint32_t i = 0; i < gShape0; i++) {
        srcAddrP = src + int64_t(i) * gStride0;
        dstAddrP = dst + i * tileStride;
        Op::TLoadCubeInstr(dstAddrP, srcAddrP, nBurst, lenBurst, gmStride, dstStride, 0);
    }
}

template <typename Op, typename TileData, typename GlobalData>
PTO_INTERNAL void TLoadCubeDN2ZN(
    __cbuf__ typename TileData::DType* dst, typename GlobalData::DType* src, int gShape0, int gShape1, int gShape2,
    int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3, int64_t gStride4,
    int validRow, int validCol)
{
    TLoadCubeND2NZ<Op, TileData, GlobalData>(
        dst, src, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3, gStride4,
        validRow, validCol);
}

template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL void TLoadCube(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int gShape0, int gShape1,
    int gShape2, int gShape3, int gShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int validRow, int validCol)
{
#if defined(PTO_COMPILE_CUBE)
    using L1Type = __cbuf__ typename TileData::DType*;
    L1Type dstAddr = (L1Type)__cce_get_tile_ptr(dst);

    // ND2NZ or DN2NZ
    if constexpr (
        (GlobalData::layout == pto::Layout::ND || GlobalData::layout == pto::Layout::DN) &&
        (!TileData::isRowMajor && (TileData::SFractal == SLayout::RowMajor))) {
        TLoadCubeND2NZ<Op, TileData, GlobalData>(
            dstAddr, src, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3, gStride4,
            validRow, validCol);

    } else if constexpr (
        (GlobalData::layout == pto::Layout::NZ) &&
        (!TileData::isRowMajor && (TileData::SFractal == SLayout::RowMajor))) {
        TLoadCubeNZ2NZ<Op, TileData, GlobalData>(
            dstAddr, src, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3, gStride4,
            validRow, validCol);
    } else if constexpr ((GlobalData::layout == pto::Layout::ND &&
                          (TileData::isRowMajor && (TileData::SFractal == SLayout::NoneBox)))) {
        // ND2ND support cols padding
        TLoadCubeND2ND<Op, TileData, GlobalData>(
            dstAddr, src, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3, gStride4,
            validRow, validCol);
    } else if constexpr (
        GlobalData::layout == pto::Layout::DN && (!TileData::isRowMajor && (TileData::SFractal == SLayout::NoneBox))) {
        // dn support rows padding
        TLoadCubeDN2DN<Op, TileData, GlobalData>(
            dstAddr, src, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3, gStride4,
            validRow, validCol);
    } else if constexpr (
        GlobalData::layout == pto::Layout::DN && (TileData::isRowMajor && (TileData::SFractal == SLayout::ColMajor))) {
        TLoadCubeDN2ZN<Op, TileData, GlobalData>(
            dstAddr, src, gShape0, gShape1, gShape2, gShape3, gShape4, gStride0, gStride1, gStride2, gStride3, gStride4,
            validRow, validCol);
    }
#endif
}

template <typename TileData, typename GlobalData>
PTO_INTERNAL constexpr bool IsScale()
{
    if constexpr (
        GlobalData::layout == pto::Layout::MX_A_ND || GlobalData::layout == pto::Layout::MX_A_DN ||
        GlobalData::layout == pto::Layout::MX_A_ZZ || GlobalData::layout == pto::Layout::MX_B_ND ||
        GlobalData::layout == pto::Layout::MX_B_DN || GlobalData::layout == pto::Layout::MX_B_NN ||
        GlobalData::layout == pto::Layout::HIF4_A_ZZ || GlobalData::layout == pto::Layout::HIF4_B_NN ||
        GlobalData::layout == pto::Layout::HIF4_SCALE_ND || GlobalData::layout == pto::Layout::HIF4_SCALE_DN) {
        return true;
    }
    return false;
}

template <typename TileData, typename GlobalData>
PTO_INTERNAL void StaticCheck()
{
    static_assert(
        (sizeof(typename TileData::DType) == 1) || (sizeof(typename TileData::DType) == 2) ||
            (sizeof(typename TileData::DType) == 4) || (sizeof(typename TileData::DType) == 8),
        "Fix: Data type must be b8/b16/b32/b64");
    if constexpr (caps::IsInt64<typename TileData::DType>()) {
        static_assert(
            TileData::PadVal == PadValue::Null || TileData::PadVal == PadValue::Zero,
            "Fix: TileData::PadVal only support Null or Zero in B64 mode");
    }
    if constexpr (
        GlobalData::layout != pto::Layout::HIF4_SCALE_ND && GlobalData::layout != pto::Layout::HIF4_SCALE_DN) {
        static_assert(
            sizeof(typename TileData::DType) == sizeof(typename GlobalData::DType),
            "Fix: Source dtype must be same with dst dtype!");
    }

    // for static shape case, enforce the global tensor (tiled) shape matching with vecTile valid shape for xfer
    if constexpr (TileData::Loc == pto::TileType::Vec) {
        static_assert(
            ((GlobalData::layout == pto::Layout::ND) &&
             (TileData::isRowMajor && (TileData::SFractal == SLayout::NoneBox))) ||
                ((GlobalData::layout == pto::Layout::DN) &&
                 (!TileData::isRowMajor && (TileData::SFractal == SLayout::NoneBox))) ||
                ((GlobalData::layout == pto::Layout::NZ) &&
                 (!TileData::isRowMajor && (TileData::SFractal == SLayout::RowMajor))),
            "Src and dst layout must be same!");
        if constexpr (TileData::isRowMajor && (TileData::SFractal == SLayout::NoneBox)) {
            if constexpr (TileData::ValidCol > 0 && GlobalData::staticShape[4] > 0) {
                static_assert(
                    TileData::ValidCol == GlobalData::staticShape[4],
                    "Fix: Src GlobalTensor Col and Tile ValidCol must be the same!");
            }
            if constexpr (
                TileData::ValidRow > 0 && GlobalData::staticShape[0] > 0 && GlobalData::staticShape[1] > 0 &&
                GlobalData::staticShape[2] > 0 && GlobalData::staticShape[3] > 0) {
                constexpr const int mergedRows = GlobalData::staticShape[0] * GlobalData::staticShape[1] *
                                                 GlobalData::staticShape[2] * GlobalData::staticShape[3];
                static_assert(
                    TileData::ValidRow == mergedRows,
                    "Fix: Src GlobalTensor Row Products and Tile ValidRow must be the same!");
            }
        }
        if constexpr (
            (GlobalData::layout == pto::Layout::NZ) &&
            (!TileData::isRowMajor && (TileData::SFractal == SLayout::RowMajor))) {
            if constexpr (caps::IsFP4<typename TileData::DType>()) {
                static_assert(
                    BLOCK_BYTE_SIZE * 2 == GlobalData::staticShape[4] && BLOCK_LEN == GlobalData::staticShape[3],
                    "Fix: Src GlobalTensor staticShape[3][4] must be satisfied with NZ format require!");
            } else {
                static_assert(
                    BLOCK_BYTE_SIZE / sizeof(typename GlobalData::DType) == GlobalData::staticShape[4] &&
                        BLOCK_LEN == GlobalData::staticShape[3],
                    "Fix: Src GlobalTensor staticShape[3][4] must be satisfied with NZ format require!");
            }
        }
    }
}

template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL void TLoadFractalZ(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int srcShape0, int srcShape1,
    int srcShape2, int srcShape3, int srcShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int dstShape0, int dstShape1, int dstShape2, int dstShape3)
{
    __cbuf__ typename TileData::DType* dstAddr = (__cbuf__ typename TileData::DType*)__cce_get_tile_ptr(dst);
    typename GlobalData::DType* srcAddr = src;

    constexpr uint32_t c0ElemCount = C0_SIZE_BYTE / sizeof(typename TileData::DType);
    typename GlobalData::DType* srcAddrP = srcAddr;
    __cbuf__ typename TileData::DType* dstAddrP = dstAddr;

    // ConvTile layout is [C1HW,N/16,16,C0]
    static_assert(
        TileData::staticShape[2] == FRACTAL_NZ_ROW && TileData::staticShape[3] == c0ElemCount,
        "Fix: The TileData last 2 dim must be static and satisfy [16, 32 / sizeof(DataType)]");
    static_assert(
        GlobalData::staticShape[3] == FRACTAL_NZ_ROW && GlobalData::staticShape[4] == c0ElemCount,
        "Fix: The GlobalTensor last 2 dim must be static and satisfy [16, 32 / sizeof(DataType)]");

    PTO_ASSERT(
        srcShape1 == dstShape0 && srcShape2 == dstShape1 && srcShape3 == dstShape2 && srcShape4 == dstShape3,
        "Fix: layout is [C1HW,N/16,16,C0], srcShape dstShape should be same!");
    uint32_t nBurst = dstShape0; // [1, srcShape1, srcShape2, 16, c0]
    uint32_t lenBurst = dstShape1 * dstShape2 * BLOCK_BYTE_SIZE;
    uint64_t gmStride = GetByteSize<typename TileData::DType>(gStride1);
    uint32_t dstStride = dstShape1 * dstShape2 * BLOCK_BYTE_SIZE;
#if defined(PTO_COMPILE_CUBE)
    set_loop_size_outtol1(1ULL << 21 | 1ULL); // use normal mode
    Op::TLoadCubeInstr(dstAddrP, srcAddrP, nBurst, lenBurst, gmStride, dstStride, 0);
#endif
}

} // namespace pto
#endif // TLOAD_COMMON_REGISTER
