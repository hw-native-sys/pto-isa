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

// GM -> L1 load for NC1HWC0 / C1HWNC0 sources whose shape equals the destination
// ConvTile shape. The load is expressed through Op so each architecture reuses
// its own copy intrinsic and loop-stride programming.
template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL void TLoad5HD(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int srcShape0, int srcShape1,
    int srcShape2, int srcShape3, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int dstShape0, int dstShape1, int dstShape2, int dstShape3)
{
    __cbuf__ typename TileData::DType* dstAddr = (__cbuf__ typename TileData::DType*)__cce_get_tile_ptr(dst);
    typename GlobalData::DType* srcAddr = src;

    constexpr uint32_t c0ElemCount = C0_SIZE_BYTE / sizeof(typename TileData::DType);

    PTO_ASSERT(
        srcShape1 == dstShape1 && srcShape2 == dstShape2 && srcShape0 == dstShape0 && srcShape3 == dstShape3,
        "Fix: when layout is NC1HWC0 or C1HWNC0, srcShape and dstShape should be the same! "
        "srcShape0=%d, dstShape0=%d (expected srcShape0 == dstShape0); "
        "srcShape1=%d, dstShape1=%d (expected srcShape1 == dstShape1); "
        "srcShape2=%d, dstShape2=%d (expected srcShape2 == dstShape2); "
        "srcShape3=%d, dstShape3=%d (expected srcShape3 == dstShape3).",
        srcShape0, dstShape0, srcShape1, dstShape1, srcShape2, dstShape2, srcShape3, dstShape3);

    uint32_t nBurst = dstShape2;
    // lenBurst gmStride dstStride unit is byte
    uint32_t lenBurst = GetByteSize<typename TileData::DType>(dstShape3 * c0ElemCount);
    uint64_t gmStride = GetByteSize<typename TileData::DType>(gStride2);
    uint32_t dstStride = lenBurst;

    uint64_t loop2 = dstShape0;
    uint64_t loop1 = dstShape1;
    uint64_t loop2SrcStride = GetByteSize<typename TileData::DType>(gStride0);
    uint64_t loop2DstStride = GetByteSize<typename TileData::DType>(dstShape1 * dstShape2 * dstShape3 * c0ElemCount);

    uint64_t loop1SrcStride = GetByteSize<typename TileData::DType>(gStride1);
    uint64_t loop1DstStride = GetByteSize<typename TileData::DType>(dstShape2 * dstShape3 * c0ElemCount);
#if defined(PTO_COMPILE_CUBE)
    if (loop1SrcStride > TLOAD_MAX_SRC_STRIDE || loop2SrcStride > TLOAD_MAX_SRC_STRIDE) {
        set_loop_size_outtol1(1ULL << 21 | 1ULL);
        for (uint32_t i = 0; i < loop2; ++i) {
            for (uint32_t j = 0; j < loop1; ++j) {
                auto srcLoop = reinterpret_cast<decltype(srcAddr)>(
                    reinterpret_cast<__gm__ uint8_t*>(srcAddr) + i * loop2SrcStride + j * loop1SrcStride);
                auto dstLoop = reinterpret_cast<decltype(dstAddr)>(
                    reinterpret_cast<__cbuf__ uint8_t*>(dstAddr) + i * loop2DstStride + j * loop1DstStride);
                Op::TLoadCubeInstr(dstLoop, srcLoop, nBurst, lenBurst, gmStride, dstStride, 0);
            }
        }
    } else {
        set_loop2_stride_outtol1(loop2DstStride << 40 | loop2SrcStride);
        set_loop1_stride_outtol1(loop1DstStride << 40 | loop1SrcStride);
        set_loop_size_outtol1(loop2 << 21 | loop1);
        Op::TLoadCubeInstr(dstAddr, srcAddr, nBurst, lenBurst, gmStride, dstStride, 0);
    }
    set_loop_size_outtol1(1ULL << 21 | 1ULL);
#endif
}

template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL void TLoadNHWC(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int srcShape0, int srcShape1,
    int srcShape2, int srcShape3, int srcShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int dstShape0, int dstShape1, int dstShape2, int dstShape3)
{
#if defined(PTO_COMPILE_CUBE)
    __cbuf__ typename TileData::DType* dstAddr = (__cbuf__ typename TileData::DType*)__cce_get_tile_ptr(dst);
    typename GlobalData::DType* srcAddr = src;

    constexpr uint32_t c0ElemCount = C0_SIZE_BYTE / sizeof(typename TileData::DType);
    typename GlobalData::DType* srcAddrP = srcAddr;
    __cbuf__ typename TileData::DType* dstAddrP = dstAddr;
    __cbuf__ typename TileData::DType* dstAddrO = dstAddr;

    // ConvTile layout is [N,C1,H,W,C0] = [dstShape0, dstShape1, dstShape2, dstShape3, c0ElemCount]
    // GlobalTensor layout is [1,N,H,W,C] = [1, srcShape1, srcShape2, srcShape3, srcShape4]
    PTO_ASSERT(
        srcShape1 == dstShape0 && srcShape2 == dstShape2 && srcShape3 == dstShape3,
        "Fix: src layout is [1,N,H,W,C], dst layout is [N,C1,H,W,C0], srcShape and dstShape should be the same! "
        "N: srcShape1=%d, dstShape0=%d (expected srcShape1 == dstShape0); "
        "H: srcShape2=%d, dstShape2=%d (expected srcShape2 == dstShape2); "
        "W: srcShape3=%d, dstShape3=%d (expected srcShape3 == dstShape3).",
        srcShape1, dstShape0, srcShape2, dstShape2, srcShape3, dstShape3);
    PTO_ASSERT(
        srcShape4 <= dstShape1 * c0ElemCount,
        "Fix: src layout is [1,N,H,W,C], dst layout is [N,C1,H,W,C0], srcC should be <= dstC1 * dstC0! "
        "srcC=%d, dstC1=%d, dstC0=%u, dstC1 * dstC0=%u.",
        srcShape4, dstShape1, c0ElemCount, static_cast<unsigned>(dstShape1 * c0ElemCount));

    uint16_t ndNum = srcShape2;  // srcH is ndNum
    uint16_t nValue = srcShape3; // srcW is nValue
    uint32_t dValue = srcShape4; // srcC is dValue

    uint64_t loop1SrcStride = GetByteSize<typename TileData::DType>(gStride3); // unit Byte
    uint64_t loop4SrcStride = GetByteSize<typename TileData::DType>(gStride2); // unit Byte
    constexpr uint16_t loop2DstStride = 1;
    uint16_t loop3DstStride = dstShape2 * dstShape3;                   // unit is 32B
    uint16_t loop4DstStride = dstShape3;                               // dstW
    uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48; // MTE2_NZ_PARA[63:48]
    mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;         // MTE2_NZ_PARA[47:32]
    mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;         // MTE2_NZ_PARA[31:16]
    mte2NzPara |= static_cast<uint64_t>(ndNum);                        // MTE2_NZ_PARA[15:0]
    set_mte2_nz_para(mte2NzPara);                                      // only set once

    for (uint32_t i = 0; i < dstShape0; i++) { // use nd2nz
        srcAddrP = src + i * gStride1;
        dstAddrP = dstAddrO + i * dstShape1 * dstShape2 * dstShape3 * c0ElemCount;
        Op::TLoadCubeInstr(dstAddrP, srcAddrP, loop1SrcStride, nValue, dValue, loop4SrcStride);
    }
#endif
}

template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL void TLoadNCHW(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int srcShape0, int srcShape1,
    int srcShape2, int srcShape3, int srcShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int dstShape0, int dstShape1, int dstShape2, int dstShape3, uint8_t strideW, uint8_t strideH)
{
#if defined(PTO_COMPILE_CUBE)
    __cbuf__ typename TileData::DType* dstAddr = (__cbuf__ typename TileData::DType*)__cce_get_tile_ptr(dst);

    typename GlobalData::DType* srcAddrP = src;
    __cbuf__ typename TileData::DType* dstAddrP = dstAddr;
    __cbuf__ typename TileData::DType* dstAddrO = dstAddr;
    constexpr uint32_t c0ElemCount = C0_SIZE_BYTE / sizeof(typename TileData::DType);

    // ConvTile layout is [N,C1,H,W,C0] = [dstShape0, dstShape1, dstShape2, dstShape3, c0ElemCount]
    // GlobalTensor layout is [1,N,C,H,W] = [1, srcShape1, srcShape2, srcShape3, srcShape4]

    PTO_ASSERT(
        srcShape2 <= dstShape1 * c0ElemCount,
        "Fix: src layout is [1,N,C,H,W], dst layout is [N,C1,H,W,C0], srcC should be <= dstC1 * dstC0! "
        "srcC=%d, dstC1=%d, dstC0=%u, dstC1 * dstC0=%u.",
        srcShape2, dstShape1, c0ElemCount, static_cast<unsigned>(dstShape1 * c0ElemCount));

    uint16_t nValue = srcShape4; // srcW is nValue
    uint32_t dValue = srcShape2; // srcC is dValue
    uint64_t loop4SrcStride = 0;
    uint64_t loop1SrcStride = GetByteSize<typename TileData::DType>(gStride2);
    uint16_t loop2DstStride = strideW;                                 // strideW
    uint16_t loop3DstStride = dstShape2 * dstShape3;                   // unit is 32B
    uint16_t loop4DstStride = dstShape3 * strideH;                     // dstW * strideH
    uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48; // MTE2_NZ_PARA[63:48]
    mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;         // MTE2_NZ_PARA[47:32]
    mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;         // MTE2_NZ_PARA[31:16]

    if (dstShape3 == gStride3 && strideW == 1 && strideH == 1) { // w direction all load && strideHW is 1
        PTO_ASSERT(
            srcShape3 * srcShape4 <= UINT16_MAX, "Fix: when W is fully loaded, H*W is limited to UINT16_MAX! srcHW=%d.",
            srcShape3 * srcShape4);
        mte2NzPara |= static_cast<uint64_t>(1); // MTE2_NZ_PARA[15:0] dnNum = 1
        set_mte2_nz_para(mte2NzPara);
        nValue = srcShape4 * srcShape3;
    } else {
        mte2NzPara |= static_cast<uint64_t>(srcShape3); // MTE2_NZ_PARA[15:0] dnNum = srcH
        set_mte2_nz_para(mte2NzPara);
        loop4SrcStride = GetByteSize<typename TileData::DType>(gStride3);
    }

    for (uint32_t i = 0; i < dstShape0; i++) {
        srcAddrP = src + i * gStride1;
        dstAddrP = dstAddrO + i * dstShape1 * dstShape2 * dstShape3 * c0ElemCount;
        Op::template TLoadCubeInstr<pto::Layout::DN>(
            dstAddrP, srcAddrP, loop1SrcStride, nValue, dValue, loop4SrcStride);
    }
#endif
}

template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL void TLoadNCHW2NC1HW1HW0C0(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int srcShape0, int srcShape1,
    int srcShape2, int srcShape3, int srcShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int dstShape0, int dstShape1, int dstShape2, int dstShape3)
{
#if defined(PTO_COMPILE_CUBE)
    __cbuf__ typename TileData::DType* dstAddr = (__cbuf__ typename TileData::DType*)__cce_get_tile_ptr(dst);

    typename GlobalData::DType* srcAddrP = src;
    __cbuf__ typename TileData::DType* dstAddrP = dstAddr;
    __cbuf__ typename TileData::DType* dstAddrO = dstAddr;
    constexpr uint32_t c0ElemCount = C0_SIZE_BYTE / sizeof(typename TileData::DType);

    // ConvTile layout is [N,C1,HW/16,16,C0] = [dstShape0, dstShape1, dstShape2, dstShape3, c0ElemCount]
    // GlobalTensor layout is [1,N,C,H,W] = [1, srcShape1, srcShape2, srcShape3, srcShape4]
    PTO_ASSERT(dstShape3 == 16, "Fix: dst layout [N,C1,HW/16,16,C0], dstShape3 must be 16! dstShape3 = %d.", dstShape3);
    PTO_ASSERT(
        srcShape2 <= dstShape1 * c0ElemCount,
        "Fix: src layout is [1,N,C,H,W],dst layout [N,C1,H,W,C0], srcC should be <= dstC1 * dstC0! srcC=%d, dstC1=%d, "
        "dstC0=%u.",
        srcShape2, dstShape1, c0ElemCount);
    PTO_ASSERT(
        srcShape3 == 1 || gStride3 == srcShape4,
        "Fix: src layout is [1,N,C,H,W],dst layout [N,C1,HW/16,16,C0], when H != 1, W cannot be sliced, "
        "gStride3 should be equal to srcShape4! srcH=%d, srcW=%d, gStride3=%lu.",
        srcShape3, srcShape4, static_cast<unsigned long>(gStride3));
    PTO_ASSERT(
        srcShape3 * srcShape4 <= UINT16_MAX,
        "Fix: src layout is [1,N,C,H,W],dst layout [N,C1,HW/16,16,C0], H*W is too large! srcHW=%d.",
        srcShape3 * srcShape4);
    PTO_ASSERT(
        dstShape2 * dstShape3 >= srcShape3 * srcShape4,
        "Fix: src layout is [1,N,C,H,W],dst layout [N,C1,HW/16,16,C0], dst HW is 16-aligned and should cover src "
        "HW! dstHW=%d, srcHW=%d.",
        dstShape2 * dstShape3, srcShape3 * srcShape4);

    uint16_t nValue = srcShape3 * srcShape4;
    uint32_t dValue = srcShape2; // srcC is dValue
    uint64_t loop4SrcStride = 0;
    uint64_t loop1SrcStride = GetByteSize<typename TileData::DType>(gStride2);
    uint16_t loop2DstStride = 1;
    uint16_t loop3DstStride = dstShape2 * dstShape3;                   // unit is 32B
    uint16_t loop4DstStride = dstShape3;                               // dstW
    uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48; // MTE2_NZ_PARA[63:48]
    mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;         // MTE2_NZ_PARA[47:32]
    mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;         // MTE2_NZ_PARA[31:16]
    mte2NzPara |= static_cast<uint64_t>(1);                            // MTE2_NZ_PARA[15:0] dnNum = 1
    set_mte2_nz_para(mte2NzPara);

    for (uint32_t i = 0; i < dstShape0; i++) {
        srcAddrP = src + i * gStride1;
        dstAddrP = dstAddrO + i * dstShape1 * dstShape2 * dstShape3 * c0ElemCount;
        Op::template TLoadCubeInstr<pto::Layout::DN>(
            dstAddrP, srcAddrP, loop1SrcStride, nValue, dValue, loop4SrcStride);
    }
#endif
}

template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL void TLoadNCHW2FractalZ(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int srcShape0, int srcShape1,
    int srcShape2, int srcShape3, int srcShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int dstShape0, int dstShape1, int dstShape2, int dstShape3)
{
#if defined(PTO_COMPILE_CUBE)
    __cbuf__ typename TileData::DType* dstAddr = (__cbuf__ typename TileData::DType*)__cce_get_tile_ptr(dst);
    typename GlobalData::DType* srcAddr = src;

    constexpr uint32_t c0ElemCount = C0_SIZE_BYTE / sizeof(typename TileData::DType);
    typename GlobalData::DType* srcAddrP = srcAddr;
    __cbuf__ typename TileData::DType* dstAddrP = dstAddr;

    // ConvTile layout is [C1HW,N/16,16,C0] = [dstShape0, dstShape1, dstShape2, dstShape3]
    // GlobalTensor layout is [1,N,C,H,W] = [1, srcShape1, srcShape2, srcShape3, srcShape4]
    PTO_ASSERT(
        gStride2 == srcShape3 * srcShape4,
        "Fix: src layout is [1,N,C,H,W],dst layout [N,C1,H,W,C0], H*W should be fully loaded. "
        "Expected gStride2 == srcShape3 * srcShape4. gStride2=%lu, srcShape3=%d, srcShape4=%d, expected gStride2=%lu.",
        static_cast<unsigned long>(gStride2), srcShape3, srcShape4, static_cast<unsigned long>(srcShape3 * srcShape4));

    uint16_t dnNum = srcShape1;
    PTO_ASSERT(
        gStride2 <= UINT16_MAX,
        "Fix: src layout is [1,N,C,H,W], dst layout [N,C1,H,W,C0], H*W is limited to UINT16_MAX! gStride2=%lu.",
        static_cast<unsigned long>(gStride2));
    uint16_t nValue = gStride2;  // H*W all load
    uint32_t dValue = srcShape2; // srcC is dValue

    uint32_t c1Size = CeilDivision(srcShape2, c0ElemCount);
    uint32_t dstHW = dstShape0 / c1Size;

    uint64_t loop1SrcStride = GetByteSize<typename TileData::DType>(gStride2); // global H*W, unit Byte
    uint64_t loop4SrcStride = GetByteSize<typename TileData::DType>(gStride1); // global C*H*W, unit Byte
    uint16_t loop2DstStride = dstShape1 * dstShape2;
    uint32_t loop3DstStride32 = uint32_t(loop2DstStride) * dstHW; // unit is 32B
    PTO_ASSERT(
        loop3DstStride32 <= UINT16_MAX,
        "Fix: dst stride between C0 blocks is limited to UINT16_MAX! dstStride=%u, dstHW=%u.", loop3DstStride32, dstHW);
    uint16_t loop3DstStride = static_cast<uint16_t>(loop3DstStride32); // unit is 32B
    constexpr uint16_t loop4DstStride = 1;                             // each c0 of contiguous dNnum save continuously
    uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48; // MTE2_NZ_PARA[63:48]
    mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;         // MTE2_NZ_PARA[47:32]
    mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;         // MTE2_NZ_PARA[31:16]
    mte2NzPara |= static_cast<uint64_t>(dnNum);                        // MTE2_NZ_PARA[15:0]
    set_mte2_nz_para(mte2NzPara);                                      // only set once

    Op::template TLoadCubeInstr<pto::Layout::DN>(dstAddrP, srcAddrP, loop1SrcStride, nValue, dValue, loop4SrcStride);
#endif
}

template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL void TLoadNCDHW2NDC1HWC0(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int srcShape0, int srcShape1,
    int srcShape2, int srcShape3, int srcShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int dstShape0, int dstShape1, int dstShape2, int dstShape3, int dstShape4, uint8_t strideW,
    uint8_t strideH)
{
#if defined(PTO_COMPILE_CUBE)
    __cbuf__ typename TileData::DType* dstAddr = (__cbuf__ typename TileData::DType*)__cce_get_tile_ptr(dst);
    typename GlobalData::DType* srcAddr = src;

    constexpr uint32_t c0ElemCount = C0_SIZE_BYTE / sizeof(typename TileData::DType);
    typename GlobalData::DType* srcAddrP = srcAddr;
    __cbuf__ typename TileData::DType* dstAddrP = dstAddr;
    __cbuf__ typename TileData::DType* dstAddrO = dstAddr;

    // ConvTile layout is [N,D,C1,H,W,C0] = [dstShape0, dstShape1, dstShape2, dstShape3, dstShape4, C0]
    // GlobalTensor layout is [N,C,D,H,W] = [srcShape0, srcShape1, srcShape2, srcShape3, srcShape4]

    uint16_t nValue = srcShape3 * srcShape4; // srcH*srcW is nValue
    uint32_t dValue = srcShape1;             // srcC is dValue
    uint64_t loop4SrcStride = 0;
    uint64_t loop1SrcStride = GetByteSize<typename TileData::DType>(gStride1); // unit Byte
    uint16_t loop2DstStride = strideW;
    uint16_t loop3DstStride = dstShape3 * dstShape4;                   // unit is 32B
    uint16_t loop4DstStride = dstShape4 * strideH;                     // dstW * strideH
    uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48; // MTE2_NZ_PARA[63:48]
    mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;         // MTE2_NZ_PARA[47:32]
    mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;         // MTE2_NZ_PARA[31:16]

    if (dstShape4 == gStride3 && strideW == 1 && strideH == 1) { // w direction all load && strideHW is 1
        mte2NzPara |= static_cast<uint64_t>(1);                  // MTE2_NZ_PARA[15:0] dnNum = 1
        set_mte2_nz_para(mte2NzPara);
    } else {
        nValue = srcShape4;
        mte2NzPara |= static_cast<uint64_t>(srcShape3); // MTE2_NZ_PARA[15:0] dnNum = srcW
        set_mte2_nz_para(mte2NzPara);
        loop4SrcStride = GetByteSize<typename TileData::DType>(gStride3);
    }

    for (uint32_t i = 0; i < dstShape0; i++) {
        srcAddr = src + i * gStride0;
        dstAddr = dstAddrO + i * dstShape1 * dstShape2 * dstShape3 * dstShape4 * c0ElemCount;
        for (uint32_t j = 0; j < srcShape2; j++) { // use dn2nz, inner iterations : srcD
            srcAddrP = srcAddr + j * gStride2;
            dstAddrP = dstAddr + j * dstShape2 * dstShape3 * dstShape4 * c0ElemCount;
            Op::template TLoadCubeInstr<pto::Layout::DN>(
                dstAddrP, srcAddrP, loop1SrcStride, nValue, dValue, loop4SrcStride);
        }
    }
#endif
}

template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL void TLoadNCDHW2FractalZ3D(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int srcShape0, int srcShape1,
    int srcShape2, int srcShape3, int srcShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int dstShape0, int dstShape1, int dstShape2, int dstShape3)
{
#if defined(PTO_COMPILE_CUBE)
    __cbuf__ typename TileData::DType* dstAddr = (__cbuf__ typename TileData::DType*)__cce_get_tile_ptr(dst);
    typename GlobalData::DType* srcAddr = src;

    typename GlobalData::DType* srcAddrP = srcAddr;
    __cbuf__ typename TileData::DType* dstAddrP = dstAddr;
    constexpr uint32_t c0ElemCount = C0_SIZE_BYTE / sizeof(typename TileData::DType);
    // ConvTile layout is [DC1HW,N/16,16,C0] = [dstShape0, dstShape1, dstShape2, dstShape3]
    // GlobalTensor layout is [N,C,D,H,W] = [srcShape0, srcShape1, srcShape2, srcShape3, srcShape4]
    PTO_ASSERT(
        gStride2 == srcShape3 * srcShape4,
        "Fix: src layout is [N,C,D,H,W],dst layout [DC1HW,N/16,16,C0], H*W should be fully loaded. "
        "Expected gStride2 == srcShape3 * srcShape4. gStride2=%lu, srcShape3=%d, srcShape4=%d, expected gStride2=%lu.",
        static_cast<unsigned long>(gStride2), srcShape3, srcShape4, static_cast<unsigned long>(srcShape3 * srcShape4));

    uint16_t dnNum = srcShape0;
    PTO_ASSERT(
        gStride2 <= UINT16_MAX,
        "Fix: src layout is [N,C,D,H,W], dst layout [DC1HW,N/16,16,C0], H*W is limited to UINT16_MAX! gStride2=%lu.",
        static_cast<unsigned long>(gStride2));
    uint16_t nValue = gStride2;  // srcH*srcW, one D plane per instruction
    uint32_t dValue = srcShape1; // srcC is dValue

    uint32_t c1Size = CeilDivision(srcShape1, c0ElemCount);
    uint32_t dstC1HW = dstShape0 / srcShape2;
    uint32_t dstHW = dstC1HW / c1Size;

    constexpr uint16_t loop4DstStride = 1; // each c0 of contiguous dNnum save continuously
    uint64_t loop1SrcStride = GetByteSize<typename TileData::DType>(gStride1); // global D*H*W, unit Byte
    uint64_t loop4SrcStride = GetByteSize<typename TileData::DType>(gStride0); // global C*D*H*W, unit Byte
    uint16_t loop2DstStride = dstShape1 * dstShape2;
    uint32_t loop3DstStride32 = uint32_t(loop2DstStride) * dstHW; // unit is 32B
    PTO_ASSERT(
        loop3DstStride32 <= UINT16_MAX,
        "Fix: dst stride between C0 blocks is limited to UINT16_MAX! dstStride=%u, dstHW=%u.", loop3DstStride32, dstHW);
    uint16_t loop3DstStride = static_cast<uint16_t>(loop3DstStride32); // unit is 32B
    uint64_t mte2Para = static_cast<uint64_t>(loop4DstStride) << 48;   // MTE2_NZ_PARA[63:48]
    mte2Para |= static_cast<uint64_t>(loop3DstStride) << 32;           // MTE2_NZ_PARA[47:32]
    mte2Para |= static_cast<uint64_t>(loop2DstStride) << 16;           // MTE2_NZ_PARA[31:16]
    mte2Para |= static_cast<uint64_t>(dnNum);                          // MTE2_NZ_PARA[15:0]
    set_mte2_nz_para(mte2Para);                                        // only set once

    for (uint32_t d = 0; d < srcShape2; ++d) {
        srcAddrP = srcAddr + d * gStride2;
        dstAddrP = dstAddr + d * dstC1HW * dstShape1 * dstShape2 * c0ElemCount;
        Op::template TLoadCubeInstr<pto::Layout::DN>(
            dstAddrP, srcAddrP, loop1SrcStride, nValue, dValue, loop4SrcStride);
    }
#endif
}

template <typename Op, typename TileData, typename GlobalData>
__tf__ PTO_INTERNAL void TLoadNCDHW2NDC1HW1HW0C0(
    typename TileData::TileDType __out__ dst, typename GlobalData::DType __in__* src, int srcShape0, int srcShape1,
    int srcShape2, int srcShape3, int srcShape4, int64_t gStride0, int64_t gStride1, int64_t gStride2, int64_t gStride3,
    int64_t gStride4, int dstShape0, int dstShape1, int dstShape2, int dstShape3, int dstShape4)
{
#if defined(PTO_COMPILE_CUBE)
    __cbuf__ typename TileData::DType* dstAddr = (__cbuf__ typename TileData::DType*)__cce_get_tile_ptr(dst);
    typename GlobalData::DType* srcAddr = src;

    constexpr uint32_t c0ElemCount = C0_SIZE_BYTE / sizeof(typename TileData::DType);
    typename GlobalData::DType* srcAddrP = srcAddr;
    __cbuf__ typename TileData::DType* dstAddrP = dstAddr;
    __cbuf__ typename TileData::DType* dstAddrO = dstAddr;

    // ConvTile layout is [N,D,C1,HW/16,16,C0] = [dstShape0, dstShape1, dstShape2, dstShape3, dstShape4, C0]
    // GlobalTensor layout is [N,C,D,H,W] = [srcShape0, srcShape1, srcShape2, srcShape3, srcShape4]
    PTO_ASSERT(
        dstShape4 == 16, "Fix: dst layout [N,D,C1,HW/16,16,C0], dstShape4 must be 16! dstShape4 = %d.", dstShape4);
    PTO_ASSERT(
        srcShape1 <= dstShape2 * c0ElemCount,
        "Fix: src layout is [N,C,D,H,W],dst layout [N,D,C1,HW/16,16,C0], srcC should be <= dstC1 * dstC0! srcC=%d, "
        "dstC1=%d, dstC0=%u.",
        srcShape1, dstShape2, c0ElemCount);
    PTO_ASSERT(
        srcShape3 == 1 || gStride3 == srcShape4,
        "Fix: src layout is [N,C,D,H,W],dst layout [N,D,C1,HW/16,16,C0], when H != 1, W cannot be sliced, "
        "gStride3 should be equal to srcShape4! srcH=%d, srcW=%d, gStride3=%lu.",
        srcShape3, srcShape4, static_cast<unsigned long>(gStride3));
    PTO_ASSERT(
        srcShape3 * srcShape4 <= UINT16_MAX,
        "Fix: src layout is [N,C,D,H,W],dst layout [N,D,C1,HW/16,16,C0], H*W is too large! srcHW=%d.",
        srcShape3 * srcShape4);
    PTO_ASSERT(
        dstShape3 * dstShape4 >= srcShape3 * srcShape4,
        "Fix: src layout is [N,C,D,H,W],dst layout [N,D,C1,HW/16,16,C0], dst HW is 16-aligned and should cover src "
        "HW! dstHW=%d, srcHW=%d.",
        dstShape3 * dstShape4, srcShape3 * srcShape4);

    uint16_t nValue = srcShape3 * srcShape4; // src H*W; dst HW/16*16 may be greater
    uint32_t dValue = srcShape1;             // srcC is dValue
    uint64_t loop4SrcStride = 0;
    uint64_t loop1SrcStride = GetByteSize<typename TileData::DType>(gStride1); // unit Byte
    uint16_t loop2DstStride = 1;
    uint16_t loop3DstStride = dstShape3 * dstShape4;                   // unit is 32B
    uint16_t loop4DstStride = dstShape4;                               // dstW
    uint64_t mte2NzPara = static_cast<uint64_t>(loop4DstStride) << 48; // MTE2_NZ_PARA[63:48]
    mte2NzPara |= static_cast<uint64_t>(loop3DstStride) << 32;         // MTE2_NZ_PARA[47:32]
    mte2NzPara |= static_cast<uint64_t>(loop2DstStride) << 16;         // MTE2_NZ_PARA[31:16]
    mte2NzPara |= static_cast<uint64_t>(1);                            // MTE2_NZ_PARA[15:0] dnNum = 1
    set_mte2_nz_para(mte2NzPara);

    for (uint32_t i = 0; i < dstShape0; i++) {
        srcAddr = src + i * gStride0;
        dstAddr = dstAddrO + i * dstShape1 * dstShape2 * dstShape3 * dstShape4 * c0ElemCount;
        for (uint32_t j = 0; j < srcShape2; j++) { // use dn2nz, inner iterations : srcD
            srcAddrP = srcAddr + j * gStride2;
            dstAddrP = dstAddr + j * dstShape2 * dstShape3 * dstShape4 * c0ElemCount;
            Op::template TLoadCubeInstr<pto::Layout::DN>(
                dstAddrP, srcAddrP, loop1SrcStride, nValue, dValue, loop4SrcStride);
        }
    }
#endif
}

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
