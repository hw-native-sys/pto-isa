/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TDEQUANT_HPP
#define TDEQUANT_HPP

#include <pto/common/constants.hpp>
#include <pto/common/utils.hpp>
#include <pto/npu/a5/common.hpp>
#include <pto/npu/a5/utils.hpp>
#include <pto/common/debug.h>

namespace pto {
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
template <typename dstType, typename srcType>
PTO_INTERNAL void LoadAndConvertDeQuant1VL(
    RegTensor<dstType>& regDst, __ubuf__ srcType* srcPtr, uint32_t elemOff, MaskReg& preg, MaskReg& pregSrc)
{
    RegTensor<srcType> regSrc;
    if constexpr (sizeof(srcType) == 1) {
        RegTensor<int32_t> regInt;
        vlds(regSrc, srcPtr, elemOff, UNPK4_B8);
        vcvt(regInt, regSrc, pregSrc, PART_P0);
        vcvt(regDst, regInt, preg, ROUND_Z);
    } else {
        vlds(regSrc, srcPtr, elemOff, UNPK_B16);
        vcvt(regDst, regSrc, preg, PART_EVEN);
    }
}

template <typename dstType, typename srcType, unsigned dstStride, unsigned srcStride, unsigned paraStride>
PTO_INTERNAL void TDeQuantSingleVlRows(
    __ubuf__ dstType* dstPtr, __ubuf__ srcType* srcPtr, __ubuf__ dstType* scalePtr, __ubuf__ dstType* offsetPtr,
    unsigned validRows, MaskReg& pregRow, MaskReg& pregSrc)
{
    constexpr auto distValue =
        std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<dstType, DistVST::DIST_NORM>())>();
    uint16_t rowPairs = static_cast<uint16_t>(validRows / 2u);
    for (uint16_t rp = 0; rp < rowPairs; ++rp) {
        uint32_t r0 = (uint32_t)rp * 2u;
        uint32_t r1 = r0 + 1u;
        RegTensor<dstType> sc0, off0, sc1, off1, d0, d1;
        vlds(sc0, scalePtr, r0 * paraStride, BRC_B32);
        vlds(off0, offsetPtr, r0 * paraStride, BRC_B32);
        vlds(sc1, scalePtr, r1 * paraStride, BRC_B32);
        vlds(off1, offsetPtr, r1 * paraStride, BRC_B32);
        LoadAndConvertDeQuant1VL<dstType, srcType>(d0, srcPtr, r0 * srcStride, pregRow, pregSrc);
        LoadAndConvertDeQuant1VL<dstType, srcType>(d1, srcPtr, r1 * srcStride, pregRow, pregSrc);
        vsub(d0, d0, off0, pregRow, MODE_ZEROING);
        vsub(d1, d1, off1, pregRow, MODE_ZEROING);
        vmul(d0, d0, sc0, pregRow, MODE_ZEROING);
        vmul(d1, d1, sc1, pregRow, MODE_ZEROING);
        vsts(d0, dstPtr, r0 * dstStride, distValue, pregRow);
        vsts(d1, dstPtr, r1 * dstStride, distValue, pregRow);
    }
    uint16_t hasOddRow = static_cast<uint16_t>(validRows & 1u);
    for (uint16_t t = 0; t < hasOddRow; ++t) {
        uint32_t r = (uint32_t)validRows - 1u;
        RegTensor<dstType> sc, off, d;
        vlds(sc, scalePtr, r * paraStride, BRC_B32);
        vlds(off, offsetPtr, r * paraStride, BRC_B32);
        LoadAndConvertDeQuant1VL<dstType, srcType>(d, srcPtr, r * srcStride, pregRow, pregSrc);
        vsub(d, d, off, pregRow, MODE_ZEROING);
        vmul(d, d, sc, pregRow, MODE_ZEROING);
        vsts(d, dstPtr, r * dstStride, distValue, pregRow);
    }
}

template <typename dstType, typename srcType>
PTO_INTERNAL void DeQuantPair128Elems(
    __ubuf__ dstType* dstRow, __ubuf__ srcType* srcRow, uint32_t elemOff, RegTensor<dstType>& regScale,
    RegTensor<dstType>& regOffset, MaskReg& pregAll, MaskReg& pregSrc)
{
    RegTensor<srcType> regSrc;
    RegTensor<dstType> dEven, dOdd;
    if constexpr (sizeof(srcType) == 1) {
        RegTensor<int32_t> iEven, iOdd;
        vlds(regSrc, srcRow, elemOff, UNPK_B8);
        vcvt(iEven, regSrc, pregSrc, PART_P0);
        vcvt(iOdd, regSrc, pregSrc, PART_P2);
        vcvt(dEven, iEven, pregAll, ROUND_Z);
        vcvt(dOdd, iOdd, pregAll, ROUND_Z);
    } else {
        vlds(regSrc, srcRow, elemOff, NORM);
        vcvt(dEven, regSrc, pregSrc, PART_EVEN);
        vcvt(dOdd, regSrc, pregSrc, PART_ODD);
    }
    vsub(dEven, dEven, regOffset, pregAll, MODE_ZEROING);
    vsub(dOdd, dOdd, regOffset, pregAll, MODE_ZEROING);
    vmul(dEven, dEven, regScale, pregAll, MODE_ZEROING);
    vmul(dOdd, dOdd, regScale, pregAll, MODE_ZEROING);
    vsts((vector_u32&)dEven, (vector_u32&)dOdd, (__ubuf__ uint32_t*)dstRow, elemOff, INTLV_B32, pregAll);
}

template <typename dstType, typename srcType, unsigned dstStride, unsigned srcStride, unsigned paraStride>
PTO_INTERNAL void TDeQuantMultiVlRows(
    __ubuf__ dstType* dstPtr, __ubuf__ srcType* srcPtr, __ubuf__ dstType* scalePtr, __ubuf__ dstType* offsetPtr,
    unsigned validRows, unsigned validCols, MaskReg& pregAll, MaskReg& pregTail, MaskReg& pregSrc)
{
    constexpr unsigned kVlElems = CCE_VL / sizeof(dstType);
    constexpr auto distValue =
        std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<dstType, DistVST::DIST_NORM>())>();
    uint16_t fullPairs = static_cast<uint16_t>(validCols / (2u * kVlElems));
    uint16_t remFull = static_cast<uint16_t>((validCols / kVlElems) - (uint32_t)fullPairs * 2u);
    uint16_t hasTail = static_cast<uint16_t>(CeilDivision(validCols, kVlElems) - (validCols / kVlElems));
    uint32_t remFullOff = (uint32_t)fullPairs * 2u * kVlElems;
    uint32_t tailOff = (validCols / kVlElems) * kVlElems;
    for (uint16_t r = 0; r < (uint16_t)validRows; ++r) {
        RegTensor<dstType> sc, off, d;
        vlds(sc, scalePtr, (uint32_t)r * paraStride, BRC_B32);
        vlds(off, offsetPtr, (uint32_t)r * paraStride, BRC_B32);
        __ubuf__ srcType* srcRow = srcPtr + (uint32_t)r * srcStride;
        __ubuf__ dstType* dstRow = dstPtr + (uint32_t)r * dstStride;
        for (uint16_t p = 0; p < fullPairs; ++p) {
            DeQuantPair128Elems<dstType, srcType>(
                dstRow, srcRow, (uint32_t)p * 2u * kVlElems, sc, off, pregAll, pregSrc);
        }
        for (uint16_t f = 0; f < remFull; ++f) {
            LoadAndConvertDeQuant1VL<dstType, srcType>(d, srcRow, remFullOff, pregAll, pregSrc);
            vsub(d, d, off, pregAll, MODE_ZEROING);
            vmul(d, d, sc, pregAll, MODE_ZEROING);
            vsts(d, dstRow, remFullOff, distValue, pregAll);
        }
        for (uint16_t t = 0; t < hasTail; ++t) {
            LoadAndConvertDeQuant1VL<dstType, srcType>(d, srcRow, tailOff, pregTail, pregSrc);
            vsub(d, d, off, pregTail, MODE_ZEROING);
            vmul(d, d, sc, pregTail, MODE_ZEROING);
            vsts(d, dstRow, tailOff, distValue, pregTail);
        }
    }
}

template <
    typename dstType, typename srcType, unsigned dstStride, unsigned srcStride, unsigned paraStride,
    bool postUpdate = true>
PTO_INTERNAL void TDeQuantImpl(
    __ubuf__ dstType __out__* dstPtr, __ubuf__ srcType __in__* srcPtr, __ubuf__ dstType __in__* scalePtr,
    __ubuf__ dstType __in__* offsetPtr, unsigned validRows, unsigned validCols)
{
    (void)postUpdate;
    constexpr unsigned kVlElems = CCE_VL / sizeof(dstType);
    uint32_t tailCols = validCols - (validCols / kVlElems) * kVlElems;
    __VEC_SCOPE__
    {
        MaskReg pregAll = pset_b32(PAT_ALL);
        MaskReg pregSrc = (sizeof(srcType) == 1) ? pset_b8(PAT_ALL) : pset_b16(PAT_ALL);
        uint32_t tailCnt = tailCols;
        MaskReg pregTail = CreatePredicate<dstType>(tailCnt);
        if (validCols <= kVlElems) {
            MaskReg pregRow = (validCols == kVlElems) ? pregAll : pregTail;
            TDeQuantSingleVlRows<dstType, srcType, dstStride, srcStride, paraStride>(
                dstPtr, srcPtr, scalePtr, offsetPtr, validRows, pregRow, pregSrc);
        } else {
            TDeQuantMultiVlRows<dstType, srcType, dstStride, srcStride, paraStride>(
                dstPtr, srcPtr, scalePtr, offsetPtr, validRows, validCols, pregAll, pregTail, pregSrc);
        }
    }
}
#else
template <typename T, unsigned paraStride, bool postUpdate>
PTO_INTERNAL void LoadScaleOffset(
    RegTensor<T>& reg_scale, RegTensor<T>& reg_offset, __ubuf__ T*& scalePtr, __ubuf__ T*& offsetPtr, int32_t rowNum)
{
    if constexpr (postUpdate) {
        vlds(reg_scale, scalePtr, paraStride, BRC_B32, POST_UPDATE);
        vlds(reg_offset, offsetPtr, paraStride, BRC_B32, POST_UPDATE);
    } else {
        vlds(reg_scale, scalePtr, rowNum * paraStride, BRC_B32);
        vlds(reg_offset, offsetPtr, rowNum * paraStride, BRC_B32);
    }
}

template <typename dstType, typename srcType, unsigned srcStride, bool postUpdate>
PTO_INTERNAL void LoadSrc(
    RegTensor<dstType>& reg_dst, __ubuf__ srcType*& srcPtr, int32_t rowNum, int32_t repeatNum, MaskReg& preg,
    MaskReg& pregSrc)
{
    constexpr unsigned dstElementsPerRepeat = CCE_VL / sizeof(dstType);
    RegTensor<srcType> reg_src;
    if constexpr (sizeof(srcType) == 1) {
#ifdef PTO_NPU_ARCH_KIRINX90
        RegTensor<int32_t> reg_int0, reg_int1;
        if constexpr (postUpdate) {
            vlds(reg_src, srcPtr, dstElementsPerRepeat, US_B8, POST_UPDATE);
        } else {
            vlds(reg_src, srcPtr, rowNum * srcStride + repeatNum * dstElementsPerRepeat, US_B8);
        }
        vcvt(reg_int0, reg_src, pregSrc, PART_P0);
        vcvt(reg_int1, reg_src, pregSrc, PART_P2);
        vintlv(reg_int0, reg_int1, reg_int0, reg_int1);
        vcvt(reg_dst, reg_int0, preg, ROUND_Z);
#else
        RegTensor<int32_t> reg_int;
        if constexpr (postUpdate) {
            vlds(reg_src, srcPtr, dstElementsPerRepeat, UNPK4_B8, POST_UPDATE);
        } else {
            vlds(reg_src, srcPtr, rowNum * srcStride + repeatNum * dstElementsPerRepeat, UNPK4_B8);
        }
        vcvt(reg_int, reg_src, pregSrc, PART_P0);
        vcvt(reg_dst, reg_int, preg, ROUND_Z);
#endif
    } else {
        if constexpr (postUpdate) {
            vlds(reg_src, srcPtr, dstElementsPerRepeat, UNPK_B16, POST_UPDATE);
        } else {
            vlds(reg_src, srcPtr, rowNum * srcStride + repeatNum * dstElementsPerRepeat, UNPK_B16);
        }
        vcvt(reg_dst, reg_src, preg, PART_EVEN);
    }
}

template <
    typename dstType, typename srcType, unsigned dstStride, unsigned srcStride, unsigned paraStride,
    bool postUpdate = true>
PTO_INTERNAL void TDeQuantImpl(
    __ubuf__ dstType __out__* dstPtr, __ubuf__ srcType __in__* srcPtr, __ubuf__ dstType __in__* scalePtr,
    __ubuf__ dstType __in__* offsetPtr, unsigned validRows, unsigned validCols)
{
    constexpr unsigned srcElementsPerRepeat = CCE_VL / sizeof(srcType);
    constexpr unsigned dstElementsPerRepeat = CCE_VL / sizeof(dstType);
    uint16_t repeatTimes = CeilDivision(validCols, dstElementsPerRepeat);
    constexpr auto distValue =
        std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<dstType, DistVST::DIST_NORM>())>();
    int32_t srcAdjust, dstAdjust;
    if constexpr (postUpdate) {
        srcAdjust = static_cast<int32_t>(srcStride) - static_cast<int32_t>(repeatTimes) * dstElementsPerRepeat;
        dstAdjust = static_cast<int32_t>(dstStride) - static_cast<int32_t>(repeatTimes) * dstElementsPerRepeat;
    }

    __VEC_SCOPE__
    {
        RegTensor<dstType> reg_dst, reg_scale, reg_offset;
        MaskReg preg;
        uint32_t lenSrc = srcElementsPerRepeat;
        MaskReg pregSrc = CreatePredicate<srcType>(lenSrc);

        for (uint16_t i = 0; i < (uint16_t)validRows; i++) {
            uint32_t sReg = (uint32_t)validCols;
            LoadScaleOffset<dstType, paraStride, postUpdate>(reg_scale, reg_offset, scalePtr, offsetPtr, i);
            for (uint16_t j = 0; j < repeatTimes; j++) {
                preg = CreatePredicate<dstType>(sReg);
                LoadSrc<dstType, srcType, srcStride, postUpdate>(reg_dst, srcPtr, i, j, preg, pregSrc);
                vsub(reg_dst, reg_dst, reg_offset, preg, MODE_ZEROING);
                vmul(reg_dst, reg_dst, reg_scale, preg, MODE_ZEROING);
                if constexpr (postUpdate) {
                    vsts(reg_dst, dstPtr, dstElementsPerRepeat, distValue, preg, POST_UPDATE);
                } else {
                    vsts(reg_dst, dstPtr, i * dstStride + j * dstElementsPerRepeat, distValue, preg);
                }
            }
            if constexpr (postUpdate) {
                srcPtr += srcAdjust;
                dstPtr += dstAdjust;
            }
        }
    }
}
#endif // PTO_NPU_ARCH_A5 || PTO_NPU_ARCH_A6

template <typename TileDataDst, typename TileDataSrc, typename TileDataPara>
PTO_INTERNAL void TDeQuantCheck(
    const TileDataDst& dst, const TileDataSrc& src, [[maybe_unused]] unsigned scaleRow,
    [[maybe_unused]] unsigned offsetRow, [[maybe_unused]] unsigned scaleCol, [[maybe_unused]] unsigned offsetCol)
{
    using dstType = typename TileDataDst::DType;
    using srcType = typename TileDataSrc::DType;
    using paraType = typename TileDataPara::DType;
    static_assert(
        std::is_same_v<dstType, float> && (std::is_same_v<srcType, int16_t> || std::is_same_v<srcType, int8_t>),
        "Fix: TDEQUANT has invalid data type.");
    static_assert(TileDataDst::isRowMajor && TileDataSrc::isRowMajor, "Fix: TDEQUANT only support row major layout.");
    static_assert(std::is_same_v<dstType, paraType>, "Fix: TDEQUANT tile dst, para tile data type mismatch.");
    if constexpr (TileDataPara::ValidCol != DYNAMIC) {
        static_assert(TileDataPara::ValidCol == 1, "Fix: TDEQUANT parameter tile valid column count must be 1.");
    }
    [[maybe_unused]] unsigned validRows = dst.GetValidRow();
    [[maybe_unused]] unsigned validCols = dst.GetValidCol();
    PTO_ASSERT(
        src.GetValidRow() == validRows && src.GetValidCol() == validCols,
        "Fix: TDEQUANT input tile src0 valid shape mismatch with output tile dst shape.");
    PTO_ASSERT(
        scaleRow == validRows && offsetRow == validRows && scaleCol == 1 && offsetCol == 1,
        "Fix: TDEQUANT parameter tile valid shape must be M x 1.");
}

template <
    typename TileDataDst, typename TileDataSrc, typename TileDataPara, unsigned dstStride, unsigned srcStride,
    unsigned paraStride>
__tf__ OP_NAME(TDEQUANT) OP_TYPE(element_wise) PTO_INTERNAL void TDeQuant(
    typename TileDataDst::TileDType __out__ dst, typename TileDataSrc::TileDType __in__ src,
    typename TileDataPara::TileDType __in__ scale, typename TileDataPara::TileDType __in__ offset, unsigned validRows,
    unsigned validCols, unsigned version = VFImplKind::VFIMPL_DEFAULT)
{
    using dstType = typename TileDataDst::DType;
    using srcType = typename TileDataSrc::DType;
    __ubuf__ dstType* dstPtr = (__ubuf__ dstType*)__cce_get_tile_ptr(dst);
    __ubuf__ srcType* srcPtr = (__ubuf__ srcType*)__cce_get_tile_ptr(src);
    __ubuf__ dstType* scalePtr = (__ubuf__ dstType*)__cce_get_tile_ptr(scale);
    __ubuf__ dstType* offsetPtr = (__ubuf__ dstType*)__cce_get_tile_ptr(offset);
    switch (version) {
        case VFImplKind::VFIMPL_1D_NO_POST_UPDATE:
        case VFImplKind::VFIMPL_2D_NO_POST_UPDATE:
            TDeQuantImpl<dstType, srcType, dstStride, srcStride, paraStride, false>(
                dstPtr, srcPtr, scalePtr, offsetPtr, validRows, validCols);
            break;
        case VFImplKind::VFIMPL_1D_POST_UPDATE:
        case VFImplKind::VFIMPL_2D_POST_UPDATE:
            TDeQuantImpl<dstType, srcType, dstStride, srcStride, paraStride, true>(
                dstPtr, srcPtr, scalePtr, offsetPtr, validRows, validCols);
            break;
        default:
            TDeQuantImpl<dstType, srcType, dstStride, srcStride, paraStride, true>(
                dstPtr, srcPtr, scalePtr, offsetPtr, validRows, validCols);
            break;
    }
}

template <typename TileDataDst, typename TileDataSrc, typename TileDataPara>
PTO_INTERNAL void TDEQUANT_IMPL(TileDataDst& dst, TileDataSrc& src, TileDataPara& scale, TileDataPara& offset)
{
    TDeQuantCheck<TileDataDst, TileDataSrc, TileDataPara>(
        dst, src, scale.GetValidRow(), offset.GetValidRow(), scale.GetValidCol(), offset.GetValidCol());
    constexpr unsigned dstStride = TileDataDst::RowStride;
    constexpr unsigned srcStride = TileDataSrc::RowStride;
    constexpr unsigned paraStride = TileDataPara::RowStride;

    TDeQuant<TileDataDst, TileDataSrc, TileDataPara, dstStride, srcStride, paraStride>(
        dst.data(), src.data(), scale.data(), offset.data(), dst.GetValidRow(), dst.GetValidCol());
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
// Single-VF MX/NV block dequantization (MXFP8 E4M3 and MXFP4 E2M1 with E8M0 per-32 scales).
// Decodes E8M0 (0x00 -> 2^-127, 0xFF -> qNaN) into scratch, then scales and widens data.

// Store `totalOutElems` (<= 128) interleaved 32-bit values `[e0, o0, e1, o1, ...]`
// with exact predication (hardware INTLV_B32 ignores predicate and always writes 512 B).
PTO_INTERNAL void StoreInterleavedF32Predicated(
    vector_u32& vEven, vector_u32& vOdd, __ubuf__ uint32_t* dstPtr, uint32_t elemOff, uint32_t totalOutElems)
{
    vector_u32 vLo, vHi;
    vintlv(vLo, vHi, vEven, vOdd);
    uint32_t rem = totalOutElems;
    MaskReg mLo = CreatePredicate<float>(rem);
    vsts(vLo, dstPtr, elemOff, NORM_B32, mLo);
    if (rem > 0) {
        MaskReg mHi = CreatePredicate<float>(rem);
        vsts(vHi, dstPtr, elemOff + 64u, NORM_B32, mHi);
    }
}

// Store `totalOutElems` (<= 256) interleaved 16-bit values with exact predication
// (hardware INTLV_B16 ignores predicate and always writes 512 B).
PTO_INTERNAL void StoreInterleavedB16Predicated(
    vector_u16& vEven, vector_u16& vOdd, __ubuf__ uint16_t* dstPtr, uint32_t elemOff, uint32_t totalOutElems)
{
    vector_u16 vLo, vHi;
    vintlv(vLo, vHi, vEven, vOdd);
    uint32_t rem = totalOutElems;
    MaskReg mLo = CreatePredicate<bfloat16_t>(rem);
    vsts(vLo, dstPtr, elemOff, NORM_B16, mLo);
    if (rem > 0) {
        MaskReg mHi = CreatePredicate<bfloat16_t>(rem);
        vsts(vHi, dstPtr, elemOff + 128u, NORM_B16, mHi);
    }
}

// Load 16 packed FP4 bytes from an arbitrary byte offset into UNPK4_B8 layout (byte k at lane 4*k)
// using a strictly 32 B-aligned NORM load + vselr gather (zero misalignment for odd groups).
PTO_INTERNAL void LoadFp4GroupUnpk4Aligned(
    __ubuf__ uint8_t* xPtr, uint32_t byteOff, vector_u8& vLaneDiv4, MaskReg& maskB8, vector_u8& hOut)
{
    uint32_t alignedBase = byteOff & ~31u;
    uint8_t byteShift = static_cast<uint8_t>(byteOff & 31u);
    vector_u8 vRaw, vShift, vIdx;
    vlds(vRaw, xPtr + alignedBase, 0, NORM);
    vbr(vShift, byteShift);
    vadd(vIdx, vLaneDiv4, vShift, maskB8, MODE_ZEROING);
    vselr(hOut, vRaw, vIdx);
}

// Decode `numGroups` contiguous E8M0 bytes into a 2x-duplicated FP32 scale table
// `[s0, s0, s1, s1, ...]` at `dupScalePtr` (requires exactly 8 * numGroups bytes).
PTO_INTERNAL void DecodeE8M0ToDoubledF32(__ubuf__ uint8_t* expPtr, __ubuf__ uint32_t* dupScalePtr, uint32_t numGroups)
{
    constexpr uint32_t kScalesPerIter = 64u;
    MaskReg maskB32All = pset_b32(PAT_ALL);
    vector_u32 v_one;
    vbr(v_one, (uint32_t)1u);
    uint16_t fullChunks = static_cast<uint16_t>(numGroups / kScalesPerIter);
    for (uint16_t c = 0; c < fullChunks; ++c) {
        vector_u32 s, t, v_or;
        vector_bool p_special;
        vlds(s, (__ubuf__ uint32_t*)expPtr, (uint32_t)c * 16u, UNPK4_B8);
        vsub(t, s, v_one, maskB32All, MODE_ZEROING);
        vcmps_ge(p_special, t, (uint32_t)254u, maskB32All);
        vshls(s, s, (int16_t)23, maskB32All, MODE_ZEROING);
        vdup(v_or, (uint32_t)0x00400000u, p_special, MODE_ZEROING);
        vor(s, s, v_or, maskB32All, MODE_ZEROING);
        vsts(s, s, dupScalePtr, (uint32_t)c * 128u, INTLV_B32, maskB32All);
    }
    uint32_t done = (uint32_t)fullChunks * kScalesPerIter;
    if (done < numGroups) {
        uint32_t rem = numGroups - done;
        uint32_t predCnt = rem;
        MaskReg maskRem = CreatePredicate<float>(predCnt);
        vector_u32 s, t, v_or;
        vector_bool p_special;
        vlds(s, (__ubuf__ uint32_t*)expPtr, done / 4u, UNPK4_B8);
        vsub(t, s, v_one, maskRem, MODE_ZEROING);
        vcmps_ge(p_special, t, (uint32_t)254u, maskRem);
        vshls(s, s, (int16_t)23, maskRem, MODE_ZEROING);
        vdup(v_or, (uint32_t)0x00400000u, p_special, MODE_ZEROING);
        vor(s, s, v_or, maskRem, MODE_ZEROING);
        StoreInterleavedF32Predicated(s, s, dupScalePtr, done * 2u, rem * 2u);
    }
}

// Decode `numGroups` contiguous E8M0 bytes into a compact (`Doubled == false`, 2 B/group)
// or 2x-duplicated (`Doubled == true`, 4 B/group) BF16 scale table.
template <bool Doubled>
PTO_INTERNAL void DecodeE8M0ToBf16(__ubuf__ uint8_t* expPtr, __ubuf__ uint16_t* scaleOutPtr, uint32_t numGroups)
{
    constexpr uint32_t kScalesPerIter = 128u;
    MaskReg maskB16All = pset_b16(PAT_ALL);
    vector_u16 v_sign, v_step;
    vbr(v_sign, (uint16_t)0x7FFFu);
    vbr(v_step, (uint16_t)0x0080u);
    uint16_t fullChunks = static_cast<uint16_t>(numGroups / kScalesPerIter);
    for (uint16_t c = 0; c < fullChunks; ++c) {
        vector_u16 w, t, v_or;
        vector_bool p_special;
        vlds((vector_u8&)w, expPtr, (uint32_t)c * kScalesPerIter, US_B8);
        vshls(w, w, (int16_t)7, maskB16All, MODE_ZEROING);
        vand(w, w, v_sign, maskB16All, MODE_ZEROING);
        vsub(t, w, v_step, maskB16All, MODE_ZEROING);
        vcmps_ge(p_special, t, (uint16_t)0x7F00u, maskB16All);
        vdup(v_or, (uint16_t)0x0040u, p_special, MODE_ZEROING);
        vor(w, w, v_or, maskB16All, MODE_ZEROING);
        if constexpr (Doubled) {
            vsts(w, w, scaleOutPtr, (uint32_t)c * 2u * kScalesPerIter, INTLV_B16, maskB16All);
        } else {
            vsts(w, scaleOutPtr, (uint32_t)c * kScalesPerIter, NORM_B16, maskB16All);
        }
    }
    uint32_t done = (uint32_t)fullChunks * kScalesPerIter;
    if (done < numGroups) {
        uint32_t rem = numGroups - done;
        uint32_t predCnt = rem;
        MaskReg maskRem = CreatePredicate<bfloat16_t>(predCnt);
        vector_u16 w, t, v_or;
        vector_bool p_special;
        vlds((vector_u8&)w, expPtr, done, US_B8);
        vshls(w, w, (int16_t)7, maskRem, MODE_ZEROING);
        vand(w, w, v_sign, maskRem, MODE_ZEROING);
        vsub(t, w, v_step, maskRem, MODE_ZEROING);
        vcmps_ge(p_special, t, (uint16_t)0x7F00u, maskRem);
        vdup(v_or, (uint16_t)0x0040u, p_special, MODE_ZEROING);
        vor(w, w, v_or, maskRem, MODE_ZEROING);
        if constexpr (Doubled) {
            StoreInterleavedB16Predicated(w, w, scaleOutPtr, done * 2u, rem * 2u);
        } else {
            vsts(w, scaleOutPtr, done, NORM_B16, maskRem);
        }
    }
}

// Compact 2D strided E8M0 rows (`expColStride > groupsPerRow`) into a contiguous 32 B-aligned
// buffer using unaligned stream stores.
PTO_INTERNAL void GatherStridedE8M0Rows(
    __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* compactExpPtr, unsigned validRows, uint32_t groupsPerRow,
    uint32_t expColStride)
{
    UnalignReg ureg;
    vector_u8 v_e;
    __ubuf__ uint8_t* outPtr = compactExpPtr;
    uint16_t fullChunks = static_cast<uint16_t>(groupsPerRow / 256u);
    uint32_t tailBytes = groupsPerRow - (uint32_t)fullChunks * 256u;
    uint16_t tailChunks = static_cast<uint16_t>(CeilDivision(groupsPerRow, 256u) - fullChunks);
    for (uint16_t r = 0; r < (uint16_t)validRows; ++r) {
        __ubuf__ uint8_t* rowSrc = expPtr + (uint32_t)r * expColStride;
        for (uint16_t c = 0; c < fullChunks; ++c) {
            vlds(v_e, rowSrc + (uint32_t)c * 256u, 0, NORM);
            vstus(ureg, 256u, v_e, outPtr, POST_UPDATE);
        }
        for (uint16_t t = 0; t < tailChunks; ++t) {
            vlds(v_e, rowSrc + (uint32_t)fullChunks * 256u, 0, NORM);
            vstus(ureg, tailBytes, v_e, outPtr, POST_UPDATE);
        }
    }
    uint32_t written = (uint32_t)validRows * groupsPerRow;
    if (written < 32u) {
        vstus(ureg, 32u - written, v_e, outPtr, POST_UPDATE);
    }
    vstas(ureg, outPtr, 0, POST_UPDATE);
}

PTO_INTERNAL void DeQuantMxFp8FlatToFp32(
    __ubuf__ uint8_t* xPtr, __ubuf__ float* dupBase, __ubuf__ uint32_t* yp, uint16_t loops, MaskReg& maskB8,
    MaskReg& maskB32)
{
    for (uint16_t i = 0; i < loops; ++i) {
        vector_f32 s0, s1, e0, o0, e1, o1;
        vector_u8 h0, h1;
        vlds(s0, dupBase, (uint32_t)i * 16u + 0u, E2B_B32);
        vlds(s1, dupBase, (uint32_t)i * 16u + 8u, E2B_B32);
        vlds(h0, xPtr, (uint32_t)i * 256u + 0u, UNPK_B8);
        vcvt(e0, (vector_f8e4m3&)h0, maskB8, PART_P0, MODE_ZEROING);
        vcvt(o0, (vector_f8e4m3&)h0, maskB8, PART_P2, MODE_ZEROING);
        vmul(e0, e0, s0, maskB32, MODE_ZEROING);
        vmul(o0, o0, s0, maskB32, MODE_ZEROING);
        vlds(h1, xPtr, (uint32_t)i * 256u + 128u, UNPK_B8);
        vcvt(e1, (vector_f8e4m3&)h1, maskB8, PART_P0, MODE_ZEROING);
        vcvt(o1, (vector_f8e4m3&)h1, maskB8, PART_P2, MODE_ZEROING);
        vmul(e1, e1, s1, maskB32, MODE_ZEROING);
        vmul(o1, o1, s1, maskB32, MODE_ZEROING);
        vsts((vector_u32&)e0, (vector_u32&)o0, yp, (uint32_t)i * 256u + 0u, INTLV_B32, maskB32);
        vsts((vector_u32&)e1, (vector_u32&)o1, yp, (uint32_t)i * 256u + 128u, INTLV_B32, maskB32);
    }
}

PTO_INTERNAL void DeQuantMxFp8FlatToBf16(
    __ubuf__ uint8_t* xPtr, __ubuf__ float* dupBase, __ubuf__ uint16_t* yp, uint16_t loops, MaskReg& maskB8,
    MaskReg& maskB16, MaskReg& maskB32)
{
    for (uint16_t i = 0; i < loops; ++i) {
        vector_f32 s0, s1, e0, o0, e1, o1;
        vector_u8 h0, h1;
        vector_bf16 lo0, hi0, lo1, hi1;
        vlds(s0, dupBase, (uint32_t)i * 16u + 0u, E2B_B32);
        vlds(s1, dupBase, (uint32_t)i * 16u + 8u, E2B_B32);
        vlds(h0, xPtr, (uint32_t)i * 256u + 0u, UNPK_B8);
        vcvt(e0, (vector_f8e4m3&)h0, maskB8, PART_P0, MODE_ZEROING);
        vcvt(o0, (vector_f8e4m3&)h0, maskB8, PART_P2, MODE_ZEROING);
        vmul(e0, e0, s0, maskB32, MODE_ZEROING);
        vmul(o0, o0, s0, maskB32, MODE_ZEROING);
        vlds(h1, xPtr, (uint32_t)i * 256u + 128u, UNPK_B8);
        vcvt(e1, (vector_f8e4m3&)h1, maskB8, PART_P0, MODE_ZEROING);
        vcvt(o1, (vector_f8e4m3&)h1, maskB8, PART_P2, MODE_ZEROING);
        vmul(e1, e1, s1, maskB32, MODE_ZEROING);
        vmul(o1, o1, s1, maskB32, MODE_ZEROING);
        vcvt(lo0, e0, maskB32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
        vcvt(hi0, o0, maskB32, ROUND_R, RS_ENABLE, PART_ODD, MODE_ZEROING);
        vcvt(lo1, e1, maskB32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
        vcvt(hi1, o1, maskB32, ROUND_R, RS_ENABLE, PART_ODD, MODE_ZEROING);
        vor((vector_u16&)lo0, (vector_u16&)lo0, (vector_u16&)hi0, maskB16, MODE_ZEROING);
        vor((vector_u16&)lo1, (vector_u16&)lo1, (vector_u16&)hi1, maskB16, MODE_ZEROING);
        vsts((vector_u16&)lo0, yp, (uint32_t)i * 256u + 0u, NORM_B16, maskB16);
        vsts((vector_u16&)lo1, yp, (uint32_t)i * 256u + 128u, NORM_B16, maskB16);
    }
}

template <bool ToBf16>
PTO_INTERNAL void DeQuantMxFp8FlatTail(
    __ubuf__ uint8_t* xPtr, __ubuf__ float* dupBase, __ubuf__ uint8_t* yPtr, uint32_t doneElems, uint32_t totalElems,
    MaskReg& maskB8)
{
    uint32_t rem = totalElems - doneElems;
    uint16_t tailBlocks = static_cast<uint16_t>(CeilDivision(rem, 128u));
    for (uint16_t b = 0; b < tailBlocks; ++b) {
        uint32_t off = doneElems + (uint32_t)b * 128u;
        uint32_t cur = (totalElems - off) > 128u ? 128u : (totalElems - off);
        uint32_t curHalf = CeilDivision(cur, 2u);
        uint32_t curB16 = cur;
        MaskReg mB32 = CreatePredicate<float>(curHalf);
        MaskReg mB16 = CreatePredicate<bfloat16_t>(curB16);
        vector_f32 sc, e, o;
        vector_u8 h;
        vlds(sc, dupBase, (off / 32u) * 2u, E2B_B32);
        vlds(h, xPtr + off, 0, UNPK_B8);
        vcvt(e, (vector_f8e4m3&)h, maskB8, PART_P0, MODE_ZEROING);
        vcvt(o, (vector_f8e4m3&)h, maskB8, PART_P2, MODE_ZEROING);
        vmul(e, e, sc, mB32, MODE_ZEROING);
        vmul(o, o, sc, mB32, MODE_ZEROING);
        if constexpr (!ToBf16) {
            StoreInterleavedF32Predicated((vector_u32&)e, (vector_u32&)o, (__ubuf__ uint32_t*)yPtr, off, cur);
        } else {
            vector_bf16 lo, hi;
            vcvt(lo, e, mB32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
            vcvt(hi, o, mB32, ROUND_R, RS_ENABLE, PART_ODD, MODE_ZEROING);
            vor((vector_u16&)lo, (vector_u16&)lo, (vector_u16&)hi, mB16, MODE_ZEROING);
            vsts((vector_u16&)lo, (__ubuf__ uint16_t*)yPtr, off, NORM_B16, mB16);
        }
    }
}

template <bool ToBf16, uint32_t SrcCols, uint32_t DstCols>
PTO_INTERNAL void DeQuantMxFp8Strided2D(
    __ubuf__ uint8_t* xPtr, __ubuf__ float* dupBase, __ubuf__ uint8_t* yPtr, unsigned validRows, unsigned validCols,
    uint32_t groupsPerRow, MaskReg& maskB8)
{
    constexpr uint32_t kMxBlock = 32u;
    for (uint16_t r = 0; r < (uint16_t)validRows; ++r) {
        for (uint16_t g = 0; g < (uint16_t)groupsPerRow; ++g) {
            uint32_t colOff = (uint32_t)g * kMxBlock;
            uint32_t rem = validCols - colOff;
            uint32_t cur = rem > kMxBlock ? kMxBlock : rem;
            MaskReg m32 = CreatePredicate<float>(cur);
            vector_f32 sc, x_f32;
            vector_u8 h;
            vlds(sc, dupBase, ((uint32_t)r * groupsPerRow + (uint32_t)g) * 2u, BRC_B32);
            vlds(h, xPtr + (uint32_t)r * SrcCols + colOff, 0, UNPK4_B8);
            vcvt(x_f32, (vector_f8e4m3&)h, maskB8, PART_P0, MODE_ZEROING);
            vmul(x_f32, x_f32, sc, m32, MODE_ZEROING);
            if constexpr (!ToBf16) {
                vsts(x_f32, (__ubuf__ float*)yPtr, (uint32_t)r * DstCols + colOff, NORM_B32, m32);
            } else {
                vector_bf16 y_bf16;
                vcvt(y_bf16, x_f32, m32, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
                vsts(
                    (vector_u32&)y_bf16,
                    (__ubuf__ uint32_t*)((__ubuf__ bfloat16_t*)yPtr + (uint32_t)r * DstCols + colOff), 0, PK_B32, m32);
            }
        }
    }
}

template <bool Exp2DStrided, uint32_t ExpCols>
PTO_INTERNAL __ubuf__ uint8_t* PrepareFlatE8M0Ptr(
    __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* compactScratch, unsigned validRows, uint32_t groupsPerRow)
{
    if constexpr (Exp2DStrided) {
        if (ExpCols != groupsPerRow) {
            GatherStridedE8M0Rows(expPtr, compactScratch, validRows, groupsPerRow, ExpCols);
            mem_bar(VST_VLD);
            return compactScratch;
        }
    }
    return expPtr;
}

template <typename TileDataDst, typename TileDataSrc, typename TileDataExp, typename TileDataScratch, bool Exp2DStrided>
__tf__ OP_NAME(TDEQUANT) OP_TYPE(element_wise) PTO_INTERNAL void TDeQuant_MXFP8_Impl(
    typename TileDataDst::TileDType __out__ dst, typename TileDataSrc::TileDType __in__ src,
    typename TileDataExp::TileDType __in__ exp, typename TileDataScratch::TileDType __out__ scratch, unsigned validRows,
    unsigned validCols)
{
    constexpr bool kToBf16 = std::is_same_v<typename TileDataDst::DType, bfloat16_t>;
    constexpr uint32_t kMxBlock = 32u;
    __ubuf__ uint8_t* xPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src);
    __ubuf__ uint8_t* expPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(exp);
    __ubuf__ uint32_t* dupB = (__ubuf__ uint32_t*)__cce_get_tile_ptr(scratch);
    __ubuf__ uint8_t* yPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst);

    uint32_t groupsPerRow = CeilDivision((uint32_t)validCols, kMxBlock);
    uint32_t totalGroups = (uint32_t)validRows * groupsPerRow;
    const bool flatContig =
        (validCols == TileDataSrc::Cols) && (validCols == TileDataDst::Cols) && ((validCols % kMxBlock) == 0u);

    __VEC_SCOPE__
    {
        uint32_t compactOff = (totalGroups <= 64u) ? 0u : ((totalGroups * 7u) & ~31u);
        __ubuf__ uint8_t* flatExpPtr = PrepareFlatE8M0Ptr<Exp2DStrided, TileDataExp::Cols>(
            expPtr, (__ubuf__ uint8_t*)dupB + compactOff, validRows, groupsPerRow);
        DecodeE8M0ToDoubledF32(flatExpPtr, dupB, totalGroups);
        mem_bar(VST_VLD);

        vector_bool maskB8 = pset_b8(PAT_ALL), maskB16 = pset_b16(PAT_ALL), maskB32 = pset_b32(PAT_ALL);
        __ubuf__ float* dupBase = (__ubuf__ float*)dupB;
        if (flatContig) {
            uint32_t totalElems = (uint32_t)validRows * (uint32_t)validCols;
            uint16_t loops = static_cast<uint16_t>(totalElems / 256u);
            if constexpr (!kToBf16) {
                DeQuantMxFp8FlatToFp32(xPtr, dupBase, (__ubuf__ uint32_t*)yPtr, loops, maskB8, maskB32);
            } else {
                DeQuantMxFp8FlatToBf16(xPtr, dupBase, (__ubuf__ uint16_t*)yPtr, loops, maskB8, maskB16, maskB32);
            }
            DeQuantMxFp8FlatTail<kToBf16>(xPtr, dupBase, yPtr, (uint32_t)loops * 256u, totalElems, maskB8);
        } else {
            DeQuantMxFp8Strided2D<kToBf16, TileDataSrc::Cols, TileDataDst::Cols>(
                xPtr, dupBase, yPtr, validRows, validCols, groupsPerRow, maskB8);
        }
    }
}

PTO_INTERNAL void DeQuantMxFp4FlatToBf16(
    __ubuf__ uint8_t* xPtr, __ubuf__ bfloat16_t* scaleBf16, __ubuf__ uint8_t* yPtr, uint32_t totalVals, MaskReg& maskB8,
    MaskReg& maskB16, MaskReg& maskB32)
{
    constexpr uint32_t kMxBlock = 32u;
    uint16_t blocks = static_cast<uint16_t>(totalVals / 256u);
    __ubuf__ uint32_t* yp = (__ubuf__ uint32_t*)yPtr;
    for (uint16_t blk = 0; blk < blocks; ++blk) {
        vector_bf16 sc, pa, pb;
        vector_u8 h;
        vlds(sc, scaleBf16, (uint32_t)blk * 8u, E2B_B16);
        vlds(h, xPtr, (uint32_t)blk * 128u, UNPK_B8);
        vcvt(pa, (vector_f4e2m1x2&)h, maskB8, PART_P0, MODE_ZEROING);
        vcvt(pb, (vector_f4e2m1x2&)h, maskB8, PART_P2, MODE_ZEROING);
        vmul(pa, pa, sc, maskB16, MODE_ZEROING);
        vmul(pb, pb, sc, maskB16, MODE_ZEROING);
        vsts((vector_u32&)pa, (vector_u32&)pb, yp, (uint32_t)blk * 128u, INTLV_B32, maskB32);
    }
    uint32_t doneVals = (uint32_t)blocks * 256u;
    uint16_t remGroups = static_cast<uint16_t>((totalVals - doneVals) / kMxBlock);
    if (remGroups > 0) {
        vector_u8 vLane, vLaneDiv4;
        vci((vector_s8&)vLane, (int8_t)0, INC_ORDER);
        vshrs(vLaneDiv4, vLane, (int16_t)2, maskB8, MODE_ZEROING);
        uint32_t cnt = kMxBlock;
        MaskReg m16 = CreatePredicate<bfloat16_t>(cnt);
        for (uint16_t g = 0; g < remGroups; ++g) {
            uint32_t valOff = doneVals + (uint32_t)g * kMxBlock;
            vector_u8 h;
            vector_bf16 b, sc;
            LoadFp4GroupUnpk4Aligned(xPtr, valOff / 2u, vLaneDiv4, maskB8, h);
            vlds(sc, scaleBf16, valOff / kMxBlock, BRC_B16);
            vcvt(b, (vector_f4e2m1x2&)h, maskB8, PART_P0, MODE_ZEROING);
            vmul(b, b, sc, m16, MODE_ZEROING);
            vsts(b, (__ubuf__ bfloat16_t*)yPtr, valOff, NORM_B16, m16);
        }
    }
}

PTO_INTERNAL void DeQuantMxFp4FlatToFp32Main(
    __ubuf__ uint8_t* xPtr, __ubuf__ bfloat16_t* scaleBf16, __ubuf__ uint32_t* yU32Ptr, uint16_t windows,
    MaskReg& maskB8, MaskReg& maskB16, MaskReg& maskB32)
{
    for (uint16_t i = 0; i < windows; ++i) {
        vector_u8 vF4_0, vF4_1;
        vector_bf16 b0, b1, s0, s1;
        vector_f32 e0, o0, e1, o1;
        uint32_t xBase = (uint32_t)i * 128u;
        vlds(vF4_0, xPtr, xBase + 0u, UNPK4_B8);
        vlds(vF4_1, xPtr, xBase + 64u, UNPK4_B8);
        vcvt(b0, (vector_f4e2m1x2&)vF4_0, maskB8, PART_P0, MODE_ZEROING);
        vcvt(b1, (vector_f4e2m1x2&)vF4_1, maskB8, PART_P0, MODE_ZEROING);
        uint32_t scBase = (uint32_t)i * 16u;
        vlds(s0, scaleBf16, scBase + 0u, E2B_B16);
        vlds(s1, scaleBf16, scBase + 8u, E2B_B16);
        vmul(b0, b0, s0, maskB16, MODE_ZEROING);
        vmul(b1, b1, s1, maskB16, MODE_ZEROING);
        vcvt(e0, b0, maskB16, PART_EVEN, MODE_ZEROING);
        vcvt(o0, b0, maskB16, PART_ODD, MODE_ZEROING);
        vcvt(e1, b1, maskB16, PART_EVEN, MODE_ZEROING);
        vcvt(o1, b1, maskB16, PART_ODD, MODE_ZEROING);
        uint32_t yBase = (uint32_t)i * 256u;
        vsts((vector_u32&)e0, (vector_u32&)o0, yU32Ptr, yBase + 0u, INTLV_B32, maskB32);
        vsts((vector_u32&)e1, (vector_u32&)o1, yU32Ptr, yBase + 128u, INTLV_B32, maskB32);
    }
}

PTO_INTERNAL void DeQuantMxFp4FlatToFp32Tail(
    __ubuf__ uint8_t* xPtr, __ubuf__ bfloat16_t* scaleBf16, __ubuf__ uint32_t* yU32Ptr, uint32_t doneVals,
    uint32_t totalVals, MaskReg& maskB8, MaskReg& maskB16, MaskReg& maskB32)
{
    constexpr uint32_t kMxBlock = 32u;
    uint16_t fullChunks4 = static_cast<uint16_t>((totalVals - doneVals) / 128u);
    for (uint16_t c = 0; c < fullChunks4; ++c) {
        uint32_t valOff = doneVals + (uint32_t)c * 128u;
        vector_u8 h;
        vector_bf16 b, sc;
        vector_f32 e, o;
        vlds(h, xPtr, valOff / 2u, UNPK4_B8);
        vlds(sc, scaleBf16, (valOff / kMxBlock) * 2u, E2B_B16);
        vcvt(b, (vector_f4e2m1x2&)h, maskB8, PART_P0, MODE_ZEROING);
        vmul(b, b, sc, maskB16, MODE_ZEROING);
        vcvt(e, b, maskB16, PART_EVEN, MODE_ZEROING);
        vcvt(o, b, maskB16, PART_ODD, MODE_ZEROING);
        vsts((vector_u32&)e, (vector_u32&)o, yU32Ptr, valOff, INTLV_B32, maskB32);
    }
    uint32_t tailBase = doneVals + (uint32_t)fullChunks4 * 128u;
    uint16_t remGroups = static_cast<uint16_t>((totalVals - tailBase) / kMxBlock);
    if (remGroups > 0) {
        vector_u8 vLane, vLaneDiv4;
        vci((vector_s8&)vLane, (int8_t)0, INC_ORDER);
        vshrs(vLaneDiv4, vLane, (int16_t)2, maskB8, MODE_ZEROING);
        uint32_t cnt16 = kMxBlock;
        MaskReg m16 = CreatePredicate<bfloat16_t>(cnt16);
        for (uint16_t g = 0; g < remGroups; ++g) {
            uint32_t valOff = tailBase + (uint32_t)g * kMxBlock;
            vector_u8 h;
            vector_bf16 b, sc;
            vector_f32 e, o;
            LoadFp4GroupUnpk4Aligned(xPtr, valOff / 2u, vLaneDiv4, maskB8, h);
            vlds(sc, scaleBf16, (valOff / kMxBlock) * 2u, BRC_B16);
            vcvt(b, (vector_f4e2m1x2&)h, maskB8, PART_P0, MODE_ZEROING);
            vmul(b, b, sc, m16, MODE_ZEROING);
            vcvt(e, b, m16, PART_EVEN, MODE_ZEROING);
            vcvt(o, b, m16, PART_ODD, MODE_ZEROING);
            StoreInterleavedF32Predicated((vector_u32&)e, (vector_u32&)o, yU32Ptr, valOff, kMxBlock);
        }
    }
}

template <bool ToFp32, uint32_t SrcRowBytes, uint32_t DstCols>
PTO_INTERNAL void DeQuantMxFp4Strided2D(
    __ubuf__ uint8_t* xPtr, __ubuf__ bfloat16_t* scaleBf16, __ubuf__ uint8_t* yPtr, unsigned validRows,
    unsigned validCols, uint32_t groupsPerRow, MaskReg& maskB8)
{
    constexpr uint32_t kMxBlock = 32u;
    vector_u8 vLane, vLaneDiv4;
    vci((vector_s8&)vLane, (int8_t)0, INC_ORDER);
    vshrs(vLaneDiv4, vLane, (int16_t)2, maskB8, MODE_ZEROING);
    for (uint16_t r = 0; r < (uint16_t)validRows; ++r) {
        for (uint16_t g = 0; g < (uint16_t)groupsPerRow; ++g) {
            uint32_t colOff = (uint32_t)g * kMxBlock;
            uint32_t rem = validCols - colOff;
            uint32_t cur = rem > kMxBlock ? kMxBlock : rem;
            uint32_t gIdx = (uint32_t)r * groupsPerRow + (uint32_t)g;
            uint32_t c16 = cur;
            MaskReg m16 = CreatePredicate<bfloat16_t>(c16);
            vector_u8 h;
            vector_bf16 b, sc;
            LoadFp4GroupUnpk4Aligned(xPtr, (uint32_t)r * SrcRowBytes + colOff / 2u, vLaneDiv4, maskB8, h);
            vlds(sc, scaleBf16, ToFp32 ? (gIdx * 2u) : gIdx, BRC_B16);
            vcvt(b, (vector_f4e2m1x2&)h, maskB8, PART_P0, MODE_ZEROING);
            vmul(b, b, sc, m16, MODE_ZEROING);
            if constexpr (!ToFp32) {
                vsts(b, (__ubuf__ bfloat16_t*)yPtr, (uint32_t)r * DstCols + colOff, NORM_B16, m16);
            } else {
                vector_f32 e, o;
                vcvt(e, b, m16, PART_EVEN, MODE_ZEROING);
                vcvt(o, b, m16, PART_ODD, MODE_ZEROING);
                StoreInterleavedF32Predicated(
                    (vector_u32&)e, (vector_u32&)o, (__ubuf__ uint32_t*)yPtr, (uint32_t)r * DstCols + colOff, cur);
            }
        }
    }
}

template <typename TileDataDst, typename TileDataSrc, typename TileDataExp, typename TileDataScratch, bool Exp2DStrided>
__tf__ OP_NAME(TDEQUANT) OP_TYPE(element_wise) PTO_INTERNAL void TDeQuant_MXFP4_E2M1_Impl(
    typename TileDataDst::TileDType __out__ dst, typename TileDataSrc::TileDType __in__ src,
    typename TileDataExp::TileDType __in__ exp, typename TileDataScratch::TileDType __out__ scratch, unsigned validRows,
    unsigned validCols)
{
    constexpr bool kToFp32 = std::is_same_v<typename TileDataDst::DType, float>;
    constexpr uint32_t kMxBlock = 32u;
    constexpr uint32_t kSrcRowBytes = TileDataSrc::Cols / TileDataSrc::kPackedElementsPerByte;
    __ubuf__ uint8_t* xPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src);
    __ubuf__ uint8_t* expPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(exp);
    __ubuf__ uint16_t* scaleBuf = (__ubuf__ uint16_t*)__cce_get_tile_ptr(scratch);
    __ubuf__ uint8_t* yPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst);

    uint32_t groupsPerRow = CeilDivision((uint32_t)validCols, kMxBlock);
    uint32_t totalGroups = (uint32_t)validRows * groupsPerRow;
    const bool flatContig =
        (validCols == TileDataDst::Cols) && ((validCols / 2u) == kSrcRowBytes) && ((validCols % kMxBlock) == 0u);

    __VEC_SCOPE__
    {
        uint32_t compactOff = (totalGroups <= 128u) ? 0u : ((kToFp32 ? totalGroups * 3u : totalGroups) & ~31u);
        __ubuf__ uint8_t* flatExpPtr = PrepareFlatE8M0Ptr<Exp2DStrided, TileDataExp::Cols>(
            expPtr, (__ubuf__ uint8_t*)scaleBuf + compactOff, validRows, groupsPerRow);
        DecodeE8M0ToBf16<kToFp32>(flatExpPtr, scaleBuf, totalGroups);
        mem_bar(VST_VLD);

        vector_bool maskB8 = pset_b8(PAT_ALL), maskB16 = pset_b16(PAT_ALL), maskB32 = pset_b32(PAT_ALL);
        __ubuf__ bfloat16_t* scaleBf16 = (__ubuf__ bfloat16_t*)scaleBuf;
        if (flatContig) {
            uint32_t totalVals = (uint32_t)validRows * (uint32_t)validCols;
            if constexpr (!kToFp32) {
                DeQuantMxFp4FlatToBf16(xPtr, scaleBf16, yPtr, totalVals, maskB8, maskB16, maskB32);
            } else {
                uint16_t windows = static_cast<uint16_t>(totalVals / 256u);
                DeQuantMxFp4FlatToFp32Main(
                    xPtr, scaleBf16, (__ubuf__ uint32_t*)yPtr, windows, maskB8, maskB16, maskB32);
                DeQuantMxFp4FlatToFp32Tail(
                    xPtr, scaleBf16, (__ubuf__ uint32_t*)yPtr, (uint32_t)windows * 256u, totalVals, maskB8, maskB16,
                    maskB32);
            }
        } else {
            DeQuantMxFp4Strided2D<kToFp32, kSrcRowBytes, TileDataDst::Cols>(
                xPtr, scaleBf16, yPtr, validRows, validCols, groupsPerRow, maskB8);
        }
    }
}

template <QuantType quant_type, typename TileDataDst, typename TileDataScratch>
PTO_INTERNAL void ValidateMxDeQuantScratch(TileDataDst& dst)
{
    constexpr uint32_t kBytesPerGroup =
        (quant_type == QuantType::MXFP8) ? 8u : (std::is_same_v<typename TileDataDst::DType, float> ? 4u : 2u);
    constexpr size_t kCapBytes =
        static_cast<size_t>(TileDataScratch::Rows) * TileDataScratch::Cols * sizeof(typename TileDataScratch::DType);
    if constexpr (TileDataDst::ValidRow != DYNAMIC && TileDataDst::ValidCol != DYNAMIC) {
        constexpr size_t kMinStaticBytes =
            static_cast<size_t>(TileDataDst::ValidRow) * ((TileDataDst::ValidCol + 31u) / 32u) * kBytesPerGroup;
        PTO_STATIC_ASSERT(
            kCapBytes >= kMinStaticBytes,
            "Fix: TDEQUANT scratch tile capacity is smaller than required (MXFP8: 8 B/group, "
            "MXFP4->FP32: 4 B/group, MXFP4->BF16: 2 B/group).");
    }
    const size_t requiredBytes = static_cast<size_t>(dst.GetValidRow()) *
                                 CeilDivision(static_cast<uint32_t>(dst.GetValidCol()), 32u) * kBytesPerGroup;
    PTO_ASSERT(
        kCapBytes >= requiredBytes,
        "Fix: TDEQUANT scratch too small: have %u bytes, need at least %u bytes (%u bytes/group).",
        static_cast<unsigned>(kCapBytes), static_cast<unsigned>(requiredBytes), static_cast<unsigned>(kBytesPerGroup));
}

template <
    QuantType quant_type, typename TileDataDst, typename TileDataSrc, typename TileDataExp, typename TileDataScratch>
PTO_INTERNAL void TDEQUANT_IMPL(TileDataDst& dst, TileDataSrc& src, TileDataExp& exp, TileDataScratch& scratch)
{
    using DstT = typename TileDataDst::DType;
    using SrcT = typename TileDataSrc::DType;
    using ExpT = typename TileDataExp::DType;
    static_assert(
        quant_type == QuantType::MXFP8 || quant_type == QuantType::MXFP4_E2M1,
        "Fix: TDEQUANT<QuantType> supports MXFP8 and MXFP4_E2M1 only.");
    static_assert(
        std::is_same_v<DstT, float> || std::is_same_v<DstT, bfloat16_t>,
        "Fix: MX/NV TDEQUANT destination type must be float or bfloat16_t.");
    static_assert(std::is_same_v<ExpT, uint8_t>, "Fix: MX/NV TDEQUANT E8M0 scale type must be uint8_t.");
    static_assert(TileDataDst::isRowMajor && TileDataSrc::isRowMajor, "Fix: MX/NV TDEQUANT requires RowMajor tiles.");
    ValidateMxDeQuantScratch<quant_type, TileDataDst, TileDataScratch>(dst);
    constexpr bool kExp2D = (TileDataExp::Rows > 1);
    if constexpr (quant_type == QuantType::MXFP8) {
        static_assert(
            std::is_same_v<SrcT, uint8_t> || std::is_same_v<SrcT, int8_t> || std::is_same_v<SrcT, float8_e4m3_t>,
            "Fix: MXFP8 TDEQUANT src type must be float8_e4m3_t, uint8_t, or int8_t.");
        TDeQuant_MXFP8_Impl<TileDataDst, TileDataSrc, TileDataExp, TileDataScratch, kExp2D>(
            dst.data(), src.data(), exp.data(), scratch.data(), dst.GetValidRow(), dst.GetValidCol());
    } else {
        static_assert(
            std::is_same_v<SrcT, uint8_t> || std::is_same_v<SrcT, float4_e2m1x2_t>,
            "Fix: MXFP4_E2M1 TDEQUANT src type must be float4_e2m1x2_t or uint8_t.");
        TDeQuant_MXFP4_E2M1_Impl<TileDataDst, TileDataSrc, TileDataExp, TileDataScratch, kExp2D>(
            dst.data(), src.data(), exp.data(), scratch.data(), dst.GetValidRow(), dst.GetValidCol());
    }
}
#endif // PTO_NPU_ARCH_A5 || PTO_NPU_ARCH_A6
} // namespace pto
#endif
