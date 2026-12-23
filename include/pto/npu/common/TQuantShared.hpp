/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// Arch-independent TQuant helpers shared by a5 and a6; include after per-arch common/utils.hpp.
#ifndef PTO_NPU_COMMON_TQUANT_SHARED_HPP
#define PTO_NPU_COMMON_TQUANT_SHARED_HPP

#include <type_traits>

namespace pto {
namespace tquant_detail {

constexpr int16_t kF32StorageBits = 32;
constexpr int16_t kF32MantissaBits = 23;
constexpr uint32_t kF32PositiveInfBits = 0x7F800000u;
constexpr int16_t kBf16StorageBits = 16;
constexpr int16_t kBf16MantissaBits = 7;
constexpr uint16_t kBf16PositiveInfBits = 0x7F80u;
constexpr int16_t kIeee754ExponentBits = 8;
constexpr int16_t kFp4CodeBits = 4;
constexpr int16_t kPackedByteBits = 8;
constexpr int16_t kVectorLaneBits = 32;
constexpr int16_t kSignBitCount = 1;
constexpr uint32_t kSingleBitMask = 1u;

/*
 * Floating-point bit fields used by the vector bit operations below.
 *
 * FP32 lane:
 *   bit 31       30..23        22..0
 *   +------------+-------------+--------------------+
 *   | sign       | exponent    | mantissa           |
 *   +------------+-------------+--------------------+
 *                 ^ exponentOffset == mantissaBits
 *
 * BF16 uses the same exponent width in a 16-bit container:
 *   bit 15       14..7         6..0
 *   +------------+-------------+--------------------+
 *   | sign       | exponent    | mantissa           |
 *   +------------+-------------+--------------------+
 */
template <typename BitsT, int16_t StorageBits, int16_t ExponentBits, int16_t MantissaBits, BitsT PositiveInfBits>
struct FloatBitFieldLayout {
    using BitsType = BitsT;

    static constexpr int16_t storageBits = StorageBits;
    static constexpr int16_t exponentBits = ExponentBits;
    static constexpr int16_t mantissaBits = MantissaBits;
    static constexpr int16_t signBitOffset = storageBits - kSignBitCount;
    static constexpr int16_t signClearShift = kSignBitCount;
    static constexpr int16_t exponentOffset = mantissaBits;
    static constexpr uint32_t exponentBias = (kSingleBitMask << (exponentBits - kSignBitCount)) - kSingleBitMask;
    static constexpr int32_t negativeExponentBias = -static_cast<int32_t>(exponentBias);
    static constexpr BitsT signMask = static_cast<BitsT>(BitsT{kSingleBitMask} << signBitOffset);
    static constexpr BitsT absMask = static_cast<BitsT>(~signMask);
    static constexpr BitsT positiveInfBits = PositiveInfBits;
};

using F32BitFieldLayout =
    FloatBitFieldLayout<uint32_t, kF32StorageBits, kIeee754ExponentBits, kF32MantissaBits, kF32PositiveInfBits>;
using Bf16BitFieldLayout =
    FloatBitFieldLayout<uint16_t, kBf16StorageBits, kIeee754ExponentBits, kBf16MantissaBits, kBf16PositiveInfBits>;

/*
 * FP4 values are packed as two 4-bit codes per byte.
 *
 * Packed byte:
 *   bit 7..4       bit 3..0
 *   +--------------+--------------+
 *   | odd code     | even code    |
 *   +--------------+--------------+
 *
 * The vector shift intrinsics operate on 32-bit lanes.  left/right by
 * lowCodeShift extracts the low code bits; right by highCodeShift moves
 * the odd code into byte bits [7:4].
 */
template <int16_t CodeBits, int16_t PackedByteBits = kPackedByteBits, int16_t VectorLaneBits = kVectorLaneBits>
struct PackedSubBytePairLayout {
    static constexpr int16_t codeBits = CodeBits;
    static constexpr int16_t packedByteBits = PackedByteBits;
    static constexpr int16_t vectorLaneBits = VectorLaneBits;
    static constexpr int16_t lowCodeShift = vectorLaneBits - codeBits;
    static constexpr int16_t highCodeShift = vectorLaneBits - packedByteBits;
};

using Fp4PackedPairLayout = PackedSubBytePairLayout<kFp4CodeBits>;

/*
 * E2M1 code layout used after source values have been scaled to FP32 lanes.
 *
 * 4-bit code:
 *   bit 3        bit 2..1       bit 0
 *   +------------+--------------+------------+
 *   | sign       | exponent     | mantissa   |
 *   +------------+--------------+------------+
 *
 * maxBiasedExponent clamps the FP32 exponent into the finite E2M1 range.
 * magicRoundingExponentOffset builds the FP32 addend used to round while
 * retaining one E2M1 mantissa bit.  negativeCodeOffset maps positive
 * magnitude codes into signed 4-bit code space before the pack step.
 */
template <typename SourceFloatLayout, typename PackedPairLayout>
struct Fp4E2M1CodeLayout {
    static constexpr int16_t exponentBits = 2;
    static constexpr int16_t mantissaBits = 1;
    static constexpr uint32_t maxExponentDelta = (1u << exponentBits) - 2u;
    static constexpr uint32_t maxBiasedExponent = SourceFloatLayout::exponentBias + maxExponentDelta;
    static constexpr int32_t magicRoundingExponentOffset = SourceFloatLayout::mantissaBits - mantissaBits;
    static constexpr int16_t magnitudeCodeShift = mantissaBits;
    static constexpr uint32_t signBitMask = 1u << (PackedPairLayout::codeBits - 1);
    static constexpr uint32_t maxMagnitudeCode = signBitMask - 1u;
    static constexpr int32_t negativeCodeOffset = -static_cast<int32_t>(signBitMask);
};

using Fp4E2M1Code = Fp4E2M1CodeLayout<F32BitFieldLayout, Fp4PackedPairLayout>;

/*
 * TQUANT flattens auxiliary exp/max/scaling tiles to a single logical row
 * while keeping their valid extents runtime-sized.
 */
struct FlatTile1DLayout {
    static constexpr int rows = 1;
    static constexpr int runtimeValidExtent = -1;
    static constexpr int sFractalSize = TileConfig::fractalABSize;
};

} // namespace tquant_detail

template <typename T, typename U>
PTO_INTERNAL MaskReg TQuantPSetTyped(U dist)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        return pset_b32(dist);
    } else if constexpr (sizeof(T) == sizeof(half)) {
        return pset_b16(dist);
    } else {
        return pset_b8(dist);
    }
}

// Convert two FP16 vectors to BF16 while preserving Inf (0x7F80) and NaN (0x7FC0).
template <typename SrcHalfVec, typename DstBf16Vec>
PTO_INTERNAL void Fp16ToBf16PreserveSpecial(
    SrcHalfVec& src0, SrcHalfVec& src1, DstBf16Vec& dst0, DstBf16Vec& dst1, MaskReg& preg_vl0, MaskReg& preg_vl1)
{
    constexpr uint16_t kBf16AbsMask = 0x7FFF;
    constexpr uint16_t kFp16ExpMask = 0x7C00;
    constexpr uint16_t kFp16MantissaMask = 0x03FF;
    constexpr uint16_t kFp16InfBits = 0x7C00;
    constexpr uint16_t kBf16InfBits = 0x7F80;
    constexpr uint16_t kBf16NanBits = 0x7FC0;

    RegTensor<uint16_t> vu16_abs_0, vu16_abs_1;
    RegTensor<uint16_t> vu16_exp_0, vu16_exp_1;
    RegTensor<uint16_t> vu16_mantissa_0, vu16_mantissa_1;
    RegTensor<uint16_t> vu16_abs_mask, vu16_exp_mask, vu16_mantissa_mask;
    RegTensor<uint16_t> vu16_bf16_inf, vu16_bf16_nan;
    vector_bool preg_special_0, preg_special_1, preg_nan_0, preg_nan_1, preg_inf_0, preg_inf_1;

    vbr(vu16_abs_mask, kBf16AbsMask);
    vbr(vu16_exp_mask, kFp16ExpMask);
    vbr(vu16_mantissa_mask, kFp16MantissaMask);
    vbr(vu16_bf16_inf, kBf16InfBits);
    vbr(vu16_bf16_nan, kBf16NanBits);
    vand(vu16_abs_0, (vector_u16&)src0, vu16_abs_mask, preg_vl0, MODE_ZEROING);
    vand(vu16_abs_1, (vector_u16&)src1, vu16_abs_mask, preg_vl1, MODE_ZEROING);
    vand(vu16_exp_0, vu16_abs_0, vu16_exp_mask, preg_vl0, MODE_ZEROING);
    vand(vu16_exp_1, vu16_abs_1, vu16_exp_mask, preg_vl1, MODE_ZEROING);
    vand(vu16_mantissa_0, vu16_abs_0, vu16_mantissa_mask, preg_vl0, MODE_ZEROING);
    vand(vu16_mantissa_1, vu16_abs_1, vu16_mantissa_mask, preg_vl1, MODE_ZEROING);
    vcmps_eq(preg_special_0, vu16_exp_0, kFp16ExpMask, preg_vl0);
    vcmps_eq(preg_special_1, vu16_exp_1, kFp16ExpMask, preg_vl1);
    vcmps_ne(preg_nan_0, vu16_mantissa_0, 0, preg_special_0);
    vcmps_ne(preg_nan_1, vu16_mantissa_1, 0, preg_special_1);
    vcmps_eq(preg_inf_0, vu16_abs_0, kFp16InfBits, preg_vl0);
    vcmps_eq(preg_inf_1, vu16_abs_1, kFp16InfBits, preg_vl1);
    vcvt(dst0, src0, preg_vl0, ROUND_Z);
    vcvt(dst1, src1, preg_vl1, ROUND_Z);
    vsel((vector_u16&)dst0, vu16_bf16_inf, (vector_u16&)dst0, preg_inf_0);
    vsel((vector_u16&)dst1, vu16_bf16_inf, (vector_u16&)dst1, preg_inf_1);
    vsel((vector_u16&)dst0, vu16_bf16_nan, (vector_u16&)dst0, preg_nan_0);
    vsel((vector_u16&)dst1, vu16_bf16_nan, (vector_u16&)dst1, preg_nan_1);
}

// Convert already-abs'd FP16 bits (0x0000..0x7FFF) to BF16 abs bits, preserving
// Inf (0x7C00 -> 0x7F80) and NaN (>0x7C00 -> 0x7FC0).
PTO_INTERNAL void Fp16AbsToBf16PreserveSpecial(RegTensor<uint16_t>& vu16_abs, MaskReg& preg)
{
    constexpr uint16_t kFp16InfBits = 0x7C00;
    constexpr uint16_t kBf16InfBits = 0x7F80;
    constexpr uint16_t kBf16NanBits = 0x7FC0;

    RegTensor<uint16_t> vu16_bf16_inf, vu16_bf16_nan;
    vector_bf16 v_bf16;
    vector_bool preg_inf, preg_nan;

    vbr(vu16_bf16_inf, kBf16InfBits);
    vbr(vu16_bf16_nan, kBf16NanBits);
    vcmps_eq(preg_inf, vu16_abs, kFp16InfBits, preg);
    vcmps_gt(preg_nan, vu16_abs, kFp16InfBits, preg);
    vcvt(v_bf16, (vector_f16&)vu16_abs, preg, ROUND_Z);
    vsel((vector_u16&)v_bf16, vu16_bf16_inf, (vector_u16&)v_bf16, preg_inf);
    vsel(vu16_abs, vu16_bf16_nan, (vector_u16&)v_bf16, preg_nan);
}

// Convert even/odd FP32 vectors into one BF16 pair vector using Round-to-Odd (RTO),
// eliminating double rounding before hardware vcvt(bf16 -> f4e2m1x2, ROUND_R).
template <typename DstBf16Vec>
PTO_INTERNAL void RtoF32PairToBf16(
    DstBf16Vec& outPair, vector_f32 vEven, vector_f32 vOdd, vector_u32& vLo16Mask, vector_u32& vHi16Mask,
    vector_u32& vBit16, MaskReg& preg_f32)
{
    vector_u32 v_t0, v_t1, v_e_lo, v_o_hi;

    vand(v_t0, (vector_u32&)vEven, vLo16Mask, preg_f32, MODE_ZEROING);
    vand(v_t1, (vector_u32&)vOdd, vLo16Mask, preg_f32, MODE_ZEROING);
    vadd(v_t0, v_t0, vLo16Mask, preg_f32, MODE_ZEROING);
    vadd(v_t1, v_t1, vLo16Mask, preg_f32, MODE_ZEROING);
    vand(v_t0, v_t0, vBit16, preg_f32, MODE_ZEROING);
    vand(v_t1, v_t1, vBit16, preg_f32, MODE_ZEROING);
    vor(v_e_lo, (vector_u32&)vEven, v_t0, preg_f32, MODE_ZEROING);
    vand(v_o_hi, (vector_u32&)vOdd, vHi16Mask, preg_f32, MODE_ZEROING);
    vshrs(v_e_lo, v_e_lo, 16, preg_f32, MODE_ZEROING);
    vor(v_o_hi, v_o_hi, v_t1, preg_f32, MODE_ZEROING);
    vor((vector_u32&)outPair, v_e_lo, v_o_hi, preg_f32, MODE_ZEROING);
}

template <typename T, bool fp16AsBf16ForMax = true>
PTO_INTERNAL void AbsReduceMax_b16_DintlvMask(
    __ubuf__ T* srcPtr, uint32_t offset, MaskReg& preg0, MaskReg& preg1, RegTensor<uint16_t>& vu16_abs_mask,
    RegTensor<T>& vb16_max)
{
    RegTensor<T> vb16_in_1, vb16_in_2;
    RegTensor<uint16_t> vu16_abs_1, vu16_abs_2;
    vlds(vb16_in_1, vb16_in_2, srcPtr, offset, DINTLV_B16);
    if constexpr (std::is_same<T, half>::value && fp16AsBf16ForMax) {
        vector_bf16 vb16_bf16_1, vb16_bf16_2;
        Fp16ToBf16PreserveSpecial(vb16_in_1, vb16_in_2, vb16_bf16_1, vb16_bf16_2, preg0, preg1);
        vand(vu16_abs_1, (vector_u16&)vb16_bf16_1, vu16_abs_mask, preg0, MODE_ZEROING);
        vand(vu16_abs_2, (vector_u16&)vb16_bf16_2, vu16_abs_mask, preg1, MODE_ZEROING);
    } else {
        vand(vu16_abs_1, (vector_u16&)vb16_in_1, vu16_abs_mask, preg0, MODE_ZEROING);
        vand(vu16_abs_2, (vector_u16&)vb16_in_2, vu16_abs_mask, preg1, MODE_ZEROING);
    }
    vmax(vu16_abs_1, vu16_abs_1, vu16_abs_2, preg0, MODE_ZEROING);
    vcgmax((vector_u16&)vb16_max, vu16_abs_1, preg0, MODE_ZEROING);
}

// Reduce one 256-element DINTLV_B16 window to 8 per-group abs maxima.
template <typename T, bool fp16AsBf16ForMax = true>
PTO_INTERNAL void AbsReduceMax_b16_DintlvWindow(
    __ubuf__ T* srcPtr, uint32_t offset, uint32_t remaining, RegTensor<T>& vb16_max)
{
    RegTensor<uint16_t> vu16_abs_mask;
    uint32_t even_count = (remaining + 1) / 2;
    uint32_t odd_count = remaining / 2;
    MaskReg preg_vl0 = CreatePredicate<T>(even_count);
    MaskReg preg_vl1 = CreatePredicate<T>(odd_count);
    vbr(vu16_abs_mask, (uint16_t)0x7FFF);
    AbsReduceMax_b16_DintlvMask<T, fp16AsBf16ForMax>(srcPtr, offset, preg_vl0, preg_vl1, vu16_abs_mask, vb16_max);
}

// Flat complete-window B16 abs-max reduction for 32-VL-aligned tiles using static PAT_ALL.
template <typename T>
PTO_INTERNAL void AbsReduceMax_b16_ND_CompleteFlat(__ubuf__ T* srcPtr, __ubuf__ T* maxPtr, unsigned vl_count)
{
    constexpr uint16_t kBf16AbsMask = 0x7FFF;
    constexpr uint32_t elements_per_vl = CCE_VL / sizeof(T);
    constexpr uint32_t grps_per_inner_loop = (2u * elements_per_vl) / 32u;
    constexpr uint32_t blks_per_vl = CCE_VL / BLOCK_BYTE_SIZE;
    RegTensor<T> vb16_in_1, vb16_in_2, vb16_max_1;
    RegTensor<uint16_t> vu16_abs_1, vu16_abs_2, vu16_bf16_abs_mask;
    vector_align ureg_max;
    MaskReg preg_complete = pset_b16(PAT_ALL);
    vbr(vu16_bf16_abs_mask, kBf16AbsMask);
    uint16_t windowCount = static_cast<uint16_t>(vl_count / 2u);
    for (uint16_t w = 0; w < windowCount; ++w) {
        uint32_t offset = (uint32_t)w * 2u * elements_per_vl;
        uint32_t grp_offset = (uint32_t)w * grps_per_inner_loop;
        vlds(vb16_in_1, vb16_in_2, srcPtr, offset, DINTLV_B16);
        vand(vu16_abs_1, (vector_u16&)vb16_in_1, vu16_bf16_abs_mask, preg_complete, MODE_ZEROING);
        vand(vu16_abs_2, (vector_u16&)vb16_in_2, vu16_bf16_abs_mask, preg_complete, MODE_ZEROING);
        vmax(vu16_abs_1, vu16_abs_1, vu16_abs_2, preg_complete, MODE_ZEROING);
        vcgmax((vector_u16&)vb16_max_1, vu16_abs_1, preg_complete, MODE_ZEROING);
        vstus(ureg_max, blks_per_vl, vb16_max_1, maxPtr + grp_offset);
    }
    vstas(ureg_max, maxPtr + (uint32_t)windowCount * grps_per_inner_loop, 0);
}

template <typename T, bool fp16AsBf16ForMax = true, bool completeWindows = false>
PTO_INTERNAL void AbsReduceMax_b16_ND_largesizes(
    __ubuf__ T* srcPtr, __ubuf__ T* maxPtr, unsigned vl_count, unsigned total_elements_count)
{
    if constexpr (completeWindows && !(std::is_same<T, half>::value && fp16AsBf16ForMax)) {
        AbsReduceMax_b16_ND_CompleteFlat<T>(srcPtr, maxPtr, vl_count);
        return;
    }
    constexpr uint32_t kElemsPerVl = CCE_VL / sizeof(T);
    constexpr uint32_t kGrpsPerInner = (2u * kElemsPerVl) / 32u;
    constexpr uint32_t kGrpsPerOuter = (32u * kElemsPerVl) / 32u;
    constexpr uint32_t kBlksPerVl = CCE_VL / BLOCK_BYTE_SIZE;
    RegTensor<T> vb16_in_1, vb16_in_2, vb16_max_1;
    RegTensor<uint16_t> vu16_abs_1, vu16_abs_2, vu16_abs_mask;
    vector_bf16 vb16_bf16_1, vb16_bf16_2;
    vector_align ureg_max;
    [[maybe_unused]] uint32_t total_count = total_elements_count;
    [[maybe_unused]] MaskReg preg_complete;
    if constexpr (completeWindows) {
        preg_complete = pset_b16(PAT_ALL);
    }
    vbr(vu16_abs_mask, (uint16_t)0x7FFF);
    uint16_t outerLoopLimit = static_cast<uint16_t>(vl_count / 32u);
    for (uint16_t i = 0; i < outerLoopLimit; ++i) {
        for (uint16_t j = 0; j < 16u; ++j) {
            MaskReg preg_vl0 = preg_complete, preg_vl1 = preg_complete;
            if constexpr (!completeWindows) {
                preg_vl0 = CreatePredicate<T>(total_count);
                preg_vl1 = CreatePredicate<T>(total_count);
            }
            uint32_t offset = ((uint32_t)i * 32u + (uint32_t)j * 2u) * kElemsPerVl;
            vlds(vb16_in_1, vb16_in_2, srcPtr, offset, DINTLV_B16);
            if constexpr (std::is_same<T, half>::value && fp16AsBf16ForMax) {
                Fp16ToBf16PreserveSpecial(vb16_in_1, vb16_in_2, vb16_bf16_1, vb16_bf16_2, preg_vl0, preg_vl1);
                vand(vu16_abs_1, (vector_u16&)vb16_bf16_1, vu16_abs_mask, preg_vl0, MODE_ZEROING);
                vand(vu16_abs_2, (vector_u16&)vb16_bf16_2, vu16_abs_mask, preg_vl1, MODE_ZEROING);
            } else {
                vand(vu16_abs_1, (vector_u16&)vb16_in_1, vu16_abs_mask, preg_vl0, MODE_ZEROING);
                vand(vu16_abs_2, (vector_u16&)vb16_in_2, vu16_abs_mask, preg_vl1, MODE_ZEROING);
            }
            vmax(vu16_abs_1, vu16_abs_1, vu16_abs_2, preg_vl0, MODE_ZEROING);
            vcgmax((vector_u16&)vb16_max_1, vu16_abs_1, preg_vl0, MODE_ZEROING);
            vstus(ureg_max, kBlksPerVl, vb16_max_1, maxPtr + kGrpsPerOuter * i + kGrpsPerInner * j);
        }
        vstas(ureg_max, maxPtr + kGrpsPerOuter * i, 0);
    }
}

// FP16-specific scaling+multiply for one FP8 window. The scaling buffer stores
// bf16 reciprocal scales even for fp16 input; widen to fp32 and multiply in fp32
// so the mantissa precision is preserved before downcast to fp8.
PTO_INTERNAL void ApplyHalfScalingToFP8Window(
    vector_f32& vb32_cvt_1, vector_f32& vb32_cvt_2, vector_f32& vb32_cvt_3, vector_f32& vb32_cvt_4,
    RegTensor<half>& vb16_in_1, RegTensor<half>& vb16_in_2, __ubuf__ half* scalingPtr, uint16_t i, MaskReg& preg_b16_1,
    MaskReg& preg_b16_2, MaskReg& preg_f32_1_even, MaskReg& preg_f32_1_odd, MaskReg& preg_f32_2_even,
    MaskReg& preg_f32_2_odd)
{
    vector_bf16 vb16_scaling_bf16;
    vector_f32 vb32_scaling;
    MaskReg preg_all_b16 = pset_b16(PAT_ALL);
    vlds((vector_u16&)vb16_scaling_bf16, (__ubuf__ uint16_t*)scalingPtr, 8 * i, E2B_B16);
    vcvt(vb32_scaling, vb16_scaling_bf16, preg_all_b16, PART_EVEN);
    vcvt(vb32_cvt_1, vb16_in_1, preg_b16_1, PART_EVEN);
    vcvt(vb32_cvt_2, vb16_in_1, preg_b16_1, PART_ODD);
    vcvt(vb32_cvt_3, vb16_in_2, preg_b16_2, PART_EVEN);
    vcvt(vb32_cvt_4, vb16_in_2, preg_b16_2, PART_ODD);
    vmul(vb32_cvt_1, vb32_cvt_1, vb32_scaling, preg_f32_1_even, MODE_ZEROING);
    vmul(vb32_cvt_2, vb32_cvt_2, vb32_scaling, preg_f32_1_odd, MODE_ZEROING);
    vmul(vb32_cvt_3, vb32_cvt_3, vb32_scaling, preg_f32_2_even, MODE_ZEROING);
    vmul(vb32_cvt_4, vb32_cvt_4, vb32_scaling, preg_f32_2_odd, MODE_ZEROING);
}

// Quantize one 256-element DINTLV_B16 window to FP8 (with per-lane tail masking).
template <typename T>
PTO_INTERNAL void CalcQuantizedFP8Values_B16_Window(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, uint16_t i, uint32_t offset_b16,
    uint32_t remaining)
{
    constexpr uint32_t elementsPerVL_b8 = CCE_VL / sizeof(uint8_t);
    RegTensor<T> vb16_scaling, vb16_in_1, vb16_in_2, vb16_out_1, vb16_out_2;
    vector_f32 vb32_cvt_1, vb32_cvt_2, vb32_cvt_3, vb32_cvt_4;
    vector_f8e4m3 vb8_or1, vb8_or2, vb8_out, vb8_p0, vb8_p1, vb8_p2, vb8_p3;
    uint32_t evenCount = (remaining + 1) / 2;
    uint32_t oddCount = remaining / 2;
    uint32_t b8Count = remaining;
    uint32_t b16Count1 = evenCount;
    uint32_t b16Count2 = oddCount;
    uint32_t f32Count1Even = (evenCount + 1) / 2;
    uint32_t f32Count1Odd = evenCount / 2;
    uint32_t f32Count2Even = (oddCount + 1) / 2;
    uint32_t f32Count2Odd = oddCount / 2;
    MaskReg preg_b16_1 = CreatePredicate<T>(b16Count1);
    MaskReg preg_b16_2 = CreatePredicate<T>(b16Count2);
    MaskReg preg_f32_1_even = CreatePredicate<float>(f32Count1Even);
    MaskReg preg_f32_1_odd = CreatePredicate<float>(f32Count1Odd);
    MaskReg preg_f32_2_even = CreatePredicate<float>(f32Count2Even);
    MaskReg preg_f32_2_odd = CreatePredicate<float>(f32Count2Odd);
    MaskReg preg_b8 = CreatePredicate<uint8_t>(b8Count);
    vlds(vb16_in_1, vb16_in_2, srcPtr, offset_b16, DINTLV_B16);
    if constexpr (std::is_same<T, half>::value) {
        ApplyHalfScalingToFP8Window(
            vb32_cvt_1, vb32_cvt_2, vb32_cvt_3, vb32_cvt_4, vb16_in_1, vb16_in_2, (__ubuf__ half*)scalingPtr, i,
            preg_b16_1, preg_b16_2, preg_f32_1_even, preg_f32_1_odd, preg_f32_2_even, preg_f32_2_odd);
    } else {
        vlds((vector_u16&)vb16_scaling, (__ubuf__ uint16_t*)scalingPtr, 8 * i, E2B_B16);
        vmul(vb16_out_1, vb16_in_1, vb16_scaling, preg_b16_1, MODE_ZEROING);
        vmul(vb16_out_2, vb16_in_2, vb16_scaling, preg_b16_2, MODE_ZEROING);
        vcvt(vb32_cvt_1, vb16_out_1, preg_b16_1, PART_EVEN);
        vcvt(vb32_cvt_2, vb16_out_1, preg_b16_1, PART_ODD);
        vcvt(vb32_cvt_3, vb16_out_2, preg_b16_2, PART_EVEN);
        vcvt(vb32_cvt_4, vb16_out_2, preg_b16_2, PART_ODD);
    }
    // fp32->fp8 P0..P3 writes to bytes 0..3 of each 32-bit slot; pair with mod-4 index.
    vcvt(vb8_p0, vb32_cvt_1, preg_f32_1_even, ROUND_R, RS_ENABLE, PART_P0);
    vcvt(vb8_p1, vb32_cvt_3, preg_f32_2_even, ROUND_R, RS_ENABLE, PART_P1);
    vcvt(vb8_p2, vb32_cvt_2, preg_f32_1_odd, ROUND_R, RS_ENABLE, PART_P2);
    vcvt(vb8_p3, vb32_cvt_4, preg_f32_2_odd, ROUND_R, RS_ENABLE, PART_P3);
    vor(vb8_or1, vb8_p0, vb8_p1, preg_b8);
    vor(vb8_or2, vb8_p2, vb8_p3, preg_b8);
    vor(vb8_out, vb8_or1, vb8_or2, preg_b8);
    vsts((vector_u8&)vb8_out, (__ubuf__ uint8_t*)dstPtr, i * elementsPerVL_b8, NORM_B8, preg_b8);
}

// Quantize one complete 256-element DINTLV_B16 window to FP8 using hoisted PAT_ALL masks.
template <typename T>
PTO_INTERNAL void CalcQuantizedFP8Values_B16_FullWindow(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, uint16_t i, uint32_t offset_b16,
    MaskReg& preg_b16, MaskReg& preg_f32, MaskReg& preg_b8)
{
    constexpr uint32_t elementsPerVL_b8 = CCE_VL / sizeof(uint8_t);
    RegTensor<T> vb16_scaling, vb16_in_1, vb16_in_2, vb16_out_1, vb16_out_2;
    vector_f32 vb32_cvt_1, vb32_cvt_2, vb32_cvt_3, vb32_cvt_4;
    vector_f8e4m3 vb8_or1, vb8_or2, vb8_out, vb8_p0, vb8_p1, vb8_p2, vb8_p3;
    vlds(vb16_in_1, vb16_in_2, srcPtr, offset_b16, DINTLV_B16);
    if constexpr (std::is_same<T, half>::value) {
        ApplyHalfScalingToFP8Window(
            vb32_cvt_1, vb32_cvt_2, vb32_cvt_3, vb32_cvt_4, vb16_in_1, vb16_in_2, (__ubuf__ half*)scalingPtr, i,
            preg_b16, preg_b16, preg_f32, preg_f32, preg_f32, preg_f32);
    } else {
        vlds((vector_u16&)vb16_scaling, (__ubuf__ uint16_t*)scalingPtr, 8 * i, E2B_B16);
        vmul(vb16_out_1, vb16_in_1, vb16_scaling, preg_b16, MODE_ZEROING);
        vmul(vb16_out_2, vb16_in_2, vb16_scaling, preg_b16, MODE_ZEROING);
        vcvt(vb32_cvt_1, vb16_out_1, preg_b16, PART_EVEN);
        vcvt(vb32_cvt_2, vb16_out_1, preg_b16, PART_ODD);
        vcvt(vb32_cvt_3, vb16_out_2, preg_b16, PART_EVEN);
        vcvt(vb32_cvt_4, vb16_out_2, preg_b16, PART_ODD);
    }
    // fp32->fp8 P0..P3 writes to bytes 0..3 of each 32-bit slot; pair with mod-4 index.
    vcvt(vb8_p0, vb32_cvt_1, preg_f32, ROUND_R, RS_ENABLE, PART_P0);
    vcvt(vb8_p1, vb32_cvt_3, preg_f32, ROUND_R, RS_ENABLE, PART_P1);
    vcvt(vb8_p2, vb32_cvt_2, preg_f32, ROUND_R, RS_ENABLE, PART_P2);
    vcvt(vb8_p3, vb32_cvt_4, preg_f32, ROUND_R, RS_ENABLE, PART_P3);
    vor(vb8_or1, vb8_p0, vb8_p1, preg_b8);
    vor(vb8_or2, vb8_p2, vb8_p3, preg_b8);
    vor(vb8_out, vb8_or1, vb8_or2, preg_b8);
    vsts((vector_u8&)vb8_out, (__ubuf__ uint8_t*)dstPtr, i * elementsPerVL_b8, NORM_B8, preg_b8);
}

PTO_INTERNAL void CalcE2M1SignedCodeI32(vector_s32& signedCode, vector_f32 scaled, MaskReg& preg_f32)
{
    using F32 = tquant_detail::F32BitFieldLayout;
    using E2M1 = tquant_detail::Fp4E2M1Code;

    vector_u32 vu32_abs_bits, vu32_exp, vu32_tmp;
    vector_bool preg_sign, preg_nan;

    vshrs(vu32_tmp, (vector_u32&)scaled, F32::signBitOffset, preg_f32, MODE_ZEROING);
    vcmps_ne(preg_sign, vu32_tmp, (uint32_t)0, preg_f32);
    vshls(vu32_abs_bits, (vector_u32&)scaled, F32::signClearShift, preg_f32, MODE_ZEROING);
    vshrs(vu32_abs_bits, vu32_abs_bits, F32::signClearShift, preg_f32, MODE_ZEROING);
    vcmps_gt(preg_nan, vu32_abs_bits, F32::positiveInfBits, preg_f32);

    vshrs(vu32_exp, vu32_abs_bits, F32::exponentOffset, preg_f32, MODE_ZEROING);
    vmaxs(vu32_exp, vu32_exp, F32::exponentBias, preg_f32, MODE_ZEROING);
    vmins(vu32_exp, vu32_exp, E2M1::maxBiasedExponent, preg_f32, MODE_ZEROING);

    vadds((vector_s32&)vu32_tmp, (vector_s32&)vu32_exp, E2M1::magicRoundingExponentOffset, preg_f32, MODE_ZEROING);
    vshls(vu32_tmp, vu32_tmp, F32::exponentOffset, preg_f32, MODE_ZEROING);
    vadd(scaled, (vector_f32&)vu32_abs_bits, (vector_f32&)vu32_tmp, preg_f32, MODE_ZEROING);
    vsub(vu32_abs_bits, (vector_u32&)scaled, vu32_tmp, preg_f32);

    vadds((vector_s32&)vu32_exp, (vector_s32&)vu32_exp, F32::negativeExponentBias, preg_f32, MODE_ZEROING);
    vshls(vu32_exp, vu32_exp, E2M1::magnitudeCodeShift, preg_f32, MODE_ZEROING);
    vadd(vu32_abs_bits, vu32_abs_bits, vu32_exp, preg_f32, MODE_ZEROING);
    vmins(vu32_abs_bits, vu32_abs_bits, E2M1::maxMagnitudeCode, preg_f32, MODE_ZEROING);

    vadds(signedCode, (vector_s32&)vu32_abs_bits, E2M1::negativeCodeOffset, preg_f32, MODE_ZEROING);
    vsel(signedCode, signedCode, (vector_s32&)vu32_abs_bits, preg_sign);

    vsel(signedCode, (vector_s32&)vu32_abs_bits, signedCode, preg_nan);
}

PTO_INTERNAL void PackE2M1SignedCodeBytes(
    vector_u8& packedBytes, vector_s32 evenCode, vector_s32 oddCode, vector_u8& packIndex, MaskReg& preg_f32)
{
    using Pack = tquant_detail::Fp4PackedPairLayout;

    vector_u32 vu32_even, vu32_odd;

    vshls(vu32_even, (vector_u32&)evenCode, Pack::lowCodeShift, preg_f32, MODE_ZEROING);
    vshrs(vu32_even, vu32_even, Pack::lowCodeShift, preg_f32, MODE_ZEROING);
    vshls(vu32_odd, (vector_u32&)oddCode, Pack::lowCodeShift, preg_f32, MODE_ZEROING);
    vshrs(vu32_odd, vu32_odd, Pack::highCodeShift, preg_f32, MODE_ZEROING);
    vor(vu32_even, vu32_even, vu32_odd, preg_f32, MODE_ZEROING);
    vselr(packedBytes, (vector_u8&)vu32_even, packIndex);
}

PTO_INTERNAL void SaturateBf16NaNToPosInf(vector_u16& value, MaskReg& preg_b16)
{
    using Bf16 = tquant_detail::Bf16BitFieldLayout;

    vector_u16 v_abs, v_abs_mask, v_inf;
    vector_bool preg_nan;

    vbr(v_abs_mask, Bf16::absMask);
    vbr(v_inf, Bf16::positiveInfBits);
    vand(v_abs, value, v_abs_mask, preg_b16, MODE_ZEROING);
    vcmps_gt(preg_nan, v_abs, Bf16::positiveInfBits, preg_b16);
    vsel(value, v_inf, value, preg_nan);
}

PTO_INTERNAL void CalcQuantizedFP4E2M1Values_Half_Window(
    __ubuf__ half* srcPtr, __ubuf__ half* scalingPtr, __ubuf__ uint8_t* dstPtr, uint16_t window, vector_u8& packIndex)
{
    constexpr uint32_t kElementsPerWindow = 256;
    constexpr uint32_t kPackedBytesPerWindow = kElementsPerWindow / 2;
    constexpr uint32_t kB16LanesPerReg = CCE_VL / sizeof(half);
    constexpr uint32_t kF32LanesPerReg = CCE_VL / sizeof(float);
    uint32_t b16LanesPerReg = kB16LanesPerReg;
    uint32_t f32LanesPerReg = kF32LanesPerReg;
    uint32_t packedBytesPerWindow = kPackedBytesPerWindow;
    MaskReg preg_b16 = CreatePredicate<half>(b16LanesPerReg);
    MaskReg preg_f32 = CreatePredicate<float>(f32LanesPerReg);
    MaskReg preg_b8 = CreatePredicate<uint8_t>(packedBytesPerWindow);
    MaskReg preg_all_b16 = pset_b16(PAT_ALL);
    RegTensor<half> v_input_0, v_input_1;
    vector_bf16 v_scaling_bf16;
    vector_f32 v_scaling_f32, v_mod_even, v_mod_odd;
    vector_s32 v_even_code, v_odd_code;
    vector_u8 v_pair01, v_pair23, v_output, v_scratch;

    vlds(v_input_0, v_input_1, srcPtr, window * kElementsPerWindow, DINTLV_B16);
    vlds((vector_u16&)v_scaling_bf16, (__ubuf__ uint16_t*)scalingPtr, 8 * window, E2B_B16);
    vcvt(v_scaling_f32, v_scaling_bf16, preg_all_b16, PART_EVEN);

    vcvt(v_mod_even, v_input_0, preg_b16, PART_EVEN);
    vcvt(v_mod_odd, v_input_1, preg_b16, PART_EVEN);
    vmul(v_mod_even, v_mod_even, v_scaling_f32, preg_f32, MODE_ZEROING);
    vmul(v_mod_odd, v_mod_odd, v_scaling_f32, preg_f32, MODE_ZEROING);
    CalcE2M1SignedCodeI32(v_even_code, v_mod_even, preg_f32);
    CalcE2M1SignedCodeI32(v_odd_code, v_mod_odd, preg_f32);
    PackE2M1SignedCodeBytes(v_pair01, v_even_code, v_odd_code, packIndex, preg_f32);

    vcvt(v_mod_even, v_input_0, preg_b16, PART_ODD);
    vcvt(v_mod_odd, v_input_1, preg_b16, PART_ODD);
    vmul(v_mod_even, v_mod_even, v_scaling_f32, preg_f32, MODE_ZEROING);
    vmul(v_mod_odd, v_mod_odd, v_scaling_f32, preg_f32, MODE_ZEROING);
    CalcE2M1SignedCodeI32(v_even_code, v_mod_even, preg_f32);
    CalcE2M1SignedCodeI32(v_odd_code, v_mod_odd, preg_f32);
    PackE2M1SignedCodeBytes(v_pair23, v_even_code, v_odd_code, packIndex, preg_f32);

    vintlv(
        (RegTensor<uint8_t>&)v_output, (RegTensor<uint8_t>&)v_scratch, (RegTensor<uint8_t>&)v_pair01,
        (RegTensor<uint8_t>&)v_pair23);
    vsts((RegTensor<uint8_t>&)v_output, (__ubuf__ uint8_t*)dstPtr, window * kPackedBytesPerWindow, NORM_B8, preg_b8);
}

// Quantize the tail groups (1..7) of a BF16->MXFP4 E2M1 tile after the full
// 8-group windows have been processed.
PTO_INTERNAL void CalcQuantizedFP4E2M1Values_Bf16_Tail(
    __ubuf__ bfloat16_t* srcTailPtr, __ubuf__ bfloat16_t* scalingTailPtr, __ubuf__ uint8_t* dstWritePtr,
    uint32_t tailGroups, MaskReg& preg_b16_group, vector_u8& v_idx)
{
    constexpr uint32_t kGroupSize = 32;
    constexpr uint32_t kPackedBytesPerGroup = kGroupSize / 2;
    UnalignReg ureg_out;
    for (uint32_t group = 0; group < tailGroups; ++group) {
        vector_bf16 v_input;
        vector_bf16 v_scale;
        vector_bf16 v_scaled;
        vector_f4e2m1x2 v_output_p0, v_output;

        vlds(v_input, srcTailPtr, group * kGroupSize, NORM);
        vlds((vector_u16&)v_scale, (__ubuf__ uint16_t*)scalingTailPtr, group, BRC_B16);
        vmul(v_scaled, v_input, v_scale, preg_b16_group, MODE_ZEROING);
        SaturateBf16NaNToPosInf((vector_u16&)v_scaled, preg_b16_group);
        vcvt(v_output_p0, v_scaled, preg_b16_group, ROUND_R, PART_P0);
        vselr((RegTensor<uint8_t>&)v_output, (RegTensor<uint8_t>&)v_output_p0, (RegTensor<uint8_t>&)v_idx);
        mem_bar(VST_VST);
        vstus(ureg_out, kPackedBytesPerGroup, (RegTensor<uint8_t>&)v_output, dstWritePtr, POST_UPDATE);
    }
    vstas(ureg_out, dstWritePtr, 0, POST_UPDATE);
}

PTO_INTERNAL void CalcQuantizedFP4E2M1Values_Bf16(
    __ubuf__ bfloat16_t* srcPtr, __ubuf__ bfloat16_t* scalingPtr, __ubuf__ uint8_t* dstPtr, uint32_t totalGroups)
{
    constexpr uint32_t kGroupSize = 32;
    constexpr uint32_t kPackedBytesPerGroup = kGroupSize / 2;
    constexpr uint32_t kGroupsPerWindow = 8;
    constexpr uint32_t kElementsPerWindow = kGroupSize * kGroupsPerWindow;
    constexpr uint32_t kPackedBytesPerWindow = kElementsPerWindow / 2;
    constexpr uint32_t kPackedBytesPerHalfWindow = kPackedBytesPerWindow / 2;
    uint32_t groupSize = kGroupSize;
    MaskReg preg_b16_window = pset_b16(PAT_ALL);
    MaskReg preg_b16_group = CreatePredicate<bfloat16_t>(groupSize);
    MaskReg preg_idx = pset_b8(PAT_ALL);

    vector_u8 v_idx;
    vci((RegTensor<int8_t>&)v_idx, (int8_t)0, INC_ORDER);
    vmuls((RegTensor<int16_t>&)v_idx, (RegTensor<int16_t>&)v_idx, (int16_t)4, preg_idx);

    uint32_t windowCount = totalGroups / kGroupsPerWindow;
    for (uint32_t window = 0; window < windowCount; ++window) {
        vector_bf16 v_input_0, v_input_1;
        vector_bf16 v_intlv_0, v_intlv_1;
        vector_bf16 v_scale;
        vector_f4e2m1x2 v_output_0, v_output_1;

        vlds(v_input_0, v_input_1, srcPtr, window * kElementsPerWindow, DINTLV_B16);
        vlds((vector_u16&)v_scale, (__ubuf__ uint16_t*)scalingPtr, window * kGroupsPerWindow, E2B_B16);
        vmul(v_input_0, v_input_0, v_scale, preg_b16_window, MODE_ZEROING);
        vmul(v_input_1, v_input_1, v_scale, preg_b16_window, MODE_ZEROING);
        SaturateBf16NaNToPosInf((vector_u16&)v_input_0, preg_b16_window);
        SaturateBf16NaNToPosInf((vector_u16&)v_input_1, preg_b16_window);
        vintlv(v_intlv_0, v_intlv_1, v_input_0, v_input_1);
        vcvt(v_output_0, v_intlv_0, preg_b16_window, ROUND_R, PART_P0);
        vcvt(v_output_1, v_intlv_1, preg_b16_window, ROUND_R, PART_P0);
        vsts((RegTensor<uint8_t>&)v_output_0, dstPtr, window * kPackedBytesPerWindow, PK4_B32, preg_b16_window);
        vsts(
            (RegTensor<uint8_t>&)v_output_1, dstPtr, window * kPackedBytesPerWindow + kPackedBytesPerHalfWindow,
            PK4_B32, preg_b16_window);
    }

    uint32_t tailGroups = totalGroups - windowCount * kGroupsPerWindow;
    if (tailGroups == 0) {
        return;
    }
    CalcQuantizedFP4E2M1Values_Bf16_Tail(
        srcPtr + windowCount * kElementsPerWindow, scalingPtr + windowCount * kGroupsPerWindow,
        dstPtr + windowCount * kPackedBytesPerWindow, tailGroups, preg_b16_group, v_idx);
}

// Pad a tightly-packed max write pointer up to BLOCK_BYTE alignment and close the
// unaligned store sequence.
template <typename T>
PTO_INTERNAL void PadMaxWriteToAlignment(
    RegTensor<T>& vb16_max, vector_align& ureg_max, __ubuf__ T*& writePtr, uint32_t groupsWritten)
{
    uint32_t alignGroups = BLOCK_BYTE_SIZE / sizeof(T);
    uint32_t paddedGroups = CeilDivision(groupsWritten, alignGroups) * alignGroups;
    uint32_t padCount = paddedGroups - groupsWritten;
    if (padCount > 0)
        vstus(ureg_max, padCount, vb16_max, writePtr, POST_UPDATE);
    vstas(ureg_max, writePtr, 0, POST_UPDATE);
}

// Packed 2D B16 abs-max reduction using static PAT_ALL for full windows and a hoisted tail mask.
template <QuantScaleAlg scale_alg, typename T, bool fp16AsBf16ForMax = (scale_alg != QuantScaleAlg::NV)>
PTO_INTERNAL void AbsReduceMax_b16_ND_2D_Packed(
    __ubuf__ T* srcPtr, __ubuf__ T* maxPtr, unsigned validRows, unsigned validCols, unsigned srcCols)
{
    constexpr uint32_t kElemsPerDintlv = 2u * (CCE_VL / sizeof(T));
    constexpr uint32_t kGrpsPerDintlv = kElemsPerDintlv / 32u;
    uint32_t groupsPerRow = CeilDivision((uint32_t)validCols, 32u);
    uint16_t fullWindows = static_cast<uint16_t>(groupsPerRow / kGrpsPerDintlv);
    uint32_t tailGrps = groupsPerRow - (uint32_t)fullWindows * kGrpsPerDintlv;
    uint16_t tailWindows = static_cast<uint16_t>(CeilDivision(groupsPerRow, kGrpsPerDintlv) - fullWindows);
    uint32_t tailHalf = tailGrps * 16u;
    MaskReg pregAll = pset_b16(PAT_ALL);
    MaskReg pregTail = CreatePredicate<T>(tailHalf);
    RegTensor<uint16_t> vu16AbsMask;
    vbr(vu16AbsMask, (uint16_t)0x7FFF);

    RegTensor<T> vb16Max;
    vector_align uregMax;
    __ubuf__ T* writePtr = maxPtr;
    for (uint16_t row = 0; row < (uint16_t)validRows; ++row) {
        __ubuf__ T* srcRow = srcPtr + (uint32_t)row * srcCols;
        for (uint16_t w = 0; w < fullWindows; ++w) {
            AbsReduceMax_b16_DintlvMask<T, fp16AsBf16ForMax>(
                srcRow, (uint32_t)w * kElemsPerDintlv, pregAll, pregAll, vu16AbsMask, vb16Max);
            vstus(uregMax, kGrpsPerDintlv, vb16Max, writePtr, POST_UPDATE);
        }
        for (uint16_t t = 0; t < tailWindows; ++t) {
            AbsReduceMax_b16_DintlvMask<T, fp16AsBf16ForMax>(
                srcRow, (uint32_t)fullWindows * kElemsPerDintlv, pregTail, pregTail, vu16AbsMask, vb16Max);
            vstus(uregMax, tailGrps, vb16Max, writePtr, POST_UPDATE);
        }
    }
    PadMaxWriteToAlignment<T>(vb16Max, uregMax, writePtr, (uint32_t)validRows * groupsPerRow);
}

// Zero-pad columns [validCols, StaticCols) for 16-bit tiles where StaticCols divides VL.
template <typename T, unsigned StaticCols>
PTO_INTERNAL void ZeroPadColumns_VLAligned(__ubuf__ T* srcPtr, unsigned validRows, unsigned validCols)
{
    constexpr unsigned elemPerVL = CCE_VL / sizeof(T);
    static_assert(
        elemPerVL % StaticCols == 0, "StaticCols must evenly divide "
                                     "elements-per-VL for VL-aligned padding");
    constexpr unsigned rowsPerVL = elemPerVL / StaticCols;

    MaskReg pg_all = TQuantPSetTyped<T>(PAT_ALL);

    // Build a periodic predicate: bit p is set iff (p %
    // StaticCols) < validCols. Row 0 contributes positions
    // [0, validCols).
    uint32_t vc = (uint32_t)validCols;
    MaskReg preg_valid = CreatePredicate<T>(vc);
    for (uint16_t r = 1; r < (uint16_t)rowsPerVL; ++r) {
        uint32_t rangeStart = (uint32_t)(r * StaticCols);
        uint32_t rangeEnd = rangeStart + (uint32_t)validCols;
        MaskReg p_end = CreatePredicate<T>(rangeEnd);
        MaskReg p_start = CreatePredicate<T>(rangeStart);
        MaskReg p_row;
        pnot(p_row, p_start, p_end);
        por(preg_valid, preg_valid, p_row, pg_all);
    }

    RegTensor<T> vreg_zero;
    vdup(vreg_zero, (T)0, pg_all, MODE_ZEROING);

    // Write-only: store zeros at padding positions without
    // reading the source. Avoids RMW on MTE2-written UB data
    // which can race on hardware.
    MaskReg preg_pad;
    pxor(preg_pad, pg_all, preg_valid, pg_all);

    uint32_t totalElems = (uint32_t)(validRows * StaticCols);
    uint16_t vlCount = CeilDivision(totalElems, (unsigned)elemPerVL);

    for (uint16_t vi = 0; vi < vlCount; ++vi) {
        vsts(vreg_zero, srcPtr, vi * elemPerVL, NORM_B16, preg_pad);
    }
}

} // namespace pto

#endif // PTO_NPU_COMMON_TQUANT_SHARED_HPP
