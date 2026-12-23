/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TQUANT_HPP
#define TQUANT_HPP

#include <pto/common/constants.hpp>
#include <pto/common/utils.hpp>
#include <pto/npu/a5/common.hpp>
#include <pto/npu/a5/utils.hpp>
#include "TReshape.hpp"
#include <pto/npu/common/TQuantShared.hpp>
#include <type_traits>

namespace pto {

struct NvMxFp8E4M3Spec {
    static constexpr float descaleMultiplier = 1.0f / 448.0f;
    static constexpr uint32_t b16SpecialScaleBits = 0x7F81u;
    static constexpr uint32_t f32SpecialScaleBits = 0x7FC00000u;
};

struct NvMxFp4E2M1Spec {
    static constexpr float descaleMultiplier = 1.0f / 6.0f;
    static constexpr uint32_t b16SpecialScaleBits = 0x7FC0u;
    static constexpr uint32_t f32SpecialScaleBits = 0x7FC00000u;
};

struct OcpMxFp8E4M3Spec {
    static constexpr uint16_t maxExp = 0x0400u;
    static constexpr uint16_t expNan = 0x00FFu;
    static constexpr uint16_t b16Nan = 0x7F81u;
    static constexpr int32_t f32Emax = 8;
};

struct OcpMxFp4E2M1Spec {
    static constexpr uint16_t maxExp = 0x0100u;
    static constexpr uint16_t expNan = 0x00FFu;
    static constexpr uint16_t b16Nan = 0x7FC0u;
};

// Algorithm tags for ExtractB8ExponentAndScalingVL dispatch.
// Each tag uniquely identifies a (quant_type, scale_alg) pair so the VL function
// can constexpr-dispatch to the correct ctx + compute path.
struct OcpF8E4M3Alg {};
struct OcpF4E2M1Alg {};
struct NvF8E4M3Alg {};
struct NvF4E2M1Alg {};

// Helper alias: creates a 1D flat tile from a 2D tile's total element count.
template <typename TileData>
using FlatTile1D = Tile<
    TileType::Vec, typename TileData::DType, tquant_detail::FlatTile1DLayout::rows, TileData::Rows * TileData::Cols,
    BLayout::RowMajor, tquant_detail::FlatTile1DLayout::runtimeValidExtent,
    tquant_detail::FlatTile1DLayout::runtimeValidExtent, SLayout::NoneBox,
    tquant_detail::FlatTile1DLayout::sFractalSize, PadValue::Zero>;

PTO_INTERNAL void AbsReduceMax_Naive(
    __ubuf__ float* srcPtr, __ubuf__ float* maxPtr, unsigned total_elements_count, unsigned vl_count,
    unsigned elementsPerRepeat, MaskReg& preg_lower32, MaskReg& preg_upper32)
{
    RegTensor<float> vreg_b32;
    vector_s32 vreg_zero;
    vbr(vreg_zero, 0);
    uint32_t elem_count = total_elements_count;
    for (uint16_t i = 0; i < (uint16_t)vl_count; ++i) {
        MaskReg preg = CreatePredicate<float>(elem_count);
        RegTensor<float> vreg_max_0, vreg_max_1;
        vlds(vreg_b32, srcPtr, i * elementsPerRepeat, NORM);
        vabs(vreg_b32, vreg_b32, preg);
        vsel((vector_s32&)vreg_b32, (vector_s32&)vreg_b32, vreg_zero, preg);
        vcmax(vreg_max_0, vreg_b32, preg_lower32);
        vcmax(vreg_max_1, vreg_b32, preg_upper32);
        vsts(vreg_max_0, maxPtr, 2 * i, ONEPT_B32, preg);
        vsts(vreg_max_1, maxPtr + 1, 2 * i, ONEPT_B32, preg);
    }
}

PTO_INTERNAL void Reduce4VlsF32AbsMax(
    __ubuf__ float* srcPtr, uint32_t off, unsigned elementsPerRepeat, MaskReg& preg0, MaskReg& preg1, MaskReg& preg2,
    MaskReg& preg3, MaskReg& pregAll, vector_f32& vreg_gp_max)
{
    vector_f32 vreg_in_1, vreg_in_2, vreg_in_3, vreg_in_4, vreg_max, vreg_dintlv_1, vreg_dintlv_2;
    vlds(vreg_in_1, vreg_in_2, srcPtr, off, DINTLV_B32);
    vabs(vreg_in_1, vreg_in_1, preg0);
    vabs(vreg_in_2, vreg_in_2, preg1);
    vlds(vreg_in_3, vreg_in_4, srcPtr + 2 * elementsPerRepeat, off, DINTLV_B32);
    vabs(vreg_in_3, vreg_in_3, preg2);
    vabs(vreg_in_4, vreg_in_4, preg3);
    vmax(vreg_in_1, vreg_in_1, vreg_in_2, preg0);
    vmax(vreg_in_3, vreg_in_3, vreg_in_4, preg2);
    vdintlv(vreg_dintlv_1, vreg_dintlv_2, vreg_in_1, vreg_in_3);
    vmax(vreg_max, vreg_dintlv_1, vreg_dintlv_2, preg0);
    vcgmax(vreg_gp_max, vreg_max, pregAll);
}

// Assumption: input total size is a multiple of 256 elements
PTO_INTERNAL void AbsReduceMax_f32_opt(
    __ubuf__ float* srcPtr, __ubuf__ float* maxPtr, unsigned vl_count, unsigned elementsPerRepeat,
    unsigned /*total_elements_count*/)
{
    vector_f32 vreg_gp_max;
    MaskReg preg_lower8 = pset_b32(PAT_VL8);
    MaskReg preg_all = pset_b32(PAT_ALL);
    static constexpr auto distValue =
        std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<float, DistVST::DIST_NORM>())>();
    uint16_t loopLimit = static_cast<uint16_t>(vl_count / 4);
    for (uint16_t i = 0; i < loopLimit; ++i) {
        Reduce4VlsF32AbsMax(
            srcPtr, (uint32_t)i * 4 * elementsPerRepeat, elementsPerRepeat, preg_all, preg_all, preg_all, preg_all,
            preg_all, vreg_gp_max);
        vsts(vreg_gp_max, maxPtr, (uint32_t)i * 8, distValue, preg_lower8);
    }
}

// Assumption: input total size is a multiple of 2K elements
PTO_INTERNAL void AbsReduceMax_f32_opt_largesizes(
    __ubuf__ float* srcPtr, __ubuf__ float* maxPtr, unsigned vl_count, unsigned elementsPerRepeat,
    unsigned /*total_elements_count*/)
{
    vector_f32 vreg_gp_max;
    vector_align ureg_max;
    MaskReg preg_all = pset_b32(PAT_ALL);
    uint16_t loopLimit = static_cast<uint16_t>(vl_count / 32);
    for (uint16_t i = 0; i < loopLimit; ++i) {
        for (uint16_t j = 0; j < 8; ++j) {
            uint32_t off = ((uint32_t)i * 32 + (uint32_t)j * 4) * elementsPerRepeat;
            Reduce4VlsF32AbsMax(
                srcPtr, off, elementsPerRepeat, preg_all, preg_all, preg_all, preg_all, preg_all, vreg_gp_max);
            vstus(ureg_max, 8, vreg_gp_max, maxPtr + 64 * i + 8 * j);
        }
        vstas(ureg_max, maxPtr + 64 * i, 0);
    }
}

// Flat 1D B16 abs-max reduction (256 elements per DINTLV_B16 window).
template <typename T, bool fp16AsBf16ForMax = true>
PTO_INTERNAL void AbsReduceMax_b16_ND(
    __ubuf__ T* srcPtr, __ubuf__ T* maxPtr, unsigned vl_count, unsigned total_elem_count)
{
    constexpr uint32_t elements_per_dintlv = 2 * CCE_VL / sizeof(T); // 256 b16 per DINTLV
    constexpr uint32_t grps_per_dintlv = elements_per_dintlv / 32;   // 8 BF16 abs maxima per iter
    constexpr uint32_t blks_per_vl = CCE_VL / BLOCK_BYTE_SIZE;
    static constexpr auto distValue =
        std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<T, DistVST::DIST_NORM>())>();
    uint16_t loop_num = CeilDivision(vl_count, 2);
    RegTensor<T> vb16_max;
    RegTensor<uint16_t> vu16_abs_mask;
    vbr(vu16_abs_mask, (uint16_t)0x7FFF);
    uint32_t even_count = (total_elem_count + 1u) / 2u;
    uint32_t odd_count = total_elem_count / 2u;

    // loop_num==1: single window writes only 16 B of BF16 abs maxima. Using
    // vstus+vstas would leave 16 B pending and trip VSTAI. Use predicated
    // vsts directly at maxPtr (always 32-B aligned).
    if (loop_num == 1) {
        uint32_t out_count = CeilDivision(total_elem_count, 32u);
        MaskReg preg_out = CreatePredicate<T>(out_count);
        MaskReg preg_vl0 = CreatePredicate<T>(even_count);
        MaskReg preg_vl1 = CreatePredicate<T>(odd_count);
        AbsReduceMax_b16_DintlvMask<T, fp16AsBf16ForMax>(srcPtr, 0u, preg_vl0, preg_vl1, vu16_abs_mask, vb16_max);
        vsts(vb16_max, maxPtr, 0, distValue, preg_out);
        return;
    }
    // loop_num>=2: stream via vstus, then vstas flushes st_align remainder
    // at the continuation addr (maxPtr + loop_num*grps_per_dintlv).
    vector_align ureg_max;
    for (uint16_t i = 0; i < loop_num; ++i) {
        MaskReg preg_vl0 = CreatePredicate<T>(even_count);
        MaskReg preg_vl1 = CreatePredicate<T>(odd_count);
        AbsReduceMax_b16_DintlvMask<T, fp16AsBf16ForMax>(
            srcPtr, (uint32_t)i * elements_per_dintlv, preg_vl0, preg_vl1, vu16_abs_mask, vb16_max);
        vstus(ureg_max, blks_per_vl, vb16_max, maxPtr + (uint32_t)i * grps_per_dintlv);
    }
    vstas(ureg_max, maxPtr + (uint32_t)loop_num * grps_per_dintlv, 0);
}

// 2D B16 abs-max reduction for padded rows (validCols != srcCols); assumes pad
// columns are zero-filled. Writes max with per-row stride srcCols / 32.
template <typename T, bool fp16AsBf16ForMax = true>
PTO_INTERNAL void AbsReduceMax_b16_ND_2D(
    __ubuf__ T* srcPtr, __ubuf__ T* maxPtr, unsigned validRows, unsigned /*validCols*/, unsigned srcCols)
{
    constexpr uint32_t kElemsPerDintlv = 2u * (CCE_VL / sizeof(T));
    constexpr uint32_t kGrpsPerDintlv = kElemsPerDintlv / 32u;
    uint32_t groupsPerRow = srcCols / 32u;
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
    vstas(uregMax, writePtr, 0, POST_UPDATE);
}
// Constants and registers shared by all fp32 OCP exponent/scaling extraction variants.
// Call InitF32OcpQuantCtx() inside a __VEC_SCOPE__ before use.
struct F32OcpQuantCtx {
    vector_s32 vb32_b8_nan, vb32_f32_nan, vb32_b8_emax, vb32_exp_max;
    vector_bool preg_nan;
    static constexpr uint32_t kInfBits = 0x7F800000u;
    static constexpr int32_t kExpMax = 0xFE;
    static constexpr uint32_t kF32Nan = 0x7FC00000u;
    static constexpr int32_t kExpNan = OcpMxFp8E4M3Spec::expNan;
    static constexpr int32_t f32Emax = OcpMxFp8E4M3Spec::f32Emax;
    static constexpr int shr = 23;
};

PTO_INTERNAL void InitF32OcpQuantCtx(F32OcpQuantCtx& ctx)
{
    vbr(ctx.vb32_b8_nan, ctx.kExpNan);
    vbr(ctx.vb32_f32_nan, ctx.kF32Nan);
    vbr(ctx.vb32_exp_max, ctx.kExpMax);
    vbr(ctx.vb32_b8_emax, ctx.f32Emax);
}

// Compute exponent and scaling from one VL of max data, using a pre-initialised ctx.
// Stage 1 vabs clears bit 31 (0x00000000..0x7FFFFFFF), so NaN iff u > 0x7F800000 and
// exponent floor is vmax(u >> 23, f32Emax) — 8 ops/VL instead of 13.
PTO_INTERNAL void ComputeF32OcpExpAndScaling(
    F32OcpQuantCtx& ctx, vector_s32& vb32_shared_exp, vector_s32& vb32_scaling, vector_f32& vb32_max, MaskReg& preg_b32,
    __ubuf__ int32_t* maxPtrRaw, uint32_t loadOff)
{
    vlds((vector_s32&)vb32_max, maxPtrRaw, loadOff, NORM);
    vector_s32 vb32_exponent;
    vcmps_gt(ctx.preg_nan, (vector_u32&)vb32_max, ctx.kInfBits, preg_b32);
    vshrs((vector_u32&)vb32_exponent, (vector_u32&)vb32_max, ctx.shr, preg_b32, MODE_ZEROING);
    vmax(vb32_exponent, vb32_exponent, ctx.vb32_b8_emax, preg_b32, MODE_ZEROING);
    vsub((vector_u32&)vb32_shared_exp, (vector_u32&)vb32_exponent, (vector_u32&)ctx.vb32_b8_emax, preg_b32);
    vsub((vector_s32&)vb32_scaling, (vector_s32&)ctx.vb32_exp_max, (vector_s32&)vb32_shared_exp, preg_b32);
    vshls((vector_u32&)vb32_scaling, (vector_u32&)vb32_scaling, ctx.shr, preg_b32, MODE_ZEROING);
    vsel(vb32_scaling, ctx.vb32_f32_nan, vb32_scaling, ctx.preg_nan);
    vsel(vb32_shared_exp, ctx.vb32_b8_nan, vb32_shared_exp, ctx.preg_nan);
}

// Constants and registers shared by all b16 OCP exponent/scaling extraction variants.
// Parameterized by OcpFormatSpec (OcpMxFp8E4M3Spec or OcpMxFp4E2M1Spec).
// Call InitB16OcpQuantCtx() inside a __VEC_SCOPE__ before use.
template <typename OcpFormatSpec>
struct B16OcpQuantCtx {
    RegTensor<uint16_t> vu16_max_exp_value, vu16_scale_bias, vu16_exp_nan;
    RegTensor<uint16_t> vu16_nan, vu16_exp_mask;
    vector_bool preg_nan;
    static constexpr uint16_t kExpMask = 0x7F80;
    static constexpr uint16_t kExpBias = 0x7F00;
    static constexpr uint16_t kMaxExp = OcpFormatSpec::maxExp;
    static constexpr uint16_t kExpNan = OcpFormatSpec::expNan;
    static constexpr uint16_t kB16Nan = OcpFormatSpec::b16Nan;
    static constexpr int expShift = 7;
};

template <typename OcpFormatSpec>
PTO_INTERNAL void InitB16OcpQuantCtx(B16OcpQuantCtx<OcpFormatSpec>& ctx)
{
    vbr(ctx.vu16_max_exp_value, ctx.kMaxExp);
    vbr(ctx.vu16_scale_bias, ctx.kExpBias);
    vbr(ctx.vu16_exp_nan, ctx.kExpNan);
    vbr(ctx.vu16_nan, ctx.kB16Nan);
    vbr(ctx.vu16_exp_mask, ctx.kExpMask);
}

// Compute b16 OCP exponent and reciprocal scaling for one VL (unsigned NaN/floor ops).
// When ConvertFp16Max is true for half, converts the reduced FP16 maxima to BF16 here.
template <typename OcpFormatSpec, typename T, bool ConvertFp16Max = std::is_same<T, half>::value>
PTO_INTERNAL void ComputeB16OcpExpAndScalingRegsWithMask(
    B16OcpQuantCtx<OcpFormatSpec>& ctx, __ubuf__ T* maxPtr, uint32_t off, MaskReg& preg_b16,
    RegTensor<uint16_t>& vu16_shared_exp, RegTensor<uint16_t>& vu16_recip_scale)
{
    __ubuf__ uint16_t* maxPtr_u16 = (__ubuf__ uint16_t*)maxPtr;
    RegTensor<uint16_t> vu16_max_abs, vu16_max_exp;
    RegTensor<uint16_t> vu16_scale_value;
    vlds(vu16_max_abs, maxPtr_u16, off, NORM);
    if constexpr (ConvertFp16Max && std::is_same<T, half>::value) {
        Fp16AbsToBf16PreserveSpecial(vu16_max_abs, preg_b16);
    }
    vcmps_gt(ctx.preg_nan, vu16_max_abs, ctx.kExpMask, preg_b16);
    vand(vu16_max_exp, vu16_max_abs, ctx.vu16_exp_mask, preg_b16, MODE_ZEROING);
    vmax(vu16_max_exp, vu16_max_exp, ctx.vu16_max_exp_value, preg_b16, MODE_ZEROING);
    vsub(vu16_shared_exp, vu16_max_exp, ctx.vu16_max_exp_value, preg_b16, MODE_ZEROING);
    vshrs(vu16_scale_value, vu16_shared_exp, ctx.expShift, preg_b16, MODE_ZEROING);
    vsub(vu16_recip_scale, ctx.vu16_scale_bias, vu16_shared_exp, preg_b16, MODE_ZEROING);
    vsel(vu16_scale_value, ctx.vu16_exp_nan, vu16_scale_value, ctx.preg_nan);
    vsel(vu16_recip_scale, ctx.vu16_nan, vu16_recip_scale, ctx.preg_nan);
    vu16_shared_exp = vu16_scale_value;
}

// Compute exponent and scaling from one VL of b16 max data, using a pre-initialised ctx.
// Outputs: shared_exp written to expPtr (PK_B16), scaling written to scalingPtr (NORM_B16).
template <typename OcpFormatSpec, typename T, bool ConvertFp16Max = std::is_same<T, half>::value>
PTO_INTERNAL void ComputeB16OcpExpAndScalingRegs(
    B16OcpQuantCtx<OcpFormatSpec>& ctx, __ubuf__ T* maxPtr, uint32_t off, uint32_t rem,
    RegTensor<uint16_t>& vu16_shared_exp, RegTensor<uint16_t>& vu16_recip_scale, vector_bool& preg_b16)
{
    preg_b16 = CreatePredicate<T>(rem);
    ComputeB16OcpExpAndScalingRegsWithMask<OcpFormatSpec, T, ConvertFp16Max>(
        ctx, maxPtr, off, preg_b16, vu16_shared_exp, vu16_recip_scale);
}

template <typename OcpFormatSpec, typename T, bool ConvertFp16Max = std::is_same<T, half>::value>
PTO_INTERNAL void ComputeB16OcpExpAndScaling(
    B16OcpQuantCtx<OcpFormatSpec>& ctx, __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr,
    uint32_t off, uint32_t rem)
{
    __ubuf__ uint16_t* scalingPtr_u16 = (__ubuf__ uint16_t*)scalingPtr;
    RegTensor<uint16_t> vu16_shared_exp, vu16_recip_scale;
    vector_bool preg_b16;
    ComputeB16OcpExpAndScalingRegs<OcpFormatSpec, T, ConvertFp16Max>(
        ctx, maxPtr, off, rem, vu16_shared_exp, vu16_recip_scale, preg_b16);
    vsts(vu16_shared_exp, (__ubuf__ uint16_t*)expPtr, off / sizeof(T), PK_B16, preg_b16);
    vsts(vu16_recip_scale, scalingPtr_u16, off, NORM_B16, preg_b16);
}

// Single-VL FP32 OCP exponent (PK4_B32) and reciprocal scaling (NORM_B32) extraction.
PTO_INTERNAL void ExtractF32OcpExponentAndScalingCore(
    __ubuf__ float* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ float* scalingPtr, uint32_t off, uint32_t elemCount)
{
    static constexpr auto distValue =
        std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<float, DistVST::DIST_NORM>())>();
    F32OcpQuantCtx ctx;
    InitF32OcpQuantCtx(ctx);
    uint32_t preg_cols_b32 = elemCount;
    uint32_t preg_cols_b8 = elemCount * 4;
    MaskReg preg_b32 = CreatePredicate<float>(preg_cols_b32);
    MaskReg preg_b8 = CreatePredicate<uint8_t>(preg_cols_b8);
    vector_f32 vb32_max;
    vector_s32 vb32_shared_exp, vb32_scaling;
    ComputeF32OcpExpAndScaling(ctx, vb32_shared_exp, vb32_scaling, vb32_max, preg_b32, (__ubuf__ int32_t*)maxPtr, off);
    vsts((vector_s32&)vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), off / 4, PK4_B32, preg_b8);
    vsts((vector_s32&)vb32_scaling, ((__ubuf__ int32_t*)scalingPtr), off, distValue, preg_b32);
}

// Shared unrolled scaling store: interleaves scaling with itself and writes two
// NORM_B32 halves branchlessly using saturating CreatePredicate<float>(scalingRem).
PTO_INTERNAL void StoreScalingUnrolled(
    __ubuf__ float* scalingPtr, vector_s32& vb32_scaling, uint16_t iter, unsigned elementsPerRepeat,
    uint32_t& scalingRem)
{
    vector_s32 vb32_scaling_0, vb32_scaling_1;
    vintlv(vb32_scaling_0, vb32_scaling_1, vb32_scaling, vb32_scaling);
    MaskReg preg_sc0 = CreatePredicate<float>(scalingRem);
    MaskReg preg_sc1 = CreatePredicate<float>(scalingRem);
    uint32_t off = (uint32_t)2 * iter * elementsPerRepeat;
    vsts((vector_s32&)vb32_scaling_0, (__ubuf__ int32_t*)scalingPtr, off, NORM_B32, preg_sc0);
    vsts((vector_s32&)vb32_scaling_1, (__ubuf__ int32_t*)scalingPtr, off + elementsPerRepeat, NORM_B32, preg_sc1);
}

// StoreScalingFull for a complete VL: single 2-source self-INTLV_B32 store duplicates
// every 32-bit scale word on the LSU with zero SLIDE ops (replaces vintlv + 2x NORM_B32).
PTO_INTERNAL void StoreScalingFull(
    __ubuf__ float* scalingPtr, vector_s32& vb32_scaling, uint16_t iter, unsigned elementsPerRepeat, MaskReg& preg_all)
{
    vsts(
        (vector_u32&)vb32_scaling, (vector_u32&)vb32_scaling, (__ubuf__ uint32_t*)scalingPtr,
        (uint32_t)2 * iter * elementsPerRepeat, INTLV_B32, preg_all);
}

// Unrolled variant: interleaves scaling stores for higher throughput.
PTO_INTERNAL void ExtractB8ExponentAndScalingUnrolled(
    __ubuf__ float* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ float* scalingPtr, unsigned exp_max_loop_count,
    unsigned total_elements_count, unsigned elementsPerRepeat)
{
    F32OcpQuantCtx ctx;
    InitF32OcpQuantCtx(ctx);
    vector_f32 vb32_max;
    vector_s32 vb32_shared_exp, vb32_scaling;
    MaskReg preg_all = pset_b32(PAT_ALL);
    uint16_t completeLoops = static_cast<uint16_t>(total_elements_count / elementsPerRepeat);
    uint16_t tailLoops = static_cast<uint16_t>(exp_max_loop_count - completeLoops);
    for (uint16_t i = 0; i < completeLoops; ++i) {
        ComputeF32OcpExpAndScaling(
            ctx, vb32_shared_exp, vb32_scaling, vb32_max, preg_all, (__ubuf__ int32_t*)maxPtr, i * elementsPerRepeat);
        vsts((vector_s32&)vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), i * elementsPerRepeat / 4, PK4_B32, preg_all);
        StoreScalingFull(scalingPtr, vb32_scaling, i, elementsPerRepeat, preg_all);
    }
    uint32_t total_count = total_elements_count - (uint32_t)completeLoops * elementsPerRepeat;
    uint32_t scaling_rem = total_count * 2u;
    for (uint16_t t = 0; t < tailLoops; ++t) {
        uint16_t i = static_cast<uint16_t>(completeLoops + t);
        MaskReg preg_b32 = CreatePredicate<float>(total_count);
        ComputeF32OcpExpAndScaling(
            ctx, vb32_shared_exp, vb32_scaling, vb32_max, preg_b32, (__ubuf__ int32_t*)maxPtr, i * elementsPerRepeat);
        vsts((vector_s32&)vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), i * elementsPerRepeat / 4, PK4_B32, preg_b32);
        StoreScalingUnrolled(scalingPtr, vb32_scaling, i, elementsPerRepeat, scaling_rem);
    }
}

// Assumptions: Input is float, data is continuous and 1D, and the usual assumptions about M (divisible by 64)
// Computing scalar focus and exponent for F32 -> b8 e4m3 quantization
template <bool unroll = false>
PTO_INTERNAL void ExtractB8ExponentAndScaling(
    __ubuf__ float* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ float* scalingPtr, unsigned exp_max_loop_count,
    unsigned total_elements_count, unsigned elementsPerRepeat)
{
    if constexpr (unroll) {
        ExtractB8ExponentAndScalingUnrolled(
            maxPtr, expPtr, scalingPtr, exp_max_loop_count, total_elements_count, elementsPerRepeat);
    } else {
        static constexpr auto distValue =
            std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<float, DistVST::DIST_NORM>())>();
        F32OcpQuantCtx ctx;
        InitF32OcpQuantCtx(ctx);
        vector_f32 vb32_max;
        vector_s32 vb32_shared_exp, vb32_scaling;
        uint32_t remCount = total_elements_count;
        for (uint16_t i = 0; i < (uint16_t)exp_max_loop_count; ++i) {
            uint32_t off = (uint32_t)i * elementsPerRepeat;
            MaskReg preg_b32 = CreatePredicate<float>(remCount);
            ComputeF32OcpExpAndScaling(
                ctx, vb32_shared_exp, vb32_scaling, vb32_max, preg_b32, (__ubuf__ int32_t*)maxPtr, off);
            vsts((vector_s32&)vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), off / 4, PK4_B32, preg_b32);
            vsts((vector_s32&)vb32_scaling, ((__ubuf__ int32_t*)scalingPtr), off, distValue, preg_b32);
        }
    }
}

// NV MX scale context for FP32: shared_exp = ceil(log2(max_abs * descaleMultiplier)) + bias,
// reciprocal scale = 2^(254 - shared_exp). Call InitF32NvQuantCtx() before use.
template <typename NvFormatSpec>
struct F32NvQuantCtx {
    vector_s32 vb32_exp_mask, vb32_mantissa_mask, vb32_exp_max, vb32_exp_nan;
    vector_s32 vb32_special_scale, vb32_min_rcp;
    vector_bool preg_exp_ff, preg_inf, preg_nan;
    vector_bool preg_round_normal, preg_round_subnormal, preg_round_up;
    vector_bool preg_exp_gt_zero, preg_exp_lt_max, preg_exp_eq_zero;
    vector_bool preg_mant_gt_zero, preg_mant_eq_zero, preg_mant_gt_half_subnormal;
    static constexpr float descaleMultiplier = NvFormatSpec::descaleMultiplier;
    static constexpr int shr = 23;
};

template <typename NvFormatSpec>
PTO_INTERNAL void InitF32NvQuantCtx(F32NvQuantCtx<NvFormatSpec>& ctx)
{
    vbr(ctx.vb32_exp_mask, 0x7F800000);
    vbr(ctx.vb32_mantissa_mask, 0x007FFFFF);
    vbr(ctx.vb32_exp_nan, 0xFF);
    vbr(ctx.vb32_exp_max, 0xFE);
    vbr(ctx.vb32_special_scale, NvFormatSpec::f32SpecialScaleBits);
    vbr(ctx.vb32_min_rcp, 0x00400000);
}

template <typename NvQuantCtx>
PTO_INTERNAL void RoundUpNvSharedExponent(
    NvQuantCtx& ctx, vector_s32& sharedExp, vector_s32& exponent, vector_s32& mantissa, MaskReg& preg)
{
    vector_s32 incrementedExp;
    sharedExp = exponent;
    vadds(incrementedExp, sharedExp, 1, preg, MODE_ZEROING);
    vcmps_ne(ctx.preg_mant_gt_zero, mantissa, 0, preg);
    vcmps_gt(ctx.preg_exp_gt_zero, exponent, 0, preg);
    vcmps_lt(ctx.preg_exp_lt_max, exponent, 0xFE, preg);
    vcmps_eq(ctx.preg_exp_eq_zero, exponent, 0, preg);
    pand(ctx.preg_round_normal, ctx.preg_mant_gt_zero, ctx.preg_exp_gt_zero, preg);
    pand(ctx.preg_round_normal, ctx.preg_round_normal, ctx.preg_exp_lt_max, preg);
    vcmps_gt(ctx.preg_mant_gt_half_subnormal, mantissa, 0x00400000, preg);
    pand(ctx.preg_round_subnormal, ctx.preg_mant_gt_half_subnormal, ctx.preg_exp_eq_zero, preg);
    por(ctx.preg_round_up, ctx.preg_round_normal, ctx.preg_round_subnormal, preg);
    vsel(sharedExp, incrementedExp, sharedExp, ctx.preg_round_up);
}

// Compute NV exponent and scaling from one VL of max data, using a pre-initialised ctx.
// Outputs: vb32_shared_exp and vb32_scaling in f32 registers (caller handles store).
template <typename NvFormatSpec>
PTO_INTERNAL void ComputeF32NvExpAndScaling(
    F32NvQuantCtx<NvFormatSpec>& ctx, vector_s32& vb32_shared_exp, vector_s32& vb32_scaling, vector_f32& vb32_max,
    MaskReg& preg_b32, __ubuf__ int32_t* maxPtrRaw, uint32_t loadOff)
{
    vector_s32 vb32_exponent, vb32_mantissa;
    vlds((vector_s32&)vb32_max, maxPtrRaw, loadOff, NORM);
    vmuls(vb32_max, vb32_max, ctx.descaleMultiplier, preg_b32, MODE_ZEROING);
    vand(vb32_exponent, (vector_s32&)vb32_max, ctx.vb32_exp_mask, preg_b32, MODE_ZEROING);
    vand(vb32_mantissa, (vector_s32&)vb32_max, ctx.vb32_mantissa_mask, preg_b32, MODE_ZEROING);
    vshrs(vb32_exponent, vb32_exponent, ctx.shr, preg_b32, MODE_ZEROING);
    RoundUpNvSharedExponent(ctx, vb32_shared_exp, vb32_exponent, vb32_mantissa, preg_b32);
    vsub(vb32_scaling, ctx.vb32_exp_max, vb32_shared_exp, preg_b32);
    vshls((vector_u32&)vb32_scaling, (vector_u32&)vb32_scaling, ctx.shr, preg_b32, MODE_ZEROING);
    vcmps_eq(ctx.preg_exp_ff, vb32_exponent, 0xFF, preg_b32);
    pnot(ctx.preg_mant_eq_zero, ctx.preg_mant_gt_zero, preg_b32);
    pand(ctx.preg_inf, ctx.preg_exp_ff, ctx.preg_mant_eq_zero, preg_b32);
    pand(ctx.preg_nan, ctx.preg_exp_ff, ctx.preg_mant_gt_zero, preg_b32);
    vsel(vb32_scaling, ctx.vb32_min_rcp, vb32_scaling, ctx.preg_inf);
    vsel(vb32_shared_exp, ctx.vb32_exp_max, vb32_shared_exp, ctx.preg_inf);
    vsel(vb32_scaling, ctx.vb32_special_scale, vb32_scaling, ctx.preg_nan);
    vsel(vb32_shared_exp, ctx.vb32_exp_nan, vb32_shared_exp, ctx.preg_nan);
}

// VL-level NV f32 exponent+scaling extraction: creates ctx, computes, stores.
template <typename NvFormatSpec>
PTO_INTERNAL void ExtractF32NvExponentAndScalingCore(
    __ubuf__ float* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ float* scalingPtr, uint32_t off, uint32_t elemCount)
{
    static constexpr auto distValue =
        std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<float, DistVST::DIST_NORM>())>();
    F32NvQuantCtx<NvFormatSpec> ctx;
    InitF32NvQuantCtx(ctx);
    uint32_t preg_cols_b32 = elemCount;
    uint32_t preg_cols_b8 = elemCount * 4;
    MaskReg preg_b32 = CreatePredicate<float>(preg_cols_b32);
    MaskReg preg_b8 = CreatePredicate<uint8_t>(preg_cols_b8);
    vector_f32 vb32_max;
    vector_s32 vb32_shared_exp, vb32_scaling;
    ComputeF32NvExpAndScaling<NvFormatSpec>(
        ctx, vb32_shared_exp, vb32_scaling, vb32_max, preg_b32, (__ubuf__ int32_t*)maxPtr, off);
    vsts((vector_s32&)vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), off / 4, PK4_B32, preg_b8);
    vsts((vector_s32&)vb32_scaling, ((__ubuf__ int32_t*)scalingPtr), off, distValue, preg_b32);
}

template <typename NvFormatSpec, bool unroll = false>
PTO_INTERNAL void ExtractNVExponentAndScalingF32(
    __ubuf__ float* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ float* scalingPtr, unsigned exp_max_loop_count,
    unsigned total_elements_count, unsigned elementsPerRepeat)
{
    static constexpr auto distValue =
        std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<float, DistVST::DIST_NORM>())>();
    F32NvQuantCtx<NvFormatSpec> ctx;
    InitF32NvQuantCtx(ctx);
    vector_f32 vb32_max;
    vector_s32 vb32_shared_exp, vb32_scaling;
    if constexpr (!unroll) {
        uint32_t remCount = total_elements_count;
        for (uint16_t i = 0; i < (uint16_t)exp_max_loop_count; ++i) {
            uint32_t off = (uint32_t)i * elementsPerRepeat;
            vector_bool preg_b32 = CreatePredicate<float>(remCount);
            ComputeF32NvExpAndScaling<NvFormatSpec>(
                ctx, vb32_shared_exp, vb32_scaling, vb32_max, preg_b32, (__ubuf__ int32_t*)maxPtr, off);
            vsts((vector_s32&)vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), off / 4, PK4_B32, preg_b32);
            vsts(vb32_scaling, ((__ubuf__ int32_t*)scalingPtr), off, distValue, preg_b32);
        }
        return;
    }
    MaskReg preg_all = pset_b32(PAT_ALL);
    uint16_t completeLoops = static_cast<uint16_t>(total_elements_count / elementsPerRepeat);
    uint16_t tailLoops = static_cast<uint16_t>(exp_max_loop_count - completeLoops);
    for (uint16_t i = 0; i < completeLoops; ++i) {
        ComputeF32NvExpAndScaling<NvFormatSpec>(
            ctx, vb32_shared_exp, vb32_scaling, vb32_max, preg_all, (__ubuf__ int32_t*)maxPtr, i * elementsPerRepeat);
        vsts((vector_s32&)vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), i * elementsPerRepeat / 4, PK4_B32, preg_all);
        StoreScalingFull(scalingPtr, vb32_scaling, i, elementsPerRepeat, preg_all);
    }
    uint32_t total_count = total_elements_count - (uint32_t)completeLoops * elementsPerRepeat;
    uint32_t scaling_rem = total_count * 2u;
    for (uint16_t t = 0; t < tailLoops; ++t) {
        uint16_t i = static_cast<uint16_t>(completeLoops + t);
        vector_bool preg_b32 = CreatePredicate<float>(total_count);
        ComputeF32NvExpAndScaling<NvFormatSpec>(
            ctx, vb32_shared_exp, vb32_scaling, vb32_max, preg_b32, (__ubuf__ int32_t*)maxPtr, i * elementsPerRepeat);
        vsts((vector_s32&)vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), i * elementsPerRepeat / 4, PK4_B32, preg_b32);
        StoreScalingUnrolled(scalingPtr, vb32_scaling, i, elementsPerRepeat, scaling_rem);
    }
}

template <bool unroll = false>
PTO_INTERNAL void ExtractB8ExponentAndScalingNV(
    __ubuf__ float* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ float* scalingPtr, unsigned exp_max_loop_count,
    unsigned total_elements_count, unsigned elementsPerRepeat)
{
    ExtractNVExponentAndScalingF32<NvMxFp8E4M3Spec, unroll>(
        maxPtr, expPtr, scalingPtr, exp_max_loop_count, total_elements_count, elementsPerRepeat);
}

// B16 (BF16/FP16) -> FP8/FP4 shared-exponent + BF16 reciprocal scaling for MXFP8/MXFP4.
// Standalone VL-level entry: creates ctx, inits, and calls compute.
template <typename T, typename OcpFormatSpec>
PTO_INTERNAL void ExtractMxOcpExponentAndScalingVL(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, uint32_t off, uint32_t rem)
{
    B16OcpQuantCtx<OcpFormatSpec> ctx;
    InitB16OcpQuantCtx(ctx);
    ComputeB16OcpExpAndScaling<OcpFormatSpec, T>(ctx, maxPtr, expPtr, scalingPtr, off, rem);
}

template <typename T, typename OcpFormatSpec, bool ConvertFp16Max = std::is_same<T, half>::value>
PTO_INTERNAL void ExtractMxOcpExponentAndScaling(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, unsigned exp_max_loop_count,
    unsigned total_elements_count)
{
    constexpr uint32_t elementsPerVL = CCE_VL / sizeof(T);
    B16OcpQuantCtx<OcpFormatSpec> ctx;
    InitB16OcpQuantCtx(ctx);
    uint16_t completeLoops = static_cast<uint16_t>(total_elements_count / elementsPerVL);
    MaskReg preg_all = pset_b16(PAT_ALL);
    __ubuf__ uint16_t* scalingPtr_u16 = (__ubuf__ uint16_t*)scalingPtr;
    for (uint16_t i = 0; i < completeLoops; ++i) {
        uint32_t off = (uint32_t)i * elementsPerVL;
        RegTensor<uint16_t> vu16_shared_exp, vu16_recip_scale;
        ComputeB16OcpExpAndScalingRegsWithMask<OcpFormatSpec, T, ConvertFp16Max>(
            ctx, maxPtr, off, preg_all, vu16_shared_exp, vu16_recip_scale);
        vsts(vu16_shared_exp, (__ubuf__ uint16_t*)expPtr, off / sizeof(T), PK_B16, preg_all);
        vsts(vu16_recip_scale, scalingPtr_u16, off, NORM_B16, preg_all);
    }
    uint16_t tailLoops = static_cast<uint16_t>(exp_max_loop_count - completeLoops);
    uint32_t rem = total_elements_count - (uint32_t)completeLoops * elementsPerVL;
    for (uint16_t t = 0; t < tailLoops; ++t) {
        uint32_t off = (uint32_t)(completeLoops + t) * elementsPerVL;
        ComputeB16OcpExpAndScaling<OcpFormatSpec, T, ConvertFp16Max>(ctx, maxPtr, expPtr, scalingPtr, off, rem);
    }
}

// Forward declarations needed by the VL-level dispatcher before their definitions.
template <typename NvFormatSpec>
PTO_INTERNAL void ExtractF32NvExponentAndScalingCore(
    __ubuf__ float* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ float* scalingPtr, uint32_t off, uint32_t rem);

template <typename NvFormatSpec, typename T>
PTO_INTERNAL void ExtractB16NvExponentAndScalingCore(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, uint32_t off, uint32_t rem);

// Unified VL-level exponent+scaling extraction, dispatched by algorithm tag.
// Alg selects the (quant_type, scale_alg) pair; T is the source type (checked by callers).
// Creates the appropriate ctx, inits it, and calls the matching compute function.
template <typename Alg, typename T>
PTO_INTERNAL void ExtractB8ExponentAndScalingVL(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, uint32_t off, uint32_t rem)
{
    if constexpr (std::is_same<Alg, OcpF8E4M3Alg>::value) {
        if constexpr (std::is_same<T, float>::value) {
            ExtractF32OcpExponentAndScalingCore(maxPtr, expPtr, scalingPtr, off, rem);
        } else {
            ExtractMxOcpExponentAndScalingVL<T, OcpMxFp8E4M3Spec>(maxPtr, expPtr, scalingPtr, off, rem);
        }
    } else if constexpr (std::is_same<Alg, OcpF4E2M1Alg>::value) {
        ExtractMxOcpExponentAndScalingVL<T, OcpMxFp4E2M1Spec>(maxPtr, expPtr, scalingPtr, off, rem);
    } else if constexpr (std::is_same<Alg, NvF8E4M3Alg>::value) {
        if constexpr (std::is_same<T, float>::value) {
            ExtractF32NvExponentAndScalingCore<NvMxFp8E4M3Spec>(maxPtr, expPtr, scalingPtr, off, rem);
        } else {
            ExtractB16NvExponentAndScalingCore<NvMxFp8E4M3Spec, T>(maxPtr, expPtr, scalingPtr, off, rem);
        }
    } else if constexpr (std::is_same<Alg, NvF4E2M1Alg>::value) {
        ExtractB16NvExponentAndScalingCore<NvMxFp4E2M1Spec, T>(maxPtr, expPtr, scalingPtr, off, rem);
    }
}

template <typename T>
PTO_INTERNAL void ExtractB8ExponentAndScaling(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, unsigned exp_max_loop_count,
    unsigned total_elements_count)
{
    ExtractMxOcpExponentAndScaling<T, OcpMxFp8E4M3Spec>(
        maxPtr, expPtr, scalingPtr, exp_max_loop_count, total_elements_count);
}
// NV MX scale context for B16: shared_exp = ceil(log2(max_abs * descaleMultiplier)),
// BF16 reciprocal scale = (0xFE - shared_exp) << 7. Call InitB16NvQuantCtx() before use.
template <typename NvFormatSpec>
struct B16NvQuantCtx {
    vector_s32 vb32_exp_mask, vb32_mantissa_mask, vb32_exp_max, vb32_exp_nan;
    vector_s32 vb32_special_scale, vb32_min_rcp;
    static constexpr float descaleMultiplier = NvFormatSpec::descaleMultiplier;
    static constexpr int f32ExpShift = 23;
    static constexpr int b16ExpShift = 7;
};

struct B16NvPredicateScratch {
    vector_bool preg0, preg1;
};

template <typename NvFormatSpec>
PTO_INTERNAL void InitB16NvQuantCtx(B16NvQuantCtx<NvFormatSpec>& ctx)
{
    vbr(ctx.vb32_exp_mask, 0x7F800000);
    vbr(ctx.vb32_mantissa_mask, 0x007FFFFF);
    vbr(ctx.vb32_exp_nan, 0xFF);
    vbr(ctx.vb32_exp_max, 0xFE);
    vbr(ctx.vb32_special_scale, NvFormatSpec::b16SpecialScaleBits);
    vbr(ctx.vb32_min_rcp, 0x0040);
}

PTO_INTERNAL void RoundUpB16NvSharedExponent(
    vector_s32& sharedExp, vector_s32& exponent, vector_s32& mantissa, vector_s32& scaledBits, MaskReg& preg,
    B16NvPredicateScratch& scratch)
{
    vector_s32 incrementedExp;
    sharedExp = exponent;
    vadds(incrementedExp, sharedExp, 1, preg, MODE_ZEROING);
    vcmps_ne(scratch.preg0, mantissa, 0, preg);
    vcmps_gt(scratch.preg1, scaledBits, 0x00400000, preg);
    pand(scratch.preg0, scratch.preg0, scratch.preg1, preg);
    vcmps_lt(scratch.preg1, scaledBits, 0x7F000000, preg);
    pand(scratch.preg0, scratch.preg0, scratch.preg1, preg);
    vsel(sharedExp, incrementedExp, sharedExp, scratch.preg0);
}

// Compute NV exponent and scaling from one VL of b16 max data, using a pre-initialised ctx.
// Loads b16 (UNPK_B16), upcasts to f32, applies descale, computes shared_exp with
// ceiling rounding, then stores exp (PK4_B32) and scaling (PK_B32, lower 16 bits).
template <typename NvFormatSpec, typename T>
PTO_INTERNAL void ComputeB16NvExpAndScalingRegsWithMask(
    B16NvQuantCtx<NvFormatSpec>& ctx, __ubuf__ T* maxPtr, uint32_t off, MaskReg& preg_b16, MaskReg& preg_b32,
    vector_s32& vb32_shared_exp, vector_s32& vb32_bf16_scale_bits, B16NvPredicateScratch& scratch)
{
    RegTensor<T> vb16_max;
    vector_f32 vb32_max;
    vector_s32 vb32_exponent, vb32_mantissa;
    vlds(vb16_max, maxPtr, off, UNPK_B16);
    vcvt(vb32_max, vb16_max, preg_b16, PART_EVEN);
    vmuls(vb32_max, vb32_max, ctx.descaleMultiplier, preg_b32, MODE_ZEROING);
    vand(vb32_exponent, (vector_s32&)vb32_max, ctx.vb32_exp_mask, preg_b32, MODE_ZEROING);
    vand(vb32_mantissa, (vector_s32&)vb32_max, ctx.vb32_mantissa_mask, preg_b32, MODE_ZEROING);
    vshrs(vb32_exponent, vb32_exponent, ctx.f32ExpShift, preg_b32, MODE_ZEROING);
    RoundUpB16NvSharedExponent(vb32_shared_exp, vb32_exponent, vb32_mantissa, (vector_s32&)vb32_max, preg_b32, scratch);
    vsub(vb32_bf16_scale_bits, ctx.vb32_exp_max, vb32_shared_exp, preg_b32);
    vshls(
        (vector_u32&)vb32_bf16_scale_bits, (vector_u32&)vb32_bf16_scale_bits, ctx.b16ExpShift, preg_b32, MODE_ZEROING);
    vcmps_eq(scratch.preg0, (vector_s32&)vb32_max, 0x7F800000, preg_b32);
    vsel(vb32_bf16_scale_bits, ctx.vb32_min_rcp, vb32_bf16_scale_bits, scratch.preg0);
    vsel(vb32_shared_exp, ctx.vb32_exp_max, vb32_shared_exp, scratch.preg0);
    vcmps_gt(scratch.preg0, (vector_s32&)vb32_max, 0x7F800000, preg_b32);
    vsel(vb32_bf16_scale_bits, ctx.vb32_special_scale, vb32_bf16_scale_bits, scratch.preg0);
    vsel(vb32_shared_exp, ctx.vb32_exp_nan, vb32_shared_exp, scratch.preg0);
}

template <typename NvFormatSpec, typename T>
PTO_INTERNAL void ComputeB16NvExpAndScalingRegs(
    B16NvQuantCtx<NvFormatSpec>& ctx, __ubuf__ T* maxPtr, uint32_t off, uint32_t rem, vector_s32& vb32_shared_exp,
    vector_s32& vb32_bf16_scale_bits, MaskReg& preg_b32, B16NvPredicateScratch& scratch)
{
    uint32_t chunkCountB16 = rem * 2;
    uint32_t chunkCountB32 = rem;
    MaskReg preg_b16 = CreatePredicate<T>(chunkCountB16);
    preg_b32 = CreatePredicate<float>(chunkCountB32);
    ComputeB16NvExpAndScalingRegsWithMask<NvFormatSpec, T>(
        ctx, maxPtr, off, preg_b16, preg_b32, vb32_shared_exp, vb32_bf16_scale_bits, scratch);
}

template <typename NvFormatSpec, typename T>
PTO_INTERNAL void ComputeB16NvExpAndScaling(
    B16NvQuantCtx<NvFormatSpec>& ctx, __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr,
    uint32_t off, uint32_t rem)
{
    vector_s32 vb32_shared_exp, vb32_bf16_scale_bits;
    MaskReg preg_b32;
    B16NvPredicateScratch scratch;
    ComputeB16NvExpAndScalingRegs<NvFormatSpec, T>(
        ctx, maxPtr, off, rem, vb32_shared_exp, vb32_bf16_scale_bits, preg_b32, scratch);
    vsts(vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), off / 4, PK4_B32, preg_b32);
    vsts((vector_u16&)vb32_bf16_scale_bits, (__ubuf__ uint16_t*)scalingPtr, off, PK_B32, preg_b32);
}

// VL-level NV b16 exponent+scaling extraction: creates ctx, computes, stores.
template <typename NvFormatSpec, typename T>
PTO_INTERNAL void ExtractB16NvExponentAndScalingCore(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, uint32_t off, uint32_t rem)
{
    B16NvQuantCtx<NvFormatSpec> ctx;
    InitB16NvQuantCtx(ctx);
    ComputeB16NvExpAndScaling<NvFormatSpec, T>(ctx, maxPtr, expPtr, scalingPtr, off, rem);
}

template <typename T, typename NvFormatSpec>
PTO_INTERNAL void ExtractNVExponentAndScalingB16(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, unsigned total_elements_count)
{
    B16NvQuantCtx<NvFormatSpec> ctx;
    InitB16NvQuantCtx(ctx);
    constexpr uint32_t elementsPerChunk = CCE_VL / sizeof(float);
    uint16_t completeChunks = static_cast<uint16_t>(total_elements_count / elementsPerChunk);
    uint16_t loopCount = CeilDivision(total_elements_count, elementsPerChunk);
    MaskReg preg_b16_all = pset_b16(PAT_ALL);
    MaskReg preg_b32_all = pset_b32(PAT_ALL);
    B16NvPredicateScratch scratch;
    for (uint16_t i = 0; i < completeChunks; ++i) {
        uint32_t off = (uint32_t)i * elementsPerChunk;
        vector_s32 vb32_shared_exp, vb32_bf16_scale_bits;
        ComputeB16NvExpAndScalingRegsWithMask<NvFormatSpec, T>(
            ctx, maxPtr, off, preg_b16_all, preg_b32_all, vb32_shared_exp, vb32_bf16_scale_bits, scratch);
        vsts(vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), off / 4, PK4_B32, preg_b32_all);
        vsts((vector_u16&)vb32_bf16_scale_bits, (__ubuf__ uint16_t*)scalingPtr, off, PK_B32, preg_b32_all);
    }
    uint16_t tailChunks = static_cast<uint16_t>(loopCount - completeChunks);
    uint32_t tailOff = (uint32_t)completeChunks * elementsPerChunk;
    uint32_t tailRem = total_elements_count - tailOff;
    for (uint16_t t = 0; t < tailChunks; ++t) {
        ComputeB16NvExpAndScaling<NvFormatSpec, T>(ctx, maxPtr, expPtr, scalingPtr, tailOff, tailRem);
    }
}

template <typename T>
PTO_INTERNAL void ExtractB8ExponentAndScalingNV(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, unsigned /*exp_max_loop_count*/,
    unsigned total_elements_count)
{
    ExtractNVExponentAndScalingB16<T, NvMxFp8E4M3Spec>(maxPtr, expPtr, scalingPtr, total_elements_count);
}

template <typename T>
PTO_INTERNAL void ExtractE2M1ExponentAndScaling(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, unsigned exp_max_loop_count,
    unsigned total_elements_count)
{
    ExtractMxOcpExponentAndScaling<T, OcpMxFp4E2M1Spec>(
        maxPtr, expPtr, scalingPtr, exp_max_loop_count, total_elements_count);
}

template <typename T>
PTO_INTERNAL void ExtractE2M1ExponentAndScalingNV(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, unsigned /*exp_max_loop_count*/,
    unsigned total_elements_count)
{
    ExtractNVExponentAndScalingB16<T, NvMxFp4E2M1Spec>(maxPtr, expPtr, scalingPtr, total_elements_count);
}

template <typename T>
PTO_INTERNAL void StoreB16OcpExpAndScalingWithMask(
    B16OcpQuantCtx<OcpMxFp8E4M3Spec>& ctx, __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr,
    uint32_t off, MaskReg& preg)
{
    RegTensor<uint16_t> vu16_shared_exp, vu16_recip_scale;
    ComputeB16OcpExpAndScalingRegsWithMask<OcpMxFp8E4M3Spec, T>(
        ctx, maxPtr, off, preg, vu16_shared_exp, vu16_recip_scale);
    vsts(vu16_shared_exp, (__ubuf__ uint16_t*)expPtr, off / sizeof(T), PK_B16, preg);
    vsts(vu16_recip_scale, (__ubuf__ uint16_t*)scalingPtr, off, NORM_B16, preg);
}

// 2D OCP B16 exponent/scaling extraction for padded rows (validCols != srcCols).
// Callers gate on srcCols % 512 == 0 so per-row addresses stay 32 B aligned.
template <typename T>
PTO_INTERNAL void ExtractB8ExponentAndScaling_2D(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, unsigned validRows, unsigned validCols,
    unsigned srcCols)
{
    constexpr uint32_t elementsPerVL = CCE_VL / sizeof(T);
    B16OcpQuantCtx<OcpMxFp8E4M3Spec> ctx;
    InitB16OcpQuantCtx(ctx);
    uint32_t groupsPerRow = srcCols / 32u;
    uint32_t validGroupsPerRow = CeilDivision((uint32_t)validCols, 32u);
    if (groupsPerRow < 32u) {
        // srcCols == 512 -> groupsPerRow == 16; pair 2 rows (32 B exp) per store for 32 B alignment.
        uint16_t fullPairs = static_cast<uint16_t>(validRows / 2u);
        uint16_t oddRows = static_cast<uint16_t>(validRows & 1u);
        MaskReg pregPair = pset_b16(PAT_VL32);
        uint32_t tailCnt = validGroupsPerRow;
        MaskReg pregTail = CreatePredicate<T>(tailCnt);
        for (uint16_t p = 0; p < fullPairs; ++p) {
            uint32_t rowOff = (uint32_t)p * 32u;
            StoreB16OcpExpAndScalingWithMask<T>(
                ctx, maxPtr + rowOff, expPtr + rowOff, scalingPtr + rowOff, 0u, pregPair);
        }
        uint32_t lastOff = (uint32_t)fullPairs * 32u;
        for (uint16_t t = 0; t < oddRows; ++t) {
            StoreB16OcpExpAndScalingWithMask<T>(
                ctx, maxPtr + lastOff, expPtr + lastOff, scalingPtr + lastOff, 0u, pregTail);
        }
        return;
    }
    uint16_t fullVls = static_cast<uint16_t>(validGroupsPerRow / elementsPerVL);
    uint16_t tailVls = static_cast<uint16_t>(CeilDivision(validGroupsPerRow, elementsPerVL) - fullVls);
    uint32_t tailCnt = validGroupsPerRow - (uint32_t)fullVls * elementsPerVL;
    MaskReg pregAll = pset_b16(PAT_ALL);
    MaskReg pregTail = CreatePredicate<T>(tailCnt);
    for (uint16_t row = 0; row < (uint16_t)validRows; ++row) {
        uint32_t rowOff = (uint32_t)row * groupsPerRow;
        for (uint16_t v = 0; v < fullVls; ++v) {
            StoreB16OcpExpAndScalingWithMask<T>(
                ctx, maxPtr + rowOff, expPtr + rowOff, scalingPtr + rowOff, (uint32_t)v * elementsPerVL, pregAll);
        }
        for (uint16_t t = 0; t < tailVls; ++t) {
            StoreB16OcpExpAndScalingWithMask<T>(
                ctx, maxPtr + rowOff, expPtr + rowOff, scalingPtr + rowOff, (uint32_t)fullVls * elementsPerVL,
                pregTail);
        }
    }
}

// FP32 -> FP8
PTO_INTERNAL void CalcQuantizedFP8Values(
    __ubuf__ float* srcPtr, __ubuf__ float* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned vl_count,
    unsigned elementsPerRepeat, unsigned total_elements_count, MaskReg& preg_lower32, MaskReg& preg_upper32)
{
    vector_f32 vb32_scaling_0, vb32_scaling_1, vb32_in, vb32_out_1, vb32_out_2, vb32_out;
    vector_f8e4m3 vb8_out;
    uint32_t elem_count = total_elements_count;
    MaskReg preg_ALL = pset_b32(PAT_ALL);
    for (uint16_t i = 0; i < (uint16_t)vl_count; ++i) {
        MaskReg preg = CreatePredicate<float>(elem_count);
        vlds(vb32_scaling_0, scalingPtr, 2 * i, BRC_B32);
        vlds(vb32_scaling_1, scalingPtr + 1, 2 * i, BRC_B32);
        vlds(vb32_in, srcPtr, i * elementsPerRepeat, NORM);
        vmul(vb32_out_1, vb32_in, vb32_scaling_0, preg_lower32, MODE_ZEROING);
        vmul(vb32_out_2, vb32_in, vb32_scaling_1, preg_upper32, MODE_ZEROING);
        vor(vb32_out, vb32_out_1, vb32_out_2, preg_ALL);
        vcvt((vector_f8e4m3&)vb8_out, (vector_f32&)vb32_out, preg, ROUND_R, RS_ENABLE, PART_P0);
        vsts((vector_u8&)vb8_out, (__ubuf__ uint8_t*)dstPtr, i * elementsPerRepeat, PK4_B32, preg);
    }
}

PTO_INTERNAL void CalcQuantizedFP8Values_Unroll2(
    __ubuf__ float* srcPtr, __ubuf__ float* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned vl_count,
    unsigned elementsPerRepeat, unsigned total_elements_count)
{
    vector_f32 vb32_scaling, vb32_in_even, vb32_in_odd, vb32_out_1, vb32_out_2, vb32_out;
    vector_f8e4m3 vb8_out_P0, vb8_out_P1, vb8_out;
    uint32_t elem_count = total_elements_count;
    MaskReg preg_ALL = pset_b32(PAT_ALL);
    MaskReg preg_ALL_b8 = pset_b8(PAT_ALL);
    uint16_t loopLimit = static_cast<uint16_t>(vl_count / 2);
    for (uint16_t i = 0; i < loopLimit; ++i) {
        vlds(vb32_scaling, scalingPtr, 8 * i, E2B_B32);
        vlds(vb32_in_even, vb32_in_odd, srcPtr, 2 * i * elementsPerRepeat, DINTLV_B32);
        vmul(vb32_out_1, vb32_in_even, vb32_scaling, preg_ALL, MODE_ZEROING);
        vmul(vb32_out_2, vb32_in_odd, vb32_scaling, preg_ALL, MODE_ZEROING);
        vcvt((vector_f8e4m3&)vb8_out_P0, (vector_f32&)vb32_out_1, preg_ALL, ROUND_R, RS_ENABLE, PART_P0);
        vcvt((vector_f8e4m3&)vb8_out_P1, (vector_f32&)vb32_out_2, preg_ALL, ROUND_R, RS_ENABLE, PART_P1);
        vor(vb8_out, vb8_out_P0, vb8_out_P1, preg_ALL_b8);
        vsts((vector_u16&)vb8_out, (__ubuf__ uint16_t*)dstPtr, i * elementsPerRepeat, PK_B32, preg_ALL);
    }
}

// Extract OCP B16 exponents and split-doubled BF16 scales across scalingPtr (first half)
// and maxPtr (second half, behind read cursor). Requires numGroups % 256 == 0.
template <typename OcpFormatSpec>
PTO_INTERNAL void ExtractMxOcpExponentAndSplitDoubledScaling(
    __ubuf__ bfloat16_t* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ bfloat16_t* scalingPtr, uint32_t numGroups)
{
    constexpr uint32_t elementsPerVL = CCE_VL / sizeof(bfloat16_t); // 128
    uint16_t totalVls = static_cast<uint16_t>(numGroups / elementsPerVL);
    uint16_t halfVls = static_cast<uint16_t>(totalVls / 2u);
    B16OcpQuantCtx<OcpFormatSpec> ctx;
    InitB16OcpQuantCtx(ctx);
    MaskReg preg_all = pset_b16(PAT_ALL);
    // Peel i=0 so Loop 1 has trip count (halfVls - 1) != Loop 2's (halfVls), preventing
    // BiSheng's LoopFusion pass from fusing Loop 1 and Loop 2 across the WAR on maxPtr.
    {
        RegTensor<uint16_t> vu16_shared_exp, vu16_recip_scale;
        ComputeB16OcpExpAndScalingRegsWithMask<OcpFormatSpec, bfloat16_t, false>(
            ctx, maxPtr, 0u, preg_all, vu16_shared_exp, vu16_recip_scale);
        vsts(vu16_shared_exp, (__ubuf__ uint16_t*)expPtr, 0u, PK_B16, preg_all);
        vsts(vu16_recip_scale, vu16_recip_scale, (__ubuf__ uint16_t*)scalingPtr, 0u, INTLV_B16, preg_all);
    }
    uint16_t remFirstHalf = static_cast<uint16_t>(halfVls - 1u);
    for (uint16_t i = 0; i < remFirstHalf; ++i) {
        uint32_t idx = (uint32_t)i + 1u;
        uint32_t off = idx * elementsPerVL;
        RegTensor<uint16_t> vu16_shared_exp, vu16_recip_scale;
        ComputeB16OcpExpAndScalingRegsWithMask<OcpFormatSpec, bfloat16_t, false>(
            ctx, maxPtr, off, preg_all, vu16_shared_exp, vu16_recip_scale);
        vsts(vu16_shared_exp, (__ubuf__ uint16_t*)expPtr, off / sizeof(bfloat16_t), PK_B16, preg_all);
        vsts(
            vu16_recip_scale, vu16_recip_scale, (__ubuf__ uint16_t*)scalingPtr, idx * 2u * elementsPerVL, INTLV_B16,
            preg_all);
    }
    mem_bar(VLD_VST);
    for (uint16_t k = 0; k < halfVls; ++k) {
        uint32_t off = (uint32_t)(halfVls + k) * elementsPerVL;
        RegTensor<uint16_t> vu16_shared_exp, vu16_recip_scale;
        ComputeB16OcpExpAndScalingRegsWithMask<OcpFormatSpec, bfloat16_t, false>(
            ctx, maxPtr, off, preg_all, vu16_shared_exp, vu16_recip_scale);
        vsts(vu16_shared_exp, (__ubuf__ uint16_t*)expPtr, off / sizeof(bfloat16_t), PK_B16, preg_all);
        vsts(
            vu16_recip_scale, vu16_recip_scale, (__ubuf__ uint16_t*)maxPtr, (uint32_t)k * 2u * elementsPerVL, INTLV_B16,
            preg_all);
    }
}

// NV twin of ExtractMxOcpExponentAndSplitDoubledScaling: doubles each BF16 scale in
// register via vshls(16)+vor and writes one NORM_B32 per 64 groups across scalingPtr
// (first half) and maxPtr (second half). Requires numGroups % 128 == 0 (>= 128).
template <typename NvFormatSpec>
PTO_INTERNAL void ExtractMxNvExponentAndSplitDoubledScaling(
    __ubuf__ bfloat16_t* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ bfloat16_t* scalingPtr, uint32_t numGroups)
{
    constexpr uint32_t elementsPerChunk = CCE_VL / sizeof(float); // 64
    uint16_t totalChunks = static_cast<uint16_t>(numGroups / elementsPerChunk);
    uint16_t halfChunks = static_cast<uint16_t>(totalChunks / 2u);
    B16NvQuantCtx<NvFormatSpec> ctx;
    InitB16NvQuantCtx(ctx);
    MaskReg preg_b16_all = pset_b16(PAT_ALL);
    MaskReg preg_b32_all = pset_b32(PAT_ALL);
    B16NvPredicateScratch scratch;
    // Peel i=0 so Loop 1 has trip count (halfChunks - 1) != Loop 2's (halfChunks), preventing
    // BiSheng's LoopFusion pass from fusing Loop 1 and Loop 2 across the WAR on maxPtr.
    {
        vector_s32 vb32_shared_exp, vb32_bf16_scale_bits;
        vector_u32 vu32_hi, vu32_dup;
        ComputeB16NvExpAndScalingRegsWithMask<NvFormatSpec, bfloat16_t>(
            ctx, maxPtr, 0u, preg_b16_all, preg_b32_all, vb32_shared_exp, vb32_bf16_scale_bits, scratch);
        vshls(vu32_hi, (vector_u32&)vb32_bf16_scale_bits, 16, preg_b32_all, MODE_ZEROING);
        vor(vu32_dup, (vector_u32&)vb32_bf16_scale_bits, vu32_hi, preg_b32_all, MODE_ZEROING);
        vsts(vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), 0u, PK4_B32, preg_b32_all);
        vsts((vector_bf16&)vu32_dup, scalingPtr, 0u, NORM_B16, preg_b16_all);
    }
    uint16_t remFirstHalf = static_cast<uint16_t>(halfChunks - 1u);
    for (uint16_t i = 0; i < remFirstHalf; ++i) {
        uint32_t idx = (uint32_t)i + 1u;
        uint32_t off = idx * elementsPerChunk;
        vector_s32 vb32_shared_exp, vb32_bf16_scale_bits;
        vector_u32 vu32_hi, vu32_dup;
        ComputeB16NvExpAndScalingRegsWithMask<NvFormatSpec, bfloat16_t>(
            ctx, maxPtr, off, preg_b16_all, preg_b32_all, vb32_shared_exp, vb32_bf16_scale_bits, scratch);
        vshls(vu32_hi, (vector_u32&)vb32_bf16_scale_bits, 16, preg_b32_all, MODE_ZEROING);
        vor(vu32_dup, (vector_u32&)vb32_bf16_scale_bits, vu32_hi, preg_b32_all, MODE_ZEROING);
        vsts(vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), off / 4, PK4_B32, preg_b32_all);
        vsts((vector_bf16&)vu32_dup, scalingPtr, idx * 2u * elementsPerChunk, NORM_B16, preg_b16_all);
    }
    mem_bar(VLD_VST);
    for (uint16_t k = 0; k < halfChunks; ++k) {
        uint32_t off = (uint32_t)(halfChunks + k) * elementsPerChunk;
        vector_s32 vb32_shared_exp, vb32_bf16_scale_bits;
        vector_u32 vu32_hi, vu32_dup;
        ComputeB16NvExpAndScalingRegsWithMask<NvFormatSpec, bfloat16_t>(
            ctx, maxPtr, off, preg_b16_all, preg_b32_all, vb32_shared_exp, vb32_bf16_scale_bits, scratch);
        vshls(vu32_hi, (vector_u32&)vb32_bf16_scale_bits, 16, preg_b32_all, MODE_ZEROING);
        vor(vu32_dup, (vector_u32&)vb32_bf16_scale_bits, vu32_hi, preg_b32_all, MODE_ZEROING);
        vsts(vb32_shared_exp, ((__ubuf__ int32_t*)expPtr), off / 4, PK4_B32, preg_b32_all);
        vsts((vector_bf16&)vu32_dup, maxPtr, (uint32_t)k * 2u * elementsPerChunk, NORM_B16, preg_b16_all);
    }
}

// 12-ALU-op PK_B32 pair leaf for contiguous BF16 -> MXFP8 windows reading doubled scales
// (2 copies per group -> 32 lanes per scale via E2B_B16). Saves 1 vor + dependency tree
// vs DINTLV_B16 + P0..P3 + 3 vor + NORM_B8.
PTO_INTERNAL void CalcQuantizedFP8Values_Bf16_PairLeafRange(
    __ubuf__ bfloat16_t* srcPtr, __ubuf__ bfloat16_t* dupScalePtr, __ubuf__ uint8_t* dstPtr, uint16_t numWindows)
{
    constexpr uint32_t kElemsPerVL = CCE_VL / sizeof(bfloat16_t); // 128
    constexpr uint32_t kElemsPerWin = 2 * kElemsPerVL;            // 256
    constexpr uint32_t kDupScalesPerWin = 16;                     // 8 groups * 2
    MaskReg preg_b16 = pset_b16(PAT_ALL);
    MaskReg preg_b32 = pset_b32(PAT_ALL);
    MaskReg preg_b8 = pset_b8(PAT_ALL);
    for (uint16_t i = 0; i < numWindows; ++i) {
        vector_bf16 v_in_0, v_in_1, v_scale_lo, v_scale_hi;
        vlds(v_in_0, srcPtr, (uint32_t)i * kElemsPerWin, NORM);
        vlds(v_in_1, srcPtr, (uint32_t)i * kElemsPerWin + kElemsPerVL, NORM);
        vlds((vector_u16&)v_scale_lo, (__ubuf__ uint16_t*)dupScalePtr, (uint32_t)i * kDupScalesPerWin, E2B_B16);
        vlds((vector_u16&)v_scale_hi, (__ubuf__ uint16_t*)dupScalePtr, (uint32_t)i * kDupScalesPerWin + 8u, E2B_B16);
        vmul(v_in_0, v_in_0, v_scale_lo, preg_b16, MODE_ZEROING);
        vmul(v_in_1, v_in_1, v_scale_hi, preg_b16, MODE_ZEROING);

        vector_f32 vb32_cvt_1, vb32_cvt_2, vb32_cvt_3, vb32_cvt_4;
        vcvt(vb32_cvt_1, v_in_0, preg_b16, PART_EVEN, MODE_ZEROING);
        vcvt(vb32_cvt_2, v_in_0, preg_b16, PART_ODD, MODE_ZEROING);
        vcvt(vb32_cvt_3, v_in_1, preg_b16, PART_EVEN, MODE_ZEROING);
        vcvt(vb32_cvt_4, v_in_1, preg_b16, PART_ODD, MODE_ZEROING);

        vector_f8e4m3 v8_a0, v8_a1, v8_b0, v8_b1, v8_da, v8_db;
        vcvt(v8_a0, vb32_cvt_1, preg_b32, ROUND_R, RS_ENABLE, PART_P0, MODE_ZEROING);
        vcvt(v8_a1, vb32_cvt_2, preg_b32, ROUND_R, RS_ENABLE, PART_P1, MODE_ZEROING);
        vor((vector_u8&)v8_da, (vector_u8&)v8_a0, (vector_u8&)v8_a1, preg_b8, MODE_ZEROING);
        vcvt(v8_b0, vb32_cvt_3, preg_b32, ROUND_R, RS_ENABLE, PART_P0, MODE_ZEROING);
        vcvt(v8_b1, vb32_cvt_4, preg_b32, ROUND_R, RS_ENABLE, PART_P1, MODE_ZEROING);
        vor((vector_u8&)v8_db, (vector_u8&)v8_b0, (vector_u8&)v8_b1, preg_b8, MODE_ZEROING);

        vsts((vector_u16&)v8_da, (__ubuf__ uint16_t*)(dstPtr + (uint32_t)i * kElemsPerWin), 0, PK_B32, preg_b32);
        vsts(
            (vector_u16&)v8_db, (__ubuf__ uint16_t*)(dstPtr + (uint32_t)i * kElemsPerWin + kElemsPerVL), 0, PK_B32,
            preg_b32);
    }
}

PTO_INTERNAL void QuantizeFp32ScaleBlockToFp8(
    __ubuf__ float* srcPtr, __ubuf__ float* scalingPtr, __ubuf__ uint8_t* dstPtr, uint32_t blockIdx,
    uint16_t pairsInBlock, unsigned elementsPerRepeat, vector_u32& vBaseIdx, MaskReg& pregAll, MaskReg& pregAllB8)
{
    vector_f32 v_scales;
    vlds(v_scales, scalingPtr, blockIdx * 64u, NORM);
    vector_u32 v_idx = vBaseIdx;
    for (uint16_t p = 0; p < pairsInBlock; ++p) {
        uint32_t pairIdx = blockIdx * 16u + p;
        vector_f32 v_s, v_in_even, v_in_odd, v_out_0, v_out_1;
        vector_f8e4m3 vb8_p0, vb8_p1, vb8_out;
        vselr((vector_u32&)v_s, (vector_u32&)v_scales, v_idx);
        vlds(v_in_even, v_in_odd, srcPtr, pairIdx * 2 * elementsPerRepeat, DINTLV_B32);
        vmul(v_out_0, v_in_even, v_s, pregAll, MODE_ZEROING);
        vmul(v_out_1, v_in_odd, v_s, pregAll, MODE_ZEROING);
        vcvt(vb8_p0, v_out_0, pregAll, ROUND_R, RS_ENABLE, PART_P0);
        vcvt(vb8_p1, v_out_1, pregAll, ROUND_R, RS_ENABLE, PART_P1);
        vor((vector_u8&)vb8_out, (vector_u8&)vb8_p0, (vector_u8&)vb8_p1, pregAllB8, MODE_ZEROING);
        vsts((vector_u16&)vb8_out, (__ubuf__ uint16_t*)dstPtr, pairIdx * elementsPerRepeat, PK_B32, pregAll);
        vadds((vector_s32&)v_idx, (vector_s32&)v_idx, 4, pregAll, MODE_ZEROING);
    }
}

// Compact-scale FP32 -> FP8 quantizer: broadcasts 64 group scales across 16 pairs via vselr
// and quantizes with DINTLV_B32 + PK_B32, handling any trailing VL via CalcQuantizedFP8Values.
PTO_INTERNAL void CalcQuantizedFP8Values_CompactScale(
    __ubuf__ float* srcPtr, __ubuf__ float* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned /*vl_count*/,
    unsigned elementsPerRepeat, unsigned total_elements_count, MaskReg& preg_lower32, MaskReg& preg_upper32)
{
    uint32_t completePairs = total_elements_count / (2 * elementsPerRepeat);
    if (completePairs > 0) {
        MaskReg preg_all = pset_b32(PAT_ALL);
        MaskReg preg_all_b8 = pset_b8(PAT_ALL);
        vector_u32 v_base_idx;
        vci((vector_s32&)v_base_idx, (int32_t)0, INC_ORDER);
        vshrs(v_base_idx, v_base_idx, 4, preg_all, MODE_ZEROING);

        uint16_t fullBlocks = static_cast<uint16_t>(completePairs / 16u);
        for (uint16_t b = 0; b < fullBlocks; ++b) {
            QuantizeFp32ScaleBlockToFp8(
                srcPtr, scalingPtr, dstPtr, b, 16u, elementsPerRepeat, v_base_idx, preg_all, preg_all_b8);
        }
        uint16_t remPairs = static_cast<uint16_t>(completePairs - (uint32_t)fullBlocks * 16u);
        if (remPairs > 0) {
            QuantizeFp32ScaleBlockToFp8(
                srcPtr, scalingPtr, dstPtr, fullBlocks, remPairs, elementsPerRepeat, v_base_idx, preg_all, preg_all_b8);
        }
    }
    uint32_t doneElems = completePairs * 2 * elementsPerRepeat;
    if (doneElems < total_elements_count) {
        uint32_t remElems = total_elements_count - doneElems;
        uint32_t remVls = CeilDivision(remElems, elementsPerRepeat);
        CalcQuantizedFP8Values(
            srcPtr + doneElems, scalingPtr + doneElems / 32u, dstPtr + doneElems, remVls, elementsPerRepeat, remElems,
            preg_lower32, preg_upper32);
    }
}

// B16 -> FP8 flat quantization (256 elements per DINTLV_B16 window): static PAT_ALL
// for complete windows, counting predicates for a partial final window.
template <typename T>
PTO_INTERNAL void CalcQuantizedFP8Values(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned total_elements_count)
{
    constexpr uint32_t elementsPerVL_b16 = CCE_VL / sizeof(T);
    constexpr uint32_t elementsPerDintlv = 2 * elementsPerVL_b16;
    uint32_t vl_count = CeilDivision(total_elements_count, elementsPerVL_b16);
    uint16_t quant_iters = (uint16_t)CeilDivision(vl_count, static_cast<uint32_t>(2u));
    uint16_t completeIters = static_cast<uint16_t>(total_elements_count / elementsPerDintlv);
    uint16_t tailIters = static_cast<uint16_t>(quant_iters - completeIters);
    MaskReg preg_b16 = pset_b16(PAT_ALL);
    MaskReg preg_f32 = pset_b32(PAT_ALL);
    MaskReg preg_b8 = pset_b8(PAT_ALL);
    for (uint16_t i = 0; i < completeIters; ++i) {
        CalcQuantizedFP8Values_B16_FullWindow<T>(
            srcPtr, scalingPtr, dstPtr, i, (uint32_t)i * elementsPerDintlv, preg_b16, preg_f32, preg_b8);
    }
    uint32_t tailOffset = (uint32_t)completeIters * elementsPerDintlv;
    uint32_t tailRemaining = total_elements_count - tailOffset;
    for (uint16_t t = 0; t < tailIters; ++t) {
        CalcQuantizedFP8Values_B16_Window<T>(srcPtr, scalingPtr, dstPtr, completeIters, tailOffset, tailRemaining);
    }
}

// Per-row B16 -> FP8 quantize loop for padded rows (256 elements per window).
// PartialLastWindow selects masked predicates on the final window without inner branching.
template <typename T, bool PartialLastWindow>
PTO_INTERNAL void CalcQuantizedFP8Values_2D_Rows(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned validRows, unsigned validCols,
    unsigned srcCols)
{
    constexpr uint32_t elementsPerVL_b16 = CCE_VL / sizeof(T);
    constexpr uint32_t elementsPerDintlv = 2 * elementsPerVL_b16;
    uint32_t groupsPerRow = srcCols / 32;
    uint16_t loopsPerRow = CeilDivision((uint32_t)validCols, elementsPerDintlv);
    uint16_t completeLoops = loopsPerRow - (PartialLastWindow ? 1 : 0);
    uint16_t lastIdx = static_cast<uint16_t>(loopsPerRow - 1u);
    uint32_t lastColOff = (uint32_t)lastIdx * elementsPerDintlv;
    uint32_t lastRemaining = validCols - lastColOff;
    MaskReg preg_b16 = pset_b16(PAT_ALL);
    MaskReg preg_f32 = pset_b32(PAT_ALL);
    MaskReg preg_b8 = pset_b8(PAT_ALL);
    for (uint16_t row = 0; row < (uint16_t)validRows; ++row) {
        uint32_t srcRowOff = row * srcCols;
        uint32_t dstRowOff = row * srcCols;
        uint32_t scaleRowOff = row * groupsPerRow;
        for (uint16_t i = 0; i < completeLoops; ++i) {
            CalcQuantizedFP8Values_B16_FullWindow<T>(
                srcPtr + srcRowOff, scalingPtr + scaleRowOff, dstPtr + dstRowOff, i, i * elementsPerDintlv, preg_b16,
                preg_f32, preg_b8);
        }
        if constexpr (PartialLastWindow) {
            CalcQuantizedFP8Values_B16_Window<T>(
                srcPtr + srcRowOff, scalingPtr + scaleRowOff, dstPtr + dstRowOff, lastIdx, lastColOff, lastRemaining);
        }
    }
}

// 2D B16 -> FP8 quantizer for padded rows; callers gate on srcCols % 256 == 0
// so per-row E2B_B16 scale loads and DINTLV_B16/NORM_B8 accesses stay aligned.
template <typename T>
PTO_INTERNAL void CalcQuantizedFP8Values_2D(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned validRows, unsigned validCols,
    unsigned srcCols)
{
    constexpr uint32_t elementsPerDintlv = 2 * (CCE_VL / sizeof(T)); // 256
    if (validCols % elementsPerDintlv == 0) {
        CalcQuantizedFP8Values_2D_Rows<T, false>(srcPtr, scalingPtr, dstPtr, validRows, validCols, srcCols);
    } else {
        CalcQuantizedFP8Values_2D_Rows<T, true>(srcPtr, scalingPtr, dstPtr, validRows, validCols, srcCols);
    }
}

// A5 optimized FP16 -> MXFP4 E2M1 tail (1..7 groups) using ALU Round-to-Odd f32->bf16
// + native hardware vcvt(bf16 -> f4e2m1x2, ROUND_R, PART_P0).
PTO_INTERNAL void CalcQuantizedFP4E2M1Values_Half_Tail_A5(
    __ubuf__ half* srcTailPtr, __ubuf__ half* scalingTailPtr, __ubuf__ uint8_t* dstWritePtr, uint32_t tailGroups,
    vector_u32& vLo16Mask, vector_u32& vHi16Mask, vector_u32& vBit16)
{
    constexpr uint32_t kGroupSize = 32;
    constexpr uint32_t kPackedBytesPerGroup = kGroupSize / 2;
    uint32_t groupSize = kGroupSize;
    uint32_t packedBytesPerGroup = kPackedBytesPerGroup;
    MaskReg preg_b16 = CreatePredicate<half>(groupSize);
    MaskReg preg_f32 = CreatePredicate<float>(packedBytesPerGroup);
    MaskReg preg_all_b16 = pset_b16(PAT_ALL);
    MaskReg preg_idx = pset_b8(PAT_ALL);
    vector_u8 v_idx;
    vci((RegTensor<int8_t>&)v_idx, (int8_t)0, INC_ORDER);
    vmuls((RegTensor<int16_t>&)v_idx, (RegTensor<int16_t>&)v_idx, (int16_t)4, preg_idx);
    UnalignReg ureg_out;
    for (uint16_t group = 0; group < (uint16_t)tailGroups; ++group) {
        RegTensor<half> v_input;
        vector_bf16 v_scaling_bf16, v_bf16_pair;
        vector_f32 v_scaling_f32, v_even, v_odd;
        vector_f4e2m1x2 v_output_p0, v_output;
        vector_bool preg_scale_nan;

        vlds(v_input, srcTailPtr, group * kGroupSize, NORM);
        vcvt(v_even, v_input, preg_b16, PART_EVEN);
        vcvt(v_odd, v_input, preg_b16, PART_ODD);
        vlds((vector_u16&)v_scaling_bf16, (__ubuf__ uint16_t*)scalingTailPtr, group, BRC_B16);
        vcvt(v_scaling_f32, v_scaling_bf16, preg_all_b16, PART_EVEN);
        vmul(v_even, v_even, v_scaling_f32, preg_f32, MODE_ZEROING);
        vmul(v_odd, v_odd, v_scaling_f32, preg_f32, MODE_ZEROING);
        RtoF32PairToBf16(v_bf16_pair, v_even, v_odd, vLo16Mask, vHi16Mask, vBit16, preg_f32);
        vcmps_gt(preg_scale_nan, (vector_u16&)v_scaling_bf16, (uint16_t)0x7F80, preg_b16);
        vdup((vector_u16&)v_bf16_pair, (uint16_t)0x7F80, preg_scale_nan, MODE_MERGING);
        vcvt(v_output_p0, v_bf16_pair, preg_b16, ROUND_R, PART_P0);
        vselr((RegTensor<uint8_t>&)v_output, (RegTensor<uint8_t>&)v_output_p0, v_idx);
        mem_bar(VST_VST);
        vstus(ureg_out, kPackedBytesPerGroup, (RegTensor<uint8_t>&)v_output, dstWritePtr, POST_UPDATE);
    }
    vstas(ureg_out, dstWritePtr, 0, POST_UPDATE);
}

PTO_INTERNAL void QuantizeFp16WindowToFp4E2M1(
    __ubuf__ half* srcPtr, __ubuf__ half* scalingPtr, __ubuf__ uint8_t* dstPtr, uint16_t window, vector_u32& vLo16Mask,
    vector_u32& vHi16Mask, vector_u32& vBit16, MaskReg& pregB16, MaskReg& pregF32, MaskReg& pregB8)
{
    constexpr uint32_t kElementsPerWindow = 256;
    constexpr uint32_t kPackedBytesPerWindow = kElementsPerWindow / 2;
    RegTensor<half> v_in_p0, v_in_p1;
    vector_bf16 v_scale_bf16, v_bf16_p0, v_bf16_p1;
    vector_f32 v_scale_f32, v_e0, v_o0, v_e1, v_o1;
    vector_f4e2m1x2 v_fp4_p0, v_fp4_p1, v_fp4;
    vector_bool preg_scale_nan;

    vlds(
        (vector_u32&)v_in_p0, (vector_u32&)v_in_p1,
        (__ubuf__ uint32_t*)(srcPtr + (uint32_t)window * kElementsPerWindow), 0, DINTLV_B32);
    vlds((vector_u16&)v_scale_bf16, (__ubuf__ uint16_t*)scalingPtr, (uint32_t)window * 8u, E2B_B16);
    vcvt(v_scale_f32, v_scale_bf16, pregB16, PART_EVEN);

    vcvt(v_e0, v_in_p0, pregB16, PART_EVEN);
    vcvt(v_o0, v_in_p0, pregB16, PART_ODD);
    vcvt(v_e1, v_in_p1, pregB16, PART_EVEN);
    vcvt(v_o1, v_in_p1, pregB16, PART_ODD);
    vmul(v_e0, v_e0, v_scale_f32, pregF32, MODE_ZEROING);
    vmul(v_o0, v_o0, v_scale_f32, pregF32, MODE_ZEROING);
    vmul(v_e1, v_e1, v_scale_f32, pregF32, MODE_ZEROING);
    vmul(v_o1, v_o1, v_scale_f32, pregF32, MODE_ZEROING);

    RtoF32PairToBf16(v_bf16_p0, v_e0, v_o0, vLo16Mask, vHi16Mask, vBit16, pregF32);
    RtoF32PairToBf16(v_bf16_p1, v_e1, v_o1, vLo16Mask, vHi16Mask, vBit16, pregF32);

    vcmps_gt(preg_scale_nan, (vector_u16&)v_scale_bf16, (uint16_t)0x7F80, pregB16);
    vdup((vector_u16&)v_bf16_p0, (uint16_t)0x7F80, preg_scale_nan, MODE_MERGING);
    vdup((vector_u16&)v_bf16_p1, (uint16_t)0x7F80, preg_scale_nan, MODE_MERGING);

    vcvt(v_fp4_p0, v_bf16_p0, pregB16, ROUND_R, PART_P0);
    vcvt(v_fp4_p1, v_bf16_p1, pregB16, ROUND_R, PART_P1);
    vor((vector_u8&)v_fp4, (vector_u8&)v_fp4_p0, (vector_u8&)v_fp4_p1, pregB8, MODE_ZEROING);
    vsts(
        (vector_u16&)v_fp4, (__ubuf__ uint16_t*)(dstPtr + (uint32_t)window * kPackedBytesPerWindow), 0, PK_B32,
        pregF32);
}

PTO_INTERNAL void CalcQuantizedFP4E2M1Values_Bf16_RowWindowMask(
    __ubuf__ bfloat16_t* srcPtr, __ubuf__ bfloat16_t* scalingPtr, __ubuf__ uint8_t* dstPtr, MaskReg& pregB16,
    MaskReg& pregB32, MaskReg& pregB8)
{
    vector_bf16 v_p0, v_p1, v_scale;
    vector_f4e2m1x2 v_fp4_p0, v_fp4_p1, v_fp4;
    vector_bool preg_scale_nan;

    vlds((vector_u32&)v_p0, (vector_u32&)v_p1, (__ubuf__ uint32_t*)srcPtr, 0, DINTLV_B32);
    vlds((vector_u16&)v_scale, (__ubuf__ uint16_t*)scalingPtr, 0, E2B_B16);
    vmul(v_p0, v_p0, v_scale, pregB16, MODE_ZEROING);
    vmul(v_p1, v_p1, v_scale, pregB16, MODE_ZEROING);
    vcmps_gt(preg_scale_nan, (vector_u16&)v_scale, (uint16_t)0x7F80, pregB16);
    vdup((vector_u16&)v_p0, (uint16_t)0x7F80, preg_scale_nan, MODE_MERGING);
    vdup((vector_u16&)v_p1, (uint16_t)0x7F80, preg_scale_nan, MODE_MERGING);
    vcvt(v_fp4_p0, v_p0, pregB16, ROUND_R, PART_P0);
    vcvt(v_fp4_p1, v_p1, pregB16, ROUND_R, PART_P1);
    vor((vector_u8&)v_fp4, (vector_u8&)v_fp4_p0, (vector_u8&)v_fp4_p1, pregB8, MODE_ZEROING);
    vsts((vector_u16&)v_fp4, (__ubuf__ uint16_t*)dstPtr, 0, PK_B32, pregB32);
}

PTO_INTERNAL void CalcQuantizedFP4E2M1Values_Half_RowWindowMask(
    __ubuf__ half* srcPtr, __ubuf__ half* scalingPtr, __ubuf__ uint8_t* dstPtr, vector_u32& vLo16Mask,
    vector_u32& vHi16Mask, vector_u32& vBit16, MaskReg& pregB16, MaskReg& pregF32, MaskReg& pregB8)
{
    RegTensor<half> v_in_p0, v_in_p1;
    vector_bf16 v_scale_bf16, v_bf16_p0, v_bf16_p1;
    vector_f32 v_scale_f32, v_e0, v_o0, v_e1, v_o1;
    vector_f4e2m1x2 v_fp4_p0, v_fp4_p1, v_fp4;
    vector_bool preg_scale_nan;

    vlds((vector_u32&)v_in_p0, (vector_u32&)v_in_p1, (__ubuf__ uint32_t*)srcPtr, 0, DINTLV_B32);
    vlds((vector_u16&)v_scale_bf16, (__ubuf__ uint16_t*)scalingPtr, 0, E2B_B16);
    vcvt(v_scale_f32, v_scale_bf16, pregB16, PART_EVEN);

    vcvt(v_e0, v_in_p0, pregB16, PART_EVEN);
    vcvt(v_o0, v_in_p0, pregB16, PART_ODD);
    vcvt(v_e1, v_in_p1, pregB16, PART_EVEN);
    vcvt(v_o1, v_in_p1, pregB16, PART_ODD);
    vmul(v_e0, v_e0, v_scale_f32, pregF32, MODE_ZEROING);
    vmul(v_o0, v_o0, v_scale_f32, pregF32, MODE_ZEROING);
    vmul(v_e1, v_e1, v_scale_f32, pregF32, MODE_ZEROING);
    vmul(v_o1, v_o1, v_scale_f32, pregF32, MODE_ZEROING);

    RtoF32PairToBf16(v_bf16_p0, v_e0, v_o0, vLo16Mask, vHi16Mask, vBit16, pregF32);
    RtoF32PairToBf16(v_bf16_p1, v_e1, v_o1, vLo16Mask, vHi16Mask, vBit16, pregF32);

    vcmps_gt(preg_scale_nan, (vector_u16&)v_scale_bf16, (uint16_t)0x7F80, pregB16);
    vdup((vector_u16&)v_bf16_p0, (uint16_t)0x7F80, preg_scale_nan, MODE_MERGING);
    vdup((vector_u16&)v_bf16_p1, (uint16_t)0x7F80, preg_scale_nan, MODE_MERGING);

    vcvt(v_fp4_p0, v_bf16_p0, pregB16, ROUND_R, PART_P0);
    vcvt(v_fp4_p1, v_bf16_p1, pregB16, ROUND_R, PART_P1);
    vor((vector_u8&)v_fp4, (vector_u8&)v_fp4_p0, (vector_u8&)v_fp4_p1, pregB8, MODE_ZEROING);
    vsts((vector_u16&)v_fp4, (__ubuf__ uint16_t*)dstPtr, 0, PK_B32, pregF32);
}

// FP16 -> MXFP4 E2M1 quantization using DINTLV_B32 + ALU RTO f32->bf16 + HW vcvt + PK_B32.
// When AlignedDst is true, 1..7-group tails reuse a single masked PK_B32 window.
template <bool AlignedDst = true>
PTO_INTERNAL void CalcQuantizedFP4E2M1Values_Half(
    __ubuf__ half* srcPtr, __ubuf__ half* scalingPtr, __ubuf__ uint8_t* dstPtr, uint32_t totalGroups)
{
    constexpr uint32_t kElementsPerWindow = 256;
    constexpr uint32_t kPackedBytesPerWindow = kElementsPerWindow / 2;
    MaskReg preg_b16 = pset_b16(PAT_ALL);
    MaskReg preg_f32 = pset_b32(PAT_ALL);
    MaskReg preg_b8 = pset_b8(PAT_ALL);
    vector_u32 v_lo16_mask, v_hi16_mask, v_bit16;
    vbr(v_lo16_mask, (uint32_t)0x0000FFFFu);
    vbr(v_hi16_mask, (uint32_t)0xFFFF0000u);
    vbr(v_bit16, (uint32_t)0x00010000u);

    uint16_t windowCount = static_cast<uint16_t>(totalGroups / 8u);
    for (uint16_t window = 0; window < windowCount; ++window) {
        QuantizeFp16WindowToFp4E2M1(
            srcPtr, scalingPtr, dstPtr, window, v_lo16_mask, v_hi16_mask, v_bit16, preg_b16, preg_f32, preg_b8);
    }

    uint32_t tailGroups = totalGroups - (uint32_t)windowCount * 8u;
    if (tailGroups > 0) {
        __ubuf__ half* srcTail = srcPtr + (uint32_t)windowCount * kElementsPerWindow;
        __ubuf__ half* scaleTail = scalingPtr + (uint32_t)windowCount * 8u;
        __ubuf__ uint8_t* dstTail = dstPtr + (uint32_t)windowCount * kPackedBytesPerWindow;
        if constexpr (AlignedDst) {
            uint32_t b16Lanes = tailGroups * 16u;
            uint32_t f32Lanes = tailGroups * 8u;
            MaskReg preg_tail_b16 = CreatePredicate<half>(b16Lanes);
            MaskReg preg_tail_f32 = CreatePredicate<float>(f32Lanes);
            CalcQuantizedFP4E2M1Values_Half_RowWindowMask(
                srcTail, scaleTail, dstTail, v_lo16_mask, v_hi16_mask, v_bit16, preg_tail_b16, preg_tail_f32, preg_b8);
        } else {
            CalcQuantizedFP4E2M1Values_Half_Tail_A5(
                srcTail, scaleTail, dstTail, tailGroups, v_lo16_mask, v_hi16_mask, v_bit16);
        }
    }
}

// BF16 -> MXFP4 E2M1 quantization using DINTLV_B32 + E2B_B16 + HW vcvt(P0/P1) + PK_B32.
// When AlignedDst is true, 1..7-group tails reuse a single masked PK_B32 window.
template <bool AlignedDst = true>
PTO_INTERNAL void CalcQuantizedFP4E2M1Values_Bf16_A5(
    __ubuf__ bfloat16_t* srcPtr, __ubuf__ bfloat16_t* scalingPtr, __ubuf__ uint8_t* dstPtr, uint32_t totalGroups)
{
    constexpr uint32_t kGroupSize = 32;
    constexpr uint32_t kGroupsPerWindow = 8;
    constexpr uint32_t kElementsPerWindow = kGroupSize * kGroupsPerWindow;
    constexpr uint32_t kPackedBytesPerWindow = kElementsPerWindow / 2;
    MaskReg preg_b16 = pset_b16(PAT_ALL);
    MaskReg preg_b32 = pset_b32(PAT_ALL);
    MaskReg preg_b8 = pset_b8(PAT_ALL);

    uint16_t windowCount = static_cast<uint16_t>(totalGroups / kGroupsPerWindow);
    for (uint16_t window = 0; window < windowCount; ++window) {
        CalcQuantizedFP4E2M1Values_Bf16_RowWindowMask(
            srcPtr + (uint32_t)window * kElementsPerWindow, scalingPtr + (uint32_t)window * kGroupsPerWindow,
            dstPtr + (uint32_t)window * kPackedBytesPerWindow, preg_b16, preg_b32, preg_b8);
    }

    uint32_t tailGroups = totalGroups - (uint32_t)windowCount * kGroupsPerWindow;
    if (tailGroups > 0) {
        __ubuf__ bfloat16_t* srcTail = srcPtr + (uint32_t)windowCount * kElementsPerWindow;
        __ubuf__ bfloat16_t* scaleTail = scalingPtr + (uint32_t)windowCount * kGroupsPerWindow;
        __ubuf__ uint8_t* dstTail = dstPtr + (uint32_t)windowCount * kPackedBytesPerWindow;
        if constexpr (AlignedDst) {
            uint32_t b16Lanes = tailGroups * 16u;
            uint32_t b32Lanes = tailGroups * 8u;
            MaskReg preg_tail_b16 = CreatePredicate<bfloat16_t>(b16Lanes);
            MaskReg preg_tail_b32 = CreatePredicate<uint32_t>(b32Lanes);
            CalcQuantizedFP4E2M1Values_Bf16_RowWindowMask(
                srcTail, scaleTail, dstTail, preg_tail_b16, preg_tail_b32, preg_b8);
        } else {
            uint32_t groupSize = kGroupSize;
            MaskReg preg_b16_group = CreatePredicate<bfloat16_t>(groupSize);
            vector_u8 v_idx;
            vci((RegTensor<int8_t>&)v_idx, (int8_t)0, INC_ORDER);
            vmuls((RegTensor<int16_t>&)v_idx, (RegTensor<int16_t>&)v_idx, (int16_t)4, preg_b8);
            CalcQuantizedFP4E2M1Values_Bf16_Tail(srcTail, scaleTail, dstTail, tailGroups, preg_b16_group, v_idx);
        }
    }
}

// FP32 -> MXFP8 quantization: shared exponent extraction + FP8 conversion.
template <QuantScaleAlg scale_alg, unsigned StaticRows, unsigned StaticCols>
PTO_INTERNAL void TQuant_MXFP8_F32_Quantize(
    __ubuf__ float* srcPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ float* maxPtr,
    __ubuf__ float* scalingPtr, uint16_t vl_count, unsigned exp_loop_count, uint32_t numGroups,
    unsigned elementsPerRepeat, uint32_t total_elements_count, MaskReg& preg_lower32, MaskReg& preg_upper32)
{
    constexpr bool canUnroll = (StaticRows * StaticCols > 1024) && (StaticRows * StaticCols % 256 == 0);
    if constexpr (canUnroll) {
        if (total_elements_count % 256 == 0) {
            if constexpr (scale_alg == QuantScaleAlg::NV)
                ExtractB8ExponentAndScalingNV<true>(
                    maxPtr, expPtr, scalingPtr, exp_loop_count, numGroups, elementsPerRepeat);
            else
                ExtractB8ExponentAndScaling<true>(
                    maxPtr, expPtr, scalingPtr, exp_loop_count, numGroups, elementsPerRepeat);
            mem_bar(VST_VLD);
            CalcQuantizedFP8Values_Unroll2(
                srcPtr, scalingPtr, dstPtr, vl_count, elementsPerRepeat, total_elements_count);
            return;
        }
    }
    if constexpr (scale_alg == QuantScaleAlg::NV)
        ExtractB8ExponentAndScalingNV<false>(maxPtr, expPtr, scalingPtr, exp_loop_count, numGroups, elementsPerRepeat);
    else
        ExtractB8ExponentAndScaling<false>(maxPtr, expPtr, scalingPtr, exp_loop_count, numGroups, elementsPerRepeat);
    mem_bar(VST_VLD);
    CalcQuantizedFP8Values_CompactScale(
        srcPtr, scalingPtr, dstPtr, vl_count, elementsPerRepeat, total_elements_count, preg_lower32, preg_upper32);
}

PTO_INTERNAL void ReduceMxF32AbsMaxFlat(
    __ubuf__ float* srcPtr, __ubuf__ float* maxPtr, uint32_t totalElems, uint16_t vlCount, unsigned elementsPerRepeat,
    MaskReg& pregLower32, MaskReg& pregUpper32, bool forceSmallPath)
{
    if (forceSmallPath) {
        AbsReduceMax_Naive(srcPtr, maxPtr, totalElems, vlCount, elementsPerRepeat, pregLower32, pregUpper32);
        return;
    }
    uint32_t alignedTotal = (totalElems / 256u) * 256u;
    uint32_t tailTotal = totalElems - alignedTotal;
    uint16_t alignedVls = static_cast<uint16_t>(alignedTotal / elementsPerRepeat);
    if (alignedTotal % 2048u == 0) {
        AbsReduceMax_f32_opt_largesizes(srcPtr, maxPtr, alignedVls, elementsPerRepeat, alignedTotal);
    } else {
        AbsReduceMax_f32_opt(srcPtr, maxPtr, alignedVls, elementsPerRepeat, alignedTotal);
    }
    uint32_t alignedGroups = alignedTotal / 32u;
    uint16_t tailVls = static_cast<uint16_t>(CeilDivision(tailTotal, elementsPerRepeat));
    AbsReduceMax_Naive(
        srcPtr + alignedTotal, maxPtr + alignedGroups, tailTotal, tailVls, elementsPerRepeat, pregLower32, pregUpper32);
}

// FP32 -> MXFP8 quantization: AbsReduceMax + ExponentScaling + FP8 conversion.
template <QuantScaleAlg scale_alg, unsigned StaticRows, unsigned StaticCols>
PTO_INTERNAL void TQuant_MXFP8_F32(
    __ubuf__ float* srcPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ float* maxPtr,
    __ubuf__ float* scalingPtr, uint16_t vl_count, unsigned exp_loop_count, uint32_t numGroups,
    unsigned elementsPerRepeat, uint32_t total_elements_count, unsigned validRows, unsigned validCols)
{
    MaskReg preg_lower32 = pset_b32(PAT_VL32), preg_upper32, preg_ALL = pset_b32(PAT_ALL);
    pxor(preg_upper32, preg_ALL, preg_lower32, preg_ALL);
    ReduceMxF32AbsMaxFlat(
        srcPtr, maxPtr, total_elements_count, vl_count, elementsPerRepeat, preg_lower32, preg_upper32,
        validRows * validCols <= 1024u);
    mem_bar(VST_VLD);
    TQuant_MXFP8_F32_Quantize<scale_alg, StaticRows, StaticCols>(
        srcPtr, expPtr, dstPtr, maxPtr, scalingPtr, vl_count, exp_loop_count, numGroups, elementsPerRepeat,
        total_elements_count, preg_lower32, preg_upper32);
}

template <QuantScaleAlg scale_alg, typename T, bool CompleteWindows = true>
PTO_INTERNAL void ReduceMxB16AbsMaxFlat(
    __ubuf__ T* srcPtr, __ubuf__ T* maxPtr, uint16_t vl_count, uint32_t total_elements_count)
{
    constexpr uint32_t elementsPerVL = CCE_VL / sizeof(T);
    constexpr uint32_t elementsPerLargeLoop = 32 * elementsPerVL;
    const bool useLargeSizePath = (total_elements_count % elementsPerLargeLoop == 0);

    // Stage 1 always reduces raw B16 abs bits (fp16AsBf16ForMax = false); for OCP FP16,
    // Stage 2 converts only the reduced group maxima (32x fewer elements).
    if (useLargeSizePath)
        AbsReduceMax_b16_ND_largesizes<T, false, CompleteWindows>(srcPtr, maxPtr, vl_count, total_elements_count);
    else
        AbsReduceMax_b16_ND<T, false>(srcPtr, maxPtr, vl_count, total_elements_count);
}

// 2D-strided MXFP8 (B16) helpers: `exp` uses [validRows, expColStride] while
// `max` and `scaling` stay tightly packed as [validRows, ceil(validCols / 32)].

PTO_INTERNAL uint16_t
ScatterExponentRows4BIn32B(__ubuf__ uint8_t* packedExpPtr, __ubuf__ uint8_t* expPtr, unsigned validRows)
{
    MaskReg preg_all_b32 = pset_b32(PAT_ALL);
    vector_u32 v_lane, v_mod, v_seven;
    vector_bool preg_col0;
    vbr(v_seven, (uint32_t)7u);
    vci((vector_s32&)v_lane, (int32_t)0, INC_ORDER);
    vand(v_mod, v_lane, v_seven, preg_all_b32, MODE_ZEROING);
    vcmps_eq(preg_col0, v_mod, (uint32_t)0u, preg_all_b32);
    uint16_t fullChunks = static_cast<uint16_t>(validRows / 8u);
    for (uint16_t c = 0; c < fullChunks; ++c) {
        vector_u32 v_exp;
        vlds(v_exp, (__ubuf__ uint32_t*)packedExpPtr, (uint32_t)c * 8u, E2B_B32);
        vsts(v_exp, (__ubuf__ uint32_t*)expPtr, (uint32_t)c * 64u, NORM_B32, preg_col0);
    }
    return static_cast<uint16_t>(fullChunks * 8u);
}

PTO_INTERNAL uint16_t
ScatterExponentRows2BIn32B(__ubuf__ uint8_t* packedExpPtr, __ubuf__ uint8_t* expPtr, unsigned validRows)
{
    MaskReg preg_all_b16 = pset_b16(PAT_ALL);
    vector_u16 v_lane, v_mod, v_mask15;
    vector_bool preg_col0;
    vbr(v_mask15, (uint16_t)15u);
    vci((vector_s16&)v_lane, (int16_t)0, INC_ORDER);
    vand(v_mod, v_lane, v_mask15, preg_all_b16, MODE_ZEROING);
    vcmps_eq(preg_col0, v_mod, (uint16_t)0u, preg_all_b16);
    uint16_t fullChunks = static_cast<uint16_t>(validRows / 8u);
    for (uint16_t c = 0; c < fullChunks; ++c) {
        vector_u16 v_exp;
        vlds(v_exp, (__ubuf__ uint16_t*)packedExpPtr, (uint32_t)c * 8u, E2B_B16);
        vsts(v_exp, (__ubuf__ uint16_t*)expPtr, (uint32_t)c * 128u, NORM_B16, preg_col0);
    }
    return static_cast<uint16_t>(fullChunks * 8u);
}

PTO_INTERNAL uint16_t ScatterExponentRowsPow2Stride(
    __ubuf__ uint8_t* packedExpPtr, __ubuf__ uint8_t* expPtr, unsigned validRows, unsigned validGroupsPerRow,
    unsigned expColStride)
{
    uint32_t rowsPerVL = 256u / expColStride;
    uint16_t fullChunks = static_cast<uint16_t>(validRows / rowsPerVL);
    if (fullChunks == 0) {
        return 0;
    }
    int16_t strideShift = (expColStride == 32u) ? 5 : ((expColStride == 64u) ? 6 : 7);
    uint8_t colMask = static_cast<uint8_t>(expColStride - 1u);
    MaskReg preg_all_b8 = pset_b8(PAT_ALL);
    MaskReg preg_all_b16 = pset_b16(PAT_ALL);
    vector_u8 v_lane, v_col_mask, v_col, v_row, v_src_idx;
    vector_bool preg_valid;
    vbr(v_col_mask, colMask);
    vci((vector_s8&)v_lane, (int8_t)0, INC_ORDER);
    vand(v_col, v_lane, v_col_mask, preg_all_b8, MODE_ZEROING);
    vshrs(v_row, v_lane, strideShift, preg_all_b8, MODE_ZEROING);
    vcmps_lt(preg_valid, v_col, static_cast<uint8_t>(validGroupsPerRow), preg_all_b8);
    vector_u16 v_row_lo, v_row_hi, v_mul_lo, v_mul_hi;
    vector_u8 v_prod_lo, v_prod_hi, v_prod;
    vcvt(v_row_lo, v_row, preg_all_b8, PART_EVEN);
    vcvt(v_row_hi, v_row, preg_all_b8, PART_ODD);
    vmuls((vector_s16&)v_mul_lo, (vector_s16&)v_row_lo, (int16_t)validGroupsPerRow, preg_all_b16, MODE_ZEROING);
    vmuls((vector_s16&)v_mul_hi, (vector_s16&)v_row_hi, (int16_t)validGroupsPerRow, preg_all_b16, MODE_ZEROING);
    vcvt(v_prod_lo, v_mul_lo, preg_all_b16, RS_DISABLE, PART_EVEN);
    vcvt(v_prod_hi, v_mul_hi, preg_all_b16, RS_DISABLE, PART_ODD);
    vor(v_prod, v_prod_lo, v_prod_hi, preg_all_b8, MODE_ZEROING);
    vadd(v_src_idx, v_prod, v_col, preg_all_b8, MODE_ZEROING);
    UnalignReg ureg_load;
    uint32_t packedChunkBytes = rowsPerVL * validGroupsPerRow;
    for (uint16_t c = 0; c < fullChunks; ++c) {
        __ubuf__ uint8_t* readPtr = packedExpPtr + (uint32_t)c * packedChunkBytes;
        vector_u8 v_packed, v_scattered;
        vldas(ureg_load, readPtr);
        vldus(v_packed, ureg_load, readPtr);
        vselr(v_scattered, v_packed, v_src_idx);
        vsts(v_scattered, expPtr, (uint32_t)c * 256u, NORM_B8, preg_valid);
    }
    return static_cast<uint16_t>(fullChunks * rowsPerVL);
}

template <bool AlignedRows>
PTO_INTERNAL void CopyExponentRowsFallback(
    __ubuf__ uint8_t* packedExpPtr, __ubuf__ uint8_t* expPtr, uint16_t startRow, unsigned validRows,
    unsigned validGroupsPerRow, unsigned expColStride)
{
    uint16_t fullChunks = static_cast<uint16_t>(validGroupsPerRow / 256u);
    uint16_t tailChunks = static_cast<uint16_t>(CeilDivision(validGroupsPerRow, 256u) - fullChunks);
    uint32_t tailBytes = validGroupsPerRow - (uint32_t)fullChunks * 256u;
    MaskReg pregAll = pset_b8(PAT_ALL);
    uint32_t tailCount = tailBytes;
    MaskReg pregTail = CreatePredicate<uint8_t>(tailCount);
    RegTensor<uint8_t> vu8_exp;
    UnalignReg ureg_load, ureg_store;
    uint16_t remRows = static_cast<uint16_t>(validRows - startRow);
    for (uint16_t r = 0; r < remRows; ++r) {
        uint16_t row = static_cast<uint16_t>(startRow + r);
        __ubuf__ uint8_t* rowSrc = packedExpPtr + (uint32_t)row * validGroupsPerRow;
        __ubuf__ uint8_t* rowDst = expPtr + (uint32_t)row * expColStride;
        for (uint16_t c = 0; c < fullChunks; ++c) {
            __ubuf__ uint8_t* chunkSrc = rowSrc + (uint32_t)c * 256u;
            vldas(ureg_load, chunkSrc);
            vldus(vu8_exp, ureg_load, chunkSrc);
            if constexpr (AlignedRows) {
                vsts(vu8_exp, rowDst, (uint32_t)c * 256u, NORM_B8, pregAll);
            } else {
                vstus(ureg_store, 256u, vu8_exp, rowDst, POST_UPDATE);
            }
        }
        for (uint16_t t = 0; t < tailChunks; ++t) {
            __ubuf__ uint8_t* tailSrc = rowSrc + (uint32_t)fullChunks * 256u;
            vldas(ureg_load, tailSrc);
            vldus(vu8_exp, ureg_load, tailSrc);
            if constexpr (AlignedRows) {
                vsts(vu8_exp, rowDst, (uint32_t)fullChunks * 256u, NORM_B8, pregTail);
            } else {
                vstus(ureg_store, tailBytes, vu8_exp, rowDst, POST_UPDATE);
            }
        }
        if constexpr (!AlignedRows) {
            vstas(ureg_store, rowDst, 0, POST_UPDATE);
        }
    }
}

// Copy packed exponent bytes into the 2D exponent tile while preserving pad bytes
// [validGroupsPerRow, expColStride) on every row. Handles rows wider than 256 B by
// chunking into 256 B VLs plus a predicated tail.
template <bool AlignedRows>
PTO_INTERNAL void CopyExponentRows(
    __ubuf__ uint8_t* packedExpPtr, __ubuf__ uint8_t* expPtr, unsigned validRows, unsigned validGroupsPerRow,
    unsigned expColStride)
{
    uint16_t startRow = 0;
    if constexpr (AlignedRows) {
        if (expColStride == 32u && validGroupsPerRow == 4u && validRows >= 8u) {
            startRow = ScatterExponentRows4BIn32B(packedExpPtr, expPtr, validRows);
        } else if (expColStride == 32u && validGroupsPerRow == 2u && validRows >= 8u) {
            startRow = ScatterExponentRows2BIn32B(packedExpPtr, expPtr, validRows);
        } else if (
            (expColStride == 32u || expColStride == 64u || expColStride == 128u) && validGroupsPerRow < expColStride) {
            startRow = ScatterExponentRowsPow2Stride(packedExpPtr, expPtr, validRows, validGroupsPerRow, expColStride);
        }
    }
    if (startRow < (uint16_t)validRows) {
        CopyExponentRowsFallback<AlignedRows>(
            packedExpPtr, expPtr, startRow, validRows, validGroupsPerRow, expColStride);
    }
}

// Flat exponent/scaling extraction for 2D exp tiles: extracts all rows contiguously
// (into maxPtr when strided), then scatters rows into expPtr without touching pad bytes.
template <typename T, typename OcpFormatSpec, typename NvFormatSpec, QuantScaleAlg scale_alg>
PTO_INTERNAL void ExtractMxExponentAndScaling_2D_Packed(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, unsigned validRows,
    unsigned validGroupsPerRow, unsigned expColStride)
{
    uint32_t totalGroups = (uint32_t)validRows * validGroupsPerRow;
    bool packedExp = (expColStride == validGroupsPerRow);
    __ubuf__ uint8_t* packedExpPtr = packedExp ? expPtr : (__ubuf__ uint8_t*)maxPtr;
    if constexpr (scale_alg == QuantScaleAlg::NV) {
        ExtractNVExponentAndScalingB16<T, NvFormatSpec>(maxPtr, packedExpPtr, scalingPtr, totalGroups);
    } else {
        ExtractMxOcpExponentAndScaling<T, OcpFormatSpec>(
            maxPtr, packedExpPtr, scalingPtr, CeilDivision(totalGroups, (uint32_t)(CCE_VL / sizeof(T))), totalGroups);
    }
    if (!packedExp) {
        mem_bar(VST_VLD);
        if (expColStride % 32u == 0) {
            CopyExponentRows<true>(packedExpPtr, expPtr, validRows, validGroupsPerRow, expColStride);
        } else {
            CopyExponentRows<false>(packedExpPtr, expPtr, validRows, validGroupsPerRow, expColStride);
        }
    }
}

template <QuantScaleAlg scale_alg, typename T>
PTO_INTERNAL void ExtractB8ExponentAndScaling_2D_Packed(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, unsigned validRows,
    unsigned validGroupsPerRow, unsigned expColStride)
{
    ExtractMxExponentAndScaling_2D_Packed<T, OcpMxFp8E4M3Spec, NvMxFp8E4M3Spec, scale_alg>(
        maxPtr, expPtr, scalingPtr, validRows, validGroupsPerRow, expColStride);
}

template <QuantScaleAlg scale_alg, typename T>
PTO_INTERNAL void ExtractE2M1ExponentAndScaling_2D_Packed(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, unsigned validRows,
    unsigned validGroupsPerRow, unsigned expColStride)
{
    ExtractMxExponentAndScaling_2D_Packed<T, OcpMxFp4E2M1Spec, NvMxFp4E2M1Spec, scale_alg>(
        maxPtr, expPtr, scalingPtr, validRows, validGroupsPerRow, expColStride);
}

template <typename T>
PTO_INTERNAL void StageScaleWindow(__ubuf__ T* packedScalingPtr, __ubuf__ T* scaleTmpPtr, unsigned groupCount);

template <typename T>
PTO_INTERNAL void BuildPackedScaleWindow(__ubuf__ T* packedScalingPtr, __ubuf__ T* scaleTmpPtr, unsigned groupCount)
{
    RegTensor<T> v_scale;
    UnalignReg ureg_scale;
    __ubuf__ T* writePtr = scaleTmpPtr;
    for (uint16_t group = 0; group < (uint16_t)groupCount; ++group) {
        vlds(v_scale, packedScalingPtr + group, 0, BRC_B16);
        vstus(ureg_scale, 1, v_scale, writePtr, POST_UPDATE);
    }
    vstas(ureg_scale, writePtr, 0, POST_UPDATE);
}

// Stage one row of packed B16 scales into an aligned scratch buffer before row quantization.
template <typename T, bool FastStage>
PTO_INTERNAL void StageRowScales(
    __ubuf__ T* srcRowScales, __ubuf__ T* dstRowScales, uint32_t groupCount, MaskReg& pregAll)
{
    if constexpr (!FastStage) {
        BuildPackedScaleWindow(srcRowScales, dstRowScales, groupCount);
        mem_bar(VST_VLD);
        return;
    }
    constexpr uint32_t kElemsPerVL = CCE_VL / sizeof(T);
    uint16_t fullVls = static_cast<uint16_t>(groupCount / kElemsPerVL);
    uint32_t tailGroups = groupCount - (uint32_t)fullVls * kElemsPerVL;
    uint16_t tailVls = static_cast<uint16_t>(CeilDivision(groupCount, kElemsPerVL) - fullVls);
    uint32_t tailCnt = tailGroups;
    MaskReg pregTail = CreatePredicate<T>(tailCnt);
    RegTensor<T> v_scale;
    UnalignReg ureg;
    for (uint16_t v = 0; v < fullVls; ++v) {
        __ubuf__ T* p = srcRowScales + (uint32_t)v * kElemsPerVL;
        vldas(ureg, p);
        vldus(v_scale, ureg, p);
        vsts((vector_u16&)v_scale, (__ubuf__ uint16_t*)dstRowScales, (uint32_t)v * kElemsPerVL, NORM_B16, pregAll);
    }
    for (uint16_t t = 0; t < tailVls; ++t) {
        __ubuf__ T* p = srcRowScales + (uint32_t)fullVls * kElemsPerVL;
        vldas(ureg, p);
        vldus(v_scale, ureg, p);
        vsts(
            (vector_u16&)v_scale, (__ubuf__ uint16_t*)dstRowScales, (uint32_t)fullVls * kElemsPerVL, NORM_B16,
            pregTail);
    }
    mem_bar(VST_VLD);
}

template <typename T, bool PartialLastWindow, bool FastStage>
PTO_INTERNAL void CalcQuantizedFP8Values_2D_Packed_Rows(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ T* maxTmpPtr,
    __ubuf__ uint8_t* expPtr, unsigned validRows, unsigned validCols, unsigned srcCols, unsigned expColStride)
{
    constexpr uint32_t kGroupSize = 32;
    constexpr uint32_t kGroupsPerWindow = 8;
    uint32_t groupsPerRow = CeilDivision((uint32_t)validCols, kGroupSize);
    uint32_t totalGroups = (uint32_t)validRows * groupsPerRow;
    uint16_t windowsPerRow = (uint16_t)CeilDivision(groupsPerRow, kGroupsPerWindow);
    uint16_t completeWindows = windowsPerRow - (PartialLastWindow ? 1 : 0);
    MaskReg preg_b16 = pset_b16(PAT_ALL);
    MaskReg preg_f32 = pset_b32(PAT_ALL);
    MaskReg preg_b8 = pset_b8(PAT_ALL);
    const bool useExpScratch = !FastStage && (totalGroups < kGroupsPerWindow);
    __ubuf__ uint8_t* scaleTmpBase = useExpScratch ? (expPtr + 16u) : (__ubuf__ uint8_t*)maxTmpPtr;
    uint32_t scaleTmpStrideBytes = useExpScratch ? expColStride : 0u;
    for (uint16_t row = 0; row < (uint16_t)validRows; ++row) {
        __ubuf__ T* srcRow = srcPtr + (uint32_t)row * srcCols;
        __ubuf__ uint8_t* dstRow = dstPtr + (uint32_t)row * srcCols;
        __ubuf__ T* scaleRow = scalingPtr + (uint32_t)row * groupsPerRow;
        __ubuf__ T* rowScales = scaleRow;
        if constexpr (PartialLastWindow) {
            __ubuf__ T* scaleTmpPtr = (__ubuf__ T*)(scaleTmpBase + (uint32_t)row * scaleTmpStrideBytes);
            StageRowScales<T, FastStage>(scaleRow, scaleTmpPtr, groupsPerRow, preg_b16);
            rowScales = scaleTmpPtr;
        }
        for (uint16_t window = 0; window < completeWindows; ++window) {
            uint32_t colOff = (uint32_t)window * kGroupsPerWindow * kGroupSize;
            CalcQuantizedFP8Values_B16_FullWindow<T>(
                srcRow, rowScales + (uint32_t)window * kGroupsPerWindow, dstRow + colOff, 0, colOff, preg_b16, preg_f32,
                preg_b8);
        }
        if constexpr (PartialLastWindow) {
            uint32_t groupBase = (uint32_t)(windowsPerRow - 1) * kGroupsPerWindow;
            uint32_t groupsThisWindow = groupsPerRow - groupBase;
            uint32_t colOff = groupBase * kGroupSize;
            CalcQuantizedFP8Values_B16_Window<T>(
                srcRow, rowScales + groupBase, dstRow + colOff, 0, colOff, groupsThisWindow * kGroupSize);
        }
    }
}

template <typename T>
PTO_INTERNAL void CalcQuantizedFP8Values_2D_Packed(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ T* maxTmpPtr,
    __ubuf__ uint8_t* expPtr, unsigned validRows, unsigned validCols, unsigned srcCols, unsigned expColStride)
{
    uint32_t groupsPerRow = CeilDivision((uint32_t)validCols, 32u);
    uint32_t totalGroups = (uint32_t)validRows * groupsPerRow;
    if (groupsPerRow % 8u == 0) {
        CalcQuantizedFP8Values_2D_Packed_Rows<T, false, true>(
            srcPtr, scalingPtr, dstPtr, maxTmpPtr, expPtr, validRows, validCols, srcCols, expColStride);
    } else if (totalGroups >= 16u) {
        CalcQuantizedFP8Values_2D_Packed_Rows<T, true, true>(
            srcPtr, scalingPtr, dstPtr, maxTmpPtr, expPtr, validRows, validCols, srcCols, expColStride);
    } else {
        CalcQuantizedFP8Values_2D_Packed_Rows<T, true, false>(
            srcPtr, scalingPtr, dstPtr, maxTmpPtr, expPtr, validRows, validCols, srcCols, expColStride);
    }
}

// Broadcast FP32 exponent/scaling constants for NV or OCP 2D packed extraction.
template <QuantScaleAlg scale_alg>
PTO_INTERNAL void InitF32ExpScalingCtx(
    vector_s32& vb32_exp_mask, vector_s32& vb32_mantissa_mask, vector_s32& vb32_b8_nan, vector_s32& vb32_f32_nan,
    vector_s32& vb32_b8_emax, vector_s32& vb32_exp_max, vector_s32& vb32_recip_min_scale, vector_s32& vb32_b8_exp_fe,
    vector_s32& vb32_f32_min_rcp, vector_s32& vb32_zero)
{
    vbr(vb32_exp_mask, 0x7F800000);
    vbr(vb32_mantissa_mask, 0x007FFFFF);
    vbr(vb32_b8_nan, 0xFF);
    vbr(vb32_zero, 0);
    if constexpr (scale_alg == QuantScaleAlg::NV) {
        vbr(vb32_b8_exp_fe, 0xFE);
        vbr(vb32_f32_nan, NvMxFp8E4M3Spec::f32SpecialScaleBits);
        vbr(vb32_f32_min_rcp, 0x00400000);
    } else {
        vbr(vb32_f32_nan, 0x7FC00000);
        vbr(vb32_b8_emax, OcpMxFp8E4M3Spec::f32Emax);
        vbr(vb32_exp_max, 0xFE);
        vbr(vb32_recip_min_scale, 0x7F000000);
    }
}

// Per-group NV FP32 exponent and reciprocal scaling on a broadcast-loaded group maximum.
template <typename NvFormatSpec>
PTO_INTERNAL void ComputeF32ExpScalingNV(
    vector_s32& vb32_shared_exp, vector_s32& vb32_scaling, vector_f32& vb32_max, MaskReg& preg_b32,
    vector_s32& vb32_exp_mask, vector_s32& vb32_mantissa_mask, vector_s32& vb32_b8_exp_fe, vector_s32& vb32_b8_nan,
    vector_s32& vb32_f32_nan, vector_s32& vb32_f32_min_rcp)
{
    constexpr int shr = 23;
    vector_s32 vb32_exponent, vb32_mantissa, vb32_shared_exp_inc;
    vector_bool preg_exp_ff, preg_inf, preg_nan, preg_round_normal, preg_round_subnormal, preg_round_up;
    vector_bool preg_exp_gt_zero, preg_exp_lt_max, preg_exp_eq_zero, preg_mant_gt_zero, preg_mant_eq_zero;
    vector_bool preg_mant_gt_half_subnormal;
    vmuls(vb32_max, vb32_max, NvFormatSpec::descaleMultiplier, preg_b32, MODE_ZEROING);
    vand(vb32_exponent, (vector_s32&)vb32_max, vb32_exp_mask, preg_b32, MODE_ZEROING);
    vand(vb32_mantissa, (vector_s32&)vb32_max, vb32_mantissa_mask, preg_b32, MODE_ZEROING);
    vshrs(vb32_exponent, vb32_exponent, shr, preg_b32, MODE_ZEROING);
    vb32_shared_exp = vb32_exponent;
    vadds(vb32_shared_exp_inc, vb32_shared_exp, 1, preg_b32, MODE_ZEROING);
    vcmps_ne(preg_mant_gt_zero, vb32_mantissa, 0, preg_b32);
    vcmps_gt(preg_exp_gt_zero, vb32_exponent, 0, preg_b32);
    vcmps_lt(preg_exp_lt_max, vb32_exponent, 0xFE, preg_b32);
    vcmps_eq(preg_exp_eq_zero, vb32_exponent, 0, preg_b32);
    pand(preg_round_normal, preg_mant_gt_zero, preg_exp_gt_zero, preg_b32);
    pand(preg_round_normal, preg_round_normal, preg_exp_lt_max, preg_b32);
    vcmps_gt(preg_mant_gt_half_subnormal, vb32_mantissa, 0x00400000, preg_b32);
    pand(preg_round_subnormal, preg_mant_gt_half_subnormal, preg_exp_eq_zero, preg_b32);
    por(preg_round_up, preg_round_normal, preg_round_subnormal, preg_b32);
    vsel(vb32_shared_exp, vb32_shared_exp_inc, vb32_shared_exp, preg_round_up);
    vsub(vb32_scaling, vb32_b8_exp_fe, vb32_shared_exp, preg_b32);
    vshls((vector_u32&)vb32_scaling, (vector_u32&)vb32_scaling, shr, preg_b32, MODE_ZEROING);
    vcmps_eq(preg_exp_ff, vb32_exponent, 0xFF, preg_b32);
    pnot(preg_mant_eq_zero, preg_mant_gt_zero, preg_b32);
    pand(preg_inf, preg_exp_ff, preg_mant_eq_zero, preg_b32);
    pand(preg_nan, preg_exp_ff, preg_mant_gt_zero, preg_b32);
    vsel(vb32_scaling, vb32_f32_min_rcp, vb32_scaling, preg_inf);
    vsel(vb32_shared_exp, vb32_b8_exp_fe, vb32_shared_exp, preg_inf);
    vsel(vb32_scaling, vb32_f32_nan, vb32_scaling, preg_nan);
    vsel(vb32_shared_exp, vb32_b8_nan, vb32_shared_exp, preg_nan);
}

// OCP per-group f32 exponent+scaling: shared_exp = exp -
// emax, subnormal clamp, NaN sentinel. Takes the already
// broadcast-loaded vb32_max.
PTO_INTERNAL void ComputeF32ExpScalingOCP(
    vector_s32& vb32_shared_exp, vector_s32& vb32_scaling, vector_f32& vb32_max, MaskReg& preg_b32,
    vector_s32& vb32_exp_mask, vector_s32& vb32_mantissa_mask, vector_s32& vb32_b8_emax, vector_s32& vb32_exp_max,
    vector_s32& vb32_recip_min_scale, vector_s32& vb32_f32_nan, vector_s32& vb32_b8_nan, vector_s32& vb32_zero)
{
    constexpr int shr = 23;
    constexpr int32_t f32Emax = OcpMxFp8E4M3Spec::f32Emax;
    vector_s32 vb32_exponent, vb32_mantissa;
    vector_bool preg_special, preg_nan, preg_min_scale;
    vand((vector_s32&)vb32_exponent, (vector_s32&)vb32_max, vb32_exp_mask, preg_b32, MODE_ZEROING);
    vand((vector_s32&)vb32_mantissa, (vector_s32&)vb32_max, vb32_mantissa_mask, preg_b32, MODE_ZEROING);
    vshrs((vector_s32&)vb32_exponent, (vector_s32&)vb32_exponent, shr, preg_b32, MODE_ZEROING);
    vsub((vector_u32&)vb32_shared_exp, (vector_u32&)vb32_exponent, (vector_u32&)vb32_b8_emax, preg_b32);
    vsub((vector_s32&)vb32_scaling, (vector_s32&)vb32_exp_max, (vector_s32&)vb32_shared_exp, preg_b32);
    vshls((vector_u32&)vb32_scaling, (vector_u32&)vb32_scaling, shr, preg_b32, MODE_ZEROING);
    vcmps_le(preg_min_scale, (vector_s32&)vb32_exponent, f32Emax, preg_b32);
    vsel(vb32_scaling, vb32_recip_min_scale, vb32_scaling, preg_min_scale);
    vsel(vb32_shared_exp, vb32_zero, vb32_shared_exp, preg_min_scale);
    vcmps_eq(preg_special, (vector_s32&)vb32_exponent, 0xFF, preg_b32);
    vcmps_ne(preg_nan, (vector_s32&)vb32_mantissa, 0, preg_special);
    vsel(vb32_scaling, vb32_f32_nan, vb32_scaling, preg_nan);
    vsel(vb32_shared_exp, vb32_b8_nan, vb32_shared_exp, preg_nan);
}

template <QuantScaleAlg scale_alg>
PTO_INTERNAL void ExtractB8ExponentAndScalingF32_2D_Packed(
    __ubuf__ float* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ float* scalingPtr, unsigned validRows,
    unsigned validGroupsPerRow, unsigned expColStride)
{
    vector_s32 vb32_exp_mask, vb32_mantissa_mask, vb32_b8_nan, vb32_f32_nan, vb32_b8_emax, vb32_exp_max;
    vector_s32 vb32_recip_min_scale, vb32_b8_exp_fe, vb32_f32_min_rcp, vb32_zero;
    InitF32ExpScalingCtx<scale_alg>(
        vb32_exp_mask, vb32_mantissa_mask, vb32_b8_nan, vb32_f32_nan, vb32_b8_emax, vb32_exp_max, vb32_recip_min_scale,
        vb32_b8_exp_fe, vb32_f32_min_rcp, vb32_zero);
    uint32_t one = 1;
    MaskReg preg_b32 = CreatePredicate<float>(one);
    UnalignReg ureg_exp;
    UnalignReg ureg_scaling;
    __ubuf__ float* scaleWritePtr = scalingPtr;
    for (uint16_t row = 0; row < (uint16_t)validRows; ++row) {
        __ubuf__ float* maxReadPtr = maxPtr + (uint32_t)row * validGroupsPerRow;
        __ubuf__ uint8_t* expWritePtr = expPtr + (uint32_t)row * expColStride;
        for (uint16_t group = 0; group < (uint16_t)validGroupsPerRow; ++group) {
            vector_f32 vb32_max;
            vector_s32 vb32_shared_exp, vb32_scaling;
            vlds((vector_s32&)vb32_max, (__ubuf__ int32_t*)(maxReadPtr + group), 0, BRC_B32);
            if constexpr (scale_alg == QuantScaleAlg::NV)
                ComputeF32ExpScalingNV<NvMxFp8E4M3Spec>(
                    vb32_shared_exp, vb32_scaling, vb32_max, preg_b32, vb32_exp_mask, vb32_mantissa_mask,
                    vb32_b8_exp_fe, vb32_b8_nan, vb32_f32_nan, vb32_f32_min_rcp);
            else
                ComputeF32ExpScalingOCP(
                    vb32_shared_exp, vb32_scaling, vb32_max, preg_b32, vb32_exp_mask, vb32_mantissa_mask, vb32_b8_emax,
                    vb32_exp_max, vb32_recip_min_scale, vb32_f32_nan, vb32_b8_nan, vb32_zero);
            vstus(ureg_exp, 1, (RegTensor<uint8_t>&)vb32_shared_exp, expWritePtr, POST_UPDATE);
            vstus(ureg_scaling, 1, (vector_f32&)vb32_scaling, scaleWritePtr, POST_UPDATE);
        }
        vstas(ureg_exp, expWritePtr, 0, POST_UPDATE);
    }
    vstas(ureg_scaling, scaleWritePtr, 0, POST_UPDATE);
}

template <QuantScaleAlg scale_alg>
PTO_INTERNAL void TQuant_MXFP8_F32_2D_Flat(
    __ubuf__ float* srcPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ float* maxPtr,
    __ubuf__ float* scalingPtr, unsigned validRows, unsigned srcCols, unsigned groupsPerRow, unsigned expColStride,
    MaskReg& pregLower32, MaskReg& pregUpper32)
{
    constexpr uint32_t elementsPerRepeat = CCE_VL / sizeof(float);
    uint32_t totalElems = (uint32_t)validRows * srcCols;
    uint32_t totalGroups = totalElems / 32u;
    uint16_t totalVls = static_cast<uint16_t>(CeilDivision(totalElems, elementsPerRepeat));
    ReduceMxF32AbsMaxFlat(
        srcPtr, maxPtr, totalElems, totalVls, elementsPerRepeat, pregLower32, pregUpper32, totalElems <= 1024u);
    mem_bar(VST_VLD);
    bool packedExp = (expColStride == groupsPerRow);
    __ubuf__ uint8_t* packedExpPtr = packedExp ? expPtr : (__ubuf__ uint8_t*)maxPtr;
    unsigned expLoopCount = CeilDivision(totalGroups, elementsPerRepeat);
    if constexpr (scale_alg == QuantScaleAlg::NV) {
        ExtractB8ExponentAndScalingNV<false>(
            maxPtr, packedExpPtr, scalingPtr, expLoopCount, totalGroups, elementsPerRepeat);
    } else {
        ExtractB8ExponentAndScaling<false>(
            maxPtr, packedExpPtr, scalingPtr, expLoopCount, totalGroups, elementsPerRepeat);
    }
    if (!packedExp) {
        mem_bar(VST_VLD);
        if (expColStride % 32u == 0) {
            CopyExponentRows<true>(packedExpPtr, expPtr, validRows, groupsPerRow, expColStride);
        } else {
            CopyExponentRows<false>(packedExpPtr, expPtr, validRows, groupsPerRow, expColStride);
        }
    }
    mem_bar(VST_VLD);
    CalcQuantizedFP8Values_CompactScale(
        srcPtr, scalingPtr, dstPtr, totalVls, elementsPerRepeat, totalElems, pregLower32, pregUpper32);
}

template <QuantScaleAlg scale_alg>
PTO_INTERNAL void TQuant_MXFP8_F32_2D(
    __ubuf__ float* srcPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ float* maxPtr,
    __ubuf__ float* scalingPtr, unsigned validRows, unsigned validCols, unsigned srcCols, unsigned expColStride)
{
    constexpr uint32_t kGroupSize = 32;
    constexpr uint32_t elementsPerRepeat = CCE_VL / sizeof(float);
    uint32_t groupsPerRow = CeilDivision((uint32_t)validCols, kGroupSize);
    MaskReg preg_lower32 = pset_b32(PAT_VL32), preg_upper32, preg_ALL = pset_b32(PAT_ALL);
    pxor(preg_upper32, preg_ALL, preg_lower32, preg_ALL);
    if ((validCols == srcCols) && (srcCols % kGroupSize == 0)) {
        TQuant_MXFP8_F32_2D_Flat<scale_alg>(
            srcPtr, expPtr, dstPtr, maxPtr, scalingPtr, validRows, srcCols, groupsPerRow, expColStride, preg_lower32,
            preg_upper32);
        return;
    }
    uint16_t vlCountPerRow = static_cast<uint16_t>(CeilDivision((uint32_t)validCols, elementsPerRepeat));
    for (uint16_t row = 0; row < (uint16_t)validRows; ++row) {
        AbsReduceMax_Naive(
            srcPtr + (uint32_t)row * srcCols, maxPtr + (uint32_t)row * groupsPerRow, validCols, vlCountPerRow,
            elementsPerRepeat, preg_lower32, preg_upper32);
    }
    mem_bar(VST_VLD);
    ExtractB8ExponentAndScalingF32_2D_Packed<scale_alg>(
        maxPtr, expPtr, scalingPtr, validRows, groupsPerRow, expColStride);
    mem_bar(VST_VLD);
    for (uint16_t row = 0; row < (uint16_t)validRows; ++row) {
        CalcQuantizedFP8Values(
            srcPtr + (uint32_t)row * srcCols, scalingPtr + (uint32_t)row * groupsPerRow,
            dstPtr + (uint32_t)row * srcCols, vlCountPerRow, elementsPerRepeat, validCols, preg_lower32, preg_upper32);
    }
}

// 2D-strided B16 -> MXFP8 entry writing E8M0 with row stride expColStride.
template <QuantScaleAlg scale_alg, typename T>
PTO_INTERNAL void TQuant_MXFP8_B16_2D(
    __ubuf__ T* srcPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ T* maxPtr, __ubuf__ T* scalingPtr,
    unsigned validRows, unsigned validCols, unsigned srcCols, unsigned expColStride)
{
    uint32_t groupsPerRow = CeilDivision((uint32_t)validCols, 32u);
    const bool flat = (validCols == srcCols) && (srcCols % 32u == 0);

    if (flat) {
        uint32_t totalElems = (uint32_t)validRows * srcCols;
        uint16_t vlCount = (uint16_t)CeilDivision(totalElems, (uint32_t)(CCE_VL / sizeof(T)));
        ReduceMxB16AbsMaxFlat<scale_alg, T, true>(srcPtr, maxPtr, vlCount, totalElems);
    } else {
        AbsReduceMax_b16_ND_2D_Packed<scale_alg, T, false>(srcPtr, maxPtr, validRows, validCols, srcCols);
    }
    mem_bar(VST_VLD);
    ExtractB8ExponentAndScaling_2D_Packed<scale_alg, T>(
        maxPtr, expPtr, scalingPtr, validRows, groupsPerRow, expColStride);
    mem_bar(VST_VLD);
    if (flat) {
        CalcQuantizedFP8Values<T>(srcPtr, scalingPtr, dstPtr, (uint32_t)validRows * srcCols);
    } else {
        CalcQuantizedFP8Values_2D_Packed<T>(
            srcPtr, scalingPtr, dstPtr, maxPtr, expPtr, validRows, validCols, srcCols, expColStride);
    }
}

// 2D-strided B16 -> MXFP8 path for flat-exp tiles: per-row max, then aligned 2D or flat
// extract/quantize depending on srcCols alignment and scale algorithm.
template <QuantScaleAlg scale_alg, typename T>
PTO_INTERNAL void TQuant_MXFP8_B16_2D(
    __ubuf__ T* srcPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ T* maxPtr, __ubuf__ T* scalingPtr,
    unsigned exp_loop_count, uint32_t numGroups, uint32_t total_elements_count, unsigned validRows, unsigned validCols,
    unsigned srcCols)
{
    AbsReduceMax_b16_ND_2D<T, false>(srcPtr, maxPtr, validRows, validCols, srcCols);
    mem_bar(VST_VLD);
    if constexpr (scale_alg == QuantScaleAlg::NV) {
        ExtractB8ExponentAndScalingNV(maxPtr, expPtr, scalingPtr, exp_loop_count, numGroups);
        mem_bar(VST_VLD);
        CalcQuantizedFP8Values(srcPtr, scalingPtr, dstPtr, total_elements_count);
    } else if (srcCols % 512 == 0) {
        ExtractB8ExponentAndScaling_2D<T>(maxPtr, expPtr, scalingPtr, validRows, validCols, srcCols);
        mem_bar(VST_VLD);
        CalcQuantizedFP8Values_2D<T>(srcPtr, scalingPtr, dstPtr, validRows, validCols, srcCols);
    } else {
        ExtractB8ExponentAndScaling(maxPtr, expPtr, scalingPtr, exp_loop_count, numGroups);
        mem_bar(VST_VLD);
        CalcQuantizedFP8Values(srcPtr, scalingPtr, dstPtr, total_elements_count);
    }
}

template <QuantScaleAlg scale_alg, typename T>
PTO_INTERNAL void TQuant_MXFP8_B16(
    __ubuf__ T* srcPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ T* maxPtr, __ubuf__ T* scalingPtr,
    uint16_t vl_count, unsigned exp_loop_count, uint32_t numGroups, uint32_t total_elements_count, unsigned validRows,
    unsigned validCols, unsigned srcCols)
{
    __ubuf__ T* maxPtr_backup = maxPtr;
    // ZeroPadSourceTile already zeroed [validCols, srcCols); when every group is valid,
    // all three stages can run flat across the padded buffer.
    const bool canRunFlat = (validCols == srcCols) || ((srcCols % 32u == 0) && (validCols + 32u > srcCols));
    if (canRunFlat) {
        ReduceMxB16AbsMaxFlat<scale_alg>(srcPtr, maxPtr, vl_count, total_elements_count);
        mem_bar(VST_VLD);
        maxPtr = maxPtr_backup;
        constexpr uint32_t kSplitAlignGroups = (scale_alg == QuantScaleAlg::NV) ? 128u : 256u;
        if constexpr (std::is_same<T, bfloat16_t>::value) {
            if (maxPtr != scalingPtr && numGroups >= kSplitAlignGroups && (numGroups % kSplitAlignGroups == 0) &&
                total_elements_count == numGroups * 32u) {
                if constexpr (scale_alg == QuantScaleAlg::NV) {
                    ExtractMxNvExponentAndSplitDoubledScaling<NvMxFp8E4M3Spec>(maxPtr, expPtr, scalingPtr, numGroups);
                } else {
                    ExtractMxOcpExponentAndSplitDoubledScaling<OcpMxFp8E4M3Spec>(maxPtr, expPtr, scalingPtr, numGroups);
                }
                mem_bar(VST_VLD);
                uint16_t halfWindows = static_cast<uint16_t>((total_elements_count / 256u) / 2u);
                uint32_t halfElems = (uint32_t)halfWindows * 256u;
                CalcQuantizedFP8Values_Bf16_PairLeafRange(srcPtr, scalingPtr, dstPtr, halfWindows);
                CalcQuantizedFP8Values_Bf16_PairLeafRange(srcPtr + halfElems, maxPtr, dstPtr + halfElems, halfWindows);
                return;
            }
        }
        if constexpr (scale_alg == QuantScaleAlg::NV)
            ExtractB8ExponentAndScalingNV(maxPtr, expPtr, scalingPtr, exp_loop_count, numGroups);
        else
            ExtractB8ExponentAndScaling(maxPtr, expPtr, scalingPtr, exp_loop_count, numGroups);
        mem_bar(VST_VLD);
        CalcQuantizedFP8Values(srcPtr, scalingPtr, dstPtr, total_elements_count);
    } else {
        TQuant_MXFP8_B16_2D<scale_alg, T>(
            srcPtr, expPtr, dstPtr, maxPtr_backup, scalingPtr, exp_loop_count, numGroups, total_elements_count,
            validRows, validCols, srcCols);
    }
}

template <QuantScaleAlg scale_alg, typename T>
PTO_INTERNAL void TQuant_MXFP4_E2M1_B16(
    __ubuf__ T* srcPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ T* maxPtr, __ubuf__ T* scalingPtr,
    uint16_t vl_count, unsigned exp_loop_count, uint32_t numGroups, uint32_t total_elements_count)
{
    ReduceMxB16AbsMaxFlat<scale_alg>(srcPtr, maxPtr, vl_count, total_elements_count);
    mem_bar(VST_VLD);
    if constexpr (scale_alg == QuantScaleAlg::NV)
        ExtractE2M1ExponentAndScalingNV(maxPtr, expPtr, scalingPtr, exp_loop_count, numGroups);
    else
        ExtractE2M1ExponentAndScaling(maxPtr, expPtr, scalingPtr, exp_loop_count, numGroups);
    mem_bar(VST_VLD);
    if constexpr (std::is_same<T, half>::value)
        CalcQuantizedFP4E2M1Values_Half(srcPtr, scalingPtr, dstPtr, numGroups);
    else
        CalcQuantizedFP4E2M1Values_Bf16_A5(srcPtr, scalingPtr, dstPtr, numGroups);
}

// Copy one window of packed B16 scales into an aligned scratch buffer for E2B_B16.
template <typename T>
PTO_INTERNAL void StageScaleWindow(__ubuf__ T* packedScalingPtr, __ubuf__ T* scaleTmpPtr, unsigned groupCount)
{
    uint32_t count = groupCount;
    MaskReg preg_scale = CreatePredicate<T>(count);
    RegTensor<T> v_scale;
    UnalignReg ureg;
    vldas(ureg, packedScalingPtr);
    vldus(v_scale, ureg, packedScalingPtr);
    vsts((vector_u16&)v_scale, (__ubuf__ uint16_t*)scaleTmpPtr, 0, NORM_B16, preg_scale);
}

template <typename T>
PTO_INTERNAL void QuantizeFp4RowWindowTyped(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, vector_u32& vLo16Mask, vector_u32& vHi16Mask,
    vector_u32& vBit16, MaskReg& pregB16, MaskReg& pregB32, MaskReg& pregB8)
{
    if constexpr (std::is_same<T, half>::value) {
        CalcQuantizedFP4E2M1Values_Half_RowWindowMask(
            srcPtr, scalingPtr, dstPtr, vLo16Mask, vHi16Mask, vBit16, pregB16, pregB32, pregB8);
    } else {
        (void)vLo16Mask;
        (void)vHi16Mask;
        (void)vBit16;
        CalcQuantizedFP4E2M1Values_Bf16_RowWindowMask(srcPtr, scalingPtr, dstPtr, pregB16, pregB32, pregB8);
    }
}

// Per-row MXFP4 quantization for 32 B-aligned destination rows using hoisted PAT_ALL
// and tail predicates (staging row scales once per row when StageScales is true).
template <typename T, unsigned SrcCols, unsigned DstRowStrideBytes, bool StageScales, bool FastStage>
PTO_INTERNAL void CalcQuantizedFP4E2M1Values_2D_Rows(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ T* scaleTmpPtr, unsigned validRows,
    unsigned validCols)
{
    constexpr uint32_t kGroupSize = 32;
    constexpr uint32_t kPackedBytesPerGroup = kGroupSize / 2;
    uint32_t groupsPerRow = CeilDivision((uint32_t)validCols, kGroupSize);
    uint16_t fullWindows = static_cast<uint16_t>(groupsPerRow / 8u);
    uint32_t tailGroupBase = (uint32_t)fullWindows * 8u;
    uint32_t tailB16Lanes = (groupsPerRow - tailGroupBase) * 16u;
    uint32_t tailB32Lanes = (groupsPerRow - tailGroupBase) * 8u;
    MaskReg pregB16 = pset_b16(PAT_ALL), pregB32 = pset_b32(PAT_ALL), pregB8 = pset_b8(PAT_ALL);
    MaskReg pregTailB16 = CreatePredicate<T>(tailB16Lanes);
    MaskReg pregTailB32 = CreatePredicate<uint32_t>(tailB32Lanes);
    vector_u32 v_lo16_mask, v_hi16_mask, v_bit16;
    if constexpr (std::is_same<T, half>::value) {
        vbr(v_lo16_mask, (uint32_t)0x0000FFFFu);
        vbr(v_hi16_mask, (uint32_t)0xFFFF0000u);
        vbr(v_bit16, (uint32_t)0x00010000u);
    }
    for (uint16_t row = 0; row < (uint16_t)validRows; ++row) {
        __ubuf__ T* srcRow = srcPtr + (uint32_t)row * SrcCols;
        __ubuf__ T* scaleRow = scalingPtr + (uint32_t)row * groupsPerRow;
        __ubuf__ uint8_t* dstRow = dstPtr + (uint32_t)row * DstRowStrideBytes;
        __ubuf__ T* rowScales = scaleRow;
        if constexpr (StageScales) {
            StageRowScales<T, FastStage>(scaleRow, scaleTmpPtr, groupsPerRow, pregB16);
            rowScales = scaleTmpPtr;
        }
        for (uint16_t w = 0; w < fullWindows; ++w) {
            uint32_t g = (uint32_t)w * 8u;
            QuantizeFp4RowWindowTyped<T>(
                srcRow + g * kGroupSize, rowScales + g, dstRow + g * kPackedBytesPerGroup, v_lo16_mask, v_hi16_mask,
                v_bit16, pregB16, pregB32, pregB8);
        }
        if constexpr (StageScales) {
            QuantizeFp4RowWindowTyped<T>(
                srcRow + tailGroupBase * kGroupSize, rowScales + tailGroupBase,
                dstRow + tailGroupBase * kPackedBytesPerGroup, v_lo16_mask, v_hi16_mask, v_bit16, pregTailB16,
                pregTailB32, pregB8);
        }
    }
}

template <typename T>
PTO_INTERNAL void StageAndQuantizeFp4UnalignedWindow(
    __ubuf__ T* srcRow, __ubuf__ T* scaleRow, __ubuf__ uint8_t* dstRow, __ubuf__ T* scaleTmpPtr, uint32_t groupBase,
    uint32_t groupCount)
{
    constexpr uint32_t kGroupSize = 32;
    constexpr uint32_t kPackedBytesPerGroup = kGroupSize / 2;
    StageScaleWindow(scaleRow + groupBase, scaleTmpPtr, groupCount);
    mem_bar(VST_VLD);
    if constexpr (std::is_same<T, half>::value) {
        CalcQuantizedFP4E2M1Values_Half<false>(
            srcRow + groupBase * kGroupSize, scaleTmpPtr, dstRow + groupBase * kPackedBytesPerGroup, groupCount);
    } else {
        CalcQuantizedFP4E2M1Values_Bf16_A5<false>(
            srcRow + groupBase * kGroupSize, scaleTmpPtr, dstRow + groupBase * kPackedBytesPerGroup, groupCount);
    }
}

// Quantize of the padded path (validCols != SrcCols), per row. With a destination row stride that
// is a multiple of 32 every window takes the masked leaf above.
template <typename T, unsigned SrcCols, unsigned DstRowStrideBytes>
PTO_INTERNAL void CalcQuantizedFP4E2M1Values_2D_Packed(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ T* scaleTmpPtr,
    __ubuf__ uint8_t* expPtr, unsigned validRows, unsigned validCols, unsigned expColStride)
{
    uint32_t groupsPerRow = CeilDivision((uint32_t)validCols, 32u);
    if constexpr (DstRowStrideBytes % 32 == 0) {
        uint32_t totalGroups = (uint32_t)validRows * groupsPerRow;
        if (groupsPerRow % 8u == 0) {
            CalcQuantizedFP4E2M1Values_2D_Rows<T, SrcCols, DstRowStrideBytes, false, true>(
                srcPtr, scalingPtr, dstPtr, scaleTmpPtr, validRows, validCols);
        } else if (totalGroups >= 16u) {
            CalcQuantizedFP4E2M1Values_2D_Rows<T, SrcCols, DstRowStrideBytes, true, true>(
                srcPtr, scalingPtr, dstPtr, scaleTmpPtr, validRows, validCols);
        } else {
            CalcQuantizedFP4E2M1Values_2D_Rows<T, SrcCols, DstRowStrideBytes, true, false>(
                srcPtr, scalingPtr, dstPtr, scaleTmpPtr, validRows, validCols);
        }
        return;
    }
    (void)expPtr;
    (void)expColStride;
    constexpr uint32_t kGroupsPerWindow = 8;
    uint16_t fullWindows = static_cast<uint16_t>(groupsPerRow / kGroupsPerWindow);
    uint32_t tailBase = (uint32_t)fullWindows * kGroupsPerWindow;
    uint32_t tailGroups = groupsPerRow - tailBase;
    uint16_t hasTail = static_cast<uint16_t>(CeilDivision(groupsPerRow, kGroupsPerWindow) - fullWindows);
    for (uint16_t row = 0; row < (uint16_t)validRows; ++row) {
        __ubuf__ T* srcRow = srcPtr + (uint32_t)row * SrcCols;
        __ubuf__ T* scaleRow = scalingPtr + (uint32_t)row * groupsPerRow;
        __ubuf__ uint8_t* dstRow = dstPtr + (uint32_t)row * DstRowStrideBytes;
        for (uint16_t window = 0; window < fullWindows; ++window) {
            StageAndQuantizeFp4UnalignedWindow<T>(
                srcRow, scaleRow, dstRow, scaleTmpPtr, (uint32_t)window * kGroupsPerWindow, kGroupsPerWindow);
        }
        for (uint16_t t = 0; t < hasTail; ++t) {
            StageAndQuantizeFp4UnalignedWindow<T>(srcRow, scaleRow, dstRow, scaleTmpPtr, tailBase, tailGroups);
        }
    }
}

// 2D-strided B16 -> MXFP4 entry: runs flat Stage 1/3 when rows are contiguous and
// 32-aligned, and keeps per-row staging/scatter for padded or strided layouts.
template <QuantScaleAlg scale_alg, typename T, unsigned SrcCols, unsigned DstRowStrideBytes>
PTO_INTERNAL void TQuant_MXFP4_E2M1_B16_2D(
    __ubuf__ T* srcPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ T* maxPtr, __ubuf__ T* scalingPtr,
    unsigned validRows, unsigned validCols, unsigned expColStride)
{
    uint32_t groupsPerRow = CeilDivision((uint32_t)validCols, 32u);
    // The flat passes need adjacent rows in the source and in the packed output, and rows that
    // are a whole number of groups.
    constexpr bool flatLayout = (DstRowStrideBytes == SrcCols / 2) && (SrcCols % 32u == 0);
    const bool flat = flatLayout && (validCols == SrcCols);

    if (flat) {
        uint32_t totalElems = (uint32_t)validRows * (uint32_t)SrcCols;
        uint16_t vlCount = (uint16_t)CeilDivision(totalElems, (uint32_t)(CCE_VL / sizeof(T)));
        ReduceMxB16AbsMaxFlat<scale_alg, T, true>(srcPtr, maxPtr, vlCount, totalElems);
    } else {
        AbsReduceMax_b16_ND_2D_Packed<scale_alg, T, false>(srcPtr, maxPtr, validRows, validCols, SrcCols);
    }
    mem_bar(VST_VLD);
    ExtractE2M1ExponentAndScaling_2D_Packed<scale_alg, T>(
        maxPtr, expPtr, scalingPtr, validRows, groupsPerRow, expColStride);
    mem_bar(VST_VLD);
    if (flat) {
        uint32_t totalGroups = (uint32_t)validRows * groupsPerRow;
        if constexpr (std::is_same<T, half>::value) {
            CalcQuantizedFP4E2M1Values_Half(srcPtr, scalingPtr, dstPtr, totalGroups);
        } else {
            CalcQuantizedFP4E2M1Values_Bf16_A5(srcPtr, scalingPtr, dstPtr, totalGroups);
        }
    } else {
        CalcQuantizedFP4E2M1Values_2D_Packed<T, SrcCols, DstRowStrideBytes>(
            srcPtr, scalingPtr, dstPtr, maxPtr, expPtr, validRows, validCols, expColStride);
    }
}

template <typename T, unsigned StaticCols, bool HasTail>
PTO_INTERNAL void ZeroPadUnalignedMultiVL(
    __ubuf__ T* srcPtr, unsigned validRows, unsigned validCols, uint16_t fullPadVls, uint32_t tailPadCols,
    RegTensor<T>& vregZero)
{
    constexpr unsigned padElemPerRepeat = CCE_VL / sizeof(T);
    UnalignReg ureg_pad;
    for (uint16_t i = 0; i < (uint16_t)(validRows); ++i) {
        __ubuf__ T* pdst = srcPtr + (uint32_t)i * StaticCols + validCols;
        for (uint16_t j = 0; j < fullPadVls; ++j) {
            vstus(ureg_pad, padElemPerRepeat, vregZero, pdst, POST_UPDATE);
        }
        if constexpr (HasTail) {
            vstus(ureg_pad, tailPadCols, vregZero, pdst, POST_UPDATE);
        }
        vstas(ureg_pad, pdst, 0, POST_UPDATE);
    }
}

// Fallback zero-padding using vstus/vstas for cases where
// StaticCols doesn't divide VL. Must be called from inside a
// __VEC_SCOPE__.
template <typename T, unsigned StaticCols>
PTO_INTERNAL void ZeroPadColumns_Unaligned(__ubuf__ T* srcPtr, unsigned validRows, unsigned validCols)
{
    constexpr unsigned padElemPerRepeat = CCE_VL / sizeof(T);
    unsigned padCols = StaticCols - validCols;
    RegTensor<T> vreg_zero;
    MaskReg pg_all = TQuantPSetTyped<T>(PAT_ALL);
    vdup(vreg_zero, (T)0, pg_all, MODE_ZEROING);
    if (padCols <= padElemPerRepeat) {
        UnalignReg ureg_pad;
        for (uint16_t i = 0; i < (uint16_t)(validRows); ++i) {
            __ubuf__ T* pdst = srcPtr + (uint32_t)i * StaticCols + validCols;
            vstus(ureg_pad, padCols, vreg_zero, pdst, POST_UPDATE);
            vstas(ureg_pad, pdst, 0, POST_UPDATE);
        }
        return;
    }
    uint16_t fullPadVls = static_cast<uint16_t>(padCols / padElemPerRepeat);
    uint32_t tailPadCols = padCols - (uint32_t)fullPadVls * padElemPerRepeat;
    if (tailPadCols == 0u) {
        ZeroPadUnalignedMultiVL<T, StaticCols, false>(srcPtr, validRows, validCols, fullPadVls, 0u, vreg_zero);
    } else {
        ZeroPadUnalignedMultiVL<T, StaticCols, true>(srcPtr, validRows, validCols, fullPadVls, tailPadCols, vreg_zero);
    }
}

// Zero-pad source columns [validCols, StaticCols) for non-float tiles inside __VEC_SCOPE__.
template <typename T, unsigned StaticCols>
PTO_INTERNAL void ZeroPadSourceTile(__ubuf__ T* srcPtr, unsigned validRows, unsigned validCols)
{
    if constexpr (!std::is_same<T, float>::value) {
        if (validCols < StaticCols) {
            constexpr unsigned elemPerVL = CCE_VL / sizeof(T);
            if constexpr (elemPerVL % StaticCols == 0)
                ZeroPadColumns_VLAligned<T, StaticCols>(srcPtr, validRows, validCols);
            else
                ZeroPadColumns_Unaligned<T, StaticCols>(srcPtr, validRows, validCols);
            mem_bar(VST_VLD);
        }
    }
}

// TQUANT: FP32/BF16/FP16 -> MXFP8 (e4m3) quantization.
// Exp2DStrided keeps a 2D exp tile's row stride while
// max/scaling stay compact.
template <
    QuantScaleAlg scale_alg, bool Exp2DStrided = false, typename TileDataOut = void, typename TileDataSrc = void,
    typename TileDataExp = void, typename TileDataMax = void, typename TileDataScaling = void>
__tf__ PTO_INTERNAL void TQuant_MXFP8_Impl(
    typename TileDataOut::TileDType __out__ dst, typename TileDataExp::TileDType __out__ exp,
    typename TileDataMax::TileDType __out__ max, typename TileDataScaling::TileDType __out__ scaling,
    typename TileDataSrc::TileDType __in__ src, unsigned validRows, unsigned validCols)
{
    using OutT = typename TileDataOut::DType;
    using ExpT = typename TileDataExp::DType;
    using T = typename TileDataSrc::DType;
    __ubuf__ ExpT* expPtr = (__ubuf__ ExpT*)__cce_get_tile_ptr(exp);
    __ubuf__ T* maxPtr = (__ubuf__ T*)__cce_get_tile_ptr(max);
    __ubuf__ T* srcPtr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    __ubuf__ T* scalingPtr = (__ubuf__ T*)__cce_get_tile_ptr(scaling);
    __ubuf__ OutT* dstPtr = (__ubuf__ OutT*)__cce_get_tile_ptr(dst);

    __VEC_SCOPE__
    {
        ZeroPadSourceTile<T, TileDataSrc::Cols>(srcPtr, validRows, validCols);

        constexpr unsigned elemPerVL = CCE_VL / sizeof(T);
        uint32_t totalElems = validRows * (unsigned)TileDataSrc::Cols;
        uint16_t vlCount = CeilDivision(totalElems, elemPerVL);
        uint32_t numGroups = totalElems / 32;
        unsigned expLoopCount = CeilDivision(numGroups, elemPerVL);
        if constexpr (Exp2DStrided) {
            if constexpr (std::is_same<T, float>::value) {
                TQuant_MXFP8_F32_2D<scale_alg>(
                    srcPtr, (__ubuf__ uint8_t*)expPtr, (__ubuf__ uint8_t*)dstPtr, maxPtr, scalingPtr, validRows,
                    validCols, (unsigned)TileDataSrc::Cols, (unsigned)TileDataExp::Cols);
            } else {
                TQuant_MXFP8_B16_2D<scale_alg, T>(
                    srcPtr, (__ubuf__ uint8_t*)expPtr, (__ubuf__ uint8_t*)dstPtr, maxPtr, scalingPtr, validRows,
                    validCols, (unsigned)TileDataSrc::Cols, (unsigned)TileDataExp::Cols);
            }
        } else if constexpr (std::is_same<T, float>::value) {
            TQuant_MXFP8_F32<scale_alg, TileDataSrc::Rows, TileDataSrc::Cols>(
                srcPtr, (__ubuf__ uint8_t*)expPtr, (__ubuf__ uint8_t*)dstPtr, maxPtr, scalingPtr, vlCount, expLoopCount,
                numGroups, elemPerVL, totalElems, validRows, validCols);
        } else {
            TQuant_MXFP8_B16<scale_alg>(
                srcPtr, (__ubuf__ uint8_t*)expPtr, (__ubuf__ uint8_t*)dstPtr, maxPtr, scalingPtr, vlCount, expLoopCount,
                numGroups, totalElems, validRows, validCols, (unsigned)TileDataSrc::Cols);
        }
    }
}

template <
    QuantScaleAlg scale_alg, bool Exp2DStrided = false, typename TileDataOut = void, typename TileDataSrc = void,
    typename TileDataExp = void, typename TileDataMax = void, typename TileDataScaling = void>
__tf__ PTO_INTERNAL void TQuant_MXFP4_E2M1_Impl(
    typename TileDataOut::TileDType __out__ dst, typename TileDataExp::TileDType __out__ exp,
    typename TileDataMax::TileDType __out__ max, typename TileDataScaling::TileDType __out__ scaling,
    typename TileDataSrc::TileDType __in__ src, unsigned validRows, unsigned validCols)
{
    using T = typename TileDataSrc::DType;
    using ExpT = typename TileDataExp::DType;
    using OutT = typename TileDataOut::DType;
    __ubuf__ T* srcPtr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    __ubuf__ ExpT* expPtr = (__ubuf__ ExpT*)__cce_get_tile_ptr(exp);
    __ubuf__ OutT* dstPtr = (__ubuf__ OutT*)__cce_get_tile_ptr(dst);
    __ubuf__ T* maxPtr = (__ubuf__ T*)__cce_get_tile_ptr(max);
    __ubuf__ T* scalingPtr = (__ubuf__ T*)__cce_get_tile_ptr(scaling);

    __VEC_SCOPE__
    {
        ZeroPadSourceTile<T, TileDataSrc::Cols>(srcPtr, validRows, validCols);

        constexpr unsigned elemPerVL = CCE_VL / sizeof(T);
        uint32_t totalElems = validRows * (unsigned)TileDataSrc::Cols;
        uint16_t vlCount = CeilDivision(totalElems, elemPerVL);
        uint32_t numGroups = totalElems / 32;
        unsigned expLoopCount = CeilDivision(numGroups, elemPerVL);
        // The output may have a wider physical row than the packed input row.
        // Keep both strides in the tile types so address arithmetic is constant-folded.
        // A one-row output explicitly requests flat, compact storage across source rows.
        constexpr bool flatOutput = TileDataOut::Rows == 1;
        constexpr unsigned dstRowStrideBytes = flatOutput ? TileDataSrc::Cols / 2 : TileDataOut::RowStride / 2;
        constexpr bool packedRowsMatch = flatOutput || TileDataOut::RowStride == TileDataSrc::RowStride;
        if constexpr (Exp2DStrided || (!packedRowsMatch && TileDataSrc::Rows > 1)) {
            unsigned expColStride = Exp2DStrided ? TileDataExp::Cols : CeilDivision(validCols, 32u);
            TQuant_MXFP4_E2M1_B16_2D<scale_alg, T, TileDataSrc::Cols, dstRowStrideBytes>(
                srcPtr, (__ubuf__ uint8_t*)expPtr, (__ubuf__ uint8_t*)dstPtr, maxPtr, scalingPtr, validRows, validCols,
                expColStride);
        } else {
            TQuant_MXFP4_E2M1_B16<scale_alg>(
                srcPtr, (__ubuf__ uint8_t*)expPtr, (__ubuf__ uint8_t*)dstPtr, maxPtr, scalingPtr, vlCount, expLoopCount,
                numGroups, totalElems);
        }
    }
}

PTO_INTERNAL void QuantizeFp32PairToInt8Sym(
    __ubuf__ float* srcRow, __ubuf__ int8_t* dstRow, uint32_t elemOff, RegTensor<float>& vScale, MaskReg& pregB32All,
    MaskReg& pregB16All)
{
    RegTensor<float> v_even, v_odd;
    RegTensor<half> vh_even, vh_odd, vh_merged;
    RegTensor<int8_t> v_out_s8;
    vlds(v_even, v_odd, srcRow, elemOff, DINTLV_B32);
    vmul(v_even, v_even, vScale, pregB32All, MODE_ZEROING);
    vmul(v_odd, v_odd, vScale, pregB32All, MODE_ZEROING);
    vcvt(vh_even, v_even, pregB32All, ROUND_O, RS_ENABLE, PART_EVEN);
    vcvt(vh_odd, v_odd, pregB32All, ROUND_O, RS_ENABLE, PART_ODD);
    vor((vector_u16&)vh_merged, (vector_u16&)vh_even, (vector_u16&)vh_odd, pregB16All, MODE_ZEROING);
    vcvt(v_out_s8, vh_merged, pregB16All, ROUND_R, RS_ENABLE, PART_EVEN);
    vsts((vector_u16&)v_out_s8, (__ubuf__ uint16_t*)(dstRow + elemOff), 0, PK_B16, pregB16All);
}

template <uint32_t SrcCols, uint32_t DstCols>
PTO_INTERNAL void QuantizeFp32Rows128PairedToInt8Sym(
    __ubuf__ float* srcPtr, __ubuf__ int8_t* dstPtr, __ubuf__ float* scalePtr, unsigned validRows, MaskReg& pregB32All,
    MaskReg& pregB16All)
{
    uint16_t rowPairs = static_cast<uint16_t>(validRows / 2u);
    for (uint16_t rp = 0; rp < rowPairs; ++rp) {
        uint16_t r0 = static_cast<uint16_t>(rp * 2u);
        uint16_t r1 = static_cast<uint16_t>(r0 + 1u);
        RegTensor<float> v_scale0, v_scale1, v_even0, v_odd0, v_even1, v_odd1;
        RegTensor<half> vh_even0, vh_odd0, vh_merged0, vh_even1, vh_odd1, vh_merged1;
        RegTensor<int8_t> v_out_s8_0, v_out_s8_1;
        vlds(v_scale0, scalePtr, r0, BRC_B32);
        vlds(v_scale1, scalePtr, r1, BRC_B32);
        vlds(v_even0, v_odd0, srcPtr + (uint32_t)r0 * SrcCols, 0, DINTLV_B32);
        vlds(v_even1, v_odd1, srcPtr + (uint32_t)r1 * SrcCols, 0, DINTLV_B32);
        vmul(v_even0, v_even0, v_scale0, pregB32All, MODE_ZEROING);
        vmul(v_odd0, v_odd0, v_scale0, pregB32All, MODE_ZEROING);
        vmul(v_even1, v_even1, v_scale1, pregB32All, MODE_ZEROING);
        vmul(v_odd1, v_odd1, v_scale1, pregB32All, MODE_ZEROING);
        vcvt(vh_even0, v_even0, pregB32All, ROUND_O, RS_ENABLE, PART_EVEN);
        vcvt(vh_odd0, v_odd0, pregB32All, ROUND_O, RS_ENABLE, PART_ODD);
        vcvt(vh_even1, v_even1, pregB32All, ROUND_O, RS_ENABLE, PART_EVEN);
        vcvt(vh_odd1, v_odd1, pregB32All, ROUND_O, RS_ENABLE, PART_ODD);
        vor((vector_u16&)vh_merged0, (vector_u16&)vh_even0, (vector_u16&)vh_odd0, pregB16All, MODE_ZEROING);
        vor((vector_u16&)vh_merged1, (vector_u16&)vh_even1, (vector_u16&)vh_odd1, pregB16All, MODE_ZEROING);
        vcvt(v_out_s8_0, vh_merged0, pregB16All, ROUND_R, RS_ENABLE, PART_EVEN);
        vcvt(v_out_s8_1, vh_merged1, pregB16All, ROUND_R, RS_ENABLE, PART_EVEN);
        vsts((vector_u16&)v_out_s8_0, (__ubuf__ uint16_t*)(dstPtr + (uint32_t)r0 * DstCols), 0, PK_B16, pregB16All);
        vsts((vector_u16&)v_out_s8_1, (__ubuf__ uint16_t*)(dstPtr + (uint32_t)r1 * DstCols), 0, PK_B16, pregB16All);
    }
    uint16_t hasOddRow = static_cast<uint16_t>(validRows & 1u);
    for (uint16_t t = 0; t < hasOddRow; ++t) {
        uint16_t row = static_cast<uint16_t>(validRows - 1u);
        RegTensor<float> v_scale;
        vlds(v_scale, scalePtr, row, BRC_B32);
        QuantizeFp32PairToInt8Sym(
            srcPtr + (uint32_t)row * SrcCols, dstPtr + (uint32_t)row * DstCols, 0, v_scale, pregB32All, pregB16All);
    }
}

// TQUANT: FP32 -> INT8 symmetric using hoisted BRC_B32 scale, ROUND_O f32->f16,
// and paired DINTLV_B32 + PK_B16 stores (2-row unrolled for 128-column tiles).
template <typename TileDataOut, typename TileDataSrc, typename TileDataPara>
__tf__ PTO_INTERNAL void TQuant_Int8Sym(
    typename TileDataOut::TileDType __out__ dst, typename TileDataSrc::TileDType __in__ src,
    typename TileDataPara::TileDType __in__ scale, unsigned validRows, unsigned validCols)
{
    __ubuf__ float* srcPtr = (__ubuf__ float*)__cce_get_tile_ptr(src);
    __ubuf__ int8_t* dstPtr = (__ubuf__ int8_t*)__cce_get_tile_ptr(dst);
    __ubuf__ float* scalePtr = (__ubuf__ float*)__cce_get_tile_ptr(scale);
    constexpr uint32_t kPairElems = 2u * ELE_CNT_B32;
    uint16_t completePairs = static_cast<uint16_t>(validCols / kPairElems);
    uint32_t tailCols = validCols - (uint32_t)completePairs * kPairElems;
    uint16_t tailVls = static_cast<uint16_t>(CeilDivision(tailCols, ELE_CNT_B32));
    __VEC_SCOPE__
    {
        MaskReg preg_b32_all = pset_b32(PAT_ALL);
        MaskReg preg_b16_all = pset_b16(PAT_ALL);
        if (completePairs == 1u && tailVls == 0u) {
            QuantizeFp32Rows128PairedToInt8Sym<TileDataSrc::Cols, TileDataOut::Cols>(
                srcPtr, dstPtr, scalePtr, validRows, preg_b32_all, preg_b16_all);
        } else {
            for (uint16_t row = 0; row < (uint16_t)validRows; ++row) {
                RegTensor<float> v_scale;
                vlds(v_scale, scalePtr, row, BRC_B32);
                __ubuf__ float* srcRow = srcPtr + (uint32_t)row * TileDataSrc::Cols;
                __ubuf__ int8_t* dstRow = dstPtr + (uint32_t)row * TileDataOut::Cols;
                for (uint16_t p = 0; p < completePairs; ++p) {
                    QuantizeFp32PairToInt8Sym(
                        srcRow, dstRow, (uint32_t)p * kPairElems, v_scale, preg_b32_all, preg_b16_all);
                }
                uint32_t sreg = tailCols;
                uint32_t baseOff = (uint32_t)completePairs * kPairElems;
                for (uint16_t idx = 0; idx < tailVls; ++idx) {
                    RegTensor<float> v_input;
                    RegTensor<half> vb16;
                    RegTensor<int8_t> v_output_s8;
                    MaskReg preg_b32 = CreatePredicate<float>(sreg);
                    vlds(v_input, srcRow, baseOff + (uint32_t)idx * ELE_CNT_B32, NORM);
                    vmul(v_input, v_input, v_scale, preg_b32, MODE_ZEROING);
                    vcvt(vb16, v_input, preg_b32, ROUND_O, RS_ENABLE, PART_EVEN);
                    vcvt(v_output_s8, vb16, preg_b32, ROUND_R, RS_ENABLE, PART_EVEN);
                    vsts(v_output_s8, dstRow, baseOff + (uint32_t)idx * ELE_CNT_B32, PK4_B32, preg_b32);
                }
            }
        }
    }
}

PTO_INTERNAL void QuantizeFp32PairToInt8Asym(
    __ubuf__ float* srcRow, __ubuf__ uint8_t* dstRow, uint32_t elemOff, RegTensor<float>& vScale,
    RegTensor<float>& vOffset, MaskReg& pregB32All, MaskReg& pregB16All)
{
    RegTensor<float> v_even, v_odd;
    RegTensor<half> vh_even, vh_odd, vh_merged;
    RegTensor<uint8_t> v_out_u8;
    vlds(v_even, v_odd, srcRow, elemOff, DINTLV_B32);
    vmul(v_even, v_even, vScale, pregB32All, MODE_ZEROING);
    vmul(v_odd, v_odd, vScale, pregB32All, MODE_ZEROING);
    vadd(v_even, v_even, vOffset, pregB32All, MODE_ZEROING);
    vadd(v_odd, v_odd, vOffset, pregB32All, MODE_ZEROING);
    vcvt(vh_even, v_even, pregB32All, ROUND_O, RS_ENABLE, PART_EVEN);
    vcvt(vh_odd, v_odd, pregB32All, ROUND_O, RS_ENABLE, PART_ODD);
    vor((vector_u16&)vh_merged, (vector_u16&)vh_even, (vector_u16&)vh_odd, pregB16All, MODE_ZEROING);
    vcvt(v_out_u8, vh_merged, pregB16All, ROUND_R, RS_ENABLE, PART_EVEN);
    vsts((vector_u16&)v_out_u8, (__ubuf__ uint16_t*)(dstRow + elemOff), 0, PK_B16, pregB16All);
}

template <uint32_t SrcCols, uint32_t DstCols>
PTO_INTERNAL void QuantizeFp32Rows128PairedToInt8Asym(
    __ubuf__ float* srcPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ float* scalePtr, __ubuf__ float* offsetPtr,
    unsigned validRows, MaskReg& pregB32All, MaskReg& pregB16All)
{
    uint16_t rowPairs = static_cast<uint16_t>(validRows / 2u);
    for (uint16_t rp = 0; rp < rowPairs; ++rp) {
        uint16_t r0 = static_cast<uint16_t>(rp * 2u);
        uint16_t r1 = static_cast<uint16_t>(r0 + 1u);
        RegTensor<float> vb32_scale0, vb32_offset0, vb32_scale1, vb32_offset1;
        RegTensor<float> v_even0, v_odd0, v_even1, v_odd1;
        RegTensor<half> vh_even0, vh_odd0, vh_merged0, vh_even1, vh_odd1, vh_merged1;
        RegTensor<uint8_t> v_out_u8_0, v_out_u8_1;
        vlds(vb32_scale0, scalePtr, r0, BRC_B32);
        vlds(vb32_offset0, offsetPtr, r0, BRC_B32);
        vlds(vb32_scale1, scalePtr, r1, BRC_B32);
        vlds(vb32_offset1, offsetPtr, r1, BRC_B32);
        vlds(v_even0, v_odd0, srcPtr + (uint32_t)r0 * SrcCols, 0, DINTLV_B32);
        vlds(v_even1, v_odd1, srcPtr + (uint32_t)r1 * SrcCols, 0, DINTLV_B32);
        vmul(v_even0, v_even0, vb32_scale0, pregB32All, MODE_ZEROING);
        vmul(v_odd0, v_odd0, vb32_scale0, pregB32All, MODE_ZEROING);
        vmul(v_even1, v_even1, vb32_scale1, pregB32All, MODE_ZEROING);
        vmul(v_odd1, v_odd1, vb32_scale1, pregB32All, MODE_ZEROING);
        vadd(v_even0, v_even0, vb32_offset0, pregB32All, MODE_ZEROING);
        vadd(v_odd0, v_odd0, vb32_offset0, pregB32All, MODE_ZEROING);
        vadd(v_even1, v_even1, vb32_offset1, pregB32All, MODE_ZEROING);
        vadd(v_odd1, v_odd1, vb32_offset1, pregB32All, MODE_ZEROING);
        vcvt(vh_even0, v_even0, pregB32All, ROUND_O, RS_ENABLE, PART_EVEN);
        vcvt(vh_odd0, v_odd0, pregB32All, ROUND_O, RS_ENABLE, PART_ODD);
        vcvt(vh_even1, v_even1, pregB32All, ROUND_O, RS_ENABLE, PART_EVEN);
        vcvt(vh_odd1, v_odd1, pregB32All, ROUND_O, RS_ENABLE, PART_ODD);
        vor((vector_u16&)vh_merged0, (vector_u16&)vh_even0, (vector_u16&)vh_odd0, pregB16All, MODE_ZEROING);
        vor((vector_u16&)vh_merged1, (vector_u16&)vh_even1, (vector_u16&)vh_odd1, pregB16All, MODE_ZEROING);
        vcvt(v_out_u8_0, vh_merged0, pregB16All, ROUND_R, RS_ENABLE, PART_EVEN);
        vcvt(v_out_u8_1, vh_merged1, pregB16All, ROUND_R, RS_ENABLE, PART_EVEN);
        vsts((vector_u16&)v_out_u8_0, (__ubuf__ uint16_t*)(dstPtr + (uint32_t)r0 * DstCols), 0, PK_B16, pregB16All);
        vsts((vector_u16&)v_out_u8_1, (__ubuf__ uint16_t*)(dstPtr + (uint32_t)r1 * DstCols), 0, PK_B16, pregB16All);
    }
    uint16_t hasOddRow = static_cast<uint16_t>(validRows & 1u);
    for (uint16_t t = 0; t < hasOddRow; ++t) {
        uint16_t row = static_cast<uint16_t>(validRows - 1u);
        RegTensor<float> vb32_scale, vb32_offset;
        vlds(vb32_scale, scalePtr, row, BRC_B32);
        vlds(vb32_offset, offsetPtr, row, BRC_B32);
        QuantizeFp32PairToInt8Asym(
            srcPtr + (uint32_t)row * SrcCols, dstPtr + (uint32_t)row * DstCols, 0, vb32_scale, vb32_offset, pregB32All,
            pregB16All);
    }
}

// TQUANT: fp32 -> u8 conversion, Int8Asym.
// Hoists per-row scale/offset broadcasts, uses exact f32->f16 ROUND_O, and pairs 2 VLs
// via DINTLV_B32 + PK_B16 store (128 sequential bytes per store).
template <typename TileDataOut, typename TileDataSrc, typename TileDataPara>
__tf__ PTO_INTERNAL void TQuant_Int8Asym(
    typename TileDataOut::TileDType __out__ dst, typename TileDataSrc::TileDType __in__ src,
    typename TileDataPara::TileDType __in__ scale, typename TileDataPara::TileDType __in__ offset, unsigned validRows,
    unsigned validCols)
{
    __ubuf__ float* srcPtr = (__ubuf__ float*)__cce_get_tile_ptr(src);
    __ubuf__ uint8_t* dstPtr = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst);
    __ubuf__ float* scalePtr = (__ubuf__ float*)__cce_get_tile_ptr(scale);
    __ubuf__ float* offsetPtr = (__ubuf__ float*)__cce_get_tile_ptr(offset);
    constexpr uint32_t kPairElems = 2u * ELE_CNT_B32;
    uint16_t completePairs = static_cast<uint16_t>(validCols / kPairElems);
    uint32_t tailCols = validCols - (uint32_t)completePairs * kPairElems;
    uint16_t tailVls = static_cast<uint16_t>(CeilDivision(tailCols, ELE_CNT_B32));
    __VEC_SCOPE__
    {
        MaskReg preg_b32_all = pset_b32(PAT_ALL);
        MaskReg preg_b16_all = pset_b16(PAT_ALL);
        if (completePairs == 1u && tailVls == 0u) {
            QuantizeFp32Rows128PairedToInt8Asym<TileDataSrc::Cols, TileDataOut::Cols>(
                srcPtr, dstPtr, scalePtr, offsetPtr, validRows, preg_b32_all, preg_b16_all);
        } else {
            for (uint16_t row = 0; row < (uint16_t)validRows; ++row) {
                RegTensor<float> vb32_scale, vb32_offset;
                vlds(vb32_scale, scalePtr, row, BRC_B32);
                vlds(vb32_offset, offsetPtr, row, BRC_B32);
                __ubuf__ float* srcRow = srcPtr + (uint32_t)row * TileDataSrc::Cols;
                __ubuf__ uint8_t* dstRow = dstPtr + (uint32_t)row * TileDataOut::Cols;
                for (uint16_t p = 0; p < completePairs; ++p) {
                    QuantizeFp32PairToInt8Asym(
                        srcRow, dstRow, (uint32_t)p * kPairElems, vb32_scale, vb32_offset, preg_b32_all, preg_b16_all);
                }
                uint32_t sreg = tailCols;
                uint32_t baseOff = (uint32_t)completePairs * kPairElems;
                for (uint16_t idx = 0; idx < tailVls; ++idx) {
                    RegTensor<float> vb32_input;
                    RegTensor<half> vb16_output;
                    RegTensor<uint8_t> vb8_output;
                    MaskReg preg_b32 = CreatePredicate<float>(sreg);
                    vlds(vb32_input, srcRow, baseOff + (uint32_t)idx * ELE_CNT_B32, NORM);
                    vmul(vb32_input, vb32_input, vb32_scale, preg_b32, MODE_ZEROING);
                    vadd(vb32_input, vb32_input, vb32_offset, preg_b32, MODE_ZEROING);
                    vcvt(vb16_output, vb32_input, preg_b32, ROUND_O, RS_ENABLE, PART_EVEN);
                    vcvt(vb8_output, vb16_output, preg_b32, ROUND_R, RS_ENABLE, PART_EVEN);
                    vsts(vb8_output, dstRow, baseOff + (uint32_t)idx * ELE_CNT_B32, PK4_B32, preg_b32);
                }
            }
        }
    }
}
// Assumptions:
// 1) validRows is divisible by 32 (grpSize)
PTO_INTERNAL void StoreDnInterleavedExponentB16(
    __ubuf__ uint8_t* expPtr, RegTensor<uint16_t>& exp0, RegTensor<uint16_t>& exp1, uint32_t dstByteOffset,
    uint32_t elemCount)
{
    MaskReg preg = CreatePredicate<uint16_t>(elemCount);
    vshls(exp1, exp1, 8, preg, MODE_ZEROING);
    vor(exp0, exp0, exp1, preg, MODE_ZEROING);
    vsts(exp0, (__ubuf__ uint16_t*)expPtr, dstByteOffset / sizeof(uint16_t), NORM_B16, preg);
}

PTO_INTERNAL void StoreDnInterleavedExponentB32(
    __ubuf__ uint8_t* expPtr, vector_s32& exp0, vector_s32& exp1, uint32_t dstByteOffset, uint32_t elemCount)
{
    MaskReg preg = CreatePredicate<uint32_t>(elemCount);
    vshls((vector_u32&)exp1, (vector_u32&)exp1, 8, preg, MODE_ZEROING);
    vor((vector_u32&)exp0, (vector_u32&)exp0, (vector_u32&)exp1, preg, MODE_ZEROING);
    vsts((vector_u16&)exp0, (__ubuf__ uint16_t*)expPtr, dstByteOffset / sizeof(uint16_t), PK_B32, preg);
}

// Pack two linear FP32 DN exponent scratch rows into interleaved [pair, col, grp] bytes.
template <uint32_t StaticCols, uint32_t ExpStaticCols>
PTO_INTERNAL void WriteDnInterleavedExponentF32(
    __ubuf__ uint8_t* expScratch, __ubuf__ uint8_t* expPtr, unsigned validRows, unsigned validCols)
{
    constexpr uint32_t grpSize = 32;
    constexpr uint32_t bytesPerInputVL = CCE_VL / 2;
    constexpr uint32_t scratchRowStride = StaticCols * sizeof(float);
    uint16_t pairCount = validRows / (2 * grpSize);
    uint16_t storeVlCount = CeilDivision(validCols, bytesPerInputVL);
    for (uint16_t pair = 0; pair < pairCount; ++pair) {
        __ubuf__ uint8_t* expScratch0 = expScratch + pair * 2 * scratchRowStride;
        __ubuf__ uint8_t* expScratch1 = expScratch0 + scratchRowStride;
        uint32_t rem = validCols;
        for (uint16_t vl = 0; vl < storeVlCount; ++vl) {
            uint32_t off = vl * bytesPerInputVL;
            vector_u8 exp0, exp1;
            vlds(exp0, expScratch0, off, UNPK_B8);
            vlds(exp1, expScratch1, off, UNPK_B8);
            MaskReg preg = CreatePredicate<uint16_t>(rem);
            vshls((vector_u16&)exp1, (vector_u16&)exp1, 8, preg, MODE_ZEROING);
            vor((vector_u16&)exp0, (vector_u16&)exp0, (vector_u16&)exp1, preg, MODE_ZEROING);
            uint32_t dstByteOffset = pair * ExpStaticCols + 2 * off;
            vsts((vector_u16&)exp0, (__ubuf__ uint16_t*)expPtr, dstByteOffset / sizeof(uint16_t), NORM_B16, preg);
        }
    }
}

// Process two adjacent DN row groups as independent register streams. Besides
// hiding part of the exponent/scaling dependency chain, this writes the final
// interleaved E8M0 bytes during stage 2 and avoids a second pass over max.
template <typename Alg, typename T, typename QuantCtx>
PTO_INTERNAL void ExtractDnInterleavedPairVL(
    QuantCtx& ctx, __ubuf__ T* maxRow0, __ubuf__ T* maxRow1, __ubuf__ T* scalingRow0, __ubuf__ T* scalingRow1,
    __ubuf__ uint8_t* expPtr, uint32_t off, uint32_t dstByteOffset, uint32_t rem)
{
    constexpr bool isOcp = std::is_same<Alg, OcpF8E4M3Alg>::value || std::is_same<Alg, OcpF4E2M1Alg>::value;
    constexpr bool isFp8 = std::is_same<Alg, OcpF8E4M3Alg>::value || std::is_same<Alg, NvF8E4M3Alg>::value;
    if constexpr (isOcp) {
        using OcpSpec = std::conditional_t<isFp8, OcpMxFp8E4M3Spec, OcpMxFp4E2M1Spec>;
        RegTensor<uint16_t> exp0, exp1, scaling0, scaling1;
        vector_bool preg0, preg1;
        ComputeB16OcpExpAndScalingRegs<OcpSpec, T, false>(ctx, maxRow0, off, rem, exp0, scaling0, preg0);
        ComputeB16OcpExpAndScalingRegs<OcpSpec, T, false>(ctx, maxRow1, off, rem, exp1, scaling1, preg1);
        vsts(scaling0, (__ubuf__ uint16_t*)scalingRow0, off, NORM_B16, preg0);
        vsts(scaling1, (__ubuf__ uint16_t*)scalingRow1, off, NORM_B16, preg1);
        StoreDnInterleavedExponentB16(expPtr, exp0, exp1, dstByteOffset, rem);
    } else {
        using NvSpec = std::conditional_t<isFp8, NvMxFp8E4M3Spec, NvMxFp4E2M1Spec>;
        vector_s32 exp0, exp1, scaling0, scaling1;
        MaskReg preg;
        B16NvPredicateScratch scratch;
        ComputeB16NvExpAndScalingRegs<NvSpec, T>(ctx, maxRow0, off, rem, exp0, scaling0, preg, scratch);
        ComputeB16NvExpAndScalingRegs<NvSpec, T>(ctx, maxRow1, off, rem, exp1, scaling1, preg, scratch);
        vsts((vector_u16&)scaling0, (__ubuf__ uint16_t*)scalingRow0, off, PK_B32, preg);
        vsts((vector_u16&)scaling1, (__ubuf__ uint16_t*)scalingRow1, off, PK_B32, preg);
        StoreDnInterleavedExponentB32(expPtr, exp0, exp1, dstByteOffset, rem);
    }
}

template <typename Alg, typename T, typename QuantCtx>
PTO_INTERNAL void ExtractDnB16ExponentAndScalingVL(
    QuantCtx& ctx, __ubuf__ T* maxRow, __ubuf__ uint8_t* expRow, __ubuf__ T* scalingRow, uint32_t off,
    uint32_t remaining)
{
    constexpr bool isOcp = std::is_same<Alg, OcpF8E4M3Alg>::value || std::is_same<Alg, OcpF4E2M1Alg>::value;
    constexpr bool isFp8 = std::is_same<Alg, OcpF8E4M3Alg>::value || std::is_same<Alg, NvF8E4M3Alg>::value;
    if constexpr (isOcp) {
        using OcpSpec = std::conditional_t<isFp8, OcpMxFp8E4M3Spec, OcpMxFp4E2M1Spec>;
        ComputeB16OcpExpAndScaling<OcpSpec, T, false>(ctx, maxRow, expRow, scalingRow, off, remaining);
    } else {
        using NvSpec = std::conditional_t<isFp8, NvMxFp8E4M3Spec, NvMxFp4E2M1Spec>;
        ComputeB16NvExpAndScaling<NvSpec, T>(ctx, maxRow, expRow, scalingRow, off, remaining);
    }
}

template <typename T, typename ReduceVecType>
PTO_INTERNAL void InitDnAbsMax4(
    RegTensor<T>& value0, RegTensor<T>& value1, RegTensor<T>& value2, RegTensor<T>& value3, ReduceVecType& max0,
    ReduceVecType& max1, ReduceVecType& max2, ReduceVecType& max3, RegTensor<uint16_t>& absMask, MaskReg& preg)
{
    if constexpr (std::is_same<T, float>::value) {
        vabs((vector_f32&)max0, (vector_f32&)value0, preg);
        vabs((vector_f32&)max1, (vector_f32&)value1, preg);
        vabs((vector_f32&)max2, (vector_f32&)value2, preg);
        vabs((vector_f32&)max3, (vector_f32&)value3, preg);
    } else {
        vand((vector_u16&)max0, (vector_u16&)value0, absMask, preg, MODE_ZEROING);
        vand((vector_u16&)max1, (vector_u16&)value1, absMask, preg, MODE_ZEROING);
        vand((vector_u16&)max2, (vector_u16&)value2, absMask, preg, MODE_ZEROING);
        vand((vector_u16&)max3, (vector_u16&)value3, absMask, preg, MODE_ZEROING);
    }
}

template <QuantScaleAlg scale_alg, typename T, typename ReduceVecType>
PTO_INTERNAL void UpdateDnAbsMax4(
    RegTensor<T>& value0, RegTensor<T>& value1, RegTensor<T>& value2, RegTensor<T>& value3, ReduceVecType& max0,
    ReduceVecType& max1, ReduceVecType& max2, ReduceVecType& max3, RegTensor<uint16_t>& absMask, MaskReg& preg)
{
    if constexpr (std::is_same<T, float>::value) {
        vabs((vector_f32&)value0, (vector_f32&)value0, preg);
        vabs((vector_f32&)value1, (vector_f32&)value1, preg);
        vabs((vector_f32&)value2, (vector_f32&)value2, preg);
        vabs((vector_f32&)value3, (vector_f32&)value3, preg);
        vmax(max0, value0, max0, preg, MODE_ZEROING);
        vmax(max1, value1, max1, preg, MODE_ZEROING);
        vmax(max2, value2, max2, preg, MODE_ZEROING);
        vmax(max3, value3, max3, preg, MODE_ZEROING);
    } else {
        RegTensor<uint16_t> abs0, abs1, abs2, abs3;
        vand(abs0, (vector_u16&)value0, absMask, preg, MODE_ZEROING);
        vand(abs1, (vector_u16&)value1, absMask, preg, MODE_ZEROING);
        vand(abs2, (vector_u16&)value2, absMask, preg, MODE_ZEROING);
        vand(abs3, (vector_u16&)value3, absMask, preg, MODE_ZEROING);
        vmax((vector_u16&)max0, abs0, (vector_u16&)max0, preg, MODE_ZEROING);
        vmax((vector_u16&)max1, abs1, (vector_u16&)max1, preg, MODE_ZEROING);
        vmax((vector_u16&)max2, abs2, (vector_u16&)max2, preg, MODE_ZEROING);
        vmax((vector_u16&)max3, abs3, (vector_u16&)max3, preg, MODE_ZEROING);
    }
}

template <QuantScaleAlg scale_alg, typename T, typename ReduceVecType>
PTO_INTERNAL void UpdateDnAbsMax1(
    RegTensor<T>& value0, ReduceVecType& max0, RegTensor<uint16_t>& absMask, MaskReg& preg)
{
    if constexpr (std::is_same<T, float>::value) {
        vabs((vector_f32&)value0, (vector_f32&)value0, preg);
        vmax(max0, value0, max0, preg, MODE_ZEROING);
    } else {
        RegTensor<uint16_t> abs0;
        vand(abs0, (vector_u16&)value0, absMask, preg, MODE_ZEROING);
        vmax((vector_u16&)max0, abs0, (vector_u16&)max0, preg, MODE_ZEROING);
    }
}

template <QuantScaleAlg scale_alg, typename T, typename ReduceVecType>
PTO_INTERNAL void MergeAndStoreDnAbsMax(
    ReduceVecType& result, ReduceVecType& max0, ReduceVecType& max1, ReduceVecType& max2, ReduceVecType& max3,
    __ubuf__ T* maxPtr, uint32_t offset, MaskReg& preg)
{
    static constexpr auto distValue =
        std::integral_constant<::DistVST, static_cast<::DistVST>(GetDistVst<T, DistVST::DIST_NORM>())>();
    if constexpr (std::is_same<T, float>::value) {
        vmax(max0, max0, max1, preg, MODE_ZEROING);
        vmax(max2, max2, max3, preg, MODE_ZEROING);
        vmax(result, max0, max2, preg, MODE_ZEROING);
        vsts(result, maxPtr, offset, distValue, preg);
    } else {
        vmax((vector_u16&)max0, (vector_u16&)max0, (vector_u16&)max1, preg, MODE_ZEROING);
        vmax((vector_u16&)max2, (vector_u16&)max2, (vector_u16&)max3, preg, MODE_ZEROING);
        vmax((vector_u16&)result, (vector_u16&)max0, (vector_u16&)max2, preg, MODE_ZEROING);
        // OCP FP16: convert only the final reduced group max from FP16 abs bits to BF16
        // abs bits (32x fewer conversions than inside UpdateDnAbsMax4; output_group_max is byte-identical).
        if constexpr (scale_alg == QuantScaleAlg::OCP && std::is_same<T, half>::value) {
            Fp16AbsToBf16PreserveSpecial((RegTensor<uint16_t>&)result, preg);
        }
        vsts((vector_u16&)result, (__ubuf__ uint16_t*)maxPtr, offset, NORM_B16, preg);
    }
}

template <typename T, uint32_t StaticCols>
PTO_INTERNAL void LoadDnFourRows(
    __ubuf__ T* srcPtr, uint32_t offset, RegTensor<T>& v0, RegTensor<T>& v1, RegTensor<T>& v2, RegTensor<T>& v3)
{
    vlds(v0, srcPtr + offset, 0, NORM);
    vlds(v1, srcPtr + offset, 1 * StaticCols, NORM);
    vlds(v2, srcPtr + offset, 2 * StaticCols, NORM);
    vlds(v3, srcPtr + offset, 3 * StaticCols, NORM);
}

template <QuantScaleAlg scale_alg, typename T, uint32_t StaticCols>
PTO_INTERNAL void ReduceDnFullGroupAbsMax(
    __ubuf__ T* srcPtr, __ubuf__ T* maxPtr, uint32_t vlStart, uint16_t grpIdx, uint32_t maxOffset,
    RegTensor<uint16_t>& vu16AbsMask, MaskReg& preg)
{
    constexpr uint32_t kGrpSize = 32;
    constexpr uint32_t kRowsPerStep = 4;
    constexpr uint16_t kInnerIters = static_cast<uint16_t>(kGrpSize / kRowsPerStep);
    RegTensor<T> v0, v1, v2, v3, vmax_out, vmax0, vmax1, vmax2, vmax3;
    uint32_t grpStart = (uint32_t)grpIdx * kGrpSize * StaticCols;
    LoadDnFourRows<T, StaticCols>(srcPtr, vlStart + grpStart, v0, v1, v2, v3);
    InitDnAbsMax4<T>(v0, v1, v2, v3, vmax0, vmax1, vmax2, vmax3, vu16AbsMask, preg);
    for (uint16_t k = 0; k < kInnerIters - 1u; ++k) {
        uint32_t offset = vlStart + grpStart + (uint32_t)(k + 1u) * kRowsPerStep * StaticCols;
        LoadDnFourRows<T, StaticCols>(srcPtr, offset, v0, v1, v2, v3);
        UpdateDnAbsMax4<scale_alg, T>(v0, v1, v2, v3, vmax0, vmax1, vmax2, vmax3, vu16AbsMask, preg);
    }
    MergeAndStoreDnAbsMax<scale_alg, T>(vmax_out, vmax0, vmax1, vmax2, vmax3, maxPtr, maxOffset, preg);
}

template <QuantScaleAlg scale_alg, typename T, uint32_t StaticCols>
PTO_INTERNAL void ReduceDnTailGroupAbsMax(
    __ubuf__ T* srcPtr, __ubuf__ T* maxPtr, uint32_t vlStart, uint16_t fullGrps, uint16_t tailFull4, uint16_t tailRem1,
    uint32_t maxOffset, RegTensor<uint16_t>& vu16AbsMask, MaskReg& preg)
{
    constexpr uint32_t kGrpSize = 32;
    constexpr uint32_t kRowsPerStep = 4;
    RegTensor<T> v0, v1, v2, v3, vmax_out, vmax0, vmax1, vmax2, vmax3;
    vbr(vmax0, (T)0);
    vbr(vmax1, (T)0);
    vbr(vmax2, (T)0);
    vbr(vmax3, (T)0);
    uint32_t grpStart = (uint32_t)fullGrps * kGrpSize * StaticCols;
    for (uint16_t k = 0; k < tailFull4; ++k) {
        uint32_t offset = vlStart + grpStart + (uint32_t)k * kRowsPerStep * StaticCols;
        LoadDnFourRows<T, StaticCols>(srcPtr, offset, v0, v1, v2, v3);
        UpdateDnAbsMax4<scale_alg, T>(v0, v1, v2, v3, vmax0, vmax1, vmax2, vmax3, vu16AbsMask, preg);
    }
    uint32_t tailBase = vlStart + grpStart + (uint32_t)tailFull4 * kRowsPerStep * StaticCols;
    for (uint16_t t = 0; t < tailRem1; ++t) {
        vlds(v0, srcPtr + tailBase + (uint32_t)t * StaticCols, 0, NORM);
        UpdateDnAbsMax1<scale_alg, T>(v0, vmax0, vu16AbsMask, preg);
    }
    MergeAndStoreDnAbsMax<scale_alg, T>(vmax_out, vmax0, vmax1, vmax2, vmax3, maxPtr, maxOffset, preg);
}

template <QuantScaleAlg scale_alg, typename T, uint32_t StaticCols>
PTO_INTERNAL void AbsReduceMax_DN(__ubuf__ T* srcPtr, __ubuf__ T* maxPtr, unsigned validRows, unsigned validCols)
{
    constexpr uint32_t grpSize = 32;
    constexpr uint32_t elementsPerVL = CCE_VL / sizeof(T);
    uint16_t num_vls_per_row = CeilDivision(validCols, elementsPerVL);
    uint16_t num_grps_per_col = CeilDivision(validRows, grpSize);
    RegTensor<uint16_t> vu16_abs_mask;
    if constexpr (!std::is_same<T, float>::value)
        vbr(vu16_abs_mask, (uint16_t)0x7FFF);
    uint16_t full_grps = static_cast<uint16_t>(validRows / grpSize);
    uint16_t tail_grps = static_cast<uint16_t>(num_grps_per_col - full_grps);
    uint16_t rem_rows = static_cast<uint16_t>(validRows - full_grps * grpSize);
    uint16_t tail_full4 = static_cast<uint16_t>(rem_rows / 4u);
    uint16_t tail_rem1 = static_cast<uint16_t>(rem_rows % 4u);
    uint32_t preg_cols = validCols;
    for (uint16_t i = 0; i < num_vls_per_row; ++i) {
        uint32_t vl_start = (uint32_t)i * elementsPerVL;
        MaskReg preg = CreatePredicate<T>(preg_cols);
        for (uint16_t j = 0; j < full_grps; ++j) {
            ReduceDnFullGroupAbsMax<scale_alg, T, StaticCols>(
                srcPtr, maxPtr, vl_start, j, (uint32_t)j * StaticCols + vl_start, vu16_abs_mask, preg);
        }
        for (uint16_t tg = 0; tg < tail_grps; ++tg) {
            ReduceDnTailGroupAbsMax<scale_alg, T, StaticCols>(
                srcPtr, maxPtr, vl_start, full_grps, tail_full4, tail_rem1, (uint32_t)full_grps * StaticCols + vl_start,
                vu16_abs_mask, preg);
        }
    }
}

template <typename T, uint32_t SrcStaticCols, uint32_t DstStaticCols, typename ScaleBf16Vec>
PTO_INTERNAL void QuantizeDnB16RowToFp8(
    __ubuf__ T* srcPtr, __ubuf__ uint8_t* dstPtr, uint32_t row, uint32_t vlStart, ScaleBf16Vec& vb16Scaling,
    vector_f32& vb32ScalingEven, vector_f32& vb32ScalingOdd, MaskReg& pregB16, MaskReg& pregB32, MaskReg& pregB8)
{
    RegTensor<T> vb16_input;
    vector_f32 vb32_input_even, vb32_input_odd;
    vector_f8e4m3 vb8_p0, vb8_p1, vb8_out;
    vlds(vb16_input, srcPtr, row * SrcStaticCols + vlStart, NORM);
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        vector_bf16 vb16_scaled;
        vmul(vb16_scaled, (vector_bf16&)vb16_input, (vector_bf16&)vb16Scaling, pregB16, MODE_ZEROING);
        vcvt(vb32_input_even, vb16_scaled, pregB16, PART_EVEN);
        vcvt(vb32_input_odd, vb16_scaled, pregB16, PART_ODD);
    } else {
        vcvt(vb32_input_even, vb16_input, pregB16, PART_EVEN);
        vcvt(vb32_input_odd, vb16_input, pregB16, PART_ODD);
        vmul(vb32_input_even, vb32_input_even, vb32ScalingEven, pregB32, MODE_ZEROING);
        vmul(vb32_input_odd, vb32_input_odd, vb32ScalingOdd, pregB32, MODE_ZEROING);
    }
    vcvt(vb8_p0, vb32_input_even, pregB32, ROUND_R, RS_ENABLE, PART_P0);
    vcvt(vb8_p1, vb32_input_odd, pregB32, ROUND_R, RS_ENABLE, PART_P1);
    vor(vb8_out, vb8_p0, vb8_p1, pregB8);
    uint32_t dst_byte_offset = row * DstStaticCols + vlStart;
    vsts((vector_u32&)vb8_out, (__ubuf__ uint32_t*)dstPtr, dst_byte_offset / 4, PK_B32, pregB8);
}

template <typename T, uint32_t SrcStaticCols, uint32_t DstStaticCols>
PTO_INTERNAL void QuantizeDnB16GroupToFp8(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, uint16_t grpIdx, uint16_t rowsInGroup,
    uint32_t vlStart, MaskReg& pregB16, MaskReg& pregB32, MaskReg& pregB8)
{
    constexpr uint32_t grpSize = 32;
    uint32_t row_base = (uint32_t)grpIdx * grpSize;
    vector_bf16 vb16_scaling;
    vector_f32 vb32_scaling_even, vb32_scaling_odd;
    vlds((vector_u16&)vb16_scaling, (__ubuf__ uint16_t*)scalingPtr, vlStart + (uint32_t)grpIdx * SrcStaticCols, NORM);
    if constexpr (std::is_same<T, half>::value) {
        vcvt(vb32_scaling_even, vb16_scaling, pregB16, PART_EVEN);
        vcvt(vb32_scaling_odd, vb16_scaling, pregB16, PART_ODD);
    }
    for (uint16_t k = 0; k < rowsInGroup; ++k) {
        QuantizeDnB16RowToFp8<T, SrcStaticCols, DstStaticCols>(
            srcPtr, dstPtr, row_base + k, vlStart, vb16_scaling, vb32_scaling_even, vb32_scaling_odd, pregB16, pregB32,
            pregB8);
    }
}

template <typename T, uint32_t SrcStaticCols, uint32_t DstStaticCols, bool HasTail>
PTO_INTERNAL void QuantizeDnB16ColsToFp8(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, uint16_t fullGrps, uint16_t remRows,
    unsigned validCols)
{
    constexpr uint32_t grpSize = 32;
    constexpr uint32_t b16ElementsPerVL = CCE_VL / sizeof(T);
    uint16_t num_vls_per_row = CeilDivision((uint32_t)validCols, b16ElementsPerVL);
    uint32_t preg_cols_b16 = validCols;
    uint32_t preg_cols_b8 = validCols * 2;
    uint32_t preg_cols_b32 = CeilDivision(validCols, 2U);
    for (uint16_t i = 0; i < num_vls_per_row; ++i) {
        uint32_t vl_start = (uint32_t)i * b16ElementsPerVL;
        MaskReg preg_b16 = CreatePredicate<bfloat16_t>(preg_cols_b16);
        MaskReg preg_b8 = CreatePredicate<uint8_t>(preg_cols_b8);
        MaskReg preg_b32 = CreatePredicate<float>(preg_cols_b32);
        for (uint16_t j = 0; j < fullGrps; ++j) {
            QuantizeDnB16GroupToFp8<T, SrcStaticCols, DstStaticCols>(
                srcPtr, scalingPtr, dstPtr, j, (uint16_t)grpSize, vl_start, preg_b16, preg_b32, preg_b8);
        }
        if constexpr (HasTail) {
            QuantizeDnB16GroupToFp8<T, SrcStaticCols, DstStaticCols>(
                srcPtr, scalingPtr, dstPtr, fullGrps, remRows, vl_start, preg_b16, preg_b32, preg_b8);
        }
    }
}

// fp16 & bf16
template <typename T, uint32_t SrcStaticCols, uint32_t DstStaticCols>
PTO_INTERNAL void calcQuantizedFP8Values_DN_B16(
    __ubuf__ T* srcPtr, __ubuf__ T* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned validRows, unsigned validCols)
{
    constexpr uint32_t grpSize = 32;
    uint16_t full_grps = static_cast<uint16_t>(validRows / grpSize);
    uint16_t rem_rows = static_cast<uint16_t>(validRows - (uint32_t)full_grps * grpSize);
    if (rem_rows == 0u) {
        QuantizeDnB16ColsToFp8<T, SrcStaticCols, DstStaticCols, false>(
            srcPtr, scalingPtr, dstPtr, full_grps, 0u, validCols);
    } else {
        QuantizeDnB16ColsToFp8<T, SrcStaticCols, DstStaticCols, true>(
            srcPtr, scalingPtr, dstPtr, full_grps, rem_rows, validCols);
    }
}

template <uint32_t SrcStaticCols, uint32_t DstStaticCols>
PTO_INTERNAL void QuantizeDnFp32PairGroupToFp8(
    __ubuf__ float* srcPtr, __ubuf__ float* scalingPtr, __ubuf__ uint8_t* dstPtr, uint16_t grpIdx, uint16_t rowsInGroup,
    uint32_t colStart, MaskReg& pregB32All, MaskReg& pregB8All)
{
    constexpr uint32_t grpSize = 32;
    uint32_t row_base = (uint32_t)grpIdx * grpSize;
    vector_f32 vf32_scale_even, vf32_scale_odd;
    vlds(vf32_scale_even, vf32_scale_odd, scalingPtr, colStart + (uint32_t)grpIdx * SrcStaticCols, DINTLV_B32);
    for (uint16_t k = 0; k < rowsInGroup; ++k) {
        uint32_t r = row_base + k;
        vector_f32 v_in_even, v_in_odd;
        vector_f8e4m3 vb8_p0, vb8_p1, vb8_out;
        vlds(v_in_even, v_in_odd, srcPtr, r * SrcStaticCols + colStart, DINTLV_B32);
        vmul(v_in_even, v_in_even, vf32_scale_even, pregB32All, MODE_ZEROING);
        vmul(v_in_odd, v_in_odd, vf32_scale_odd, pregB32All, MODE_ZEROING);
        vcvt(vb8_p0, v_in_even, pregB32All, ROUND_R, RS_ENABLE, PART_P0);
        vcvt(vb8_p1, v_in_odd, pregB32All, ROUND_R, RS_ENABLE, PART_P1);
        vor((vector_u8&)vb8_out, (vector_u8&)vb8_p0, (vector_u8&)vb8_p1, pregB8All, MODE_ZEROING);
        vsts((vector_u16&)vb8_out, (__ubuf__ uint16_t*)(dstPtr + r * DstStaticCols + colStart), 0, PK_B32, pregB32All);
    }
}

template <uint32_t SrcStaticCols, uint32_t DstStaticCols>
PTO_INTERNAL void QuantizeDnFp32PairsToFp8(
    __ubuf__ float* srcPtr, __ubuf__ float* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned validRows,
    uint16_t numGrpsPerCol, uint16_t fullPairs)
{
    constexpr uint32_t grpSize = 32;
    constexpr uint32_t kPairElems = 2u * (CCE_VL / sizeof(float));
    uint16_t fullGrps = static_cast<uint16_t>(validRows / grpSize);
    uint16_t tailGrps = static_cast<uint16_t>(numGrpsPerCol - fullGrps);
    uint16_t remRows = static_cast<uint16_t>(validRows - (uint32_t)fullGrps * grpSize);
    MaskReg preg_b32_all = pset_b32(PAT_ALL);
    MaskReg preg_b8_all = pset_b8(PAT_ALL);
    for (uint16_t p = 0; p < fullPairs; ++p) {
        uint32_t col_start = (uint32_t)p * kPairElems;
        for (uint16_t j = 0; j < fullGrps; ++j) {
            QuantizeDnFp32PairGroupToFp8<SrcStaticCols, DstStaticCols>(
                srcPtr, scalingPtr, dstPtr, j, (uint16_t)grpSize, col_start, preg_b32_all, preg_b8_all);
        }
        for (uint16_t t = 0; t < tailGrps; ++t) {
            QuantizeDnFp32PairGroupToFp8<SrcStaticCols, DstStaticCols>(
                srcPtr, scalingPtr, dstPtr, fullGrps, remRows, col_start, preg_b32_all, preg_b8_all);
        }
    }
}

template <uint32_t SrcStaticCols, uint32_t DstStaticCols>
PTO_INTERNAL void QuantizeDnFp32TailGroupToFp8(
    __ubuf__ float* srcPtr, __ubuf__ float* scalingPtr, __ubuf__ uint8_t* dstPtr, uint16_t grpIdx, uint16_t rowsInGroup,
    uint32_t vlStart, MaskReg& pregB32, MaskReg& pregB8)
{
    constexpr uint32_t grpSize = 32;
    uint32_t row_base = (uint32_t)grpIdx * grpSize;
    RegTensor<float> vf32_scaling;
    vlds(vf32_scaling, scalingPtr, vlStart + (uint32_t)grpIdx * SrcStaticCols, NORM);
    for (uint16_t k = 0; k < rowsInGroup; ++k) {
        uint32_t r = row_base + k;
        RegTensor<float> vf32_input;
        vector_f8e4m3 vb8_out;
        vlds(vf32_input, srcPtr, r * SrcStaticCols + vlStart, NORM);
        vmul(vf32_input, vf32_input, vf32_scaling, pregB32, MODE_ZEROING);
        vcvt(vb8_out, vf32_input, pregB32, ROUND_R, RS_ENABLE, PART_P0);
        vsts((vector_u8&)vb8_out, dstPtr, r * DstStaticCols + vlStart, PK4_B32, pregB8);
    }
}

template <uint32_t SrcStaticCols, uint32_t DstStaticCols>
PTO_INTERNAL void QuantizeDnFp32TailVlsToFp8(
    __ubuf__ float* srcPtr, __ubuf__ float* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned validRows,
    uint16_t numGrpsPerCol, uint32_t doneCols, uint32_t remCols)
{
    constexpr uint32_t grpSize = 32;
    constexpr uint32_t b32ElementsPerVL = CCE_VL / sizeof(float);
    uint16_t fullGrps = static_cast<uint16_t>(validRows / grpSize);
    uint16_t tailGrps = static_cast<uint16_t>(numGrpsPerCol - fullGrps);
    uint16_t remRows = static_cast<uint16_t>(validRows - (uint32_t)fullGrps * grpSize);
    uint16_t tailVls = static_cast<uint16_t>(CeilDivision(remCols, b32ElementsPerVL));
    uint32_t preg_cols_b32 = remCols;
    uint32_t preg_cols_b8 = remCols * 4;
    for (uint16_t i = 0; i < tailVls; ++i) {
        uint32_t vl_start = doneCols + (uint32_t)i * b32ElementsPerVL;
        MaskReg preg_b32 = CreatePredicate<float>(preg_cols_b32);
        MaskReg preg_b8 = CreatePredicate<uint8_t>(preg_cols_b8);
        for (uint16_t j = 0; j < fullGrps; ++j) {
            QuantizeDnFp32TailGroupToFp8<SrcStaticCols, DstStaticCols>(
                srcPtr, scalingPtr, dstPtr, j, (uint16_t)grpSize, vl_start, preg_b32, preg_b8);
        }
        for (uint16_t t = 0; t < tailGrps; ++t) {
            QuantizeDnFp32TailGroupToFp8<SrcStaticCols, DstStaticCols>(
                srcPtr, scalingPtr, dstPtr, fullGrps, remRows, vl_start, preg_b32, preg_b8);
        }
    }
}

// fp32: pair 2 full column VLs via DINTLV_B32 + P0/P1 + vor + single PK_B32 store (128B/store),
// falling back to single-VL PK4_B32 for any odd/partial tail VL.
template <uint32_t SrcStaticCols, uint32_t DstStaticCols>
PTO_INTERNAL void calcQuantizedFP8Values_DN_float(
    __ubuf__ float* srcPtr, __ubuf__ float* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned validRows,
    unsigned validCols)
{
    constexpr uint32_t grpSize = 32;
    constexpr uint32_t kPairElems = 2u * (CCE_VL / sizeof(float));
    uint16_t num_grps_per_col = CeilDivision((uint32_t)validRows, grpSize);
    uint16_t fullPairs = 0;
    if constexpr ((DstStaticCols % 32 == 0) && (SrcStaticCols % 16 == 0)) {
        fullPairs = static_cast<uint16_t>(validCols / kPairElems);
        QuantizeDnFp32PairsToFp8<SrcStaticCols, DstStaticCols>(
            srcPtr, scalingPtr, dstPtr, validRows, num_grps_per_col, fullPairs);
    }
    uint32_t doneCols = (uint32_t)fullPairs * kPairElems;
    QuantizeDnFp32TailVlsToFp8<SrcStaticCols, DstStaticCols>(
        srcPtr, scalingPtr, dstPtr, validRows, num_grps_per_col, doneCols, validCols - doneCols);
}

template <uint32_t StaticCols, bool MayHaveOddRow>
PTO_INTERNAL void QuantizeDnBf16Group128PairedToFp4(
    __ubuf__ bfloat16_t* srcPtr, __ubuf__ bfloat16_t* scalingPtr, __ubuf__ uint8_t* dstPtr, uint16_t grpIdx,
    uint16_t rowsInGroup, MaskReg& pregB16All, MaskReg& pregB32All, MaskReg& pregB8All)
{
    constexpr uint32_t grpSize = 32;
    uint32_t row_base = (uint32_t)grpIdx * grpSize;
    vector_bf16 vb16_scaling, v_sc_e, v_sc_o;
    vector_bool preg_nan_e, preg_nan_o;
    vlds(vb16_scaling, scalingPtr, (uint32_t)grpIdx * StaticCols, NORM);
    vdintlv((vector_u32&)v_sc_e, (vector_u32&)v_sc_o, (vector_u32&)vb16_scaling, (vector_u32&)vb16_scaling);
    vcmps_gt(preg_nan_e, (vector_u16&)v_sc_e, (uint16_t)0x7F80, pregB16All);
    vcmps_gt(preg_nan_o, (vector_u16&)v_sc_o, (uint16_t)0x7F80, pregB16All);
    uint16_t pairs = static_cast<uint16_t>(rowsInGroup / 2u);
    for (uint16_t p = 0; p < pairs; ++p) {
        uint32_t r0 = row_base + (uint32_t)p * 2u;
        vector_bf16 v_e, v_o;
        vector_f4e2m1x2 vfp4_e, vfp4_o, vfp4;
        vlds((vector_u32&)v_e, (vector_u32&)v_o, (__ubuf__ uint32_t*)(srcPtr + r0 * StaticCols), 0, DINTLV_B32);
        vmul(v_e, v_e, v_sc_e, pregB16All, MODE_ZEROING);
        vmul(v_o, v_o, v_sc_o, pregB16All, MODE_ZEROING);
        vdup((vector_u16&)v_e, (uint16_t)0x7F80, preg_nan_e, MODE_MERGING);
        vdup((vector_u16&)v_o, (uint16_t)0x7F80, preg_nan_o, MODE_MERGING);
        vcvt(vfp4_e, v_e, pregB16All, ROUND_R, PART_P0);
        vcvt(vfp4_o, v_o, pregB16All, ROUND_R, PART_P1);
        vor((vector_u8&)vfp4, (vector_u8&)vfp4_e, (vector_u8&)vfp4_o, pregB8All, MODE_ZEROING);
        vsts((vector_u16&)vfp4, (__ubuf__ uint16_t*)(dstPtr + (r0 * StaticCols) / 2u), 0, PK_B32, pregB32All);
    }
    if constexpr (MayHaveOddRow) {
        uint16_t hasOddRow = static_cast<uint16_t>(rowsInGroup & 1u);
        for (uint16_t t = 0; t < hasOddRow; ++t) {
            uint32_t r = row_base + (uint32_t)(rowsInGroup - 1u);
            vector_bf16 v_in, v_scaled;
            vector_bool preg_scale_nan;
            vector_f4e2m1x2 vfp4;
            vcmps_gt(preg_scale_nan, (vector_u16&)vb16_scaling, (uint16_t)0x7F80, pregB16All);
            vlds(v_in, srcPtr, r * StaticCols, NORM);
            vmul(v_scaled, v_in, vb16_scaling, pregB16All, MODE_ZEROING);
            vdup((vector_u16&)v_scaled, (uint16_t)0x7F80, preg_scale_nan, MODE_MERGING);
            vcvt(vfp4, v_scaled, pregB16All, ROUND_R, PART_P0);
            vsts((RegTensor<uint8_t>&)vfp4, dstPtr, (r * StaticCols) / 2u, PK4_B32, pregB16All);
        }
    }
}

template <uint32_t StaticCols>
PTO_INTERNAL void QuantizeDnBf16Rows128PairedToFp4(
    __ubuf__ bfloat16_t* srcPtr, __ubuf__ bfloat16_t* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned validRows,
    uint16_t numGrpsPerCol)
{
    constexpr uint32_t grpSize = 32;
    uint16_t fullGrps = static_cast<uint16_t>(validRows / grpSize);
    uint16_t tailGrps = static_cast<uint16_t>(numGrpsPerCol - fullGrps);
    uint16_t remRows = static_cast<uint16_t>(validRows - (uint32_t)fullGrps * grpSize);
    MaskReg preg_b16_all = pset_b16(PAT_ALL);
    MaskReg preg_b32_all = pset_b32(PAT_ALL);
    MaskReg preg_b8_all = pset_b8(PAT_ALL);
    for (uint16_t j = 0; j < fullGrps; ++j) {
        QuantizeDnBf16Group128PairedToFp4<StaticCols, false>(
            srcPtr, scalingPtr, dstPtr, j, (uint16_t)grpSize, preg_b16_all, preg_b32_all, preg_b8_all);
    }
    for (uint16_t t = 0; t < tailGrps; ++t) {
        QuantizeDnBf16Group128PairedToFp4<StaticCols, true>(
            srcPtr, scalingPtr, dstPtr, fullGrps, remRows, preg_b16_all, preg_b32_all, preg_b8_all);
    }
}

template <uint32_t StaticCols>
PTO_INTERNAL void QuantizeDnBf16GroupToFp4(
    __ubuf__ bfloat16_t* srcPtr, __ubuf__ bfloat16_t* scalingPtr, __ubuf__ uint8_t* dstPtr, uint16_t grpIdx,
    uint16_t rowsInGroup, uint32_t vlStart, MaskReg& pregB16)
{
    constexpr uint32_t grpSize = 32;
    uint32_t row_base = (uint32_t)grpIdx * grpSize;
    RegTensor<bfloat16_t> vb16_scaling, vb16_input;
    vector_bf16 vb16_scaled;
    vector_f4e2m1x2 vfp4;
    vector_bool preg_scale_nan;
    vlds(vb16_scaling, scalingPtr, vlStart + (uint32_t)grpIdx * StaticCols, NORM);
    vcmps_gt(preg_scale_nan, (vector_u16&)vb16_scaling, (uint16_t)0x7F80, pregB16);
    for (uint16_t k = 0; k < rowsInGroup; ++k) {
        uint32_t r = row_base + k;
        vlds(vb16_input, srcPtr, r * StaticCols + vlStart, NORM);
        vmul(vb16_scaled, (vector_bf16&)vb16_input, (vector_bf16&)vb16_scaling, pregB16, MODE_ZEROING);
        vdup((vector_u16&)vb16_scaled, (uint16_t)0x7F80, preg_scale_nan, MODE_MERGING);
        vcvt(vfp4, vb16_scaled, pregB16, ROUND_R, PART_P0);
        vsts((RegTensor<uint8_t>&)vfp4, dstPtr, (r * StaticCols + vlStart) / 2, PK4_B32, pregB16);
    }
}

// MXFP4 E2M1 DN stage 3 for BF16. Hoists scale-NaN predicate outside the 32-row group loop.
// When StaticCols == 128 and validCols == 128, pairs 2 consecutive rows via DINTLV_B32 +
// vdintlv(scale, scale) + P0/P1 + PK_B32 (eliminating PK4_B32 store bottleneck).
template <uint32_t StaticCols>
PTO_INTERNAL void calcQuantizedFP4E2M1Values_DN_Bf16(
    __ubuf__ bfloat16_t* srcPtr, __ubuf__ bfloat16_t* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned validRows,
    unsigned validCols)
{
    constexpr uint32_t grpSize = 32;
    constexpr uint32_t b16ElementsPerVL = CCE_VL / sizeof(bfloat16_t);
    uint16_t num_grps_per_col = CeilDivision((uint32_t)validRows, grpSize);
    if constexpr (StaticCols == b16ElementsPerVL) {
        if (validCols == b16ElementsPerVL) {
            QuantizeDnBf16Rows128PairedToFp4<StaticCols>(srcPtr, scalingPtr, dstPtr, validRows, num_grps_per_col);
            return;
        }
    }
    uint16_t num_vls_per_row = CeilDivision((uint32_t)validCols, b16ElementsPerVL);
    uint16_t full_grps = static_cast<uint16_t>(validRows / grpSize);
    uint16_t tail_grps = static_cast<uint16_t>(num_grps_per_col - full_grps);
    uint16_t rem_rows = static_cast<uint16_t>(validRows - (uint32_t)full_grps * grpSize);
    uint32_t preg_cols_b16 = validCols;
    for (uint16_t i = 0; i < num_vls_per_row; ++i) {
        uint32_t vl_start = (uint32_t)i * b16ElementsPerVL;
        MaskReg preg_b16 = CreatePredicate<bfloat16_t>(preg_cols_b16);
        for (uint16_t j = 0; j < full_grps; ++j) {
            QuantizeDnBf16GroupToFp4<StaticCols>(srcPtr, scalingPtr, dstPtr, j, (uint16_t)grpSize, vl_start, preg_b16);
        }
        for (uint16_t t = 0; t < tail_grps; ++t) {
            QuantizeDnBf16GroupToFp4<StaticCols>(srcPtr, scalingPtr, dstPtr, full_grps, rem_rows, vl_start, preg_b16);
        }
    }
}

// Per-row FP16->MXFP4 E2M1 DN quantization using exact ALU Round-to-Odd f32->bf16 +
// hoisted scale-NaN + native hardware vcvt(bf16 -> f4e2m1x2, ROUND_R, PART_P0).
template <bool AlignedDst, uint32_t StaticCols>
PTO_INTERNAL void calcQuantizedFP4E2M1Values_DN_Fp16_Row(
    __ubuf__ half* srcPtr, __ubuf__ uint8_t* dstPtr, vector_f32& vf32_scaling_even, vector_f32& vf32_scaling_odd,
    vector_u32& vLo16Mask, vector_u32& vHi16Mask, vector_u32& vBit16, vector_bool& preg_scale_nan, vector_u8& packIndex,
    uint32_t r, uint32_t vl_start, uint32_t packedBytes, MaskReg& preg_b16, MaskReg& preg_b32)
{
    RegTensor<half> vf16_input;
    vector_f32 vf32_even, vf32_odd;
    vector_bf16 v_bf16_pair;
    vector_f4e2m1x2 vfp4;

    vlds(vf16_input, srcPtr, r * StaticCols + vl_start, NORM);
    vcvt(vf32_even, (vector_f16&)vf16_input, preg_b16, PART_EVEN);
    vcvt(vf32_odd, (vector_f16&)vf16_input, preg_b16, PART_ODD);
    vmul(vf32_even, vf32_even, vf32_scaling_even, preg_b32, MODE_ZEROING);
    vmul(vf32_odd, vf32_odd, vf32_scaling_odd, preg_b32, MODE_ZEROING);
    RtoF32PairToBf16(v_bf16_pair, vf32_even, vf32_odd, vLo16Mask, vHi16Mask, vBit16, preg_b32);
    vdup((vector_u16&)v_bf16_pair, (uint16_t)0x7F80, preg_scale_nan, MODE_MERGING);
    vcvt(vfp4, v_bf16_pair, preg_b16, ROUND_R, PART_P0);
    uint32_t dst_byte_offset = r * StaticCols + vl_start;
    if constexpr (AlignedDst) {
        (void)packIndex;
        (void)packedBytes;
        vsts((RegTensor<uint8_t>&)vfp4, dstPtr, dst_byte_offset / 2, PK4_B32, preg_b16);
    } else {
        vector_u8 vu8_packed;
        vselr(vu8_packed, (RegTensor<uint8_t>&)vfp4, packIndex);
        UnalignReg ureg;
        __ubuf__ uint8_t* writePtr = dstPtr + dst_byte_offset / 2;
        mem_bar(VST_VST);
        vstus(ureg, packedBytes, (RegTensor<uint8_t>&)vu8_packed, writePtr, POST_UPDATE);
        vstas(ureg, writePtr, 0, POST_UPDATE);
    }
}

template <bool RowAligned32, bool MayHaveOddRow, uint32_t StaticCols>
PTO_INTERNAL void QuantizeDnFp16GroupRows(
    __ubuf__ half* srcPtr, __ubuf__ half* scalingPtr, __ubuf__ uint8_t* dstPtr, vector_u32& vLo16Mask,
    vector_u32& vHi16Mask, vector_u32& vBit16, vector_u8& packIndex, uint16_t grpIdx, uint16_t groupLimit,
    uint32_t vlStart, uint32_t packedBytes, MaskReg& pregB16, MaskReg& pregB32)
{
    constexpr uint32_t grpSize = 32;
    uint32_t rowBase = (uint32_t)grpIdx * grpSize;
    vector_bf16 vb16_scaling;
    vector_f32 vf32_scaling_even, vf32_scaling_odd;
    vector_bool preg_scale_nan;
    vlds(
        (vector_u16&)vb16_scaling, (__ubuf__ uint16_t*)(scalingPtr + vlStart + (uint32_t)grpIdx * StaticCols), 0, NORM);
    vcmps_gt(preg_scale_nan, (vector_u16&)vb16_scaling, (uint16_t)0x7F80, pregB16);
    vcvt(vf32_scaling_even, vb16_scaling, pregB16, PART_EVEN);
    vcvt(vf32_scaling_odd, vb16_scaling, pregB16, PART_ODD);
    if constexpr (RowAligned32) {
        for (uint16_t k = 0; k < groupLimit; ++k) {
            calcQuantizedFP4E2M1Values_DN_Fp16_Row<true, StaticCols>(
                srcPtr, dstPtr, vf32_scaling_even, vf32_scaling_odd, vLo16Mask, vHi16Mask, vBit16, preg_scale_nan,
                packIndex, rowBase + k, vlStart, packedBytes, pregB16, pregB32);
        }
    } else {
        uint16_t pairs = static_cast<uint16_t>(groupLimit / 2u);
        for (uint16_t p = 0; p < pairs; ++p) {
            uint32_t r0 = rowBase + (uint32_t)p * 2u;
            calcQuantizedFP4E2M1Values_DN_Fp16_Row<true, StaticCols>(
                srcPtr, dstPtr, vf32_scaling_even, vf32_scaling_odd, vLo16Mask, vHi16Mask, vBit16, preg_scale_nan,
                packIndex, r0, vlStart, packedBytes, pregB16, pregB32);
            calcQuantizedFP4E2M1Values_DN_Fp16_Row<false, StaticCols>(
                srcPtr, dstPtr, vf32_scaling_even, vf32_scaling_odd, vLo16Mask, vHi16Mask, vBit16, preg_scale_nan,
                packIndex, r0 + 1u, vlStart, packedBytes, pregB16, pregB32);
        }
        if constexpr (MayHaveOddRow) {
            uint16_t hasOddRow = static_cast<uint16_t>(groupLimit & 1u);
            for (uint16_t t = 0; t < hasOddRow; ++t) {
                calcQuantizedFP4E2M1Values_DN_Fp16_Row<true, StaticCols>(
                    srcPtr, dstPtr, vf32_scaling_even, vf32_scaling_odd, vLo16Mask, vHi16Mask, vBit16, preg_scale_nan,
                    packIndex, rowBase + (uint32_t)(groupLimit - 1u), vlStart, packedBytes, pregB16, pregB32);
            }
        }
    }
}

// MXFP4 E2M1 DN stage 3 for FP16. Scaling is stored as BF16 and widened to FP32 once per
// group; the FP32 product goes through exact ALU Round-to-Odd f32->bf16 + hardware vcvt.
// When (StaticCols / 2) is 16 mod 32, even rows are still 32 B aligned and emit direct PK4_B32.
template <uint32_t DstStaticRows, uint32_t StaticCols>
PTO_INTERNAL void calcQuantizedFP4E2M1Values_DN_Fp16(
    __ubuf__ half* srcPtr, __ubuf__ half* scalingPtr, __ubuf__ uint8_t* dstPtr, unsigned validRows, unsigned validCols)
{
    constexpr uint32_t grpSize = 32;
    constexpr uint32_t b16ElementsPerVL = CCE_VL / sizeof(half);
    uint16_t num_vls_per_row = CeilDivision((uint32_t)validCols, b16ElementsPerVL);
    uint16_t num_grps_per_col = CeilDivision((uint32_t)validRows, grpSize);
    uint16_t full_grps = static_cast<uint16_t>(validRows / grpSize);
    uint16_t tail_grps = static_cast<uint16_t>(num_grps_per_col - full_grps);
    uint16_t rem_rows = static_cast<uint16_t>(validRows - (uint32_t)full_grps * grpSize);
    vector_u32 v_lo16_mask, v_hi16_mask, v_bit16;
    vbr(v_lo16_mask, (uint32_t)0x0000FFFFu);
    vbr(v_hi16_mask, (uint32_t)0xFFFF0000u);
    vbr(v_bit16, (uint32_t)0x00010000u);
    vector_u8 packIndex;
    constexpr bool kRowAligned32 = ((StaticCols / 2) % 32 == 0);
    if constexpr (!kRowAligned32) {
        MaskReg preg_idx = pset_b8(PAT_ALL);
        vci((RegTensor<int8_t>&)packIndex, (int8_t)0, INC_ORDER);
        vmuls((RegTensor<int16_t>&)packIndex, (RegTensor<int16_t>&)packIndex, (int16_t)4, preg_idx);
    }
    uint32_t preg_cols_b16 = validCols;
    uint32_t preg_cols_b32 = CeilDivision(validCols, 2U);
    for (uint16_t i = 0; i < num_vls_per_row; ++i) {
        uint32_t vl_start = (uint32_t)i * b16ElementsPerVL;
        uint32_t packedBytesBefore = preg_cols_b32;
        MaskReg preg_b16 = CreatePredicate<half>(preg_cols_b16);
        MaskReg preg_b32 = CreatePredicate<float>(preg_cols_b32);
        uint32_t packedBytes = packedBytesBefore - preg_cols_b32;
        for (uint16_t j = 0; j < full_grps; ++j) {
            QuantizeDnFp16GroupRows<kRowAligned32, false, StaticCols>(
                srcPtr, scalingPtr, dstPtr, v_lo16_mask, v_hi16_mask, v_bit16, packIndex, j, (uint16_t)grpSize,
                vl_start, packedBytes, preg_b16, preg_b32);
        }
        for (uint16_t t = 0; t < tail_grps; ++t) {
            QuantizeDnFp16GroupRows<kRowAligned32, true, StaticCols>(
                srcPtr, scalingPtr, dstPtr, v_lo16_mask, v_hi16_mask, v_bit16, packIndex, full_grps, rem_rows, vl_start,
                packedBytes, preg_b16, preg_b32);
        }
    }
}

template <typename Alg>
struct DnB16QuantCtxTraits {
    static constexpr bool kIsOcp = std::is_same<Alg, OcpF8E4M3Alg>::value || std::is_same<Alg, OcpF4E2M1Alg>::value;
    static constexpr bool kIsFp8 = std::is_same<Alg, OcpF8E4M3Alg>::value || std::is_same<Alg, NvF8E4M3Alg>::value;
    using OcpSpec = std::conditional_t<kIsFp8, OcpMxFp8E4M3Spec, OcpMxFp4E2M1Spec>;
    using NvSpec = std::conditional_t<kIsFp8, NvMxFp8E4M3Spec, NvMxFp4E2M1Spec>;
    using Type = std::conditional_t<kIsOcp, B16OcpQuantCtx<OcpSpec>, B16NvQuantCtx<NvSpec>>;
};

template <typename Alg>
PTO_INTERNAL void InitDnB16QuantCtx(typename DnB16QuantCtxTraits<Alg>::Type& ctx)
{
    if constexpr (DnB16QuantCtxTraits<Alg>::kIsOcp)
        InitB16OcpQuantCtx(ctx);
    else
        InitB16NvQuantCtx(ctx);
}

template <typename Alg, typename T, uint32_t StaticCols>
PTO_INTERNAL void ExtractDnLinearExponentAndScaling(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ T* scalingPtr, uint32_t validRows, uint32_t validCols,
    uint32_t elementsPerVL)
{
    constexpr uint32_t grpSize = 32;
    uint16_t vlCount = CeilDivision(validCols, elementsPerVL);
    uint16_t groupCount = CeilDivision(validRows, grpSize);
    if constexpr (std::is_same<T, float>::value) {
        for (uint16_t group = 0; group < groupCount; ++group) {
            __ubuf__ T* maxRow = maxPtr + group * StaticCols;
            __ubuf__ uint8_t* expRow = expPtr + group * StaticCols;
            __ubuf__ T* scalingRow = scalingPtr + group * StaticCols;
            for (uint16_t vl = 0; vl < vlCount; ++vl) {
                uint32_t off = vl * elementsPerVL;
                uint32_t remaining = validCols - off;
                ExtractB8ExponentAndScalingVL<Alg, T>(maxRow, expRow, scalingRow, off, remaining);
            }
        }
    } else {
        using QuantCtx = typename DnB16QuantCtxTraits<Alg>::Type;
        QuantCtx ctx;
        InitDnB16QuantCtx<Alg>(ctx);
        for (uint16_t group = 0; group < groupCount; ++group) {
            __ubuf__ T* maxRow = maxPtr + group * StaticCols;
            __ubuf__ uint8_t* expRow = expPtr + group * StaticCols;
            __ubuf__ T* scalingRow = scalingPtr + group * StaticCols;
            for (uint16_t vl = 0; vl < vlCount; ++vl) {
                uint32_t off = vl * elementsPerVL;
                uint32_t remaining = validCols - off;
                ExtractDnB16ExponentAndScalingVL<Alg, T>(ctx, maxRow, expRow, scalingRow, off, remaining);
            }
        }
    }
}

template <typename Alg, typename T, uint32_t StaticCols, uint32_t ExpStaticCols>
PTO_INTERNAL void ExtractDnInterleavedExponentAndScaling(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* expScratch, __ubuf__ T* scalingPtr,
    uint32_t validRows, uint32_t validCols, uint32_t elementsPerVL)
{
    constexpr uint32_t grpSize = 32;
    constexpr uint32_t scratchRowStride = StaticCols * sizeof(T);
    uint16_t vlCount = CeilDivision(validCols, elementsPerVL);
    uint16_t groupCount = CeilDivision(validRows, grpSize);
    if constexpr (std::is_same<T, float>::value) {
        for (uint16_t group = 0; group < groupCount; ++group) {
            __ubuf__ T* maxRow = maxPtr + group * StaticCols;
            __ubuf__ uint8_t* expScratchRow = expScratch + group * scratchRowStride;
            __ubuf__ T* scalingRow = scalingPtr + group * StaticCols;
            for (uint16_t vl = 0; vl < vlCount; ++vl) {
                uint32_t off = vl * elementsPerVL;
                uint32_t remaining = validCols - off;
                ExtractB8ExponentAndScalingVL<Alg, T>(maxRow, expScratchRow, scalingRow, off, remaining);
            }
        }
    } else {
        using QuantCtx = typename DnB16QuantCtxTraits<Alg>::Type;
        QuantCtx ctx;
        InitDnB16QuantCtx<Alg>(ctx);
        uint16_t pairCount = groupCount / 2;
        for (uint16_t pair = 0; pair < pairCount; ++pair) {
            __ubuf__ T* maxRow0 = maxPtr + pair * 2 * StaticCols;
            __ubuf__ T* maxRow1 = maxRow0 + StaticCols;
            __ubuf__ T* scalingRow0 = scalingPtr + pair * 2 * StaticCols;
            __ubuf__ T* scalingRow1 = scalingRow0 + StaticCols;
            for (uint16_t vl = 0; vl < vlCount; ++vl) {
                uint32_t off = vl * elementsPerVL;
                uint32_t remaining = validCols - off;
                ExtractDnInterleavedPairVL<Alg, T>(
                    ctx, maxRow0, maxRow1, scalingRow0, scalingRow1, expPtr, off, pair * ExpStaticCols + 2 * off,
                    remaining);
            }
        }
    }
}

template <typename Alg, bool Interleave, typename T, uint32_t StaticCols, uint32_t ExpStaticCols>
PTO_INTERNAL void ExtractDnExponentAndScaling(
    __ubuf__ T* maxPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* expScratch, __ubuf__ T* scalingPtr,
    uint32_t validRows, uint32_t validCols, uint32_t elementsPerVL)
{
    if constexpr (Interleave)
        ExtractDnInterleavedExponentAndScaling<Alg, T, StaticCols, ExpStaticCols>(
            maxPtr, expPtr, expScratch, scalingPtr, validRows, validCols, elementsPerVL);
    else
        ExtractDnLinearExponentAndScaling<Alg, T, StaticCols>(
            maxPtr, expPtr, scalingPtr, validRows, validCols, elementsPerVL);
}

template <
    QuantScaleAlg scale_alg, bool interleave, typename T, unsigned SrcStaticCols, unsigned DstStaticCols,
    unsigned ExpStaticCols>
PTO_INTERNAL void TQuant_MXFP8_DN(
    __ubuf__ T* srcPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ T* maxPtr, __ubuf__ T* scalingPtr,
    unsigned validRows, unsigned validCols)
{
    using Alg = std::conditional_t<scale_alg == QuantScaleAlg::NV, NvF8E4M3Alg, OcpF8E4M3Alg>;
    constexpr uint32_t elementsPerVL =
        (scale_alg == QuantScaleAlg::NV && sizeof(T) == sizeof(uint16_t)) ? CCE_VL / sizeof(float) : CCE_VL / sizeof(T);
    AbsReduceMax_DN<scale_alg, T, SrcStaticCols>(srcPtr, maxPtr, validRows, validCols);
    mem_bar(VST_VLD);
    ExtractDnExponentAndScaling<Alg, interleave, T, SrcStaticCols, ExpStaticCols>(
        maxPtr, expPtr, (__ubuf__ uint8_t*)maxPtr, scalingPtr, validRows, validCols, elementsPerVL);
    mem_bar(VST_VLD);
    if constexpr (interleave && std::is_same<T, float>::value) {
        WriteDnInterleavedExponentF32<SrcStaticCols, ExpStaticCols>(
            (__ubuf__ uint8_t*)maxPtr, expPtr, validRows, validCols);
    }
    if constexpr (std::is_same<T, float>::value)
        calcQuantizedFP8Values_DN_float<SrcStaticCols, DstStaticCols>(srcPtr, scalingPtr, dstPtr, validRows, validCols);
    else
        calcQuantizedFP8Values_DN_B16<T, SrcStaticCols, DstStaticCols>(
            srcPtr, scalingPtr, dstPtr, validRows, validCols);
}

template <
    QuantScaleAlg scale_alg, bool interleave, typename TileDataOut, typename TileDataSrc, typename TileDataExp,
    typename TileDataMax, typename TileDataScaling>
__tf__ PTO_INTERNAL void TQuant_MXFP8_Impl_DN(
    typename TileDataOut::TileDType __out__ dst, typename TileDataExp::TileDType __out__ exp,
    typename TileDataMax::TileDType __out__ max, typename TileDataScaling::TileDType __out__ scaling,
    typename TileDataSrc::TileDType __in__ src, unsigned validRows, unsigned validCols)
{
    using T = typename TileDataSrc::DType;
    using ExpT = typename TileDataExp::DType;
    using OutT = typename TileDataOut::DType;
    __ubuf__ T* srcPtr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    __ubuf__ ExpT* expPtr = (__ubuf__ ExpT*)__cce_get_tile_ptr(exp);
    __ubuf__ OutT* dstPtr = (__ubuf__ OutT*)__cce_get_tile_ptr(dst);
    __ubuf__ T* maxPtr = (__ubuf__ T*)__cce_get_tile_ptr(max);
    __ubuf__ T* scalingPtr = (__ubuf__ T*)__cce_get_tile_ptr(scaling);
    // expDn was dropped: the caller owns the E8 reshape via
    // TMOV(e8DnTile, exp).

    __VEC_SCOPE__
    {
        ZeroPadSourceTile<T, TileDataSrc::Cols>(srcPtr, validRows, validCols);
        TQuant_MXFP8_DN<scale_alg, interleave, T, TileDataSrc::Cols, TileDataOut::Cols, TileDataExp::Cols>(
            srcPtr, (__ubuf__ uint8_t*)expPtr, (__ubuf__ uint8_t*)dstPtr, maxPtr, scalingPtr, validRows, validCols);
    }
}

// MXFP4 E2M1 DN: same 3-stage shape as MXFP8 DN with OCP or NV scaling.
// exponent extraction (OcpF4E2M1Alg -> maxExp 0x0100) and
// FP4 stage-3 quantize. scaling is bf16.
template <
    QuantScaleAlg scale_alg, bool interleave, typename T, unsigned DstStaticRows, unsigned StaticCols,
    unsigned ExpStaticCols>
PTO_INTERNAL void TQuant_MXFP4_E2M1_DN(
    __ubuf__ T* srcPtr, __ubuf__ uint8_t* expPtr, __ubuf__ uint8_t* dstPtr, __ubuf__ T* maxPtr, __ubuf__ T* scalingPtr,
    unsigned validRows, unsigned validCols)
{
    using Alg = std::conditional_t<scale_alg == QuantScaleAlg::NV, NvF4E2M1Alg, OcpF4E2M1Alg>;
    constexpr uint32_t elementsPerVL =
        (scale_alg == QuantScaleAlg::NV && sizeof(T) == sizeof(uint16_t)) ? CCE_VL / sizeof(float) : CCE_VL / sizeof(T);
    AbsReduceMax_DN<scale_alg, T, StaticCols>(srcPtr, maxPtr, validRows, validCols);
    mem_bar(VST_VLD);
    ExtractDnExponentAndScaling<Alg, interleave, T, StaticCols, ExpStaticCols>(
        maxPtr, expPtr, dstPtr, scalingPtr, validRows, validCols, elementsPerVL);
    mem_bar(VST_VLD);
    if constexpr (std::is_same<T, bfloat16_t>::value)
        calcQuantizedFP4E2M1Values_DN_Bf16<StaticCols>(srcPtr, scalingPtr, dstPtr, validRows, validCols);
    else
        calcQuantizedFP4E2M1Values_DN_Fp16<DstStaticRows, StaticCols>(srcPtr, scalingPtr, dstPtr, validRows, validCols);
}

template <
    QuantScaleAlg scale_alg, bool interleave, typename TileDataOut, typename TileDataSrc, typename TileDataExp,
    typename TileDataMax, typename TileDataScaling>
__tf__ PTO_INTERNAL void TQuant_MXFP4_E2M1_Impl_DN(
    typename TileDataOut::TileDType __out__ dst, typename TileDataExp::TileDType __out__ exp,
    typename TileDataMax::TileDType __out__ max, typename TileDataScaling::TileDType __out__ scaling,
    typename TileDataSrc::TileDType __in__ src, unsigned validRows, unsigned validCols)
{
    using T = typename TileDataSrc::DType;
    using ExpT = typename TileDataExp::DType;
    using OutT = typename TileDataOut::DType;
    __ubuf__ T* srcPtr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    __ubuf__ ExpT* expPtr = (__ubuf__ ExpT*)__cce_get_tile_ptr(exp);
    __ubuf__ OutT* dstPtr = (__ubuf__ OutT*)__cce_get_tile_ptr(dst);
    __ubuf__ T* maxPtr = (__ubuf__ T*)__cce_get_tile_ptr(max);
    __ubuf__ T* scalingPtr = (__ubuf__ T*)__cce_get_tile_ptr(scaling);
    // expDn was dropped from this signature: the caller owns
    // the E8 reshape via TMOV(e8DnTile, exp) so TQUANT only
    // writes the exponent into exp.

    __VEC_SCOPE__
    {
        ZeroPadSourceTile<T, TileDataSrc::Cols>(srcPtr, validRows, validCols);
        TQuant_MXFP4_E2M1_DN<scale_alg, interleave, T, TileDataOut::Rows, TileDataSrc::Cols, TileDataExp::Cols>(
            srcPtr, (__ubuf__ uint8_t*)expPtr, (__ubuf__ uint8_t*)dstPtr, maxPtr, scalingPtr, validRows, validCols);
    }
}
template <QuantType quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataPara>
PTO_INTERNAL void TQUANT_IMPL(TileDataOut& dst, TileDataSrc& src, TileDataPara& scale, TileDataPara* offset = nullptr)
{
    using T = typename TileDataSrc::DType;
    static_assert(std::is_same<T, float32_t>::value, "Fix: Input has to be float 32");

    if constexpr (quant_type == QuantType::INT8_SYM) {
        using U = typename TileDataOut::DType;
        static_assert(
            std::is_same<U, int8_t>::value, "Fix: Quant INT8 sym: Out data type "
                                            "has to be int8");
        TQuant_Int8Sym<TileDataOut, TileDataSrc, TileDataPara>(
            dst.data(), src.data(), scale.data(), src.GetValidRow(), src.GetValidCol());
    } else if constexpr (quant_type == QuantType::INT8_ASYM) {
        using U = typename TileDataOut::DType;
        static_assert(
            std::is_same<U, uint8_t>::value, "Fix: Quant INT8 asym: Out data type "
                                             "has to be uint8");
        TQuant_Int8Asym<TileDataOut, TileDataSrc, TileDataPara>(
            dst.data(), src.data(), scale.data(), offset->data(), src.GetValidRow(), src.GetValidCol());
    }
}

// Tmp-aware INT8 overload for interface parity; A5 broadcasts scale/offset natively.
template <QuantType quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataPara, typename TileDataTmp>
PTO_INTERNAL void TQUANT_IMPL(
    TileDataOut& dst, TileDataSrc& src, TileDataPara& scale, [[maybe_unused]] TileDataTmp& tmp,
    TileDataPara* offset = nullptr)
{
    TQUANT_IMPL<quant_type, TileDataOut, TileDataSrc, TileDataPara>(dst, src, scale, offset);
}

// TQUANT Interface for FP32/BF16/FP16->MXFP8 (ND mode)
// E8M0, max, and scaling tiles may be passed as 2D; TQUANT
// reshapes them to 1D internally.

// Single validation point for MX TQUANT type constraints. Called from the two
// public TQUANT_IMPL entry points; no other MX implementation function should
// repeat these static_asserts.
template <QuantType quant_type, typename T, typename OutT>
PTO_INTERNAL constexpr void CheckTQuantMxTypes()
{
    static_assert(
        quant_type == QuantType::MXFP8 || quant_type == QuantType::MXFP4_E2M1,
        "Fix: TQUANT MX supports MXFP8/MXFP4_E2M1 only.");
    if constexpr (quant_type == QuantType::MXFP8) {
        static_assert(
            std::is_same<T, float32_t>::value || std::is_same<T, bfloat16_t>::value || std::is_same<T, half>::value,
            "Fix: MXFP8 input has to be float32, bfloat16, or float16 (half)");
    } else { // MXFP4_E2M1
        static_assert(
            std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value,
            "Fix: MXFP4_E2M1 input has to be float16 (half) or bfloat16");
        static_assert(std::is_same<OutT, float4_e2m1x2_t>::value, "Fix: MXFP4_E2M1 output has to be float4_e2m1x2_t");
    }
}

template <
    QuantType quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataExp, typename TileDataMax,
    typename TileDataScaling>
PTO_INTERNAL void TQUANT_IMPL(
    TileDataOut& dst, TileDataSrc& src, TileDataExp* exp, TileDataMax* max, TileDataScaling* scaling);

template <
    QuantType quant_type, QuantScaleAlg scale_alg, typename TileDataOut, typename TileDataSrc, typename TileDataExp,
    typename TileDataMax, typename TileDataScaling>
PTO_INTERNAL void TQUANT_IMPL(
    TileDataOut& dst, TileDataSrc& src, TileDataExp* exp, TileDataMax* max, TileDataScaling* scaling);

template <
    QuantType quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataExp, typename TileDataMax,
    typename TileDataScaling>
PTO_INTERNAL void TQUANT_IMPL(
    TileDataOut& dst, TileDataSrc& src, TileDataExp* exp, TileDataMax* max, TileDataScaling* scaling)
{
    TQUANT_IMPL<quant_type, QuantScaleAlg::OCP, TileDataOut, TileDataSrc, TileDataExp, TileDataMax, TileDataScaling>(
        dst, src, exp, max, scaling);
}

template <
    QuantType quant_type, QuantScaleAlg scale_alg, bool Exp2DStrided, typename TileDataOut, typename TileDataSrc,
    typename TileDataExp, typename TileDataMax, typename TileDataScaling>
PTO_INTERNAL void DispatchTQuantMxNd(
    TileDataOut& dst, TileDataSrc& src, TileDataExp& exp, TileDataMax& max, TileDataScaling& scaling)
{
    if constexpr (quant_type == QuantType::MXFP8) {
        TQuant_MXFP8_Impl<scale_alg, Exp2DStrided, TileDataOut, TileDataSrc, TileDataExp, TileDataMax, TileDataScaling>(
            dst.data(), exp.data(), max.data(), scaling.data(), src.data(), src.GetValidRow(), src.GetValidCol());
    } else {
        TQuant_MXFP4_E2M1_Impl<
            scale_alg, Exp2DStrided, TileDataOut, TileDataSrc, TileDataExp, TileDataMax, TileDataScaling>(
            dst.data(), exp.data(), max.data(), scaling.data(), src.data(), src.GetValidRow(), src.GetValidCol());
    }
}

template <
    QuantType quant_type, QuantScaleAlg scale_alg, typename TileDataOut, typename TileDataSrc, typename TileDataExp,
    typename TileDataMax, typename TileDataScaling>
PTO_INTERNAL void TQUANT_IMPL(
    TileDataOut& dst, TileDataSrc& src, TileDataExp* exp, TileDataMax* max, TileDataScaling* scaling)
{
    CheckTQuantMxTypes<quant_type, typename TileDataSrc::DType, typename TileDataOut::DType>();
    constexpr bool exp2D = (TileDataExp::Rows > 1);
    FlatTile1D<TileDataMax> flatMax(1, TileDataMax::Rows * TileDataMax::Cols);
    TRESHAPE_IMPL(flatMax, *max);
    FlatTile1D<TileDataScaling> flatScaling(1, TileDataScaling::Rows * TileDataScaling::Cols);
    TRESHAPE_IMPL(flatScaling, *scaling);
    const uint64_t savedCtrl = get_ctrl();
    set_ctrl(static_cast<uint64_t>(1) << 50);
    if constexpr (exp2D) {
        DispatchTQuantMxNd<quant_type, scale_alg, true>(dst, src, *exp, flatMax, flatScaling);
    } else {
        FlatTile1D<TileDataExp> flatExp(1, TileDataExp::Rows * TileDataExp::Cols);
        TRESHAPE_IMPL(flatExp, *exp);
        DispatchTQuantMxNd<quant_type, scale_alg, false>(dst, src, flatExp, flatMax, flatScaling);
        TRESHAPE_IMPL(*exp, flatExp);
    }
    set_ctrl(savedCtrl);
}

template <typename TileDataSrc, typename TileDataExp>
PTO_INTERNAL void ValidateDnInterleaveShape(TileDataSrc& src, TileDataExp* exp)
{
    constexpr uint32_t interleavedExpRows = (TileDataSrc::Rows + 63) / 64;
    constexpr uint32_t interleavedExpCols = ((TileDataSrc::Cols * 2 + 31) / 32) * 32;
    PTO_STATIC_ASSERT(TileDataSrc::Rows % 64 == 0, "Fix: DN interleave requires 64-aligned tile rows.");
    PTO_STATIC_ASSERT(
        TileDataExp::Rows == interleavedExpRows && TileDataExp::Cols == interleavedExpCols,
        "Fix: DN interleaved exponent tile shape must be [ceil(M/64), align32(2*N)].");
    PTO_ASSERT(
        src.GetValidRow() % 64 == 0,
        "Fix: DN interleave requires src.GetValidRow() to be a multiple of 64. src.GetValidRow()=%u.",
        static_cast<unsigned>(src.GetValidRow()));
    PTO_ASSERT(
        exp->GetValidRow() == CeilDivision(src.GetValidRow(), 64U) && exp->GetValidCol() == src.GetValidCol() * 2,
        "Fix: DN interleaved exponent valid shape must be [ceil(validM/64), 2*validN]. "
        "exp actual: validRow=%u, validCol=%u; src: validRow=%u, validCol=%u; "
        "exp expected: validRow=%u, validCol=%u.",
        static_cast<unsigned>(exp->GetValidRow()), static_cast<unsigned>(exp->GetValidCol()),
        static_cast<unsigned>(src.GetValidRow()), static_cast<unsigned>(src.GetValidCol()),
        static_cast<unsigned>(CeilDivision(src.GetValidRow(), 64U)), static_cast<unsigned>(src.GetValidCol() * 2));
}

// Generic grp_axis + mx_alg dispatch (5-tile). grp_axis=0 (DN) calls *_Impl_DN,
// grp_axis=1 (ND) forwards to the ND pipeline. For DN, interleave=true writes E8M0
// directly as [groupPair, col, groupInPair].
template <
    int grp_axis, MxQuantAlg mx_alg, bool interleave, typename TileDataOut, typename TileDataSrc, typename TileDataExp,
    typename TileDataMax, typename TileDataScaling>
PTO_INTERNAL void TQUANT_IMPL(
    TileDataOut& dst, TileDataSrc& src, TileDataExp* exp, TileDataMax* max, TileDataScaling* scaling)
{
    constexpr bool isFp8 = (mx_alg == MxQuantAlg::OcpMxFp8E4M3 || mx_alg == MxQuantAlg::NvMxFp8E4M3);
    constexpr bool isNv = (mx_alg == MxQuantAlg::NvMxFp8E4M3 || mx_alg == MxQuantAlg::NvMxFp4E2M1);
    constexpr QuantType quant_type = isFp8 ? QuantType::MXFP8 : QuantType::MXFP4_E2M1;
    constexpr QuantScaleAlg scale_alg = isNv ? QuantScaleAlg::NV : QuantScaleAlg::OCP;
    CheckTQuantMxTypes<quant_type, typename TileDataSrc::DType, typename TileDataOut::DType>();
    if constexpr (grp_axis == 0) {
        if constexpr (interleave) {
            ValidateDnInterleaveShape(src, exp);
        }
        const uint64_t savedCtrl = get_ctrl();
        set_ctrl(static_cast<uint64_t>(1) << 50);
        if constexpr (quant_type == QuantType::MXFP8) {
            TQuant_MXFP8_Impl_DN<
                scale_alg, interleave, TileDataOut, TileDataSrc, TileDataExp, TileDataMax, TileDataScaling>(
                dst.data(), exp->data(), max->data(), scaling->data(), src.data(), src.GetValidRow(),
                src.GetValidCol());
        } else {
            TQuant_MXFP4_E2M1_Impl_DN<
                scale_alg, interleave, TileDataOut, TileDataSrc, TileDataExp, TileDataMax, TileDataScaling>(
                dst.data(), exp->data(), max->data(), scaling->data(), src.data(), src.GetValidRow(),
                src.GetValidCol());
        }
        set_ctrl(savedCtrl);
    } else {
        static_assert(grp_axis == 1, "Fix: grp_axis must be 0 (DN) or 1 (ND).");
        static_assert(!interleave, "Fix: exponent interleave is only supported for DN (grp_axis=0).");
        TQUANT_IMPL<quant_type, scale_alg, TileDataOut, TileDataSrc, TileDataExp, TileDataMax, TileDataScaling>(
            dst, src, exp, max, scaling);
    }
}

template <
    int grp_axis, MxQuantAlg mx_alg, typename TileDataOut, typename TileDataSrc, typename TileDataExp,
    typename TileDataMax, typename TileDataScaling>
PTO_INTERNAL void TQUANT_IMPL(
    TileDataOut& dst, TileDataSrc& src, TileDataExp* exp, TileDataMax* max, TileDataScaling* scaling)
{
    TQUANT_IMPL<grp_axis, mx_alg, false, TileDataOut, TileDataSrc, TileDataExp, TileDataMax, TileDataScaling>(
        dst, src, exp, max, scaling);
}
} // namespace pto
#endif // TQUANT_HPP
