/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_MATRIX_HPP
#define PTO_CPU_LINX_MATRIX_HPP
#include <pto/cpu/linx/vector.hpp>
namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN
using NoOperand = fixp::NoOperand;
template <class A, class B>
constexpr int mx_scale_mask_v = [] {
    constexpr int a = linx_cpu::code<element_type_t<A>>, b = linx_cpu::code<element_type_t<B>>;
    return !matrix_mx_input_supported(a) || !matrix_mx_input_supported(b) ?
               -1 :
               int(matrix_mx_input_needs_scale(a)) + 2 * int(matrix_mx_input_needs_scale(b));
}();
namespace linx_cpu {
template <class T>
decltype(auto) optionOperand(T* ptr)
{
    if constexpr (std::is_same_v<T, fixp::NoOperand>)
        return (noOperand);
    else {
        require(ptr != nullptr, "missing matrix option operand");
        return *ptr;
    }
}
template <
    bool Acc, bool Bias, int Mask, bool ExplicitM, bool IsGemv = false, class D, class A, class B, class E, class SA,
    class SB, class O>
void executeMatrix(D& d, const A& a, const B& b, const E& e, const SA& sa, const SB& sb, const O& opt, size_t groupM)
{
    constexpr auto attr = O::Attr;
    constexpr bool sharedA = A::Loc == Location::Shared, sharedB = B::Loc == Location::Shared;
    static_assert(D::LogicalTileBytes <= 65536, "Matrix destination exceeds 64 KiB");
    if constexpr (!sharedA)
        static_assert(A::LogicalTileBytes <= 65536, "Local matrix left operand exceeds 64 KiB");
    if constexpr (!sharedB)
        static_assert(B::LogicalTileBytes <= 65536, "Local matrix right operand exceeds 64 KiB");
    if constexpr (Acc || Bias)
        static_assert(E::LogicalTileBytes <= 65536, "Matrix accumulator or bias operand exceeds 64 KiB");
    if constexpr ((Mask & 1) != 0 && !sharedA)
        static_assert(SA::LogicalTileBytes <= 65536, "Local matrix left scale exceeds 64 KiB");
    if constexpr ((Mask & 2) != 0 && !sharedB)
        static_assert(SB::LogicalTileBytes <= 65536, "Local matrix right scale exceeds 64 KiB");
    static_assert(!sharedA || sharedB);
    static_assert(!ExplicitM || (!sharedA && sharedB));
    static_assert(is_valid_fixp_attr(attr));
    static_assert(
        (attr.CubeCtrl & CubeCtrlInternalAccHint) == 0 || Acc,
        "CCTRL acc_hint requires an accumulating matrix instruction");
    static_assert(
        (attr.CubeCtrl & CubeCtrlRawAccumulator) == 0 ||
            (attr.PreQuant == FixpPreQuantMode::None && attr.Relu == FixpReluMode::None && !attr.RowMaxEn &&
             !attr.GroupMaxEn),
        "CCTRL raw_acc forbids output FPATR post-processing");
    static_assert(
        attr.CScaleEn == !std::is_same_v<typename O::CScaleTile, fixp::NoOperand>,
        "FPATR CScaleEn requires a CScale tile operand");
    if constexpr (attr.CScaleEn) {
        static_assert(Acc && !IsGemv, "FPATR CScale is supported only on accumulating matrix multiplication");
        static_assert(code<dtype_t<E>> == type_fp32, "FPATR CScale requires an FP32 accumulator");
        static_assert(
            std::is_same_v<dtype_t<typename O::CScaleTile>, uint8_t> && O::CScaleTile::BFractal == BLayout::CubeM32 &&
                O::CScaleTile::SFractal == SLayout::NoneBox,
            "FPATR CScale requires a Local U8 CUBE_M32 tile");
    }
    static_assert(matrix_output_type_legal<attr, A, B, D, (Mask != 0)>());
    if constexpr (Acc || Bias)
        static_assert(matrix_accumulator_type_legal<A, B, E, (Mask != 0)>());

    static_assert(!attr.TransA || sharedA);
    static_assert(!attr.TransB || sharedB);
    if constexpr (Acc)
        require(static_cast<const void*>(&d) != static_cast<const void*>(&e), "matrix accumulator aliases destination");
    if constexpr (Mask & 1)
        static_assert(
            code<dtype_t<SA>> == matrix_mx_scale_carrier_type(code<dtype_t<A>>) &&
            (SA::Loc == Location::Shared) == sharedA);
    if constexpr (Mask & 2)
        static_assert(
            code<dtype_t<SB>> == matrix_mx_scale_carrier_type(code<dtype_t<B>>) &&
            (SB::Loc == Location::Shared) == sharedB);
    size_t m = ExplicitM ? groupM :
               sharedA   ? (attr.TransA ? validCols(a) : validRows(a)) :
               sharedB   ? 4 * validRows(a) :
                           validRows(a);
    size_t n = sharedB && !attr.TransB ? validRows(b) : validCols(b);
    size_t k = attr.TransA ? validRows(a) : validCols(a);
    require(
        m <= 128 && k == size_t(sharedB && !attr.TransB ? validCols(b) : validRows(b)), "matrix dimensions disagree");
    if constexpr (ExplicitM)
        require(m > 0, "empty groupM");
    auto& rowIn = optionOperand(opt.RowIn);
    auto& quant = optionOperand(opt.Quant);
    auto& relu = optionOperand(opt.Relu);
    auto& rowOut = optionOperand(opt.RowOut);
    auto& groupOut = optionOperand(opt.GroupOut);
    auto& cs = optionOperand(opt.CScale);
    constexpr int sources = !std::is_same_v<typename O::RowMaxIn, fixp::NoOperand> +
                            2 * int(!std::is_same_v<typename O::QuantTile, fixp::NoOperand>) +
                            4 * int(!std::is_same_v<typename O::ReluTile, fixp::NoOperand>);
    constexpr int outputs = int(attr.RowMaxEn) + 2 * int(attr.GroupMaxEn);
    matrix<attr, Acc, Bias, Mask, sources, outputs>(
        d, a, b, e, sa, sb, cs, rowIn, quant, relu, rowOut, groupOut, opt.QuantDescriptor, opt.LReluDescriptor, m, n,
        k);
}
template <
    bool Acc, bool Bias, int Mask, bool ExplicitM, class D, class A, class B, class E, class SA, class SB, class O>
void executeGemv(D& d, const A& a, const B& b, const E& e, const SA& sa, const SB& sb, const O& opt, size_t groupM)
{
    executeMatrix<Acc, Bias, Mask, ExplicitM, true>(d, a, b, e, sa, sb, opt, groupM);
}
} // namespace linx_cpu
template <
    is_tile_data_v tile_shape_d, is_local_tile_v tile_shape_mtx, is_local_tile_v tile_shape_vec,
    fixp::is_options_v Options>
void TGEMV(tile_shape_d& d, tile_shape_mtx& mtx, tile_shape_vec& vec, const Options& options)
{
    linx_cpu::executeGemv<false, false, 0, false>(
        d, vec, mtx, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_local_tile_v tile_shape_mtx,
    is_local_tile_v tile_shape_vec>
void TGEMV(tile_shape_d& d, tile_shape_mtx& mtx, tile_shape_vec& vec)
{
    linx_cpu::executeGemv<false, false, 0, false>(
        d, vec, mtx, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c, is_local_tile_v tile_shape_mtx,
    is_local_tile_v tile_shape_vec, fixp::is_options_v Options>
void TGEMV_ACC(tile_shape_d& d, tile_shape_c& c, tile_shape_mtx& mtx, tile_shape_vec& vec, const Options& options)
{
    linx_cpu::executeGemv<true, false, 0, false>(d, vec, mtx, c, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c,
    is_local_tile_v tile_shape_mtx, is_local_tile_v tile_shape_vec>
void TGEMV_ACC(tile_shape_d& d, tile_shape_c& c, tile_shape_mtx& mtx, tile_shape_vec& vec)
{
    linx_cpu::executeGemv<true, false, 0, false>(
        d, vec, mtx, c, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    is_tile_data_v tile_shape_d, is_local_tile_v tile_shape_mtx, is_local_tile_v tile_shape_vec,
    is_tile_data_v tile_shape_bias, fixp::is_options_v Options>
void TGEMV_BIAS(
    tile_shape_d& d, tile_shape_mtx& mtx, tile_shape_vec& vec, tile_shape_bias& bias, const Options& options)
{
    linx_cpu::executeGemv<false, true, 0, false>(
        d, vec, mtx, bias, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_local_tile_v tile_shape_mtx,
    is_local_tile_v tile_shape_vec, is_tile_data_v tile_shape_bias>
void TGEMV_BIAS(tile_shape_d& d, tile_shape_mtx& mtx, tile_shape_vec& vec, tile_shape_bias& bias)
{
    linx_cpu::executeGemv<false, true, 0, false>(
        d, vec, mtx, bias, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_local_tile_v tile_shape_mtx,
    is_local_tile_v tile_shape_smtx, is_local_tile_v tile_shape_vec, is_local_tile_v tile_shape_svec>
    requires(mx_scale_mask_v<tile_shape_vec, tile_shape_mtx> == 3)
void TGEMV_MX(tile_shape_d& d, tile_shape_mtx& mtx, tile_shape_smtx& smtx, tile_shape_vec& vec, tile_shape_svec& svec)
{
    linx_cpu::executeGemv<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, linx_cpu::noOperand, svec, smtx, fixp::Options<Attr>{}, 0);
}
template <
    int ScaleMask = 3, is_tile_data_v tile_shape_d, is_local_tile_v tile_shape_mtx, typename tile_shape_smtx,
    is_local_tile_v tile_shape_vec, typename tile_shape_svec, fixp::is_options_v Options>
    requires(mx_scale_mask_v<tile_shape_vec, tile_shape_mtx> == ScaleMask)
void TGEMV_MX(
    tile_shape_d& d, tile_shape_mtx& mtx, tile_shape_smtx& smtx, tile_shape_vec& vec, tile_shape_svec& svec,
    const Options& options)
{
    linx_cpu::executeGemv<false, false, ScaleMask, false>(d, vec, mtx, linx_cpu::noOperand, svec, smtx, options, 0);
}
template <is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v Vec, fixp::is_options_v Options>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 0)
void TGEMV_MX(D& d, Mtx& mtx, Vec& vec, const Options& options)
{
    linx_cpu::executeGemv<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v Vec, is_local_tile_v ScaleVec, fixp::is_options_v Options>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 1)
void TGEMV_MX(D& d, Mtx& mtx, Vec& vec, ScaleVec& scale_vec, const Options& options)
{
    linx_cpu::executeGemv<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, linx_cpu::noOperand, scale_vec, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v ScaleMtx, is_local_tile_v Vec, fixp::is_options_v Options>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 2)
void TGEMV_MX(D& d, Mtx& mtx, ScaleMtx& scale_mtx, Vec& vec, const Options& options)
{
    linx_cpu::executeGemv<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, linx_cpu::noOperand, linx_cpu::noOperand, scale_mtx, options, 0);
}
template <FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v Vec>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 0)
void TGEMV_MX(D& d, Mtx& mtx, Vec& vec)
{
    linx_cpu::executeGemv<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v Vec, is_local_tile_v ScaleVec>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 1)
void TGEMV_MX(D& d, Mtx& mtx, Vec& vec, ScaleVec& scale_vec)
{
    linx_cpu::executeGemv<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, linx_cpu::noOperand, scale_vec, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v ScaleMtx, is_local_tile_v Vec>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 2)
void TGEMV_MX(D& d, Mtx& mtx, ScaleMtx& scale_mtx, Vec& vec)
{
    linx_cpu::executeGemv<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, linx_cpu::noOperand, linx_cpu::noOperand, scale_mtx, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c,
    is_local_tile_v tile_shape_mtx, is_local_tile_v tile_shape_smtx, is_local_tile_v tile_shape_vec,
    is_local_tile_v tile_shape_svec>
    requires(mx_scale_mask_v<tile_shape_vec, tile_shape_mtx> == 3)
void TGEMV_MX_ACC(
    tile_shape_d& d, tile_shape_c& c, tile_shape_mtx& mtx, tile_shape_smtx& smtx, tile_shape_vec& vec,
    tile_shape_svec& svec)
{
    linx_cpu::executeGemv<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, c, svec, smtx, fixp::Options<Attr>{}, 0);
}
template <
    int ScaleMask = 3, is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c, is_local_tile_v tile_shape_mtx,
    typename tile_shape_smtx, is_local_tile_v tile_shape_vec, typename tile_shape_svec, fixp::is_options_v Options>
    requires(mx_scale_mask_v<tile_shape_vec, tile_shape_mtx> == ScaleMask)
void TGEMV_MX_ACC(
    tile_shape_d& d, tile_shape_c& c, tile_shape_mtx& mtx, tile_shape_smtx& smtx, tile_shape_vec& vec,
    tile_shape_svec& svec, const Options& options)
{
    linx_cpu::executeGemv<true, false, ScaleMask, false>(d, vec, mtx, c, svec, smtx, options, 0);
}
template <is_tile_data_v D, is_tile_data_v C, is_local_tile_v Mtx, is_local_tile_v Vec, fixp::is_options_v Options>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 0)
void TGEMV_MX_ACC(D& d, C& c, Mtx& mtx, Vec& vec, const Options& options)
{
    linx_cpu::executeGemv<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, c, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_tile_data_v C, is_local_tile_v Mtx, is_local_tile_v Vec, is_local_tile_v ScaleVec,
    fixp::is_options_v Options>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 1)
void TGEMV_MX_ACC(D& d, C& c, Mtx& mtx, Vec& vec, ScaleVec& scale_vec, const Options& options)
{
    linx_cpu::executeGemv<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, c, scale_vec, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_tile_data_v C, is_local_tile_v Mtx, is_local_tile_v ScaleMtx, is_local_tile_v Vec,
    fixp::is_options_v Options>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 2)
void TGEMV_MX_ACC(D& d, C& c, Mtx& mtx, ScaleMtx& scale_mtx, Vec& vec, const Options& options)
{
    linx_cpu::executeGemv<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, c, linx_cpu::noOperand, scale_mtx, options, 0);
}
template <FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_tile_data_v C, is_local_tile_v Mtx, is_local_tile_v Vec>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 0)
void TGEMV_MX_ACC(D& d, C& c, Mtx& mtx, Vec& vec)
{
    linx_cpu::executeGemv<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, c, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_tile_data_v C, is_local_tile_v Mtx, is_local_tile_v Vec,
    is_local_tile_v ScaleVec>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 1)
void TGEMV_MX_ACC(D& d, C& c, Mtx& mtx, Vec& vec, ScaleVec& scale_vec)
{
    linx_cpu::executeGemv<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, c, scale_vec, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_tile_data_v C, is_local_tile_v Mtx, is_local_tile_v ScaleMtx,
    is_local_tile_v Vec>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 2)
void TGEMV_MX_ACC(D& d, C& c, Mtx& mtx, ScaleMtx& scale_mtx, Vec& vec)
{
    linx_cpu::executeGemv<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, c, linx_cpu::noOperand, scale_mtx, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_local_tile_v tile_shape_mtx,
    is_local_tile_v tile_shape_smtx, is_local_tile_v tile_shape_vec, is_local_tile_v tile_shape_svec,
    is_tile_data_v tile_shape_bias>
    requires(mx_scale_mask_v<tile_shape_vec, tile_shape_mtx> == 3)
void TGEMV_MX_BIAS(
    tile_shape_d& d, tile_shape_mtx& mtx, tile_shape_smtx& smtx, tile_shape_vec& vec, tile_shape_svec& svec,
    tile_shape_bias& bias)
{
    linx_cpu::executeGemv<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, bias, svec, smtx, fixp::Options<Attr>{}, 0);
}
template <
    int ScaleMask = 3, is_tile_data_v tile_shape_d, is_local_tile_v tile_shape_mtx, typename tile_shape_smtx,
    is_local_tile_v tile_shape_vec, typename tile_shape_svec, is_tile_data_v tile_shape_bias,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<tile_shape_vec, tile_shape_mtx> == ScaleMask)
void TGEMV_MX_BIAS(
    tile_shape_d& d, tile_shape_mtx& mtx, tile_shape_smtx& smtx, tile_shape_vec& vec, tile_shape_svec& svec,
    tile_shape_bias& bias, const Options& options)
{
    linx_cpu::executeGemv<false, true, ScaleMask, false>(d, vec, mtx, bias, svec, smtx, options, 0);
}
template <is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v Vec, is_tile_data_v Bias, fixp::is_options_v Options>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 0)
void TGEMV_MX_BIAS(D& d, Mtx& mtx, Vec& vec, Bias& bias, const Options& options)
{
    linx_cpu::executeGemv<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, bias, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v Vec, is_local_tile_v ScaleVec, is_tile_data_v Bias,
    fixp::is_options_v Options>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 1)
void TGEMV_MX_BIAS(D& d, Mtx& mtx, Vec& vec, ScaleVec& scale_vec, Bias& bias, const Options& options)
{
    linx_cpu::executeGemv<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, bias, scale_vec, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v ScaleMtx, is_local_tile_v Vec, is_tile_data_v Bias,
    fixp::is_options_v Options>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 2)
void TGEMV_MX_BIAS(D& d, Mtx& mtx, ScaleMtx& scale_mtx, Vec& vec, Bias& bias, const Options& options)
{
    linx_cpu::executeGemv<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, bias, linx_cpu::noOperand, scale_mtx, options, 0);
}
template <FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v Vec, is_tile_data_v Bias>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 0)
void TGEMV_MX_BIAS(D& d, Mtx& mtx, Vec& vec, Bias& bias)
{
    linx_cpu::executeGemv<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, bias, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v Vec, is_local_tile_v ScaleVec,
    is_tile_data_v Bias>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 1)
void TGEMV_MX_BIAS(D& d, Mtx& mtx, Vec& vec, ScaleVec& scale_vec, Bias& bias)
{
    linx_cpu::executeGemv<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, bias, scale_vec, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_tile_v Mtx, is_local_tile_v ScaleMtx, is_local_tile_v Vec,
    is_tile_data_v Bias>
    requires(
        tile_role_v<Mtx> == Location::Right && tile_role_v<Vec> == Location::Left && mx_scale_mask_v<Vec, Mtx> == 2)
void TGEMV_MX_BIAS(D& d, Mtx& mtx, ScaleMtx& scale_mtx, Vec& vec, Bias& bias)
{
    linx_cpu::executeGemv<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(vec)>, std::remove_cvref_t<decltype(mtx)>>, false>(
        d, vec, mtx, bias, linx_cpu::noOperand, scale_mtx, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a,
    is_local_or_shared_right tile_shape_b>
void TMATMUL(tile_shape_c& c, tile_shape_a& a, tile_shape_b& b)
{
    linx_cpu::executeMatrix<false, false, 0, false>(
        c, a, b, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a,
    is_local_or_shared_right tile_shape_b>
void TMATMUL(tile_shape_c& c, tile_shape_a& a, tile_shape_b& b, size_t groupM)
{
    linx_cpu::executeMatrix<false, false, 0, true>(
        c, a, b, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, groupM);
}
template <
    is_tile_data_v tile_shape_d, is_local_or_shared_left tile_shape_a, is_local_or_shared_right tile_shape_b,
    fixp::is_options_v Options>
void TMATMUL(tile_shape_d& d, tile_shape_a& a, tile_shape_b& b, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<false, false, 0, true>(
        d, a, b, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, options, groupM);
}
template <
    is_tile_data_v tile_shape_d, is_local_or_shared_left tile_shape_a, is_local_or_shared_right tile_shape_b,
    fixp::is_options_v Options>
void TMATMUL(tile_shape_d& d, tile_shape_a& a, tile_shape_b& b, const Options& options)
{
    linx_cpu::executeMatrix<false, false, 0, false>(
        d, a, b, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c,
    is_local_or_shared_left tile_shape_a, is_local_or_shared_right tile_shape_b>
void TMATMUL_ACC(tile_shape_d& d, tile_shape_c& c, tile_shape_a& a, tile_shape_b& b)
{
    linx_cpu::executeMatrix<true, false, 0, false>(
        d, a, b, c, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c,
    is_local_or_shared_left tile_shape_a, is_local_or_shared_right tile_shape_b>
void TMATMUL_ACC(tile_shape_d& d, tile_shape_c& c, tile_shape_a& a, tile_shape_b& b, size_t groupM)
{
    linx_cpu::executeMatrix<true, false, 0, true>(
        d, a, b, c, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, groupM);
}
template <
    is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a,
    is_local_or_shared_right tile_shape_b, fixp::is_options_v Options>
void TMATMUL_ACC(tile_shape_d& d, tile_shape_c& c, tile_shape_a& a, tile_shape_b& b, const Options& options)
{
    linx_cpu::executeMatrix<true, false, 0, false>(d, a, b, c, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a,
    is_local_or_shared_right tile_shape_b, fixp::is_options_v Options>
void TMATMUL_ACC(
    tile_shape_d& d, tile_shape_c& c, tile_shape_a& a, tile_shape_b& b, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<true, false, 0, true>(
        d, a, b, c, linx_cpu::noOperand, linx_cpu::noOperand, options, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a,
    is_local_or_shared_right tile_shape_b, is_tile_data_v tile_shape_bias>
void TMATMUL_BIAS(tile_shape_c& c, tile_shape_a& a, tile_shape_b& b, tile_shape_bias& bias)
{
    linx_cpu::executeMatrix<false, true, 0, false>(
        c, a, b, bias, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a,
    is_local_or_shared_right tile_shape_b, is_tile_data_v tile_shape_bias>
void TMATMUL_BIAS(tile_shape_c& c, tile_shape_a& a, tile_shape_b& b, tile_shape_bias& bias, size_t groupM)
{
    linx_cpu::executeMatrix<false, true, 0, true>(
        c, a, b, bias, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, groupM);
}
template <
    is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a, is_local_or_shared_right tile_shape_b,
    is_tile_data_v tile_shape_bias, fixp::is_options_v Options>
void TMATMUL_BIAS(tile_shape_c& c, tile_shape_a& a, tile_shape_b& b, tile_shape_bias& bias, const Options& options)
{
    linx_cpu::executeMatrix<false, true, 0, false>(c, a, b, bias, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a, is_local_or_shared_right tile_shape_b,
    is_tile_data_v tile_shape_bias, fixp::is_options_v Options>
void TMATMUL_BIAS(
    tile_shape_c& c, tile_shape_a& a, tile_shape_b& b, tile_shape_bias& bias, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<false, true, 0, true>(
        c, a, b, bias, linx_cpu::noOperand, linx_cpu::noOperand, options, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a,
    typename tile_shape_ascale, is_local_or_shared_right tile_shape_b, typename tile_shape_bscale>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == 3)
void TMATMUL_MX(tile_shape_c& c, tile_shape_a& a, tile_shape_ascale& ascale, tile_shape_b& b, tile_shape_bscale& bscale)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        c, a, b, linx_cpu::noOperand, ascale, bscale, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a,
    typename tile_shape_ascale, is_local_or_shared_right tile_shape_b, typename tile_shape_bscale>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == 3)
void TMATMUL_MX(
    tile_shape_c& c, tile_shape_a& a, tile_shape_ascale& ascale, tile_shape_b& b, tile_shape_bscale& bscale,
    size_t groupM)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        c, a, b, linx_cpu::noOperand, ascale, bscale, fixp::Options<Attr>{}, groupM);
}
template <
    int ScaleMask = 3, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a, typename tile_shape_ascale,
    is_local_or_shared_right tile_shape_b, typename tile_shape_bscale, fixp::is_options_v Options>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == ScaleMask)
void TMATMUL_MX(
    tile_shape_c& c, tile_shape_a& a, tile_shape_ascale& ascale, tile_shape_b& b, tile_shape_bscale& bscale,
    const Options& options)
{
    linx_cpu::executeMatrix<false, false, ScaleMask, false>(c, a, b, linx_cpu::noOperand, ascale, bscale, options, 0);
}
template <
    int ScaleMask = 3, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a, typename tile_shape_ascale,
    is_local_or_shared_right tile_shape_b, typename tile_shape_bscale, fixp::is_options_v Options>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == ScaleMask)
void TMATMUL_MX(
    tile_shape_c& c, tile_shape_a& a, tile_shape_ascale& ascale, tile_shape_b& b, tile_shape_bscale& bscale,
    const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<false, false, ScaleMask, true>(
        c, a, b, linx_cpu::noOperand, ascale, bscale, options, groupM);
}
template <is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B, fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX(D& d, A& a, B& b, const Options& options)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_local_or_shared_left A, is_any_tile_data_v SA, is_local_or_shared_right B,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX(D& d, A& a, SA& sa, B& b, const Options& options)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, linx_cpu::noOperand, sa, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B, is_any_tile_data_v SB,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX(D& d, A& a, B& b, SB& sb, const Options& options)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, linx_cpu::noOperand, linx_cpu::noOperand, sb, options, 0);
}
template <FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX(D& d, A& a, B& b)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_any_tile_data_v SA,
    is_local_or_shared_right B>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX(D& d, A& a, SA& sa, B& b)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, linx_cpu::noOperand, sa, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B,
    is_any_tile_data_v SB>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX(D& d, A& a, B& b, SB& sb)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, linx_cpu::noOperand, linx_cpu::noOperand, sb, fixp::Options<Attr>{}, 0);
}
template <is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B, fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX(D& d, A& a, B& b, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, options, groupM);
}
template <
    is_tile_data_v D, is_local_or_shared_left A, is_any_tile_data_v SA, is_local_or_shared_right B,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX(D& d, A& a, SA& sa, B& b, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, linx_cpu::noOperand, sa, linx_cpu::noOperand, options, groupM);
}
template <
    is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B, is_any_tile_data_v SB,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX(D& d, A& a, B& b, SB& sb, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, linx_cpu::noOperand, linx_cpu::noOperand, sb, options, groupM);
}
template <FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX(D& d, A& a, B& b, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, linx_cpu::noOperand, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_any_tile_data_v SA,
    is_local_or_shared_right B>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX(D& d, A& a, SA& sa, B& b, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, linx_cpu::noOperand, sa, linx_cpu::noOperand, fixp::Options<Attr>{}, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B,
    is_any_tile_data_v SB>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX(D& d, A& a, B& b, SB& sb, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, linx_cpu::noOperand, linx_cpu::noOperand, sb, fixp::Options<Attr>{}, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c,
    is_local_or_shared_left tile_shape_a, typename tile_shape_sa, is_local_or_shared_right tile_shape_b,
    typename tile_shape_sb>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == 3)
void TMATMUL_MX_ACC(
    tile_shape_d& d, tile_shape_c& c, tile_shape_a& a, tile_shape_sa& scale_a, tile_shape_b& b, tile_shape_sb& scale_b)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, c, scale_a, scale_b, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c,
    is_local_or_shared_left tile_shape_a, typename tile_shape_sa, is_local_or_shared_right tile_shape_b,
    typename tile_shape_sb>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == 3)
void TMATMUL_MX_ACC(
    tile_shape_d& d, tile_shape_c& c, tile_shape_a& a, tile_shape_sa& scale_a, tile_shape_b& b, tile_shape_sb& scale_b,
    size_t groupM)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, c, scale_a, scale_b, fixp::Options<Attr>{}, groupM);
}
template <
    int ScaleMask = 3, is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a,
    typename tile_shape_sa, is_local_or_shared_right tile_shape_b, typename tile_shape_sb, fixp::is_options_v Options>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == ScaleMask)
void TMATMUL_MX_ACC(
    tile_shape_d& d, tile_shape_c& c, tile_shape_a& a, tile_shape_sa& scale_a, tile_shape_b& b, tile_shape_sb& scale_b,
    const Options& options)
{
    linx_cpu::executeMatrix<true, false, ScaleMask, false>(d, a, b, c, scale_a, scale_b, options, 0);
}
template <
    int ScaleMask = 3, is_tile_data_v tile_shape_d, is_tile_data_v tile_shape_c, is_local_or_shared_left tile_shape_a,
    typename tile_shape_sa, is_local_or_shared_right tile_shape_b, typename tile_shape_sb, fixp::is_options_v Options>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == ScaleMask)
void TMATMUL_MX_ACC(
    tile_shape_d& d, tile_shape_c& c, tile_shape_a& a, tile_shape_sa& scale_a, tile_shape_b& b, tile_shape_sb& scale_b,
    const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<true, false, ScaleMask, true>(d, a, b, c, scale_a, scale_b, options, groupM);
}
template <
    is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A, is_local_or_shared_right B,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX_ACC(D& d, C& c, A& a, B& b, const Options& options)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, c, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A, is_any_tile_data_v SA, is_local_or_shared_right B,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX_ACC(D& d, C& c, A& a, SA& sa, B& b, const Options& options)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, c, sa, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A, is_local_or_shared_right B, is_any_tile_data_v SB,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX_ACC(D& d, C& c, A& a, B& b, SB& sb, const Options& options)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, c, linx_cpu::noOperand, sb, options, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A,
    is_local_or_shared_right B>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX_ACC(D& d, C& c, A& a, B& b)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, c, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A, is_any_tile_data_v SA,
    is_local_or_shared_right B>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX_ACC(D& d, C& c, A& a, SA& sa, B& b)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, c, sa, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A,
    is_local_or_shared_right B, is_any_tile_data_v SB>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX_ACC(D& d, C& c, A& a, B& b, SB& sb)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, c, linx_cpu::noOperand, sb, fixp::Options<Attr>{}, 0);
}
template <
    is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A, is_local_or_shared_right B,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX_ACC(D& d, C& c, A& a, B& b, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, c, linx_cpu::noOperand, linx_cpu::noOperand, options, groupM);
}
template <
    is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A, is_any_tile_data_v SA, is_local_or_shared_right B,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX_ACC(D& d, C& c, A& a, SA& sa, B& b, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, c, sa, linx_cpu::noOperand, options, groupM);
}
template <
    is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A, is_local_or_shared_right B, is_any_tile_data_v SB,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX_ACC(D& d, C& c, A& a, B& b, SB& sb, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, c, linx_cpu::noOperand, sb, options, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A,
    is_local_or_shared_right B>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX_ACC(D& d, C& c, A& a, B& b, size_t groupM)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, c, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A, is_any_tile_data_v SA,
    is_local_or_shared_right B>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX_ACC(D& d, C& c, A& a, SA& sa, B& b, size_t groupM)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, c, sa, linx_cpu::noOperand, fixp::Options<Attr>{}, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_tile_data_v C, is_local_or_shared_left A,
    is_local_or_shared_right B, is_any_tile_data_v SB>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX_ACC(D& d, C& c, A& a, B& b, SB& sb, size_t groupM)
{
    linx_cpu::executeMatrix<
        true, false, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, c, linx_cpu::noOperand, sb, fixp::Options<Attr>{}, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_local_or_shared_left tile_shape_a,
    typename tile_shape_sa, is_local_or_shared_right tile_shape_b, typename tile_shape_sb,
    is_tile_data_v tile_shape_bias>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == 3)
void TMATMUL_MX_BIAS(
    tile_shape_d& d, tile_shape_a& a, tile_shape_sa& scale_a, tile_shape_b& b, tile_shape_sb& scale_b,
    tile_shape_bias& bias)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, bias, scale_a, scale_b, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v tile_shape_d, is_local_or_shared_left tile_shape_a,
    typename tile_shape_sa, is_local_or_shared_right tile_shape_b, typename tile_shape_sb,
    is_tile_data_v tile_shape_bias>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == 3)
void TMATMUL_MX_BIAS(
    tile_shape_d& d, tile_shape_a& a, tile_shape_sa& scale_a, tile_shape_b& b, tile_shape_sb& scale_b,
    tile_shape_bias& bias, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, bias, scale_a, scale_b, fixp::Options<Attr>{}, groupM);
}
template <
    int ScaleMask = 3, is_tile_data_v tile_shape_d, is_local_or_shared_left tile_shape_a, typename tile_shape_sa,
    is_local_or_shared_right tile_shape_b, typename tile_shape_sb, is_tile_data_v tile_shape_bias,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == ScaleMask)
void TMATMUL_MX_BIAS(
    tile_shape_d& d, tile_shape_a& a, tile_shape_sa& scale_a, tile_shape_b& b, tile_shape_sb& scale_b,
    tile_shape_bias& bias, const Options& options)
{
    linx_cpu::executeMatrix<false, true, ScaleMask, false>(d, a, b, bias, scale_a, scale_b, options, 0);
}
template <
    int ScaleMask = 3, is_tile_data_v tile_shape_d, is_local_or_shared_left tile_shape_a, typename tile_shape_sa,
    is_local_or_shared_right tile_shape_b, typename tile_shape_sb, is_tile_data_v tile_shape_bias,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<tile_shape_a, tile_shape_b> == ScaleMask)
void TMATMUL_MX_BIAS(
    tile_shape_d& d, tile_shape_a& a, tile_shape_sa& scale_a, tile_shape_b& b, tile_shape_sb& scale_b,
    tile_shape_bias& bias, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<false, true, ScaleMask, true>(d, a, b, bias, scale_a, scale_b, options, groupM);
}
template <
    is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B, is_tile_data_v Bias,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX_BIAS(D& d, A& a, B& b, Bias& bias, const Options& options)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, bias, linx_cpu::noOperand, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_local_or_shared_left A, is_any_tile_data_v SA, is_local_or_shared_right B, is_tile_data_v Bias,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX_BIAS(D& d, A& a, SA& sa, B& b, Bias& bias, const Options& options)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, bias, sa, linx_cpu::noOperand, options, 0);
}
template <
    is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B, is_any_tile_data_v SB, is_tile_data_v Bias,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX_BIAS(D& d, A& a, B& b, SB& sb, Bias& bias, const Options& options)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, bias, linx_cpu::noOperand, sb, options, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B,
    is_tile_data_v Bias>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX_BIAS(D& d, A& a, B& b, Bias& bias)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, bias, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_any_tile_data_v SA,
    is_local_or_shared_right B, is_tile_data_v Bias>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX_BIAS(D& d, A& a, SA& sa, B& b, Bias& bias)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, bias, sa, linx_cpu::noOperand, fixp::Options<Attr>{}, 0);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B,
    is_any_tile_data_v SB, is_tile_data_v Bias>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX_BIAS(D& d, A& a, B& b, SB& sb, Bias& bias)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, false>(
        d, a, b, bias, linx_cpu::noOperand, sb, fixp::Options<Attr>{}, 0);
}
template <
    is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B, is_tile_data_v Bias,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX_BIAS(D& d, A& a, B& b, Bias& bias, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, bias, linx_cpu::noOperand, linx_cpu::noOperand, options, groupM);
}
template <
    is_tile_data_v D, is_local_or_shared_left A, is_any_tile_data_v SA, is_local_or_shared_right B, is_tile_data_v Bias,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX_BIAS(D& d, A& a, SA& sa, B& b, Bias& bias, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, bias, sa, linx_cpu::noOperand, options, groupM);
}
template <
    is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B, is_any_tile_data_v SB, is_tile_data_v Bias,
    fixp::is_options_v Options>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX_BIAS(D& d, A& a, B& b, SB& sb, Bias& bias, const Options& options, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, bias, linx_cpu::noOperand, sb, options, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B,
    is_tile_data_v Bias>
    requires(mx_scale_mask_v<A, B> == 0)
void TMATMUL_MX_BIAS(D& d, A& a, B& b, Bias& bias, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, bias, linx_cpu::noOperand, linx_cpu::noOperand, fixp::Options<Attr>{}, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_any_tile_data_v SA,
    is_local_or_shared_right B, is_tile_data_v Bias>
    requires(mx_scale_mask_v<A, B> == 1)
void TMATMUL_MX_BIAS(D& d, A& a, SA& sa, B& b, Bias& bias, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, bias, sa, linx_cpu::noOperand, fixp::Options<Attr>{}, groupM);
}
template <
    FixpAttr Attr = FixpAttr{}, is_tile_data_v D, is_local_or_shared_left A, is_local_or_shared_right B,
    is_any_tile_data_v SB, is_tile_data_v Bias>
    requires(mx_scale_mask_v<A, B> == 2)
void TMATMUL_MX_BIAS(D& d, A& a, B& b, SB& sb, Bias& bias, size_t groupM)
{
    linx_cpu::executeMatrix<
        false, true, mx_scale_mask_v<std::remove_cvref_t<decltype(a)>, std::remove_cvref_t<decltype(b)>>, true>(
        d, a, b, bias, linx_cpu::noOperand, sb, fixp::Options<Attr>{}, groupM);
}
PTO_CPU_TARGET_NAMESPACE_END
} // namespace pto
#endif
