/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
// Arch-agnostic TMatmul/GEMV/MX/BIAS implementation wrappers shared by a5, a6 and a6r2.
//
// These wrappers call the arch-specific TMatmul/TMatmulBias (which select the
// mad variant) and CheckMadValid/CheckMadMxValid (which encode the per-arch
// type rules). Therefore this fragment MUST be included by the arch TMatmul.hpp
// AFTER those arch-specific definitions are in scope. TMatmulMx/TMatmulMxBias and
// CheckDynamicMmad come from TMatmulCommon.hpp, which the arch file includes
// earlier.
#ifndef PTO_TMATMUL_IMPLS_HPP
#define PTO_TMATMUL_IMPLS_HPP

namespace pto {

template <
    AccPhase Phase = AccPhase::Unspecified, typename TileRes, typename TileLeft, typename TileRight, typename TileBias>
PTO_INTERNAL void TMATMUL_BIAS_IMPL(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, TileBias& biasData)
{
    // cmatrixSource control matrix source, 0: C matrix is in L0C, 1: C matrix is in C2
    // cmatrixInitVal Indicates the initial matrix, 1: the number in C matrix is 0, 0：use the real number in C matrix
    CheckMadValid<TileRes, TileLeft, TileRight, TileLeft::ValidRow>();
    static_assert(std::is_same_v<typename TileRes::DType, typename TileBias::DType>, "No supported bias data type.");
    static_assert(
        (TileBias::Loc == TileType::Bias) && (TileBias::Rows == 1) && (TileBias::isRowMajor),
        "Non-conforming bias fractal.");

    uint16_t m = aMatrix.GetValidRow();
    uint16_t k = aMatrix.GetValidCol();
    uint16_t n = bMatrix.GetValidCol();
    CheckDynamicMmad(m, k, n);
    CheckMadValidShape(cMatrix, aMatrix, bMatrix, m, k, n);
    CheckMadBiasValidShape(biasData, n);

    TMatmulBias<Phase, TileRes, TileLeft, TileRight, true, false, true>(
        cMatrix.data(), aMatrix.data(), bMatrix.data(), biasData.data(), m, k, n);
}

template <AccPhase Phase = AccPhase::Unspecified, typename TileRes, typename TileLeft, typename TileRight>
PTO_INTERNAL void TGEMV_IMPL(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix)
{
    CheckMadValid<TileRes, TileLeft, TileRight, 1>();
    uint16_t k = bMatrix.GetValidRow();
    uint16_t n = bMatrix.GetValidCol();
    PTO_ASSERT(
        k >= 1 && k <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid aMatrixCol is [1, 4095]. aMatrixCol=%u, limit=%u.", k, MMAD_MAX_SUPPORT_LENGTH);
    PTO_ASSERT(
        n >= 1 && n <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid bMatrixCol is [1, 4095]. bMatrixCol=%u, limit=%u.", n, MMAD_MAX_SUPPORT_LENGTH);
    CheckMadValidShape(cMatrix, aMatrix, bMatrix, 1, k, n, true);
    TMatmul<Phase, TileRes, TileLeft, TileRight, false, true, false>(
        cMatrix.data(), aMatrix.data(), bMatrix.data(), 1, k, n);
}

template <AccPhase Phase = AccPhase::Unspecified, typename TileRes, typename TileLeft, typename TileRight>
PTO_INTERNAL void TGEMV_ACC_IMPL(TileRes& cOutMatrix, TileRes& cInMatrix, TileLeft& aMatrix, TileRight& bMatrix)
{
    CheckMadValid<TileRes, TileLeft, TileRight, 1>();
    PTO_ASSERT(
        cOutMatrix.data() == cInMatrix.data(),
        "TGEMV_ACC: cOutMatrix and cInMatrix must reference the same accumulator tile. sameAddress=%u.",
        static_cast<unsigned>(cOutMatrix.data() == cInMatrix.data()));
    uint16_t k = bMatrix.GetValidRow();
    uint16_t n = bMatrix.GetValidCol();
    PTO_ASSERT(
        k >= 1 && k <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid aMatrixCol is [1, 4095]. aMatrixCol=%u, limit=%u.", k, MMAD_MAX_SUPPORT_LENGTH);
    PTO_ASSERT(
        n >= 1 && n <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid bMatrixCol is [1, 4095]. bMatrixCol=%u, limit=%u.", n, MMAD_MAX_SUPPORT_LENGTH);
    CheckMadAccValidShape(cOutMatrix, cInMatrix);
    CheckMadValidShape(cOutMatrix, aMatrix, bMatrix, 1, k, n, true);
    TMatmul<Phase, TileRes, TileLeft, TileRight, false, false, false>(
        cOutMatrix.data(), aMatrix.data(), bMatrix.data(), 1, k, n);
}

template <
    AccPhase Phase = AccPhase::Unspecified, typename TileRes, typename TileLeft, typename TileRight, typename TileBias>
PTO_INTERNAL void TGEMV_BIAS_IMPL(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, TileBias& biasData)
{
    CheckMadValid<TileRes, TileLeft, TileRight, 1>();
    static_assert(std::is_same_v<typename TileRes::DType, typename TileBias::DType>, "No supported bias data type.");
    static_assert((TileBias::Loc == TileType::Bias) && (TileBias::Rows == 1), "TileBias must be single row.");

    uint16_t k = bMatrix.GetValidRow();
    uint16_t n = bMatrix.GetValidCol();
    PTO_ASSERT(
        k >= 1 && k <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid aMatrixCol is [1, 4095]. aMatrixCol=%u, limit=%u.", k, MMAD_MAX_SUPPORT_LENGTH);
    PTO_ASSERT(
        n >= 1 && n <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid bMatrixCol is [1, 4095]. bMatrixCol=%u, limit=%u.", n, MMAD_MAX_SUPPORT_LENGTH);
    CheckMadValidShape(cMatrix, aMatrix, bMatrix, 1, k, n, true);
    CheckMadBiasValidShape(biasData, n);

    TMatmulBias<Phase, TileRes, TileLeft, TileRight, true, false, false>(
        cMatrix.data(), aMatrix.data(), bMatrix.data(), biasData.data(), 1, k, n);
}

template <
    AccPhase Phase = AccPhase::Unspecified, typename TileRes, typename TileLeft, typename TileLeftScale,
    typename TileRight, typename TileRightScale>
PTO_INTERNAL void TMATMUL_MX_IMPL(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix)
{
    uint16_t m = aMatrix.GetValidRow();
    uint16_t k = aMatrix.GetValidCol();
    uint16_t n = bMatrix.GetValidCol();
    CheckDynamicMmad(m, k, n);
    CheckMadValidShape(cMatrix, aMatrix, bMatrix, m, k, n);

    CheckMadMxValid<TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale>();
#if defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_A6R2)
    TMatmulMx<Phase, TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale, false, true, true>(
        cMatrix.data(), aMatrix.data(), aScaleMatrix.data(), bMatrix.data(), bScaleMatrix.data(), m, k, n);
#else
    TMatmulMx<Phase, TileRes, TileLeft, TileRight, false, true, true>(
        cMatrix.data(), aMatrix.data(), bMatrix.data(), m, k, n);
#endif
}

template <
    AccPhase Phase = AccPhase::Unspecified, typename TileRes, typename TileLeft, typename TileLeftScale,
    typename TileRight, typename TileRightScale>
PTO_INTERNAL void TMATMUL_MX_IMPL(
    TileRes& cOutMatrix, TileRes& cInMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix,
    TileRightScale& bScaleMatrix)
{
    PTO_ASSERT(
        cOutMatrix.data() == cInMatrix.data(),
        "TMATMUL_MX: cOutMatrix and cInMatrix must reference the same accumulator tile. sameAddress=%u.",
        static_cast<unsigned>(cOutMatrix.data() == cInMatrix.data()));
    uint16_t m = aMatrix.GetValidRow();
    uint16_t k = aMatrix.GetValidCol();
    uint16_t n = bMatrix.GetValidCol();
    CheckDynamicMmad(m, k, n);
    CheckMadAccValidShape(cOutMatrix, cInMatrix);
    CheckMadValidShape(cOutMatrix, aMatrix, bMatrix, m, k, n);

    CheckMadMxValid<TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale>();
#if defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_A6R2)
    TMatmulMx<Phase, TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale, false, false, true>(
        cOutMatrix.data(), aMatrix.data(), aScaleMatrix.data(), bMatrix.data(), bScaleMatrix.data(), m, k, n);
#else
    TMatmulMx<Phase, TileRes, TileLeft, TileRight, false, false, true>(
        cOutMatrix.data(), aMatrix.data(), bMatrix.data(), m, k, n);
#endif
}

template <
    AccPhase Phase = AccPhase::Unspecified, typename TileRes, typename TileLeft, typename TileLeftScale,
    typename TileRight, typename TileRightScale, typename TileBias>
PTO_INTERNAL void TMATMUL_MX_IMPL(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix,
    TileBias& biasData)
{
    CheckMadMxValid<TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale>();
    static_assert(std::is_same_v<typename TileBias::DType, float>, "TMatmulMX:No supported bias data type.");
    static_assert((TileBias::Loc == TileType::Bias) && (TileBias::Rows == 1), "TMatmulMX:TileBias must be single row.");

    uint16_t m = aMatrix.GetValidRow();
    uint16_t k = aMatrix.GetValidCol();
    uint16_t n = bMatrix.GetValidCol();
    CheckDynamicMmad(m, k, n);
    CheckMadValidShape(cMatrix, aMatrix, bMatrix, m, k, n);
    CheckMadBiasValidShape(biasData, n);
#if defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_A6R2)
    TMatmulMxBias<Phase, TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale, true, false, true>(
        cMatrix.data(), aMatrix.data(), aScaleMatrix.data(), bMatrix.data(), bScaleMatrix.data(), biasData.data(), m, k,
        n);
#else
    TMatmulMxBias<Phase, TileRes, TileLeft, TileRight, true, false, true>(
        cMatrix.data(), aMatrix.data(), bMatrix.data(), biasData.data(), m, k, n);
#endif
}

template <
    AccPhase Phase = AccPhase::Unspecified, typename TileRes, typename TileLeft, typename TileLeftScale,
    typename TileRight, typename TileRightScale>
PTO_INTERNAL void TGEMV_MX_IMPL(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix)
{
    CheckMadMxValid<TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale>();
    uint16_t k = aMatrix.GetValidCol();
    uint16_t n = bMatrix.GetValidCol();
    PTO_ASSERT(
        k >= 1 && k <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid aMatrixCol is [1, 4095]. aMatrixCol=%u, limit=%u.", k, MMAD_MAX_SUPPORT_LENGTH);
    PTO_ASSERT(
        n >= 1 && n <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid bMatrixCol is [1, 4095]. bMatrixCol=%u, limit=%u.", n, MMAD_MAX_SUPPORT_LENGTH);
    CheckMadValidShape(cMatrix, aMatrix, bMatrix, 1, k, n, true);
#if defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_A6R2)
    TMatmulMx<Phase, TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale, false, true, false>(
        cMatrix.data(), aMatrix.data(), aScaleMatrix.data(), bMatrix.data(), bScaleMatrix.data(), 1, k, n);
#else
    TMatmulMx<Phase, TileRes, TileLeft, TileRight, false, true, false>(
        cMatrix.data(), aMatrix.data(), bMatrix.data(), 1, k, n);
#endif
}

template <
    AccPhase Phase = AccPhase::Unspecified, typename TileRes, typename TileLeft, typename TileLeftScale,
    typename TileRight, typename TileRightScale>
PTO_INTERNAL void TGEMV_MX_IMPL(
    TileRes& cOutMatrix, TileRes& cInMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix,
    TileRightScale& bScaleMatrix)
{
    CheckMadMxValid<TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale>();
    PTO_ASSERT(
        cOutMatrix.data() == cInMatrix.data(),
        "TGEMV_MX: cOutMatrix and cInMatrix must reference the same accumulator tile. sameAddress=%u.",
        static_cast<unsigned>(cOutMatrix.data() == cInMatrix.data()));
    uint16_t k = aMatrix.GetValidCol();
    uint16_t n = bMatrix.GetValidCol();
    PTO_ASSERT(
        k >= 1 && k <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid aMatrixCol is [1, 4095]. aMatrixCol=%u, limit=%u.", k, MMAD_MAX_SUPPORT_LENGTH);
    PTO_ASSERT(
        n >= 1 && n <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid bMatrixCol is [1, 4095]. bMatrixCol=%u, limit=%u.", n, MMAD_MAX_SUPPORT_LENGTH);
    CheckMadAccValidShape(cOutMatrix, cInMatrix);
    CheckMadValidShape(cOutMatrix, aMatrix, bMatrix, 1, k, n, true);
#if defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_A6R2)
    TMatmulMx<Phase, TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale, false, false, false>(
        cOutMatrix.data(), aMatrix.data(), aScaleMatrix.data(), bMatrix.data(), bScaleMatrix.data(), 1, k, n);
#else
    TMatmulMx<Phase, TileRes, TileLeft, TileRight, false, false, false>(
        cOutMatrix.data(), aMatrix.data(), bMatrix.data(), 1, k, n);
#endif
}

template <
    AccPhase Phase = AccPhase::Unspecified, typename TileRes, typename TileLeft, typename TileLeftScale,
    typename TileRight, typename TileRightScale, typename TileBias>
PTO_INTERNAL void TGEMV_MX_IMPL(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix,
    TileBias& biasData)
{
    CheckMadMxValid<TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale>();
    static_assert(std::is_same_v<typename TileBias::DType, float>, "TMatmulMX:No supported bias data type.");
    static_assert((TileBias::Loc == TileType::Bias) && (TileBias::Rows == 1), "TMatmulMX:TileBias must be single row.");

    uint16_t k = aMatrix.GetValidCol();
    uint16_t n = bMatrix.GetValidCol();
    PTO_ASSERT(
        k >= 1 && k <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid aMatrixCol is [1, 4095]. aMatrixCol=%u, limit=%u.", k, MMAD_MAX_SUPPORT_LENGTH);
    PTO_ASSERT(
        n >= 1 && n <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid bMatrixCol is [1, 4095]. bMatrixCol=%u, limit=%u.", n, MMAD_MAX_SUPPORT_LENGTH);
    CheckMadValidShape(cMatrix, aMatrix, bMatrix, 1, k, n, true);
    CheckMadBiasValidShape(biasData, n);
#if defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_A6R2)
    TMatmulMxBias<Phase, TileRes, TileLeft, TileLeftScale, TileRight, TileRightScale, true, false, false>(
        cMatrix.data(), aMatrix.data(), aScaleMatrix.data(), bMatrix.data(), bScaleMatrix.data(), biasData.data(), 1, k,
        n);
#else
    TMatmulMxBias<Phase, TileRes, TileLeft, TileRight, true, false, false>(
        cMatrix.data(), aMatrix.data(), bMatrix.data(), biasData.data(), 1, k, n);
#endif
}

} // namespace pto
#endif // PTO_TMATMUL_IMPLS_HPP
