/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
// Arch-agnostic TMatmul helpers shared by a5, a6 and a6r2: the MMAD length
// limit, GetGemvCtrl, CheckDynamicMmad and the FP4/FP8 type-combination traits.
// Each arch's TMatmul.hpp includes this after <pto/common/buffer_limits.hpp> so
// that PTO_ASSERT, FRACTAL_NZ_ROW, AccPhase, TileType, ... are all in scope.
//
// The TMatmulMx/TMatmulMxBias wrappers that issue mad_mx stay in each arch's
// TMatmul.hpp: A5 takes no scale address while A6/A6R2/A7 take the L0A/L0B
// scale addresses, and a newer arch may not provide the old intrinsic form at
// all. Keeping them out of this shared file prevents an inherited arch from
// instantiating an unsupported mad_mx.
//
// The other arch-specific pieces (the TMatmul/TMatmulBias wrappers that select
// the mad variant, CheckMadValid, CheckMadMxValid, TMATMUL_IMPL/TMATMUL_ACC_IMPL)
// also stay in the arch TMatmul.hpp. The arch-agnostic GEMV/MX/BIAS
// implementation wrappers live in TMatmulImpls.hpp and are included after those
// arch-specific definitions.
#ifndef PTO_TMATMUL_COMMON_HPP
#define PTO_TMATMUL_COMMON_HPP

namespace pto {

inline namespace TMatmulInternal {
constexpr const int MMAD_MAX_SUPPORT_LENGTH = 4095;
} // namespace TMatmulInternal

template <typename TileLeft>
PTO_INTERNAL constexpr bool GetGemvCtrl()
{
    return TileLeft::Rows != 1;
}

template <typename A, typename B>
constexpr bool isSupportedFp4Combo = (std::is_same_v<A, float4_e1m2x2_t> && std::is_same_v<B, float4_e1m2x2_t>) ||
                                     (std::is_same_v<A, float4_e1m2x2_t> && std::is_same_v<B, float4_e2m1x2_t>) ||
                                     (std::is_same_v<A, float4_e2m1x2_t> && std::is_same_v<B, float4_e2m1x2_t>) ||
                                     (std::is_same_v<A, float4_e2m1x2_t> && std::is_same_v<B, float4_e1m2x2_t>);

template <typename A, typename B>
constexpr bool isSupportedFp8Combo = (std::is_same_v<A, float8_e4m3_t> && std::is_same_v<B, float8_e4m3_t>) ||
                                     (std::is_same_v<A, float8_e4m3_t> && std::is_same_v<B, float8_e5m2_t>) ||
                                     (std::is_same_v<A, float8_e5m2_t> && std::is_same_v<B, float8_e4m3_t>) ||
                                     (std::is_same_v<A, float8_e5m2_t> && std::is_same_v<B, float8_e5m2_t>);

PTO_INTERNAL void CheckDynamicMmad(uint16_t aMatrixRow, uint16_t aMatrixCol, uint16_t bMatrixCol)
{
    PTO_ASSERT(
        aMatrixRow >= 1 && aMatrixRow <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid aMatrixRow is [1, 4095]. aMatrixRow=%u, limit=%u.", aMatrixRow,
        MMAD_MAX_SUPPORT_LENGTH);
    PTO_ASSERT(
        aMatrixCol >= 1 && aMatrixCol <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid aMatrixCol is [1, 4095]. aMatrixCol=%u, limit=%u.", aMatrixCol,
        MMAD_MAX_SUPPORT_LENGTH);
    PTO_ASSERT(
        bMatrixCol >= 1 && bMatrixCol <= MMAD_MAX_SUPPORT_LENGTH,
        "ERROR: The range of valid bMatrixCol is [1, 4095]. bMatrixCol=%u, limit=%u.", bMatrixCol,
        MMAD_MAX_SUPPORT_LENGTH);
}

template <typename TileRes, typename TileLeft, typename TileRight>
PTO_INTERNAL void CheckMadValidShape(
    TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, uint16_t m, uint16_t k, uint16_t n, bool isGemv = false)
{
#if defined(_DEBUG)
    unsigned aValidCol = aMatrix.GetValidCol();
    unsigned bValidRow = bMatrix.GetValidRow();
    unsigned cValidRow = cMatrix.GetValidRow();
    unsigned cValidCol = cMatrix.GetValidCol();
    PTO_ASSERT(
        aValidCol == bValidRow,
        "TMATMUL: aMatrix valid cols must match bMatrix valid rows. aValidCol=%u, bValidRow=%u.", aValidCol, bValidRow);
    if (isGemv) {
        unsigned aValidRow = aMatrix.GetValidRow();
        PTO_ASSERT(
            aValidRow == 1 && cValidRow == 1,
            "TGEMV: aMatrix and cMatrix valid rows must be 1. aValidRow=%u, cValidRow=%u.", aValidRow, cValidRow);
    }
    PTO_ASSERT(
        cValidRow >= 1 && cValidRow <= m,
        "TMATMUL: cMatrix valid rows must be in [1, m]. cValidRow=%u, m=%u.", cValidRow, m);
    PTO_ASSERT(
        cValidCol >= 1 && cValidCol <= n,
        "TMATMUL: cMatrix valid cols must be in [1, n]. cValidCol=%u, n=%u.", cValidCol, n);
    if constexpr (TileRes::Rows != DYNAMIC) {
        PTO_ASSERT(
            static_cast<uint32_t>(m) <= static_cast<uint32_t>(TileRes::Rows),
            "TMATMUL: m exceeds cMatrix physical rows. m=%u, cRows=%u.", m, static_cast<uint32_t>(TileRes::Rows));
    }
    if constexpr (TileRes::Cols != DYNAMIC) {
        PTO_ASSERT(
            static_cast<uint32_t>(n) <= static_cast<uint32_t>(TileRes::Cols),
            "TMATMUL: n exceeds cMatrix physical cols. n=%u, cCols=%u.", n, static_cast<uint32_t>(TileRes::Cols));
    }
    (void)k;
#else
    (void)cMatrix;
    (void)aMatrix;
    (void)bMatrix;
    (void)m;
    (void)k;
    (void)n;
    (void)isGemv;
#endif
}

template <typename TileRes>
PTO_INTERNAL void CheckMadAccValidShape(TileRes& cOutMatrix, TileRes& cInMatrix)
{
#if defined(_DEBUG)
    PTO_ASSERT(
        cOutMatrix.GetValidRow() == cInMatrix.GetValidRow() && cOutMatrix.GetValidCol() == cInMatrix.GetValidCol(),
        "TMATMUL_ACC: cOutMatrix and cInMatrix valid shape must match. outValidRow=%u, outValidCol=%u, inValidRow=%u, "
        "inValidCol=%u.",
        cOutMatrix.GetValidRow(), cOutMatrix.GetValidCol(), cInMatrix.GetValidRow(), cInMatrix.GetValidCol());
#else
    (void)cOutMatrix;
    (void)cInMatrix;
#endif
}

template <typename TileBias>
PTO_INTERNAL void CheckMadBiasValidShape(TileBias& biasData, uint16_t n)
{
#if defined(_DEBUG)
    PTO_ASSERT(
        biasData.GetValidRow() == 1 && biasData.GetValidCol() >= n,
        "TMATMUL_BIAS: biasData valid shape must be [1, >=n]. biasValidRow=%u, biasValidCol=%u, n=%u.",
        biasData.GetValidRow(), biasData.GetValidCol(), n);
#else
    (void)biasData;
    (void)n;
#endif
}

} // namespace pto
#endif // PTO_TMATMUL_COMMON_HPP
