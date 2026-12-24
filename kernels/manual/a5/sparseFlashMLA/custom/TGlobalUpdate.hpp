/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef SPARSE_FLASH_MLA_CUSTOM_TGLOBALUPDATE_HPP_
#define SPARSE_FLASH_MLA_CUSTOM_TGLOBALUPDATE_HPP_

#include "common.hpp"

#if defined(__CCE_AICORE__)
namespace flash_mla_bf16 {
namespace custom {
using PartialOutputTile = Tile<TileType::Vec, float, AIV_M, PV_N>;
// Fragment tiles retain the physical row stride of the complete running O.
using OutputFragmentTile = Tile<TileType::Vec, float, AIV_M, D, BLayout::RowMajor, AIV_M, PV_N>;
using OutputPairTile = Tile<TileType::Vec, float, AIV_M, D, BLayout::RowMajor, AIV_M, 2 * PV_N>;
using PackedOutputFragmentTile = Tile<TileType::Vec, bfloat16_t, AIV_M, D * 2, BLayout::RowMajor, AIV_M, PV_N>;
enum class GlobalUpdateMode { STEADY, FINAL };

namespace detail {
static_assert(PV_N == 128, "Each PV fragment contains two 64-lane vectors per row");

// Combine the preceding resident segment with running O before rescaling.
// Keep addition and multiplication separate to retain their rounding boundaries.
template <bool Initialize>
PTO_INTERNAL void updateSteadyVector(
    __ubuf__ float*& partial, __ubuf__ float*& running, vector_f32 alpha, vector_f32& zero, MaskReg all)
{
    vector_f32 old, value;
    if constexpr (!Initialize) {
        vlds(old, running, 0, NORM);
    }
    vlds(value, partial, 64, NORM, POST_UPDATE);
    if constexpr (Initialize) {
        // Keep the addition to positive zero before scaling, including for signed zero.
        vadd(value, zero, value, all, MODE_ZEROING);
    } else {
        vadd(value, old, value, all, MODE_ZEROING);
    }
    vmul(value, value, alpha, all, MODE_ZEROING);
    vsts(value, running, 64, NORM_B32, all, POST_UPDATE);
}

template <bool Initialize>
PTO_INTERNAL void globalUpdatePairRows(
    __ubuf__ float* running, __ubuf__ float* alphas, __ubuf__ float* first, __ubuf__ float* second)
{
    const auto all = pset_b32(PAT_ALL);
    vector_f32 zero;
    if constexpr (Initialize) {
        vbr(zero, 0.0f);
    }
#pragma unroll 1
    for (uint16_t row = 0; row < AIV_M; ++row) {
        vector_f32 alpha;
        vlds(alpha, alphas, 1, BRC_B32, POST_UPDATE);
        // Each PV fragment has its own pitch. Only running O spans the full row.
        updateSteadyVector<Initialize>(first, running, alpha, zero, all);
        updateSteadyVector<Initialize>(first, running, alpha, zero, all);
        updateSteadyVector<Initialize>(second, running, alpha, zero, all);
        updateSteadyVector<Initialize>(second, running, alpha, zero, all);
        running += D - 2 * PV_N;
    }
}

PTO_INTERNAL void globalUpdatePairImpl(
    __ubuf__ float* running, __ubuf__ float* alphas, bool initialize, __ubuf__ float* first, __ubuf__ float* second)
{
    __VEC_SCOPE__
    {
        if (initialize) {
            globalUpdatePairRows<true>(running, alphas, first, second);
        } else {
            globalUpdatePairRows<false>(running, alphas, first, second);
        }
    }
}

// Skip the rest of the physical row after the last 64-lane vector.
template <bool Initialize, bool Last>
PTO_INTERNAL void updateFinalVector(
    __ubuf__ float*& partial, __ubuf__ float*& running, __ubuf__ bfloat16_t*& output, vector_f32 multiplier,
    vector_f32& zero, MaskReg all)
{
    constexpr uint32_t RUNNING_STEP = 64 + (Last ? D - PV_N : 0);
    constexpr uint32_t OUTPUT_STEP = 64 + (Last ? 2 * D - PV_N : 0);
    vector_f32 old, value;
    vector_bf16 converted;
    if constexpr (!Initialize) {
        vlds(old, running, RUNNING_STEP, NORM, POST_UPDATE);
    }
    vlds(value, partial, 64, NORM, POST_UPDATE);
    if constexpr (Initialize) {
        vadd(value, zero, value, all, MODE_ZEROING);
    } else {
        vadd(value, old, value, all, MODE_ZEROING);
    }
    vmul(value, value, multiplier, all, MODE_ZEROING);
    vcvt(converted, value, all, ROUND_R, RS_DISABLE, PART_EVEN);
    vsts(converted, output, OUTPUT_STEP, PK_B32, all, POST_UPDATE);
}

// The final resident segment uses the held normalization basis.
// Packed output keeps the FP32 row pitch. Ascending fragments write only
// behind their running-O reads, including when the cast spans four VFs.
template <bool Initialize>
PTO_INTERNAL void globalUpdateFinalRows(
    __ubuf__ float* partial, __ubuf__ float* running, __ubuf__ bfloat16_t* output, __ubuf__ float* multipliers)
{
    const auto all = pset_b32(PAT_ALL);
    vector_f32 zero;
    if constexpr (Initialize) {
        // Keep the +0 addition on initialization for signed-zero behavior.
        vbr(zero, 0.0f);
    }
#pragma unroll 1
    for (uint16_t row = 0; row < AIV_M; ++row) {
        vector_f32 multiplier;
        vlds(multiplier, multipliers, 1, BRC_B32, POST_UPDATE);
        updateFinalVector<Initialize, false>(partial, running, output, multiplier, zero, all);
        updateFinalVector<Initialize, true>(partial, running, output, multiplier, zero, all);
    }
}

PTO_INTERNAL void globalUpdateFinalImpl(
    __ubuf__ float* partial, __ubuf__ float* running, __ubuf__ bfloat16_t* output, __ubuf__ float* multipliers,
    bool initialize)
{
    __VEC_SCOPE__
    {
        if (initialize) {
            globalUpdateFinalRows<true>(partial, running, output, multipliers);
        } else {
            globalUpdateFinalRows<false>(partial, running, output, multipliers);
        }
    }
}

} // namespace detail

// Public instruction memory operands are tiles. The caller owns UB allocation
// and cross-pipe handoffs. Each instruction issues one VF launch.
// Wait events follow PTO conventions.
template <GlobalUpdateMode Mode, typename... WaitEvents>
PTO_INST RecordEvent TGlobalUpdate(
    OutputPairTile& running, PartialOutputTile& first, PartialOutputTile& second, RowStateTile& alphas, bool initialize,
    WaitEvents&... events)
{
    WaitAllEvents(events...);
    static_assert(Mode == GlobalUpdateMode::STEADY);
    detail::globalUpdatePairImpl(
        (__ubuf__ float*)running.data(), (__ubuf__ float*)alphas.data(), initialize, (__ubuf__ float*)first.data(),
        (__ubuf__ float*)second.data());
    return {};
}

template <GlobalUpdateMode Mode, typename... WaitEvents>
PTO_INST RecordEvent TGlobalUpdate(
    PackedOutputFragmentTile& output, OutputFragmentTile& running, PartialOutputTile& partial,
    RowStateTile& multipliers, bool initialize, WaitEvents&... events)
{
    WaitAllEvents(events...);
    static_assert(Mode == GlobalUpdateMode::FINAL);
    detail::globalUpdateFinalImpl(
        (__ubuf__ float*)partial.data(), (__ubuf__ float*)running.data(), (__ubuf__ bfloat16_t*)output.data(),
        (__ubuf__ float*)multipliers.data(), initialize);
    return {};
}

} // namespace custom
} // namespace flash_mla_bf16
#endif // __CCE_AICORE__
#endif // SPARSE_FLASH_MLA_CUSTOM_TGLOBALUPDATE_HPP_
