/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef SPARSE_FLASH_MLA_CUSTOM_TSOFTMAXPROB_HPP_
#define SPARSE_FLASH_MLA_CUSTOM_TSOFTMAXPROB_HPP_

#include "common.hpp"

#if defined(__CCE_AICORE__)
namespace flash_mla_bf16 {
namespace custom {
namespace detail {
template <bool AllValid, bool FirstTile>
PTO_INTERNAL void softMaxProbImpl(
    float scale, __ubuf__ float* score, __ubuf__ bfloat16_t* dst, __ubuf__ float* anchors, __ubuf__ float* sums,
    __ubuf__ float* alphas, __ubuf__ float* mask, __ubuf__ float* rowScratch)
{
    // Scatter across NZ panels and advance by one 32-byte row.
    constexpr uint32_t STORE_CONFIG = (P_NZ_ROWS << 16) | 1;
    __VEC_SCOPE__
    {
        const auto all = pset_b32(PAT_ALL);
        const auto rows = pset_b32(PAT_VL32);
        const auto packed = pset_b16(PAT_ALL);
        vector_f32 zero;
        vbr(zero, 0.0f);
        MaskReg valid0, valid1;
        if constexpr (!AllValid) {
            vector_f32 flags;
            vlds(flags, mask, 0, NORM);
            vcmp_ne(valid0, flags, zero, all);
            vlds(flags, mask, 64, NORM);
            vcmp_ne(valid1, flags, zero, all);
        }
        {
            UnalignReg stream;
            auto* out = rowScratch;
#pragma unroll 1
            for (uint16_t row = 0; row < AIV_M; ++row) {
                vector_f32 anchor, p0, p1, sum;
                vlds(anchor, anchors, 1, BRC_B32, POST_UPDATE);
                vlds(p0, score, 64, NORM, POST_UPDATE);
                vmuls(p0, p0, scale, all, MODE_ZEROING);
                vexpdif(p0, p0, anchor, all, PART_EVEN);
                if constexpr (!AllValid)
                    vsel(p0, p0, zero, valid0);
                vlds(p1, score, 64, NORM, POST_UPDATE);
                vmuls(p1, p1, scale, all, MODE_ZEROING);
                vexpdif(p1, p1, anchor, all, PART_EVEN);
                if constexpr (!AllValid)
                    vsel(p1, p1, zero, valid1);
                vadd(sum, p0, p1, all, MODE_ZEROING);
                vcadd(sum, sum, all, MODE_ZEROING);
                vstus(stream, 1, sum, out, POST_UPDATE);
                vector_bf16 converted0;
                vcvt(converted0, p0, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vector_bf16 converted1, compact, unused;
                vcvt(converted1, p1, all, ROUND_R, RS_DISABLE, PART_EVEN);
                // The even lanes concatenate columns 0–63 and 64–127 into eight NZ panels.
                vdintlv(compact, unused, converted0, converted1);
                vsstb(compact, dst, STORE_CONFIG, packed, POST_UPDATE);
            }
            vstas(stream, out, 0, POST_UPDATE);
        }
        mem_bar(VST_VLD);
        {
            vector_f32 localSum;
            vlds(localSum, rowScratch, 0, NORM);
            if constexpr (FirstTile) {
                // The first denominator equals the local probability sum.
                vsts(localSum, sums, 0, NORM_B32, rows);
            } else {
                vector_f32 oldSum, alpha, sum;
                vlds(oldSum, sums, 0, NORM);
                vlds(alpha, alphas, 0, NORM);
                vmul(sum, oldSum, alpha, rows, MODE_ZEROING);
                vadd(sum, sum, localSum, rows, MODE_ZEROING);
                vsts(sum, sums, 0, NORM_B32, rows);
            }
        }
    }
}

} // namespace detail

// Public instruction memory operands are tiles. The caller owns UB allocation
// and cross-pipe handoffs. Each instruction issues one VF launch.
// Wait events follow PTO conventions.
template <bool AllValid, bool FirstTile, typename... WaitEvents>
PTO_INST RecordEvent TSoftMaxProb(
    VecPNz& dst, RowStateTile& sums, SoftMaxScratchTile& scratch, VecScore& score, RowStateTile& anchors,
    RowStateTile& alphas, IndexMaskTile& mask, float scale, WaitEvents&... events)
{
    WaitAllEvents(events...);
    detail::softMaxProbImpl<AllValid, FirstTile>(
        scale, (__ubuf__ float*)score.data(), (__ubuf__ bfloat16_t*)dst.data(), (__ubuf__ float*)anchors.data(),
        (__ubuf__ float*)sums.data(), (__ubuf__ float*)alphas.data(), (__ubuf__ float*)mask.data(),
        (__ubuf__ float*)scratch.data());
    return {};
}

} // namespace custom
} // namespace flash_mla_bf16
#endif // __CCE_AICORE__
#endif // SPARSE_FLASH_MLA_CUSTOM_TSOFTMAXPROB_HPP_
