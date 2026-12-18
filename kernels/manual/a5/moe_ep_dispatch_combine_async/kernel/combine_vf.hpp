/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_COMBINE_VF_H_
#define PTO_MOE_EP_COMBINE_VF_H_
#include "common/combine_layout.hpp"
#include <pto/pto-inst.hpp>
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
constexpr uint32_t META_BATCH = 256U;
constexpr uint32_t META_STRIDE = META_BATCH * META_FIELDS;
constexpr uint32_t ADDR_STRIDE = 3U * META_BATCH;

// Compute remote and local byte offsets for 64 metadata records per vector iteration.
__simd_vf__ __aicore__ inline void BuildBatchOffsets(
    __ubuf__ uint32_t* metadata, __ubuf__ uint32_t* offsets, uint32_t n, uint32_t topK, uint32_t slotBytes,
    uint32_t xBytes)
{
    vector_s32 lane;
    vci(lane, 0, INC_ORDER);
    vector_bool all = pset_b32(PAT_ALL);
    vector_s32 index;
    vmuls(index, lane, static_cast<int32_t>(META_FIELDS), all, MODE_ZEROING);
    for (uint32_t base = 0; base < n; base += 64U) {
        uint32_t rows = n - base < 64U ? n - base : 64U;
        uint32_t remaining = rows;
        vector_bool mask = plt_b32(remaining, POST_UPDATE);
        auto* meta = metadata + base * META_FIELDS;
        vector_s32 idx;
        vector_u32 tok, route, row;
        const int32_t clamp = static_cast<int32_t>(rows * META_FIELDS - 1U);
        vadds(idx, index, 1, all, MODE_ZEROING);
        vmins(idx, idx, clamp, all, MODE_ZEROING);
        vgather2(tok, meta, (vector_u32&)idx, mask);
        vadds(idx, index, 2, all, MODE_ZEROING);
        vmins(idx, idx, clamp, all, MODE_ZEROING);
        vgather2(route, meta, (vector_u32&)idx, mask);
        vadds(idx, index, 4, all, MODE_ZEROING);
        vmins(idx, idx, clamp, all, MODE_ZEROING);
        vgather2(row, meta, (vector_u32&)idx, mask);
        vector_u32 dst, x, w;
        vmuls(dst, tok, topK, mask, MODE_ZEROING);
        vadd(dst, dst, route, mask, MODE_ZEROING);
        vmuls(dst, dst, slotBytes, mask, MODE_ZEROING);
        vmuls(x, row, xBytes, mask, MODE_ZEROING);
        vmuls(w, row, uint32_t(4U), mask, MODE_ZEROING);
        vsts(dst, offsets, base, NORM_B32, mask);
        vsts(x, offsets + META_BATCH, base, NORM_B32, mask);
        vsts(w, offsets + 2U * META_BATCH, base, NORM_B32, mask);
    }
    mem_bar(VST_VLD);
}

#endif
#endif // PTO_MOE_EP_COMBINE_VF_H_
