/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_EPILOGUE_VF_H_
#define PTO_MOE_EP_EPILOGUE_VF_H_
// Vector helpers for TopK hit counts and metadata offsets.
// Uses CCE vector intrinsics and PTO register storage, no AscendC::Reg API.
#include <pto/pto-inst.hpp>
#ifdef __CCE_AICORE__
__simd_vf__ __aicore__ inline void CountTopkHitsVF(
    __ubuf__ int32_t* paddedTopk, __ubuf__ int32_t* counts, uint32_t elements, uint32_t expertBase)
{
    vector_u16 bins0, bins1;
    vector_s32 ids, relative;
    vector_bool all = pset_b32(PAT_ALL);
    vbr(bins0, 0);
    vbr(bins1, 0);
    for (uint32_t off = 0; off < elements; off += 64U) {
        uint32_t remain = elements - off;
        if (remain > 64U)
            remain = 64U;
        vector_bool valid = plt_b32(remain, POST_UPDATE);
        vlds(ids, paddedTopk, off, NORM);
        vadds(relative, ids, -static_cast<int32_t>(expertBase), valid, MODE_ZEROING);
        vector_bool ge, lt, selected;
        vcmps_ge(ge, relative, 0, valid);
        vcmps_lt(lt, relative, 32, valid);
        pand(selected, ge, lt, all);
        // FREQUENCY histogram, masked at B32 lane granularity.
        dhistv2(bins0, (vector_u8&)relative, selected, Bin_N0);
        dhistv2(bins1, (vector_u8&)relative, selected, Bin_N1);
    }
    vector_u32 even, odd, first, second;
    vector_bool all16 = pset_b16(PAT_ALL);
    vcvt(even, bins0, all16, PART_EVEN);
    vcvt(odd, bins0, all16, PART_ODD);
    vintlv(first, second, even, odd);
    vector_s32 previous, next;
    // Exact 32 local expert bins; the inactive lanes are never stored.
    uint32_t num = 32U;
    vector_bool mask32 = plt_b32(num, POST_UPDATE);
    vlds(previous, counts, 0, NORM);
    vadd(next, previous, (vector_s32&)first, mask32, MODE_MERGING);
    vsts(next, counts, 0, NORM_B32, mask32);
}
__simd_callee__ inline void Scan64VF(vector_s32& value)
{
    vector_bool all = pset_b32(PAT_ALL);
    vector_s32 lane, index, previous, zeros;
    vci(lane, 0, INC_ORDER);
    vbr(zeros, 0);
    for (uint32_t step = 1; step < 64; step *= 2) {
        vadds(index, lane, -static_cast<int32_t>(step), all, MODE_ZEROING);
        vector_bool inside;
        vcmps_ge(inside, index, 0, all);
        vmaxs(index, index, 0, all, MODE_ZEROING);
        vselr(previous, value, (vector_u32&)index);
        vsel(previous, previous, zeros, inside);
        vadd(value, value, previous, all, MODE_ZEROING);
    }
}
__simd_vf__ __aicore__ inline void BuildMetadataStartsVF(
    __ubuf__ int32_t* counts, __ubuf__ int32_t* corePrefixes, __ubuf__ int32_t* rankOffsets, uint32_t rankCount,
    uint32_t stride)
{
    vector_bool all = pset_b32(PAT_ALL);
    vector_s32 lane, index, values, prefix, carry, zeros, rank, firstIdx;
    vci(lane, 0, INC_ORDER);
    vbr(carry, 0);
    vbr(zeros, 0);
    for (uint32_t base = 0; base < rankCount * stride; base += 64U) {
        uint32_t n = rankCount * stride - base;
        if (n > 64)
            n = 64;
        vector_bool valid = plt_b32(n, POST_UPDATE);
        vlds(values, counts, base, NORM);
        vsel(values, values, zeros, valid);
        prefix = values;
        Scan64VF(prefix);
        vsub(prefix, prefix, values, all, MODE_ZEROING);
        vadd(prefix, prefix, carry, all, MODE_ZEROING);
        vadds(index, lane, static_cast<int32_t>(base), all, MODE_ZEROING);
        // EP8/32 local experts: rank index = logical index /32.
        vshrs(rank, index, 5, all, MODE_ZEROING);
        vmuls(firstIdx, rank, 32, all, MODE_ZEROING);
        vector_bool firstExpert;
        vcmp_eq(firstExpert, index, firstIdx, valid);
        vscatter(prefix, rankOffsets, (vector_u32&)rank, firstExpert);
        vector_s32 core;
        vlds(core, corePrefixes, base, NORM);
        vadd(core, core, prefix, valid, MODE_ZEROING);
        vsts(core, counts, base, NORM_B32, valid);
        vector_s32 sum, broadcast, zeroIdx;
        vcadd(sum, values, valid, MODE_ZEROING);
        vbr(zeroIdx, 0);
        vselr(broadcast, sum, (vector_u32&)zeroIdx);
        vadd(carry, carry, broadcast, all, MODE_ZEROING);
    }
    vector_s32 idx8;
    vbr(idx8, static_cast<int32_t>(rankCount));
    vector_bool firstOnly = pset_b32(PAT_VL1);
    vscatter(carry, rankOffsets, (vector_u32&)idx8, firstOnly);
    mem_bar(VST_VLD);
}
#endif

#endif // PTO_MOE_EP_EPILOGUE_VF_H_
