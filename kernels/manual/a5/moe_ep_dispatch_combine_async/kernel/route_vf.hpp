/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_ROUTE_VF_H_
#define PTO_MOE_EP_ROUTE_VF_H_
// Route deduplication and counting for Direct EP8, E256 and topK6.
// Original SIMD: S32->S16 expert extraction, per-token rank first hit,
// frequency histograms (never a cumulative CDF).
#include <pto/pto-inst.hpp>
#ifdef __CCE_AICORE__

__simd_callee__ inline void CountHistogram(
    __ubuf__ int16_t* input, uint32_t elements, uint32_t bins, __ubuf__ int32_t* counters)
{
    vector_u16 hist0, hist1;
    vbr(hist0, uint16_t(0));
    vbr(hist1, uint16_t(0));
    vector_bool all16 = pset_b16(PAT_ALL);
    auto* sourceBytes = reinterpret_cast<__ubuf__ uint8_t*>(input);
    for (uint32_t base = 0; base < elements; base += 256U) {
        uint32_t count = elements - base;
        if (count > 256U)
            count = 256U;
        vector_u8 values, highBytes;
        __ubuf__ uint8_t* source = sourceBytes;
        // Match PTO THISTOGRAM's native B16 -> (LSB, MSB) byte extraction.
        vlds(values, highBytes, source, base * 2U, DINTLV_B8);
        vector_bool valid = plt_b8(count, POST_UPDATE);
        vector_bool highZero;
        vcmps_eq(highZero, highBytes, uint8_t(0), valid);
        vector_bool mask;
        if (bins < 256U) {
            vector_bool inRange;
            vcmps_lt(inRange, values, static_cast<uint8_t>(bins), valid);
            pand(mask, highZero, inRange, valid);
        } else {
            mask = highZero;
        }
        dhistv2(hist0, values, mask, Bin_N0);
        if (bins > 128U)
            dhistv2(hist1, values, mask, Bin_N1);
    }
    vector_u32 even, odd, low, high;
    vector_s32 old, updated;
    for (uint32_t section = 0; section < (bins + 127U) / 128U; ++section) {
        vector_u16& hist = section == 0U ? hist0 : hist1;
        vcvt(even, hist, all16, PART_EVEN);
        vcvt(odd, hist, all16, PART_ODD);
        vintlv(low, high, even, odd);
        for (uint32_t part = 0; part < 2U; ++part) {
            uint32_t start = section * 128U + part * 64U;
            if (start >= bins)
                break;
            uint32_t count = bins - start;
            if (count > 64U)
                count = 64U;
            vector_bool mask = plt_b32(count, POST_UPDATE);
            vlds(old, counters, start, NORM);
            vector_u32& from = part == 0U ? low : high;
            vadd(updated, old, (vector_s32&)from, mask, MODE_MERGING);
            vsts(updated, counters, start, NORM_B32, mask);
        }
    }
    mem_bar(VST_VLD);
}

__simd_callee__ inline void DedupRanks(
    __ubuf__ int32_t* ids, __ubuf__ int16_t* expertOut, __ubuf__ int16_t* rawRankOut, __ubuf__ int16_t* uniqueRankOut,
    uint32_t tokens, uint32_t topK)
{
    // TopK6 packs 96 IDs per 16-token tile. 96 S32 elements occupy
    // 384B and 96 S16 outputs occupy 192B, so every tile remains 32B aligned.
    // Row-wise deduplication and histogram use
    // aligned vector loads/stores instead of carrying unaligned state across
    // the 252B (21-token) boundary.
    constexpr uint32_t perVector = 16U;
    vector_bool all = pset_b16(PAT_ALL);
    vector_s16 lane, denom, negative;
    vci(lane, 0, INC_ORDER);
    vbr(denom, static_cast<int16_t>(topK));
    vbr(negative, int16_t(-1));
    for (uint32_t tokenBase = 0; tokenBase < tokens; tokenBase += perVector) {
        uint32_t rows = tokens - tokenBase;
        if (rows > perVector)
            rows = perVector;
        uint32_t n = rows * topK;
        vector_bool valid = plt_b16(n, POST_UPDATE);
        vector_s32 first, second;
        __ubuf__ int32_t* src = ids + tokenBase * topK;
        vlds(first, src, 0, NORM);
        vlds(second, src, 64, NORM);
        vector_s16 experts, discard;
        vdintlv(experts, discard, (vector_s16&)first, (vector_s16&)second);
        __ubuf__ int16_t* expertWriter = expertOut + tokenBase * topK;
        vsts(experts, expertWriter, 0, NORM_B16, valid);
        vector_s16 ranks;
        vshrs(ranks, experts, 5, valid, MODE_ZEROING);
        vector_bool nonNeg;
        vcmps_ge(nonNeg, experts, int16_t(0), valid);
        vsel(ranks, ranks, negative, nonNeg);
        __ubuf__ int16_t* rawWriter = rawRankOut + tokenBase * topK;
        vsts(ranks, rawWriter, 0, NORM_B16, valid);
        vector_s16 tokensInVec, baseIndex, indexInRow;
        vdiv(tokensInVec, lane, denom, all, MODE_ZEROING);
        vmuls(baseIndex, tokensInVec, static_cast<int16_t>(topK), all, MODE_ZEROING);
        vsub(indexInRow, lane, baseIndex, all, MODE_ZEROING);
        vector_bool duplicates = pset_b16(PAT_ALLF);
        for (uint32_t k = 0U; k < topK; ++k) {
            vector_s16 gatherIndex, previous;
            vadds(gatherIndex, baseIndex, static_cast<int16_t>(k), valid, MODE_ZEROING);
            vselr(previous, ranks, (vector_u16&)gatherIndex);
            vector_bool earlier, equal;
            vcmps_gt(earlier, indexInRow, static_cast<int16_t>(k), valid);
            vcmp_eq(equal, ranks, previous, earlier);
            por(duplicates, duplicates, equal, valid);
        }
        vector_s16 dedup;
        vsel(dedup, negative, ranks, duplicates);
        __ubuf__ int16_t* uniqueWriter = uniqueRankOut + tokenBase * topK;
        vsts(dedup, uniqueWriter, 0, NORM_B16, valid);
    }
    mem_bar(VST_VLD);
}

__simd_vf__ __aicore__ inline void DedupAndCalCnt(
    __ubuf__ int32_t* ids, __ubuf__ int16_t* experts, __ubuf__ int16_t* rawRanks, __ubuf__ int16_t* dedupRanks,
    __ubuf__ int32_t* expertCounts, __ubuf__ int32_t* rankCounts, uint32_t tokens, uint32_t topK)
{
    DedupRanks(ids, experts, rawRanks, dedupRanks, tokens, topK);
    CountHistogram(experts, tokens * topK, 256U, expertCounts);
    CountHistogram(dedupRanks, tokens * topK, 8U, rankCounts);
}
#endif

#endif // PTO_MOE_EP_ROUTE_VF_H_
