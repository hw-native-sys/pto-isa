/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_COMBINE_LAYOUT_H_
#define PTO_MOE_EP_COMBINE_LAYOUT_H_
#include "common/schedule.hpp"
constexpr uint32_t WORLD_SIZE = EP_RANKS;
constexpr uint32_t AIV_COUNT = AUTO_AIVS;
constexpr uint32_t HIDDEN = 7168U;
constexpr uint32_t DOORBELL_BATCH = 128U;
constexpr uint32_t SEGMENTS_PER_ROW = 2U;
constexpr uint32_t DESCRIPTOR_BYTES = DOORBELL_BATCH * SEGMENTS_PER_ROW * 16U;
constexpr uint32_t CACHE_LINE = 64U;
constexpr uint32_t FLAG_BYTES = 512U;

constexpr uint64_t alignUp(uint64_t n, uint64_t a) { return (n + a - 1U) / a * a; }
struct CombineConfig {
    uint32_t rank = 0, tokens = 0, maxTokens = MAX_TOKENS, worldSize = WORLD_SIZE;
    uint32_t hidden = HIDDEN, topK = TOP_K, expertCount = EXPERTS, aivCount = AIV_COUNT;
    uint32_t epoch = 1;
    uint64_t timeoutCycles = 20000000000ULL, outputCapacity = 0, sourceCapacity = 0;
};
struct CombineLayout {
    uint64_t flagSourceOffset = 0, descriptorOffset = 0, recvOffset = 0;
    uint64_t expertOffset = 0, expertWeightOffset = 0, requiredBytes = 0;
    uint32_t slotBytes = 0, weightsOffset = 0;
};
inline bool MakeCombineLayout(const CombineConfig& c, CombineLayout& l, const char** reason = nullptr)
{
    auto fail = [&](const char* s) {
        if (reason)
            *reason = s;
        return false;
    };
    if (c.worldSize != WORLD_SIZE || c.aivCount != AIV_COUNT || c.rank >= WORLD_SIZE || c.hidden != HIDDEN ||
        c.topK != TOP_K || c.expertCount != EXPERTS)
        return fail("Combine requires EP8/64 AIV/H7168/E256/K6");
    if (c.maxTokens == 0 || c.maxTokens > MAX_TOKENS || c.tokens > c.maxTokens || c.epoch == 0 || c.timeoutCycles == 0)
        return fail("invalid Combine capacity or epoch");
    const uint64_t maxRows = uint64_t(WORLD_SIZE) * c.maxTokens * c.topK;
    if (c.outputCapacity > c.sourceCapacity || c.sourceCapacity > maxRows)
        return fail("invalid symmetric expert capacity");
    l = CombineLayout{};
    l.weightsOffset = static_cast<uint32_t>(alignUp(uint64_t(c.hidden) * sizeof(uint16_t), 32U));
    l.slotBytes = static_cast<uint32_t>(alignUp(l.weightsOffset + 32U, FLAG_BYTES));
    // Each Auto channel owns a completion flag and a private Gather descriptor buffer.
    l.flagSourceOffset = uint64_t(WORLD_SIZE) * AUTO_CHANNELS_PER_PEER * FLAG_BYTES;
    l.descriptorOffset = l.flagSourceOffset + FLAG_BYTES;
    l.recvOffset = l.descriptorOffset + uint64_t(AIV_COUNT) * DESCRIPTOR_BYTES;
    l.expertOffset = alignUp(l.recvOffset + uint64_t(c.maxTokens) * c.topK * l.slotBytes, FLAG_BYTES);
    l.expertWeightOffset = alignUp(l.expertOffset + c.sourceCapacity * c.hidden * sizeof(uint16_t), FLAG_BYTES);
    l.requiredBytes = alignUp(l.expertWeightOffset + c.sourceCapacity * sizeof(float) + 32U, FLAG_BYTES);
    if (l.requiredBytes > UINT32_MAX)
        return fail("dedicated Combine MR exceeds PTO URMA uint32 registered extent");
    if (reason)
        *reason = nullptr;
    return true;
}

#endif // PTO_MOE_EP_COMBINE_LAYOUT_H_
