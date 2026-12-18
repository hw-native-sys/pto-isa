/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_CONTRACT_H_
#define PTO_MOE_EP_CONTRACT_H_
#include <cstddef>
#include <cstdint>
#include "common/schedule.hpp"
#include "common/dispatch_tiling.hpp"
// A5 MIX launch has TWO AIV subblocks for every hardware MIX block.
constexpr uint32_t kRanks = EP_RANKS, kAivs = AUTO_AIVS;
constexpr uint64_t Align512(uint64_t n) { return (n + 511ULL) & ~511ULL; }
struct DispatchIssueArgs {
    uint64_t window, x, topkIdx, topkWeights, scales, workspace, urmaWorkspace, tiling;
    uint64_t recvPerRank, recvPerExpert, dstBufferSlotIdx;
    uint64_t completionAddr;
};
struct DispatchEpilogueArgs {
    uint64_t window, x, recvPerRank, recvPerExpert;
    uint64_t recvX, recvMetadata, recvWeights, recvScales, workspace, tiling;
    uint64_t completionAddr, urmaWorkspace;
};
struct OutputTail {
    uint64_t rankOffsets, localIndex, slotEnds, slotRowIds, bytes;
};
inline OutputTail MakeOutputTail(uint64_t a, uint32_t m, uint32_t k, uint32_t ep)
{
    OutputTail t{};
    t.rankOffsets = Align512(a * META_FIELDS * sizeof(int32_t));
    t.localIndex = t.rankOffsets + Align512(uint64_t(ep + 1) * sizeof(int32_t));
    t.slotEnds = t.localIndex + Align512(uint64_t(m) * k * sizeof(int32_t));
    t.slotRowIds = t.slotEnds + Align512(a * sizeof(int32_t));
    t.bytes = t.slotRowIds + Align512(a * sizeof(int32_t));
    return t;
}

#endif // PTO_MOE_EP_CONTRACT_H_
