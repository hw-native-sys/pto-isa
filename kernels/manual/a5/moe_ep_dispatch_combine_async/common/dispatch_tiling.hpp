/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_DISPATCH_TILING_H_
#define PTO_MOE_EP_DISPATCH_TILING_H_
#include <cstdint>

// Tiling data shared by the host and the two Dispatch kernels.
struct IssueShape {
    uint32_t epRankId, numTokens, hidden, topK, numMaxTokensPerRank;
};
struct IssueWindow {
    uint64_t cntWinStateOffset, slotWinStateOffset, payloadWinStateOffset;
    uint64_t winDataOffset, payloadStashWinOffset;
};
struct LocalPackPlan {
    uint64_t packedOffset, packedBytes;
};
struct DispatchIssueInfo {
    IssueShape cfg;
    IssueWindow window;
    LocalPackPlan localPack;
    uint64_t totalWinSizeEp;
    uint32_t scalesBytes, perSlotBytes, metaSlotBytes, metaBatch;
};
struct DispatchIssueTiling {
    DispatchIssueInfo moeEpDispatchInfo;
};
struct EpilogueShape {
    uint32_t epRankId, numTokens, hidden, topK, numMaxTokensPerRank;
    uint32_t scalesBytes, perSlotBytes;
};
struct DispatchEpilogueInfo {
    EpilogueShape cfg;
    uint64_t totalUbSize, winDataOffset, slotWinStateOffset;
    uint64_t metadataRankOffsetsOffset, localRecvIndexOffset;
    uint64_t slotEndsOffset, slotRowIdsOffset, outputCapacity;
};
struct DispatchEpilogueTiling {
    DispatchEpilogueInfo moeEpDispatchEpilogueInfo;
};
static_assert(sizeof(DispatchIssueTiling) == 104);
static_assert(sizeof(DispatchEpilogueTiling) == 96);

#endif // PTO_MOE_EP_DISPATCH_TILING_H_
