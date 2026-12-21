/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_WINDOW_LAYOUT_H_
#define PTO_MOE_EP_WINDOW_LAYOUT_H_
#include "common/contract.hpp"
#include <cstdint>
#include <stdexcept>
struct WindowLayout {
    uint64_t cntState = 0, slotState = 0, payloadState = 0;
    uint64_t winData = 0, payloadStash = 0;
    uint64_t packedOffset = 0, packedBytes = 0, total = 0;
};
inline WindowLayout BuildDispatchWindow(uint32_t capacity, uint32_t perSlot, uint32_t metaSlot)
{
    WindowLayout w{};
    // Two rows per rank: count flag and expert counts.
    w.slotState = w.cntState + 2ULL * EP_RANKS * DISPATCH_ROW_BYTES;
    w.payloadState = w.slotState + uint64_t(AUTO_CHANNELS_PER_PEER) * EP_RANKS * DISPATCH_ROW_BYTES;
    // Local notification rows followed by expert-count and flag scratch rows.
    w.winData = w.payloadState + (uint64_t(AUTO_CHANNELS_PER_PEER) + 2ULL * EP_RANKS) * DISPATCH_ROW_BYTES;
    w.payloadStash = w.winData + uint64_t(EP_RANKS) * capacity * perSlot;
    const auto packed = MakePackedLayout(w.payloadStash + uint64_t(capacity) * metaSlot, EP_RANKS, capacity, perSlot);
    if (!packed.valid || packed.requiredBytes > UINT32_MAX)
        throw std::overflow_error("Dispatch window exceeds URMA uint32 MR limit");
    w.packedOffset = packed.offset;
    w.packedBytes = packed.bytes;
    w.total = packed.requiredBytes;
    return w;
}

#endif // PTO_MOE_EP_WINDOW_LAYOUT_H_
