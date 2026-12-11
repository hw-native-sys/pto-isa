/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#pragma once

#include "common/dispatch_mega_combine_tiling.h"

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define MEGA_MOE_DISPATCH_HOST_DEVICE_INLINE __aicore__ inline
#else
#define MEGA_MOE_DISPATCH_HOST_DEVICE_INLINE inline
#endif

struct DispatchRankWorkerRange {
    uint32_t begin = 0U;
    uint32_t count = 0U;
};

struct DispatchWorkerAssignment {
    uint32_t rank = 0U;
    uint32_t shardIndex = 0U;
    uint32_t shardCount = 0U;
};

// The first workerCount % rankSize ranks own one extra worker. Keep ownership
// contiguous and identical on every consumer; every worker belongs to one rank.
MEGA_MOE_DISPATCH_HOST_DEVICE_INLINE DispatchRankWorkerRange
GetDispatchRankWorkerRange(uint32_t workerCount, uint32_t rankSize, uint32_t rank)
{
    DispatchRankWorkerRange range;
    if (rankSize == 0U || workerCount < rankSize || rank >= rankSize) {
        return range;
    }
    const uint32_t base = workerCount / rankSize;
    const uint32_t remainder = workerCount % rankSize;
    range.begin = rank * base + (rank < remainder ? rank : remainder);
    range.count = base + (rank < remainder ? 1U : 0U);
    return range;
}

// Invert the quotient/remainder partition once per Dispatch worker, not once
// per token. Unlike uniform division, this does not discard remainder lanes.
MEGA_MOE_DISPATCH_HOST_DEVICE_INLINE DispatchWorkerAssignment
GetDispatchWorkerAssignment(uint32_t workerIndex, uint32_t workerCount, uint32_t rankSize)
{
    DispatchWorkerAssignment assignment;
    if (rankSize == 0U || workerCount < rankSize || workerIndex >= workerCount) {
        return assignment;
    }
    const uint32_t base = workerCount / rankSize;
    const uint32_t remainder = workerCount % rankSize;
    const uint32_t wideWorkerCount = (base + 1U) * remainder;
    if (workerIndex < wideWorkerCount) {
        assignment.rank = workerIndex / (base + 1U);
        assignment.shardIndex = workerIndex % (base + 1U);
        assignment.shardCount = base + 1U;
    } else {
        const uint32_t narrowWorkerIndex = workerIndex - wideWorkerCount;
        assignment.rank = remainder + narrowWorkerIndex / base;
        assignment.shardIndex = narrowWorkerIndex % base;
        assignment.shardCount = base;
    }
    return assignment;
}

// Preserve the original row split, including empty shards and non-aligned
// source-rank boundaries. The caller publishes the exact overlap row count.
MEGA_MOE_DISPATCH_HOST_DEVICE_INLINE uint32_t
DispatchRowShardBegin(uint32_t rows, uint32_t shardIndex, uint32_t shardCount)
{
    return shardCount == 0U ? 0U : static_cast<uint32_t>((static_cast<uint64_t>(rows) * shardIndex) / shardCount);
}

struct DispatchRouteBatch {
    uint32_t loadOrdinal;
    uint32_t firstRoute;
    uint32_t routeCount;
};

// Load from a 32-byte boundary and skip the leading IDs outside this worker's shard.
// Tiling reserves at least one aligned block of indices in each batch.
template <typename RouteSlot>
MEGA_MOE_DISPATCH_HOST_DEVICE_INLINE DispatchRouteBatch
GetDispatchRouteBatch(uint32_t ordinal, uint32_t rowEnd, uint32_t capacity)
{
    static_assert(sizeof(RouteSlot) == 2U || sizeof(RouteSlot) == 4U);
    constexpr uint32_t slotsPerBlock = 32U / sizeof(RouteSlot);
    const uint32_t firstRoute = ordinal % slotsPerBlock;
    const uint32_t remaining = rowEnd - ordinal;
    const uint32_t available = capacity - firstRoute;
    return {ordinal - firstRoute, firstRoute, remaining < available ? remaining : available};
}

struct TokenRange {
    uint32_t begin;
    uint32_t count;
};

MEGA_MOE_DISPATCH_HOST_DEVICE_INLINE TokenRange GetTokenRange(uint32_t tokens, uint32_t workers, uint32_t worker)
{
    const uint32_t q = tokens / workers, r = tokens % workers;
    return {worker * q + (worker < r ? worker : r), q + (worker < r ? 1U : 0U)};
}

#undef MEGA_MOE_DISPATCH_HOST_DEVICE_INLINE

constexpr uint32_t kPriorityCompletionBase = 214U * 1024U;
constexpr uint32_t kPriorityTopkLiveInputSlots = 2U;
constexpr uint32_t kPriorityTopkOutputSlots = 2U;
constexpr uint32_t kPriorityTopkLiveWindow = 2U;
constexpr uint32_t kPriorityTopkMetaBytes = 256U;

// Live TopK needs two input slots, two output slots and one FP32
// accumulator: 12 bytes/column. Align the real Combine metadata end.
MEGA_MOE_HOST_DEVICE_CONSTEXPR uint32_t PriorityTopkLiveBase(uint32_t metadataElems)
{
    return static_cast<uint32_t>((MegaMoeCombineUbBytes(metadataElems) + 511U) / 512U * 512U);
}

// Keep the original E<=32 completion reservation. Only wider expert
// configurations grow it downward; the final 40 KiB sync region stays fixed.
MEGA_MOE_HOST_DEVICE_CONSTEXPR uint32_t PriorityCompletionBase(uint32_t experts)
{
    return experts <= 32U ? kPriorityCompletionBase : A5_MAIN_UB_SIZE - experts * 64U;
}

MEGA_MOE_HOST_DEVICE_CONSTEXPR uint32_t
PriorityTopkLiveCols(uint32_t metadataElems, uint32_t preferredCols, uint32_t experts = 32U)
{
    const uint32_t base = PriorityTopkLiveBase(metadataElems);
    const uint32_t bytesPerCol = 2U * (kPriorityTopkLiveInputSlots + kPriorityTopkOutputSlots) + 4U;
    const uint32_t completionBase = PriorityCompletionBase(experts);
    const uint32_t capacity = base + kPriorityTopkMetaBytes < completionBase ?
                                  (completionBase - base - kPriorityTopkMetaBytes) / bytesPerCol / 64U * 64U :
                                  0U;
    return preferredCols < capacity ? preferredCols : capacity;
}
