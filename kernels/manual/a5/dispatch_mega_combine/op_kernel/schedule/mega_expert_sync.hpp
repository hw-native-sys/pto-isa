/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_MEGA_EXPERT_SYNC_HPP
#define DISPATCH_MEGA_COMBINE_MEGA_EXPERT_SYNC_HPP

#include "kernel_operator.h"

#include <pto/common/pto_tile.hpp>
#include <pto/pto-inst.hpp>

#include "common/dispatch_mega_combine_tiling.h"
#include "common/const_args.hpp"

// Tagged peer Count permits local Dispatch admission before shared metadata.
AICORE inline bool EarlyLocalCount(const __gm__ MegaMoeTilingData* t)
{
    return t->frontReorderTiling.opsFrontCountSlots != 0U;
}

AICORE inline volatile __gm__ int32_t* FixedSyncSlot(
    GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData, uint32_t slot)
{
    const __gm__ MegaMoeFixedGroupTiling& fixed = tilingData->fixedGroupTiling;
    return reinterpret_cast<volatile __gm__ int32_t*>(
        workspaceGM + fixed.syncOffset + static_cast<uint64_t>(slot) * kMegaMoeFixedSyncSlotBytes);
}

// The same small-M paired count handoff serves W8 Cube, W4 Cube and
// the W4 AIV weight replay. Large M uses the AICPU's shared table.
AICORE inline bool UsesPairedExpertCounts(const __gm__ MegaMoeTilingData* tiling)
{
    return tiling->megaMoeInfo.M <= 256U;
}

AICORE inline __gm__ int32_t* PairedExpertCounts(
    GM_ADDR workspace, const __gm__ MegaMoeTilingData* tiling, uint32_t core)
{
    const auto& d = tiling->dispatchTiling;
    return reinterpret_cast<__gm__ int32_t*>(
        workspace + d.gmm1ExpertCountOffset + static_cast<uint64_t>(core) * d.gmm1ExpertCountStrideBytes);
}

AICORE inline volatile __gm__ int32_t* Gmm1ExpertCountReadySlot(
    GM_ADDR workspace, const __gm__ MegaMoeTilingData* tiling, uint32_t core)
{
    return FixedSyncSlot(
        workspace, tiling,
        UsesPairedExpertCounts(tiling) ? kMegaMoeFixedSyncDispatchArrivalBase + core :
                                         kMegaMoeFixedSyncGmm1CountReadySlot);
}

AICORE inline __gm__ int32_t* DispatchReadyCountSlot(
    GM_ADDR workspace, const __gm__ MegaMoeTilingData* tiling, uint32_t expert, uint32_t blockM)
{
    const auto& d = tiling->dispatchTiling;
    const uint64_t slot = static_cast<uint64_t>(expert) * d.readyCountMaxTilesPerExpert + blockM;
    return reinterpret_cast<__gm__ int32_t*>(workspace + d.readyCountOffset + slot * kMegaMoeReadyCountSlotBytes);
}

// The doorbell is a scalar GM store. The caller drains payload pipelines before publishing.
AICORE inline void PublishScalarEpoch(volatile __gm__ int32_t* slot, int32_t epoch)
{
    *slot = epoch;
    dcci((__gm__ void*)slot, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}

AICORE inline void ResetFixedSyncWorkspace(GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData)
{
    for (uint32_t slotId = 0U; slotId < kMegaMoeFixedSyncSlotCount; ++slotId) {
        volatile __gm__ int32_t* slot = FixedSyncSlot(workspaceGM, tilingData, slotId);
        dcci((__gm__ void*)slot, SINGLE_CACHE_LINE);
        __asm__ __volatile__("");
        *slot = 0;
    }
    for (uint32_t slotId = 0U; slotId < kMegaMoeFixedSyncSlotCount; ++slotId) {
        dcci((__gm__ void*)FixedSyncSlot(workspaceGM, tilingData, slotId), SINGLE_CACHE_LINE);
    }
    dsb(DSB_DDR);
    pipe_barrier(PIPE_ALL);
}

AICORE inline int32_t ReadScalarEpoch(volatile __gm__ int32_t* slot)
{
    dcci((__gm__ void*)slot, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    return *slot;
}

AICORE inline void EpochPollBackoff()
{
    constexpr uint32_t kDelayTicks = 3U;
    const uint64_t deadline = get_sys_cnt() + kDelayTicks;
    while (get_sys_cnt() < deadline) {
        __asm__ __volatile__("");
    }
}

AICORE inline int32_t WaitEpochRaw(volatile __gm__ int32_t* slot, int32_t epoch)
{
    while (true) {
        const int32_t observed = ReadScalarEpoch(slot);
        if (observed >= epoch) {
            return observed;
        }
        EpochPollBackoff();
    }
}

AICORE inline int32_t WaitEpochAcquire(volatile __gm__ int32_t* slot, int32_t epoch)
{
    const int32_t observed = WaitEpochRaw(slot, epoch);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    return observed;
}

AICORE inline void WaitGmm2EntryReady(GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData)
{
    WaitEpochAcquire(
        FixedSyncSlot(workspaceGM, tilingData, kMegaMoeFixedSyncGmm2EntryReadySlot), kMegaMoeFixedGmm2EntryReadyMarker);
}

AICORE inline bool Gmm2EntryReady(GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData)
{
    return ReadScalarEpoch(FixedSyncSlot(workspaceGM, tilingData, kMegaMoeFixedSyncGmm2EntryReadySlot)) >=
           kMegaMoeFixedGmm2EntryReadyMarker;
}

#endif // DISPATCH_MEGA_COMBINE_MEGA_EXPERT_SYNC_HPP
