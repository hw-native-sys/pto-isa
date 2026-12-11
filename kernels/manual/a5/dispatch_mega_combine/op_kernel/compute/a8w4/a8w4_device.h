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

#include "kernel_operator.h"
#include "common/dispatch_mega_combine_tiling.h"
#include "op_kernel/schedule/gmm_schedule.hpp"
#include "op_kernel/schedule/mega_expert_sync.hpp"
#include "op_kernel/schedule/gmm_task_queue_device.h"

AICORE inline bool A8W4Enabled(const __gm__ MegaMoeTilingData* tiling) { return tiling->directScheduleOffset != 0U; }
AICORE inline GM_ADDR A8W4Gmm1OutputAt(GM_ADDR workspace, const __gm__ MegaMoeTilingData* tiling, uint32_t core)
{
    return workspace + tiling->a8w4Gmm1OutputOffset + static_cast<uint64_t>(core) * kMegaMoeSwigluUbBytes;
}
AICORE inline A8W4L1Layout ReadA8W4L1Layout(const __gm__ A8W4L1Layout* src)
{
    A8W4L1Layout dst;
    dst.aBufferNum = src->aBufferNum;
    dst.bBufferNum = src->bBufferNum;
    dst.scaleK = src->scaleK;
    dst.scaleSlotBytes = src->scaleSlotBytes;
    for (uint32_t i = 0; i < kA8W4MaxABuffers; ++i)
        dst.aOffsets[i] = src->aOffsets[i];
    for (uint32_t i = 0; i < kA8W4MaxBBuffers; ++i)
        dst.bOffsets[i] = src->bOffsets[i];
    for (uint32_t i = 0; i < 2U; ++i) {
        dst.scaleAOffsets[i] = src->scaleAOffsets[i];
        dst.scaleBOffsets[i] = src->scaleBOffsets[i];
    }
    return dst;
}

AICORE inline volatile __gm__ int32_t* DirectScheduleSlot(
    GM_ADDR workspace, const __gm__ MegaMoeTilingData* tiling, uint32_t slot)
{
    return reinterpret_cast<volatile __gm__ int32_t*>(
        workspace + tiling->directScheduleOffset + static_cast<uint64_t>(slot) * kDirectScheduleSlotBytes);
}

AICORE inline void ResetDirectSchedule(GM_ADDR workspace, const __gm__ MegaMoeTilingData* tiling)
{
    if (tiling->directScheduleOffset == 0U)
        return;
    for (uint32_t slot = 0U; slot < kDirectScheduleSlotCount; ++slot) {
        auto* p = DirectScheduleSlot(workspace, tiling, slot);
        dcci((__gm__ void*)p, SINGLE_CACHE_LINE);
        *p = 0;
        dcci((__gm__ void*)p, SINGLE_CACHE_LINE);
    }
    if (tiling->w4Gmm2PcOffset == 0U)
        trap();
    {
        const uint32_t cores = tiling->fixedGroupTiling.physicalAicNum;
        auto* base = reinterpret_cast<__gm__ uint8_t*>(workspace + tiling->w4Gmm2PcOffset);
        auto* tickets = reinterpret_cast<__gm__ uint64_t*>(base);
        for (uint32_t i = 0U; i < kW4Gmm2PcDepth * W4PcPaddedCores(cores); ++i)
            st_dev(uint64_t{0}, tickets + i, 0);
        for (uint32_t g = 0U; g < W4PcAckGroups(cores); ++g) {
            st_dev(
                uint64_t{0},
                reinterpret_cast<__gm__ uint64_t*>(base + W4PcAckBase(cores) + uint64_t(2U * g) * kW4PcAckGroupStride),
                0);
            st_dev(
                uint64_t{0},
                reinterpret_cast<__gm__ uint64_t*>(
                    base + W4PcAckBase(cores) + uint64_t(2U * g + 1U) * kW4PcAckGroupStride),
                0);
        }
    }
    dsb(DSB_DDR);
}

// AIC and paired AIV0 use independent cursors. P must not reuse a slot
// until BOTH have copied its packed word. No per-tile AIC -> AIV0 relay.
template <bool WeightLane>
class W4Gmm2PcConsumer {
public:
    // Entry is a reservation credit, not a GMM1 completion or a consumed
    // GMM2 ticket. The owning reader may publish it in its final GMM1 MMAD.
    AICORE static inline void NotifyEntry(GM_ADDR workspace, const __gm__ MegaMoeTilingData* t, uint32_t core)
    {
        auto* base = reinterpret_cast<__gm__ uint8_t*>(workspace + t->w4Gmm2PcOffset);
        const uint32_t cores = t->fixedGroupTiling.physicalAicNum;
        st_dev(uint8_t{1}, base + W4PcAckOffset(cores, core, WeightLane), 0);
    }

    AICORE inline void Init(GM_ADDR workspace, const __gm__ MegaMoeTilingData* t, uint32_t core)
    {
        auto* base = reinterpret_cast<__gm__ uint8_t*>(workspace + t->w4Gmm2PcOffset);
        cores_ = t->fixedGroupTiling.physicalAicNum;
        core_ = core;
        tickets_ = reinterpret_cast<__gm__ uint64_t*>(base);
        packedAck_ = base + W4PcAckOffset(cores_, core, WeightLane);
        cumsum_ = reinterpret_cast<__gm__ int32_t*>(workspace + t->frontReorderTiling.cumsumMMOffset);
        ranks_ = t->runtimeInfo.rankSize;
        next_ = 1U;
        PublishNext();
    }

    AICORE inline bool Next(MegaMoeGmmTask& task)
    {
        auto* slot = tickets_ + W4PcTicketIndex(cores_, W4PcSlot(next_), core_);
        uint64_t word = ld_dev(slot, 0);
        while (W4PcSeq(word) != next_) {
            EpochPollBackoff();
            word = ld_dev(slot, 0);
        }
        const uint32_t control = static_cast<uint32_t>(word);
        ++next_;
        PublishNext(); // word is already in scalar registers
        if (IsGmmStageEndControl(control)) {
            return false;
        }
        task = InferGmmCvTask(control, cumsum_, ranks_, cache_);
        return true;
    }

private:
    AICORE inline void PublishNext() { st_dev(static_cast<uint8_t>(next_), packedAck_, 0); }
    __gm__ uint64_t* tickets_ = nullptr;
    __gm__ uint8_t* packedAck_ = nullptr;
    uint32_t cores_ = 0U, core_ = 0U;
    __gm__ int32_t* cumsum_ = nullptr;
    uint32_t ranks_ = 0U, next_ = 1U;
    GmmCvTaskInferenceCache cache_{};
};
