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

// Shared window offsets for AI Core and AICPU. Values retain the existing wire layout.
constexpr uint32_t COMBINE_BARRIER_COUNTER_STRIDE = 16;
constexpr uint32_t START_AIV_BARRIER_COUNTER_BASE_INDEX = 14336;
constexpr uint32_t START_AIV_BARRIER_EPOCH_INDEX = 18432;
constexpr uint32_t START_AIC_BARRIER_COUNTER_BASE_INDEX = 20480;
constexpr uint32_t START_AIC_BARRIER_EPOCH_INDEX = 24576;
// Keep one cache line per producer slot.  These slots are independent from the
// older all-rank barrier counters above and are reused with a launch epoch.
constexpr uint32_t COMBINE_DATA_READY_BASE_INDEX = 26624;
constexpr uint32_t COMBINE_DATA_READY_STRIDE = 16;
constexpr uint32_t COMBINE_EXPERT_PROGRESS_OFFSET = 1;
constexpr uint32_t COMBINE_EXPERT_PROGRESS_COUNT_BITS = 6;
constexpr uint32_t COMBINE_EXPERT_PROGRESS_COUNT_MASK = (1U << COMBINE_EXPERT_PROGRESS_COUNT_BITS) - 1U;
constexpr uint32_t COMBINE_DATA_READY_EPOCH_INDEX = 28672;

MEGA_MOE_HOST_DEVICE_CONSTEXPR int32_t EncodeExpertProgress(int32_t epoch, uint32_t readyExpertCount)
{
    return static_cast<int32_t>(
        (static_cast<uint32_t>(epoch) << COMBINE_EXPERT_PROGRESS_COUNT_BITS) |
        (readyExpertCount & COMBINE_EXPERT_PROGRESS_COUNT_MASK));
}

// Keep the active Front/PreSum signal addresses stable.
constexpr uint32_t FRONT_READY_BASE_INDEX = 32640U;
constexpr uint32_t FRONT_READY_STRIDE = 16;
constexpr uint32_t FRONT_READY_SLOT_COUNT = kMegaMoeExpertProgressMaxRanks;
constexpr uint32_t FRONT_READY_EPOCH_INDEX = FRONT_READY_BASE_INDEX + FRONT_READY_SLOT_COUNT * FRONT_READY_STRIDE;
constexpr uint32_t PRESUM_READY_BASE_INDEX = FRONT_READY_EPOCH_INDEX + FRONT_READY_STRIDE;
constexpr uint32_t PRESUM_READY_STRIDE = 16;
constexpr uint32_t PRESUM_READY_SLOT_COUNT = kMegaMoeExpertProgressMaxRanks;
constexpr uint32_t FRONT_WORKER_EPOCH_BASE_INDEX =
    PRESUM_READY_BASE_INDEX + PRESUM_READY_SLOT_COUNT * PRESUM_READY_STRIDE;
constexpr uint32_t FRONT_WORKER_EPOCH_STRIDE = 16U;
constexpr uint32_t FRONT_WORKER_EPOCH_SLOT_COUNT = kMegaMoeFixedPhysicalAivNum;
static_assert(
    FRONT_WORKER_EPOCH_BASE_INDEX + FRONT_WORKER_EPOCH_SLOT_COUNT * FRONT_WORKER_EPOCH_STRIDE <
    MB_SIZE / sizeof(int32_t));
constexpr uint32_t REMOTE_WINDOW_SYNC_MAX_SLOTS = kMegaMoeFixedPhysicalAivNum;
constexpr uint32_t REMOTE_WINDOW_SYNC_VALUES_PER_SLOT = 16;
constexpr uint32_t COMBINE_EXPERT_PROGRESS_MAX_RANKS = kMegaMoeExpertProgressMaxRanks;
constexpr uint32_t REMOTE_WINDOW_SYNC_MAX_VALUES = REMOTE_WINDOW_SYNC_MAX_SLOTS * REMOTE_WINDOW_SYNC_VALUES_PER_SLOT;
constexpr uint64_t REMOTE_WINDOW_SYNC_SNAPSHOT_BYTES =
    static_cast<uint64_t>(REMOTE_WINDOW_SYNC_MAX_VALUES) * sizeof(int32_t);
constexpr uint64_t REMOTE_WINDOW_SYNC_SNAPSHOT_UB_OFFSET = AtlasA5::UB_SIZE - REMOTE_WINDOW_SYNC_SNAPSHOT_BYTES;
constexpr uint64_t REMOTE_WINDOW_READY_SIGNAL_SLOT_BYTES = REMOTE_WINDOW_SYNC_VALUES_PER_SLOT * sizeof(int32_t);
constexpr uint64_t REMOTE_WINDOW_READY_SIGNAL_UB_BYTES =
    COMBINE_EXPERT_PROGRESS_MAX_RANKS * REMOTE_WINDOW_READY_SIGNAL_SLOT_BYTES;
constexpr uint64_t REMOTE_WINDOW_FINAL_SIGNAL_UB_OFFSET =
    REMOTE_WINDOW_SYNC_SNAPSHOT_UB_OFFSET - REMOTE_WINDOW_READY_SIGNAL_UB_BYTES;
constexpr uint32_t REMOTE_WINDOW_PROGRESS_SIGNAL_BUFFER_COUNT = 16U;
constexpr uint64_t REMOTE_WINDOW_PROGRESS_SIGNAL_UB_BYTES = static_cast<uint64_t>(COMBINE_EXPERT_PROGRESS_MAX_RANKS) *
                                                            REMOTE_WINDOW_PROGRESS_SIGNAL_BUFFER_COUNT *
                                                            REMOTE_WINDOW_READY_SIGNAL_SLOT_BYTES;
constexpr uint64_t REMOTE_WINDOW_PROGRESS_SIGNAL_UB_OFFSET =
    REMOTE_WINDOW_FINAL_SIGNAL_UB_OFFSET - REMOTE_WINDOW_PROGRESS_SIGNAL_UB_BYTES;

constexpr uint32_t kFrontCountValueMask = 0x00ffffffU;
constexpr uint32_t kFrontCountEpochMask = 0xff000000U;

#if defined(__DAV_VEC__) || defined(__DAV_CUBE__)
AICORE
#endif
constexpr uint32_t FrontCountEpochTag(uint32_t epoch) { return ((epoch & 0x7fU) | 0x80U) << 24U; }

constexpr uint32_t kMegaMoeUrmaRelayChunkTokens = 256U;

// Device transport address/topology rules.
MEGA_MOE_HOST_DEVICE_CONSTEXPR uint32_t MegaMoeUrmaServerOf(uint32_t rank, uint32_t ranksPerServer)
{
    return ranksPerServer == 0U ? 0U : rank / ranksPerServer;
}
MEGA_MOE_HOST_DEVICE_CONSTEXPR uint32_t
MegaMoeUrmaTargetRelay(uint32_t source, uint32_t server, uint32_t ranksPerServer)
{
    return server * ranksPerServer + source % ranksPerServer;
}
MEGA_MOE_HOST_DEVICE_CONSTEXPR uint32_t
MegaMoeUrmaLocalRelay(uint32_t localRank, uint32_t source, uint32_t ranksPerServer)
{
    return localRank / ranksPerServer * ranksPerServer + source % ranksPerServer;
}
MEGA_MOE_HOST_DEVICE_CONSTEXPR uint32_t MegaMoeUrmaPeerOwner(uint32_t peer, uint32_t cores)
{
    return cores == 0U ? 0U : peer % cores;
}
