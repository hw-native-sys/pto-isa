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

#include <stddef.h>
#include <stdint.h>
#include "common/const_args.hpp"

constexpr uint32_t kGmmMailboxEmptyTicket = 0U;
constexpr uint32_t kGmmMailboxFirstTaskTicket = 1U;
constexpr uint32_t kGmmMailboxTerminalTicket = UINT32_MAX;
constexpr uint8_t kGmmMailboxProgressEmpty = 0U;
constexpr uint32_t kGmmTaskFlagsBits = 3U;
constexpr uint32_t kGmmTaskExpertBits = 8U;
constexpr uint32_t kGmmTaskBlockMBits = 12U;
constexpr uint32_t kGmmTaskBlockNBits = 8U;
constexpr uint32_t kGmmTaskFlagsShift = 0U;
constexpr uint32_t kGmmTaskExpertShift = kGmmTaskFlagsShift + kGmmTaskFlagsBits;
constexpr uint32_t kGmmTaskBlockMShift = kGmmTaskExpertShift + kGmmTaskExpertBits;
constexpr uint32_t kGmmTaskBlockNShift = kGmmTaskBlockMShift + kGmmTaskBlockMBits;
constexpr uint32_t kGmmTaskFlagsMask = (1U << kGmmTaskFlagsBits) - 1U;
constexpr uint32_t kGmmTaskExpertMask = (1U << kGmmTaskExpertBits) - 1U;
constexpr uint32_t kGmmTaskBlockMMask = (1U << kGmmTaskBlockMBits) - 1U;
constexpr uint32_t kGmmTaskBlockNMask = (1U << kGmmTaskBlockNBits) - 1U;

struct alignas(16) MegaMoeGmmTaskDescriptor {
    uint32_t control = 0U;
    uint32_t expertBase = 0U;
    uint32_t currentM = 0U;
    uint32_t version = 0U;
};

constexpr uint32_t kGmmTaskDescriptorWords = sizeof(MegaMoeGmmTaskDescriptor) / sizeof(uint32_t);

struct MegaMoeGmmP2cSlot {
    uint32_t ticket = kGmmMailboxEmptyTicket;
};

constexpr uint32_t kGmmMailboxP2cVectorAlignBytes = 32U;

constexpr uint64_t GmmMailboxP2cStorageBytes(uint32_t physicalAicCount)
{
    const uint64_t rawBytes = static_cast<uint64_t>(physicalAicCount) * sizeof(MegaMoeGmmP2cSlot);
    return (rawBytes + kGmmMailboxP2cVectorAlignBytes - 1U) / kGmmMailboxP2cVectorAlignBytes *
           kGmmMailboxP2cVectorAlignBytes;
}

struct MegaMoeGmmC2pSlot {
    uint8_t progress = kGmmMailboxProgressEmpty;
};

// ACK bytes share one aligned contiguous region, including vector-load padding.
constexpr uint64_t GmmMailboxC2pStorageBytes(uint32_t lanes)
{
    return (static_cast<uint64_t>(lanes) + 63U) / 64U * 64U;
}

struct alignas(64) MegaMoeGmmQueueControl {
    int32_t generatedTail = 0;
    int32_t generatedTailPadding[15] = {0};
};

static_assert(sizeof(MegaMoeGmmTaskDescriptor) == 16U);
static_assert(kGmmTaskDescriptorWords == 4U);
static_assert(sizeof(MegaMoeGmmP2cSlot) == sizeof(uint32_t));
static_assert(sizeof(MegaMoeGmmC2pSlot) == sizeof(uint8_t));
static_assert(kGmmTaskBlockNShift + kGmmTaskBlockNBits <= 32U);
static_assert(offsetof(MegaMoeGmmQueueControl, generatedTail) == 0U);
static_assert(sizeof(MegaMoeGmmQueueControl) == 64U);

constexpr uint32_t kDirectScheduleSlotBytes = 64U;
constexpr uint32_t kDirectGmm1WaveRequestBase = 0U;
// Separate dispatch completion from the early expert-count readiness.
constexpr uint32_t kDirectDispatchDoneBase = kDirectGmm1WaveRequestBase + kMegaMoeFixedPhysicalAicNum;
constexpr uint32_t kDirectGmm1GrantedEnd = kDirectDispatchDoneBase + kMegaMoeFixedPhysicalAicNum;
constexpr uint32_t kDirectScheduleSlotCount = kDirectGmm1GrantedEnd + 1U;
constexpr uint32_t kDirectScheduleBytes = kDirectScheduleSlotCount * kDirectScheduleSlotBytes;

constexpr uint32_t kW4Gmm2PcDepth = 4U;

// P2C is slot-major: each row contains the last-issued word of every
// lane for that ring slot. One P owns every row. C2P is a separate section.
constexpr uint32_t kW4PcAckGroupStride = 512U;
constexpr uint32_t kW4PcAckGroupLanes = 4U;

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define MEGA_MOE_TASK_LAYOUT_INLINE __aicore__ inline
#else
#define MEGA_MOE_TASK_LAYOUT_INLINE inline
#endif

MEGA_MOE_TASK_LAYOUT_INLINE uint32_t W4PcPaddedCores(uint32_t cores) { return (cores + 7U) / 8U * 8U; }
MEGA_MOE_TASK_LAYOUT_INLINE uint64_t W4PcAckBase(uint32_t cores)
{
    const uint64_t ticketBytes = uint64_t(kW4Gmm2PcDepth) * W4PcPaddedCores(cores) * sizeof(uint64_t);
    return (ticketBytes + kW4PcAckGroupStride - 1U) / kW4PcAckGroupStride * kW4PcAckGroupStride;
}
MEGA_MOE_TASK_LAYOUT_INLINE uint32_t W4PcAckGroups(uint32_t cores)
{
    return (cores + kW4PcAckGroupLanes - 1U) / kW4PcAckGroupLanes;
}
MEGA_MOE_TASK_LAYOUT_INLINE uint64_t W4PcStorageBytes(uint32_t cores)
{
    return W4PcAckBase(cores) + uint64_t(2U * W4PcAckGroups(cores)) * kW4PcAckGroupStride;
}

MEGA_MOE_TASK_LAYOUT_INLINE uint32_t
GetWaveExpertCount(uint32_t waveBegin, uint32_t expertCount, uint32_t expertsPerWave)
{
    if (waveBegin >= expertCount) {
        return 0U;
    }
    const uint32_t remainingExperts = expertCount - waveBegin;
    if (expertsPerWave == 0U || remainingExperts <= expertsPerWave) {
        return remainingExperts;
    }
    const uint32_t tailExperts = remainingExperts - expertsPerWave;
    const bool mergeSmallTail = tailExperts < expertsPerWave && 2U * tailExperts < expertsPerWave;
    return mergeSmallTail ? remainingExperts : expertsPerWave;
}

#undef MEGA_MOE_TASK_LAYOUT_INLINE
