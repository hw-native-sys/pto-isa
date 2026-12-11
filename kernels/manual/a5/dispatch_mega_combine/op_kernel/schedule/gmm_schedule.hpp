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
#include "common/schedule/task_layout.hpp"

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define MEGA_MOE_GEOMETRY_INLINE __aicore__ inline
#else
#define MEGA_MOE_GEOMETRY_INLINE inline
#endif

constexpr uint32_t kGmmCommonSwizzleOffset = 3U;

MEGA_MOE_GEOMETRY_INLINE uint32_t GmmCommonTileM(uint32_t currentM)
{
    return currentM / kMegaMoeGmmTileM + (currentM % kMegaMoeGmmTileM != 0U);
}

MEGA_MOE_GEOMETRY_INLINE uint32_t GmmCommonTileN(uint32_t problemN)
{
    return problemN / kMegaMoeGmmTileN + (problemN % kMegaMoeGmmTileN != 0U);
}

template <uint32_t SwizzleOffset>
MEGA_MOE_GEOMETRY_INLINE void GmmCommonGetBlockCoordMNWithOffset(
    uint32_t loopIdx, uint32_t tileM, uint32_t tileN, uint32_t& blockM, uint32_t& blockN)
{
    static_assert(SwizzleOffset != 0U);
    const uint32_t tileBlockLoop = tileN / SwizzleOffset + (tileN % SwizzleOffset != 0U);
    const uint32_t tileBlockIdx = loopIdx / (SwizzleOffset * tileM);
    const uint32_t inTileBlockIdx = loopIdx % (SwizzleOffset * tileM);
    uint32_t nCol = SwizzleOffset;
    if (tileBlockIdx + 1U == tileBlockLoop) {
        nCol = tileN - SwizzleOffset * tileBlockIdx;
    }
    blockM = inTileBlockIdx / nCol;
    blockN = tileBlockIdx * SwizzleOffset + inTileBlockIdx % nCol;
    if ((tileBlockIdx & 1U) != 0U) {
        blockM = tileM - blockM - 1U;
    }
}

MEGA_MOE_GEOMETRY_INLINE void GmmCommonGetBlockCoordMN(
    uint32_t loopIdx, uint32_t tileM, uint32_t tileN, uint32_t& blockM, uint32_t& blockN)
{
    GmmCommonGetBlockCoordMNWithOffset<kGmmCommonSwizzleOffset>(loopIdx, tileM, tileN, blockM, blockN);
}

#undef MEGA_MOE_GEOMETRY_INLINE

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define MEGA_MOE_WAVE_HOST_DEVICE_INLINE __aicore__ inline
#else
#define MEGA_MOE_WAVE_HOST_DEVICE_INLINE inline
#endif

// Keep debt in physical-core coordinates. GMM1 narrows the range to a prefix,
// while GMM2/Combine expand the suffix group to the full range at join time.
struct MegaMoeCoreTileBalancer {
    uint32_t accumulatedTiles[kMegaMoeFixedPhysicalAicNum] = {0U};
    uint32_t activeBase = 0U;
    uint32_t activeCount = 0U;
    uint32_t cursorPhysical = 0U;
};

MEGA_MOE_WAVE_HOST_DEVICE_INLINE void SetCoreTileBalancerRange(
    MegaMoeCoreTileBalancer& state, uint32_t activeBase, uint32_t activeCount)
{
    if (activeCount == 0U || activeBase >= kMegaMoeFixedPhysicalAicNum ||
        activeCount > kMegaMoeFixedPhysicalAicNum - activeBase) {
        state.activeBase = 0U;
        state.activeCount = 0U;
        state.cursorPhysical = 0U;
        return;
    }
    if (state.activeCount == 0U) {
        state.cursorPhysical = activeBase;
    } else if (state.cursorPhysical < activeBase || state.cursorPhysical >= activeBase + activeCount) {
        const uint32_t oldLocalCursor =
            state.cursorPhysical >= state.activeBase ? state.cursorPhysical - state.activeBase : 0U;
        state.cursorPhysical = activeBase + oldLocalCursor % activeCount;
    }
    state.activeBase = activeBase;
    state.activeCount = activeCount;
}

MEGA_MOE_WAVE_HOST_DEVICE_INLINE uint32_t SelectCoreTileStart(const MegaMoeCoreTileBalancer& state, uint32_t coreLoops)
{
    const uint32_t coreCount = state.activeCount;
    if (coreCount <= 1U) {
        return 0U;
    }
    const uint32_t cursorPhysical =
        state.cursorPhysical >= state.activeBase && state.cursorPhysical < state.activeBase + coreCount ?
            state.cursorPhysical :
            state.activeBase;
    const uint32_t cursor = cursorPhysical - state.activeBase;
    const uint32_t extraCount = coreLoops % coreCount;
    if (extraCount == 0U) {
        return cursor;
    }

    // Each candidate gives the extra tile to one cyclic window. A sliding
    // window selects the least-loaded window, with the cursor breaking ties.
    uint64_t windowLoad = 0U;
    for (uint32_t offset = 0U; offset < extraCount; ++offset) {
        const uint32_t localCore = (cursor + offset) % coreCount;
        windowLoad += state.accumulatedTiles[state.activeBase + localCore];
    }
    uint64_t bestLoad = windowLoad;
    uint32_t bestStart = cursor;
    for (uint32_t shift = 1U; shift < coreCount; ++shift) {
        const uint32_t leavingCore = (cursor + shift - 1U) % coreCount;
        const uint32_t enteringCore = (cursor + shift + extraCount - 1U) % coreCount;
        windowLoad -= state.accumulatedTiles[state.activeBase + leavingCore];
        windowLoad += state.accumulatedTiles[state.activeBase + enteringCore];
        if (windowLoad < bestLoad) {
            bestLoad = windowLoad;
            bestStart = (cursor + shift) % coreCount;
        }
    }
    return bestStart;
}

MEGA_MOE_WAVE_HOST_DEVICE_INLINE void CommitCoreTileAssignment(
    MegaMoeCoreTileBalancer& state, uint32_t startCore, uint32_t coreLoops)
{
    const uint32_t coreCount = state.activeCount;
    if (coreCount == 0U || coreLoops == 0U) {
        return;
    }
    startCore %= coreCount;
    const uint32_t baseCount = coreLoops / coreCount;
    const uint32_t extraCount = coreLoops % coreCount;
    for (uint32_t localCore = 0U; localCore < coreCount; ++localCore) {
        state.accumulatedTiles[state.activeBase + localCore] += baseCount;
    }
    for (uint32_t offset = 0U; offset < extraCount; ++offset) {
        const uint32_t localCore = (startCore + offset) % coreCount;
        ++state.accumulatedTiles[state.activeBase + localCore];
    }
    const uint32_t advance = extraCount == 0U ? 1U : extraCount;
    state.cursorPhysical = state.activeBase + (startCore + advance) % coreCount;
}
#undef MEGA_MOE_WAVE_HOST_DEVICE_INLINE

constexpr uint32_t kGmmTaskFlagNormal = 1U;
constexpr uint32_t kGmmTaskFlagStageEnd = 4U;

constexpr uint32_t kGmmMailboxGmm1DirectEndTicket = UINT32_MAX - 1U;

constexpr uint8_t kGmmMailboxProgressAckMin = 1U;
constexpr uint8_t kGmmMailboxProgressAckMax = 253U;
constexpr uint8_t kGmmMailboxProgressGmm1DirectEnd = 254U;

struct MegaMoeGmmTask {
    uint32_t flags = 0U;
    uint32_t expert = 0U;
    uint32_t expertBase = 0U;
    uint32_t currentM = 0U;
    uint32_t blockM = 0U;
    uint32_t blockN = 0U;
};

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || defined(__DAV_CUBE__) || defined(__DAV_VEC__)
__aicore__ inline
#else
inline
#endif
    uint32_t
    PackGmmTaskControl(const MegaMoeGmmTask& task)
{
    return ((task.flags & kGmmTaskFlagsMask) << kGmmTaskFlagsShift) |
           ((task.expert & kGmmTaskExpertMask) << kGmmTaskExpertShift) |
           ((task.blockM & kGmmTaskBlockMMask) << kGmmTaskBlockMShift) |
           ((task.blockN & kGmmTaskBlockNMask) << kGmmTaskBlockNShift);
}

static_assert(sizeof(MegaMoeGmmTask) == 24U);
static_assert(kGmmTaskFlagStageEnd <= kGmmTaskFlagsMask);

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define GMM_TICKET_HOST_DEVICE_INLINE __aicore__ inline
#else
#define GMM_TICKET_HOST_DEVICE_INLINE inline
#endif

GMM_TICKET_HOST_DEVICE_INLINE uint8_t NextGmmMailboxProgressAck(uint8_t current)
{
    return current >= kGmmMailboxProgressAckMax ? kGmmMailboxProgressAckMin : static_cast<uint8_t>(current + 1U);
}

// M16 keeps the wave0 workload origin even when PC publication has advanced.
// This calculation anchor must not rewind the PC cursor or the safe cutover.
// Other M retain the live publication prefix; a fully published GMM1 suffix
// keeps the existing all-GMM2 sentinel.
GMM_TICKET_HOST_DEVICE_INLINE uint32_t ResolveRuntimeGmmCalcStartExpert(
    uint32_t inputRows, uint32_t wave0ExpertEnd, uint32_t publishExpert, uint32_t expertCount)
{
    if (publishExpert >= expertCount) {
        return expertCount;
    }
    if (inputRows == 16U) {
        return wave0ExpertEnd < expertCount ? wave0ExpertEnd : expertCount;
    }
    return publishExpert;
}

GMM_TICKET_HOST_DEVICE_INLINE uint32_t ResolveRuntimeGmmCutoverExpert(
    uint32_t publishExpert, uint32_t publishTail, uint32_t currentExpertTaskBase, uint32_t expertCount)
{
    if (publishExpert >= expertCount) {
        return expertCount;
    }
    return publishTail > currentExpertTaskBase ? publishExpert + 1U : publishExpert;
}
#undef GMM_TICKET_HOST_DEVICE_INLINE

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || defined(__DAV_CUBE__) || defined(__DAV_VEC__)
#define MEGA_MOE_GMM_DEVICE_INLINE __aicore__ inline
#else
#define MEGA_MOE_GMM_DEVICE_INLINE inline
#endif

constexpr uint32_t kDirectSplitValid = 0x40000000U;

MEGA_MOE_GMM_DEVICE_INLINE uint32_t DirectPackSplit(uint32_t cutover, uint32_t group1)
{
    return kDirectSplitValid | ((cutover & 63U) << 6U) | ((group1 & 63U) << 12U);
}
MEGA_MOE_GMM_DEVICE_INLINE uint32_t DirectSplitExpert(uint32_t decision) { return (decision >> 6U) & 63U; }
MEGA_MOE_GMM_DEVICE_INLINE uint32_t DirectSplitGroup1(uint32_t decision) { return (decision >> 12U) & 63U; }

// Every consecutive tile has exactly one owner within a contiguous core group.
MEGA_MOE_GMM_DEVICE_INLINE uint32_t DirectFirstTile(uint32_t core, uint32_t base, uint32_t count, uint32_t phaseTiles)
{
    const uint32_t local = core - base;
    const uint32_t rotation = phaseTiles % count;
    return (local + count - rotation) % count;
}

// Ring capacity is independent of the producer's reservation window.
// Two unread tickets keep the paired weight pipeline supplied without
// locking three future tiles to a lane that may be slower than its peers.
constexpr uint32_t kW4Gmm2PcAhead = 2U;
static_assert(kW4Gmm2PcAhead <= kW4Gmm2PcDepth);

constexpr uint32_t kW4PcMaxLanes = 64U;

MEGA_MOE_GMM_DEVICE_INLINE uint64_t W4PcTicketIndex(uint32_t cores, uint32_t slot, uint32_t core)
{
    return uint64_t(slot) * W4PcPaddedCores(cores) + core;
}
MEGA_MOE_GMM_DEVICE_INLINE uint64_t W4PcAckOffset(uint32_t cores, uint32_t core, bool weight)
{
    return W4PcAckBase(cores) + uint64_t(2U * (core / kW4PcAckGroupLanes) + uint32_t(weight)) * kW4PcAckGroupStride +
           core % kW4PcAckGroupLanes;
}
MEGA_MOE_GMM_DEVICE_INLINE uint32_t W4PcAdvanceAck(uint32_t old, uint8_t observed)
{
    // At most Ahead+1 steps (entry plus two issued tickets) can be unseen.
    return old + static_cast<uint8_t>(observed - static_cast<uint8_t>(old));
}
MEGA_MOE_GMM_DEVICE_INLINE uint64_t W4PcPack(uint32_t seq, uint32_t control)
{
    return (static_cast<uint64_t>(seq) << 32U) | control;
}
MEGA_MOE_GMM_DEVICE_INLINE uint32_t W4PcSeq(uint64_t word) { return static_cast<uint32_t>(word >> 32U); }
MEGA_MOE_GMM_DEVICE_INLINE uint32_t W4PcSlot(uint32_t seq) { return (seq - 1U) % kW4Gmm2PcDepth; }
MEGA_MOE_GMM_DEVICE_INLINE uint32_t W4PcConsumed(uint32_t next) { return next == 0U ? 0U : next - 1U; }

#undef MEGA_MOE_GMM_DEVICE_INLINE
