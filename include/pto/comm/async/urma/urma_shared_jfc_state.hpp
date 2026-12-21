/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_SHARED_JFC_STATE_HPP
#define PTO_COMM_ASYNC_URMA_SHARED_JFC_STATE_HPP
#ifdef PTO_URMA_SUPPORTED
#include "pto/common/debug.h"
#include "pto/comm/async_common/async_types.hpp"
#include "pto/comm/async/urma/urma_types.hpp"
namespace pto {
namespace comm {
namespace urma {
namespace detail {
constexpr uint32_t kUrmaSharedSubmissionError = 1U;
constexpr uint32_t kUrmaSharedInvalidCqeError = 3U;
constexpr uint32_t kUrmaSharedQueueStateError = 5U;
constexpr uint32_t kUrmaSharedPublicationError = 6U;

AICORE inline __gm__ UrmaSharedJfcState* GetUrmaSharedJfcState(__gm__ const UrmaInfo* info)
{
    return reinterpret_cast<__gm__ UrmaSharedJfcState*>(info->sharedJfcStateAddress);
}

AICORE inline bool UsesUrmaSharedJfc(const AsyncSession& session) { return session.cfg.urma.shareCq; }

AICORE inline __gm__ UrmaSharedJfcState* GetUrmaSharedJfcState(const AsyncSession& session)
{
    return session.contextGm == nullptr ?
               nullptr :
               GetUrmaSharedJfcState(reinterpret_cast<__gm__ const UrmaInfo*>(session.contextGm));
}

AICORE inline __gm__ UrmaInfo* GetUrmaSharedJfcInfo(__gm__ UrmaSharedJfcState* sharedJfcState)
{
    return reinterpret_cast<__gm__ UrmaInfo*>(sharedJfcState->infoAddress);
}

AICORE inline __gm__ UrmaCqCtx* GetUrmaSharedJfcCq(__gm__ UrmaSharedJfcState* sharedJfcState)
{
    return reinterpret_cast<__gm__ UrmaCqCtx*>(GetUrmaSharedJfcInfo(sharedJfcState)->scqPtr);
}

AICORE inline __gm__ uint32_t* GetUsedCqeNumAddress(__gm__ UrmaCqCtx* cq)
{
    return reinterpret_cast<__gm__ uint32_t*>(cq->headAddr);
}

// Invocation-local snapshot of immutable topology. Progress and shared errors are checked at operation boundaries.
struct UrmaSharedJfcView {
    __gm__ UrmaSharedJfcState* state;
    __gm__ UrmaCqCtx* cq;
    __gm__ UrmaWQCtx* sqContexts;
    uint32_t sqContextCount;
    uint32_t cqDepth;
    uint32_t rowsPerPeer;
    uint32_t jettiesPerCore;
    UrmaLayout layout;
};

AICORE inline bool ValidateUrmaSharedShape(__gm__ const UrmaInfo* info)
{
    if (info->rankCount < kUrmaMinCommunicatorRanks || info->rankCount > 256U || info->jettiesPerCore == 0U ||
        info->jettiesPerCore > kUrmaMaxJettiesPerCore || info->jettyCount == 0U || info->jettyCount > UINT16_MAX ||
        (info->layout != UrmaLayout::PER_PEER && info->layout != UrmaLayout::SHARED_POOL) ||
        (info->layout == UrmaLayout::PER_PEER &&
         (info->rowsPerPeer == 0U || static_cast<uint64_t>(info->rankCount) * info->rowsPerPeer != info->jettyCount))) {
        return false;
    }
    return true;
}

AICORE inline bool ValidateUrmaSharedTables(__gm__ const UrmaInfo* info, uint64_t stateAddress)
{
    const uint32_t activeSqCount =
        info->layout == UrmaLayout::PER_PEER ? info->jettyCount - info->rowsPerPeer : info->jettyCount;
    const uint32_t sqRowsPerGroup = info->layout == UrmaLayout::PER_PEER ? info->rowsPerPeer : info->jettyCount;
    if (activeSqCount == 0U || activeSqCount > kUrmaSharedJfcMaxMembers ||
        sqRowsPerGroup % info->jettiesPerCore != 0U || info->sharedJfcStateAddress != stateAddress ||
        info->sqPtr != reinterpret_cast<uint64_t>(info) + kUrmaQueueMetadataOffset ||
        info->rqPtr != info->sqPtr + static_cast<uint64_t>(info->jettyCount) * sizeof(UrmaWQCtx) ||
        info->scqPtr != info->rqPtr + static_cast<uint64_t>(info->jettyCount) * sizeof(UrmaWQCtx)) {
        return false;
    }
    return true;
}

AICORE inline bool ValidateUrmaSharedCq(__gm__ const UrmaCqCtx* cq, uint64_t stateAddress)
{
    if (!(cq->bufAddr != 0U && cq->dbAddr != 0U && cq->cqeShiftSize == 6U && cq->depth != 0U &&
          (cq->depth & (cq->depth - 1U)) == 0U && cq->depth <= 65536U &&
          cq->headAddr == stateAddress + offsetof(UrmaSharedJfcState, usedCqeNum) &&
          cq->tailAddr == stateAddress + offsetof(UrmaSharedJfcState, consumer))) {
        return false;
    }
    return true;
}

AICORE __attribute__((noinline)) inline bool BuildUrmaSharedJfcView(
    __gm__ UrmaSharedJfcState* sharedJfcState, UrmaSharedJfcView& view)
{
    const uint64_t stateAddress = reinterpret_cast<uint64_t>(sharedJfcState);
    if (sharedJfcState == nullptr || (stateAddress & (kCacheLineSize - 1U)) != 0U ||
        sharedJfcState->infoAddress == 0U || (sharedJfcState->infoAddress & (kCacheLineSize - 1U)) != 0U) {
        return false;
    }
    __gm__ UrmaInfo* info = GetUrmaSharedJfcInfo(sharedJfcState);
    if (!ValidateUrmaSharedShape(info) || !ValidateUrmaSharedTables(info, stateAddress)) {
        return false;
    }
    __gm__ UrmaCqCtx* cq = GetUrmaSharedJfcCq(sharedJfcState);
    if (!ValidateUrmaSharedCq(cq, stateAddress)) {
        return false;
    }
    view.state = sharedJfcState;
    view.cq = cq;
    view.sqContexts = reinterpret_cast<__gm__ UrmaWQCtx*>(info->sqPtr);
    view.sqContextCount = info->jettyCount;
    view.cqDepth = cq->depth;
    view.rowsPerPeer = info->rowsPerPeer;
    view.jettiesPerCore = info->jettiesPerCore;
    view.layout = info->layout;
    return true;
}

AICORE inline __gm__ uint32_t* GetSqCompletedCqeAddress(__gm__ const UrmaWQCtx* wq, const UrmaSharedJfcView& view)
{
    return &view.cq[wq - view.sqContexts].completedCqe;
}

// The caller has already validated this immutable root for the current operation.
AICORE __attribute__((noinline)) inline bool ValidateUrmaSharedJfcMetadata(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, const UrmaSharedJfcView& view)
{
    if (wq->bufAddr == 0U || wq->depth == 0U) {
        return false;
    }
    __gm__ UrmaCqCtx* urmaCqCtx = view.cq;
    const uint64_t sqByteOffset = reinterpret_cast<uint64_t>(wq) - reinterpret_cast<uint64_t>(view.sqContexts);
    const uint64_t sqRowIndex = sqByteOffset / sizeof(UrmaWQCtx);
    return sqByteOffset % sizeof(UrmaWQCtx) == 0U && sqRowIndex < view.sqContextCount &&
           wq->headAddr == reinterpret_cast<uint64_t>(&wq->bbProducer) &&
           wq->tailAddr == reinterpret_cast<uint64_t>(&wq->completedBb) && cq->bufAddr == urmaCqCtx->bufAddr &&
           cq->headAddr == urmaCqCtx->headAddr && cq->tailAddr == urmaCqCtx->tailAddr &&
           cq->dbAddr == urmaCqCtx->dbAddr && cq->cqn == urmaCqCtx->cqn && cq->depth == view.cqDepth &&
           cq->cqeShiftSize == urmaCqCtx->cqeShiftSize && wq->dbAddr != 0U && wq->bufAddr != 0U &&
           wq->wqeShiftSize == kUrmaWqebbShift && wq->depth != 0U && (wq->depth & (wq->depth - 1U)) == 0U &&
           wq->depth <= 65536U;
}

AICORE inline uint32_t GetUrmaLogicalAivId()
{
    return static_cast<uint32_t>(get_block_idx() * get_subblockdim() + get_subblockid());
}

#ifndef __CPU_SIM
AICORE inline bool TryLockUrmaSharedJfc(__gm__ UrmaSharedJfcState* sharedJfcState)
{
    if (atomicCAS(&sharedJfcState->lockWord, 0U, GetUrmaLogicalAivId() + 1U) != 0U) {
        return false;
    }
    dsb(DSB_DDR);
    return true;
}

AICORE inline void UnlockUrmaSharedJfc(__gm__ UrmaSharedJfcState* sharedJfcState)
{
    dsb(DSB_DDR);
    (void)atomicExch(&sharedJfcState->lockWord, 0U);
}
#endif

AICORE inline bool ValidateUrmaSharedJfcProducer(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, const UrmaSharedJfcView& view)
{
    if (!ValidateUrmaSharedJfcMetadata(wq, cq, view)) {
        return false;
    }
    const uint32_t sqRowIndex = static_cast<uint32_t>(
        (reinterpret_cast<uint64_t>(wq) - reinterpret_cast<uint64_t>(view.sqContexts)) / sizeof(UrmaWQCtx));
    const uint32_t localJettyIndex = view.layout == UrmaLayout::PER_PEER ? sqRowIndex % view.rowsPerPeer : sqRowIndex;
    return localJettyIndex / view.jettiesPerCore == GetUrmaLogicalAivId();
}

AICORE inline uint32_t GetUrmaPostedBb(__gm__ const UrmaWQCtx* wq, const AsyncSession& session)
{
    return UsesUrmaSharedJfc(session) ? ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0) : wq->bbProducer;
}
AICORE inline uint32_t GetUrmaCompletedBb(__gm__ const UrmaWQCtx* wq, const AsyncSession& session)
{
    return UsesUrmaSharedJfc(session) ? ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->tailAddr), 0) : wq->completedBb;
}
AICORE inline uint32_t GetUrmaSubmittedCqeSequence(__gm__ const UrmaWQCtx* wq, const AsyncSession& session)
{
    return UsesUrmaSharedJfc(session) ? ld_dev(const_cast<__gm__ uint32_t*>(&wq->submittedWqeCount), 0) :
                                        wq->submittedWqeCount;
}
AICORE inline __gm__ uint32_t* GetSqCompletedCqeAddress(__gm__ const UrmaWQCtx* wq, const AsyncSession& session)
{
    __gm__ const UrmaInfo* info = reinterpret_cast<__gm__ const UrmaInfo*>(session.contextGm);
    __gm__ const UrmaWQCtx* sqContexts = reinterpret_cast<__gm__ const UrmaWQCtx*>(info->sqPtr);
    __gm__ UrmaCqCtx* cqContexts = reinterpret_cast<__gm__ UrmaCqCtx*>(info->scqPtr);
    return &cqContexts[wq - sqContexts].completedCqe;
}
AICORE inline uint32_t GetUrmaCompletedCqeSequence(
    __gm__ const UrmaWQCtx* wq, __gm__ const UrmaCqCtx* cq, const AsyncSession& session)
{
    return UsesUrmaSharedJfc(session) ? ld_dev(GetSqCompletedCqeAddress(wq, session), 0) : cq->completedCqe;
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto
#endif
#endif
