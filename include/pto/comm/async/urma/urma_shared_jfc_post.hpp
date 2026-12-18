/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_SHARED_JFC_POST_HPP
#define PTO_COMM_ASYNC_URMA_SHARED_JFC_POST_HPP
#ifdef PTO_URMA_SUPPORTED
#include "pto/comm/async/urma/urma_cqe_poll.hpp"
namespace pto {
namespace comm {
namespace urma {
namespace detail {
#ifndef __CPU_SIM
struct UrmaSharedQueueSnapshot {
    uint32_t postedBb;
    uint32_t postedCqe;
    uint32_t completedBb;
    uint32_t completedCqe;
    uint32_t usedCqeNum;
    uint8_t hadPublishedNoCqe;
};

AICORE inline void ReadUrmaSharedPostedSnapshot(
    __gm__ UrmaWQCtx* wq, bool hadPublishedNoCqe, UrmaSharedQueueSnapshot& snapshot)
{
    snapshot.hadPublishedNoCqe = hadPublishedNoCqe ? 1U : 0U;
    snapshot.postedBb = ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0);
    snapshot.postedCqe = ld_dev(&wq->submittedWqeCount, 0);
}

AICORE inline void RefreshUrmaSharedCompletionSnapshot(
    __gm__ UrmaWQCtx* wq, const UrmaSharedJfcView& view, UrmaSharedQueueSnapshot& snapshot)
{
    snapshot.completedBb = ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->tailAddr), 0);
    snapshot.completedCqe = ld_dev(GetSqCompletedCqeAddress(wq, view), 0);
    snapshot.usedCqeNum = ld_dev(GetUsedCqeNumAddress(view.cq), 0);
}

AICORE inline bool CheckUrmaSharedCapacity(
    __gm__ UrmaWQCtx* wq, const UrmaQueueCapacityRequest& request, const UrmaSharedJfcView& view,
    const UrmaSharedQueueSnapshot& snapshot, bool& hasCapacity, bool& firstFailure)
{
    hasCapacity = false;
    __gm__ UrmaSharedJfcState* sharedJfcState = view.state;
    if (request.bbProducerSequence - snapshot.completedBb + request.requiredBbCount > wq->depth) {
        return true;
    }
    const uint32_t requiredSqCqeNum = request.cqeProducerSequence + request.requiredCqeCount - snapshot.completedCqe;
    if (requiredSqCqeNum > view.cqDepth) {
        return true;
    }
    const uint32_t reservedCqeSequence = snapshot.postedCqe + (snapshot.hadPublishedNoCqe ? 1U : 0U);
    const uint32_t sqUsedCqeNum = reservedCqeSequence - snapshot.completedCqe;
    if (snapshot.usedCqeNum > view.cqDepth || sqUsedCqeNum > snapshot.usedCqeNum) {
        firstFailure = atomicCAS(&sharedJfcState->error, 0U, kUrmaSharedQueueStateError) == 0U;
        return false;
    }
    // A staged request may include unpublished CQEs. Count only its increase
    // over this SQ's already charged reports and open NoCqe reservation.
    const uint32_t additionalCqeNum = requiredSqCqeNum > sqUsedCqeNum ? requiredSqCqeNum - sqUsedCqeNum : 0U;
    hasCapacity = additionalCqeNum <= view.cqDepth - snapshot.usedCqeNum;
    return true;
}

// The caller holds the shared JFC lock. If capacity is insufficient, retire the
// ready CQ prefix before checking capacity again. The caller owns retries and unlock.
AICORE inline bool CheckUrmaSharedCapacityLocked(
    __gm__ UrmaWQCtx* wq, const UrmaQueueCapacityRequest& request, const UrmaSharedJfcView& view,
    UrmaSharedQueueSnapshot& snapshot, bool& hasCapacity, bool& firstFailure)
{
    const bool ok = CheckUrmaSharedCapacity(wq, request, view, snapshot, hasCapacity, firstFailure);
    if (!ok || hasCapacity) {
        return ok;
    }
    if (!DrainUrmaSharedJfcLocked(view, firstFailure)) {
        return false;
    }
    // This SQ has one producer. A full drain changes only completion and credits.
    RefreshUrmaSharedCompletionSnapshot(wq, view, snapshot);
    return CheckUrmaSharedCapacity(wq, request, view, snapshot, hasCapacity, firstFailure);
}

AICORE inline bool CommitUrmaSharedWqesLocked(
    __gm__ UrmaWQCtx* wq, uint32_t targetBbSequence, uint32_t targetCqeSequence, bool hasPublishedNoCqe,
    const UrmaSharedJfcView& view, const UrmaSharedQueueSnapshot& snapshot, bool& firstFailure)
{
    const uint32_t publishCqeCount = targetCqeSequence - snapshot.postedCqe;
    const uint32_t publishBbCount = targetBbSequence - snapshot.postedBb;
    if (publishCqeCount > publishBbCount || (publishBbCount != 0U && publishCqeCount == 0U && !hasPublishedNoCqe)) {
        firstFailure = atomicCAS(&view.state->error, 0U, kUrmaSharedPublicationError) == 0U;
        return false;
    }
    if (publishBbCount == 0U) {
        // An empty publication must retain an already reserved NoCqe tail.
        return true;
    }
    const uint32_t newCqeReservationCount = publishCqeCount + (hasPublishedNoCqe ? 1U : 0U);
    const uint32_t previousNoCqeReservationCount = snapshot.hadPublishedNoCqe ? 1U : 0U;
    if (snapshot.usedCqeNum > view.cqDepth || newCqeReservationCount < previousNoCqeReservationCount ||
        newCqeReservationCount - previousNoCqeReservationCount > view.cqDepth - snapshot.usedCqeNum) {
        firstFailure = atomicCAS(&view.state->error, 0U, kUrmaSharedPublicationError) == 0U;
        return false;
    }
    // WQEs were filled and cleaned by the existing common writer path. Publish
    // software frontiers and credits before making this prefix visible to NIC.
    dsb(DSB_DDR);
    st_dev(targetCqeSequence, &wq->submittedWqeCount, 0);
    st_dev(targetBbSequence, reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0);
    st_dev(
        snapshot.usedCqeNum + newCqeReservationCount - previousNoCqeReservationCount, GetUsedCqeNumAddress(view.cq), 0);
    dsb(DSB_DDR);
    st_dev(targetBbSequence, reinterpret_cast<__gm__ uint32_t*>(wq->dbAddr), 0);
    pipe_barrier(PIPE_ALL);
    return true;
}

// Check this SQ's BB space and logical CQE window before staging.
// Shared physical CQ credits are reserved later, under the publisher's lock.
AICORE inline bool HasUrmaSqSpace(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, const UrmaQueueCapacityRequest& request, const AsyncSession& session)
{
    __gm__ UrmaSharedJfcState* sharedJfcState = GetUrmaSharedJfcState(session);
    if (sharedJfcState == nullptr || ld_dev(&sharedJfcState->error, 0) != 0U) {
        return false;
    }
    const uint32_t usedBb = request.bbProducerSequence - GetUrmaCompletedBb(wq, session);
    const uint32_t usedCqe = request.cqeProducerSequence - GetUrmaCompletedCqeSequence(wq, cq, session);
    return usedBb <= wq->depth && request.requiredBbCount <= wq->depth - usedBb && usedCqe <= cq->depth &&
           request.requiredCqeCount <= cq->depth - usedCqe;
}

AICORE inline bool WaitForUrmaSqSpace(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, const UrmaQueueCapacityRequest& request, const AsyncSession& session)
{
    if (request.requiredBbCount > wq->depth || request.requiredCqeCount > cq->depth) {
        return false;
    }
    UrmaSharedJfcView view;
    if (!BuildUrmaSharedJfcView(GetUrmaSharedJfcState(session), view) || !ValidateUrmaSharedJfcProducer(wq, cq, view)) {
        return false;
    }
    const uint32_t completedBb = GetUrmaCompletedBb(wq, session);
    const uint32_t completedCqe = GetUrmaCompletedCqeSequence(wq, cq, session);
    const bool needsBbCompletion = request.bbProducerSequence - completedBb + request.requiredBbCount > wq->depth;
    const bool needsCqeCompletion = request.cqeProducerSequence - completedCqe + request.requiredCqeCount > cq->depth;
    const uint32_t targetBb =
        needsBbCompletion ? request.bbProducerSequence + request.requiredBbCount - wq->depth : completedBb;
    const uint32_t targetCqe =
        needsCqeCompletion ? request.cqeProducerSequence + request.requiredCqeCount - cq->depth : completedCqe;
    bool completed = false;
    return PollUrmaSharedJfc(
               wq, targetBb, targetCqe, false, completed, view, UrmaSharedJfcWaitMode::SubmissionResources,
               needsBbCompletion ? UrmaSharedSubmitWaitReason::SqSpace : UrmaSharedSubmitWaitReason::CqCredit) &&
           completed;
}

// The caller holds the shared JFC lock while reading the published SQ prefix.
AICORE inline bool BuildUrmaSharedCapacityRequest(
    __gm__ UrmaWQCtx* wq, uint32_t targetBb, uint32_t targetCqe, bool hasPublishedNoCqe, bool hadPublishedNoCqe,
    const UrmaSharedJfcView& view, UrmaSharedQueueSnapshot& snapshot, UrmaQueueCapacityRequest& request)
{
    ReadUrmaSharedPostedSnapshot(wq, hadPublishedNoCqe, snapshot);
    RefreshUrmaSharedCompletionSnapshot(wq, view, snapshot);
    const uint32_t pendingBbCount = targetBb - snapshot.postedBb;
    const uint32_t pendingCqeCount = targetCqe - snapshot.postedCqe;
    if (pendingBbCount > wq->depth || pendingCqeCount > view.cqDepth ||
        (hasPublishedNoCqe && pendingCqeCount == view.cqDepth)) {
        return false;
    }
    request = {snapshot.postedBb, snapshot.postedCqe, pendingBbCount, pendingCqeCount + (hasPublishedNoCqe ? 1U : 0U)};
    return true;
}

AICORE inline UrmaSharedSubmitWaitReason GetUrmaCapacityWaitReason(
    const UrmaQueueCapacityRequest& request, const UrmaSharedQueueSnapshot& snapshot, uint32_t sqDepth)
{
    if (request.bbProducerSequence - snapshot.completedBb + request.requiredBbCount > sqDepth) {
        return UrmaSharedSubmitWaitReason::SqSpace;
    }
    return UrmaSharedSubmitWaitReason::CqCredit;
}

AICORE inline bool PublishUrmaSharedWqePrefix(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, uint32_t targetBb, uint32_t targetCqe, const AsyncSession& session,
    bool hasPublishedNoCqe = false, bool hadPublishedNoCqe = false)
{
    __gm__ UrmaSharedJfcState* sharedJfcState = GetUrmaSharedJfcState(session);
    const uint64_t startCycles = UrmaReadSystemCycle();
    uint32_t retryCount = 0U;
    UrmaSharedJfcView view;
    if (!BuildUrmaSharedJfcView(sharedJfcState, view) || !ValidateUrmaSharedJfcProducer(wq, cq, view)) {
        return false;
    }
    for (;;) {
        UrmaSharedSubmitWaitReason waitReason = UrmaSharedSubmitWaitReason::LockBusy;
        if (TryLockUrmaSharedJfc(sharedJfcState)) {
            if (ld_dev(&sharedJfcState->error, 0) != 0U) {
                UnlockUrmaSharedJfc(sharedJfcState);
                return false;
            }
            bool firstFailure = false;
            UrmaSharedQueueSnapshot snapshot{};
            UrmaQueueCapacityRequest request{};
            if (!BuildUrmaSharedCapacityRequest(
                    wq, targetBb, targetCqe, hasPublishedNoCqe, hadPublishedNoCqe, view, snapshot, request)) {
                UnlockUrmaSharedJfc(sharedJfcState);
                return false;
            }
            bool hasCapacity = false;
            bool ok = CheckUrmaSharedCapacityLocked(wq, request, view, snapshot, hasCapacity, firstFailure);
            if (ok && !hasCapacity) {
                waitReason = GetUrmaCapacityWaitReason(request, snapshot, wq->depth);
            }
            if (ok && hasCapacity) {
                // The producer already filled and cleaned this prefix. NoCqe
                // retains one CQ credit for its eventual Final/recovery NOP.
                ok = CommitUrmaSharedWqesLocked(
                    wq, targetBb, targetCqe, hasPublishedNoCqe, view, snapshot, firstFailure);
            }
            UnlockUrmaSharedJfc(sharedJfcState);
            if (firstFailure) {
                PTO_ASSERT(
                    false, "URMA shared JFC failure: reporterAiv=%u error=%u", GetUrmaLogicalAivId(),
                    ld_dev(&sharedJfcState->error, 0));
            }
            if (!ok || hasCapacity) {
                return ok;
            }
        } else if (ld_dev(&sharedJfcState->error, 0) != 0U) {
            return false;
        }
        if (UrmaSharedSubmitTimedOut(startCycles, retryCount)) {
            FailUrmaSharedJfcSubmission(wq, view, waitReason, retryCount);
            return false;
        }
    }
}
#else
// These entry points keep private-CQ CPU users buildable without simulating shared CQs.
AICORE inline bool HasUrmaSqSpace(
    __gm__ UrmaWQCtx*, __gm__ UrmaCqCtx*, const UrmaQueueCapacityRequest&, const AsyncSession&)
{
    return false;
}

AICORE inline bool WaitForUrmaSqSpace(
    __gm__ UrmaWQCtx*, __gm__ UrmaCqCtx*, const UrmaQueueCapacityRequest&, const AsyncSession&)
{
    return false;
}

AICORE inline bool PublishUrmaSharedWqePrefix(
    __gm__ UrmaWQCtx*, __gm__ UrmaCqCtx*, uint32_t, uint32_t, const AsyncSession&, bool = false, bool = false)
{
    return false;
}
#endif
} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto
#endif
#endif
