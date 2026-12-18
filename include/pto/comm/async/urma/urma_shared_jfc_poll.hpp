/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_SHARED_JFC_POLL_HPP
#define PTO_COMM_ASYNC_URMA_SHARED_JFC_POLL_HPP
#ifdef PTO_URMA_SUPPORTED
#include "pto/comm/async/urma/urma_queue_access.hpp"
namespace pto {
namespace comm {
namespace urma {
namespace detail {
enum class UrmaSharedJfcWaitMode : uint8_t { Completion, SubmissionResources };

enum class UrmaSharedSubmitWaitReason : uint32_t { LockBusy = 1U, SqSpace, CqCredit, PublishedPrefix };

#ifndef __CPU_SIM
// One retry examines a bounded CQ prefix, or observes a busy lock. Sample time
// periodically without resetting the entry deadline when progress is made.
AICORE inline bool UrmaSharedSubmitTimedOut(uint64_t startCycles, uint32_t& retryCount)
{
    constexpr uint32_t kTimeoutCheckInterval = 1000U;
    retryCount = retryCount + 1U;
    return retryCount % kTimeoutCheckInterval == 0U &&
           UrmaReadSystemCycle() - startCycles >= kUrmaSharedSubmissionTimeoutCycles;
}

AICORE inline void FailUrmaSharedJfcSubmission(
    __gm__ UrmaWQCtx* wq, const UrmaSharedJfcView& view, UrmaSharedSubmitWaitReason reason, uint32_t retryCount)
{
    // The caller owns no lock here, including when it never acquired one.
    const bool firstFailure = atomicCAS(&view.state->error, 0U, kUrmaSharedSubmissionError) == 0U;
    if (firstFailure) {
        PTO_ASSERT(
            false,
            "URMA shared JFC submission timeout: aiv=%u jettySlot=%u lastBlockedReason=%u "
            "(1=lock,2=SQ-space,3=CQ-credit,4=published-prefix) checks=%u timeoutUs=%llu",
            GetUrmaLogicalAivId(), static_cast<uint32_t>(wq - view.sqContexts) % view.jettiesPerCore,
            static_cast<uint32_t>(reason), retryCount, static_cast<unsigned long long>(kUrmaSharedSubmissionTimeoutUs));
    }
}

// Stack/register-only CQE routing data. DW2 contains the high local jetty ID
// bits that the private decoder does not need. No scalar dcache copy is used.
struct UrmaSharedJfcCqeSnapshot {
    uint32_t entryIdx;
    uint32_t localJettyId;
    uint32_t isJetty;
    uint32_t sendReceive;
    uint32_t fd;
    uint32_t status;
    uint32_t substatus;
};

AICORE PTO_INLINE bool TryLoadUrmaSharedCqe(
    __gm__ UrmaJfcCqeCtx* cqe, uint32_t invalidOwner, UrmaSharedJfcCqeSnapshot& snapshot)
{
    const uint64_t cqeDwords01 = ld_dev(reinterpret_cast<__gm__ uint64_t*>(cqe), 0);
    const uint32_t dw0 = static_cast<uint32_t>(cqeDwords01);
    if (((dw0 >> 2U) & 1U) == invalidOwner) {
        return false;
    }
    // Owner publishes the CQE. Order the remaining payload load after the
    // ready observation; bypassing dcache alone does not provide this acquire.
    dsb(DSB_DDR);
    const uint32_t dw2 = ld_dev(reinterpret_cast<__gm__ uint32_t*>(cqe) + 2U, 0);
    snapshot.entryIdx = static_cast<uint32_t>(cqeDwords01 >> 32U) & 0xffffU;
    snapshot.localJettyId = static_cast<uint32_t>(cqeDwords01 >> 48U) | ((dw2 & 0xfU) << 16U);
    snapshot.isJetty = (dw0 >> 1U) & 1U;
    snapshot.sendReceive = dw0 & 1U;
    snapshot.fd = (dw0 >> 7U) & 1U;
    snapshot.status = dw0 >> 24U;
    snapshot.substatus = (dw0 >> 16U) & 0xffU;
    return true;
}

// The caller holds the shared JFC lock and has loaded a ready CQE.
AICORE inline bool UpdateUrmaSharedSqCompletion(
    const UrmaSharedJfcView& view, const UrmaSharedJfcCqeSnapshot& cqeData, bool& firstFailure)
{
    __gm__ UrmaSharedJfcState* sharedJfcState = view.state;
    __gm__ UrmaWQCtx* sqContexts = view.sqContexts;
    const uint32_t localJettyId = cqeData.localJettyId;
    __gm__ UrmaWQCtx* sourceWq = nullptr;
    // Host creation establishes unique active SQ IDs. Look up this CQE's
    // origin only; dummy self rows have no shared JFC state association.
    if (cqeData.isJetty == 1U) {
        for (uint32_t sqRowIndex = 0U; sqRowIndex < view.sqContextCount; sqRowIndex = sqRowIndex + 1U) {
            __gm__ UrmaWQCtx* candidateWq = sqContexts + sqRowIndex;
            if (candidateWq->bufAddr != 0U && candidateWq->depth != 0U && candidateWq->wqn == localJettyId) {
                sourceWq = candidateWq;
                break;
            }
        }
    }
    if (sourceWq == nullptr) {
        firstFailure = atomicCAS(&sharedJfcState->error, 0U, kUrmaSharedInvalidCqeError) == 0U;
        return false;
    }
    const uint32_t completedBb = ld_dev(reinterpret_cast<__gm__ uint32_t*>(sourceWq->tailAddr), 0);
    const uint32_t postedBb = ld_dev(reinterpret_cast<__gm__ uint32_t*>(sourceWq->headAddr), 0);
    const uint32_t completedCqe = ld_dev(GetSqCompletedCqeAddress(sourceWq, view), 0);
    if (completedCqe == ld_dev(&sourceWq->submittedWqeCount, 0)) {
        firstFailure = atomicCAS(&sharedJfcState->error, 0U, kUrmaSharedQueueStateError) == 0U;
        return false;
    }
    const uint32_t nextCompletedBbSequence =
        AdvanceUrmaCompletedBbSequence(completedBb, cqeData.entryIdx, sourceWq->depth);
    // Match the normal send-CQE retirement contract: entryIdx identifies
    // the inclusive BB completion frontier, even for a variable-size WQE.
    const bool invalidBbCompletion = postedBb - completedBb > sourceWq->depth ||
                                     nextCompletedBbSequence == completedBb ||
                                     nextCompletedBbSequence - completedBb > postedBb - completedBb;
    const bool invalidCqeFields =
        cqeData.sendReceive != 0U || cqeData.status != 0U || cqeData.substatus != 0U || cqeData.fd != 0U;
    if (invalidBbCompletion || invalidCqeFields) {
        firstFailure = atomicCAS(
                           &sharedJfcState->error, 0U,
                           invalidBbCompletion ? kUrmaSharedQueueStateError : kUrmaSharedInvalidCqeError) == 0U;
        return false;
    }
    st_dev(nextCompletedBbSequence, reinterpret_cast<__gm__ uint32_t*>(sourceWq->tailAddr), 0);
    st_dev(completedCqe + 1U, GetSqCompletedCqeAddress(sourceWq, view), 0);
    return true;
}

// The caller holds the shared JFC lock. This helper never waits for hardware and
// processes a bounded ready prefix before another AIV may acquire the lock.
AICORE inline bool DrainUrmaSharedJfcLocked(const UrmaSharedJfcView& view, bool& firstFailure)
{
    __gm__ UrmaSharedJfcState* sharedJfcState = view.state;
    __gm__ UrmaCqCtx* cq = view.cq;
    // The caller checks the shared error once after acquiring the lock.
    uint32_t consumer = ld_dev(reinterpret_cast<__gm__ uint32_t*>(cq->tailAddr), 0);
    uint32_t usedCqeNum = ld_dev(GetUsedCqeNumAddress(cq), 0);
    if (usedCqeNum > view.cqDepth) {
        firstFailure = atomicCAS(&sharedJfcState->error, 0U, kUrmaSharedQueueStateError) == 0U;
        return false;
    }
    for (uint32_t processedCqeCount = 0U; processedCqeCount < view.cqDepth;
         processedCqeCount = processedCqeCount + 1U) {
        __gm__ UrmaJfcCqeCtx* cqe = reinterpret_cast<__gm__ UrmaJfcCqeCtx*>(
            cq->bufAddr + static_cast<uint64_t>(kUrmaCqeSizeBytes) * (consumer & (cq->depth - 1U)));
        UrmaSharedJfcCqeSnapshot cqeData{};
        if (!TryLoadUrmaSharedCqe(cqe, (consumer / cq->depth) & 1U, cqeData)) {
            return true;
        }
        if (usedCqeNum == 0U) {
            firstFailure = atomicCAS(&sharedJfcState->error, 0U, kUrmaSharedQueueStateError) == 0U;
            return false;
        }
        if (!UpdateUrmaSharedSqCompletion(view, cqeData, firstFailure)) {
            return false;
        }
        usedCqeNum = usedCqeNum - 1U;
        st_dev(usedCqeNum, GetUsedCqeNumAddress(cq), 0);
        consumer = consumer + 1U;
        st_dev(consumer, reinterpret_cast<__gm__ uint32_t*>(cq->tailAddr), 0);
        st_dev(consumer & kUrmaCqDoorbellMask, reinterpret_cast<__gm__ uint32_t*>(cq->dbAddr), 0);
        // Complete this CQE's progress and consumer writes before the next iteration.
        dsb(DSB_DDR);
    }
    return true;
}

AICORE inline bool CheckUrmaSqCompletion(
    __gm__ UrmaWQCtx* wq, uint32_t targetBb, uint32_t targetCqe, const UrmaSharedJfcView& view)
{
    return SequenceReached(ld_dev(GetSqCompletedCqeAddress(wq, view), 0), targetCqe) &&
           SequenceReached(ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->tailAddr), 0), targetBb);
}

AICORE inline bool PollUrmaSharedJfc(
    __gm__ UrmaWQCtx* wq, uint32_t targetBb, uint32_t targetCqe, bool isTestMode, bool& completed,
    const UrmaSharedJfcView& view, UrmaSharedJfcWaitMode waitMode = UrmaSharedJfcWaitMode::Completion,
    UrmaSharedSubmitWaitReason resourceReason = UrmaSharedSubmitWaitReason::PublishedPrefix)
{
    completed = false;
    __gm__ UrmaSharedJfcState* sharedJfcState = view.state;
    const uint64_t startCycles = UrmaReadSystemCycle();
    uint32_t retryCount = 0U;
    for (;;) {
        // Other AIVs only advance these counters during the shared JFC state's lifetime.
        if (CheckUrmaSqCompletion(wq, targetBb, targetCqe, view)) {
            if (ld_dev(&sharedJfcState->error, 0) != 0U) {
                return false;
            }
            dsb(DSB_DDR);
            completed = true;
            return true;
        }
        UrmaSharedSubmitWaitReason waitReason = UrmaSharedSubmitWaitReason::LockBusy;
        if (TryLockUrmaSharedJfc(sharedJfcState)) {
            waitReason = resourceReason;
            bool firstFailure = false;
            bool ok = ld_dev(&sharedJfcState->error, 0) == 0U;
            // Another AIV may already have retired this SQ's target CQEs.
            completed = ok && CheckUrmaSqCompletion(wq, targetBb, targetCqe, view);
            if (ok && !completed) {
                ok = DrainUrmaSharedJfcLocked(view, firstFailure);
                completed = ok && CheckUrmaSqCompletion(wq, targetBb, targetCqe, view);
            }
            UnlockUrmaSharedJfc(sharedJfcState);
            if (firstFailure) {
                PTO_ASSERT(
                    false, "URMA shared JFC failure: reporterAiv=%u error=%u", GetUrmaLogicalAivId(),
                    ld_dev(&sharedJfcState->error, 0));
            }
            if (!ok || completed) {
                return ok;
            }
        } else if (ld_dev(&sharedJfcState->error, 0) != 0U) {
            return false;
        }
        if (isTestMode) {
            return true;
        }
        if (waitMode == UrmaSharedJfcWaitMode::SubmissionResources) {
            if (UrmaSharedSubmitTimedOut(startCycles, retryCount)) {
                FailUrmaSharedJfcSubmission(wq, view, waitReason, retryCount);
                return false;
            }
        } else if (UrmaReadSystemCycle() - startCycles >= kUrmaPollCqTimeoutCycles) {
            // A user Wait timeout leaves progress intact so the same Event can retry.
            return false;
        }
    }
}
#else
// CPU simulation supports private CQs only; shared progress requires NPU atomics.
AICORE inline bool PollUrmaSharedJfc(
    __gm__ UrmaWQCtx*, uint32_t, uint32_t, bool, bool& completed, const UrmaSharedJfcView&,
    UrmaSharedJfcWaitMode = UrmaSharedJfcWaitMode::Completion,
    UrmaSharedSubmitWaitReason = UrmaSharedSubmitWaitReason::PublishedPrefix)
{
    completed = false;
    return false;
}
#endif

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto
#endif
#endif
