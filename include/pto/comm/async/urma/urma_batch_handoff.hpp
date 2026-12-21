/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_BATCH_HANDOFF_HPP
#define PTO_COMM_ASYNC_URMA_BATCH_HANDOFF_HPP

// Hands an open contiguous batch to the next PUT, GET, Gather, or Notify.
// Publishing rings the doorbell. Spilling into workspace queue stages does not, so batching can continue.

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_contiguous_defer.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

AICORE __attribute__((noinline)) inline bool SyncPublishedTailStateToStage(
    const AsyncSession& session, uint32_t peer, uint32_t slot, __gm__ const UrmaWQCtx* wq, bool tailNoCqe)
{
    __gm__ UrmaInfo* info = nullptr;
    __gm__ UrmaQueueStage* queueStages = nullptr;
    if (!GetUrmaQueueStages(session, info, queueStages)) {
        return !tailNoCqe;
    }
    const uint32_t stageIdx = UrmaQueueStageIndex(info, peer, slot, session.cfg.urma.qpCount);
    if (stageIdx >= info->gatherQueueStageCapacity) {
        return false;
    }
    auto* header = GetUrmaOwnerHeader(session, info);
    auto* stage = queueStages + stageIdx;
    InitializeUrmaQueueStageOnWq(session, wq, peer, stage);
    const bool wasPending = UrmaHasPublishedNoCqe(stage);
    const uint32_t postedBbSequence = GetUrmaPostedBb(wq, session);
    stage->publishedBbSequence = postedBbSequence;
    stage->nextBbSequence = postedBbSequence;
    const uint32_t submittedCqeSequence = GetUrmaSubmittedCqeSequence(wq, session);
    stage->publishedCqeSequence = submittedCqeSequence;
    stage->nextCqeSequence = submittedCqeSequence;
    stage->unpublishedTailNoCqe = 0U;
    stage->unpublishedFinalTail = 0U;
    stage->lastPeer = peer;
    stage->unpublishedEpoch = session.rt.urma.sessionEpoch;
    stage->state = tailNoCqe ? UrmaQueueState::OpenNoCqePrefix : UrmaQueueState::Clean;
    UpdateUrmaPublishedNoCqe(session, header, stage, wasPending);
    return true;
}

AICORE inline bool GetUrmaBatchQueueStages(
    const AsyncSession& session, uint32_t peer, __gm__ UrmaQueueStage*& slotQueueStages)
{
    __gm__ UrmaInfo* info = nullptr;
    __gm__ UrmaQueueStage* queueStages = nullptr;
    if (!GetUrmaQueueStages(session, info, queueStages)) {
        return false;
    }
    const uint32_t firstStageIndex = UrmaQueueStageIndex(info, peer, 0U, session.cfg.urma.qpCount);
    if (firstStageIndex >= info->gatherQueueStageCapacity ||
        session.cfg.urma.qpCount > info->gatherQueueStageCapacity - firstStageIndex) {
        return false;
    }
    slotQueueStages = queueStages + firstStageIndex;
    return true;
}

AICORE inline AsyncEvent FinishUrmaAsyncPutBatch(
    const AsyncSession& session, uint32_t peer, const AsyncEvent* stagedEvent = nullptr)
{
    UrmaRuntimeContext& runtimeCtx = session.rt.urma;
    if (runtimeCtx.batchStagedWqeCount == 0U) {
        runtimeCtx.ResetBatchState();
        return AsyncEvent(0U, DmaEngine::URMA);
    }
    if (stagedEvent == nullptr && !ValidateUrmaBatchPeer(session, peer)) {
        PTO_ASSERT(false, "TPUT_ASYNC URMA: cannot submit an invalid deferred batch.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }

    const AsyncEvent event = stagedEvent == nullptr ? MakeUrmaBatchCompletionEvent(session, peer) : *stagedEvent;
    if (!event.valid()) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    const uint8_t tailNoCqeMask = runtimeCtx.batchTailNoCqeMask;
    const bool hadPublishedNoCqe = (runtimeCtx.pendingStateMask & kUrmaPendingPublishedNoCqe) != 0U;
    __gm__ UrmaQueueStage* slotQueueStages = nullptr;
    if (UsesUrmaSharedJfc(session) && hadPublishedNoCqe && !GetUrmaBatchQueueStages(session, peer, slotQueueStages)) {
        runtimeCtx.ResetBatchState();
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    for (uint32_t slotIdx = 0U; slotIdx < session.cfg.urma.qpCount; ++slotIdx) {
        const uint32_t stagedBb = runtimeCtx.stagedWqesPerJetty[slotIdx];
        if (stagedBb == 0U) {
            continue;
        }
        const uint32_t stagedCqe = runtimeCtx.stagedCqePerJetty[slotIdx];
        __gm__ UrmaWQCtx* wq = GetWqContextAt(session, peer, session.qpIdxBase + slotIdx);
        const bool slotTailNoCqe = (tailNoCqeMask & (1U << slotIdx)) != 0U;
        // Read this SQ's published state before Commit/Sync changes it;
        // the runtime pending mask is only an any-SQ hint.
        const bool slotHadPublishedNoCqe =
            slotQueueStages != nullptr && UrmaHasPublishedNoCqe(slotQueueStages + slotIdx);
        if (!CommitPostedWqes(
                wq, GetUrmaPostedBb(wq, session) + stagedBb, GetUrmaSubmittedCqeSequence(wq, session) + stagedCqe,
                session, slotTailNoCqe, slotHadPublishedNoCqe)) {
            runtimeCtx.ResetBatchState();
            return AsyncEvent::Failed(DmaEngine::URMA);
        }
        if (slotTailNoCqe || (hadPublishedNoCqe && stagedCqe != 0U)) {
            if (!SyncPublishedTailStateToStage(
                    session, runtimeCtx.batchLastPeerPerJetty[slotIdx], slotIdx, wq, slotTailNoCqe)) {
                return AsyncEvent::Failed(DmaEngine::URMA);
            }
        }
    }
    runtimeCtx.ResetBatchState();
    return event;
}

// Spill an active session.rt.urma batch into workspace queueStages WITHOUT ringing doorbells,
// so switching between Contiguous and Multi-segment Gather or multi-jetty Final keeps one batch.
AICORE __attribute__((noinline)) inline bool SpillActiveBatchToWorkspace(const AsyncSession& session)
{
    UrmaRuntimeContext& runtimeCtx = session.rt.urma;
    if (runtimeCtx.batchStagedWqeCount == 0U) {
        return true;
    }
    UrmaQueueRuntimeView runtimeView{};
    if (!GetUrmaQueueRuntime(session, runtimeView)) {
        return false;
    }
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const uint32_t peer = runtimeCtx.batchPeer;
    const uint32_t qpCount = session.cfg.urma.qpCount;
    const uint32_t firstStageIdx = UrmaQueueStageIndex(info, peer, 0U, qpCount);
    if (firstStageIdx >= info->gatherQueueStageCapacity || qpCount > info->gatherQueueStageCapacity - firstStageIdx) {
        return false;
    }

    FlushUrmaStagedWqes(session);
    const uint8_t isFinalBatch = runtimeCtx.batchCqePolicy == UrmaCqePolicy::Final ? 1U : 0U;
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        const uint32_t stagedBb = runtimeCtx.stagedWqesPerJetty[slotIdx];
        if (stagedBb == 0U) {
            continue;
        }
        const uint32_t slotPeer = runtimeCtx.batchLastPeerPerJetty[slotIdx];
        const uint32_t jettyIdx = session.qpIdxBase + slotIdx;
        __gm__ const UrmaWQCtx* wq = GetWqContextAt(session, slotPeer, jettyIdx);
        __gm__ UrmaQueueStage* stage = runtimeView.queueStages + firstStageIdx + slotIdx;
        InitializeUrmaQueueStageOnWq(session, wq, slotPeer, stage);
        const bool wasPending = UrmaHasPublishedNoCqe(stage);
        const bool wasUnpublished = UrmaStageUnpublishedForSession(stage, runtimeCtx.sessionEpoch);
        if (wasPending && !wasUnpublished) {
            SaveUrmaPublishedNoCqePeer(session, runtimeView.header, stage);
        }
        stage->nextBbSequence = GetUrmaPostedBb(wq, session) + stagedBb;
        stage->nextCqeSequence = GetUrmaSubmittedCqeSequence(wq, session) + runtimeCtx.stagedCqePerJetty[slotIdx];
        stage->unpublishedTailNoCqe = (runtimeCtx.batchTailNoCqeMask & (1U << slotIdx)) != 0U ? 1U : 0U;
        stage->unpublishedFinalTail = isFinalBatch;
        stage->lastPeer = slotPeer;
        stage->unpublishedEpoch = runtimeCtx.sessionEpoch;
        NoteUrmaSessionUnpublished(session, wasUnpublished, true);
    }
    runtimeView.queueStages[firstStageIdx].batchOperationCount = runtimeCtx.batchStagedOperationCount;
    runtimeCtx.ResetBatchState();
    return true;
}

template <bool publish, bool forceOneCqe = false>
AICORE inline bool PrepareUrmaBatchHandoff(const AsyncSession& session, uint32_t peer, AsyncEvent* published)
{
    if constexpr (publish) {
        *published = {};
    }
    if (!session.valid || session.engine != DmaEngine::URMA || session.contextGm == nullptr) {
        return false;
    }
    const UrmaRuntimeContext& runtime = session.rt.urma;
    if (runtime.batchStagedWqeCount == 0U) {
        return true;
    }
    __gm__ const auto* info = reinterpret_cast<__gm__ const UrmaInfo*>(session.contextGm);
    if (peer >= info->rankCount) {
        return false;
    }
    const uint32_t pendingPeer = runtime.batchPeer;
    if (!UrmaPeersUseSameQueues(info, pendingPeer, peer)) {
        FlushUrmaStagedWqes(session);
        return true;
    }
    if ((forceOneCqe || session.cfg.urma.cqePolicy == UrmaCqePolicy::OneCqe) && runtime.batchTailNoCqeMask != 0U) {
        return false;
    }
    if constexpr (publish) {
        *published = FinishUrmaAsyncPutBatch(session, pendingPeer);
        return !published->postFailed;
    } else {
        return SpillActiveBatchToWorkspace(session);
    }
}

AICORE PTO_INLINE bool PrepareUrmaOneCqeFollowup(const AsyncSession& session, uint32_t peer, AsyncEvent& published)
{
    return PrepareUrmaBatchHandoff<true, true>(session, peer, &published) &&
           PrepareUrmaContinuousOneCqe(session, peer, &published);
}

AICORE inline void DiscardPeerUbStaging(const AsyncSession& session, uint32_t peer)
{
    UrmaRuntimeContext& runtimeCtx = session.rt.urma;
    if (runtimeCtx.staging.stagedBbCount == 0U) {
        return;
    }
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    if (runtimeCtx.batchStagedWqeCount != 0U && !UrmaPeersUseSameQueues(info, runtimeCtx.batchPeer, peer)) {
        for (uint32_t slotIdx = 0U; slotIdx < session.cfg.urma.qpCount; ++slotIdx) {
            const uint32_t jettyIdx = session.qpIdxBase + slotIdx;
            if (runtimeCtx.staging.sqBaseAddr == GetWqContextAt(session, runtimeCtx.batchPeer, jettyIdx)->bufAddr) {
                return;
            }
        }
    }
    runtimeCtx.staging.stagedBbCount = 0U;
    runtimeCtx.staging.sqBaseAddr = 0U;
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_BATCH_HANDOFF_HPP
