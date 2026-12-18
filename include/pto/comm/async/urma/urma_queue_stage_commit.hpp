/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_QUEUE_STAGE_COMMIT_HPP
#define PTO_COMM_ASYNC_URMA_QUEUE_STAGE_COMMIT_HPP

// Commits filled queue stages: payload flags, Final NOP, doorbell, and the completion event.

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_async_intrin.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

constexpr uint32_t kUrmaFinalFlags = kUrmaPlaceOrderRelax | kUrmaSqeFlagCompOrder | kUrmaSqeFlagFence | kUrmaSqeFlagCqe;

AICORE PTO_INLINE constexpr uint32_t UrmaPayloadFlags(UrmaCqePolicy policy, bool lastOnQueue)
{
    if (policy == UrmaCqePolicy::OneCqe) {
        return kUrmaSqeFlagCqe;
    }
    return policy == UrmaCqePolicy::Final && lastOnQueue ? kUrmaFinalFlags : kUrmaPlaceOrderRelax;
}

AICORE PTO_INLINE constexpr uint32_t UrmaPayloadCqeCount(UrmaCqePolicy policy, uint32_t wqeCount)
{
    if (wqeCount == 0U) {
        return 0U;
    }
    const bool intermediateCqe = (UrmaPayloadFlags(policy, false) & kUrmaSqeFlagCqe) != 0U;
    const bool finalCqe = (UrmaPayloadFlags(policy, true) & kUrmaSqeFlagCqe) != 0U;
    return (intermediateCqe ? wqeCount - 1U : 0U) + static_cast<uint32_t>(finalCqe);
}

AICORE PTO_INLINE bool ComputeUrmaStageBudget(
    UrmaCqePolicy policy, uint32_t bbCount, uint32_t wqeCount, __gm__ const UrmaWQCtx* wq, __gm__ const UrmaCqCtx* cq,
    uint32_t& requiredBb, uint32_t& requiredCqe)
{
    requiredBb = UrmaRequiredStageBb(policy, bbCount);
    requiredCqe = UrmaRequiredStageCqe(policy, UrmaPayloadCqeCount(policy, wqeCount));
    return requiredBb >= bbCount && requiredBb <= wq->depth && requiredCqe <= cq->depth;
}

// A published NoCqe prefix closes with a NOP when this call has no data for that queue.
// The owning session's unpublished NoCqe tail closes the same way. Another session's tail does not.
AICORE inline bool UrmaQueueNeedsClosingNop(__gm__ const UrmaQueueStage* stage, bool hasPayload, uint32_t epoch)
{
    if (hasPayload || stage->initialized == 0U) {
        return false;
    }
    const bool publishedOpen =
        stage->state == UrmaQueueState::OpenNoCqePrefix &&
        (stage->unpublishedEpoch != epoch || stage->nextCqeSequence == stage->publishedCqeSequence);
    const bool ownUnpublishedNoCqe =
        stage->unpublishedEpoch == epoch &&
        (stage->unpublishedTailNoCqe != 0U || (stage->nextBbSequence != stage->publishedBbSequence &&
                                               stage->nextCqeSequence == stage->publishedCqeSequence));
    return publishedOpen || ownUnpublishedNoCqe;
}

struct UrmaQueueRuntimeView {
    __gm__ UrmaAivRuntimeHeader* header;
    __gm__ UrmaQueueStage* queueStages;
    __gm__ UrmaGatherQueueSubmission* queueSubmissions;
};

AICORE inline bool GetUrmaQueueRuntime(const AsyncSession& session, UrmaQueueRuntimeView& runtime)
{
    if (!session.valid || session.engine != DmaEngine::URMA || session.contextGm == nullptr) {
        return false;
    }
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    if (info->gatherRuntimeBase == 0U || info->gatherRuntimeStride == 0U || info->gatherQueueStageCapacity == 0U) {
        return false;
    }
    runtime.header = GetUrmaOwnerHeader(session, info);
    if (runtime.header == nullptr || runtime.header->queueStageCapacity != info->gatherQueueStageCapacity) {
        return false;
    }
    __gm__ uint8_t* cursor = reinterpret_cast<__gm__ uint8_t*>(runtime.header) + sizeof(UrmaAivRuntimeHeader);
    runtime.queueStages = reinterpret_cast<__gm__ UrmaQueueStage*>(cursor);
    cursor += static_cast<uint64_t>(info->gatherQueueStageCapacity) * sizeof(UrmaQueueStage);
    runtime.queueSubmissions = reinterpret_cast<__gm__ UrmaGatherQueueSubmission*>(cursor);
    return true;
}

AICORE PTO_INLINE constexpr bool UrmaRemoteBoundsValid(
    uint64_t memoryBegin, uint64_t memoryEnd, uint64_t address, uint64_t bytes)
{
    return bytes != 0U && memoryEnd >= memoryBegin && address >= memoryBegin && address <= memoryEnd &&
           bytes <= memoryEnd - address;
}

AICORE PTO_INLINE constexpr bool UrmaLocalSegmentValid(uint64_t address, uint64_t bytes)
{
    return address != 0U && bytes != 0U && bytes <= UINT64_MAX - address;
}

// Per-slot uncommitted sequence state for single-address / contiguous staged posts.
struct UrmaOneAddressSlotState {
    uint32_t pendingHead;
    uint32_t announcedHead;
    uint32_t beginCqe;
    uint32_t submittedWqeCount;
    uint32_t peer;
    uint8_t used;
    uint8_t lastOnly;
};

AICORE inline bool ValidateUrmaSubmitSession(const AsyncSession& session)
{
    if (!session.valid || session.engine != DmaEngine::URMA || session.cfg.urma.qpCount == 0U ||
        session.cfg.urma.qpCount > kUrmaMaxJettiesPerCore) {
        return false;
    }
    if (session.submitMode != AsyncSubmitMode::IMMEDIATE && session.submitMode != AsyncSubmitMode::DEFER &&
        session.submitMode != AsyncSubmitMode::DEFER_AND_SUBMIT) {
        return false;
    }
    if (session.submitMode != AsyncSubmitMode::IMMEDIATE && session.batchSize == 0U) {
        return false;
    }
    if (session.cfg.urma.cqePolicy != UrmaCqePolicy::NoCqe && session.cfg.urma.cqePolicy != UrmaCqePolicy::OneCqe &&
        session.cfg.urma.cqePolicy != UrmaCqePolicy::Final) {
        return false;
    }
    return true;
}

AICORE PTO_INLINE AsyncEvent MakeUrmaOneAddressEvent(
    const AsyncSession& session, uint32_t peer, const UrmaOneAddressSlotState* slots, uint32_t slotCount)
{
    AsyncEvent event(0U, DmaEngine::URMA);
    for (uint32_t slotIdx = 0U; slotIdx < slotCount; ++slotIdx) {
        const auto& slotState = slots[slotIdx];
        if (slotState.used != 0U) {
            SetUrmaEventSlot(
                event, slotIdx, slotState.pendingHead,
                UrmaEventBeginCqe(slotState.beginCqe, slotState.submittedWqeCount, slotState.lastOnly != 0U),
                slotState.submittedWqeCount);
        }
    }
    FinishUrmaEvent(event, session, peer);
    return event;
}

// Closes a queue with a zero-SGE NOP that still raises a CQE, so a prefix
// of CQE-less WQEs becomes drainable.
template <typename WordPtr>
AICORE inline void WriteUrmaFinalNopWords(
    WordPtr words, const UrmaSqeTemplate& tmpl, __gm__ UrmaWQCtx* workQueue, uint32_t bbSequence)
{
    WriteUrmaSqeWords(
        words, tmpl, bbSequence & (workQueue->depth - 1U), kUrmaFinalFlags,
        PTO_URMA_SQE_OWNER(bbSequence, workQueue->depth), static_cast<uint32_t>(UrmaOpcode::NOP), 0U);
    WriteUrmaSgeWords(words + kUrmaSqeWordCount, 0U, 0U, 0U);
}

AICORE inline void FillUrmaFinalNopStaged(
    const AsyncSession& session, __gm__ UrmaWQCtx* workQueue, __gm__ UrmaMemInfo* remoteMem, uint32_t bbSequence,
    uint32_t peer, uint32_t jettyIndex)
{
    const UrmaSqeTemplate tmpl =
        UrmaSqeTemplateWithSgeCount(ResolveUrmaSqeTemplate(session, remoteMem, peer, jettyIndex), 0U);
    __ubuf__ uint64_t* run =
        AcquireUrmaStagingRun(session, workQueue->bufAddr, workQueue->depth, kUrmaBbSizeBytes, bbSequence, 1U);
    if (run == nullptr) {
        __gm__ uint8_t* firstBb = reinterpret_cast<__gm__ uint8_t*>(
            workQueue->bufAddr + static_cast<uint64_t>(bbSequence & (workQueue->depth - 1U)) * kUrmaBbSizeBytes);
        WriteUrmaFinalNopWords(reinterpret_cast<__gm__ uint64_t*>(firstBb), tmpl, workQueue, bbSequence);
        DcciCachelines(firstBb, kUrmaBbSizeBytes);
        session.rt.urma.scalarSqPending = 1U;
        return;
    }
    session.rt.urma.stagingPrefilledBbCount = 0U;
    WriteUrmaFinalNopWords(run, tmpl, workQueue, bbSequence);
}

template <bool stageAdopted = false>
AICORE inline void InitializeUrmaQueueStageOnWq(
    const AsyncSession& session, __gm__ const UrmaWQCtx* workQueue, uint32_t peer, __gm__ UrmaQueueStage* queueStage)
{
    if constexpr (!stageAdopted) {
        AdoptUrmaQueueStage(session, queueStage, workQueue);
    }
    if (queueStage->initialized != 0U) {
        if (queueStage->state == UrmaQueueState::Clean &&
            queueStage->nextBbSequence == queueStage->publishedBbSequence) {
            const uint32_t bbSequence = GetUrmaPostedBb(workQueue, session);
            queueStage->publishedBbSequence = bbSequence;
            queueStage->nextBbSequence = bbSequence;
            const uint32_t submittedCqeSequence = GetUrmaSubmittedCqeSequence(workQueue, session);
            queueStage->publishedCqeSequence = submittedCqeSequence;
            queueStage->nextCqeSequence = submittedCqeSequence;
            queueStage->unpublishedTailNoCqe = 0U;
        }
        return;
    }
    const uint32_t bbSequence = GetUrmaPostedBb(workQueue, session);
    queueStage->publishedBbSequence = bbSequence;
    queueStage->nextBbSequence = bbSequence;
    const uint32_t submittedCqeSequence = GetUrmaSubmittedCqeSequence(workQueue, session);
    queueStage->publishedCqeSequence = submittedCqeSequence;
    queueStage->nextCqeSequence = submittedCqeSequence;
    queueStage->lastPeer = peer;
    queueStage->state = UrmaQueueState::Clean;
    queueStage->unpublishedTailNoCqe = 0U;
    queueStage->unpublishedFinalTail = 0U;
    queueStage->unpublishedEpoch = session.rt.urma.sessionEpoch;
    queueStage->initialized = 1U;
}

AICORE inline void RecordFailedReclaimEventSlot(
    const AsyncSession& session, uint32_t peer, uint32_t jettyIndex, __gm__ const UrmaCqCtx* completionQueue,
    __gm__ const UrmaQueueStage* stage, uint32_t beginCqe, AsyncEvent& published)
{
    const uint32_t targetCqe = stage->publishedCqeSequence;
    const uint32_t completed =
        GetUrmaCompletedCqeSequence(GetWqContextAt(session, peer, jettyIndex), completionQueue, session);
    if (beginCqe == targetCqe || SequenceReached(completed, targetCqe)) {
        return;
    }
    const uint32_t slot = jettyIndex - session.qpIdxBase;
    if ((published.urmaActiveSlotMask & (1U << slot)) != 0U) {
        beginCqe = published.urmaBeginCqePerJetty[slot];
    }
    if (SequenceReached(completed, beginCqe)) {
        beginCqe = completed;
    }
    published.engine = DmaEngine::URMA;
    SetUrmaEventSlot(published, slot, stage->publishedBbSequence, beginCqe, targetCqe);
    FinishUrmaEvent(published, session, peer);
}

AICORE PTO_INLINE bool ReclaimUrmaQueueOnWq(
    const AsyncSession& session, __gm__ UrmaInfo* info, __gm__ UrmaAivRuntimeHeader* header,
    __gm__ UrmaWQCtx* workQueue, __gm__ UrmaCqCtx* completionQueue, uint32_t peer, uint32_t jettyIndex,
    __gm__ UrmaQueueStage* stage, const UrmaQueueCapacityRequest& request, AsyncEvent& published)
{
    AdoptUrmaQueueStage(session, stage, workQueue);
    const bool needsNop = UrmaQueueNeedsClosingNop(stage, false, session.rt.urma.sessionEpoch);
    const bool wasPending = UrmaHasPublishedNoCqe(stage);
    const bool wasUnpublished = UrmaStageUnpublishedForSession(stage, session.rt.urma.sessionEpoch);
    const uint32_t beginCqe = stage->publishedCqeSequence;
    if (needsNop) {
        while (!SequenceReached(
            GetUrmaCompletedCqeSequence(workQueue, completionQueue, session),
            GetUrmaSubmittedCqeSequence(workQueue, session))) {
            bool retired = false;
            if (!UrmaPollCqAt(
                    session, peer, jettyIndex, GetUrmaCompletedBb(workQueue, session),
                    GetUrmaCompletedCqeSequence(workQueue, completionQueue, session) + 1U, false, retired)) {
                return false;
            }
            if (!retired) {
                break;
            }
            if (HasUrmaQueueCapacity(workQueue, completionQueue, request, session)) {
                return true;
            }
        }
        if (!HasUrmaQueueCapacity(
                workQueue, completionQueue, {stage->nextBbSequence, stage->nextCqeSequence, 1U, 1U}, session)) {
            return false;
        }
        const uint32_t nopPeer =
            (info->layout == UrmaLayout::SHARED_POOL && stage->lastPeer < info->rankCount) ? stage->lastPeer : peer;
        FillUrmaFinalNopStaged(
            session, workQueue, GetRemoteMemInfo(info, nopPeer, jettyIndex), stage->nextBbSequence, nopPeer,
            jettyIndex);
        ++stage->nextBbSequence;
        ++stage->nextCqeSequence;
        stage->unpublishedTailNoCqe = 0U;
        stage->unpublishedFinalTail = 1U;
        stage->state = UrmaQueueState::FinalQueued;
        stage->lastPeer = nopPeer;
    }
    if (!PublishUrmaQueueStageOnWq(session, header, workQueue, stage, wasPending, wasUnpublished)) {
        return false;
    }
    // Commit and update the stage before waiting so a failed poll cannot rewind a posted SQ.
    if (WaitForUrmaPostedQueue(session, peer, jettyIndex, workQueue, completionQueue)) {
        return true;
    }
    RecordFailedReclaimEventSlot(session, peer, jettyIndex, completionQueue, stage, beginCqe, published);
    return false;
}

AICORE __attribute__((noinline)) inline bool ReclaimUrmaStageRoom(
    const AsyncSession& session, __gm__ UrmaAivRuntimeHeader* header, uint32_t peer, uint32_t jettyIdx,
    __gm__ UrmaQueueStage* stage, __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, const UrmaQueueCapacityRequest& request,
    AsyncEvent& published)
{
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    FlushUrmaStagedWqes(session);
    const uint32_t reclaimPeer = UrmaStageReclaimPeer(info, stage, peer);
    if (reclaimPeer < info->rankCount &&
        ReclaimUrmaQueueOnWq(session, info, header, wq, cq, reclaimPeer, jettyIdx, stage, request, published)) {
        dsb(DSB_DDR);
        if (HasUrmaQueueCapacity(
                wq, cq,
                {stage->nextBbSequence, stage->nextCqeSequence, request.requiredBbCount, request.requiredCqeCount},
                session)) {
            return true;
        }
    }
    return false;
}

AICORE inline uint32_t NextUrmaBatchOperationCount(
    const AsyncSession& session, const UrmaQueueRuntimeView& runtime, uint32_t firstStage, uint32_t slotCount)
{
    if (firstStage >= runtime.header->queueStageCapacity ||
        slotCount > runtime.header->queueStageCapacity - firstStage) {
        return 0U;
    }
    const uint32_t epoch = session.rt.urma.sessionEpoch;
    for (uint32_t slot = 0U; slot < slotCount; ++slot) {
        __gm__ const auto* stage = runtime.queueStages + firstStage + slot;
        if (UrmaStageUnpublishedForSession(stage, epoch)) {
            return runtime.queueStages[firstStage].batchOperationCount + 1U;
        }
    }
    return 1U;
}

template <bool stageAdopted = false>
AICORE inline bool CommitUrmaQueueStageOnWq(
    const AsyncSession& session, __gm__ UrmaAivRuntimeHeader* header, __gm__ UrmaWQCtx* wq,
    __gm__ UrmaQueueStage* stage, uint32_t peer, uint32_t targetBb, uint32_t targetCqe, bool publish)
{
    if constexpr (!stageAdopted) {
        AdoptUrmaQueueStage(session, stage, wq);
    }
    const bool wasPending = UrmaHasPublishedNoCqe(stage);
    const bool wasUnpublished = UrmaStageUnpublishedForSession(stage, session.rt.urma.sessionEpoch);
    if (!publish && wasPending && !wasUnpublished) {
        SaveUrmaPublishedNoCqePeer(session, header, stage);
    }
    stage->nextBbSequence = targetBb;
    stage->nextCqeSequence = targetCqe;
    stage->lastPeer = peer;
    stage->unpublishedEpoch = session.rt.urma.sessionEpoch;
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    stage->unpublishedTailNoCqe = policy == UrmaCqePolicy::NoCqe ? 1U : 0U;
    stage->unpublishedFinalTail = policy == UrmaCqePolicy::Final ? 1U : 0U;
    // Open/Final state is published state. An unpublished tail stays out of that state so a new session can drop it.
    if (publish) {
        stage->state = policy == UrmaCqePolicy::NoCqe ? UrmaQueueState::OpenNoCqePrefix :
                       policy == UrmaCqePolicy::Final ? UrmaQueueState::FinalQueued :
                                                        UrmaQueueState::Clean;
        return PublishUrmaQueueStageOnWq(session, header, wq, stage, wasPending, wasUnpublished);
    }
    NoteUrmaSessionUnpublished(
        session, wasUnpublished, targetBb != stage->publishedBbSequence || targetCqe != stage->publishedCqeSequence);
    return true;
}

template <bool singleJetty>
AICORE PTO_INLINE __gm__ UrmaWQCtx* SelectOneAddressStageWq(
    const AsyncSession& session, uint32_t targetPeer, uint32_t primaryPeer, uint32_t jetty, __gm__ UrmaWQCtx* singleWq)
{
    if constexpr (singleJetty) {
        if (singleWq != nullptr && targetPeer == primaryPeer) {
            return singleWq;
        }
    }
    return GetWqContextAt(session, targetPeer, jetty);
}

template <bool singleJetty>
AICORE PTO_INLINE bool AppendOneAddressClosingNops(
    const AsyncSession& session, __gm__ UrmaInfo* info, UrmaQueueRuntimeView& runtime, uint32_t peer,
    uint32_t firstStage, uint32_t slotCount, UrmaOneAddressSlotState* slots, __gm__ UrmaWQCtx* singleWq, bool& hasWork)
{
    for (uint32_t slot = 0U; slot < slotCount; ++slot) {
        auto& state = slots[slot];
        auto* stage = runtime.queueStages + firstStage + slot;
        if (stage->initialized == 0U ||
            !UrmaQueueNeedsClosingNop(stage, state.used != 0U, session.rt.urma.sessionEpoch)) {
            continue;
        }
        const uint32_t stagePeer = info->layout == UrmaLayout::SHARED_POOL ? stage->lastPeer : peer;
        if (stagePeer >= info->rankCount) {
            return false;
        }
        const uint32_t jetty = session.qpIdxBase + slot;
        auto* wq = SelectOneAddressStageWq<singleJetty>(session, stagePeer, peer, jetty, singleWq);
        auto* cq = GetCqContextAt(session, stagePeer, jetty);
        if (!HasUrmaQueueCapacity(wq, cq, {stage->nextBbSequence, stage->nextCqeSequence, 1U, 1U}, session)) {
            return false;
        }
        FillUrmaFinalNopStaged(
            session, wq, GetRemoteMemInfo(info, stagePeer, jetty), stage->nextBbSequence, stagePeer, jetty);
        state.pendingHead = stage->nextBbSequence + kUrmaClosingNopBbCount;
        state.beginCqe = stage->publishedCqeSequence;
        state.submittedWqeCount = stage->nextCqeSequence + 1U;
        state.peer = stagePeer;
        state.used = 1U;
        state.lastOnly = 1U;
        hasWork = true;
    }
    return true;
}

template <bool singleJetty>
AICORE PTO_INLINE bool CommitOneAddressStageSlots(
    const AsyncSession& session, __gm__ UrmaInfo* info, UrmaQueueRuntimeView& runtime, uint32_t peer,
    uint32_t firstStage, uint32_t slotCount, bool publish, UrmaOneAddressSlotState* slots, __gm__ UrmaWQCtx* singleWq,
    bool& hasWork)
{
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    for (uint32_t slot = 0U; slot < slotCount; ++slot) {
        auto& state = slots[slot];
        auto* stage = runtime.queueStages + firstStage + slot;
        const uint32_t jetty = session.qpIdxBase + slot;
        if (state.used != 0U) {
            state.lastOnly = policy == UrmaCqePolicy::Final ? 1U : 0U;
            auto* wq = SelectOneAddressStageWq<singleJetty>(session, state.peer, peer, jetty, singleWq);
            InitializeUrmaQueueStageOnWq<true>(session, wq, state.peer, stage);
            if (!CommitUrmaQueueStageOnWq<true>(
                    session, runtime.header, wq, stage, state.peer, state.pendingHead, state.submittedWqeCount,
                    publish)) {
                return false;
            }
        } else if (publish && stage->initialized != 0U && stage->nextBbSequence != stage->publishedBbSequence) {
            const uint32_t stagePeer = info->layout == UrmaLayout::SHARED_POOL ? stage->lastPeer : peer;
            if (stagePeer >= info->rankCount) {
                return false;
            }
            const bool wasPending = UrmaHasPublishedNoCqe(stage);
            state.beginCqe = stage->publishedCqeSequence;
            state.lastOnly = stage->unpublishedFinalTail;
            auto* wq = SelectOneAddressStageWq<singleJetty>(session, stagePeer, peer, jetty, singleWq);
            const bool wasUnpublished = UrmaStageUnpublishedForSession(stage, session.rt.urma.sessionEpoch);
            if (!PublishUrmaQueueStageOnWq(session, runtime.header, wq, stage, wasPending, wasUnpublished)) {
                return false;
            }
            state.pendingHead = stage->nextBbSequence;
            state.submittedWqeCount = stage->nextCqeSequence;
            state.used = 1U;
            hasWork = true;
        }
    }
    return true;
}

// Close open prefixes on slots with no payload in this Final and publish the queue group when due.
template <bool singleJetty, bool stagesAdopted = false>
AICORE PTO_INLINE bool FinishUrmaOneAddressStages(
    const AsyncSession& session, __gm__ UrmaInfo* info, UrmaQueueRuntimeView& runtime, uint32_t peer,
    uint32_t firstStage, uint32_t sqeCount, UrmaOneAddressSlotState* slots, AsyncEvent& event,
    __gm__ UrmaWQCtx* singleWq = nullptr)
{
    const uint32_t slotCount = singleJetty ? 1U : session.cfg.urma.qpCount;
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    if constexpr (!stagesAdopted) {
        for (uint32_t slot = 0U; slot < slotCount; ++slot) {
            AdoptUrmaQueueStage(session, runtime.queueStages + firstStage + slot);
        }
    }
    bool hasWork = sqeCount != 0U;
    if (policy == UrmaCqePolicy::Final &&
        !AppendOneAddressClosingNops<singleJetty>(
            session, info, runtime, peer, firstStage, slotCount, slots, singleWq, hasWork)) {
        return false;
    }

    const uint32_t batchOpCount = hasWork ? NextUrmaBatchOperationCount(session, runtime, firstStage, slotCount) : 0U;
    if (hasWork && batchOpCount == 0U) {
        return false;
    }
    const bool publish = ShouldPublishUrmaBatch(session, batchOpCount);
    if (!publish) {
        FlushUrmaStagedWqes(session);
    }
    if (!CommitOneAddressStageSlots<singleJetty>(
            session, info, runtime, peer, firstStage, slotCount, publish, slots, singleWq, hasWork)) {
        return false;
    }

    if (hasWork) {
        runtime.queueStages[firstStage].batchOperationCount = publish ? 0U : batchOpCount;
    }
    session.rt.urma.nextWqeSeq += sqeCount;

    if (!hasWork) {
        event = AsyncEvent(0U, DmaEngine::URMA);
    } else if (policy == UrmaCqePolicy::NoCqe) {
        event = AsyncEvent(EncodeHandle(peer, kUrmaNonZeroHandleTarget), DmaEngine::URMA);
    } else {
        event = MakeUrmaOneAddressEvent(session, peer, slots, slotCount);
    }
    return true;
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_QUEUE_STAGE_COMMIT_HPP
