/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_QUEUE_STAGE_HPP
#define PTO_COMM_ASYNC_URMA_QUEUE_STAGE_HPP

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_shared_jfc_post.hpp"
#include "pto/common/arch_cce_intrinsic.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

// Reads and updates the per-queue workspace stage: epoch, pending NoCqe prefix, and stage index.

AICORE inline __gm__ UrmaAivRuntimeHeader* GetUrmaOwnerHeader(const AsyncSession& session, __gm__ const UrmaInfo* info)
{
    const uint32_t jettiesPerCore = info->jettiesPerCore;
    if (jettiesPerCore == 0U || info->gatherRuntimeBase == 0U || info->gatherRuntimeStride == 0U ||
        session.qpIdxBase >= (info->layout == UrmaLayout::SHARED_POOL ? info->jettyCount : info->rowsPerPeer)) {
        return nullptr;
    }
    const uint64_t ownerIdx = UrmaFastDiv(session.qpIdxBase, jettiesPerCore);
    return reinterpret_cast<__gm__ UrmaAivRuntimeHeader*>(
        info->gatherRuntimeBase + ownerIdx * info->gatherRuntimeStride);
}

AICORE inline bool UrmaHasPublishedNoCqe(__gm__ const UrmaQueueStage* stage)
{
    return stage->state == UrmaQueueState::OpenNoCqePrefix;
}

AICORE inline bool UrmaStageUnpublishedForSession(__gm__ const UrmaQueueStage* stage, uint32_t epoch)
{
    return stage->initialized != 0U && stage->unpublishedEpoch == epoch &&
           (stage->nextBbSequence != stage->publishedBbSequence ||
            stage->nextCqeSequence != stage->publishedCqeSequence);
}

AICORE inline void NoteUrmaSessionUnpublished(const AsyncSession& session, bool wasUnpublished, bool isUnpublishedNow)
{
    if (isUnpublishedNow && !wasUnpublished) {
        ++session.rt.urma.unpublishedQueueCount;
        session.rt.urma.pendingStateMask |= kUrmaPendingSpilledQueue;
    } else if (wasUnpublished && !isUnpublishedNow && session.rt.urma.unpublishedQueueCount != 0U) {
        if (--session.rt.urma.unpublishedQueueCount == 0U) {
            session.rt.urma.pendingStateMask =
                static_cast<uint8_t>(session.rt.urma.pendingStateMask & ~kUrmaPendingSpilledQueue);
        }
    }
}

AICORE inline void UpdateUrmaPublishedNoCqe(
    const AsyncSession& session, __gm__ UrmaAivRuntimeHeader* header, __gm__ const UrmaQueueStage* stage,
    bool wasPending)
{
    if (header == nullptr) {
        return;
    }
    const bool isPending = UrmaHasPublishedNoCqe(stage);
    if (isPending && !wasPending) {
        ++header->publishedNoCqeQueueCount;
        session.rt.urma.pendingStateMask |= kUrmaPendingPublishedNoCqe;
    } else if (
        wasPending && !isPending && header->publishedNoCqeQueueCount != 0U &&
        --header->publishedNoCqeQueueCount == 0U) {
        session.rt.urma.pendingStateMask =
            static_cast<uint8_t>(session.rt.urma.pendingStateMask & ~kUrmaPendingPublishedNoCqe);
    }
}

AICORE inline __gm__ UrmaWQCtx* GetUrmaSharedStageWq(
    const AsyncSession& session, __gm__ UrmaAivRuntimeHeader* header, __gm__ const UrmaQueueStage* stage)
{
    const auto* queueStages = reinterpret_cast<__gm__ const UrmaQueueStage*>(header + 1);
    const uint32_t slotIdx = static_cast<uint32_t>(stage - queueStages);
    return GetWqContextAt(session, 0U, session.qpIdxBase + slotIdx);
}

AICORE __attribute__((noinline)) inline void SaveUrmaPublishedNoCqePeer(
    const AsyncSession& session, __gm__ UrmaAivRuntimeHeader* header, __gm__ const UrmaQueueStage* stage)
{
    const auto* info = reinterpret_cast<__gm__ const UrmaInfo*>(session.contextGm);
    if (info->layout == UrmaLayout::SHARED_POOL) {
        __gm__ UrmaWQCtx* wq = GetUrmaSharedStageWq(session, header, stage);
        if (UsesUrmaSharedJfc(session)) {
            st_dev(stage->lastPeer, &wq->publishedNoCqePeer, 0);
            dsb(DSB_DDR);
        } else {
            wq->publishedNoCqePeer = stage->lastPeer;
        }
    }
}

// Drop another session's unpublished BB/CQE cursors. Published cursors and a published NoCqe prefix stay.
AICORE __attribute__((noinline)) inline void AdoptUrmaQueueStageSlow(
    const AsyncSession& session, __gm__ const UrmaWQCtx* wq, __gm__ UrmaQueueStage* stage)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const bool wasPending = UrmaHasPublishedNoCqe(stage);
    const bool hadUnpublished = stage->nextBbSequence != stage->publishedBbSequence;
    const uint32_t publishedBbSeq = wq != nullptr ? GetUrmaPostedBb(wq, session) : stage->publishedBbSequence;
    const uint32_t publishedCqeSeq =
        wq != nullptr ? GetUrmaSubmittedCqeSequence(wq, session) : stage->publishedCqeSequence;
    stage->publishedBbSequence = publishedBbSeq;
    stage->nextBbSequence = publishedBbSeq;
    stage->publishedCqeSequence = publishedCqeSeq;
    stage->nextCqeSequence = publishedCqeSeq;
    stage->unpublishedTailNoCqe = 0U;
    stage->unpublishedFinalTail = 0U;
    // OpenNoCqePrefix is published queue state and outlives the session. FinalQueued was not published.
    if (stage->state == UrmaQueueState::FinalQueued) {
        stage->state = UrmaQueueState::Clean;
    }
    if (wasPending && hadUnpublished && info->layout == UrmaLayout::SHARED_POOL) {
        auto* header = GetUrmaOwnerHeader(session, info);
        if (header != nullptr) {
            const auto* sharedWq = wq == nullptr ? GetUrmaSharedStageWq(session, header, stage) : wq;
            stage->lastPeer = UsesUrmaSharedJfc(session) ?
                                  ld_dev(const_cast<__gm__ uint32_t*>(&sharedWq->publishedNoCqePeer), 0) :
                                  sharedWq->publishedNoCqePeer;
        }
    }
    stage->unpublishedEpoch = session.rt.urma.sessionEpoch;
}

AICORE inline void AdoptUrmaQueueStage(
    const AsyncSession& session, __gm__ UrmaQueueStage* stage, __gm__ const UrmaWQCtx* wq = nullptr)
{
    if (__builtin_expect(stage->initialized == 0U || stage->unpublishedEpoch == session.rt.urma.sessionEpoch, 1)) {
        return;
    }
    AdoptUrmaQueueStageSlow(session, wq, stage);
}

// Only the owning session may submit to a physical queue group. A new epoch discards its unpublished records.
AICORE inline bool ClaimUrmaSessionEpoch(AsyncSession& session, __gm__ const UrmaInfo* info)
{
    auto* header = GetUrmaOwnerHeader(session, info);
    if (header == nullptr || header->activeEpoch == UINT32_MAX) {
        return false;
    }
    session.rt.urma.sessionEpoch = ++header->activeEpoch;
    session.rt.urma.unpublishedQueueCount = 0U;
    session.rt.urma.pendingStateMask = header->publishedNoCqeQueueCount != 0U ? kUrmaPendingPublishedNoCqe : 0U;
    return true;
}

AICORE inline bool GetUrmaQueueStages(
    const AsyncSession& session, __gm__ UrmaInfo*& info, __gm__ UrmaQueueStage*& queueStages)
{
    if (!session.valid || session.engine != DmaEngine::URMA || session.contextGm == nullptr) {
        return false;
    }
    info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    if (info->gatherRuntimeBase == 0U || info->gatherRuntimeStride == 0U || info->gatherQueueStageCapacity == 0U) {
        return false;
    }
    auto* header = GetUrmaOwnerHeader(session, info);
    if (header == nullptr || header->queueStageCapacity != info->gatherQueueStageCapacity) {
        return false;
    }
    queueStages = reinterpret_cast<__gm__ UrmaQueueStage*>(
        reinterpret_cast<__gm__ uint8_t*>(header) + sizeof(UrmaAivRuntimeHeader));
    return true;
}

AICORE inline bool ResolveUrmaStageQueue(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t stageIndex, __gm__ UrmaQueueStage* stage,
    uint32_t& peer, uint32_t& jettyIndex)
{
    if (info->layout == UrmaLayout::SHARED_POOL) {
        peer = stage->lastPeer;
        jettyIndex = session.qpIdxBase + stageIndex;
    } else {
        peer = stageIndex / session.cfg.urma.qpCount;
        jettyIndex = session.qpIdxBase + stageIndex % session.cfg.urma.qpCount;
    }
    return ValidateUrmaSessionAt(session, peer, jettyIndex);
}

AICORE inline uint32_t UrmaQueueStageIndex(
    __gm__ const UrmaInfo* info, uint32_t peer, uint32_t queueSlot, uint32_t queueCount)
{
    return info->layout == UrmaLayout::SHARED_POOL ? queueSlot : peer * queueCount + queueSlot;
}

AICORE PTO_INLINE uint32_t
UrmaStagePayloadPeer(__gm__ const UrmaInfo* info, __gm__ const UrmaQueueStage* stage, uint32_t sqeOnSlot, uint32_t peer)
{
    return (sqeOnSlot == 0U && info->layout == UrmaLayout::SHARED_POOL && stage->initialized != 0U) ? stage->lastPeer :
                                                                                                      peer;
}

AICORE PTO_INLINE uint32_t UrmaRequiredStageBb(UrmaCqePolicy policy, uint32_t bb)
{
    return policy == UrmaCqePolicy::NoCqe ? (bb + kUrmaClosingNopBbCount) : bb;
}

AICORE PTO_INLINE uint32_t UrmaRequiredStageCqe(UrmaCqePolicy policy, uint32_t cqe)
{
    return policy == UrmaCqePolicy::NoCqe ? 1U : cqe;
}

AICORE PTO_INLINE uint32_t
UrmaStageReclaimPeer(__gm__ const UrmaInfo* info, __gm__ const UrmaQueueStage* stage, uint32_t fallback)
{
    return (info->layout == UrmaLayout::SHARED_POOL &&
            (stage->nextBbSequence != stage->publishedBbSequence || stage->state == UrmaQueueState::OpenNoCqePrefix)) ?
               stage->lastPeer :
               fallback;
}

#ifndef __CPU_SIM
// Moves a run of staged WQEBBs into its SQ. NotAllocClean is what lets this
// replace the dcci the scalar path needs: the store bypasses L2 allocation and
// leaves no dirty line for the NIC to miss.
//
// One pair of flags covers the whole run, which is where accumulation pays off:
// the per-WQE share of the synchronisation falls as the run grows. The trailing
// MTE3 -> S wait is load-bearing twice over -- it orders the move ahead of the
// doorbell, and it stops the next WQE from overwriting a UB slot this copy is
// still reading.
AICORE inline void FlushUrmaStagedWqes(const AsyncSession& session)
{
    UrmaStagingState& staging = session.rt.urma.staging;
    if (staging.stagedBbCount == 0U) {
        return;
    }
    __ubuf__ uint64_t* arena = reinterpret_cast<__ubuf__ uint64_t*>(session.tmpBufAddr);
    const uint32_t bbSize = staging.sqBbSizeBytes;
    const uint32_t startSlot = staging.firstHead & (staging.sqDepth - 1U);
    // The run is contiguous in UB but may wrap the SQ ring, which then needs two
    // moves: one to the tail of the ring, one to its head.
    const uint32_t untilWrap = staging.sqDepth - startSlot;
    const uint32_t firstCount = staging.stagedBbCount < untilWrap ? staging.stagedBbCount : untilWrap;

    set_flag(PIPE_S, PIPE_MTE3, session.syncId);
    wait_flag(PIPE_S, PIPE_MTE3, session.syncId);
    pto_copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint64_t*>(staging.sqBaseAddr + static_cast<uint64_t>(startSlot) * bbSize), arena, 0, 1,
        firstCount * bbSize, static_cast<uint8_t>(TStoreL2Hint::NotAllocClean), 0, 0);
    if (firstCount < staging.stagedBbCount) {
        pto_copy_ubuf_to_gm_align_v2(
            reinterpret_cast<__gm__ uint64_t*>(staging.sqBaseAddr),
            arena + static_cast<uint64_t>(firstCount) * kUrmaWordsPerBb, 0, 1,
            (staging.stagedBbCount - firstCount) * bbSize, static_cast<uint8_t>(TStoreL2Hint::NotAllocClean), 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_S, session.syncId);
    wait_flag(PIPE_MTE3, PIPE_S, session.syncId);

    staging.stagedBbCount = 0U;
    staging.sqBaseAddr = 0U;
}

// Scratch is released as soon as no WQEBB remains staged. The caller may then
// overwrite the tile, so the next run has to write static SQE headers again.
// A spill that flushes and restages before returning still owns the tile and
// must not call this.
AICORE inline void ForgetReleasedUrmaStagingHeaders(const AsyncSession& session)
{
    session.rt.urma.stagingPrefilledBbCount = 0U;
}

#else
AICORE inline void FlushUrmaStagedWqes(const AsyncSession& session) { (void)session; }
AICORE inline void ForgetReleasedUrmaStagingHeaders(const AsyncSession& session) { (void)session; }
#endif

// Publishes WQEs to the NIC. Any WQE still sitting in the UB arena has to land
// first: flushing here is what keeps every caller correct without each of them
// having to remember. FlushUrmaStagedWqes already waits MTE3 -> S, so the
// doorbell cannot race the copy.
AICORE inline bool CommitPostedWqes(
    __gm__ UrmaWQCtx* wq, uint32_t head, uint32_t submittedWqeCount, const AsyncSession& session,
    bool hasPublishedNoCqe = false, bool hadPublishedNoCqe = false)
{
    FlushUrmaStagedWqes(session);
    DrainUrmaScalarSqWrites(session);
    if (UsesUrmaSharedJfc(session)) {
        __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
        return PublishUrmaSharedWqePrefix(
            wq, reinterpret_cast<__gm__ UrmaCqCtx*>(info->scqPtr), head, submittedWqeCount, session, hasPublishedNoCqe,
            hadPublishedNoCqe);
    }
    wq->submittedWqeCount = submittedWqeCount;
    wq->bbProducer = head;
    UrmaPostSendUpdateInfo(head, wq);
    return true;
}

AICORE inline bool PublishUrmaQueueStageOnWq(
    const AsyncSession& session, __gm__ UrmaAivRuntimeHeader* header, __gm__ UrmaWQCtx* wq,
    __gm__ UrmaQueueStage* stage, bool wasPending, bool wasUnpublished)
{
#if defined(__CPU_SIM) && !defined(NDEBUG)
    PTO_CPU_ASSERT(stage->nextBbSequence - stage->publishedBbSequence <= wq->depth);
    PTO_CPU_ASSERT(
        stage->nextBbSequence == stage->publishedBbSequence || stage->unpublishedEpoch == session.rt.urma.sessionEpoch);
#endif
    if (stage->nextBbSequence != stage->publishedBbSequence) {
        if (!CommitPostedWqes(
                wq, stage->nextBbSequence, stage->nextCqeSequence, session, stage->unpublishedTailNoCqe != 0U,
                wasPending)) {
            return false;
        }
        if (stage->unpublishedTailNoCqe != 0U) {
            stage->state = UrmaQueueState::OpenNoCqePrefix;
        } else if (
            stage->nextCqeSequence != stage->publishedCqeSequence || stage->state == UrmaQueueState::FinalQueued) {
            stage->state = UrmaQueueState::Clean;
        }
        stage->publishedBbSequence = stage->nextBbSequence;
        stage->publishedCqeSequence = stage->nextCqeSequence;
        stage->unpublishedTailNoCqe = 0U;
        stage->unpublishedFinalTail = 0U;
        NoteUrmaSessionUnpublished(session, wasUnpublished, false);
    }
    UpdateUrmaPublishedNoCqe(session, header, stage, wasPending);
    return true;
}

AICORE inline bool PublishUrmaQueueStage(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t stageIndex, __gm__ UrmaQueueStage* stage,
    bool wasPending)
{
    __gm__ UrmaWQCtx* wq = nullptr;
    if (stage->nextBbSequence != stage->publishedBbSequence) {
        uint32_t peer = 0U;
        uint32_t jettyIdx = 0U;
        if (!ResolveUrmaStageQueue(session, info, stageIndex, stage, peer, jettyIdx)) {
            return false;
        }
        wq = GetWqContextAt(session, peer, jettyIdx);
    }
    const bool wasUnpublished = UrmaStageUnpublishedForSession(stage, session.rt.urma.sessionEpoch);
    return PublishUrmaQueueStageOnWq(session, GetUrmaOwnerHeader(session, info), wq, stage, wasPending, wasUnpublished);
}

AICORE inline bool ValidateUrmaQueueTransition(
    const AsyncSession& session, __gm__ const UrmaInfo* info, __gm__ const UrmaQueueStage* queueStages,
    UrmaCqePolicy cqePolicy, uint32_t peer)
{
    if (peer >= info->rankCount) {
        return false;
    }
    const auto& runtimeCtx = session.rt.urma;
    const uint32_t jettyCount = session.cfg.urma.qpCount;
    const uint32_t firstStageIdx = UrmaQueueStageIndex(info, peer, 0U, jettyCount);
    if (firstStageIdx >= info->gatherQueueStageCapacity ||
        jettyCount > info->gatherQueueStageCapacity - firstStageIdx) {
        return false;
    }
    if (cqePolicy == UrmaCqePolicy::OneCqe) {
        for (uint32_t slotIdx = 0U; slotIdx < jettyCount; ++slotIdx) {
            const auto& stage = queueStages[firstStageIdx + slotIdx];
            const bool ownClosedInDefer = stage.unpublishedEpoch == runtimeCtx.sessionEpoch &&
                                          stage.nextCqeSequence != stage.publishedCqeSequence &&
                                          stage.unpublishedTailNoCqe == 0U;
            if ((stage.state == UrmaQueueState::OpenNoCqePrefix && !ownClosedInDefer) ||
                (stage.unpublishedEpoch == runtimeCtx.sessionEpoch && stage.unpublishedTailNoCqe != 0U)) {
                return false;
            }
        }
    }
    return true;
}

AICORE __attribute__((noinline)) inline bool PublishUrmaStagesBeforeOneCqe(
    const AsyncSession& session, uint32_t peer, AsyncEvent* published)
{
    __gm__ UrmaInfo* info = nullptr;
    __gm__ UrmaQueueStage* queueStages = nullptr;
    if (!GetUrmaQueueStages(session, info, queueStages)) {
        return false;
    }
    const uint32_t jettyCount = session.cfg.urma.qpCount;
    const uint32_t firstStageIdx = UrmaQueueStageIndex(info, peer, 0U, jettyCount);
    if (firstStageIdx >= info->gatherQueueStageCapacity ||
        jettyCount > info->gatherQueueStageCapacity - firstStageIdx) {
        return false;
    }
    for (uint32_t slotIdx = 0U; slotIdx < jettyCount; ++slotIdx) {
        AdoptUrmaQueueStage(session, queueStages + firstStageIdx + slotIdx);
    }
    if (!ValidateUrmaQueueTransition(session, info, queueStages, UrmaCqePolicy::OneCqe, peer)) {
        return false;
    }
    for (uint32_t slotIdx = 0U; slotIdx < jettyCount; ++slotIdx) {
        auto* stage = queueStages + firstStageIdx + slotIdx;
        if (stage->nextBbSequence == stage->publishedBbSequence) {
            continue;
        }
        const uint32_t targetCqe = stage->nextCqeSequence;
        const bool wasPending = UrmaHasPublishedNoCqe(stage);
        const uint32_t beginCqe =
            UrmaEventBeginCqe(stage->publishedCqeSequence, targetCqe, stage->unpublishedFinalTail != 0U);
        if (!PublishUrmaQueueStage(session, info, firstStageIdx + slotIdx, stage, wasPending)) {
            return false;
        }
        if (published != nullptr && targetCqe != beginCqe) {
            published->engine = DmaEngine::URMA;
            SetUrmaEventSlot(*published, slotIdx, stage->publishedBbSequence, beginCqe, targetCqe);
            FinishUrmaEvent(*published, session, peer);
        }
    }
    queueStages[firstStageIdx].batchOperationCount = 0U;
    return true;
}

// Clean immediate posts short-circuit on session-stack pendingStateMask without reading GM queue stages.
AICORE inline bool PrepareUrmaContinuousOneCqe(
    const AsyncSession& session, uint32_t peer, AsyncEvent* published = nullptr)
{
    const auto& runtime = session.rt.urma;
    if (__builtin_expect(
            (runtime.pendingStateMask & (kUrmaPendingSpilledQueue | kUrmaPendingPublishedNoCqe)) == 0U, 1)) {
        return true;
    }
    return PublishUrmaStagesBeforeOneCqe(session, peer, published);
}

// Session pendingStateMask is an AIV-wide hint. PER_PEER queue groups are independent, so a
// published NoCqe prefix on one peer must not block an idle peer. SHARED_POOL stages are shared.
AICORE __attribute__((noinline)) inline bool GroupHasSpilledOrPublishedStateSlow(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer)
{
    __gm__ UrmaQueueStage* queueStages = nullptr;
    if (!GetUrmaQueueStages(session, info, queueStages)) {
        return true;
    }
    const uint32_t qpCount = session.cfg.urma.qpCount;
    const uint32_t firstStageIdx = UrmaQueueStageIndex(info, peer, 0U, qpCount);
    if (firstStageIdx >= info->gatherQueueStageCapacity || qpCount > info->gatherQueueStageCapacity - firstStageIdx) {
        return true;
    }
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        auto* stage = queueStages + firstStageIdx + slotIdx;
        AdoptUrmaQueueStage(session, stage);
        if (stage->state != UrmaQueueState::Clean || stage->nextBbSequence != stage->publishedBbSequence) {
            return true;
        }
    }
    return false;
}

AICORE PTO_INLINE bool GroupHasSpilledOrPublishedState(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer)
{
    if (__builtin_expect(
            (session.rt.urma.pendingStateMask & (kUrmaPendingSpilledQueue | kUrmaPendingPublishedNoCqe)) == 0U, 1)) {
        return false;
    }
    return GroupHasSpilledOrPublishedStateSlow(session, info, peer);
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_QUEUE_STAGE_HPP
