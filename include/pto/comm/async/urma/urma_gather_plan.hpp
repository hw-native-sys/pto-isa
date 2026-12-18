/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_GATHER_PLAN_HPP
#define PTO_COMM_ASYNC_URMA_GATHER_PLAN_HPP

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_gather_protocol.hpp"
#include "pto/comm/async/urma/urma_gather_simt_fill.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

AICORE inline bool FinalizeUrmaGatherPlan(
    const AsyncSession& session, UrmaQueueRuntimeView& runtime, UrmaGatherSubmissionPlan& submissionPlan,
    __gm__ UrmaInfo* info, uint32_t peerScope)
{
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    if (policy == UrmaCqePolicy::NoCqe) {
        return true;
    }
    if (policy == UrmaCqePolicy::Final) {
        const uint32_t qpCount = session.cfg.urma.qpCount;
        const uint32_t firstStageIdx = UrmaQueueStageIndex(info, peerScope, 0U, qpCount);
        if (firstStageIdx >= info->gatherQueueStageCapacity ||
            qpCount > info->gatherQueueStageCapacity - firstStageIdx) {
            return false;
        }
        for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
            auto* stage = runtime.queueStages + firstStageIdx + slotIdx;
            AdoptUrmaQueueStage(session, stage);
            if (!UrmaQueueNeedsClosingNop(stage, false, session.rt.urma.sessionEpoch)) {
                continue;
            }
            const uint32_t stagePeer = info->layout == UrmaLayout::SHARED_POOL ? stage->lastPeer : peerScope;
            uint32_t queueIdx = 0U;
            if (stagePeer >= info->rankCount ||
                !FindOrAddUrmaGatherQueue(session, runtime, submissionPlan, stagePeer, slotIdx, queueIdx)) {
                return false;
            }
            auto* queueSubmission = runtime.queueSubmissions + queueIdx;
            if (UrmaQueueNeedsClosingNop(
                    stage, queueSubmission->remainingSqeCount != 0U, session.rt.urma.sessionEpoch)) {
                queueSubmission->payloadBbCount += kUrmaClosingNopBbCount;
                queueSubmission->finalizeOnly = 1U;
            }
        }
    }
    for (uint32_t queueIdx = 0U; queueIdx < submissionPlan.queueCount; ++queueIdx) {
        auto* queueSubmission = runtime.queueSubmissions + queueIdx;
        queueSubmission->requestedCqeCount =
            queueSubmission->finalizeOnly != 0U ? 1U : UrmaPayloadCqeCount(policy, queueSubmission->remainingSqeCount);
    }
    return true;
}

AICORE inline bool EnsureUrmaGatherQueueCapacity(
    const AsyncSession& session, __gm__ UrmaAivRuntimeHeader* header, uint32_t peer, uint32_t jettyIdx,
    __gm__ UrmaQueueStage* queueStage, __gm__ UrmaWQCtx* workQueue, __gm__ UrmaCqCtx* completionQueue,
    const UrmaQueueCapacityRequest& capacityRequest, AsyncEvent& published)
{
    if (HasUrmaQueueCapacity(workQueue, completionQueue, capacityRequest, session)) {
        return true;
    }
    if (completionQueue->cqConsumer == UrmaCqConsumer::ExternalPoller) {
        return EnsureUrmaRingRoomSlow(session, peer, jettyIdx, workQueue, completionQueue, capacityRequest);
    }
    return ValidateUrmaSessionAt(session, peer, jettyIdx) &&
           ReclaimUrmaStageRoom(
               session, header, peer, jettyIdx, queueStage, workQueue, completionQueue, capacityRequest, published);
}

AICORE inline bool ReserveUrmaGatherQueueResources(
    const AsyncSession& session, UrmaQueueRuntimeView& runtime, __gm__ UrmaGatherQueueSubmission* queueSubmission,
    AsyncEvent& published)
{
    __gm__ UrmaQueueStage* queueStage = runtime.queueStages + queueSubmission->stageIndex;
    const uint32_t peer = queueSubmission->peer;
    const uint32_t jettyIdx = queueSubmission->jettyIndex;
    auto* workQueue = GetWqContextAt(session, peer, jettyIdx);
    auto* completionQueue = GetCqContextAt(session, peer, jettyIdx);
    InitializeUrmaQueueStageOnWq(session, workQueue, peer, queueStage);
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    const uint32_t requiredBbCount = UrmaRequiredStageBb(policy, queueSubmission->payloadBbCount);
    const uint32_t requiredCqeCount = UrmaRequiredStageCqe(policy, queueSubmission->requestedCqeCount);
    if (requiredBbCount < queueSubmission->payloadBbCount || requiredBbCount > workQueue->depth) {
        return false;
    }
    UrmaQueueCapacityRequest capacityRequest{
        queueStage->nextBbSequence, queueStage->nextCqeSequence, requiredBbCount, requiredCqeCount};
    if (!EnsureUrmaGatherQueueCapacity(
            session, runtime.header, peer, jettyIdx, queueStage, workQueue, completionQueue, capacityRequest,
            published)) {
        return false;
    }

    queueSubmission->beginBbSequence = queueStage->nextBbSequence;
    queueSubmission->beginCqeSequence = queueStage->publishedCqeSequence;
    const uint32_t nextBbSequence = queueStage->nextBbSequence + queueSubmission->payloadBbCount;
    queueSubmission->endBbSequence = nextBbSequence;
    queueSubmission->endCqeSequence = queueStage->nextCqeSequence + queueSubmission->requestedCqeCount;
    return true;
}

// A batch Event must also cover queues that are published without receiving a new SQE.
AICORE inline bool AppendUrmaGatherCompletionQueues(
    const AsyncSession& session, UrmaQueueRuntimeView& runtime, UrmaGatherSubmissionPlan& submissionPlan,
    uint32_t peerScope)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const uint32_t qpCount = session.cfg.urma.qpCount;
    submissionPlan.completionQueueCount = submissionPlan.queueCount;
    if (!ShouldPublishUrmaBatch(session, submissionPlan.batchOperationCount)) {
        return true;
    }
    const uint32_t firstStageIdx = UrmaQueueStageIndex(info, peerScope, 0U, qpCount);
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        const uint32_t stageIdx = firstStageIdx + slotIdx;
        __gm__ UrmaQueueStage* stage = runtime.queueStages + stageIdx;
        AdoptUrmaQueueStage(session, stage);
        if (stage->nextBbSequence == stage->publishedBbSequence) {
            continue;
        }
        if (FindUrmaGatherQueueSubmission(runtime, submissionPlan, session.qpIdxBase + slotIdx) >= 0) {
            continue;
        }
        uint32_t stagePeer = 0U;
        uint32_t jettyIdx = 0U;
        if (submissionPlan.completionQueueCount >= info->gatherQueueStageCapacity || stageIdx > UINT16_MAX ||
            !ResolveUrmaStageQueue(session, info, stageIdx, stage, stagePeer, jettyIdx)) {
            return false;
        }
        UrmaGatherQueueSubmission completion{};
        completion.peer = stagePeer;
        completion.jettyIndex = static_cast<uint16_t>(jettyIdx);
        completion.stageIndex = static_cast<uint16_t>(stageIdx);
        completion.endBbSequence = stage->nextBbSequence;
        completion.beginCqeSequence =
            UrmaEventBeginCqe(stage->publishedCqeSequence, stage->nextCqeSequence, stage->unpublishedFinalTail != 0U);
        completion.endCqeSequence = stage->nextCqeSequence;
        StoreUrmaGatherQueueSubmission(runtime.queueSubmissions + submissionPlan.completionQueueCount++, completion);
    }
    return true;
}

AICORE inline bool ReserveUrmaGatherSubmissionResources(
    const AsyncSession& session, UrmaQueueRuntimeView& runtime, UrmaGatherSubmissionPlan& submissionPlan,
    uint32_t peerScope, AsyncEvent& published)
{
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const uint32_t qpCount = session.cfg.urma.qpCount;
    const uint32_t firstStage = UrmaQueueStageIndex(info, peerScope, 0U, qpCount);
    if (firstStage >= info->gatherQueueStageCapacity || qpCount > info->gatherQueueStageCapacity - firstStage) {
        return false;
    }
    for (uint32_t slot = 0U; slot < qpCount; ++slot) {
        AdoptUrmaQueueStage(session, runtime.queueStages + firstStage + slot);
    }
    if (submissionPlan.queueCount != 0U) {
        submissionPlan.batchOperationCount = NextUrmaBatchOperationCount(session, runtime, firstStage, qpCount);
        if (submissionPlan.batchOperationCount == 0U) {
            return false;
        }
    }
    if (!ValidateUrmaQueueTransition(session, info, runtime.queueStages, session.cfg.urma.cqePolicy, peerScope) ||
        !AppendUrmaGatherCompletionQueues(session, runtime, submissionPlan, peerScope) ||
        submissionPlan.completionQueueCount > kUrmaMaxJettiesPerCore) {
        return false;
    }

    for (uint32_t queueIndex = 0U; queueIndex < submissionPlan.queueCount; ++queueIndex) {
        __gm__ UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIndex;
        if (!ReserveUrmaGatherQueueResources(session, runtime, queueSubmission, published)) {
            return false;
        }
    }
    return true;
}

AICORE inline bool ValidateUrmaGatherPublishQueues(
    const AsyncSession& session, UrmaQueueRuntimeView& runtime, const UrmaGatherSubmissionPlan& submissionPlan)
{
    for (uint32_t queueIndex = 0U; queueIndex < submissionPlan.queueCount; ++queueIndex) {
        __gm__ const UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIndex;
        if (!ValidateUrmaSessionAt(session, queueSubmission->peer, queueSubmission->jettyIndex)) {
            return false;
        }
    }
    return true;
}

AICORE inline void InitializeUrmaGatherSqeFill(
    const AsyncSession& session, UrmaQueueRuntimeView& runtime, const UrmaGatherSubmissionPlan& submissionPlan,
    __gm__ UrmaInfo* info)
{
    for (uint32_t queueIndex = 0U; queueIndex < submissionPlan.queueCount; ++queueIndex) {
        __gm__ UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIndex;
        queueSubmission->nextBbSequence = queueSubmission->beginBbSequence;
        if (queueSubmission->finalizeOnly != 0U) {
            __gm__ UrmaWQCtx* workQueue = GetWqContextAt(session, queueSubmission->peer, queueSubmission->jettyIndex);
            __gm__ UrmaMemInfo* remoteMem = GetRemoteMemInfo(info, queueSubmission->peer, queueSubmission->jettyIndex);
            FillUrmaFinalNopStaged(
                session, workQueue, remoteMem, queueSubmission->beginBbSequence, queueSubmission->peer,
                queueSubmission->jettyIndex);
            queueSubmission->nextBbSequence = queueSubmission->endBbSequence;
        }
    }
}

AICORE inline __gm__ UrmaGatherQueueSubmission* FindUrmaGatherPayloadQueue(
    const AsyncSession& session, UrmaQueueRuntimeView& runtime, const UrmaGatherSubmissionPlan& plan, uint32_t ordinal)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    const uint32_t slot = (UrmaFastMod(session.rt.urma.nextWqeSeq, qpCount) + ordinal) % qpCount;
    const int32_t index = FindUrmaGatherQueueSubmission(runtime, plan, session.qpIdxBase + slot);
    if (index < 0) {
        return nullptr;
    }
    auto* queue = runtime.queueSubmissions + static_cast<uint32_t>(index);
    return queue->remainingSqeCount != 0U && queue->finalizeOnly == 0U ? queue : nullptr;
}

AICORE inline bool UrmaGatherSqesFilled(
    const UrmaQueueRuntimeView& runtime, const UrmaGatherSubmissionPlan& submissionPlan, uint32_t payloadSqeIndex)
{
    if (payloadSqeIndex != submissionPlan.payloadSqeCount) {
        return false;
    }
    for (uint32_t queueIdx = 0U; queueIdx < submissionPlan.queueCount; ++queueIdx) {
        const auto* queueSubmission = runtime.queueSubmissions + queueIdx;
        if (queueSubmission->remainingSqeCount != 0U ||
            queueSubmission->nextBbSequence != queueSubmission->endBbSequence) {
            return false;
        }
    }
    return true;
}

template <bool useSimt = false, typename Target, typename LocalList>
AICORE inline bool FillUrmaGatherSingleAddress(
    const Target& target, const LocalList& sources, const AsyncSession& session, UrmaQueueRuntimeView& runtime,
    const UrmaGatherSubmissionPlan& plan, UrmaGatherFirstSqe<Target::kMaxSges>& firstSqe)
{
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    InitializeUrmaGatherSqeFill(session, runtime, plan, info);
    auto* simtWave = reinterpret_cast<__ubuf__ UrmaGatherSimtWqe*>(session.tmpBufAddr);
    uint32_t waveSize = 0U;
    if constexpr (useSimt) {
        FlushUrmaStagedWqes(session);
        session.rt.urma.stagingPrefilledBbCount = 0U;
    }

    uint32_t segmentIdx = 0U;
    uint32_t segmentOffset = 0U;
    uint32_t sqeOrdinal = 0U;
    uint64_t destinationBytes = 0U;
    while (segmentIdx < target.segmentCount) {
        UrmaGatherSqeGroup group{};
        auto* queueSubmission = FindUrmaGatherPayloadQueue(session, runtime, plan, sqeOrdinal);
        if (queueSubmission == nullptr ||
            !NextScannedGatherGroup<Target>(
                sources, target.segmentCount, sqeOrdinal, segmentIdx, segmentOffset, group, firstSqe)) {
            return false;
        }
        const uint32_t flags = UrmaPayloadFlags(session.cfg.urma.cqePolicy, queueSubmission->remainingSqeCount == 1U);
        const uint32_t bbSeq = queueSubmission->nextBbSequence;
        if constexpr (useSimt) {
            StageUrmaGatherAddressWqe(
                simtWave[waveSize++], group, reinterpret_cast<uint64_t>(target.remote) + destinationBytes, bbSeq,
                queueSubmission->jettyIndex, flags, firstSqe.segAddrs, firstSqe.segLens);
            queueSubmission->nextBbSequence += UrmaGatherBbCount(group.segmentCount);
            if (waveSize == UrmaSimtWaveCapacity(session) || segmentIdx == target.segmentCount) {
                LaunchUrmaGatherAddressWave(simtWave, info, target.peer, waveSize, session.syncId);
            }
        } else {
            auto* wq = GetWqContextAt(session, target.peer, queueSubmission->jettyIndex);
            auto* remoteMem = GetRemoteMemInfo(info, target.peer, queueSubmission->jettyIndex);
            queueSubmission->nextBbSequence =
                bbSeq + WriteUrmaGatherSqe(
                            wq, remoteMem, target.remote + destinationBytes, firstSqe.segAddrs, firstSqe.segLens,
                            group.segmentCount, bbSeq, session, target.peer, queueSubmission->jettyIndex, flags);
        }
        --queueSubmission->remainingSqeCount;
        destinationBytes += group.byteCount;
        ++sqeOrdinal;
    }
    return UrmaGatherSqesFilled(runtime, plan, sqeOrdinal);
}

AICORE inline AsyncEvent MakeUrmaGatherEvent(
    const AsyncSession& session, const UrmaQueueRuntimeView& runtime, const UrmaGatherSubmissionPlan& plan,
    uint32_t peer)
{
    AsyncEvent event(0U, DmaEngine::URMA);
    if (plan.completionQueueCount == 0U) {
        return event;
    }
    if (session.cfg.urma.cqePolicy == UrmaCqePolicy::NoCqe) {
        // A successful submission with no CQE targets has a valid handle and no waitable records.
        event.handle = EncodeHandle(peer, kUrmaNonZeroHandleTarget);
        return event;
    }
    for (uint32_t queueIdx = 0U; queueIdx < plan.completionQueueCount; ++queueIdx) {
        __gm__ const auto* queueSubmission = runtime.queueSubmissions + queueIdx;
        const uint32_t slotIdx = queueSubmission->jettyIndex - session.qpIdxBase;
        if (slotIdx >= session.cfg.urma.qpCount) {
            return AsyncEvent::Failed(DmaEngine::URMA);
        }
        const bool lastOnly = (queueIdx < plan.queueCount) && (session.cfg.urma.cqePolicy == UrmaCqePolicy::Final);
        SetUrmaEventSlot(
            event, slotIdx, queueSubmission->endBbSequence,
            UrmaEventBeginCqe(queueSubmission->beginCqeSequence, queueSubmission->endCqeSequence, lastOnly),
            queueSubmission->endCqeSequence);
    }
    FinishUrmaEvent(event, session, peer);
    return event;
}

AICORE inline AsyncEvent CommitUrmaGatherSubmission(
    const AsyncSession& session, UrmaQueueRuntimeView& runtime, const UrmaGatherSubmissionPlan& submissionPlan,
    uint32_t peerScope)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const bool publish = ShouldPublishUrmaBatch(session, submissionPlan.batchOperationCount);
    if (publish && !ValidateUrmaGatherPublishQueues(session, runtime, submissionPlan)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }

    if (!publish) {
        FlushUrmaStagedWqes(session);
    }
    for (uint32_t queueIdx = 0U; queueIdx < submissionPlan.queueCount; ++queueIdx) {
        __gm__ UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIdx;
        __gm__ UrmaQueueStage* queueStage = runtime.queueStages + queueSubmission->stageIndex;
        auto* wq = publish ? GetWqContextAt(session, queueSubmission->peer, queueSubmission->jettyIndex) : nullptr;
        if (!CommitUrmaQueueStageOnWq(
                session, runtime.header, wq, queueStage, queueSubmission->peer, queueSubmission->endBbSequence,
                queueSubmission->endCqeSequence, publish)) {
            return AsyncEvent::Failed(DmaEngine::URMA);
        }
    }
    for (uint32_t queueIdx = submissionPlan.queueCount; queueIdx < submissionPlan.completionQueueCount; ++queueIdx) {
        const uint32_t stageIdx = runtime.queueSubmissions[queueIdx].stageIndex;
        auto* stage = runtime.queueStages + stageIdx;
        const bool wasPending = UrmaHasPublishedNoCqe(stage);
        if (!PublishUrmaQueueStage(session, info, stageIdx, stage, wasPending)) {
            return AsyncEvent::Failed(DmaEngine::URMA);
        }
    }
    if (submissionPlan.completionQueueCount != 0U) {
        const uint32_t firstStageIdx = UrmaQueueStageIndex(info, peerScope, 0U, session.cfg.urma.qpCount);
        runtime.queueStages[firstStageIdx].batchOperationCount = publish ? 0U : submissionPlan.batchOperationCount;
    }
    session.rt.urma.nextWqeSeq += submissionPlan.payloadSqeCount;
    return MakeUrmaGatherEvent(session, runtime, submissionPlan, peerScope);
}

// Reserve physical queues from a pre-validated payload scan before filling any SQE.
AICORE inline bool PrepareUrmaGatherFromScan(
    uint32_t peer, const UrmaGatherPayloadScan& scan, const AsyncSession& session, UrmaQueueRuntimeView& runtime,
    UrmaGatherSubmissionPlan& plan, AsyncEvent& published)
{
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const uint32_t qpCount = session.cfg.urma.qpCount;
    const uint32_t firstSlotIdx = UrmaFastMod(session.rt.urma.nextWqeSeq, qpCount);
    for (uint32_t step = 0U; step < qpCount; ++step) {
        const uint32_t slotIdx = firstSlotIdx + step >= qpCount ? firstSlotIdx + step - qpCount : firstSlotIdx + step;
        if (scan.slotSqeCount[slotIdx] == 0U) {
            continue;
        }
        uint32_t queueIdx = 0U;
        if (!FindOrAddUrmaGatherQueue(session, runtime, plan, peer, slotIdx, queueIdx)) {
            return false;
        }
        __gm__ UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIdx;
        queueSubmission->remainingSqeCount = scan.slotSqeCount[slotIdx];
        queueSubmission->payloadBbCount = scan.slotBbCount[slotIdx];
    }
    plan.payloadSqeCount = scan.totalSqeCount;
    return FinalizeUrmaGatherPlan(session, runtime, plan, info, peer) &&
           ReserveUrmaGatherSubmissionResources(session, runtime, plan, peer, published);
}

template <bool useSimt, typename Target, typename LocalList>
AICORE __attribute__((noinline)) AsyncEvent
SubmitUrmaOneAddressPlanned(const Target& target, const LocalList& sources, const AsyncSession& session)
{
    UrmaQueueRuntimeView runtime{};
    if (!GetUrmaQueueRuntime(session, runtime)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }

    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    UrmaGatherPayloadScan scan{};
    UrmaGatherFirstSqe<Target::kMaxSges> firstSqe{};
    if (!ScanUrmaGatherPayload<Target, false>(
            sources, target.segmentCount, session, info, target.peer, target.remote, scan, firstSqe) ||
        !ValidateUrmaGatherSlotDepths(session, target.peer, scan)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }

    AsyncEvent batchEvent{};
    const bool batchPrepared = session.submitMode == AsyncSubmitMode::IMMEDIATE ?
                                   PrepareUrmaBatchHandoff<true>(session, target.peer, &batchEvent) :
                                   PrepareUrmaBatchHandoff<false>(session, target.peer, nullptr);
    if (!batchPrepared) {
        PTO_ASSERT(false, "URMA single-address planned post: pending batch could not be prepared.");
        return FailUrmaEvent(batchEvent);
    }

    UrmaGatherSubmissionPlan plan{};
    if (!PrepareUrmaGatherFromScan(target.peer, scan, session, runtime, plan, batchEvent)) {
        PTO_ASSERT(false, "URMA single-address planned post: single-address reservation failed.");
        return FailUrmaEvent(batchEvent);
    }
    if (!FillUrmaGatherSingleAddress<useSimt>(target, sources, session, runtime, plan, firstSqe)) {
        PTO_ASSERT(false, "URMA single-address planned post: SQE fill failed.");
        return FailUrmaEvent(batchEvent);
    }
    const AsyncEvent event = CommitUrmaGatherSubmission(session, runtime, plan, target.peer);
    return session.cfg.urma.cqePolicy == UrmaCqePolicy::NoCqe ?
               event :
               MergeUrmaEvents(session, target.peer, batchEvent, event);
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_GATHER_PLAN_HPP
