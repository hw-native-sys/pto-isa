/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_GATHER_PROTOCOL_HPP
#define PTO_COMM_ASYNC_URMA_GATHER_PROTOCOL_HPP

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_gather_runtime.hpp"
#include "pto/comm/async/urma/urma_gather_completion.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

// Source segments, or a slice of a single segment, described by one SQE.
struct UrmaGatherSqeGroup {
    uint32_t firstSegmentIndex;
    uint32_t firstSegmentByteOffset;
    uint32_t segmentCount = 0U;
    uint64_t byteCount = 0U;
};

template <typename RemoteList, typename LocalList>
AICORE inline bool CollectUrmaGatherSqeGroup(
    const LocalList& sourceSegments, uint32_t endSegment, uint32_t& segmentIndex, uint32_t& segmentOffset,
    UrmaGatherSqeGroup& group, bool validateLocalAddress = false)
{
    while (segmentIndex < endSegment && group.segmentCount < RemoteList::kMaxSges) {
        const uint64_t segmentBytes = sourceSegments.GetLengthBytes(segmentIndex);
        if (segmentOffset >= segmentBytes) {
            return false;
        }
        const uint64_t remaining = segmentBytes - segmentOffset;
        if (group.segmentCount != 0U && remaining > kUrmaMaxWqeTransferBytes - group.byteCount) {
            break;
        }
        if (validateLocalAddress && segmentOffset == 0U &&
            !UrmaLocalSegmentValid(
                reinterpret_cast<uint64_t>(sourceSegments.GetLocalAddress(segmentIndex)), segmentBytes)) {
            return false;
        }

        // Keep chunks of an oversized descriptor in single-SGE WQEs.
        ++group.segmentCount;
        if (remaining > kUrmaMaxWqeTransferBytes) {
            group.byteCount = kUrmaMaxWqeTransferBytes;
            segmentOffset += static_cast<uint32_t>(kUrmaMaxWqeTransferBytes);
            break;
        }
        group.byteCount += remaining;
        ++segmentIndex;
        segmentOffset = 0U;
        if (group.firstSegmentByteOffset != 0U) {
            break;
        }
    }
    return group.segmentCount != 0U;
}

AICORE inline void InitializeUrmaGatherQueueStage(
    const AsyncSession& session, __gm__ UrmaGatherQueueSubmission* queueSubmission,
    __gm__ UrmaGatherQueueStage* queueStage)
{
    if (queueStage->initialized != 0U) {
        if (queueStage->state == UrmaGatherQueueState::Clean &&
            queueStage->nextBbSequence == queueStage->publishedBbSequence) {
            __gm__ UrmaWQCtx* workQueue = GetWqContextAt(session, queueSubmission->peer, queueSubmission->jettyIndex);
            const uint32_t bbSequence = ld_dev(reinterpret_cast<__gm__ uint32_t*>(workQueue->headAddr), 0);
            queueStage->publishedBbSequence = bbSequence;
            queueStage->nextBbSequence = bbSequence;
            queueStage->publishedCqeSequence = workQueue->submittedWqeCount;
            queueStage->nextCqeSequence = workQueue->submittedWqeCount;
        }
        return;
    }
    __gm__ UrmaWQCtx* workQueue = GetWqContextAt(session, queueSubmission->peer, queueSubmission->jettyIndex);
    const uint32_t bbSequence = ld_dev(reinterpret_cast<__gm__ uint32_t*>(workQueue->headAddr), 0);
    queueStage->publishedBbSequence = bbSequence;
    queueStage->nextBbSequence = bbSequence;
    queueStage->publishedCqeSequence = workQueue->submittedWqeCount;
    queueStage->nextCqeSequence = workQueue->submittedWqeCount;
    queueStage->lastPeer = queueSubmission->peer;
    queueStage->state = UrmaGatherQueueState::Clean;
    queueStage->initialized = 1U;
}

AICORE inline bool RecoverUrmaNoCqeQueue(
    const AsyncSession& session, __gm__ UrmaGatherQueueStage* queueStage, uint32_t peer, uint32_t jettyIndex)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    __gm__ UrmaWQCtx* workQueue = GetWqContextAt(session, peer, jettyIndex);
    __gm__ UrmaCqCtx* completionQueue = GetCqContextAt(session, peer, jettyIndex);
    const UrmaQueueCapacityRequest recoveryRequest{queueStage->nextBbSequence, queueStage->nextCqeSequence, 1U, 1U};
    if (!HasUrmaQueueCapacity(workQueue, completionQueue, recoveryRequest)) {
        return false;
    }

    constexpr uint32_t kWordsPerBb = 8U;
    const uint32_t bbSequence = queueStage->nextBbSequence;
    __gm__ uint64_t* sqWords = reinterpret_cast<__gm__ uint64_t*>(workQueue->bufAddr);
    for (uint32_t word = 0U; word < kWordsPerBb; ++word) {
        sqWords[(bbSequence * kWordsPerBb + word) & (workQueue->depth * kWordsPerBb - 1U)] = 0U;
    }
    __gm__ uint8_t* firstBb = reinterpret_cast<__gm__ uint8_t*>(
        workQueue->bufAddr + static_cast<uint64_t>(bbSequence & (workQueue->depth - 1U)) * 64U);
    __gm__ UrmaMemInfo* remoteMem = GetRemoteMemInfo(info, peer, jettyIndex);
    FillSqeCtx(
        reinterpret_cast<__gm__ UrmaSqeCtx*>(firstBb), remoteMem, nullptr, UrmaOpcode::NOP, bbSequence,
        workQueue->depth);
    __gm__ UrmaSqeCtx* header = reinterpret_cast<__gm__ UrmaSqeCtx*>(firstBb);
    header->flag = kUrmaGatherFinalFlags;
    header->sgeNum = 0U;
    DcciCachelines(firstBb, 64U);

    const uint32_t targetBbSequence = bbSequence + 1U;
    const uint32_t targetCqeSequence = queueStage->nextCqeSequence + 1U;
    CommitPostedWqes(workQueue, targetBbSequence, targetCqeSequence);
    bool completed = false;
    if (!UrmaPollCqAt(session, peer, jettyIndex, targetBbSequence, targetCqeSequence, true, completed) || !completed) {
        return false;
    }
    queueStage->publishedBbSequence = targetBbSequence;
    queueStage->nextBbSequence = targetBbSequence;
    queueStage->publishedCqeSequence = targetCqeSequence;
    queueStage->nextCqeSequence = targetCqeSequence;
    queueStage->stagedOperationCount = 0U;
    queueStage->state = UrmaGatherQueueState::Clean;
    DcciCachelines(reinterpret_cast<__gm__ uint8_t*>(queueStage), sizeof(*queueStage));
    return true;
}

AICORE inline bool EnsureUrmaGatherQueueCapacity(
    const AsyncSession& session, __gm__ UrmaGatherQueueSubmission* queueSubmission,
    __gm__ UrmaGatherQueueStage* queueStage, __gm__ UrmaWQCtx* workQueue, __gm__ UrmaCqCtx* completionQueue,
    UrmaQueueCapacityRequest& capacityRequest)
{
    if (!HasUrmaQueueCapacity(workQueue, completionQueue, capacityRequest)) {
        if (queueStage->state == UrmaGatherQueueState::OpenNoCqePrefix) {
            if (!RecoverUrmaNoCqeQueue(session, queueStage, queueSubmission->peer, queueSubmission->jettyIndex)) {
                return false;
            }
        } else {
            if (queueStage->nextBbSequence != queueStage->publishedBbSequence) {
                CommitPostedWqes(workQueue, queueStage->nextBbSequence, queueStage->nextCqeSequence);
                queueStage->publishedBbSequence = queueStage->nextBbSequence;
                queueStage->publishedCqeSequence = queueStage->nextCqeSequence;
                queueStage->stagedOperationCount = 0U;
            }
            bool completed = false;
            const uint32_t completedCqe = ld_dev(reinterpret_cast<__gm__ uint32_t*>(completionQueue->tailAddr), 0);
            if (!SequenceReached(completedCqe, queueStage->publishedCqeSequence) &&
                (!UrmaPollCqAt(
                     session, queueSubmission->peer, queueSubmission->jettyIndex, queueStage->publishedBbSequence,
                     queueStage->publishedCqeSequence, true, completed) ||
                 !completed)) {
                return false;
            }
        }
        // Make the retired SQ and CQ tails visible before checking capacity again.
        dsb(DSB_DDR);
        capacityRequest.bbProducerSequence = queueStage->nextBbSequence;
        capacityRequest.cqeProducerSequence = queueStage->nextCqeSequence;
        if (!HasUrmaQueueCapacity(workQueue, completionQueue, capacityRequest)) {
            return false;
        }
    }
    return true;
}

AICORE inline bool ReserveUrmaGatherQueueResources(
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, __gm__ UrmaGatherQueueSubmission* queueSubmission)
{
    __gm__ UrmaGatherQueueStage* queueStage = runtime.queueStages + queueSubmission->stageIndex;
    InitializeUrmaGatherQueueStage(session, queueSubmission, queueStage);
    if (queueStage->stagedOperationCount == UINT32_MAX) {
        return false;
    }
    __gm__ UrmaWQCtx* workQueue = GetWqContextAt(session, queueSubmission->peer, queueSubmission->jettyIndex);
    __gm__ UrmaCqCtx* completionQueue = GetCqContextAt(session, queueSubmission->peer, queueSubmission->jettyIndex);
    uint32_t requiredBbCount = queueSubmission->payloadBbCount;
    uint32_t requiredCqeCount = queueSubmission->requestedCqeCount;
    if (session.cfg.urma.cqePolicy == UrmaCqePolicy::NoCqe) {
        requiredBbCount += 1U;
        requiredCqeCount = 1U;
    }
    if (queueSubmission->payloadBbCount > workQueue->depth - 1U) {
        return false;
    }
    UrmaQueueCapacityRequest capacityRequest{
        queueStage->nextBbSequence, queueStage->nextCqeSequence, requiredBbCount, requiredCqeCount};
    if (!EnsureUrmaGatherQueueCapacity(
            session, queueSubmission, queueStage, workQueue, completionQueue, capacityRequest)) {
        return false;
    }

    queueSubmission->beginBbSequence = queueStage->nextBbSequence;
    queueSubmission->beginCqeSequence = queueStage->nextCqeSequence;
    const uint32_t nextBbSequence = queueStage->nextBbSequence + queueSubmission->payloadBbCount;
    queueSubmission->endBbSequence = nextBbSequence;
    queueSubmission->endCqeSequence = queueStage->nextCqeSequence + queueSubmission->requestedCqeCount;
    queueStage->lastPeer = queueSubmission->peer;
    return true;
}

AICORE inline bool UrmaGatherPlanContainsPeer(
    UrmaGatherRuntimeView& runtime, const UrmaGatherSubmissionPlan& submissionPlan, uint32_t peer)
{
    for (uint32_t queueIndex = 0U; queueIndex < submissionPlan.queueCount; ++queueIndex) {
        if ((runtime.queueSubmissions + queueIndex)->peer == peer) {
            return true;
        }
    }
    return false;
}

AICORE inline uint32_t NextUrmaPeerBatchOperationCount(
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, uint32_t peer)
{
    const uint32_t firstStage = peer * session.cfg.urma.qpCount;
    if (firstStage >= runtime.header->queueStageCapacity ||
        session.cfg.urma.qpCount > runtime.header->queueStageCapacity - firstStage) {
        return 0U;
    }
    for (uint32_t slot = 0U; slot < session.cfg.urma.qpCount; ++slot) {
        __gm__ const auto* stage = runtime.queueStages + firstStage + slot;
        if (stage->initialized != 0U && stage->nextBbSequence != stage->publishedBbSequence) {
            return runtime.queueStages[firstStage].peerStagedOperationCount + 1U;
        }
    }
    return 1U;
}

AICORE inline bool ShouldPublishUrmaPeerBatch(const AsyncSession& session, const UrmaGatherSubmissionPlan& plan)
{
    return plan.peerBatchOperationCount != 0U &&
           (session.submitMode == AsyncSubmitMode::IMMEDIATE ||
            session.submitMode == AsyncSubmitMode::DEFER_AND_SUBMIT ||
            (session.submitMode == AsyncSubmitMode::DEFER && plan.peerBatchOperationCount >= session.batchSize));
}

AICORE inline bool ShouldPublishUrmaGatherQueue(
    const AsyncSession& session, const UrmaGatherSubmissionPlan& plan, uint32_t stagedOperationCount)
{
    if (plan.peerBatchOperationCount != 0U) {
        return ShouldPublishUrmaPeerBatch(session, plan);
    }
    return session.submitMode == AsyncSubmitMode::IMMEDIATE ||
           session.submitMode == AsyncSubmitMode::DEFER_AND_SUBMIT ||
           (session.submitMode == AsyncSubmitMode::DEFER && stagedOperationCount >= session.batchSize);
}

// A batch Event must also cover queues that are published without receiving a new SQE.
AICORE inline bool AppendUrmaGatherCompletionQueues(
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, UrmaGatherSubmissionPlan& submissionPlan,
    uint32_t peerScope)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const bool sharedPool = info->layout == UrmaLayout::SHARED_POOL;
    const uint32_t qpCount = session.cfg.urma.qpCount;
    submissionPlan.completionQueueCount = submissionPlan.queueCount;
    if (session.submitMode != AsyncSubmitMode::DEFER_AND_SUBMIT &&
        !ShouldPublishUrmaPeerBatch(session, submissionPlan)) {
        return true;
    }
    for (uint32_t stageIndex = 0U; stageIndex < info->gatherQueueStageCapacity; ++stageIndex) {
        __gm__ UrmaGatherQueueStage* stage = runtime.queueStages + stageIndex;
        if (stage->initialized == 0U || stage->nextBbSequence == stage->publishedBbSequence ||
            !UrmaGatherStageInPeerScope(session, info, stageIndex, peerScope)) {
            continue;
        }
        const uint32_t peer = sharedPool ? stage->lastPeer : stageIndex / qpCount;
        if (!sharedPool && peerScope == kUrmaAllPeers && !UrmaGatherPlanContainsPeer(runtime, submissionPlan, peer)) {
            continue;
        }
        const uint32_t queueSlot = sharedPool ? stageIndex : stageIndex % qpCount;
        if (FindUrmaGatherQueueSubmission(session, runtime, submissionPlan, peer, queueSlot) >= 0) {
            continue;
        }
        uint32_t stagePeer = 0U;
        uint32_t jettyIndex = 0U;
        if (submissionPlan.completionQueueCount >= info->gatherQueueStageCapacity || stageIndex > UINT16_MAX ||
            !ResolveUrmaGatherStageQueue(session, info, stageIndex, stage, stagePeer, jettyIndex)) {
            return false;
        }
        UrmaGatherQueueSubmission completion{};
        completion.peer = stagePeer;
        completion.jettyIndex = static_cast<uint16_t>(jettyIndex);
        completion.stageIndex = static_cast<uint16_t>(stageIndex);
        completion.endBbSequence = stage->nextBbSequence;
        completion.beginCqeSequence = stage->publishedCqeSequence;
        completion.endCqeSequence = stage->nextCqeSequence;
        StoreUrmaGatherQueueSubmission(runtime.queueSubmissions + submissionPlan.completionQueueCount++, completion);
    }
    return true;
}

AICORE inline bool ReserveUrmaGatherSubmissionResources(
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, UrmaGatherSubmissionPlan& submissionPlan,
    uint32_t peerScope)
{
    __gm__ const auto* info = reinterpret_cast<__gm__ const UrmaInfo*>(session.contextGm);
    if (peerScope != kUrmaAllPeers && info->layout == UrmaLayout::PER_PEER && submissionPlan.queueCount != 0U) {
        submissionPlan.peerBatchOperationCount = NextUrmaPeerBatchOperationCount(session, runtime, peerScope);
        if (submissionPlan.peerBatchOperationCount == 0U) {
            return false;
        }
    }
    if (!AppendUrmaGatherCompletionQueues(session, runtime, submissionPlan, peerScope) ||
        (peerScope != kUrmaAllPeers && submissionPlan.completionQueueCount > kUrmaMaxJettiesPerCore)) {
        return false;
    }
    __gm__ UrmaGatherCompletionSlotHeader* completionSlot = nullptr;
    if (peerScope == kUrmaAllPeers && submissionPlan.completionQueueCount > 1U &&
        session.cfg.urma.cqePolicy != UrmaCqePolicy::NoCqe) {
        uint32_t generation = 0U;
        completionSlot = AllocateUrmaGatherSlot(
            runtime, submissionPlan.completionQueueCount, session.cfg.urma.cqePolicy, generation);
        if (completionSlot == nullptr) {
            return false;
        }
        submissionPlan.completionSlotAddress = reinterpret_cast<uint64_t>(completionSlot);
        submissionPlan.completionSlotGeneration = generation;
    }
    if (!ValidateUrmaSubmissionTransition(session, UrmaBatchKind::Gather, session.cfg.urma.cqePolicy, peerScope)) {
        AbortUrmaGatherSlot(completionSlot);
        return false;
    }

    for (uint32_t queueIndex = 0U; queueIndex < submissionPlan.queueCount; ++queueIndex) {
        __gm__ UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIndex;
        if (!ReserveUrmaGatherQueueResources(session, runtime, queueSubmission)) {
            AbortUrmaGatherSlot(completionSlot);
            return false;
        }
    }
    return true;
}

// Closes a queue that carries an unfinished NoCqe prefix but no payload in this
// submission. The final NOP occupies one WQEBB and requests a CQE.
AICORE inline void FillUrmaGatherFinalNop(
    __gm__ UrmaWQCtx* workQueue, __gm__ UrmaMemInfo* remoteMem, uint32_t bbSequence)
{
    constexpr uint32_t kWordsPerBb = 8U;
    __gm__ uint64_t* sqWords = reinterpret_cast<__gm__ uint64_t*>(workQueue->bufAddr);
    for (uint32_t word = 0U; word < kWordsPerBb; ++word) {
        sqWords[(bbSequence * kWordsPerBb + word) & (workQueue->depth * kWordsPerBb - 1U)] = 0U;
    }
    __gm__ uint8_t* firstBb = reinterpret_cast<__gm__ uint8_t*>(
        workQueue->bufAddr + static_cast<uint64_t>(bbSequence & (workQueue->depth - 1U)) * 64U);
    FillSqeCtx(
        reinterpret_cast<__gm__ UrmaSqeCtx*>(firstBb), remoteMem, nullptr, UrmaOpcode::NOP, bbSequence,
        workQueue->depth);
    __gm__ UrmaSqeCtx* header = reinterpret_cast<__gm__ UrmaSqeCtx*>(firstBb);
    header->flag = kUrmaGatherFinalFlags;
    header->sgeNum = 0U;
    DcciCachelines(firstBb, 64U);
}

template <UrmaOpcode opcode = UrmaOpcode::WRITE, typename LocalList>
AICORE inline void WriteUrmaGatherSqe(
    __gm__ UrmaWQCtx* workQueue, __gm__ UrmaMemInfo* remoteMem, __gm__ uint8_t* remoteAddress,
    const UrmaGatherSqeGroup& group, uint32_t bbSequence, uint32_t flags, const LocalList& sourceSegments)
{
    constexpr uint32_t kWordsPerBb = 8U;
    const uint32_t bbCount = (kUrmaSqeSizeBytes + group.segmentCount * kUrmaSgeSizeBytes + 63U) / 64U;
    const uint32_t ringWordCount = workQueue->depth * kWordsPerBb;
    __gm__ uint64_t* sqWords = reinterpret_cast<__gm__ uint64_t*>(workQueue->bufAddr);
    for (uint32_t word = 0U; word < bbCount * kWordsPerBb; ++word) {
        sqWords[(bbSequence * kWordsPerBb + word) & (ringWordCount - 1U)] = 0U;
    }
    __gm__ uint8_t* firstBb = reinterpret_cast<__gm__ uint8_t*>(
        workQueue->bufAddr + static_cast<uint64_t>(bbSequence & (workQueue->depth - 1U)) * 64U);
    FillSqeCtx(
        reinterpret_cast<__gm__ UrmaSqeCtx*>(firstBb), remoteMem, remoteAddress, opcode, bbSequence, workQueue->depth);
    __gm__ UrmaSqeCtx* header = reinterpret_cast<__gm__ UrmaSqeCtx*>(firstBb);
    header->flag = flags;
    header->sgeNum = group.segmentCount;
    for (uint32_t segment = 0U; segment < group.segmentCount; ++segment) {
        const uint32_t sourceSegmentIndex = group.firstSegmentIndex + segment;
        const uint64_t length =
            group.segmentCount == 1U ? group.byteCount : sourceSegments.GetLengthBytes(sourceSegmentIndex);
        const uint64_t lengthAndToken =
            (static_cast<uint64_t>(remoteMem->localTokenId) << 32U) | static_cast<uint32_t>(length);
        const uint32_t firstWord = 6U + 2U * segment;
        sqWords[(bbSequence * kWordsPerBb + firstWord) & (ringWordCount - 1U)] = lengthAndToken;
        sqWords[(bbSequence * kWordsPerBb + firstWord + 1U) & (ringWordCount - 1U)] =
            reinterpret_cast<uint64_t>(sourceSegments.GetLocalAddress(sourceSegmentIndex)) +
            group.firstSegmentByteOffset;
    }
    for (uint32_t bb = 0U; bb < bbCount; ++bb) {
        __gm__ uint8_t* bbAddress = reinterpret_cast<__gm__ uint8_t*>(
            workQueue->bufAddr + static_cast<uint64_t>((bbSequence + bb) & (workQueue->depth - 1U)) * 64U);
        DcciCachelines(bbAddress, 64U);
    }
}

AICORE inline void InitializeUrmaGatherSqeFill(
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, const UrmaGatherSubmissionPlan& submissionPlan,
    __gm__ UrmaInfo* info)
{
    for (uint32_t queueIndex = 0U; queueIndex < submissionPlan.queueCount; ++queueIndex) {
        __gm__ UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIndex;
        queueSubmission->nextBbSequence = queueSubmission->beginBbSequence;
        if (queueSubmission->finalizeOnly != 0U) {
            __gm__ UrmaWQCtx* workQueue = GetWqContextAt(session, queueSubmission->peer, queueSubmission->jettyIndex);
            __gm__ UrmaMemInfo* remoteMem = GetRemoteMemInfo(info, queueSubmission->peer, queueSubmission->jettyIndex);
            FillUrmaGatherFinalNop(workQueue, remoteMem, queueSubmission->beginBbSequence);
            queueSubmission->nextBbSequence = queueSubmission->endBbSequence;
        }
    }
}

AICORE inline bool PublishUrmaGatherStage(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t stageIndex, __gm__ UrmaGatherQueueStage* queueStage)
{
    if (queueStage->nextBbSequence == queueStage->publishedBbSequence) {
        return true;
    }
    uint32_t peer = 0U;
    uint32_t jettyIndex = 0U;
    if (!ResolveUrmaGatherStageQueue(session, info, stageIndex, queueStage, peer, jettyIndex)) {
        return false;
    }
    __gm__ UrmaWQCtx* workQueue = GetWqContextAt(session, peer, jettyIndex);
    CommitPostedWqes(workQueue, queueStage->nextBbSequence, queueStage->nextCqeSequence);
    queueStage->publishedBbSequence = queueStage->nextBbSequence;
    queueStage->publishedCqeSequence = queueStage->nextCqeSequence;
    queueStage->stagedOperationCount = 0U;
    if (queueStage->state == UrmaGatherQueueState::FinalQueued) {
        queueStage->state = UrmaGatherQueueState::Clean;
    }
    DcciCachelines(reinterpret_cast<__gm__ uint8_t*>(queueStage), sizeof(*queueStage));
    return true;
}

AICORE inline bool ValidateUrmaGatherPublishQueues(
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, const UrmaGatherSubmissionPlan& submissionPlan,
    __gm__ UrmaInfo* info)
{
    for (uint32_t queueIndex = 0U; queueIndex < submissionPlan.queueCount; ++queueIndex) {
        __gm__ const UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIndex;
        __gm__ UrmaGatherQueueStage* queueStage = runtime.queueStages + queueSubmission->stageIndex;
        if (ShouldPublishUrmaGatherQueue(session, submissionPlan, queueStage->stagedOperationCount + 1U)) {
            uint32_t peer = 0U;
            uint32_t jettyIndex = 0U;
            if (!ResolveUrmaGatherStageQueue(
                    session, info, queueSubmission->stageIndex, queueStage, peer, jettyIndex)) {
                return false;
            }
        }
    }
    return true;
}

AICORE inline AsyncEvent CommitUrmaGatherSubmission(
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, const UrmaGatherSubmissionPlan& submissionPlan,
    uint32_t peerScope)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    __gm__ auto* completionSlot =
        reinterpret_cast<__gm__ UrmaGatherCompletionSlotHeader*>(submissionPlan.completionSlotAddress);
    if (!ValidateUrmaGatherPublishQueues(session, runtime, submissionPlan, info)) {
        AbortUrmaGatherSlot(completionSlot);
        return AsyncEvent::Failed(DmaEngine::URMA);
    }

    dsb(DSB_DDR);
    for (uint32_t queueIndex = 0U; queueIndex < submissionPlan.queueCount; ++queueIndex) {
        __gm__ UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIndex;
        __gm__ UrmaGatherQueueStage* queueStage = runtime.queueStages + queueSubmission->stageIndex;
        queueStage->nextBbSequence = queueSubmission->endBbSequence;
        queueStage->nextCqeSequence = queueSubmission->endCqeSequence;
        queueStage->stagedOperationCount += 1U;
        if (session.cfg.urma.cqePolicy == UrmaCqePolicy::NoCqe) {
            queueStage->state = UrmaGatherQueueState::OpenNoCqePrefix;
        } else if (session.cfg.urma.cqePolicy == UrmaCqePolicy::Final) {
            queueStage->state = UrmaGatherQueueState::FinalQueued;
        } else {
            queueStage->state = UrmaGatherQueueState::Clean;
        }
        if (ShouldPublishUrmaGatherQueue(session, submissionPlan, queueStage->stagedOperationCount) &&
            !PublishUrmaGatherStage(session, info, queueSubmission->stageIndex, queueStage)) {
            AbortUrmaGatherSlot(completionSlot);
            return AsyncEvent::Failed(DmaEngine::URMA);
        }
    }
    for (uint32_t queueIndex = submissionPlan.queueCount; queueIndex < submissionPlan.completionQueueCount;
         ++queueIndex) {
        const uint32_t stageIndex = runtime.queueSubmissions[queueIndex].stageIndex;
        if (!PublishUrmaGatherStage(session, info, stageIndex, runtime.queueStages + stageIndex)) {
            AbortUrmaGatherSlot(completionSlot);
            return AsyncEvent::Failed(DmaEngine::URMA);
        }
    }
    if (info->layout == UrmaLayout::PER_PEER && peerScope != kUrmaAllPeers &&
        submissionPlan.completionQueueCount != 0U) {
        __gm__ auto* firstStage = runtime.queueStages + peerScope * session.cfg.urma.qpCount;
        const bool submitted = session.submitMode == AsyncSubmitMode::DEFER_AND_SUBMIT ||
                               ShouldPublishUrmaPeerBatch(session, submissionPlan);
        firstStage->peerStagedOperationCount = submitted ? 0U : submissionPlan.peerBatchOperationCount;
    }
    session.rt.urma.nextWqeSeq += submissionPlan.payloadSqeCount;
    RefreshUrmaBatchKind(session);
    return MakeUrmaGatherEvent(session, runtime, submissionPlan, peerScope);
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif
#endif
