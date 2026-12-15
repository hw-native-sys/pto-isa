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

namespace pto {
namespace comm {
namespace urma {
namespace detail {

constexpr int32_t kUrmaGatherQueueNotFound = -1;

AICORE inline uint32_t WriteUrmaGatherSqeWithTemplate(
    __gm__ UrmaWQCtx* workQueue, const UrmaSqeTemplate& sqeTemplate, __gm__ uint8_t* remoteAddress,
    const uint64_t* segAddrs, const uint32_t* segLens, uint32_t segmentCount, uint32_t bbSequence,
    const AsyncSession& session, uint32_t flags = kUrmaSqeFlagCqe)
{
    const uint32_t bbCount = UrmaGatherBbCount(segmentCount);
    const uint32_t sqeWordCount = kUrmaSqeWordCount + kUrmaSgeWordCount * segmentCount;
    const uint32_t slotIdx = bbSequence & (workQueue->depth - 1U);

    __ubuf__ uint64_t* ubRunWords = detail::AcquireUrmaStagingRun(
        session, workQueue->bufAddr, workQueue->depth, kUrmaBbSizeBytes, bbSequence, bbCount);
    if (ubRunWords != nullptr) {
        session.rt.urma.stagingPrefilledBbCount = 0U;
        WriteUrmaSqeWords(
            ubRunWords, sqeTemplate, slotIdx, flags, PTO_URMA_SQE_OWNER(bbSequence, workQueue->depth),
            static_cast<uint32_t>(UrmaOpcode::WRITE), reinterpret_cast<uint64_t>(remoteAddress));
        for (uint32_t segIdx = 0U; segIdx < segmentCount; ++segIdx) {
            __ubuf__ uint64_t* sgeWords = ubRunWords + kUrmaSqeWordCount + kUrmaSgeWordCount * segIdx;
            sgeWords[0] = PTO_URMA_SGE_WORD0(segLens[segIdx], sqeTemplate.localTokenId);
            sgeWords[1] = segAddrs[segIdx];
        }
        for (uint32_t wordIdx = sqeWordCount; wordIdx < bbCount * kUrmaWordsPerBb; ++wordIdx) {
            ubRunWords[wordIdx] = 0U;
        }
        return bbCount;
    }

    const uint32_t ringWordCount = workQueue->depth * kUrmaWordsPerBb;
    __gm__ uint64_t* sqWords = reinterpret_cast<__gm__ uint64_t*>(workQueue->bufAddr);
    const uint32_t baseWord = bbSequence * kUrmaWordsPerBb;
    __gm__ uint8_t* firstBb =
        reinterpret_cast<__gm__ uint8_t*>(workQueue->bufAddr + static_cast<uint64_t>(slotIdx) * kUrmaBbSizeBytes);
    WriteUrmaSqeWords(
        reinterpret_cast<__gm__ uint64_t*>(firstBb), sqeTemplate, slotIdx, flags,
        PTO_URMA_SQE_OWNER(bbSequence, workQueue->depth), static_cast<uint32_t>(UrmaOpcode::WRITE),
        reinterpret_cast<uint64_t>(remoteAddress));
    for (uint32_t segIdx = 0U; segIdx < segmentCount; ++segIdx) {
        const uint32_t firstWord = kUrmaSqeWordCount + kUrmaSgeWordCount * segIdx;
        sqWords[(baseWord + firstWord) & (ringWordCount - 1U)] =
            PTO_URMA_SGE_WORD0(segLens[segIdx], sqeTemplate.localTokenId);
        sqWords[(baseWord + firstWord + 1U) & (ringWordCount - 1U)] = segAddrs[segIdx];
    }
    for (uint32_t wordIdx = sqeWordCount; wordIdx < bbCount * kUrmaWordsPerBb; ++wordIdx) {
        sqWords[(baseWord + wordIdx) & (ringWordCount - 1U)] = 0U;
    }
    for (uint32_t bbIdx = 0U; bbIdx < bbCount; ++bbIdx) {
        __gm__ uint8_t* bbAddress = reinterpret_cast<__gm__ uint8_t*>(
            workQueue->bufAddr +
            static_cast<uint64_t>((bbSequence + bbIdx) & (workQueue->depth - 1U)) * kUrmaBbSizeBytes);
        DcciCachelines(bbAddress, kUrmaBbSizeBytes);
    }
    session.rt.urma.scalarSqPending = 1U;
    return bbCount;
}

AICORE inline uint32_t WriteUrmaGatherSqe(
    __gm__ UrmaWQCtx* workQueue, __gm__ UrmaMemInfo* remoteMem, __gm__ uint8_t* remoteAddress, const uint64_t* segAddrs,
    const uint32_t* segLens, uint32_t segmentCount, uint32_t bbSequence, const AsyncSession& session, uint32_t peer,
    uint32_t jettyIdx, uint32_t flags = kUrmaSqeFlagCqe)
{
    if (session.cfg.urma.qpCount == 1U) {
        return WriteUrmaGatherSqeWithTemplate(
            workQueue,
            UrmaSqeTemplateWithSgeCount(ResolveUrmaSqeTemplate(session, remoteMem, peer, jettyIdx), segmentCount),
            remoteAddress, segAddrs, segLens, segmentCount, bbSequence, session, flags);
    }
    UrmaSqeTemplate sqeTemplate{};
    BuildUrmaSqeTemplate(remoteMem, segmentCount, sqeTemplate);
    return WriteUrmaGatherSqeWithTemplate(
        workQueue, sqeTemplate, remoteAddress, segAddrs, segLens, segmentCount, bbSequence, session, flags);
}

AICORE inline void StoreUrmaGatherQueueSubmission(
    __gm__ UrmaGatherQueueSubmission* destination, const UrmaGatherQueueSubmission& source)
{
    destination->peer = source.peer;
    destination->jettyIndex = source.jettyIndex;
    destination->stageIndex = source.stageIndex;
    destination->nextBbSequence = source.nextBbSequence;
    destination->remainingSqeCount = source.remainingSqeCount;
    destination->payloadBbCount = source.payloadBbCount;
    destination->requestedCqeCount = source.requestedCqeCount;
    destination->beginBbSequence = source.beginBbSequence;
    destination->endBbSequence = source.endBbSequence;
    destination->beginCqeSequence = source.beginCqeSequence;
    destination->endCqeSequence = source.endCqeSequence;
    destination->finalizeOnly = source.finalizeOnly;
}

// All slots in a single-address plan belong to the same physical queue group.
AICORE inline int32_t FindUrmaGatherQueueSubmission(
    const UrmaQueueRuntimeView& runtime, const UrmaGatherSubmissionPlan& plan, uint32_t jettyIdx)
{
    for (uint32_t queueIdx = 0U; queueIdx < plan.queueCount; ++queueIdx) {
        if (runtime.queueSubmissions[queueIdx].jettyIndex == jettyIdx) {
            return static_cast<int32_t>(queueIdx);
        }
    }
    return kUrmaGatherQueueNotFound;
}

AICORE inline bool FindOrAddUrmaGatherQueue(
    const AsyncSession& session, UrmaQueueRuntimeView& runtime, UrmaGatherSubmissionPlan& submissionPlan, uint32_t peer,
    uint32_t slotIdx, uint32_t& queueSubmissionIdx)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const uint32_t jettyIdx = session.qpIdxBase + slotIdx;
    const int32_t existingIdx = FindUrmaGatherQueueSubmission(runtime, submissionPlan, jettyIdx);
    if (existingIdx >= 0) {
        queueSubmissionIdx = static_cast<uint32_t>(existingIdx);
        return true;
    }
    if (submissionPlan.queueCount >= info->gatherQueueStageCapacity) {
        return false;
    }
    const uint32_t stageIdx = UrmaQueueStageIndex(info, peer, slotIdx, session.cfg.urma.qpCount);
    if (stageIdx >= info->gatherQueueStageCapacity || stageIdx > UINT16_MAX) {
        return false;
    }
    queueSubmissionIdx = submissionPlan.queueCount++;
    UrmaGatherQueueSubmission submission{};
    submission.peer = peer;
    submission.jettyIndex = static_cast<uint16_t>(jettyIdx);
    submission.stageIndex = static_cast<uint16_t>(stageIdx);
    StoreUrmaGatherQueueSubmission(runtime.queueSubmissions + queueSubmissionIdx, submission);
    return true;
}

AICORE inline bool ValidateUrmaGatherSlotDepths(
    const AsyncSession& session, uint32_t peer, const UrmaGatherPayloadScan& scan)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        const uint32_t sqeOnSlot = scan.slotSqeCount[slotIdx];
        if (sqeOnSlot == 0U) {
            continue;
        }
        const uint32_t jettyIdx = session.qpIdxBase + slotIdx;
        if (!ValidateUrmaSessionAt(session, peer, jettyIdx)) {
            return false;
        }
        const __gm__ UrmaWQCtx* workQueue = GetWqContextAt(session, peer, jettyIdx);
        const __gm__ UrmaCqCtx* completionQueue = GetCqContextAt(session, peer, jettyIdx);
        const uint32_t bbOnSlot = scan.slotBbCount[slotIdx];
        uint32_t requiredBb, requiredCqe;
        if (!ComputeUrmaStageBudget(policy, bbOnSlot, sqeOnSlot, workQueue, completionQueue, requiredBb, requiredCqe)) {
            return false;
        }
    }
    return true;
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_GATHER_PROTOCOL_HPP
