/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_GATHER_ASYNC_HPP
#define PTO_COMM_ASYNC_URMA_GATHER_ASYNC_HPP

#include "pto/comm/async/urma/urma_gather_runtime.hpp"

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_gather_protocol.hpp"
#include "pto/comm/async/urma/urma_gather_simt_plan.hpp"
#include "pto/comm/async/urma/urma_gather_simt_fill.hpp"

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

AICORE inline bool AppendUrmaGatherSqeToPlan(
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, UrmaGatherSubmissionPlan& submissionPlan,
    __gm__ UrmaInfo* info, uint32_t peer, __gm__ uint8_t* remoteBase, uint32_t groupSegmentCount, uint64_t groupBytes,
    uint64_t& destinationBytes)
{
    const uint32_t queueSlot = (session.rt.urma.nextWqeSeq + submissionPlan.payloadSqeCount) % session.cfg.urma.qpCount;
    uint32_t queueSubmissionIndex = 0U;
    if (!FindOrAddUrmaGatherQueue(session, runtime, submissionPlan, peer, queueSlot, queueSubmissionIndex)) {
        return false;
    }
    __gm__ UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueSubmissionIndex;
    __gm__ UrmaMemInfo* remoteMem = GetRemoteMemInfo(info, peer, queueSubmission->jettyIndex);
    const uint64_t remoteBaseAddress = reinterpret_cast<uint64_t>(remoteBase);
    if (groupBytes > UINT64_MAX - destinationBytes || destinationBytes > UINT64_MAX - remoteBaseAddress) {
        return false;
    }
    __gm__ uint8_t* remoteAddress = reinterpret_cast<__gm__ uint8_t*>(remoteBaseAddress + destinationBytes);
    if (!ValidateUrmaSessionAt(session, peer, queueSubmission->jettyIndex) ||
        !UrmaGatherRemoteRangeValid(remoteMem, remoteAddress, groupBytes)) {
        return false;
    }

    const uint32_t bbCount = (kUrmaSqeSizeBytes + groupSegmentCount * kUrmaSgeSizeBytes + 63U) / 64U;
    queueSubmission->remainingSqeCount += 1U;
    queueSubmission->payloadBbCount += bbCount;
    submissionPlan.payloadSqeCount += 1U;
    destinationBytes += groupBytes;
    return true;
}

template <typename RemoteList, typename LocalList>
AICORE inline bool PlanUrmaGatherDestination(
    const RemoteList& destinations, uint32_t destinationIndex, const LocalList& sourceSegments,
    uint32_t sourceSegmentCount, const AsyncSession& session, UrmaGatherRuntimeView& runtime,
    UrmaGatherSubmissionPlan& submissionPlan, __gm__ UrmaInfo* info, uint32_t& sourceSegmentCursor)
{
    const uint32_t peer = destinations.GetPeer(destinationIndex);
    const uint32_t destinationSegmentCount = destinations.GetSourceSegmentCount(destinationIndex);
    if (peer >= info->rankCount || sourceSegmentCursor > sourceSegmentCount ||
        destinationSegmentCount > sourceSegmentCount - sourceSegmentCursor) {
        return false;
    }
    if (destinationSegmentCount == 0U) {
        if (session.cfg.urma.cqePolicy == UrmaCqePolicy::Final) {
            uint32_t queueSubmissionIndex = 0U;
            const uint32_t queueSlot =
                (session.rt.urma.nextWqeSeq + submissionPlan.payloadSqeCount) % session.cfg.urma.qpCount;
            if (!FindOrAddUrmaGatherQueue(session, runtime, submissionPlan, peer, queueSlot, queueSubmissionIndex)) {
                return false;
            }
        }
        return true;
    }

    __gm__ uint8_t* remoteBase = destinations.GetRemoteAddress(destinationIndex);
    uint64_t destinationBytes = 0U;
    const uint32_t endSegment = sourceSegmentCursor + destinationSegmentCount;
    uint32_t segmentOffset = 0U;
    while (sourceSegmentCursor < endSegment) {
        UrmaGatherSqeGroup group{sourceSegmentCursor, segmentOffset};
        if (!CollectUrmaGatherSqeGroup<RemoteList>(
                sourceSegments, endSegment, sourceSegmentCursor, segmentOffset, group, true)) {
            return false;
        }

        if (!AppendUrmaGatherSqeToPlan(
                session, runtime, submissionPlan, info, peer, remoteBase, group.segmentCount, group.byteCount,
                destinationBytes)) {
            return false;
        }
    }
    return true;
}

AICORE inline bool FinalizeUrmaGatherPlan(
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, UrmaGatherSubmissionPlan& submissionPlan,
    __gm__ UrmaInfo* info, uint32_t peerScope)
{
    if (session.cfg.urma.cqePolicy == UrmaCqePolicy::Final) {
        for (uint32_t stageIndex = 0U; stageIndex < info->gatherQueueStageCapacity; ++stageIndex) {
            __gm__ const UrmaGatherQueueStage* stage = runtime.queueStages + stageIndex;
            if (stage->initialized == 0U || stage->state != UrmaGatherQueueState::OpenNoCqePrefix ||
                !UrmaGatherStageInPeerScope(session, info, stageIndex, peerScope)) {
                continue;
            }
            uint32_t peer = stage->lastPeer;
            uint32_t queueSlot = stageIndex;
            if (info->layout == UrmaLayout::PER_PEER) {
                peer = stageIndex / session.cfg.urma.qpCount;
                queueSlot = stageIndex % session.cfg.urma.qpCount;
            }
            uint32_t queueSubmissionIndex = 0U;
            if (peer >= info->rankCount ||
                !FindOrAddUrmaGatherQueue(session, runtime, submissionPlan, peer, queueSlot, queueSubmissionIndex)) {
                return false;
            }
        }

        for (uint32_t queueIndex = 0U; queueIndex < submissionPlan.queueCount; ++queueIndex) {
            __gm__ UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIndex;
            if (queueSubmission->remainingSqeCount == 0U) {
                queueSubmission->payloadBbCount += 1U;
                queueSubmission->finalizeOnly = 1U;
            }
            queueSubmission->requestedCqeCount = 1U;
        }
    } else if (session.cfg.urma.cqePolicy == UrmaCqePolicy::OneCqe) {
        for (uint32_t queueIndex = 0U; queueIndex < submissionPlan.queueCount; ++queueIndex) {
            runtime.queueSubmissions[queueIndex].requestedCqeCount =
                runtime.queueSubmissions[queueIndex].remainingSqeCount;
        }
    }
    return true;
}

template <typename RemoteList, typename LocalList>
AICORE inline bool BuildUrmaGatherSubmissionPlan(
    const RemoteList& destinations, uint32_t destinationCount, const LocalList& sourceSegments,
    uint32_t sourceSegmentCount, const AsyncSession& session, UrmaGatherRuntimeView& runtime,
    UrmaGatherSubmissionPlan& submissionPlan, uint32_t peerScope)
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
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    submissionPlan = {};
    if (session.cfg.urma.cqePolicy != UrmaCqePolicy::NoCqe && session.cfg.urma.cqePolicy != UrmaCqePolicy::OneCqe &&
        session.cfg.urma.cqePolicy != UrmaCqePolicy::Final) {
        return false;
    }

    uint32_t sourceSegmentCursor = 0U;
    for (uint32_t destinationIndex = 0U; destinationIndex < destinationCount; ++destinationIndex) {
        if (!PlanUrmaGatherDestination(
                destinations, destinationIndex, sourceSegments, sourceSegmentCount, session, runtime, submissionPlan,
                info, sourceSegmentCursor)) {
            return false;
        }
    }
    if (sourceSegmentCursor != sourceSegmentCount) {
        return false;
    }

    return FinalizeUrmaGatherPlan(session, runtime, submissionPlan, info, peerScope);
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

template <UrmaOpcode opcode, typename LocalList>
AICORE inline bool FillUrmaGatherPayloadSqe(
    const LocalList& sourceSegments, const AsyncSession& session, UrmaGatherRuntimeView& runtime,
    const UrmaGatherSubmissionPlan& submissionPlan, __gm__ UrmaInfo* info, uint32_t peer, __gm__ uint8_t* remoteBase,
    const UrmaGatherSqeGroup& group, uint64_t& destinationBytes, uint32_t& payloadSqeIndex)
{
    const uint32_t queueSlot = (session.rt.urma.nextWqeSeq + payloadSqeIndex) % session.cfg.urma.qpCount;
    const int32_t foundQueue = FindUrmaGatherQueueSubmission(session, runtime, submissionPlan, peer, queueSlot);
    if (foundQueue < 0) {
        return false;
    }
    __gm__ UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + static_cast<uint32_t>(foundQueue);
    if (queueSubmission->remainingSqeCount == 0U || queueSubmission->finalizeOnly != 0U) {
        return false;
    }
    __gm__ UrmaWQCtx* workQueue = GetWqContextAt(session, peer, queueSubmission->jettyIndex);
    __gm__ UrmaMemInfo* remoteMem = GetRemoteMemInfo(info, peer, queueSubmission->jettyIndex);
    const uint32_t flags =
        session.cfg.urma.cqePolicy == UrmaCqePolicy::OneCqe ?
            kUrmaGatherOneCqeFlags :
            (session.cfg.urma.cqePolicy == UrmaCqePolicy::Final && queueSubmission->remainingSqeCount == 1U ?
                 kUrmaGatherFinalFlags :
                 kUrmaGatherNoCqeFlags);
    const uint32_t bbSequence = queueSubmission->nextBbSequence;
    WriteUrmaGatherSqe<opcode>(
        workQueue, remoteMem, remoteBase + destinationBytes, group, bbSequence, flags, sourceSegments);
    queueSubmission->nextBbSequence += (kUrmaSqeSizeBytes + group.segmentCount * kUrmaSgeSizeBytes + 63U) / 64U;
    queueSubmission->remainingSqeCount -= 1U;
    destinationBytes += group.byteCount;
    ++payloadSqeIndex;
    return true;
}

template <UrmaOpcode opcode, typename RemoteList, typename LocalList>
AICORE inline bool FillUrmaGatherDestinationSqes(
    const RemoteList& destinations, uint32_t destinationIndex, const LocalList& sourceSegments,
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, const UrmaGatherSubmissionPlan& submissionPlan,
    __gm__ UrmaInfo* info, uint32_t& sourceSegmentCursor, uint32_t& payloadSqeIndex)
{
    const uint32_t peer = destinations.GetPeer(destinationIndex);
    __gm__ uint8_t* remoteBase = destinations.GetRemoteAddress(destinationIndex);
    const uint32_t endSegment = sourceSegmentCursor + destinations.GetSourceSegmentCount(destinationIndex);
    uint32_t segmentOffset = 0U;
    uint64_t destinationBytes = 0U;
    while (sourceSegmentCursor < endSegment) {
        UrmaGatherSqeGroup group{sourceSegmentCursor, segmentOffset};
        if (!CollectUrmaGatherSqeGroup<RemoteList>(
                sourceSegments, endSegment, sourceSegmentCursor, segmentOffset, group)) {
            return false;
        }
        if (!FillUrmaGatherPayloadSqe<opcode>(
                sourceSegments, session, runtime, submissionPlan, info, peer, remoteBase, group, destinationBytes,
                payloadSqeIndex)) {
            return false;
        }
    }
    return true;
}

template <UrmaOpcode opcode = UrmaOpcode::WRITE, typename RemoteList, typename LocalList>
AICORE inline bool FillUrmaGatherSqes(
    const RemoteList& destinations, uint32_t destinationCount, const LocalList& sourceSegments,
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, const UrmaGatherSubmissionPlan& submissionPlan)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    InitializeUrmaGatherSqeFill(session, runtime, submissionPlan, info);

    uint32_t sourceSegmentCursor = 0U;
    uint32_t payloadSqeIndex = 0U;
    for (uint32_t destinationIndex = 0U; destinationIndex < destinationCount; ++destinationIndex) {
        if (!FillUrmaGatherDestinationSqes<opcode>(
                destinations, destinationIndex, sourceSegments, session, runtime, submissionPlan, info,
                sourceSegmentCursor, payloadSqeIndex)) {
            return false;
        }
    }

    if (payloadSqeIndex != submissionPlan.payloadSqeCount) {
        return false;
    }
    for (uint32_t queueIndex = 0U; queueIndex < submissionPlan.queueCount; ++queueIndex) {
        __gm__ const UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIndex;
        if (queueSubmission->remainingSqeCount != 0U ||
            queueSubmission->nextBbSequence != queueSubmission->endBbSequence) {
            return false;
        }
    }
    return true;
}

template <UrmaOpcode opcode = UrmaOpcode::WRITE, typename RemoteDescriptor, typename LocalDescriptor>
AICORE inline AsyncEvent SubmitUrmaGatherSequential(
    const UrmaRawRemoteList<RemoteDescriptor>& destinations, uint32_t destinationCount,
    const UrmaRawLocalSegmentList<LocalDescriptor>& sourceSegments, uint32_t sourceSegmentCount,
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, uint32_t peerScope = kUrmaAllPeers)
{
    UrmaGatherSubmissionPlan submissionPlan{};
    if (!BuildUrmaGatherSubmissionPlan(
            destinations, destinationCount, sourceSegments, sourceSegmentCount, session, runtime, submissionPlan,
            peerScope)) {
        PTO_ASSERT(false, "URMA gather sequential: submission-plan validation failed.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    if (!ReserveUrmaGatherSubmissionResources(session, runtime, submissionPlan, peerScope)) {
        PTO_ASSERT(false, "URMA gather sequential: submission resource reservation failed.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    if (!FillUrmaGatherSqes<opcode>(destinations, destinationCount, sourceSegments, session, runtime, submissionPlan)) {
        AbortUrmaGatherSlot(
            reinterpret_cast<__gm__ UrmaGatherCompletionSlotHeader*>(submissionPlan.completionSlotAddress));
        PTO_ASSERT(false, "URMA gather: SQE fill failed.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    return CommitUrmaGatherSubmission(session, runtime, submissionPlan, peerScope);
}

#if defined(PTO_URMA_GATHER_SIMT_AVAILABLE)
template <UrmaOpcode opcode = UrmaOpcode::WRITE, typename RemoteDescriptor, typename LocalDescriptor>
AICORE inline bool TrySubmitUrmaGatherSimt(
    const UrmaRawRemoteList<RemoteDescriptor>& destinations, uint32_t destinationCount,
    const UrmaRawLocalSegmentList<LocalDescriptor>& sourceSegments, uint32_t sourceSegmentCount,
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, AsyncEvent& event, uint32_t peerScope = kUrmaAllPeers)
{
    UrmaGatherSubmissionPlan submissionPlan{};
    if (session.tmpBufAddr == nullptr || session.tmpBufSize < sizeof(UrmaGatherSimtScratch)) {
        return false;
    }
    __ubuf__ UrmaGatherSimtScratch* scratch = reinterpret_cast<__ubuf__ UrmaGatherSimtScratch*>(session.tmpBufAddr);
    uint32_t chunkSize = 0U;
    const bool definitelyNeedsSplit = destinationCount <= UINT32_MAX / kUrmaDescriptorMaxSges<RemoteDescriptor> &&
                                      sourceSegmentCount > destinationCount * kUrmaDescriptorMaxSges<RemoteDescriptor>;
    bool splitPath = definitelyNeedsSplit;
    bool built = false;
    if (!splitPath) {
        built = TryBuildUrmaGatherSimtPlan(
            destinations.destinations, destinationCount, sourceSegments.sourceSegments, sourceSegmentCount, session,
            runtime, submissionPlan, scratch, chunkSize, false, peerScope);
        splitPath = !built;
    }
    if (splitPath && !built) {
        built = TryBuildUrmaGatherSimtPlan(
            destinations.destinations, destinationCount, sourceSegments.sourceSegments, sourceSegmentCount, session,
            runtime, submissionPlan, scratch, chunkSize, true, peerScope);
    }
    if (built) {
        if (!ReserveUrmaGatherSubmissionResources(session, runtime, submissionPlan, peerScope)) {
            PTO_ASSERT(false, "URMA gather SIMT: submission resource reservation failed.");
            event = AsyncEvent::Failed(DmaEngine::URMA);
            return true;
        }
        FillUrmaGatherSimtSqes<opcode>(
            session, runtime, submissionPlan, scratch, destinations.destinations, destinationCount,
            sourceSegments.sourceSegments, chunkSize, splitPath);
        event = CommitUrmaGatherSubmission(session, runtime, submissionPlan, peerScope);
        return true;
    }
    return false;
}
#endif

AICORE inline void StageUrmaGatherTarget(
    __gm__ UrmaGatherTarget* target, __gm__ uint8_t* dst, uint32_t segCount, uint32_t peer)
{
    target->addr = dst;
    target->segCount = segCount;
    target->peer = peer;
    DcciCachelines(reinterpret_cast<__gm__ uint8_t*>(target), sizeof(UrmaGatherTarget));
    dsb(DSB_DDR);
}

template <UrmaOpcode opcode = UrmaOpcode::WRITE, typename RemoteDescriptor, typename LocalDescriptor>
AICORE inline AsyncEvent SubmitUrmaGather(
    const UrmaRawRemoteList<RemoteDescriptor>& destinations, uint32_t destinationCount,
    const UrmaRawLocalSegmentList<LocalDescriptor>& sourceSegments, uint32_t sourceSegmentCount,
    const AsyncSession& session, UrmaGatherRuntimeView& runtime, uint32_t peerScope = kUrmaAllPeers)
{
#if defined(PTO_URMA_GATHER_SIMT_AVAILABLE)
#if defined(PTO_URMA_GATHER_FORCE_SIMT)
    const bool useSimt = destinationCount != 0U || sourceSegmentCount != 0U;
#else
    const bool mayNeedMoreThanThresholdSqes =
        sourceSegmentCount > kUrmaGatherSimtDispatchThreshold * kUrmaDescriptorMaxSges<RemoteDescriptor>;
    const bool useSimt = destinationCount > kUrmaGatherSimtDispatchThreshold || mayNeedMoreThanThresholdSqes;
#endif
    if (useSimt) {
        AsyncEvent event{};
        if (TrySubmitUrmaGatherSimt<opcode>(
                destinations, destinationCount, sourceSegments, sourceSegmentCount, session, runtime, event,
                peerScope)) {
            return event;
        }
#if defined(PTO_URMA_GATHER_FORCE_SIMT)
        // The sequential builder also accepts slices of oversized segments.
        for (uint32_t segment = 0U; segment < sourceSegmentCount; ++segment) {
            if (sourceSegments.GetLengthBytes(segment) > kUrmaMaxWqeTransferBytes) {
                return SubmitUrmaGatherSequential<opcode>(
                    destinations, destinationCount, sourceSegments, sourceSegmentCount, session, runtime, peerScope);
            }
        }
        PTO_ASSERT(false, "URMA gather: forced SIMT path rejected the submission.");
        return AsyncEvent::Failed(DmaEngine::URMA);
#endif
    }
#endif

    return SubmitUrmaGatherSequential<opcode>(
        destinations, destinationCount, sourceSegments, sourceSegmentCount, session, runtime, peerScope);
}

// One PUT: local segments are concatenated into dst on a single peer.
// Instantiate the Gather planner only when a kernel calls Gather PUT.
template <DmaEngine engine = DmaEngine::URMA>
AICORE inline AsyncEvent SubmitUrmaGatherPut(
    __gm__ uint8_t* dst, __gm__ const GatherSegment* segs, uint32_t segCount, uint32_t peer,
    const AsyncSession& session)
{
    static_assert(engine == DmaEngine::URMA, "Gather TPUT_ASYNC is supported only by URMA.");
    UrmaGatherRuntimeView runtime{};
    if (!GetUrmaGatherRuntime(session, runtime)) {
        PTO_ASSERT(false, "URMA gather PUT: session or per-AIV gather runtime is invalid.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    if (peer >= reinterpret_cast<__gm__ const UrmaInfo*>(session.contextGm)->rankCount) {
        PTO_ASSERT(false, "URMA gather PUT: peer is outside the communicator rank range.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    const uint32_t destinationCount = segCount == 0U ? 0U : 1U;
    __gm__ auto* target = reinterpret_cast<__gm__ UrmaGatherTarget*>(&runtime.header->stagedTargetAddr);
    if (destinationCount != 0U) {
        StageUrmaGatherTarget(target, dst, segCount, peer);
    }
    const UrmaRawGatherDestinationList destinations{target};
    const UrmaRawGatherSourceSegmentList sources{segs};
    return SubmitUrmaGather(destinations, destinationCount, sources, segCount, session, runtime, peer);
}

// One contiguous READ. Chunks stay single-SGE and at most one WQE transfer.
// cqePolicy and submitMode are the Gather submission rules.
struct UrmaContiguousReadSource {
    static constexpr uint32_t kMaxSges = 1U;
    __gm__ uint8_t* remote;
    uint32_t peer;
    uint32_t chunks;
    AICORE uint32_t GetPeer(uint32_t) const { return peer; }
    AICORE uint32_t GetSourceSegmentCount(uint32_t) const { return chunks; }
    AICORE __gm__ uint8_t* GetRemoteAddress(uint32_t) const { return remote; }
};

struct UrmaContiguousReadChunks {
    __gm__ uint8_t* local;
    uint64_t total;
    AICORE uint64_t GetLengthBytes(uint32_t index) const
    {
        const uint64_t begin = static_cast<uint64_t>(index) * kUrmaMaxWqeTransferBytes;
        if (begin >= total) {
            return 0U;
        }
        const uint64_t remaining = total - begin;
        return remaining < kUrmaMaxWqeTransferBytes ? remaining : kUrmaMaxWqeTransferBytes;
    }
    AICORE __gm__ uint8_t* GetLocalAddress(uint32_t index) const
    {
        return local + static_cast<uint64_t>(index) * kUrmaMaxWqeTransferBytes;
    }
};

AICORE inline bool UrmaContiguousReadChunkCount(uint64_t bytes, uint32_t& chunkCount)
{
    if (bytes == 0U) {
        chunkCount = 0U;
        return true;
    }
    const uint64_t count = bytes / kUrmaMaxWqeTransferBytes + (bytes % kUrmaMaxWqeTransferBytes == 0U ? 0U : 1U);
    if (count == 0U || count > UINT32_MAX) {
        chunkCount = 0U;
        return false;
    }
    chunkCount = static_cast<uint32_t>(count);
    return true;
}

AICORE inline bool UrmaContiguousReadPublished(
    const AsyncSession& session, const UrmaGatherRuntimeView& runtime, const UrmaGatherSubmissionPlan& plan)
{
    if (plan.queueCount == 0U) {
        return false;
    }
    if (session.submitMode == AsyncSubmitMode::IMMEDIATE || session.submitMode == AsyncSubmitMode::DEFER_AND_SUBMIT) {
        return true;
    }
    for (uint32_t queueIndex = 0U; queueIndex < plan.queueCount; ++queueIndex) {
        __gm__ const UrmaGatherQueueSubmission* queueSubmission = runtime.queueSubmissions + queueIndex;
        __gm__ const UrmaGatherQueueStage* stage = runtime.queueStages + queueSubmission->stageIndex;
        if (stage->nextBbSequence != stage->publishedBbSequence) {
            return false;
        }
    }
    return true;
}

// OneCqe that has already rung the doorbell keeps the contiguous quiet event:
// Wait on it drains every jetty of this peer, including earlier OneCqe reads.
AICORE inline AsyncEvent MakeUrmaContiguousReadQuietEvent(const AsyncSession& session, uint32_t peer)
{
    UrmaMultiPostResult result{};
    result.jettyBase = session.qpIdxBase;
    result.jettyCount = session.cfg.urma.qpCount;
    for (uint32_t slot = 0U; slot < session.cfg.urma.qpCount; ++slot) {
        __gm__ UrmaWQCtx* workQueue = GetWqContextAt(session, peer, session.qpIdxBase + slot);
        result.targetBb[slot] = ld_dev(reinterpret_cast<__gm__ uint32_t*>(workQueue->headAddr), 0);
        result.targetCqe[slot] = workQueue->submittedWqeCount;
    }
    uint32_t markerTargetBb = result.targetBb[0];
    for (uint32_t slot = 1U; peer == 0U && markerTargetBb == 0U && slot < result.jettyCount; ++slot) {
        markerTargetBb = result.targetBb[slot];
    }
    result.handle = EncodeHandle(peer, markerTargetBb);
    return ::pto::comm::urma::MakeUrmaMultiJettyEvent(result);
}

AICORE inline AsyncEvent SubmitUrmaContiguousRead(
    __gm__ uint8_t* local, __gm__ uint8_t* remote, uint64_t bytes, uint32_t peer, const AsyncSession& session)
{
    UrmaGatherRuntimeView runtime{};
    uint32_t chunkCount = 0U;
    if (!GetUrmaGatherRuntime(session, runtime) ||
        peer >= reinterpret_cast<__gm__ const UrmaInfo*>(session.contextGm)->rankCount ||
        !UrmaContiguousReadChunkCount(bytes, chunkCount)) {
        PTO_ASSERT(false, "URMA TGET_ASYNC: validation or resource reservation failed.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }

    UrmaContiguousReadSource source{remote, peer, chunkCount};
    UrmaContiguousReadChunks chunks{local, bytes};
    UrmaGatherSubmissionPlan submissionPlan{};
    const uint32_t destinationCount = chunkCount == 0U ? 0U : 1U;
    if (!BuildUrmaGatherSubmissionPlan(
            source, destinationCount, chunks, chunkCount, session, runtime, submissionPlan, peer) ||
        !ReserveUrmaGatherSubmissionResources(session, runtime, submissionPlan, peer)) {
        PTO_ASSERT(false, "URMA TGET_ASYNC: validation or resource reservation failed.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    if (!FillUrmaGatherSqes<UrmaOpcode::READ>(source, destinationCount, chunks, session, runtime, submissionPlan)) {
        AbortUrmaGatherSlot(
            reinterpret_cast<__gm__ UrmaGatherCompletionSlotHeader*>(submissionPlan.completionSlotAddress));
        PTO_ASSERT(false, "URMA TGET_ASYNC: SQE fill failed.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    const AsyncEvent event = CommitUrmaGatherSubmission(session, runtime, submissionPlan, peer);
    if (event.postFailed || session.cfg.urma.cqePolicy != UrmaCqePolicy::OneCqe ||
        !UrmaContiguousReadPublished(session, runtime, submissionPlan)) {
        return event;
    }
    return MakeUrmaContiguousReadQuietEvent(session, peer);
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_GATHER_ASYNC_HPP
