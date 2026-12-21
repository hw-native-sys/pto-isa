/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_BATCH_HPP
#define PTO_COMM_ASYNC_URMA_BATCH_HPP

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_batch_handoff.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

// ============================================================================
// Unified Contiguous Single-SGE Engine (WRITE & READ, all modes & CQE policies)
// Zero Gather / Planner / SIMT dependencies.
// ============================================================================

AICORE PTO_INLINE bool CollectContiguousStageQueues(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, __gm__ UrmaWQCtx** slotWq,
    __gm__ UrmaCqCtx** slotCq, bool& externalPoller)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    if (qpCount == 0U || qpCount > kUrmaMaxJettiesPerCore || peer >= info->rankCount ||
        session.qpIdxBase + qpCount > UrmaJettyIdxBound(info)) {
        return false;
    }
    externalPoller = false;
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        const uint32_t jettyIdx = session.qpIdxBase + slotIdx;
        auto* wq = GetWqContextAt(session, peer, jettyIdx);
        auto* cq = GetCqContextAt(session, peer, jettyIdx);
        const uint32_t sqDepth = wq->depth;
        const uint32_t cqDepth = cq->depth;
        if (sqDepth == 0U || (sqDepth & (sqDepth - 1U)) != 0U || cqDepth == 0U || (cqDepth & (cqDepth - 1U)) != 0U) {
            return false;
        }
        if (cq->cqConsumer != UrmaCqConsumer::AivSelf) {
            externalPoller = true;
        }
        slotWq[slotIdx] = wq;
        slotCq[slotIdx] = cq;
    }
    return true;
}

AICORE PTO_INLINE bool ComputeContiguousStageBudgets(
    const AsyncSession& session, __gm__ UrmaInfo* info, UrmaQueueRuntimeView& runtime, uint32_t peer,
    uint32_t firstStageIdx, uint32_t firstSlotIdx, uint32_t chunkCount, __gm__ UrmaWQCtx* const* slotWq,
    __gm__ UrmaCqCtx* const* slotCq, uint32_t* slotRequiredBb, uint32_t* slotRequiredCqe)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        const uint32_t wqeOnSlot = UrmaBatchWqesOnJetty(firstSlotIdx, chunkCount, qpCount, slotIdx);
        auto* stage = runtime.queueStages + firstStageIdx + slotIdx;
        const bool needClosingNop = policy == UrmaCqePolicy::Final &&
                                    UrmaQueueNeedsClosingNop(stage, wqeOnSlot != 0U, session.rt.urma.sessionEpoch);
        const uint32_t bbOnSlot = wqeOnSlot + (needClosingNop ? kUrmaClosingNopBbCount : 0U);
        if (bbOnSlot == 0U) {
            continue;
        }
        const uint32_t stagePeer = UrmaStagePayloadPeer(info, stage, wqeOnSlot, peer);
        if (stagePeer >= info->rankCount) {
            return false;
        }
        auto* wq = slotWq[slotIdx];
        auto* cq = slotCq[slotIdx];
        InitializeUrmaQueueStageOnWq<true>(session, wq, stagePeer, stage);
        if (!ComputeUrmaStageBudget(
                policy, bbOnSlot, needClosingNop ? 1U : wqeOnSlot, wq, cq, slotRequiredBb[slotIdx],
                slotRequiredCqe[slotIdx])) {
            return false;
        }
    }
    return true;
}

AICORE PTO_INLINE bool ReclaimContiguousStageRoom(
    const AsyncSession& session, __gm__ UrmaAivRuntimeHeader* header, uint32_t peer, uint32_t jettyIdx,
    __gm__ UrmaQueueStage* stage, __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, const UrmaQueueCapacityRequest& request,
    bool externalPoller, AsyncEvent& event)
{
    return externalPoller ? EnsureUrmaRingRoomSlow(session, peer, jettyIdx, wq, cq, request) :
                            ReclaimUrmaStageRoom(session, header, peer, jettyIdx, stage, wq, cq, request, event);
}

AICORE PTO_INLINE bool EnsureContiguousStageCapacities(
    const AsyncSession& session, __gm__ UrmaInfo* info, UrmaQueueRuntimeView& runtime, uint32_t peer,
    uint32_t firstStageIdx, uint32_t firstSlotIdx, uint32_t chunkCount, bool externalPoller, __gm__ UrmaWQCtx** slotWq,
    __gm__ UrmaCqCtx** slotCq, const uint32_t* slotRequiredBb, const uint32_t* slotRequiredCqe, AsyncEvent& event)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        const uint32_t requiredBbCount = slotRequiredBb[slotIdx];
        if (requiredBbCount == 0U) {
            continue;
        }
        const uint32_t requiredCqeCount = slotRequiredCqe[slotIdx];
        const uint32_t wqeOnSlot = UrmaBatchWqesOnJetty(firstSlotIdx, chunkCount, qpCount, slotIdx);
        auto* stage = runtime.queueStages + firstStageIdx + slotIdx;
        const uint32_t stagePeer = UrmaStagePayloadPeer(info, stage, wqeOnSlot, peer);
        const uint32_t jettyIdx = session.qpIdxBase + slotIdx;
        auto* wq = slotWq[slotIdx];
        auto* cq = slotCq[slotIdx];
        const UrmaQueueCapacityRequest request{
            stage->nextBbSequence, stage->nextCqeSequence, requiredBbCount, requiredCqeCount};
        if (!HasUrmaQueueCapacity(wq, cq, request, session) &&
            !ReclaimContiguousStageRoom(
                session, runtime.header, stagePeer, jettyIdx, stage, wq, cq, request, externalPoller, event)) {
            return false;
        }
    }
    return true;
}

AICORE PTO_INLINE void FillContiguousStageChunks(
    const AsyncSession& session, __gm__ UrmaInfo* info, UrmaQueueRuntimeView& runtime, uint32_t peer,
    uint32_t firstStageIdx, uint32_t firstSlotIdx, uint32_t chunkCount, __gm__ uint8_t* remoteAddr,
    __gm__ uint8_t* localAddr, uint64_t transferBytes, UrmaOpcode opcode, __gm__ UrmaWQCtx* const* slotWq,
    UrmaOneAddressSlotState* slots)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    uint32_t slotIdx = firstSlotIdx;
    uint64_t offset = 0U;
    for (uint32_t chunkIdx = 0U; chunkIdx < chunkCount; ++chunkIdx) {
        const uint64_t remainingBytes = transferBytes - offset;
        const uint32_t chunkBytes = static_cast<uint32_t>(
            remainingBytes < kUrmaMaxWqeTransferBytes ? remainingBytes : kUrmaMaxWqeTransferBytes);
        const bool lastOnQueue = (chunkCount - chunkIdx) <= qpCount;
        const uint32_t flags = UrmaPayloadFlags(policy, lastOnQueue);
        const bool emitsCqe = (flags & kUrmaSqeFlagCqe) != 0U;

        const uint32_t jettyIdx = session.qpIdxBase + slotIdx;
        __gm__ UrmaWQCtx* wq = slotWq[slotIdx];
        auto& slotState = slots[slotIdx];
        if (slotState.used == 0U) {
            auto* stage = runtime.queueStages + firstStageIdx + slotIdx;
            slotState.pendingHead = stage->nextBbSequence;
            slotState.beginCqe = stage->publishedCqeSequence;
            slotState.submittedWqeCount = stage->nextCqeSequence;
            slotState.peer = peer;
            slotState.used = 1U;
        }

        const UrmaSqeTemplate& sqeTemplate = ResolveUrmaSqeTemplate(session, info, peer, jettyIdx);
        FillTransferWqeWithFlagsAt(
            wq, sqeTemplate, remoteAddr + offset, localAddr + offset, chunkBytes, opcode, slotState.pendingHead,
            session, flags);
        slotState.pendingHead += 1U;
        if (emitsCqe) {
            slotState.submittedWqeCount += 1U;
        }
        offset += chunkBytes;
        slotIdx = slotIdx + 1U == qpCount ? 0U : slotIdx + 1U;
    }
}

AICORE PTO_INLINE bool AdoptContiguousStageGroup(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, __gm__ UrmaWQCtx* const* slotWq,
    UrmaQueueRuntimeView& runtime, uint32_t& firstStageIdx)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    firstStageIdx = UrmaQueueStageIndex(info, peer, 0U, qpCount);
    if (!GetUrmaQueueRuntime(session, runtime) || firstStageIdx >= info->gatherQueueStageCapacity ||
        qpCount > info->gatherQueueStageCapacity - firstStageIdx) {
        return false;
    }
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        AdoptUrmaQueueStage(session, runtime.queueStages + firstStageIdx + slotIdx, slotWq[slotIdx]);
    }
    // Allow secondary PER_PEER staging even when another peer owns session.rt.urma.
    return ValidateUrmaQueueTransition(session, info, runtime.queueStages, session.cfg.urma.cqePolicy, peer);
}

AICORE __attribute__((noinline)) inline bool PostUrmaContiguousOnStages(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint64_t transferBytes, UrmaOpcode opcode,
    const AsyncSession& session, uint32_t peer, AsyncEvent& event)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    __gm__ UrmaWQCtx* slotWq[kUrmaMaxJettiesPerCore]{};
    __gm__ UrmaCqCtx* slotCq[kUrmaMaxJettiesPerCore]{};
    bool externalPoller = false;
    if (!ValidateUrmaSubmitSession(session) ||
        !CollectContiguousStageQueues(session, info, peer, slotWq, slotCq, externalPoller)) {
        return false;
    }

    uint32_t chunkCount = 0U;
    const uint32_t qpCount = session.cfg.urma.qpCount;
    const uint32_t firstSlotIdx = UrmaFastMod(session.rt.urma.nextWqeSeq, qpCount);
    if (transferBytes != 0U && !UrmaBatchWqeCount(transferBytes, chunkCount)) {
        return false;
    }

    UrmaQueueRuntimeView runtime{};
    uint32_t firstStageIdx = 0U;
    uint32_t slotRequiredBb[kUrmaMaxJettiesPerCore]{};
    uint32_t slotRequiredCqe[kUrmaMaxJettiesPerCore]{};
    if (!AdoptContiguousStageGroup(session, info, peer, slotWq, runtime, firstStageIdx) ||
        !ComputeContiguousStageBudgets(
            session, info, runtime, peer, firstStageIdx, firstSlotIdx, chunkCount, slotWq, slotCq, slotRequiredBb,
            slotRequiredCqe) ||
        !EnsureContiguousStageCapacities(
            session, info, runtime, peer, firstStageIdx, firstSlotIdx, chunkCount, externalPoller, slotWq, slotCq,
            slotRequiredBb, slotRequiredCqe, event)) {
        return false;
    }

    UrmaOneAddressSlotState slots[kUrmaMaxJettiesPerCore]{};
    FillContiguousStageChunks(
        session, info, runtime, peer, firstStageIdx, firstSlotIdx, chunkCount, remoteAddr, localAddr, transferBytes,
        opcode, slotWq, slots);
    const bool postSucceeded =
        qpCount == 1U ? FinishUrmaOneAddressStages<true, true>(
                            session, info, runtime, peer, firstStageIdx, chunkCount, slots, event, slotWq[0]) :
                        FinishUrmaOneAddressStages<false, true>(
                            session, info, runtime, peer, firstStageIdx, chunkCount, slots, event);
    if (!postSucceeded) {
        DiscardPeerUbStaging(session, peer);
    }
    return postSucceeded;
}

AICORE PTO_INLINE bool ValidateContiguousSlowRequest(
    const AsyncSession& session, uint32_t peer, __gm__ uint8_t* localAddr, uint64_t transferBytes, bool validateBounds)
{
    if (!session.valid || session.engine != DmaEngine::URMA || session.contextGm == nullptr ||
        session.cfg.urma.qpCount == 0U || session.cfg.urma.qpCount > kUrmaMaxJettiesPerCore) {
        return false;
    }
    const AsyncSubmitMode mode = session.submitMode;
    if (mode != AsyncSubmitMode::IMMEDIATE && mode != AsyncSubmitMode::DEFER &&
        mode != AsyncSubmitMode::DEFER_AND_SUBMIT) {
        PTO_ASSERT(false, "URMA contiguous async: unsupported asynchronous submission mode.");
        return false;
    }
    if (session.batchSize == 0U && mode != AsyncSubmitMode::IMMEDIATE) {
        PTO_ASSERT(false, "URMA contiguous async: batching is disabled when AsyncSession::batchSize is zero.");
        return false;
    }
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    if (policy != UrmaCqePolicy::OneCqe && policy != UrmaCqePolicy::NoCqe && policy != UrmaCqePolicy::Final) {
        return false;
    }
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const UrmaRuntimeContext& runtimeCtx = session.rt.urma;
    if ((runtimeCtx.batchStagedWqeCount == 0U || runtimeCtx.batchPeer != peer) && peer >= info->rankCount) {
        return false;
    }
    if (!validateBounds || !ValidateUrmaSession(session, peer)) {
        return !validateBounds;
    }
    return transferBytes == 0U || UrmaLocalSegmentValid(reinterpret_cast<uint64_t>(localAddr), transferBytes);
}

AICORE PTO_INLINE AsyncEvent SubmitContiguousImmediateOneCqe(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint64_t transferBytes, UrmaOpcode opcode, uint32_t peer,
    const AsyncSession& session, bool validateBounds)
{
    if (!validateBounds && !ValidateUrmaSession(session, peer)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    AsyncEvent batchEvent{};
    if (!PrepareUrmaOneCqeFollowup(session, peer, batchEvent)) {
        return FailUrmaEvent(batchEvent);
    }
    if (transferBytes == 0U) {
        return batchEvent;
    }
    const AsyncEvent posted = UrmaPostSend<true>(remoteAddr, localAddr, transferBytes, opcode, session, peer);
    return MergeUrmaEvents(session, peer, batchEvent, posted);
}

AICORE PTO_INLINE bool TrySubmitContiguousActiveDefer(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint64_t transferBytes, UrmaOpcode opcode, uint32_t peer,
    const AsyncSession& session, __gm__ UrmaInfo* info, AsyncEvent& result)
{
    const AsyncSubmitMode mode = session.submitMode;
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    UrmaRuntimeContext& runtimeCtx = session.rt.urma;
    const bool otherPeerOwnsActiveBatch =
        runtimeCtx.batchStagedWqeCount != 0U && !UrmaPeersUseSameQueues(info, runtimeCtx.batchPeer, peer);
    const bool needsStageForFinal =
        policy == UrmaCqePolicy::Final && (transferBytes == 0U || session.cfg.urma.qpCount > 1U);
    if (otherPeerOwnsActiveBatch || needsStageForFinal || GroupHasSpilledOrPublishedState(session, info, peer)) {
        return false;
    }
    if (transferBytes == 0U) {
        if (!ValidateUrmaSession(session, peer)) {
            result = AsyncEvent::Failed(DmaEngine::URMA);
        } else if (mode == AsyncSubmitMode::DEFER_AND_SUBMIT && runtimeCtx.batchStagedWqeCount != 0U) {
            result = FinishUrmaAsyncPutBatch(session, peer);
        } else {
            result = AsyncEvent(0U, DmaEngine::URMA);
        }
        return true;
    }
    const AsyncEvent deferred = StageUrmaContiguous(remoteAddr, localAddr, transferBytes, session, peer, opcode);
    result = (!deferred.valid() || !ShouldPublishUrmaBatch(session, runtimeCtx.batchStagedOperationCount)) ?
                 deferred :
                 FinishUrmaAsyncPutBatch(session, peer, &deferred);
    return true;
}

AICORE inline bool UrmaImmediateFitsEmptyQueues(const AsyncSession& session, uint32_t peer, uint64_t transferBytes)
{
    uint32_t wqeCount = 0U;
    if (!UrmaBatchWqeCount(transferBytes, wqeCount)) {
        return false;
    }
    const uint32_t qpCount = session.cfg.urma.qpCount;
    const uint32_t firstSlot = UrmaFastMod(session.rt.urma.nextWqeSeq, qpCount);
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    for (uint32_t slot = 0U; slot < qpCount; ++slot) {
        const uint32_t count = UrmaBatchWqesOnJetty(firstSlot, wqeCount, qpCount, slot);
        if (count == 0U) {
            continue;
        }
        const uint32_t jetty = session.qpIdxBase + slot;
        uint32_t requiredBb, requiredCqe;
        if (!ComputeUrmaStageBudget(
                policy, count, count, GetWqContextAt(session, peer, jetty), GetCqContextAt(session, peer, jetty),
                requiredBb, requiredCqe)) {
            return false;
        }
    }
    return true;
}

AICORE __attribute__((noinline)) inline AsyncEvent PostUrmaSingleStage(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint32_t bytes, UrmaOpcode opcode, uint32_t peer,
    const AsyncSession& session)
{
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const uint32_t jetty = session.qpIdxBase;
    const uint32_t index = UrmaQueueStageIndex(info, peer, 0U, 1U);
    UrmaQueueRuntimeView runtime{};
    if (!ValidateUrmaSessionAt(session, peer, jetty) || !GetUrmaQueueRuntime(session, runtime) ||
        index >= info->gatherQueueStageCapacity) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    auto* wq = GetWqContextAt(session, peer, jetty);
    auto* cq = GetCqContextAt(session, peer, jetty);
    const auto& tmpl = ResolveUrmaSqeTemplate(session, info, peer, jetty);
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    const uint32_t requiredBb = UrmaRequiredStageBb(policy, 1U);
    if (requiredBb > wq->depth || !UrmaTemplateCoversRemote(tmpl, remoteAddr, bytes)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    auto* stage = runtime.queueStages + index;
    InitializeUrmaQueueStageOnWq(session, wq, peer, stage);
    AsyncEvent event{};
    const UrmaQueueCapacityRequest request{stage->nextBbSequence, stage->nextCqeSequence, requiredBb, 1U};
    if (!HasUrmaQueueCapacity(wq, cq, request, session)) {
        if (!ReclaimContiguousStageRoom(
                session, runtime.header, peer, jetty, stage, wq, cq, request, cq->cqConsumer != UrmaCqConsumer::AivSelf,
                event)) {
            return FailUrmaEvent(event);
        }
        // A closing NOP can replace the cached template with the previous peer's.
        ResolveUrmaSqeTemplate(session, info, peer, jetty);
    }
    const uint32_t head = stage->nextBbSequence;
    const uint32_t begin = stage->nextCqeSequence;
    const uint32_t flags = UrmaPayloadFlags(policy, true);
    FillTransferWqeWithFlagsAt(wq, tmpl, remoteAddr, localAddr, bytes, opcode, head, session, flags);
    UrmaOneAddressSlotState slot{};
    slot.used = 1U;
    slot.peer = peer;
    slot.pendingHead = head + 1U;
    slot.beginCqe = stage->publishedCqeSequence;
    slot.submittedWqeCount = begin + UrmaPayloadCqeCount(policy, 1U);
    if (!FinishUrmaOneAddressStages<true, true>(session, info, runtime, peer, index, 1U, &slot, event, wq)) {
        DiscardPeerUbStaging(session, peer);
        return FailUrmaEvent(event);
    }
    return event;
}

AICORE __attribute__((noinline)) inline AsyncEvent SubmitUrmaContiguousSlow(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint64_t transferBytes, UrmaOpcode opcode, uint32_t peer,
    const AsyncSession& session, bool validateBounds)
{
    if (!ValidateContiguousSlowRequest(session, peer, localAddr, transferBytes, validateBounds)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }

    const AsyncSubmitMode mode = session.submitMode;
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const bool canPostSingleStage = mode == AsyncSubmitMode::IMMEDIATE && policy != UrmaCqePolicy::OneCqe &&
                                    session.cfg.urma.qpCount == 1U && session.rt.urma.batchStagedWqeCount == 0U &&
                                    transferBytes != 0U && transferBytes <= kUrmaMaxWqeTransferBytes && !validateBounds;
    if (canPostSingleStage) {
        return PostUrmaSingleStage(remoteAddr, localAddr, static_cast<uint32_t>(transferBytes), opcode, peer, session);
    }
    if (mode != AsyncSubmitMode::IMMEDIATE) {
        AsyncEvent deferred;
        if (TrySubmitContiguousActiveDefer(
                remoteAddr, localAddr, transferBytes, opcode, peer, session, info, deferred)) {
            return deferred;
        }
    }

    // Validate before publishing any earlier work. Publication preserves nextWqeSeq.
    if (mode == AsyncSubmitMode::IMMEDIATE && transferBytes != 0U &&
        (transferBytes > kUrmaMaxWqeTransferBytes || policy == UrmaCqePolicy::NoCqe) &&
        !UrmaImmediateFitsEmptyQueues(session, peer, transferBytes)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    if (transferBytes != 0U && !UrmaTemplateCoversRemoteChunks(
                                   session, info, peer, remoteAddr, transferBytes,
                                   UrmaFastMod(session.rt.urma.nextWqeSeq, session.cfg.urma.qpCount))) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    if (mode == AsyncSubmitMode::IMMEDIATE && policy == UrmaCqePolicy::OneCqe) {
        return SubmitContiguousImmediateOneCqe(
            remoteAddr, localAddr, transferBytes, opcode, peer, session, validateBounds);
    }

    AsyncEvent batchEvent{};
    if (session.rt.urma.batchStagedWqeCount != 0U) {
        const bool batchPrepared = mode == AsyncSubmitMode::IMMEDIATE ?
                                       PrepareUrmaBatchHandoff<true>(session, peer, &batchEvent) :
                                       PrepareUrmaBatchHandoff<false>(session, peer, nullptr);
        if (!batchPrepared) {
            return FailUrmaEvent(batchEvent);
        }
    }
    AsyncEvent event{};
    if (!PostUrmaContiguousOnStages(remoteAddr, localAddr, transferBytes, opcode, session, peer, event)) {
        return MergeUrmaEvents(session, peer, batchEvent, FailUrmaEvent(event));
    }
    return policy == UrmaCqePolicy::NoCqe ? event : MergeUrmaEvents(session, peer, batchEvent, event);
}

template <UrmaOpcode opcode>
AICORE PTO_INLINE AsyncEvent SubmitUrmaContiguous(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint64_t bytes, uint32_t peer, const AsyncSession& session,
    bool validateBounds = false)
{
    if (__builtin_expect(
            session.valid && session.engine == DmaEngine::URMA && session.contextGm != nullptr &&
                session.rt.urma.pendingStateMask == 0U && session.submitMode == AsyncSubmitMode::IMMEDIATE &&
                session.cfg.urma.cqePolicy == UrmaCqePolicy::OneCqe && bytes <= kUrmaMaxWqeTransferBytes &&
                !validateBounds,
            1)) {
        return UrmaPostSend<false>(remoteAddr, localAddr, bytes, opcode, session, peer);
    }
    return SubmitUrmaContiguousSlow(remoteAddr, localAddr, bytes, opcode, peer, session, validateBounds);
}

template <UrmaOpcode opcode, typename DstTensor, typename SrcTensor>
PTO_INTERNAL AsyncEvent SubmitUrmaContiguous(DstTensor& dst, SrcTensor& src, const AsyncSession& session, uint32_t peer)
{
    uint64_t bytes = 0U;
    if (__builtin_expect(!TryGetUrmaTransferBytes(dst, src, bytes), 0)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    auto* dstAddr = reinterpret_cast<__gm__ uint8_t*>(dst.data());
    auto* srcAddr = reinterpret_cast<__gm__ uint8_t*>(src.data());
    if constexpr (opcode == UrmaOpcode::READ) {
        return SubmitUrmaContiguous<opcode>(srcAddr, dstAddr, bytes, peer, session);
    } else {
        return SubmitUrmaContiguous<opcode>(dstAddr, srcAddr, bytes, peer, session);
    }
}

AICORE inline AsyncEvent SubmitUrmaContiguousRead(
    __gm__ uint8_t* local, __gm__ uint8_t* remote, uint64_t bytes, uint32_t peer, const AsyncSession& session)
{
    return SubmitUrmaContiguous<UrmaOpcode::READ>(remote, local, bytes, peer, session, true);
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_BATCH_HPP
