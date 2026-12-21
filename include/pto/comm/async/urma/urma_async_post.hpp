/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_POST_HPP
#define PTO_COMM_ASYNC_URMA_POST_HPP

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_cqe_poll.hpp"
#include "pto/comm/async/urma/urma_queue_stage.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

// Stages WQEBBs in UB via MTE3 and posts WRITE/READ and WRITE+notify WQEs.

// Writes one single-SGE WQE as eight whole 64-bit words. The bitfield layout it
// follows is pinned by CheckUrmaSqeLayout.
AICORE inline void FillTransferWqeWithFlags(
    __gm__ uint8_t* wqeAddr, const UrmaSqeTemplate& sqeTemplate, __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr,
    uint64_t messageLen, UrmaOpcode opcode, uint32_t bbSequence, uint32_t depth, uint32_t localTokenId, uint32_t flags)
{
    __gm__ uint64_t* words = reinterpret_cast<__gm__ uint64_t*>(wqeAddr);
    WriteUrmaSqeWords(
        words, sqeTemplate, bbSequence & (depth - 1U), flags, PTO_URMA_SQE_OWNER(bbSequence, depth),
        static_cast<uint32_t>(opcode), reinterpret_cast<uint64_t>(remoteAddr));
    WriteUrmaSgeWords(
        words + kUrmaSqeWordCount, static_cast<uint32_t>(messageLen), localTokenId,
        reinterpret_cast<uint64_t>(localAddr));
}

AICORE inline void FillTransferWqe(
    __gm__ uint8_t* wqe, const UrmaSqeTemplate& tmpl, __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr,
    uint64_t messageLen, UrmaOpcode opcode, uint32_t bbSequence, uint32_t depth, uint32_t localTokenId,
    uint32_t placeOrder = kUrmaPlaceOrderNone)
{
    FillTransferWqeWithFlags(
        wqe, tmpl, remoteAddr, localAddr, messageLen, opcode, bbSequence, depth, localTokenId,
        kUrmaSqeFlagCqe | placeOrder);
}

AICORE inline void FillFaaWqe(
    __gm__ uint8_t* firstBb, __gm__ uint8_t* secondBb, const UrmaSqeTemplate& tmpl, __gm__ int32_t* remoteSignal,
    __gm__ int32_t* resultSink, int32_t addValue, uint32_t bbSequence, uint32_t depth, uint32_t localTokenId)
{
    // The FAA signal is the last WQE of a notify; mark it strong so it cannot
    // overtake the preceding relax-marked payload writes (0x22 = CQE | strong).
    FillTransferWqe(
        firstBb, tmpl, reinterpret_cast<__gm__ uint8_t*>(remoteSignal), reinterpret_cast<__gm__ uint8_t*>(resultSink),
        sizeof(int32_t), UrmaOpcode::FAA, bbSequence, depth, localTokenId, kUrmaPlaceOrderStrong);
    *reinterpret_cast<__gm__ int32_t*>(secondBb) = addValue;
}

AICORE inline bool HasUrmaQueueCapacity(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, const UrmaQueueCapacityRequest& request)
{
    const uint32_t usedBb = request.bbProducerSequence - wq->completedBb;
    const uint32_t usedCqe = request.cqeProducerSequence - cq->completedCqe;
    return usedBb <= wq->depth && request.requiredBbCount <= wq->depth - usedBb && usedCqe <= cq->depth &&
           request.requiredCqeCount <= cq->depth - usedCqe;
}

AICORE inline bool HasUrmaQueueCapacity(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, const UrmaQueueCapacityRequest& request, const AsyncSession& session)
{
    if (UsesUrmaSharedJfc(session)) {
        return HasUrmaSqSpace(wq, cq, request, session);
    }
    return HasUrmaQueueCapacity(wq, cq, request);
}

// Reserves bbCount contiguous arena slots for a WQE that will land at `head` in
// the given SQ, flushing first if the staged run cannot be extended. The return
// value points at the reserved slots and the run is advanced before returning,
// so a caller cannot forget to claim what it wrote. A null return means this WQE
// has to fall back to scalar stores straight into the SQ.
AICORE inline __ubuf__ uint64_t* AcquireUrmaStagingRun(
    const AsyncSession& session, uint64_t sqBaseAddr, uint32_t sqDepth, uint32_t bbSizeBytes, uint32_t head,
    uint32_t bbCount)
{
#ifdef __CPU_SIM
    // No MTE3 pipe and no real NIC here; the simulated NIC reads the SQ directly.
    (void)session;
    (void)sqBaseAddr;
    (void)sqDepth;
    (void)bbSizeBytes;
    (void)head;
    (void)bbCount;
    return nullptr;
#else
    const uint32_t capacity = session.tmpBufSize / kUrmaBbSizeBytes;
    if (session.tmpBufAddr == nullptr || capacity < bbCount || sqDepth < bbCount) {
        return nullptr;
    }
    UrmaStagingState& staging = session.rt.urma.staging;
    if (staging.stagedBbCount == 0U) {
        ForgetReleasedUrmaStagingHeaders(session);
    }
    const uint32_t staged = staging.stagedBbCount;
    const bool extends = staging.sqBaseAddr == sqBaseAddr && staging.firstHead + staged == head &&
                         staged + bbCount <= capacity && staged + bbCount <= sqDepth;
    if (!extends) {
        FlushUrmaStagedWqes(session);
        staging.sqBaseAddr = sqBaseAddr;
        staging.sqDepth = sqDepth;
        staging.sqBbSizeBytes = bbSizeBytes;
        staging.firstHead = head;
    }
    __ubuf__ uint64_t* run = reinterpret_cast<__ubuf__ uint64_t*>(session.tmpBufAddr) +
                             static_cast<uint64_t>(staging.stagedBbCount) * kUrmaWordsPerBb;
    staging.stagedBbCount += bbCount;
    return run;
#endif
}

#ifndef __CPU_SIM
AICORE PTO_INLINE void WriteUrmaStagedTransfer(
    __ubuf__ uint64_t* ubSlotWords, const UrmaSqeTemplate& sqeTemplate, __gm__ uint8_t* remoteAddr,
    __gm__ uint8_t* localAddr, uint32_t messageLen, UrmaOpcode opcode, uint32_t head, const AsyncSession& session,
    uint32_t flags, uint32_t depth)
{
    uint16_t& prefilledBbCount = session.rt.urma.stagingPrefilledBbCount;
    const uint32_t slotIndex = session.rt.urma.staging.stagedBbCount - 1U;
    if (slotIndex >= prefilledBbCount) {
        PrefillUrmaStagingHeader(ubSlotWords, sqeTemplate);
        if (slotIndex == prefilledBbCount && prefilledBbCount != UINT16_MAX) {
            ++prefilledBbCount;
        }
    }
    StageUrmaSqe(
        ubSlotWords, UrmaStagingWord0Base(sqeTemplate, flags, static_cast<uint32_t>(opcode)), head & (depth - 1U),
        PTO_URMA_SQE_OWNER(head, depth), reinterpret_cast<uint64_t>(remoteAddr), messageLen,
        reinterpret_cast<uint64_t>(localAddr));
}
#endif

AICORE inline void FillTransferWqeWithFlagsAt(
    __gm__ UrmaWQCtx* wq, const UrmaSqeTemplate& sqeTemplate, __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr,
    uint32_t messageLen, UrmaOpcode opcode, uint32_t head, const AsyncSession& session, uint32_t flags)
{
    const uint32_t bbSize = 1U << wq->wqeShiftSize;
    __gm__ uint8_t* wqeAddr = reinterpret_cast<__gm__ uint8_t*>(wq->bufAddr + bbSize * (head & (wq->depth - 1U)));
#ifndef __CPU_SIM
    __ubuf__ uint64_t* ubSlotWords = AcquireUrmaStagingRun(session, wq->bufAddr, wq->depth, bbSize, head, 1U);
    if (ubSlotWords != nullptr) {
        WriteUrmaStagedTransfer(
            ubSlotWords, sqeTemplate, remoteAddr, localAddr, messageLen, opcode, head, session, flags, wq->depth);
        return;
    }
#else
    (void)session;
#endif
    FillTransferWqeWithFlags(
        wqeAddr, sqeTemplate, remoteAddr, localAddr, messageLen, opcode, head, wq->depth, sqeTemplate.localTokenId,
        flags);
    DcciCachelines(wqeAddr, kUrmaSqeSizeBytes + kUrmaSgeSizeBytes);
    session.rt.urma.scalarSqPending = 1U;
}

AICORE inline void FillTransferWqeAt(
    __gm__ UrmaWQCtx* wq, const UrmaSqeTemplate& tmpl, __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr,
    uint32_t messageLen, UrmaOpcode opcode, uint32_t head, const AsyncSession& session,
    uint32_t placeOrder = kUrmaPlaceOrderNone)
{
    FillTransferWqeWithFlagsAt(
        wq, tmpl, remoteAddr, localAddr, messageLen, opcode, head, session, kUrmaSqeFlagCqe | placeOrder);
}

AICORE inline bool UrmaAwaitOneCqe(const AsyncSession& session, uint32_t peer, uint32_t jetty)
{
    __gm__ UrmaWQCtx* wq = GetWqContextAt(session, peer, jetty);
    __gm__ UrmaCqCtx* cq = GetCqContextAt(session, peer, jetty);
    if (cq->cqConsumer != UrmaCqConsumer::AivSelf) {
        return false;
    }
    const uint32_t postedCqe = wq->submittedWqeCount;
    const uint32_t retiredCqe = cq->completedCqe;
    if (SequenceReached(retiredCqe, postedCqe)) {
        return false;
    }
    const uint32_t cqeSize = 1U << cq->cqeShiftSize;
    uint32_t completedBb = wq->completedBb;
    if (RetireUrmaCqePrefix<true>(wq, cq, retiredCqe, retiredCqe + 1U, cqeSize, completedBb) !=
        UrmaCqeRetireResult::Complete) {
        return false;
    }
    PublishCqAndWqTails(completedBb, retiredCqe + 1U, cq, wq);
    return true;
}

AICORE inline bool EnsureUrmaExternalRingRoom(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, const UrmaQueueCapacityRequest& request)
{
    const uint64_t start = UrmaReadSystemCycle();
    uint32_t polls = 0U;
    do {
        if (!RefreshUrmaExternalTails(wq, cq)) {
            return false;
        }
        if (HasUrmaQueueCapacity(wq, cq, request)) {
            return true;
        }
        if (cq->completedCqe == wq->submittedWqeCount) {
            return false;
        }
    } while (!UrmaPollTimedOut(start, ++polls));
    return false;
}

AICORE __attribute__((noinline)) inline bool EnsureUrmaRingRoomSlow(
    const AsyncSession& session, uint32_t peer, uint32_t jettyIdx, __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq,
    const UrmaQueueCapacityRequest& request)
{
    if (UsesUrmaSharedJfc(session)) {
        return WaitForUrmaSqSpace(wq, cq, request, session);
    }
    if (request.requiredBbCount > wq->depth || request.requiredCqeCount > cq->depth) {
        return false;
    }
    if (cq->cqConsumer == UrmaCqConsumer::ExternalPoller) {
        return EnsureUrmaExternalRingRoom(wq, cq, request);
    }
    if (cq->cqConsumer != UrmaCqConsumer::AivSelf) {
        return false;
    }

#ifdef __CPU_SIM
    return CpuSimUrmaDrainNIC(session, peer, jettyIdx, wq, cq, wq->bbProducer) && HasUrmaQueueCapacity(wq, cq, request);
#else
    while (!HasUrmaQueueCapacity(wq, cq, request)) {
        if (!UrmaAwaitOneCqe(session, peer, jettyIdx)) {
            return false;
        }
    }
    return true;
#endif
}

AICORE PTO_INLINE bool EnsureUrmaRingRoom(
    const AsyncSession& session, uint32_t peer, uint32_t jettyIdx, __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq,
    const UrmaQueueCapacityRequest& request)
{
    if (__builtin_expect(HasUrmaQueueCapacity(wq, cq, request, session), 1)) {
        return true;
    }
    return EnsureUrmaRingRoomSlow(session, peer, jettyIdx, wq, cq, request);
}

AICORE inline bool ReserveUrmaMultiChunkSlots(
    const AsyncSession& session, uint32_t peer, uint32_t firstSlotIdx, uint32_t chunkCount, bool emitsCqe,
    uint32_t* pendingHeadPerSlot, uint32_t* beginCqePerSlot, uint32_t* submittedCqePerSlot)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        const uint32_t distance = (slotIdx + qpCount - firstSlotIdx) % qpCount;
        if (distance >= chunkCount) {
            continue;
        }
        const uint32_t slotChunkCount = 1U + (chunkCount - 1U - distance) / qpCount;
        const uint32_t requiredCqeCount = emitsCqe ? slotChunkCount : 0U;
        const uint32_t jettyIdx = session.qpIdxBase + slotIdx;
        __gm__ UrmaWQCtx* wq = GetWqContextAt(session, peer, jettyIdx);
        __gm__ UrmaCqCtx* cq = GetCqContextAt(session, peer, jettyIdx);
        if (!EnsureUrmaRingRoom(
                session, peer, jettyIdx, wq, cq,
                {GetUrmaPostedBb(wq, session), GetUrmaSubmittedCqeSequence(wq, session), slotChunkCount,
                 requiredCqeCount})) {
            return false;
        }
        pendingHeadPerSlot[slotIdx] = GetUrmaPostedBb(wq, session);
        beginCqePerSlot[slotIdx] = GetUrmaSubmittedCqeSequence(wq, session);
        submittedCqePerSlot[slotIdx] = beginCqePerSlot[slotIdx];
    }
    return true;
}

AICORE inline bool CommitUrmaMultiChunkSlots(
    const AsyncSession& session, uint32_t peer, uint32_t firstSlotIdx, uint32_t chunkCount,
    const uint32_t* pendingHeadPerSlot, const uint32_t* beginCqePerSlot, const uint32_t* submittedCqePerSlot,
    AsyncEvent& event)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    for (uint32_t curSlotIdx = 0U; curSlotIdx < qpCount; ++curSlotIdx) {
        const uint32_t distance = (curSlotIdx + qpCount - firstSlotIdx) % qpCount;
        if (distance >= chunkCount) {
            continue;
        }
        const uint32_t jettyIdx = session.qpIdxBase + curSlotIdx;
        __gm__ UrmaWQCtx* wq = GetWqContextAt(session, peer, jettyIdx);
        if (!CommitPostedWqes(
                wq, pendingHeadPerSlot[curSlotIdx], submittedCqePerSlot[curSlotIdx], session,
                submittedCqePerSlot[curSlotIdx] == beginCqePerSlot[curSlotIdx])) {
            return false;
        }
        SetUrmaEventSlot(
            event, curSlotIdx, pendingHeadPerSlot[curSlotIdx], beginCqePerSlot[curSlotIdx],
            submittedCqePerSlot[curSlotIdx]);
    }
    return true;
}

AICORE PTO_INLINE void FillUrmaMultiChunkPayload(
    __gm__ UrmaInfo* info, __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint64_t messageLen,
    UrmaOpcode opcode, const AsyncSession& session, uint32_t peer, uint32_t firstSlotIdx, uint32_t chunkCount,
    uint32_t flags, bool emitsCqe, uint32_t* pendingHeadPerSlot, uint32_t* submittedCqePerSlot)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    uint32_t slotIdx = firstSlotIdx;
    uint64_t offset = 0U;
    for (uint32_t chunkIdx = 0U; chunkIdx < chunkCount; ++chunkIdx) {
        const uint64_t remainingBytes = messageLen - offset;
        const uint32_t chunkBytes = static_cast<uint32_t>(
            remainingBytes < kUrmaMaxWqeTransferBytes ? remainingBytes : kUrmaMaxWqeTransferBytes);
        const uint32_t jettyIdx = session.qpIdxBase + slotIdx;
        __gm__ UrmaWQCtx* wq = GetWqContextAt(session, peer, jettyIdx);
        const UrmaSqeTemplate& sqeTemplate = ResolveUrmaSqeTemplate(session, info, peer, jettyIdx);
        FillTransferWqeWithFlagsAt(
            wq, sqeTemplate, remoteAddr + offset, localAddr + offset, chunkBytes, opcode, pendingHeadPerSlot[slotIdx],
            session, flags);
        pendingHeadPerSlot[slotIdx] += 1U;
        if (emitsCqe) {
            submittedCqePerSlot[slotIdx] += 1U;
        }
        offset += chunkBytes;
        slotIdx = slotIdx + 1U == qpCount ? 0U : slotIdx + 1U;
    }
}

AICORE PTO_INLINE uint32_t UrmaNextSlot(const AsyncSession& session)
{
    return UrmaFastMod(session.rt.urma.nextWqeSeq, session.cfg.urma.qpCount);
}

AICORE inline bool PrepareUrmaSlowPost(
    __gm__ uint8_t* remoteAddr, uint64_t messageLen, UrmaOpcode opcode, const AsyncSession& session, uint32_t peer,
    bool requestValidated)
{
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const auto& runtimeCtx = session.rt.urma;
    if ((!requestValidated && !ValidateUrmaSession(session, peer)) ||
        (runtimeCtx.batchStagedWqeCount != 0U && UrmaPeersUseSameQueues(info, runtimeCtx.batchPeer, peer)) ||
        (opcode != UrmaOpcode::WRITE && opcode != UrmaOpcode::READ)) {
        return false;
    }
    if (!requestValidated && messageLen != 0U &&
        !UrmaTemplateCoversRemoteChunks(session, info, peer, remoteAddr, messageLen, UrmaNextSlot(session))) {
        return false;
    }
    if (!requestValidated && !PrepareUrmaContinuousOneCqe(session, peer)) {
        return false;
    }
    return true;
}

AICORE __attribute__((noinline)) inline AsyncEvent UrmaPostSendSlow(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint64_t messageLen, UrmaOpcode opcode,
    const AsyncSession& session, uint32_t peer, uint32_t flags, bool requestValidated)
{
    AsyncEvent event(0U, DmaEngine::URMA);
    event.urmaJettyBase = static_cast<uint16_t>(session.qpIdxBase);

    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const auto& runtimeCtx = session.rt.urma;
    if (!PrepareUrmaSlowPost(remoteAddr, messageLen, opcode, session, peer, requestValidated)) {
        event.postFailed = true;
        return event;
    }
    if (messageLen == 0U) {
        return event;
    }

    const uint64_t rawChunkCount =
        messageLen / kUrmaMaxWqeTransferBytes + (messageLen % kUrmaMaxWqeTransferBytes == 0U ? 0U : 1U);
    if (rawChunkCount > UINT32_MAX) {
        event.postFailed = true;
        return event;
    }
    const uint32_t chunkCount = static_cast<uint32_t>(rawChunkCount);
    const uint32_t firstSlotIdx = UrmaNextSlot(session);
    const bool emitsCqe = (flags & kUrmaSqeFlagCqe) != 0U;

    uint32_t pendingHeadPerSlot[kUrmaMaxJettiesPerCore]{};
    uint32_t beginCqePerSlot[kUrmaMaxJettiesPerCore]{};
    uint32_t submittedCqePerSlot[kUrmaMaxJettiesPerCore]{};
    if (!ReserveUrmaMultiChunkSlots(
            session, peer, firstSlotIdx, chunkCount, emitsCqe, pendingHeadPerSlot, beginCqePerSlot,
            submittedCqePerSlot)) {
        event.postFailed = true;
        return event;
    }

    FillUrmaMultiChunkPayload(
        info, remoteAddr, localAddr, messageLen, opcode, session, peer, firstSlotIdx, chunkCount, flags, emitsCqe,
        pendingHeadPerSlot, submittedCqePerSlot);
    if (!CommitUrmaMultiChunkSlots(
            session, peer, firstSlotIdx, chunkCount, pendingHeadPerSlot, beginCqePerSlot, submittedCqePerSlot, event)) {
        event.postFailed = true;
        FinishUrmaEvent(event, session, peer);
        return event;
    }
    session.rt.urma.nextWqeSeq = runtimeCtx.nextWqeSeq + chunkCount;
    FinishUrmaEvent(event, session, peer);
    return event;
}

template <typename Tensor>
PTO_INTERNAL bool IsUrmaContiguousTensor(Tensor& tensor, int64_t elements)
{
    return tensor.GetShape(GlobalTensorDim::DIM_0) == 1 && tensor.GetShape(GlobalTensorDim::DIM_1) == 1 &&
           tensor.GetShape(GlobalTensorDim::DIM_2) == 1 && tensor.GetShape(GlobalTensorDim::DIM_3) == 1 &&
           (elements == 0 ||
            (tensor.GetStride(GlobalTensorDim::DIM_0) == elements &&
             tensor.GetStride(GlobalTensorDim::DIM_1) == elements &&
             tensor.GetStride(GlobalTensorDim::DIM_2) == elements &&
             tensor.GetStride(GlobalTensorDim::DIM_3) == elements && tensor.GetStride(GlobalTensorDim::DIM_4) == 1));
}

template <typename DstTensor, typename SrcTensor>
PTO_INTERNAL bool TryGetUrmaTransferBytes(DstTensor& dst, SrcTensor& src, uint64_t& bytes)
{
    using Elem = typename SrcTensor::RawDType;
    static_assert(std::is_same_v<Elem, typename DstTensor::RawDType>, "URMA: src/dst element type mismatch");
    static_assert(SrcTensor::layout == DstTensor::layout, "URMA: src/dst layout mismatch");

    const int64_t srcElems = src.GetShape(GlobalTensorDim::DIM_4);
    const int64_t dstElems = dst.GetShape(GlobalTensorDim::DIM_4);
    if (srcElems < 0 || dstElems < srcElems || static_cast<uint64_t>(srcElems) > UINT64_MAX / sizeof(Elem) ||
        !IsUrmaContiguousTensor(src, srcElems) || !IsUrmaContiguousTensor(dst, dstElems) ||
        (srcElems != 0 && (src.data() == nullptr || dst.data() == nullptr))) {
        return false;
    }
    bytes = static_cast<uint64_t>(srcElems) * sizeof(Elem);
    return true;
}

template <bool requestValidated = false>
AICORE inline AsyncEvent UrmaPostSend(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint64_t messageLen, UrmaOpcode opcode,
    const AsyncSession& session, uint32_t peer, uint32_t flags = kUrmaSqeFlagCqe)
{
    const auto& runtime = session.rt.urma;
    if (__builtin_expect(
            runtime.pendingStateMask == 0U && (opcode == UrmaOpcode::WRITE || opcode == UrmaOpcode::READ) &&
                messageLen <= kUrmaMaxWqeTransferBytes,
            1)) {
        AsyncEvent event(0U, DmaEngine::URMA);
        event.urmaJettyBase = static_cast<uint16_t>(session.qpIdxBase);
        if (!requestValidated && !ValidateUrmaSession(session, peer)) {
            event.postFailed = true;
            return event;
        }
        if (messageLen == 0U) {
            return event;
        }
        auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
        const uint32_t slot = UrmaNextSlot(session);
        const uint32_t jetty = session.qpIdxBase + slot;
        const UrmaSqeTemplate& tmpl = ResolveUrmaSqeTemplate(session, info, peer, jetty);
        if (!requestValidated && !UrmaTemplateCoversRemote(tmpl, remoteAddr, messageLen)) {
            event.postFailed = true;
            return event;
        }
        __gm__ UrmaWQCtx* wq = GetWqContextAt(session, peer, jetty);
        __gm__ UrmaCqCtx* cq = GetCqContextAt(session, peer, jetty);
        const uint32_t head = GetUrmaPostedBb(wq, session);
        const uint32_t submitted = GetUrmaSubmittedCqeSequence(wq, session);
        if (!EnsureUrmaRingRoom(session, peer, jetty, wq, cq, {head, submitted, 1U, 1U})) {
            event.postFailed = true;
            return event;
        }
        FillTransferWqeWithFlagsAt(
            wq, tmpl, remoteAddr, localAddr, static_cast<uint32_t>(messageLen), opcode, head, session, flags);
        if (!CommitPostedWqes(wq, head + 1U, submitted + 1U, session)) {
            event.postFailed = true;
            return event;
        }
        session.rt.urma.nextWqeSeq = runtime.nextWqeSeq + 1U;
        SetUrmaEventSlot(event, slot, head + 1U, submitted, submitted + 1U);
        FinishUrmaEvent(event, session, peer);
        return event;
    }
    return UrmaPostSendSlow(remoteAddr, localAddr, messageLen, opcode, session, peer, flags, requestValidated);
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_POST_HPP
