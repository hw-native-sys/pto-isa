/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_CONTIGUOUS_DEFER_HPP
#define PTO_COMM_ASYNC_URMA_CONTIGUOUS_DEFER_HPP

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_queue_stage_commit.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

// ============================================================================
// Active session.rt.urma Continuous Single-SGE Batch Engine
// ============================================================================

AICORE inline bool UrmaBatchWqeCount(uint64_t messageLen, uint32_t& wqeCount)
{
    const uint64_t count =
        messageLen / kUrmaMaxWqeTransferBytes + (messageLen % kUrmaMaxWqeTransferBytes == 0U ? 0U : 1U);
    if (count == 0U || count > UINT32_MAX) {
        wqeCount = 0U;
        return false;
    }
    wqeCount = static_cast<uint32_t>(count);
    return true;
}

AICORE inline uint32_t UrmaBatchWqesOnJetty(uint32_t firstSlot, uint32_t wqeCount, uint32_t qpCount, uint32_t jettySlot)
{
    const uint32_t distance = (jettySlot + qpCount - firstSlot) % qpCount;
    if (distance >= wqeCount) {
        return 0U;
    }
    return 1U + (wqeCount - 1U - distance) / qpCount;
}

AICORE inline bool ValidateUrmaBatchPeer(const AsyncSession& session, uint32_t peer)
{
    if (!ValidateUrmaSession(session, peer)) {
        return false;
    }
    const UrmaRuntimeContext& runtimeCtx = session.rt.urma;
    __gm__ const auto* info = reinterpret_cast<__gm__ const UrmaInfo*>(session.contextGm);
    return runtimeCtx.batchStagedWqeCount == 0U || UrmaPeersUseSameQueues(info, runtimeCtx.batchPeer, peer);
}

AICORE PTO_INLINE uint32_t UpdateUrmaBatchBeginCqe(uint32_t& beginCqe, uint32_t completedCqe)
{
    if (static_cast<int32_t>(completedCqe - beginCqe) > 0) {
        beginCqe = completedCqe;
    }
    return beginCqe;
}

AICORE inline bool BatchHasAnyStagedCqe(const UrmaRuntimeContext& runtimeCtx, uint32_t qpCount)
{
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        if ((runtimeCtx.batchActiveSlotMask & (1U << slotIdx)) != 0U && runtimeCtx.stagedCqePerJetty[slotIdx] != 0U) {
            return true;
        }
    }
    return false;
}

AICORE inline AsyncEvent MakeUrmaBatchCompletionEvent(const AsyncSession& session, uint32_t peer)
{
    UrmaRuntimeContext& runtimeCtx = session.rt.urma;
    const UrmaCqePolicy batchPolicy = runtimeCtx.batchCqePolicy;
    if (batchPolicy == UrmaCqePolicy::NoCqe && !BatchHasAnyStagedCqe(runtimeCtx, session.cfg.urma.qpCount)) {
        return AsyncEvent(EncodeHandle(peer, kUrmaNonZeroHandleTarget), DmaEngine::URMA);
    }
    const bool lastCqeOnly = batchPolicy == UrmaCqePolicy::Final;
    AsyncEvent event(0U, DmaEngine::URMA);
    for (uint32_t slotIdx = 0U; slotIdx < session.cfg.urma.qpCount; ++slotIdx) {
        const uint8_t slotBit = static_cast<uint8_t>(1U << slotIdx);
        if ((runtimeCtx.batchActiveSlotMask & slotBit) == 0U) {
            continue;
        }
        const uint32_t jettyIdx = session.qpIdxBase + slotIdx;
        __gm__ const UrmaWQCtx* wq = GetWqContextAt(session, peer, jettyIdx);
        const uint32_t stagedBb = runtimeCtx.stagedWqesPerJetty[slotIdx];
        const uint32_t stagedCqe = runtimeCtx.stagedCqePerJetty[slotIdx];
        const uint32_t targetCqe = GetUrmaSubmittedCqeSequence(wq, session) + stagedCqe;
        const uint32_t completedCqe = GetUrmaCompletedCqeSequence(wq, GetCqContextAt(session, peer, jettyIdx), session);
        uint32_t beginCqe = UpdateUrmaBatchBeginCqe(runtimeCtx.batchBeginCqePerJetty[slotIdx], completedCqe);
        if (lastCqeOnly && targetCqe != beginCqe) {
            beginCqe = targetCqe - 1U;
        }
        if (targetCqe != beginCqe) {
            SetUrmaEventSlot(event, slotIdx, GetUrmaPostedBb(wq, session) + stagedBb, beginCqe, targetCqe);
        }
    }
    FinishUrmaEvent(event, session, peer);
    return event;
}

AICORE inline bool PrepareUrmaBatchWqes(
    const AsyncSession& session, uint32_t peer, uint32_t firstSlot, uint32_t newWqeCount, uint32_t* producerPerJetty)
{
    UrmaRuntimeContext& runtimeCtx = session.rt.urma;
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    for (uint32_t slot = 0U; slot < session.cfg.urma.qpCount; ++slot) {
        const uint32_t newOnJetty = UrmaBatchWqesOnJetty(firstSlot, newWqeCount, session.cfg.urma.qpCount, slot);
        if (newOnJetty == 0U) {
            continue;
        }
        const uint32_t jetty = session.qpIdxBase + slot;
        __gm__ UrmaWQCtx* wq = GetWqContextAt(session, peer, jetty);
        __gm__ UrmaCqCtx* cq = GetCqContextAt(session, peer, jetty);
        const uint32_t stagedBb = runtimeCtx.stagedWqesPerJetty[slot];
        const uint32_t stagedCqe = runtimeCtx.stagedCqePerJetty[slot];
        const uint32_t newCqe = UrmaPayloadCqeCount(policy, newOnJetty);
        const uint32_t reqBb = policy == UrmaCqePolicy::NoCqe ? newOnJetty + 1U : newOnJetty;
        const uint32_t reqCqe = policy == UrmaCqePolicy::NoCqe ? 1U : newCqe;
        if (stagedBb > wq->depth || reqBb > wq->depth - stagedBb || stagedCqe > cq->depth ||
            reqCqe > cq->depth - stagedCqe) {
            return false;
        }

        const uint32_t producer = GetUrmaPostedBb(wq, session) + stagedBb;
        if (!EnsureUrmaRingRoom(
                session, peer, jetty, wq, cq,
                {producer, GetUrmaSubmittedCqeSequence(wq, session) + stagedCqe, reqBb, reqCqe})) {
            return false;
        }
        producerPerJetty[slot] = producer;
    }
    return true;
}

AICORE inline void FillUrmaBatchWqes(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint64_t messageLen, const AsyncSession& session,
    uint32_t peer, uint32_t firstSlot, uint32_t newWqeCount, uint32_t* producerPerJetty, UrmaOpcode opcode)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    UrmaRuntimeContext& runtimeCtx = session.rt.urma;
    const uint32_t qpCount = session.cfg.urma.qpCount;
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    uint32_t slot = firstSlot;
    uint64_t offset = 0U;
    for (uint32_t index = 0U; index < newWqeCount; ++index) {
        const uint32_t physicalJetty = session.qpIdxBase + slot;
        __gm__ UrmaWQCtx* wq = GetWqContextAt(session, peer, physicalJetty);
        const UrmaSqeTemplate& tmpl = ResolveUrmaSqeTemplate(session, info, peer, physicalJetty);
        const uint64_t remaining = messageLen - offset;
        const uint32_t chunk =
            static_cast<uint32_t>(remaining < kUrmaMaxWqeTransferBytes ? remaining : kUrmaMaxWqeTransferBytes);
        const bool lastOnQueue = (newWqeCount - index) <= qpCount;
        const uint32_t flags =
            policy == UrmaCqePolicy::OneCqe ? kUrmaSqeFlagCqe : UrmaPayloadFlags(policy, lastOnQueue);
        FillTransferWqeWithFlagsAt(
            wq, tmpl, remoteAddr + offset, localAddr + offset, chunk, opcode, producerPerJetty[slot], session, flags);
        ++producerPerJetty[slot];
        const uint8_t bit = static_cast<uint8_t>(1U << slot);
        if ((runtimeCtx.batchActiveSlotMask & bit) == 0U) {
            runtimeCtx.batchBeginCqePerJetty[slot] = GetUrmaSubmittedCqeSequence(wq, session);
        }
        runtimeCtx.stagedWqesPerJetty[slot] += 1U;
        if ((flags & kUrmaSqeFlagCqe) != 0U) {
            runtimeCtx.stagedCqePerJetty[slot] += 1U;
            runtimeCtx.batchTailNoCqeMask = static_cast<uint8_t>(runtimeCtx.batchTailNoCqeMask & ~bit);
        } else {
            runtimeCtx.batchTailNoCqeMask |= bit;
        }
        runtimeCtx.batchLastPeerPerJetty[slot] = peer;
        runtimeCtx.batchActiveSlotMask |= bit;
        offset += chunk;
        slot = slot + 1U == qpCount ? 0U : slot + 1U;
    }
}

AICORE PTO_INLINE void RecordUrmaBatchOperation(
    UrmaRuntimeContext& runtimeCtx, uint32_t peer, uint32_t newWqeCount, UrmaCqePolicy cqePolicy)
{
    runtimeCtx.batchPeer = peer;
    runtimeCtx.batchCqePolicy = cqePolicy;
    runtimeCtx.batchStagedWqeCount += newWqeCount;
    runtimeCtx.batchStagedOperationCount += 1U;
    runtimeCtx.nextWqeSeq += newWqeCount;
    runtimeCtx.batchUnpublishedEndWqeSeq = runtimeCtx.nextWqeSeq;
    runtimeCtx.pendingStateMask |= kUrmaPendingActiveBatch;
}

AICORE __attribute__((noinline)) inline bool InitSingleJettyDeferArena(const AsyncSession& session, uint32_t peer)
{
    auto& runtimeCtx = session.rt.urma;
    auto& staging = runtimeCtx.staging;
    if (staging.stagedBbCount != 0U || !ValidateUrmaBatchPeer(session, peer)) {
        return false;
    }

    const uint32_t jettyIdx = session.qpIdxBase;
    auto* wq = GetWqContextAt(session, peer, jettyIdx);
    auto* cq = GetCqContextAt(session, peer, jettyIdx);
    if (wq->wqeShiftSize != kUrmaWqebbShift || cq->cqConsumer != UrmaCqConsumer::AivSelf) {
        return false;
    }
    const uint32_t head = GetUrmaPostedBb(wq, session);
    const uint32_t submitted = GetUrmaSubmittedCqeSequence(wq, session);
    const uint32_t usedBb = head - GetUrmaCompletedBb(wq, session);
    const uint32_t usedCqe = submitted - GetUrmaCompletedCqeSequence(wq, cq, session);
    if (usedBb >= wq->depth || usedCqe >= cq->depth) {
        return false;
    }

#ifndef __CPU_SIM
    if (session.tmpBufAddr != nullptr && session.tmpBufSize >= kUrmaBbSizeBytes) {
        staging.sqBaseAddr = wq->bufAddr;
        staging.sqDepth = wq->depth;
        staging.sqBbSizeBytes = kUrmaBbSizeBytes;
        staging.firstHead = head;
    }
#endif
    runtimeCtx.batchUbCompletedCqe = &cq->completedCqe;
    runtimeCtx.batchUbFirstCqe = submitted;
    runtimeCtx.batchUbMaxBb = wq->depth - usedBb;
    runtimeCtx.batchUbMaxCqe = cq->depth - usedCqe;
    runtimeCtx.batchUbLimit = session.batchSize;
    runtimeCtx.batchFirstStagedWqeSeq = runtimeCtx.nextWqeSeq;
    if (runtimeCtx.batchActiveSlotMask == 0U) {
        runtimeCtx.batchBeginCqePerJetty[0] = submitted;
        runtimeCtx.batchActiveSlotMask = 1U;
    }
    return true;
}

AICORE PTO_INLINE bool CanStageSingleJettyDefer(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, uint64_t messageLen)
{
    const auto& runtimeCtx = session.rt.urma;
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    const bool basicOk = session.batchSize >= kUrmaMinDeferBatchSize && messageLen != 0U &&
                         messageLen <= kUrmaMaxWqeTransferBytes && runtimeCtx.batchStagedWqeCount != UINT32_MAX &&
                         !(policy == UrmaCqePolicy::OneCqe && runtimeCtx.batchTailNoCqeMask != 0U);
    if (!basicOk) {
        return false;
    }
    if (runtimeCtx.batchStagedWqeCount == 0U) {
        return peer < info->rankCount;
    }
    return peer == runtimeCtx.batchPeer ||
           (peer < info->rankCount && UrmaPeersUseSameQueues(info, runtimeCtx.batchPeer, peer));
}

AICORE PTO_INLINE void WriteSingleJettyDeferSlot(
    const AsyncSession& session, uint32_t peer, uint32_t jettyIdx, const UrmaSqeTemplate& sqeTemplate,
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint32_t bytes, UrmaOpcode opcode, uint32_t head,
    uint32_t flags)
{
#ifndef __CPU_SIM
    auto& staging = session.rt.urma.staging;
    const uint32_t ubCapacity = session.tmpBufAddr != nullptr ? (session.tmpBufSize / kUrmaBbSizeBytes) : 0U;
    if (ubCapacity != 0U) {
        if (staging.stagedBbCount == 0U) {
            // Nothing is staged, so scratch was released after the previous move.
            ForgetReleasedUrmaStagingHeaders(session);
        } else if (staging.stagedBbCount >= ubCapacity) {
            // Spill full UB slice to SQ without ringing doorbell; batch continues in UB.
            FlushUrmaStagedWqes(session);
        }
        if (staging.stagedBbCount == 0U && staging.sqBaseAddr == 0U) {
            auto* wq = GetWqContextAt(session, peer, jettyIdx);
            staging.sqBaseAddr = wq->bufAddr;
            staging.sqDepth = wq->depth;
            staging.sqBbSizeBytes = kUrmaBbSizeBytes;
            staging.firstHead = head;
        }
        auto* ubSlotWords =
            reinterpret_cast<__ubuf__ uint64_t*>(session.tmpBufAddr) + staging.stagedBbCount * kUrmaWordsPerBb;
        ++staging.stagedBbCount;
        WriteUrmaStagedTransfer(
            ubSlotWords, sqeTemplate, remoteAddr, localAddr, bytes, opcode, head, session, flags, staging.sqDepth);
        return;
    }
#endif
    auto* wq = GetWqContextAt(session, peer, jettyIdx);
    __gm__ uint8_t* wqeAddr =
        reinterpret_cast<__gm__ uint8_t*>(wq->bufAddr + kUrmaBbSizeBytes * (head & (wq->depth - 1U)));
    FillTransferWqeWithFlags(
        wqeAddr, sqeTemplate, remoteAddr, localAddr, bytes, opcode, head, wq->depth, sqeTemplate.localTokenId, flags);
    DcciCachelines(wqeAddr, kUrmaSqeSizeBytes + kUrmaSgeSizeBytes);
    session.rt.urma.scalarSqPending = 1U;
}

AICORE PTO_INLINE uint32_t
SelectSingleJettyDeferHead(const AsyncSession& session, uint32_t peer, uint32_t jettyIdx, uint32_t stagedBbCount)
{
    const auto& staging = session.rt.urma.staging;
    if (staging.stagedBbCount != 0U) {
        return staging.firstHead + staging.stagedBbCount;
    }
    if (stagedBbCount == 0U && staging.sqBaseAddr != 0U) {
        return staging.firstHead;
    }
    return GetUrmaPostedBb(GetWqContextAt(session, peer, jettyIdx), session) + stagedBbCount;
}

AICORE PTO_INLINE AsyncEvent MakeSingleJettyDeferEvent(
    const AsyncSession& session, uint32_t peer, UrmaCqePolicy policy, uint32_t head, uint32_t nextStagedCqe)
{
    auto& runtimeCtx = session.rt.urma;
    if (policy == UrmaCqePolicy::NoCqe && nextStagedCqe == 0U) {
        return AsyncEvent(EncodeHandle(peer, kUrmaNonZeroHandleTarget), DmaEngine::URMA);
    }
    AsyncEvent event(0U, DmaEngine::URMA);
    const uint32_t targetCqe = runtimeCtx.batchUbFirstCqe + nextStagedCqe;
    const uint32_t completedCqe =
        policy == UrmaCqePolicy::Final ?
            0U :
            (UsesUrmaSharedJfc(session) ? GetUrmaCompletedCqeSequence(
                                              GetWqContextAt(session, peer, session.qpIdxBase),
                                              GetCqContextAt(session, peer, session.qpIdxBase), session) :
                                          *runtimeCtx.batchUbCompletedCqe);
    const uint32_t beginCqe = policy == UrmaCqePolicy::Final ?
                                  (targetCqe - 1U) :
                                  UpdateUrmaBatchBeginCqe(runtimeCtx.batchBeginCqePerJetty[0], completedCqe);
    SetUrmaEventSlot(event, 0U, head + 1U, beginCqe, targetCqe);
    FinishUrmaEvent(event, session, peer);
    return event;
}

// Fast single-jetty DEFER engine supporting MTE3 UB staging and Scalar direct fill,
// OneCqe / NoCqe / Final policies, batchSize == UINT32_MAX (spilling full UB slices
// to SQ without doorbell), and SHARED_POOL cross-peer batches.
AICORE PTO_INLINE bool TryStageUrmaSingleJettyDefer(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint64_t messageLen, const AsyncSession& session,
    uint32_t peer, UrmaOpcode opcode, AsyncEvent& event)
{
    auto& runtimeCtx = session.rt.urma;
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const uint32_t jettyIdx = session.qpIdxBase;
    const UrmaSqeTemplate& sqeTemplate = ResolveUrmaSqeTemplate(session, info, peer, jettyIdx);
    if (!UrmaTemplateCoversRemote(sqeTemplate, remoteAddr, messageLen)) {
        event = AsyncEvent::Failed(DmaEngine::URMA);
        return true;
    }

    const uint32_t stagedBbCount = runtimeCtx.stagedWqesPerJetty[0];
    if (stagedBbCount == 0U) {
        if (!InitSingleJettyDeferArena(session, peer)) {
            return false;
        }
    } else if (
        runtimeCtx.batchUbLimit == 0U || runtimeCtx.batchStagedOperationCount >= runtimeCtx.batchUbLimit ||
        runtimeCtx.batchUnpublishedEndWqeSeq != runtimeCtx.nextWqeSeq) {
        return false;
    }

    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    const uint32_t flags = policy == UrmaCqePolicy::OneCqe ? kUrmaSqeFlagCqe : UrmaPayloadFlags(policy, true);
    const bool emitsCqe = (flags & kUrmaSqeFlagCqe) != 0U;
    const uint32_t nextStagedBb = stagedBbCount + 1U;
    const uint32_t nextStagedCqe = runtimeCtx.stagedCqePerJetty[0] + (emitsCqe ? 1U : 0U);
    const uint32_t requiredBbCount = emitsCqe ? nextStagedBb : (nextStagedBb + kUrmaClosingNopBbCount);
    const uint32_t requiredCqeCount = emitsCqe ? nextStagedCqe : (nextStagedCqe + 1U);
    if (requiredBbCount > runtimeCtx.batchUbMaxBb || requiredCqeCount > runtimeCtx.batchUbMaxCqe) {
        return false;
    }

    const uint32_t head = SelectSingleJettyDeferHead(session, peer, jettyIdx, stagedBbCount);
    WriteSingleJettyDeferSlot(
        session, peer, jettyIdx, sqeTemplate, remoteAddr, localAddr, static_cast<uint32_t>(messageLen), opcode, head,
        flags);

    runtimeCtx.stagedWqesPerJetty[0] = nextStagedBb;
    runtimeCtx.stagedCqePerJetty[0] = nextStagedCqe;
    runtimeCtx.batchLastPeerPerJetty[0] = peer;
    runtimeCtx.batchTailNoCqeMask = emitsCqe ? 0U : 1U;
    RecordUrmaBatchOperation(runtimeCtx, peer, 1U, policy);
    event = MakeSingleJettyDeferEvent(session, peer, policy, head, nextStagedCqe);
    return true;
}

// The caller has ruled out staged queues and open NoCqe prefixes for this group.
AICORE inline AsyncEvent StageUrmaContiguous(
    __gm__ uint8_t* remoteAddr, __gm__ uint8_t* localAddr, uint64_t messageLen, const AsyncSession& session,
    uint32_t peer, UrmaOpcode opcode = UrmaOpcode::WRITE)
{
    UrmaRuntimeContext& runtimeCtx = session.rt.urma;
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const bool singleJetty =
        session.valid && session.engine == DmaEngine::URMA && info != nullptr && session.cfg.urma.qpCount == 1U;
    const bool trySingle = singleJetty && CanStageSingleJettyDefer(session, info, peer, messageLen);
    if (trySingle) {
        AsyncEvent event{};
        if (TryStageUrmaSingleJettyDefer(remoteAddr, localAddr, messageLen, session, peer, opcode, event)) {
            return event;
        }
    }
    if (!ValidateUrmaBatchPeer(session, peer)) {
        PTO_ASSERT(false, "URMA deferred batch: invalid session or peer changed within one logical batch.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    if (session.cfg.urma.cqePolicy == UrmaCqePolicy::OneCqe && runtimeCtx.batchTailNoCqeMask != 0U) {
        PTO_ASSERT(false, "URMA deferred batch: OneCqe cannot follow an unclosed NoCqe prefix.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }

    uint32_t newWqeCount = 0U;
    if (!UrmaBatchWqeCount(messageLen, newWqeCount) || runtimeCtx.batchStagedWqeCount > UINT32_MAX - newWqeCount) {
        PTO_ASSERT(false, "URMA deferred batch: invalid transfer size or WQE count overflow.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    const uint32_t firstStagedSeq =
        runtimeCtx.batchStagedWqeCount == 0U ? runtimeCtx.nextWqeSeq : runtimeCtx.batchFirstStagedWqeSeq;
    const uint32_t firstSlot = UrmaFastMod(firstStagedSeq + runtimeCtx.batchStagedWqeCount, session.cfg.urma.qpCount);
    if (!trySingle && !UrmaTemplateCoversRemoteChunks(session, info, peer, remoteAddr, messageLen, firstSlot)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    if (singleJetty) {
        runtimeCtx.batchUbLimit = 0U;
    }
    uint32_t producerPerJetty[kUrmaMaxJettiesPerCore]{};
    if (!PrepareUrmaBatchWqes(session, peer, firstSlot, newWqeCount, producerPerJetty)) {
        PTO_ASSERT(false, "URMA deferred batch: batch exceeds WQ/CQ capacity or completion polling failed.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    if (runtimeCtx.batchStagedWqeCount == 0U) {
        runtimeCtx.batchFirstStagedWqeSeq = firstStagedSeq;
    }
    FillUrmaBatchWqes(
        remoteAddr, localAddr, messageLen, session, peer, firstSlot, newWqeCount, producerPerJetty, opcode);
    RecordUrmaBatchOperation(runtimeCtx, peer, newWqeCount, session.cfg.urma.cqePolicy);
    return MakeUrmaBatchCompletionEvent(session, peer);
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_CONTIGUOUS_DEFER_HPP
