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

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_gather_fast_post.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

enum class UrmaGatherSessionCheck : uint8_t {
    Ready,
    Fallback,
    Failed,
};

AICORE inline UrmaGatherSessionCheck CheckUrmaGatherSession(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    if (qpCount == 0U || qpCount > kUrmaMaxJettiesPerCore || peer >= info->rankCount ||
        session.qpIdxBase + qpCount > UrmaJettyIdxBound(info)) {
        return UrmaGatherSessionCheck::Failed;
    }
    if (qpCount == 1U) {
        const uint32_t jetty = session.qpIdxBase;
        const uint32_t sqDepth = GetWqContextAt(session, peer, jetty)->depth;
        __gm__ UrmaCqCtx* cq = GetCqContextAt(session, peer, jetty);
        const uint32_t cqDepth = cq->depth;
        if (sqDepth == 0U || (sqDepth & (sqDepth - 1U)) != 0U || cqDepth == 0U || (cqDepth & (cqDepth - 1U)) != 0U) {
            return UrmaGatherSessionCheck::Failed;
        }
        return cq->cqConsumer == UrmaCqConsumer::AivSelf ? UrmaGatherSessionCheck::Ready :
                                                           UrmaGatherSessionCheck::Fallback;
    }
    bool externalPoller = false;
    for (uint32_t slot = 0U; slot < qpCount; ++slot) {
        const uint32_t jetty = session.qpIdxBase + slot;
        const uint32_t sqDepth = GetWqContextAt(session, peer, jetty)->depth;
        __gm__ UrmaCqCtx* cq = GetCqContextAt(session, peer, jetty);
        const uint32_t cqDepth = cq->depth;
        if (sqDepth == 0U || (sqDepth & (sqDepth - 1U)) != 0U || cqDepth == 0U || (cqDepth & (cqDepth - 1U)) != 0U) {
            return UrmaGatherSessionCheck::Failed;
        }
        if (cq->cqConsumer != UrmaCqConsumer::AivSelf) {
            externalPoller = true;
        }
    }
    return externalPoller ? UrmaGatherSessionCheck::Fallback : UrmaGatherSessionCheck::Ready;
}

AICORE PTO_INLINE bool PrepareGatherActiveBatchHandoff(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, bool hotImmediateOneCqe, uint32_t firstStageIdx,
    UrmaQueueRuntimeView& runtime, AsyncEvent& batchEvent)
{
    if (session.rt.urma.batchStagedWqeCount == 0U) {
        return true;
    }
    const bool batchPrepared = session.submitMode == AsyncSubmitMode::IMMEDIATE ?
                                   PrepareUrmaBatchHandoff<true>(session, peer, &batchEvent) :
                                   PrepareUrmaBatchHandoff<false>(session, peer, nullptr);
    if (!batchPrepared) {
        PTO_ASSERT(false, "URMA gather one address: pending batch could not be prepared.");
        return false;
    }
    if (hotImmediateOneCqe) {
        return true;
    }
    for (uint32_t slotIdx = 0U; slotIdx < session.cfg.urma.qpCount; ++slotIdx) {
        AdoptUrmaQueueStage(session, runtime.queueStages + firstStageIdx + slotIdx);
    }
    const bool validTransition =
        ValidateUrmaQueueTransition(session, info, runtime.queueStages, session.cfg.urma.cqePolicy, peer);
    PTO_ASSERT(validTransition, "URMA gather one address: policy transition is invalid.");
    return validTransition;
}

// Cold / handoff path used when an active UB contiguous batch must be flushed or spilled after upfront scan,
// or when multi-jetty Final requires per-slot SQE counts up front.
template <bool useSimt, typename Target, typename LocalList>
AICORE __attribute__((noinline)) AsyncEvent SubmitUrmaGatherWithScan(
    const Target& target, const LocalList& sourceSegments, const AsyncSession& session, __gm__ UrmaInfo* info,
    uint32_t peer, bool hotImmediateOneCqe, uint32_t firstStageIdx, UrmaQueueRuntimeView& runtime)
{
    AsyncEvent event{};
    UrmaGatherPayloadScan scan{};
    UrmaGatherFirstSqe<Target::kMaxSges> firstSqe{};
    if (!ScanAndValidateGatherOneAddress<Target>(
            sourceSegments, target.segmentCount, session, info, peer, target.remote, scan, firstSqe)) {
        PTO_ASSERT(false, "URMA gather one address: gather descriptor or ring depth validation failed.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }

    AsyncEvent batchEvent{};
    if (!PrepareGatherActiveBatchHandoff(session, info, peer, hotImmediateOneCqe, firstStageIdx, runtime, batchEvent)) {
        return FailUrmaEvent(batchEvent);
    }

    if (hotImmediateOneCqe) {
        const bool ok = PostUrmaGatherOneAddressDispatch<Target, useSimt, false>(
            sourceSegments, target.segmentCount, session, peer, target.remote, nullptr, scan, firstSqe, event);
        PTO_ASSERT(ok, "URMA gather one address: stateless single-address post failed.");
        return MergeUrmaEvents(session, peer, batchEvent, ok ? event : FailUrmaEvent(event));
    }

    const bool postSucceeded = PostUrmaGatherOneAddressDispatch<Target, useSimt, true>(
        sourceSegments, target.segmentCount, session, peer, target.remote, &runtime, scan, firstSqe, event);
    if (!postSucceeded) {
        PTO_ASSERT(false, "URMA gather one address: staged single-address post failed.");
        return MergeUrmaEvents(session, peer, batchEvent, FailUrmaEvent(event));
    }
    if (session.cfg.urma.cqePolicy != UrmaCqePolicy::NoCqe) {
        event = MergeUrmaEvents(session, peer, batchEvent, event);
    }
    return event;
}

AICORE PTO_INLINE bool PrepareGatherOneAddressStageGroup(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, UrmaQueueRuntimeView& runtime,
    uint32_t& firstStageIdx)
{
    if (!GetUrmaQueueRuntime(session, runtime)) {
        PTO_ASSERT(false, "URMA gather one address: gather runtime is invalid.");
        return false;
    }
    const uint32_t qpCount = session.cfg.urma.qpCount;
    firstStageIdx = UrmaQueueStageIndex(info, peer, 0U, qpCount);
    if (firstStageIdx >= info->gatherQueueStageCapacity || qpCount > info->gatherQueueStageCapacity - firstStageIdx) {
        return false;
    }
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        AdoptUrmaQueueStage(session, runtime.queueStages + firstStageIdx + slotIdx);
    }
    const bool validTransition =
        ValidateUrmaQueueTransition(session, info, runtime.queueStages, session.cfg.urma.cqePolicy, peer);
    PTO_ASSERT(validTransition, "URMA gather one address: policy transition is invalid.");
    return validTransition;
}

template <bool useSimt>
AICORE __attribute__((noinline)) inline AsyncEvent SubmitUrmaGatherPutSlow(
    __gm__ uint8_t* dst, __gm__ const GatherSegment* segs, uint32_t segCount, uint32_t peer,
    const AsyncSession& session)
{
    if (!ValidateUrmaSubmitSession(session) || (segCount != 0U && dst == nullptr)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const auto status = CheckUrmaGatherSession(session, info, peer);
    const bool immediateOneCqe =
        session.submitMode == AsyncSubmitMode::IMMEDIATE && session.cfg.urma.cqePolicy == UrmaCqePolicy::OneCqe;
    const bool hotImmediateOneCqe = immediateOneCqe && (session.rt.urma.pendingStateMask &
                                                        (kUrmaPendingSpilledQueue | kUrmaPendingPublishedNoCqe)) == 0U;
    if (status == UrmaGatherSessionCheck::Failed ||
        (segCount == 0U && immediateOneCqe && (hotImmediateOneCqe || status == UrmaGatherSessionCheck::Fallback))) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    const UrmaRawGatherSourceSegmentList sources{segs};
    const UrmaRegisterGatherTarget target{dst, segCount, peer};
    if (status == UrmaGatherSessionCheck::Fallback) {
        return SubmitUrmaOneAddressPlanned<useSimt>(target, sources, session);
    }
    UrmaQueueRuntimeView runtime{};
    uint32_t firstStageIdx = 0U;
    if (!hotImmediateOneCqe && !PrepareGatherOneAddressStageGroup(session, info, peer, runtime, firstStageIdx)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }

    const uint32_t qpCount = session.cfg.urma.qpCount;
    const bool multiJettyFinal =
        !hotImmediateOneCqe && qpCount > 1U && session.cfg.urma.cqePolicy == UrmaCqePolicy::Final && segCount != 0U;
    if (__builtin_expect(session.rt.urma.batchStagedWqeCount != 0U || multiJettyFinal, 0)) {
        return SubmitUrmaGatherWithScan<useSimt>(
            target, sources, session, info, peer, hotImmediateOneCqe, firstStageIdx, runtime);
    }

    AsyncEvent event{};
    const bool postSucceeded = hotImmediateOneCqe ?
                                   PostUrmaGatherSinglePassDispatch<UrmaRegisterGatherTarget, useSimt, false>(
                                       sources, segCount, session, peer, dst, nullptr, event) :
                                   PostUrmaGatherSinglePassDispatch<UrmaRegisterGatherTarget, useSimt, true>(
                                       sources, segCount, session, peer, dst, &runtime, event);
    if (!postSucceeded) {
        PTO_ASSERT(false, "URMA gather one address: single-address post failed.");
        event = FailUrmaEvent(event);
    }
    return event;
}

// One PUT: local segments are concatenated into dst on a single peer.
// Instantiate the Gather planner only when a kernel calls Gather PUT.
template <DmaEngine engine = DmaEngine::URMA>
AICORE inline AsyncEvent SubmitUrmaGatherPut(
    __gm__ uint8_t* dst, __gm__ const GatherSegment* segs, uint32_t segCount, uint32_t peer,
    const AsyncSession& session)
{
    static_assert(engine == DmaEngine::URMA, "Gather TPUT_ASYNC is supported only by URMA.");
    if (!session.valid || session.engine != DmaEngine::URMA || session.contextGm == nullptr ||
        peer >= reinterpret_cast<__gm__ const UrmaInfo*>(session.contextGm)->rankCount) {
        PTO_ASSERT(false, "URMA gather PUT: session or peer is invalid.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
#if defined(PTO_URMA_GATHER_SIMT_AVAILABLE)
    if (__builtin_expect(session.cfg.urma.gatherUseSimt && segCount != 0U, 0)) {
        return SubmitUrmaGatherPutSlow<true>(dst, segs, segCount, peer, session);
    }
#endif
    if (segCount == 1U) {
        const UrmaRawGatherSourceSegmentList sources{segs};
        const uint64_t transferBytes = sources.GetLengthBytes(0U);
        if (transferBytes == 0U || dst == nullptr) {
            return AsyncEvent::Failed(DmaEngine::URMA);
        }
        __gm__ uint8_t* localAddr = const_cast<__gm__ uint8_t*>(sources.GetLocalAddress(0U));
        return SubmitUrmaContiguous<UrmaOpcode::WRITE>(dst, localAddr, transferBytes, peer, session, true);
    }
    if (__builtin_expect(
            segCount == 0U || dst == nullptr || session.submitMode != AsyncSubmitMode::IMMEDIATE ||
                session.cfg.urma.cqePolicy != UrmaCqePolicy::OneCqe || session.rt.urma.pendingStateMask != 0U ||
                session.cfg.urma.qpCount != 1U,
            0)) {
        return SubmitUrmaGatherPutSlow<false>(dst, segs, segCount, peer, session);
    }
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const UrmaRawGatherSourceSegmentList sources{segs};
    const auto status = CheckUrmaGatherSession(session, info, peer);
    if (status == UrmaGatherSessionCheck::Fallback) {
        return SubmitUrmaOneAddressPlanned<false>(UrmaRegisterGatherTarget{dst, segCount, peer}, sources, session);
    }
    if (status == UrmaGatherSessionCheck::Failed) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    AsyncEvent event{};
    if (!PostUrmaGatherSinglePass<UrmaRegisterGatherTarget, false, false, true>(
            sources, segCount, session, peer, dst, nullptr, event)) {
        PTO_ASSERT(false, "URMA gather one address: stateless single-address post failed.");
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    return event;
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_GATHER_ASYNC_HPP
