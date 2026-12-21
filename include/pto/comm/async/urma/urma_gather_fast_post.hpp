/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_GATHER_FAST_POST_HPP
#define PTO_COMM_ASYNC_URMA_GATHER_FAST_POST_HPP

// Fast Gather post: write each WQE while reading its descriptors.
// urma_gather_post.hpp scans the list and reserves queue slots first.

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_gather_post.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

enum class UrmaEmptyFinalCheck : uint8_t {
    Ready,
    NeedBackpressure,
    InvalidPeer,
};

template <bool singleJetty>
AICORE PTO_INLINE UrmaEmptyFinalCheck CheckEmptyFinalSinglePassRoom(
    const AsyncSession& session, __gm__ UrmaInfo* info, UrmaQueueRuntimeView* runtime, uint32_t peer,
    uint32_t firstStageIdx, __gm__ UrmaWQCtx* singleWq, __gm__ UrmaCqCtx* singleCq)
{
    const uint32_t qpCount = singleJetty ? 1U : session.cfg.urma.qpCount;
    const uint32_t baseJetty = session.qpIdxBase;
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        auto* stage = runtime->queueStages + firstStageIdx + slotIdx;
        if (stage->initialized == 0U || !UrmaQueueNeedsClosingNop(stage, false, session.rt.urma.sessionEpoch)) {
            continue;
        }
        const uint32_t stagePeer = info->layout == UrmaLayout::SHARED_POOL ? stage->lastPeer : peer;
        if (stagePeer >= info->rankCount) {
            return UrmaEmptyFinalCheck::InvalidPeer;
        }
        const uint32_t jettyIdx = singleJetty ? baseJetty : (baseJetty + slotIdx);
        auto* wq = (singleJetty && stagePeer == peer) ? singleWq : GetWqContextAt(session, stagePeer, jettyIdx);
        auto* cq = (singleJetty && stagePeer == peer) ? singleCq : GetCqContextAt(session, stagePeer, jettyIdx);
        if (!HasUrmaQueueCapacity(wq, cq, {stage->nextBbSequence, stage->nextCqeSequence, 1U, 1U}, session)) {
            return UrmaEmptyFinalCheck::NeedBackpressure;
        }
    }
    return UrmaEmptyFinalCheck::Ready;
}

template <typename Target, bool useSimt, bool useStage, bool singleJetty>
struct UrmaSinglePassContext {
    __gm__ UrmaWQCtx* singleWq = nullptr;
    __gm__ UrmaCqCtx* singleCq = nullptr;
    uint64_t singleMemBegin = 0U;
    uint64_t singleMemEnd = 0U;
    const UrmaSqeTemplate* singleTemplate = nullptr;
    __gm__ UrmaWQCtx* slotWq[singleJetty ? 1U : kUrmaMaxJettiesPerCore]{};
    __gm__ UrmaCqCtx* slotCq[singleJetty ? 1U : kUrmaMaxJettiesPerCore]{};
    uint64_t slotMemBegin[singleJetty ? 1U : kUrmaMaxJettiesPerCore]{};
    uint64_t slotMemEnd[singleJetty ? 1U : kUrmaMaxJettiesPerCore]{};
    UrmaSqeTemplate slotTemplate[(singleJetty || useSimt) ? 1U : kUrmaMaxJettiesPerCore]{};
    UrmaOneAddressSlotState slots[singleJetty ? 1U : kUrmaMaxJettiesPerCore]{};
};

template <typename Target, bool useSimt, bool useStage, bool singleJetty>
AICORE PTO_INLINE void InitSinglePassSingleJettyContext(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, uint32_t sourceSegmentCount,
    UrmaSinglePassContext<Target, useSimt, useStage, singleJetty>& ctx)
{
    if constexpr (singleJetty) {
        const uint32_t baseJetty = session.qpIdxBase;
        ctx.singleWq = GetWqContextAt(session, peer, baseJetty);
        ctx.singleCq = GetCqContextAt(session, peer, baseJetty);
        if (sourceSegmentCount != 0U) {
            if constexpr (useSimt) {
                const auto* mem = GetRemoteMemInfo(info, peer, baseJetty);
                ctx.singleMemBegin = mem->addr;
                ctx.singleMemEnd = ctx.singleMemBegin + mem->len;
            } else {
                ctx.singleTemplate = &ResolveUrmaSqeTemplate(session, info, peer, baseJetty);
                ctx.singleMemBegin = ctx.singleTemplate->remoteAddr;
                ctx.singleMemEnd = ctx.singleMemBegin + ctx.singleTemplate->remoteLen;
            }
        }
    }
}

template <typename Target, bool useSimt, bool useStage, bool singleJetty>
AICORE PTO_INLINE void EnsureSinglePassSlotInitialized(
    const AsyncSession& session, __gm__ UrmaInfo* info, UrmaQueueRuntimeView* runtime, uint32_t peer,
    uint32_t firstStageIdx, uint32_t slotIdx, uint32_t jettyIdx,
    UrmaSinglePassContext<Target, useSimt, useStage, singleJetty>& ctx, UrmaOneAddressSlotState& slotState,
    __gm__ UrmaWQCtx*& wq, __gm__ UrmaCqCtx*& cq)
{
    wq = ctx.singleWq;
    cq = ctx.singleCq;
    if (slotState.used != 0U) {
        if constexpr (!singleJetty) {
            wq = ctx.slotWq[slotIdx];
            cq = ctx.slotCq[slotIdx];
        }
        return;
    }
    if constexpr (!singleJetty) {
        wq = GetWqContextAt(session, peer, jettyIdx);
        cq = GetCqContextAt(session, peer, jettyIdx);
        __gm__ UrmaMemInfo* remoteMem = GetRemoteMemInfo(info, peer, jettyIdx);
        ctx.slotWq[slotIdx] = wq;
        ctx.slotCq[slotIdx] = cq;
        ctx.slotMemBegin[slotIdx] = remoteMem->addr;
        ctx.slotMemEnd[slotIdx] = ctx.slotMemBegin[slotIdx] + remoteMem->len;
        if constexpr (!useSimt) {
            BuildUrmaSqeTemplate(remoteMem, 1U, ctx.slotTemplate[slotIdx]);
        }
    }
    if constexpr (useStage) {
        const auto* stage = runtime->queueStages + firstStageIdx + slotIdx;
        const bool useProducer = stage->initialized == 0U || (stage->state == UrmaQueueState::Clean &&
                                                              stage->nextBbSequence == stage->publishedBbSequence);
        slotState.pendingHead = useProducer ? GetUrmaPostedBb(wq, session) : stage->nextBbSequence;
        slotState.beginCqe = useProducer ? GetUrmaSubmittedCqeSequence(wq, session) : stage->publishedCqeSequence;
        slotState.submittedWqeCount = useProducer ? slotState.beginCqe : stage->nextCqeSequence;
        slotState.peer = peer;
    } else {
        slotState.pendingHead = GetUrmaPostedBb(wq, session);
        slotState.announcedHead = slotState.pendingHead;
        slotState.beginCqe = GetUrmaSubmittedCqeSequence(wq, session);
        slotState.submittedWqeCount = slotState.beginCqe;
    }
    slotState.used = 1U;
}

template <bool useSimt, bool singleJetty>
AICORE PTO_INLINE void EmitSinglePassGatherGroup(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, uint32_t slotIdx, uint32_t jettyIdx,
    __gm__ UrmaWQCtx* wq, const UrmaSqeTemplate* singleTemplate, const UrmaSqeTemplate* slotTemplate,
    uint64_t remoteAddrVal, uint32_t bbSequence, uint32_t flags, const UrmaGatherSqeGroup& group,
    const uint64_t* localSegAddrs, const uint32_t* localSegLens, __ubuf__ UrmaGatherSimtWqe* simtWave,
    uint32_t& waveSize)
{
    if constexpr (useSimt) {
        StageUrmaGatherAddressWqe(simtWave[waveSize++], group, remoteAddrVal, bbSequence, jettyIdx, flags);
        if (waveSize == UrmaSimtWaveCapacity(session)) {
            LaunchUrmaGatherAddressWave(simtWave, info, peer, waveSize, session.syncId);
        }
    } else {
        const UrmaSqeTemplate& baseTemplate = singleJetty ? *singleTemplate : slotTemplate[slotIdx];
        WriteUrmaGatherSqeWithTemplate(
            wq, UrmaSqeTemplateWithSgeCount(baseTemplate, group.segmentCount),
            reinterpret_cast<__gm__ uint8_t*>(remoteAddrVal), localSegAddrs, localSegLens, group.segmentCount,
            bbSequence, session, flags);
    }
}

enum class UrmaSinglePassFillStatus : uint8_t {
    Done,
    Backpressure,
    Failed,
};

template <typename Target, bool useSimt, typename LocalList>
AICORE PTO_INLINE bool CollectSinglePassStep(
    const LocalList& sourceSegments, uint32_t sourceSegmentCount, uint64_t remoteBaseAddress, uint64_t destinationBytes,
    uint32_t sqeOrdinal, uint32_t& nextSegment, uint32_t& nextOffset, UrmaGatherSqeGroup& group,
    uint64_t* localSegAddrs, uint32_t* localSegLens, __ubuf__ UrmaGatherSimtWqe* wave)
{
    const bool grouped =
        useSimt ?
            CollectUrmaGatherSqeGroup<Target, true>(
                sourceSegments, sourceSegmentCount, nextSegment, nextOffset, group, true, wave->addrs, wave->lengths) :
            CollectUrmaGatherSqeGroup<Target, true>(
                sourceSegments, sourceSegmentCount, nextSegment, nextOffset, group, true, localSegAddrs, localSegLens);
    return grouped && group.byteCount <= UINT64_MAX - destinationBytes &&
           destinationBytes <= UINT64_MAX - remoteBaseAddress && sqeOrdinal != UINT32_MAX;
}

template <typename Target, bool useSimt, bool useStage, bool singleJetty>
AICORE PTO_INLINE UrmaSinglePassFillStatus CheckAndEmitSinglePassGroup(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, uint32_t firstStageIdx, uint32_t slotIdx,
    uint64_t remoteAddrVal, bool lastSqe, const UrmaGatherSqeGroup& group, const uint64_t* localSegAddrs,
    const uint32_t* localSegLens, UrmaQueueRuntimeView* runtime,
    UrmaSinglePassContext<Target, useSimt, useStage, singleJetty>& ctx, __ubuf__ UrmaGatherSimtWqe* simtWave,
    uint32_t& waveSize)
{
    const uint32_t jettyIdx = singleJetty ? session.qpIdxBase : (session.qpIdxBase + slotIdx);
    auto& slotState = ctx.slots[singleJetty ? 0U : slotIdx];
    __gm__ UrmaWQCtx* wq = nullptr;
    __gm__ UrmaCqCtx* cq = nullptr;
    EnsureSinglePassSlotInitialized<Target, useSimt, useStage, singleJetty>(
        session, info, runtime, peer, firstStageIdx, slotIdx, jettyIdx, ctx, slotState, wq, cq);

    const UrmaCqePolicy policy = useStage ? session.cfg.urma.cqePolicy : UrmaCqePolicy::OneCqe;
    const uint32_t bbCount = UrmaGatherBbCount(group.segmentCount);
    const uint32_t flags = useStage ? UrmaPayloadFlags(policy, lastSqe) : kUrmaSqeFlagCqe;
    const bool emitsCqe = (flags & kUrmaSqeFlagCqe) != 0U;
    const uint32_t requiredBb = UrmaRequiredStageBb(policy, bbCount);
    const uint32_t requiredCqe = UrmaRequiredStageCqe(policy, static_cast<uint32_t>(emitsCqe));
    const uint64_t memBegin = singleJetty ? ctx.singleMemBegin : ctx.slotMemBegin[slotIdx];
    const uint64_t memEnd = singleJetty ? ctx.singleMemEnd : ctx.slotMemEnd[slotIdx];
    if (!UrmaRemoteBoundsValid(memBegin, memEnd, remoteAddrVal, group.byteCount) || requiredBb > wq->depth ||
        requiredCqe > cq->depth) {
        DiscardPeerUbStaging(session, peer);
        return UrmaSinglePassFillStatus::Failed;
    }
    if (__builtin_expect(
            !HasUrmaQueueCapacity(
                wq, cq, {slotState.pendingHead, slotState.submittedWqeCount, requiredBb, requiredCqe}, session),
            0)) {
        DiscardPeerUbStaging(session, peer);
        return UrmaSinglePassFillStatus::Backpressure;
    }

    EmitSinglePassGatherGroup<useSimt, singleJetty>(
        session, info, peer, slotIdx, jettyIdx, wq, ctx.singleTemplate, ctx.slotTemplate, remoteAddrVal,
        slotState.pendingHead, flags, group, localSegAddrs, localSegLens, simtWave, waveSize);
    slotState.pendingHead += bbCount;
    slotState.submittedWqeCount += emitsCqe ? 1U : 0U;
    return UrmaSinglePassFillStatus::Done;
}

template <typename Target, bool useSimt, bool useStage, bool singleJetty, typename LocalList>
AICORE PTO_INLINE UrmaSinglePassFillStatus FillSinglePassGatherLoop(
    const LocalList& sourceSegments, uint32_t sourceSegmentCount, const AsyncSession& session, __gm__ UrmaInfo* info,
    uint32_t peer, uint64_t remoteBaseAddress, uint32_t firstStageIdx, UrmaQueueRuntimeView* runtime,
    UrmaSinglePassContext<Target, useSimt, useStage, singleJetty>& ctx, __ubuf__ UrmaGatherSimtWqe* simtWave,
    uint32_t& waveSize, uint32_t& sqeOrdinal)
{
    const uint32_t qpCount = singleJetty ? 1U : session.cfg.urma.qpCount;
    uint32_t segmentIndex = 0U;
    uint32_t segmentOffset = 0U;
    uint64_t destinationBytes = 0U;
    uint32_t slotIdx = singleJetty ? 0U : UrmaFastMod(session.rt.urma.nextWqeSeq, qpCount);

    while (segmentIndex < sourceSegmentCount) {
        UrmaGatherSqeGroup group{};
        uint32_t nextSegment = segmentIndex;
        uint32_t nextOffset = segmentOffset;
        [[maybe_unused]] uint64_t localSegAddrs[Target::kMaxSges]{};
        [[maybe_unused]] uint32_t localSegLens[Target::kMaxSges]{};
        if (!CollectSinglePassStep<Target, useSimt>(
                sourceSegments, sourceSegmentCount, remoteBaseAddress, destinationBytes, sqeOrdinal, nextSegment,
                nextOffset, group, localSegAddrs, localSegLens, useSimt ? simtWave + waveSize : nullptr)) {
            DiscardPeerUbStaging(session, peer);
            return UrmaSinglePassFillStatus::Failed;
        }
        const UrmaSinglePassFillStatus stepStatus = CheckAndEmitSinglePassGroup<Target, useSimt, useStage, singleJetty>(
            session, info, peer, firstStageIdx, slotIdx, remoteBaseAddress + destinationBytes,
            nextSegment == sourceSegmentCount && nextOffset == 0U, group, localSegAddrs, localSegLens, runtime, ctx,
            simtWave, waveSize);
        if (stepStatus != UrmaSinglePassFillStatus::Done) {
            return stepStatus;
        }
        if constexpr (!singleJetty) {
            slotIdx = slotIdx + 1U == qpCount ? 0U : slotIdx + 1U;
        }
        destinationBytes += group.byteCount;
        ++sqeOrdinal;
        segmentIndex = nextSegment;
        segmentOffset = nextOffset;
    }
    return UrmaSinglePassFillStatus::Done;
}

template <typename Target, bool useSimt, bool useStage, bool singleJetty>
AICORE PTO_INLINE bool FinishSinglePassSubmission(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, uint32_t firstStageIdx,
    UrmaQueueRuntimeView* runtime, UrmaSinglePassContext<Target, useSimt, useStage, singleJetty>& ctx,
    __ubuf__ UrmaGatherSimtWqe* simtWave, uint32_t& waveSize, uint32_t sqeOrdinal, AsyncEvent& event)
{
    if constexpr (useSimt) {
        LaunchUrmaGatherAddressWave(simtWave, info, peer, waveSize, session.syncId);
    }
    if constexpr (useStage) {
        const bool ok = FinishUrmaOneAddressStages<singleJetty, true>(
            session, info, *runtime, peer, firstStageIdx, sqeOrdinal, ctx.slots, event, ctx.singleWq);
        if (!ok) {
            DiscardPeerUbStaging(session, peer);
        }
        return ok;
    }
    return CommitGatherOneAddressDirect<singleJetty>(
        session, peer, ctx.singleWq, ctx.slots, sqeOrdinal, event, ctx.slotWq);
}

// Single-pass Gather WRITE fast path when no active UB contiguous batch needs to be flushed or spilled.
template <typename Target, bool useSimt, bool useStage, bool singleJetty, typename LocalList>
AICORE __attribute__((noinline)) bool PostUrmaGatherSinglePass(
    const LocalList& sourceSegments, uint32_t sourceSegmentCount, const AsyncSession& session, uint32_t peer,
    __gm__ uint8_t* remoteBase, UrmaQueueRuntimeView* runtime, AsyncEvent& event)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const uint32_t qpCount = singleJetty ? 1U : session.cfg.urma.qpCount;
    const uint32_t firstStageIdx = useStage ? UrmaQueueStageIndex(info, peer, 0U, qpCount) : 0U;
    if constexpr (useSimt) {
        FlushUrmaStagedWqes(session);
        session.rt.urma.stagingPrefilledBbCount = 0U;
    }

    UrmaSinglePassContext<Target, useSimt, useStage, singleJetty> ctx{};
    InitSinglePassSingleJettyContext(session, info, peer, sourceSegmentCount, ctx);

    if constexpr (useStage) {
        if (sourceSegmentCount == 0U && session.cfg.urma.cqePolicy == UrmaCqePolicy::Final) {
            const UrmaEmptyFinalCheck emptyCheck = CheckEmptyFinalSinglePassRoom<singleJetty>(
                session, info, runtime, peer, firstStageIdx, ctx.singleWq, ctx.singleCq);
            if (emptyCheck == UrmaEmptyFinalCheck::InvalidPeer) {
                return false;
            }
            if (emptyCheck == UrmaEmptyFinalCheck::NeedBackpressure) {
                return PostUrmaGatherColdBackpressure<Target, useSimt, true>(
                    sourceSegments, sourceSegmentCount, session, peer, remoteBase, runtime, event);
            }
        }
    }

    [[maybe_unused]] auto* simtWave = reinterpret_cast<__ubuf__ UrmaGatherSimtWqe*>(session.tmpBufAddr);
    uint32_t waveSize = 0U;
    uint32_t sqeOrdinal = 0U;
    const UrmaSinglePassFillStatus fillStatus = FillSinglePassGatherLoop<Target, useSimt, useStage, singleJetty>(
        sourceSegments, sourceSegmentCount, session, info, peer, reinterpret_cast<uint64_t>(remoteBase), firstStageIdx,
        runtime, ctx, simtWave, waveSize, sqeOrdinal);
    if (fillStatus == UrmaSinglePassFillStatus::Backpressure) {
        return PostUrmaGatherColdBackpressure<Target, useSimt, useStage>(
            sourceSegments, sourceSegmentCount, session, peer, remoteBase, runtime, event);
    }
    if (fillStatus != UrmaSinglePassFillStatus::Done || (!useStage && sqeOrdinal == 0U)) {
        return false;
    }
    return FinishSinglePassSubmission<Target, useSimt, useStage, singleJetty>(
        session, info, peer, firstStageIdx, runtime, ctx, simtWave, waveSize, sqeOrdinal, event);
}

template <typename Target, bool useSimt, bool useStage, typename LocalList>
AICORE PTO_INLINE bool PostUrmaGatherSinglePassDispatch(
    const LocalList& sourceSegments, uint32_t sourceSegmentCount, const AsyncSession& session, uint32_t peer,
    __gm__ uint8_t* remoteBase, UrmaQueueRuntimeView* runtime, AsyncEvent& event)
{
    return session.cfg.urma.qpCount == 1U ?
               PostUrmaGatherSinglePass<Target, useSimt, useStage, true>(
                   sourceSegments, sourceSegmentCount, session, peer, remoteBase, runtime, event) :
               PostUrmaGatherSinglePass<Target, useSimt, useStage, false>(
                   sourceSegments, sourceSegmentCount, session, peer, remoteBase, runtime, event);
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_GATHER_FAST_POST_HPP
