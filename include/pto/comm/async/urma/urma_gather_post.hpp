/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_GATHER_POST_HPP
#define PTO_COMM_ASYNC_URMA_GATHER_POST_HPP

// Posts a multi-segment Gather to one remote address: reserve queue room, fill WQEs, handle backpressure.

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_gather_plan.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

template <bool singleJetty>
AICORE PTO_INLINE bool ComputeGatherOneAddressStageBudgets(
    const AsyncSession& session, __gm__ UrmaInfo* info, UrmaQueueRuntimeView* runtime, uint32_t peer,
    uint32_t firstStageIdx, const UrmaGatherPayloadScan& scan, __gm__ UrmaWQCtx* singleWq, __gm__ UrmaCqCtx* singleCq,
    uint32_t* slotRequiredBb, uint32_t* slotRequiredCqe)
{
    const uint32_t qpCount = singleJetty ? 1U : session.cfg.urma.qpCount;
    const uint32_t baseJetty = session.qpIdxBase;
    const UrmaCqePolicy policy = session.cfg.urma.cqePolicy;
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        const uint32_t sqeOnSlot = scan.slotSqeCount[slotIdx];
        const uint32_t payloadBbOnSlot = scan.slotBbCount[slotIdx];
        auto* stage = runtime->queueStages + firstStageIdx + slotIdx;
        const uint32_t stagePeer = UrmaStagePayloadPeer(info, stage, sqeOnSlot, peer);
        if (stagePeer >= info->rankCount) {
            return false;
        }
        const uint32_t jettyIdx = singleJetty ? baseJetty : (baseJetty + slotIdx);
        auto* wq = SelectOneAddressStageWq<singleJetty>(session, stagePeer, peer, jettyIdx, singleWq);
        auto* cq = (singleJetty && stagePeer == peer) ? singleCq : GetCqContextAt(session, stagePeer, jettyIdx);
        InitializeUrmaQueueStageOnWq(session, wq, stagePeer, stage);
        const bool needClosingNop = policy == UrmaCqePolicy::Final &&
                                    UrmaQueueNeedsClosingNop(stage, sqeOnSlot != 0U, session.rt.urma.sessionEpoch);
        const uint32_t bbOnSlot = payloadBbOnSlot + (needClosingNop ? kUrmaClosingNopBbCount : 0U);
        if (bbOnSlot == 0U) {
            continue;
        }
        if (!ComputeUrmaStageBudget(
                policy, bbOnSlot, needClosingNop ? 1U : sqeOnSlot, wq, cq, slotRequiredBb[slotIdx],
                slotRequiredCqe[slotIdx])) {
            return false;
        }
    }
    return true;
}

template <bool singleJetty, bool useSimt>
AICORE PTO_INLINE bool EnsureGatherOneAddressStageRoom(
    const AsyncSession& session, __gm__ UrmaInfo* info, UrmaQueueRuntimeView* runtime, uint32_t peer,
    uint32_t firstStageIdx, uint32_t sourceSegmentCount, const UrmaGatherPayloadScan& scan, __gm__ UrmaWQCtx* singleWq,
    __gm__ UrmaCqCtx* singleCq, __gm__ UrmaMemInfo* singleRemoteMem, const UrmaSqeTemplate*& singleTemplate,
    const uint32_t* slotRequiredBb, const uint32_t* slotRequiredCqe, UrmaOneAddressSlotState* slots, AsyncEvent& event)
{
    const uint32_t qpCount = singleJetty ? 1U : session.cfg.urma.qpCount;
    const uint32_t baseJetty = session.qpIdxBase;
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        const uint32_t requiredBbCount = slotRequiredBb[slotIdx];
        if (requiredBbCount == 0U) {
            continue;
        }
        const uint32_t sqeOnSlot = scan.slotSqeCount[slotIdx];
        auto* stage = runtime->queueStages + firstStageIdx + slotIdx;
        const uint32_t stagePeer = UrmaStagePayloadPeer(info, stage, sqeOnSlot, peer);
        const uint32_t jettyIdx = singleJetty ? baseJetty : (baseJetty + slotIdx);
        auto* wq = (singleJetty && stagePeer == peer) ? singleWq : GetWqContextAt(session, stagePeer, jettyIdx);
        auto* cq = (singleJetty && stagePeer == peer) ? singleCq : GetCqContextAt(session, stagePeer, jettyIdx);
        const UrmaQueueCapacityRequest request{
            stage->nextBbSequence, stage->nextCqeSequence, requiredBbCount, slotRequiredCqe[slotIdx]};
        if (!HasUrmaQueueCapacity(wq, cq, request, session)) {
            if (!ReclaimUrmaStageRoom(session, runtime->header, stagePeer, jettyIdx, stage, wq, cq, request, event)) {
                return false;
            }
            if constexpr (singleJetty && !useSimt) {
                if (sourceSegmentCount != 0U) {
                    singleTemplate = &ResolveUrmaSqeTemplate(session, singleRemoteMem, peer, baseJetty);
                }
            }
        }
        if (sqeOnSlot != 0U) {
            auto& slotState = slots[slotIdx];
            slotState.pendingHead = stage->nextBbSequence;
            slotState.beginCqe = stage->publishedCqeSequence;
            slotState.submittedWqeCount = stage->nextCqeSequence;
            slotState.peer = peer;
            slotState.used = 1U;
        }
    }
    return true;
}

template <bool singleJetty>
AICORE PTO_INLINE bool ReserveGatherOneAddressDirectSlots(
    const AsyncSession& session, uint32_t peer, const UrmaGatherPayloadScan& scan, __gm__ UrmaWQCtx* singleWq,
    __gm__ UrmaCqCtx* singleCq, UrmaOneAddressSlotState* slots)
{
    if (scan.totalSqeCount == 0U) {
        return false;
    }
    const uint32_t qpCount = singleJetty ? 1U : session.cfg.urma.qpCount;
    const uint32_t baseJetty = session.qpIdxBase;
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        const uint32_t sqeOnSlot = scan.slotSqeCount[slotIdx];
        if (sqeOnSlot == 0U) {
            continue;
        }
        const uint32_t bbOnSlot = scan.slotBbCount[slotIdx];
        const uint32_t jettyIdx = singleJetty ? baseJetty : (baseJetty + slotIdx);
        __gm__ UrmaWQCtx* wq = singleJetty ? singleWq : GetWqContextAt(session, peer, jettyIdx);
        __gm__ UrmaCqCtx* cq = singleJetty ? singleCq : GetCqContextAt(session, peer, jettyIdx);
        if (!EnsureUrmaRingRoom(
                session, peer, jettyIdx, wq, cq,
                {GetUrmaPostedBb(wq, session), GetUrmaSubmittedCqeSequence(wq, session), bbOnSlot, sqeOnSlot})) {
            return false;
        }
        auto& slotState = slots[slotIdx];
        slotState.pendingHead = GetUrmaPostedBb(wq, session);
        slotState.announcedHead = slotState.pendingHead;
        slotState.beginCqe = GetUrmaSubmittedCqeSequence(wq, session);
        slotState.submittedWqeCount = slotState.beginCqe;
        slotState.used = 1U;
    }
    return true;
}

template <bool useSimt, bool singleJetty>
AICORE PTO_INLINE void EmitGatherOneAddressGroup(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, uint32_t jettyIdx, __gm__ UrmaWQCtx* wq,
    __gm__ UrmaMemInfo* remoteMem, const UrmaSqeTemplate* singleTemplate, uint64_t remoteAddrVal, uint32_t bbSequence,
    uint32_t flags, const UrmaGatherSqeGroup& group, const uint64_t* segAddrsPtr, const uint32_t* segLensPtr,
    __ubuf__ UrmaGatherSimtWqe* simtWave, uint32_t& waveSize)
{
    if constexpr (useSimt) {
        StageUrmaGatherAddressWqe(
            simtWave[waveSize++], group, remoteAddrVal, bbSequence, jettyIdx, flags, segAddrsPtr, segLensPtr);
        if (waveSize == UrmaSimtWaveCapacity(session)) {
            LaunchUrmaGatherAddressWave(simtWave, info, peer, waveSize, session.syncId);
        }
    } else if constexpr (singleJetty) {
        WriteUrmaGatherSqeWithTemplate(
            wq, UrmaSqeTemplateWithSgeCount(*singleTemplate, group.segmentCount),
            reinterpret_cast<__gm__ uint8_t*>(remoteAddrVal), segAddrsPtr, segLensPtr, group.segmentCount, bbSequence,
            session, flags);
    } else {
        UrmaSqeTemplate sqeTemplate{};
        BuildUrmaSqeTemplate(remoteMem, group.segmentCount, sqeTemplate);
        WriteUrmaGatherSqeWithTemplate(
            wq, sqeTemplate, reinterpret_cast<__gm__ uint8_t*>(remoteAddrVal), segAddrsPtr, segLensPtr,
            group.segmentCount, bbSequence, session, flags);
    }
}

template <bool singleJetty>
AICORE PTO_INLINE bool CommitGatherOneAddressDirect(
    const AsyncSession& session, uint32_t peer, __gm__ UrmaWQCtx* singleWq, const UrmaOneAddressSlotState* slots,
    uint32_t sqeOrdinal, AsyncEvent& event, __gm__ UrmaWQCtx* const* slotWq = nullptr)
{
    const uint32_t qpCount = singleJetty ? 1U : session.cfg.urma.qpCount;
    const uint32_t baseJetty = session.qpIdxBase;
    for (uint32_t commitSlotIdx = 0U; commitSlotIdx < qpCount; ++commitSlotIdx) {
        const auto& slotState = slots[commitSlotIdx];
        if (slotState.used != 0U && slotState.pendingHead != slotState.announcedHead) {
            auto* wq = singleJetty ? singleWq :
                                     (slotWq != nullptr ? slotWq[commitSlotIdx] :
                                                          GetWqContextAt(session, peer, baseJetty + commitSlotIdx));
            if (!CommitPostedWqes(wq, slotState.pendingHead, slotState.submittedWqeCount, session)) {
                event = FailUrmaEvent(event);
                return false;
            }
        }
    }
    session.rt.urma.nextWqeSeq += sqeOrdinal;
    event = MakeUrmaOneAddressEvent(session, peer, slots, qpCount);
    return true;
}

template <bool singleJetty, bool useSimt>
struct UrmaGatherSingleJettyCache {
    __gm__ UrmaWQCtx* wq = nullptr;
    __gm__ UrmaCqCtx* cq = nullptr;
    __gm__ UrmaMemInfo* remoteMem = nullptr;
    const UrmaSqeTemplate* sqeTemplate = nullptr;
};

template <bool singleJetty, bool useSimt>
AICORE PTO_INLINE void InitGatherSingleJettyCache(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, uint32_t sourceSegmentCount,
    UrmaGatherSingleJettyCache<singleJetty, useSimt>& cache)
{
    if constexpr (singleJetty) {
        const uint32_t baseJetty = session.qpIdxBase;
        cache.wq = GetWqContextAt(session, peer, baseJetty);
        cache.cq = GetCqContextAt(session, peer, baseJetty);
        if (sourceSegmentCount != 0U) {
            cache.remoteMem = GetRemoteMemInfo(info, peer, baseJetty);
            if constexpr (!useSimt) {
                cache.sqeTemplate = &ResolveUrmaSqeTemplate(session, cache.remoteMem, peer, baseJetty);
            }
        }
    }
}

template <typename Target, bool useSimt, bool useStage, bool singleJetty, typename LocalList>
AICORE PTO_INLINE bool FillGatherOneAddressGroups(
    const LocalList& sourceSegments, uint32_t sourceSegmentCount, const AsyncSession& session, __gm__ UrmaInfo* info,
    uint32_t peer, uint64_t remoteBaseAddress, UrmaQueueRuntimeView* runtime, const UrmaGatherPayloadScan& scan,
    UrmaGatherFirstSqe<Target::kMaxSges>& firstSqe, const UrmaGatherSingleJettyCache<singleJetty, useSimt>& cache,
    UrmaOneAddressSlotState* slots, __ubuf__ UrmaGatherSimtWqe* simtWave, uint32_t& waveSize, uint32_t& sqeOrdinal)
{
    const uint32_t qpCount = singleJetty ? 1U : session.cfg.urma.qpCount;
    const uint32_t baseJetty = session.qpIdxBase;
    const UrmaCqePolicy policy = useStage ? session.cfg.urma.cqePolicy : UrmaCqePolicy::OneCqe;
    uint32_t remainingSlotSqe[singleJetty ? 1U : kUrmaMaxJettiesPerCore]{};
    for (uint32_t slotIdx = 0U; slotIdx < qpCount; ++slotIdx) {
        remainingSlotSqe[slotIdx] = scan.slotSqeCount[slotIdx];
    }

    uint32_t segmentIndex = 0U;
    uint32_t segmentOffset = 0U;
    uint64_t destinationBytes = 0U;
    uint32_t slotIdx = singleJetty ? 0U : UrmaFastMod(session.rt.urma.nextWqeSeq, qpCount);
    while (segmentIndex < sourceSegmentCount) {
        UrmaGatherSqeGroup group{};
        if (!NextScannedGatherGroup<Target>(
                sourceSegments, sourceSegmentCount, sqeOrdinal, segmentIndex, segmentOffset, group, firstSqe)) {
            DiscardPeerUbStaging(session, peer);
            return false;
        }

        const uint32_t jettyIdx = singleJetty ? baseJetty : (baseJetty + slotIdx);
        __gm__ UrmaWQCtx* wq = singleJetty ? cache.wq : GetWqContextAt(session, peer, jettyIdx);
        __gm__ UrmaMemInfo* remoteMem = singleJetty ? cache.remoteMem : GetRemoteMemInfo(info, peer, jettyIdx);
        const uint32_t flags = useStage ? UrmaPayloadFlags(policy, remainingSlotSqe[slotIdx]-- == 1U) : kUrmaSqeFlagCqe;
        auto& slotState = slots[singleJetty ? 0U : slotIdx];
        EmitGatherOneAddressGroup<useSimt, singleJetty>(
            session, info, peer, jettyIdx, wq, remoteMem, cache.sqeTemplate, remoteBaseAddress + destinationBytes,
            slotState.pendingHead, flags, group, firstSqe.segAddrs, firstSqe.segLens, simtWave, waveSize);
        slotState.pendingHead += UrmaGatherBbCount(group.segmentCount);
        slotState.submittedWqeCount += ((flags & kUrmaSqeFlagCqe) != 0U) ? 1U : 0U;
        if constexpr (!singleJetty) {
            slotIdx = slotIdx + 1U == qpCount ? 0U : slotIdx + 1U;
        }
        destinationBytes += group.byteCount;
        ++sqeOrdinal;
    }
    return true;
}

// Pack and post multi-segment Gather WRITE WQEs on AivSelf queues after all descriptors
// and queue capacities for this submission have been validated and reserved up front.
template <typename Target, bool useSimt, bool useStage, bool singleJetty, typename LocalList>
AICORE inline bool PostUrmaGatherOneAddress(
    const LocalList& sourceSegments, uint32_t sourceSegmentCount, const AsyncSession& session, uint32_t peer,
    __gm__ uint8_t* remoteBase, UrmaQueueRuntimeView* runtime, const UrmaGatherPayloadScan& scan,
    UrmaGatherFirstSqe<Target::kMaxSges>& firstSqe, AsyncEvent& event)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const uint32_t qpCount = singleJetty ? 1U : session.cfg.urma.qpCount;
    const uint32_t firstStageIdx = useStage ? UrmaQueueStageIndex(info, peer, 0U, qpCount) : 0U;
    if constexpr (useSimt) {
        FlushUrmaStagedWqes(session);
        session.rt.urma.stagingPrefilledBbCount = 0U;
    }

    UrmaGatherSingleJettyCache<singleJetty, useSimt> cache{};
    InitGatherSingleJettyCache(session, info, peer, sourceSegmentCount, cache);

    UrmaOneAddressSlotState slots[singleJetty ? 1U : kUrmaMaxJettiesPerCore]{};
    if constexpr (useStage) {
        uint32_t slotRequiredBb[singleJetty ? 1U : kUrmaMaxJettiesPerCore]{};
        uint32_t slotRequiredCqe[singleJetty ? 1U : kUrmaMaxJettiesPerCore]{};
        if (!ComputeGatherOneAddressStageBudgets<singleJetty>(
                session, info, runtime, peer, firstStageIdx, scan, cache.wq, cache.cq, slotRequiredBb,
                slotRequiredCqe) ||
            !EnsureGatherOneAddressStageRoom<singleJetty, useSimt>(
                session, info, runtime, peer, firstStageIdx, sourceSegmentCount, scan, cache.wq, cache.cq,
                cache.remoteMem, cache.sqeTemplate, slotRequiredBb, slotRequiredCqe, slots, event)) {
            return false;
        }
    } else if (!ReserveGatherOneAddressDirectSlots<singleJetty>(session, peer, scan, cache.wq, cache.cq, slots)) {
        return false;
    }

    [[maybe_unused]] auto* simtWave = reinterpret_cast<__ubuf__ UrmaGatherSimtWqe*>(session.tmpBufAddr);
    uint32_t waveSize = 0U;
    uint32_t sqeOrdinal = 0U;
    if (!FillGatherOneAddressGroups<Target, useSimt, useStage, singleJetty>(
            sourceSegments, sourceSegmentCount, session, info, peer, reinterpret_cast<uint64_t>(remoteBase), runtime,
            scan, firstSqe, cache, slots, simtWave, waveSize, sqeOrdinal)) {
        return false;
    }
    if constexpr (useSimt) {
        LaunchUrmaGatherAddressWave(simtWave, info, peer, waveSize, session.syncId);
    }
    if constexpr (useStage) {
        const bool ok = FinishUrmaOneAddressStages<singleJetty>(
            session, info, *runtime, peer, firstStageIdx, sqeOrdinal, slots, event);
        if (!ok) {
            DiscardPeerUbStaging(session, peer);
        }
        return ok;
    }
    return CommitGatherOneAddressDirect<singleJetty>(session, peer, cache.wq, slots, sqeOrdinal, event);
}

template <typename Target, bool useSimt, bool useStage, typename LocalList>
AICORE __attribute__((noinline)) bool PostUrmaGatherOneAddressDispatch(
    const LocalList& sourceSegments, uint32_t sourceSegmentCount, const AsyncSession& session, uint32_t peer,
    __gm__ uint8_t* remoteBase, UrmaQueueRuntimeView* runtime, const UrmaGatherPayloadScan& scan,
    UrmaGatherFirstSqe<Target::kMaxSges>& firstSqe, AsyncEvent& event)
{
    return session.cfg.urma.qpCount == 1U ?
               PostUrmaGatherOneAddress<Target, useSimt, useStage, true>(
                   sourceSegments, sourceSegmentCount, session, peer, remoteBase, runtime, scan, firstSqe, event) :
               PostUrmaGatherOneAddress<Target, useSimt, useStage, false>(
                   sourceSegments, sourceSegmentCount, session, peer, remoteBase, runtime, scan, firstSqe, event);
}

template <typename Target, typename LocalList>
AICORE PTO_INLINE bool ScanAndValidateGatherOneAddress(
    const LocalList& sourceSegments, uint32_t sourceSegmentCount, const AsyncSession& session, __gm__ UrmaInfo* info,
    uint32_t peer, __gm__ uint8_t* remoteBase, UrmaGatherPayloadScan& scan,
    UrmaGatherFirstSqe<Target::kMaxSges>& firstSqe)
{
    const bool scanValid =
        session.cfg.urma.qpCount == 1U ?
            ScanUrmaGatherPayload<Target, true>(
                sourceSegments, sourceSegmentCount, session, info, peer, remoteBase, scan, firstSqe) :
            ScanUrmaGatherPayload<Target, false>(
                sourceSegments, sourceSegmentCount, session, info, peer, remoteBase, scan, firstSqe);
    return scanValid && ValidateUrmaGatherSlotDepths(session, peer, scan);
}

template <typename Target, bool useSimt, bool useStage, typename LocalList>
AICORE __attribute__((noinline)) bool PostUrmaGatherColdBackpressure(
    const LocalList& sourceSegments, uint32_t sourceSegmentCount, const AsyncSession& session, uint32_t peer,
    __gm__ uint8_t* remoteBase, UrmaQueueRuntimeView* runtime, AsyncEvent& event)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    UrmaGatherPayloadScan scan{};
    UrmaGatherFirstSqe<Target::kMaxSges> firstSqe{};
    if (!ScanAndValidateGatherOneAddress<Target>(
            sourceSegments, sourceSegmentCount, session, info, peer, remoteBase, scan, firstSqe)) {
        return false;
    }
    return PostUrmaGatherOneAddressDispatch<Target, useSimt, useStage>(
        sourceSegments, sourceSegmentCount, session, peer, remoteBase, runtime, scan, firstSqe, event);
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_GATHER_POST_HPP
