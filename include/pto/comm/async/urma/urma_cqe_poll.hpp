/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_CQE_POLL_HPP
#define PTO_COMM_ASYNC_URMA_CQE_POLL_HPP

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_queue_access.hpp"
#include "pto/comm/async/urma/urma_shared_jfc_poll.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

// Polls CQE owner bits, retires completed prefixes, and builds completion records.

AICORE inline __gm__ UrmaJfcCqeCtx* GetUrmaCqe(__gm__ UrmaCqCtx* cq, uint32_t sequence, uint32_t cqeSize)
{
    return reinterpret_cast<__gm__ UrmaJfcCqeCtx*>(cq->bufAddr + cqeSize * (sequence & (cq->depth - 1U)));
}

// Every CQE field the engine reads lives in DW0 and DW1, so one device load
// covers the whole set. Keep this a device load rather than invalidating the
// line and reading the bitfields back through the cache: the poll loop runs per
// CQE, and bypassing the cache measures faster at every size. The bit positions
// below are pinned by CheckUrmaCqeLayout.
constexpr uint32_t kUrmaCqeOwnerShift = 2U;
constexpr uint32_t kUrmaCqeSubstatusShift = 16U;
constexpr uint32_t kUrmaCqeStatusShift = 24U;
constexpr uint32_t kUrmaCqeStatusMask = 0xFFU;
constexpr uint32_t kUrmaCqeErrorStatusShift = 8U;
constexpr uint32_t kUrmaCqeDw1Shift = 32U;
constexpr uint32_t kUrmaCqeEntryIdxMask = 0xFFFFU;

struct UrmaCqeSnapshot {
    uint32_t owner;
    uint32_t error;
    uint32_t entryIdx;
};

AICORE PTO_INLINE UrmaCqeSnapshot LoadUrmaCqe(__gm__ UrmaJfcCqeCtx* cqe)
{
#ifdef __CPU_SIM
    const uint64_t words = __atomic_load_n(reinterpret_cast<__gm__ uint64_t*>(cqe), __ATOMIC_ACQUIRE);
#else
    const uint64_t words = ld_dev(reinterpret_cast<__gm__ uint64_t*>(cqe), 0);
#endif
    const uint32_t dw0 = static_cast<uint32_t>(words);
    UrmaCqeSnapshot snapshot{};
    snapshot.owner = (dw0 >> kUrmaCqeOwnerShift) & 1U;
    snapshot.error = (((dw0 >> kUrmaCqeStatusShift) & kUrmaCqeStatusMask) << kUrmaCqeErrorStatusShift) |
                     ((dw0 >> kUrmaCqeSubstatusShift) & kUrmaCqeStatusMask);
    snapshot.entryIdx = static_cast<uint32_t>(words >> kUrmaCqeDw1Shift) & kUrmaCqeEntryIdxMask;
    return snapshot;
}

// Runs once per session for the same reason CheckUrmaSqeLayout does: a field
// that moved within DW0 or DW1 would still read back as a well-formed
// completion, so no transfer test could catch it from the outside.
AICORE inline bool CheckUrmaCqeLayout()
{
    static_assert(sizeof(UrmaJfcCqeCtx) == kUrmaCqeSizeBytes, "URMA CQE must be 64 bytes");

    constexpr uint32_t kSampleStatus = 0xA5U;
    constexpr uint32_t kSampleSubstatus = 0x5AU;
    constexpr uint32_t kSampleEntryIdx = 0x1234U;

    UrmaJfcCqeCtx cqe{};
    cqe.owner = 1U;
    cqe.status = kSampleStatus;
    cqe.substatus = kSampleSubstatus;
    cqe.entryIdx = kSampleEntryIdx;

    const uint64_t words = UrmaCopyObjectWord(&cqe, 0U);
    const uint32_t dw0 = static_cast<uint32_t>(words);
    return ((dw0 >> kUrmaCqeOwnerShift) & 1U) == 1U &&
           ((dw0 >> kUrmaCqeStatusShift) & kUrmaCqeStatusMask) == kSampleStatus &&
           ((dw0 >> kUrmaCqeSubstatusShift) & kUrmaCqeStatusMask) == kSampleSubstatus &&
           (static_cast<uint32_t>(words >> kUrmaCqeDw1Shift) & kUrmaCqeEntryIdxMask) == kSampleEntryIdx;
}

AICORE inline bool UrmaPollTimedOut(uint64_t start, uint32_t polls)
{
#ifdef __CPU_SIM
    (void)start;
    return polls >= kUrmaPollCqTimeoutUs;
#else
    return (polls & (kUrmaPollCycleStride - 1U)) == 0U && UrmaReadSystemCycle() - start >= kUrmaPollCqTimeoutCycles;
#endif
}

template <bool blocking>
AICORE inline bool WaitForUrmaCqe(__gm__ UrmaCqCtx* cq, uint32_t sequence, uint32_t cqeSize, UrmaCqeSnapshot& snapshot)
{
    __gm__ UrmaJfcCqeCtx* cqe = GetUrmaCqe(cq, sequence, cqeSize);
    const uint32_t validOwner = (sequence / cq->depth) & 1U;
    snapshot = LoadUrmaCqe(cqe);
    if ((validOwner ^ snapshot.owner) != 0U) {
        return true;
    }
    if constexpr (!blocking) {
        return false;
    }
    const uint64_t startCycles = UrmaReadSystemCycle();
    uint32_t polls = 0U;
    while ((validOwner ^ snapshot.owner) == 0U) {
        if (UrmaPollTimedOut(startCycles, ++polls)) {
            return false;
        }
        snapshot = LoadUrmaCqe(cqe);
    }
    return true;
}

AICORE inline uint32_t LoadUrmaExternalTail(uint64_t addr)
{
    auto* tail = reinterpret_cast<__gm__ uint32_t*>(addr);
#ifdef __CPU_SIM
    return __atomic_load_n(tail, __ATOMIC_ACQUIRE);
#else
    return ld_dev(tail, 0);
#endif
}

AICORE inline bool RefreshUrmaExternalTails(__gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq)
{
    if (wq->tailAddr == 0U || cq->tailAddr == 0U) {
        return false;
    }
    // The CQ tail is published last. Read it first so any SQ tail sampled
    // afterwards covers at least that CQ prefix.
    const uint32_t cqe = LoadUrmaExternalTail(cq->tailAddr);
    const uint32_t bb = LoadUrmaExternalTail(wq->tailAddr);
    const uint32_t postedBb = wq->bbProducer - wq->completedBb;
    const uint32_t postedCqe = wq->submittedWqeCount - cq->completedCqe;
    if (postedBb > wq->depth || postedCqe > cq->depth || bb - wq->completedBb > postedBb ||
        cqe - cq->completedCqe > postedCqe) {
        return false;
    }
    wq->completedBb = bb;
    cq->completedCqe = cqe;
    return true;
}

AICORE inline bool ObserveUrmaExternalCompletion(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, uint32_t targetBb, uint32_t targetCqe, bool blocking, bool& completed)
{
    completed = SequenceReached(cq->completedCqe, targetCqe) && SequenceReached(wq->completedBb, targetBb);
    if (completed) {
        return true;
    }
    const uint64_t start = blocking ? UrmaReadSystemCycle() : 0U;
    uint32_t polls = 0U;
    do {
        if (!RefreshUrmaExternalTails(wq, cq)) {
            return false;
        }
        completed = SequenceReached(cq->completedCqe, targetCqe) && SequenceReached(wq->completedBb, targetBb);
        if (completed || !blocking) {
            return true;
        }
    } while (!UrmaPollTimedOut(start, ++polls));
    return false;
}

enum class UrmaCqeRetireResult : uint8_t { Complete, Pending, Failed };

// Timeout spin for one CQE. The address and the expected owner stay in registers, so a miss does not
// reload the queue context. Not on the path that retires a CQE which is already visible.
AICORE __attribute__((noinline)) inline bool SpinForUrmaCqeOwner(
    __gm__ UrmaJfcCqeCtx* cqe, uint32_t validOwner, UrmaCqeSnapshot& snapshot)
{
    const uint64_t startCycles = UrmaReadSystemCycle();
    uint32_t polls = 0U;
    while ((validOwner ^ snapshot.owner) == 0U) {
        if (UrmaPollTimedOut(startCycles, ++polls)) {
            return false;
        }
        snapshot = LoadUrmaCqe(cqe);
    }
    return true;
}

// One CQE from a ring whose base, mask and lap shift were captured before the walk. Depth is a
// power of two, so the lap is a shift rather than a division.
template <bool blocking>
AICORE PTO_INLINE bool PollUrmaCqeOnce(
    __gm__ uint8_t* cqBase, uint32_t sequence, uint32_t cqeSize, uint32_t cqMask, uint32_t lapShift,
    UrmaCqeSnapshot& snapshot)
{
    __gm__ UrmaJfcCqeCtx* cqe =
        reinterpret_cast<__gm__ UrmaJfcCqeCtx*>(cqBase + static_cast<uint64_t>(cqeSize) * (sequence & cqMask));
    const uint32_t validOwner = (sequence >> lapShift) & 1U;
    snapshot = LoadUrmaCqe(cqe);
    if ((validOwner ^ snapshot.owner) != 0U) {
        return true;
    }
    if constexpr (!blocking) {
        return false;
    }
    return SpinForUrmaCqeOwner(cqe, validOwner, snapshot);
}

template <bool blocking>
AICORE __attribute__((noinline)) inline UrmaCqeRetireResult RetireUrmaCqePrefixSlow(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, uint32_t beginCqeSequence, uint32_t endCqeSequence, uint32_t cqeSize,
    uint32_t& completedBbSequence)
{
    for (uint32_t sequence = beginCqeSequence; sequence != endCqeSequence; ++sequence) {
        UrmaCqeSnapshot cqe{};
        if (!WaitForUrmaCqe<blocking>(cq, sequence, cqeSize, cqe)) {
            return blocking ? UrmaCqeRetireResult::Failed : UrmaCqeRetireResult::Pending;
        }
        if (cqe.error != 0U) {
            return UrmaCqeRetireResult::Failed;
        }
        completedBbSequence = AdvanceUrmaCompletedBbSequence(completedBbSequence, cqe.entryIdx, wq->depth);
    }
    return UrmaCqeRetireResult::Complete;
}

template <bool blocking>
AICORE PTO_INLINE UrmaCqeRetireResult RetireUrmaCqePrefix(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq, uint32_t beginCqeSequence, uint32_t endCqeSequence, uint32_t cqeSize,
    uint32_t& completedBbSequence)
{
    if (cq->cqConsumer != UrmaCqConsumer::AivSelf) {
        return UrmaCqeRetireResult::Failed;
    }
    const uint32_t cqDepth = cq->depth;
    const uint32_t wqDepth = wq->depth;
    if (cq->bufAddr == 0U || !IsPowerOfTwo(cqDepth) || !IsPowerOfTwo(wqDepth)) {
        return RetireUrmaCqePrefixSlow<blocking>(
            wq, cq, beginCqeSequence, endCqeSequence, cqeSize, completedBbSequence);
    }
    __gm__ uint8_t* cqBase = reinterpret_cast<__gm__ uint8_t*>(cq->bufAddr);
    const uint32_t cqMask = cqDepth - 1U;
    const uint32_t lapShift = static_cast<uint32_t>(__builtin_ctz(cqDepth));
    for (uint32_t sequence = beginCqeSequence; sequence != endCqeSequence; ++sequence) {
        UrmaCqeSnapshot cqe{};
        if (!PollUrmaCqeOnce<blocking>(cqBase, sequence, cqeSize, cqMask, lapShift, cqe)) {
            return blocking ? UrmaCqeRetireResult::Failed : UrmaCqeRetireResult::Pending;
        }
        if (cqe.error != 0U) {
            return UrmaCqeRetireResult::Failed;
        }
        completedBbSequence = AdvanceUrmaCompletedBbSequence(completedBbSequence, cqe.entryIdx, wqDepth);
    }
    return UrmaCqeRetireResult::Complete;
}

AICORE inline bool UrmaPollCqAt(
    const AsyncSession& session, uint32_t peer, uint32_t jettyIdx, uint32_t targetBb, uint32_t targetCqe, bool blocking,
    bool& completed)
{
    completed = false;
    UrmaSharedJfcView view{};
    if (!ValidateUrmaSessionAt(session, peer, jettyIdx, &view)) {
        return false;
    }
    __gm__ UrmaCqCtx* cq = GetCqContextAt(session, peer, jettyIdx);
    __gm__ UrmaWQCtx* wq = GetWqContextAt(session, peer, jettyIdx);
    if (UsesUrmaSharedJfc(session)) {
        return PollUrmaSharedJfc(wq, targetBb, targetCqe, !blocking, completed, view);
    }
    if (cq->cqConsumer == UrmaCqConsumer::ExternalPoller) {
        return ObserveUrmaExternalCompletion(wq, cq, targetBb, targetCqe, blocking, completed);
    }
    if (cq->cqConsumer != UrmaCqConsumer::AivSelf) {
        return false;
    }
    const uint32_t completedCqe = cq->completedCqe;
    if (SequenceReached(completedCqe, targetCqe)) {
        completed = SequenceReached(wq->completedBb, targetBb);
        return true;
    }
    const uint32_t cqeSize = 1U << cq->cqeShiftSize;
    uint32_t completedBb = wq->completedBb;
    const auto result = blocking ? RetireUrmaCqePrefix<true>(wq, cq, completedCqe, targetCqe, cqeSize, completedBb) :
                                   RetireUrmaCqePrefix<false>(wq, cq, completedCqe, targetCqe, cqeSize, completedBb);
    if (result != UrmaCqeRetireResult::Complete) {
        return result == UrmaCqeRetireResult::Pending;
    }
    PublishCqAndWqTails(completedBb, targetCqe, cq, wq);
    completed = SequenceReached(completedBb, targetBb);
    return true;
}

AICORE inline bool WaitForUrmaPostedQueue(
    const AsyncSession& session, uint32_t peer, uint32_t jetty, __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq)
{
    if (UsesUrmaSharedJfc(session)) {
        UrmaSharedJfcView view{};
        if (!ValidateUrmaSessionAt(session, peer, jetty, &view)) {
            return false;
        }
        bool completed = false;
        return PollUrmaSharedJfc(
                   GetWqContextAt(session, peer, jetty), GetUrmaPostedBb(wq, session),
                   GetUrmaSubmittedCqeSequence(wq, session), false, completed, view,
                   UrmaSharedJfcWaitMode::SubmissionResources) &&
               completed;
    }
    if (SequenceReached(cq->completedCqe, wq->submittedWqeCount)) {
        return true;
    }
#ifdef __CPU_SIM
    if (cq->cqConsumer == UrmaCqConsumer::AivSelf) {
        return CpuSimUrmaDrainNIC(session, peer, jetty, wq, cq, wq->bbProducer);
    }
#endif
    bool completed = false;
    return UrmaPollCqAt(session, peer, jetty, wq->bbProducer, wq->submittedWqeCount, true, completed) && completed;
}

AICORE inline bool UrmaPollCq(
    const AsyncSession& session, uint32_t peer, uint32_t targetBb, uint32_t targetCqe, bool blocking, bool& completed)
{
    return UrmaPollCqAt(session, peer, session.qpIdxBase, targetBb, targetCqe, blocking, completed);
}

AICORE inline bool UrmaWaitEvent(uint64_t handle, uint32_t targetCqe, const AsyncSession& session, bool blocking)
{
    uint32_t peer = 0U;
    uint32_t targetBb = 0U;
    DecodeHandle(handle, peer, targetBb);
    if (!ValidateUrmaSession(session, peer)) {
        return false;
    }
    bool completed = false;
    return UrmaPollCq(session, peer, targetBb, targetCqe, blocking, completed) && completed;
}

AICORE inline bool UrmaWaitEventMultiJetty(
    uint32_t peer, uint32_t jettyBase, uint32_t jettyCount, const uint32_t* targetBb, const uint32_t* targetCqe,
    bool blocking, const AsyncSession& session, uint8_t activeSlotMask = 0U)
{
    if (jettyCount > kUrmaMaxJettiesPerCore || (activeSlotMask >> jettyCount) != 0U) {
        return false;
    }
    const bool useSharedJfc = session.valid && session.engine == DmaEngine::URMA && session.contextGm != nullptr &&
                              UsesUrmaSharedJfc(session);
    UrmaSharedJfcView view{};
    for (uint32_t slotIdx = 0U; slotIdx < jettyCount; ++slotIdx) {
        if (activeSlotMask != 0U && (activeSlotMask & (1U << slotIdx)) == 0U) {
            continue;
        }
        bool completed = false;
        if (useSharedJfc) {
            if (!ValidateUrmaSessionAt(session, peer, jettyBase + slotIdx, &view) ||
                !PollUrmaSharedJfc(
                    GetWqContextAt(session, peer, jettyBase + slotIdx), targetBb[slotIdx], targetCqe[slotIdx],
                    !blocking, completed, view) ||
                !completed) {
                return false;
            }
        } else if (
            !UrmaPollCqAt(
                session, peer, jettyBase + slotIdx, targetBb[slotIdx], targetCqe[slotIdx], blocking, completed) ||
            !completed) {
            return false;
        }
    }
    return true;
}

// Shared URMA completion for every producer and both AIV and CPU simulator callers.
AICORE __attribute__((noinline)) inline bool UrmaEventComplete(
    const AsyncEvent& event, const AsyncSession& session, bool blocking)
{
    if (event.engine != DmaEngine::URMA) {
        return false;
    }
    if (event.urmaJettyCount == 0U) {
        return event.urmaTargetCqe != 0U && UrmaWaitEvent(event.handle, event.urmaTargetCqe, session, blocking);
    }
    uint32_t peer = 0U;
    uint32_t unusedBb = 0U;
    DecodeHandle(event.handle, peer, unusedBb);
    return UrmaWaitEventMultiJetty(
        peer, event.urmaJettyBase, event.urmaJettyCount, event.urmaTargetBbPerJetty, event.urmaTargetCqePerJetty,
        blocking, session, event.urmaActiveSlotMask);
}

AICORE inline bool UrmaEventRecordsValid(const AsyncEvent& event, uint32_t handleBb)
{
    return event.urmaJettyCount <= kUrmaMaxJettiesPerCore && (event.urmaActiveSlotMask >> event.urmaJettyCount) == 0U &&
           (event.urmaActiveSlotMask != 0U || handleBb != 0U);
}

AICORE inline bool UrmaEventIncludesSlot(const AsyncEvent& event, uint32_t slot)
{
    return event.urmaActiveSlotMask == 0U || (event.urmaActiveSlotMask & (1U << slot)) != 0U;
}

AICORE inline uint32_t UrmaEventCqeCountAtSlot(const AsyncEvent& event, uint32_t slot)
{
    return event.urmaTargetCqePerJetty[slot] - event.urmaBeginCqePerJetty[slot];
}

AICORE inline uint32_t UrmaEventCompletionRecordCount(const AsyncEvent& event, const AsyncSession& session)
{
    if (UsesUrmaSharedJfc(session)) {
        return kCompletionRecordCountError;
    }
    uint32_t peer = 0U;
    uint32_t targetBb = 0U;
    DecodeHandle(event.handle, peer, targetBb);
    if (!UrmaEventRecordsValid(event, targetBb)) {
        return kCompletionRecordCountError;
    }

    AsyncCompletionRecord record{};
    if (event.urmaJettyCount == 0U) {
        return event.urmaTargetCqe != 0U &&
                       GetUrmaCompletionRecord(event.handle, event.urmaTargetCqe, session, record) ?
                   1U :
                   kCompletionRecordCountError;
    }

    uint32_t count = 0U;
    for (uint32_t slot = 0U; slot < event.urmaJettyCount; ++slot) {
        if (!UrmaEventIncludesSlot(event, slot)) {
            continue;
        }
        const uint32_t records = UrmaEventCqeCountAtSlot(event, slot);
        if (records == 0U || count > UINT32_MAX - records ||
            !GetUrmaCompletionRecordAt(
                session, peer, event.urmaJettyBase + slot, event.urmaTargetCqePerJetty[slot], record)) {
            return kCompletionRecordCountError;
        }
        count += records;
    }
    return count == 0U ? kCompletionRecordCountError : count;
}

AICORE inline AsyncCompletionRecord UrmaEventCompletionRecordAt(
    const AsyncEvent& event, const AsyncSession& session, uint32_t idx)
{
    AsyncCompletionRecord record{};
    if (UsesUrmaSharedJfc(session)) {
        return record;
    }
    uint32_t peer = 0U;
    uint32_t targetBb = 0U;
    DecodeHandle(event.handle, peer, targetBb);
    if (!UrmaEventRecordsValid(event, targetBb)) {
        return record;
    }
    if (event.urmaJettyCount == 0U) {
        if (idx == 0U && event.urmaTargetCqe != 0U) {
            (void)GetUrmaCompletionRecord(event.handle, event.urmaTargetCqe, session, record);
        }
        return record;
    }
    for (uint32_t slot = 0U; slot < event.urmaJettyCount; ++slot) {
        if (!UrmaEventIncludesSlot(event, slot)) {
            continue;
        }
        const uint32_t records = UrmaEventCqeCountAtSlot(event, slot);
        if (records == 0U) {
            return record;
        }
        if (idx < records) {
            const uint32_t cqe = event.urmaBeginCqePerJetty[slot] + idx + 1U;
            (void)GetUrmaCompletionRecordAt(session, peer, event.urmaJettyBase + slot, cqe, record);
            break;
        }
        idx -= records;
    }
    return record;
}

AICORE inline uint8_t UrmaMergeSlotMask(const AsyncEvent& event, uint8_t fullMask)
{
    if (event.urmaActiveSlotMask != 0U) {
        return event.urmaActiveSlotMask;
    }
    return event.urmaJettyCount == 0U ? static_cast<uint8_t>(0U) : fullMask;
}

AICORE __attribute__((noinline)) inline AsyncEvent MergeUrmaEventsSlow(
    const AsyncSession& session, uint32_t peer, const AsyncEvent& earlier, const AsyncEvent& later)
{
    if (!earlier.valid()) {
        return earlier.postFailed ? FailUrmaEvent(later) : later;
    }
    if (!later.valid()) {
        return later.postFailed ? FailUrmaEvent(earlier) : earlier;
    }
    AsyncEvent merged(0U, DmaEngine::URMA);
    merged.postFailed = earlier.postFailed || later.postFailed;
    const uint8_t fullMask = static_cast<uint8_t>((1U << session.cfg.urma.qpCount) - 1U);
    const uint8_t earlierMask = UrmaMergeSlotMask(earlier, fullMask);
    const uint8_t laterMask = UrmaMergeSlotMask(later, fullMask);
    for (uint32_t slot = 0U; slot < session.cfg.urma.qpCount; ++slot) {
        const uint8_t bit = static_cast<uint8_t>(1U << slot);
        const bool inEarlier = (earlierMask & bit) != 0U;
        const bool inLater = (laterMask & bit) != 0U;
        if (!inEarlier && !inLater) {
            continue;
        }
        const uint32_t targetBb = inLater ? later.urmaTargetBbPerJetty[slot] : earlier.urmaTargetBbPerJetty[slot];
        const uint32_t targetCqe = inLater ? later.urmaTargetCqePerJetty[slot] : earlier.urmaTargetCqePerJetty[slot];
        uint32_t beginCqe = inEarlier ? earlier.urmaBeginCqePerJetty[slot] : later.urmaBeginCqePerJetty[slot];
        if (inEarlier && inLater) {
            __gm__ const UrmaCqCtx* cq = GetCqContextAt(session, peer, session.qpIdxBase + slot);
            uint32_t retiredCqe =
                GetUrmaCompletedCqeSequence(GetWqContextAt(session, peer, session.qpIdxBase + slot), cq, session);
            if (static_cast<int32_t>(retiredCqe - later.urmaBeginCqePerJetty[slot]) > 0) {
                retiredCqe = later.urmaBeginCqePerJetty[slot];
            }
            if (static_cast<int32_t>(retiredCqe - beginCqe) > 0) {
                beginCqe = retiredCqe;
            }
        }
        if (!merged.postFailed || beginCqe != targetCqe) {
            SetUrmaEventSlot(merged, slot, targetBb, beginCqe, targetCqe);
        }
    }
    FinishUrmaEvent(merged, session, peer);
    return merged;
}

AICORE PTO_INLINE AsyncEvent
MergeUrmaEvents(const AsyncSession& session, uint32_t peer, const AsyncEvent& earlier, const AsyncEvent& later)
{
    if (__builtin_expect(!earlier.valid() && !earlier.postFailed, 1)) {
        return later;
    }
    return MergeUrmaEventsSlow(session, peer, earlier, later);
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_CQE_POLL_HPP
