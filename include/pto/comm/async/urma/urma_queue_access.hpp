/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_QUEUE_ACCESS_HPP
#define PTO_COMM_ASYNC_URMA_QUEUE_ACCESS_HPP

#ifdef PTO_URMA_SUPPORTED

#include <type_traits>
#ifdef __CPU_SIM
#include <cstring>
#endif

#include "pto/common/debug.h"
#include "pto/comm/comm_types.hpp"
#include "pto/comm/async_common/async_types.hpp"
#include "pto/comm/async/urma/urma_types.hpp"
#include "pto/comm/async/urma/urma_sqe_words.hpp"
#include "pto/comm/async/urma/urma_shared_jfc_state.hpp"

namespace pto {
namespace comm {
namespace urma {

AICORE inline void DcciCachelines(__gm__ uint8_t* addr, uint64_t length)
{
    if (length == 0U) {
        return;
    }
    __gm__ uint8_t* start =
        reinterpret_cast<__gm__ uint8_t*>(reinterpret_cast<uint64_t>(addr) / kCacheLineSize * kCacheLineSize);
    __gm__ uint8_t* end = reinterpret_cast<__gm__ uint8_t*>(
        (reinterpret_cast<uint64_t>(addr) + length - 1U) / kCacheLineSize * kCacheLineSize);
    for (uint64_t offset = 0; offset <= static_cast<uint64_t>(end - start); offset += kCacheLineSize) {
        __asm__ __volatile__("");
        dcci(reinterpret_cast<__gm__ void*>(start + offset), cache_line_t::SINGLE_CACHE_LINE);
        __asm__ __volatile__("");
    }
}

namespace detail {

// Same SYS_CNT read as AscendC::GetSystemCycle. This header is included from every
// A5 kernel, and that declaration's header is only on the comm ST include path.
AICORE inline uint64_t UrmaReadSystemCycle()
{
#if defined(__CCE_AICORE__)
    uint64_t sysCnt = 0;
    asm volatile("MOV %0, SYS_CNT\n" : "+l"(sysCnt));
    return sysCnt;
#else
    return 0U;
#endif
}

struct UrmaPostResult {
    uint64_t handle;
    uint32_t targetCqe;
    uint32_t jetty;
    uint32_t beginCqe;
    uint8_t failed{0};
};

AICORE inline uint64_t EncodeHandle(uint32_t peer, uint32_t targetBb)
{
    return (static_cast<uint64_t>(peer) << kUrmaHandleRankShift) | targetBb;
}

AICORE PTO_INLINE void SetUrmaEventSlot(
    AsyncEvent& event, uint32_t slotIdx, uint32_t targetBb, uint32_t beginCqe, uint32_t targetCqe)
{
    event.urmaActiveSlotMask |= static_cast<uint8_t>(1U << slotIdx);
    event.urmaTargetBbPerJetty[slotIdx] = targetBb;
    event.urmaBeginCqePerJetty[slotIdx] = beginCqe;
    event.urmaTargetCqePerJetty[slotIdx] = targetCqe;
}

AICORE PTO_INLINE void FinishUrmaEvent(AsyncEvent& event, const AsyncSession& session, uint32_t peer)
{
    if (event.urmaActiveSlotMask != 0U) {
        const uint32_t firstTargetBb = event.urmaTargetBbPerJetty[__builtin_ctz(event.urmaActiveSlotMask)];
        event.handle = EncodeHandle(peer, firstTargetBb == 0U ? kUrmaNonZeroHandleTarget : firstTargetBb);
        event.urmaJettyBase = static_cast<uint16_t>(session.qpIdxBase);
        event.urmaJettyCount = static_cast<uint16_t>(session.cfg.urma.qpCount);
    }
}

AICORE PTO_INLINE uint32_t UrmaEventBeginCqe(uint32_t beginCqe, uint32_t targetCqe, bool lastCqeOnly)
{
    return lastCqeOnly ? targetCqe - 1U : beginCqe;
}

AICORE PTO_INLINE AsyncEvent FailUrmaEvent(AsyncEvent event)
{
    event.engine = DmaEngine::URMA;
    event.postFailed = true;
    return event;
}

AICORE inline void DecodeHandle(uint64_t handle, uint32_t& peer, uint32_t& targetBb)
{
    peer = static_cast<uint32_t>(handle >> kUrmaHandleRankShift);
    targetBb = static_cast<uint32_t>(handle);
}

AICORE inline bool SequenceReached(uint32_t current, uint32_t target)
{
    return static_cast<int32_t>(current - target) >= 0;
}

AICORE inline void RingSqDoorbell(uint32_t head, __gm__ UrmaWQCtx* wq)
{
    st_dev(head, reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0);
    st_dev(head, reinterpret_cast<__gm__ uint32_t*>(wq->dbAddr), 0);
}

AICORE inline void UrmaPostSendUpdateInfo(uint32_t head, __gm__ UrmaWQCtx* wq) { RingSqDoorbell(head, wq); }

AICORE inline void DrainUrmaScalarSqWrites(const AsyncSession& session)
{
    if (__builtin_expect(session.rt.urma.scalarSqPending == 0U, 1)) {
        return;
    }
    dsb(DSB_DDR);
    session.rt.urma.scalarSqPending = 0U;
}

AICORE inline uint32_t UrmaCtxRow(__gm__ UrmaInfo* info, uint32_t peer, uint32_t jettyIdx)
{
    const uint32_t peerStride = (info->layout == UrmaLayout::SHARED_POOL) ? 0U : info->rowsPerPeer;
    return peer * peerStride + jettyIdx;
}

AICORE PTO_INLINE bool ShouldPublishUrmaBatch(const AsyncSession& session, uint32_t operationCount)
{
    return session.submitMode == AsyncSubmitMode::IMMEDIATE ||
           session.submitMode == AsyncSubmitMode::DEFER_AND_SUBMIT ||
           (session.submitMode == AsyncSubmitMode::DEFER && operationCount >= session.batchSize);
}

AICORE PTO_INLINE bool UrmaPeersUseSameQueues(__gm__ const UrmaInfo* info, uint32_t peer, uint32_t otherPeer)
{
    return peer == otherPeer || info->layout == UrmaLayout::SHARED_POOL;
}

AICORE inline uint32_t UrmaTargetRow(__gm__ UrmaInfo* info, uint32_t peer, uint32_t jettyIdx)
{
    if (info->layout == UrmaLayout::SHARED_POOL) {
        return jettyIdx * info->rankCount + peer;
    }
    return peer * info->rowsPerPeer + jettyIdx;
}

AICORE inline uint32_t UrmaJettyIdxBound(__gm__ UrmaInfo* info)
{
    return (info->layout == UrmaLayout::SHARED_POOL) ? info->jettyCount : info->rowsPerPeer;
}

AICORE inline __gm__ UrmaWQCtx* GetWqContextAt(const AsyncSession& session, uint32_t peer, uint32_t jettyIdx)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    return reinterpret_cast<__gm__ UrmaWQCtx*>(info->sqPtr + UrmaCtxRow(info, peer, jettyIdx) * sizeof(UrmaWQCtx));
}

AICORE inline __gm__ UrmaCqCtx* GetCqContextAt(const AsyncSession& session, uint32_t peer, uint32_t jettyIdx)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    return reinterpret_cast<__gm__ UrmaCqCtx*>(info->scqPtr + UrmaCtxRow(info, peer, jettyIdx) * sizeof(UrmaCqCtx));
}

AICORE inline __gm__ UrmaWQCtx* GetWqContext(const AsyncSession& session, uint32_t peer)
{
    return GetWqContextAt(session, peer, session.qpIdxBase);
}

AICORE inline __gm__ UrmaCqCtx* GetCqContext(const AsyncSession& session, uint32_t peer)
{
    return GetCqContextAt(session, peer, session.qpIdxBase);
}

AICORE inline __gm__ UrmaMemInfo* GetRemoteMemInfo(__gm__ UrmaInfo* info, uint32_t peer, uint32_t jettyIdx)
{
    return reinterpret_cast<__gm__ UrmaMemInfo*>(
        info->memPtr + UrmaTargetRow(info, peer, jettyIdx) * sizeof(UrmaMemInfo));
}

AICORE PTO_INLINE const UrmaSqeTemplate& ResolveUrmaSqeTemplate(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, uint32_t jettyIdx)
{
    UrmaSqeTemplate& cached = session.rt.urma.sqeTemplate;
    if (__builtin_expect(
            cached.valid != 0U && cached.peer == peer && cached.jettyIndex == static_cast<uint16_t>(jettyIdx), 1)) {
        return cached;
    }
    return ResolveUrmaSqeTemplate(session, GetRemoteMemInfo(info, peer, jettyIdx), peer, jettyIdx);
}

AICORE inline bool ValidateUrmaSessionAt(
    const AsyncSession& session, uint32_t peer, uint32_t jettyIdx, UrmaSharedJfcView* sharedView = nullptr)
{
    if (!session.valid || session.engine != DmaEngine::URMA || session.contextGm == nullptr) {
        return false;
    }
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    if (peer >= info->rankCount || jettyIdx >= UrmaJettyIdxBound(info)) {
        return false;
    }
    __gm__ UrmaWQCtx* wq = GetWqContextAt(session, peer, jettyIdx);
    __gm__ UrmaCqCtx* cq = GetCqContextAt(session, peer, jettyIdx);
    if (UsesUrmaSharedJfc(session)) {
        if (info->memPtr == 0U || cq->cqConsumer != UrmaCqConsumer::AivSelf) {
            return false;
        }
        __gm__ UrmaMemInfo* remoteMemInfo = GetRemoteMemInfo(info, peer, jettyIdx);
        if (remoteMemInfo->eidAddr == 0U || remoteMemInfo->addr == 0U || remoteMemInfo->len == 0U ||
            remoteMemInfo->addr + remoteMemInfo->len < remoteMemInfo->addr) {
            return false;
        }
        UrmaSharedJfcView localView{};
        UrmaSharedJfcView& view = sharedView == nullptr ? localView : *sharedView;
        __gm__ UrmaSharedJfcState* sharedJfcState = GetUrmaSharedJfcState(info);
        if (view.state == nullptr && !BuildUrmaSharedJfcView(sharedJfcState, view)) {
            return false;
        }
        return view.state == sharedJfcState && ValidateUrmaSharedJfcProducer(wq, cq, view);
    }

    const uint32_t sqDepth = wq->depth;
    const uint32_t cqDepth = cq->depth;
    return sqDepth != 0U && (sqDepth & (sqDepth - 1U)) == 0U && cqDepth != 0U && (cqDepth & (cqDepth - 1U)) == 0U;
}

AICORE inline bool ValidateUrmaSession(const AsyncSession& session, uint32_t peer)
{
    if (session.cfg.urma.qpCount == 0U || session.cfg.urma.qpCount > kUrmaMaxJettiesPerCore) {
        return false;
    }
    for (uint32_t jettyOffset = 0U; jettyOffset < session.cfg.urma.qpCount; ++jettyOffset) {
        if (!ValidateUrmaSessionAt(session, peer, session.qpIdxBase + jettyOffset)) {
            return false;
        }
    }
    return true;
}

AICORE PTO_INLINE uint32_t UrmaFastDiv(uint32_t value, uint32_t divisor)
{
    return (divisor != 0U && (divisor & (divisor - 1U)) == 0U) ? (value >> __builtin_ctz(divisor)) : (value / divisor);
}

AICORE PTO_INLINE uint32_t UrmaFastMod(uint32_t value, uint32_t divisor)
{
    return (divisor & (divisor - 1U)) == 0U ? (value & (divisor - 1U)) : (value % divisor);
}

AICORE inline bool IsPowerOfTwo(uint32_t value) { return value != 0U && (value & (value - 1U)) == 0U; }

AICORE inline uint32_t AdvanceUrmaCompletedBbSequence(
    uint32_t completedBbSequence, uint32_t cqeEntryIndex, uint32_t workQueueDepth)
{
    const uint32_t completedBbIndex = completedBbSequence & (workQueueDepth - 1U);
    const uint32_t completedBbCount =
        ((cqeEntryIndex + workQueueDepth - completedBbIndex) & (workQueueDepth - 1U)) + 1U;
    return completedBbSequence + completedBbCount;
}

// The CQE address and the owner value that marks it done, for one jetty's slice of a post. Split out
// so the multi-jetty path below and the single-jetty path share one predicate: publishing the
// un-inverted lap parity would tell a consumer to accept a slot the NIC has not written yet.
AICORE inline bool GetUrmaCompletionRecordAt(
    const AsyncSession& session, uint32_t peer, uint32_t jettyIdx, uint32_t targetCqe, AsyncCompletionRecord& record)
{
    if (!ValidateUrmaSessionAt(session, peer, jettyIdx) || UsesUrmaSharedJfc(session)) {
        return false;
    }

    __gm__ UrmaCqCtx* cq = GetCqContextAt(session, peer, jettyIdx);
    if (cq->bufAddr == 0U || !IsPowerOfTwo(cq->depth) || cq->depth < kUrmaCompletionRecordMinCqDepth ||
        cq->cqeShiftSize > kUrmaMaxCqeShiftBits) {
        return false;
    }

    const uint32_t cqeIndex = targetCqe - 1U;
    const uint64_t cqeSize = 1ULL << cq->cqeShiftSize;
    const uint64_t cqeAddr = cq->bufAddr + cqeSize * static_cast<uint64_t>(cqeIndex & (cq->depth - 1U));
    if (cqeAddr < cq->bufAddr) {
        return false;
    }

    record.addr = reinterpret_cast<__gm__ uint8_t*>(cqeAddr);
    // A slot is complete once its owner bit has flipped away from the value the round started with —
    // the same predicate WaitForUrmaCqe spins on.
    record.expected = static_cast<uint64_t>(((cqeIndex / cq->depth) & 1U) ^ 1U);
    record.kind = CompletionKind::URMA_CQE_DW0;
    return true;
}

AICORE inline bool GetUrmaCompletionRecord(
    uint64_t handle, uint32_t targetCqe, const AsyncSession& session, AsyncCompletionRecord& record)
{
    uint32_t peer = 0U;
    uint32_t targetBb = 0U;
    DecodeHandle(handle, peer, targetBb);
    if (targetBb == 0U || !ValidateUrmaSession(session, peer)) {
        return false;
    }
    return GetUrmaCompletionRecordAt(session, peer, session.qpIdxBase, targetCqe, record);
}

AICORE inline __gm__ UrmaNotifyResourceRegion* GetUrmaNotifyResourceRegionAt(
    const AsyncSession& session, uint32_t peer, uint32_t jettyIdx)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    __gm__ UrmaNotifyResourceRegion* regions = reinterpret_cast<__gm__ UrmaNotifyResourceRegion*>(info->notifyPoolPtr);
    return regions + UrmaTargetRow(info, peer, jettyIdx);
}

// Freed CQ slots are handed back through the CQ doorbell. completedCqe and completedBb are the
// cursors later polls read; the tail registers are not on this path.
AICORE inline void PublishCqAndWqTails(
    uint32_t targetBb, uint32_t targetCqe, __gm__ UrmaCqCtx* cq, __gm__ UrmaWQCtx* wq)
{
    if (cq->cqConsumer != UrmaCqConsumer::AivSelf) {
        return;
    }
    cq->completedCqe = targetCqe;
    wq->completedBb = targetBb;
    st_dev(targetCqe & kUrmaCqDoorbellMask, reinterpret_cast<__gm__ uint32_t*>(cq->dbAddr), 0);
}

#ifdef __CPU_SIM
AICORE inline void CpuSimUrmaWriteCqe(
    __gm__ UrmaCqCtx* cq, uint32_t cqeSize, uint32_t& cqeSequence, uint32_t lastBbIndex)
{
    __gm__ UrmaJfcCqeCtx* cqe =
        reinterpret_cast<__gm__ UrmaJfcCqeCtx*>(cq->bufAddr + cqeSize * (cqeSequence & (cq->depth - 1U)));
    UrmaJfcCqeCtx entry{};
    entry.owner = ((cqeSequence / cq->depth) & 1U) ^ 1U;
    entry.entryIdx = lastBbIndex;
    __atomic_store_n(reinterpret_cast<__gm__ uint64_t*>(cqe), UrmaCopyObjectWord(&entry, 0U), __ATOMIC_RELEASE);
    ++cqeSequence;
}

AICORE inline uint64_t CpuSimUrmaWindowRemaining(uint64_t addr, uint64_t base, uint64_t size)
{
    return addr >= base && addr - base < size ? size - (addr - base) : 0U;
}

AICORE inline uint64_t CpuSimUrmaRemoteRemaining(
    __gm__ UrmaInfo* info, uint32_t peer, uint32_t jetty, const __gm__ UrmaSqeCtx* sqe, uint64_t addr)
{
    const auto* mems = reinterpret_cast<const __gm__ UrmaMemInfo*>(info->memPtr);
    if (info->layout == UrmaLayout::PER_PEER) {
        const auto& mem = mems[UrmaTargetRow(info, peer, jetty)];
        return CpuSimUrmaWindowRemaining(addr, mem.addr, mem.len);
    }
    // A shared SQ can hold WQEs for several peers. Match the route encoded in the WQE.
    const auto* row = mems + UrmaTargetRow(info, 0U, jetty);
    for (uint32_t rank = 0U; rank < info->rankCount; ++rank) {
        const auto& mem = row[rank];
        const uint64_t remaining = CpuSimUrmaWindowRemaining(addr, mem.addr, mem.len);
        if (mem.tpn == sqe->tpId && remaining != 0U) {
            return remaining;
        }
    }
    return 0U;
}

AICORE inline bool CpuSimUrmaCopy(void* dst, const void* src, uint32_t bytes, uint64_t available)
{
    if (bytes == 0U) {
        return true;
    }
    if (bytes > available || dst == nullptr || src == nullptr) {
        return false;
    }
    std::memmove(dst, src, bytes);
    return true;
}

AICORE inline uint32_t CpuSimUrmaExecuteWriteSqe(
    __gm__ UrmaWQCtx* wq, __gm__ UrmaSqeCtx* sqe, __gm__ UrmaSgeCtx* sge, __gm__ uint8_t* remote, uint64_t available,
    uint32_t bbSize, uint32_t bb)
{
    if ((sqe->flag & kUrmaSqeFlagInline) != 0U) {
        const uint32_t inlineBytes = sqe->inlineMsgLen;
        if (sqe->sgeNum != 0U || inlineBytes == 0U || inlineBytes > bbSize - kUrmaSqeSizeBytes ||
            !CpuSimUrmaCopy(remote, sge, inlineBytes, available)) {
            return 0U;
        }
        return kUrmaNotifySetBbCount;
    }
    const uint32_t sgeCount = sqe->sgeNum;
    const uint32_t ringBytes = wq->depth * bbSize;
    const uint32_t baseOffset = (bb % wq->depth) * bbSize + kUrmaSqeSizeBytes;
    __gm__ uint8_t* dst = remote;
    for (uint32_t sgeIdx = 0U; sgeIdx < sgeCount; ++sgeIdx) {
        const uint32_t sgeOffset = (baseOffset + sgeIdx * kUrmaSgeSizeBytes) % ringBytes;
        const auto* curSge = reinterpret_cast<__gm__ UrmaSgeCtx*>(wq->bufAddr + sgeOffset);
        if (!CpuSimUrmaCopy(dst, reinterpret_cast<const uint8_t*>(curSge->va), curSge->len, available)) {
            return 0U;
        }
        available -= curSge->len;
        dst += curSge->len;
    }
    return (kUrmaSqeSizeBytes + sgeCount * kUrmaSgeSizeBytes + bbSize - 1U) / bbSize;
}

// Returns the number of BBs consumed, or zero on failure.
AICORE inline uint32_t CpuSimUrmaExecuteSqe(
    __gm__ UrmaInfo* info, uint32_t peer, uint32_t jetty, __gm__ UrmaWQCtx* wq, __gm__ UrmaSqeCtx* sqe, uint32_t bbSize,
    uint32_t bb)
{
    const auto opcode = static_cast<UrmaOpcode>(sqe->opcode);
    if (opcode == UrmaOpcode::NOP) {
        return kUrmaClosingNopBbCount;
    }
    const uint64_t rmtAddr = static_cast<uint64_t>(sqe->rmtAddrLOrTokenId) |
                             (static_cast<uint64_t>(sqe->rmtAddrHOrTokenValue) << kUrmaHandleRankShift);
    auto* remote = reinterpret_cast<__gm__ uint8_t*>(rmtAddr);
    auto* sge = reinterpret_cast<__gm__ UrmaSgeCtx*>(reinterpret_cast<__gm__ uint8_t*>(sqe) + kUrmaSqeSizeBytes);
    if (opcode == UrmaOpcode::FAA) {
        const auto* immediate = reinterpret_cast<const uint32_t*>(wq->bufAddr + bbSize * ((bb + 1U) % wq->depth));
        auto* signal = reinterpret_cast<uint32_t*>(remote);
        auto* result = reinterpret_cast<uint32_t*>(sge->va);
        *signal += *immediate;
        *result = *signal;
        return kUrmaNotifyFaaBbCount;
    }
    if (opcode != UrmaOpcode::READ && opcode != UrmaOpcode::WRITE) {
        return 0U;
    }
    uint64_t available = CpuSimUrmaRemoteRemaining(info, peer, jetty, sqe, rmtAddr);
    if (opcode == UrmaOpcode::WRITE) {
        return CpuSimUrmaExecuteWriteSqe(wq, sqe, sge, remote, available, bbSize, bb);
    }
    // READ also accepts local destinations outside the registered workspace window.
    const uint64_t localRemaining = CpuSimUrmaWindowRemaining(sge->va, info->localMrBase, info->localMrLength);
    if (localRemaining != 0U && localRemaining < available) {
        available = localRemaining;
    }
    return CpuSimUrmaCopy(reinterpret_cast<void*>(sge->va), remote, sge->len, available) ? 1U : 0U;
}

// The NIC's execution progress is independent of the consumer's CQ/SQ tails.
AICORE inline bool CpuSimUrmaDrainNIC(
    const AsyncSession& session, uint32_t peer, uint32_t jetty, __gm__ UrmaWQCtx* wq, __gm__ UrmaCqCtx* cq,
    uint32_t targetBb, bool publishTails = true)
{
    auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const uint32_t bbSize = 1U << wq->wqeShiftSize;
    const uint32_t cqeSize = 1U << cq->cqeShiftSize;
    if (!cq->simProgressValid || SequenceReached(wq->completedBb, cq->simExecutedBb)) {
        cq->simExecutedBb = wq->completedBb;
    }
    if (!cq->simProgressValid || SequenceReached(cq->completedCqe, cq->simProducedCqe)) {
        cq->simProducedCqe = cq->completedCqe;
    }
    cq->simProgressValid = true;

    while (!SequenceReached(cq->simExecutedBb, targetBb)) {
        const uint32_t bb = cq->simExecutedBb;
        auto* sqe = reinterpret_cast<__gm__ UrmaSqeCtx*>(wq->bufAddr + bbSize * (bb % wq->depth));
        const bool emitsCqe = (sqe->flag & kUrmaSqeFlagCqe) != 0U;
        if (emitsCqe && cq->simProducedCqe - cq->completedCqe >= cq->depth) {
            return false;
        }
        const uint32_t consumed = CpuSimUrmaExecuteSqe(info, peer, jetty, wq, sqe, bbSize, bb);
        if (consumed == 0U) {
            return false;
        }
        cq->simExecutedBb += consumed;
        if (emitsCqe) {
            CpuSimUrmaWriteCqe(cq, cqeSize, cq->simProducedCqe, (cq->simExecutedBb - 1U) & (wq->depth - 1U));
        }
    }
    if (publishTails && cq->cqConsumer == UrmaCqConsumer::AivSelf && cq->simProducedCqe != cq->completedCqe) {
        const uint32_t lastIndex = (cq->simProducedCqe - 1U) & (cq->depth - 1U);
        const auto* lastCqe = reinterpret_cast<const UrmaJfcCqeCtx*>(cq->bufAddr + cqeSize * lastIndex);
        const uint32_t completedBb = AdvanceUrmaCompletedBbSequence(wq->completedBb, lastCqe->entryIdx, wq->depth);
        PublishCqAndWqTails(completedBb, cq->simProducedCqe, cq, wq);
    }
    return true;
}
#endif // __CPU_SIM

AICORE inline bool UrmaTemplateCoversRemoteChunks(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, __gm__ uint8_t* remoteAddr,
    uint64_t transferBytes, uint32_t firstSlot)
{
    const uint32_t qpCount = session.cfg.urma.qpCount;
    uint32_t slot = firstSlot;
    uint64_t offset = 0U;
    while (offset < transferBytes) {
        const uint64_t remaining = transferBytes - offset;
        const uint32_t chunkBytes =
            static_cast<uint32_t>(remaining < kUrmaMaxWqeTransferBytes ? remaining : kUrmaMaxWqeTransferBytes);
        const UrmaSqeTemplate& tmpl = ResolveUrmaSqeTemplate(session, info, peer, session.qpIdxBase + slot);
        if (!UrmaTemplateCoversRemote(tmpl, remoteAddr + offset, chunkBytes)) {
            return false;
        }
        offset += chunkBytes;
        slot = slot + 1U == qpCount ? 0U : slot + 1U;
    }
    return true;
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_QUEUE_ACCESS_HPP
