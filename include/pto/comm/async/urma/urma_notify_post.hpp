/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_NOTIFY_POST_HPP
#define PTO_COMM_ASYNC_URMA_NOTIFY_POST_HPP

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_batch_handoff.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

// Builds Notify SET and FAA signal WQEs and posts them after the payload.

AICORE inline uint64_t UrmaNotifyPayloadWqeCount(uint64_t messageLen)
{
    return messageLen == 0U ? 1U : 1U + (messageLen - 1U) / kUrmaMaxWqeTransferBytes;
}

template <typename WordPtr>
AICORE inline void WriteUrmaNotifySetWqe(
    WordPtr words, const UrmaSqeTemplate& tmpl, __gm__ int32_t* remoteSignal, int32_t signalValue, uint32_t head,
    uint32_t depth)
{
    // The NIC consumes the signal from its own SQ slot, whose lifetime is bounded by the CQE.
    WriteUrmaSqeWords(
        words, tmpl, head & (depth - 1U), kUrmaSqeFlagCqe | kUrmaPlaceOrderStrong | kUrmaSqeFlagInline,
        PTO_URMA_SQE_OWNER(head, depth), static_cast<uint32_t>(UrmaOpcode::WRITE),
        reinterpret_cast<uint64_t>(remoteSignal), sizeof(int32_t));
    words[kUrmaSqeWordCount] = static_cast<uint32_t>(signalValue);
    words[kUrmaSqeWordCount + 1U] = 0U;
}

AICORE inline void FillNotifySignalAt(
    __gm__ UrmaWQCtx* wq, const UrmaSqeTemplate& sqeTemplate, __gm__ int32_t* faaResult, __gm__ int32_t* remoteSignal,
    int32_t signalValue, uint32_t head, const AsyncSession& session)
{
    const uint32_t bbSize = 1U << wq->wqeShiftSize;
    const uint32_t signalBbCount = faaResult == nullptr ? kUrmaNotifySetBbCount : kUrmaNotifyFaaBbCount;
    __ubuf__ uint64_t* ubRunWords = AcquireUrmaStagingRun(session, wq->bufAddr, wq->depth, bbSize, head, signalBbCount);
    if (ubRunWords != nullptr) {
        session.rt.urma.stagingPrefilledBbCount = 0U;
        if (faaResult == nullptr) {
            WriteUrmaNotifySetWqe(ubRunWords, sqeTemplate, remoteSignal, signalValue, head, wq->depth);
        } else {
            WriteUrmaSqeWords(
                ubRunWords, sqeTemplate, head & (wq->depth - 1U), kUrmaSqeFlagCqe | kUrmaPlaceOrderStrong,
                PTO_URMA_SQE_OWNER(head, wq->depth), static_cast<uint32_t>(UrmaOpcode::FAA),
                reinterpret_cast<uint64_t>(remoteSignal));
            WriteUrmaSgeWords(
                ubRunWords + kUrmaSqeWordCount, sizeof(int32_t), sqeTemplate.notifyTokenId,
                reinterpret_cast<uint64_t>(faaResult));
            ubRunWords[kUrmaWordsPerBb] = static_cast<uint32_t>(signalValue);
            for (uint32_t wordIdx = kUrmaWordsPerBb + 1U; wordIdx < kUrmaNotifyFaaBbCount * kUrmaWordsPerBb;
                 ++wordIdx) {
                ubRunWords[wordIdx] = 0U;
            }
        }
    } else {
        __gm__ uint8_t* firstBb = reinterpret_cast<__gm__ uint8_t*>(wq->bufAddr + bbSize * (head & (wq->depth - 1U)));
        if (faaResult == nullptr) {
            WriteUrmaNotifySetWqe(
                reinterpret_cast<__gm__ uint64_t*>(firstBb), sqeTemplate, remoteSignal, signalValue, head, wq->depth);
        } else {
            __gm__ uint8_t* secondBb =
                reinterpret_cast<__gm__ uint8_t*>(wq->bufAddr + bbSize * ((head + 1U) & (wq->depth - 1U)));
            FillFaaWqe(
                firstBb, secondBb, sqeTemplate, remoteSignal, faaResult, signalValue, head, wq->depth,
                sqeTemplate.notifyTokenId);
            DcciCachelines(secondBb, sizeof(int32_t));
        }
        DcciCachelines(firstBb, kUrmaBbSizeBytes);
        session.rt.urma.scalarSqPending = 1U;
    }
}

AICORE PTO_INLINE bool UrmaNotifyRemoteRangesValid(
    uint64_t mrAddr, uint64_t mrLen, __gm__ const uint8_t* remotePayload, uint64_t bytes,
    __gm__ const int32_t* remoteSignal)
{
    constexpr uint64_t signalBytes = sizeof(int32_t);
    const uint64_t signal = reinterpret_cast<uint64_t>(remoteSignal);
    if (signal == 0U || (signal & (alignof(int32_t) - 1U)) != 0U || signal < mrAddr || mrLen < signalBytes ||
        signal - mrAddr > mrLen - signalBytes) {
        return false;
    }
    if (bytes == 0U) {
        return true;
    }
    const uint64_t payload = reinterpret_cast<uint64_t>(remotePayload);
    return payload >= mrAddr && bytes <= mrLen && payload - mrAddr <= mrLen - bytes &&
           (signal >= payload ? signal - payload >= bytes : payload - signal >= signalBytes);
}

struct UrmaNotifyPostState {
    __gm__ UrmaWQCtx* wq;
    __gm__ UrmaCqCtx* cq;
    const UrmaSqeTemplate* sqeTemplate;
    uint32_t pendingHead;
    uint32_t submittedWqeCount;
};

AICORE inline UrmaPostResult FinishUrmaNotifyPost(
    const AsyncSession& session, uint32_t peer, uint32_t targetBb, UrmaNotifyPostState& state, UrmaPostResult& result)
{
    state.submittedWqeCount += 1U; // the signal contributes exactly one completion (FAA's second BB carries no CQE)
    if (!CommitPostedWqes(state.wq, targetBb, state.submittedWqeCount, session)) {
        result.failed = true;
        return result;
    }
    session.rt.urma.nextWqeSeq += 1U;
    result.handle = EncodeHandle(peer, targetBb);
    result.beginCqe = state.submittedWqeCount - 1U;
    result.targetCqe = state.submittedWqeCount;
    return result;
}

AICORE PTO_INLINE void FillNotifyPayloadChunks(
    const AsyncSession& session, UrmaNotifyPostState& state, __gm__ uint8_t* remotePayload,
    __gm__ uint8_t* localPayload, uint64_t messageLen, uint64_t payloadWqeCount)
{
    uint64_t offset = 0U;
    for (uint64_t chunkIdx = 0U; chunkIdx < payloadWqeCount; ++chunkIdx) {
        const uint64_t remainingBytes = messageLen - offset;
        const uint32_t chunkBytes = static_cast<uint32_t>(
            remainingBytes < kUrmaMaxWqeTransferBytes ? remainingBytes : kUrmaMaxWqeTransferBytes);
        FillTransferWqeWithFlagsAt(
            state.wq, *state.sqeTemplate, remotePayload + offset, localPayload + offset, chunkBytes, UrmaOpcode::WRITE,
            state.pendingHead, session, kUrmaPlaceOrderRelax);
        state.pendingHead += 1U;
        offset += chunkBytes;
    }
}

AICORE __attribute__((noinline)) inline UrmaPostResult UrmaPostNotifySlow(
    __gm__ uint8_t* remotePayload, __gm__ uint8_t* localPayload, uint64_t messageLen, __gm__ int32_t* remoteSignal,
    int32_t signalValue, NotifyOp notifyOp, const AsyncSession& session, uint32_t peer, AsyncEvent* batchEvent)
{
    UrmaPostResult result{};
    result.jetty = session.qpIdxBase;
    __gm__ auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const auto& runtimeCtx = session.rt.urma;

    const bool isAtomicAdd = notifyOp == NotifyOp::AtomicAdd;
    if (batchEvent == nullptr && runtimeCtx.batchStagedWqeCount != 0U &&
        UrmaPeersUseSameQueues(info, runtimeCtx.batchPeer, peer)) {
        result.failed = true;
        return result;
    }

    const uint32_t jettyIdx = session.qpIdxBase + UrmaFastMod(runtimeCtx.nextWqeSeq, session.cfg.urma.qpCount);
    result.jetty = jettyIdx;

    const uint32_t signalBbCount = isAtomicAdd ? kUrmaNotifyFaaBbCount : kUrmaNotifySetBbCount;
    const uint64_t payloadWqeCount = UrmaNotifyPayloadWqeCount(messageLen);
    const uint64_t totalBbCount = payloadWqeCount + signalBbCount;

    UrmaNotifyPostState state{};
    state.wq = GetWqContextAt(session, peer, jettyIdx);
    state.cq = GetCqContextAt(session, peer, jettyIdx);
    if (totalBbCount < payloadWqeCount || totalBbCount > state.wq->depth || state.cq->depth == 0U) {
        result.failed = true;
        return result;
    }
    state.sqeTemplate = &ResolveUrmaSqeTemplate(session, info, peer, jettyIdx);
    if (!UrmaNotifyRemoteRangesValid(
            state.sqeTemplate->remoteAddr, state.sqeTemplate->remoteLen, remotePayload, messageLen, remoteSignal) ||
        !(batchEvent ? PrepareUrmaOneCqeFollowup(session, peer, *batchEvent) :
                       PrepareUrmaContinuousOneCqe(session, peer))) {
        result.failed = true;
        return result;
    }
    if (batchEvent != nullptr) {
        // Handoff can replace the session's cached template.
        state.sqeTemplate = &ResolveUrmaSqeTemplate(session, info, peer, jettyIdx);
    }
    state.pendingHead = GetUrmaPostedBb(state.wq, session);
    state.submittedWqeCount = GetUrmaSubmittedCqeSequence(state.wq, session);
    if (!EnsureUrmaRingRoom(
            session, peer, jettyIdx, state.wq, state.cq,
            {state.pendingHead, state.submittedWqeCount, static_cast<uint32_t>(totalBbCount), 1U})) {
        result.failed = true;
        return result;
    }

    __gm__ int32_t* faaResult =
        isAtomicAdd ? &GetUrmaNotifyResourceRegionAt(session, peer, jettyIdx)->faaResult : nullptr;
    FillNotifyPayloadChunks(session, state, remotePayload, localPayload, messageLen, payloadWqeCount);
    FillNotifySignalAt(state.wq, *state.sqeTemplate, faaResult, remoteSignal, signalValue, state.pendingHead, session);
    return FinishUrmaNotifyPost(session, peer, state.pendingHead + signalBbCount, state, result);
}

AICORE inline UrmaPostResult UrmaPostNotify(
    __gm__ uint8_t* remotePayload, __gm__ uint8_t* localPayload, uint64_t messageLen, __gm__ int32_t* remoteSignal,
    int32_t signalValue, NotifyOp notifyOp, const AsyncSession& session, uint32_t peer,
    AsyncEvent* batchEvent = nullptr)
{
    UrmaPostResult result{};
    result.jetty = session.qpIdxBase;
    if (!ValidateUrmaSession(session, peer)) {
        result.failed = true;
        return result;
    }
    __gm__ auto* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    const auto& runtimeCtx = session.rt.urma;
    const bool isAtomicAdd = notifyOp == NotifyOp::AtomicAdd;
    if (isAtomicAdd && info->notifyPoolPtr == 0U) {
        result.failed = true;
        return result;
    }
    if (__builtin_expect(runtimeCtx.pendingStateMask == 0U && messageLen <= kUrmaMaxWqeTransferBytes, 1)) {
        const uint32_t jettyIdx = session.qpIdxBase + UrmaFastMod(runtimeCtx.nextWqeSeq, session.cfg.urma.qpCount);
        const uint32_t signalBbCount = isAtomicAdd ? kUrmaNotifyFaaBbCount : kUrmaNotifySetBbCount;
        UrmaNotifyPostState state{};
        state.wq = GetWqContextAt(session, peer, jettyIdx);
        state.cq = GetCqContextAt(session, peer, jettyIdx);
        state.pendingHead = GetUrmaPostedBb(state.wq, session);
        state.submittedWqeCount = GetUrmaSubmittedCqeSequence(state.wq, session);
        if (__builtin_expect(
                HasUrmaQueueCapacity(
                    state.wq, state.cq, {state.pendingHead, state.submittedWqeCount, 1U + signalBbCount, 1U}, session),
                1)) {
            result.jetty = jettyIdx;
            state.sqeTemplate = &ResolveUrmaSqeTemplate(session, info, peer, jettyIdx);
            if (__builtin_expect(
                    !UrmaNotifyRemoteRangesValid(
                        state.sqeTemplate->remoteAddr, state.sqeTemplate->remoteLen, remotePayload, messageLen,
                        remoteSignal),
                    0)) {
                result.failed = true;
                return result;
            }
            __gm__ int32_t* faaResult =
                isAtomicAdd ? &GetUrmaNotifyResourceRegionAt(session, peer, jettyIdx)->faaResult : nullptr;
            FillTransferWqeWithFlagsAt(
                state.wq, *state.sqeTemplate, remotePayload, localPayload, static_cast<uint32_t>(messageLen),
                UrmaOpcode::WRITE, state.pendingHead, session, kUrmaPlaceOrderRelax);
            ++state.pendingHead;
            FillNotifySignalAt(
                state.wq, *state.sqeTemplate, faaResult, remoteSignal, signalValue, state.pendingHead, session);
            return FinishUrmaNotifyPost(session, peer, state.pendingHead + signalBbCount, state, result);
        }
    }
    return UrmaPostNotifySlow(
        remotePayload, localPayload, messageLen, remoteSignal, signalValue, notifyOp, session, peer, batchEvent);
}

AICORE __attribute__((noinline)) inline AsyncEvent SubmitUrmaNotifyWithHandoff(
    __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t bytes, __gm__ int32_t* signal, int32_t signalValue,
    NotifyOp notifyOp, const AsyncSession& session, uint32_t peer)
{
    if ((notifyOp != NotifyOp::Set && notifyOp != NotifyOp::AtomicAdd) ||
        (bytes != 0U && (dst == nullptr || src == nullptr))) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    AsyncEvent batchEvent{};
    const auto posted = UrmaPostNotify(dst, src, bytes, signal, signalValue, notifyOp, session, peer, &batchEvent);
    return MergeUrmaEvents(session, peer, batchEvent, MakeUrmaNotifyEvent(posted, session));
}

template <typename DstTensor, typename SrcTensor, typename SignalTensor>
PTO_INTERNAL AsyncEvent TPUT_ASYNC_NOTIFY_URMA(
    DstTensor& dst, SrcTensor& src, SignalTensor& signal, int32_t signalValue, NotifyOp notifyOp,
    const AsyncSession& session, uint32_t peer)
{
    static_assert(std::is_same_v<typename SignalTensor::RawDType, int32_t>, "URMA Notify: signal type must be int32_t");
    uint64_t bytes = 0U;
    if (__builtin_expect(!TryGetUrmaTransferBytes(dst, src, bytes), 0)) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }

    auto* dstAddr = reinterpret_cast<__gm__ uint8_t*>(dst.data());
    auto* srcAddr = reinterpret_cast<__gm__ uint8_t*>(src.data());
    auto* signalAddr = reinterpret_cast<__gm__ int32_t*>(signal.data());
    if (__builtin_expect(
            session.valid && session.engine == DmaEngine::URMA && session.contextGm != nullptr &&
                session.rt.urma.pendingStateMask == 0U,
            1)) {
        return MakeUrmaNotifyEvent(
            UrmaPostNotify(dstAddr, srcAddr, bytes, signalAddr, signalValue, notifyOp, session, peer), session);
    }
    return SubmitUrmaNotifyWithHandoff(dstAddr, srcAddr, bytes, signalAddr, signalValue, notifyOp, session, peer);
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_NOTIFY_POST_HPP
