/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_P2P_SUBMIT_HPP
#define PTO_COMM_ASYNC_CCU_CCU_P2P_SUBMIT_HPP

#include "pto/comm/async/ccu/ccu_event.hpp"
#include "pto/comm/async/ccu/ccu_request_types.hpp"
#include "pto/comm/comm_types.hpp"
#include "pto/comm/async_common/ccu_trigger.hpp"

namespace pto {
struct RecordEvent;
} // namespace pto

namespace pto::comm::ccu {

#if defined(PTO_CCU_EXTRACTING)
// Extraction-only placeholders used inside __ccu__ definitions (lowered before codegen).
AICORE CcuExecContext& GetContext();

template <typename GlobalData>
AICORE ParallelGroup<GlobalData>& ScratchLike(GlobalData& like);

template <int Root, typename GlobalData>
AICORE ParallelGroup<GlobalData>& WithRoot(ParallelGroup<GlobalData>& group);
#endif

PTO_INTERNAL __gm__ CcuP2pState* GetCcuP2pState(const CcuExecContext& ctx)
{
    const uint64_t address = ctx.stateVA & ~kCcuP2pContextTag;
    if (address == 0 || (ctx.stateVA & kCcuP2pContextTag) == 0) {
        return nullptr;
    }
    auto* state = reinterpret_cast<__gm__ CcuP2pState*>(address);
    dcci(reinterpret_cast<__gm__ void*>(address), cache_line_t::SINGLE_CACHE_LINE);
    if (state->closed) {
        return nullptr;
    }
    dcci(reinterpret_cast<__gm__ void*>(&state->peersVA), cache_line_t::SINGLE_CACHE_LINE);
    return state;
}

template <typename Event>
PTO_INTERNAL bool WaitCcuDependency(Event& event)
{
    if constexpr (std::is_same_v<std::remove_cv_t<Event>, CcuEvent>) {
        return event.Wait();
    } else if constexpr (std::is_same_v<std::remove_cv_t<Event>, ::pto::RecordEvent>) {
        (void)event;
        return true;
    } else {
        event.Wait();
        return true;
    }
}

template <typename... Events>
PTO_INTERNAL bool WaitCcuDependencies(Events&... events)
{
    return (WaitCcuDependency(events) && ...);
}

template <typename Gm>
PTO_INTERNAL bool GetCcuP2pBytes(Gm& tensor, uint64_t& bytes)
{
    using Element = typename Gm::RawDType;
    static_assert(Gm::layout == Layout::ND, "CCU point-to-point operations require contiguous ND operands");
    uint64_t stride = 1;
    for (int dim = 4; dim >= 0; --dim) {
        const int64_t extent = tensor.GetShape(dim);
        if (extent <= 0 || static_cast<uint64_t>(extent) > UINT32_MAX / stride ||
            (extent != 1 && tensor.GetStride(dim) != static_cast<int64_t>(stride))) {
            return false;
        }
        stride *= static_cast<uint64_t>(extent);
    }
    bytes = stride * sizeof(Element);
    return true;
}

template <typename Window>
PTO_INTERNAL bool IsCcuP2pRange(const __gm__ Window& range, uint64_t va, uint64_t bytes)
{
    return range.base != 0 && va >= range.base && bytes <= range.bytes && va - range.base <= range.bytes - bytes;
}

template <typename Window>
PTO_INTERNAL bool IsCcuP2pNotifyTarget(
    const __gm__ Window& range, uint64_t signalVA, uint64_t dstVA, uint64_t bytes, NotifyOp op)
{
    return op == NotifyOp::Set && signalVA % kP2pSignalBytes == 0 && IsCcuP2pRange(range, signalVA, kP2pSignalBytes) &&
           (signalVA >= dstVA ? signalVA - dstVA >= bytes : dstVA - signalVA >= kP2pSignalBytes);
}

PTO_INTERNAL CcuEvent CcuP2pEvent(const __gm__ CcuP2pState& state, uint32_t seq)
{
    return {state.completionVA + (seq - 1) * sizeof(uint64_t), seq | kCcuP2pSequenceTag};
}

template <size_t Alignment>
PTO_INTERNAL void WriteCcuP2pRequest(uint64_t requestVA, const CcuP2pRequestData<Alignment>& request)
{
    const uint64_t words[] = {
        static_cast<uint64_t>(request.op),
        request.srcOffset,
        request.dstOffset,
        request.bytes,
        request.signalOffset,
        request.signalValue,
        request.negTarget,
        request.samples};
    auto* target = reinterpret_cast<volatile __gm__ uint64_t*>(requestVA);
    for (size_t i = 0; i < sizeof(words) / sizeof(words[0]); ++i) {
        target[i] = words[i];
    }
    dcci(reinterpret_cast<__gm__ void*>(requestVA), cache_line_t::SINGLE_CACHE_LINE);
}

PTO_INTERNAL const __gm__ CcuP2pPeerWindows& ReadCcuP2pPeer(uint64_t peersVA, uint32_t peer)
{
    auto* windows = reinterpret_cast<__gm__ CcuP2pPeerWindows*>(peersVA) + peer;
    dcci(reinterpret_cast<__gm__ void*>(windows), cache_line_t::SINGLE_CACHE_LINE);
    return *windows;
}

PTO_INTERNAL void PublishCcuP2pRouted(__gm__ CcuP2pState& state, const CcuP2pRoutedRequest& request, uint32_t seq)
{
    const uint64_t va = state.requestVA + uint64_t{seq - 1} * sizeof(CcuP2pRoutedRequest);
    WriteCcuP2pRequest(va, request.request);
    auto* route = reinterpret_cast<volatile __gm__ uint64_t*>(va + offsetof(CcuP2pRoutedRequest, peer));
    route[0] = request.peer;
    route[1] = request.localToken;
    route[2] = request.remoteToken;
    route[3] = request.signalToken;
    dcci(reinterpret_cast<__gm__ void*>(va + offsetof(CcuP2pRoutedRequest, peer)), cache_line_t::SINGLE_CACHE_LINE);
    dcci(reinterpret_cast<__gm__ void*>(&state), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);

    *reinterpret_cast<volatile __gm__ uint64_t*>(state.publishedVA) = uint64_t{0} - seq;
    dcci(reinterpret_cast<__gm__ void*>(state.publishedVA), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    if (seq == 1 || state.queueDepth == 1 || request.request.op == CcuP2pOp::Stop ||
        ::pto::comm::detail::ReadCcuCompletion(CcuP2pEvent(state, seq - 1)) != 0) {
        CkeTrigger(state.gateVA, CCU_GATE_MASK, nullptr);
    }
}

template <typename... Events>
PTO_INTERNAL CcuEvent
SubmitCcuP2pRouted(__gm__ CcuP2pState& state, const CcuP2pRoutedRequest& request, Events&... events)
{
    if (!WaitCcuDependencies(events...) || state.issued >= state.maxRequests) {
        return {};
    }
    const uint32_t seq = state.issued + 1;
    const uint32_t depth = state.queueDepth;
    if (seq > depth && ::pto::comm::detail::ReadCcuCompletion(CcuP2pEvent(state, seq - depth)) == 0) {
        return {};
    }
    state.issued = seq;
    PublishCcuP2pRouted(state, request, seq);
    return CcuP2pEvent(state, seq);
}

template <CcuP2pOp Op, typename Dst, typename Src, typename... Events>
PTO_INTERNAL CcuEvent SubmitCcuP2pTransfer(
    Dst& dst, Src& src, CcuExecContext& ctx, uint32_t peer, Signal* signal, int32_t value, NotifyOp notifyOp,
    Events&... events)
{
    static_assert(
        std::is_same_v<typename Dst::RawDType, typename Src::RawDType>,
        "CCU point-to-point operands must have the same element type");
    auto* state = GetCcuP2pState(ctx);
    if (state == nullptr || peer == state->self || peer >= state->rankSize) {
        return {};
    }
    CcuP2pRoutedRequest routed{};
    auto& request = routed.request;
    request.op = Op;
    uint64_t dstBytes = 0;
    const uint64_t srcVA = reinterpret_cast<uint64_t>(src.data());
    const uint64_t dstVA = reinterpret_cast<uint64_t>(dst.data());
    constexpr uint64_t align = kP2pPayloadAlignment;
    if (!GetCcuP2pBytes(src, request.bytes) || !GetCcuP2pBytes(dst, dstBytes) || dstBytes < request.bytes ||
        srcVA % align != 0 || dstVA % align != 0 || request.bytes % align != 0) {
        return {};
    }
    const auto& self = ReadCcuP2pPeer(state->peersVA, state->self);
    const auto& remote = ReadCcuP2pPeer(state->peersVA, peer);
    const auto& srcWindow = Op == CcuP2pOp::Get ? remote.payload : self.payload;
    const auto& dstWindow = Op == CcuP2pOp::Get ? self.payload : remote.payload;
    if ((state->maxPayloadBytes != 0 && request.bytes > state->maxPayloadBytes) ||
        !IsCcuP2pRange(srcWindow, srcVA, request.bytes) || !IsCcuP2pRange(dstWindow, dstVA, request.bytes)) {
        return {};
    }
    request.srcOffset = srcVA;
    request.dstOffset = dstVA;
    routed.peer = peer;
    routed.localToken = self.payload.token;
    routed.remoteToken = remote.payload.token;
    if constexpr (Op == CcuP2pOp::PutNotify) {
        const uint64_t signalVA = reinterpret_cast<uint64_t>(signal->data());
        if (!IsCcuP2pNotifyTarget(remote.signal, signalVA, dstVA, request.bytes, notifyOp)) {
            return {};
        }
        request.signalOffset = signalVA;
        request.signalValue = static_cast<uint32_t>(value);
        routed.signalToken = remote.signal.token;
    }
    return SubmitCcuP2pRouted(*state, routed, events...);
}

template <typename... Events>
PTO_INTERNAL CcuEvent SubmitCcuP2pSignal(
    Signal& signal, int32_t value, CcuExecContext& ctx, uint32_t peer, CcuP2pOp op, bool sampleOnce, Events&... events)
{
    auto* state = GetCcuP2pState(ctx);
    const uint64_t va = reinterpret_cast<uint64_t>(signal.data());
    if (state == nullptr || va % kP2pSignalBytes != 0) {
        return {};
    }
    const uint32_t target = op == CcuP2pOp::Notify ? peer : state->self;
    CcuP2pRoutedRequest routed{};
    auto& request = routed.request;
    request.op = op;
    request.signalValue = static_cast<uint32_t>(value);
    request.negTarget = uint64_t{0} - request.signalValue;
    request.samples = sampleOnce ? 1 : kSignalWaitSampleLimit;
    request.bytes = sampleOnce ? kP2pSuccess : kP2pFailure;
    if (target >= state->rankSize) {
        return {};
    }
    const auto& windows = ReadCcuP2pPeer(state->peersVA, target);
    if (!IsCcuP2pRange(windows.signal, va, kP2pSignalBytes)) {
        return {};
    }
    request.signalOffset = va;
    routed.peer = target;
    routed.signalToken = windows.signal.token;
    return SubmitCcuP2pRouted(*state, routed, events...);
}

} // namespace pto::comm::ccu

namespace pto::comm {

PTO_INST bool FinishCcu(CcuExecContext& ctx)
{
    auto* state = ccu::GetCcuP2pState(ctx);
    if (state == nullptr) {
        return false;
    }
    if (state->issued != 0) {
        // A failed request can still retire and allow Stop.
        const auto event = ccu::CcuP2pEvent(*state, state->issued);
        (void)event.Wait();
    }
    state->closed = true;
    ccu::PublishCcuP2pRouted(*state, {}, state->issued + 1);
    return true;
}

} // namespace pto::comm

#endif
