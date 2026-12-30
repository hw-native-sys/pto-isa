/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_PROGRAM_SUBMIT_HPP
#define PTO_COMM_ASYNC_CCU_CCU_PROGRAM_SUBMIT_HPP

#include "pto/comm/async/ccu/ccu_event.hpp"
#include "pto/comm/async/ccu/ccu_go_size.hpp"
#include "pto/comm/async/ccu/ccu_p2p_submit.hpp"
#include "pto/comm/async/ccu/ccu_request_types.hpp"
#include "pto/comm/async_common/ccu_trigger.hpp"

namespace pto::comm::ccu {

template <typename Gm>
PTO_INTERNAL bool GetCcuProgramBytes(Gm& tensor, uint64_t& bytes)
{
    using Element = typename Gm::RawDType;
    static_assert(Gm::layout == Layout::ND, "CCU program requires contiguous ND operands");
    static_assert(std::is_same_v<Element, half>, "The initial CCU program supports FP16 operands");
    uint64_t elements = 1;
    for (int dim = 4; dim >= 0; --dim) {
        const int64_t extent = tensor.GetShape(dim);
        if (extent <= 0 || static_cast<uint64_t>(extent) > UINT32_MAX / elements ||
            (extent != 1 && tensor.GetStride(dim) != static_cast<int64_t>(elements))) {
            return false;
        }
        elements *= static_cast<uint64_t>(extent);
    }
    const uint64_t addr = reinterpret_cast<uint64_t>(tensor.data());
    bytes = elements * sizeof(Element);
    return addr != 0 && addr % sizeof(Element) == 0;
}

PTO_INTERNAL bool IsCcuProgramRange(uint64_t va, uint64_t len, uint64_t base, uint64_t bytes)
{
    return base != 0 && va >= base && len <= bytes && va - base <= bytes - len;
}

namespace detail {

template <typename Gm>
PTO_INTERNAL bool ValidateCcuProgramSubmission(
    ParallelGroup<Gm>& input, ParallelGroup<Gm>& output, __gm__ CcuProgramState* state,
    __gm__ CcuProgramLaunchState* launch, uint32_t ranks, uint64_t issued)
{
    if (ranks == 0 || ranks > kCcuProgramMaxRanks || input.GetSize() != static_cast<int>(ranks) ||
        output.GetSize() != static_cast<int>(ranks) || input.GetRootIdx() != static_cast<int>(state->rankId) ||
        output.GetRootIdx() != input.GetRootIdx() || issued >= launch->workItemCount || input.tensors == nullptr ||
        output.tensors == nullptr) {
        return false;
    }

    if (issued != 0 && ::pto::comm::detail::ReadCcuCompletion(CcuEvent{state->completedVA, issued}) < issued) {
        return false;
    }

    return true;
}

template <typename Gm>
PTO_INTERNAL bool ValidateCcuProgramTensorRanges(
    ParallelGroup<Gm>& input, ParallelGroup<Gm>& output, __gm__ CcuProgramState* state,
    __gm__ CcuProgramLaunchState* launch, uint32_t ranks, uint64_t bytes, uint64_t inOff, uint64_t outOff)
{
    for (uint32_t rank = 0; rank < ranks; ++rank) {
        uint64_t inBytes = 0;
        uint64_t outBytes = 0;
        const uint64_t inVA = reinterpret_cast<uint64_t>(input[static_cast<int>(rank)].data());
        const uint64_t outVA = reinterpret_cast<uint64_t>(output[static_cast<int>(rank)].data());
        if (!GetCcuProgramBytes(input[static_cast<int>(rank)], inBytes) ||
            !GetCcuProgramBytes(output[static_cast<int>(rank)], outBytes) || inBytes != bytes || outBytes != bytes ||
            !IsCcuProgramRange(inVA, bytes, launch->bases[rank].input, launch->inputBytes) ||
            !IsCcuProgramRange(outVA, bytes, launch->bases[rank].output, launch->outputBytes) ||
            inVA - launch->bases[rank].input != inOff || outVA - launch->bases[rank].output != outOff) {
            return false;
        }
    }
    return true;
}

PTO_INTERNAL void WriteCcuProgramWords(
    __gm__ CcuProgramState* state, uint64_t issued, const uint64_t (&words)[kCcuProgramWords])
{
    if (state->parameterXN[0] != 0) {
        for (uint32_t i = 0; i < kCcuProgramWords; ++i) {
            auto* dst = reinterpret_cast<volatile __gm__ uint64_t*>(state->parameterXN[i]);
            // The mapped addresses can be on different pages. Complete each
            // scalar MMIO write before issuing the entry CKE.
            auto* mapped = reinterpret_cast<__gm__ void*>(state->parameterXN[i]);
            ::pto::comm::detail::DcciCke(mapped);
            *dst = words[i];
            ::pto::comm::detail::DcciCke(mapped);
            dsb(DSB_DDR);
        }
    } else {
        const uint64_t rowVA = state->rowsVA + issued * kCcuProgramRowStride<0>;
        auto* row = reinterpret_cast<volatile __gm__ uint64_t*>(rowVA);
        for (uint32_t i = 0; i < kCcuProgramWords; ++i) {
            row[i] = words[i];
        }
        dcci(reinterpret_cast<__gm__ void*>(rowVA), cache_line_t::SINGLE_CACHE_LINE);
    }
}

PTO_INTERNAL bool ValidateCcuProgramViewsState(
    __gm__ CcuProgramState* state, __gm__ CcuProgramLaunchState* launch, uint32_t ranks, uint64_t issued,
    uint32_t viewCount, uint32_t stageCount)
{
    if (ranks == 0 || ranks > kCcuProgramMaxRanks || state->viewsVA == 0 || state->viewCount != viewCount ||
        state->stageCount != stageCount || issued >= launch->workItemCount ||
        (issued != 0 && ::pto::comm::detail::ReadCcuCompletion(CcuEvent{state->completedVA, issued}) < issued)) {
        return false;
    }

    return true;
}

PTO_INTERNAL bool ResolveCcuProgramGo(const __gm__ CcuProgramState* state, uint64_t bytes, GoConfig& cfg, GoSize& go)
{
    cfg = {state->loopCount, CCU_MS_INTERLEAVE, state->chunkBytes};
    const auto mode = state->adaptiveMode;
    if (mode != CcuAdaptiveLoopMode::None) {
        const uint64_t index = (bytes - 1U) / CCU_MS_SIZE;
        const uint16_t packed = index < CcuTuningLut::kEntries ? state->tuning.plans[index] : 0U;
        const auto plan = SelectCcuLoopPlan(bytes, cfg.loopCount, state->rankSize, mode, packed);
        cfg.loopCount = plan.loops;
        cfg.memSlice = static_cast<uint64_t>(plan.msPerLoop) * CCU_MS_SIZE;
    }
    const bool whole = mode == CcuAdaptiveLoopMode::ReduceMultiLayout  ? (cfg.memSlice > CCU_MS_SIZE) :
                       mode == CcuAdaptiveLoopMode::DirectDynamicGrain ? false :
                                                                         state->requiresFullChunk;
    return TryCalcCcuProgramGoSize(bytes, cfg, whole, go);
}

PTO_INTERNAL void PublishCompactCcuProgramRow(
    __gm__ CcuProgramState* state, __gm__ CcuProgramLaunchState* launch, uint64_t issued, uint64_t bytes,
    uint64_t inOff, uint64_t outOff, const GoConfig& cfg, const GoSize& go)
{
    uint64_t word0 = inOff;
    uint64_t word1 = bytes;
    uint64_t word3 = go.loopIterNum;
    uint64_t word5 = go.residual;
    uint64_t word7 = outOff;
    EncodeAdaptiveLoopWords(go, bytes, cfg, state->adaptiveMode, word0, word1, word3, word5, word7);
    const uint64_t words[kCcuProgramWords] = {
        word0,
        word1,
        go.addrOffset,
        word3,
        go.parallelParam,
        word5,
        issued + 1 == launch->workItemCount ? uint64_t{1} : uint64_t{0},
        word7};
    WriteCcuProgramWords(state, issued, words);
    launch->issued = issued + 1;
    dcci(reinterpret_cast<__gm__ void*>(launch), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    CkeTrigger(state->entryVA, state->gateMask, nullptr);
}

} // namespace detail

template <typename Gm>
PTO_INTERNAL CcuEvent SubmitCcuProgram(ParallelGroup<Gm>& input, ParallelGroup<Gm>& output, CcuExecContext ctx)
{
    if (ctx.stateVA == 0 || (ctx.stateVA & kCcuP2pContextTag) != 0) {
        return {};
    }
    auto* state = reinterpret_cast<__gm__ CcuProgramState*>(ctx.stateVA);
    auto* launch = &state->launch;
    dcci(reinterpret_cast<__gm__ void*>(launch), cache_line_t::SINGLE_CACHE_LINE);
    const uint32_t ranks = state->rankSize;
    const uint64_t issued = launch->issued;
    if (!detail::ValidateCcuProgramSubmission(input, output, state, launch, ranks, issued)) {
        return {};
    }
    for (uint32_t rank = 0; rank < ranks; rank += 64 / sizeof(CcuProgramPeerBase)) {
        dcci(reinterpret_cast<__gm__ void*>(&launch->bases[rank]), cache_line_t::SINGLE_CACHE_LINE);
    }
    uint64_t bytes = 0;
    if (!GetCcuProgramBytes(input[0], bytes) || bytes == 0 || bytes > state->payloadCapacity) {
        return {};
    }
    const uint64_t inOff = reinterpret_cast<uint64_t>(input[0].data()) - launch->bases[0].input;
    const uint64_t outOff = reinterpret_cast<uint64_t>(output[0].data()) - launch->bases[0].output;
    GoConfig cfg{};
    GoSize go{};
    if (!detail::ValidateCcuProgramTensorRanges(input, output, state, launch, ranks, bytes, inOff, outOff) ||
        !detail::ResolveCcuProgramGo(state, bytes, cfg, go)) {
        return {};
    }
    detail::PublishCompactCcuProgramRow(state, launch, issued, bytes, inOff, outOff, cfg, go);
    return CcuEvent{state->completedVA, issued + 1};
}

PTO_INTERNAL void RefreshCcuProgramView(const __gm__ CcuProgramViewState& view, uint32_t ranks)
{
    auto* address = reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ CcuProgramViewState*>(&view));
    const uint32_t bytes = offsetof(CcuProgramViewState, base) + ranks * sizeof(uint64_t);
    for (uint32_t i = 0; i < bytes; i += 64) {
        dcci(reinterpret_cast<__gm__ void*>(address + i), cache_line_t::SINGLE_CACHE_LINE);
    }
}

template <typename Gm>
PTO_INTERNAL bool BindCcuProgramView(
    ParallelGroup<Gm>& group, const __gm__ CcuProgramViewState& view, uint32_t ranks, uint64_t& commonBytes,
    uint64_t& offset)
{
    if (group.GetSize() != static_cast<int>(ranks) || group.tensors == nullptr ||
        (view.root != kCcuUnboundRoot && group.GetRootIdx() != static_cast<int>(view.root))) {
        return false;
    }
    offset = reinterpret_cast<uint64_t>(group[0].data()) - view.base[0];
    for (uint32_t rank = 0; rank < ranks; ++rank) {
        auto& tensor = group[static_cast<int>(rank)];
        uint64_t bytes = 0;
        const uint64_t va = reinterpret_cast<uint64_t>(tensor.data());
        if (!GetCcuProgramBytes(tensor, bytes) || !IsCcuProgramRange(va, bytes, view.base[rank], view.bytes) ||
            va - view.base[rank] != offset || (commonBytes != 0 && bytes != commonBytes)) {
            return false;
        }
        commonBytes = bytes;
    }
    return true;
}

template <uint32_t ViewCount, uint32_t... Slots>
PTO_INTERNAL void WriteCcuProgramRow(
    uint64_t rowVA, uint64_t bytes, const GoConfig& cfg, const GoSize& go, CcuAdaptiveLoopMode adaptiveMode,
    uint64_t issued, const __gm__ CcuProgramLaunchState& launch,
    const uint64_t (&offsets)[ViewCount == 0 ? 1 : ViewCount])
{
    constexpr uint32_t stageCount = sizeof...(Slots) / 2;
    uint64_t word0 = 0;
    uint64_t word1 = bytes;
    uint64_t word3 = go.loopIterNum;
    uint64_t word5 = go.residual;
    uint64_t word7 = 0;
    EncodeAdaptiveLoopWords(go, bytes, cfg, adaptiveMode, word0, word1, word3, word5, word7);
    auto* row = reinterpret_cast<volatile __gm__ uint64_t*>(rowVA);
    row[0] = word0;
    row[1] = word1;
    row[2] = go.addrOffset;
    row[3] = word3;
    row[4] = go.parallelParam;
    row[5] = word5;
    row[6] = issued + 1 == launch.workItemCount ? 1 : 0;
    row[7] = word7;
    constexpr uint32_t slots[] = {Slots...};
    for (uint32_t i = 0; i < sizeof...(Slots); ++i) {
        row[kCcuProgramWords + i] = slots[i] < ViewCount ? offsets[slots[i]] : 0;
    }
    for (uint32_t i = 0; i < kCcuProgramRowStride<stageCount>; i += 64) {
        dcci(reinterpret_cast<__gm__ void*>(rowVA + i), cache_line_t::SINGLE_CACHE_LINE);
    }
}

template <bool Routed>
PTO_INTERNAL void PublishCcuProgramRequest(__gm__ CcuProgramState& state, uint64_t issued)
{
    state.launch.issued = issued + 1;
    dcci(reinterpret_cast<__gm__ void*>(&state.launch), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    CkeTrigger(state.entryVA, Routed ? CCU_GATE_MASK : state.gateMask, nullptr);
}

template <uint32_t... Slots, typename Gm, typename... Groups>
PTO_INTERNAL CcuEvent SubmitCcuProgramViews(CcuExecContext ctx, ParallelGroup<Gm>& first, Groups&... rest)
{
    constexpr uint32_t viewCount = 1 + sizeof...(Groups);
    constexpr uint32_t stageCount = sizeof...(Slots) / 2;
    static_assert(sizeof...(Slots) % 2 == 0 && stageCount > 0 && stageCount <= kCcuProgramMaxStages);
    static_assert(viewCount <= kCcuProgramMaxViews && (std::is_same_v<Groups, ParallelGroup<Gm>> && ...));

    if (ctx.stateVA == 0 || (ctx.stateVA & kCcuP2pContextTag) != 0) {
        return {};
    }
    auto* state = reinterpret_cast<__gm__ CcuProgramState*>(ctx.stateVA);
    auto* launch = &state->launch;
    dcci(reinterpret_cast<__gm__ void*>(launch), cache_line_t::SINGLE_CACHE_LINE);
    const uint32_t ranks = state->rankSize;
    const uint64_t issued = launch->issued;
    if (!detail::ValidateCcuProgramViewsState(state, launch, ranks, issued, viewCount, stageCount)) {
        return {};
    }
    auto* views = reinterpret_cast<__gm__ CcuProgramViewState*>(state->viewsVA);
    ParallelGroup<Gm>* groups[] = {&first, &rest...};
    uint64_t offsets[viewCount]{};
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < viewCount; ++i) {
        RefreshCcuProgramView(views[i], ranks);
        if (!BindCcuProgramView(*groups[i], views[i], ranks, bytes, offsets[i])) {
            return {};
        }
    }
    GoConfig cfg{};
    GoSize go{};
    if (bytes == 0 || bytes > state->payloadCapacity || !detail::ResolveCcuProgramGo(state, bytes, cfg, go)) {
        return {};
    }
    const uint64_t rowVA = state->rowsVA + issued * kCcuProgramRowStride<stageCount>;
    WriteCcuProgramRow<viewCount, Slots...>(rowVA, bytes, cfg, go, state->adaptiveMode, issued, *launch, offsets);
    PublishCcuProgramRequest<false>(*state, issued);
    return CcuEvent{state->completedVA, issued + 1};
}

template <CcuFusionOpKind Op, typename Gm, typename... Events>
PTO_INTERNAL CcuEvent SubmitCcuCollective(
    ParallelGroup<Gm>& input, ParallelGroup<Gm>& output, CcuExecContext ctx, ReduceOp reduceOp, Events&... events)
{
    static_assert(
        static_cast<uint32_t>(ReduceOp::Sum) == 0 && static_cast<uint32_t>(ReduceOp::Max) == 1 &&
            static_cast<uint32_t>(ReduceOp::Min) == 2,
        "Keep the registered reduction encoding consistent with ReduceOp");
    if (ctx.stateVA == 0 || (ctx.stateVA & kCcuP2pContextTag) != 0) {
        return {};
    }
    const auto* state = reinterpret_cast<const __gm__ CcuProgramState*>(ctx.stateVA);
    if (state->singleOp != static_cast<uint32_t>(Op) ||
        (Op == CcuFusionOpKind::Reduce && state->reduceOp != static_cast<uint32_t>(reduceOp)) ||
        !WaitCcuDependencies(events...)) {
        return {};
    }
    return SubmitCcuProgramViews<0, 1>(ctx, input, output);
}

template <uint32_t StageCount, uint32_t ViewCount>
struct CcuRoutedWork {
    static constexpr uint32_t kStages = StageCount;
    static constexpr uint32_t kViews = ViewCount;
    __gm__ CcuProgramState* state{nullptr};
    uint64_t issued{0};
    uint64_t bytes{0};
    uint64_t offsets[ViewCount == 0 ? 1 : ViewCount]{};
    // The AIV stack can place a local array below a cache-line boundary. Keep
    // natural alignment here and use the padded GM stride only when publishing.
    CcuP2pRouteData<alignof(uint64_t)> routes[StageCount]{};
};

PTO_INTERNAL CcuEvent CcuRoutedWorkEvent(const __gm__ CcuProgramState& state, uint64_t seq)
{
    return {state.completedVA + (seq - 1) * sizeof(uint64_t), seq | kCcuP2pSequenceTag};
}

template <typename Work>
PTO_INTERNAL bool BeginCcuRoutedWork(CcuExecContext ctx, uint32_t routedStages, Work& work)
{
    if (ctx.stateVA == 0 || (ctx.stateVA & kCcuP2pContextTag) != 0) {
        return false;
    }
    auto* state = reinterpret_cast<__gm__ CcuProgramState*>(ctx.stateVA);
    auto& launch = state->launch;
    dcci(reinterpret_cast<__gm__ void*>(&launch), cache_line_t::SINGLE_CACHE_LINE);
    const uint64_t issued = launch.issued;
    if (state->routedStages != routedStages || state->stageCount != Work::kStages || state->viewCount != Work::kViews ||
        state->rankSize == 0 || state->rankSize > kCcuProgramMaxRanks || state->peersVA == 0 || state->rowsVA == 0 ||
        issued >= launch.workItemCount ||
        (issued != 0 && ::pto::comm::detail::ReadCcuCompletion(CcuRoutedWorkEvent(*state, issued)) == 0)) {
        return false;
    }
    work.state = state;
    work.issued = issued;
    return true;
}

template <typename Work, typename Gm>
PTO_INTERNAL bool BindCcuRoutedView(Work& work, uint32_t index, ParallelGroup<Gm>& group)
{
    const auto* views = reinterpret_cast<const __gm__ CcuProgramViewState*>(work.state->viewsVA);
    RefreshCcuProgramView(views[index], work.state->rankSize);
    return BindCcuProgramView(group, views[index], work.state->rankSize, work.bytes, work.offsets[index]);
}

template <CcuP2pOp Op, typename Work, typename Dst, typename Src>
PTO_INTERNAL bool BindCcuRoutedTransfer(
    Work& work, uint32_t index, Dst& dst, Src& src, uint32_t peer, Signal* signal, int32_t value, NotifyOp notifyOp)
{
    static_assert(
        std::is_same_v<typename Dst::RawDType, typename Src::RawDType>,
        "CCU point-to-point operands must use the same element type");
    const auto& state = *work.state;
    if (peer >= state.rankSize || peer == state.rankId) {
        return false;
    }
    const auto& self = ReadCcuP2pPeer(state.peersVA, state.rankId);
    const auto& remote = ReadCcuP2pPeer(state.peersVA, peer);
    auto& route = work.routes[index];
    auto& request = route.request;
    request.op = Op;
    request.srcOffset = reinterpret_cast<uint64_t>(src.data());
    request.dstOffset = reinterpret_cast<uint64_t>(dst.data());
    uint64_t capacity = 0;
    constexpr uint64_t alignment = kP2pPayloadAlignment;
    const auto& source = Op == CcuP2pOp::Get ? remote.payload : self.payload;
    const auto& dest = Op == CcuP2pOp::Get ? self.payload : remote.payload;
    if (!GetCcuP2pBytes(src, request.bytes) || !GetCcuP2pBytes(dst, capacity) || request.bytes > capacity ||
        request.bytes > state.payloadCapacity || request.bytes % alignment != 0 || request.srcOffset % alignment != 0 ||
        request.dstOffset % alignment != 0 || !IsCcuP2pRange(source, request.srcOffset, request.bytes) ||
        !IsCcuP2pRange(dest, request.dstOffset, request.bytes)) {
        return false;
    }
    route.peer = peer;
    route.localToken = self.payload.token;
    route.remoteToken = remote.payload.token;
    if constexpr (Op == CcuP2pOp::PutNotify) {
        const uint64_t va = reinterpret_cast<uint64_t>(signal->data());
        if (!IsCcuP2pNotifyTarget(remote.signal, va, request.dstOffset, request.bytes, notifyOp)) {
            return false;
        }
        request.signalOffset = va;
        request.signalValue = static_cast<uint32_t>(value);
        route.signalToken = remote.signal.token;
    }
    return true;
}

template <typename Work>
PTO_INTERNAL bool BindCcuRoutedNotify(
    Work& work, uint32_t index, Signal& signal, int32_t value, NotifyOp op, uint32_t peer)
{
    const auto& state = *work.state;
    if (op != NotifyOp::Set || peer >= state.rankSize) {
        return false;
    }
    const auto& window = ReadCcuP2pPeer(state.peersVA, peer).signal;
    const uint64_t va = reinterpret_cast<uint64_t>(signal.data());
    if (va % kP2pSignalBytes != 0 || !IsCcuP2pRange(window, va, kP2pSignalBytes)) {
        return false;
    }
    auto& route = work.routes[index];
    route.request.op = CcuP2pOp::Notify;
    route.request.signalOffset = va;
    route.request.signalValue = static_cast<uint32_t>(value);
    route.peer = peer;
    route.signalToken = window.token;
    return true;
}

template <bool SampleOnce, typename Work>
PTO_INTERNAL bool BindCcuRoutedWait(Work& work, uint32_t index, Signal& signal, int32_t value, WaitCmp cmp)
{
    const auto& state = *work.state;
    const auto& window = ReadCcuP2pPeer(state.peersVA, state.rankId).signal;
    const uint64_t va = reinterpret_cast<uint64_t>(signal.data());
    if ((cmp != WaitCmp::EQ && cmp != WaitCmp::NE) || va % kP2pSignalBytes != 0 ||
        !IsCcuP2pRange(window, va, kP2pSignalBytes)) {
        return false;
    }
    auto& route = work.routes[index];
    route.request.op = cmp == WaitCmp::EQ ? CcuP2pOp::WaitEq : CcuP2pOp::WaitNe;
    route.request.signalOffset = va;
    route.request.negTarget = uint64_t{0} - static_cast<uint32_t>(value);
    route.request.samples = SampleOnce ? 1 : kSignalWaitSampleLimit;
    route.request.bytes = SampleOnce ? kP2pSuccess : kP2pFailure;
    route.peer = state.rankId;
    return true;
}

template <uint32_t... Slots, typename Work>
PTO_INTERNAL CcuEvent PublishCcuRoutedWork(Work& work)
{
    constexpr uint32_t stages = Work::kStages;
    static_assert(sizeof...(Slots) == 2 * stages);
    auto& state = *work.state;
    const uint64_t bytes = work.bytes;
    const GoConfig cfg{state.loopCount, CCU_MS_INTERLEAVE, state.chunkBytes};
    GoSize go{};
    if constexpr (Work::kViews != 0) {
        if (bytes == 0 || bytes > state.payloadCapacity ||
            !TryCalcCcuProgramGoSize(bytes, cfg, state.requiresFullChunk, go)) {
            return {};
        }
    }
    const uint64_t rowVA = state.rowsVA + work.issued * kCcuRoutedProgramRowStride<stages>;
    WriteCcuProgramRow<Work::kViews, Slots...>(
        rowVA, bytes, cfg, go, CcuAdaptiveLoopMode::None, work.issued, state.launch, work.offsets);
    for (uint32_t i = 0; i < stages; ++i) {
        if (((state.routedStages >> i) & 1u) != 0) {
            const uint64_t address = rowVA + kCcuProgramRowStride<stages> + i * sizeof(CcuP2pRoutedRequest);
            const auto& route = work.routes[i];
            WriteCcuP2pRequest(address, route.request);
            const uint64_t routeVA = address + offsetof(CcuP2pRoutedRequest, peer);
            auto* dst = reinterpret_cast<volatile __gm__ uint64_t*>(routeVA);
            dst[0] = route.peer;
            dst[1] = route.localToken;
            dst[2] = route.remoteToken;
            dst[3] = route.signalToken;
            dcci(reinterpret_cast<__gm__ void*>(routeVA), cache_line_t::SINGLE_CACHE_LINE);
        }
    }
    PublishCcuProgramRequest<true>(state, work.issued);
    return CcuRoutedWorkEvent(state, work.issued + 1);
}

#if defined(__CCE_AICORE__)
PTO_INTERNAL ::pto::RecordEvent WaitCcuRoutedRecord(CcuEvent event)
{
    if (!event.Wait()) {
        trap();
    }
    return {};
}
#endif

PTO_INTERNAL bool TestCcuRoutedSample(CcuEvent event)
{
    if (!event.Wait()) {
        trap();
        return false;
    }
    return ::pto::comm::detail::ReadCcuCompletion(event) == kP2pMatched;
}

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_PROGRAM_SUBMIT_HPP
