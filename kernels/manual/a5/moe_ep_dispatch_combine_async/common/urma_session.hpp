/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef PTO_MOE_EP_URMA_SESSION_H_
#define PTO_MOE_EP_URMA_SESSION_H_
#include <pto/pto-inst.hpp>
#include <pto/comm/async/urma/urma_async_intrin.hpp>
#include "common/schedule.hpp"
#include "common/device_utils.hpp"

#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
using pto::comm::AsyncEvent;
using pto::comm::AsyncSession;
using pto::comm::AsyncSubmitMode;
using pto::comm::DmaEngine;
using pto::comm::urma::UrmaCqePolicy;

enum class EpError : uint32_t {
    SUCCESS = 0,
    SESSION = 2,
    SUBMIT = 3,
    COMPLETION = 4,
    TIMEOUT = 5,
    CAPACITY = 6,
    METADATA = 7,
    COUNT = 8,
    SEND_COUNT = 9,
    SEND_BOUNDS = 11,
    SEND_SESSION = 12,
    SEND_PAYLOAD = 13,
    SEND_NOTIFY = 14,
    SEND_FLAG = 17,
    SEND_EVENT = 18,
    PEER_FAILURE = 23,
    PACK = 30,
    COUNT_EXCHANGE = 31,
    UB_LAYOUT = 41,
    NOTIFY_TIMEOUT = 42,
    SLOT_COUNT = 43,
    ROW_COUNT = 44,
    COPY = 45
};

// The native MTE3 WQE staging arena occupies the end of UB.
template <uint32_t ScratchBytes = 1024U>
AICORE inline bool RegisterPeerQueueSession(
    uint64_t workspace, uint32_t peer, uint32_t channel, AsyncSession& session, __gm__ uint8_t*& remote)
{
    if (!workspace || peer >= EP_RANKS || channel >= AUTO_CHANNELS_PER_PEER)
        return false;
    auto* info =
        reinterpret_cast<__gm__ pto::comm::urma::UrmaInfo*>(workspace) + peer * AUTO_CHANNELS_PER_PEER + channel;
    session = AsyncSession{};
    pto::comm::detail::ActivateEngineState<DmaEngine::URMA>(session);
    session.contextGm = reinterpret_cast<__gm__ uint8_t*>(info);
    session.destRankId = peer;
    session.qpIdxBase = channel;
    session.cfg.urma.qpCount = 1U;
    session.cfg.urma.cqePolicy = UrmaCqePolicy::OneCqe;
    session.syncId = EVENT_ID7;
    session.valid = true;
    if (!pto::comm::urma::detail::ValidateUrmaSession(session, peer) ||
        !pto::comm::urma::detail::ClaimUrmaSessionEpoch(session, info))
        return false;
    const uint64_t address = pto::comm::urma::detail::GetRemoteMemInfo(info, peer, channel)->addr;
    if (!address)
        return false;
    remote = reinterpret_cast<__gm__ uint8_t*>(address);
    using ScratchTile = pto::Tile<pto::TileType::Vec, uint8_t, 1, ScratchBytes, pto::BLayout::RowMajor>;
    ScratchTile scratch;
    pto::TASSIGN(scratch, 256U * 1024U - ScratchBytes);
    pto::comm::urma::BindSessionScratch(scratch, session);
    return true;
}

AICORE inline __gm__ SenderCompletion* CompletionLine(uint64_t completionAddr, uint32_t core)
{
    return reinterpret_cast<__gm__ SenderCompletion*>(completionAddr + uint64_t(core) * sizeof(SenderCompletion));
}
AICORE inline __gm__ uint32_t* FatalLine(uint64_t completionAddr)
{
    return reinterpret_cast<__gm__ uint32_t*>(completionAddr + uint64_t(AUTO_AIVS) * sizeof(SenderCompletion));
}
AICORE inline void ReportError(uint64_t completionAddr, EpError error)
{
    const uint32_t code = static_cast<uint32_t>(error);
    const uint32_t core = AivIndex();
    if (!completionAddr)
        return;
    auto* line = CompletionLine(completionAddr, core);
    // Preserve the first error on each core, replacing the initial sender sentinel.
    const uint32_t previous = line->errorCode;
    if (previous == 0U || previous == UINT32_MAX) {
        st_dev(code, reinterpret_cast<__gm__ uint32_t*>(&line->errorCode), 0);
        DcciBlock(reinterpret_cast<__gm__ uint8_t*>(line), 64U);
    }
    auto* fatal = FatalLine(completionAddr);
    st_dev(code, fatal, 0);
    DcciBlock(reinterpret_cast<__gm__ uint8_t*>(fatal), 64U);
}
AICORE inline bool CollectiveHealthy(uint64_t completionAddr)
{
    if (!completionAddr)
        return false;
    auto* p = FatalLine(completionAddr);
    DcciBlock(reinterpret_cast<__gm__ uint8_t*>(p), 64U);
    return ld_dev(p, 0) == 0U;
}

AICORE inline bool SaveFinalEvent(uint64_t completionAddr, uint32_t peer, uint32_t channel, const AsyncEvent& event)
{
    // Each channel owns one Jetty. Preserve its BB and CQE targets across kernels.
    if (event.engine != DmaEngine::URMA || event.urmaJettyBase != channel || event.urmaJettyCount != 1U)
        return false;
    uint32_t eventPeer = 0U, encodedBb = 0U;
    pto::comm::urma::detail::DecodeHandle(event.handle, eventPeer, encodedBb);
    if (eventPeer != peer || encodedBb != event.urmaTargetBbPerJetty[0])
        return false;
    auto* line = CompletionLine(completionAddr, AivIndex());
    st_dev(0U, reinterpret_cast<__gm__ uint32_t*>(&line->errorCode), 0);
    st_dev(0U, reinterpret_cast<__gm__ uint32_t*>(&line->completed), 0);
    st_dev(event.handle, reinterpret_cast<__gm__ uint64_t*>(&line->eventHandle), 0);
    st_dev(event.urmaTargetCqePerJetty[0], reinterpret_cast<__gm__ uint32_t*>(&line->targetCqe), 0);
    st_dev(peer, reinterpret_cast<__gm__ uint32_t*>(&line->peer), 0);
    st_dev(event.urmaTargetBbPerJetty[0], reinterpret_cast<__gm__ uint32_t*>(&line->targetBb), 0);
    DcciBlock(reinterpret_cast<__gm__ uint8_t*>(line), 64U);
    return true;
}

AICORE inline void DrainFinalSend(uint64_t completionAddr, uint64_t workspace, uint32_t rank)
{
    const uint32_t core = AivIndex(), peer = ChannelPeer(core);
    const uint32_t channel = ChannelIndex(core);
    if (!IsRemoteSender(core, rank))
        return;
    auto* line = CompletionLine(completionAddr, core);
    DcciBlock(reinterpret_cast<__gm__ uint8_t*>(line), 64U);
    if (line->errorCode || line->completed != 0U || line->peer != peer || line->eventHandle == 0U) {
        ReportError(completionAddr, EpError::COMPLETION);
        return;
    }
    AsyncSession session{};
    __gm__ uint8_t* remote = nullptr;
    if (!RegisterPeerQueueSession(workspace, peer, channel, session, remote)) {
        ReportError(completionAddr, EpError::SESSION);
        return;
    }
    AsyncEvent event(line->eventHandle, DmaEngine::URMA);
    event.urmaJettyBase = channel;
    event.urmaJettyCount = 1U;
    event.urmaActiveSlotMask = 1U;
    event.urmaTargetBbPerJetty[0] = line->targetBb;
    event.urmaTargetCqePerJetty[0] = line->targetCqe;
    if (!event.Wait(session)) {
        ReportError(completionAddr, EpError::COMPLETION);
        return;
    }
    st_dev(1U, reinterpret_cast<__gm__ uint32_t*>(&line->completed), 0);
    DcciBlock(reinterpret_cast<__gm__ uint8_t*>(line), 64U);
}
#endif

#endif // PTO_MOE_EP_URMA_SESSION_H_
