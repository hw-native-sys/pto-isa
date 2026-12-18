/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_INTRIN_HPP
#define PTO_COMM_ASYNC_URMA_INTRIN_HPP

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_async_post.hpp"

namespace pto {
namespace comm {
namespace urma {

PTO_INTERNAL bool BuildSession(__gm__ uint8_t* workspace, AsyncSession& session, uint32_t syncId = 0U)
{
    session = AsyncSession{};
    // AsyncSession{} leaves cfg/rt on their SDMA alternative, so the URMA ones
    // have to be activated explicitly rather than inherited from the defaults.
    ::pto::comm::detail::ActivateEngineState<DmaEngine::URMA>(session);
    session.contextGm = workspace;
    // destRankId and qpIdxBase keep the zeros AsyncSession{} gave them; the shared-pool path below
    // is the only one that moves qpIdxBase off its base.
    session.cfg.urma.qpCount = 1;
    session.cfg.urma.cqePolicy = UrmaCqePolicy::OneCqe;
    if (workspace == nullptr || syncId > kUrmaMaxSyncId || !detail::CheckUrmaSqeLayout() ||
        !detail::CheckUrmaCqeLayout()) {
        return false;
    }
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(workspace);
    session.cfg.urma.shareCq = info->sharedJfcStateAddress != 0U ? 1U : 0U;
#ifdef __CPU_SIM
    // Shared CQ sessions require the NPU implementation; private CPU sessions remain supported.
    if (session.cfg.urma.shareCq) {
        return false;
    }
#endif
    const uint64_t runtimeBytes =
        sizeof(UrmaAivRuntimeHeader) + info->gatherQueueStageCapacity * kUrmaGatherQueueRuntimeBytes;
    const uint64_t runtimeStride = (runtimeBytes + kCacheLineSize - 1U) & ~(uint64_t{kCacheLineSize} - 1U);
    const uint32_t jettiesPerCore = info->jettiesPerCore;
    if (jettiesPerCore == 0U || jettiesPerCore > kUrmaMaxJettiesPerCore ||
        (info->gatherRuntimeBase != 0U && info->gatherRuntimeStride != runtimeStride)) {
        return false;
    }
    session.qpIdxBase = 0;
    session.syncId = syncId;
    session.cfg.urma.qpCount = jettiesPerCore;
    const uint32_t logicalAivId = static_cast<uint32_t>(get_block_idx() * get_subblockdim() + get_subblockid());
    const uint32_t jettyIdxBound = detail::UrmaJettyIdxBound(info);
    session.valid =
        (jettiesPerCore <= jettyIdxBound) && (logicalAivId <= (jettyIdxBound - jettiesPerCore) / jettiesPerCore);
    if (session.valid) {
        session.qpIdxBase = logicalAivId * jettiesPerCore;
        if (!detail::ClaimUrmaSessionEpoch(session, info)) {
            session.valid = false;
        }
    }
    return session.valid;
}

template <typename ScratchTile>
PTO_INTERNAL void BindSessionScratch(ScratchTile& scratchTile, AsyncSession& session)
{
    static_assert(is_tile_data_v<ScratchTile>, "scratchTile must be a pto::Tile type");
    static_assert(ScratchTile::Loc == TileType::Vec, "scratchTile must be in Vec(UB) memory");
    constexpr uint32_t scratchBytes = static_cast<uint32_t>(ScratchTile::Numel * sizeof(typename ScratchTile::DType));
    static_assert(scratchBytes >= detail::kUrmaBbSizeBytes, "URMA scratchTile must fit at least one WQEBB");
    detail::FlushUrmaStagedWqes(session);
    session.tmpBufAddr = reinterpret_cast<__ubuf__ uint8_t*>(scratchTile.data());
    session.tmpBufSize = scratchBytes;
    session.rt.urma.stagingPrefilledBbCount = 0U;
}

AICORE inline AsyncEvent MakeUrmaNotifyEvent(const detail::UrmaPostResult& result, const AsyncSession& session)
{
    if ((result.failed && result.beginCqe == result.targetCqe) || result.jetty < session.qpIdxBase ||
        result.jetty - session.qpIdxBase >= session.cfg.urma.qpCount) {
        return AsyncEvent::Failed(DmaEngine::URMA);
    }
    const uint32_t slot = result.jetty - session.qpIdxBase;
    uint32_t peer = 0U;
    uint32_t targetBb = 0U;
    detail::DecodeHandle(result.handle, peer, targetBb);
    AsyncEvent event(0U, DmaEngine::URMA);
    event.postFailed = result.failed;
    detail::SetUrmaEventSlot(
        event, slot, targetBb, detail::UrmaEventBeginCqe(result.beginCqe, result.targetCqe, !result.failed),
        result.targetCqe);
    detail::FinishUrmaEvent(event, session, peer);
    return event;
}

// Symmetric MR base VA of a peer, or 0 if the peer is out of range — 0 faults on
// first use instead of returning an address read from past the table. addr does
// not vary across jetties, so any jetty's row will do.
AICORE inline uint64_t UrmaPeerMrBaseAddr(__gm__ uint8_t* urmaWorkspace, uint32_t peerRank)
{
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(urmaWorkspace);
    if (peerRank >= info->rankCount) {
        return 0U;
    }
    return detail::GetRemoteMemInfo(info, peerRank, 0U)->addr;
}

} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_INTRIN_HPP
