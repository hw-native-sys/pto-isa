/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_COMMON_ASYNC_EVENT_IMPL_HPP
#define PTO_COMM_ASYNC_COMMON_ASYNC_EVENT_IMPL_HPP

#include "pto/comm/comm_types.hpp"
#include "pto/comm/async_common/async_types.hpp"
#include "pto/comm/async/sdma/sdma_async_intrin.hpp"
#ifdef PTO_URMA_SUPPORTED
#include "pto/comm/async/urma/urma_async_intrin.hpp"
#endif
#ifdef PTO_RDMA_SUPPORTED
#include "pto/comm/async/rdma/rdma_async_intrin.hpp"
#endif

namespace pto {
namespace comm {

template <DmaEngine engine = DmaEngine::SDMA, typename ScratchTile>
PTO_INTERNAL bool BuildAsyncSession(
    ScratchTile& scratchTile, __gm__ uint8_t* workspace, AsyncSession& session, uint32_t syncId = 0,
    const sdma::SdmaBaseConfig& baseConfig = {sdma::kDefaultSdmaBlockBytes, 0, 1},
    uint32_t channelGroupIdx = sdma::kAutoChannelGroupIdx)
{
    if constexpr (engine == DmaEngine::SDMA) {
        // BuildSdmaSession activates the SDMA alternative, which sets session.engine.
        session.valid = sdma::BuildSdmaSession(scratchTile, workspace, session, syncId, baseConfig, channelGroupIdx);
        return session.valid;
    } else {
        static_assert(
            engine == DmaEngine::SDMA,
            "This overload is for SDMA; use the engine-specific BuildAsyncSession overload for URMA or RDMA");
        return false;
    }
}

#ifdef PTO_URMA_SUPPORTED
// Reserve syncId on S <-> MTE3 and, for SIMT Gather, S <-> V.
// An explicitly enabled SIMT session needs enough UB for one wave.
template <DmaEngine engine, typename ScratchTile>
PTO_INTERNAL bool BuildAsyncSession(
    __gm__ uint8_t* workspace, ScratchTile& scratchTile, AsyncSession& session, uint32_t syncId = 0U,
    bool gatherUseSimt = false)
{
    static_assert(engine == DmaEngine::URMA, "This overload is for URMA only");
    if (!urma::BuildSession(workspace, session, syncId)) {
        return false;
    }
    urma::BindSessionScratch(scratchTile, session);
#if defined(PTO_URMA_GATHER_SIMT_AVAILABLE)
    session.valid = !gatherUseSimt || session.tmpBufSize >= sizeof(urma::UrmaGatherSimtScratch);
#else
    session.valid = !gatherUseSimt;
#endif
    session.cfg.urma.gatherUseSimt = gatherUseSimt && session.valid;
    return session.valid;
}

template <DmaEngine engine>
PTO_INTERNAL bool BuildAsyncSession(__gm__ uint8_t* workspace, AsyncSession& session, uint32_t syncId = 0U)
{
    static_assert(engine == DmaEngine::URMA, "This overload is for URMA only");
    return urma::BuildSession(workspace, session, syncId);
}

template <DmaEngine engine>
PTO_INTERNAL bool BuildAsyncSession(
    __gm__ uint8_t* workspace, uint32_t destRankId, AsyncSession& session, uint32_t syncId = 0U)
{
    static_assert(engine == DmaEngine::URMA, "This overload is for URMA only");
    if (!BuildAsyncSession<engine>(workspace, session, syncId)) {
        return false;
    }
    session.destRankId = destRankId;
    return session.valid;
}
#endif

#ifdef PTO_RDMA_SUPPORTED
// Peer-independent RDMA session builder. The explicit-peer TPUT_ASYNC and
// TGET_ASYNC overloads can reuse this session for multiple remote ranks.
// qpIdx selects one of the workspace's QPs for every peer; existing calls use QP0.
template <DmaEngine engine, typename ScratchTile>
PTO_INTERNAL bool BuildAsyncSession(
    ScratchTile& scratchTile, __gm__ uint8_t* workspace, uint32_t myPe, AsyncSession& session, uint32_t syncId = 0,
    uint32_t qpIdx = 0)
{
    static_assert(engine == DmaEngine::RDMA, "This overload is for RDMA only");
    rdma::RdmaTmpBuffer tmpBuf{};
    if (!rdma::detail::MakeTmpBufferFromTile(scratchTile, tmpBuf)) {
        session = AsyncSession{};
        return false;
    }
    return rdma::BuildSession(workspace, myPe, tmpBuf, syncId, session, qpIdx);
}

// Peer-bound RDMA builder retained for callers that use the original async
// overload without an explicit peer.
template <DmaEngine engine, typename ScratchTile>
PTO_INTERNAL bool BuildAsyncSession(
    ScratchTile& scratchTile, __gm__ uint8_t* workspace, uint32_t destRankId, uint32_t myPe, AsyncSession& session,
    uint32_t syncId = 0, uint32_t qpIdx = 0)
{
    static_assert(engine == DmaEngine::RDMA, "This overload is for RDMA only");
    rdma::RdmaTmpBuffer tmpBuf{};
    if (!rdma::detail::MakeTmpBufferFromTile(scratchTile, tmpBuf)) {
        session = AsyncSession{};
        return false;
    }
    return rdma::BuildSession(workspace, destRankId, myPe, tmpBuf, syncId, session, qpIdx);
}
#endif

// ============================================================================
// AsyncEvent::Wait / Test — AsyncSession overloads (primary user API)
// ============================================================================

PTO_INTERNAL bool AsyncEvent::Wait(const AsyncSession& session) const
{
    if (postFailed) {
        return false;
    }
    if (handle == 0) {
        return true;
    }
    switch (session.engine) {
        case DmaEngine::SDMA:
#if defined(__COSTMODEL)
            if (costmodelSimulated || session.rt.sdma.postDoneBase == nullptr) {
                uint64_t postId = 0ULL;
                uint32_t queueCount = 0U;
                return session.valid && engine == DmaEngine::SDMA &&
                       sdma::detail::DecodeSdmaEventHandle(handle, postId, queueCount) &&
                       postId <= session.rt.sdma.nextPostId && queueCount <= session.cfg.sdma.queueNum;
            }
#endif
            return sdma::detail::SdmaWaitEvent(handle, session);
#ifdef PTO_URMA_SUPPORTED
        case DmaEngine::URMA:
            return urma::detail::UrmaEventComplete(*this, session, true);
#endif
#ifdef PTO_RDMA_SUPPORTED
        case DmaEngine::RDMA:
            return rdma::WaitEvent(handle, session);
#endif
        default:
            return false;
    }
}

PTO_INTERNAL bool AsyncEvent::Test(const AsyncSession& session) const
{
    if (postFailed) {
        return false;
    }
    if (handle == 0) {
        return true;
    }
    switch (session.engine) {
        case DmaEngine::SDMA:
#if defined(__COSTMODEL)
            if (costmodelSimulated || session.rt.sdma.postDoneBase == nullptr) {
                uint64_t postId = 0ULL;
                uint32_t queueCount = 0U;
                return session.valid && engine == DmaEngine::SDMA &&
                       sdma::detail::DecodeSdmaEventHandle(handle, postId, queueCount) &&
                       postId <= session.rt.sdma.nextPostId && queueCount <= session.cfg.sdma.queueNum;
            }
#endif
            return sdma::detail::SdmaTestEvent(handle, session);
#ifdef PTO_URMA_SUPPORTED
        case DmaEngine::URMA:
            return urma::detail::UrmaEventComplete(*this, session, false);
#endif
#ifdef PTO_RDMA_SUPPORTED
        case DmaEngine::RDMA:
            return rdma::TestEvent(handle, session);
#endif
        default:
            return false;
    }
}

PTO_INTERNAL uint32_t AsyncEvent::CompletionRecordCount(const AsyncSession& session) const
{
    if (handle == 0ULL) {
        return 0U;
    }
    if (!session.valid || engine != session.engine) {
        return kCompletionRecordCountError;
    }
    switch (session.engine) {
        case DmaEngine::SDMA: {
            uint64_t postId = 0ULL;
            uint32_t queueCount = 0U;
            return sdma::detail::DecodeSdmaEventHandle(handle, postId, queueCount) &&
                           session.rt.sdma.postDoneBase != nullptr ?
                       queueCount :
                       kCompletionRecordCountError;
        }
#ifdef PTO_URMA_SUPPORTED
        case DmaEngine::URMA:
            return urma::detail::UrmaEventCompletionRecordCount(*this, session);
#endif
#ifdef PTO_RDMA_SUPPORTED
        case DmaEngine::RDMA: {
            AsyncCompletionRecord record{};
            return rdma::GetRdmaCompletionRecord(handle, session, record) ? 1U : kCompletionRecordCountError;
        }
#endif
        default:
            return kCompletionRecordCountError;
    }
}

PTO_INTERNAL AsyncCompletionRecord AsyncEvent::CompletionRecordAt(const AsyncSession& session, uint32_t idx) const
{
    AsyncCompletionRecord record{};
    if (!session.valid || handle == 0ULL || engine != session.engine) {
        return record;
    }
    switch (session.engine) {
        case DmaEngine::SDMA: {
            uint64_t postId = 0ULL;
            uint32_t queueCount = 0U;
            if (!sdma::detail::DecodeSdmaEventHandle(handle, postId, queueCount) || idx >= queueCount ||
                session.rt.sdma.postDoneBase == nullptr) {
                return record;
            }
            record.addr = sdma::detail::GetPostDoneRecordAddr(session.rt.sdma.postDoneBase, idx);
            record.expected = postId;
            record.kind = CompletionKind::SDMA_POST_DONE;
            return record;
        }
#ifdef PTO_URMA_SUPPORTED
        case DmaEngine::URMA:
            return urma::detail::UrmaEventCompletionRecordAt(*this, session, idx);
#endif
#ifdef PTO_RDMA_SUPPORTED
        case DmaEngine::RDMA:
            if (idx == 0U) {
                (void)rdma::GetRdmaCompletionRecord(handle, session, record);
            }
            return record;
#endif
        default:
            return record;
    }
}

} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_COMMON_ASYNC_EVENT_IMPL_HPP
