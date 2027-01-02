/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// RDMA device dispatch. Public async code enters here, and the workspace backend
// id selects the compiled NIC implementation.

#ifndef PTO_COMM_ASYNC_RDMA_ASYNC_INTRIN_HPP
#define PTO_COMM_ASYNC_RDMA_ASYNC_INTRIN_HPP

#include "pto/comm/async_common/async_types.hpp"
#include "pto/comm/async/rdma/rdma_device_common.hpp"
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
#include "pto/comm/async/rdma/backends/in_die/in_die_backend.hpp"
#endif
#ifdef PTO_RDMA_BACKEND_HNS_1825_SUPPORTED
#include "pto/comm/async/rdma/backends/hns_1825/hns_1825_backend.hpp"
#endif

namespace pto {
namespace comm {
namespace rdma {

AICORE inline bool BuildSession(
    __gm__ uint8_t* workspace, uint32_t myPe, const RdmaTmpBuffer& tmpBuf, uint32_t syncId, RdmaSession& session,
    uint32_t qpIdx = 0)
{
    session = {};
    __gm__ RdmaInfo* info = reinterpret_cast<__gm__ RdmaInfo*>(workspace);
    if (!IsWorkspaceHeaderValid(info)) {
        return false;
    }
    switch (info->backend) {
#ifdef PTO_RDMA_BACKEND_HNS_1825_SUPPORTED
        case RdmaBackend::HNS_1825:
            return hns_1825::BuildSession(workspace, myPe, tmpBuf, syncId, session, qpIdx);
#endif
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        case RdmaBackend::IN_DIE:
            return in_die::BuildSession(workspace, myPe, tmpBuf, syncId, session, qpIdx);
#endif
        default:
            return false;
    }
}

AICORE inline bool BuildSession(
    __gm__ uint8_t* workspace, uint32_t destRankId, uint32_t myPe, const RdmaTmpBuffer& tmpBuf, uint32_t syncId,
    RdmaSession& session, uint32_t qpIdx = 0)
{
    session = {};
    __gm__ RdmaInfo* info = reinterpret_cast<__gm__ RdmaInfo*>(workspace);
    if (!IsWorkspaceHeaderValid(info)) {
        return false;
    }
    switch (info->backend) {
#ifdef PTO_RDMA_BACKEND_HNS_1825_SUPPORTED
        case RdmaBackend::HNS_1825:
            return hns_1825::BuildSession(workspace, destRankId, myPe, tmpBuf, syncId, session, qpIdx);
#endif
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        case RdmaBackend::IN_DIE:
            return in_die::BuildSession(workspace, destRankId, myPe, tmpBuf, syncId, session, qpIdx);
#endif
        default:
            return false;
    }
}

AICORE inline void StoreSession(const RdmaSession& rdmaSession, AsyncSession& session)
{
    session = AsyncSession{};
    // AsyncSession{} leaves cfg on its SDMA alternative; activate the RDMA one.
    // session.rt has no RDMA alternative because RDMA keeps no runtime state.
    ::pto::comm::detail::ActivateEngineState<DmaEngine::RDMA>(session);
    session.valid = rdmaSession.valid;
    session.contextGm = rdmaSession.execCtx.contextGm;
    session.tmpBufAddr = rdmaSession.execCtx.tmpBuf.addr;
    session.tmpBufSize = rdmaSession.execCtx.tmpBuf.size;
    session.syncId = rdmaSession.execCtx.syncId;
    session.destRankId = rdmaSession.execCtx.destRankId;
    session.qpIdxBase = rdmaSession.execCtx.qpIdx;
    session.cfg.rdma.backend = rdmaSession.execCtx.backend;
    session.cfg.rdma.myPe = rdmaSession.execCtx.myPe;
}

AICORE inline bool BuildSession(
    __gm__ uint8_t* workspace, uint32_t myPe, const RdmaTmpBuffer& tmpBuf, uint32_t syncId, AsyncSession& session,
    uint32_t qpIdx = 0)
{
    RdmaSession rdmaSession{};
    const bool valid = BuildSession(workspace, myPe, tmpBuf, syncId, rdmaSession, qpIdx);
    StoreSession(rdmaSession, session);
    session.valid = valid;
    return valid;
}

AICORE inline bool BuildSession(
    __gm__ uint8_t* workspace, uint32_t destRankId, uint32_t myPe, const RdmaTmpBuffer& tmpBuf, uint32_t syncId,
    AsyncSession& session, uint32_t qpIdx = 0)
{
    RdmaSession rdmaSession{};
    const bool valid = BuildSession(workspace, destRankId, myPe, tmpBuf, syncId, rdmaSession, qpIdx);
    StoreSession(rdmaSession, session);
    session.valid = valid;
    return valid;
}

AICORE inline RdmaExecContext MakeExecContext(const AsyncSession& session, uint32_t peer)
{
    RdmaExecContext ctx{};
    ctx.contextGm = session.contextGm;
    ctx.backend = session.cfg.rdma.backend;
    ctx.destRankId = peer;
    ctx.qpIdx = session.qpIdxBase;
    ctx.myPe = session.cfg.rdma.myPe;
    ctx.tmpBuf = {session.tmpBufAddr, session.tmpBufSize};
    ctx.syncId = session.syncId;
    return ctx;
}

AICORE inline RdmaEventContext MakeEventContext(const AsyncSession& session)
{
    RdmaEventContext ctx{};
    ctx.contextGm = session.contextGm;
    ctx.backend = session.cfg.rdma.backend;
    ctx.tmpBuf = {session.tmpBufAddr, session.tmpBufSize};
    ctx.syncId = session.syncId;
    return ctx;
}

AICORE inline uint64_t Write(const RdmaExecContext& ctx, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t len)
{
    switch (ctx.backend) {
#ifdef PTO_RDMA_BACKEND_HNS_1825_SUPPORTED
        case RdmaBackend::HNS_1825:
            return hns_1825::Write(ctx, dst, src, len);
#endif
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        case RdmaBackend::IN_DIE:
            return in_die::Write(ctx, dst, src, len);
#endif
        default:
            return EncodeErrorHandle(kRdmaBackendUnavailableError);
    }
}

AICORE inline uint64_t Read(const RdmaExecContext& ctx, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t len)
{
    switch (ctx.backend) {
#ifdef PTO_RDMA_BACKEND_HNS_1825_SUPPORTED
        case RdmaBackend::HNS_1825:
            return hns_1825::Read(ctx, dst, src, len);
#endif
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        case RdmaBackend::IN_DIE:
            return in_die::Read(ctx, dst, src, len);
#endif
        default:
            return EncodeErrorHandle(kRdmaBackendUnavailableError);
    }
}

AICORE inline uint64_t WriteNotify(
    const RdmaExecContext& ctx, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t len, __gm__ int32_t* remoteSignal,
    int32_t signalValue, NotifyOp notifyOp = NotifyOp::Set)
{
    switch (ctx.backend) {
#ifdef PTO_RDMA_BACKEND_HNS_1825_SUPPORTED
        case RdmaBackend::HNS_1825:
            return hns_1825::WriteNotify(ctx, dst, src, len, remoteSignal, signalValue, notifyOp);
#endif
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        case RdmaBackend::IN_DIE:
            return in_die::WriteNotify(ctx, dst, src, len, remoteSignal, signalValue, notifyOp);
#endif
        default:
            return EncodeErrorHandle(kRdmaBackendUnavailableError);
    }
}

AICORE inline uint64_t Write(
    const AsyncSession& session, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t len, uint32_t peer)
{
    return Write(MakeExecContext(session, peer), dst, src, len);
}

AICORE inline uint64_t Write(const AsyncSession& session, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t len)
{
    return Write(session, dst, src, len, session.destRankId);
}

AICORE inline uint64_t WriteNotify(
    const AsyncSession& session, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t len, __gm__ int32_t* remoteSignal,
    int32_t signalValue, uint32_t peer, NotifyOp notifyOp = NotifyOp::Set)
{
    return WriteNotify(MakeExecContext(session, peer), dst, src, len, remoteSignal, signalValue, notifyOp);
}

AICORE inline uint64_t Read(
    const AsyncSession& session, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t len, uint32_t peer)
{
    return Read(MakeExecContext(session, peer), dst, src, len);
}

AICORE inline uint64_t Read(const AsyncSession& session, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t len)
{
    return Read(session, dst, src, len, session.destRankId);
}

AICORE inline uint64_t PeerMrBaseAddr(__gm__ uint8_t* workspace, uint32_t peer)
{
    __gm__ RdmaInfo* info = reinterpret_cast<__gm__ RdmaInfo*>(workspace);
    if (!IsWorkspaceHeaderValid(info)) {
        return 0;
    }
    switch (info->backend) {
#ifdef PTO_RDMA_BACKEND_HNS_1825_SUPPORTED
        case RdmaBackend::HNS_1825:
            return hns_1825::PeerMrBaseAddr(workspace, peer);
#endif
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        case RdmaBackend::IN_DIE:
            return in_die::PeerMrBaseAddr(workspace, peer);
#endif
        default:
            return 0;
    }
}

// Inspect submission without polling. Only kRdmaQueueBusy permits retrying this request.
AICORE inline uint32_t GetSubmitStatus(const AsyncEvent& event)
{
    if (event.engine != DmaEngine::RDMA || event.postFailed) {
        return kRdmaInvalidWorkspaceError;
    }
    return IsErrorHandle(event.handle) ? static_cast<uint32_t>(event.handle) : 0U;
}

AICORE inline uint32_t WaitEventStatus(uint64_t handle, const RdmaEventContext& ctx)
{
    if (handle == 0) {
        return 0;
    }
    if (IsErrorHandle(handle)) {
        return static_cast<uint32_t>(handle);
    }
    switch (ctx.backend) {
#ifdef PTO_RDMA_BACKEND_HNS_1825_SUPPORTED
        case RdmaBackend::HNS_1825:
            return hns_1825::WaitEventStatus(handle, ctx);
#endif
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        case RdmaBackend::IN_DIE:
            return in_die::WaitEventStatus(handle, ctx);
#endif
        default:
            return kRdmaBackendUnavailableError;
    }
}

AICORE inline bool WaitEvent(uint64_t handle, const RdmaEventContext& ctx) { return WaitEventStatus(handle, ctx) == 0; }

AICORE inline uint32_t WaitEventStatus(uint64_t handle, const AsyncSession& session)
{
    return WaitEventStatus(handle, MakeEventContext(session));
}

AICORE inline bool WaitEvent(uint64_t handle, const AsyncSession& session)
{
    return WaitEventStatus(handle, session) == 0;
}

AICORE inline bool TestEvent(uint64_t handle, const RdmaEventContext& ctx)
{
    if (handle == 0 || IsErrorHandle(handle)) {
        return true;
    }
    switch (ctx.backend) {
#ifdef PTO_RDMA_BACKEND_HNS_1825_SUPPORTED
        case RdmaBackend::HNS_1825:
            return hns_1825::TestEvent(handle, ctx);
#endif
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        case RdmaBackend::IN_DIE:
            return in_die::TestEvent(handle, ctx);
#endif
        default:
            return false;
    }
}

AICORE inline bool TestEvent(uint64_t handle, const AsyncSession& session)
{
    return TestEvent(handle, MakeEventContext(session));
}

// Forward to the active backend. Each NIC owns its CQE layout and ready predicate, so this stays a
// per-backend switch rather than one shared implementation.
AICORE inline bool GetRdmaCompletionRecord(uint64_t handle, const AsyncSession& session, AsyncCompletionRecord& record)
{
    if (handle == 0 || IsErrorHandle(handle)) {
        return false;
    }
    const RdmaEventContext ctx = MakeEventContext(session);
    switch (ctx.backend) {
#ifdef PTO_RDMA_BACKEND_HNS_1825_SUPPORTED
        case RdmaBackend::HNS_1825:
            return hns_1825::GetRdmaCompletionRecord(handle, ctx, record);
#endif
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        case RdmaBackend::IN_DIE:
            return in_die::GetRdmaCompletionRecord(handle, ctx, record);
#endif
        default:
            return false;
    }
}

} // namespace rdma
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_RDMA_ASYNC_INTRIN_HPP
