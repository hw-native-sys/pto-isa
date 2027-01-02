/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_DOMAIN_HOST_COMM_CONTEXT_HPP
#define PTO_COMM_DOMAIN_HOST_COMM_CONTEXT_HPP

// ============================================================================
// Public host-side API for the PTO communication domain.
// Include this header (not detail/) from host translation units.
// ============================================================================

#if defined(__CCE_KT_TEST__)
#error "communication/host/comm_context.hpp is host-only"
#endif

#include <utility>
#include "acl/acl.h"
#include "hccl/hccl.h"

// Host g++ does not understand CCE address-space attributes. Stub them before
// pulling AsyncSession (which embeds __ubuf__/__gm__ pointers for device use).
#if !defined(__CCE__) && !defined(__DAV__)
#ifndef __gm__
#define __gm__
#endif
#ifndef __ubuf__
#define __ubuf__
#endif
#if !defined(__CPU_SIM) && !defined(PTO_RDMA_BACKEND_IN_DIE_SUPPORTED)
#define __CPU_SIM
#define PTO_DOMAIN_DEFINED_CPU_SIM_FOR_HOST 1
#endif
#endif

#include "pto/comm/async_common/async_types.hpp"
#include "pto/comm/comm_types.hpp"
#include "pto/comm/logger/host_log.hpp"
#include "communication/host/comm_context_data.hpp"
#include "communication/comm_domain_types.hpp"
#include "communication/host/detail/addressing.hpp"
#include "communication/host/detail/bootstrap.hpp"
#include "communication/host/detail/mpi_helpers.hpp"
#include "communication/host/detail/transport.hpp"
#include "communication/host/detail/rdma_transport.hpp"

#if defined(PTO_DOMAIN_DEFINED_CPU_SIM_FOR_HOST)
#undef __CPU_SIM
#undef PTO_DOMAIN_DEFINED_CPU_SIM_FOR_HOST
#endif

namespace pto {
namespace comm {
namespace domain {

// Query after the caller selects its device, before allocating domain memory.
// This function does not switch device or create a communicator/stream.
inline aclError GetCommWorkspaceSize(const CommConfig& cfg, CommWorkspaceSizes* sizes)
{
    if (sizes == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *sizes = {};
    if (cfg.rankNum <= 0 || static_cast<uint32_t>(cfg.rankNum) > kMaxRankNum) {
        return ACL_ERROR_INVALID_PARAM;
    }
#ifndef PTO_DOMAIN_URMA_HOST
    if (NeedsUrmaFamily(cfg.backends)) {
        return ACL_ERROR_FEATURE_UNSUPPORTED;
    }
#endif
    CommWorkspaceSizes required{};
    if (NeedsWindowFamily(cfg.backends)) {
        required.windowDeviceContext = sizeof(CommDeviceContext);
    }
    if (HasBackend(cfg.backends, CommBackend::SDMA)) {
        const auto status = sdma::SdmaWorkspaceManager::GetWorkspaceSize(&required.sdma);
        if (status != ACL_SUCCESS) {
            return status;
        }
    }
#ifdef PTO_DOMAIN_URMA_HOST
    if (NeedsUrmaFamily(cfg.backends)) {
        const auto status = urma::UrmaWorkspaceManager::GetWorkspaceSize(
            static_cast<uint32_t>(cfg.rankNum), &required.urma, static_cast<urma::UrmaLayout>(cfg.urmaLayout),
            cfg.urmaAivCount, cfg.urmaJettiesPerCore);
        if (status != ACL_SUCCESS) {
            return status;
        }
        required.urmaDeviceContext = sizeof(CommDeviceContext);
        required.urmaSymmetric = cfg.symBytes;
    }
#endif
    if (HasBackend(cfg.backends, CommBackend::RDMA)) {
        const bool host = cfg.rdma.submitter == RdmaSubmitter::Host;
        aclError status = rdma::RdmaWorkspaceManager::GetWorkspaceSize(
            static_cast<uint32_t>(cfg.rankNum), &required.rdma, cfg.rdma.qpNum, cfg.rdma.cqConsumer);
        if (host) {
            required.rdma = 0;
            if (rdma::RdmaWorkspaceManager::ConfiguredBackend() != RdmaBackend::IN_DIE) {
                status = ACL_ERROR_FEATURE_UNSUPPORTED;
            } else if (!detail::IsValidRdmaSubmitter(cfg.rdma)) {
                status = ACL_ERROR_INVALID_PARAM;
            }
        }
        if (status != ACL_SUCCESS && !cfg.rdmaOptional) {
            return status;
        }
        if (status == ACL_SUCCESS) {
            required.rdmaDeviceContext = host ? 0 : sizeof(CommDeviceContext);
            required.rdmaSymmetric = cfg.symBytes;
        }
    }
    *sizes = required;
    return ACL_SUCCESS;
}

// Call after outstanding device work and peer accesses have completed.
inline void CommContext::Reset()
{
    if (!detail::ReleaseRdmaExchange(*this) || !detail::FinalizeRdmaWorkspace(*this)) {
        rdmaReport.status = RdmaInitStatus::CleanupFailed;
        return;
    }
    rdmaDevCtx = nullptr;
    rdmaDevBuf = nullptr;
    rdmaHostCtx = {};
#ifdef PTO_DOMAIN_URMA_HOST
    if (urmaMgr) {
        urmaMgr->Finalize();
        urmaMgr.reset();
    }
    urmaWs = nullptr;
    urmaDevCtx = nullptr;
    urmaDevBuf = nullptr;
#endif
    if (sdmaMgr) {
        sdmaMgr->Finalize();
        sdmaMgr.reset();
    }
    sdmaWs = nullptr;
    winDevCtx = nullptr;
    winBase = nullptr;
    if (ownsComm && comm != nullptr) {
        HcclCommDestroy(comm);
    }
    comm = nullptr;
    ownsComm = false;
    if (stream != nullptr) {
        rtStreamDestroy(stream);
        stream = nullptr;
    }
    winHostCtx = {};
#ifdef PTO_DOMAIN_URMA_HOST
    urmaHostCtx = {};
#endif
    backends = 0;
    deviceId = -1;
}

// ============================================================================
// DestroyComm: release all resources held by a CommContext.
// Equivalent to ctx.Reset(); safe on default-constructed or already-destroyed
// contexts. After successful cleanup, ctx may be reused with BuildComm.
// Failed RDMA cleanup retains resources for a later retry.
// ============================================================================
inline void DestroyComm(CommContext& ctx) { ctx.Reset(); }

// Release control resources before freeing caller-owned storage. A false return
// requires retaining the context and its buffers, then retrying cleanup.
inline bool TryDestroyComm(CommContext& ctx)
{
    ctx.Reset();
    return ctx.rdmaMgr == nullptr && ctx.rdmaExchangeSend == nullptr && ctx.rdmaExchangeReceive == nullptr;
}

// ============================================================================
// BuildComm: build a communication domain (bootstrap + addressing + transport).
// Single host entry for HCCL, Window/URMA/RDMA addressing, and optional SDMA/URMA/RDMA
// workspaces according to cfg.backends. Does not build AsyncSession — call
// BuildAsyncSession separately after success.
// On failure, cleanup is attempted; CleanupFailed retains live RDMA resources.
// Caller-owned memory is never freed.
// Precondition: cfg.rankNum in [1, kMaxRankNum]; cfg.backends != 0.
// ============================================================================
inline bool BuildComm(
    const CommConfig& cfg, const CommWorkspaceAddresses& addresses, const CommWorkspaceSizes& capacities,
    CommContext& out)
{
    if (!TryDestroyComm(out)) {
        return false;
    }
    out.rdmaReport = {};
    if (cfg.backends == 0) {
        PTO_HOST_LOG_ERROR("DOMAIN", "[PTO-DOMAIN] BuildComm: backends is empty");
        return false;
    }
    if (cfg.rankNum <= 0 || static_cast<uint32_t>(cfg.rankNum) > kMaxRankNum) {
        PTO_HOST_LOG_ERROR(
            "DOMAIN", "[PTO-DOMAIN] BuildComm: rankNum(" << cfg.rankNum << ") out of range [1, " << kMaxRankNum << "]");
        return false;
    }
    out.backends = cfg.backends;
    if (!detail::BootstrapComm(cfg, out)) {
        PTO_HOST_LOG_ERROR("DOMAIN", "[PTO-DOMAIN] BuildComm: bootstrapComm failed");
        DestroyComm(out);
        return false;
    }
    if (!detail::SetupAddressing(cfg, out, addresses, capacities)) {
        PTO_HOST_LOG_ERROR("DOMAIN", "[PTO-DOMAIN] BuildComm: setupAddressing failed");
        DestroyComm(out);
        return false;
    }
    if (!detail::SetupTransport(cfg, out, addresses, capacities)) {
        PTO_HOST_LOG_ERROR("DOMAIN", "[PTO-DOMAIN] BuildComm: setupTransport failed");
        DestroyComm(out);
        return false;
    }
    if (HasBackend(cfg.backends, CommBackend::RDMA) && !detail::SetupRdmaTransport(cfg, out, addresses, capacities)) {
        DestroyComm(out);
        return false;
    }
    return true;
}

// ============================================================================
// GetDeviceContext: device-side CommDeviceContext for an addressing family.
// Returns nullptr if the family was not enabled / not available.
// Pass the pointer to the kernel; device code uses RemotePtr / RemoteTensor.
// ============================================================================
inline __gm__ CommDeviceContext* GetDeviceContext(const CommContext& ctx, AddrFamily family)
{
    // C-style cast: reinterpret_cast to __gm__* is ill-formed under -xcce.
    if (family == AddrFamily::Rdma) {
        return ctx.rdmaDevCtx;
    }
    if (family == AddrFamily::Window) {
        return (__gm__ CommDeviceContext*)(ctx.winDevCtx);
    }
#ifdef PTO_DOMAIN_URMA_HOST
    if (family == AddrFamily::Urma) {
        return (__gm__ CommDeviceContext*)(ctx.urmaDevCtx);
    }
#endif
    return nullptr;
}

// ============================================================================
// GetSymmetricBase: local symmetric-memory base for an addressing family.
// Returns nullptr if the family is not available.
// First kSignalPrefixBytes are reserved for signals; app data starts after that.
// ============================================================================
inline void* GetSymmetricBase(const CommContext& ctx, AddrFamily family)
{
    if (family == AddrFamily::Rdma) {
        return ctx.rdmaDevBuf;
    }
    if (family == AddrFamily::Window) {
        return ctx.winBase;
    }
#ifdef PTO_DOMAIN_URMA_HOST
    if (family == AddrFamily::Urma) {
        return ctx.urmaDevBuf;
    }
#endif
    return nullptr;
}

#ifdef PTO_RDMA_NATIVE_HOST
// Map a pointer in the local registered window to the same offset in the peer window.
template <typename View, typename... ShapeArgs>
inline View RemoteTensor(const CommContext& ctx, typename View::DType* local, uint32_t peer, ShapeArgs&&... shapeArgs)
{
    const auto& table = ctx.rdmaHostCtx;
    const uint64_t address = reinterpret_cast<uintptr_t>(local);
    if (!rdma::in_die::WorkspaceManager::GetHostQueues(ctx.rdmaMgr.get()) || peer >= table.rankNum ||
        table.rankId >= table.rankNum || address < table.windowsIn[table.rankId] ||
        address - table.windowsIn[table.rankId] >= table.winSize) {
        return {};
    }
    const uint64_t offset = address - table.windowsIn[table.rankId];
    return View(
        reinterpret_cast<typename View::DType*>(table.windowsIn[peer] + offset), std::forward<ShapeArgs>(shapeArgs)...);
}
#endif

// ============================================================================
// GetEngineWorkspace: DMA engine workspace for async transport.
// Returns nullptr if the engine was not enabled.
// Usually consumed via BuildAsyncSession; exposed for advanced callers.
// ============================================================================
inline __gm__ uint8_t* GetEngineWorkspace(const CommContext& ctx, DmaEngine engine)
{
    if (engine == DmaEngine::RDMA) {
        return HasBackend(ctx.backends, CommBackend::RDMA) ? (__gm__ uint8_t*)ctx.rdmaWs : nullptr;
    }
    if (engine == DmaEngine::SDMA) {
        return ctx.sdmaWs;
    }
#ifdef PTO_DOMAIN_URMA_HOST
    if (engine == DmaEngine::URMA) {
        return ctx.urmaWs;
    }
#endif
    return nullptr;
}

// ============================================================================
// HostBarrier: synchronize all ranks on the host control / data plane.
// If bootstrap is MPI, runs MPI_Barrier first; then HcclBarrier + stream sync
// when HcclComm and stream are valid.
// ============================================================================
inline void HostBarrier(const CommContext& ctx)
{
    if (ctx.bootstrap == Bootstrap::Mpi) {
        detail::DomainMpiBarrier();
    }
    if (ctx.comm != nullptr && ctx.stream != nullptr) {
        (void)HcclBarrier(ctx.comm, ctx.stream);
        (void)aclrtSynchronizeStream(ctx.stream);
    }
}

constexpr uint32_t kDefaultSdmaQueueNum = 1;

// ============================================================================
// BuildAsyncSessionSdma / BuildAsyncSessionUrma: engine-specific session prefills.
// ============================================================================
inline bool BuildAsyncSessionSdma(const CommContext& ctx, AsyncSession& out)
{
    if (ctx.sdmaWs == nullptr) {
        PTO_HOST_LOG_ERROR("DOMAIN", "[PTO-DOMAIN] BuildAsyncSession(SDMA): workspace missing");
        return false;
    }
    out = AsyncSession{};
    // Value initialization already selects the SDMA union alternatives.
    out.valid = 1;
    out.contextGm = ctx.sdmaWs;
    // tmpBufAddr/tmpBufSize/syncId stay at the zeros AsyncSession{} gave them: a host-built session
    // has no UB scratch, so the device side fills those in before the first post.
    out.cfg.sdma.channelGroupIdx = sdma::kAutoChannelGroupIdx;
    out.cfg.sdma.blockBytes = sdma::kDefaultSdmaBlockBytes;
    out.cfg.sdma.commBlockOffset = 0;
    out.cfg.sdma.queueNum = kDefaultSdmaQueueNum;
    return true;
}

#ifdef PTO_DOMAIN_URMA_HOST
inline bool BuildAsyncSessionUrma(const CommContext& ctx, AsyncSession& out)
{
    if (ctx.urmaWs == nullptr) {
        PTO_HOST_LOG_ERROR("DOMAIN", "[PTO-DOMAIN] BuildAsyncSession(URMA): workspace missing");
        return false;
    }
    if (ctx.urmaMgr != nullptr && ctx.urmaMgr->Layout() == urma::UrmaLayout::SHARED_POOL) {
        PTO_HOST_LOG_ERROR(
            "DOMAIN", "[PTO-DOMAIN] BuildAsyncSession(URMA): a shared jetty pool assigns each AIV its own jetties, "
                      "so the session must be built on device");
        return false;
    }
    out = AsyncSession{};
    // AsyncSession{} leaves cfg/rt on their SDMA alternative; activate URMA's.
    out.engine = DmaEngine::URMA;
    out.cfg.urma = urma::UrmaSessionConfig{};
    out.rt.urma = urma::detail::UrmaRuntimeContext{};
    out.valid = 1;
    out.contextGm = ctx.urmaWs;
    // destRankId (unused by the new API, kept for compatibility) and qpIdxBase stay at the zeros
    // AsyncSession{} gave them.
    out.cfg.urma.qpCount = 1;
    return true;
}
#endif

// ============================================================================
// BuildAsyncSession: prefill an AsyncSession for a DMA engine (after BuildComm).
// Fills engine-agnostic / host-known fields (workspace, defaults).
// URMA sessions typically need no device Modify; peer is passed at the call.
// Returns false if the engine is not enabled or workspace is missing.
// ============================================================================
inline bool BuildAsyncSession(const CommContext& ctx, DmaEngine engine, AsyncSession& out)
{
#ifdef PTO_RDMA_NATIVE_HOST
    if (engine == DmaEngine::RDMA) {
        auto* queues = rdma::in_die::WorkspaceManager::GetHostQueues(ctx.rdmaMgr.get());
        if (queues == nullptr) {
            return false;
        }
        out = {};
        ::pto::comm::detail::ActivateEngineState<DmaEngine::RDMA>(out);
        out.cfg.rdma = {RdmaBackend::IN_DIE, ctx.rdmaHostCtx.rankId};
        out.rt.rdmaHost = queues;
        out.valid = 1;
        return true;
    }
#endif
    if (engine == DmaEngine::SDMA) {
        if (!HasBackend(ctx.backends, CommBackend::SDMA)) {
            PTO_HOST_LOG_ERROR("DOMAIN", "[PTO-DOMAIN] BuildAsyncSession: SDMA not enabled");
            return false;
        }
        return BuildAsyncSessionSdma(ctx, out);
    }
#ifdef PTO_DOMAIN_URMA_HOST
    if (engine == DmaEngine::URMA) {
        if (!HasBackend(ctx.backends, CommBackend::URMA)) {
            PTO_HOST_LOG_ERROR("DOMAIN", "[PTO-DOMAIN] BuildAsyncSession: URMA not enabled");
            return false;
        }
        return BuildAsyncSessionUrma(ctx, out);
    }
#endif
    PTO_HOST_LOG_ERROR("DOMAIN", "[PTO-DOMAIN] BuildAsyncSession: unsupported engine");
    return false;
}

} // namespace domain
} // namespace comm
} // namespace pto

#endif // PTO_COMM_DOMAIN_HOST_COMM_CONTEXT_HPP
