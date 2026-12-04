/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_DOMAIN_HOST_DETAIL_RDMA_TRANSPORT_HPP
#define PTO_COMM_DOMAIN_HOST_DETAIL_RDMA_TRANSPORT_HPP

#include <array>
#include "communication/host/comm_context_data.hpp"
#include "communication/host/detail/rdma_workspace.hpp"
#include "communication/host/detail/mpi_helpers.hpp"
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
#include "pto/comm/async/rdma/rdma_workspace_types.hpp"
#endif

namespace pto::comm::domain::detail {

inline bool ReleaseRdmaExchange(CommContext& ctx)
{
    if (ctx.rdmaExchangePending) {
        if (aclrtSynchronizeStream(ctx.stream) != ACL_SUCCESS) {
            return false;
        }
        ctx.rdmaExchangePending = false;
    }
    for (void** buffer : {&ctx.rdmaExchangeReceive, &ctx.rdmaExchangeSend}) {
        if (*buffer != nullptr) {
            if (aclrtFree(*buffer) != ACL_SUCCESS) {
                return false;
            }
            *buffer = nullptr;
        }
    }
    return true;
}

inline bool HcclHostAllGather(void* opaque, const void* source, size_t bytes, void* destination)
{
    // Only the external-communicator bootstrap needs this collective provider.
    static void* library = dlopen("libhccl.so", RTLD_NOW | RTLD_LOCAL);
    static auto gather =
        library == nullptr ? nullptr : reinterpret_cast<decltype(&HcclAllGather)>(dlsym(library, "HcclAllGather"));
    if (gather == nullptr) {
        return false;
    }
    auto& ctx = *static_cast<CommContext*>(opaque);
    uint32_t ranks = 0;
    if (ctx.comm == nullptr || HcclGetRankSize(ctx.comm, &ranks) != HCCL_SUCCESS || ranks == 0 || ranks > kMaxRankNum ||
        bytes == 0 || bytes > SIZE_MAX / ranks || !ReleaseRdmaExchange(ctx)) {
        return false;
    }
    const size_t total = bytes * ranks;
    void*& send = ctx.rdmaExchangeSend;
    void*& receive = ctx.rdmaExchangeReceive;
    bool ok = aclrtMalloc(&send, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&receive, total, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    if (ok) {
        ok = aclrtMemcpy(send, bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
        if (ok) {
            ctx.rdmaExchangePending = true;
            ok = gather(send, receive, bytes, HCCL_DATA_TYPE_UINT8, ctx.comm, ctx.stream) == HCCL_SUCCESS;
        }
        const bool synchronized = aclrtSynchronizeStream(ctx.stream) == ACL_SUCCESS;
        if (!synchronized) {
            // Keep buffers in the context while the stream may reference them.
            return false;
        }
        ctx.rdmaExchangePending = false;
        ok = ok && aclrtMemcpy(destination, total, receive, total, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }
    return ReleaseRdmaExchange(ctx) && ok;
}

inline HostExchange GetRdmaExchange(const CommConfig& cfg, CommContext& ctx)
{
    if (cfg.exchange.allGather != nullptr) {
        return cfg.exchange;
    }
    if (cfg.bootstrap == Bootstrap::Mpi) {
        return DomainMpiGroup(cfg.rankId, cfg.rankNum) ? HostExchange{DomainMpiAllGather, nullptr} : HostExchange{};
    }
    return {HcclHostAllGather, &ctx};
}

inline bool BackfillRdmaWindows(const CommConfig& cfg, CommContext& ctx, void* deviceContext)
{
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
    if (cfg.rdma.submitter == RdmaSubmitter::Host) {
        auto* queues = rdma::in_die::WorkspaceManager::GetHostQueues(ctx.rdmaMgr.get());
        if (!queues || queues->Windows().size() != static_cast<size_t>(cfg.rankNum)) {
            return false;
        }
        auto& table = ctx.rdmaHostCtx;
        table.rankId = static_cast<uint32_t>(cfg.rankId);
        table.rankNum = static_cast<uint32_t>(cfg.rankNum);
        table.winSize = cfg.symBytes;
        for (uint32_t peer = 0; peer < table.rankNum; ++peer) {
            table.windowsIn[peer] = table.windowsOut[peer] = queues->Windows()[peer].addr;
        }
        return true;
    }
    rdma::RdmaInfo info{};
    std::array<rdma::RdmaMemInfo, kMaxRankNum> memory{};
    if (aclrtMemcpy(&info, sizeof(info), ctx.rdmaWs, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
        info.rankCount != static_cast<uint32_t>(cfg.rankNum) || info.memPtr == 0) {
        return false;
    }
    const size_t bytes = sizeof(rdma::RdmaMemInfo) * info.rankCount;
    if (aclrtMemcpy(
            memory.data(), sizeof(memory), reinterpret_cast<void*>(info.memPtr), bytes, ACL_MEMCPY_DEVICE_TO_HOST) !=
        ACL_SUCCESS) {
        return false;
    }
    ctx.rdmaHostCtx = {};
    ctx.rdmaHostCtx.rankId = static_cast<uint32_t>(cfg.rankId);
    ctx.rdmaHostCtx.rankNum = info.rankCount;
    ctx.rdmaHostCtx.winSize = cfg.symBytes;
    ctx.rdmaHostCtx.workSpace = reinterpret_cast<uint64_t>(ctx.rdmaWs);
    ctx.rdmaHostCtx.workSpaceSize = ctx.rdmaMgr->GetWorkspaceSize();
    for (uint32_t peer = 0; peer < info.rankCount; ++peer) {
        ctx.rdmaHostCtx.windowsIn[peer] = ctx.rdmaHostCtx.windowsOut[peer] = memory[peer].addr;
    }
    if (aclrtMemcpy(
            deviceContext, sizeof(CommDeviceContext), &ctx.rdmaHostCtx, sizeof(CommDeviceContext),
            ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return false;
    }
    ctx.rdmaDevCtx = static_cast<CommDeviceContext*>(deviceContext);
    return true;
#else
    (void)cfg;
    (void)ctx;
    (void)deviceContext;
    return false;
#endif
}

inline bool AcceptRdmaResult(const CommConfig& cfg, CommContext& ctx)
{
    if (ctx.rdmaReport.status == RdmaInitStatus::Ready) {
        return true;
    }
    ctx.backends &= ~static_cast<uint32_t>(CommBackend::RDMA);
    ctx.rdmaDevCtx = nullptr;
    ctx.rdmaDevBuf = nullptr;
    const bool recoverable = ctx.rdmaReport.status == RdmaInitStatus::Unavailable ||
                             ctx.rdmaReport.status == RdmaInitStatus::InvalidConfig ||
                             ctx.rdmaReport.status == RdmaInitStatus::LinkFailed;
    PTO_HOST_LOG_ERROR(
        "DOMAIN", "RDMA " << RdmaInitStatusName(ctx.rdmaReport.status) << " at rank " << ctx.rdmaReport.rank);
    return cfg.rdmaOptional && ctx.backends != 0 && recoverable;
}

inline bool SetupRdmaTransport(
    const CommConfig& cfg, CommContext& ctx, const CommWorkspaceAddresses& addresses,
    const CommWorkspaceSizes& capacities)
{
    const auto exchange = GetRdmaExchange(cfg, ctx);
    const aclError result = InitRdmaWorkspace(cfg, addresses, capacities, exchange, ctx);
    if (result != ACL_SUCCESS) {
        return AcceptRdmaResult(cfg, ctx);
    }
    uint32_t local = BackfillRdmaWindows(cfg, ctx, addresses.rdmaDeviceContext) ? 1U : 0U;
    std::array<uint32_t, kMaxRankNum> ready{};
    const bool exchanged = exchange.allGather(exchange.context, &local, sizeof(local), ready.data());
    if (!exchanged) {
        ctx.rdmaReport = {RdmaInitStatus::ExchangeFailed, cfg.rankId};
    } else {
        for (int rank = 0; rank < cfg.rankNum; ++rank) {
            if (ready[rank] == 0) {
                ctx.rdmaReport = {RdmaInitStatus::LinkFailed, rank};
                break;
            }
        }
    }
    if (ctx.rdmaReport.status != RdmaInitStatus::Ready) {
        local = FinalizeRdmaWorkspace(ctx) ? 1U : 0U;
        if (local == 0) {
            ctx.rdmaReport = {RdmaInitStatus::CleanupFailed, cfg.rankId};
        }
        if (exchanged) {
            if (!exchange.allGather(exchange.context, &local, sizeof(local), ready.data())) {
                ctx.rdmaReport = {
                    local == 0 ? RdmaInitStatus::CleanupFailed : RdmaInitStatus::ExchangeFailed, cfg.rankId};
            } else {
                for (int rank = 0; rank < cfg.rankNum; ++rank) {
                    if (ready[rank] == 0) {
                        ctx.rdmaReport = {RdmaInitStatus::CleanupFailed, rank};
                        break;
                    }
                }
            }
        }
        return AcceptRdmaResult(cfg, ctx);
    }
    ctx.rdmaDevBuf = addresses.rdmaSymmetric;
    return true;
}

} // namespace pto::comm::domain::detail

#endif // PTO_COMM_DOMAIN_HOST_DETAIL_RDMA_TRANSPORT_HPP
