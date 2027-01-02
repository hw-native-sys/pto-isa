/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_DOMAIN_HOST_DETAIL_RDMA_WORKSPACE_HPP
#define PTO_COMM_DOMAIN_HOST_DETAIL_RDMA_WORKSPACE_HPP

#include <exception>
#include <memory>

#include "communication/host/comm_context_data.hpp"
#include "communication/host/detail/rdma_exchange.hpp"

namespace pto::comm::domain::detail {

// Retain the manager and caller-owned buffers when provider cleanup fails.
inline bool FinalizeRdmaWorkspace(CommContext& ctx)
{
    if (ctx.rdmaMgr != nullptr && !ctx.rdmaMgr->Finalize()) {
        return false;
    }
    ctx.rdmaMgr.reset();
    ctx.rdmaWs = nullptr;
    return true;
}

inline bool CreateRdmaWorkspace(
    CommContext& ctx, const rdma::WorkspaceConfig& config, const CommWorkspaceAddresses& addresses,
    const CommWorkspaceSizes& capacities, bool host)
{
    ctx.rdmaMgr = std::make_unique<rdma::RdmaWorkspaceManager>();
    if (host) {
        ctx.rdmaWs = nullptr;
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        return rdma::in_die::WorkspaceManager::InitHost(*ctx.rdmaMgr, config, ctx.stream);
#else
        return false;
#endif
    }
    const auto created = ctx.rdmaMgr->Init(config, addresses.rdma, capacities.rdma);
    ctx.rdmaWs = ctx.rdmaMgr->GetWorkspaceAddr();
    return created == rdma::WorkspaceInitResult::READY && ctx.rdmaWs != nullptr;
}

inline bool IsValidRdmaSubmitter(const RdmaConfig& config)
{
    if (config.submitter == RdmaSubmitter::Host) {
        return config.qpNum == 1 && config.cqConsumer == rdma::RdmaCqConsumer::AivSelf;
    }
    return config.submitter == RdmaSubmitter::Aiv;
}

inline aclError InitRdmaWorkspace(
    const CommConfig& cfg, const CommWorkspaceAddresses& addresses, const CommWorkspaceSizes& capacities,
    HostExchange exchange, CommContext& ctx)
{
    auto& report = ctx.rdmaReport;
    report = {RdmaInitStatus::InvalidConfig, cfg.rankId};
    if (ctx.rdmaMgr != nullptr || cfg.rankNum <= 0 || static_cast<uint32_t>(cfg.rankNum) > kMaxRankNum ||
        cfg.rankId < 0 || cfg.rankId >= cfg.rankNum) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (exchange.allGather == nullptr) {
        report.status = RdmaInitStatus::ExchangeFailed;
        return ACL_ERROR_INVALID_PARAM;
    }
    RdmaBootstrap bootstrap(static_cast<uint32_t>(cfg.rankNum), exchange);
    RdmaEndpoint local{};
    local.rank = static_cast<uint32_t>(cfg.rankId);
    local.ranks = static_cast<uint32_t>(cfg.rankNum);
    local.base = reinterpret_cast<uint64_t>(addresses.rdmaSymmetric);
    local.bytes = cfg.symBytes;
    local.qpNum = cfg.rdma.qpNum;
    local.port = cfg.rdma.basePort;
    rdma::WorkspaceConfig transport{};
    transport.rankId = local.rank;
    transport.rankCount = local.ranks;
    transport.symmetricAddr = addresses.rdmaSymmetric;
    transport.symmetricSize = cfg.symBytes;
    const bool host = cfg.rdma.submitter == RdmaSubmitter::Host;
    if (host) {
        local.version = 2; // Reject mixed Host and AIV queue protocols before connecting.
    }
    uint64_t required = 0;
    const aclError sizeResult =
        rdma::RdmaWorkspaceManager::GetWorkspaceSize(local.ranks, &required, local.qpNum, cfg.rdma.cqConsumer);
    if (sizeResult == ACL_ERROR_FEATURE_UNSUPPORTED || (host && !ctx.stream)) {
        local.status = RdmaInitStatus::Unavailable;
    } else if (
        sizeResult != ACL_SUCCESS || !IsValidRdmaSubmitter(cfg.rdma) || local.port == 0 || local.base == 0 ||
        local.bytes == 0 || local.bytes > UINT64_MAX - local.base || capacities.rdmaSymmetric < cfg.symBytes ||
        (!host && (addresses.rdma == nullptr || capacities.rdma < required || addresses.rdmaDeviceContext == nullptr ||
                   capacities.rdmaDeviceContext < sizeof(CommDeviceContext)))) {
        local.status = RdmaInitStatus::InvalidConfig;
    }
    if (!bootstrap.Gather(local, report) || report.status != RdmaInitStatus::Ready) {
        return report.status == RdmaInitStatus::Unavailable ? ACL_ERROR_FEATURE_UNSUPPORTED : ACL_ERROR_FAILURE;
    }
    try {
        local.status = bootstrap.Discover(cfg.rdma, local, ctx.comm != nullptr);
    } catch (const std::exception&) {
        local.status = RdmaInitStatus::Unavailable;
    }
    bool exchanged = bootstrap.Gather(local, report);
    if (exchanged && report.status == RdmaInitStatus::Ready) {
        try {
            local.status = bootstrap.Describe(cfg.rdma, local.rank, transport) ? RdmaInitStatus::Ready :
                                                                                 RdmaInitStatus::InvalidConfig;
        } catch (const std::exception&) {
            local.status = RdmaInitStatus::Unavailable;
        }
        exchanged = bootstrap.Gather(local, report);
    }
    if (exchanged && report.status == RdmaInitStatus::Ready) {
        try {
            local.status = CreateRdmaWorkspace(ctx, transport, addresses, capacities, host) ?
                               RdmaInitStatus::Ready :
                               RdmaInitStatus::LinkFailed;
        } catch (const std::exception&) {
            local.status = RdmaInitStatus::LinkFailed;
        }
        exchanged = bootstrap.Gather(local, report);
    }
    if (!exchanged || report.status != RdmaInitStatus::Ready) {
        local.status = FinalizeRdmaWorkspace(ctx) ? report.status : RdmaInitStatus::CleanupFailed;
    }
    if (!bootstrap.Release()) {
        local.status = RdmaInitStatus::CleanupFailed;
    }
    if (exchanged && !bootstrap.Gather(local, report)) {
        exchanged = false;
    }
    if (!exchanged) {
        const bool released = FinalizeRdmaWorkspace(ctx);
        report = {
            released && local.status != RdmaInitStatus::CleanupFailed ? RdmaInitStatus::ExchangeFailed :
                                                                        RdmaInitStatus::CleanupFailed,
            cfg.rankId};
    }
    if (report.status == RdmaInitStatus::Ready) {
        return ACL_SUCCESS;
    }
    PTO_HOST_LOG_ERROR("RDMA", "initialization " << RdmaInitStatusName(report.status) << " at rank " << report.rank);
    return report.status == RdmaInitStatus::Unavailable ? ACL_ERROR_FEATURE_UNSUPPORTED : ACL_ERROR_FAILURE;
}

} // namespace pto::comm::domain::detail

#endif // PTO_COMM_DOMAIN_HOST_DETAIL_RDMA_WORKSPACE_HPP
