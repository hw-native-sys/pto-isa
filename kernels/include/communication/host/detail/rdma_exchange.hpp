/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_DOMAIN_HOST_DETAIL_RDMA_EXCHANGE_HPP
#define PTO_COMM_DOMAIN_HOST_DETAIL_RDMA_EXCHANGE_HPP

#include <array>
#include <cstring>
#include <exception>

#include "communication/comm_domain_types.hpp"
#include "communication/comm_device_context.hpp"
#include "pto/comm/async/rdma/rdma_workspace_manager.hpp"

namespace pto::comm::domain::detail {

struct RdmaEndpoint {
    uint64_t base{0};
    uint64_t bytes{0};
    uint32_t version{1};
    uint32_t rank{0};
    uint32_t ranks{0};
    uint32_t qpNum{0};
    uint32_t port{0};
    RdmaInitStatus status{RdmaInitStatus::Ready};
    uint32_t phyId{0};
    uint32_t family{0};
    std::array<uint8_t, 16> ip{};
};

class RdmaBootstrap {
public:
    RdmaBootstrap(uint32_t ranks, HostExchange exchange) : ranks_(ranks), exchange_(exchange) {}
    RdmaBootstrap(const RdmaBootstrap&) = delete;
    RdmaBootstrap& operator=(const RdmaBootstrap&) = delete;
    ~RdmaBootstrap()
    {
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        if (!Release()) {
            // No MR belongs to this temporary lease. Preserve a failed service
            // close in the cache so a later acquisition can retry it.
            std::lock_guard<std::mutex> lock(rdma::in_die::deviceMutex);
            --device_->users;
            device_ = nullptr;
        }
#endif
    }

    bool Gather(const RdmaEndpoint& local, RdmaInitReport& report)
    {
        bool exchanged = false;
        try {
            exchanged = exchange_.allGather(exchange_.context, &local, sizeof(local), peers_.data());
        } catch (const std::exception&) {
            exchanged = false;
        }
        if (!exchanged) {
            report = {RdmaInitStatus::ExchangeFailed, static_cast<int32_t>(local.rank)};
            return false;
        }
        report = {RdmaInitStatus::Ready, -1};
        for (uint32_t rank = 0; rank < ranks_; ++rank) {
            const auto& peer = peers_[rank];
            // Cleanup failure takes precedence: no rank may continue with an
            // optional backend while another rank still owns live resources.
            if (peer.status == RdmaInitStatus::CleanupFailed) {
                report = {peer.status, static_cast<int32_t>(rank)};
                return true;
            }
            if (report.status != RdmaInitStatus::Ready) {
                continue;
            }
            if (peer.version != peers_[0].version || peer.rank != rank || peer.ranks != ranks_ ||
                peer.qpNum != peers_[0].qpNum || peer.port != peers_[0].port || peer.bytes != peers_[0].bytes) {
                report = {RdmaInitStatus::InvalidConfig, static_cast<int32_t>(rank)};
            } else if (peer.status != RdmaInitStatus::Ready) {
                report = {peer.status, static_cast<int32_t>(rank)};
            }
        }
        return true;
    }

    RdmaInitStatus Discover(const RdmaConfig& config, RdmaEndpoint& local, bool borrowService)
    {
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        int32_t logical = -1;
        int32_t physical = -1;
        if (!rdma::in_die::Api().available || !rdma::in_die::IsSupportedSoc() ||
            aclrtGetDevice(&logical) != ACL_SUCCESS ||
            aclrtGetPhyDevIdByLogicDevId(logical, &physical) != ACL_SUCCESS || physical < 0) {
            return RdmaInitStatus::Unavailable;
        }
        rdma::in_die::rdev address{};
        address.phyId = static_cast<uint32_t>(physical);
        if (!config.localIp.empty() && !rdma::in_die::ParseAddress(config.localIp, address)) {
            return RdmaInitStatus::InvalidConfig;
        }
        bool cleanupFailed = false;
        device_ = rdma::in_die::AcquireDevice(
            address, &cleanupFailed, borrowService, config.submitter == RdmaSubmitter::Host);
        if (device_ == nullptr) {
            return cleanupFailed ? RdmaInitStatus::CleanupFailed : RdmaInitStatus::Unavailable;
        }
        if (config.submitter == RdmaSubmitter::Host && !rdma::in_die::HostQueues::Available(device_->handle)) {
            return RdmaInitStatus::Unavailable;
        }
        local.phyId = device_->address.phyId;
        local.family = device_->address.family;
        if (memcpy_s(local.ip.data(), local.ip.size(), &device_->address.localIp, local.ip.size()) != 0) {
            return RdmaInitStatus::InvalidConfig;
        }
        return RdmaInitStatus::Ready;
#else
        (void)config;
        (void)local;
        (void)borrowService;
        return RdmaInitStatus::Unavailable;
#endif
    }

    bool Describe(const RdmaConfig& config, uint32_t rank, rdma::WorkspaceConfig& output) const
    {
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        output.qpNum = config.qpNum;
        output.cqConsumer = config.cqConsumer;
        output.basePort = config.basePort;
        output.phyId = peers_[rank].phyId;
        for (uint32_t peer = 0; peer < ranks_; ++peer) {
            const auto& endpoint = peers_[peer];
            if (endpoint.base == 0 || endpoint.family != peers_[rank].family ||
                (endpoint.family != AF_INET && endpoint.family != AF_INET6)) {
                return false;
            }
            char address[INET6_ADDRSTRLEN]{};
            if (inet_ntop(static_cast<int>(endpoint.family), endpoint.ip.data(), address, sizeof(address)) == nullptr) {
                return false;
            }
            output.peerIps.emplace_back(address);
            output.peerPhyIds.push_back(endpoint.phyId);
            output.peerSymAddrs.push_back(endpoint.base);
        }
        output.localIp = output.peerIps[rank];
        return true;
#else
        (void)config;
        (void)rank;
        (void)output;
        return false;
#endif
    }

    bool Release()
    {
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
        return rdma::in_die::ReleaseDevice(device_);
#else
        return true;
#endif
    }

private:
    uint32_t ranks_;
    HostExchange exchange_;
    std::array<RdmaEndpoint, kMaxRankNum> peers_{};
#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
    rdma::in_die::Device* device_{nullptr};
#endif
};

} // namespace pto::comm::domain::detail

#endif // PTO_COMM_DOMAIN_HOST_DETAIL_RDMA_EXCHANGE_HPP
