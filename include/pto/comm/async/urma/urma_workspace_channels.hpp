/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_WORKSPACE_CHANNELS_HPP
#define PTO_COMM_ASYNC_URMA_WORKSPACE_CHANNELS_HPP

#if defined(__CCE_KT_TEST__)
#error "urma_workspace_channels.hpp is a host-only header and cannot be included in device code."
#endif

#include <cstdint>
#include <string>
#include <vector>

#include "securec.h"

#include "hccl/hccl.h"
#include "hccl/hccl_types.h"
#include "hccl/hccl_res.h"

#include "pto/comm/async/urma/urma_types.hpp"
#include "pto/comm/async/urma/urma_hccl_defs.hpp"
#include "pto/comm/async/urma/urma_workspace_routes.hpp"
#include "pto/comm/async/urma/urma_shared_jfc_resources.hpp"
#include "pto/comm/logger/host_log.hpp"

namespace pto {
namespace comm {
namespace urma {

class UrmaWorkspaceChannels {
public:
    static constexpr const char* kDefaultSharedTagPrefix = "pto_urma_jetty";
    static constexpr uint32_t kUrmaRegisteredMemCount = 2U;

    void Configure(
        HcclComm comm, uint32_t rankId, uint32_t rankCount, UrmaLayout layout, uint32_t sqDepth,
        const char* sharedTagPrefix, HcclMemHandle* memHandles, bool shareCq = false)
    {
        comm_ = comm;
        rankId_ = rankId;
        rankCount_ = rankCount;
        layout_ = layout;
        sqDepth_ = sqDepth;
        sharedTagPrefix_ = (sharedTagPrefix != nullptr) ? sharedTagPrefix : kDefaultSharedTagPrefix;
        memHandles_ = memHandles;
        shareCq_ = shareCq ? 1U : 0U;
        routes_.Configure(comm_, rankId_, rankCount_);
    }

    void SetQueueLayout(uint32_t aivCount, uint32_t jettiesPerCore, uint32_t rowsPerPeer)
    {
        aivCount_ = aivCount;
        jettiesPerCore_ = jettiesPerCore;
        rowsPerPeer_ = rowsPerPeer;
    }

    void Finalize()
    {
        ClearChannelHandles();
        FinalizeRoutes();
    }

    void ClearChannelHandles() { channelHandles_.clear(); }

    void FinalizeRoutes()
    {
        routes_.Finalize();
        channelsPerJetty_ = 0;
    }

    UrmaWorkspaceRoutes& Routes() { return routes_; }
    const UrmaWorkspaceRoutes& Routes() const { return routes_; }

    uint32_t ChannelsPerJetty() const { return channelsPerJetty_; }
    const std::vector<ChannelHandle>& ChannelHandles() const { return channelHandles_; }

    bool IsSharedCq() const { return shareCq_ != 0U; }
    uint32_t GetSqDepth() const { return sqDepth_; }

    bool BuildChannels(
        void* symmetric = nullptr, uint64_t symmetricBytes = 0U, void* notify = nullptr, uint64_t notifyBytes = 0U,
        bool localPrepared = true)
    {
        if (shareCq_) {
            return BuildSharedJfcResources(symmetric, symmetricBytes, notify, notifyBytes, localPrepared);
        }
        return localPrepared && (IsPerPeer() ? BuildChannelsPerPeer() : BuildChannelsSharedPoolOnRails());
    }

    bool ExtractSharedResources(
        std::vector<UrmaWQCtx>& wq, std::vector<UrmaCqCtx>& cq, std::vector<UrmaMemInfo>& memory,
        std::vector<uint8_t>& eids) const
    {
        return shareCq_ && sharedCommResources_.ExtractResources(wq, cq, memory, eids);
    }

    bool CompleteSharedInitialization(bool published)
    {
        return shareCq_ ? sharedCommResources_.CompleteInitialization(published) : published;
    }

    bool TryFinalize() { return !shareCq_ || sharedCommResources_.TryFinalize(); }

private:
    using PeerLink = UrmaWorkspaceRoutes::PeerLink;
    using PeerRouteChoice = UrmaWorkspaceRoutes::PeerRouteChoice;
    using UrmaPeerRoute = UrmaWorkspaceRoutes::UrmaPeerRoute;

    bool BuildSharedJfcResources(
        void* symmetric, uint64_t symmetricBytes, void* notify, uint64_t notifyBytes, bool localPrepared)
    {
        std::vector<PeerLink> links;
        bool routesValid = localPrepared;
        try {
            if (routesValid && IsPerPeer()) {
                routesValid = CollectPerPeerLinks(links);
            } else if (routesValid) {
                std::vector<uint32_t> placement;
                routesValid = PrepareSharedPoolPlacement(placement);
                if (routesValid) {
                    std::vector<bool> collected(routes_.RailCount(), false);
                    for (uint32_t rail : placement) {
                        if (collected[rail]) {
                            continue;
                        }
                        collected[rail] = true;
                        const auto& selected = routes_.RailLinks(rail);
                        links.insert(links.end(), selected.begin(), selected.end());
                    }
                }
            }
        } catch (const std::exception& error) {
            PTO_HOST_LOG_ERROR("URMA", "shared JFC resource route preparation failed: " << error.what());
            routesValid = false;
        }
        UrmaSharedJfcResources::Parameters parameters{};
        parameters.comm = comm_;
        parameters.rank = rankId_;
        parameters.ranks = rankCount_;
        parameters.layout = layout_;
        parameters.aivCount = aivCount_;
        parameters.jettiesPerCore = jettiesPerCore_;
        parameters.rowsPerPeer = IsPerPeer() ? rowsPerPeer_ : JettyCount();
        parameters.sqDepth = sqDepth_;
        parameters.symmetric = symmetric;
        parameters.symmetricBytes = symmetricBytes;
        parameters.notify = notify;
        parameters.notifyBytes = notifyBytes;
        return sharedCommResources_.Build(parameters, links, routesValid);
    }

    void FillChannelDesc(HcclChannelDesc& desc, const PeerLink& link)
    {
        HcclChannelDescInit(&desc, 1);
        desc.remoteRank = link.peer;
        desc.notifyNum = 0;
        desc.channelProtocol = link.proto;
        desc.localEndpoint = link.localEp;
        desc.remoteEndpoint = link.remoteEp;
        desc.memHandles = memHandles_;
        desc.memHandleNum = kUrmaRegisteredMemCount;
        ApplySqDepth(desc);
    }

    void ApplySqDepth(HcclChannelDesc& desc) const
    {
        if (sqDepth_ == 0) {
            return;
        }
        const uint32_t depth = sqDepth_;
        (void)memcpy_s(desc.raws, sizeof(desc.raws), &depth, sizeof(depth));
    }

    bool CollectPerPeerLinks(std::vector<PeerLink>& links)
    {
        links.clear();
        UrmaPeerRoute route = UrmaPeerRoute::Direct;
        if (!routes_.ResolvePeerRoute(route)) {
            return false;
        }
        links.reserve(static_cast<size_t>(rankCount_ - 1) * rowsPerPeer_);
        for (uint32_t peer = 0; peer < rankCount_; ++peer) {
            if (peer == rankId_) {
                continue;
            }
            std::vector<PeerRouteChoice> choices;
            if (!routes_.PeerRouteChoices(route, peer, choices) || choices.empty()) {
                if (route == UrmaPeerRoute::Direct) {
                    PTO_HOST_LOG_ERROR(
                        "URMA",
                        "peer=" << peer
                                << " has no layer-0 direct link; set PTO_URMA_PEER_ROUTE=uplink to route this rank's "
                                   "queues over uplink ports, or use the SharedPool layout instead");
                }
                return false;
            }
            for (uint32_t queue = 0; queue < rowsPerPeer_; ++queue) {
                links.push_back(choices[queue % choices.size()].link);
            }
        }
        return true;
    }

    bool PrepareSharedPoolPlacement(std::vector<uint32_t>& placement)
    {
        if (!routes_.HasRailPlan() && !routes_.BuildRailPlan(shareCq_)) {
            return false;
        }
        placement = QueueInstanceRailPlacement();
        if (placement.size() != JettyCount()) {
            PTO_HOST_LOG_ERROR(
                "URMA",
                "cannot place " << JettyCount() << " shared queue instances on " << routes_.RailCount() << " rails");
            return false;
        }
        for (uint32_t rail : placement) {
            if (rail >= routes_.RailCount()) {
                PTO_HOST_LOG_ERROR("URMA", "queue placement refers to an invalid rail " << rail);
                return false;
            }
        }
        return true;
    }

    bool BuildChannelsPerPeer()
    {
        std::vector<PeerLink> links;
        if (!CollectPerPeerLinks(links)) {
            return false;
        }
        std::vector<HcclChannelDesc> descs;
        descs.reserve(links.size());
        for (const PeerLink& link : links) {
            HcclChannelDesc desc{};
            FillChannelDesc(desc, link);
            descs.push_back(desc);
        }
        channelHandles_.resize(descs.size());
        HcclResult rc = HcclChannelAcquire(
            comm_, COMM_ENGINE_AIV, descs.data(), static_cast<uint32_t>(descs.size()), channelHandles_.data());
        if (rc != HCCL_SUCCESS) {
            PTO_HOST_LOG_ERROR("URMA", "HcclChannelAcquire failed: " << static_cast<int>(rc));
            return false;
        }
        return true;
    }

    bool BuildChannelsSharedPoolOnRails()
    {
        if (!routes_.HasRailPlan() && !routes_.BuildRailPlan()) {
            return false;
        }
        if (AcquireJettiesOnPlan()) {
            return true;
        }
        if (routes_.NetLayer() == 0U) {
            return false;
        }
        PTO_HOST_LOG_INFO(
            "URMA", "rank=" << rankId_ << " shared jetty did not come up on the layer-" << routes_.NetLayer()
                            << " rail; retrying on the canonical direct port");
        if (!routes_.UseCanonicalFallback()) {
            return false;
        }
        sharedTagPrefix_ += "_c";
        return AcquireJettiesOnPlan();
    }

    bool AcquireJettiesOnPlan()
    {
        std::vector<uint32_t> railByQueueInstance;
        if (!PrepareSharedPoolPlacement(railByQueueInstance)) {
            return false;
        }
        channelsPerJetty_ = static_cast<uint32_t>(routes_.SharedPeerOrder().size());

        const uint32_t jettyTotal = JettyCount();
        channelHandles_.assign(static_cast<size_t>(jettyTotal) * channelsPerJetty_, 0);
        for (uint32_t jetty = 0; jetty < jettyTotal; ++jetty) {
            const uint32_t rail = railByQueueInstance[jetty];
            if (!AcquireOneJetty(jetty, routes_.RailLinks(rail))) {
                return false;
            }
        }
        return true;
    }

    bool AcquireOneJetty(uint32_t jetty, const std::vector<PeerLink>& links)
    {
        const std::string tag = sharedTagPrefix_ + "_j" + std::to_string(jetty);
        if (tag.size() >= HCCL_CHANNEL_CONFIG_SHARED_QUEUE_TAG_MAX_LEN) {
            PTO_HOST_LOG_ERROR(
                "URMA", "shared queue tag too long: " << tag << ", length=" << tag.size() << " bytes, require length < "
                                                      << HCCL_CHANNEL_CONFIG_SHARED_QUEUE_TAG_MAX_LEN << " bytes");
            return false;
        }

        std::vector<HcclChannelDesc> descs(links.size());
        for (size_t i = 0; i < links.size(); ++i) {
            FillChannelDesc(descs[i], links[i]);
        }

        HcclChannelConfig config = nullptr;
        HcclResult rc = HcclChannelConfigCreate(&config);
        if (rc != HCCL_SUCCESS) {
            PTO_HOST_LOG_ERROR("URMA", "HcclChannelConfigCreate failed: " << static_cast<int>(rc));
            return false;
        }
        rc = HcclChannelConfigSetInt(config, HCCL_CHANNEL_CONFIG_TYPE_IS_SHARED_QUEUE, 1U);
        if (rc == HCCL_SUCCESS) {
            rc = HcclChannelConfigSetStr(config, HCCL_CHANNEL_CONFIG_TYPE_SHARED_QUEUE_TAG, tag.c_str());
        }
        if (rc == HCCL_SUCCESS) {
            rc = HcclChannelAcquireWithConfig(
                comm_, COMM_ENGINE_AIV, descs.data(), static_cast<uint32_t>(descs.size()), config,
                &channelHandles_[static_cast<size_t>(jetty) * channelsPerJetty_]);
        }
        (void)HcclChannelConfigDestroy(config);

        if (rc != HCCL_SUCCESS) {
            PTO_HOST_LOG_ERROR(
                "URMA", "shared jetty acquire failed, tag="
                            << tag << " ret=" << static_cast<int>(rc)
                            << (rc == HCCL_E_TIMEOUT ? " (HCCL_E_TIMEOUT: endpoint handshake did not match)" : "")
                            << " rank=" << rankId_ << " nDesc=" << descs.size());
            for (size_t i = 0; i < descs.size(); ++i) {
                PTO_HOST_LOG_ERROR(
                    "URMA", "  desc[" << i << "] remoteRank=" << descs[i].remoteRank
                                      << " channelProtocol=" << static_cast<int>(descs[i].channelProtocol)
                                      << " localEp.protocol=" << static_cast<int>(descs[i].localEndpoint.protocol)
                                      << " remoteEp.protocol=" << static_cast<int>(descs[i].remoteEndpoint.protocol));
            }
            return false;
        }
        return true;
    }

    std::vector<uint32_t> QueueInstanceRailPlacement() const
    {
        const uint32_t queueInstanceCount = JettyCount();
        const std::vector<uint32_t> weights = routes_.RailJettyWeights();
        return detail::QueueInstanceRailPlacement(queueInstanceCount, weights);
    }

    bool IsPerPeer() const { return layout_ == UrmaLayout::PER_PEER; }

    uint32_t JettyCount() const { return IsPerPeer() ? rankCount_ * rowsPerPeer_ : aivCount_ * jettiesPerCore_; }

    HcclComm comm_{nullptr};
    HcclMemHandle* memHandles_{nullptr};
    std::string sharedTagPrefix_{kDefaultSharedTagPrefix};
    UrmaWorkspaceRoutes routes_;
    std::vector<ChannelHandle> channelHandles_;
    UrmaSharedJfcResources sharedCommResources_;
    uint32_t rankId_{0};
    uint32_t rankCount_{0};
    UrmaLayout layout_{UrmaLayout::PER_PEER};
    uint32_t aivCount_{0};
    uint32_t jettiesPerCore_{1};
    uint32_t rowsPerPeer_{1};
    uint32_t sqDepth_{0};
    uint32_t channelsPerJetty_{0};
    uint8_t shareCq_{0U};
};

} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_URMA_WORKSPACE_CHANNELS_HPP
