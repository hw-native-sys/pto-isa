/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_WORKSPACE_MANAGER_HPP
#define PTO_COMM_ASYNC_URMA_WORKSPACE_MANAGER_HPP

#if defined(__CCE_KT_TEST__)
#error "urma_workspace_manager.hpp is a host-only header and cannot be included in device code."
#endif

#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "hccl/hccl.h"
#include "hccl/hccl_res.h"

#include "pto/comm/async/urma/urma_types.hpp"
#include "pto/comm/async/urma/urma_workspace_channels.hpp"
#include "pto/comm/async/urma/urma_workspace_memory.hpp"
#include "pto/comm/async/urma/urma_workspace_layout.hpp"
#include "pto/comm/logger/host_log.hpp"

namespace pto {
namespace comm {
namespace urma {

// ============================================================================
// UrmaWorkspaceManager: URMA workspace initialization.
//
// The default backend uses HCCL public APIs (HcclCommMemReg,
// HcclRankGraphGetLinks, HcclChannelAcquire), then reads ChannelEntity from
// device/host and fills UrmaInfo for AIV-side urma_async_intrin.hpp.
// Flow:
//   1. Bind external workspace and register symmetric + notify memory
//   2. HcclRankGraphGetLinks (find UBC_TP/CTP links per peer)
//   3. HcclChannelAcquire(COMM_ENGINE_AIV) — returns device ChannelEntity* handles
//      (requires CANN with ConvertAivChannelHandlesToDevicePtrs in HcclChannelAcquire)
//   4. Read back ChannelEntity + sub-structures from device
//   5. Convert to UrmaInfo format and copy to device
// Shared-CQ mode uses HCCP resources and shared completion metadata;
// layout publication and resource ownership stay here. HCCL memory handles
// belong to the default channel path; shared resources use process tokens.
// ============================================================================
class UrmaWorkspaceManager {
public:
    UrmaWorkspaceManager() = default;
    ~UrmaWorkspaceManager() { Finalize(); }

    UrmaWorkspaceManager(const UrmaWorkspaceManager&) = delete;
    UrmaWorkspaceManager& operator=(const UrmaWorkspaceManager&) = delete;

    static constexpr const char* kDefaultSharedTagPrefix = UrmaWorkspaceChannels::kDefaultSharedTagPrefix;

    static uint32_t QueryDeviceAivCount() { return detail::QueryDeviceAivCount(); }

    static aclError GetWorkspaceSize(
        uint32_t rankCount, uint64_t* bytes, UrmaLayout layout = UrmaLayout::PER_PEER,
        uint32_t aivCount = kUrmaAutoAivCount, uint32_t jettiesPerCore = 1)
    {
        return detail::QueryWorkspaceSize(rankCount, bytes, layout, aivCount, jettiesPerCore);
    }

    static aclError GetWorkspaceSize(
        uint32_t rankCount, uint64_t* bytes, UrmaLayout layout, uint32_t aivCount, uint32_t jettiesPerCore,
        bool shareCq)
    {
        return detail::QueryWorkspaceSize(rankCount, bytes, layout, aivCount, jettiesPerCore, shareCq);
    }

    bool Init(
        HcclComm comm, uint32_t rankId, uint32_t rankCount, void* symmetricAddr, uint64_t symmetricSize,
        void* workspaceAddr, uint64_t workspaceSize, UrmaLayout layout = UrmaLayout::PER_PEER,
        uint32_t aivCount = kUrmaAutoAivCount, uint32_t jettiesPerCore = 1, uint32_t sqDepth = 0,
        const char* sharedTagPrefix = kDefaultSharedTagPrefix, UrmaCqConsumer cqConsumer = UrmaCqConsumer::AivSelf)
    {
        return Init(
            comm, rankId, rankCount, symmetricAddr, symmetricSize, workspaceAddr, workspaceSize, layout, aivCount,
            jettiesPerCore, sqDepth, sharedTagPrefix, false, cqConsumer);
    }

    bool Init(
        HcclComm comm, uint32_t rankId, uint32_t rankCount, void* symmetricAddr, uint64_t symmetricSize,
        void* workspaceAddr, uint64_t workspaceSize, UrmaLayout layout, uint32_t aivCount, uint32_t jettiesPerCore,
        uint32_t sqDepth, const char* sharedTagPrefix, bool shareCq,
        UrmaCqConsumer cqConsumer = UrmaCqConsumer::AivSelf)
    {
        if (initialized_) {
            return channels_.IsSharedCq() == shareCq && memory_.IsBoundTo(workspaceAddr, workspaceSize) &&
                   (!shareCq ||
                    (cqConsumer == UrmaCqConsumer::AivSelf && sqDepth == channels_.GetSqDepth() &&
                     memory_.IsConfiguredFor(
                         comm, rankId, rankCount, symmetricAddr, symmetricSize, layout, aivCount, jettiesPerCore)));
        }
        if (initStarted_ && (shareCq || channels_.IsSharedCq() != shareCq)) {
            PTO_HOST_LOG_ERROR("URMA", "Finalize the previous URMA initialization before retrying or changing CQ mode");
            return false;
        }
        const bool validConsumer = ValidateCqConsumer(shareCq, cqConsumer);
        const bool validParams = ValidateInitParams(rankId, rankCount, symmetricAddr, symmetricSize) && validConsumer;
        if (!validParams && !shareCq) {
            return false;
        }
        initStarted_ = 1U;
        memory_.Configure(comm, rankId, rankCount, symmetricAddr, symmetricSize, layout);
        channels_.Configure(comm, rankId, rankCount, layout, sqDepth, sharedTagPrefix, memory_.MemHandles(), shareCq);
        bool prepared = validParams;
        try {
            if (prepared && layout == UrmaLayout::SHARED_POOL) {
                prepared = channels_.Routes().BuildRailPlan(shareCq);
            }
            if (prepared) {
                prepared = memory_.BindWorkspace(channels_, aivCount, jettiesPerCore, workspaceAddr, workspaceSize) &&
                           memory_.AllocateNotifyPool() && (shareCq || memory_.RegisterMemory());
            }
        } catch (...) {
            if (!shareCq) {
                throw;
            }
            prepared = false;
            PTO_HOST_LOG_ERROR(
                "URMA", "shared JFC resource preparation failed; participate in initialization agreement");
        }
        if (!prepared && !shareCq) {
            return false;
        }
        if (!channels_.BuildChannels(
                symmetricAddr, symmetricSize, memory_.GetNotifyPoolAddr(), memory_.GetNotifyPoolSize(), prepared)) {
            return false;
        }
        if (!PublishWorkspace(cqConsumer, shareCq)) {
            return false;
        }
        initialized_ = true;
        return true;
    }

    // Call only after every kernel, transfer and peer access has completed.
    // Local teardown waits for pending initialization operations and performs
    // no new collective. Errors are reported after attempting each release.
    void Finalize()
    {
        if (channels_.IsSharedCq()) {
            try {
                if (initialized_ && !memory_.CheckSharedQuiescent()) {
                    PTO_HOST_LOG_ERROR("URMA", "shared workspace was not quiescent at Finalize");
                }
            } catch (...) {
                PTO_HOST_LOG_ERROR("URMA", "cannot inspect shared workspace before Finalize");
            }
            if (!channels_.TryFinalize()) {
                PTO_HOST_LOG_ERROR("URMA", "shared-CQ Finalize reported cleanup errors");
            }
        }
        memory_.ClearWorkspaceViews();
        channels_.ClearChannelHandles();
        peerBaseAddrs_.clear();
        channels_.FinalizeRoutes();
        memory_.ResetQueueRows();
        initialized_ = false;
        initStarted_ = 0U;
    }

    void* GetWorkspaceAddr() const { return memory_.GetWorkspaceAddr(); }

    uint64_t PeerBaseAddr(uint32_t peer) const
    {
        if (peer >= peerBaseAddrs_.size()) {
            return 0;
        }
        return peerBaseAddrs_[peer];
    }

    UrmaLayout Layout() const { return memory_.Layout(); }
    bool IsPerPeer() const { return memory_.IsPerPeer(); }

    uint32_t JettyCount() const { return memory_.JettyCount(); }
    uint32_t JettiesPerCore() const { return memory_.JettiesPerCore(); }
    uint32_t RowsPerPeer() const { return memory_.RowsPerPeer(); }

    uint64_t GetWorkspaceSize() const
    {
        if (!initialized_) {
            return 0;
        }
        return memory_.GetWorkspaceSize();
    }

private:
    static bool ValidateCqConsumer(bool shareCq, UrmaCqConsumer cqConsumer)
    {
        const bool validConsumer = !shareCq || cqConsumer == UrmaCqConsumer::AivSelf;
        if (!validConsumer) {
            PTO_HOST_LOG_ERROR("URMA", "shared JFC requires AIV-side CQ consumption");
        }
        return validConsumer;
    }

    bool PublishWorkspace(UrmaCqConsumer cqConsumer, bool shareCq)
    {
        bool published = false;
        try {
            published = memory_.ExtractAndFillUrmaInfo(channels_, peerBaseAddrs_, cqConsumer);
        } catch (...) {
            if (!shareCq) {
                throw;
            }
            PTO_HOST_LOG_ERROR("URMA", "shared workspace publication failed; participate in initialization agreement");
        }
        return channels_.CompleteSharedInitialization(published);
    }

    static bool ValidateInitParams(uint32_t rankId, uint32_t rankCount, void* symmetricAddr, uint64_t symmetricSize)
    {
        if (rankCount < kUrmaMinCommunicatorRanks || rankId >= rankCount) {
            PTO_HOST_LOG_ERROR(
                "URMA", "rankId=" << rankId << " rankCount=" << rankCount
                                  << " is not a usable group; need rankCount >= 2 and rankId < rankCount");
            return false;
        }
        if (symmetricAddr == nullptr || symmetricSize == 0U) {
            PTO_HOST_LOG_ERROR(
                "URMA", "symmetric memory must be a non-empty device region, addr=" << symmetricAddr
                                                                                    << " size=" << symmetricSize);
            return false;
        }
        return true;
    }

    UrmaWorkspaceMemory memory_;
    UrmaWorkspaceChannels channels_;
    std::vector<uint64_t> peerBaseAddrs_;

    uint8_t initialized_{0};
    uint8_t initStarted_{0U};
};

} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_URMA_WORKSPACE_MANAGER_HPP
