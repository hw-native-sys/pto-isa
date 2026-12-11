/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_RUNTIME_URMA_MANAGER_HPP
#define DISPATCH_MEGA_COMBINE_RUNTIME_URMA_MANAGER_HPP

#include <cstdint>
#include <memory>
#include <map>
#include <vector>
#include "pto/comm/logger/host_log.hpp"

#include "acl/acl.h"
#include "hccl/hccl.h"
#include "pto/comm/async/urma/urma_types.hpp"

#include "pto/comm/async/urma/urma_workspace_manager.hpp"

// Only AIV0 submits URMA; allocate queue rows densely by physical block.
class MegaMoeUrmaWorkspace {
public:
    bool Init(
        HcclComm comm, uint32_t rank, uint32_t ranks, void* window, uint64_t bytes, uint32_t submittingAivs,
        void* workspaceAddr, uint64_t workspaceSize, pto::comm::urma::UrmaLayout layout)
    {
        if (manager_ != nullptr) {
            PTO_HOST_LOG_ERROR("MegaMoE", "MegaMoE URMA: workspace manager already exists");
            return false;
        }
        if (comm == nullptr) {
            PTO_HOST_LOG_ERROR("MegaMoE", "MegaMoE URMA: invalid communicator: null, expected non-null");
            return false;
        }
        if (window == nullptr) {
            PTO_HOST_LOG_ERROR("MegaMoE", "MegaMoE URMA: invalid window address: null, expected non-null");
            return false;
        }
        if (bytes == 0U || bytes > UINT32_MAX) {
            PTO_HOST_LOG_ERROR(
                "MegaMoE",
                "MegaMoE URMA: invalid window size=" << bytes << " bytes, expected [1, " << UINT32_MAX << "] bytes");
            return false;
        }
        if (ranks < 2U || ranks > 64U) {
            PTO_HOST_LOG_ERROR("MegaMoE", "MegaMoE URMA: invalid ranks=" << ranks << ", expected [2, 64]");
            return false;
        }
        if (rank >= ranks) {
            PTO_HOST_LOG_ERROR(
                "MegaMoE", "MegaMoE URMA: invalid rank=" << rank << ", expected [0, " << ranks - 1U << "]");
            return false;
        }
        if (submittingAivs != 28U && submittingAivs != 32U && submittingAivs != 36U) {
            PTO_HOST_LOG_ERROR(
                "MegaMoE",
                "MegaMoE URMA: invalid submittingAivs=" << submittingAivs << ", expected one of {28, 32, 36}");
            return false;
        }
        manager_ = std::make_unique<pto::comm::urma::UrmaWorkspaceManager>();
        // Keep partial resources alive on failure until the runtime destroys HCCL.
        if (!manager_->Init(
                comm, rank, ranks, window, bytes, workspaceAddr, workspaceSize, layout, submittingAivs,
                pto::comm::urma::kUrmaAutoJettiesPerCore, 0U, "megamoe_aiv0"))
            return false;
        if (!ValidatePool(manager_->GetWorkspaceAddr(), rank, ranks, submittingAivs, layout, queueCount_))
            return false;
        initialized_ = true;
        return true;
    }

    void* GetWorkspaceAddr() const { return initialized_ ? manager_->GetWorkspaceAddr() : nullptr; }
    uint32_t QueueCount() const { return queueCount_; }
    uint32_t JettiesPerCore() const { return initialized_ ? manager_->JettiesPerCore() : 0U; }

private:
    // Reject accidentally aliased SQ/CQ resources: each submitting AIV must own
    // its producer and completion state, even when sending to the same peer.
    static bool IndependentQueues(
        const std::vector<pto::comm::urma::UrmaWQCtx>& sq, const std::vector<pto::comm::urma::UrmaCqCtx>& cq,
        size_t selfBegin, size_t selfCount)
    {
        if (sq.empty() || sq.size() != cq.size() || selfBegin > sq.size() || selfCount > sq.size() - selfBegin ||
            selfCount == sq.size())
            return false;
        std::map<uint64_t, size_t> owners;
        for (size_t i = 0; i < sq.size(); ++i) {
            if (i >= selfBegin && i - selfBegin < selfCount) {
                if (sq[i].depth != 0U || cq[i].depth != 0U)
                    return false;
                continue;
            }
            if (sq[i].depth == 0U || (sq[i].depth & (sq[i].depth - 1U)) != 0U || cq[i].depth == 0U ||
                (cq[i].depth & (cq[i].depth - 1U)) != 0U)
                return false;
            // Check only resources used by PTO posting/retirement. CQ head is
            // not consumed by that path; same-queue aliases are the SDK's concern.
            for (uint64_t address :
                 {sq[i].bufAddr, cq[i].bufAddr, sq[i].headAddr, sq[i].tailAddr, cq[i].tailAddr, sq[i].dbAddr,
                  cq[i].dbAddr}) {
                if (address == 0U)
                    return false;
                const auto inserted = owners.emplace(address, i);
                if (!inserted.second && inserted.first->second != i)
                    return false;
            }
        }
        return true;
    }

    static bool ValidatePool(
        void* workspace, uint32_t rank, uint32_t ranks, uint32_t submittingAivs, pto::comm::urma::UrmaLayout layout,
        uint32_t& queues)
    {
        pto::comm::urma::UrmaInfo info{};
        if (workspace == nullptr ||
            aclrtMemcpy(&info, sizeof(info), workspace, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
            info.layout != layout || info.rankCount != ranks || info.jettiesPerCore == 0U ||
            info.jettiesPerCore > pto::comm::urma::kUrmaMaxJettiesPerCore || info.sqPtr == 0U || info.scqPtr == 0U ||
            info.memPtr == 0U)
            return false;
        const bool perPeer = layout == pto::comm::urma::UrmaLayout::PER_PEER;
        const uint32_t rows = submittingAivs * info.jettiesPerCore;
        if (info.jettyCount != (perPeer ? ranks * rows : rows) || (perPeer && info.rowsPerPeer != rows))
            return false;
        const size_t selfBegin = perPeer ? rank * rows : 0U;
        const size_t selfCount = perPeer ? rows : 0U;
        queues = info.jettyCount;
        std::vector<pto::comm::urma::UrmaWQCtx> sq(queues);
        std::vector<pto::comm::urma::UrmaCqCtx> cq(queues);
        if (aclrtMemcpy(
                sq.data(), sq.size() * sizeof(pto::comm::urma::UrmaWQCtx), reinterpret_cast<void*>(info.sqPtr),
                sq.size() * sizeof(pto::comm::urma::UrmaWQCtx), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
            aclrtMemcpy(
                cq.data(), cq.size() * sizeof(pto::comm::urma::UrmaCqCtx), reinterpret_cast<void*>(info.scqPtr),
                cq.size() * sizeof(pto::comm::urma::UrmaCqCtx), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS ||
            !IndependentQueues(sq, cq, selfBegin, selfCount)) {
            PTO_HOST_LOG_ERROR("URMA", "MegaMoE URMA: SQ/CQ resources are invalid or alias across owners");
            return false;
        }
        return true;
    }
    std::unique_ptr<pto::comm::urma::UrmaWorkspaceManager> manager_;
    bool initialized_ = false;
    uint32_t queueCount_ = 0U;
};

#endif
