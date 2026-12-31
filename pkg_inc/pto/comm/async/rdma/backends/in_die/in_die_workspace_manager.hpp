/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_WORKSPACE_MANAGER_HPP
#define PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_WORKSPACE_MANAGER_HPP

#include <memory>
#include <vector>

#include "pto/comm/async/rdma/backends/in_die/in_die_host_submit.hpp"
#include "pto/comm/async/rdma/rdma_workspace_config.hpp"

namespace pto::comm::rdma {
class RdmaWorkspaceManager;
}

namespace pto::comm::rdma::in_die {

class WorkspaceManager {
public:
    WorkspaceManager() = default;
    WorkspaceManager(const WorkspaceManager&) = delete;
    WorkspaceManager& operator=(const WorkspaceManager&) = delete;
    ~WorkspaceManager() { Finalize(); }

    static aclError GetWorkspaceSize(uint32_t ranks, uint64_t* bytes, uint32_t qpNum)
    {
        const uint64_t count = uint64_t(ranks) * qpNum;
        if (!bytes || !count || count > UINT32_MAX) {
            return ACL_ERROR_INVALID_PARAM;
        }
        *bytes = sizeof(RdmaInfo) + count * sizeof(Queue) + (uint64_t(ranks) + 1) * sizeof(RdmaMemInfo) +
                 (kOperandPageBytes - 1) + count * kOperandPageBytes;
        return ACL_SUCCESS;
    }

    bool Init(const WorkspaceConfig& config, void* workspace, uint64_t bytes, aclrtStream hostStream = nullptr)
    {
        if (device_ != nullptr && !Finalize()) {
            return false;
        }
        uint64_t required = 0;
        const uint64_t base = reinterpret_cast<uint64_t>(workspace);
        const uint64_t symmetricBase = reinterpret_cast<uint64_t>(config.symmetricAddr);
        rdev local{};
        const bool host = hostStream != nullptr;
        if (!ValidateWorkspace(config, host, base, bytes, required)) {
            return false;
        }
        if (config.rankId >= config.rankCount || !config.symmetricAddr || !config.symmetricSize ||
            config.symmetricSize > UINT64_MAX - symmetricBase || !config.basePort ||
            config.peerIps.size() != config.rankCount || config.peerPhyIds.size() != config.rankCount ||
            (config.peerSymAddrs.size() != config.rankCount ||
             config.peerSymAddrs[config.rankId] != reinterpret_cast<uintptr_t>(config.symmetricAddr)) ||
            config.peerPhyIds[config.rankId] != config.phyId || !ParseAddress(config.localIp, local)) {
            return false;
        }
        std::vector<rdev> peers(config.rankCount);
        for (uint32_t peer = 0; peer < config.rankCount; ++peer) {
            if (!config.peerSymAddrs[peer] || !ParseAddress(config.peerIps[peer], peers[peer]) ||
                peers[peer].family != local.family) {
                return false;
            }
        }
        if (std::memcmp(&peers[config.rankId].localIp, &local.localIp, sizeof(local.localIp)) != 0) {
            return false;
        }
        local.phyId = config.phyId;
        device_ = AcquireDevice(local, nullptr, false, host);
        if (!device_ || (host && !HostQueues::Available(device_->handle))) {
            return false;
        }
        mr_.addr = config.symmetricAddr;
        mr_.size = config.symmetricSize;
        mr_.access = RA_ACCESS_LOCAL_WRITE | RA_ACCESS_REMOTE_WRITE | RA_ACCESS_REMOTE_READ;
        if (!Checked("RaRegisterMr", Api().RaRegisterMr(device_->handle, &mr_, &mrHandle_))) {
            return false;
        }
        const size_t count = static_cast<size_t>(config.rankCount) * config.qpNum;
        std::vector<Queue> queues(host ? 0 : count);
        std::vector<RdmaMemInfo> memory(size_t(config.rankCount) + 1);
        const bool external = config.cqConsumer == RdmaCqConsumer::ExternalPoller;
        if (!host && !RegisterOperands(base, count, memory, external)) {
            return false;
        }
        memory[config.rankId] = {mr_.size, reinterpret_cast<uint64_t>(mr_.addr), mr_.lkey, mr_.rkey};
        if (config.rankCount > 1) {
            socket_ = device_->AcquireSocket(config.basePort);
            if (!socket_) {
                return false;
            }
            connections_.resize(count);
            for (uint32_t peer = 0; peer < config.rankCount; ++peer) {
                if (peer == config.rankId) {
                    continue;
                }
                for (uint32_t i = 0; i < config.qpNum; ++i) {
                    if (!connections_[size_t(peer) * config.qpNum + i].Prepare(
                            socket_, peers[peer].localIp, config.rankId, peer, i, config.basePort)) {
                        return false;
                    }
                }
            }
            if (config.rankId + 1 < config.rankCount) {
                listener_.socketHandle = socket_;
                listener_.port = config.basePort;
                listening_ = Checked("RaSocketListenStart", Api().RaSocketListenStart(&listener_, 1));
                if (!listening_) {
                    return false;
                }
            }
            for (uint32_t peer = 0; peer < config.rankCount; ++peer) {
                if (peer == config.rankId) {
                    continue;
                }
                for (uint32_t i = 0; i < config.qpNum; ++i) {
                    const size_t index = size_t(peer) * config.qpNum + i;
                    auto& link = connections_[index];
                    if (!link.Connect(config.rankId < peer, config.basePort) ||
                        !link.Exchange(
                            config.rankId, peer, config.rankCount, config.qpNum, memory[config.rankId],
                            config.peerSymAddrs[peer], memory[peer]) ||
                        !(host ? HostQueues::CreateQp(device_->handle, link) :
                                 link.CreateQp(device_->handle, mr_, operands_, queues[index])) ||
                        !link.LinkQp()) {
                        return false;
                    }
                }
            }
        }
        if (host) {
            memory.resize(config.rankCount);
            hostQueues_ = std::make_unique<HostQueues>();
            return hostQueues_->Init(hostStream, config.rankId, connections_, std::move(memory));
        }
        RdmaInfo header{};
        header.magic = kRdmaWorkspaceMagic;
        header.version = external ? kInDieExternalWorkspaceVersion : kRdmaWorkspaceVersion;
        header.backend = RdmaBackend::IN_DIE;
        header.reserved = external ? 0U : kHasNotifyOperands;
        header.rankCount = config.rankCount;
        header.qpNum = config.qpNum;
        static_assert(alignof(Queue) <= alignof(RdmaInfo));
        header.sqPtr = reinterpret_cast<uint64_t>(workspace) + sizeof(header);
        header.scqPtr = header.sqPtr;
        header.memPtr = header.sqPtr + count * sizeof(Queue);
        if (!Copy(header.sqPtr, queues.data(), count * sizeof(Queue)) ||
            !Copy(header.memPtr, memory.data(), memory.size() * sizeof(RdmaMemInfo)) ||
            !Copy(reinterpret_cast<uint64_t>(workspace), &header, sizeof(header))) {
            return false;
        }
        workspace_ = workspace;
        bytes_ = required;
        return true;
    }

    bool Finalize()
    {
        if (hostQueues_ && !hostQueues_->SynchronizeDoorbells()) {
            return false;
        }
        // A retry after a QP close failure resumes with the remaining HCCP handles.
        hostQueues_.reset();
        bool ok = true;
        for (auto it = connections_.rbegin(); it != connections_.rend(); ++it) {
            ok &= it->Close();
        }
        if (!ok) {
            return false;
        }
        connections_.clear();
        if (listening_) {
            if (!Checked("RaSocketListenStop", Api().RaSocketListenStop(&listener_, 1))) {
                return false;
            }
            listening_ = false;
        }
        if (socket_ && !device_->ReleaseSocket(socket_)) {
            return false;
        }
        if (operandHandle_) {
            if (!Checked("RaDeregisterMr(operands)", Api().RaDeregisterMr(device_->handle, operandHandle_))) {
                return false;
            }
            operandHandle_ = nullptr;
        }
        if (mrHandle_) {
            if (!Checked("RaDeregisterMr", Api().RaDeregisterMr(device_->handle, mrHandle_))) {
                return false;
            }
            mrHandle_ = nullptr;
        }
        if (!ReleaseDevice(device_)) {
            return false;
        }
        workspace_ = nullptr;
        bytes_ = 0;
        return ok;
    }

    void* GetWorkspaceAddr() const { return workspace_; }
    uint64_t GetWorkspaceSize() const { return bytes_; }

    static bool InitHost(RdmaWorkspaceManager& manager, const WorkspaceConfig& config, aclrtStream stream);
    static HostQueues* GetHostQueues(const RdmaWorkspaceManager* manager);

private:
    static bool ValidateWorkspace(
        const WorkspaceConfig& config, bool host, uint64_t base, uint64_t bytes, uint64_t& required)
    {
        if (host) {
            return config.qpNum == 1 && config.cqConsumer == RdmaCqConsumer::AivSelf;
        }
        return (config.cqConsumer == RdmaCqConsumer::AivSelf || config.cqConsumer == RdmaCqConsumer::ExternalPoller) &&
               base && base % alignof(RdmaInfo) == 0 &&
               GetWorkspaceSize(config.rankCount, &required, config.qpNum) == ACL_SUCCESS && bytes >= required &&
               base <= UINT64_MAX - required;
    }

    bool RegisterOperands(uint64_t base, size_t count, std::vector<RdmaMemInfo>& memory, bool external)
    {
        const uint64_t metadataBytes = sizeof(RdmaInfo) + count * sizeof(Queue) + memory.size() * sizeof(RdmaMemInfo);
        const uint64_t operandBase = (base + metadataBytes + kOperandPageBytes - 1) & ~uint64_t(kOperandPageBytes - 1);
        operands_.addr = reinterpret_cast<void*>(operandBase);
        operands_.size = count * kOperandPageBytes;
        operands_.access = RA_ACCESS_LOCAL_WRITE;
        if (!Checked("RaRegisterMr(operands)", Api().RaRegisterMr(device_->handle, &operands_, &operandHandle_))) {
            return false;
        }
        if (external && !Checked("aclrtMemset", aclrtMemset(operands_.addr, operands_.size, 0, operands_.size))) {
            return false;
        }
        memory.back() = {operands_.size, operandBase, operands_.lkey, 0};
        return true;
    }

    static bool Copy(uint64_t dest, const void* source, size_t bytes)
    {
        return Checked(
            "aclrtMemcpy", aclrtMemcpy(reinterpret_cast<void*>(dest), bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    std::unique_ptr<HostQueues> hostQueues_;
    Device* device_{nullptr};
    void* mrHandle_{nullptr};
    MrInfoT mr_{};
    void* operandHandle_{nullptr};
    MrInfoT operands_{};
    void* socket_{nullptr};
    SocketListenInfoT listener_{};
    bool listening_{false};
    std::vector<Connection> connections_;
    void* workspace_{nullptr};
    uint64_t bytes_{0};
};

} // namespace pto::comm::rdma::in_die

#endif // PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_WORKSPACE_MANAGER_HPP
