/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_RUNTIME_H_
#define PTO_MOE_EP_RUNTIME_H_
// Host runtime for MPI, ACL, HCCL and URMA setup.
#include <cstdint>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <securec.h>
#include <mpi.h>
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <pto/comm/async/urma/urma_workspace_manager.hpp>
inline void RequireAcl(aclError err, const char* what)
{
    if (err != ACL_SUCCESS)
        throw std::runtime_error(std::string(what) + " ACL failure: " + std::to_string(err));
}
inline void RequireHccl(HcclResult err, const char* what)
{
    if (err != HCCL_SUCCESS)
        throw std::runtime_error(std::string(what) + " HCCL failure: " + std::to_string(err));
}
inline void RequireMpi(int err, const char* what)
{
    if (err != MPI_SUCCESS)
        throw std::runtime_error(std::string(what) + " MPI failure: " + std::to_string(err));
}
inline void CopyMemory(void* dst, size_t capacity, const void* src, size_t bytes)
{
    if (bytes != 0U && memcpy_s(dst, capacity, src, bytes) != EOK)
        throw std::runtime_error("memcpy_s failed");
}
struct DeviceBuffer {
    void* data = nullptr;
    size_t bytes = 0;
    explicit DeviceBuffer(size_t n = 0);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    uint64_t Address() const { return reinterpret_cast<uint64_t>(data); }
    void Set(const void* src, size_t size);
};
struct UrmaNetworkPlan {
    bool dualRail = false;
    std::vector<pto::comm::urma::detail::PeerLink> links;
};
// Operator-local bridge: keep the native PTO registration and extractor;
// select channel descriptors using the Auto network plan.
class EpUrmaWorkspace {
public:
    bool Init(
        HcclComm comm, uint32_t rank, uint32_t world, void* window, uint64_t windowBytes, void* workspace,
        uint64_t workspaceBytes, const UrmaNetworkPlan& plan);
    void* GetWorkspaceAddr() const { return memory_.GetWorkspaceAddr(); }

private:
    pto::comm::urma::UrmaWorkspaceMemory memory_;
    pto::comm::urma::UrmaWorkspaceChannels channels_;
};
struct EpCommunication {
    HcclComm comm = nullptr;
    bool dualRail = false;
    std::unique_ptr<DeviceBuffer> window;
    std::unique_ptr<DeviceBuffer> metadata;
    std::unique_ptr<DeviceBuffer> queues;
    EpUrmaWorkspace urma;

    EpCommunication() = default;
    EpCommunication(const EpCommunication&) = delete;
    EpCommunication& operator=(const EpCommunication&) = delete;
    ~EpCommunication();
};

std::unique_ptr<EpCommunication> OpenCommunication(uint32_t rank, const HcclRootInfo& root, uint64_t windowBytes);

struct MpiSession {
    int rank = -1, world = 0;
    MpiSession(int* argc, char*** argv);
    MpiSession(const MpiSession&) = delete;
    MpiSession& operator=(const MpiSession&) = delete;
    ~MpiSession();
    HcclRootInfo BroadcastRoot() const;
};

struct RankRuntime {
    int device = -1;
    aclrtStream stream = nullptr;
    bool aclInitialized = false;
    std::unique_ptr<EpCommunication> dispatch;
    RankRuntime() = default;
    RankRuntime(const RankRuntime&) = delete;
    RankRuntime& operator=(const RankRuntime&) = delete;
    void Init(const MpiSession& mpi, int firstDevice, uint64_t windowBytes);
    ~RankRuntime();
};

#endif // PTO_MOE_EP_RUNTIME_H_
