/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_CONTEXT_HPP
#define PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_CONTEXT_HPP

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <acl/acl.h>
#include <runtime/runtime/stream.h>

#include "../comm_mpi.h"
#include "pto/comm/async/rdma/rdma_workspace_manager.hpp"
#include "rdma_test_device.hpp"
#include "communication/host/comm_context.hpp"

template <typename... Args>
static void RdmaTrace(uint32_t caseId, int rankId, Args&&... args)
{
    const char* verbose = std::getenv("PTO_ROCE_VERBOSE");
    if (verbose == nullptr || verbose[0] != '1') {
        return;
    }
    std::ostringstream os;
    os << "[RDMA][" << pto::comm::rdma::RdmaWorkspaceManager::ConfiguredBackendName() << "][case " << caseId
       << "][rank " << rankId << "] ";
    (os << ... << std::forward<Args>(args));
    os << '\n';
    const std::string line = os.str();
    (void)std::fwrite(line.data(), 1, line.size(), stderr);
    std::fflush(stderr);
}

static uint64_t RdmaElapsedUs(const std::chrono::steady_clock::time_point& start)
{
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
}

static std::string RdmaHex(uint64_t value)
{
    std::ostringstream os;
    os << "0x" << std::hex << value;
    return os.str();
}

static bool AllRanksReady(bool localReady, int nRanks, const char* stage, bool* anyRankNotReady = nullptr)
{
    if (anyRankNotReady != nullptr) {
        *anyRankNotReady = false;
    }
    uint8_t local = localReady ? 1 : 0;
    std::vector<uint8_t> all(static_cast<size_t>(nRanks), 0);
    if (CommMpiAllgather(&local, 1, all.data(), 1) != 0) {
        std::cerr << "[ERROR] MPI_Allgather failed while agreeing on " << stage << std::endl;
        return false;
    }
    for (int rank = 0; rank < nRanks; ++rank) {
        if (all[rank] == 0) {
            if (anyRankNotReady != nullptr) {
                *anyRankNotReady = true;
            }
            std::cerr << "[RDMA] rank " << rank << " is not ready at stage: " << stage << std::endl;
        }
    }
    return anyRankNotReady == nullptr ? std::all_of(all.begin(), all.end(), [](uint8_t ready) { return ready != 0; }) :
                                        !*anyRankNotReady;
}

static pto::comm::rdma::WorkspaceInitResult AgreeOnRdmaPreflight(int nRanks)
{
    using pto::comm::rdma::WorkspaceInitResult;

    const auto localPreflight = pto::comm::rdma::RdmaWorkspaceManager::Preflight();
    const uint8_t localCode = static_cast<uint8_t>(localPreflight);
    std::vector<uint8_t> allCodes(static_cast<size_t>(nRanks), 0);
    if (CommMpiAllgather(&localCode, 1, allCodes.data(), 1) != 0) {
        std::cerr << "[ERROR] MPI_Allgather failed while agreeing on RDMA backend selection" << std::endl;
        return WorkspaceInitResult::ERROR;
    }

    const bool allDisabled = std::all_of(allCodes.begin(), allCodes.end(), [](uint8_t value) {
        return value == static_cast<uint8_t>(WorkspaceInitResult::DISABLED);
    });
    const bool allReady = std::all_of(allCodes.begin(), allCodes.end(), [](uint8_t value) {
        return value == static_cast<uint8_t>(WorkspaceInitResult::READY);
    });
    if (allDisabled) {
        if (CommMpiRank() == 0) {
            std::cerr << "[SKIP] no RDMA backend was compiled into this binary (compiled backend="
                      << pto::comm::rdma::RdmaWorkspaceManager::ConfiguredBackendName() << ")" << std::endl;
        }
        return WorkspaceInitResult::DISABLED;
    }
    if (!allReady) {
        if (CommMpiRank() == 0) {
            std::cerr << "[ERROR] inconsistent or unsupported RDMA backend selection across ranks" << std::endl;
        }
        return WorkspaceInitResult::ERROR;
    }
    return WorkspaceInitResult::READY;
}

static int RankDeviceId(int rank, int nDevices, int firstDeviceId)
{
    const char* local = std::getenv("PTO_RDMA_DEVICE_ID");
    if (!local) {
        return firstDeviceId + rank % nDevices;
    }
    int device = -1;
    const char* end = local + std::strlen(local);
    const auto parsed = std::from_chars(local, end, device);
    return parsed.ec == std::errc{} && parsed.ptr == end ? device : -1;
}

// ============================================================================
// RdmaTestContext: device, registered communication buffer, and RDMA workspace manager.
//
// Each case owns a complete backend-channel lifecycle. Reusing the same port
// across the suite validates channel destruction followed by reconnection.
// ============================================================================
struct RdmaTestContext {
    int deviceId{-1};
    int rankId{-1};
    int nRanks{0};
    rtStream_t stream{nullptr};
    void* devBuf{nullptr};
    size_t allocSize{0};
    void* workspaceAddr{nullptr};
    uint64_t workspaceSize{0};
    pto::comm::rdma::RdmaWorkspaceManager rdmaMgr;
    pto::comm::rdma::test::BackendBootstrap boot;
    uint32_t traceId{0};
    pto::comm::domain::CommContext domain;
    void* deviceContext{nullptr};

    void* WorkspaceAddr() const { return domain.rdmaWs != nullptr ? domain.rdmaWs : rdmaMgr.GetWorkspaceAddr(); }

    bool ConnectDomain(uint32_t qpNum)
    {
        namespace comm = pto::comm;
        namespace dom = pto::comm::domain;
        dom::CommConfig config{};
        config.rankId = rankId;
        config.rankNum = nRanks;
        config.deviceId = deviceId;
        config.backends = dom::CommBackend::RDMA;
        config.symBytes = allocSize;
        config.rdma.qpNum = qpNum;
        if (!AllRanksReady(
                comm::rdma::test::ReadLocalRoceOverride(rankId, nRanks, config.rdma.localIp), nRanks,
                "RoCE address override")) {
            return false;
        }
        dom::CommWorkspaceSizes sizes{};
        bool ready = dom::GetCommWorkspaceSize(config, &sizes) == ACL_SUCCESS;
        if (ready) {
            workspaceSize = sizes.rdma;
            ready = aclrtMalloc(&workspaceAddr, sizes.rdma, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
                    aclrtMalloc(&deviceContext, sizes.rdmaDeviceContext, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
        }
        if (!AllRanksReady(ready, nRanks, "communication domain allocation")) {
            return false;
        }
        dom::CommWorkspaceAddresses addresses{};
        addresses.rdma = workspaceAddr;
        addresses.rdmaDeviceContext = deviceContext;
        addresses.rdmaSymmetric = devBuf;
        if (!dom::BuildComm(config, addresses, sizes, domain)) {
            std::cerr << "[ERROR] RDMA domain " << comm::domain::RdmaInitStatusName(domain.rdmaReport.status)
                      << " rank=" << domain.rdmaReport.rank << std::endl;
            return false;
        }
        boot.peerSymAddrs.assign(domain.rdmaHostCtx.windowsIn, domain.rdmaHostCtx.windowsIn + nRanks);
        return dom::GetEngineWorkspace(domain, comm::DmaEngine::RDMA) != nullptr;
    }

    bool SetupLocalResources(size_t commBytesNeeded)
    {
        bool localReady = aclrtSetDevice(deviceId) == ACL_SUCCESS;
        if (!localReady) {
            std::cerr << "[ERROR] aclrtSetDevice(" << deviceId << ") failed" << std::endl;
        }
        if (localReady && rtStreamCreate(&stream, RT_STREAM_PRIORITY_DEFAULT) != 0) {
            std::cerr << "[ERROR] rtStreamCreate failed" << std::endl;
            localReady = false;
        }
        allocSize = commBytesNeeded;
        if (localReady &&
            (aclrtMalloc(&devBuf, allocSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || devBuf == nullptr)) {
            std::cerr << "[ERROR] aclrtMalloc(" << allocSize << ") failed" << std::endl;
            localReady = false;
        }
        if (localReady && aclrtMemset(devBuf, allocSize, 0, allocSize) != ACL_SUCCESS) {
            std::cerr << "[ERROR] aclrtMemset failed" << std::endl;
            localReady = false;
        }
        return AllRanksReady(localReady, nRanks, "local ACL resource setup");
    }

    bool ConnectRdma(uint32_t qpNum, bool retryPeerMr)
    {
        std::vector<uint32_t> peerQpNums(static_cast<size_t>(nRanks));
        if (CommMpiAllgather(&qpNum, sizeof(qpNum), peerQpNums.data(), sizeof(qpNum)) != 0 ||
            !std::all_of(peerQpNums.begin(), peerQpNums.end(), [qpNum](uint32_t value) { return value == qpNum; })) {
            std::cerr << "[ERROR] inconsistent RDMA QP count across ranks" << std::endl;
            return false;
        }
        pto::comm::rdma::WorkspaceConfig config{};
        config.qpNum = qpNum;
        config.rankId = static_cast<uint32_t>(rankId);
        config.rankCount = static_cast<uint32_t>(nRanks);
        config.phyId = boot.phyId;
        config.localIp = boot.peerIps[rankId];
        config.basePort = boot.basePort;
        config.peerIps = boot.peerIps;
        config.peerPhyIds = boot.peerPhyIds;
        config.peerSymAddrs = boot.peerSymAddrs;
        config.symmetricAddr = devBuf;
        config.symmetricSize = allocSize;
        const bool allocated = pto::comm::rdma::RdmaWorkspaceManager::GetWorkspaceSize(
                                   config.rankCount, &workspaceSize, config.qpNum) == ACL_SUCCESS &&
                               aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
        if (!AllRanksReady(allocated, nRanks, "RDMA workspace allocation")) {
            return false;
        }
        if (retryPeerMr) {
            const int peer = 1 - rankId;
            config.peerSymAddrs[peer] += sizeof(uint32_t);
            const bool rejected =
                rdmaMgr.Init(config, workspaceAddr, workspaceSize) == pto::comm::rdma::WorkspaceInitResult::ERROR &&
                rdmaMgr.GetWorkspaceAddr() == nullptr && rdmaMgr.GetWorkspaceSize() == 0;
            if (!AllRanksReady(rejected, nRanks, "reject mismatched peer MR")) {
                return false;
            }
            config.peerSymAddrs[peer] -= sizeof(uint32_t);
        }
        return AllRanksReady(
            rdmaMgr.Init(config, workspaceAddr, workspaceSize) == pto::comm::rdma::WorkspaceInitResult::READY, nRanks,
            "RDMA backend channel initialization");
    }

    bool Setup(
        uint32_t caseId, int rank_id, int n_ranks, int n_devices, int first_device_id, size_t commBytesNeeded,
        uint32_t qpNum, bool retryPeerMr)
    {
        const auto setupStart = std::chrono::steady_clock::now();
        traceId = caseId;
        rankId = rank_id;
        nRanks = n_ranks;
        deviceId = RankDeviceId(rank_id, n_devices, first_device_id);
        rdmaMgr.SetTraceId(traceId);
        RdmaTrace(traceId, rankId, "SETUP begin device=", deviceId, " commBytes=", commBytesNeeded);
        if (!SetupLocalResources(commBytesNeeded)) {
            return false;
        }
        RdmaTrace(
            traceId, rankId, "SETUP local resources ready stream=", stream, " devBuf=", devBuf,
            " allocSize=", allocSize, " elapsed_us=", RdmaElapsedUs(setupStart));
        const auto connectStart = std::chrono::steady_clock::now();
        if (retryPeerMr) {
            if (!boot.Init(rankId, nRanks, deviceId, devBuf, AllRanksReady) || !ConnectRdma(qpNum, true)) {
                return false;
            }
        } else if (!ConnectDomain(qpNum)) {
            return false;
        }
        RdmaTrace(traceId, rankId, "SETUP RDMA ready connect_us=", RdmaElapsedUs(connectStart));
        return true;
    }

    bool ReadQueue(pto::comm::rdma::test::BackendQueueSnapshot& snapshot, uint32_t qp) const
    {
        auto* staging = static_cast<uint8_t*>(devBuf) + kRdmaNotifyCanaryBeforeOffset;
        return pto::comm::rdma::test::ReadBackendQueueSnapshot(
            WorkspaceAddr(), 1U - static_cast<uint32_t>(rankId), snapshot, qp, stream, staging);
    }

    bool Cleanup()
    {
        const auto cleanupStart = std::chrono::steady_clock::now();
        RdmaTrace(traceId, rankId, "CLEANUP begin devBuf=", devBuf, " stream=", stream);
        CommMpiBarrier();
        pto::comm::domain::DestroyComm(domain);
        const bool rdmaReleased = domain.rdmaMgr == nullptr && rdmaMgr.Finalize();
        if (rdmaReleased && deviceContext != nullptr) {
            if (aclrtFree(deviceContext) != ACL_SUCCESS) {
                return false;
            }
            deviceContext = nullptr;
        }
        bool localOk = rdmaReleased;
        if (localOk && workspaceAddr != nullptr) {
            const aclError ret = aclrtFree(workspaceAddr);
            localOk = ret == ACL_SUCCESS;
            if (localOk) {
                workspaceAddr = nullptr;
            } else {
                std::cerr << "[ERROR] aclrtFree(workspace) failed: " << static_cast<int>(ret) << std::endl;
            }
        }
        // Keep registered storage alive if the backend could not release its resources.
        if (rdmaReleased && devBuf != nullptr) {
            aclError ret = aclrtFree(devBuf);
            if (ret != ACL_SUCCESS) {
                std::cerr << "[ERROR] aclrtFree(symmetric buffer) failed: " << static_cast<int>(ret) << std::endl;
                localOk = false;
            } else {
                devBuf = nullptr;
            }
        }
        if (stream != nullptr) {
            rtError_t ret = rtStreamDestroy(stream);
            if (ret != 0) {
                std::cerr << "[ERROR] rtStreamDestroy failed: " << ret << std::endl;
                localOk = false;
            }
            stream = nullptr;
        }
        const bool allOk = AllRanksReady(localOk, nRanks, "RDMA test resource cleanup");
        CommMpiBarrier();
        RdmaTrace(
            traceId, rankId, "CLEANUP end localOk=", localOk, " allOk=", allOk,
            " elapsed_us=", RdmaElapsedUs(cleanupStart));
        return allOk;
    }
};

template <typename T>
static T RdmaInputValue(size_t index, int rankId)
{
    if constexpr (sizeof(T) == sizeof(uint8_t)) {
        return static_cast<T>(((index * 131U) ^ (index >> 8U) ^ (static_cast<size_t>(rankId) * 17U)) & 0xffU);
    }
    return static_cast<T>(index + static_cast<size_t>(rankId) * 10000U);
}

template <typename T>
static T RdmaSentinelValue(size_t index)
{
    if constexpr (sizeof(T) == sizeof(uint8_t)) {
        return static_cast<T>((0xa5U ^ (index * 29U) ^ (index >> 8U)) & 0xffU);
    }
    return static_cast<T>(-1);
}

static const char* RdmaCompletionModeName(RdmaCompletionMode mode)
{
    switch (mode) {
        case RdmaCompletionMode::STATUS_WAIT_EACH:
            return "status-wait-each";
        case RdmaCompletionMode::STATUS_WAIT_LAST:
            return "status-wait-last";
        case RdmaCompletionMode::PUBLIC_EVENT_WAIT_TEST:
            return "public-event-wait-test";
        default:
            return "unknown";
    }
}

static void PrintRdmaDeviceStatus(
    const char* operation, int rankId, int deviceId, int syncRet, uint32_t devStatus, int block = 0)
{
    std::cerr << "[RDMA][" << pto::comm::rdma::RdmaWorkspaceManager::ConfiguredBackendName() << "] " << operation
              << " Rank " << rankId << " Device " << deviceId << " Block " << block << " SyncRet " << syncRet
              << " DevStatus 0x" << std::hex << devStatus << std::dec;
    if (devStatus == pto::comm::rdma::kRdmaSessionBuildError) {
        std::cerr << " (session_build_fail)";
    } else if (devStatus == kRdmaPublicEventWaitError) {
        std::cerr << " (public_event_wait_failed)";
    } else if (devStatus == kRdmaPublicEventTestError) {
        std::cerr << " (public_event_test_after_wait_failed)";
    } else if (devStatus != 0) {
        const char* backendStatus = pto::comm::rdma::test::DescribeBackendCompletionStatus(devStatus);
        std::cerr << " (" << (backendStatus == nullptr ? "cqe_syndrome_or_error" : backendStatus) << ')';
    }
    std::cerr << std::endl;
}

struct RdmaCaseConfig {
    int rankId;
    int nRanks;
    int nDevices;
    int firstDeviceId;
    int firstRankId;
    int rootRank;
    uint32_t caseId;
    int elemOffset;
    int elemCount;
    int operationCount;
    RdmaCompletionMode completionMode;
    int blockCount{1};
    uint32_t qpNum{1};
    bool retryPeerMr{false};
};

#endif // PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_CONTEXT_HPP
