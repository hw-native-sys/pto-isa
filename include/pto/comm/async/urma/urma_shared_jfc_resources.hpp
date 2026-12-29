/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_SHARED_JFC_RESOURCES_HPP
#define PTO_COMM_ASYNC_URMA_SHARED_JFC_RESOURCES_HPP

#if defined(__CCE_KT_TEST__)
#error "urma_shared_jfc_resources.hpp is a host-only header."
#endif

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <utility>
#include <vector>

#include "securec.h"

#include "acl/acl.h"
#include "hccl/hccl.h"

#include "pto/comm/async/urma/urma_hccp_api.hpp"
#include "pto/comm/async/urma/urma_pending_tp_queries.hpp"

#include "pto/comm/async/urma/urma_types.hpp"
#include "pto/comm/async/urma/urma_workspace_route_helper.hpp"
#include "pto/comm/logger/host_log.hpp"

namespace pto {
namespace comm {
namespace urma {

// Owns the HCCP resources of UrmaWorkspaceChannels' shared-JFC branch.
// Allocation, layout and publication remain in the existing manager/memory/
// extractor flow. This owner registers the communication/notify regions with
// HCCP while WQEs retain process-token authorization for ordinary local GM.
// It does not consume the default channel path's HCCL memory handles.
class UrmaSharedJfcResources {
public:
    static constexpr uint32_t kCqDepth = 256U;
    static constexpr uint32_t kSqDepthSqes = 64U;
    static constexpr uint32_t kSqDepthBbs = 256U;

    struct Parameters {
        HcclComm comm{nullptr};
        void* symmetric{nullptr};
        uint64_t symmetricBytes{0};
        void* notify{nullptr};
        uint64_t notifyBytes{0};
        uint32_t rank{0}, ranks{0};
        UrmaLayout layout{UrmaLayout::PER_PEER};
        uint32_t aivCount{0}, jettiesPerCore{0}, rowsPerPeer{0}, sqDepth{0};
    };

    UrmaSharedJfcResources() = default;
    UrmaSharedJfcResources(const UrmaSharedJfcResources&) = delete;
    UrmaSharedJfcResources& operator=(const UrmaSharedJfcResources&) = delete;
    ~UrmaSharedJfcResources() { (void)TryFinalize(); }

    bool Build(const Parameters& parameters, const std::vector<detail::PeerLink>& links, bool localPrepared)
    {
        if (!closed) {
            return false;
        }
        ResetForBuild();
        initializationData = std::make_unique<InitializationData>();
        initializationData->parameters = parameters;
        initializationData->links = links;
        try {
            return Initialize(localPrepared);
        } catch (const std::exception& error) {
            PTO_HOST_LOG_ERROR("URMA-HCCP", "shared JFC resource initialization failed: " << error.what());
            return false;
        }
    }

    bool ExtractResources(
        std::vector<UrmaWQCtx>& wq, std::vector<UrmaCqCtx>& cq, std::vector<UrmaMemInfo>& memory,
        std::vector<uint8_t>& eids) const
    {
        if (!built || initializationData == nullptr) {
            return false;
        }
        wq = initializationData->wq;
        cq = initializationData->cq;
        memory = initializationData->memory;
        eids = initializationData->eids;
        return true;
    }

    // All ranks participate, including a rank whose local publication failed.
    bool CompleteInitialization(bool published)
    {
        if (!built || initializationData == nullptr || committed) {
            return false;
        }
        if (!AgreeInitializationStage(published && !HasPendingTransportQueries(), InitStage::Publication)) {
            return false;
        }
        committed = 1U;
        // The agreement above established that no SDK request can still write
        // into the initialization scratch, and AllGather has synchronized.
        detail::UrmaPendingTpQueries::GetInstance().ReleaseCompleted(pendingQuerySlot);
        initializationData.reset();
        return true;
    }

    // The caller establishes whole-workspace/peer quiescence and keeps the
    // parent ACL/HCCL lifetime alive. Local teardown performs no collective.
    bool TryFinalize() { return Close(); }

private:
    static bool QueryProcessToken(uint64_t addr, uint64_t bytes, uint32_t& rawTokenId, uint32_t& tokenValue);
    static bool AcquireProcessService(uint32_t physicalDevice);
    static constexpr uint64_t kMemoryPageBytes = 4096U;
    static constexpr int32_t kBootstrapTimeoutMs = 30000;
    static constexpr uint32_t kWireVersion = 2U;
    enum class InitStage : uint32_t {
        Endpoints = 1U,
        LocalResources = 2U,
        ResourceExchange = 3U,
        TransportQueries = 4U,
        RemoteImports = 5U,
        QueueTables = 6U,
        Publication = 7U
    };
    struct ConfigWire {
        uint32_t version{kWireVersion};
        uint32_t ok{0}, rank{0}, ranks{0}, layout{0}, aivCount{0}, jettiesPerCore{0}, sqRowCount{0}, activeSqCount{0},
            sqDepth{0};
        uint64_t symmetricBytes{0};
    };
    struct ResourceWire {
        uint32_t version{kWireVersion};
        uint32_t rank{0}, sqRowCount{0}, memoryTokenId{0}, memoryTokenValue{0}, authTokenValue{0}, psn{0};
        uint64_t symmetricAddress{0}, symmetricBytes{0};
    };
    struct EndpointWire {
        uint32_t ok{0};
        hccp::HccpDevEidInfo endpoint{};
    };
    using TransportQuery = detail::UrmaTransportQuery;
    struct InitializationData {
        Parameters parameters{};
        hccp::CqInfoT cqInfo{};
        ResourceWire local{};
        std::vector<detail::PeerLink> links;
        std::vector<EndpointWire> endpoints;
        std::vector<ResourceWire> peers;
        std::vector<hccp::QpCreateInfo> queueInfo;
        std::vector<hccp::QpKey> peerKeys;
        std::vector<TransportQuery> transportQueries;
        std::vector<uint64_t> localTpHandles, peerTpHandles;
        std::vector<uint32_t> targetTpn;
        std::vector<uint8_t> receiveImage, resourceImage;
        std::vector<UrmaWQCtx> wq;
        std::vector<UrmaCqCtx> cq;
        std::vector<UrmaMemInfo> memory;
        std::vector<uint8_t> eids;
        uint32_t actualRank{0}, actualRanks{0}, sqRowCount{0}, targetRowCount{0}, activeSqCount{0}, notifyTokenId{0};
    };
    aclrtStream bootstrapStream{nullptr};
    void* bootstrapSend{nullptr};
    void* bootstrapReceive{nullptr};
    size_t bootstrapBytes{0};
    void* hccpContext{nullptr};
    void* authTokenHandle{nullptr};
    void* sharedJfcHandle{nullptr};
    void* symmetricMemoryHandle{nullptr};
    void* notifyMemoryHandle{nullptr};
    detail::UrmaPendingTpQueries::QueryStorage* pendingQuerySlot{nullptr};
    std::vector<void*> localJettyHandles, importedJettyHandles;
    // Async requests write into this stable heap-owned storage.
    std::unique_ptr<InitializationData> initializationData;
    int32_t userDevice{-1};
    uint32_t physicalDevice{0};
    uint8_t built{0U}, committed{0U}, closed{1U}, closeSucceeded{1U}, bootstrapPending{0U};

    void ResetForBuild()
    {
        // Build starts a new epoch only after Close consumed the previous one.
        userDevice = -1;
        physicalDevice = 0U;
        built = 0U;
        committed = 0U;
        closed = 0U;
        closeSucceeded = 1U;
        bootstrapPending = 0U;
        bootstrapStream = nullptr;
        bootstrapSend = nullptr;
        bootstrapReceive = nullptr;
        bootstrapBytes = 0U;
        hccpContext = nullptr;
        authTokenHandle = nullptr;
        sharedJfcHandle = nullptr;
        symmetricMemoryHandle = nullptr;
        notifyMemoryHandle = nullptr;
        pendingQuerySlot = nullptr;
        localJettyHandles = std::vector<void*>{};
        importedJettyHandles = std::vector<void*>{};
        initializationData.reset();
    }

    static bool CheckCallResult(int result, const char* operation)
    {
        if (result != 0) {
            PTO_HOST_LOG_ERROR("URMA-HCCP", operation << " failed: " << result);
            return false;
        }
        return true;
    }
    static const uint8_t* GetEidAddress(const CommAddr& address, uint8_t (&ipv4Eid)[kUrmaEidBytes])
    {
        if (address.type == COMM_ADDR_TYPE_EID) {
            return address.eid;
        }
        if (address.type == COMM_ADDR_TYPE_IP_V6) {
            return reinterpret_cast<const uint8_t*>(&address.addr6);
        }
        if (address.type == COMM_ADDR_TYPE_IP_V4) {
            return detail::ConvertIpv4ToEid(address.addr.s_addr, ipv4Eid);
        }
        return nullptr;
    }
    bool IsActiveRow(uint32_t row) const
    {
        const auto& parameters = initializationData->parameters;
        return parameters.layout == UrmaLayout::SHARED_POOL || row / parameters.rowsPerPeer != parameters.rank;
    }
    uint32_t GetTargetRowIndex(uint32_t peer, uint32_t row) const
    {
        return initializationData->parameters.layout == UrmaLayout::SHARED_POOL ?
                   row * initializationData->parameters.ranks + peer :
                   row;
    }
    bool HasPendingTransportQueries() const
    {
        if (initializationData != nullptr) {
            for (const auto& transportQuery : initializationData->transportQueries) {
                if (transportQuery.asyncRequest != nullptr) {
                    return true;
                }
            }
        }
        return false;
    }
    bool Initialize(bool localPrepared);
    bool InitializeQueueShape();
    void FillConfiguration(ConfigWire& config, bool localPrepared, bool shapeValid) const;
    bool MatchesConfiguration(const ConfigWire& other, const ConfigWire& config, uint32_t peer) const;
    bool PrepareConfiguration(bool localPrepared, bool& configurationOk);
    bool PrepareLocalEndpoint(EndpointWire& selected);
    bool AgreeEndpoints(bool configurationOk);
    bool CreateLocalResources();
    bool ExchangeTransportHandles();
    bool SetupBootstrap();
    bool AllGather(const void* source, size_t bytes);
    bool AgreeInitializationStage(bool localOk, InitStage stage);
    bool SelectEndpoint(EndpointWire& selected);
    bool ValidateSelectedRoutes(const uint8_t* localEid) const;
    bool RegisterMemory(void* address, uint64_t bytes, void*& memoryHandle);
    bool CreateContext();
    bool RegisterLocalMemory();
    bool CreateSharedJfc();
    bool CreateLocalJetty(uint32_t row);
    bool CreateResources();
    bool ExchangeResources();
    bool QueryTransports();
    bool WaitForTransportQuery(TransportQuery& transportQuery);
    bool FinishPendingInitialization();
    void FinalizeContext();
    bool ImportQueues();
    bool BuildTables();
    void FillPeerMemory(uint32_t row, uint32_t peer);
    bool Close();
};

inline bool UrmaSharedJfcResources::QueryProcessToken(
    uint64_t addr, uint64_t bytes, uint32_t& rawTokenId, uint32_t& tokenValue)
{
    if (addr == 0U || bytes == 0U || bytes > std::numeric_limits<uint64_t>::max() - addr) {
        return false;
    }
    const auto query = hccp::GetApi().RtUbDevQueryInfo;
    if (query == nullptr) {
        PTO_HOST_LOG_ERROR("URMA-HCCP", "rtUbDevQueryInfo unavailable for shared JFC memory authorization");
        return false;
    }
    hccp::MemUbTokenInfo info{};
    info.va = addr;
    info.size = bytes;
    const int32_t result = query(hccp::QUERY_PROCESS_TOKEN, &info);
    if (result != 0) {
        PTO_HOST_LOG_ERROR("URMA-HCCP", "process-token query failed, error=" << result);
        return false;
    }
    // Preserve the runtime token. WQE encoding applies its shift exactly once.
    rawTokenId = info.tokenId;
    tokenValue = info.tokenValue;
    return true;
}

// Borrow a service confirmed by a public endpoint query, or retain one session
// per device for this process. Never close a service another backend may use.
// The parent communication lifetime must outlive every borrowed workspace.
inline bool UrmaSharedJfcResources::AcquireProcessService(uint32_t physicalDevice)
{
    static std::mutex* mutex = new std::mutex;
    static std::map<uint32_t, bool>* sessions = new std::map<uint32_t, bool>;
    std::lock_guard<std::mutex> lock(*mutex);
    hccp::RaInfo availableInfo{hccp::NETWORK_OFFLINE, physicalDevice};
    unsigned int endpointCount = 0U;
    if (hccp::GetApi().RaGetDevEidInfoNum(availableInfo, &endpointCount) == 0 && endpointCount != 0U) {
        return true;
    }
    const auto existing = sessions->find(physicalDevice);
    if (existing != sessions->end() && existing->second) {
        return true;
    }
    const auto openService = hccp::GetApi().RtOpenNetService;
    if (openService == nullptr) {
        PTO_HOST_LOG_ERROR("URMA-HCCP", "rtOpenNetService unavailable for shared JFC service startup");
        return false;
    }
    static constexpr char parameter[] = "--hdcType=18";
    hccp::ProcExtParam extension{};
    extension.paramInfo = parameter;
    extension.paramLen = sizeof(parameter) - 1U;
    hccp::NetServiceOpenArgs args{};
    args.extParamList = &extension;
    args.extParamCnt = 1U;
    int32_t result = openService(&args);
    if (result == 0) {
        hccp::RaInitConfig config{};
        config.phyId = physicalDevice;
        config.nicPosition = hccp::NETWORK_OFFLINE;
        config.hdcType = 18;
        config.enableHdcAsync = 1U;
        result = hccp::GetApi().RaInit(&config);
    }
    if (result != 0) {
        PTO_HOST_LOG_ERROR("URMA-HCCP", "cannot acquire an exclusively owned process service, error=" << result);
        return false;
    }
    (*sessions)[physicalDevice] = true;
    return true;
}

inline bool UrmaSharedJfcResources::FinishPendingInitialization()
{
    if (bootstrapPending) {
        if (!CheckCallResult(aclrtSynchronizeStream(bootstrapStream), "bootstrap synchronization during cleanup")) {
            return false;
        }
        bootstrapPending = 0U;
    }
    bool success = true;
    if (initializationData != nullptr) {
        for (auto& transportQuery : initializationData->transportQueries) {
            if (transportQuery.asyncRequest != nullptr) {
                success = WaitForTransportQuery(transportQuery) && success;
            }
        }
    }
    return success;
}

inline void UrmaSharedJfcResources::FinalizeContext()
{
    if (pendingQuerySlot != nullptr) {
        auto& pendingQueries = detail::UrmaPendingTpQueries::GetInstance();
        if (HasPendingTransportQueries()) {
            pendingQueries.Defer(pendingQuerySlot, initializationData->transportQueries, hccpContext);
            closeSucceeded = 0U;
            PTO_HOST_LOG_ERROR("URMA-HCCP", "TP query still pending; query storage and context deferred");
        } else {
            pendingQueries.ReleaseCompleted(pendingQuerySlot);
        }
    }
    if (hccpContext != nullptr) {
        void* context = std::exchange(hccpContext, nullptr);
        closeSucceeded =
            (CheckCallResult(hccp::GetApi().RaCtxDeinit(context), "RaCtxDeinit") && closeSucceeded != 0U) ? 1U : 0U;
    }
}

inline bool UrmaSharedJfcResources::Close()
{
    if (closed) {
        return closeSucceeded != 0U;
    }
    closeSucceeded = FinishPendingInitialization() ? 1U : 0U;
    // Public HCCP destroy calls consume valid host wrappers even when their
    // provider reports an error. Never retry a consumed wrapper during teardown.
    const auto release = [this](void*& handle, auto destroy, const char* operation) {
        if (handle != nullptr) {
            void* owned = std::exchange(handle, nullptr);
            closeSucceeded = (CheckCallResult(destroy(owned), operation) && closeSucceeded != 0U) ? 1U : 0U;
        }
    };
    for (auto& remote : importedJettyHandles) {
        release(
            remote, [this](void* handle) { return hccp::GetApi().RaCtxQpUnimport(hccpContext, handle); },
            "RaCtxQpUnimport");
    }
    for (auto& queue : localJettyHandles) {
        release(queue, hccp::GetApi().RaCtxQpDestroy, "RaCtxQpDestroy");
    }
    release(
        sharedJfcHandle, [this](void* handle) { return hccp::GetApi().RaCtxCqDestroy(hccpContext, handle); },
        "RaCtxCqDestroy");
    release(
        authTokenHandle, [this](void* handle) { return hccp::GetApi().RaCtxTokenIdFree(hccpContext, handle); },
        "RaCtxTokenIdFree");
    release(
        notifyMemoryHandle, [this](void* handle) { return hccp::GetApi().RaCtxLmemUnregister(hccpContext, handle); },
        "RaCtxLmemUnregister notify");
    release(
        symmetricMemoryHandle, [this](void* handle) { return hccp::GetApi().RaCtxLmemUnregister(hccpContext, handle); },
        "RaCtxLmemUnregister symmetric");
    FinalizeContext();
    if (bootstrapStream != nullptr) {
        closeSucceeded = (CheckCallResult(aclrtDestroyStream(bootstrapStream), "bootstrap stream destruction") &&
                          closeSucceeded != 0U) ?
                             1U :
                             0U;
        bootstrapStream = nullptr;
    }
    for (void** buffer : {&bootstrapReceive, &bootstrapSend}) {
        if (*buffer != nullptr) {
            closeSucceeded =
                (CheckCallResult(aclrtFree(*buffer), "bootstrap buffer release") && closeSucceeded != 0U) ? 1U : 0U;
            *buffer = nullptr;
        }
    }
    initializationData.reset();
    closed = 1U;
    return closeSucceeded != 0U;
}

} // namespace urma
} // namespace comm
} // namespace pto

#include "pto/comm/async/urma/urma_shared_jfc_init.hpp"
#include "pto/comm/async/urma/urma_shared_jfc_resources_impl.hpp"

#endif // PTO_COMM_ASYNC_URMA_SHARED_JFC_RESOURCES_HPP
