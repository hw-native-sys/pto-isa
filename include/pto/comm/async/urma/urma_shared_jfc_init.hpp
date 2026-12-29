/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_SHARED_JFC_INIT_HPP
#define PTO_COMM_ASYNC_URMA_SHARED_JFC_INIT_HPP

// Bootstrap agreement and endpoint selection.
// Included by urma_shared_jfc_resources.hpp after the complete owner declaration.
namespace pto {
namespace comm {
namespace urma {

inline bool UrmaSharedJfcResources::SetupBootstrap()
{
    auto& initData = *initializationData;
    bootstrapBytes = std::max(
        sizeof(ConfigWire),
        std::max(sizeof(EndpointWire), sizeof(ResourceWire) + initData.sqRowCount * sizeof(hccp::QpKey)));
    bootstrapBytes = std::max(bootstrapBytes, initData.actualRanks * sizeof(uint64_t));
    initData.receiveImage.resize(bootstrapBytes * initData.actualRanks);
    initData.endpoints.resize(initData.actualRanks);
    return CheckCallResult(aclrtGetDevice(&userDevice), "aclrtGetDevice bootstrap") && userDevice >= 0 &&
           CheckCallResult(aclrtCreateStream(&bootstrapStream), "aclrtCreateStream bootstrap") &&
           CheckCallResult(
               aclrtMalloc(&bootstrapSend, bootstrapBytes, ACL_MEM_MALLOC_NORMAL_ONLY), "bootstrap send allocation") &&
           CheckCallResult(
               aclrtMalloc(&bootstrapReceive, bootstrapBytes * initData.actualRanks, ACL_MEM_MALLOC_NORMAL_ONLY),
               "bootstrap receive allocation");
}

inline bool UrmaSharedJfcResources::AllGather(const void* source, size_t bytes)
{
    auto& initData = *initializationData;
    if (bootstrapPending || bytes == 0U || bytes > bootstrapBytes || source == nullptr) {
        return false;
    }
    const auto allGather = hccp::GetApi().HcclAllGather;
    if (allGather == nullptr) {
        PTO_HOST_LOG_ERROR("URMA-HCCP", "HcclAllGather unavailable for shared JFC bootstrap agreement");
        return false;
    }
    if (!CheckCallResult(
            aclrtMemcpy(bootstrapSend, bootstrapBytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE),
            "bootstrap send copy")) {
        return false;
    }
    bootstrapPending = 1U;
    const auto result = allGather(
        bootstrapSend, bootstrapReceive, bytes, HCCL_DATA_TYPE_UINT8, initData.parameters.comm, bootstrapStream);
    const auto synchronized = aclrtSynchronizeStreamWithTimeout(bootstrapStream, kBootstrapTimeoutMs);
    if (synchronized != ACL_SUCCESS) {
        return CheckCallResult(synchronized, "bootstrap stream synchronization");
    }
    bootstrapPending = 0U;
    if (!CheckCallResult(result, "HcclAllGather bootstrap") ||
        !CheckCallResult(
            aclrtMemcpy(
                initData.receiveImage.data(), initData.receiveImage.size(), bootstrapReceive,
                bytes * initData.actualRanks, ACL_MEMCPY_DEVICE_TO_HOST),
            "bootstrap receive copy")) {
        return false;
    }
    return true;
}

inline bool UrmaSharedJfcResources::AgreeInitializationStage(bool localOk, InitStage stage)
{
    const uint32_t status[2]{static_cast<uint32_t>(stage), localOk ? 1U : 0U};
    if (!AllGather(status, sizeof(status))) {
        return false;
    }
    for (uint32_t peer = 0U; peer < initializationData->actualRanks; peer = peer + 1U) {
        uint32_t other[2]{};
        if (!CheckCallResult(
                memcpy_s(
                    other, sizeof(other), initializationData->receiveImage.data() + peer * sizeof(other),
                    sizeof(other)),
                "bootstrap status copy")) {
            return false;
        }
        if (other[0] != status[0] || other[1] != 1U) {
            PTO_HOST_LOG_ERROR("URMA-HCCP", "rank " << peer << " failed shared JFC resource stage " << status[0]);
            return false;
        }
    }
    return true;
}

inline bool UrmaSharedJfcResources::InitializeQueueShape()
{
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    const uint32_t sqGroupCount = parameters.layout == UrmaLayout::PER_PEER ? initData.actualRanks - 1U : 1U;
    const bool shapeValid =
        parameters.ranks == initData.actualRanks && parameters.rank == initData.actualRank &&
        (parameters.layout == UrmaLayout::PER_PEER || parameters.layout == UrmaLayout::SHARED_POOL) &&
        parameters.aivCount != 0U && parameters.jettiesPerCore != 0U &&
        parameters.jettiesPerCore <= kUrmaMaxJettiesPerCore &&
        parameters.aivCount <= kUrmaSharedJfcMaxMembers / sqGroupCount / parameters.jettiesPerCore &&
        parameters.rowsPerPeer == parameters.aivCount * parameters.jettiesPerCore &&
        (parameters.sqDepth == 0U || parameters.sqDepth == kSqDepthSqes);
    if (shapeValid) {
        initData.activeSqCount = sqGroupCount * parameters.aivCount * parameters.jettiesPerCore;
        initData.sqRowCount = parameters.layout == UrmaLayout::PER_PEER ? parameters.ranks * parameters.rowsPerPeer :
                                                                          parameters.rowsPerPeer;
        initData.targetRowCount =
            parameters.layout == UrmaLayout::PER_PEER ? initData.sqRowCount : initData.sqRowCount * parameters.ranks;
    }
    return shapeValid;
}

inline void UrmaSharedJfcResources::FillConfiguration(ConfigWire& config, bool localPrepared, bool shapeValid) const
{
    const auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    const bool hccpAvailable = hccp::GetApi().IsAvailable();
    config.ok = localPrepared && hccpAvailable && shapeValid && parameters.symmetric != nullptr &&
                        parameters.symmetricBytes != 0U && parameters.symmetricBytes <= UINT32_MAX &&
                        reinterpret_cast<uint64_t>(parameters.symmetric) <= UINT64_MAX - parameters.symmetricBytes &&
                        parameters.notify != nullptr && parameters.notifyBytes != 0U &&
                        reinterpret_cast<uint64_t>(parameters.notify) <= UINT64_MAX - parameters.notifyBytes ?
                    1U :
                    0U;
    config.rank = initData.actualRank;
    config.ranks = parameters.ranks;
    config.layout = static_cast<uint32_t>(parameters.layout);
    config.aivCount = parameters.aivCount;
    config.jettiesPerCore = parameters.jettiesPerCore;
    config.sqRowCount = initData.sqRowCount;
    config.activeSqCount = initData.activeSqCount;
    config.sqDepth = kSqDepthSqes;
    config.symmetricBytes = parameters.symmetricBytes;
}

inline bool UrmaSharedJfcResources::MatchesConfiguration(
    const ConfigWire& other, const ConfigWire& config, uint32_t peer) const
{
    return other.version == config.version && other.ok == 1U && other.rank == peer &&
           other.ranks == initializationData->actualRanks && other.layout == config.layout &&
           other.aivCount == config.aivCount && other.jettiesPerCore == config.jettiesPerCore &&
           other.sqRowCount == config.sqRowCount && other.activeSqCount == config.activeSqCount &&
           other.sqDepth == config.sqDepth && other.symmetricBytes == config.symmetricBytes;
}

inline bool UrmaSharedJfcResources::PrepareConfiguration(bool localPrepared, bool& configurationOk)
{
    // The return value reports bootstrap transport readiness. Configuration
    // validity joins the existing endpoint agreement through configurationOk.
    configurationOk = false;
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    // Invalid rank-local preparation still enters the first agreement below.
    if (parameters.comm == nullptr ||
        !CheckCallResult(::HcclGetRankSize(parameters.comm, &initData.actualRanks), "HcclGetRankSize") ||
        !CheckCallResult(::HcclGetRankId(parameters.comm, &initData.actualRank), "HcclGetRankId") ||
        initData.actualRanks < 2U || initData.actualRanks > 256U || initData.actualRank >= initData.actualRanks) {
        return false;
    }
    const bool shapeValid = InitializeQueueShape();
    if (!SetupBootstrap()) {
        return false;
    }
    ConfigWire config{};
    FillConfiguration(config, localPrepared, shapeValid);
    if (!AllGather(&config, sizeof(config))) {
        return false;
    }
    configurationOk = true;
    for (uint32_t peer = 0U; peer < initData.actualRanks; peer = peer + 1U) {
        ConfigWire other{};
        if (!CheckCallResult(
                memcpy_s(&other, sizeof(other), initData.receiveImage.data() + peer * sizeof(other), sizeof(other)),
                "bootstrap configuration copy")) {
            configurationOk = false;
            continue;
        }
        if (!MatchesConfiguration(other, config, peer)) {
            configurationOk = false;
        }
    }
    return true;
}

inline bool UrmaSharedJfcResources::PrepareLocalEndpoint(EndpointWire& selected)
{
    int32_t physicalDeviceId = -1;
    using GetPhysicalDevice = aclError (*)(int32_t, int32_t*);
    const auto getPhysicalDevice =
        reinterpret_cast<GetPhysicalDevice>(dlsym(RTLD_DEFAULT, "aclrtGetPhyDevIdByUserDevId"));
    // The legacy API also takes a user device ID despite its name.
    const aclError deviceResult = getPhysicalDevice != nullptr ?
                                      getPhysicalDevice(userDevice, &physicalDeviceId) :
                                      ::aclrtGetPhyDevIdByLogicDevId(userDevice, &physicalDeviceId);
    bool endpointOk = CheckCallResult(deviceResult, "user-to-physical device mapping") && physicalDeviceId >= 0;
    try {
        if (endpointOk) {
            physicalDevice = static_cast<uint32_t>(physicalDeviceId);
            endpointOk = AcquireProcessService(physicalDevice);
        }
        selected.ok = endpointOk && SelectEndpoint(selected) ? 1U : 0U;
    } catch (const std::exception& error) {
        PTO_HOST_LOG_ERROR("URMA-HCCP", "selected route validation failed: " << error.what());
    }
    return selected.ok == 1U;
}

inline bool UrmaSharedJfcResources::AgreeEndpoints(bool configurationOk)
{
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    EndpointWire selected{};
    bool endpointOk = configurationOk && PrepareLocalEndpoint(selected);
    if (!AllGather(&selected, sizeof(selected))) {
        return false;
    }
    // A configuration-copy failure still participates in the existing endpoint
    // agreement, without using potentially mismatched rank counts or routes.
    if (!configurationOk) {
        return AgreeInitializationStage(false, InitStage::Endpoints);
    }
    for (uint32_t peer = 0U; peer < parameters.ranks; peer = peer + 1U) {
        if (!CheckCallResult(
                memcpy_s(
                    &initData.endpoints[peer], sizeof(initData.endpoints[peer]),
                    initData.receiveImage.data() + peer * sizeof(selected), sizeof(selected)),
                "bootstrap endpoint copy")) {
            endpointOk = false;
            continue;
        }
        endpointOk = endpointOk && initData.endpoints[peer].ok == 1U;
    }
    for (const auto& link : initData.links) {
        uint8_t convertedRemoteEid[kUrmaEidBytes]{};
        const auto* remoteEid = GetEidAddress(link.remoteEp.commAddr, convertedRemoteEid);
        endpointOk = endpointOk && link.peer < parameters.ranks && remoteEid != nullptr &&
                     std::memcmp(remoteEid, initData.endpoints[link.peer].endpoint.eid.raw, kUrmaEidBytes) == 0;
    }
    return AgreeInitializationStage(endpointOk, InitStage::Endpoints);
}

inline bool UrmaSharedJfcResources::CreateLocalResources()
{
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    bool resourcesCreated = false;
    try {
        localJettyHandles.resize(initData.sqRowCount, nullptr);
        importedJettyHandles.resize(static_cast<size_t>(parameters.ranks) * parameters.rowsPerPeer, nullptr);
        initData.queueInfo.resize(initData.sqRowCount);
        initData.peerKeys.resize(static_cast<size_t>(parameters.ranks) * initData.sqRowCount);
        initData.peers.resize(parameters.ranks);
        initData.transportQueries.resize(parameters.ranks);
        initData.localTpHandles.resize(parameters.ranks, 0U);
        initData.peerTpHandles.resize(parameters.ranks, 0U);
        initData.targetTpn.resize(initData.targetRowCount, 0U);
        initData.resourceImage.resize(
            sizeof(ResourceWire) + static_cast<size_t>(initData.sqRowCount) * sizeof(hccp::QpKey), 0U);
        resourcesCreated = CreateResources();
    } catch (const std::exception& error) {
        PTO_HOST_LOG_ERROR("URMA-HCCP", "shared CQ/Jetty creation failed: " << error.what());
    }
    return resourcesCreated;
}

inline bool UrmaSharedJfcResources::ExchangeTransportHandles()
{
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    for (uint32_t peer = 0U; peer < parameters.ranks; peer = peer + 1U) {
        initData.localTpHandles[peer] = initData.transportQueries[peer].tpInfo.tpHandle;
    }
    if (!AllGather(initData.localTpHandles.data(), initData.localTpHandles.size() * sizeof(uint64_t))) {
        return false;
    }
    for (uint32_t peer = 0U; peer < parameters.ranks; peer = peer + 1U) {
        const size_t index = static_cast<size_t>(peer) * parameters.ranks + parameters.rank;
        if (!CheckCallResult(
                memcpy_s(
                    &initData.peerTpHandles[peer], sizeof(initData.peerTpHandles[peer]),
                    initData.receiveImage.data() + index * sizeof(uint64_t), sizeof(uint64_t)),
                "bootstrap transport handle copy")) {
            return false;
        }
    }
    return true;
}

inline bool UrmaSharedJfcResources::Initialize(bool localPrepared)
{
    bool configurationOk = false;
    if (!PrepareConfiguration(localPrepared, configurationOk) || !AgreeEndpoints(configurationOk)) {
        return false;
    }
    const bool resourcesCreated = CreateLocalResources();
    if (!AgreeInitializationStage(resourcesCreated, InitStage::LocalResources)) {
        return false;
    }
    const bool exchanged = ExchangeResources();
    if (!AgreeInitializationStage(exchanged, InitStage::ResourceExchange) ||
        !AgreeInitializationStage(QueryTransports(), InitStage::TransportQueries)) {
        return false;
    }
    const bool handlesOk = ExchangeTransportHandles();
    if (!AgreeInitializationStage(handlesOk && ImportQueues(), InitStage::RemoteImports)) {
        return false;
    }
    bool tablesOk = false;
    try {
        tablesOk = BuildTables();
    } catch (const std::exception& error) {
        PTO_HOST_LOG_ERROR("URMA-HCCP", "shared JFC resource extraction failed: " << error.what());
    }
    if (!AgreeInitializationStage(tablesOk && !HasPendingTransportQueries(), InitStage::QueueTables)) {
        return false;
    }
    built = 1U;
    return true;
}

inline bool UrmaSharedJfcResources::ValidateSelectedRoutes(const uint8_t* localEid) const
{
    const auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    std::vector<bool> peerHasLink(parameters.ranks, false);
    if (localEid == nullptr) {
        return false;
    }
    for (const auto& link : initData.links) {
        uint8_t convertedLocalEid[kUrmaEidBytes]{};
        const auto* linkLocalEid = GetEidAddress(link.localEp.commAddr, convertedLocalEid);
        uint8_t convertedRemoteEid[kUrmaEidBytes]{};
        if (link.peer >= parameters.ranks || link.peer == parameters.rank ||
            link.proto != detail::kCommProtocolUbcCtp || linkLocalEid == nullptr ||
            GetEidAddress(link.remoteEp.commAddr, convertedRemoteEid) == nullptr ||
            std::memcmp(localEid, linkLocalEid, kUrmaEidBytes) != 0 ||
            (link.localEp.loc.locType == ENDPOINT_LOC_TYPE_DEVICE &&
             link.localEp.loc.device.devPhyId != physicalDevice)) {
            PTO_HOST_LOG_ERROR("URMA-HCCP", "selected routes need multiple contexts or a non-UB_CTP endpoint");
            return false;
        }
        peerHasLink[link.peer] = true;
    }
    for (uint32_t peer = 0U; peer < parameters.ranks; peer = peer + 1U) {
        if (peer != parameters.rank && !peerHasLink[peer]) {
            return false;
        }
    }
    return true;
}

inline bool UrmaSharedJfcResources::SelectEndpoint(EndpointWire& selected)
{
    const auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    if (initData.links.empty()) {
        return false;
    }
    uint8_t convertedLocalEid[kUrmaEidBytes]{};
    const uint8_t* localEid = GetEidAddress(initData.links.front().localEp.commAddr, convertedLocalEid);
    if (!ValidateSelectedRoutes(localEid)) {
        return false;
    }
    hccp::RaInfo info{hccp::NETWORK_OFFLINE, physicalDevice};
    unsigned int endpointCount = 0U;
    if (!CheckCallResult(hccp::GetApi().RaGetDevEidInfoNum(info, &endpointCount), "RaGetDevEidInfoNum") ||
        endpointCount == 0U || endpointCount > 256U) {
        return false;
    }
    std::vector<hccp::HccpDevEidInfo> inventory(endpointCount);
    if (!CheckCallResult(
            hccp::GetApi().RaGetDevEidInfoList(info, inventory.data(), &endpointCount), "RaGetDevEidInfoList") ||
        endpointCount > inventory.size()) {
        return false;
    }
    uint32_t matches = 0U;
    for (uint32_t index = 0U; index < endpointCount; index = index + 1U) {
        if (inventory[index].type == 0U && std::memcmp(localEid, inventory[index].eid.raw, kUrmaEidBytes) == 0) {
            selected.endpoint = inventory[index];
            matches = matches + 1U;
        }
    }
    if (matches != 1U) {
        PTO_HOST_LOG_ERROR("URMA-HCCP", "selected route EID has no unique public HCCP inventory match");
        return false;
    }
    PTO_HOST_LOG_INFO(
        "URMA-HCCP", "shared route rank=" << parameters.rank << " physical=" << physicalDevice
                                          << " eidIndex=" << selected.endpoint.eidIndex);
    return true;
}

} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_URMA_SHARED_JFC_INIT_HPP
