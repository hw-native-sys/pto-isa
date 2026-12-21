/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_SHARED_JFC_RESOURCES_IMPL_HPP
#define PTO_COMM_ASYNC_URMA_SHARED_JFC_RESOURCES_IMPL_HPP

// HCCP context, memory, queue and peer resource operations.
// Included by urma_shared_jfc_resources.hpp after the complete owner declaration.
namespace pto {
namespace comm {
namespace urma {

inline bool UrmaSharedJfcResources::RegisterMemory(void* address, uint64_t bytes, void*& memoryHandle)
{
    // Match Hcomm's UB registration: align the start without extending the end.
    // QueryProcessToken has already checked the original address and length.
    const uint64_t memoryAddress = reinterpret_cast<uint64_t>(address);
    const uint64_t alignedAddress = memoryAddress & ~(kMemoryPageBytes - 1U);
    hccp::MrRegInfoT registration{};
    registration.in.mem.addr = alignedAddress;
    registration.in.mem.size = bytes + (memoryAddress - alignedAddress);
    registration.in.ub.flags.bs.tokenPolicy = hccp::TOKEN_POLICY_PLAIN_TEXT;
    registration.in.ub.flags.bs.access =
        hccp::MEM_SEG_ACCESS_READ | hccp::MEM_SEG_ACCESS_WRITE | hccp::MEM_SEG_ACCESS_ATOMIC;
    registration.in.ub.flags.bs.nonPin = 1U;
    // An unspecified token ID is owned and released by the registered segment.
    std::random_device random;
    registration.in.ub.tokenValue = random();
    return CheckCallResult(
               hccp::GetApi().RaCtxLmemRegister(hccpContext, &registration, &memoryHandle), "RaCtxLmemRegister") &&
           memoryHandle != nullptr;
}

inline bool UrmaSharedJfcResources::CreateContext()
{
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    hccp::CtxInitCfg config{hccp::NETWORK_OFFLINE};
    hccp::CtxInitAttr attributes{};
    attributes.phyId = physicalDevice;
    attributes.ub.eidIndex = initData.endpoints[parameters.rank].endpoint.eidIndex;
    attributes.ub.eid = initData.endpoints[parameters.rank].endpoint.eid;
    if (!CheckCallResult(hccp::GetApi().RaCtxInit(&config, &attributes, &hccpContext), "RaCtxInit") ||
        hccpContext == nullptr) {
        return false;
    }
    hccp::DevBaseAttr caps{};
    const auto& endpoint = initData.endpoints[parameters.rank].endpoint;
    const uint64_t largestPayload = std::min<uint64_t>(parameters.symmetricBytes, kUrmaMaxWqeTransferBytes);
    if (!CheckCallResult(hccp::GetApi().RaGetDevBaseAttr(hccpContext, &caps), "RaGetDevBaseAttr") ||
        caps.sqMaxDepth < kSqDepthSqes || caps.maxReadSize < largestPayload || caps.maxWriteSize < largestPayload ||
        caps.ub.dieId != endpoint.dieId || caps.ub.chipId != endpoint.chipId || caps.ub.funcId != endpoint.funcId) {
        return false;
    }
    return true;
}

inline bool UrmaSharedJfcResources::RegisterLocalMemory()
{
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    auto& local = initData.local;
    uint32_t notifyTokenValue = 0U;
    if (!QueryProcessToken(
            reinterpret_cast<uint64_t>(parameters.symmetric), parameters.symmetricBytes, local.memoryTokenId,
            local.memoryTokenValue) ||
        !QueryProcessToken(
            reinterpret_cast<uint64_t>(parameters.notify), parameters.notifyBytes, initData.notifyTokenId,
            notifyTokenValue) ||
        (local.memoryTokenId >> 8U) > 0xfffffU || (initData.notifyTokenId >> 8U) > 0xfffffU) {
        return false;
    }
    if (!RegisterMemory(parameters.symmetric, parameters.symmetricBytes, symmetricMemoryHandle) ||
        !RegisterMemory(parameters.notify, parameters.notifyBytes, notifyMemoryHandle)) {
        return false;
    }
    return true;
}

inline bool UrmaSharedJfcResources::CreateSharedJfc()
{
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    auto& local = initData.local;
    std::random_device random;
    local.rank = parameters.rank;
    local.sqRowCount = initData.sqRowCount;
    local.symmetricAddress = reinterpret_cast<uint64_t>(parameters.symmetric);
    local.symmetricBytes = parameters.symmetricBytes;
    local.authTokenValue = random();
    local.psn = random() & 0x00ffffffU;
    hccp::HccpTokenId tokenInfo{};
    if (!CheckCallResult(
            hccp::GetApi().RaCtxTokenIdAlloc(hccpContext, &tokenInfo, &authTokenHandle),
            "RaCtxTokenIdAlloc Jetty authentication") ||
        authTokenHandle == nullptr) {
        return false;
    }
    initData.cqInfo.in.depth = kCqDepth;
    initData.cqInfo.in.ub.mode = hccp::JFC_MODE_USER_CTL_NORMAL;
    if (!CheckCallResult(
            hccp::GetApi().RaCtxCqCreate(hccpContext, &initData.cqInfo, &sharedJfcHandle), "RaCtxCqCreate shared") ||
        sharedJfcHandle == nullptr || initData.cqInfo.out.cqeSize != 64U || initData.cqInfo.out.bufAddr == 0U ||
        initData.cqInfo.out.swdbAddr == 0U) {
        return false;
    }
    return true;
}

inline bool UrmaSharedJfcResources::CreateLocalJetty(uint32_t row)
{
    auto& initData = *initializationData;
    hccp::QpCreateAttr attr{};
    attr.scqHandle = sharedJfcHandle;
    attr.rcqHandle = sharedJfcHandle;
    attr.srqHandle = sharedJfcHandle;
    attr.sqDepth = kSqDepthSqes;
    attr.rqDepth = kSqDepthSqes;
    attr.transportMode = hccp::CONN_RM;
    attr.ub.mode = hccp::JETTY_MODE_USER_CTL_NORMAL;
    attr.ub.flag.bs.shareJfr = 1U;
    attr.ub.jfsFlag.bs.errorSuspend = 1U;
    // outorderComp remains zero: each individual SQ completes in order.
    attr.ub.tokenIdHandle = authTokenHandle;
    attr.ub.tokenValue = initData.local.authTokenValue;
    attr.ub.errTimeout = 8U;
    attr.ub.rnrRetry = 7U;
    attr.ub.extMode.sqebbNum = kSqDepthSqes;
    if (!CheckCallResult(
            hccp::GetApi().RaCtxQpCreate(hccpContext, &attr, &initData.queueInfo[row], &localJettyHandles[row]),
            "RaCtxQpCreate shared") ||
        localJettyHandles[row] == nullptr || initData.queueInfo[row].ub.wqebbSize != 64U ||
        initData.queueInfo[row].ub.sqBuffVa == 0U || initData.queueInfo[row].ub.dbAddr == 0U ||
        initData.queueInfo[row].key.size == 0U || initData.queueInfo[row].key.size > hccp::kQpKeySize) {
        return false;
    }
    for (uint32_t earlier = 0U; earlier < row; earlier = earlier + 1U) {
        if (localJettyHandles[earlier] != nullptr &&
            (initData.queueInfo[earlier].ub.id == initData.queueInfo[row].ub.id ||
             initData.queueInfo[earlier].ub.sqBuffVa == initData.queueInfo[row].ub.sqBuffVa ||
             initData.queueInfo[earlier].ub.dbAddr == initData.queueInfo[row].ub.dbAddr)) {
            return false;
        }
    }
    return true;
}

inline bool UrmaSharedJfcResources::CreateResources()
{
    if (!CreateContext() || !RegisterLocalMemory() || !CreateSharedJfc()) {
        return false;
    }
    uint32_t createdJettyCount = 0U;
    for (uint32_t row = 0U; row < initializationData->sqRowCount; row = row + 1U) {
        if (!IsActiveRow(row)) {
            continue;
        }
        if (!CreateLocalJetty(row)) {
            return false;
        }
        createdJettyCount = createdJettyCount + 1U;
    }
    return createdJettyCount == initializationData->activeSqCount;
}

inline bool UrmaSharedJfcResources::ExchangeResources()
{
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    const size_t keyBytes = static_cast<size_t>(initData.sqRowCount) * sizeof(hccp::QpKey);
    const size_t recordBytes = sizeof(ResourceWire) + keyBytes;
    bool localCopyOk = CheckCallResult(
        memcpy_s(initData.resourceImage.data(), initData.resourceImage.size(), &initData.local, sizeof(initData.local)),
        "local resource header copy");
    for (uint32_t row = 0U; localCopyOk && row < initData.sqRowCount; row = row + 1U) {
        if (localJettyHandles[row] != nullptr) {
            const size_t keyOffset = sizeof(initData.local) + static_cast<size_t>(row) * sizeof(hccp::QpKey);
            localCopyOk = CheckCallResult(
                memcpy_s(
                    initData.resourceImage.data() + keyOffset, initData.resourceImage.size() - keyOffset,
                    &initData.queueInfo[row].key, sizeof(hccp::QpKey)),
                "local jetty key copy");
        }
    }
    // The allocated image remains valid even when packing failed. Every rank
    // must finish this exchange before reporting ResourceExchange success.
    if (!AllGather(initData.resourceImage.data(), recordBytes) || !localCopyOk) {
        return false;
    }
    for (uint32_t peer = 0U; peer < parameters.ranks; peer = peer + 1U) {
        auto& remote = initData.peers[peer];
        const size_t keyOffset = static_cast<size_t>(peer) * initData.sqRowCount;
        if (!CheckCallResult(
                memcpy_s(&remote, sizeof(remote), initData.receiveImage.data() + peer * recordBytes, sizeof(remote)),
                "peer resource header copy") ||
            !CheckCallResult(
                memcpy_s(
                    initData.peerKeys.data() + keyOffset, (initData.peerKeys.size() - keyOffset) * sizeof(hccp::QpKey),
                    initData.receiveImage.data() + peer * recordBytes + sizeof(remote), keyBytes),
                "peer jetty key copy")) {
            return false;
        }
        if (remote.version != kWireVersion || remote.rank != peer || remote.sqRowCount != initData.sqRowCount ||
            remote.symmetricAddress == 0U || remote.symmetricBytes != parameters.symmetricBytes ||
            remote.symmetricAddress > UINT64_MAX - remote.symmetricBytes || (remote.memoryTokenId >> 8U) > 0xfffffU) {
            return false;
        }
    }
    return true;
}

inline bool UrmaSharedJfcResources::WaitForTransportQuery(TransportQuery& transportQuery)
{
    if (transportQuery.asyncRequest == nullptr) {
        return false;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
        hccp::AsyncReqResult completion{};
        const int result = hccp::GetApi().RaGetAsyncReqResult(transportQuery.asyncRequest, &completion);
        if (result == 0) {
            // A completed request is consumed even when its operation failed.
            transportQuery.asyncRequest = nullptr;
            return CheckCallResult(completion.reqResult, "RaGetTpInfoListAsync completion");
        }
        if (result != hccp::kOthersEagain) {
            CheckCallResult(result, "RaGetAsyncReqResult");
            return false;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            PTO_HOST_LOG_ERROR("URMA-HCCP", "TP query timed out");
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

inline bool UrmaSharedJfcResources::QueryTransports()
{
    pendingQuerySlot = detail::UrmaPendingTpQueries::GetInstance().Acquire(physicalDevice);
    if (pendingQuerySlot == nullptr) {
        return false;
    }
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    for (uint32_t peer = 0U; peer < parameters.ranks; peer = peer + 1U) {
        if (peer == parameters.rank) {
            continue;
        }
        auto& transportQuery = initData.transportQueries[peer];
        transportQuery.config.flag.bs.ctp = 1U;
        transportQuery.config.transMode = hccp::CONN_RM;
        transportQuery.config.localEid = initData.endpoints[parameters.rank].endpoint.eid;
        transportQuery.config.peerEid = initData.endpoints[peer].endpoint.eid;
        transportQuery.tpInfoCount = 1U;
        if (!CheckCallResult(
                hccp::GetApi().RaGetTpInfoListAsync(
                    hccpContext, &transportQuery.config, &transportQuery.tpInfo, &transportQuery.tpInfoCount,
                    &transportQuery.asyncRequest),
                "RaGetTpInfoListAsync CTP") ||
            !WaitForTransportQuery(transportQuery) || transportQuery.tpInfoCount != 1U) {
            return false;
        }
    }
    return true;
}

inline bool UrmaSharedJfcResources::ImportQueues()
{
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    for (uint32_t peer = 0U; peer < parameters.ranks; peer = peer + 1U) {
        if (peer == parameters.rank) {
            continue;
        }
        for (uint32_t slot = 0U; slot < parameters.rowsPerPeer; slot = slot + 1U) {
            const uint32_t remoteRow =
                parameters.layout == UrmaLayout::SHARED_POOL ? slot : parameters.rank * parameters.rowsPerPeer + slot;
            const auto& key = initData.peerKeys[static_cast<size_t>(peer) * initData.sqRowCount + remoteRow];
            if (key.size == 0U || key.size > hccp::kQpKeySize) {
                return false;
            }
            hccp::QpImportInfoT imported{};
            imported.in.key = key;
            imported.in.ub.mode = hccp::JETTY_IMPORT_MODE_EXP;
            imported.in.ub.tokenValue = initData.peers[peer].authTokenValue;
            imported.in.ub.type = hccp::TARGET_TYPE_JETTY;
            imported.in.ub.flag.bs.tokenPolicy = hccp::TOKEN_POLICY_PLAIN_TEXT;
            imported.in.ub.expImportCfg.tpHandle = initData.transportQueries[peer].tpInfo.tpHandle;
            imported.in.ub.expImportCfg.peerTpHandle = initData.peerTpHandles[peer];
            imported.in.ub.expImportCfg.txPsn = initData.local.psn;
            imported.in.ub.expImportCfg.rxPsn = initData.peers[peer].psn;
            imported.in.ub.tpType = 1U;
            if (!CheckCallResult(
                    hccp::GetApi().RaCtxQpImport(
                        hccpContext, &imported,
                        &importedJettyHandles[static_cast<size_t>(peer) * parameters.rowsPerPeer + slot]),
                    "RaCtxQpImport EXP CTP")) {
                return false;
            }
            const uint32_t row =
                parameters.layout == UrmaLayout::SHARED_POOL ? slot : peer * parameters.rowsPerPeer + slot;
            initData.targetTpn[GetTargetRowIndex(peer, row)] = imported.out.ub.tpn;
        }
    }
    return true;
}

inline void UrmaSharedJfcResources::FillPeerMemory(uint32_t row, uint32_t peer)
{
    auto& initData = *initializationData;
    const uint32_t target = GetTargetRowIndex(peer, row);
    auto& memory = initData.memory[target];
    memory.addr = initData.peers[peer].symmetricAddress;
    memory.len = initData.peers[peer].symmetricBytes;
    memory.localTokenId = initData.local.memoryTokenId >> 8U;
    memory.notifyTokenId = initData.notifyTokenId >> 8U;
    memory.tid = initData.peers[peer].memoryTokenId >> 8U;
    memory.rmtTokenValue = initData.peers[peer].memoryTokenValue;
    memory.tokenValueValid = 1U;
    memory.rmtJettyType = 1U;
    memory.tpn = initData.targetTpn[target];
    for (uint32_t byte = 0U; byte < kUrmaEidBytes; byte = byte + 1U) {
        initData.eids[static_cast<size_t>(target) * kUrmaEidBytes + byte] =
            initData.endpoints[peer].endpoint.eid.raw[kUrmaEidBytes - byte - 1U];
    }
}

inline bool UrmaSharedJfcResources::BuildTables()
{
    auto& initData = *initializationData;
    const auto& parameters = initData.parameters;
    initData.wq.assign(initData.sqRowCount, {});
    initData.cq.assign(initData.sqRowCount, {});
    initData.memory.assign(initData.targetRowCount, {});
    initData.eids.assign(static_cast<size_t>(initData.targetRowCount) * kUrmaEidBytes, 0U);
    UrmaCqCtx cq{};
    cq.cqn = initData.cqInfo.out.id;
    cq.bufAddr = initData.cqInfo.out.bufAddr;
    cq.dbAddr = initData.cqInfo.out.swdbAddr;
    cq.depth = kCqDepth;
    cq.cqeShiftSize = 6U;
    cq.dbMode = UrmaDbMode::SW_DB;
    for (uint32_t row = 0U; row < initData.sqRowCount; row = row + 1U) {
        if (parameters.layout == UrmaLayout::SHARED_POOL || row / parameters.rowsPerPeer == parameters.rank) {
            auto& self = initData.memory[GetTargetRowIndex(parameters.rank, row)];
            self.addr = reinterpret_cast<uint64_t>(parameters.symmetric);
            self.len = parameters.symmetricBytes;
        }
        if (!IsActiveRow(row)) {
            continue;
        }
        auto& wq = initData.wq[row];
        wq.wqn = initData.queueInfo[row].ub.id;
        wq.bufAddr = initData.queueInfo[row].ub.sqBuffVa;
        wq.dbAddr = initData.queueInfo[row].ub.dbAddr;
        wq.wqeShiftSize = kUrmaWqebbShift;
        wq.depth = kSqDepthBbs;
        wq.dbMode = UrmaDbMode::SW_DB;
        initData.cq[row] = cq;
        for (uint32_t peer = 0U; peer < parameters.ranks; peer = peer + 1U) {
            if (peer == parameters.rank ||
                (parameters.layout == UrmaLayout::PER_PEER && row / parameters.rowsPerPeer != peer)) {
                continue;
            }
            FillPeerMemory(row, peer);
        }
    }
    return true;
}

} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_URMA_SHARED_JFC_RESOURCES_IMPL_HPP
