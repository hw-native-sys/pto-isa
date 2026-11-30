/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_CONCURRENT_HPP
#define PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_CONCURRENT_HPP

#include <securec.h>

#include "rdma_test_transfer.hpp"

template <bool IsGet>
static bool VerifyConcurrentRdmaBuffers(
    const RdmaCaseConfig& config, const RdmaHostStaging<int32_t>& staging, int operationsPerBlock,
    uint64_t expectedWqes)
{
    const size_t operationCount = static_cast<size_t>(operationsPerBlock) * kRdmaConcurrentBlocks;
    const uint32_t producersPerQp = kRdmaConcurrentBlocks / config.qpNum;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> reservations(config.qpNum);
    if (config.rankId == config.rootRank) {
        for (auto& queue : reservations) {
            queue.reserve(operationCount / config.qpNum);
        }
    }
    for (size_t index = 0; index < kRdmaConcurrentCount; ++index) {
        const size_t slot = index / kRdmaConcurrentSlotWords;
        const size_t word = index % kRdmaConcurrentSlotWords;
        const bool active = slot < operationCount;
        const bool notify = !IsGet && active && ((slot % operationsPerBlock) & 1U) != 0;
        const bool add = notify && config.qpNum > 1 && ((slot % operationsPerBlock) & 3U) == 3U;
        int32_t expected = -1;
        const bool receives = IsGet ? config.rankId == config.rootRank : config.rankId != config.rootRank;
        if (receives && active) {
            if (word >= 1 && word <= kRdmaConcurrentPayloadWords) {
                expected = RdmaInputValue<int32_t>(index, IsGet ? config.firstRankId + 1 : config.rootRank);
            } else if (notify && word == 6) {
                expected = static_cast<int32_t>(slot + (add ? 0 : 1));
            }
        }
        const bool eventRecord = config.rankId == config.rootRank && active && word >= 6;
        if (staging.output[index] != expected ||
            (!eventRecord && staging.input[index] != RdmaInputValue<int32_t>(index, config.rankId))) {
            std::cerr << "[RDMA] concurrent buffer mismatch rank=" << config.rankId << " slot=" << slot
                      << " word=" << word << " expected=" << expected << " received=" << staging.output[index]
                      << std::endl;
            return false;
        }
        if (eventRecord && word == 6) {
            uint64_t handle = 0;
            if (memcpy_s(&handle, sizeof(handle), staging.input + index, sizeof(handle)) != EOK) {
                return false;
            }
            const uint32_t queueIndex = static_cast<uint32_t>(handle >> pto::comm::rdma::kHandleRankShift);
            const uint32_t qp = static_cast<uint32_t>(slot / operationsPerBlock) / producersPerQp;
            const uint32_t end = static_cast<uint32_t>(handle);
            const uint32_t wqes = notify ? 2U : 1U;
            if (queueIndex != config.qpNum + qp || end < wqes) {
                std::cerr << "[RDMA] invalid concurrent event slot=" << slot << " handle=" << handle << std::endl;
                return false;
            }
            reservations[qp].emplace_back(end - wqes, end);
        }
    }
    for (uint32_t qp = 0; qp < config.qpNum; ++qp) {
        auto& queue = reservations[qp];
        std::sort(queue.begin(), queue.end());
        uint64_t end = 0;
        for (const auto& reservation : queue) {
            if (reservation.first != end) {
                std::cerr << "[RDMA] duplicate or missing reservation qp=" << qp << " at " << end << std::endl;
                return false;
            }
            end = reservation.second;
        }
        if (config.rankId == config.rootRank && end != expectedWqes) {
            std::cerr << "[RDMA] incomplete reservations qp=" << qp << " expected=" << expectedWqes
                      << " received=" << end << std::endl;
            return false;
        }
    }
    return true;
}

static RdmaTestResult RunPutAsyncRdmaMultiQpKernel(
    int rankId, int nRanks, int nDevices, int firstDeviceId, int firstRankId, uint32_t caseId)
{
    const auto caseStart = std::chrono::steady_clock::now();
    const RdmaCaseConfig config{
        rankId,
        nRanks,
        nDevices,
        firstDeviceId,
        firstRankId,
        firstRankId,
        caseId,
        0,
        64,
        3,
        RdmaCompletionMode::PUBLIC_EVENT_WAIT_TEST,
        1,
        2};
    RdmaTestContext context;
    const size_t communicationBytes = kRdmaTestDataOffset + 2U * 256U * sizeof(int32_t);
    const RdmaTestResult preparation = PrepareRdmaCase<int32_t, 256>("MULTI_QP", config, communicationBytes, context);
    if (preparation != RdmaTestResult::PASSED) {
        return preparation;
    }
    RdmaHostStaging<int32_t> staging;
    int32_t* sendBuffer = nullptr;
    int32_t* receiveBuffer = nullptr;
    if (!InitializeRdmaBuffers<false, int32_t, 256>(config, context, staging, sendBuffer, receiveBuffer)) {
        return AbortRdmaCase(config, context, staging);
    }
    CommMpiBarrier();
    const auto kernelStart = std::chrono::steady_clock::now();
    // clang-format off
    TPutAsyncRdmaMultiQpKernel<<<1, nullptr, context.stream>>>(
        reinterpret_cast<int32_t*>(context.devBuf), context.rankId,
        reinterpret_cast<uint8_t*>(context.WorkspaceAddr()));
    // clang-format on
    const int syncResult = aclrtSynchronizeStream(context.stream);
    const RdmaKernelResult kernelResult = CollectRdmaKernelResult(
        "MULTI_QP", config, context, syncResult, kernelStart, staging.output, 256, receiveBuffer);
    bool valid = VerifyPutResult<int32_t, 256>(config, context, staging, kernelResult);
    for (uint32_t qp = 0; qp < config.qpNum; ++qp) {
        pto::comm::rdma::test::BackendQueueSnapshot snapshot{};
        valid = context.ReadQueue(snapshot, qp) && valid;
        const uint64_t expected = context.rankId == 0 ? qp + 1U : 0U;
        valid = valid && snapshot.state.postedHead == expected && snapshot.state.completedHead == expected &&
                snapshot.state.error == 0;
    }
    valid = AllRanksReady(valid, nRanks, "independent QP progress");
    return FinishRdmaCase("MULTI_QP", config, context, staging, valid, caseStart);
}

template <bool IsGet>
static RdmaTestResult RunAsyncRdmaConcurrentKernel(
    int rankId, int nRanks, int nDevices, int firstDeviceId, int firstRankId, uint32_t caseId, uint32_t qpNum)
{
    if (qpNum == 0 || kRdmaConcurrentBlocks % qpNum != 0) {
        return RdmaTestResult::FAILED;
    }
    const auto caseStart = std::chrono::steady_clock::now();
    RdmaCaseConfig config{
        rankId,
        nRanks,
        nDevices,
        firstDeviceId,
        firstRankId,
        firstRankId,
        caseId,
        0,
        1,
        kRdmaConcurrentBlocks,
        RdmaCompletionMode::PUBLIC_EVENT_WAIT_TEST,
        kRdmaConcurrentBlocks,
        qpNum};
    const char* operation = IsGet ? "MULTI_AIV_GET" : "MULTI_AIV_PUT";
    RdmaTestContext context;
    const size_t communicationBytes = kRdmaTestDataOffset + 2U * kRdmaConcurrentCount * sizeof(int32_t);
    const RdmaTestResult preparation =
        PrepareRdmaCase<int32_t, kRdmaConcurrentCount>(operation, config, communicationBytes, context);
    if (preparation != RdmaTestResult::PASSED) {
        return preparation;
    }
    RdmaHostStaging<int32_t> staging;
    pto::comm::rdma::test::BackendQueueSnapshot snapshot{};
    bool planReady = true;
    uint32_t localDepth = 0;
    for (uint32_t qp = 0; qp < config.qpNum; ++qp) {
        planReady = context.ReadQueue(snapshot, qp) && planReady;
        planReady = planReady && snapshot.sqDepth > 0 && snapshot.cqDepth > 0;
        localDepth = std::max(localDepth, std::max(snapshot.sqDepth, snapshot.cqDepth));
    }
    uint32_t depths[2]{};
    planReady = (CommMpiAllgather(&localDepth, sizeof(localDepth), depths, sizeof(localDepth)) == 0) && planReady;
    const uint32_t producersPerQp = kRdmaConcurrentBlocks / config.qpNum;
    // Keep each operation's data and event distinct throughout the sustained burst.
    const uint64_t perBlock =
        std::max<uint64_t>(kRdmaConcurrentMinOperationsPerBlock, 2ULL * depths[0] / producersPerQp + 1U);
    planReady = planReady && depths[0] > 0 &&
                perBlock * kRdmaConcurrentBlocks * kRdmaConcurrentSlotWords <= kRdmaConcurrentCount;
    if (!AllRanksReady(planReady, nRanks, "concurrent ring depths and buffer capacity")) {
        std::cerr << "[RDMA] cannot read queue depths or cover them with the concurrent test buffer" << std::endl;
        return AbortRdmaCase(config, context, staging);
    }
    const int operationsPerBlock = static_cast<int>(perBlock);
    config.operationCount = operationsPerBlock * kRdmaConcurrentBlocks;
    const uint64_t expectedWqes = (perBlock + (!IsGet ? perBlock / 2U : 0)) * producersPerQp;
    int32_t* sendBuffer = nullptr;
    int32_t* receiveBuffer = nullptr;
    if (!InitializeRdmaBuffers<false, int32_t, kRdmaConcurrentCount>(
            config, context, staging, sendBuffer, receiveBuffer)) {
        return AbortRdmaCase(config, context, staging);
    }
    CommMpiBarrier();
    const auto kernelStart = std::chrono::steady_clock::now();
    // clang-format off
    AsyncRdmaConcurrentKernel<IsGet><<<kRdmaConcurrentBlocks, nullptr, context.stream>>>(
        reinterpret_cast<int32_t*>(context.devBuf), context.rankId, operationsPerBlock, config.qpNum, false,
        reinterpret_cast<uint8_t*>(context.WorkspaceAddr()));
    // clang-format on
    const int syncResult = aclrtSynchronizeStream(context.stream);
    const RdmaKernelResult kernelResult = CollectRdmaKernelResult(
        operation, config, context, syncResult, kernelStart, staging.output, kRdmaConcurrentCount, receiveBuffer);
    bool valid = kernelResult.copied && kernelResult.syncResult == 0 && kernelResult.deviceStatus == 0;
    // Start a second kernel only after every producer has drained. This makes
    // old-event checks occur after the full ring-wrap workload, regardless of skew.
    valid = AllRanksReady(valid, nRanks, "concurrent producers completed");
    if (valid) {
        const auto checkStart = std::chrono::steady_clock::now();
        // clang-format off
        AsyncRdmaConcurrentKernel<IsGet><<<kRdmaConcurrentBlocks, nullptr, context.stream>>>(
            reinterpret_cast<int32_t*>(context.devBuf), context.rankId, operationsPerBlock, config.qpNum, true,
            reinterpret_cast<uint8_t*>(context.WorkspaceAddr()));
        // clang-format on
        const int checkSync = aclrtSynchronizeStream(context.stream);
        const RdmaKernelResult checked = CollectRdmaKernelResult(
            "MULTI_AIV_RECHECK", config, context, checkSync, checkStart, staging.output, kRdmaConcurrentCount,
            receiveBuffer);
        valid = checked.copied && checked.syncResult == 0 && checked.deviceStatus == 0;
    }
    valid = (aclrtMemcpy(
                 staging.input, kRdmaConcurrentCount * sizeof(int32_t), sendBuffer,
                 kRdmaConcurrentCount * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) &&
            valid;
    const uint64_t target = context.rankId == 0 ? expectedWqes : 0U;
    valid = valid && VerifyConcurrentRdmaBuffers<IsGet>(config, staging, operationsPerBlock, expectedWqes);
    for (uint32_t qp = 0; qp < config.qpNum; ++qp) {
        valid = context.ReadQueue(snapshot, qp) && valid;
        const auto& state = snapshot.state;
        valid = valid && snapshot.Drained(target);
        std::cerr << "[RDMA] " << operation << " rank=" << context.rankId << " qp=" << qp << " SQ=" << snapshot.sqDepth
                  << " CQ=" << snapshot.cqDepth << " blocks/qp=" << producersPerQp
                  << " operations/block=" << operationsPerBlock << " expectedWqes=" << target;
        snapshot.Print(std::cerr);
        std::cerr << " sqLaps=" << (snapshot.sqDepth == 0 ? 0 : state.completedHead / snapshot.sqDepth)
                  << " cqLaps=" << (snapshot.cqDepth == 0 ? 0 : state.completedHead / snapshot.cqDepth)
                  << " valid=" << valid << std::endl;
    }
    valid = AllRanksReady(valid, nRanks, "concurrent payload, canaries, events, and queue progress");
    return FinishRdmaCase(operation, config, context, staging, valid, caseStart);
}

// ============================================================================

#endif // PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_CONCURRENT_HPP
