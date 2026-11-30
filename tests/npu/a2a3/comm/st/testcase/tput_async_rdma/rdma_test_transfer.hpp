/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_TRANSFER_HPP
#define PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_TRANSFER_HPP

#include <limits>

#include "rdma_test_context.hpp"
#include "rdma_test_kernels.hpp"

template <typename T>
struct RdmaHostStaging {
    T* input{nullptr};
    T* output{nullptr};

    bool Allocate(size_t inputElements, size_t outputElements, int nRanks)
    {
        const bool validSize = inputElements > 0 && outputElements > 0 &&
                               inputElements <= std::numeric_limits<size_t>::max() / sizeof(T) &&
                               outputElements <= std::numeric_limits<size_t>::max() / sizeof(T);
        bool localOk = validSize &&
                       aclrtMallocHost(reinterpret_cast<void**>(&input), inputElements * sizeof(T)) == ACL_SUCCESS &&
                       input != nullptr;
        localOk = (validSize &&
                   aclrtMallocHost(reinterpret_cast<void**>(&output), outputElements * sizeof(T)) == ACL_SUCCESS &&
                   output != nullptr) &&
                  localOk;
        if (!localOk) {
            std::cerr << "[ERROR] aclrtMallocHost failed!" << std::endl;
        }
        if (AllRanksReady(localOk, nRanks, "host staging allocation")) {
            return true;
        }
        ReleaseLocal();
        return false;
    }

    void ReleaseLocal()
    {
        if (input != nullptr) {
            (void)aclrtFreeHost(input);
            input = nullptr;
        }
        if (output != nullptr) {
            (void)aclrtFreeHost(output);
            output = nullptr;
        }
    }

    bool Release(int nRanks)
    {
        bool localOk = true;
        if (input != nullptr) {
            localOk = aclrtFreeHost(input) == ACL_SUCCESS;
            input = nullptr;
        }
        if (output != nullptr) {
            localOk = (aclrtFreeHost(output) == ACL_SUCCESS) && localOk;
            output = nullptr;
        }
        return AllRanksReady(localOk, nRanks, "host staging release");
    }
};

struct RdmaKernelResult {
    int syncResult;
    uint32_t deviceStatus;
    bool copied;
};

template <typename T, size_t count>
static RdmaTestResult PrepareRdmaCase(
    const char* operation, const RdmaCaseConfig& config, size_t communicationBytes, RdmaTestContext& context)
{
    CommMpiBarrier();
    RdmaTrace(
        config.caseId, config.rankId, "CASE begin op=", operation, " elemSize=", sizeof(T), " count=", count,
        " bytes=", count * sizeof(T), " offset=", config.elemOffset, " elemsPerOp=", config.elemCount,
        " operations=", config.operationCount, " blocks=", config.blockCount,
        " completion=", RdmaCompletionModeName(config.completionMode));
    const bool localPlanValid =
        config.elemOffset >= 0 && config.elemCount > 0 && config.operationCount > 0 && config.blockCount > 0 &&
        config.blockCount <= kRdmaTestMaxBlocks && config.operationCount % config.blockCount == 0 &&
        static_cast<int64_t>(config.elemOffset) + static_cast<int64_t>(config.elemCount) * config.operationCount <=
            static_cast<int64_t>(count);
    const std::string validationStage = std::string(operation) + " transfer plan validation";
    if (!AllRanksReady(localPlanValid, config.nRanks, validationStage.c_str())) {
        return RdmaTestResult::FAILED;
    }

    const auto setupStart = std::chrono::steady_clock::now();
    const bool ready = context.Setup(
        config.caseId, config.rankId - config.firstRankId, config.nRanks, config.nDevices, config.firstDeviceId,
        communicationBytes, config.qpNum, config.retryPeerMr);
    RdmaTrace(config.caseId, config.rankId, "CASE setup ready=", ready, " elapsed_us=", RdmaElapsedUs(setupStart));
    if (ready) {
        return RdmaTestResult::PASSED;
    }
    context.Cleanup();
    return RdmaTestResult::FAILED;
}

template <bool IsGet, typename T, size_t count>
static bool InitializeRdmaBuffers(
    const RdmaCaseConfig& config, RdmaTestContext& context, RdmaHostStaging<T>& staging, T*& sendBuffer, T*& recvBuffer)
{
    const size_t outputElements = IsGet ? static_cast<size_t>(config.nRanks) * count : count;
    if (!staging.Allocate(count, outputElements, config.nRanks)) {
        return false;
    }
    for (size_t index = 0; index < count; ++index) {
        staging.input[index] = RdmaInputValue<T>(index, config.rankId);
    }
    for (size_t index = 0; index < outputElements; ++index) {
        staging.output[index] = RdmaSentinelValue<T>(index % count);
    }

    sendBuffer = reinterpret_cast<T*>(static_cast<uint8_t*>(context.devBuf) + kRdmaTestDataOffset);
    recvBuffer = sendBuffer + count;
    bool localOk =
        aclrtMemcpy(sendBuffer, count * sizeof(T), staging.input, count * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE) ==
        ACL_SUCCESS;
    localOk = (aclrtMemcpy(
                   recvBuffer, outputElements * sizeof(T), staging.output, outputElements * sizeof(T),
                   ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
              localOk;
    const uint32_t notExecuted = UINT32_MAX;
    for (int block = 0; block < config.blockCount; ++block) {
        localOk = (aclrtMemcpy(
                       static_cast<uint8_t*>(context.devBuf) + block * kRdmaTestStatusStride, sizeof(notExecuted),
                       &notExecuted, sizeof(notExecuted), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
                  localOk;
    }
    const char* stage = IsGet ? "GET input initialization" : "PUT input initialization";
    return AllRanksReady(localOk, config.nRanks, stage);
}

template <typename T>
static RdmaKernelResult CollectRdmaKernelResult(
    const char* operation, const RdmaCaseConfig& config, RdmaTestContext& context, int syncResult,
    const std::chrono::steady_clock::time_point& kernelStart, T* output, size_t outputElements, T* deviceOutput)
{
    CommMpiBarrier();
    RdmaTrace(
        config.caseId, config.rankId, "CASE ", operation, " kernel synchronized syncRet=", syncResult,
        " elapsed_us=", RdmaElapsedUs(kernelStart));
    uint32_t deviceStatus = 0;
    bool copied = true;
    for (int block = 0; block < config.blockCount; ++block) {
        uint32_t blockStatus = UINT32_MAX;
        copied = (aclrtMemcpy(
                      &blockStatus, sizeof(blockStatus),
                      static_cast<uint8_t*>(context.devBuf) + block * kRdmaTestStatusStride, sizeof(blockStatus),
                      ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) &&
                 copied;
        PrintRdmaDeviceStatus(operation, config.rankId, context.deviceId, syncResult, blockStatus, block);
        if (deviceStatus == 0) {
            deviceStatus = blockStatus;
        }
    }
    copied = (aclrtMemcpy(
                  output, outputElements * sizeof(T), deviceOutput, outputElements * sizeof(T),
                  ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) &&
             copied;
    return {syncResult, deviceStatus, copied};
}

template <typename T, size_t count>
static RdmaKernelResult LaunchPutRdmaKernel(
    const RdmaCaseConfig& config, RdmaTestContext& context, T* output, T* deviceOutput)
{
    CommMpiBarrier();
    const auto kernelStart = std::chrono::steady_clock::now();
    // clang-format off
    TPutAsyncRdmaKernelImpl<T, count><<<config.blockCount, nullptr, context.stream>>>(
        reinterpret_cast<T*>(context.devBuf), config.nRanks, config.rankId, config.firstRankId, config.rootRank,
        config.elemOffset, config.elemCount, config.operationCount, config.completionMode,
        reinterpret_cast<uint8_t*>(context.WorkspaceAddr()), 0);
    // clang-format on
    const int syncResult = aclrtSynchronizeStream(context.stream);
    return CollectRdmaKernelResult("PUT", config, context, syncResult, kernelStart, output, count, deviceOutput);
}

#ifdef PTO_RDMA_GET_TEST
template <typename T, size_t count>
static RdmaKernelResult LaunchGetRdmaKernel(
    const RdmaCaseConfig& config, RdmaTestContext& context, T* output, size_t outputElements, T* deviceOutput)
{
    CommMpiBarrier();
    const auto kernelStart = std::chrono::steady_clock::now();
    // clang-format off
    TGetAsyncRdmaKernelImpl<T, count><<<1, nullptr, context.stream>>>(
        reinterpret_cast<T*>(context.devBuf), config.nRanks, config.rankId, config.firstRankId, config.rootRank,
        config.elemOffset, config.elemCount, config.operationCount, config.completionMode,
        reinterpret_cast<uint8_t*>(context.WorkspaceAddr()), 0);
    // clang-format on
    const int syncResult = aclrtSynchronizeStream(context.stream);
    return CollectRdmaKernelResult(
        "GET", config, context, syncResult, kernelStart, output, outputElements, deviceOutput);
}
#endif

template <typename T, size_t count>
static bool VerifyPutResult(
    const RdmaCaseConfig& config, const RdmaTestContext& context, const RdmaHostStaging<T>& staging,
    const RdmaKernelResult& kernelResult)
{
    bool valid = kernelResult.copied && kernelResult.syncResult == 0 && kernelResult.deviceStatus == 0;
    const size_t writeBegin = static_cast<size_t>(config.elemOffset);
    const size_t writeEnd = writeBegin + static_cast<size_t>(config.elemCount) * config.operationCount;
    for (size_t index = 0; index < count && valid; ++index) {
        const bool shouldReceive = config.rankId != config.rootRank && index >= writeBegin && index < writeEnd;
        const T expected = shouldReceive ? RdmaInputValue<T>(index, config.rootRank) : RdmaSentinelValue<T>(index);
        if (staging.output[index] != expected) {
            std::cerr << "PUT Rank " << config.rankId << " Device " << context.deviceId << " SyncRet "
                      << kernelResult.syncResult << " Index " << index << " Expected: " << static_cast<float>(expected)
                      << " Actual: " << static_cast<float>(staging.output[index]) << std::endl;
            valid = false;
        }
    }
    return AllRanksReady(valid, config.nRanks, "PUT result verification");
}

#ifdef PTO_RDMA_GET_TEST
template <typename T, size_t count>
static bool VerifyGetResult(
    const RdmaCaseConfig& config, const RdmaTestContext& context, const RdmaHostStaging<T>& staging,
    const RdmaKernelResult& kernelResult)
{
    bool valid = kernelResult.copied && kernelResult.syncResult == 0 && kernelResult.deviceStatus == 0;
    const size_t readBegin = static_cast<size_t>(config.elemOffset);
    const size_t readEnd = readBegin + static_cast<size_t>(config.elemCount) * config.operationCount;
    const int rootPeer = config.rootRank - config.firstRankId;
    for (int sourcePeer = 0; sourcePeer < config.nRanks && valid; ++sourcePeer) {
        for (size_t index = 0; index < count; ++index) {
            const bool shouldReceive =
                config.rankId == config.rootRank && sourcePeer != rootPeer && index >= readBegin && index < readEnd;
            const T expected =
                shouldReceive ? RdmaInputValue<T>(index, config.firstRankId + sourcePeer) : RdmaSentinelValue<T>(index);
            const T value = staging.output[static_cast<size_t>(sourcePeer) * count + index];
            if (value != expected) {
                std::cerr << "GET Rank " << config.rankId << " Device " << context.deviceId << " SourcePeer "
                          << sourcePeer << " Index " << index << " Expected: " << static_cast<float>(expected)
                          << " Actual: " << static_cast<float>(value) << std::endl;
                valid = false;
                break;
            }
        }
    }
    return AllRanksReady(valid, config.nRanks, "GET result verification");
}
#endif

template <typename T>
static RdmaTestResult FinishRdmaCase(
    const char* operation, const RdmaCaseConfig& config, RdmaTestContext& context, RdmaHostStaging<T>& staging,
    bool dataValid, const std::chrono::steady_clock::time_point& caseStart)
{
    dataValid = staging.Release(config.nRanks) && dataValid;
    const auto cleanupStart = std::chrono::steady_clock::now();
    const bool cleanupOk = context.Cleanup();
    RdmaTrace(
        config.caseId, config.rankId, "CASE end op=", operation, " dataOk=", dataValid, " cleanupOk=", cleanupOk,
        " cleanup_us=", RdmaElapsedUs(cleanupStart), " total_us=", RdmaElapsedUs(caseStart));
    return dataValid && cleanupOk ? RdmaTestResult::PASSED : RdmaTestResult::FAILED;
}

template <typename T>
static RdmaTestResult AbortRdmaCase(const RdmaCaseConfig& config, RdmaTestContext& context, RdmaHostStaging<T>& staging)
{
    // Initialization failures used to free local host staging directly before
    // the collectively ordered context cleanup. Preserve that sequence here.
    staging.ReleaseLocal();
    (void)context.Cleanup();
    return RdmaTestResult::FAILED;
}

template <bool IsGet, typename T, size_t count>
static RdmaTestResult RunAsyncRdmaRootKernel(
    int rank_id, int n_ranks, int n_devices, int first_device_id, int first_rank_id, int root_rank, uint32_t caseId,
    int elemOffset, int elemCount, int operationCount, RdmaCompletionMode completionMode, int blockCount = 1,
    bool retryPeerMr = false)
{
    const auto caseStart = std::chrono::steady_clock::now();
    const char* operation = IsGet ? "GET" : "PUT";
    const RdmaCaseConfig config{rank_id,        n_ranks,    n_devices,  first_device_id, first_rank_id,
                                root_rank,      caseId,     elemOffset, elemCount,       operationCount,
                                completionMode, blockCount, 1,          retryPeerMr};
    const size_t recvElements = IsGet ? static_cast<size_t>(n_ranks) * count : count;
    const size_t commBytesNeeded = kRdmaTestDataOffset + (recvElements + count) * sizeof(T);
    RdmaTestContext context;
    const RdmaTestResult preparation = PrepareRdmaCase<T, count>(operation, config, commBytesNeeded, context);
    if (preparation != RdmaTestResult::PASSED) {
        return preparation;
    }
    RdmaHostStaging<T> staging;
    T* sendBuffer = nullptr;
    T* recvBuffer = nullptr;
    if (!InitializeRdmaBuffers<IsGet, T, count>(config, context, staging, sendBuffer, recvBuffer)) {
        return AbortRdmaCase(config, context, staging);
    }
    if constexpr (IsGet) {
#ifdef PTO_RDMA_GET_TEST
        const RdmaKernelResult kernelResult =
            LaunchGetRdmaKernel<T, count>(config, context, staging.output, recvElements, recvBuffer);
        const bool dataValid = VerifyGetResult<T, count>(config, context, staging, kernelResult);
        return FinishRdmaCase(operation, config, context, staging, dataValid, caseStart);
#endif
    } else {
        const RdmaKernelResult kernelResult =
            LaunchPutRdmaKernel<T, count>(config, context, staging.output, recvBuffer);
        const bool dataValid = VerifyPutResult<T, count>(config, context, staging, kernelResult);
        return FinishRdmaCase(operation, config, context, staging, dataValid, caseStart);
    }
    return AbortRdmaCase(config, context, staging);
}

template <typename T, size_t count>
RdmaTestResult RunPutAsyncRdmaRootPutKernel(
    int rank_id, int n_ranks, int n_devices, int first_device_id, int first_rank_id, int root_rank, uint32_t caseId,
    int elemOffset, int elemCount, int operationCount, RdmaCompletionMode completionMode, int blockCount)
{
    return RunAsyncRdmaRootKernel<false, T, count>(
        rank_id, n_ranks, n_devices, first_device_id, first_rank_id, root_rank, caseId, elemOffset, elemCount,
        operationCount, completionMode, blockCount);
}

static RdmaTestResult RunPutAsyncNotifyRdmaKernel(
    int rankId, int nRanks, int nDevices, int firstDeviceId, int firstRankId, int rootRank, uint32_t caseId,
    pto::comm::NotifyOp notifyOp, int32_t signalValue, int operationCount, int blockCount)
{
    constexpr size_t kCount = 256U;
    if (operationCount <= 0 || kCount % static_cast<size_t>(operationCount) != 0) {
        return RdmaTestResult::FAILED;
    }
    const auto caseStart = std::chrono::steady_clock::now();
    const RdmaCaseConfig config{
        rankId,
        nRanks,
        nDevices,
        firstDeviceId,
        firstRankId,
        rootRank,
        caseId,
        0,
        static_cast<int>(kCount) / operationCount,
        operationCount,
        RdmaCompletionMode::PUBLIC_EVENT_WAIT_TEST,
        blockCount};
    const size_t communicationBytes = kRdmaTestDataOffset + 2U * kCount * sizeof(int32_t);
    RdmaTestContext context;
    const RdmaTestResult preparation =
        PrepareRdmaCase<int32_t, kCount>("PUT_NOTIFY", config, communicationBytes, context);
    if (preparation != RdmaTestResult::PASSED) {
        return preparation;
    }

    RdmaHostStaging<int32_t> staging;
    int32_t* sendBuffer = nullptr;
    int32_t* receiveBuffer = nullptr;
    if (!InitializeRdmaBuffers<false, int32_t, kCount>(config, context, staging, sendBuffer, receiveBuffer)) {
        return AbortRdmaCase(config, context, staging);
    }

    auto* base = static_cast<uint8_t*>(context.devBuf);
    const int32_t initialSignal = notifyOp == pto::comm::NotifyOp::Set ? 0 : 19;
    const int32_t targetSignal =
        notifyOp == pto::comm::NotifyOp::Set ? signalValue : initialSignal + signalValue * operationCount;
    bool headerReady =
        aclrtMemcpy(
            base + kRdmaNotifySignalOffset, sizeof(initialSignal), &initialSignal, sizeof(initialSignal),
            ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
        aclrtMemcpy(
            base + kRdmaNotifyCanaryBeforeOffset, sizeof(kRdmaNotifyCanaryBefore), &kRdmaNotifyCanaryBefore,
            sizeof(kRdmaNotifyCanaryBefore), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
        aclrtMemcpy(
            base + kRdmaNotifyCanaryAfterOffset, sizeof(kRdmaNotifyCanaryAfter), &kRdmaNotifyCanaryAfter,
            sizeof(kRdmaNotifyCanaryAfter), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    if (!AllRanksReady(headerReady, nRanks, "RDMA notify header initialization")) {
        return AbortRdmaCase(config, context, staging);
    }

    CommMpiBarrier();
    const auto kernelStart = std::chrono::steady_clock::now();
    // clang-format off
    TPutAsyncNotifyRdmaKernelImpl<kCount><<<blockCount, nullptr, context.stream>>>(
        reinterpret_cast<int32_t*>(context.devBuf), rankId, firstRankId, rootRank,
        reinterpret_cast<uint8_t*>(context.WorkspaceAddr()), 0U,
        notifyOp, signalValue, targetSignal, operationCount);
    // clang-format on
    const int synchronizeResult = aclrtSynchronizeStream(context.stream);
    const RdmaKernelResult kernelResult = CollectRdmaKernelResult(
        "PUT_NOTIFY", config, context, synchronizeResult, kernelStart, staging.output, kCount, receiveBuffer);
    bool dataValid = VerifyPutResult<int32_t, kCount>(config, context, staging, kernelResult);

    int32_t signal = 0;
    int32_t canaryBefore = 0;
    int32_t canaryAfter = 0;
    bool notifyValid = aclrtMemcpy(
                           &signal, sizeof(signal), base + kRdmaNotifySignalOffset, sizeof(signal),
                           ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
                       aclrtMemcpy(
                           &canaryBefore, sizeof(canaryBefore), base + kRdmaNotifyCanaryBeforeOffset,
                           sizeof(canaryBefore), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
                       aclrtMemcpy(
                           &canaryAfter, sizeof(canaryAfter), base + kRdmaNotifyCanaryAfterOffset, sizeof(canaryAfter),
                           ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    const int32_t expectedSignal = rankId == rootRank ? initialSignal : targetSignal;
    notifyValid = notifyValid && signal == expectedSignal && canaryBefore == kRdmaNotifyCanaryBefore &&
                  canaryAfter == kRdmaNotifyCanaryAfter;
    if (!notifyValid) {
        std::cerr << "RDMA notify Rank " << rankId << " Device " << context.deviceId << " Signal " << signal
                  << " Expected " << expectedSignal << " CanaryBefore " << canaryBefore << " CanaryAfter "
                  << canaryAfter << std::endl;
    }
    dataValid = AllRanksReady(notifyValid, nRanks, "RDMA notify signal verification") && dataValid;
    return FinishRdmaCase("PUT_NOTIFY", config, context, staging, dataValid, caseStart);
}

#endif // PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_TRANSFER_HPP
