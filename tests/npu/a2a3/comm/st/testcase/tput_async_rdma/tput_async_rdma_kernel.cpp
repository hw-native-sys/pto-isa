/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "tput_async_rdma_kernel.h"
#include "rdma_test_transfer.hpp"
#include "rdma_test_concurrent.hpp"

static uint32_t gRdmaCaseSequence = 0;

#ifdef PTO_RDMA_GET_TEST
template <typename T, size_t count>
RdmaTestResult RunGetAsyncRdmaRootGetKernel(
    int rank_id, int n_ranks, int n_devices, int first_device_id, int first_rank_id, int root_rank, uint32_t caseId,
    int elemOffset, int elemCount, int operationCount, RdmaCompletionMode completionMode)
{
    return RunAsyncRdmaRootKernel<true, T, count>(
        rank_id, n_ranks, n_devices, first_device_id, first_rank_id, root_rank, caseId, elemOffset, elemCount,
        operationCount, completionMode);
}
#endif // PTO_RDMA_GET_TEST

// ============================================================================
// MPI-based multi-rank launch with explicit pass/fail/skip propagation.
// ============================================================================
struct RdmaLaunchPreparation {
    RdmaTestResult result;
    int mpiRank;
};

static bool ValidateRdmaLaunchConfiguration(int nRanks, int nDevices, int mpiRank, int mpiSize)
{
    const bool valid = nRanks > 0 && nDevices > 0 && mpiSize == nRanks;
    if (!valid && mpiRank == 0) {
        std::cerr << "[ERROR] invalid launch configuration: mpiSize=" << mpiSize << " nRanks=" << nRanks
                  << " nDevices=" << nDevices << std::endl;
    }
    return valid;
}

static int GetRdmaDeviceCount()
{
    static int cachedCount = -1;
    if (cachedCount >= 0) {
        return cachedCount;
    }
    constexpr int kAclRepeatInit = 100002;
    aclError aRet = aclInit(nullptr);
    if (aRet != ACL_SUCCESS && static_cast<int>(aRet) != kAclRepeatInit) {
        return 0;
    }
    uint32_t count = 0;
    aRet = aclrtGetDeviceCount(&count);
    if (aRet != ACL_SUCCESS) {
        return 0;
    }
    cachedCount = static_cast<int>(count);
    return cachedCount;
}

static RdmaTestResult CheckRdmaDeviceAvailability(int nRanks, int nDevices, int firstDeviceId, int mpiRank)
{
    const int deviceCount = GetRdmaDeviceCount();
    const int device = RankDeviceId(mpiRank, nDevices, firstDeviceId);
    if (!AllRanksReady(device >= 0, nRanks, "valid local device ID")) {
        return RdmaTestResult::FAILED;
    }
    const bool localDevicesReady = device < deviceCount;
    bool anyDeviceMissing = false;
    if (AllRanksReady(localDevicesReady, nRanks, "device availability", &anyDeviceMissing)) {
        return RdmaTestResult::PASSED;
    }
    if (mpiRank == 0) {
        std::cerr << "[SKIP] At least one rank cannot access its selected device" << std::endl;
    }
    return anyDeviceMissing ? RdmaTestResult::SKIPPED : RdmaTestResult::FAILED;
}

static bool InitializeAclForRdma(int nRanks)
{
    constexpr int kAclRepeatInit = 100002;
    const aclError aclRet = aclInit(nullptr);
    const bool aclReady = aclRet == ACL_SUCCESS || static_cast<int>(aclRet) == kAclRepeatInit;
    if (!aclReady) {
        std::cerr << "[ERROR] aclInit failed: " << static_cast<int>(aclRet) << std::endl;
    }
    return AllRanksReady(aclReady, nRanks, "ACL initialization");
}

static RdmaLaunchPreparation PrepareRdmaLaunch(int nRanks, int nDevices, int firstDeviceId)
{
    const int mpiRank = CommMpiRank();
    if (!ValidateRdmaLaunchConfiguration(nRanks, nDevices, mpiRank, CommMpiSize())) {
        return {RdmaTestResult::FAILED, mpiRank};
    }
    const auto preflight = AgreeOnRdmaPreflight(nRanks);
    if (preflight != pto::comm::rdma::WorkspaceInitResult::READY) {
        const RdmaTestResult result = preflight == pto::comm::rdma::WorkspaceInitResult::DISABLED ?
                                          RdmaTestResult::SKIPPED :
                                          RdmaTestResult::FAILED;
        return {result, mpiRank};
    }
    const RdmaTestResult deviceResult = CheckRdmaDeviceAvailability(nRanks, nDevices, firstDeviceId, mpiRank);
    if (deviceResult != RdmaTestResult::PASSED) {
        return {deviceResult, mpiRank};
    }
    return {InitializeAclForRdma(nRanks) ? RdmaTestResult::PASSED : RdmaTestResult::FAILED, mpiRank};
}

RdmaTestResult RunRdmaPeerMrRetry()
{
    constexpr int ranks = 2;
    const auto launch = PrepareRdmaLaunch(ranks, ranks, 0);
    if (launch.result != RdmaTestResult::PASSED) {
        return launch.result;
    }
    return RunAsyncRdmaRootKernel<false, uint8_t, 64>(
        launch.mpiRank, ranks, ranks, 0, 0, 0, ++gRdmaCaseSequence, 0, 64, 1,
        RdmaCompletionMode::PUBLIC_EVENT_WAIT_TEST, 1, true);
}

template <typename T, size_t count>
RdmaTestResult RunPutAsyncRdmaRootPut(int n_ranks, int n_devices, int first_rank_id, int first_device_id)
{
    return RunPutAsyncRdmaRootPutPlan<T, count>(
        n_ranks, n_devices, first_rank_id, first_device_id, 0, static_cast<int>(count), 1,
        RdmaCompletionMode::STATUS_WAIT_EACH);
}

template <bool IsGet, typename T, size_t count>
static RdmaTestResult RunAsyncRdmaPlan(
    int n_ranks, int n_devices, int first_rank_id, int first_device_id, int elem_offset, int elem_count,
    int operation_count, RdmaCompletionMode completion_mode, int block_count = 1)
{
    const RdmaLaunchPreparation preparation = PrepareRdmaLaunch(n_ranks, n_devices, first_device_id);
    if (preparation.result != RdmaTestResult::PASSED) {
        return preparation.result;
    }
    const int rankId = first_rank_id + preparation.mpiRank;
    const int rootRank = first_rank_id;
    const uint32_t caseId = ++gRdmaCaseSequence;
    if constexpr (IsGet) {
#ifdef PTO_RDMA_GET_TEST
        return RunGetAsyncRdmaRootGetKernel<T, count>(
            rankId, n_ranks, n_devices, first_device_id, first_rank_id, rootRank, caseId, elem_offset, elem_count,
            operation_count, completion_mode);
#endif
    } else {
        return RunPutAsyncRdmaRootPutKernel<T, count>(
            rankId, n_ranks, n_devices, first_device_id, first_rank_id, rootRank, caseId, elem_offset, elem_count,
            operation_count, completion_mode, block_count);
    }
    return RdmaTestResult::FAILED;
}

static RdmaTestResult RunPutAsyncNotifyRdma(
    int n_ranks, int n_devices, int first_rank_id, int first_device_id, pto::comm::NotifyOp notifyOp,
    int32_t signalValue, int operationCount, int blockCount)
{
    const RdmaLaunchPreparation preparation = PrepareRdmaLaunch(n_ranks, n_devices, first_device_id);
    if (preparation.result != RdmaTestResult::PASSED) {
        return preparation.result;
    }
    const int rankId = first_rank_id + preparation.mpiRank;
    const int rootRank = first_rank_id;
    const uint32_t caseId = ++gRdmaCaseSequence;
    return RunPutAsyncNotifyRdmaKernel(
        rankId, n_ranks, n_devices, first_device_id, first_rank_id, rootRank, caseId, notifyOp, signalValue,
        operationCount, blockCount);
}

RdmaTestResult RunPutAsyncNotifyRdmaSet(int n_ranks, int n_devices, int first_rank_id, int first_device_id)
{
    return RunPutAsyncNotifyRdma(
        n_ranks, n_devices, first_rank_id, first_device_id, pto::comm::NotifyOp::Set, 37, 1, 1);
}

RdmaTestResult RunPutAsyncNotifyRdmaAdd(
    int n_ranks, int n_devices, int first_rank_id, int first_device_id, int32_t signalValue, int operationCount,
    int blockCount)
{
    return RunPutAsyncNotifyRdma(
        n_ranks, n_devices, first_rank_id, first_device_id, pto::comm::NotifyOp::AtomicAdd, signalValue, operationCount,
        blockCount);
}

RdmaTestResult RunPutAsyncRdmaMultiQp(int n_ranks, int n_devices, int first_rank_id, int first_device_id)
{
    const RdmaLaunchPreparation preparation = PrepareRdmaLaunch(n_ranks, n_devices, first_device_id);
    if (preparation.result != RdmaTestResult::PASSED) {
        return preparation.result;
    }
    if (n_ranks != 2) {
        return RdmaTestResult::FAILED;
    }
    return RunPutAsyncRdmaMultiQpKernel(
        first_rank_id + preparation.mpiRank, n_ranks, n_devices, first_device_id, first_rank_id, ++gRdmaCaseSequence);
}

template <bool IsGet>
static RdmaTestResult RunAsyncRdmaConcurrent(
    int n_ranks, int n_devices, int first_rank_id, int first_device_id, uint32_t qpNum)
{
    const RdmaLaunchPreparation preparation = PrepareRdmaLaunch(n_ranks, n_devices, first_device_id);
    if (preparation.result != RdmaTestResult::PASSED) {
        return preparation.result;
    }
    if (n_ranks != 2) {
        return RdmaTestResult::FAILED;
    }
    return RunAsyncRdmaConcurrentKernel<IsGet>(
        first_rank_id + preparation.mpiRank, n_ranks, n_devices, first_device_id, first_rank_id, ++gRdmaCaseSequence,
        qpNum);
}

RdmaTestResult RunPutAsyncRdmaConcurrent(
    int n_ranks, int n_devices, int first_rank_id, int first_device_id, uint32_t qpNum)
{
    return RunAsyncRdmaConcurrent<false>(n_ranks, n_devices, first_rank_id, first_device_id, qpNum);
}

#ifdef PTO_RDMA_GET_TEST
RdmaTestResult RunGetAsyncRdmaConcurrent(
    int n_ranks, int n_devices, int first_rank_id, int first_device_id, uint32_t qpNum)
{
    return RunAsyncRdmaConcurrent<true>(n_ranks, n_devices, first_rank_id, first_device_id, qpNum);
}
#endif

template <typename T, size_t count>
RdmaTestResult RunPutAsyncRdmaRootPutPlan(
    int n_ranks, int n_devices, int first_rank_id, int first_device_id, int elem_offset, int elem_count,
    int operation_count, RdmaCompletionMode completion_mode, int block_count)
{
    return RunAsyncRdmaPlan<false, T, count>(
        n_ranks, n_devices, first_rank_id, first_device_id, elem_offset, elem_count, operation_count, completion_mode,
        block_count);
}

#ifdef PTO_RDMA_GET_TEST
template <typename T, size_t count>
RdmaTestResult RunGetAsyncRdmaRootGetPlan(
    int n_ranks, int n_devices, int first_rank_id, int first_device_id, int elem_offset, int elem_count,
    int operation_count, RdmaCompletionMode completion_mode)
{
    return RunAsyncRdmaPlan<true, T, count>(
        n_ranks, n_devices, first_rank_id, first_device_id, elem_offset, elem_count, operation_count, completion_mode);
}
#endif // PTO_RDMA_GET_TEST

// Explicit instantiations
template RdmaTestResult RunPutAsyncRdmaRootPut<float, 256>(int, int, int, int);
template RdmaTestResult RunPutAsyncRdmaRootPut<int32_t, 4096>(int, int, int, int);
template RdmaTestResult RunPutAsyncRdmaRootPut<uint8_t, 512>(int, int, int, int);
template RdmaTestResult RunPutAsyncRdmaRootPut<uint8_t, 64>(int, int, int, int);
template RdmaTestResult RunPutAsyncRdmaRootPut<float, 64>(int, int, int, int);
template RdmaTestResult RunPutAsyncRdmaRootPut<float, 524288>(int, int, int, int);

template RdmaTestResult RunPutAsyncRdmaRootPutPlan<float, 256>(
    int, int, int, int, int, int, int, RdmaCompletionMode, int);
template RdmaTestResult RunPutAsyncRdmaRootPutPlan<int32_t, 4096>(
    int, int, int, int, int, int, int, RdmaCompletionMode, int);
template RdmaTestResult RunPutAsyncRdmaRootPutPlan<uint8_t, 512>(
    int, int, int, int, int, int, int, RdmaCompletionMode, int);
template RdmaTestResult RunPutAsyncRdmaRootPutPlan<uint8_t, 64>(
    int, int, int, int, int, int, int, RdmaCompletionMode, int);
template RdmaTestResult RunPutAsyncRdmaRootPutPlan<float, 64>(
    int, int, int, int, int, int, int, RdmaCompletionMode, int);
template RdmaTestResult RunPutAsyncRdmaRootPutPlan<float, 524288>(
    int, int, int, int, int, int, int, RdmaCompletionMode, int);

#ifdef PTO_RDMA_GET_TEST
template RdmaTestResult RunGetAsyncRdmaRootGetPlan<float, 256>(int, int, int, int, int, int, int, RdmaCompletionMode);
template RdmaTestResult RunGetAsyncRdmaRootGetPlan<int32_t, 4096>(
    int, int, int, int, int, int, int, RdmaCompletionMode);
template RdmaTestResult RunGetAsyncRdmaRootGetPlan<uint8_t, 512>(int, int, int, int, int, int, int, RdmaCompletionMode);
template RdmaTestResult RunGetAsyncRdmaRootGetPlan<uint8_t, 64>(int, int, int, int, int, int, int, RdmaCompletionMode);
template RdmaTestResult RunGetAsyncRdmaRootGetPlan<float, 64>(int, int, int, int, int, int, int, RdmaCompletionMode);
template RdmaTestResult RunGetAsyncRdmaRootGetPlan<float, 524288>(
    int, int, int, int, int, int, int, RdmaCompletionMode);
#endif // PTO_RDMA_GET_TEST
