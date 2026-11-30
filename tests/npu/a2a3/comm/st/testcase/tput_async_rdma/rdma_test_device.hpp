/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_DEVICE_HPP
#define PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_DEVICE_HPP

#include <cstddef>
#include <cstdint>
#include <pto/pto-inst.hpp>

#include "tput_async_rdma_kernel.h"
#include "pto/comm/async/rdma/rdma_async_intrin.hpp"
#include "backends/rdma_test_backend.hpp"

// ============================================================================
// TPUT_ASYNC via RDMA.
//
// Data plane is a true one-sided remote write posted from AIV: root rank writes
// its send buffer into every peer's recv buffer. The symmetric communication
// buffer layout matches the URMA test:
//   [per-block status][notify cache line][sendBuf: count x T][recvBuf: count x T]
// The remote target VA is computed from the peer's registered MR base VA
// (PeerMrBaseAddr) plus the recv-region offset.
// ============================================================================

constexpr uint32_t kRdmaPublicEventWaitError = 0x30000;
constexpr uint32_t kRdmaPublicEventTestError = 0x30001;
constexpr size_t kRdmaTestStatusStride = 64;
constexpr int kRdmaTestMaxBlocks = 16;
constexpr size_t kRdmaNotifyCanaryBeforeOffset = kRdmaTestMaxBlocks * kRdmaTestStatusStride;
constexpr size_t kRdmaNotifySignalOffset = kRdmaNotifyCanaryBeforeOffset + sizeof(int32_t);
constexpr size_t kRdmaNotifyCanaryAfterOffset = kRdmaNotifySignalOffset + sizeof(int32_t);
constexpr size_t kRdmaTestDataOffset = kRdmaNotifyCanaryBeforeOffset + kRdmaTestStatusStride;
constexpr int32_t kRdmaNotifyCanaryBefore = 0x13572468;
constexpr int32_t kRdmaNotifyCanaryAfter = 0x24681357;
constexpr uint32_t kRdmaNotifyPollLimit = 10000000U;
constexpr int kRdmaConcurrentBlocks = 16;
constexpr int kRdmaConcurrentSlotWords = 8;
constexpr int kRdmaConcurrentPayloadWords = 4;
constexpr uint64_t kRdmaConcurrentMinOperationsPerBlock = 64U * 1024U + 1U;
constexpr size_t kRdmaConcurrentCount =
    kRdmaConcurrentBlocks * (kRdmaConcurrentMinOperationsPerBlock + 1U) * kRdmaConcurrentSlotWords;
using RdmaTestShape = pto::Shape<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC>;
using RdmaTestStride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC>;
using RdmaScratchTile = pto::Tile<pto::TileType::Vec, uint8_t, 1, pto::comm::rdma::kRdmaScratchBytes>;

template <typename T>
using RdmaTestGlobal = pto::GlobalTensor<T, RdmaTestShape, RdmaTestStride, pto::Layout::ND>;

constexpr uint32_t kTestScratchOffset = 0x100;

template <class T>
AICORE inline void StoreTestResult(T value, __gm__ T* dst)
{
    // On 2201, st_dev cannot write every offset of an ordinary GM cache line.
    // Copy exactly one field so adjacent producers can publish their events independently.
    auto* src = reinterpret_cast<__ubuf__ T*>(0x80);
    *src = value;
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, sizeof(T), 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

AICORE inline uint32_t CompleteRdmaEvent(
    pto::comm::AsyncEvent& event, pto::comm::AsyncSession& session, RdmaCompletionMode completionMode)
{
    if (completionMode != RdmaCompletionMode::PUBLIC_EVENT_WAIT_TEST) {
        return pto::comm::rdma::WaitEventStatus(event.handle, session);
    }

    // The first Test may legitimately be false. Wait must complete the event,
    // and Test must then observe the already-consumed target index as complete.
    (void)event.Test(session);
    if (!event.Wait(session)) {
        return kRdmaPublicEventWaitError;
    }
    return event.Test(session) ? 0 : kRdmaPublicEventTestError;
}

AICORE inline uint32_t CompleteRdmaOperation(
    pto::comm::AsyncEvent& event, pto::comm::AsyncSession& session, RdmaCompletionMode completionMode)
{
    return completionMode == RdmaCompletionMode::STATUS_WAIT_EACH ? CompleteRdmaEvent(event, session, completionMode) :
                                                                    0;
}

AICORE inline uint32_t CompleteRdmaPeer(
    pto::comm::AsyncEvent& lastEvent, pto::comm::AsyncSession& session, RdmaCompletionMode completionMode,
    uint32_t currentStatus)
{
    if (currentStatus != 0 || completionMode == RdmaCompletionMode::STATUS_WAIT_EACH) {
        return currentStatus;
    }
    return CompleteRdmaEvent(lastEvent, session, completionMode);
}

struct RdmaCompletionState {
    pto::comm::AsyncEvent lastEvent;
    uint32_t status{0};
};

AICORE inline bool BuildRdmaTestSession(
    RdmaScratchTile& scratchTile, __gm__ uint8_t* rdmaWorkspace, uint32_t myPeer, pto::comm::AsyncSession& session,
    uint32_t syncId, __gm__ uint32_t* deviceStatus, uint32_t qpIdx = 0)
{
    if (pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(
            scratchTile, rdmaWorkspace, myPeer, session, syncId, qpIdx)) {
        return true;
    }
    StoreTestResult(pto::comm::rdma::kRdmaSessionBuildError, deviceStatus);
    pipe_barrier(PIPE_ALL);
    return false;
}

template <typename T, size_t count>
AICORE inline uint32_t PostPutOperations(
    __gm__ T* sendBuf, uint64_t peerBase, uint32_t targetPeer, int elemOffset, int elemCount, int operationCount,
    const RdmaTestShape& shape, const RdmaTestStride& stride, pto::comm::AsyncSession& session,
    RdmaCompletionMode completionMode)
{
    RdmaCompletionState completion;
    for (int operation = 0; operation < operationCount; ++operation) {
        const int operationOffset = elemOffset + operation * elemCount;
        RdmaTestGlobal<T> sendGlobal(sendBuf + operationOffset, shape, stride);
        __gm__ T* remoteRecv = reinterpret_cast<__gm__ T*>(peerBase + kRdmaTestDataOffset) + count + operationOffset;
        RdmaTestGlobal<T> remoteRecvGlobal(remoteRecv, shape, stride);
        completion.lastEvent =
            pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::RDMA>(remoteRecvGlobal, sendGlobal, session, targetPeer);
        completion.status = CompleteRdmaOperation(completion.lastEvent, session, completionMode);
        if (completion.status != 0) {
            break;
        }
    }
    return CompleteRdmaPeer(completion.lastEvent, session, completionMode, completion.status);
}

template <typename T, size_t count>
AICORE inline uint32_t PostGetOperations(
    __gm__ T* recvBuf, uint64_t peerBase, uint32_t sourcePeer, int elemOffset, int elemCount, int operationCount,
    const RdmaTestShape& shape, const RdmaTestStride& stride, pto::comm::AsyncSession& session,
    RdmaCompletionMode completionMode)
{
    RdmaCompletionState completion;
    for (int operation = 0; operation < operationCount; ++operation) {
        const int operationOffset = elemOffset + operation * elemCount;
        __gm__ T* remoteSend = reinterpret_cast<__gm__ T*>(peerBase + kRdmaTestDataOffset) + operationOffset;
        __gm__ T* localRecv = recvBuf + static_cast<size_t>(sourcePeer) * count + operationOffset;
        RdmaTestGlobal<T> localRecvGlobal(localRecv, shape, stride);
        RdmaTestGlobal<T> remoteSendGlobal(remoteSend, shape, stride);
        completion.lastEvent =
            pto::comm::TGET_ASYNC<pto::comm::DmaEngine::RDMA>(localRecvGlobal, remoteSendGlobal, session, sourcePeer);
        completion.status = CompleteRdmaOperation(completion.lastEvent, session, completionMode);
        if (completion.status != 0) {
            break;
        }
    }
    return CompleteRdmaPeer(completion.lastEvent, session, completionMode, completion.status);
}

template <typename T, size_t count>
AICORE inline void ExecutePutRdma(
    __gm__ T* localBuf, int nranks, int myRank, int firstRankId, int rootRank, int elemOffset, int elemCount,
    int operationCount, RdmaCompletionMode completionMode, __gm__ uint8_t* rdmaWorkspace, uint32_t syncId)
{
    const int block = static_cast<int>(get_block_idx());
    const int operationsPerBlock = operationCount / static_cast<int>(get_block_num());
    elemOffset += block * operationsPerBlock * elemCount;
    operationCount = operationsPerBlock;
    __gm__ uint32_t* deviceStatus =
        reinterpret_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ uint8_t*>(localBuf) + block * kRdmaTestStatusStride);
    StoreTestResult(uint32_t{0}, deviceStatus);
    if (myRank != rootRank) {
        pipe_barrier(PIPE_ALL);
        return;
    }
    const RdmaTestShape shape(1, 1, 1, 1, elemCount);
    const RdmaTestStride stride(elemCount, elemCount, elemCount, elemCount, 1);
    __gm__ T* sendBuf = reinterpret_cast<__gm__ T*>(reinterpret_cast<__gm__ uint8_t*>(localBuf) + kRdmaTestDataOffset);
    pipe_barrier(PIPE_ALL);

    const uint32_t myPeer = static_cast<uint32_t>(myRank - firstRankId);
    RdmaScratchTile scratchTile;
    TASSIGN(scratchTile, kTestScratchOffset);
    pto::comm::AsyncSession session;
    if (!BuildRdmaTestSession(scratchTile, rdmaWorkspace, myPeer, session, syncId, deviceStatus)) {
        return;
    }
    for (uint32_t targetPeer = 0; targetPeer < static_cast<uint32_t>(nranks); ++targetPeer) {
        if (targetPeer == myPeer) {
            continue;
        }
        const uint64_t peerBase = pto::comm::rdma::PeerMrBaseAddr(rdmaWorkspace, targetPeer);
        const uint32_t completionStatus = PostPutOperations<T, count>(
            sendBuf, peerBase, targetPeer, elemOffset, elemCount, operationCount, shape, stride, session,
            completionMode);
        StoreTestResult(completionStatus, deviceStatus);
        if (completionStatus != 0) {
            break;
        }
    }
    pipe_barrier(PIPE_ALL);
}

#ifdef PTO_RDMA_GET_TEST
template <typename T, size_t count>
AICORE inline void ExecuteGetRdma(
    __gm__ T* localBuf, int nranks, int myRank, int firstRankId, int rootRank, int elemOffset, int elemCount,
    int operationCount, RdmaCompletionMode completionMode, __gm__ uint8_t* rdmaWorkspace, uint32_t syncId)
{
    __gm__ uint32_t* deviceStatus = reinterpret_cast<__gm__ uint32_t*>(localBuf);
    StoreTestResult(uint32_t{0}, deviceStatus);
    const RdmaTestShape shape(1, 1, 1, 1, elemCount);
    const RdmaTestStride stride(elemCount, elemCount, elemCount, elemCount, 1);
    __gm__ T* sendBuf = reinterpret_cast<__gm__ T*>(reinterpret_cast<__gm__ uint8_t*>(localBuf) + kRdmaTestDataOffset);
    __gm__ T* recvBuf = sendBuf + count;
    pipe_barrier(PIPE_ALL);
    if (myRank != rootRank) {
        pipe_barrier(PIPE_ALL);
        return;
    }

    const uint32_t myPeer = static_cast<uint32_t>(myRank - firstRankId);
    RdmaScratchTile scratchTile;
    TASSIGN(scratchTile, kTestScratchOffset);
    pto::comm::AsyncSession session;
    if (!BuildRdmaTestSession(scratchTile, rdmaWorkspace, myPeer, session, syncId, deviceStatus)) {
        return;
    }
    for (uint32_t sourcePeer = 0; sourcePeer < static_cast<uint32_t>(nranks); ++sourcePeer) {
        if (sourcePeer == myPeer) {
            continue;
        }
        const uint64_t peerBase = pto::comm::rdma::PeerMrBaseAddr(rdmaWorkspace, sourcePeer);
        const uint32_t completionStatus = PostGetOperations<T, count>(
            recvBuf, peerBase, sourcePeer, elemOffset, elemCount, operationCount, shape, stride, session,
            completionMode);
        StoreTestResult(completionStatus, deviceStatus);
        if (completionStatus != 0) {
            break;
        }
    }
    pipe_barrier(PIPE_ALL);
}
#endif // PTO_RDMA_GET_TEST

template <typename T, size_t count>
[[bisheng::core_ratio(0, 1)]] __global__ AICORE void TPutAsyncRdmaKernelImpl(
    __gm__ T* localBuf, int nranks, int my_rank, int first_rank_id, int root_rank, int elem_offset, int elem_count,
    int operation_count, RdmaCompletionMode completionMode, __gm__ uint8_t* rdmaWorkspace, uint32_t syncId)
{
    ExecutePutRdma<T, count>(
        localBuf, nranks, my_rank, first_rank_id, root_rank, elem_offset, elem_count, operation_count, completionMode,
        rdmaWorkspace, syncId);
}

#ifdef PTO_RDMA_GET_TEST
// Build the GET entry points for the tget_async_rdma target.
template <typename T, size_t count>
[[bisheng::core_ratio(0, 1)]] __global__ AICORE void TGetAsyncRdmaKernelImpl(
    __gm__ T* localBuf, int nranks, int my_rank, int first_rank_id, int root_rank, int elem_offset, int elem_count,
    int operation_count, RdmaCompletionMode completionMode, __gm__ uint8_t* rdmaWorkspace, uint32_t syncId)
{
    ExecuteGetRdma<T, count>(
        localBuf, nranks, my_rank, first_rank_id, root_rank, elem_offset, elem_count, operation_count, completionMode,
        rdmaWorkspace, syncId);
}
#endif // PTO_RDMA_GET_TEST

#endif // PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_DEVICE_HPP
