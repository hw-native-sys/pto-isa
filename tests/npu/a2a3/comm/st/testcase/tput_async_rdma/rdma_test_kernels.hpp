/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_KERNELS_HPP
#define PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_KERNELS_HPP

#include "rdma_test_device.hpp"

AICORE inline bool CheckEmptyAndInvalidRdmaRecords(const pto::comm::AsyncSession& session)
{
    using namespace pto::comm;
    // With two QPs per rank, queue 2 is rank 1's QP0. Local queue 0 has no CQ.
    const uint64_t handles[] = {
        0,
        rdma::EncodeErrorHandle(rdma::kRdmaQueueBusy),
        rdma::EncodeErrorHandle(rdma::kRdmaInvalidWorkspaceError),
        rdma::EncodeHandle(2, 0),
        rdma::EncodeHandle(0, 1),
        rdma::EncodeHandle(4, 1)};
    for (uint64_t handle : handles) {
        const AsyncEvent event(handle, DmaEngine::RDMA);
        const uint32_t expected = handle == 0 ? 0U : kCompletionRecordCountError;
        if (event.CompletionRecordCount(session) != expected || event.CompletionRecordAt(session, 0).addr != nullptr) {
            return false;
        }
    }
    return true;
}

[[bisheng::core_ratio(0, 1)]] __global__ AICORE void TPutAsyncRdmaMultiQpKernel(
    __gm__ int32_t* localBuf, int myPeer, __gm__ uint8_t* rdmaWorkspace)
{
    __gm__ uint32_t* deviceStatus = reinterpret_cast<__gm__ uint32_t*>(localBuf);
    StoreTestResult(uint32_t{0}, deviceStatus);
    if (myPeer != 0) {
        pipe_barrier(PIPE_ALL);
        return;
    }
    RdmaScratchTile scratchTile;
    TASSIGN(scratchTile, kTestScratchOffset);
    pto::comm::AsyncSession sessions[2];
    if (!BuildRdmaTestSession(scratchTile, rdmaWorkspace, 0, sessions[0], 0, deviceStatus) ||
        !pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(
            scratchTile, rdmaWorkspace, 1, 0, sessions[1], 0, 1)) {
        StoreTestResult(pto::comm::rdma::kRdmaSessionBuildError, deviceStatus);
        return;
    }
    __gm__ int32_t* sendBuf =
        reinterpret_cast<__gm__ int32_t*>(reinterpret_cast<__gm__ uint8_t*>(localBuf) + kRdmaTestDataOffset);
    __gm__ int32_t* remoteRecv =
        reinterpret_cast<__gm__ int32_t*>(pto::comm::rdma::PeerMrBaseAddr(rdmaWorkspace, 1) + kRdmaTestDataOffset) +
        256;
    const RdmaTestShape shape(1, 1, 1, 1, 64);
    const RdmaTestStride stride(64, 64, 64, 64, 1);
    pto::comm::AsyncEvent events[3];
    for (uint32_t operation = 0; operation < 3; ++operation) {
        RdmaTestGlobal<int32_t> source(sendBuf + operation * 64, shape, stride);
        RdmaTestGlobal<int32_t> destination(remoteRecv + operation * 64, shape, stride);
        auto& session = sessions[operation == 0 ? 0 : 1];
        events[operation] = operation == 2 ?
                                pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::RDMA>(destination, source, session) :
                                pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::RDMA>(destination, source, session, 1);
    }
    uint32_t status = CheckEmptyAndInvalidRdmaRecords(sessions[0]) ? 0 : kRdmaPublicEventTestError;
    const auto firstRecord = events[0].CompletionRecordAt(sessions[0], 0);
    for (uint32_t operation = 0; operation < 3; ++operation) {
        const auto record = events[operation].CompletionRecordAt(sessions[0], 0);
        const auto otherRecord = events[operation].CompletionRecordAt(sessions[1], 0);
        if (events[operation].CompletionRecordCount(sessions[0]) != 1 || record.addr == nullptr ||
            record.addr != otherRecord.addr || record.expected != otherRecord.expected ||
            record.kind != pto::comm::rdma::test::kCompletionKind || record.kind != otherRecord.kind ||
            (operation == 1 && record.addr == firstRecord.addr)) {
            status = kRdmaPublicEventTestError;
        }
        // Completion follows the event's QP even when the session selects the other QP.
        const uint32_t completionStatus = CompleteRdmaEvent(
            events[operation], sessions[operation == 0 ? 1 : 0], RdmaCompletionMode::PUBLIC_EVENT_WAIT_TEST);
        if (completionStatus != 0) {
            status = completionStatus;
        }
    }
    StoreTestResult(status, deviceStatus);
    pipe_barrier(PIPE_ALL);
}

template <bool IsGet>
[[bisheng::core_ratio(0, 1)]] __global__ AICORE void AsyncRdmaConcurrentKernel(
    __gm__ int32_t* localBuf, int myPeer, int operationsPerBlock, uint32_t qpNum, bool checkCompletedEvents,
    __gm__ uint8_t* rdmaWorkspace)
{
    const int block = static_cast<int>(get_block_idx());
    __gm__ uint32_t* deviceStatus =
        reinterpret_cast<__gm__ uint32_t*>(reinterpret_cast<__gm__ uint8_t*>(localBuf) + block * kRdmaTestStatusStride);
    StoreTestResult(uint32_t{0}, deviceStatus);
    if (myPeer != 0) {
        pipe_barrier(PIPE_ALL);
        return;
    }
    RdmaScratchTile scratchTile;
    TASSIGN(scratchTile, kTestScratchOffset);
    pto::comm::AsyncSession session;
    const uint32_t submitQp = block / (kRdmaConcurrentBlocks / qpNum);
    const uint32_t sessionQp = checkCompletedEvents ? (submitQp + 1U) % qpNum : submitQp;
    if (!BuildRdmaTestSession(scratchTile, rdmaWorkspace, 0, session, 0, deviceStatus, sessionQp)) {
        return;
    }
    __gm__ int32_t* sendBuf =
        reinterpret_cast<__gm__ int32_t*>(reinterpret_cast<__gm__ uint8_t*>(localBuf) + kRdmaTestDataOffset);
    if (checkCompletedEvents) {
        uint32_t status = 0;
        for (int which = 0; which < 2 && status == 0; ++which) {
            const int operation = which == 0 ? 0 : operationsPerBlock - 1;
            const int offset = (block * operationsPerBlock + operation) * kRdmaConcurrentSlotWords + 6;
            pto::comm::AsyncEvent event(
                ld_dev(reinterpret_cast<__gm__ uint64_t*>(sendBuf + offset), 0), pto::comm::DmaEngine::RDMA);
            status = CompleteRdmaEvent(event, session, RdmaCompletionMode::PUBLIC_EVENT_WAIT_TEST);
        }
        StoreTestResult(status, deviceStatus);
        pipe_barrier(PIPE_ALL);
        return;
    }
    __gm__ int32_t* peerData =
        reinterpret_cast<__gm__ int32_t*>(pto::comm::rdma::PeerMrBaseAddr(rdmaWorkspace, 1) + kRdmaTestDataOffset);
    __gm__ int32_t* sourceBase = IsGet ? peerData : sendBuf;
    __gm__ int32_t* destinationBase = (IsGet ? sendBuf : peerData) + kRdmaConcurrentCount;
    const RdmaTestShape shape(1, 1, 1, 1, kRdmaConcurrentPayloadWords);
    const RdmaTestStride stride(
        kRdmaConcurrentPayloadWords, kRdmaConcurrentPayloadWords, kRdmaConcurrentPayloadWords,
        kRdmaConcurrentPayloadWords, 1);
    pto::comm::AsyncEvent lastEvent;
    uint32_t status = 0;
    uint32_t previousIndex = 0;
    const int burstOperations = operationsPerBlock / 2;
    for (int operation = 0; operation < operationsPerBlock; ++operation) {
        // The initial burst leaves CQ progress to the backend's capacity checks.
        const bool mixedCompletion = operation >= burstOperations;
        if (mixedCompletion && (operation % 17) == 0) {
            const uint64_t start = pto::comm::rdma::ReadSystemCycle();
            const uint64_t delay = 256U * (1U + ((operation / 17 + block) % kRdmaConcurrentBlocks));
            while (pto::comm::rdma::ReadSystemCycle() - start < delay) {
            }
        }
        const int slot = block * operationsPerBlock + operation;
        const int offset = slot * kRdmaConcurrentSlotWords;
        RdmaTestGlobal<int32_t> source(sourceBase + offset + 1, shape, stride);
        RdmaTestGlobal<int32_t> destination(destinationBase + offset + 1, shape, stride);
        if constexpr (IsGet) {
            lastEvent = pto::comm::TGET_ASYNC<pto::comm::DmaEngine::RDMA>(destination, source, session, 1);
        } else if ((operation & 1) != 0) {
            pto::comm::Signal signal(destinationBase + offset + 6);
            const auto notifyOp =
                qpNum > 1 && (operation & 3) == 3 ? pto::comm::NotifyOp::AtomicAdd : pto::comm::NotifyOp::Set;
            lastEvent = pto::comm::TPUT_ASYNC_NOTIFY<pto::comm::DmaEngine::RDMA>(
                destination, source, signal, slot + 1, notifyOp, session, 1);
        } else {
            lastEvent = pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::RDMA>(destination, source, session, 1);
        }
        StoreTestResult(lastEvent.handle, reinterpret_cast<__gm__ uint64_t*>(sendBuf + offset + 6));
        if (lastEvent.handle == 0 || pto::comm::rdma::IsErrorHandle(lastEvent.handle) ||
            static_cast<uint32_t>(lastEvent.handle) <= previousIndex) {
            status = kRdmaPublicEventWaitError;
            break;
        }
        previousIndex = static_cast<uint32_t>(lastEvent.handle);
        // Repeat the completion patterns across groups of four producers.
        if (mixedCompletion && (block % 4) == 1 && (operation % 37) == 36) {
            if (!lastEvent.Wait(session)) {
                status = kRdmaPublicEventWaitError;
                break;
            }
        } else if (mixedCompletion && (block % 4) != 2 && (operation % (17 + block % 4)) == 0) {
            (void)lastEvent.Test(session);
        }
    }
    if (status == 0) {
        status = CompleteRdmaEvent(lastEvent, session, RdmaCompletionMode::PUBLIC_EVENT_WAIT_TEST);
    }
    StoreTestResult(status, deviceStatus);
    pipe_barrier(PIPE_ALL);
}

template <size_t count>
[[bisheng::core_ratio(0, 1)]] __global__ AICORE void TPutAsyncNotifyRdmaKernelImpl(
    __gm__ int32_t* localBuf, int myRank, int firstRankId, int rootRank, __gm__ uint8_t* rdmaWorkspace, uint32_t syncId,
    pto::comm::NotifyOp notifyOp, int32_t signalValue, int32_t expectedSignal, int operationCount)
{
    const int block = static_cast<int>(get_block_idx());
    __gm__ uint8_t* localBytes = reinterpret_cast<__gm__ uint8_t*>(localBuf);
    __gm__ uint32_t* deviceStatus = reinterpret_cast<__gm__ uint32_t*>(localBytes + block * kRdmaTestStatusStride);
    __gm__ int32_t* localSignal = reinterpret_cast<__gm__ int32_t*>(localBytes + kRdmaNotifySignalOffset);
    __gm__ int32_t* sendBuf = reinterpret_cast<__gm__ int32_t*>(localBytes + kRdmaTestDataOffset);
    __gm__ int32_t* recvBuf = sendBuf + count;
    StoreTestResult(uint32_t{0}, deviceStatus);

    if (myRank != rootRank) {
        // Adding zero cannot announce arrival; that case checks payload on the host after completion.
        if (block != 0 || (notifyOp == pto::comm::NotifyOp::AtomicAdd && signalValue == 0)) {
            pipe_barrier(PIPE_ALL);
            return;
        }
        pto::comm::Signal signal(localSignal);
        bool signaled = false;
        for (uint32_t poll = 0U; poll < kRdmaNotifyPollLimit; ++poll) {
            if (pto::comm::TTEST(signal, expectedSignal, pto::comm::WaitCmp::EQ)) {
                signaled = true;
                break;
            }
        }
        if (!signaled) {
            StoreTestResult(kRdmaPublicEventWaitError, deviceStatus);
            pipe_barrier(PIPE_ALL);
            return;
        }

        __asm__ __volatile__("");
        dcci(static_cast<__gm__ void*>(0), cache_line_t::ENTIRE_DATA_CACHE);
        __asm__ __volatile__("");
        for (uint32_t index = 0U; index < count; ++index) {
            if (recvBuf[index] != static_cast<int32_t>(index + static_cast<uint32_t>(rootRank) * 10000U)) {
                StoreTestResult(kRdmaPublicEventTestError, deviceStatus);
                pipe_barrier(PIPE_ALL);
                return;
            }
        }
        pipe_barrier(PIPE_ALL);
        return;
    }

    const uint32_t myPeer = static_cast<uint32_t>(myRank - firstRankId);
    const uint32_t targetPeer = myPeer + 1U;
    RdmaScratchTile scratchTile;
    TASSIGN(scratchTile, kTestScratchOffset);
    pto::comm::AsyncSession session;
    if (!BuildRdmaTestSession(scratchTile, rdmaWorkspace, myPeer, session, syncId, deviceStatus)) {
        return;
    }

    const uint64_t peerBase = pto::comm::rdma::PeerMrBaseAddr(rdmaWorkspace, targetPeer);
    const int elementsPerOperation = static_cast<int>(count) / operationCount;
    const int operationsPerBlock = operationCount / static_cast<int>(get_block_num());
    const RdmaTestShape shape(1, 1, 1, 1, elementsPerOperation);
    const RdmaTestStride stride(
        elementsPerOperation, elementsPerOperation, elementsPerOperation, elementsPerOperation, 1);
    pto::comm::Signal remoteSignal(reinterpret_cast<__gm__ int32_t*>(peerBase + kRdmaNotifySignalOffset));
    for (int operation = 0; operation < operationsPerBlock; ++operation) {
        const int offset = (block * operationsPerBlock + operation) * elementsPerOperation;
        RdmaTestGlobal<int32_t> source(sendBuf + offset, shape, stride);
        RdmaTestGlobal<int32_t> destination(
            reinterpret_cast<__gm__ int32_t*>(peerBase + kRdmaTestDataOffset) + count + offset, shape, stride);
        pto::comm::AsyncEvent event = pto::comm::TPUT_ASYNC_NOTIFY<pto::comm::DmaEngine::RDMA>(
            destination, source, remoteSignal, signalValue, notifyOp, session, targetPeer);
        const uint32_t status = CompleteRdmaEvent(event, session, RdmaCompletionMode::PUBLIC_EVENT_WAIT_TEST);
        if (status != 0U) {
            StoreTestResult(status, deviceStatus);
            break;
        }
    }
    pipe_barrier(PIPE_ALL);
}

#endif // PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_KERNELS_HPP
